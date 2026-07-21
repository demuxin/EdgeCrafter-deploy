import datetime
import json
import math
import sys
import time

import numpy as np
import torch
from torch.cuda.amp.grad_scaler import GradScaler

from .. import data  # noqa: F401 - register datasets, transforms, and dataloaders
from ..misc import MetricLogger, SmoothedValue, dist_utils, stats
from ._solver import BaseSolver, remove_module_prefix


_INFERENCE_WARMUP_BATCHES = 10


def _checkpoint_model_state(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if "ema" in checkpoint and checkpoint["ema"] is not None:
        return checkpoint["ema"]["module"]
    if "model" in checkpoint:
        return checkpoint["model"]
    return checkpoint


def _mapped_branch_state(state, branch, load_shared=False):
    mapped = {}
    for key, value in state.items():
        if load_shared and (key.startswith("backbone.") or key.startswith("encoder.")):
            mapped[key] = value
        if key.startswith("decoder."):
            mapped[f"{branch}_decoder.{key[len('decoder.'):]}"] = value
    return mapped


def _select_eval_results(results, iou_types):
    if not isinstance(results, dict):
        return results

    if set(iou_types) <= {"bbox", "segm"} and "det" in results:
        return results["det"]
    if set(iou_types) == {"keypoints"} and "pose" in results:
        return results["pose"]

    if set(iou_types) == {"bbox", "keypoints"} and {"det", "pose"} <= set(results):
        merged = []
        for det_result, pose_result in zip(results["det"], results["pose"]):
            combined = dict(det_result)
            combined["keypoints"] = pose_result["keypoints"]
            combined["keypoint_scores"] = pose_result["scores"]
            combined["keypoint_labels"] = pose_result["labels"]
            merged.append(combined)
        return merged

    raise ValueError(
        "Multi-task evaluation currently expects detection iou_types "
        "('bbox'/'segm') or keypoints-only evaluation."
    )


@torch.no_grad()
def evaluate(model, criterion, postprocessor, data_loader, coco_evaluator, device):
    model.eval()
    criterion.eval()
    coco_evaluator.cleanup()

    metric_logger = MetricLogger(delimiter="  ")
    header = "Test:"
    iou_types = coco_evaluator.iou_types

    preprocess_time_total = 0.0
    forward_time_total = 0.0
    post_time_total = 0.0
    end_to_end_time_total = 0.0
    num_images_total = 0
    num_batches_total = 0
    warmup_batches_skipped = 0

    for samples, targets in metric_logger.log_every(data_loader, 10, header):
        preprocess_start_time = dist_utils.sync_time()
        samples = samples.to(device)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        batch_size = len(targets)
        orig_target_sizes = torch.stack([t["orig_size"] for t in targets], dim=0)
        preprocess_end_time = dist_utils.sync_time()

        outputs = model(samples)
        forward_end_time = dist_utils.sync_time()

        results = postprocessor(outputs, orig_target_sizes)
        results = _select_eval_results(results, iou_types)
        post_end_time = dist_utils.sync_time()

        preprocess_time = preprocess_end_time - preprocess_start_time
        forward_time = forward_end_time - preprocess_end_time
        post_time = post_end_time - forward_end_time
        end_to_end_time = post_end_time - preprocess_start_time

        if warmup_batches_skipped < _INFERENCE_WARMUP_BATCHES:
            warmup_batches_skipped += 1
        else:
            if "preprocess_ms_per_img" not in metric_logger.meters:
                metric_logger.add_meter("preprocess_ms_per_img", SmoothedValue(window_size=1, fmt="{global_avg:.2f}"))
                metric_logger.add_meter("forward_ms_per_img", SmoothedValue(window_size=1, fmt="{global_avg:.2f}"))
                metric_logger.add_meter("postprocess_ms_per_img", SmoothedValue(window_size=1, fmt="{global_avg:.2f}"))
                metric_logger.add_meter("end_to_end_ms_per_img", SmoothedValue(window_size=1, fmt="{global_avg:.2f}"))

            preprocess_time_total += preprocess_time
            forward_time_total += forward_time
            post_time_total += post_time
            end_to_end_time_total += end_to_end_time
            num_images_total += batch_size
            num_batches_total += 1

            metric_logger.update(
                preprocess_ms_per_img=preprocess_time * 1000.0 / max(batch_size, 1),
                forward_ms_per_img=forward_time * 1000.0 / max(batch_size, 1),
                postprocess_ms_per_img=post_time * 1000.0 / max(batch_size, 1),
                end_to_end_ms_per_img=end_to_end_time * 1000.0 / max(batch_size, 1),
            )

        res = {target["image_id"].item(): output for target, output in zip(targets, results)}
        coco_evaluator.update(res)

    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    coco_evaluator.synchronize_between_processes()

    gathered_inference = dist_utils.all_gather({
        "rank": dist_utils.get_rank(),
        "preprocess_time_total": preprocess_time_total,
        "forward_time_total": forward_time_total,
        "post_time_total": post_time_total,
        "end_to_end_time_total": end_to_end_time_total,
        "num_images_total": num_images_total,
        "num_batches_total": num_batches_total,
        "warmup_batches_skipped": warmup_batches_skipped,
    })

    if dist_utils.is_main_process():
        gathered_inference = sorted(gathered_inference, key=lambda item: item["rank"])
        print("\n### Per-GPU Inference Timing ###")
        for item in gathered_inference:
            rank = item["rank"]
            timed_images = item["num_images_total"]
            print(f"rank {rank}: warmup_batches_skipped={item['warmup_batches_skipped']} (per-rank limit: {_INFERENCE_WARMUP_BATCHES})")
            if timed_images > 0:
                end_to_end_ms = item["end_to_end_time_total"] * 1000.0 / timed_images
                fps = timed_images / item["end_to_end_time_total"] if item["end_to_end_time_total"] > 0 else 0.0
                print(f"  images: {timed_images}, timed_batches: {item['num_batches_total']}")
                print(f"  preprocess: {item['preprocess_time_total'] * 1000.0 / timed_images:.3f} ms/image")
                print(f"  forward: {item['forward_time_total'] * 1000.0 / timed_images:.3f} ms/image")
                print(f"  postprocess: {item['post_time_total'] * 1000.0 / timed_images:.3f} ms/image")
                print(f"  end-to-end: {end_to_end_ms:.3f} ms/image, {fps:.3f} FPS")
            else:
                print("  No batches remained after warmup; timing metrics were not computed.")

        total_images = sum(item["num_images_total"] for item in gathered_inference)
        total_end_to_end_time = sum(item["end_to_end_time_total"] for item in gathered_inference)
        print("\n### Global Inference Timing ###")
        print(f"warmup_batches_skipped: {sum(item['warmup_batches_skipped'] for item in gathered_inference)} (sum over ranks)")
        if total_images > 0:
            print(f"images: {total_images}, timed_batches: {sum(item['num_batches_total'] for item in gathered_inference)}")
            print(f"preprocess: {sum(item['preprocess_time_total'] for item in gathered_inference) * 1000.0 / total_images:.3f} ms/image")
            print(f"forward: {sum(item['forward_time_total'] for item in gathered_inference) * 1000.0 / total_images:.3f} ms/image")
            print(f"postprocess: {sum(item['post_time_total'] for item in gathered_inference) * 1000.0 / total_images:.3f} ms/image")
            fps = total_images / total_end_to_end_time if total_end_to_end_time > 0 else 0.0
            print(f"end-to-end: {total_end_to_end_time * 1000.0 / total_images:.3f} ms/image, {fps:.3f} FPS")
        else:
            print("No batches remained after warmup; timing metrics were not computed.")

    coco_evaluator.accumulate()
    coco_evaluator.summarize()

    stats = {}
    if coco_evaluator.labels is not None:
        from tabulate import tabulate

        res_per_type = {}
        headers = ["class"]
        for iou_type in iou_types:
            if iou_type not in coco_evaluator.coco_eval:
                continue

            precisions = coco_evaluator.coco_eval[iou_type].eval["precision"]
            ap = np.mean(precisions[..., 0, -1], axis=(0, 1)) * 100
            ap_50 = np.mean(precisions[0, :, :, 0, -1], axis=0) * 100
            prefix = "bbox" if iou_type == "bbox" else iou_type
            headers.extend([f"{prefix}-AP", f"{prefix}-AP50"])
            res_per_type[iou_type] = (ap, ap_50)

        table_data = []
        for k, name in enumerate(coco_evaluator.labels):
            row = [name]
            for iou_type in iou_types:
                if iou_type in res_per_type:
                    ap, ap_50 = res_per_type[iou_type]
                    row.extend([f"{ap[k]:.2f}", f"{ap_50[k]:.2f}"])
            table_data.append(row)

        print("\n### Class-wise Evaluation Metrics ###")
        print(tabulate(table_data, headers=headers, tablefmt="pretty"))

    if "segm" in iou_types:
        stats["coco_eval_mask"] = coco_evaluator.coco_eval["segm"].stats.tolist()
    if "bbox" in iou_types:
        stats["coco_eval_bbox"] = coco_evaluator.coco_eval["bbox"].stats.tolist()
    if "keypoints" in iou_types:
        stats["coco_eval_keypoints"] = coco_evaluator.coco_eval["keypoints"].stats.tolist()

    return stats, coco_evaluator


class DetPoseSolver(BaseSolver):
    def _load_branch_pretrains(self):
        cfg = self.cfg.yaml_cfg
        det_path = cfg.get("det_tuning")
        pose_path = cfg.get("pose_tuning")
        shared_init = cfg.get("shared_init", "det")

        if not det_path and not pose_path:
            return

        module = dist_utils.de_parallel(self.model)
        cur_state = remove_module_prefix(module.state_dict())
        load_state = {}

        det_state = _checkpoint_model_state(det_path) if det_path else None
        pose_state = _checkpoint_model_state(pose_path) if pose_path else None

        if det_state is not None:
            load_state.update(_mapped_branch_state(det_state, "det", load_shared=shared_init == "det"))
        if pose_state is not None:
            load_state.update(_mapped_branch_state(pose_state, "pose", load_shared=shared_init == "pose"))

        matched = {}
        missed, unmatched = [], []
        for key, value in cur_state.items():
            if key in load_state and value.shape == load_state[key].shape:
                matched[key] = load_state[key]
            elif key in load_state:
                unmatched.append(key)
            else:
                missed.append(key)

        module.load_state_dict(matched, strict=False)
        print(
            "Loaded branch pretrains: "
            f"matched={len(matched)}, missed={len(missed)}, unmatched={len(unmatched)}, "
            f"shared_init={shared_init}"
        )

    def train(self):
        self._setup()
        if not self.cfg.resume and not self.cfg.tuning:
            self._load_branch_pretrains()

        self.optimizer = self.cfg.optimizer
        self.lr_scheduler = self.cfg.lr_scheduler
        self.lr_warmup_scheduler = self.cfg.lr_warmup_scheduler

        self.train_dataloader = dist_utils.warp_loader(
            self.cfg.train_dataloader,
            shuffle=self.cfg.train_dataloader.shuffle,
        )
        self.val_dataloader = dist_utils.warp_loader(
            self.cfg.val_dataloader,
            shuffle=self.cfg.val_dataloader.shuffle,
        )
        self.evaluator = self.cfg.evaluator

        if self.cfg.resume:
            print(f"Resume checkpoint from {self.cfg.resume}")
            self.load_resume_state(self.cfg.resume)

    def eval(self):
        self._setup()
        if not self.cfg.resume and not self.cfg.tuning:
            self._load_branch_pretrains()

        self.val_dataloader = dist_utils.warp_loader(
            self.cfg.val_dataloader,
            shuffle=self.cfg.val_dataloader.shuffle,
        )
        self.evaluator = self.cfg.evaluator

        if self.cfg.resume:
            print(f"Resume checkpoint from {self.cfg.resume}")
            self.load_resume_state(self.cfg.resume)

    def fit(self):
        self.train()
        args = self.cfg
        n_parameters, model_stats = stats(self.cfg)
        print(model_stats)
        print("-" * 42 + "Start det-pose training" + "-" * 43)

        start_time = time.time()
        start_epoch = self.last_epoch + 1
        scaler = GradScaler(enabled=bool(args.use_amp))
        top1 = 0
        best_stat = {"epoch": -1}
        best_stat_print = best_stat.copy()

        if self.last_epoch > 0:
            module = self.ema.module if self.ema else self.model
            test_stats, _ = evaluate(
                module,
                self.criterion,
                self.postprocessor,
                self.val_dataloader,
                self.evaluator,
                self.device,
            )
            for k in test_stats:
                best_stat["epoch"] = self.last_epoch
                best_stat[k] = test_stats[k][0]
                top1 = test_stats[k][0]
                print(f"best_stat: {best_stat}")

        for epoch in range(start_epoch, args.epochs):
            self.train_dataloader.set_epoch(epoch)
            if dist_utils.is_dist_available_and_initialized():
                self.train_dataloader.sampler.set_epoch(epoch)

            train_stats = self.train_one_epoch(epoch, scaler)
            self.last_epoch += 1

            if self.lr_scheduler is not None:
                self.lr_scheduler.step()

            module = self.ema.module if self.ema else self.model
            test_stats, coco_evaluator = evaluate(
                module,
                self.criterion,
                self.postprocessor,
                self.val_dataloader,
                self.evaluator,
                self.device,
            )

            for k in test_stats:
                if self.writer and dist_utils.is_main_process():
                    for i, v in enumerate(test_stats[k]):
                        self.writer.add_scalar(f"Test/{k}_{i}", v, epoch)

                if k in best_stat:
                    best_stat["epoch"] = epoch if test_stats[k][0] > best_stat[k] else best_stat["epoch"]
                    best_stat[k] = max(best_stat[k], test_stats[k][0])
                else:
                    best_stat["epoch"] = epoch
                    best_stat[k] = test_stats[k][0]

                if best_stat[k] > top1:
                    best_stat_print["epoch"] = epoch
                    top1 = best_stat[k]
                    if self.output_dir:
                        dist_utils.save_on_master(self.state_dict(), self.output_dir / "best.pth")

                best_stat_print[k] = max(best_stat[k], top1)
                print(f"best_stat: {best_stat_print}")

            if self.output_dir:
                checkpoint_paths = [self.output_dir / "last.pth"]
                if (epoch + 1) % args.checkpoint_freq == 0:
                    checkpoint_paths.append(self.output_dir / f"checkpoint{epoch:04}.pth")
                for checkpoint_path in checkpoint_paths:
                    dist_utils.save_on_master(self.state_dict(), checkpoint_path)

            log_stats = {
                **{f"train_{k}": v for k, v in train_stats.items()},
                **{f"test_{k}": v for k, v in test_stats.items()},
                "epoch": epoch,
                "n_parameters": n_parameters,
            }
            if self.output_dir and dist_utils.is_main_process():
                with (self.output_dir / "log.txt").open("a") as f:
                    f.write(json.dumps(log_stats) + "\n")

                if coco_evaluator is not None:
                    (self.output_dir / "eval").mkdir(exist_ok=True)
                    for iou_type in coco_evaluator.iou_types:
                        if iou_type not in coco_evaluator.coco_eval:
                            continue
                        filenames = ["latest.pth"]
                        if epoch % 50 == 0:
                            filenames.append(f"{epoch:03}.pth")
                        for name in filenames:
                            torch.save(
                                coco_evaluator.coco_eval[iou_type].eval,
                                self.output_dir / "eval" / f"{iou_type}_{name}",
                            )

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        total_time = time.time() - start_time
        print("Training time {}".format(str(datetime.timedelta(seconds=int(total_time)))))

    def train_one_epoch(self, epoch, scaler):
        self.model.train()
        self.criterion.train()
        metric_logger = MetricLogger(delimiter="  ")
        metric_logger.add_meter("lr", SmoothedValue(window_size=1, fmt="{value:.6f}"))
        header = f"Epoch: [{epoch}]"

        for i, (samples, targets) in enumerate(metric_logger.log_every(self.train_dataloader, self.cfg.print_freq, header)):
            samples = samples.to(self.device)
            targets = [{k: v.to(self.device) for k, v in t.items()} for t in targets]

            self.optimizer.zero_grad()
            if args_use_amp := bool(self.cfg.use_amp):
                with torch.autocast(device_type=str(self.device).split(":")[0], enabled=args_use_amp):
                    outputs = self.model(samples, targets=targets)
                with torch.autocast(device_type=str(self.device).split(":")[0], enabled=False):
                    loss_dict = self.criterion(outputs, targets, epoch=epoch, step=i)
                loss = sum(loss_dict.values())
                scaler.scale(loss).backward()
                if self.cfg.clip_max_norm > 0:
                    scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.clip_max_norm)
                scaler.step(self.optimizer)
                scaler.update()
            else:
                outputs = self.model(samples, targets=targets)
                loss_dict = self.criterion(outputs, targets, epoch=epoch, step=i)
                loss = sum(loss_dict.values())
                loss.backward()
                if self.cfg.clip_max_norm > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.clip_max_norm)
                self.optimizer.step()

            if self.ema is not None:
                self.ema.update(self.model)

            if self.lr_warmup_scheduler is not None:
                self.lr_warmup_scheduler.step()

            loss_dict_reduced = dist_utils.reduce_dict(loss_dict)
            loss_value = sum(loss_dict_reduced.values())
            if not math.isfinite(loss_value):
                print(f"Loss is {loss_value}, stopping training")
                print(loss_dict_reduced)
                sys.exit(1)

            metric_logger.update(loss=loss_value, **loss_dict_reduced)
            metric_logger.update(lr=self.optimizer.param_groups[0]["lr"])

            global_step = epoch * len(self.train_dataloader) + i
            if self.writer and dist_utils.is_main_process() and global_step % 10 == 0:
                self.writer.add_scalar("Loss/total", loss_value.item(), global_step)
                for key, value in loss_dict_reduced.items():
                    self.writer.add_scalar(f"Loss/{key}", value.item(), global_step)

        metric_logger.synchronize_between_processes()
        print("Averaged stats:", metric_logger)
        return {k: meter.global_avg for k, meter in metric_logger.meters.items()}

    def val(self):
        self.eval()

        module = self.ema.module if self.ema else self.model
        test_stats, coco_evaluator = evaluate(
            module,
            self.criterion,
            self.postprocessor,
            self.val_dataloader,
            self.evaluator,
            self.device,
        )

        if self.output_dir and coco_evaluator is not None:
            for iou_type in coco_evaluator.iou_types:
                if iou_type in coco_evaluator.coco_eval:
                    dist_utils.save_on_master(
                        coco_evaluator.coco_eval[iou_type].eval,
                        self.output_dir / f"eval_{iou_type}.pth",
                    )

        return test_stats
