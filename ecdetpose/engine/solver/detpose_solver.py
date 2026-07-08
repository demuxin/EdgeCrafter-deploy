import datetime
import json
import math
import sys
import time

import torch
from torch.cuda.amp.grad_scaler import GradScaler

from .. import data  # noqa: F401 - register datasets, transforms, and dataloaders
from ..misc import MetricLogger, SmoothedValue, dist_utils, stats
from ._solver import BaseSolver, remove_module_prefix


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
        if not self.cfg.resume:
            self._load_branch_pretrains()

        self.optimizer = self.cfg.optimizer
        self.lr_scheduler = self.cfg.lr_scheduler
        self.lr_warmup_scheduler = self.cfg.lr_warmup_scheduler

        self.train_dataloader = dist_utils.warp_loader(
            self.cfg.train_dataloader,
            shuffle=self.cfg.train_dataloader.shuffle,
        )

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

        for epoch in range(start_epoch, args.epochs):
            self.train_dataloader.set_epoch(epoch)
            if dist_utils.is_dist_available_and_initialized():
                self.train_dataloader.sampler.set_epoch(epoch)

            train_stats = self.train_one_epoch(epoch, scaler)
            self.last_epoch += 1

            if self.lr_scheduler is not None:
                self.lr_scheduler.step()

            if self.output_dir:
                checkpoint_paths = [self.output_dir / "last.pth"]
                if (epoch + 1) % args.checkpoint_freq == 0:
                    checkpoint_paths.append(self.output_dir / f"checkpoint{epoch:04}.pth")
                for checkpoint_path in checkpoint_paths:
                    dist_utils.save_on_master(self.state_dict(), checkpoint_path)

            log_stats = {
                **{f"train_{k}": v for k, v in train_stats.items()},
                "epoch": epoch,
                "n_parameters": n_parameters,
            }
            if self.output_dir and dist_utils.is_main_process():
                with (self.output_dir / "log.txt").open("a") as f:
                    f.write(json.dumps(log_stats) + "\n")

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
        raise NotImplementedError("Det-pose validation is not implemented in this training scaffold.")
