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
from ..optim.lr_scheduler import FlatCosineLRScheduler
from ._solver import BaseSolver, remove_module_prefix


_INFERENCE_WARMUP_BATCHES = 10
_ASYNC_STYLE_IOUS = torch.linspace(0.25, 0.7, 10)
_ASYNC_STYLE_SCORE_THRESHOLD = 0.25
_SMALL_OBJECT_AREA = 30 ** 2
_MEDIUM_OBJECT_AREA = 100 ** 2


def _to_eval_tensor(rows, width):
    if not rows:
        return torch.zeros((0, width), dtype=torch.float32)
    return torch.tensor(rows, dtype=torch.float32)


def _split_by_area(rows, has_score):
    small_rows, medium_rows, large_rows = [], [], []
    box_start = 0 if has_score else 1

    for row in rows:
        x1, y1, x2, y2 = row[box_start:box_start + 4]
        area = max(x2 - x1, 0.0) * max(y2 - y1, 0.0)
        if area < _SMALL_OBJECT_AREA:
            small_rows.append(row)
        elif area < _MEDIUM_OBJECT_AREA:
            medium_rows.append(row)
        else:
            large_rows.append(row)

    width = 6 if has_score else 5
    return (
        _to_eval_tensor(rows, width),
        _to_eval_tensor(small_rows, width),
        _to_eval_tensor(medium_rows, width),
        _to_eval_tensor(large_rows, width),
    )


def _box_iou(box1, box2):
    if box1.numel() == 0 or box2.numel() == 0:
        return torch.zeros((box1.shape[0], box2.shape[0]), dtype=torch.float32)

    area1 = (box1[:, 2] - box1[:, 0]).clamp(min=0) * (box1[:, 3] - box1[:, 1]).clamp(min=0)
    area2 = (box2[:, 2] - box2[:, 0]).clamp(min=0) * (box2[:, 3] - box2[:, 1]).clamp(min=0)
    inter = (
        (torch.min(box1[:, None, 2:], box2[:, 2:]) - torch.max(box1[:, None, :2], box2[:, :2]))
        .clamp(min=0)
        .prod(2)
    )
    return inter / (area1[:, None] + area2 - inter + 1e-16)


def _process_batch(detections, labels, iouv):
    correct = torch.zeros((detections.shape[0], iouv.numel()), dtype=torch.bool)
    if detections.numel() == 0 or labels.numel() == 0:
        return correct

    iou = _box_iou(labels[:, 1:], detections[:, :4])
    matches = torch.where((iou >= iouv[0]) & (labels[:, 0:1] == detections[:, 5]))
    if matches[0].numel() == 0:
        return correct

    matches = torch.cat(
        (torch.stack(matches, 1), iou[matches[0], matches[1]][:, None]),
        1,
    ).cpu().numpy()

    if matches.shape[0] > 1:
        matches = matches[matches[:, 2].argsort()[::-1]]
        matches = matches[np.unique(matches[:, 1], return_index=True)[1]]
        matches = matches[np.unique(matches[:, 0], return_index=True)[1]]

    matches = torch.tensor(matches, dtype=torch.float32)
    correct[matches[:, 1].long()] = matches[:, 2:3] >= iouv
    return correct


def _append_detection_stats(stats, targets, predictions, iouv):
    num_iou = iouv.numel()
    target_classes = targets[:, 0].tolist() if len(targets) else []

    if len(predictions) == 0:
        if len(targets):
            stats.append((torch.zeros((0, num_iou), dtype=torch.bool), torch.tensor([]), torch.tensor([]), target_classes))
        return stats

    if len(targets):
        correct = _process_batch(predictions, targets, iouv)
    else:
        correct = torch.zeros((predictions.shape[0], num_iou), dtype=torch.bool)

    stats.append((correct, predictions[:, 4], predictions[:, 5], target_classes))
    return stats


def _compute_ap(recall, precision):
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    if hasattr(np, "trapezoid"):
        return np.trapezoid(np.interp(x, mrec, mpre), x)
    return np.trapz(np.interp(x, mrec, mpre), x)


def _summarize_detection_stats(stats, num_classes, eps=1e-16):
    if not stats:
        empty = np.zeros(0, dtype=np.float32)
        empty_i = np.zeros(0, dtype=np.int32)
        return {
            "mp": 0.0, "mr": 0.0, "map25": 0.0, "map": 0.0,
            "mp_weighted": 0.0, "mr_weighted": 0.0, "map_weighted": 0.0,
            "nt": np.zeros(num_classes, dtype=np.int64), "p": empty, "r": empty,
            "ap25": empty, "ap": empty, "ap_class": empty_i,
        }

    stats = [np.concatenate(x, 0) for x in zip(*stats)]
    if len(stats) == 0 or not stats[0].any():
        nt = np.bincount(stats[3].astype(np.int64), minlength=num_classes) if len(stats) == 4 and len(stats[3]) else np.zeros(num_classes, dtype=np.int64)
        return {
            "mp": 0.0, "mr": 0.0, "map25": 0.0, "map": 0.0,
            "mp_weighted": 0.0, "mr_weighted": 0.0, "map_weighted": 0.0,
            "nt": nt, "p": np.zeros(0, dtype=np.float32), "r": np.zeros(0, dtype=np.float32),
            "ap25": np.zeros(0, dtype=np.float32), "ap": np.zeros(0, dtype=np.float32),
            "ap_class": np.zeros(0, dtype=np.int32),
        }

    tp, conf, pred_cls, target_cls = stats
    sort_idx = np.argsort(-conf)
    tp, conf, pred_cls = tp[sort_idx], conf[sort_idx], pred_cls[sort_idx]
    unique_classes, counts = np.unique(target_cls, return_counts=True)
    num_present = unique_classes.shape[0]
    px = np.linspace(0, 1, 1000)
    ap = np.zeros((num_present, tp.shape[1]), dtype=np.float32)
    p_curve = np.zeros((tp.shape[1], num_present, px.shape[0]), dtype=np.float32)
    r_curve = np.zeros((tp.shape[1], num_present, px.shape[0]), dtype=np.float32)

    for class_idx, class_id in enumerate(unique_classes):
        pred_mask = pred_cls == class_id
        num_labels = counts[class_idx]
        num_preds = pred_mask.sum()
        if num_preds == 0 or num_labels == 0:
            continue

        false_positive_cumsum = (1 - tp[pred_mask]).cumsum(0)
        true_positive_cumsum = tp[pred_mask].cumsum(0)
        recall = true_positive_cumsum / (num_labels + eps)
        precision = true_positive_cumsum / (true_positive_cumsum + false_positive_cumsum)
        for iou_idx in range(tp.shape[1]):
            r_curve[iou_idx, class_idx] = np.interp(-px, -conf[pred_mask], recall[:, iou_idx], left=0)
            p_curve[iou_idx, class_idx] = np.interp(-px, -conf[pred_mask], precision[:, iou_idx], left=1)
            ap[class_idx, iou_idx] = _compute_ap(recall[:, iou_idx], precision[:, iou_idx])

    f1 = 2 * p_curve * r_curve / (p_curve + r_curve + eps)
    p_best = np.zeros((num_present, tp.shape[1]), dtype=np.float32)
    r_best = np.zeros((num_present, tp.shape[1]), dtype=np.float32)
    for iou_idx in range(tp.shape[1]):
        best_curve_idx = f1[iou_idx].mean(0).argmax()
        p_best[:, iou_idx] = p_curve[iou_idx, :, best_curve_idx]
        r_best[:, iou_idx] = r_curve[iou_idx, :, best_curve_idx]

    per_class_p = p_best.mean(1)
    per_class_r = r_best.mean(1)
    per_class_ap25 = ap[:, 0]
    per_class_ap = ap.mean(1)
    full_nt = np.zeros(num_classes, dtype=np.int64)
    full_nt[unique_classes.astype(np.int64)] = counts.astype(np.int64)
    return {
        "mp": float(per_class_p.mean()) if len(per_class_p) else 0.0,
        "mr": float(per_class_r.mean()) if len(per_class_r) else 0.0,
        "map25": float(per_class_ap25.mean()) if len(per_class_ap25) else 0.0,
        "map": float(per_class_ap.mean()) if len(per_class_ap) else 0.0,
        "mp_weighted": float((per_class_p * counts).sum() / counts.sum()) if counts.sum() else 0.0,
        "mr_weighted": float((per_class_r * counts).sum() / counts.sum()) if counts.sum() else 0.0,
        "map_weighted": float((per_class_ap * counts).sum() / counts.sum()) if counts.sum() else 0.0,
        "nt": full_nt, "p": per_class_p, "r": per_class_r, "ap25": per_class_ap25,
        "ap": per_class_ap, "ap_class": unique_classes.astype(np.int32),
    }


def _collect_async_style_records(targets, results):
    return [{
        "image_id": int(target["image_id"].item()),
        "boxes": result["boxes"].detach().cpu().tolist(),
        "scores": result["scores"].detach().cpu().tolist(),
        "labels": [int(label) for label in result["labels"].detach().cpu().tolist()],
    } for target, result in zip(targets, results)]


def _print_async_style_metrics(coco_evaluator, eval_records):
    if coco_evaluator is None or "bbox" not in coco_evaluator.iou_types:
        return

    gathered_records = dist_utils.all_gather(eval_records)
    if not dist_utils.is_main_process():
        return

    image_records = {}
    for rank_records in gathered_records:
        for record in rank_records:
            image_records[record["image_id"]] = record
    if not image_records:
        return

    coco_gt = coco_evaluator.coco_gt
    cat_ids = coco_gt.getCatIds()
    cats = coco_gt.loadCats(cat_ids)
    cat_id_to_dense = {cat_id: idx for idx, cat_id in enumerate(cat_ids)}
    class_names = {cat_id_to_dense[cat["id"]]: cat["name"] for cat in cats}
    stats_all, stats_small, stats_medium, stats_large = [], [], [], []
    sorted_image_ids = sorted(image_records)

    for image_id in sorted_image_ids:
        ann_ids = coco_gt.getAnnIds(imgIds=[image_id])
        gt_rows = []
        for ann in coco_gt.loadAnns(ann_ids):
            if ann.get("iscrowd", 0):
                continue
            category_id = ann.get("category_id")
            if category_id not in cat_id_to_dense:
                continue
            x, y, w, h = ann["bbox"]
            gt_rows.append([float(cat_id_to_dense[category_id]), float(x), float(y), float(x + w), float(y + h)])

        pred_rows = []
        record = image_records[image_id]
        for box, score, label in zip(record["boxes"], record["scores"], record["labels"]):
            if score < _ASYNC_STYLE_SCORE_THRESHOLD or label not in cat_id_to_dense:
                continue
            pred_rows.append([float(box[0]), float(box[1]), float(box[2]), float(box[3]), float(score), float(cat_id_to_dense[label])])

        targets, small_targets, medium_targets, large_targets = _split_by_area(gt_rows, has_score=False)
        predictions, small_predictions, medium_predictions, large_predictions = _split_by_area(pred_rows, has_score=True)
        _append_detection_stats(stats_all, targets, predictions, _ASYNC_STYLE_IOUS)
        _append_detection_stats(stats_small, small_targets, small_predictions, _ASYNC_STYLE_IOUS)
        _append_detection_stats(stats_medium, medium_targets, medium_predictions, _ASYNC_STYLE_IOUS)
        _append_detection_stats(stats_large, large_targets, large_predictions, _ASYNC_STYLE_IOUS)

    from tabulate import tabulate

    all_metrics = _summarize_detection_stats(stats_all, len(class_names))
    small_metrics = _summarize_detection_stats(stats_small, len(class_names))
    medium_metrics = _summarize_detection_stats(stats_medium, len(class_names))
    large_metrics = _summarize_detection_stats(stats_large, len(class_names))
    headers = [
        "classes", "images", "objects", "mean_p", "mean_r", "map25", "map25-70",
        "mean_p_weighted", "mean_r_weighted", "map25-70_weighted",
    ]
    table_rows = []
    for metric_idx, class_idx in enumerate(all_metrics["ap_class"]):
        table_rows.append([
            class_names[int(class_idx)], len(sorted_image_ids), int(all_metrics["nt"][int(class_idx)]),
            f"{all_metrics['p'][metric_idx]:.4f}", f"{all_metrics['r'][metric_idx]:.4f}",
            f"{all_metrics['ap25'][metric_idx]:.4f}", f"{all_metrics['ap'][metric_idx]:.4f}", "", "", "",
        ])

    def add_summary_row(name, metric_dict):
        table_rows.append([
            name, len(sorted_image_ids), int(metric_dict["nt"].sum()), f"{metric_dict['mp']:.4f}",
            f"{metric_dict['mr']:.4f}", f"{metric_dict['map25']:.4f}", f"{metric_dict['map']:.4f}",
            f"{metric_dict['mp_weighted']:.4f}", f"{metric_dict['mr_weighted']:.4f}",
            f"{metric_dict['map_weighted']:.4f}",
        ])

    add_summary_row("All", all_metrics)
    add_summary_row("minSize", small_metrics)
    add_summary_row("mediumSize", medium_metrics)
    add_summary_row("largeSize", large_metrics)
    print(
        f"\n### Async-Style Detection Metrics "
        f"(score>={_ASYNC_STYLE_SCORE_THRESHOLD}, IoU={_ASYNC_STYLE_IOUS[0]:.2f}:{_ASYNC_STYLE_IOUS[-1]:.2f}, "
        f"steps={_ASYNC_STYLE_IOUS.numel()}) ###"
    )
    print(tabulate(table_rows, headers=headers, tablefmt="pretty", disable_numparse=True))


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
    async_style_records = []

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
        if "bbox" in iou_types:
            async_style_records.extend(_collect_async_style_records(targets, results))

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
    _print_async_style_metrics(coco_evaluator, async_style_records)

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

        self.self_lr_scheduler = False
        if args.lrsheduler is not None:
            iter_per_epoch = len(self.train_dataloader)
            warmup_iter = min(args.warmup_iter, 3 * iter_per_epoch)
            stop_epoch = args.no_aug_epoch if args.no_aug_epoch is not None else args.epochs
            flat_epoch = args.flat_epoch if args.flat_epoch is not None else 0
            self.lr_scheduler = FlatCosineLRScheduler(
                self.optimizer,
                args.lr_gamma,
                iter_per_epoch,
                total_epochs=args.epochs,
                warmup_iter=warmup_iter,
                flat_epochs=flat_epoch,
                no_aug_epochs=args.epochs - stop_epoch,
            )
            self.self_lr_scheduler = True

        start_time = time.time()
        start_epoch = self.last_epoch + 1
        scaler = GradScaler(enabled=bool(args.use_amp))

        # best.pth 选择：联合分数 S = Σ w_k × AP_k（检测/姿态两个任务共同决定，
        # 默认 bbox 0.6 / keypoints 0.4，可通过 best_score_weights 配置；
        # 只对本次实际评估到的指标归一化，单任务场景退化为该任务 AP）。
        _default_weights = {"coco_eval_bbox": 0.6, "coco_eval_keypoints": 0.4}
        cfg_weights = getattr(args, "best_score_weights", None) or {}
        best_weights = {k: float(v) for k, v in cfg_weights.items()} or dict(_default_weights)

        def _joint_score(test_stats):
            keys = [k for k in best_weights if k in test_stats and len(test_stats[k])]
            if not keys:
                return None
            w_sum = sum(best_weights[k] for k in keys)
            return sum(best_weights[k] * test_stats[k][0] for k in keys) / w_sum

        best_score = -1.0
        best_score_epoch = -1
        best_metric = {}        # 各指标各自的最优值
        best_metric_epoch = {}  # 各指标最优值所在 epoch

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
                best_metric[k] = test_stats[k][0]
                best_metric_epoch[k] = self.last_epoch
            score = _joint_score(test_stats)
            if score is not None:
                best_score = score
                best_score_epoch = self.last_epoch
            print(f"best_stat: {best_metric}\nbest_epoch: {best_metric_epoch}\n"
                  f"joint_score={best_score:.4f} @ epoch {best_score_epoch}")

        for epoch in range(start_epoch, args.epochs):
            self.train_dataloader.set_epoch(epoch)
            if dist_utils.is_dist_available_and_initialized():
                self.train_dataloader.sampler.set_epoch(epoch)

            train_stats = self.train_one_epoch(epoch, scaler)
            self.last_epoch += 1

            if self.lr_scheduler is not None and not self.self_lr_scheduler:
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
                v = test_stats[k][0]
                if k not in best_metric or v > best_metric[k]:
                    best_metric[k] = v
                    best_metric_epoch[k] = epoch

            # 联合分数（两个任务的 AP 共同决定）更新 best.pth
            score = _joint_score(test_stats)
            if score is not None and score > best_score:
                best_score = score
                best_score_epoch = epoch
                if self.output_dir:
                    dist_utils.save_on_master(self.state_dict(), self.output_dir / "best.pth")

            print(f"best_stat: {best_metric}\nbest_epoch: {best_metric_epoch}\n"
                  f"joint_score={best_score:.4f} @ epoch {best_score_epoch}")

            if self.output_dir:
                checkpoint_paths = [self.output_dir / "last.pth"]
                if (epoch + 1) % args.checkpoint_freq == 0:
                    checkpoint_paths.append(self.output_dir / f"checkpoint{epoch:04}.pth")
                for checkpoint_path in checkpoint_paths:
                    dist_utils.save_on_master(self.state_dict(), checkpoint_path)

            log_stats = {
                **{f"train_{k}": v for k, v in train_stats.items()},
                **{f"test_{k}": v for k, v in test_stats.items()},
                **({"test_joint_score": score} if score is not None else {}),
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

            if self.self_lr_scheduler:
                global_step = epoch * len(self.train_dataloader) + i
                self.lr_scheduler.step(global_step, self.optimizer)
            elif self.lr_warmup_scheduler is not None:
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
