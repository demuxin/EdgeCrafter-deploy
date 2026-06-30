"""
EdgeCrafter: Compact ViTs for Edge Dense Prediction via Task-Specialized Distillation
Copyright (c) 2026 The EdgeCrafter Authors. All Rights Reserved.
---------------------------------------------------------------------------------
Modified from DETR (https://github.com/facebookresearch/detr/blob/main/engine.py)
Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.
"""


import numpy as np
import math
import sys
from typing import Iterable

import torch
from torch.cuda.amp.grad_scaler import GradScaler
from torch.utils.tensorboard import SummaryWriter

from ..data import CocoEvaluator
from ..misc import MetricLogger, SmoothedValue, dist_utils
from ..optim import ModelEMA


_ASYNC_STYLE_IOUS = torch.linspace(0.25, 0.7, 10)
_ASYNC_STYLE_SCORE_THRESHOLD = 0.25
_SMALL_OBJECT_AREA = 30 ** 2
_MEDIUM_OBJECT_AREA = 100 ** 2
_INFERENCE_WARMUP_BATCHES = 5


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
    if hasattr(np, 'trapezoid'):
        return np.trapezoid(np.interp(x, mrec, mpre), x)
    return np.trapz(np.interp(x, mrec, mpre), x)


def _summarize_detection_stats(stats, num_classes, eps=1e-16):
    if not stats:
        empty = np.zeros(0, dtype=np.float32)
        empty_i = np.zeros(0, dtype=np.int32)
        return {
            'mp': 0.0,
            'mr': 0.0,
            'map25': 0.0,
            'map': 0.0,
            'mp_weighted': 0.0,
            'mr_weighted': 0.0,
            'map_weighted': 0.0,
            'nt': np.zeros(num_classes, dtype=np.int64),
            'p': empty,
            'r': empty,
            'ap25': empty,
            'ap': empty,
            'ap_class': empty_i,
        }

    stats = [np.concatenate(x, 0) for x in zip(*stats)]
    if len(stats) == 0 or not stats[0].any():
        nt = np.bincount(stats[3].astype(np.int64), minlength=num_classes) if len(stats) == 4 and len(stats[3]) else np.zeros(num_classes, dtype=np.int64)
        return {
            'mp': 0.0,
            'mr': 0.0,
            'map25': 0.0,
            'map': 0.0,
            'mp_weighted': 0.0,
            'mr_weighted': 0.0,
            'map_weighted': 0.0,
            'nt': nt,
            'p': np.zeros(0, dtype=np.float32),
            'r': np.zeros(0, dtype=np.float32),
            'ap25': np.zeros(0, dtype=np.float32),
            'ap': np.zeros(0, dtype=np.float32),
            'ap_class': np.zeros(0, dtype=np.int32),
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
        'mp': float(per_class_p.mean()) if len(per_class_p) else 0.0,
        'mr': float(per_class_r.mean()) if len(per_class_r) else 0.0,
        'map25': float(per_class_ap25.mean()) if len(per_class_ap25) else 0.0,
        'map': float(per_class_ap.mean()) if len(per_class_ap) else 0.0,
        'mp_weighted': float((per_class_p * counts).sum() / counts.sum()) if counts.sum() else 0.0,
        'mr_weighted': float((per_class_r * counts).sum() / counts.sum()) if counts.sum() else 0.0,
        'map_weighted': float((per_class_ap * counts).sum() / counts.sum()) if counts.sum() else 0.0,
        'nt': full_nt,
        'p': per_class_p,
        'r': per_class_r,
        'ap25': per_class_ap25,
        'ap': per_class_ap,
        'ap_class': unique_classes.astype(np.int32),
    }


def _collect_async_style_records(targets, results):
    records = []
    for target, result in zip(targets, results):
        records.append({
            'image_id': int(target['image_id'].item()),
            'boxes': result['boxes'].detach().cpu().tolist(),
            'scores': result['scores'].detach().cpu().tolist(),
            'labels': [int(label) for label in result['labels'].detach().cpu().tolist()],
        })
    return records


def _print_async_style_metrics(coco_evaluator, eval_records):
    if coco_evaluator is None or 'bbox' not in coco_evaluator.iou_types:
        return

    gathered_records = dist_utils.all_gather(eval_records)
    if not dist_utils.is_main_process():
        return

    image_records = {}
    for rank_records in gathered_records:
        for record in rank_records:
            image_records[record['image_id']] = record

    if not image_records:
        return

    coco_gt = coco_evaluator.coco_gt
    cat_ids = coco_gt.getCatIds()
    cats = coco_gt.loadCats(cat_ids)
    cat_id_to_dense = {cat_id: idx for idx, cat_id in enumerate(cat_ids)}
    class_names = {cat_id_to_dense[cat['id']]: cat['name'] for cat in cats}
    iouv = _ASYNC_STYLE_IOUS

    stats_all, stats_small, stats_medium, stats_large = [], [], [], []
    sorted_image_ids = sorted(image_records)

    for image_id in sorted_image_ids:
        ann_ids = coco_gt.getAnnIds(imgIds=[image_id])
        gt_rows = []
        for ann in coco_gt.loadAnns(ann_ids):
            if ann.get('iscrowd', 0):
                continue
            category_id = ann.get('category_id')
            if category_id not in cat_id_to_dense:
                continue
            x, y, w, h = ann['bbox']
            gt_rows.append([
                float(cat_id_to_dense[category_id]),
                float(x),
                float(y),
                float(x + w),
                float(y + h),
            ])

        pred_rows = []
        record = image_records[image_id]
        for box, score, label in zip(record['boxes'], record['scores'], record['labels']):
            if score < _ASYNC_STYLE_SCORE_THRESHOLD or label not in cat_id_to_dense:
                continue
            pred_rows.append([
                float(box[0]),
                float(box[1]),
                float(box[2]),
                float(box[3]),
                float(score),
                float(cat_id_to_dense[label]),
            ])

        targets, small_targets, medium_targets, large_targets = _split_by_area(gt_rows, has_score=False)
        predictions, small_predictions, medium_predictions, large_predictions = _split_by_area(pred_rows, has_score=True)

        stats_all = _append_detection_stats(stats_all, targets, predictions, iouv)
        stats_small = _append_detection_stats(stats_small, small_targets, small_predictions, iouv)
        stats_medium = _append_detection_stats(stats_medium, medium_targets, medium_predictions, iouv)
        stats_large = _append_detection_stats(stats_large, large_targets, large_predictions, iouv)

    from tabulate import tabulate

    all_metrics = _summarize_detection_stats(stats_all, len(class_names))
    small_metrics = _summarize_detection_stats(stats_small, len(class_names))
    medium_metrics = _summarize_detection_stats(stats_medium, len(class_names))
    large_metrics = _summarize_detection_stats(stats_large, len(class_names))

    headers = [
        'classes', 'images', 'objects', 'mean_p', 'mean_r',
        'map25', 'map25-70', 'mean_p_weighted', 'mean_r_weighted', 'map25-70_weighted'
    ]
    table_rows = []

    for metric_idx, class_idx in enumerate(all_metrics['ap_class']):
        table_rows.append([
            class_names[int(class_idx)],
            len(sorted_image_ids),
            int(all_metrics['nt'][int(class_idx)]),
            f"{all_metrics['p'][metric_idx]:.4f}",
            f"{all_metrics['r'][metric_idx]:.4f}",
            f"{all_metrics['ap25'][metric_idx]:.4f}",
            f"{all_metrics['ap'][metric_idx]:.4f}",
            '',
            '',
            '',
        ])

    def add_summary_row(name, metric_dict):
        table_rows.append([
            name,
            len(sorted_image_ids),
            int(metric_dict['nt'].sum()),
            f"{metric_dict['mp']:.4f}",
            f"{metric_dict['mr']:.4f}",
            f"{metric_dict['map25']:.4f}",
            f"{metric_dict['map']:.4f}",
            f"{metric_dict['mp_weighted']:.4f}",
            f"{metric_dict['mr_weighted']:.4f}",
            f"{metric_dict['map_weighted']:.4f}",
        ])

    add_summary_row('All', all_metrics)
    add_summary_row('minSize', small_metrics)
    add_summary_row('mediumSize', medium_metrics)
    add_summary_row('largeSize', large_metrics)

    print(
        f"\n### Async-Style Detection Metrics "
        f"(score>={_ASYNC_STYLE_SCORE_THRESHOLD}, IoU={iouv[0]:.2f}:{iouv[-1]:.2f}, steps={iouv.numel()}) ###"
    )
    print(tabulate(table_rows, headers=headers, tablefmt='pretty', disable_numparse=True))


def train_one_epoch(self_lr_scheduler, lr_scheduler, model: torch.nn.Module, criterion: torch.nn.Module,
                    data_loader: Iterable, optimizer: torch.optim.Optimizer,
                    device: torch.device, epoch: int, max_norm: float = 0, **kwargs):
    model.train()
    criterion.train()
    metric_logger = MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', SmoothedValue(window_size=1, fmt='{value:.6f}'))
    header = 'Epoch: [{}]'.format(epoch)

    print_freq = kwargs.get('print_freq', 10)
    writer :SummaryWriter = kwargs.get('writer', None)

    ema :ModelEMA = kwargs.get('ema', None)
    scaler :GradScaler = kwargs.get('scaler', None)
    lr_warmup_scheduler = kwargs.get('lr_warmup_scheduler', None)

    cur_iters = epoch * len(data_loader)

    for i, (samples, targets) in enumerate(metric_logger.log_every(data_loader, print_freq, header)):
        samples = samples.to(device)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        global_step = epoch * len(data_loader) + i
        metas = dict(epoch=epoch, step=i, global_step=global_step, epoch_step=len(data_loader))

        if scaler is not None:
            with torch.autocast(device_type=str(device), cache_enabled=True):
                outputs = model(samples, targets=targets)

            if torch.isnan(outputs['pred_boxes']).any() or torch.isinf(outputs['pred_boxes']).any():
                print(outputs['pred_boxes'])
                state = model.state_dict()
                new_state = {}
                for key, value in model.state_dict().items():
                    # Replace 'module' with 'model' in each key
                    new_key = key.replace('module.', '')
                    # Add the updated key-value pair to the state dictionary
                    state[new_key] = value
                new_state['model'] = state
                dist_utils.save_on_master(new_state, "./NaN.pth")

            with torch.autocast(device_type=str(device), enabled=False):
                loss_dict = criterion(outputs, targets, **metas)

            loss = sum(loss_dict.values())
            scaler.scale(loss).backward()

            if max_norm > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)

            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

        else:
            outputs = model(samples, targets=targets)
            loss_dict = criterion(outputs, targets, **metas)

            loss : torch.Tensor = sum(loss_dict.values())
            optimizer.zero_grad()
            loss.backward()

            if max_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)

            optimizer.step()

        # ema
        if ema is not None:
            ema.update(model)

        if self_lr_scheduler:
            optimizer = lr_scheduler.step(cur_iters + i, optimizer)
        else:
            if lr_warmup_scheduler is not None:
                lr_warmup_scheduler.step()

        loss_dict_reduced = dist_utils.reduce_dict(loss_dict)
        loss_value = sum(loss_dict_reduced.values())

        if not math.isfinite(loss_value):
            print("Loss is {}, stopping training".format(loss_value))
            print(loss_dict_reduced)
            sys.exit(1)

        metric_logger.update(loss=loss_value, **loss_dict_reduced)
        metric_logger.update(lr=optimizer.param_groups[0]["lr"])

        if writer and dist_utils.is_main_process() and global_step % 10 == 0:
            writer.add_scalar('Loss/total', loss_value.item(), global_step)
            for j, pg in enumerate(optimizer.param_groups):
                writer.add_scalar(f'Lr/pg_{j}', pg['lr'], global_step)
            for k, v in loss_dict_reduced.items():
                writer.add_scalar(f'Loss/{k}', v.item(), global_step)

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


@torch.no_grad()
def evaluate(model: torch.nn.Module, criterion: torch.nn.Module, postprocessor, data_loader, coco_evaluator: CocoEvaluator, device):
    model.eval()
    criterion.eval()
    coco_evaluator.cleanup()

    metric_logger = MetricLogger(delimiter="  ")
    async_style_records = []
    preprocess_time_total = 0.0
    forward_time_total = 0.0
    post_time_total = 0.0
    end_to_end_time_total = 0.0
    num_images_total = 0
    num_batches_total = 0
    warmup_batches_skipped = 0
    # metric_logger.add_meter('class_error', SmoothedValue(window_size=1, fmt='{value:.2f}'))
    header = 'Test:'

    # iou_types = tuple(k for k in ('segm', 'bbox') if k in postprocessor.keys())
    iou_types = coco_evaluator.iou_types
    # coco_evaluator = CocoEvaluator(base_ds, iou_types)
    # coco_evaluator.coco_eval[iou_types[0]].params.iouThrs = [0, 0.1, 0.5, 0.75]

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
        post_end_time = dist_utils.sync_time()

        preprocess_time = preprocess_end_time - preprocess_start_time
        forward_time = forward_end_time - preprocess_end_time
        post_time = post_end_time - forward_end_time
        end_to_end_time = post_end_time - preprocess_start_time

        if warmup_batches_skipped < _INFERENCE_WARMUP_BATCHES:
            warmup_batches_skipped += 1
        else:
            if 'preprocess_ms_per_img' not in metric_logger.meters:
                metric_logger.add_meter('preprocess_ms_per_img', SmoothedValue(window_size=1, fmt='{global_avg:.2f}'))
                metric_logger.add_meter('forward_ms_per_img', SmoothedValue(window_size=1, fmt='{global_avg:.2f}'))
                metric_logger.add_meter('postprocess_ms_per_img', SmoothedValue(window_size=1, fmt='{global_avg:.2f}'))
                metric_logger.add_meter('end_to_end_ms_per_img', SmoothedValue(window_size=1, fmt='{global_avg:.2f}'))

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

        # if 'segm' in postprocessor.keys():
        #     target_sizes = torch.stack([t["size"] for t in targets], dim=0)
        #     results = postprocessor['segm'](results, outputs, orig_target_sizes, target_sizes)

        res = {target['image_id'].item(): output for target, output in zip(targets, results)}
        async_style_records.extend(_collect_async_style_records(targets, results))
        if coco_evaluator is not None:
            coco_evaluator.update(res)

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    if coco_evaluator is not None:
        coco_evaluator.synchronize_between_processes()

    # accumulate predictions from all images
    gathered_inference = dist_utils.all_gather({
        'rank': dist_utils.get_rank(),
        'preprocess_time_total': preprocess_time_total,
        'forward_time_total': forward_time_total,
        'post_time_total': post_time_total,
        'end_to_end_time_total': end_to_end_time_total,
        'num_images_total': num_images_total,
        'num_batches_total': num_batches_total,
        'warmup_batches_skipped': warmup_batches_skipped,
    })

    if dist_utils.is_main_process():
        gathered_inference = sorted(gathered_inference, key=lambda item: item['rank'])

        print('\n### Per-GPU Inference Timing ###')
        for item in gathered_inference:
            rank = item['rank']
            timed_images = item['num_images_total']
            timed_batches = item['num_batches_total']
            warmup_batches = item['warmup_batches_skipped']

            print(f'rank {rank}: warmup_batches_skipped={warmup_batches} (per-rank limit: {_INFERENCE_WARMUP_BATCHES})')
            if timed_images > 0:
                preprocess_ms = item['preprocess_time_total'] * 1000.0 / timed_images
                forward_ms = item['forward_time_total'] * 1000.0 / timed_images
                post_ms = item['post_time_total'] * 1000.0 / timed_images
                end_to_end_ms = item['end_to_end_time_total'] * 1000.0 / timed_images
                fps = timed_images / item['end_to_end_time_total'] if item['end_to_end_time_total'] > 0 else 0.0

                print(f'  images: {timed_images}, timed_batches: {timed_batches}')
                print(f'  preprocess: {preprocess_ms:.3f} ms/image')
                print(f'  forward: {forward_ms:.3f} ms/image')
                print(f'  postprocess: {post_ms:.3f} ms/image')
                print(f'  end-to-end: {end_to_end_ms:.3f} ms/image, {fps:.3f} FPS')
            else:
                print('  No batches remained after warmup; timing metrics were not computed.')

        total_images = sum(item['num_images_total'] for item in gathered_inference)
        total_batches = sum(item['num_batches_total'] for item in gathered_inference)
        total_preprocess_time = sum(item['preprocess_time_total'] for item in gathered_inference)
        total_forward_time = sum(item['forward_time_total'] for item in gathered_inference)
        total_post_time = sum(item['post_time_total'] for item in gathered_inference)
        total_end_to_end_time = sum(item['end_to_end_time_total'] for item in gathered_inference)
        total_warmup_batches = sum(item['warmup_batches_skipped'] for item in gathered_inference)

        print('\n### Global Inference Timing ###')
        print(f'warmup_batches_skipped: {total_warmup_batches} (sum over ranks)')
        if total_images > 0:
            mean_preprocess_ms = total_preprocess_time * 1000.0 / total_images
            mean_forward_ms = total_forward_time * 1000.0 / total_images
            mean_post_ms = total_post_time * 1000.0 / total_images
            mean_end_to_end_ms = total_end_to_end_time * 1000.0 / total_images
            fps = total_images / total_end_to_end_time if total_end_to_end_time > 0 else 0.0

            print(f'images: {total_images}, timed_batches: {total_batches}')
            print(f'preprocess: {mean_preprocess_ms:.3f} ms/image')
            print(f'forward: {mean_forward_ms:.3f} ms/image')
            print(f'postprocess: {mean_post_ms:.3f} ms/image')
            print(f'end-to-end: {mean_end_to_end_ms:.3f} ms/image, {fps:.3f} FPS')
        else:
            print('No batches remained after warmup; timing metrics were not computed.')

    if coco_evaluator is not None:
        coco_evaluator.accumulate()
        coco_evaluator.summarize()
        _print_async_style_metrics(coco_evaluator, async_style_records)

    stats = {}
    # stats = {k: meter.global_avg for k, meter in metric_logger.meters.items()}
    if coco_evaluator.labels is not None:
        
        import numpy as np
        from tabulate import tabulate
        
        res_per_type = {}
        headers = ['class']

        for iou_type in coco_evaluator.iou_types:
            if iou_type not in coco_evaluator.coco_eval:
                continue
            
            precisions = coco_evaluator.coco_eval[iou_type].eval['precision']
            ap = np.mean(precisions[..., 0, -1], axis=(0, 1)) * 100
            ap_50 = np.mean(precisions[0, :, :, 0, -1], axis=0) * 100
            
            prefix = 'bbox' if iou_type == 'bbox' else 'segm'
            headers.extend([f'{prefix}-AP', f'{prefix}-AP50'])
            res_per_type[iou_type] = (ap, ap_50)

        # Construct rows by merging metrics for each class
        table_data = []
        for k, name in enumerate(coco_evaluator.labels):
            row = [name]
            for iou_type in coco_evaluator.iou_types:
                if iou_type in res_per_type:
                    ap, ap_50 = res_per_type[iou_type]
                    row.extend([f'{ap[k]:.2f}', f'{ap_50[k]:.2f}'])
            table_data.append(row)

        print(f"\n### Class-wise Evaluation Metrics ###")
        print(tabulate(table_data, headers=headers, tablefmt='pretty'))
        
    
    if coco_evaluator is not None:
        if 'segm' in iou_types:
            stats['coco_eval_mask'] = coco_evaluator.coco_eval['segm'].stats.tolist()
        elif 'bbox' in iou_types:
            stats['coco_eval_bbox'] = coco_evaluator.coco_eval['bbox'].stats.tolist()

    return stats, coco_evaluator
