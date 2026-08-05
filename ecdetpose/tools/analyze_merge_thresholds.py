"""
分析图内几何关联的阈值设置（merge_iou_thresh / merge_det_thresh）。

核心思想：
  1. merge_iou_thresh ← 验证集上"GT 关键点包围盒 vs GT 人体框"IoU 分布的低分位
     （正确匹配的天然 IoU 分布；阈值应低于该分布的主体，避免丢弃正确匹配）
  2. merge_det_thresh ← 下游 conf 过滤阈值（给不通过下游过滤的框挂关键点是浪费）

可靠性说明（重要）：
  - 脚本给出的是【GT 可见点包围盒】的分布，而图内关联用的是【模型预测全点】
    包围盒（不可见点会被模型"乱猜"，撑大/偏移包围盒）→ 实际关联 IoU 更低更散，
    建议取 p10 附近甚至略低（0.40~0.45），而非 p25。
  - 被跳过样本（可见点过少）是小目标/遮挡/极端姿态——关联最难的样本，
    默认 vis ≥ 1 即纳入，并与 vis ≥ 3 的分布对比观察偏差方向。

用法：
  python tools/analyze_merge_thresholds.py \
      --ann /code/EdgeCrafter/dataset/body_pose/annotations_multitask/instances_val.json
"""

import argparse
import json

import numpy as np


def box_iou(box1, box2):
    """box1/box2: [x1, y1, x2, y2]"""
    inter_x1 = max(box1[0], box2[0])
    inter_y1 = max(box1[1], box2[1])
    inter_x2 = min(box1[2], box2[2])
    inter_y2 = min(box1[3], box2[3])
    inter = max(0.0, inter_x2 - inter_x1) * max(0.0, inter_y2 - inter_y1)
    area1 = max(0.0, box1[2] - box1[0]) * max(0.0, box1[3] - box1[1])
    area2 = max(0.0, box2[2] - box2[0]) * max(0.0, box2[3] - box2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0.0


def collect_ious(data, min_vis):
    ious = []
    n_skipped = 0
    for ann in data["annotations"]:
        kp = np.array(ann["keypoints"]).reshape(-1, 3)
        vis = kp[:, 2] > 0
        if vis.sum() < min_vis:  # 可见关键点太少，包围盒不可靠
            n_skipped += 1
            continue
        kpt_box = [kp[vis, 0].min(), kp[vis, 1].min(), kp[vis, 0].max(), kp[vis, 1].max()]
        x, y, w, h = ann["bbox"]
        gt_box = [x, y, x + w, y + h]
        ious.append(box_iou(kpt_box, gt_box))
    return np.array(ious), n_skipped


def report(name, ious, n_skipped, total):
    print(f"\n[{name}] 样本数: {len(ious)}（跳过 {n_skipped}/{total}）")
    if len(ious) == 0:
        return
    for q in [5, 10, 25, 50, 75, 90]:
        print(f"  p{q:>2} = {np.percentile(ious, q):.3f}")


def main(args):
    with open(args.ann) as f:
        data = json.load(f)
    total = len(data["annotations"])

    # 分布 A：宽松跳过（vis ≥ 1）—— 全量代表性，含小目标/遮挡样本
    ious_a, skip_a = collect_ious(data, min_vis=max(1, args.min_vis))
    report(f"vis ≥ {max(1, args.min_vis)}（推荐参考）", ious_a, skip_a, total)

    # 分布 B：严格跳过（vis ≥ 3）—— 与旧版对比，观察选择偏差方向
    ious_b, skip_b = collect_ious(data, min_vis=3)
    report("vis ≥ 3（严格）", ious_b, skip_b, total)

    if len(ious_a) and len(ious_b):
        d = np.percentile(ious_b, 10) - np.percentile(ious_a, 10)
        print(f"\nvis≥3 与 vis≥1 的 p10 差: {d:+.3f}"
              f"（{'严格组更高 → 跳过样本确实拉低分布' if d > 0 else '两组接近 → 选择偏差小'}）")

    if len(ious_a):
        p10, p25 = np.percentile(ious_a, 10), np.percentile(ious_a, 25)
        print(f"\n建议 merge_iou_thresh ≈ {p10:.2f} ~ {p25:.2f}")
        print("注意：模型预测全点包围盒 > GT 可见点包围盒（不可见点被乱猜），")
        print("实际关联 IoU 更低更散 → 建议取下限附近（如 0.40），并做验收抽查。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="分析几何关联阈值")
    parser.add_argument("--ann", type=str, required=True, help="验证集标注 JSON (COCO keypoints 格式)")
    parser.add_argument("--min-vis", type=int, default=1, help="最小可见关键点数（默认 1，纳入遮挡/小目标样本）")
    main(parser.parse_args())
