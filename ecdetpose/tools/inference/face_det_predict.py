"""
ECDetPose 人脸检测+关键点 单图推理 Demo

加载多任务 checkpoint，对单张图片推理，将框和关键点绘制在图上并保存到本地。

Usage:
    python ecdetpose/tools/inference/face_det_predict.py \
        --config ecdetpose/configs/ecdetpose/ecdetpose_l_face_detk_multitask_ecdet_matched.yml \
        --resume ecdetpose/output/ecdetpose_l_face_detk_multitask_det_matched/best.pth \
        --input /code/EdgeCrafter/dataset/face_detk/val/images/0_Parade_marchingband_1_122.jpg \
        --output ./result.jpg \
        --det-thresh 0.4 --pose-thresh 0.4
"""

import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

from engine.core import YAMLConfig

# 5 点人脸关键点骨架连接（左眼-右眼-鼻子-左右嘴角）
FACE_SKELETON = [
    (0, 1),   # 左眼 — 右眼
    (0, 2),   # 左眼 — 鼻子
    (1, 2),   # 右眼 — 鼻子
    (2, 3),   # 鼻子 — 左嘴角
    (2, 4),   # 鼻子 — 右嘴角
    (3, 4),   # 左嘴角 — 右嘴角
]

# 5 点关键点名称（用于调试）
KPT_NAMES = ["L_Eye", "R_Eye", "Nose", "L_Mouth", "R_Mouth"]


def _load_multitask_checkpoint(model, path):
    """加载多任务训练保存的 checkpoint（支持 EMA）。"""
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state = (
        checkpoint["ema"]["module"]
        if "ema" in checkpoint and checkpoint["ema"] is not None
        else checkpoint.get("model", checkpoint)
    )
    cur_state = model.state_dict()
    matched = {
        key: value
        for key, value in state.items()
        if key in cur_state and cur_state[key].shape == value.shape
    }
    skipped = [
        key
        for key, value in state.items()
        if key in cur_state and cur_state[key].shape != value.shape
    ]
    missing, unexpected = model.load_state_dict(matched, strict=False)
    print(f"Loaded multitask checkpoint: {path}")
    print(
        f"matched={len(matched)}, skipped_shape_mismatch={len(skipped)}, "
        f"missing={len(missing)}, unexpected={len(unexpected)}"
    )
    if skipped:
        print("Skipped mismatched keys:", skipped[:20])


def build_model(config_path, resume_path, device):
    """构建模型并加载多任务 checkpoint。"""
    cfg = YAMLConfig(config_path)
    if "ViTAdapter" in cfg.yaml_cfg:
        cfg.yaml_cfg["ViTAdapter"]["skip_load_backbone"] = True

    model = cfg.model
    _load_multitask_checkpoint(model, resume_path)

    model = model.deploy().to(device)
    model.eval()

    postprocessor = cfg.postprocessor.deploy().to(device)
    img_size = tuple(cfg.yaml_cfg["eval_spatial_size"])
    print(f"Model built, input size: {img_size}")
    return model, postprocessor, img_size


def _match_det_to_pose(det_boxes, pose_keypoints, distance_threshold=50.0):
    """
    贪心匹配检测框与姿态关键点（基于框中心与关键点中心的欧氏距离）。

    由于模型的两个分支独立输出，检测分支输出边界框、姿态分支输出 5 点关键点，
    需要将二者关联起来。每个检测框通过中心点距离贪心匹配最近的关键点集合。

    Parameters
    ----------
    det_boxes:        np.ndarray (N, 4), xyxy, int
    pose_keypoints:   np.ndarray (M, K, 2), float
    distance_threshold: 超过此距离（像素）不匹配

    Returns
    -------
    matched_pairs:  list of (det_idx, pose_idx) — 已匹配的 (框, 关键点) 对
    unmatched_det:  set of det_idx — 未匹配的检测框（只画框，不画关键点）
    unmatched_pose: set of pose_idx — 未匹配的关键点（直接舍弃，不绘制）
    """
    N = len(det_boxes)
    M = len(pose_keypoints)

    if N == 0 or M == 0:
        return [], set(range(N)), set(range(M))

    # 检测框中心
    det_centers = np.stack(
        [
            (det_boxes[:, 0] + det_boxes[:, 2]) / 2.0,
            (det_boxes[:, 1] + det_boxes[:, 3]) / 2.0,
        ],
        axis=1,
    )  # (N, 2)

    # 关键点中心
    pose_centers = pose_keypoints.mean(axis=1)  # (M, 2)

    # 距离矩阵 (N, M)
    dist = np.linalg.norm(
        det_centers[:, None, :] - pose_centers[None, :, :], axis=2
    )

    matched_pairs = []
    used_pose = set()

    # 按检测框索引顺序贪心匹配
    for i in range(N):
        best_j = -1
        best_d = float("inf")
        for j in range(M):
            if j in used_pose:
                continue
            if dist[i, j] < best_d:
                best_d = dist[i, j]
                best_j = j
        if best_j >= 0 and best_d < distance_threshold:
            matched_pairs.append((i, best_j))
            used_pose.add(best_j)

    unmatched_det = set(range(N)) - {p[0] for p in matched_pairs}
    unmatched_pose = set(range(M)) - used_pose
    return matched_pairs, unmatched_det, unmatched_pose


def draw_results(image: Image.Image,
                 det_boxes, det_scores,
                 pose_keypoints, pose_scores,
                 matched_pairs, unmatched_det):
    """
    将检测框和关联的关键点绘制到 numpy 图像上。

    关联策略：
    - 已匹配的 (框, 关键点) 对：画框 + 关键点 + 骨架连线
    - 未匹配的检测框：只画框，不画关键点
    - 未匹配的关键点：直接舍弃，不绘制
    """
    im_np = np.array(image, copy=True)  # RGB
    h, w = im_np.shape[:2]

    # 根据图像尺寸自适应线宽/字号
    base = max(1, min(h, w)) / 640.0
    font_scale = max(0.7, 0.8 * base)
    text_thickness = max(2, int(round(1.5 * base)))
    box_thickness = max(2, int(round(2.0 * base)))
    point_radius = max(2, int(round(3.0 * base)))
    line_thickness = max(2, int(round(2.0 * base)))

    kpt_colors = [
        (0, 255, 0),    # 左眼 - 绿
        (255, 0, 0),    # 右眼 - 蓝
        (0, 255, 255),  # 鼻子 - 黄
        (255, 0, 255),  # 左嘴角 - 紫
        (0, 140, 255),  # 右嘴角 - 橙
    ]

    # --- 绘制已匹配的 (框 + 关键点) ---
    for det_idx, pose_idx in matched_pairs:
        box = det_boxes[det_idx]
        d_score = det_scores[det_idx]
        kpts = pose_keypoints[pose_idx]
        p_score = pose_scores[pose_idx]

        # 框
        x1, y1, x2, y2 = box
        x1, y1 = max(0, int(x1)), max(0, int(y1))
        x2, y2 = min(w - 1, int(x2)), min(h - 1, int(y2))
        box_color = (0, 180, 255)  # 橙色
        cv2.rectangle(im_np, (x1, y1), (x2, y2), box_color, box_thickness)
        # text = f"d:{d_score:.2f} p:{p_score:.2f}"
        # cv2.putText(
        #     im_np, text, (x1, max(18, y1 - 5)),
        #     cv2.FONT_HERSHEY_SIMPLEX, font_scale, box_color, text_thickness, cv2.LINE_AA,
        # )

        # 关键点 + 骨架
        kpts_i = kpts.astype(np.int32)
        for idx, (x, y) in enumerate(kpts_i):
            color = kpt_colors[idx % len(kpt_colors)]
            cv2.circle(im_np, (int(x), int(y)), point_radius, color, -1)

        # for a, b in FACE_SKELETON:
        #     if a < len(kpts_i) and b < len(kpts_i):
        #         cv2.line(
        #             im_np,
        #             tuple(kpts_i[a]),
        #             tuple(kpts_i[b]),
        #             (255, 128, 0),  # 蓝色骨架
        #             line_thickness,
        #         )

    # --- 绘制未匹配的检测框（只画框） ---
    for det_idx in unmatched_det:
        box = det_boxes[det_idx]
        d_score = det_scores[det_idx]

        x1, y1, x2, y2 = box
        x1, y1 = max(0, int(x1)), max(0, int(y1))
        x2, y2 = min(w - 1, int(x2)), min(h - 1, int(y2))
        box_color = (0, 256, 0)  # 绿色（表示未匹配）
        cv2.rectangle(im_np, (x1, y1), (x2, y2), box_color, box_thickness)
        # cv2.putText(
        #     im_np, f"d:{d_score:.2f} (no kpt)", (x1, max(18, y1 - 5)),
        #     cv2.FONT_HERSHEY_SIMPLEX, font_scale, box_color, text_thickness, cv2.LINE_AA,
        # )

    return im_np


def main():
    parser = argparse.ArgumentParser(description="ECDetPose 人脸检测+关键点 单图推理 Demo")
    parser.add_argument(
        "-c", "--config",
        default=os.path.join(
            os.path.dirname(__file__),
            "../../configs/ecdetpose/ecdetpose_l_face_detk_multitask_ecdet_matched.yml",
        ),
        help="模型配置文件路径",
    )
    parser.add_argument(
        "--resume",
        default=os.path.join(
            os.path.dirname(__file__),
            "../../output/ecdetpose_l_face_detk_multitask_det_matched/best.pth",
        ),
        help="多任务 checkpoint 路径",
    )
    parser.add_argument(
        "-i", "--input", type=str, required=True,
        help="输入图片路径",
    )
    parser.add_argument(
        "-o", "--output", type=str, default=None,
        help="输出图片路径（默认：输入文件名_detpose.jpg）",
    )
    parser.add_argument(
        "--det-thresh", type=float, default=0.25,
        help="检测置信度阈值",
    )
    parser.add_argument(
        "--pose-thresh", type=float, default=0.25,
        help="姿态置信度阈值",
    )
    parser.add_argument(
        "--device", type=str, default="cuda:0",
        help="推理设备 (cpu / cuda:0)",
    )
    args = parser.parse_args()

    # --- 路径校验 ---
    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(f"输入图片不存在: {input_path}")

    output_path = Path(args.output) if args.output else input_path.with_stem(f"{input_path.stem}_detpose")
    config_path = Path(args.config).resolve()
    resume_path = Path(args.resume).resolve()

    if not config_path.exists():
        raise FileNotFoundError(f"配置文件不存在: {config_path}")
    if not resume_path.exists():
        raise FileNotFoundError(f"模型文件不存在: {resume_path}")

    print(f"Config:     {config_path}")
    print(f"Checkpoint: {resume_path}")
    print(f"Input:      {input_path}")
    print(f"Output:     {output_path}")

    # --- 构建模型 ---
    device = torch.device(args.device)
    model, postprocessor, img_size = build_model(str(config_path), str(resume_path), device)

    # --- 加载图片 ---
    image = Image.open(input_path).convert("RGB")
    orig_w, orig_h = image.size
    print(f"Image size: {orig_w} x {orig_h}")

    # --- 推理 ---
    transforms = T.Compose([
        T.Resize(img_size),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    with torch.no_grad():
        orig_sizes = torch.tensor([[orig_w, orig_h]], device=device, dtype=torch.int64)
        tensor = transforms(image).unsqueeze(0).to(device)

        raw_outputs = model(tensor)
        outputs = postprocessor(raw_outputs, orig_sizes)

        # 检测分支
        det_labels, det_boxes, det_scores = outputs["det"]
        det_keep = det_scores[0] > args.det_thresh
        det_boxes_np = det_boxes[0][det_keep].detach().cpu().numpy().astype(int)
        det_scores_np = det_scores[0][det_keep].detach().cpu().numpy()

        # 姿态分支
        pose_scores, pose_labels, pose_keypoints = outputs["pose"]
        pose_keep = pose_scores[0] > args.pose_thresh
        pose_keypoints_np = pose_keypoints[0][pose_keep].detach().cpu().numpy()
        pose_scores_np = pose_scores[0][pose_keep].detach().cpu().numpy()

    print(f"Detections:  {len(det_boxes_np)} boxes")
    for i, (box, score) in enumerate(zip(det_boxes_np, det_scores_np)):
        print(f"  [{i}] box={box.tolist()}, score={score:.4f}")

    print(f"Keypoints:   {len(pose_keypoints_np)} sets")
    for i, (kpts, score) in enumerate(zip(pose_keypoints_np, pose_scores_np)):
        print(f"  [{i}] score={score:.4f}, kpts=")
        for j, (x, y) in enumerate(kpts):
            print(f"       {KPT_NAMES[j]}: ({int(x)}, {int(y)})")

    # --- 匹配检测框与关键点 ---
    matched_pairs, unmatched_det, unmatched_pose = _match_det_to_pose(
        det_boxes_np, pose_keypoints_np
    )
    print(f"\nMatching: {len(matched_pairs)} matched, "
          f"{len(unmatched_det)} unmatched det, "
          f"{len(unmatched_pose)} unmatched pose (discarded)")
    for det_idx, pose_idx in matched_pairs:
        print(f"  det[{det_idx}] <-> pose[{pose_idx}]")

    # --- 绘制 ---
    out_np = draw_results(image, det_boxes_np, det_scores_np,
                          pose_keypoints_np, pose_scores_np,
                          matched_pairs, unmatched_det)

    # --- 保存 ---
    Image.fromarray(out_np).save(output_path, quality=95, subsampling=0)
    print(f"\nSaved to {output_path}")


if __name__ == "__main__":
    main()
