"""
ECDetPose 人脸检测+关键点 推理与评测脚本

加载多任务（detection + keypoint）checkpoint，遍历数据集目录进行推理，
生成与 map_predict.py 兼容的预测 txt 文件，供后续评测使用。

输出格式（每行一个目标）：
    cls xmin ymin xmax ymax conf kpt1_x kpt1_y kpt1_vis ... kpt5_x kpt5_y kpt5_vis

检测框与关键点关联策略：
    由于模型的两个分支独立输出，脚本使用贪心中心距离匹配。
    检测分支输出边界框，姿态分支输出 5 点关键点，二者独立。
    每个检测框通过中心点距离贪心匹配最近的关键点集合（阈值内，距离 < 50px）。
    未匹配的检测框不写关键点，未匹配的关键点直接舍弃。

Usage:
    python ecdetpose/tools/inference/face_detk_map_predict.py \
        --resume ecdetpose/output/ecdetpose_l_face_detk_multitask_det_matched/best.pth \
        -d /code/EdgeCrafter/dataset/face_detk/val \
        -p ./predict_results/ecdetpose_face_detk_txt \
        --det-thresh 0.4 --pose-thresh 0.4
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from tqdm import tqdm

# 确保能 import engine 模块
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

from engine.core import YAMLConfig

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".gif"}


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
    """构建模型并加载多任务 checkpoint，返回 deploy 模式下的模型与后处理。"""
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


class FaceDetKInferencer:
    """人脸检测+关键点推理器。"""

    def __init__(self, model, postprocessor, device, img_size, det_thresh, pose_thresh):
        self.model = model
        self.postprocessor = postprocessor
        self.device = device
        self.det_thresh = det_thresh
        self.pose_thresh = pose_thresh
        self.transforms = T.Compose(
            [
                T.Resize(img_size),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

    @torch.no_grad()
    def infer(self, image: Image.Image):
        """
        对单张 PIL 图像推理。

        Returns
        -------
        det_boxes:      np.ndarray (N, 4), xyxy 格式，原图坐标，int
        det_scores:     np.ndarray (N,),   float
        pose_keypoints: np.ndarray (M, num_body_points, 2), 原图坐标，float
        pose_scores:    np.ndarray (M,),   float
        """
        orig_w, orig_h = image.size
        orig_sizes = torch.tensor([[orig_w, orig_h]], device=self.device, dtype=torch.int64)
        tensor = self.transforms(image).unsqueeze(0).to(self.device)

        raw_outputs = self.model(tensor)
        outputs = self.postprocessor(raw_outputs, orig_sizes)

        # 检测分支: (labels, boxes, scores) — deploy 模式下直接返回 tensor
        det_labels, det_boxes, det_scores = outputs["det"]
        det_keep = det_scores[0] > self.det_thresh
        det_boxes_np = det_boxes[0][det_keep].detach().cpu().numpy().astype(int)
        det_scores_np = det_scores[0][det_keep].detach().cpu().numpy()

        # 姿态分支: (scores, labels, keypoints)
        # deploy 模式下 keypoints shape: (B, num_select, num_body_points, 2)
        pose_scores, pose_labels, pose_keypoints = outputs["pose"]
        pose_keep = pose_scores[0] > self.pose_thresh
        pose_keypoints_np = pose_keypoints[0][pose_keep].detach().cpu().numpy()
        pose_scores_np = pose_scores[0][pose_keep].detach().cpu().numpy()

        return det_boxes_np, det_scores_np, pose_keypoints_np, pose_scores_np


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
    unmatched_det:  set of det_idx — 未匹配的检测框（只写框，不写关键点）
    unmatched_pose: set of pose_idx — 未匹配的关键点（直接舍弃，不写入）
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


def write_results(txt_path, det_boxes, det_scores, pose_keypoints, pose_scores):
    """
    将检测+关键点结果写入 txt 文件。

    关联策略：
    - 已匹配的 (框, 关键点) 对：写完整的框 + 关键点
    - 未匹配的检测框：只写框，不写关键点
    - 未匹配的关键点：直接舍弃

    每行格式:
        cls xmin ymin xmax ymax conf [kpt1_x kpt1_y kpt1_vis ... kpt5_x kpt5_y kpt5_vis]
    """
    matched_pairs, unmatched_det, unmatched_pose = _match_det_to_pose(
        det_boxes, pose_keypoints
    )

    lines = []

    # --- 已匹配的检测框 + 关键点 ---
    for det_idx, pose_idx in matched_pairs:
        box = det_boxes[det_idx]
        d_score = det_scores[det_idx]
        kpts = pose_keypoints[pose_idx]

        xmin, ymin, xmax, ymax = box
        line = f"0 {xmin} {ymin} {xmax} {ymax} {d_score:.06f}"
        for k in kpts:
            kx, ky = int(round(k[0])), int(round(k[1]))
            line += f" {kx} {ky} {1.0:.06f}"
        lines.append(line)

    # --- 未匹配的检测框（不写关键点） ---
    for det_idx in unmatched_det:
        box = det_boxes[det_idx]
        d_score = det_scores[det_idx]
        xmin, ymin, xmax, ymax = box
        line = f"0 {xmin} {ymin} {xmax} {ymax} {d_score:.06f}"
        lines.append(line)

    # 未匹配的关键点直接舍弃，不写入

    with open(txt_path, "w") as f:
        f.write("\n".join(lines) + ("\n" if lines else ""))


def collect_images(dataset_folder):
    """
    遍历数据集目录，收集所有 images 子目录下的图片文件。

    Returns
    -------
    list of (fname, img_path)
    """
    image_items = []
    for root, _, files in os.walk(dataset_folder):
        rel = os.path.relpath(root, dataset_folder)
        if rel == ".":
            continue
        if "images" not in rel.split(os.sep):
            continue
        for fname in files:
            if fname.lower().endswith(tuple(IMAGE_EXTS)):
                image_items.append((fname, os.path.join(root, fname)))

    image_items.sort(key=lambda x: x[0])
    return image_items


def main():
    parser = argparse.ArgumentParser(
        description="ECDetPose 人脸检测+关键点 批量推理与评测"
    )

    # 配置文件
    parser.add_argument(
        "-c", "--config",
        default=os.path.join(
            os.path.dirname(__file__),
            "../../configs/ecdetpose/ecdetpose_l_face_detk_multitask_ecdet_matched.yml",
        ),
        help="模型配置文件路径",
    )
    # 模型权重
    parser.add_argument(
        "--resume",
        default=os.path.join(
            os.path.dirname(__file__),
            "../../output/ecdetpose_l_face_detk_multitask_det_matched/best.pth",
        ),
        help="多任务 checkpoint 路径",
    )
    # 数据
    parser.add_argument(
        "-d", "--dataset_folder", type=str, required=True,
        help="数据集根目录（包含 images 子目录）",
    )
    parser.add_argument(
        "-p", "--pred_dir", type=str, default=None,
        help="预测结果输出目录（默认为 dataset_folder）",
    )
    # 阈值
    parser.add_argument(
        "--det-thresh", type=float, default=0.25,
        help="检测置信度阈值",
    )
    parser.add_argument(
        "--pose-thresh", type=float, default=0.25,
        help="姿态置信度阈值",
    )
    # 设备
    parser.add_argument(
        "--device", type=str, default="cuda:0",
        help="推理设备 (cpu / cuda:0)",
    )
    args = parser.parse_args()

    # --- 路径校验 ---
    config_path = Path(args.config).resolve()
    resume_path = Path(args.resume).resolve()
    dataset_folder = args.dataset_folder

    if not config_path.exists():
        raise FileNotFoundError(f"配置文件不存在: {config_path}")
    if not resume_path.exists():
        raise FileNotFoundError(f"模型文件不存在: {resume_path}")

    print(f"Config:    {config_path}")
    print(f"Checkpoint: {resume_path}")
    print(f"Dataset:   {dataset_folder}")

    # --- 构建模型 ---
    device = torch.device(args.device)
    model, postprocessor, img_size = build_model(
        str(config_path), str(resume_path), device
    )
    inferencer = FaceDetKInferencer(
        model, postprocessor, device, img_size,
        args.det_thresh, args.pose_thresh,
    )

    # --- 收集图片 ---
    image_items = collect_images(dataset_folder)
    if not image_items:
        raise ValueError(f"未在 {dataset_folder} 中找到任何图片文件")
    print(f"共 {len(image_items)} 张图片")

    # --- 输出根目录 ---
    pred_base = args.pred_dir if args.pred_dir else dataset_folder
    print(f"输出目录: {pred_base}")

    # --- 批量推理 ---
    for fname, img_path in tqdm(image_items, desc="Inference"):
        # 计算输出目录：将路径中的 images 替换为 labels
        rel_dir = os.path.relpath(os.path.dirname(img_path), dataset_folder)
        parts = rel_dir.split(os.sep)
        if "images" in parts:
            idx = parts.index("images")
            label_parts = parts[:idx] + ["labels"] + parts[idx + 1:]
        else:
            label_parts = ["labels"] + parts
        out_dir = os.path.join(pred_base, *label_parts)
        os.makedirs(out_dir, exist_ok=True)

        # 推理
        try:
            image = Image.open(img_path).convert("RGB")
        except Exception as e:
            print(f"Warning: 无法读取图片 {img_path}: {e}")
            continue

        det_boxes, det_scores, pose_kpts, pose_scores = inferencer.infer(image)

        # 写结果
        txt_path = os.path.join(out_dir, Path(fname).stem + ".txt")
        write_results(txt_path, det_boxes, det_scores, pose_kpts, pose_scores)

    print(f"推理完成，结果保存在 {pred_base}")


if __name__ == "__main__":
    main()
