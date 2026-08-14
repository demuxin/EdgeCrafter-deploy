"""
ECDetPose Torch inference.

Modes:
1. inference-only: load ecdet_l.pth + ecpose_l.pth and share det/pose backbone by option.
2. fine-tuned: load a multitask checkpoint saved by ecdetpose/train.py.
3. --merged: model outputs the single merged tensor [B, N, 6+3K] (in-graph geometric
   association, skips the postprocessor). Rows = det queries with
   [cls, xyxy, conf, kpts(x,y,vis)]; vis>0 rows generate associated poses.

Example (merged mode):
    python tools/inference/torch_inf.py -i /path/to/multi_person.jpg \
        -c configs/ecdetpose/ecdetpose_l_body_pose_multitask_ecdet_matched.yml \
        -r /path/to/best.pth --merged
"""

import concurrent.futures
import os
import queue
import sys
import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

from engine.core import YAMLConfig
from engine.solver.detpose_solver import _checkpoint_model_state, _mapped_branch_state


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
COCO_SKELETON = [
    (16, 14), (14, 12), (17, 15), (15, 13), (12, 13),
    (6, 12), (7, 13), (6, 7), (6, 8), (7, 9),
    (8, 10), (9, 11), (2, 3), (1, 2), (1, 3),
    (2, 4), (3, 5), (4, 6), (5, 7),
]
COCO_SKELETON = [(a - 1, b - 1) for a, b in COCO_SKELETON]


@dataclass
class DetResult:
    label: int
    score: float
    box: np.ndarray


@dataclass
class PoseResult:
    label: int
    score: float
    keypoints: np.ndarray
    det_pos: int = -1  # 关联的检测框在 det_results 中的位置；-1 = 未关联（merged 模式下由行索引填充）


def _load_multitask_checkpoint(model, path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state = checkpoint["ema"]["module"] if "ema" in checkpoint and checkpoint["ema"] is not None else checkpoint.get("model", checkpoint)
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
    print(f"matched={len(matched)}, skipped_shape_mismatch={len(skipped)}, missing={len(missing)}, unexpected={len(unexpected)}")
    if skipped:
        print("Skipped mismatched keys:", skipped[:20])


def _load_inference_only(model, det_resume, pose_resume, shared_init):
    cur_state = model.state_dict()
    load_state = {}
    det_state = _checkpoint_model_state(det_resume)
    pose_state = _checkpoint_model_state(pose_resume)
    load_state.update(_mapped_branch_state(det_state, "det", load_shared=shared_init == "det"))
    load_state.update(_mapped_branch_state(pose_state, "pose", load_shared=shared_init == "pose"))

    matched = {
        key: value
        for key, value in load_state.items()
        if key in cur_state and cur_state[key].shape == value.shape
    }
    missing, unexpected = model.load_state_dict(matched, strict=False)
    print(
        f"Loaded inference-only branches: matched={len(matched)}, "
        f"missing={len(missing)}, unexpected={len(unexpected)}, shared_init={shared_init}"
    )


def build_model(args, device):
    cfg = YAMLConfig(args.config)
    if "ViTAdapter" in cfg.yaml_cfg:
        cfg.yaml_cfg["ViTAdapter"]["skip_load_backbone"] = True
    if getattr(args, "merged", False):
        # 图内几何关联单输出模式：模型直接返回 [B, N, 6+3K] 张量，不经过 postprocessor
        cfg.yaml_cfg["ECDetPose"]["merged_output"] = True
    model = cfg.model

    if args.resume:
        _load_multitask_checkpoint(model, args.resume)
    else:
        _load_inference_only(model, args.det_resume, args.pose_resume, args.shared_init)

    model = model.deploy().to(device)
    model.eval()
    postprocessor = None if getattr(args, "merged", False) else cfg.postprocessor.deploy().to(device)
    return model, postprocessor, tuple(cfg.yaml_cfg["eval_spatial_size"])


class ECDetPoseInferencer:
    def __init__(self, model, postprocessor, device, size, det_thresh, pose_thresh):
        self.model = model
        self.postprocessor = postprocessor
        self.device = device
        self.det_thresh = det_thresh
        self.pose_thresh = pose_thresh
        self.transforms = T.Compose([
            T.Resize(size),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def _infer_merged(self, merged, image_size):
        """merged: [1, N, 6+3K] 单张量（图内几何关联）；行 = det query，含 cls/xyxy/conf/kpts(x,y,vis)。"""

        # 关键点置信度阈值：低于此值的关键点置为 (-1, -1, 0)
        _KPT_CONF_MIN = 0.

        w, h = image_size
        K = (merged.shape[-1] - 6) // 3
        row = merged[0].detach().cpu()  # [N, 6+3K]
        keep = row[:, 5] > self.det_thresh
        det_results, pose_results = [], []
        for i, r in enumerate(row[keep]):
            box = r[1:5].numpy() * np.array([w, h, w, h])            # 归一化 → 绝对坐标
            det_results.append(DetResult(label=int(r[0].item()), score=float(r[5].item()), box=box))
            kpts = r[6:].reshape(K, 3).numpy()
            kpts[:, :2] *= np.array([w, h])                          # 归一化 → 绝对坐标
            # 关键点置信度过滤
            low_conf = kpts[:, 2] < _KPT_CONF_MIN
            kpts[low_conf, :2] = -1.0
            kpts[low_conf, 2] = 0.0
            if (kpts[:, 2] > 0).any():                               # 该行有真实关键点
                pose_results.append(PoseResult(label=int(r[0].item()), score=float(r[5].item()),
                                               keypoints=kpts, det_pos=i))
        return det_results, pose_results

    @torch.no_grad()
    def infer(self, image: Image.Image):
        orig_sizes = torch.tensor([[image.size[0], image.size[1]]], device=self.device, dtype=torch.int64)
        tensor = self.transforms(image).unsqueeze(0).to(self.device)
        raw_outputs = self.model(tensor)

        if self.postprocessor is None:
            # merged_output 模式：模型直接输出单张量 [B, N, 6+3K]
            return self._infer_merged(raw_outputs, image.size)

        outputs = self.postprocessor(raw_outputs, orig_sizes)

        det_labels, det_boxes, det_scores = outputs["det"]
        pose_scores, pose_labels, pose_keypoints = outputs["pose"]

        det_keep = det_scores[0] > self.det_thresh
        pose_keep = pose_scores[0] > self.pose_thresh

        det_results = [
            DetResult(
                label=int(label.item()),
                score=float(score.item()),
                box=box.detach().cpu().numpy(),
            )
            for label, score, box in zip(det_labels[0][det_keep], det_scores[0][det_keep], det_boxes[0][det_keep])
        ]
        pose_results = [
            PoseResult(
                label=int(label.item()),
                score=float(score.item()),
                keypoints=kpt.detach().cpu().numpy(),
            )
            for label, score, kpt in zip(pose_labels[0][pose_keep], pose_scores[0][pose_keep], pose_keypoints[0][pose_keep])
        ]
        return det_results, pose_results


def _decode_keypoints(keypoints):
    kpts = np.asarray(keypoints)
    if kpts.ndim == 2:
        xy = kpts[:, :2].astype(np.float32)
        vis = kpts[:, 2].astype(np.float32) if kpts.shape[1] >= 3 else np.ones((kpts.shape[0],), dtype=np.float32)
        return xy, vis
    if kpts.ndim == 1:
        if kpts.size % 3 == 0:
            kpts = kpts.reshape(-1, 3)
            return kpts[:, :2].astype(np.float32), kpts[:, 2].astype(np.float32)
        if kpts.size % 2 == 0:
            kpts = kpts.reshape(-1, 2)
            return kpts.astype(np.float32), np.ones((kpts.shape[0],), dtype=np.float32)
    return np.zeros((0, 2), dtype=np.float32), np.zeros((0,), dtype=np.float32)


def draw_to_numpy(image, det_results, pose_results):
    im_np = np.array(image, copy=True)
    h, w = im_np.shape[:2]
    base = max(1, min(h, w)) / 640.0
    font_scale = max(0.7, 0.8 * base)
    text_thickness = max(2, int(round(1.5 * base)))
    box_thickness = max(2, int(round(2.0 * base)))
    point_radius = max(2, int(round(3.0 * base)))
    line_thickness = max(2, int(round(2.0 * base)))

    for res in det_results:
        x1, y1, x2, y2 = res.box.astype(int)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)
        color = (0, 180, 255)
        cv2.rectangle(im_np, (x1, y1), (x2, y2), color, box_thickness)
        text = f"{res.label}, {res.score:.2f}"
        cv2.putText(im_np, text, (x1, max(18, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, text_thickness, cv2.LINE_AA)

    for res in pose_results:
        kpts, vis = _decode_keypoints(res.keypoints)
        if kpts.shape[0] == 0:
            continue
        kpts = kpts.astype(np.int32)
        vis = np.isfinite(vis) & (vis > 0)
        for idx, (x, y) in enumerate(kpts):
            if vis[idx]:
                cv2.circle(im_np, (int(x), int(y)), point_radius, (0, 255, 0), -1)
        for a, b in COCO_SKELETON:
            if a < len(kpts) and b < len(kpts) and vis[a] and vis[b]:
                cv2.line(im_np, tuple(kpts[a]), tuple(kpts[b]), (255, 128, 0), line_thickness)
    return im_np


class VideoReader(threading.Thread):
    def __init__(self, cap, queue_size=32):
        super().__init__()
        self.cap = cap
        self.q = queue.Queue(maxsize=queue_size)
        self.stopped = False
        self.daemon = True

    def run(self):
        while not self.stopped:
            ret, frame = self.cap.read()
            if not ret:
                self.q.put(None)
                break
            self.q.put(frame)

    def read(self):
        return self.q.get()

    def stop(self):
        self.stopped = True
        while not self.q.empty():
            self.q.get()


def process_image(inferencer, path):
    image = Image.open(path).convert("RGB")
    det_results, pose_results = inferencer.infer(image)
    out_np = draw_to_numpy(image, det_results, pose_results)
    output_path = path.with_stem(f"{path.stem}_torch_detpose_inference")
    Image.fromarray(out_np.astype(np.uint8)).save(output_path, quality=95, subsampling=0)
    print(f"Saved result to {output_path}")
    associated = sum(1 for p in pose_results if p.det_pos >= 0)
    print(f"Detected {len(det_results)} boxes and {len(pose_results)} poses "
          f"({associated} poses associated to boxes)")


def process_image_dir(inferencer, dir_path):
    image_paths = sorted([p for p in dir_path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS])
    if not image_paths:
        raise ValueError(f"No image files found in directory: {dir_path}")
    for path in image_paths:
        process_image(inferencer, path)


def process_video(inferencer, path, num_workers=2):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frame = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    output_path = path.with_stem(f"{path.stem}_torch_detpose_inference")
    out = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not out.isOpened():
        cap.release()
        raise RuntimeError(f"Failed to create output video writer: {output_path}")

    reader = VideoReader(cap)
    reader.start()
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=num_workers)
    futures_queue = queue.Queue(maxsize=max(32, num_workers * 4))
    writer_error = {"exc": None}
    frame_count = 0

    def process_and_draw(pil_img, det_results, pose_results):
        return cv2.cvtColor(draw_to_numpy(pil_img, det_results, pose_results), cv2.COLOR_RGB2BGR)

    def writer_worker():
        nonlocal frame_count
        try:
            while True:
                future = futures_queue.get()
                if future is None:
                    break
                out.write(future.result())
                frame_count += 1
                if frame_count % 10 == 0:
                    print(f"Processed {frame_count}/{total_frame} frames")
        except Exception as exc:
            writer_error["exc"] = exc

    writer_thread = threading.Thread(target=writer_worker, daemon=True)
    writer_thread.start()
    try:
        while True:
            if writer_error["exc"] is not None:
                raise writer_error["exc"]
            frame = reader.read()
            if frame is None:
                break
            pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            det_results, pose_results = inferencer.infer(pil_img)
            futures_queue.put(executor.submit(process_and_draw, pil_img, det_results, pose_results))
    finally:
        reader.stop()
        futures_queue.put(None)
        writer_thread.join()
        executor.shutdown()
        cap.release()
        out.release()
    if writer_error["exc"] is not None:
        raise writer_error["exc"]
    print(f"Saved video result to {output_path}")


def main(args):
    device = torch.device(args.device)
    model, postprocessor, img_size = build_model(args, device)
    inferencer = ECDetPoseInferencer(model, postprocessor, device, img_size, args.det_thresh, args.pose_thresh)

    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(f"Input path does not exist: {input_path}")
    if input_path.is_dir():
        process_image_dir(inferencer, input_path)
    elif input_path.suffix.lower() in IMAGE_EXTS:
        process_image(inferencer, input_path)
    else:
        process_video(inferencer, input_path, args.num_workers)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="ECDetPose Torch Inference")
    parser.add_argument("-c", "--config", default="/code/EdgeCrafter/ecdetpose/configs/ecdetpose/ecdetpose_l_coco.yml")
    parser.add_argument("-i", "--input", default="/code/EdgeCrafter/COCO_train2014_000000260482.jpg")
    parser.add_argument("-d", "--device", default="cuda:0")
    parser.add_argument("-r", "--resume", help="fine-tuned multitask checkpoint")
    parser.add_argument("--det-resume", default="/code/EdgeCrafter/checkpoints/ecdet_l.pth")
    parser.add_argument("--pose-resume", default="/code/EdgeCrafter/checkpoints/ecpose_l.pth")
    parser.add_argument("--shared-init", choices=["det", "pose"], default="det")
    parser.add_argument("--det-thresh", type=float, default=0.25)
    parser.add_argument("--pose-thresh", type=float, default=0.25,
                        help="pose score threshold (merged 模式下不生效：pose 有效性由 vis 判定)")
    parser.add_argument("--merged", action="store_true",
                        help="use merged single-tensor output [B, N, 6+3K] (skip postprocessor, "
                             "in-graph geometric association)")
    parser.add_argument("--num-workers", type=int, default=2)
    main(parser.parse_args())

# cd /code/EdgeCrafter/ecdetpose
# python tools/inference/torch_inf.py \
#   -i tools/personcar.jpg \
#   -c configs/ecdetpose/ecdetpose_l_body_pose_multitask_ecdet_matched.yml \
#   -r output/ecdetpose_l_body_pose_multitask_det_keys/best.pth \
#   --merged
