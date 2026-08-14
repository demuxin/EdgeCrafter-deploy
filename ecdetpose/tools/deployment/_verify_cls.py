"""
验证脚本：类别选择（det/pose 不一致时用 pose 类别）
确认"类别列与期望一致: True"

EdgeCrafter/ecdetpose# python tools/deployment/_verify_cls.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../..'))

import torch
import torchvision.transforms as T
from PIL import Image

from engine.core import YAMLConfig

CONFIG = 'configs/ecdetpose/ecdetpose_l_body_pose_multitask_ecdet_matched.yml'
RESUME = 'output/ecdetpose_l_body_pose_multitask_det_keys/best.pth'
IMAGE = 'tools/333.png'

cfg = YAMLConfig(CONFIG)
cfg.yaml_cfg['ViTAdapter']['skip_load_backbone'] = True

ckpt = torch.load(RESUME, map_location='cpu')
state = ckpt['ema']['module'] if 'ema' in ckpt and ckpt['ema'] is not None else ckpt.get('model', ckpt)

img = Image.open(IMAGE).convert('RGB')
size = tuple(cfg.yaml_cfg['eval_spatial_size'])
t = T.Compose([T.Resize(size), T.ToTensor(),
               T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])
x = t(img).unsqueeze(0).cuda()


def build(merged_output):
    # 每次新建 YAMLConfig：cfg.model 会被 BaseConfig 缓存，且 deploy() 会融合 BN，
    # 复用同一实例第二次 deploy 会因 conv 已被删除而报错。
    c = YAMLConfig(CONFIG)
    c.yaml_cfg['ViTAdapter']['skip_load_backbone'] = True
    c.yaml_cfg['ECDetPose']['merged_output'] = merged_output
    model = c.model
    cur = model.state_dict()
    matched = {k: v for k, v in state.items() if k in cur and cur[k].shape == v.shape}
    model.load_state_dict(matched, strict=False)
    return model.deploy().cuda().eval()


# ---- 1) merged 输出 ----
m_model = build(True)
with torch.no_grad():
    merged = m_model(x)                                   # [1, N, 6+3K]
merged_cls = merged[0, :, 0].long()
merged_kpts = merged[0, :, 6:]

# ---- 2) 复算期望类别 ----
model = build(False)
with torch.no_grad():
    out = model(x)
    det, pose = out['det'], out['pose']

K = model.pose_decoder.num_body_points
B, N = det['pred_boxes'].shape[:2]
prob = det['pred_logits'].sigmoid()
det_conf, det_cls = prob.max(-1)
xc, yc, w, h = det['pred_boxes'].unbind(-1)
det_xyxy = torch.stack([xc - 0.5 * w, yc - 0.5 * h, xc + 0.5 * w, yc + 0.5 * h], -1)

kpts = pose['pred_keypoints'].reshape(B, -1, K, 2)
pose_conf = pose['pred_logits'].sigmoid().max(-1).values
pose_cls = pose['pred_logits'].sigmoid().argmax(-1)
kpt_min = kpts.min(-2).values
kpt_max = kpts.max(-2).values
kpt_bbox = torch.cat([kpt_min, kpt_max], -1)

matchable = det_conf >= model.merge_det_thresh
iou = model._box_iou(kpt_bbox, det_xyxy)
if model.kpt_class_ids:
    ids = torch.as_tensor(model.kpt_class_ids, device=det_cls.device)
    det_ok = (det_cls[..., None] == ids[None, None]).any(-1)
    pose_ok = (pose_cls[..., None] == ids[None, None]).any(-1)
    cls_match = torch.logical_and(pose_ok[..., None], det_ok[..., None, :])
else:
    cls_match = torch.ones_like(iou, dtype=torch.bool)
iou_masked = torch.where(torch.logical_and(matchable.unsqueeze(1), cls_match),
                         iou, torch.full_like(iou, -1.0))
best_iou, best_det = iou_masked.max(-1)
valid = best_iou >= model.merge_iou_thresh

order = torch.argsort(best_det * 1000.0 - pose_conf + torch.logical_not(valid).float() * 1e9)
det_sorted = torch.gather(best_det, 1, order)
valid_sorted = torch.gather(valid, 1, order)
is_first = torch.cat([torch.ones_like(det_sorted[:, :1]),
                      det_sorted[:, 1:] != det_sorted[:, :-1]], dim=1)
winner = torch.logical_and(valid_sorted, is_first)

pos = det_sorted.clamp(min=0)
kpt_mask_det = torch.zeros(B, N, device=kpts.device)
kpt_mask_det.scatter_add_(1, pos, winner.float())
pose_cls_sorted = torch.gather(pose_cls, 1, order)
pose_cls_det = torch.zeros(B, N, dtype=torch.long, device=pose_cls.device)
pose_cls_det.scatter_add_(1, pos, pose_cls_sorted * winner.long())

has_kpt_row = kpt_mask_det > 0
if model.kpt_class_ids:
    det_is_kpt = (det_cls[..., None] == ids[None, None]).any(-1)
    pose_is_kpt = (pose_cls_det[..., None] == ids[None, None]).any(-1)
    use_pose_cls = has_kpt_row & det_is_kpt & pose_is_kpt & (det_cls != pose_cls_det)
else:
    use_pose_cls = has_kpt_row & (det_cls != pose_cls_det)
expected_cls = torch.where(use_pose_cls, pose_cls_det, det_cls)

# ---- 3) 对比（merged 输出按 det_conf 降序重排过，期望也要重排）----
_, sort_idx = torch.topk(det_conf, k=N, dim=-1)
expected_sorted = torch.gather(expected_cls, 1, sort_idx)
cls_diff = (expected_sorted[0] != merged_cls).sum().item()
print(f'类别列与期望一致: {cls_diff == 0} (diff rows={cls_diff})')
print(f'use_pose_cls 替换行数: {int(use_pose_cls.sum())} / {N}')
print(f'挂了关键点的行: {int(has_kpt_row.sum())}')

# 抽样打印被替换的行（重排前索引）
rep = use_pose_cls[0].nonzero(as_tuple=True)[0]
for i in rep.tolist()[:15]:
    vis = (merged_kpts[sort_idx[0, i].item()].reshape(K, 3)[:, 2] > 0).sum().item()
    print(f'  det#{i:3d} det_cls={int(det_cls[0][i])} -> pose_cls={int(pose_cls_det[0][i])} '
          f'det_conf={det_conf[0][i].item():.3f} vis_kpts={vis}')

# ---- 4) 合成用例：直接测 _merge_outputs 的替换逻辑 ----
print('\n--- 合成用例验证 ---')
dev = 'cuda:0'
# det: 1 个框，cls=2，conf=0.9，框 [0.2, 0.2, 0.8, 0.8]
det_out = {
    'pred_logits': torch.full((1, 300, 10), -20.0, device=dev),
    'pred_boxes': torch.zeros(1, 300, 4, device=dev),
}
det_out['pred_logits'][0, 0, 2] = 2.2          # cls=2 conf≈0.90
det_out['pred_boxes'][0, 0] = torch.tensor([0.5, 0.5, 0.6, 0.6], device=dev)
# pose: 1 个 query，cls=6（与 det 不一致），关键点包围盒与框高重叠
pose_out = {
    'pred_logits': torch.full((1, 60, 10), -20.0, device=dev),
    'pred_keypoints': torch.zeros(1, 60, K, 2, device=dev),
}
pose_out['pred_logits'][0, 0, 6] = 2.0         # cls=6 conf≈0.88
kp = torch.linspace(0.25, 0.75, K, device=dev)
pose_out['pred_keypoints'][0, 0] = torch.stack([kp, kp], -1)   # 包围盒 [0.25,0.25,0.75,0.75]

with torch.no_grad():
    out = model._merge_outputs(det_out, pose_out)
out_cls = int(out[0, 0, 0].item())
print(f'det_cls=2 pose_cls=6 IoU≈0.68: merged_cls={out_cls} (期望 6: {"PASS" if out_cls == 6 else "FAIL"})')

# 合成用例 2：pose 类别不在白名单（kpt_class_ids 外的类，如 7）
pose_out['pred_logits'][0, 0] = -20.0
pose_out['pred_logits'][0, 0, 7] = 2.0
with torch.no_grad():
    out = model._merge_outputs(det_out, pose_out)
out_cls = int(out[0, 0, 0].item())
print(f'det_cls=2 pose_cls=7(非姿态类): merged_cls={out_cls} (期望 2: {"PASS" if out_cls == 2 else "FAIL"})')
