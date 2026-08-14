"""
EdgeCrafter detection + pose multi-task model.
"""
import torch
import torch.nn as nn

from ..core import register

# 关键点置信度锐化指数：
# merged 输出第 3 列 conf = (实例分数 × 关节质量) ^ p，p>1 拉大可信与不可信关键点的置信度，p=1 保持现状
# 变换后不再是校准概率，阈值需按实际分布重新标定（如 p=3 时阈值取 ~0.7）。
_KPT_CONF_POWER = 3.0

# 类别一致性检查手动开关：
#   True  = 要求 det 与 pose 预测类别相同才挂载关键点（防止"人-未知/狗"等无姿态类别框
#           误挂关键点；但 det/pose 对同一人姿态类别预测不一致时会漏挂）
#   False = 不做类别相等检查，但 det 与 pose 类别都必须在 kpt_class_ids 白名单内
#           才允许挂载（无姿态类别仍不会挂关键点；det/pose 姿态分类不一致时允许挂载，解决漏挂问题）
_MERGE_CLS_CONSISTENCY = False

__all__ = ["ECDetPose"]


def _pose_targets(targets, pose_mask_key):
    """Keep only keypoint-supervised instances for the pose decoder."""
    if not pose_mask_key:
        return targets

    pose_targets = []
    instance_fields = {"boxes", "labels", "area", "iscrowd", "keypoints", pose_mask_key}
    for target in targets:
        mask = target[pose_mask_key].bool()
        pose_target = {}
        for key, value in target.items():
            pose_target[key] = value[mask] if key in instance_fields else value
        pose_targets.append(pose_target)
    return pose_targets


@register()
class ECDetPose(nn.Module):
    __inject__ = ["backbone", "encoder", "det_decoder", "pose_decoder"]

    def __init__(
        self,
        backbone: nn.Module,
        encoder: nn.Module,
        det_decoder: nn.Module,
        pose_decoder: nn.Module,
        det_only_training: bool = False,
        pose_mask_key: str | None = None,
        freeze_backbone: bool = False,
        freeze_encoder: bool = False,
        freeze_pose_decoder: bool = False,
        merged_output: bool = False,      # 部署导出专用：推理时返回单张量 [B, N, 6+3K]
        merge_iou_thresh: float = 0.25,   # 图内几何关联的 IoU 匹配阈值
        merge_det_thresh: float = 0.25,   # 匹配前过滤低置信度检测框的阈值（防假阳性抢 pose）
        kpt_class_ids=None,  # 有姿态标注的检测类别白名单（tuple/list）；None = 不限制。
    ):
        super().__init__()
        self.backbone = backbone
        self.encoder = encoder
        self.det_decoder = det_decoder
        self.pose_decoder = pose_decoder
        self.det_only_training = det_only_training
        self.pose_mask_key = pose_mask_key
        self.merged_output = merged_output
        self.merge_iou_thresh = float(merge_iou_thresh)
        self.merge_det_thresh = float(merge_det_thresh)
        self.kpt_class_ids = tuple(int(c) for c in kpt_class_ids) if kpt_class_ids else None

        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad_(False)
        if freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad_(False)
        if freeze_pose_decoder:
            for p in self.pose_decoder.parameters():
                p.requires_grad_(False)

    def deploy(self):
        self.eval()
        for m in self.modules():
            if hasattr(m, "convert_to_deploy"):
                m.convert_to_deploy()
        return self

    def forward_features(self, samples):
        feats = self.backbone(samples)
        return self.encoder(feats)

    @staticmethod
    def _box_iou(box1, box2):
        """向量化 IoU。box1: [B, M, 4], box2: [B, N, 4]（xyxy）→ [B, M, N]。纯算子，ONNX 可导出。"""
        area1 = (box1[..., 2] - box1[..., 0]).clamp(min=0) * (box1[..., 3] - box1[..., 1]).clamp(min=0)
        area2 = (box2[..., 2] - box2[..., 0]).clamp(min=0) * (box2[..., 3] - box2[..., 1]).clamp(min=0)
        lt = torch.max(box1[..., :2].unsqueeze(-2), box2[..., :2].unsqueeze(-3))
        rb = torch.min(box1[..., 2:].unsqueeze(-2), box2[..., 2:].unsqueeze(-3))
        inter = (rb - lt).clamp(min=0)
        inter = inter[..., 0] * inter[..., 1]
        union = area1.unsqueeze(-1) + area2.unsqueeze(-2) - inter
        return inter / (union + 1e-6)

    def _merge_outputs(self, det_out, pose_out):
        """部署专用：图内几何关联，det/pose 融合为单张量 [B, N, 6 + 3*K]。

        每行（以 det 的 N=300 个 query 为基准）：
            [0] 类别 id（float），[1:5] 框 xyxy（归一化），[5] 置信度，
            [6:6+3K] 关键点 K × (x, y, conf)（归一化；conf = 实例分数 × 关节点质量，
            由关节点质量分支输出；未匹配到框的行 conf=0）。

        关联方式（零精度损失：推理路径完全不变，仅输出时做几何匹配）：
            关键点包围盒 [B, 60, 4] vs 检测框 [B, 300, 4] → IoU 矩阵
            → 每个 pose 匹配 IoU 最大的 det 行（低于 merge_iou_thresh 不挂载）
            → 冲突消解：按 (det, conf 降序) 排序，每组 det 只保留最高 conf 的 pose
            → scatter 挂载关键点 + per-keypoint 置信度
            行序按 det 置信度降序重排（图内 topk，输出顺序确定）。
        全链路纯算子（max/min/unbind/argsort/gather/scatter_add/topk），ONNX 可导出。
        """
        B, N = det_out["pred_boxes"].shape[:2]
        K = self.pose_decoder.num_body_points

        # 1) det 分支：类别 + 置信度 + 框（cxcywh 归一化 → xyxy 归一化）
        prob = det_out["pred_logits"].sigmoid()
        det_conf, det_cls = prob.max(dim=-1)                        # [B, N]
        x_c, y_c, w, h = det_out["pred_boxes"].unbind(-1)
        det_xyxy = torch.stack(
            [x_c - 0.5 * w, y_c - 0.5 * h, x_c + 0.5 * w, y_c + 0.5 * h], dim=-1
        )

        # 2) pose 分支：关键点统一 reshape + pose 类别 + 关键点包围盒
        kpts = pose_out["pred_keypoints"].reshape(B, -1, K, 2)      # deploy/非 deploy 统一
        pose_conf = pose_out["pred_logits"].sigmoid().max(-1).values  # [B, 60]
        pose_cls = pose_out["pred_logits"].sigmoid().argmax(dim=-1)  # [B, 60]
        kpt_min = kpts.min(dim=-2).values                           # [B, 60, 2]
        kpt_max = kpts.max(dim=-2).values
        kpt_bbox = torch.cat([kpt_min, kpt_max], dim=-1)            # [B, 60, 4] xyxy

        # 3) IoU 匹配：先按 conf 过滤低置信度检测框（防假阳性框抢走 pose），
        #    可选要求【det 与 pose 类别一致】才可匹配（_MERGE_CLS_CONSISTENCY 手动开关）
        #    最后每个 pose → IoU 最大的 det 行；低于 IoU 阈值不挂载。
        #    被过滤的框仍然输出（300 行格式不变），只是不参与匹配。
        matchable = det_conf >= self.merge_det_thresh               # [B, N]
        iou = self._box_iou(kpt_bbox, det_xyxy)                     # [B, 60, N]
        # 注意：bool 用 logical_and 而非 `&` —— opset 18 下 `&` 会导出为 ONNX BitwiseAnd，
        # TensorRT 不支持 bool 类型输入，构建引擎报错；logical_and 导出为 And，语义等价。
        if _MERGE_CLS_CONSISTENCY:
            cls_match = pose_cls[..., None] == det_cls[..., None, :]    # [B, 60, N]
            iou_masked = torch.where(
                torch.logical_and(matchable.unsqueeze(1), cls_match),
                iou, torch.full_like(iou, -1.0)
            )
        else:
            # 不做类别相等检查，但 det 与 pose 都必须在姿态白名单（kpt_class_ids）内
            # 才允许挂载——无姿态类别（人-未知/狗）仍不会挂关键点。
            if self.kpt_class_ids:
                ids = torch.as_tensor(self.kpt_class_ids, device=det_cls.device)
                det_ok = (det_cls[..., None] == ids[None, None]).any(dim=-1)     # [B, N]
                pose_ok = (pose_cls[..., None] == ids[None, None]).any(dim=-1)   # [B, 60]
                cls_match = torch.logical_and(pose_ok[..., None], det_ok[..., None, :])  # [B, 60, N]
                iou_masked = torch.where(
                    torch.logical_and(matchable.unsqueeze(1), cls_match),
                    iou, torch.full_like(iou, -1.0)
                )
            else:
                iou_masked = torch.where(
                    matchable.unsqueeze(1), iou, torch.full_like(iou, -1.0)
                )

        best_iou, best_det = iou_masked.max(dim=-1)                 # [B, 60]
        valid = best_iou >= self.merge_iou_thresh                   # [B, 60]

        # 4) 冲突消解（确定性）：按 (det, conf 降序) 排序，每组 det 只保留首个（最高 conf）pose。
        #    无效 pose（低 IoU）的排序键加 1e9 罚项，保证排在组内最后，不抢占 is_first 槽位。
        order = torch.argsort(
            best_det * 1000.0 - pose_conf + torch.logical_not(valid).float() * 1e9, dim=-1
        )
        det_sorted = torch.gather(best_det, 1, order)               # [B, 60]
        valid_sorted = torch.gather(valid, 1, order)
        is_first = torch.cat(
            [torch.ones_like(det_sorted[:, :1]),
             det_sorted[:, 1:] != det_sorted[:, :-1]], dim=1
        )
        # bool 逻辑与（见上方注释：避免导出 BitwiseAnd，TRT 不支持 bool）
        winner = torch.logical_and(valid_sorted, is_first)          # [B, 60]

        # 5) per-keypoint 置信度：关节点质量分支（pred_keypoint_logits → sigmoid），
        #    与实例分数组合（文档建议：最终关节点分数 = 实例分数 × 关节点质量）。
        #    旧 checkpoint（无质量分支）回退为全 1。
        joint_logits = pose_out.get("pred_keypoint_logits")
        if joint_logits is not None:
            joint_conf = joint_logits.sigmoid()                    # [B, 60, K]
            kpt_conf = pose_conf[..., None] * joint_conf           # [B, 60, K]
            kpt_conf = kpt_conf ** _KPT_CONF_POWER
        else:
            kpt_conf = torch.ones_like(kpts[..., 0])               # [B, 60, K] 回退

        # 6) 挂载：winner 的关键点 + per-keypoint 置信度 → 对应 det 行
        #    （scatter_add，重复索引求和不冲突）。注意：kpts 需先按 order gather
        #    （winner/det_sorted 是排序后顺序），否则错位。
        kpts_flat = torch.cat([kpts, kpt_conf.unsqueeze(-1)], dim=-1).flatten(-2)  # [B, 60, K*3]
        kpts_sorted = torch.gather(
            kpts_flat, 1, order.unsqueeze(-1).expand(-1, -1, kpts_flat.shape[-1])
        )
        pos = det_sorted.clamp(min=0)                               # [B, 60]
        kpts_det = torch.zeros(B, N, K * 3, device=kpts.device)
        kpts_det.scatter_add_(
            1, pos.unsqueeze(-1).expand(-1, -1, K * 3),
            kpts_sorted * winner.unsqueeze(-1).float(),
        )

        # 6b) 同步挂载 pose 类别 + 挂载掩码。
        #     每组 det 至多一个 winner（冲突消解），scatter_add 求和无冲突。
        kpt_mask_det = torch.zeros(B, N, device=kpts.device)
        kpt_mask_det.scatter_add_(1, pos, winner.float())           # [B, N] 挂了关键点的行=1
        pose_cls_sorted = torch.gather(pose_cls, 1, order)
        pose_cls_det = torch.zeros(B, N, dtype=torch.long, device=pose_cls.device)
        pose_cls_det.scatter_add_(1, pos, pose_cls_sorted * winner.long())  # [B, N] 未挂载行=0

        # 7) 类别选择：仅当行挂了关键点、且 det/pose 类别均为姿态类且不一致时，
        #    类别取 pose 分支的（姿态分类以 pose 为准）；其余（含未挂载行）保持 det 类别。
        has_kpt_row = kpt_mask_det > 0                              # [B, N]
        if self.kpt_class_ids:
            ids = torch.as_tensor(self.kpt_class_ids, device=det_cls.device)
            det_is_kpt = (det_cls[..., None] == ids[None, None]).any(dim=-1)       # [B, N]
            pose_is_kpt = (pose_cls_det[..., None] == ids[None, None]).any(dim=-1)
            use_pose_cls = has_kpt_row & det_is_kpt & pose_is_kpt & (det_cls != pose_cls_det)
        else:
            use_pose_cls = has_kpt_row & (det_cls != pose_cls_det)
        merged_cls = torch.where(use_pose_cls, pose_cls_det, det_cls)   # [B, N]

        # 8) 行序按 det 置信度降序（图内 topk + gather，输出顺序确定）
        merged = torch.cat(
            [merged_cls.unsqueeze(-1), det_xyxy, det_conf.unsqueeze(-1), kpts_det], dim=-1
        )
        _, sort_idx = torch.topk(det_conf, k=N, dim=-1)
        return torch.gather(merged, 1, sort_idx.unsqueeze(-1).expand(-1, -1, merged.shape[-1]))

    def forward(self, samples, targets=None):
        feats = self.forward_features(samples)
        det_out = self.det_decoder(feats, targets)
        if self.training and self.det_only_training:
            return {"det": det_out}
        pose_out = self.pose_decoder(
            feats,
            _pose_targets(targets, self.pose_mask_key) if self.training and targets is not None else targets,
            samples if self.training else None,
        )
        if not self.training and self.kpt_class_ids:
            # 无姿态标注的类别（如 人-未知/狗，训练时被 pose_mask 排除）：其 pose query
            # 的关键点直接输出全 0——与训练监督语义一致，这类实例从未被姿态损失监督。
            # 掩码动态 unsqueeze 到与 pred_keypoints 同维，兼容两种形状：
            # 非 deploy [B, 60, K*2]（3 维）与 deploy [B, 60, K, 2]（4 维）。
            pose_cls = pose_out["pred_logits"].sigmoid().argmax(dim=-1)          # [B, 60]
            ids = torch.as_tensor(self.kpt_class_ids, device=pose_cls.device)
            has_kpt = (pose_cls[..., None] == ids[None, None]).any(dim=-1)       # [B, 60]
            mask = has_kpt.float()
            while mask.dim() < pose_out["pred_keypoints"].dim():
                mask = mask.unsqueeze(-1)                                        # 维度数由结构决定，trace 时恒定
            pose_out["pred_keypoints"] = pose_out["pred_keypoints"] * mask
        if not self.training and self.merged_output:
            # 部署专用：图内几何关联的单张量输出（训练/评估配置不要开启）
            return self._merge_outputs(det_out, pose_out)
        return {"det": det_out, "pose": pose_out}
