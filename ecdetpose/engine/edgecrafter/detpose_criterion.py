"""
Joint loss wrapper for non-cascaded detection + pose training.
"""

import torch
import torch.nn as nn

from ..core import register

__all__ = ["MultiTaskCriterion", "DetOnlyCriterion"]


def _clone_targets_for_pose(targets, pose_mask_key):
    if not pose_mask_key:
        return targets

    pose_targets = []
    instance_fields = {"boxes", "labels", "area", "iscrowd", "keypoints", pose_mask_key}
    for target in targets:
        mask = target[pose_mask_key].bool()
        cloned = {}
        for key, value in target.items():
            cloned[key] = value[mask].clone() if key in instance_fields and torch.is_tensor(value) else value
        pose_targets.append(cloned)
    return pose_targets


@register()
class MultiTaskCriterion(nn.Module):
    __inject__ = ["det_criterion", "pose_criterion"]

    def __init__(
        self,
        det_criterion: nn.Module,
        pose_criterion: nn.Module,
        det_weight: float = 1.0,
        pose_weight: float = 1.0,
        pose_mask_key: str | None = None,
    ):
        super().__init__()
        self.det_criterion = det_criterion
        self.pose_criterion = pose_criterion
        self.det_weight = det_weight
        self.pose_weight = pose_weight
        self.pose_mask_key = pose_mask_key

    def forward(self, outputs, targets, **kwargs):
        det_losses = self.det_criterion(outputs["det"], targets, **kwargs)
        pose_losses = self.pose_criterion(
            outputs["pose"], _clone_targets_for_pose(targets, self.pose_mask_key)
        )

        losses = {}
        for key, value in det_losses.items():
            losses[f"det_{key}"] = value * self.det_weight
        for key, value in pose_losses.items():
            losses[f"pose_{key}"] = value * self.pose_weight
        return losses


@register()
class DetOnlyCriterion(nn.Module):
    __inject__ = ["det_criterion"]

    def __init__(self, det_criterion: nn.Module):
        super().__init__()
        self.det_criterion = det_criterion

    def forward(self, outputs, targets, **kwargs):
        det_outputs = outputs["det"] if isinstance(outputs, dict) and "det" in outputs else outputs
        det_losses = self.det_criterion(det_outputs, targets, **kwargs)
        return {f"det_{key}": value for key, value in det_losses.items()}
