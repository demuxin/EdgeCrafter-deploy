"""
EdgeCrafter detection + pose multi-task model.
"""

import torch.nn as nn

from ..core import register

__all__ = ["ECDetPose"]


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
        freeze_backbone: bool = False,
        freeze_encoder: bool = False,
        freeze_pose_decoder: bool = False,
    ):
        super().__init__()
        self.backbone = backbone
        self.encoder = encoder
        self.det_decoder = det_decoder
        self.pose_decoder = pose_decoder
        self.det_only_training = det_only_training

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

    def forward(self, samples, targets=None):
        feats = self.forward_features(samples)
        det_out = self.det_decoder(feats, targets)
        if self.training and self.det_only_training:
            return {"det": det_out}
        return {
            "det": det_out,
            "pose": self.pose_decoder(feats, targets, samples if self.training else None),
        }
