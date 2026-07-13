"""
Post-process both branches without making pose depend on detection boxes.
"""

import torch.nn as nn

from ..core import register

__all__ = ["MultiTaskPostProcessor"]


@register()
class MultiTaskPostProcessor(nn.Module):
    __inject__ = ["det_postprocessor", "pose_postprocessor"]

    def __init__(self, det_postprocessor: nn.Module, pose_postprocessor: nn.Module):
        super().__init__()
        self.det_postprocessor = det_postprocessor
        self.pose_postprocessor = pose_postprocessor

    def forward(self, outputs, orig_target_sizes):
        results = {}
        if "det" in outputs:
            results["det"] = self.det_postprocessor(outputs["det"], orig_target_sizes)
        if "pose" in outputs:
            results["pose"] = self.pose_postprocessor(outputs["pose"], orig_target_sizes)
        return results

    def deploy(self):
        self.eval()
        if hasattr(self.det_postprocessor, "deploy"):
            self.det_postprocessor.deploy()
        if hasattr(self.pose_postprocessor, "deploy"):
            self.pose_postprocessor.deploy()
        return self
