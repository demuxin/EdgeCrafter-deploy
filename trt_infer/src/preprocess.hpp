#pragma once

#include <opencv2/core.hpp>

namespace ecdetpose {

// 与 Python 推理管线（torch_inf.py）逐项对齐：
//   T.Resize([416, 768])  → 直接 resize 到 (W, H) = (768, 416)，无 letterbox（PIL BILINEAR ≈ cv INTER_LINEAR）
//   T.ToTensor()          → uint8 [0,255] → float32 [0,1]，HWC → CHW
//   T.Normalize(ImageNet) → (x - mean) / std
//
// @param bgr    OpenCV BGR 图像（任意尺寸，内部 resize）
// @param width  模型输入宽（768）
// @param height 模型输入高（416）
// @param dst    输出缓冲区，需保证 3*height*width 个 float，CHW 顺序、RGB 通道
void preprocessImage(const cv::Mat& bgr, int width, int height, float* dst);

}  // namespace ecdetpose
