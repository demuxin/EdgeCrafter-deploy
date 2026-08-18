#pragma once

#include <vector>

namespace ecdetpose {

// 输出契约（见 docs/export_deployment.md §2）：
//   merged[B, N=300, 6+3K]（K=17 → 57 列）
//     [0]      类别 id（float，det 分支类别空间）
//     [1:5]    框 xyxy，归一化 [0,1]
//     [5]      置信度（sigmoid 最大）
//     [6:6+3K] 关键点 K × (x, y, conf)，归一化 [0,1]；conf=0 表示该行无有效关键点
//   行序严格按置信度降序；坐标均为归一化，需按原图尺寸缩放

struct Keypoint {
    float x = 0.f;      // 原始图像绝对像素
    float y = 0.f;
    float conf = 0.f;   // 0 表示无效
};

struct Detection {
    int cls = -1;                 // 类别 id
    float conf = 0.f;             // 检测置信度
    float box[4] = {0, 0, 0, 0};  // 原始图像绝对像素 xyxy
    std::vector<Keypoint> keypoints;
};

// @param merged    模型输出 [N, 6+3K]，行主序 float
// @param rows      行数（300）
// @param kptCount  关键点数 K（17）
// @param origW     原图宽（绝对坐标缩放基准）
// @param origH     原图高
// @param confThresh 检测置信度过滤阈值
// 返回：过滤后的检测列表（保持置信度降序；低于阈值的行被丢弃，与 torch_inf.py 行为一致）
std::vector<Detection> postprocessMerged(const float* merged, int rows, int kptCount,
                                         float origW, float origH, float confThresh);

}  // namespace ecdetpose
