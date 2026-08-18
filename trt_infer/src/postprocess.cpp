#include "postprocess.hpp"

#include <stdexcept>

namespace ecdetpose {

// 关键点置信度阈值：低于此值的关键点置为 (-1, -1, 0)（坐标 -1 表示不可用，
// conf 置 0 使下游按置信度过滤时自然跳过）。与 torch_inf.py 的 _KPT_CONF_MIN 保持一致。
constexpr float kKptConfMin = 0.6f;

std::vector<Detection> postprocessMerged(const float* merged, int rows, int kptCount,
                                         float origW, float origH, float confThresh) {
    if (merged == nullptr || rows <= 0 || kptCount <= 0) {
        throw std::runtime_error("postprocessMerged: invalid arguments");
    }

    const int stride = 6 + 3 * kptCount;  // 每行列数（57）
    std::vector<Detection> detections;

    for (int r = 0; r < rows; ++r) {
        const float* row = merged + r * stride;

        // 与 torch_inf.py _infer_merged 一致：只按 conf（第 5 列）过滤
        const float conf = row[5];
        if (conf < confThresh) {
            continue;
        }

        Detection det;
        det.cls = static_cast<int>(row[0] + 0.5f);  // float 类别 id → 取整
        det.conf = conf;
        // 归一化 → 原图绝对像素
        det.box[0] = row[1] * origW;
        det.box[1] = row[2] * origH;
        det.box[2] = row[3] * origW;
        det.box[3] = row[4] * origH;

        det.keypoints.resize(kptCount);
        for (int k = 0; k < kptCount; ++k) {
            const float* kp = row + 6 + 3 * k;
            const float kptConf = kp[2];  // per-keypoint 置信度，0 = 无效
            if (kptConf < kKptConfMin) {
                // 不可用关键点：坐标 -1、置信度 0（现有 kp.conf > 0.2f 的过滤自然跳过）
                det.keypoints[k] = {-1.f, -1.f, 0.f};
            } else {
                det.keypoints[k].x = kp[0] * origW;
                det.keypoints[k].y = kp[1] * origH;
                det.keypoints[k].conf = kptConf;
            }
        }
        detections.push_back(std::move(det));
    }
    return detections;
}

}  // namespace ecdetpose
