#include "preprocess.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace ecdetpose {

namespace {

// ImageNet 归一化参数，与配置文件 Normalize mean/std 一致
constexpr float kMean[3] = {0.485f, 0.456f, 0.406f};
constexpr float kStd[3] = {0.229f, 0.224f, 0.225f};

// ---- Pillow 12.x BILINEAR resize 的定点参数（与 libImaging/Resample.c 完全一致）----
constexpr int kPrecisionBits = 22;        // PRECISION_BITS (32 - 8 - 2)
constexpr int64_t kScale = 1LL << kPrecisionBits;
constexpr int64_t kRoundingBias = 1LL << (kPrecisionBits - 1);

// 单轴重采样系数：输出像素 xx 采源像素 [xmin, xmin + k.size())
// 权重为拉伸三角核（降采样即抗锯齿）：
//   center = (xx + 0.5) * (inSize / outSize)
//   support = max(inSize / outSize, 1.0)
//   w(tap) = max(1 - |(tap - center + 0.5) / support|, 0)，再归一化
// 定点化：k = round(w * 2^22)（对应 normalize_coeffs_8bpc 的 (int)(0.5 + w*2^22)）
struct AxisCoeffs {
    int xmin = 0;
    std::vector<int64_t> k;  // 定点权重，长度 = tap 数
};

void computeAxisCoeffs(int inSize, int outSize, std::vector<AxisCoeffs>& coeffs) {
    const double scale = static_cast<double>(inSize) / outSize;
    const double filterscale = std::max(scale, 1.0);
    const double support = 1.0 * filterscale;
    const double ss = 1.0 / filterscale;

    coeffs.resize(outSize);
    for (int xx = 0; xx < outSize; ++xx) {
        const double center = (xx + 0.5) * scale;
        int xmin = static_cast<int>(center - support + 0.5);  // C 截断语义
        if (xmin < 0) {
            xmin = 0;
        }
        int xmax = static_cast<int>(center + support + 0.5);
        if (xmax > inSize) {
            xmax = inSize;
        }
        const int count = xmax - xmin;

        coeffs[xx].xmin = xmin;
        coeffs[xx].k.resize(count);
        double wsum = 0.0;
        std::vector<double> w(count);
        for (int x = 0; x < count; ++x) {
            const double v = 1.0 - std::abs((x + xmin - center + 0.5) * ss);
            w[x] = std::max(v, 0.0);
            wsum += w[x];
        }
        for (int x = 0; x < count; ++x) {
            const double wn = (wsum != 0.0) ? w[x] / wsum : 0.0;
            coeffs[xx].k[x] = static_cast<int64_t>(0.5 + wn * static_cast<double>(kScale));
        }
    }
}

// 一维重采样（与 ImagingResampleHorizontal_8bpc / Vertical 一致）：
//   acc = 2^21 + Σ src[tap] * k；out = clamp(acc >> 22, 0, 255)
void resampleAxis(const uint8_t* src, int inSize, int srcStride, uint8_t* dst, int outSize,
                  int dstStride, const std::vector<AxisCoeffs>& coeffs, int channels) {
    for (int xx = 0; xx < outSize; ++xx) {
        const auto& c = coeffs[xx];
        const uint8_t* sp = src + c.xmin * srcStride;
        uint8_t* dp = dst + xx * dstStride;
        for (int ch = 0; ch < channels; ++ch) {
            int64_t acc = kRoundingBias;
            for (size_t i = 0; i < c.k.size(); ++i) {
                acc += static_cast<int64_t>(sp[i * srcStride + ch]) * c.k[i];
            }
            int64_t v = acc >> kPrecisionBits;
            dp[ch] = static_cast<uint8_t>(std::clamp<int64_t>(v, 0, 255));
        }
    }
}

}  // namespace

void preprocessImage(const cv::Mat& bgr, int width, int height, float* dst) {
    if (bgr.empty()) {
        throw std::runtime_error("preprocessImage: empty input image");
    }
    if (bgr.channels() != 3) {
        throw std::runtime_error("preprocessImage: expected BGR 3-channel image");
    }
    const int srcH = bgr.rows;
    const int srcW = bgr.cols;

    // 1. BGR → RGB（模型训练输入为 RGB），uint8 原样
    cv::Mat rgb;
    cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);

    // 2. Pillow 12 BILINEAR 语义两遍重采样（uint8 中间结果，与参考管线逐位一致）
    //    注意：不能用 cv::resize(INTER_LINEAR)——坐标约定与抗锯齿行为与 Pillow 不同
    std::vector<AxisCoeffs> cx, cy;
    computeAxisCoeffs(srcW, width, cx);
    computeAxisCoeffs(srcH, height, cy);

    std::vector<uint8_t> tmp(static_cast<size_t>(srcH) * width * 3);  // 水平遍结果
    std::vector<uint8_t> out(static_cast<size_t>(height) * width * 3);  // 垂直遍结果

    // 水平遍：逐行处理
    for (int y = 0; y < srcH; ++y) {
        resampleAxis(rgb.data + static_cast<size_t>(y) * srcW * 3, srcW, 3,
                     tmp.data() + static_cast<size_t>(y) * width * 3, width, 3, cx, 3);
    }
    // 垂直遍：对水平结果逐列处理（行方向读取）
    for (int xx = 0; xx < width; ++xx) {
        // 每列 xx：把该列所有行打包成连续内存再按行重采样
        resampleAxis(tmp.data() + xx * 3, srcH, width * 3,
                     out.data() + xx * 3, height, width * 3, cy, 3);
    }

    // 3. HWC → CHW + (x/255 - mean) / std，逐像素一次完成
    const int hw = height * width;
    for (int i = 0; i < hw; ++i) {
        const int idx = i * 3;
        const float r = out[idx + 0] / 255.0f;
        const float g = out[idx + 1] / 255.0f;
        const float b = out[idx + 2] / 255.0f;
        dst[0 * hw + i] = (r - kMean[0]) / kStd[0];
        dst[1 * hw + i] = (g - kMean[1]) / kStd[1];
        dst[2 * hw + i] = (b - kMean[2]) / kStd[2];
    }
}

}  // namespace ecdetpose
