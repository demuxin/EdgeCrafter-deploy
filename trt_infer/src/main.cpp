// ECDetPose TensorRT C++ 推理示例
//
// 用法:
//   ecdetpose_trt <engine.engine> <image> [--conf 0.25] [--draw out.jpg] [--max 0]
//
// 全链路（CPU 预处理 + GPU 推理 + CPU 后处理）：
//   读图(BGR) → resize(768,416) → RGB/CHW/归一化 → TRT 推理 → [300, 57] → 过滤/缩放回原图
//
// 模型输出契约（docs/export_deployment.md §2）：
//   每行 [cls | xyxy(归一化) | conf | 17×(x, y, per-kpt-conf)]，行按置信度降序

#include "postprocess.hpp"
#include "preprocess.hpp"
#include "trt_engine.hpp"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

namespace {

struct Args {
    std::string enginePath;
    std::string imagePath;
    std::string drawPath;   // 空 = 不画图
    std::string dumpPath;   // 空 = 不 dump（调试用：原始预处理输入 float32 CHW）
    float confThresh = 0.25f;
    int maxDetections = 0;  // 0 = 全部
};

void printUsage(const char* prog) {
    std::printf(
        "Usage: %s <engine.engine> <image> [options]\n"
        "  --conf <th>    检测置信度阈值 (default 0.25)\n"
        "  --draw <file>  输出可视化图片 (default 不画图)\n"
        "  --max <n>      最多输出的目标数 (default 0 = 全部)\n"
        "  --dump <file>  dump 预处理输入 float32 CHW（调试用）\n",
        prog);
}

Args parseArgs(int argc, char** argv) {
    if (argc < 3) {
        printUsage(argv[0]);
        std::exit(1);
    }
    Args a;
    a.enginePath = argv[1];
    a.imagePath = argv[2];
    for (int i = 3; i + 1 < argc; i += 2) {
        const std::string key = argv[i];
        const std::string val = argv[i + 1];
        if (key == "--conf") {
            a.confThresh = std::atof(val.c_str());
        } else if (key == "--draw") {
            a.drawPath = val;
        } else if (key == "--max") {
            a.maxDetections = std::atoi(val.c_str());
        } else if (key == "--dump") {
            a.dumpPath = val;
        } else {
            printUsage(argv[0]);
            std::exit(1);
        }
    }
    return a;
}

// COCO 17 关键点骨架连接（索引与输出 17 个关键点的顺序一致）
const std::vector<std::pair<int, int>> kSkeleton = {
    {0, 1},  {0, 2},  {1, 3},  {2, 4},   {5, 6},   {5, 7},   {7, 9},
    {6, 8},  {8, 10}, {5, 11}, {6, 12},  {11, 12}, {11, 13}, {12, 14},
    {13, 15}, {14, 16},
};

void drawDetection(cv::Mat& img, const ecdetpose::Detection& det, int idx) {
    const cv::Scalar color((idx * 67) % 255, (idx * 131) % 255, (idx * 211) % 255);

    // 框 + 标签
    cv::rectangle(img, cv::Point(int(det.box[0]), int(det.box[1])),
                  cv::Point(int(det.box[2]), int(det.box[3])), color, 2);
    char label[64];
    std::snprintf(label, sizeof(label), "cls=%d %.2f", det.cls, det.conf);
    cv::putText(img, label, cv::Point(int(det.box[0]), int(det.box[1]) - 5),
                cv::FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv::LINE_AA);

    // 关键点（仅画 per-kpt conf > 0.2 的）
    for (size_t i = 0; i < det.keypoints.size(); ++i) {
        const auto& kp = det.keypoints[i];
        if (kp.conf <= 0.2f) {
            continue;
        }
        cv::circle(img, cv::Point(int(kp.x), int(kp.y)), 3, color, -1, cv::LINE_AA);
    }
    // 骨架
    for (const auto& [a, b] : kSkeleton) {
        const auto& pa = det.keypoints[a];
        const auto& pb = det.keypoints[b];
        if (pa.conf > 0.2f && pb.conf > 0.2f) {
            cv::line(img, cv::Point(int(pa.x), int(pa.y)),
                     cv::Point(int(pb.x), int(pb.y)), color, 2, cv::LINE_AA);
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    const Args args = parseArgs(argc, argv);

    // ---- 1. 加载推理引擎 ----
    ecdetpose::TrtEngine engine(args.enginePath);
    const int H = engine.inputHeight();
    const int W = engine.inputWidth();
    const int K = engine.keypointCount();

    // ---- 2. 读图 + CPU 预处理 ----
    cv::Mat img = cv::imread(args.imagePath, cv::IMREAD_COLOR);
    if (img.empty()) {
        std::cerr << "failed to read image: " << args.imagePath << std::endl;
        return 1;
    }
    std::vector<float> input(3LL * H * W);
    ecdetpose::preprocessImage(img, W, H, input.data());
    if (!args.dumpPath.empty()) {  // 调试：dump 预处理后的输入（float32 CHW）
        FILE* fp = std::fopen(args.dumpPath.c_str(), "wb");
        if (fp) {
            std::fwrite(input.data(), sizeof(float), input.size(), fp);
            std::fclose(fp);
        }
    }

    // ---- 3. GPU 推理 ----
    const std::vector<float> merged = engine.infer(input.data());
    if (!args.dumpPath.empty()) {  // 调试：dump 模型输出 [300, 57]
        FILE* fp = std::fopen((args.dumpPath + ".out").c_str(), "wb");
        if (fp) {
            std::fwrite(merged.data(), sizeof(float), merged.size(), fp);
            std::fclose(fp);
        }
    }

    // ---- 4. CPU 后处理（归一化 → 原图绝对坐标） ----
    const auto dets = ecdetpose::postprocessMerged(
        merged.data(), engine.outputRows(), K, float(img.cols), float(img.rows),
        args.confThresh);

    // ---- 5. 输出 ----
    const int shown = (args.maxDetections > 0) ? std::min(args.maxDetections, int(dets.size()))
                                               : int(dets.size());
    std::printf("image: %s  (%dx%d), detections above conf=%.2f: %zu (show %d)\n",
                args.imagePath.c_str(), img.cols, img.rows, args.confThresh, dets.size(),
                shown);
    for (int i = 0; i < shown; ++i) {
        const auto& d = dets[i];
        int validKpts = 0;
        for (const auto& kp : d.keypoints) {
            if (kp.conf > 0.2f) {
                ++validKpts;
            }
        }
        std::printf("[%d] cls=%d conf=%.3f box=(%.1f, %.1f, %.1f, %.1f) valid_kpts=%d\n",
                    i, d.cls, d.conf, d.box[0], d.box[1], d.box[2], d.box[3], validKpts);
        for (size_t k = 0; k < d.keypoints.size(); ++k) {
            const auto& kp = d.keypoints[k];
            if (kp.conf > 0.2f) {
                std::printf("    kpt[%zu] = (%.1f, %.1f, conf=%.2f)\n", k, kp.x, kp.y,
                            kp.conf);
            }
        }
    }

    // ---- 6. 可视化 ----
    if (!args.drawPath.empty()) {
        for (int i = 0; i < shown; ++i) {
            drawDetection(img, dets[i], i);
        }
        if (!cv::imwrite(args.drawPath, img)) {
            std::cerr << "failed to write: " << args.drawPath << std::endl;
            return 1;
        }
        std::cout << "visualization saved to " << args.drawPath << std::endl;
    }
    return 0;
}
