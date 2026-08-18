#pragma once

#include <NvInfer.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ecdetpose {

// TensorRT 日志回调（抑制 info 级别以下噪声）
class TrtLogger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override;
};

// ECDetPose TensorRT 推理封装（TensorRT 10.x IO-tensor API：enqueueV3）：
//   - 从 .engine 文件反序列化（推理机已构建好的引擎）
//   - 输入 [B, 3, H, W] float32（B 取 1，动态 batch 引擎按 profile 校验）
//   - 输出 [B, 300, 6+3K] float32，CPU 端拿到原始张量后由 postprocessMerged 解析
class TrtEngine {
public:
    // @param enginePath .engine 文件路径
    TrtEngine(const std::string& enginePath);
    ~TrtEngine();
    TrtEngine(const TrtEngine&) = delete;
    TrtEngine& operator=(const TrtEngine&) = delete;

    // 推理单张预处理好的图像（CHW、RGB、float32）
    // @param input 长度 3*inputHeight()*inputWidth() 的归一化像素
    // @return      行主序输出 [N, 6+3K]（N=300）
    std::vector<float> infer(const float* input);

    // ---- 元信息（与导出配置 eval_spatial_size / num_body_points 对应）----
    int inputHeight() const { return inputH_; }
    int inputWidth() const { return inputW_; }
    int outputRows() const { return outRows_; }
    int outputCols() const { return outCols_; }
    int keypointCount() const { return (outCols_ - 6) / 3; }  // K = (57-6)/3 = 17

private:
    void load(const std::string& enginePath);

    TrtLogger logger_;
    std::unique_ptr<nvinfer1::IRuntime> runtime_;
    std::unique_ptr<nvinfer1::ICudaEngine> engine_;
    std::unique_ptr<nvinfer1::IExecutionContext> context_;

    int inputH_ = 0;
    int inputW_ = 0;
    int outRows_ = 0;
    int outCols_ = 0;

    std::vector<std::string> tensorNames_;   // IO tensor 名（索引与 getIOTensorName 一致）
    int inputIdx_ = -1;
    int outputIdx_ = -1;
    std::vector<void*> deviceBuffers_;       // 每个 IO tensor 的设备端 buffer
    std::vector<int64_t> tensorVolumes_;     // 每个 tensor 的元素数
    cudaStream_t stream_ = nullptr;
};

}  // namespace ecdetpose
