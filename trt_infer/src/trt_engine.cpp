#include "trt_engine.hpp"

#include <NvInferPlugin.h>
#include <cuda_runtime_api.h>

#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace ecdetpose {

void TrtLogger::log(Severity severity, const char* msg) noexcept {
    // 只打印 warning 及以上，避免 info 刷屏
    if (severity <= Severity::kWARNING) {
        std::cerr << "[TRT] " << msg << std::endl;
    }
}

namespace {

// 计算 dims 的元素数（dynamic 维度返回 -1）
int64_t volume(const nvinfer1::Dims& dims) {
    int64_t v = 1;
    for (int i = 0; i < dims.nbDims; ++i) {
        if (dims.d[i] < 0) {
            return -1;
        }
        v *= dims.d[i];
    }
    return v;
}

std::vector<char> readFile(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        throw std::runtime_error("cannot open engine file: " + path);
    }
    const std::streamsize size = f.tellg();
    f.seekg(0, std::ios::beg);
    std::vector<char> buf(size);
    if (size > 0 && !f.read(buf.data(), size)) {
        throw std::runtime_error("failed to read engine file: " + path);
    }
    return buf;
}

}  // namespace

TrtEngine::TrtEngine(const std::string& enginePath) {
    load(enginePath);
    cudaStreamCreate(&stream_);
}

TrtEngine::~TrtEngine() {
    if (stream_) {
        cudaStreamSynchronize(stream_);
        cudaStreamDestroy(stream_);
    }
    for (void* p : deviceBuffers_) {
        if (p) {
            cudaFree(p);
        }
    }
}

void TrtEngine::load(const std::string& enginePath) {
    const std::vector<char> blob = readFile(enginePath);

    // engine 可能包含 ONNX ScatterElements 等插件，必须先注册插件库
    initLibNvInferPlugins(&logger_, "");

    runtime_.reset(nvinfer1::createInferRuntime(logger_));
    if (!runtime_) {
        throw std::runtime_error("failed to create TensorRT runtime");
    }
    engine_.reset(runtime_->deserializeCudaEngine(blob.data(), blob.size()));
    if (!engine_) {
        throw std::runtime_error("failed to deserialize engine: " + enginePath);
    }
    context_.reset(engine_->createExecutionContext());
    if (!context_) {
        throw std::runtime_error("failed to create execution context");
    }

    // ---- 枚举 IO tensor，定位输入/输出 ----
    const int nb = engine_->getNbIOTensors();
    tensorNames_.resize(nb);
    deviceBuffers_.resize(nb, nullptr);
    tensorVolumes_.resize(nb, 0);

    for (int i = 0; i < nb; ++i) {
        const char* name = engine_->getIOTensorName(i);
        tensorNames_[i] = name;
        if (engine_->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT) {
            inputIdx_ = i;
        } else {
            outputIdx_ = i;
        }
    }
    if (inputIdx_ < 0 || outputIdx_ < 0) {
        throw std::runtime_error("engine has no input/output tensor");
    }

    // ---- 输入：动态 batch 置 1；H/W 必须与导出时 eval_spatial_size 一致（静态） ----
    nvinfer1::Dims inputDims = engine_->getTensorShape(tensorNames_[inputIdx_].c_str());
    if (inputDims.nbDims != 4) {
        throw std::runtime_error("unexpected input rank (expect NCHW)");
    }
    inputDims.d[0] = 1;  // batch = 1
    if (!context_->setInputShape(tensorNames_[inputIdx_].c_str(), inputDims)) {
        throw std::runtime_error(
            "setInputShape(batch=1) failed: 检查 engine 构建时的 profile "
            "(minShapes/optShapes/maxShapes 需覆盖 batch=1，参考 README 的 trtexec 命令)");
    }
    inputH_ = inputDims.d[2];
    inputW_ = inputDims.d[3];

    // ---- 每个 IO tensor 按当前输入 shape 分配设备内存 ----
    for (int i = 0; i < nb; ++i) {
        const nvinfer1::Dims dims = context_->getTensorShape(tensorNames_[i].c_str());
        const int64_t vol = volume(dims);
        if (vol <= 0) {
            throw std::runtime_error("tensor has dynamic/zero volume: " + tensorNames_[i]);
        }
        tensorVolumes_[i] = vol;

        const size_t bytes = static_cast<size_t>(vol) * sizeof(float);
        if (cudaMalloc(&deviceBuffers_[i], bytes) != cudaSuccess) {
            throw std::runtime_error("cudaMalloc failed for tensor " + tensorNames_[i]);
        }

        if (i == outputIdx_) {
            outRows_ = static_cast<int>(dims.d[1]);  // [B, N=300, 6+3K]
            outCols_ = static_cast<int>(dims.d[2]);
        }
    }

    std::cout << "[TRT] engine loaded: input " << inputH_ << "x" << inputW_
              << ", output [" << outRows_ << ", " << outCols_ << "] (K=" << keypointCount()
              << ")" << std::endl;
}

std::vector<float> TrtEngine::infer(const float* input) {
    if (input == nullptr) {
        throw std::runtime_error("infer: null input");
    }
    // CPU → GPU：输入拷贝
    const int64_t inVol = tensorVolumes_[inputIdx_];
    cudaMemcpyAsync(deviceBuffers_[inputIdx_], input, inVol * sizeof(float),
                    cudaMemcpyHostToDevice, stream_);

    // TRT 10 IO-tensor API：指定每个 tensor 地址并提交
    const int nb = static_cast<int>(tensorNames_.size());
    for (int i = 0; i < nb; ++i) {
        if (!context_->setTensorAddress(tensorNames_[i].c_str(), deviceBuffers_[i])) {
            throw std::runtime_error("setTensorAddress failed: " + tensorNames_[i]);
        }
    }
    if (!context_->enqueueV3(stream_)) {
        throw std::runtime_error("enqueueV3 failed");
    }

    // GPU → CPU：输出拷贝
    const int64_t outVol = tensorVolumes_[outputIdx_];
    std::vector<float> output(outVol);
    cudaMemcpyAsync(output.data(), deviceBuffers_[outputIdx_], outVol * sizeof(float),
                    cudaMemcpyDeviceToHost, stream_);
    if (cudaStreamSynchronize(stream_) != cudaSuccess) {
        throw std::runtime_error("cudaStreamSynchronize failed");
    }
    return output;
}

}  // namespace ecdetpose
