cmake_minimum_required(VERSION 3.16)
project(ecdetpose_trt LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# ---- 依赖：OpenCV（CPU 预处理/可视化） ----
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs)

# ---- 依赖：CUDA（cudaMalloc / cudaStream 等运行时 API） ----
find_package(CUDAToolkit REQUIRED)

# ---- 依赖：TensorRT（容器内布局：/usr/local/tensorrt/TensorRT-10.12.0.36/ 版本嵌套）----
set(TENSORRT_ROOT "" CACHE PATH "TensorRT 安装根目录（含 include/ 与 lib/）")
file(GLOB _trt_roots
    ${TENSORRT_ROOT}
    /usr/local/tensorrt/TensorRT-*
    /opt/TensorRT/TensorRT-*
)
find_path(TENSORRT_INCLUDE_DIR NvInfer.h
    PATHS
        ${TENSORRT_ROOT}/include
        ${_trt_roots}/include
        /usr/local/tensorrt/include
        /opt/TensorRT/include
        /usr/include/x86_64-linux-gnu
        /usr/include
)
find_library(TENSORRT_LIBRARY nvinfer
    PATHS
        ${TENSORRT_ROOT}/lib
        ${_trt_roots}/targets/x86_64-linux-gnu/lib
        ${_trt_roots}/lib
        /usr/local/tensorrt/lib
        /opt/TensorRT/lib
        /usr/lib/x86_64-linux-gnu
        /usr/lib
)
# libnvinfer_plugin：engine 内含 ONNX ScatterElements 等 plugin，反序列化前需注册
find_library(TENSORRT_PLUGIN_LIBRARY nvinfer_plugin
    PATHS
        ${TENSORRT_ROOT}/lib
        ${_trt_roots}/targets/x86_64-linux-gnu/lib
        ${_trt_roots}/lib
        /usr/local/tensorrt/lib
        /opt/TensorRT/lib
        /usr/lib/x86_64-linux-gnu
        /usr/lib
)
if(NOT TENSORRT_INCLUDE_DIR OR NOT TENSORRT_LIBRARY)
    message(FATAL_ERROR "TensorRT 头文件或库未找到，用 -DTENSORRT_ROOT=<trt路径> 指定")
endif()
# 运行期加载 nvinfer 动态库（版本嵌套布局不在 ld 搜索路径时）
get_filename_component(TENSORRT_LIB_DIR ${TENSORRT_LIBRARY} DIRECTORY)
set(CMAKE_BUILD_RPATH ${TENSORRT_LIB_DIR} ${CMAKE_BUILD_RPATH})

add_executable(ecdetpose_trt
    src/main.cpp
    src/trt_engine.cpp
    src/preprocess.cpp
    src/postprocess.cpp
)

target_include_directories(ecdetpose_trt PRIVATE src ${TENSORRT_INCLUDE_DIR} ${OpenCV_INCLUDE_DIRS})
target_link_libraries(ecdetpose_trt PRIVATE
    ${TENSORRT_LIBRARY}
    ${TENSORRT_PLUGIN_LIBRARY}
    CUDA::cudart
    ${OpenCV_LIBS}
)
target_compile_options(ecdetpose_trt PRIVATE -O2 -Wall)
