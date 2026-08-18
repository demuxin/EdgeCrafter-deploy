# ECDetPose TensorRT C++ 推理示例

CPU 预处理（OpenCV）+ GPU 推理（TensorRT 10.x）+ CPU 后处理 的单图推理程序，输出检测框 + 17 关键点。

## 依赖

- TensorRT 10.x（容器 nvrt1012_dev：`/usr/local/tensorrt/TensorRT-10.12.0.36/`）
- CUDA（runtime API，cudart）
- OpenCV（`core / imgproc / imgcodecs`）

## 编译（在 nvrt1012_dev 容器内）

```bash
cd /workspace/model_train/EdgeCrafter/trt_infer/cpp
cmake -B build -DCMAKE_BUILD_TYPE=Release     # 若 TRT 不在默认搜索路径: -DTENSORRT_ROOT=<trt根目录>
cmake --build build -j$(nproc)
```

## 运行

```bash
./build/ecdetpose_trt ../ecdetpose.engine /path/to/image.jpg --conf 0.25 --draw out.jpg
```

参数：

| 参数     | 默认  | 说明                                        |
| -------- | ----- | ------------------------------------------- |
| `--conf` | 0.25  | 检测置信度过滤阈值（对应 torch_inf 的 `--det-thresh`） |
| `--draw` | 无    | 可视化输出路径（框 + 骨架）                 |
| `--max`  | 0     | 最多输出目标数（0 = 全部，行已按置信度降序） |
| `--dump` | 无    | 调试：dump 预处理输入 float32 CHW（+`.out` 为模型输出） |

## 预处理：与 torch_inf.py 逐位一致

参考管线为 `T.Resize((416,768)) → T.ToTensor() → T.Normalize(ImageNet)`，其中 torchvision 0.24 对 PIL 图像的 resize 委托给 **Pillow 12 BILINEAR**。

**关键发现：不能用 `cv::resize(INTER_LINEAR)`** —— 两者在降采样时行为差异巨大（实测 max diff 91/255）：
Pillow 12 的 BILINEAR 降采样使用**中心对齐坐标 + 拉伸三角核（抗锯齿）**，且用定点运算（`PRECISION_BITS=22`）保持 uint8 中间结果。

`preprocess.cpp` 完整复刻该算法（`computeAxisCoeffs` + 两遍定点重采样），已在真实图像上验证**与 PIL 参考逐位一致（max diff = 0.0）**：

| 步骤          | Python 参考（torch_inf.py） | C++ 实现                                    |
| ------------- | --------------------------- | ------------------------------------------- |
| 颜色/重采样   | PIL `convert('RGB')` + `resize(..., BILINEAR)` | `cv::cvtColor` + 自定义 Pillow 12 语义重采样（定点，uint8 中间结果） |
| 归一化        | `ToTensor` + `Normalize`    | `/255` → `(x - mean)/std`，CHW float32     |
| 推理          | `model(tensor)`             | `TrtEngine::infer()`（batch=1，enqueueV3） |
| 后处理        | `_infer_merged`             | `postprocessMerged()`：conf 过滤、归一化坐标 × 原图尺寸 |

> 若训练环境的 Pillow 升级，重采样语义可能变化（Pillow 11 起 BILINEAR 降采样带抗锯齿）；本实现锁定 Pillow 12.x 语义。

## 已验证（2026-08，Turing CC7.5，FP32 engine）

- `personcar.jpg`：检测 `cls=6 conf=0.948 box=(49,396,247,907)` + 17 有效关键点；C++ vs ONNX 参考 top 检测一致，conf 差 ≤ 4e-4，关键点坐标差 ≤ 0.0005（≈0.4px@768，TRT FP32 重排正常噪声）
- 可视化（框 + COCO 骨架）绘制位置与检测结果精确对应

## 输入输出规格（与导出配置一致）

- 输入：`[1, 3, 416, 768]` float32（NCHW），**尺寸固定** = `eval_spatial_size`（部署注意事项 9：换尺寸需重新导出）
- 输出：`[1, 300, 57]` float32，行 = `[cls | xyxy归一化 | conf | 17×(x,y,per-kpt-conf)]`，按置信度降序
- 坐标均为 [0,1] 归一化，后处理按原图尺寸缩放

## 常见问题

**`setInputShape(batch=1) failed`**：engine 构建时的 profile 不含 batch=1。用 trtexec 重新构建（minShapes 必须 ≤ 1）：

```bash
trtexec --onnx=ecdetpose.onnx --saveEngine=ecdetpose.engine \
        --minShapes=images:1x3x416x768 --optShapes=images:1x3x416x768 \
        --maxShapes=images:4x3x416x768
```

**反序列化报 plugin 找不到（ScatterElements）**：engine 内含 ONNX ScatterElements 插件，需要 `libnvinfer_plugin` 并调用 `initLibNvInferPlugins()`（`trt_engine.cpp` 已处理）。

**输出全零 / 关键点全 0**：① 输入尺寸不是 416×768；② 预处理与 Python 不一致（详见 docs/export_deployment.md FAQ Q3）。
