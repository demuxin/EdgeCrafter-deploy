cv2 所有插值模式都与 PIL 不一致（PIL 用 `x*scale` 坐标约定，cv2 用中心对齐约定，降采样时相位差导致大偏差）。

# ECDetPose 模型 TensorRT C++ 推理移植与部署报告

> 日期：2026-08-06 ~ 2026-08-07
> 目标：将已导出的 ECDetPose ONNX 模型（检测 + 姿态双任务、图内几何关联单输出方案）在 nvrt1012_dev 容器（TensorRT 10.12）内完成 C++ 推理移植，预处理/后处理全部在 CPU 完成，预处理使用 OpenCV。
> 状态：**已完成，数值验证通过（预处理与 Python 参考逐位一致）**
> 补充（2026-08-07）：重新训练模型的导出/构建阶段另发现 bool 位运算导出为 ONNX `BitwiseAnd`、TRT 不支持 bool 输入的问题（见 §4.7），已解决；新引擎为 fp16 混合精度构建。

---

## 1. 任务目标

| 项       | 内容                                                                                                                          |
| -------- | ----------------------------------------------------------------------------------------------------------------------------- |
| 输入     | `.engine` 推理引擎（`/workspace/model_train/EdgeCrafter/trt_infer/ecdetpose.engine`，已由 trtexec 构建）                  |
| 输出     | C++ 推理程序：读图 → CPU 预处理 → GPU 推理 → CPU 后处理 → 检测框 + 17 关键点                                              |
| 精度要求 | 与 Python 参考管线（`torch_inf.py --merged`）数值一致                                                                       |
| 环境     | nvrt1012_dev 容器（TensorRT 10.12.0.36，GPU 为 Turing CC 7.5），代码路径`/workspace/model_train/EdgeCrafter/trt_infer/cpp/` |

## 2. 模型输入输出契约（移植基础）

从 `docs/export_deployment.md` 和导出脚本 `export_onnx.py` 中提取的部署契约：

```
输入: images  [B, 3, 416, 768] float32（NCHW，尺寸固定 = eval_spatial_size，动态 batch）
输出: output  [B, 300, 57] float32
     每行 = [0]类别id | [1:5]框xyxy(归一化) | [5]置信度 | [6:6+3K] 关键点 17×(x, y, per-kpt-conf)
     行序严格按置信度降序；坐标均归一化 [0,1]
```

预处理参考管线（`torch_inf.py`）：`Resize((416,768)) → ToTensor → Normalize(ImageNet)`，直接 resize 无 letterbox。

## 3. 整体方案

```
读图(BGR) → BGR→RGB → Pillow12 语义重采样(768×416) → /255 → ImageNet 归一化 → CHW float32
    → cudaMemcpy H2D → enqueueV3 推理 → cudaMemcpy D2H
    → 后处理: conf 过滤 + 归一化坐标×原图尺寸 → 检测框 + 17 关键点（可选可视化）
```

代码结构（`trt_infer/cpp/`）：

| 文件                         | 职责                                                           |
| ---------------------------- | -------------------------------------------------------------- |
| `src/trt_engine.hpp/.cpp`  | engine 反序列化、IO-tensor API 推理封装（enqueueV3）、插件注册 |
| `src/preprocess.hpp/.cpp`  | CPU 预处理：OpenCV 颜色转换 + 自定义 Pillow 12 语义重采样      |
| `src/postprocess.hpp/.cpp` | CPU 后处理：置信度过滤、坐标缩放、关键点解析                   |
| `src/main.cpp`             | CLI 示例（`--conf/--draw/--max/--dump`）                     |
| `CMakeLists.txt`           | 兼容容器内 TRT 嵌套目录布局                                    |

---

## 4. 遇到的问题与定位过程（按时间线）

### 4.1 问题 1：TRT 头文件找不到（编译失败）

**现象**：容器内 `cmake --build` 报 `NvInfer.h: No such file or directory`。

**定位**：CMake 配置阶段实际已找到头文件（`CMakeCache.txt` 中 `TENSORRT_INCLUDE_DIR=/usr/local/tensorrt/TensorRT-10.12.0.36/include` 正确），但 `target_include_directories` 只加了 `src`，**漏加 `${TENSORRT_INCLUDE_DIR}`**。

**解决**：补上 `${TENSORRT_INCLUDE_DIR} ${OpenCV_INCLUDE_DIRS}`。

### 4.2 问题 2：TRT 10.12 移除了旧 binding API（API 断代）

**现象**：编译报错 `'class nvinfer1::ICudaEngine' has no member named 'getNbBindings'` 等一连串错误。

**定位过程**：

1. 初版代码按 TRT 8.x 惯例编写（`getNbBindings`/`getBindingDimensions`/`enqueueV2`）。
2. 逐个检查 `NvInferRuntime.h` 头文件，发现整个头文件里**根本不存在** `getNbBindings`（grep 零命中）——不是签名变化，是 API 被整体移除。
3. 确认 TRT 10.x 已切换到 **IO-tensor API**：`getNbIOTensors()/getIOTensorName()/getTensorIOMode()/getTensorShape()`，提交用 `setInputShape()/setTensorAddress()/enqueueV3()`（注意 enqueueV3 只接收 stream 一个参数）。

**解决**：用 IO-tensor API 重写引擎封装；同时修复了初版里一处手误（DeviceToHost 拷贝方向写反，`cudaMemcpyAsync` 参数 dst/src 交换）。

### 4.3 问题 3：引擎反序列化失败（ScatterElements 插件未注册）

**现象**：运行时 `failed to deserialize engine`，日志：

```
[TRT] IPluginRegistry::getCreator: Error Code 4: API Usage Error
      (Cannot find plugin: ScatterElements, version: 2, namespace:.)
[TRT] IRuntime::deserializeCudaEngine: ... Cannot deserialize plugin ...
```

**定位**：engine 由 ONNX 转换构建时，`ScatterElements` 算子被 TRT 实现为**插件**（opset 16 的 `ScatterElements(reduction=add)` 导出路径）。反序列化 engine 时必须先加载插件库——trtexec 构建时自动加载了 `libnvinfer_plugin`，而我们的程序没有。

**解决**：CMake 增加 `libnvinfer_plugin` 链接；`TrtEngine::load()` 中反序列化前调用 `initLibNvInferPlugins(&logger, "")`。修复后引擎正常加载：`engine loaded: input 416x768, output [300, 57] (K=17)`。

### 4.4 问题 4：测试图置信度异常（引出预处理不一致的深坑）

**现象**：首次端到端跑通，但街景测试图 300 行输出置信度全部集中在 0.08~0.13、无任何有效关键点——怀疑预处理与训练管线不一致。

**定位过程（关键转折）**：

1. 用**训练机 py311 环境 + onnxruntime 做数值参照**。
2. 参照脚本同时用 PIL 路径（= torch_inf.py）和 cv2 路径（= C++ 初版）预处理并跑同一个 ONNX：
   - **输入差异 max = 1.59（归一化后）** —— 巨大，正常两种实现差异应 < 0.01；
   - 输出差异达 7.0（类别 id 差一个类）。
3. 逐项排查：JPEG 解码两库一致（diff=0）→ **定位到 resize**：PIL BILINEAR vs cv2 INTER_LINEAR 降采样差异 max=91/255、mean=6.2/255，远超实现细节差异范畴。
4. 用 torchvision `F.resize` 做仲裁：**PIL BILINEAR 与 torchvision 完全一致（diff=0.0）**，而 cv2 所有插值模式（LINEAR/EXACT/AREA/CUBIC）均与参考相差 2.9~9.7（mean）——结论：**OpenCV 的 resize 不能用，必须复刻 PIL 的算法**。

**根因分析**：Pillow 11 起 BILINEAR 降采样改为「中心对齐坐标 + 拉伸三角核（抗锯齿）」，与 OpenCV 的 INTER_LINEAR 坐标约定和核形状都不同；torchvision 0.24 对 PIL 图像的 resize 委托给 Pillow，故训练/参考管线实际使用该语义。

PIL BILINEAR 与 torchvision 完全一致（diff 0），而 cv2 INTER_LINEAR 在降采样时偏差巨大。
cv2 所有插值模式都与 PIL 不一致（PIL 用 x*scale 坐标约定，cv2 用中心对齐约定，降采样时相位差导致大偏差）。

### 4.5 问题 5：反推 Pillow 12 重采样算法（逐位复刻）

**过程**：

1. 用合成图反推 PIL 的实际坐标映射。
2. Pillow 12.1 的 BILINEAR 降采样明显带了抗锯齿（输出 23 > 源 0）。
3. **脉冲实验提取核**：在 8px 源上逐位放脉冲、读 4px 输出，解出 4×8 权重矩阵：内点核为 (0.125, 0.375, 0.375, 0.125)，边界核为 (0.429, 0.429, 0.143)——反推出公式（注意心算曾出错：center=0.5×scale 而非 0.5）。
4. **读 Pillow 12.1.0 源码确认**（`src/libImaging/Resample.c`）：
   ```
   center = (xx + 0.5) * (in/out)          # 中心对齐
   support = max(in/out, 1.0)              # 降采样使用拉伸的三角核 = 抗锯齿
   w(tap) = max(1 - |(tap - center + 0.5)/support|, 0)，截断 + 归一化
   定点: k = round(w * 2^22); acc = 2^21 + Σ px*k; out = clamp(acc>>22, 0, 255)
   两遍(uint8 中间结果): 先水平后垂直
   ```
5. **C++ 复刻**（`preprocess.cpp` 的 `computeAxisCoeffs` + 定点重采样，保留 uint8 中间结果保证逐位一致）。

**验证**：真实图 C++ 预处理输出 vs PIL 参考 **max diff = 0.000000，958464 个像素无一差异**。

### 4.6 问题 6：输出差异 8.0 / conf 差 6e-3 是否正常

**现象**：模型输出张量整体 max diff = 8.0（发生在类别 id 列，差一个类），top 检测 conf 差 0.006。

**定位**：用 trtexec 加载 engine 检查运行环境 → **GPU 为 Turing（Compute Capability 7.5）**，无 TF32/FP16 优化空间，engine 为 FP32 精度。差异来源是 TRT 与 ONNX Runtime 的算子实现/融合/浮点重排不同（winograd 等）在深度 attention 网络上的正常累积误差。

**结论**：非缺陷。用真实人物图验证：**top 检测完全一致**（同类、同框、conf 差 ≤ 4e-4），关键点坐标差 ≤ 0.0005（≈0.4px @ 768px 图），对部署无影响。

### 4.7 问题 7：重新训练模型导出 → TRT 构建失败（BitwiseAnd 不支持 bool 输入）

**背景**：模型重新训练后用 `export_onnx.py` 成功导出 ONNX（opset 18），但 trtexec 构建引擎（`--fp16`）解析失败：

```
ModelImporter.cpp:1053: ERROR: onnxOpCheckers.cpp:930 In function checkBitwiseAnd: [8] false
--- Begin node ---
input: "/model/Cast_5_output_0"
input: "/model/Concat_3_output_0"
output: "/model/BitwiseAnd_output_0"
op_type: "BitwiseAnd"
doc_string: "...detpose.py(153): _merge_outputs ..."
--- End node ---
Parsing model failed
```

**定位过程**：

1. 报错节点 `BitwiseAnd` 的 doc_string 指向 `detpose.py:153`——即 `_merge_outputs` 中的 bool 张量 `&` 运算（`valid_sorted & is_first`）。
2. 检查 ONNX 算子语义：在 **opset 18** 下，PyTorch bool 张量的 `&` 被导出为 ONNX `BitwiseAnd` 节点（ONNX 18 扩展了该算子、允许 bool 输入）；而 **TensorRT 的 BitwiseAnd 实现只支持整数类型（int32/int64），bool 输入在算子检查阶段直接失败**（`[8] false` 即元素类型检查不通过）。
3. 旧模型构建未暴露该问题的原因：**两次导出环境的 torch 版本不同**（首次在训练机 conda py311 导出，本次在 `/usr/local/lib/python3.11/dist-packages` 环境导出）——不同 torch 版本对 bool `&` 的 ONNX 算子映射不同，新版本才映射为 `BitwiseAnd`。

**解决**：把 `_merge_outputs` 中 3 处 bool 位运算替换为逻辑运算（数学语义在 bool 张量上完全等价，只影响 ONNX 节点类型，推理数值零变化，无需降 opset）：

| 位置                        | 修改前                                 | 修改后                                                   |
| --------------------------- | -------------------------------------- | -------------------------------------------------------- |
| iou_masked（原 135 行附近） | `matchable.unsqueeze(1) & cls_match` | `torch.logical_and(matchable.unsqueeze(1), cls_match)` |
| 排序键（原 145 行附近）     | `(~valid).float() * 1e9`             | `torch.logical_not(valid).float() * 1e9`               |
| winner（原 153 行附近）     | `valid_sorted & is_first`            | `torch.logical_and(valid_sorted, is_first)`            |

替换后 ONNX 节点变为 `And`（逻辑与，TensorRT 原生支持），**构建成功**。

**构建残余警告说明（均非致命）**：

| 警告                                                                             | 含义                                                                                                                       |
| -------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------- |
| `--precisionConstraints=prefer` 建议加 `--layerPrecision/--layerOutputTypes` | 提示性：prefer 模式未配层精度时退化为整体 fp16 偏好，可忽略                                                                |
| backbone`Expand_1` [MYELIN] 无符合偏好精度的实现，改用最快实现                 | TRT 内部编译器（MYELIN）生成的节点没有 fp16 候选 → 自动回退 fp32（最快实现），**预期行为**，engine 因此变为混合精度 |
| GPU compute time 不稳定（CV 3.68%）                                              | 未锁频/未用`--useSpinWait` 的测量噪声，不影响引擎正确性                                                                  |

**经验沉淀**：bool 张量 `&` 的 ONNX 导出映射依赖 torch 版本（opset 18 起可能导出为 `BitwiseAnd`），换导出环境/升级 torch 后需重新验证构建链路；涉及 bool 逻辑建议直接使用 `torch.logical_and/logical_not`，天然导出为 TRT 原生支持的 `And`。

---

## 5. 最终验证结果

测试图：`personcar.jpg`（810×1080，真实人物）、`abc.jpg`（930×620）

| 验证项       | 方法                                | 结果                                                                     |
| ------------ | ----------------------------------- | ------------------------------------------------------------------------ |
| 预处理一致性 | C++ dump 输入 vs py311 PIL 参考管线 | **max diff = 0.0（逐位一致）**                                     |
| 检测结果     | C++ TRT vs ONNX Runtime 参考        | top 检测一致：`cls=6 conf=0.948 box=(49,396,247,907)`，conf 差 ≤ 4e-4 |
| 关键点       | C++ vs ONNX，第一有效行             | 坐标差 ≤ 0.0005（≈0.4px@768，FP32 正常噪声），17 点全部有效            |
| 可视化       | 像素级检查绘制区域                  | 绘制痕迹精确覆盖检测框与骨架位置                                         |
| 推理性能     | trtexec 参考                        | GPU 单次 ~9.7ms（Turing 7.5，416×768 输入）                             |

## 6. 交付物

```
trt_infer/cpp/
├── CMakeLists.txt          # 构建脚本（自动探测容器 TRT 嵌套目录）
├── README.md               # 构建/运行说明 + 验证记录 + FAQ
└── src/
    ├── trt_engine.hpp/cpp  # TRT 推理封装（IO-tensor API + 插件注册）
    ├── preprocess.hpp/cpp  # CPU 预处理（Pillow 12 语义逐位复刻）
    ├── postprocess.hpp/cpp # CPU 后处理（conf 过滤 + 坐标缩放）
    └── main.cpp            # CLI 示例（--conf/--draw/--max/--dump）
```

构建运行：

```bash
cd /workspace/model_train/EdgeCrafter/trt_infer/cpp
cmake -B build && cmake --build build -j$(nproc)
./build/ecdetpose_trt ../ecdetpose.engine ../personcar.jpg --conf 0.25 --draw out.jpg
```

## 7. 注意事项与后续建议

1. **输入尺寸固定**：engine 输入必须为 416×768（导出时固化，换尺寸需重新导出）。
2. **重采样语义锁定**：`preprocess.cpp` 锁定 Pillow 12.x BILINEAR 语义；若训练环境 Pillow 升级/降级需复核（Pillow 11 起行为改变）。
3. **引擎精度**：旧引擎为 FP32（Turing 无 TF32，验证误差 ≤ 4e-4）；新引擎按 `--fp16 --precisionConstraints=prefer` 构建为**混合精度**——backbone 部分 MYELIN 节点无 fp16 实现自动回退 fp32（构建警告已确认），其余层 fp16，与 fp32 参考的数值差异会大于 FP32 引擎，**建议对关键点坐标做一次实测对比**；若精度不达标用纯 fp32 重建。若换 Ampere+ 显卡构建，注意默认 TF32/FP16 同样引入 ~1e-3 级误差。
4. **batch**：当前按 batch=1 推理；engine 支持动态 batch，后续可扩展（改 `inputDims.d[0]` 即可）。
5. **模型侧现象**：per-keypoint 置信度当前输出全 1.00，与「关节质量分支微调前回退为全 1」文档描述一致，属模型侧行为，与 C++ 代码无关。
