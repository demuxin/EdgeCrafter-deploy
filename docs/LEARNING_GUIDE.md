# EdgeCrafter 学习指南（小白向）

> 目标：从零系统学习 ECDet / ECPose / ECDetPose 的网络结构、训练与推理流程。
> 本指南假设你：会用 Python、会 `print` 调试、但对深度学习框架和 DETR 家族了解不多。
> 配套参考：[ARCHITECTURE_ANALYSIS.md](./ARCHITECTURE_ANALYSIS.md)（模型结构详解，**学习时随时对照**）。

---

## 目录

1. [学习路线总览](#1-学习路线总览)
2. [前置知识准备](#2-前置知识准备)
3. [项目地图：三个子项目与代码结构](#3-项目地图三个子项目与代码结构)
4. [模型结构学习路径（核心章节）](#4-模型结构学习路径核心章节)
5. [训练流程学习路径](#5-训练流程学习路径)
6. [推理与部署流程学习路径](#6-推理与部署流程学习路径)
7. [关键概念术语表（小白向）](#7-关键概念术语表小白向)
8. [动手练习清单](#8-动手练习清单)
9. [调试技巧与常见问题](#9-调试技巧与常见问题)
10. [文档索引](#10-文档索引)

---

## 1. 学习路线总览

| 阶段                    | 内容                                       | 建议时间 | 阶段产出（能回答的问题）                        |
| ----------------------- | ------------------------------------------ | -------- | ----------------------------------------------- |
| **0. 准备**       | 环境搭建、PyTorch 基础、DETR 概念          | 3~5 天   | 能跑通`torch_inf.py` 出一张推理图             |
| **1. 总览**       | 三个子项目关系、配置系统、代码地图         | 1~2 天   | "输入一张图，代码怎么走到模型"                  |
| **2. 模型结构**   | backbone → encoder → 两个 decoder 逐步读 | 5~7 天   | "每个模块输入输出形状是什么、为什么这么设计"    |
| **3. 训练流程**   | 训练循环、匹配、损失、评估                 | 3~5 天   | "一个 batch 的数据如何变成 loss，loss 如何回传" |
| **4. 推理/部署**  | deploy 模式、后处理、ONNX 导出             | 2~3 天   | "训练模型和部署模型有什么区别"                  |
| **5. 实验方法论** | 五轮实验复盘（选学）                       | 1~2 天   | "为什么 ROI 方案失败，实验怎么设计"             |

**学习原则（最重要的一条）**：不要从头到尾线性读代码。**用"数据流"驱动**——拿一张图，跟着它的形状变化走完一遍 forward，再倒回去看每个模块的细节。

---

## 2. 前置知识准备

### 2.1 PyTorch 最低要求（能看懂代码即可）

- **张量形状**：`[B, C, H, W]` = 批量 × 通道 × 高 × 宽；`[B, N, C]` = 批量 × 序列长度 × 特征维度（Transformer 的常用格式）
- **`nn.Module` 的 `__init__` 和 `forward`**：`__init__` 定义层，`forward` 定义数据怎么流
- **`model(x)` 调用的是 `forward`**；`model.eval()` / `model.train()` 切换 BN/Dropout 行为
- **`torch.randn`、`x.shape`、`print(x.shape)`**——你的调试三板斧
- **`register_buffer` 和 `nn.Parameter`**：buffer 不进梯度（如锚点、位置编码），Parameter 参与训练
- 遇到不懂的算子（`gather`/`scatter`/`index_select`）就写个小例子跑一下

### 2.2 DETR 家族核心概念（先看这篇再看代码）

DETR（Detection Transformer）把目标检测变成了**集合预测**：

- **Query（查询）**：固定数量（如 300 个）的可学习"问题"，每个 query 负责"找出一个物体"。检测 = 让每个 query 输出"这里有没有物体 + 框在哪"
- **Encoder-Decoder**：图像特征进 encoder，query 进 decoder，decoder 通过 cross-attention 从图像特征里"取信息"
- **Hungarian 匹配**：训练时，把预测的 300 个结果和标注的 N 个物体做"最优配对"（一对一），只有配对上的 query 才算正样本——这就是"集合预测"训练的关键
- **无 NMS**：因为是一对一匹配训练，推理时天然每个物体一个框，不需要非极大值抑制
- **Two-stage（两阶段）**：先用 encoder 输出选 top-k 个"候选位置"作为 query 的初始锚点（DETR 家族的高效变体）
- **Denoising（去噪训练）**：把标注加噪声后当"已知答案"喂给 decoder 一起训练，加速收敛

### 2.3 工具准备

```bash
# 运行环境（训练机）
conda activate py311        # 本项目常用环境
python -c "import torch; print(torch.__version__)"

# 三个常用调试手段
python -c "from engine.core import YAMLConfig; cfg = YAMLConfig('configs/ecdetpose/ecdetpose.yml'); print(cfg.yaml_cfg.keys())"
python -m py_compile <文件>            # 语法检查
```

---

## 3. 项目地图：三个子项目与代码结构

### 3.1 三个子项目的关系

| 子项目         | 功能                      | 模型类                | 特点                          |
| -------------- | ------------------------- | --------------------- | ----------------------------- |
| `ecdetseg/`  | 目标检测（+可选分割）     | `ECDet` / `ECSeg` | 最基础的版本，先读它          |
| `ecpose/`    | 人体姿态估计（17 关键点） | `ECPose`            | 单任务姿态                    |
| `ecdetpose/` | 检测 + 姿态多任务         | `ECDetPose`         | 合并版，共享 backbone/encoder |

**学习顺序建议：先读 `ecdetseg`（单任务最简单）→ 再读 `ecpose` → 最后读 `ecdetpose`（多任务组合）**。三个项目的模型代码高度相似，读一遍等于读三遍。

### 3.2 代码地图（ecdetpose 为例，其余两个类似）

```
ecdetpose/
├── train.py                              # 训练/验证入口（--test-only 只验证）
├── configs/ecdetpose/ecdetpose.yml       # 主配置：模型结构 + 数据 + 优化器全在这
├── engine/
│   ├── core/                             # 配置系统（registry + 注入）
│   │   ├── workspace.py                  #   register/create：按名字建模块
│   │   ├── yaml_config.py                #   YAMLConfig：yaml → 配置对象
│   │   └── yaml_utils.py                 #   yaml 加载/合并
│   ├── edgecrafter/                      # ★ 模型代码都在这（核心）
│   │   ├── modeling.py                   #   ECDet/ECSeg 入口（最简模型定义）
│   │   ├── detpose.py                    #   ECDetPose 入口（多任务版）
│   │   ├── ecpose.py                     #   ECPose 入口（ecpose 项目里）
│   │   ├── ecvit.py                      #   ★ Backbone：ViTAdapter
│   │   ├── hybrid_encoder.py             #   ★ Encoder：HybridEncoder
│   │   ├── decoder.py                    #   ★ 检测 Decoder：ECTransformer
│   │   ├── detrpose_transformer.py       #   ★ 姿态 Decoder：DETRTransformer
│   │   ├── matcher.py                    #   检测 Hungarian 匹配
│   │   ├── detrpose_matcher.py           #   姿态 Hungarian 匹配
│   │   ├── criterion.py                  #   检测损失（ECCriterion）
│   │   ├── detrpose_criterion.py         #   姿态损失（DETRPoseCriterion）
│   │   ├── postprocessor.py              #   检测后处理（topk/坐标还原）
│   │   ├── detrpose_postprocesses.py     #   姿态后处理
│   │   ├── denoising.py / dn_component.py  # 去噪训练（CDN）
│   │   ├── ms_deform_attn.py             #   可变形注意力
│   │   └── utils.py / box_ops.py         #   工具（坐标转换、IoU 等）
│   ├── data/                             # 数据集、数据增强、dataloader
│   ├── solver/                           # ★ 训练循环
│   │   ├── _solver.py                    #   BaseSolver 基类
│   │   └── detpose_solver.py             #   多任务训练循环（fit/train_one_epoch/evaluate）
│   ├── misc/                             # 工具：logger、dist（分布式）、关键点损失
│   └── optim/                            # 优化器、EMA、lr 调度
├── tools/
│   ├── inference/torch_inf.py            # ★ 推理可视化（最简单入口）
│   └── deployment/export_onnx.py         # ONNX 导出
└── scripts/                              # 训练/推理脚本（bash 封装）
```

**快速自测**：说出上面每个文件"输入是什么、输出是什么"——说不出的就是下一步要读的。

### 3.3 配置系统：yaml 怎么变成模型（必须先懂）

配置文件里写的是**字符串和数字**，模型代码是**类和函数**，两者靠 `engine/core/workspace.py` 的注册机制连接：

```yaml
# ecdetpose.yml 里的一段
ECDetPose:
  backbone: ViTAdapter        # ← 字符串"ViTAdapter"
  encoder: HybridEncoder      # ← 会在注册表里找到同名类
  det_decoder: ECTransformer
  pose_decoder: DETRTransformer
```

```python
# detpose.py 里
class ECDetPose(nn.Module):
    __inject__ = ["backbone", "encoder", "det_decoder", "pose_decoder"]
    # ↑ 声明：构造时这四个参数由配置注入
```

**工作机制**（[workspace.py](ecdetpose/engine/core/workspace.py) 的 `register`/`create`）：

1. 每个模型类用 `@register()` 装饰器登记到全局注册表（`GLOBAL_CONFIG`），同时记录它的 `__init__` 参数名和默认值
2. 读取 yaml 时，`ECDetPose` 配置段里的键 `backbone: ViTAdapter` 被理解为"用名为 ViTAdapter 的类来构造 backbone"
3. `create()` 递归构造：`ViTAdapter` 配置段里的参数（`embed_dim`、`num_heads` 等）传给 `ViTAdapter.__init__`

```python
# 手动等价的构造过程（理解后你就懂了配置注入）
backbone = ViTAdapter(embed_dim=384, num_heads=6, ...)   # 配置里的参数
encoder  = HybridEncoder(in_channels=[256,256,256], ...)
model = ECDetPose(backbone=backbone, encoder=encoder, det_decoder=..., pose_decoder=...)
```

**验证方法**：随便改一个配置参数（如 `num_queries: 60 → 100`），跑推理看输出形状变化——形状变了就说明注入机制生效。

---

## 4. 模型结构学习路径（核心章节）

> 本章逐步带你读模型，每步给出：**看哪个文件哪几行 → 预期理解什么 → 对照 ARCHITECTURE_ANALYSIS.md 哪一节**。
> 全程拿着 [ARCHITECTURE_ANALYSIS.md](./ARCHITECTURE_ANALYSIS.md) 对照——它就是为你画的"地图"。

### 4.1 读代码方法论：入口 → 数据流 → 细节

```
第 1 步 找入口：模型类的 forward 方法（数据流起点）
第 2 步 画数据流：用 print(x.shape) 在 forward 的每个关键步骤打印形状
         （backbone 输出什么形状 → encoder 输出什么 → decoder 输出什么）
第 3 步 对照配置：每个子模块的配置段（embed_dim / num_layers 等）和 __init__ 参数一一对应
第 4 步 倒回去读细节：只读"数据流上真正被用到"的代码，忽略旁支
```

**最重要的技巧**：写一个小脚本，实例化模型，喂假数据，打印每层形状：

```python
# debug_shapes.py（在 ecdetpose/ 下运行）
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from engine.core import YAMLConfig

cfg = YAMLConfig('configs/ecdetpose/ecdetpose.yml')
model = cfg.model.eval()          # 构建模型（配置注入在这里发生）
x = torch.randn(1, 3, 640, 640)   # 假输入：1 张 640x640 图
with torch.no_grad():
    feats = model.forward_features(x)   # backbone + encoder
    for i, f in enumerate(feats):
        print(f'feat[{i}]:', tuple(f.shape))     # 期望 [1,256,H/8,W/8] 等
    out = model(x)
    print('det:', {k: tuple(v.shape) for k, v in out['det'].items() if isinstance(v, torch.Tensor)})
    print('pose:', {k: tuple(v.shape) for k, v in out['pose'].items() if isinstance(v, torch.Tensor)})
```

### 4.2 第一步：从模型入口开始（30 分钟）

**读**：[ecdetseg/engine/edgecrafter/modeling.py](ecdetseg/engine/edgecrafter/modeling.py)（30 行，最简单的版本）

```
_ECBase.forward_features:  x → backbone(x) → encoder(x) → 返回特征
ECDet.forward:             x → forward_features(x) → decoder(x, targets)
```

**对照**：ARCHITECTURE_ANALYSIS.md §2.1 和 §4.1。

**预期理解**：

- 模型 = 三段式：**backbone（提特征）→ encoder（融合特征）→ decoder（出预测）**
- `targets` 只在训练时传入（推理时 None）
- 多任务版 `ECDetPose`（[detpose.py](ecdetpose/engine/edgecrafter/detpose.py)）就是**把 decoder 换成两个**：`det_decoder` + `pose_decoder`，backbone/encoder 共享

### 4.3 第二步：Backbone — ViTAdapter（1 天）

**读**：[ecdetseg/engine/edgecrafter/ecvit.py](ecdetseg/engine/edgecrafter/ecvit.py)

**读法**（先粗后细）：

1. 找到 `class ViTAdapter` 的 `forward`——看它返回什么（3 层多尺度特征）
2. `__init__` 里分两大块：**ViT 主干**（`interaction_indexes` 指定的中间层）和 **多尺度投影**（把 ViT 输出投影到 256 维 + 上/下采样成 3 个尺度）
3. 用 debug_shapes.py 打印 `forward_features` 的输出形状

**对照**：ARCHITECTURE_ANALYSIS.md §5.1（ViTAdapter 详解）和 §2.2 数据流图。

**关键概念**：

- **Patch Embedding**：把图像切成小块（patch），每个 patch 变成向量——图像 → 序列
- **RoPE 位置编码**（`RopePositionEmbedding`）：告诉 Transformer 每个 patch 在图像里的位置
- **多尺度**：检测/姿态需要"大物体看整体、小物体看细节"，所以输出 stride 8/16/32 三层特征
- 配置对照：`ecdetpose.yml` 里 `ViTAdapter: embed_dim: 384, num_heads: 6, interaction_indexes: [10, 11]`

### 4.4 第三步：Encoder — HybridEncoder（半天）

**读**：[ecdetseg/engine/edgecrafter/hybrid_encoder.py](ecdetseg/engine/edgecrafter/hybrid_encoder.py)

**读法**：直接看 `HybridEncoder.forward`（L414 附近），它做三件事：

1. **Intra-scale Transformer**（`self.encoder`）：在最粗层上做全局自注意力（`use_encoder_idx: [2]` 指定哪层做）
2. **FPN（自顶向下）**：`lateral_convs` + `fpn_blocks`——把高层语义往下传，逐层上采样融合
3. **PAN（自底向上）**：`downsample_convs` + `pan_blocks`——把低层细节往上传

**对照**：ARCHITECTURE_ANALYSIS.md §5.2。

**关键概念**：

- **FPN/PAN**：特征金字塔网络/路径聚合——多尺度特征融合的标准结构
- **Fuse Block = RepNCSPELAN4**：YOLO 风格的轻量卷积块（`csp_type: csp2`）
- **ConvNormLayer_fuse**：Conv+BN+激活 的封装，**注意它有 `convert_to_deploy`——推理时把 BN 折叠进 Conv**（后面 deploy 章节再讲）

### 4.5 第四步：检测 Decoder — ECTransformer（2 天，最难）

**读**：[ecdetseg/engine/edgecrafter/decoder.py](ecdetseg/engine/edgecrafter/decoder.py)

**读法（按 forward 的执行顺序）**：

1. `ECTransformer.forward`（L717）——总入口，先看它调用了什么
2. `_get_encoder_input`：3 层特征 → 展平成 1 条序列 `[B, ΣHW, 256]`（Transformer 的输入格式）
3. `_get_decoder_input`（L644）：**两阶段选择**——`enc_score_head` 给每个位置打分，`_select_topk` 选 top-300 作为 query 的初始锚点
4. `denoising`（CDN）：给标注加噪声当"已知答案"（`get_contrastive_denoising_training_group`）
5. `self.decoder`（`TransformerDecoder.forward`，L325）：**核心循环**，逐层：
   - `layer()` = 自注意力 → 可变形交叉注意力 → Gate → FFN（`TransformerDecoderLayer`）
   - 每层输出 `pred_corners`（离散分布）→ `Integral` 积分成连续坐标 → `distance2bbox` 得到框
   - `LQE` 估计质量分数
6. 输出：`pred_logits`（类别）、`pred_boxes`（框）、辅助输出（每层的中间结果，供辅助损失用）

**对照**：ARCHITECTURE_ANALYSIS.md §2.2 数据流图 + §5.3。

**关键概念**（对照术语表 §7）：

- Query 从哪来：两阶段选择（encoder 打分 topk）
- FDR：框不是直接回归 4 个数，而是预测一个**离散分布**再积分（精度更高）
- 可变形注意力（`MSDeformableAttention`）：注意力只采样"参考点附近的少量点"（`num_points: [3,6,3]`），省计算

### 4.6 第五步：姿态 Decoder — DETRTransformer（1 天）

**读**：[ecpose/engine/edgecrafter/detrpose_transformer.py](ecpose/engine/edgecrafter/detrpose_transformer.py)（或 ecdetpose 的同名文件）

**和检测 decoder 的对比学习法**（你已经懂检测了，姿态就是"找差异"）：

| 对比项     | 检测 ECTransformer   | 姿态 DETRTransformer                                                                       |
| ---------- | -------------------- | ------------------------------------------------------------------------------------------ |
| 预测对象   | 框 [B,300,4]         | 17 个关键点 [B,60,34]                                                                      |
| Query 数量 | 300                  | 60                                                                                         |
| Query 结构 | 1 个 token/query     | **18 个 token/query**（1 个实例全局 token + 17 个关键点 token）                      |
| 自注意力   | 普通 self-attn       | **within-instance**（同一个人 18 个点之间）+ **across-instance**（不同人之间） |
| 两阶段     | enc_bbox_head 预测框 | `enc_pose_embed` 预测初始关键点                                                          |
| FDR 对象   | distance2bbox        | `distance2pose`（关键点也是分布回归）                                                    |
| LQE        | 从分布 topk          | `grid_sample` 在特征图上采样关键点位置                                                   |

**读法**：`DETRTransformer.forward`（L621 附近）→ 两阶段（topk 选 60 位置 → enc_pose_embed 预测初始关键点）→ query 构造（`keypoint_embedding` + `instance_embedding`）→ decoder 循环（`DeformableTransformerDecoderLayer`，L176）→ 输出 `pred_keypoints`。

**对照**：ARCHITECTURE_ANALYSIS.md §3.3 数据流 + §5.4。

### 4.7 里程碑自测（读完第 4 章你应该能回答）

1. 输入 `[1,3,640,640]` 的图，backbone 输出什么形状？encoder 呢？
2. 300 个检测 query 是怎么来的？（两阶段 topk）
3. 60 个姿态 query 的结构是什么？（18 tokens = 1 全局 + 17 关键点）
4. FDR 是什么？为什么框/点用分布回归？
5. `targets` 在训练和推理时分别是什么？

---

## 5. 训练流程学习路径

### 5.1 入口 train.py

**读**：[ecdetpose/train.py](ecdetpose/train.py)（63 行）

```
main():
  YAMLConfig(args.config)        # 读配置
  TASKS[cfg.yaml_cfg["task"]]    # task: det_pose → DetPoseSolver
  solver.fit() 或 solver.val()   # 训练或只验证（--test-only）
```

**对照**：配置里 `task: det_pose` 决定了用哪个 solver（`engine/solver/detpose_solver.py` 的注册）。

### 5.2 训练循环 solver.fit()

**读**：[ecdetpose/engine/solver/detpose_solver.py](ecdetpose/engine/solver/detpose_solver.py)

```
fit() 的核心循环（每 epoch）：
  train_one_epoch()        # 训练一个 epoch
  evaluate()               # 在验证集上评估
  联合分数更新 best.pth    # S = 0.6×bbox_AP + 0.4×kpts_AP
  保存 checkpoint          # last.pth / checkpointXXXX.pth
```

**读 `train_one_epoch` 的要点**：

- 每个 batch：`samples, targets = next(iter(data_loader))` → `outputs = model(samples, targets)` → `losses = criterion(outputs, targets)` → `loss.backward()` → `optimizer.step()`
- **EMA**（`use_ema: True`）：维护一个滑动平均的模型副本，评估用 EMA 版
- **AMP**（`use_amp: True`）：混合精度训练

### 5.3 损失是怎么算的（criterion）

**对照**：ARCHITECTURE_ANALYSIS.md §2.3（检测损失表）和 §3.4（姿态损失表）。

**读法**：

1. 检测：`criterion.py` 的 `ECCriterion.forward`——先 `matcher(outputs, targets)` 做配对，再逐项算 `loss_mal` / `loss_bbox` / `loss_giou` / `loss_fgl` / `loss_ddf`
2. 姿态：`detrpose_criterion.py` 的 `DETRPoseCriterion.forward`——`loss_vfl`（以 OKS 为软标签的类别损失）/ `loss_keypoints`（L1）/ `loss_oks`
3. 多任务组合：`detpose_criterion.py` 的 `MultiTaskCriterion`——两个 criterion 的结果加权重拼接

**关键理解**：

- **没有匹配就没有损失**：预测先和标注配对（`matcher`），配对上的算正样本损失，没配上的算背景损失
- **辅助损失**：decoder 每层的中间输出都算一遍损失（`aux_outputs`），帮助梯度传导
- **CDN 损失**：去噪 query 也有对应的损失（`dn_outputs`）

### 5.4 匹配器（matcher）

**读**：[ecdetseg/engine/edgecrafter/matcher.py](ecdetseg/engine/edgecrafter/matcher.py)（检测）和 [ecpose/engine/edgecrafter/detrpose_matcher.py](ecpose/engine/edgecrafter/detrpose_matcher.py)（姿态）

- 检测代价 = 类别代价（Focal 风格）+ 框 L1 + GIoU
- 姿态代价 = 类别代价 + 关键点 L1（只算可见点）+ OKS
- 用 `scipy.optimize.linear_sum_assignment`（匈牙利算法）求全局最优配对

### 5.5 评估（evaluate）

**读**：`detpose_solver.py` 的 `evaluate`（L336 附近）

```
model.eval() → 跑完验证集 → 收集预测
  → postprocessor 转 COCO 格式（框/关键点/分数）
  → coco_evaluator 计算 bbox AP 和 keypoints AP
```

**注意**：评估走的是推理路径（`model(samples)`），`model.eval()` 后 `self.training=False`。

### 5.6 里程碑自测

1. `loss.backward()` 之前发生了什么（数据流）？
2. 为什么需要 Hungarian 匹配？
3. 联合分数 `best_score_weights` 在哪定义、怎么用？
4. EMA 在什么时候用？

---

## 6. 推理与部署流程学习路径

### 6.1 推理模式 vs 训练模式

|                        | 训练               | 推理                                               |
| ---------------------- | ------------------ | -------------------------------------------------- |
| model.train() / eval() | train              | eval                                               |
| CDN 去噪               | 开                 | 关                                                 |
| 两阶段选择             | 实时算             | 用预计算锚点（`eval_spatial_size` 固定输入尺寸） |
| 每层输出               | 全保留（辅助损失） | 只留最后一层                                       |

### 6.2 deploy 模式（convert_to_deploy）

**读**：`detpose.py` 的 `deploy()` → 每个子模块的 `convert_to_deploy`

关键优化（部署前的"瘦身"）：

1. **BN 折叠**（`ConvNormLayer_fuse.convert_to_deploy`）：Conv+BN 合成一个 Conv——省一层计算
2. **层裁剪**（decoder 的 `convert_to_deploy`）：训练时保留所有层（辅助损失用），推理只留最后一层
3. **预计算**：weighting function、锚点等在部署时算好存 buffer

### 6.3 后处理（postprocessor）

**读**：[ecdetpose/engine/edgecrafter/postprocessor.py](ecdetpose/engine/edgecrafter/postprocessor.py)（检测）和 `detrpose_postprocesses.py`（姿态）

- 检测：`pred_logits` sigmoid → 取 top-300 → `cxcywh → xyxy` → 乘以原图尺寸（归一化坐标 → 像素坐标）
- 姿态：top-60 → 关键点缩放 + 补 vis=1

### 6.4 推理可视化 torch_inf.py

**读**：[ecdetpose/tools/inference/torch_inf.py](ecdetpose/tools/inference/torch_inf.py)

```
build_model: 加载 checkpoint → model.deploy() → postprocessor.deploy()
infer:       图像 → transforms（resize/normalize）→ model → postprocessor → 结果
draw_to_numpy: 画框 + 画关键点骨架
```

### 6.5 ONNX 导出

**读**：[docs/export_deployment.md](./export_deployment.md)（完整部署链路）和 [ecdetpose/tools/deployment/export_onnx.py](ecdetpose/tools/deployment/export_onnx.py)

完整链路：**单图验证 → 导出 → 结构检查 → 端到端一致性 → 简化**，文档里每一步都有命令。

### 6.6 里程碑自测

1. `model.deploy()` 和 `model.eval()` 有什么区别？
2. 后处理做了哪几件事？
3. merged 单输出的行布局是什么？

---

## 7. 关键概念术语表（小白向）

| 术语                                                  | 一句话解释                                               | 在代码哪里                                           |
| ----------------------------------------------------- | -------------------------------------------------------- | ---------------------------------------------------- |
| **Query**                                       | 固定数量的可学习"问题"，每个负责找一个物体/一个人        | decoder 的输入序列                                   |
| **Reference Point（参考点）**                   | query 的初始位置（框中心/关键点），decoder 围绕它精化    | `ref_points_unact` / `refpoint_pose`             |
| **Two-stage**                                   | 先用 encoder 打分选 top-k 位置当锚点（而不是随机初始化） | `_get_decoder_input` / `enc_out_class_embed`     |
| **FDR（Fine-grained Distribution Refinement）** | 框/关键点用"离散分布 + 积分"回归，而非直接回归坐标       | `Integral` + `distance2bbox` / `distance2pose` |
| **Integral**                                    | softmax(分布) × 权重函数 → 连续坐标                    | `Integral.forward`                                 |
| **CDN（对比去噪）**                             | 给 GT 加噪声当"已知答案"一起训练，加速收敛               | `denoising.py` / `dn_component.py`               |
| **可变形注意力**                                | 交叉注意力只采样参考点附近的少量点，省计算               | `MSDeformableAttention` / `MSDeformAttn`         |
| **Hungarian 匹配**                              | 预测和标注的最优一对一配对（训练用）                     | `matcher.py` / `detrpose_matcher.py`             |
| **Focal Loss**                                  | 让模型关注难样本的损失（类别不平衡）                     | criterion 里`sigmoid_focal_loss`                   |
| **VFL（Varifocal Loss）**                       | 以 OKS 为软标签的类别损失（姿态专用）                    | `detrpose_criterion.loss_vfl`                      |
| **OKS**                                         | 关键点相似度指标（评估姿态精度用）                       | `misc/keypoint_loss.py`                            |
| **LQE**                                         | 预测质量估计器（把"框/点准不准"加成到分数里）            | `LQE` 类                                           |
| **EMA**                                         | 滑动平均模型副本（评估更稳）                             | `optim/ema.py`                                     |
| **stride（步长）**                              | 特征图相对原图的缩小倍数（stride 8 = 1/8 尺寸）          | 配置`feat_strides: [8,16,32]`                      |
| **归一化坐标**                                  | 坐标除以图像宽高，范围 [0,1]（与输入尺寸无关）           | 模型输出、后处理还原                                 |

---

## 8. 动手练习清单

按顺序完成，每个练习都要求"能解释为什么"：

1. **形状侦探**：跑 debug_shapes.py，打印 backbone/encoder/两个 decoder 的所有中间形状，并和 ARCHITECTURE_ANALYSIS.md 的数据流图核对
2. **配置实验**：把 `num_queries: 300 → 150`，跑推理，观察输出形状变化和速度变化（改完记得改回来）
3. **可视化验证**：用 `torch_inf.py` 跑一张多人图，确认框和骨架画对
4. **损失追踪**：训练 1 个 epoch（小 batch），打印 `losses` 字典，说出每一项来自哪个 criterion 的哪个方法
5. **deploy 对比**：对比 `model.eval()` 和 `model.deploy()` 的参数量/前向时间
6. **导出全链路**：按 export_deployment.md 完成"导出 → check → verify → simplify"，理解每个参数
7. **阈值实验**：改 `merge_iou_thresh`（0.3/0.45/0.6），观察挂载数量的变化规律

---

## 9. 调试技巧与常见问题

| 问题                       | 排查方法                                                                                                          |
| -------------------------- | ----------------------------------------------------------------------------------------------------------------- |
| 模型构造报错（找不到模块） | 检查配置里 type 名字是否和`@register()` 的类名一致                                                              |
| 形状不匹配                 | 打印上一层输出形状，对照配置里的通道数/层数                                                                       |
| `loss` 是 NaN            | 检查学习率是否过大、数据里是否有异常标注                                                                          |
| 验证集不收敛               | 先跑 1 个 epoch 确认 loss 能下降；对照`docs/ROI_EXPERIMENTS_SUMMARY.md` 的隔离方法论（训练损失/bbox AP 双对照） |
| 想确认某段代码是否执行     | 在`forward` 里加 `print("xxx", x.shape)`（记得删掉）                                                          |
| 配置改了没生效             | 确认是在`cfg.model` **首次访问之前**改的（模型按访问时的配置构建）                                        |
| 分布式训练相关             | 用单卡先跑通，再上多卡（`scripts/` 里有现成脚本）                                                               |

---

## 10. 文档索引

| 文档                                                                | 内容                                     | 什么时候看                   |
| ------------------------------------------------------------------- | ---------------------------------------- | ---------------------------- |
| [ARCHITECTURE_ANALYSIS.md](./ARCHITECTURE_ANALYSIS.md)               | 模型结构详解（数据流图、模块拆分）       | 学模型结构全程对照           |
| [export_deployment.md](./export_deployment.md)                       | 单输出合并、阈值、完整部署链路、工具参数 | 做部署时                     |
| [ROI_EXPERIMENTS_SUMMARY.md](./ROI_EXPERIMENTS_SUMMARY.md)           | 五轮实验复盘 + 实验方法论                | 想改进模型前（避免重复踩坑） |
| [body_pose_multitask_analysis.md](./body_pose_multitask_analysis.md) | body_pose 数据集分析                     | 做该数据集时                 |
| [trt_cpp_deployment_report.md](./trt_cpp_deployment_report.md)       | TensorRT/C++ 部署报告                    | 上板部署时                   |
| [关节点质量分支并微调.md](./关节点质量分支并微调.md)                 | 关节点质量分支方案                       | 相关方案开发时               |
| 各项目 README / TRAIN.md                                            | 项目说明、训练命令                       | 开始时先读                   |

---

## 指南结构（10 章）

| 章节                 | 内容                                                                                                                                                                                                                                                                             | 定位                 |
| -------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------- |
| §1 学习路线总览     | 6 阶段路线表（准备→总览→模型→训练→推理→实验），每阶段标注时间与"阶段产出"                                                                                                                                                                                                   | 先看这个，规划学习   |
| §2 前置知识         | PyTorch 最低要求、DETR 家族 6 个核心概念（query/匹配/两阶段/CDN 等）、调试三板斧                                                                                                                                                                                                 | 补基础               |
| §3 项目地图         | 三子项目关系（建议先读 ecdetseg 最简版）、**代码地图表** （每个文件输入/输出）、 **配置注入机制详解** （yaml 字符串 → 模型类的完整原理 + 手动等价代码）                                                                                                             | 看懂"配置怎么变模型" |
| §4 模型结构学习路径 | 核心章节：读代码方法论（**形状侦探法** + debug_shapes.py 脚本）→ 入口 → ViTAdapter → HybridEncoder → ECTransformer → DETRTransformer，每步标注"看哪几行 / 预期理解 / 对照 ARCHITECTURE_ANALYSIS.md 哪节"；姿态 decoder 用 **对比学习法** （检测 vs 姿态差异表） | 逐步精读             |
| §5 训练流程         | train.py → solver.fit() → criterion/matcher → evaluate，含每个环节的自测题                                                                                                                                                                                                    | 训练链路             |
| §6 推理与部署       | 训练/推理模式差异、deploy 优化（BN 折叠/层裁剪）、后处理、torch_inf、ONNX 导出                                                                                                                                                                                                   | 部署链路             |
| §7 术语表           | 18 个小白向概念（query/FDR/CDN/OKS/stride/归一化坐标…）+ 代码位置                                                                                                                                                                                                               | 随时查               |
| §8 动手练习         | 7 个按顺序的练习（形状侦探→配置实验→可视化→损失追踪→deploy 对比→导出全链路→阈值实验）                                                                                                                                                                                      | 边学边做             |
| §9 调试技巧         | 7 个常见问题排查表                                                                                                                                                                                                                                                               | 卡住时查             |
| §10 文档索引        | 7 份参考文档 + 使用时机                                                                                                                                                                                                                                                          | 导航                 |

## 设计要点（针对小白）

1. **数据流驱动而非线性读码** ——每个模块都教"先用 print 形状走一遍，再倒回去读细节"
2. **对照 ARCHITECTURE_ANALYSIS.md** ——指南每步都标注"对照哪一节"，把结构详解文档变成学习地图
3. **每阶段自测题** ——把"看懂"变成"能回答"
4. **30 天计划** ——附录给了每周目标
5. **贴代码的调试脚本** （debug_shapes.py）——可以直接复制运行

建议从 §1 总览 + §3 配置系统开始（半天），然后进入 §4 用 debug_shapes.py 配合逐模块读。卡住时先查 §7 术语表和 §9 调试表。

## 30 天学习计划（参考）

| 周      | 内容                                           | 产出                            |
| ------- | ---------------------------------------------- | ------------------------------- |
| 第 1 周 | 环境搭建 + PyTorch 基础 + DETR 概念 + 项目总览 | 跑通 torch_inf.py，看懂配置系统 |
| 第 2 周 | 模型结构：backbone → encoder → 检测 decoder  | 能画出完整数据流（形状全对）    |
| 第 3 周 | 姿态 decoder + 训练流程 + 损失                 | 能解释一个 batch 的完整训练流程 |
| 第 4 周 | 推理/部署链路 + 动手练习                       | 完成导出全链路 + 阈值实验       |
