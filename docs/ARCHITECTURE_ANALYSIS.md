# ECDET / ECPOSE / ECDETPOSE 模型结构深度分析

> 基于 commit `8c0785a` ("新增ecdetpose训练人体关键点") 的代码分析

---

## 目录

1. [系统整体架构](#1-系统整体架构)
2. [ECDET 纯检测模型结构](#2-ecdet-纯检测模型结构)
3. [ECPOSE 纯姿态估计模型结构](#3-ecpose-纯姿态估计模型结构)
4. [ECDetPose 多任务合并模型结构](#4-ecdetpose-多任务合并模型结构)
5. [核心模块详解](#5-核心模块详解)
6. [优化建议及实操步骤](#6-优化建议及实操步骤)
7. [总结](#7-总结)

---

## 1. 系统整体架构

该项目来源于 [EdgeCrafter](https://github.com/Intellindust-AI-Lab/EdgeCrafter)，是一个基于 Vision Transformer 的边缘端密集预测框架。它包含三个子项目：

| 项目                | 目录           | 功能                      |
| ------------------- | -------------- | ------------------------- |
| **ECDET**     | `ecdetseg/`  | 目标检测（+ 可选分割）    |
| **ECPOSE**    | `ecpose/`    | 人体姿态估计              |
| **ECDetPose** | `ecdetpose/` | 检测 + 姿态多任务联合模型 |

三个项目共享相同的 **Backbone (ViTAdapter)** 和 **Encoder (HybridEncoder)** 设计，但使用不同的 Decoder 头。

---

## 2. ECDET 纯检测模型结构

### 2.1 模型定义

**文件**: [ecdetseg/engine/edgecrafter/modeling.py](ecdetseg/engine/edgecrafter/modeling.py)

```python
class _ECBase(nn.Module):
    __inject__ = ['backbone', 'encoder', 'decoder']
    def forward_features(self, x):
        x = self.backbone(x)    # ViTAdapter
        x = self.encoder(x)     # HybridEncoder
        return x

class ECDet(_ECBase):
    def forward(self, x, targets=None):
        x = self.forward_features(x)
        return self.decoder(x, targets)  # ECTransformer
```

### 2.2 数据流

```
输入图像 [B, 3, 640, 640]
    │
    ▼
┌─────────────────────────────────────────┐
│              ViTAdapter                  │
│  ┌─────────────────────────────────┐    │
│  │   ECViT (DINOv3-style ViT)      │    │
│  │   - Patch Embedding              │    │
│  │   - Transformer Blocks × N       │    │
│  │   - RoPE 2D Position Embedding   │    │
│  │   - Output: single-scale feat    │    │
│  └─────────────────────────────────┘    │
│  ┌─────────────────────────────────┐    │
│  │   Multi-scale Adapter            │    │
│  │   - Interaction indexes 提取     │    │
│  │   - ConvNormLayer_fuse 投影      │    │
│  │   - F.interpolate 多尺度生成     │    │
│  │   - 输出: 3 层多尺度特征图       │    │
│  │     [B,256,H/8,W/8] (stride 8)   │    │
│  │     [B,256,H/16,W/16] (stride 16)│    │
│  │     [B,256,H/32,W/32] (stride 32)│    │
│  └─────────────────────────────────┘    │
└─────────────────────────────────────────┘
    │ 输出 3 层特征图
    ▼
┌─────────────────────────────────────────┐
│           HybridEncoder                  │
│  1. Intra-scale Transformer Encoder      │
│     - 在 stride=32 层应用               │
│     - MultiheadAttention + FFN          │
│     - 2D Sin/Cos Position Embedding     │
│                                          │
│  2. FPN (Top-down Path)                 │
│     - Lateral Conv (1×1)                │
│     - Upsample (nearest, ×2)            │
│     - Fuse: sum or concat               │
│     - Fuse Block: RepNCSPELAN4          │
│                                          │
│  3. PAN (Bottom-up Path)                │
│     - SCDown Conv (3×3, stride=2)       │
│     - Fuse: sum or concat               │
│     - Fuse Block: RepNCSPELAN4          │
│                                          │
│  输出尺寸不变:                            │
│     [B,256,H/8,W/8]                     │
│     [B,256,H/16,W/16]                   │
│     [B,256,H/32,W/32]                   │
└─────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────┐
│           ECTransformer                  │
│  (基于 D-FINE 的 Fine-grained           │
│   Distribution Refinement decoder)      │
│                                          │
│  1. Input Projection (1×1 Conv)         │
│     - 将 backbone 特征投影到 hidden_dim │
│     - Flatten + Concat → [B, ΣHW, 256] │
│                                          │
│  2. Encoder Anchor Selection (2-stage)   │
│     - enc_score_head: 每个位置预测类别   │
│     - enc_bbox_head: 每个位置预测 bbox   │
│     - Top-K selection (300 queries)     │
│                                          │
│  3. CDN (Contrastive DeNoising)         │
│     - 对 GT bbox/label 加噪声           │
│     - 作为额外的 denoising queries      │
│     - 100 个 denoising groups           │
│                                          │
│  4. Transformer Decoder × N Layers       │
│     每层结构:                            │
│     ┌───────────────────────────────┐   │
│     │ Self-Attention                │   │
│     │ (MultiheadAttention, 8 heads) │   │
│     ├───────────────────────────────┤   │
│     │ Cross-Attention               │   │
│     │ (MSDeformableAttention)       │   │
│     │ - 多尺度采样点: [3,6,3]       │   │
│     ├───────────────────────────────┤   │
│     │ Gate (融合残差+cross_attn)    │   │
│     ├───────────────────────────────┤   │
│     │ FFN (Linear→SiLU→Drop→Linear) │   │
│     └───────────────────────────────┘   │
│                                          │
│  5. FDR 逐层精细化:                      │
│     Layer 0: pre_bbox_head → 初始 bbox  │
│     每层: bbox_head[i] → 离散分布校正    │
│     Integral: softmax * weighting → bbox│
│     LQE: quality score 估计              │
│                                          │
│  6. 输出 (per decoder layer):            │
│     - pred_logits: [B, 300, num_classes]│
│     - pred_boxes: [B, 300, 4] (cxcywh) │
│     - pred_corners: [B,300,4,reg_max+1] │
│     - pred_masks: 可选分割输出           │
└─────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────┐
│           PostProcessor                  │
│  - Top-K selection (300 queries)        │
│  - Box decode: cxcywh → xyxy            │
│  - Score threshold filtering            │
│  - Rescale to original image size       │
└─────────────────────────────────────────┘
    │
    ▼
 输出: bboxes, scores, labels
```

### 2.3 损失函数 (ECCriterion)

**文件**: [ecdetseg/engine/edgecrafter/criterion.py](ecdetseg/engine/edgecrafter/criterion.py)

使用 HungarianMatcher 进行一对一匹配后，计算以下损失：

| 损失          | 权重 | 说明                              |
| ------------- | ---- | --------------------------------- |
| `loss_mal`  | 1.0  | Multi- Assignment Learning 损失   |
| `loss_bbox` | 5.0  | L1 损失 (bbox)                    |
| `loss_giou` | 2.0  | GIoU 损失                         |
| `loss_fgl`  | 0.15 | Fine-Grained Localization 损失    |
| `loss_ddf`  | 1.5  | Decoupled Distribution Focal 损失 |

### 2.4 HungarianMatcher (检测匹配器)

**文件**: [ecdetseg/engine/edgecrafter/matcher.py](ecdetseg/engine/edgecrafter/matcher.py)

计算综合匹配代价：

- **分类代价**: Focal Loss 风格 (alpha=0.25, gamma=2.0)
- **Bbox L1代价**: `torch.cdist(p=1)`
- **GIoU代价**: `-generalized_box_iou()`
- 使用 `scipy.linear_sum_assignment()` 求解最优匹配

---

## 3. ECPOSE 纯姿态估计模型结构

### 3.1 模型定义

**文件**: [ecpose/engine/edgecrafter/ecpose.py](ecpose/engine/edgecrafter/ecpose.py)

```python
class ECPose(nn.Module):
    __inject__ = ['backbone', 'encoder', 'decoder']
    def forward(self, samples, targets=None):
        feats = self.backbone(samples)       # ViTAdapter
        feats = self.encoder(feats)          # HybridEncoder
        out = self.decoder(feats, targets,   # DETRTransformer
                           samples if self.training else None)
        return out
```

### 3.2 Backbone + Encoder

与 ECDET 共享相同的 ViTAdapter + HybridEncoder 架构。但注意 ECPOSE 的 `ecvit.py` 版本存在未修复的 `num_levels` 限制问题（详见优化建议）。

### 3.3 数据流

```
输入图像 [B, 3, 640, 640]
    │
    ▼
┌─────────────────────────────────────────┐
│     ViTAdapter + HybridEncoder           │
│     (与 ECDET 相同)                     │
│     输出: 3 层特征图                     │
└─────────────────────────────────────────┘
    │
    ▼
┌──────────────────────────────────────────┐
│           DETRTransformer                 │
│  (基于 DETRPose 的                        │
│   Deformable Transformer decoder)        │
│                                           │
│  1. Input: 3 层特征图                      │
│     - Flatten + Concat → [B, ΣHW, 256]  │
│     - memory → MSDeformAttn 格式          │
│                                           │
│  2. Encoder Anchor Selection (2-stage)    │
│     - enc_output + LayerNorm             │
│     - enc_out_class_embed: 类别预测       │
│     - Top-K selection (60 queries)       │
│     - enc_pose_embed: 初始关键点预测      │
│       (MLP: 256→512→2*num_body_points)  │
│     - 加上 instance center                │
│                                           │
│  3. Query Construction                    │
│     tgt_pose = [instance_emb | kpt_embs] │
│     - instance_embedding: [1, 256]       │
│     - keypoint_embedding: [17, 256]      │
│     - 每个 query: [18 tokens, 256 dim]   │
│       格式: [global, kpt1, ..., kpt17]  │
│                                           │
│  4. CDN (Contrastive DeNoising)          │
│     - 对关键点坐标 + 标签 加噪声          │
│     - dn_number=20 (×2 for pos+neg)     │
│     - label_noise_ratio=0.5              │
│     - 拼接 denoising queries              │
│                                           │
│  5. Transformer Decoder × N Layers        │
│     每层结构:                             │
│     ┌────────────────────────────────┐   │
│     │ Within-instance Self-Attention │   │
│     │ (18 tokens 内部交互)           │   │
│     │ → kpt 之间建模空间关系         │   │
│     ├────────────────────────────────┤   │
│     │ Across-instance Self-Attention │   │
│     │ (60 queries 之间交互)          │   │
│     │ → 不同人体实例间交互            │   │
│     ├────────────────────────────────┤   │
│     │ Deformable Cross-Attention     │   │
│     │ (MSDeformAttn, 8 heads)        │   │
│     │ → 从多尺度特征图采样            │   │
│     ├────────────────────────────────┤   │
│     │ Gate (融合)                    │   │
│     ├────────────────────────────────┤   │
│     │ FFN (Linear→ReLU→Drop→Linear)  │   │
│     └────────────────────────────────┘   │
│                                           │
│  6. FDR 逐层精细化:                        │
│     Layer 0: pre_pose_head → 初始关键点   │
│     每层: pose_head[layer] → 离散分布校正  │
│     Integral: softmax * weighting → kpts │
│     Center: kpt 均值作为实例中心           │
│     LQE: grid_sample(top-k feat)→quality │
│                                           │
│  7. 输出 (per decoder layer):             │
│     - pred_logits: [B, 60, num_classes]  │
│     - pred_keypoints: [B, 60, 34] (17×2)│
│     - pred_corners: [B,60,17×2,reg_max+1]│
└──────────────────────────────────────────┘
    │
    ▼
┌──────────────────────────────────────────┐
│        DETRPosePostProcessor              │
│  - Score filtering                       │
│  - Keypoint decode + rescale              │
│  - Top-k selection (num_select=60)       │
└──────────────────────────────────────────┘
    │
    ▼
 输出: keypoints, scores, labels
```

### 3.4 损失函数 (DETRPoseCriterion)

**文件**: [ecpose/engine/edgecrafter/detrpose_criterion.py](ecpose/engine/edgecrafter/detrpose_criterion.py)

使用 DETRPoseHungarianMatcher 匹配后计算：

| 损失               | 权重 | 说明                                  |
| ------------------ | ---- | ------------------------------------- |
| `loss_vfl`       | 2.0  | Varifocal Loss (以 OKS 为 soft label) |
| `loss_keypoints` | 10.0 | L1 关键点坐标损失 (仅可见点)          |
| `loss_oks`       | 4.0  | OKS (Object Keypoint Similarity) 损失 |

### 3.5 DETRPoseHungarianMatcher (姿态匹配器)

**文件**: [ecpose/engine/edgecrafter/detrpose_matcher.py](ecpose/engine/edgecrafter/detrpose_matcher.py)

综合匹配代价：

- **分类代价**: Focal Loss 风格
- **关键点 L1代价**: 仅计算可见关键点
- **OKS代价**: `1 - OKS`，考虑 COCO 标准 sigmas
- 使用 `scipy.linear_sum_assignment()` 求解

---

## 4. ECDetPose 多任务合并模型结构

### 4.1 模型定义

**文件**: [ecdetpose/engine/edgecrafter/detpose.py](ecdetpose/engine/edgecrafter/detpose.py)

```python
class ECDetPose(nn.Module):
    __inject__ = ["backbone", "encoder", "det_decoder", "pose_decoder"]

    def __init__(
        self,
        backbone,          # ViTAdapter (共享)
        encoder,           # HybridEncoder (共享)
        det_decoder,       # ECTransformer (检测)
        pose_decoder,      # DETRTransformer (姿态)
        det_only_training=False,
        pose_mask_key=None,
        freeze_backbone=False,
        freeze_encoder=False,
        freeze_pose_decoder=False,
    ):
        ...

    def forward(self, samples, targets=None):
        feats = self.forward_features(samples)  # 只执行一次 backbone+encoder
        det_out = self.det_decoder(feats, targets)
        if self.training and self.det_only_training:
            return {"det": det_out}
        return {
            "det": det_out,
            "pose": self.pose_decoder(
                feats,
                _pose_targets(targets, self.pose_mask_key),
                samples if self.training else None,
            ),
        }
```

### 4.2 合并后的完整数据流

```
输入图像 [B, 3, H, W]
    │
    ▼
┌──────────────────────────────────────┐
│          ViTAdapter (共享)            │
│  ECViT Backbone + Multi-scale Adapter│
└──────────────────────────────────────┘
    │ 3 层多尺度特征图
    ▼
┌──────────────────────────────────────┐
│        HybridEncoder (共享)           │
│  Intra-Transformer + FPN + PAN       │
└──────────────────────────────────────┘
    │ 相同的 3 层特征图
    │
    ├──────────────────────────────────────────┐
    ▼                                          ▼
┌──────────────────────┐          ┌──────────────────────┐
│   ECTransformer      │          │  DETRTransformer     │
│   (检测 Decoder)      │          │  (姿态 Decoder)       │
│                      │          │                      │
│ - 300 queries        │          │ - 60 queries         │
│ - 每 query: [1 token]│          │ - 每 query: [18 tokens]│
│   (instance level)   │          │   (global+17 kpts)   │
│ - MSDeformableAttn   │          │ - Deformable Attn    │
│ - CDN (100 groups)   │          │ - CDN (20 groups)    │
│ - FDR bbox refine    │          │ - FDR kpt refine     │
│                      │          │                      │
│ 检测输出:             │          │ 姿态输出:             │
│ pred_boxes [B,300,4] │          │ pred_keypoints       │
│ pred_logits[B,300,Nc]│          │   [B,60,34]          │
│                      │          │ pred_logits[B,60,Nc] │
└──────────────────────┘          └──────────────────────┘
    │                                          │
    └────────────────┬─────────────────────────┘
                     ▼
         ┌──────────────────────┐
         │ MultiTaskPostProcessor│
         │ 独立处理 det 和 pose  │
         └──────────────────────┘
                     │
                     ▼
         ┌──────────────────────┐
         │  MultiTaskCriterion  │
         │  det_loss × det_wt   │
         │ + pose_loss × pose_wt│
         └──────────────────────┘
                     │
                     ▼
         联合输出: bboxes + keypoints
```

### 4.3 关键设计对比

| 维度           | ECDET (单独)     | ECPOSE (单独)            | ECDetPose (合并)             |
| -------------- | ---------------- | ------------------------ | ---------------------------- |
| Backbone       | ViTAdapter       | ViTAdapter               | **共享** ViTAdapter    |
| Encoder        | HybridEncoder    | HybridEncoder            | **共享** HybridEncoder |
| Det Decoder    | ECTransformer    | ❌                       | ECTransformer                |
| Pose Decoder   | ❌               | DETRTransformer          | DETRTransformer              |
| Det Queries    | 300              | ❌                       | 300                          |
| Pose Queries   | ❌               | 60                       | 60                           |
| Det Loss       | ECCriterion      | ❌                       | ECCriterion × 1.0           |
| Pose Loss      | ❌               | DETRPoseCriterion        | DETRPoseCriterion × 1.0     |
| Det Matcher    | HungarianMatcher | ❌                       | HungarianMatcher             |
| Pose Matcher   | ❌               | DETRPoseHungarianMatcher | DETRPoseHungarianMatcher     |
| Pose Mask 过滤 | ❌               | ❌                       | ✅ pose_mask_key             |
| 分阶段训练     | ❌               | ❌                       | ✅ det_only_training         |

### 4.4 Pose Mask 过滤机制

ECDetPose 通过 `pose_mask_key` 字段实现选择性姿态监督：

```python
# 训练数据标注示例:
{
    "boxes": [...],       # 所有类别的 bbox
    "labels": [...],      # 所有类别的标签
    "keypoints": [...],   # 所有实例的关键点（非人体填0）
    "pose_mask": [True, False, True, ...],  # 只对人体实例设为 True
}
```

这使得模型可以：

- 对所有类别进行检测训练
- 只对人体实例进行姿态训练
- 避免非人体实例的关键点噪声干扰

---

## 5. 核心模块详解

### 5.1 ViTAdapter — Backbone

**文件**: [ecdetseg/engine/edgecrafter/ecvit.py](ecdetseg/engine/edgecrafter/ecvit.py) (L412-L498)

```
ViT Backbone (ECViT-S/L)
├── PatchEmbed: 将图像分割为 patch 并嵌入
├── Transformer Blocks × N
│   ├── RoPE 2D Position Embedding
│   ├── Multi-head Self-Attention
│   └── FFN (MLP)
└── 输出: 多级中间特征 (根据 interaction_indexes)

Multi-scale Adapter
├── ConvNormLayer_fuse 投影 (1x1 Conv + BN)
├── F.interpolate 多尺度生成
│   scale = 2^(num_levels-2-i)   ← commit 中修复的通用公式
└── 输出: [stride8, stride16, stride32] 特征图
```

**ecvit.py 版本差异**:

| 文件位置                                  | num_levels 限制     | scale 公式      |
| ----------------------------------------- | ------------------- | --------------- |
| `ecdetseg/engine/edgecrafter/ecvit.py`  | ✅ 无限制（修复后） | ✅`2^(N-2-i)` |
| `ecdetpose/engine/edgecrafter/ecvit.py` | ✅ 无限制（修复后） | ✅`2^(N-2-i)` |
| `ecpose/engine/edgecrafter/ecvit.py`    | ❌ 仅限3层（有bug） | ❌`2^(1-i)`   |

### 5.2 HybridEncoder — Encoder

**文件**: [ecdetseg/engine/edgecrafter/hybrid_encoder.py](ecdetseg/engine/edgecrafter/hybrid_encoder.py) (L316-L455)

```
HybridEncoder
│
├── Intra-scale Encoder (仅最粗层)
│   └── TransformerEncoder × 1
│       └── TransformerEncoderLayer
│           ├── MultiheadAttention
│           ├── FFN (Linear→SiLU→Drop→Linear)
│           └── 2D Sin/Cos Position Embedding
│
├── FPN (Top-down)
│   ├── Lateral Conv (1×1) + Upsample (×2, nearest)
│   ├── Fuse Op: sum (相加) or cat (通道拼接)
│   └── Fuse Block: RepNCSPELAN4
│       ├── ConvNormLayer_fuse (1×1)
│       ├── CSPLayer2 (csp_type='csp2')
│       │   ├── Split channels
│       │   ├── VGGBlock sequences
│       │   └── Concat + Project
│       └── ConvNormLayer_fuse (1×1 output)
│
└── PAN (Bottom-up)
    ├── SCDown (3×3 depthwise conv, stride=2)
    ├── Fuse Op: sum or cat
    └── Fuse Block: RepNCSPELAN4
```

### 5.3 ECTransformer — 检测 Decoder

详细子模块：

| 模块                              | 文件            | 说明                                        |
| --------------------------------- | --------------- | ------------------------------------------- |
| **MSDeformableAttention**   | decoder.py:L104 | 多尺度可变形注意力，支持灵活采样点配置      |
| **TransformerDecoderLayer** | decoder.py:L210 | Self-Attn + MSDeformCross-Attn + Gate + FFN |
| **TransformerDecoder**      | decoder.py:L285 | 外层循环，管理 FDR 迭代流程                 |
| **Gate**                    | decoder.py:L47  | 门控融合机制                                |
| **Integral**                | decoder.py:L63  | 离散分布→连续坐标                          |
| **LQE**                     | decoder.py:L87  | 位置质量估计器                              |
| **MLP**                     | decoder.py:L33  | 通用多层感知机                              |

### 5.4 DETRTransformer — 姿态 Decoder

详细子模块：

| 模块                                        | 文件                         | 说明                                                        |
| ------------------------------------------- | ---------------------------- | ----------------------------------------------------------- |
| **DeformableTransformerDecoderLayer** | detrpose_transformer.py:L176 | Within-Attn + Across-Attn + MSDeformCross-Attn + Gate + FFN |
| **TransformerDecoder**                | detrpose_transformer.py:L271 | 管理 FDR + Sine Embedding                                   |
| **LQE**                               | detrpose_transformer.py:L148 | grid_sample 采样关键点位置的特征                            |
| **Gate**                              | detrpose_transformer.py:L107 | 门控融合                                                    |
| **Integral**                          | detrpose_transformer.py:L123 | 离散分布→连续坐标                                          |

### 5.5 CDN (Contrastive DeNoising)

| 文件                                                  | 说明                              |
| ----------------------------------------------------- | --------------------------------- |
| `ecdetseg/engine/edgecrafter/denoising.py` (105行)  | 检测 CDN                          |
| `ecpose/engine/edgecrafter/dn_component.py` (206行) | 姿态 CDN (更复杂，包含关键点噪声) |
| `ecdetpose/engine/edgecrafter/denoising.py` (105行) | = ecdetseg 的复制                 |

---

## 6. 优化建议及实操步骤

### 6.1 🔴 高优先级：修复 DETRTransformer 中硬编码的 num_classes

**问题描述**:

在 `ecpose/engine/edgecrafter/detrpose_transformer.py` 和 `ecdetpose/engine/edgecrafter/detrpose_transformer.py` 中存在两处硬编码：

```python
# Line 483: label_enc 硬编码为 80 类 (应使用 self.num_classes)
self.label_enc = nn.Embedding(80 + 1, hidden_dim)  # ← BUG

# Line 683: prepare_for_cdn 硬编码 num_classes=80
input_query_label, input_query_pose, attn_mask, dn_meta = prepare_for_cdn(
    ...
    num_classes=80,  # ← BUG: 应该用 self.num_classes
    ...
)
```

**影响**:

- `label_enc` 分配了 81 个 embedding，浪费内存
- CDN 训练时随机标签噪声范围为 [0, 79]，当 `num_classes=2` 时会产生越界标签
- 虽然目前可能因为 COCO 只标注 person (label=0) 而未触发崩溃，但在多类别场景下会出错

**实操步骤**:

**Step 1**: 修改 `ecpose/engine/edgecrafter/detrpose_transformer.py`

```bash
# 备份
cp ecpose/engine/edgecrafter/detrpose_transformer.py \
   ecpose/engine/edgecrafter/detrpose_transformer.py.bak
```

修改第 483 行，将：

```python
self.label_enc = nn.Embedding(80 + 1, hidden_dim)
```

改为：

```python
self.label_enc = nn.Embedding(self.num_classes + 1, hidden_dim)
```

修改第 683 行，将：

```python
num_classes=80,
```

改为：

```python
num_classes=self.num_classes,
```

**Step 2**: 修改 `ecdetpose/engine/edgecrafter/detrpose_transformer.py`

```bash
# 备份
cp ecdetpose/engine/edgecrafter/detrpose_transformer.py \
   ecdetpose/engine/edgecrafter/detrpose_transformer.py.bak
```

同样修改第 483 行和第 683 行（行号可能略有偏差，请确认）。

**Step 3**: 验证修改

```bash
# 检查修改后的文件
grep -n 'label_enc\|num_classes' \
  ecdetpose/engine/edgecrafter/detrpose_transformer.py | grep -E '80|Embedding'
# 不应再出现 80
```

### 6.2 🔴 高优先级：修复 ECPOSE 的 ViTAdapter 中的 num_levels 限制

**问题描述**:

`ecpose/engine/edgecrafter/ecvit.py` 中存在两个未修复的问题：

```python
# Line 413: 不必要的硬编码限制
if num_levels != 3:
    raise NotImplementedError("Only support num_levels=3 for ViTAdapter now.")

# Line 485: 错误的 scale 公式
scale = 2 ** (1 - i)  # ← BUG: 只对 num_levels=3 正确
```

正确的公式（已在 ecdetseg 中修复）：

```python
scale = 2 ** (self.num_levels - 2 - i)  # ← 通用公式
```

**实操步骤**:

**Step 1**: 将 `ecdetseg` 的修复版本同步到 `ecpose`

```bash
# 对比差异
diff ecdetseg/engine/edgecrafter/ecvit.py ecpose/engine/edgecrafter/ecvit.py

# 同步（注意保留 ecpose 特有的权重 URL 配置）
cp ecdetpose/engine/edgecrafter/ecvit.py ecpose/engine/edgecrafter/ecvit.py
```

**Step 2**: 手动恢复 ecpose 特有的权重 URL 配置。编辑 `ecpose/engine/edgecrafter/ecvit.py`，找到 `WEIGHTS_URL` 字典，确保包含：

```python
WEIGHTS_URL = {
    # pose backbone
    "ecpose_vitt": "https://github.com/capsule2077/edgecrafter/releases/download/edgecrafterv1/ecpose_vitt.pth",
    "ecpose_vittplus": "https://github.com/capsule2077/edgecrafter/releases/download/edgecrafterv1/ecpose_vittplus.pth",
    "ecpose_vits": "https://github.com/capsule2077/edgecrafter/releases/download/edgecrafterv1/ecpose_vits.pth",
    "ecpose_vitsplus": "https://github.com/capsule2077/edgecrafter/releases/download/edgecrafterv1/ecpose_vitsplus.pth",
}
```

### 6.3 🟡 中优先级：消除重复代码，提取公共模块

**问题描述**:

以下文件在多个目录中存在完全相同的拷贝：

| 文件                  | 大小         | 存在位置                        |
| --------------------- | ------------ | ------------------------------- |
| `decoder.py`        | 35,809 bytes | `ecdetseg/` 和 `ecdetpose/` |
| `hybrid_encoder.py` | 17,092 bytes | `ecdetseg/` 和 `ecdetpose/` |
| `ecvit.py`          | 20,036 bytes | `ecdetseg/` 和 `ecdetpose/` |
| `denoising.py`      | 105 lines    | `ecdetseg/` 和 `ecdetpose/` |
| `box_ops.py`        | 5,169 bytes  | `ecdetseg/` 和 `ecdetpose/` |
| `criterion.py`      | 29,487 bytes | `ecdetseg/` 和 `ecdetpose/` |
| `matcher.py`        | 9,080 bytes  | `ecdetseg/` 和 `ecdetpose/` |
| `utils.py`          | 13,235 bytes | `ecdetseg/` 和 `ecdetpose/` |

**实操步骤**:

**Step 1**: 创建公共模块目录

```bash
mkdir -p edgecrafter_common/engine/edgecrafter
touch edgecrafter_common/engine/__init__.py
touch edgecrafter_common/engine/edgecrafter/__init__.py
```

**Step 2**: 移动公共文件

```bash
# 检测相关公共模块
cp ecdetseg/engine/edgecrafter/decoder.py \
   edgecrafter_common/engine/edgecrafter/
cp ecdetseg/engine/edgecrafter/hybrid_encoder.py \
   edgecrafter_common/engine/edgecrafter/
cp ecdetseg/engine/edgecrafter/ecvit.py \
   edgecrafter_common/engine/edgecrafter/
cp ecdetseg/engine/edgecrafter/denoising.py \
   edgecrafter_common/engine/edgecrafter/
cp ecdetseg/engine/edgecrafter/box_ops.py \
   edgecrafter_common/engine/edgecrafter/
cp ecdetseg/engine/edgecrafter/criterion.py \
   edgecrafter_common/engine/edgecrafter/
cp ecdetseg/engine/edgecrafter/matcher.py \
   edgecrafter_common/engine/edgecrafter/
cp ecdetseg/engine/edgecrafter/utils.py \
   edgecrafter_common/engine/edgecrafter/
cp ecdetseg/engine/edgecrafter/postprocessor.py \
   edgecrafter_common/engine/edgecrafter/
cp ecdetseg/engine/edgecrafter/segmentation_head.py \
   edgecrafter_common/engine/edgecrafter/
```

**Step 3**: 修改各子项目的 `__init__.py`，从公共模块导入

```python
# ecdetseg/engine/edgecrafter/__init__.py
import sys
sys.path.insert(0, '/path/to/edgecrafter_common')
from engine.edgecrafter.decoder import ECTransformer
from engine.edgecrafter.hybrid_encoder import HybridEncoder
from engine.edgecrafter.ecvit import ViTAdapter
from engine.edgecrafter.criterion import ECCriterion
from engine.edgecrafter.matcher import HungarianMatcher
from engine.edgecrafter.postprocessor import PostProcessor
from engine.edgecrafter.modeling import ECDet, ECSeg
```

**Step 4**: 删除子项目中的冗余文件

```bash
# 在 ecdetseg 中删除已移动的文件
cd ecdetseg/engine/edgecrafter/
rm decoder.py hybrid_encoder.py ecvit.py denoising.py \
   box_ops.py criterion.py matcher.py utils.py \
   postprocessor.py segmentation_head.py

# 在 ecdetpose 中删除已移动的文件
cd ../../ecdetpose/engine/edgecrafter/
rm decoder.py hybrid_encoder.py ecvit.py denoising.py \
   box_ops.py criterion.py matcher.py utils.py \
   postprocessor.py segmentation_head.py
```

**Step 5**: 运行训练验证

```bash
# 验证 ecdetseg
cd ecdetseg && python train.py --config configs/ecdet/ecdet_l_person_car_animal_85.yml --test-only

# 验证 ecdetpose
cd ../ecdetpose && python train.py --config configs/ecdetpose/ecdetpose.yml --test-only
```

### 6.4 🟡 中优先级：增加 Det↔Pose 之间的信息交互 — ❌ 已实验验证不成立

**结论**：五轮实验（v1 固定模板 -12.6 / v2 学习头+头部替换 -6.2 / v3 学习头+尾部替换 -4.5 / v5 区域约束 -9~-13）加同权重 A/B 控制实验（同一 checkpoint 下 ROI 开/关差 -6.2，纯推理路径损失），证明"检测框引导姿态"在该架构下不成立——pose 分支自己的两阶段选择（关键点损失监督训练）已是最优，任何检测框干预均为损失。完整实验记录、全部数据与结论见 [ROI_EXPERIMENTS_SUMMARY.md](./ROI_EXPERIMENTS_SUMMARY.md)（含技术实现附录 §9）。

### 6.5 🟡 中优先级：推理时按类别过滤姿态 Decoder 的无效计算 — ❌ 随 6.4 一并关闭

**结论**：类别过滤随 6.4 的 ROI 方案实现（`_select_person_boxes` 硬过滤），ROI 方向关闭后该目标不再适用；详细说明见 [ROI_EXPERIMENTS_SUMMARY.md §9.5](./ROI_EXPERIMENTS_SUMMARY.md)。

### 6.6 🟢 低优先级：统一 Async-Style 评估函数

**问题描述**:

`ecdetseg/engine/solver/ec_engine.py` 和 `ecdetpose/engine/solver/detpose_solver.py` 中有 ~250 行完全相同的评估代码，包括：

- `_to_eval_tensor`, `_split_by_area`, `_box_iou`, `_process_batch`
- `_append_detection_stats`, `_compute_ap`, `_summarize_detection_stats`
- `_collect_async_style_records`, `_print_async_style_metrics`

**实操步骤**:

**Step 1**: 将公共函数提取到 `ecdetseg/engine/misc/eval_utils.py`

```python
# ecdetseg/engine/misc/eval_utils.py
"""Common evaluation utilities shared by all EdgeCrafter projects."""

import numpy as np
import torch
from ..misc import dist_utils

# ... 移动所有 Async-Style 评估函数 ...

def print_async_style_metrics(coco_evaluator, eval_records):
    """Print per-class detection metrics in YOLO-style format."""
    ...
```

**Step 2**: 修改两个 solver 文件，导入公共函数

```python
# ecdetseg/engine/solver/ec_engine.py
from ..misc.eval_utils import (
    _collect_async_style_records, _print_async_style_metrics
)

# ecdetpose/engine/solver/detpose_solver.py
import sys
sys.path.insert(0, '/path/to/ecdetseg')
from engine.misc.eval_utils import (
    _collect_async_style_records, _print_async_style_metrics
)
```

### 6.7 🟢 低优先级：Pose Decoder 中增加 Mask 预测分支

**问题描述**:

当前 ECDET 支持可选的 segmentation mask 预测，但 ECPOSE 没有利用 mask 信息。增加 mask head 可以辅助关键点定位。

**实操步骤**:

**Step 1**: 在 `DETRTransformer` 中增加 mask head

```python
class DETRTransformer(nn.Module):
    def __init__(self, ..., with_mask=False):
        ...
        if with_mask:
            self.mask_head = SegmentationHead(
                hidden_dim, num_layers,
                image_size=eval_spatial_size
            )
```

**Step 2**: 在损失中增加 mask loss

```python
# DETRPoseCriterion 增加 mask 损失项
weight_dict: {
    loss_vfl: 2.0,
    loss_keypoints: 10.0,
    loss_oks: 4.0,
    loss_mask_ce: 1.0,      # ← 新增
    loss_mask_dice: 1.0,    # ← 新增
}
```

### 6.8 🟢 低优先级：减少 PyTorch `torch.jit.script` 的条件编译

**问题描述**:

`ecdetseg/engine/edgecrafter/criterion.py` 和 `box_ops.py` 中使用 `_maybe_script()` 来条件性地应用 `torch.jit.script`。这种模式可以统一为一个装饰器。

**实操步骤**:

创建统一的装饰器：

```python
# edgecrafter_common/engine/edgecrafter/script_utils.py
import os
import functools

def conditional_jit(fn):
    """Apply torch.jit.script only when env var is set."""
    if os.environ.get("EDGECRAFTER_ENABLE_TORCHSCRIPT_LOSSES") == "1":
        return torch.jit.script(fn)
    return fn

# 使用
@conditional_jit
def batch_dice_loss(inputs, targets):
    ...
```

---

## 7. 总结

### 7.1 架构总结

| 组件         | 模型                                                                                 |
| ------------ | ------------------------------------------------------------------------------------ |
| Backbone     | ViTAdapter (ECViT + Multi-scale Adapter) — 三模型共享                               |
| Encoder      | HybridEncoder (Transformer + FPN + PAN) — 三模型共享                                |
| 检测 Decoder | ECTransformer (FDR + MSDeformAttn, 300 queries) — ECDet/ECDetPose                   |
| 姿态 Decoder | DETRTransformer (Deformable Attn + within/across SA, 60 queries) — ECPose/ECDetPose |

### 7.2 合并方案优缺点总结

| 优点                                | 缺点                                                             |
| ----------------------------------- | ---------------------------------------------------------------- |
| ✅ 共享 backbone+encoder 节省计算   | ➖ Det/Pose Decoder 信息交互（6.4 ❌ 已实验验证不成立，见 ROI_EXPERIMENTS_SUMMARY.md） |
| ✅ 独立 decoder 保留各自的优化空间  | ❌ 代码重复严重（8+ 文件完全一致）                               |
| ✅ pose_mask 机制灵活区分任务       | ❌ DETRTransformer 中 num_classes 硬编码                         |
| ✅ 支持分阶段训练和冻结策略         | ➖ 推理时 pose decoder 对所有 query 计算（6.5 ❌ 随 6.4 关闭）    |
| ✅ 可复用预训练的 ECDet/ECPose 权重 | ❌ ECPOSE 的 ecvit.py 仍有 bug                                   |

### 7.3 优化优先级排序

| 优先级 | 优化项                   | 状态             | 预期收益                         |
| ------ | ------------------------ | ---------------- | -------------------------------- |
| 🔴 P0  | 修复 num_classes 硬编码  | 待做             | 消除多类别训练的潜在崩溃         |
| 🔴 P0  | 修复 ECPOSE ecvit.py bug | 待做             | ECPOSE 支持非3层配置             |
| 🟡 P1  | 提取公共模块             | 待做             | 长期维护成本大幅降低             |
| 🟡 P1  | Det↔Pose 信息交互       | ❌ 已实验验证不成立 | 五轮实验全负收益，见 ROI_EXPERIMENTS_SUMMARY.md |
| 🟡 P1  | 推理时类别过滤           | ❌ 随 6.4 关闭     | 依赖 ROI，已弃用                  |
| 🟢 P2  | 统一评估函数             | 待做             | 减少代码维护量                   |
| 🟢 P2  | 增加 Mask 预测           | 待做             | 潜在精度提升                     |
| 🟢 P2  | 统一 script 装饰器       | 待做             | 代码整洁度                       |
