# 人体检测+关键点多任务训练 — 问题分析与优化方案

> 分析对象: `ecdetpose/output/ecdetpose_l_body_pose_multitask_det_matched/log.txt`
> 实验配置: `configs/ecdetpose/ecdetpose_l_body_pose_multitask_ecdet_matched.yml`
> 分析日期: 2026-07-29

---

## 当前结果概览

| 指标                           | 值        | 解读                             |
| ------------------------------ | --------- | -------------------------------- |
| BBox AP (IoU=0.50:0.95)        | 71.4      | 检测整体较好                     |
| BBox AP50                      | 85.2      | 宽松条件下检测很强               |
| BBox AP75                      | 76.8      | 严格条件下有下降                 |
| BBox AP (small)                | 58.4      | 小目标检测明显下降               |
| BBox AP (medium)               | 49.1      | 中目标最差                       |
| BBox AP (large)                | 76.9      | 大目标优秀                       |
| BBox AR50                      | 97.8      | 几乎所有目标都被框到             |
| BBox AR75                      | 90.5      | 框位置通常较准                   |
| Keypoints AP                   | 58.1      | 关键点中等偏好，实用基础         |
| Keypoints AP50                 | 76.2      | 宽松条件下尚可                   |
| Keypoints AP75                 | 62.7      | → AP50 下降明显（坐标精度不够） |
| Keypoints AP (medium)          | 30.3      | ⚠️ 中目标关键点是主要瓶颈      |
| Keypoints AP (large)           | 68.5      | 大目标关键点较好                 |
| Keypoints AP (medium vs large) | 差距 38.2 | ⚠️ 性能高度依赖人体尺寸        |

### 各类别关键指标

| 类别     | BBox AP | KP AP | 实例数 | 占人体% | 关键问题                   |
| -------- | ------- | ----- | ------ | ------- | -------------------------- |
| 人-攀爬  | 76.14   | 83.62 | 318    | 9.2%    | 最佳类别                   |
| 人-趴    | 85.25   | 63.55 | 465    | 13.4%   | 检测强/关键点弱，差距 21.7 |
| 人-坐    | 72.01   | 66.29 | 748    | 21.6%   | 中等                       |
| 人-站    | 68.91   | 56.69 | 1119   | 32.3%   | 样本最多，关键点偏低       |
| 人-躺    | 79.85   | 63.35 | 133    | 3.8%    | 小样本                     |
| 人-蹲    | 65.77   | 54.95 | 65     | 1.9%    | 小样本                     |
| 人-躺坐  | 69.12   | 56.43 | 32     | 0.9%    | 极少样本                   |
| 人-未知  | 32.96   | 19.89 | 579    | 16.7%   | ⚠️ 严重拖累              |
| 狗       | 82.61   | -100  | 850    | -       | 关键点正确处理             |
| 遛狗牵绳 | 81.44   | -100  | 136    | -       | 关键点正确处理             |

---

## 一、Bug 修复

### Bug 1: `best.pth` 选择只看 BBox AP，关键点 AP 被忽略

**现状**:
日志第 179-180 行显示 `best_stat: {'coco_eval_bbox': 0.714, 'coco_eval_keypoints': 0.714}`，两个值相同且都是 bbox AP。原因是 `detpose_solver.py:597-657` 中 `top1` 是全局共享变量，跨所有 metric 类型取最大值，导致 keypoints 打印值被 bbox 的高值覆盖。更严重的是 `best.pth` 完全按 `top1`（即 bbox AP）选择。

best.pth 纯粹按 bbox AP 选择，完全忽略了关键点。代码中 top1 全局共享变量导致 keypoints 打印值也是错的（日志中 keypoints 显示 0.714 实际上是 bbox 的值，真正的 KP AP 是 0.581）

**后果**: 你当前保存的 best checkpoint 可能不是关键点最优的。有可能 epoch 30 的关键点 AP 最高但 bbox 稍低，best.pth 就不会保存那个 epoch。

```python
# 当前逻辑（detpose_solver.py:597-657）:
top1 = 0
# ...
for k in test_stats:
    best_stat[k] = max(best_stat[k], test_stats[k][0])
    if best_stat[k] > top1:           # top1 跨 bbox/keypoints 共享
        top1 = best_stat[k]            # 保存 best.pth 只看这一个值
    best_stat_print[k] = max(best_stat[k], top1)  # keypoints 打印值被覆盖
```

**解决方案**:

| 是什么                                   | 为什么                                                                                                                       | 怎么做                                                                                                                                                   |
| ---------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 修改`fit()` 中 `best.pth` 的选择逻辑 | bbox AP 不能代表关键点质量，尤其是你的核心任务是人体关键点。`人-趴` bbox AP=85 但 kp AP=63，按 bbox 选会忽略这种关键点退化 | 1. 删除全局`top1` 变量2. 定义联合分数 `S = 0.4 × bbox_AP + 0.6 × kp_AP`，按该分数选择 best checkpoint3. 分别记录每个 metric 的最佳值和对应的 epoch |

**修改文件**: `ecdetpose/engine/solver/detpose_solver.py` 第 597-657 行

**代码示意**:

```python
# 替换原来的 top1 / best_stat / best_stat_print 逻辑

best_stat = {"epoch": -1}

def _composite_score(stats_dict):
    """联合分数: 0.4 bbox + 0.6 keypoints，强调姿态质量"""
    bbox_ap = stats_dict.get("coco_eval_bbox", [0])[0]
    kp_ap = stats_dict.get("coco_eval_keypoints", [0])[0]
    return 0.4 * bbox_ap + 0.6 * kp_ap

best_composite = 0.0

# 恢复已有 checkpoint 时
if self.last_epoch > 0:
    test_stats, _ = evaluate(...)
    for k in test_stats:
        best_stat["epoch"] = self.last_epoch
        best_stat[k] = test_stats[k][0]
    best_composite = _composite_score(best_stat)

# 训练循环中
for epoch in range(start_epoch, args.epochs):
    ...
    test_stats, coco_evaluator = evaluate(...)

    for k in test_stats:
        if k in best_stat:
            if test_stats[k][0] > best_stat[k]:
                best_stat["epoch"] = epoch
            best_stat[k] = max(best_stat[k], test_stats[k][0])
        else:
            best_stat["epoch"] = epoch
            best_stat[k] = test_stats[k][0]

    # 用联合分数决定是否保存 best.pth
    current_score = _composite_score(test_stats)
    if current_score > best_composite:
        best_composite = current_score
        if self.output_dir:
            dist_utils.save_on_master(self.state_dict(), self.output_dir / "best.pth")

    # 正确的打印（不再被 bbox 值污染）
    print(f"best_stat: {best_stat}")
```

**可选增强**: 如果特别关心中小人体，可以调整为 `S = 0.3 × bbox_AP + 0.5 × kp_AP + 0.2 × kp_AP_medium`，但这需要 expose medium AP 到 test_stats 中。

---

### Bug 2: `best_stat["epoch"]` 记录混乱

**现状**: 同一行代码 `best_stat["epoch"] = epoch if test_stats[k][0] > best_stat[k] else best_stat["epoch"]` 在遍历 bbox 和 keypoints 时反复覆盖 `epoch` 字段，只有 dict 迭代最后一项的 epoch 被保留。

**解决方案**:

| 是什么                         | 为什么                                                   | 怎么做                                                                                                                          |
| ------------------------------ | -------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------- |
| 每个 metric 独立记录最优 epoch | 恢复训练时无法确定每个 metric 的最优 epoch。应该分别记录 | 将`best_stat["epoch"]` 改为 dict: `{"coco_eval_bbox": 35, "coco_eval_keypoints": 28, ...}` 或直接依赖 log.txt 中的 log 数据 |

---

## 二、高优先级优化

### 优化 1: "人-未知" 类别处理

**现状分析**:

- 占人体实例 16.7%（579 个），数量不少
- BBox AP 仅 32.96，Keypoints AP 仅 19.89 — 是所有类别中最差的
- Async-style metrics 显示 mean_r 仅 0.3566，说明大部分"未知"没有被召回
- "未知姿态"是标注兜底类别，包含遮挡严重/太小/太远/模糊/标注无法统一的样本

**问题本质**:

1. 这些样本视觉分布高度分散，模型难以学习统一特征
2. "未知"与所有已知姿态形成标签冲突（已知和未知容易互相混淆）
3. 低质量标注污染了分类 loss 和匹配过程

**解决方案 A — 推荐**:

| 是什么                                          | 为什么                                                                                                                   | 怎么做                    |
| ----------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------ | ------------------------- |
| 将"未知"类别的样本从姿态分类 loss 中设为 ignore | 保留 bbox 和关键点监督，但不强迫模型学到"未知"这个不可学的分类。这些样本的关键点标注仍然有用（如果标注质量可以接受的话） | 修改`DETRPoseCriterion` |

**修改文件**: `ecdetpose/engine/edgecrafter/detrpose_criterion.py`

```python
# 方案 A: 在 loss 计算时对 "未知" 类别 ignore
# 1. 首先确认"未知"的 class_id（假设为 7，即 人-未知 的索引）
UNKNOWN_CLASS_ID = 7  # 根据数据集的标注顺序

# 2. 修改 loss_labels() 函数:
def loss_labels(self, outputs, targets, indices, num_boxes, log=True):
    src_logits = outputs['pred_logits']
    idx = self._get_src_permutation_idx(indices)
    target_classes_o = torch.cat([t["labels"][J] for t, (_, J) in zip(targets, indices)])
    target_classes = torch.full(src_logits.shape[:2], self.num_classes,
                                dtype=torch.int64, device=src_logits.device)
    target_classes[idx] = target_classes_o

    target_classes_onehot = ...
    # ↓ 新增: 将未知类别的 target 也设为 ignore
    unknown_mask = (target_classes != UNKNOWN_CLASS_ID)
    target_classes_onehot = target_classes_onehot[:,:,:-1]

    loss_ce = sigmoid_focal_loss(...) * src_logits.shape[1]
    # ↓ 新增: 只对非未知类别计算 loss
    loss_ce = loss_ce * unknown_mask.float().unsqueeze(-1)
    ...

# 3. 同样修改 loss_vfl() / loss_mal() 中的分类 loss 部分
```

**解决方案 B — 备选**:

| 是什么                                        | 为什么                                                   | 怎么做                                                                                                                                                          |
| --------------------------------------------- | -------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 在数据加载/标注层面将"未知"设为 ignore region | 完全不让这些样本参与分类训练，但仍保留 bbox 和关键点监督 | 在`CocoDetection` dataset 中，对 category_id 为"未知"的标注，将 label 设为 ignore（即不在训练 target 中出现），但保留 bbox 和 keypoints 信息供检测/关键点使用 |

**解决方案 C — 不推荐**:

| 是什么                       | 为什么                                 | 怎么做                                                         |
| ---------------------------- | -------------------------------------- | -------------------------------------------------------------- |
| 降低"未知"类别的 loss weight | 保留一定分类能力但减少对整体训练的干扰 | 在 MultiTaskCriterion 中按 class 加权，给未知类别较低的 weight |

---

### 优化 2: 提升中小人体关键点性能

**现状分析**:

- Medium KP AP 仅 30.3，Large KP AP 为 68.5，差距 38.2 个百分点
- 这是当前最大的性能瓶颈
- 中目标的人体实例数 1435 个，占全部 4445 个实例的 32.3%

**问题诊断方向**:

- 当前输入分辨率 416×768，特征图下采样后最小尺度的空间分辨率很低
- 人体检测框对应的特征区域仅几十个像素，对 17 个关键点来说信息不足
- 训练时的 Mosaic (output_size=320) 进一步缩小了有效分辨率
- 没有多尺度训练配置

**解决方案**:

#### 2a. 开启多尺度训练

| 是什么                          | 为什么                                                                     | 怎么做                                               |
| ------------------------------- | -------------------------------------------------------------------------- | ---------------------------------------------------- |
| 每个 batch 使用不同的输入分辨率 | 让模型对不同尺度的特征都有训练信号，中小人体在较大分辨率下获得更多特征信息 | 修改`train_dataloader.collate_fn.base_size_repeat` |

**修改文件**: `configs/ecdetpose/ecdetpose_l_body_pose_multitask_ecdet_matched.yml`

```yaml
# 当前配置 (第 88-94 行):
collate_fn:
  type: BatchImageCollateFunction
  base_size: 640
  base_size_repeat: ~       # ← 改为一个列表即可开启多尺度
  stop_epoch: 100000
  mixup_prob: 0.2
  mixup_epochs: [0, 12]

# 修改为:
collate_fn:
  type: BatchImageCollateFunction
  base_size: 640
  base_size_repeat: [480, 512, 544, 576, 608, 640, 672, 704, 736, 768, 800]  # 多尺度
  stop_epoch: 100000
  mixup_prob: 0.2
  mixup_epochs: [0, 12]
```

**注意**: 需要验证 `base_size_repeat` 对 keypoints 的处理是否正确（见 `ecdetpose/engine/data/dataloader.py` 91-220 行的 `BatchImageCollateFunction`），确认关键点坐标不会被错误缩放。

#### 2b. 提高输入分辨率

| 是什么                   | 为什么                                                                                             | 怎么做                          |
| ------------------------ | -------------------------------------------------------------------------------------------------- | ------------------------------- |
| 增大训练和推理的输入尺寸 | 更多的像素 → 更细致的特征 → 关键点定位更准。当前 416×768 对检测来说够，但对 17 点关键点可能偏小 | 修改 config 中的`Resize` 参数 |

```yaml
# 当前:
# 训练
- {type: Resize, size: [416, 768]}
# 验证
- {type: Resize, size: [416, 768]}

# 修改为（权衡显存和精度）:
- {type: Resize, size: [512, 960]}  # 或 [640, 960]
```

**影响**: 显存增加约 50%，推理速度下降。如果显存不够，可以用多尺度训练替代（只在部分 step 使用大分辨率）。

#### 2c. 增大关键点 loss 中小目标的权重

| 是什么                               | 为什么                                                     | 怎么做                                     |
| ------------------------------------ | ---------------------------------------------------------- | ------------------------------------------ |
| 在关键点 loss 中给中小目标更高的权重 | 当前 large 目标主导了 loss，模型倾向优化大目标而忽略小目标 | 修改`DETRPoseCriterion.loss_keypoints()` |

**修改文件**: `ecdetpose/engine/edgecrafter/detrpose_criterion.py:207-229`

```python
def loss_keypoints(self, outputs, targets, indices, num_boxes):
    idx = self._get_src_permutation_idx(indices)
    src_keypoints = outputs['pred_keypoints'][idx]

    Z_pred = src_keypoints[:, 0:(self.num_body_points * 2)]
    targets_keypoints = torch.cat([t['keypoints'][i] for t, (_, i) in zip(targets, indices)], dim=0)
    targets_area = torch.cat([t['area'][i] for t, (_, i) in zip(targets, indices)], dim=0)

    Z_gt = targets_keypoints[:, 0:(self.num_body_points * 2)]
    V_gt = targets_keypoints[:, (self.num_body_points * 2):]

    pose_loss = F.l1_loss(Z_pred, Z_gt, reduction='none')
    pose_loss = pose_loss * V_gt.repeat_interleave(2, dim=1)

    # ↓ 新增: 基于面积的反比加权，小目标获得更高权重
    area_weights = 1.0 / (targets_area.sqrt() + 1e-6)  # 反比于 sqrt(area)
    # 归一化到 [0.5, 2.0] 范围
    area_weights = area_weights / area_weights.mean().clamp(min=1e-6)
    area_weights = area_weights.clamp(0.5, 2.0)

    losses = {}
    losses['loss_keypoints'] = (pose_loss * area_weights.unsqueeze(-1)).sum() / num_boxes
    ...
```

#### 2d. 增加针对中小人体的采样增强

| 是什么                             | 为什么                                                         | 怎么做                                 |
| ---------------------------------- | -------------------------------------------------------------- | -------------------------------------- |
| 在数据增强中增加对小目标友好的变换 | 让模型更多见到"小人体"的视角，弥补数据分布中大目标占主导的问题 | 添加`RandomScale` 或调整 Mosaic 参数 |

```yaml
# 在 data transforms 中增加（在 Mosaic 之后）:
transforms:
  ops:
    - {type: PoseMosaic, output_size: 320}
    - {type: RandomPhotometricDistort, p: 0.5}
    - {type: RandomZoomOut, fill: 0}
    # ↓ 新增: 随机缩放，让中小目标有时被放大
    - {type: RandomScale, scale_range: [0.5, 1.5], p: 0.3}
    - {type: RandomIoUCrop, p: 0.8}
    ...
```

---

### 优化 3: "人-趴" 关键点性能提升

**现状分析**:

- BBox AP = 85.25（非常好），但 Keypoints AP = 63.55（与 BBox 差距 21.7）
- 这是检测已解决但姿态定位未解决的典型类别
- 可能原因: 水平人体左右方向难判断、肢体相互遮挡、横向姿态的数据增强不足

**解决方案**:

| 是什么                     | 为什么                                                                                            | 怎么做                                                            |
| -------------------------- | ------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------- |
| 增加针对水平姿态的数据增强 | 当前只有`RandomHorizontalFlip`，对趴着/躺着的人体没有专门的旋转增强（但要注意关键点变换正确性） | 添加随机旋转 ±15°（小心关键点变换）或增加针对俯卧姿态的专门增强 |

```yaml
# 方案 A: 安全的小角度旋转（关键点可以正确变换）
- {type: RandomRotation, degrees: 15, p: 0.3}  # 需确认 keypoint 变换正确

# 方案 B: 提高趴姿样本的采样概率（如果数据集支持）
# 在 dataloader 中使用 WeightedRandomSampler，给"人-趴"更高权重
```

**注意**: 旋转增强需要验证 poses 的关键点坐标转换是否正确。

---

## 三、中优先级优化

### 优化 4: 单独统计各关键点误差

**现状分析**: 当前只有整体 KP AP，无法判断哪些关键点是瓶颈。如果手腕/脚踝等末端点误差大 → 分辨率问题；如果肩/髋等中心点也差 → 姿态方向或标注问题。

**解决方案**:

| 是什么                          | 为什么                                     | 怎么做                                       |
| ------------------------------- | ------------------------------------------ | -------------------------------------------- |
| 在评估时输出每个关键点的单独 AP | 精确定位瓶颈：是末端点漂移还是整体定位不准 | 利用 COCO evaluator 已有的 per-keypoint 统计 |

**修改文件**: `ecdetpose/engine/solver/detpose_solver.py` 的 `evaluate()` 函数

```python
# 在 evaluate() 函数中，coco_evaluator.accumulate() 和 summarize() 之后:

# 获取每个关键点的统计
coco_eval_kp = coco_evaluator.coco_eval.get("keypoints")
if coco_eval_kp is not None and hasattr(coco_eval_kp, 'eval'):
    precisions = coco_eval_kp.eval["precision"]  # shape: [T, R, K, A, M]
    # K 维对应 17 个关键点
    kp_names = [
        "nose", "left_eye", "right_eye", "left_ear", "right_ear",
        "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
        "left_wrist", "right_wrist", "left_hip", "right_hip",
        "left_knee", "right_knee", "left_ankle", "right_ankle",
    ]
    for k_idx, name in enumerate(kp_names):
        ap = np.mean(precisions[..., k_idx, -1], axis=(0, 1)) * 100
        print(f"  Keypoint {name}: AP={ap:.1f}")
```

---

### 优化 5: 增加"人-躺坐"和"人-蹲"的样本权重

**现状分析**: 人-躺坐 仅 32 实例，人-蹲 仅 65 实例，样本严重不足。KP AP 分别为 56.43 和 54.95。

**解决方案**:

| 是什么                           | 为什么                                | 怎么做                                    |
| -------------------------------- | ------------------------------------- | ----------------------------------------- |
| 对稀有类别做重复采样或 loss 加权 | 32 个样本无法让模型学到稳定的姿态特征 | 在 dataset 层面或 loss 层面对稀有姿态加权 |

```python
# 方案 A: 在 collate 函数中做 mixup 时偏向稀有类别
# 方案 B: 在 loss 中按类别频率反比加权（修改 criterion）
```

或更根本的方案：**扩充数据集**。针对这几种姿态专门收集/标注更多数据。

---

### 优化 6: 降低 Keypoint Feature Map 的步长

**现状分析**: 当前 HybridEncoder 输出 stride 为 [8, 16, 32]。对于 416×768 输入，最高分辨率 feature map 仅 52×96。一个中等人体（box ~100×200）在 feature map 上只有 ~12×25 的感受野区域，对 17 点关键点定位来说非常粗糙。

**解决方案**:

| 是什么                         | 为什么                           | 怎么做                        |
| ------------------------------ | -------------------------------- | ----------------------------- |
| 增加更高分辨率的 feature level | 更多空间分辨率 → 关键点定位更准 | 修改 encoder 或 backbone 配置 |

```yaml
# 方案 A: 修改 Backbone 输出更浅层的特征
# 例如从 3 级改为 4 级: stride [4, 8, 16, 32]

# 方案 B: 在 pose_decoder 中添加高分辨率输入
# 例如直接 concat backbone 的 stride=4 特征到 pose_decoder 的输入
```

**注意**: 这会显著增加计算量和显存。需要权衡。

---

### 优化 7: 调整 DET / POSE loss weights 平衡

**现状分析**: 当前 `det_weight: 1.0, pose_weight: 1.0`。从 log 中看初始训练 loss:

- `train_det_loss_bbox`: ~0.6
- `train_pose_loss_keypoints`: ~0.004

pose loss 远小于 det loss，但权重相同。可能 det loss 主导了共享 backbone 的梯度。

**解决方案**:

| 是什么                                 | 为什么                       | 怎么做      |
| -------------------------------------- | ---------------------------- | ----------- |
| 尝试提高 pose_weight 或降低 det_weight | 让共享特征更有利于关键点定位 | 修改 config |

```yaml
# 逐步尝试:
MultiTaskCriterion:
  det_weight: 0.5   # 降低
  pose_weight: 1.5  # 提高
```

**注意**: 这是实验性配置，需要观察 bbox AP 是否会恶化。

---

## 四、探索性优化（值得尝试但不保证效果）

### 优化 8: 关键点 loss 增加 OKS-aware 权重

**现状分析**: 当前 `loss_keypoints` 使用 `F.l1_loss` 均匀加权所有可见点（按 visibility mask），但没有考虑不同关键点的定位难度差异。

**解决方案**:

| 是什么                                    | 为什么                                                                                                  | 怎么做                                                      |
| ----------------------------------------- | ------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------- |
| 使用 per-keypoint sigmas 对 loss 进行加权 | 眼睛、鼻子等小区域关键点需要更高精度，手腕、脚踝等末端点位置变化大。COCO 标准 sigmas 已经反映了这种差异 | 已有 OKS 计算基础设施，在 loss 中加入 sigma-based weighting |

```python
# 修改 detrpose_criterion.py loss_keypoints():
# 将 per-keypoint sigmas 纳入 loss weight
sigmas = torch.tensor(self.matcher.sigmas, device=Z_pred.device)
# 大 sigma → 低权重（该关键点天然方差大）
kp_weight = 1.0 / (2 * sigmas * sigmas)  # 或类似变体
kp_weight = kp_weight / kp_weight.sum() * len(sigmas)  # 归一化
# 将 kp_weight 乘入 pose_loss
```

---

### 优化 9: BBox 端 — 分析分类混淆矩阵

**现状分析**: AR50=97.8% 说明几乎能检测到所有目标，但 AP=71.4 低于 AR100=85.2。这说明不是漏检问题，而是:

1. 类别混淆（未知 ↔ 已知姿态之间）
2. 置信度排序不理想
3. 高 IoU 阈值下框不够紧

**解决方案**:

| 是什么                                                | 为什么                                             | 怎么做                                     |
| ----------------------------------------------------- | -------------------------------------------------- | ------------------------------------------ |
| 输出 confusion matrix 和 confidence calibration curve | 判断 bbox 性能下降是由于类别混淆还是框定位不够精确 | 在 evaluate() 中增加 confusion matrix 计算 |

```python
# 在 _print_async_style_metrics 之后添加
from sklearn.metrics import confusion_matrix
# 收集所有 (pred_label, gt_label, score) 三元组
# 计算混淆矩阵 (10×10)
# 打印日志
```

---

### 优化 10: 训练时增加 CutOut / RandomErasing 增强

**现状分析**: 当前数据增强主要是 Mosaic + PhotometricDistort + ZoomOut + IoUCrop + Flip。对于遮挡场景（尤其是关键点被遮挡的情况），没有专门的增强。

**解决方案**:

| 是什么                           | 为什么                                                   | 怎么做                               |
| -------------------------------- | -------------------------------------------------------- | ------------------------------------ |
| 添加 CutOut / RandomErasing 增强 | 模拟遮挡场景，让模型学会从部分可见区域推断被遮挡的关键点 | 在 ToTensor 之后、Normalize 之前添加 |

```yaml
transforms:
  ops:
    ...
    - {type: Resize, size: [416, 768]}
    - {type: ToTensor}
    # ↓ 新增: 在归一化之前做 cutout
    - {type: RandomErasing, p: 0.3, scale: [0.02, 0.15], ratio: [0.3, 3.3]}
    - {type: Normalize, ...}
```

---

### 优化 11: 延长训练 + 调整 no_aug_epoch

**现状分析**: 当前 `warmup_iter: 1000, flat_epoch: 12, no_aug_epoch: 34`，总 epochs=80。但 best checkpoint 在 epoch 35 就被选中了（几乎正好是 no_aug_epoch 之后）。

**解决方案**:

| 是什么                          | 为什么                                                                     | 怎么做                           |
| ------------------------------- | -------------------------------------------------------------------------- | -------------------------------- |
| 延长训练轮数或调整 no_aug_epoch | 当前可能在 epoch 35-80 之间还有优化空间，但训练提前结束了 fine-tuning 阶段 | 尝试 epochs=120，no_aug_epoch=60 |

```yaml
epochs: 120
no_aug_epoch: 60
```

---

## 五、优先级排序

| 优先级 | 修改项                        | 预期影响                 | 实施难度   |
| ------ | ----------------------------- | ------------------------ | ---------- |
| 🔴 P0  | Bug 1: 修复 best.pth 选择逻辑 | 确保选到最优 checkpoint  | 低         |
| 🔴 P0  | 优化 1: 处理"人-未知"类别     | +2~5 KP AP，减少分类混淆 | 中         |
| 🟠 P1  | 优化 2a: 开启多尺度训练       | +3~8 medium KP AP        | 低         |
| 🟠 P1  | 优化 2b: 提高输入分辨率       | +2~5 overall KP AP       | 中（显存） |
| 🟠 P1  | 优化 2c: 中小目标 loss 加权   | +3~5 medium KP AP        | 中         |
| 🟡 P2  | 优化 4: 各关键点误差分析      | 诊断工具，指导后续优化   | 低         |
| 🟡 P2  | 优化 3: 水平姿态增强          | +2~5 人-趴 KP AP         | 中         |
| 🟡 P2  | 优化 7: 调整 loss weight      | +1~3 overall KP AP       | 低         |
| 🔵 P3  | 优化 5/6/8/9/10/11            | 累积性改进               | 中-高      |

**建议的迭代顺序**:

1. 先修 Bug 1（不费力，确保后续评估正确）
2. 修优化 1（处理"人-未知"，可能就有明显提升）
3. 同时做优化 2a（多尺度训练）+ 优化 4（关键点误差分析）
4. 根据关键点误差分析结果，决定下一步投入方向

---

## 六、日志中的其他值得关注的问题

### 6.1 训练脚本中 config 路径被注释

[train_body_pose_multitask.sh](ecdetpose/scripts/train_body_pose_multitask.sh) 第 6 行的人体姿态 config 被注释掉了，第 7 行是 face detk config。需要确认这次实验确实用的是正确的 config（可能通过环境变量 `CONFIG` 覆盖）。

### 6.2 Train loss 收敛趋势

从日志行 1-112 的 training loss 来看:

- `train_loss`: 388 → 84（12 epochs, 约 14 steps/epoch）
- `train_det_loss_bbox`: 0.619 → 0.127
- Det losses 下降平稳，pose losses 也在正常下降

说明训练本身正常收敛，没有爆炸或停滞。

### 6.3 狗和牵绳的关键点 AP = -100

这是正确的行为——这些类别没有关键点标注，evaluator 将它们标记为不可评估。确认 pose_mask 过滤逻辑工作正常。
