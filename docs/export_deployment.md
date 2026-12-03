# ECDetPose 模型导出与部署完整指南

> 版本：图内几何关联单输出方案
> 核心特性：**单张量输出 + 零精度损失**（推理路径完全不变，只改输出格式）

---

## 目录

1. [功能总览](#1-功能总览)
2. [输出格式详解（契约）](#2-输出格式详解契约)
3. [功能开关与代码修改](#3-功能开关与代码修改)
4. [阈值优化（analyze_merge_thresholds.py）](#4-阈值优化analyze_merge_thresholdspy)
5. [完整部署链路（新手按步骤执行）](#5-完整部署链路新手按步骤执行)
6. [工具使用说明（全部参数）](#6-工具使用说明全部参数)
7. [部署注意事项](#7-部署注意事项)
8. [常见问题（FAQ）](#8-常见问题faq)
9. [历史背景与技术遗产](#9-历史背景与技术遗产)

---

## 1. 功能总览

### 1.1 要解决的问题

ECDetPose 是检测 + 姿态双任务模型，模型原始输出是两个 dict（检测分支 + 姿态分支），共 4 个张量、两种 query 数量（检测 300、姿态 60）。部署时下游通常需要**"一个目标 = 一个检测框 + 一组关键点"**的统一张量。

### 1.2 解决方案：图内几何关联

在**模型图内部**完成两个分支的合并（`merged_output` 模式）：

```
det 分支 [B, 300]: cls + xyxy + conf
pose 分支 [B, 60]: 关键点
        ↓ 图内几何关联（关键点包围盒 vs 检测框 IoU 匹配）
merged 单张量 [B, 300, 6 + 3*K]
```

**关键特性**：

| 特性        | 说明                                                      |
| ----------- | --------------------------------------------------------- |
| 零精度损失  | 推理路径（两个 decoder 的前向）完全不变，只在输出时做关联 |
| 无 ROI 依赖 | 关联靠推理时计算的几何匹配，不依赖任何训练过的索引        |
| ONNX 可导出 | 全链路纯算子（IoU/max/argsort/gather/scatter_add/topk）   |
| 动态 batch  | 输出维度 batch 可动态变化                                 |

### 1.3 为什么不用"框引导姿态"（ROI）

早期曾尝试用检测框引导姿态分支（初始化/选择），五轮实验全部负收益（kpts AP -4.5 ~ -13），已回退基线。**本方案是独立于该方向的部署格式方案**——关联从"训练过的索引"改为"推理时计算的几何匹配"。完整实验记录见 [ROI_EXPERIMENTS_SUMMARY.md](./ROI_EXPERIMENTS_SUMMARY.md)。

---

## 2. 输出格式详解（契约）

```
merged[B, N=300, 6 + 3*K]     （K = 关键点数，17 → 每行 57 列）
┌──────┬─────────────┬──────┬──────────────────────────┐
│ [0]  │ [1:5]       │ [5]  │ [6 : 6+3K]               │
│ 类别id│ 框 xyxy(4)  │ 置信度│ 关键点 K × (x, y, conf) │
└──────┴─────────────┴──────┴──────────────────────────┘
```

| 字段                | 说明                                                                                                                                                     |
| ------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `[0]` 类别 id     | float，det 分支类别空间（与训练配置的 num_classes 一致）                                                                                                 |
| `[1:5]` 框        | **xyxy 归一化 [0,1]**，下游按实际输入尺寸缩放                                                                                                      |
| `[5]` 置信度      | det 分支`sigmoid(score).max`                                                                                                                           |
| `[6:6+3K]` 关键点 | (x, y, conf)，**归一化 [0,1]**；conf = **per-keypoint 置信度**（0-1，`实例分数 × 关节质量`，由关节点质量分支输出；未匹配到框的行 conf=0） |
| 行数                | 恒 300（det query 数）                                                                                                                                   |
| **行序**      | **严格按置信度降序**（图内 `topk` 重排）                                                                                                         |

**语义要点**：

- 关键点通过 IoU 匹配挂载到检测框（关键点包围盒 vs 框，`merge_iou_thresh` 阈值），**且要求 det 与 pose 预测类别一致**（关键点只挂到两个分支一致认可的姿态类别框上——人-未知/狗的框即使 IoU 高也不会被挂载），未匹配的 pose 不出现在输出中
- 低置信度检测框（conf < `merge_det_thresh`）**仍然输出**（行保留、关键点 conf=0），只是不参与匹配——下游按自己的阈值过滤
- 一个检测框最多挂一组关键点（冲突时保留 pose 置信度最高者）
- **per-keypoint 置信度**（第 3 列）= 实例分数 × 关节质量。关节质量由新增的**关节点质量分支**（`DETRTransformer.joint_score_embed`，每个 decoder 层一个 Linear）输出 `pred_keypoint_logits [B, Q, K]`，训练时用 **OKS 软标签 + BCE** 监督（`loss_keypoint_score`）——该点离真实位置越近分数越高。**需微调训练生效**（新分支 + 新损失）；旧 checkpoint 加载（strict=False，新参数随机初始化）后微调，微调前推理该列回退为全 1

---

## 3. 功能开关与代码修改

### 3.1 配置开关（[ecdetpose.yml](ecdetpose/configs/ecdetpose/ecdetpose.yml)）

```yaml
ECDetPose:
  merged_output: False      # 部署导出专用：推理时返回单张量 [B, N, 6+3K]
  merge_iou_thresh: 0.45    # IoU 匹配阈值：低于该值的姿态不挂载到检测框
  merge_det_thresh: 0.3     # 匹配前过滤低置信度检测框（防假阳性框抢 pose）
```

| 参数                 | 默认  | 作用                                                                                                                                                                                                         | 设置方法                                               |
| -------------------- | ----- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------ |
| `merged_output`    | False | 开启单张量输出                                                                                                                                                                                               | 部署导出前置 True；**训练/评估配置不要开启**     |
| `merge_iou_thresh` | 0.45  | 姿态包围盒与框的 IoU 低于此值不挂载                                                                                                                                                                          | 数据驱动（见 §4）                                     |
| `merge_det_thresh` | 0.3   | 匹配前过滤低置信度框（防假阳性抢 pose）                                                                                                                                                                      | ≈ 下游 conf 过滤阈值                                  |
| `kpt_class_ids`    | None  | **有姿态标注的检测类别白名单**；None = 不限制。训练时被 pose_mask 排除的类（如 人-未知/狗）在此列外，推理时预测为这些类的 pose query **关键点直接输出全 0**（输出层语义，merged 与双输出都生效） | 与训练数据的 pose_mask 标注一致（body_pose 为 [0..6]） |

### 3.2 修改的文件

| 文件                                                                      | 修改内容                                                                                                                                                                                               |
| ------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| [detpose.py](ecdetpose/engine/edgecrafter/detpose.py)                      | `merged_output` / `merge_iou_thresh` / `merge_det_thresh` 参数；`_box_iou`（向量化 IoU）；`_merge_outputs`（图内几何关联：IoU 匹配 → 冲突消解 → scatter 挂载 → 置信度排序）；forward 分支 |
| [ecdetpose.yml](ecdetpose/configs/ecdetpose/ecdetpose.yml)                 | 上述 3 个配置项                                                                                                                                                                                        |
| [torch_inf.py](ecdetpose/tools/inference/torch_inf.py)                     | `--merged` 模式：跳过 postprocessor，直接消费单张量                                                                                                                                                  |
| [export_onnx.py](ecdetpose/tools/deployment/export_onnx.py)                | 单输出导出：强制`merged_output=True`、`--check/--verify/--simplify/--batch/--output`                                                                                                               |
| [analyze_merge_thresholds.py](ecdetpose/tools/analyze_merge_thresholds.py) | 阈值数据驱动分析（见 §4）                                                                                                                                                                             |

### 3.3 输出合并的完整流程（图内几何关联实现）

新增 `merged_output` / `merge_iou_thresh` 参数 + `_box_iou`（向量化 IoU）+ `_merge_outputs`（图内几何关联）：

```text
输入: det [B, 300] + pose [B, 60]（原始输出，推理路径完全不变 → 零精度损失）
 ① 关键点包围盒 [B, 60, 4]（min/max）vs 检测框 [B, 300, 4] → IoU 矩阵 [B, 60, 300]
 ② 每个 pose 匹配 IoU 最大的 det 行；低于 merge_iou_thresh 不挂载
 ③ 冲突消解（确定性）：按 (det, conf 降序) 排序 → 每组 det 只保留最高 conf 的 pose
    （无效 pose 排序键加 1e9 罚项，不抢占槽位）
 ④ scatter_add 挂载关键点 + per-keypoint 置信度
 ⑤ 行序按 det 置信度降序重排（topk + gather）
输出: merged [B, 300, 6+3K] = [cls | xyxy | conf | kpts×3]
```

| 步骤 | 操作                                                                                                 | 形状变化                                               | 目的                                     | 主要算子                                 |
| ---- | ---------------------------------------------------------------------------------------------------- | ------------------------------------------------------ | ---------------------------------------- | ---------------------------------------- |
| ①   | 关键点 min/max 取包围盒，与检测框算 IoU                                                              | [B,60] → [B,60,4] × [B,300,4] →**[B,60,300]** | 几何相似度矩阵                           | `min/max`、`unbind/stack`、`clamp` |
| ②   | 每 pose 取 IoU 最大行 + 阈值过滤 +**conf 过滤匹配池**（`merge_det_thresh`，防假阳性抢 pose） | → [B,60] × 2                                         | 初步匹配 + 两级过滤                      | `where`、`max`                       |
| ③   | 按 (det, conf 降序) 排序，每组 det 保留最高 conf 的 pose（无效 pose 键加 1e9 罚项）                  | [B,60]                                                 | 冲突消解（一个框只挂一组关键点，确定性） | `argsort`、`gather`、`!=`          |
| ④   | 胜出 pose 的关键点 + per-keypoint 置信度（特征响应映射）scatter 到对应 det 行                        | → [B,300,K*3]                                         | 挂载                                     | `scatter_add`（重复索引求和无冲突）    |
| ⑤   | 按 det 置信度降序重排 300 行                                                                         | [B,300,57]                                             | 输出顺序确定，下游取前 N 行即最高置信度  | `topk`、`gather`                     |

**关键设计点**：

- **零精度损失**：①②③④⑤ 全部在输出阶段完成，两个 decoder 的前向与基线完全一致
- **匹配池过滤**：`merge_det_thresh` 把低置信度框排除在匹配之外（IoU 列置 -1），但行仍输出——防"假阳性框抢 pose"（见 §4.1 机制）
- **冲突消解确定性**：排序键 = `det×1000 - pose_conf`，同框内高 conf 先排；无效 pose 加 1e9 罚项排最后，不会抢占真实匹配的槽位（该逻辑曾有错位 bug，已被 20 轮随机对照测试抓出并修复）

### 3.4 冲突消解机制（实现细节，了解即可）

多个姿态可能匹配同一检测框。图内用确定性方案：按 (检测框, pose 置信度降序) 排序，每组框只保留最高置信度的 pose；低 IoU 的无效 pose 排序键加罚项，保证不抢占槽位。该逻辑已通过 5 类场景测试（含 20 轮随机对照验证）与 ONNX 端到端一致性验证。

---

## 4. 阈值优化（analyze_merge_thresholds.py）

### 4.1 为什么需要阈值：影响机制与敏感方向

**两个阈值只影响"关联"**（哪些检测框行携带关键点），**不影响检测/姿态本身的数值**（框、分数、关键点坐标完全不变）——所以阈值设置不当的风险是"关键点挂载的召回/精度下降"，而不是模型精度下降。

**影响机制**：

| 阈值                 | 机制                                                                                                                                                 | 设太高                                                                 | 设太低                                                                                                         |
| -------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------- |
| `merge_det_thresh` | 匹配用`argmax(IoU)`，**只看几何重叠、不看框置信度**——低置信度假阳性框只要与姿态包围盒重叠度高，就能"抢走" pose（这是该阈值存在的根本原因） | 真人体框被滤出匹配池 → pose 无处可挂 →**关键点召回下降**       | 假阳性框留在池里抢 pose → 关键点挂到垃圾框 →**关联精度下降**（且下游本来就会过滤掉这些框，挂载纯浪费） |
| `merge_iou_thresh` | 姿态包围盒（紧贴关键点，覆盖约 90% 高度 × 70% 宽度）与完整人体框的**天然 IoU 只有 0.4~0.8**——阈值必须低于这个分布的主体                     | 正确匹配被丢弃（IoU > 0.8 的匹配几乎不存在）→**关键点召回下降** | 几乎任何重叠都挂 → 错挂相邻人体 →**关联精度下降**                                                      |

**敏感方向总结**：两个阈值都是"**关联召回 vs 关联精度**"的权衡——

```
merge_det_thresh ↑ → 召回↓ 精度↑       merge_iou_thresh ↑ → 召回↓ 精度↑
merge_det_thresh ↓ → 召回↑ 精度↓       merge_iou_thresh ↓ → 召回↑ 精度↓
```

**灵敏度评估**：阈值的影响是**边际的**（不是开关级的）——0.40 与 0.50 的差异只体现在 IoU 落在两者之间的边缘匹配上（通常 < 5% 样本）。真正的风险区间在极端值（> 0.6 丢匹配、< 0.1 乱挂），合理区间内调整的收益有限，验收标准（§4.4）确认即可。

### 4.2 数据驱动设置方法

**原理**：用验证集标注计算"GT 关键点包围盒 vs GT 人体框"的 IoU 分布——这就是**正确匹配的天然 IoU**（与模型无关，纯标注几何）。阈值应取分布的低分位。

```bash
python tools/analyze_merge_thresholds.py \
  --ann /code/EdgeCrafter/dataset/body_pose/annotations_multitask/instances_val.json
```

**输出解读**（body_pose 数据集实测结果）：

```text
[vis ≥ 1（推荐参考）] 样本数: 3980（跳过 2675）
  p 5 = 0.408  p10 = 0.455  p25 = 0.530  p50 = 0.606  p75 = 0.672  p90 = 0.721
[vis ≥ 3（严格）] 样本数: ...（旧版逻辑，仅作对比）
建议 merge_iou_thresh ≈ p10 ~ p25 之间
```

**每个百分位的含义**：

| 百分位                  | 值            | 含义                                                  |
| ----------------------- | ------------- | ----------------------------------------------------- |
| p5 / p10                | 0.408 / 0.455 | 5%/10% 的正确匹配 IoU 低于此值（极端姿态/小目标）     |
| **p50（中位数）** | 0.606         | 一半的正确匹配 IoU ≥ 0.606——**分布主体健康** |
| p75 / p90               | 0.672 / 0.721 | 大多数正确匹配 IoU 很高（紧身框、站姿）               |

**解读结论**：

1. **分布形态健康**：p50 = 0.606 说明多数正确匹配的几何重叠度很高，IoU 匹配作为关联手段可靠
2. **p10 是安全下限**：若阈值 > 0.5，会丢弃超过 25% 的正确匹配（p25 = 0.530 意味着 25% 的正确匹配 IoU < 0.53）
3. **跳过样本的影响**：2675 个被跳过样本（可见关键点 < 3 个）是小目标/遮挡/极端姿态——`vis≥3` 与 `vis≥1` 两组 p10 的差可判断选择偏差方向（严格组 p10 显著更高 → 被跳过样本确实拉低分布 → 阈值应更保守）

**注意（重要）**：脚本给出的是 **GT 可见点包围盒**分布，而图内关联用的是**模型预测全点包围盒**（模型对不可见点会乱猜，把包围盒撑大/偏移）→ 实际关联 IoU 更低更散。**建议取 p10 附近甚至略低（0.40~0.45）**，而非 p25。

### 4.3 参数说明

| 参数              | 含义                                                                                                                           |
| ----------------- | ------------------------------------------------------------------------------------------------------------------------------ |
| `--ann`（必填） | 验证集标注 JSON（COCO keypoints 格式，含`annotations[].keypoints` 和 `annotations[].bbox`）                                |
| `--min-vis`     | 最小可见关键点数（默认 1）。`vis ≥ 1` 纳入遮挡/小目标样本（推荐）；`3` 为严格版（旧逻辑），两个分布对比可观察选择偏差方向 |

### 4.4 验收标准（阈值调完跑一次）

1. **召回**：高置信度人体框（conf > 0.5）拿到关键点的比例应 > 95%
2. **精度**：可视化抽查——挂载的关键点包围盒应落在对应框内

---

## 5. 完整部署链路（新手按步骤执行）

### 5.0 前置条件

```bash
# 环境（训练机，py311）
conda activate py311
pip install onnx onnxruntime onnxsim   # 导出验证所需（onnxsim 可选）

# 文件
checkpoint: /path/to/best.pth            # 多任务 checkpoint
配置:       ecdetpose/configs/ecdetpose/ecdetpose_l_body_pose_multitask_ecdet_matched.yml
```

### 5.1 确认配置

在配置中开启导出模式（或由导出脚本自动强制）：

```yaml
ECDetPose:
  merged_output: True        # 导出脚本会自动设置，手动确认也行
  merge_iou_thresh: 0.25     # 用 §4 的脚本结果
  merge_det_thresh: 0.25
```

### 5.2 Step 1：单图验证（torch_inf.py --merged）

```bash
cd /code/EdgeCrafter/ecdetpose
python tools/inference/torch_inf.py \
  -i /path/to/multi_person.jpg \
  -c configs/ecdetpose/ecdetpose_l_body_pose_multitask_ecdet_matched.yml \
  -r /path/to/best.pth \
  --merged
```

**期望输出**：

- 控制台：`Detected N boxes and M poses (K poses associated to boxes)`——K 与图内人体数一致
- 可视化：每个检测框内有关键点骨架；框+骨架为"一个目标"

**失败排查**：`K` 远小于人体数 → 阈值太高（`merge_iou_thresh` 降到 0.40 或更低）；骨架错挂 → 阈值太低。

### 5.3 Step 2：导出（export_onnx.py）

```bash
python tools/deployment/export_onnx.py \
  -c configs/ecdetpose/ecdetpose_l_body_pose_multitask_ecdet_matched.yml \
  -r /path/to/best.pth \
  -o /path/to/ecdetpose.onnx \
  --batch 2 --check --verify --simplify
```

**期望输出**：

```
merged output shape: (2, 300, 57)  (num_body_points=17, batch=2)
Exported onnx model to /path/to/ecdetpose.onnx
Check export onnx model done...
Simplify onnx model done...
onnxruntime vs torch 最大误差: 1.19e-07
Verify onnx model vs torch done...
```

### 5.4 链路步骤拆解（--check / --verify / --simplify 分别做了什么）

| 步骤         | 参数           | 作用                                                  | 失败含义                                 |
| ------------ | -------------- | ----------------------------------------------------- | ---------------------------------------- |
| 导出         | （基础）       | 生成 ONNX，dynamic batch                              | 报错见 §8 FAQ                           |
| 结构检查     | `--check`    | `onnx.checker.check_model` 验证图结构合法           | 图结构非法（极少见，多为算子版本问题）   |
| 端到端一致性 | `--verify`   | onnxruntime 跑同一输入 vs torch 输出，最大误差 < 1e-4 | 误差大 → 某算子导出声画不一致（见 FAQ） |
| 简化         | `--simplify` | onnxsim 折叠常量/冗余节点，减小体积                   | 简化后需重跑 verify 确认无影响           |

### 5.5 一条龙命令（含全部验证）

```bash
cd /code/EdgeCrafter/ecdetpose
# Step 1: 单图验证
python tools/inference/torch_inf.py -i /path/to/multi_person.jpg \
  -c configs/ecdetpose/ecdetpose_l_body_pose_multitask_ecdet_matched.yml \
  -r /path/to/best.pth --merged

# Step 2-5: 导出 + 结构检查 + 端到端一致性 + 简化
python tools/deployment/export_onnx.py \
  -c configs/ecdetpose/ecdetpose_l_body_pose_multitask_ecdet_matched.yml \
  -r /path/to/best.pth -o /path/to/ecdetpose.onnx \
  --batch 2 --check --verify --simplify
```

---

## 6. 工具使用说明（全部参数）

### 6.1 torch_inf.py（单图/目录/视频推理）

```bash
python tools/inference/torch_inf.py -i <输入> [参数...]
```

| 参数              | 默认                 | 含义                                                                    |
| ----------------- | -------------------- | ----------------------------------------------------------------------- |
| `-i, --input`   | 必填                 | 输入：图片 / 图片目录 / 视频                                            |
| `-c, --config`  | ecdetpose_l_coco.yml | 配置文件（部署建议用 multitask 配置）                                   |
| `-d, --device`  | cuda:0               | 推理设备                                                                |
| `-r, --resume`  | 无                   | 多任务 checkpoint（`--merged` 模式建议用）                            |
| `--det-resume`  | ecdet_l.pth          | inference-only 模式的检测权重                                           |
| `--pose-resume` | ecpose_l.pth         | inference-only 模式的姿态权重                                           |
| `--shared-init` | det                  | inference-only 模式共享 backbone 的初始化来源（det/pose）               |
| `--det-thresh`  | 0.25                 | 检测框置信度过滤阈值                                                    |
| `--pose-thresh` | 0.25                 | 姿态分数阈值（**merged 模式不生效**：pose 有效性由行内 vis 判定） |
| `--merged`      | 关                   | 单张量模式：跳过 postprocessor，模型直接输出 [B, N, 6+3K]               |
| `--num-workers` | 2                    | 视频处理的线程数                                                        |

### 6.2 export_onnx.py（模型导出）

```bash
python tools/deployment/export_onnx.py -r <checkpoint> [参数...]
```

| 参数             | 默认                | 含义                                                             |
| ---------------- | ------------------- | ---------------------------------------------------------------- |
| `-c, --config` | multitask 配置      | 配置文件（脚本自动强制`merged_output=True`）                   |
| `-r, --resume` | 无                  | 多任务 checkpoint（推荐必填）                                    |
| `-o, --output` | checkpoint同名.onnx | 输出 ONNX 路径                                                   |
| `--opset`      | 18                  | ONNX opset（`scatter_add`→ScatterElements reduction 需 ≥16） |
| `--batch`      | 1                   | 导出前的前向 batch（`--batch 2` 验证 batch 兼容性）            |
| `--check`      | 关                  | 导出后运行`onnx.checker` 结构检查                              |
| `--verify`     | 关                  | onnxruntime vs torch 输出对比（最大误差 <`--verify-tol`）      |
| `--verify-tol` | 1e-5                | 端到端一致性最大误差容忍度                                       |
| `--simplify`   | 关                  | onnxsim 图简化（建议与 verify 一起用，简化后确认无影响）         |

### 6.3 analyze_merge_thresholds.py（阈值分析）

```bash
python tools/analyze_merge_thresholds.py --ann <验证集标注> [--min-vis 1]
```

| 参数          | 默认 | 含义                                                                    |
| ------------- | ---- | ----------------------------------------------------------------------- |
| `--ann`     | 必填 | 验证集标注 JSON（COCO keypoints 格式）                                  |
| `--min-vis` | 1    | 最小可见关键点数；1 纳入遮挡/小目标（推荐），3 为严格版（对比选择偏差） |

---

## 7. 部署注意事项

1. **坐标归一化**：框和关键点均为 [0,1] 归一化，下游按实际输入尺寸缩放（动态输入尺寸安全）
2. **行序**：已按置信度降序，下游取前 N 行即为最高置信度
3. **vis 语义**：`vis=0` 行 = 无关键点（未匹配/低置信度框），下游按 vis 判断
4. **opset ≥ 16**：`scatter_add` 导出为 ScatterElements(reduction)，需 opset ≥ 16（默认 18）
5. **NMS 在图外**：模型输出全量 300 行，NMS/阈值由下游处理
6. **训练/评估配置不要开启** `merged_output`（评估路径依赖 dict 输出）
7. **阈值配置**：`merge_det_thresh` 与下游 conf 过滤阈值保持一致；`merge_iou_thresh` 用 §4 数据驱动
8. **batch 动态**：dynamic batch 已验证；若目标运行时（TRT）不支持动态 shape，导出时固定 batch=1 亦可（推理时传 batch=1）
9. **输入尺寸固定**：导出模型的输入尺寸 = `eval_spatial_size`（模型内多尺度 resize 尺寸与预计算锚点/位置编码在导出时固化——即导出时的 TracerWarning 来源）。**部署输入必须用该尺寸**（如 [416, 768]），换尺寸需用新配置重新导出

---

## 8. 常见问题（FAQ）

### Q1：导出报错 "unexpected merged shape"

模型没有按 merged 模式构建——确认 `merged_output=True` 在 `cfg.model` 首次访问前设置（导出脚本已处理）；或 checkpoint 与配置的 `num_body_points` 不一致（K 推导失败）。

### Q2：--verify 最大误差大（> 1e-3）

某算子导出声画不一致。排查顺序：① 确认 opset ≥ 16；② 简化前先 verify（`--simplify` 去掉重跑）；③ 升级 torch/onnxruntime。

### Q3：输出里关键点全零（vis=0）

① `merged_output` 未生效（见 Q1）；② `merge_iou_thresh` 太高（姿态包围盒与框 IoU 低于阈值）——降到 0.40 或按 §4 脚本重设；③ 阈值调优前先看单图验证（Step 1）确认姿态分支本身有输出。

### Q4：关键点挂错框（错挂相邻人体）

`merge_iou_thresh` 太低或 `merge_det_thresh` 太低（假阳性抢 pose）。提高 `merge_det_thresh`（对齐下游阈值）或提高 `merge_iou_thresh`。

### Q5：onnxruntime 没装

`pip install onnxruntime`；`--verify` 和 `--simplify`（onnxsim）都是可选验证步骤，不影响导出本身。

### Q6：导出的 batch 必须是 1 吗？

不需要——输出 dynamic batch（`--batch 2` 可验证）；若目标运行时只支持固定 batch，导出时输入 batch=1 并在部署端固定即可。

### Q7：导出报 "Module onnx is not installed!"（但 onnx 已安装）

**环境依赖冲突**，不是代码问题。特征：模型前向正常（`merged output shape` 正常打印），报错发生在 `torch.onnx.export` 内部 import onnx 时：

```
A module that was compiled using NumPy 1.x cannot be run in NumPy 2.0.1
ImportError: numpy.core.umath failed to import
torch.onnx.OnnxExporterError: Module onnx is not installed!
```

根因：NumPy 2.x 与用 NumPy 1.x 编译的 `ml_dtypes`（onnx 的依赖）二进制不兼容，`import onnx` 崩溃后 `torch.onnx.export` 给出误导性错误。修复：

```bash
pip install -U ml_dtypes        # 优先：升级到支持 NumPy 2 的版本
# 若仍报错：
pip install "numpy<2"           # 降级 NumPy（错误信息本身的建议）
python -c "import onnx"         # 确认不再报错后重跑导出
```

### Q8：--verify 报 "output mismatch: max_err > tol"（误差约 1e-5）

**float32 正常舍入误差**，不是模型错误。全模型（卷积 + 注意力 + 关联算子）在 torch 与 onnxruntime 的 op 融合/执行顺序不同，累积误差通常在 1e-5~1e-4 量级。1.22e-5 的绝对误差在归一化坐标上 ≈ 0.008px（640px 图），对部署无影响。处理：

- 默认容忍度已设为 **1e-4**（导出脚本 `--verify-tol`，≈ 0.06px），直接重跑即可
- 若误差仍 > 1e-4（通常意味着 > 1e-3）：才是真正的导出不一致，按 Q2 排查

### Q9：导出时出现的 DeprecationWarning / TracerWarning 需要处理吗？

**不需要**，均为已知安全情况，导出脚本已自动抑制：

| 警告                                            | 含义                                                                                    | 是否安全                                                          |
| ----------------------------------------------- | --------------------------------------------------------------------------------------- | ----------------------------------------------------------------- |
| DeprecationWarning（legacy TorchScript 导出器） | torch 2.9 起推荐新导出器，legacy 仍可用且本模型已验证（导出 + checker + verify 全通过） | ✅ 安全                                                           |
| TracerWarning（`int(H_c*scale)` resize 尺寸） | 多尺度 resize 尺寸在导出时固化                                                          | ✅ 在"输入尺寸 = eval_spatial_size"假设下安全（见部署注意事项 9） |
| TracerWarning（`shape[-1] == 2/4` 维度分支）  | 模型结构决定的维度分支                                                                  | ✅ 结构恒定，trace 时定型即正确                                   |

---

## 9. 历史背景与技术遗产

### 9.1 为什么当前方案与早期不同

- **早期方案（已否定）**：检测框引导姿态分支（ROI）——五轮实验全部负收益（kpts AP -4.5 ~ -13），且同权重 A/B 证明 -6.2 纯推理路径损失。完整记录见 [ROI_EXPERIMENTS_SUMMARY.md](./ROI_EXPERIMENTS_SUMMARY.md)
- **当前方案**：图内几何关联——推理路径不变，只改输出格式，**零精度损失**

### 9.2 技术遗产：ONNX 导出的 tracer 固化问题（早期踩坑）

`torch.onnx.export` 默认 tracer 会把 Python 控制流（循环/if/数据相关常量）固化为常量。当前 `_merge_outputs` 的全部逻辑已向量化（固定形状 + 掩码 + gather），无任何数据相关 Python 分支，这是导出成功的前提。踩坑清单：

| 问题                                                                | 修复方式                                                                                                                      |
| ------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------- |
| `min(k, 数据长度)` 固化为常量                                     | 用固定维度`topk(k=常量)`（300 ≥ 60 恒成立）                                                                                |
| 逐 batch Python 循环                                                | 全批向量化`[B, ...]` 张量运算                                                                                               |
| 数据相关`if` 分支（如 `if valid.any()`）                        | 掩码 +`scatter_add`（求和语义，重复索引无冲突）                                                                             |
| `torch.scatter(reduce=...)` 弃用                                  | `scatter_add_`（经典算子，ONNX 映射成熟）                                                                                   |
| **batch 数据分支（`if memory.shape[0] > 1`，det decoder）** | 无条件`repeat(B, 1, 1)`（`repeat(1)` 是 no-op）——否则 `--batch 2` 导出后运行时 batch=3 形状错乱，dynamic batch 被破坏 |

**导出路径数据相关分支审计结论**（2026-08）：merged 模式导出路径（`ECDetPose.forward` → `_merge_outputs` → 两个 decoder eval → encoder/backbone）已无数据相关 Python 分支；仅存的 `reference_points.shape[-1]` / `pos_tensor.size(-1)` 是模型结构决定的维度分支（trace 时恒定），`if self.training` 在 eval 时恒定——均安全。
