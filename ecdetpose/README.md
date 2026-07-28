# ECDetPose：共享 Backbone 的检测 + 姿态多任务

这个目录实现的是并联多任务方案：

```text
image -> shared ViTAdapter -> shared HybridEncoder
                         |-> ECTransformer detection head
                         |-> DETRTransformer pose head
```

Pose 不使用 detection 的框、不 crop、不做级联；两条分支只共享同一套特征。

## 文件结构

- `train.py`：多任务训练入口。
- `configs/ecdetpose/ecdetpose_l_coco.yml`：L 规格默认配置。
- `tools/inference/torch_inf.py`：同时支持 inference-only 和共享微调后的多任务推理。
- `scripts/train_detpose.sh`：训练脚本。
- `scripts/infer_inference_only.sh`：不微调，直接拼接两个单任务 checkpoint 做共享推理。
- `scripts/infer_finetuned.sh`：加载多任务微调 checkpoint 推理。

## 训练

默认使用 COCO person keypoints 标注训练：检测分支训练 person box，pose 分支训练 17 点姿态。检测 checkpoint 仍可初始化 80 类 head，但这个默认训练集只会继续监督 person 类。

预训练模型下载：
- https://github.com/capsule2077/edgecrafter/releases/download/edgecrafterv1/ecdet_l.pth
- https://github.com/capsule2077/edgecrafter/releases/download/edgecrafterv1/ecpose_l.pth

```bash
bash /code/EdgeCrafter/ecdetpose/scripts/train_detpose.sh
```

常用参数：

```bash
DEVICE=cuda:0 \
SHARED_INIT=det \
DET_CKPT=/code/EdgeCrafter/checkpoints/ecdet_l.pth \
POSE_CKPT=/code/EdgeCrafter/checkpoints/ecpose_l.pth \
bash /code/EdgeCrafter/ecdetpose/scripts/train_detpose.sh \
  -u train_dataloader.total_batch_size=8 epochs=12 output_dir=outputs/ecdetpose_debug
```

`SHARED_INIT=det` 表示共享的 `backbone + encoder` 从检测 checkpoint 初始化；`SHARED_INIT=pose` 表示从姿态 checkpoint 初始化。两个 decoder 分别从对应 checkpoint 初始化。

## Inference-only

这个模式不需要多任务 checkpoint，会加载两个单任务 checkpoint，然后只保留一套共享特征提取模块：

```bash
INPUT=/path/to/image_or_video.jpg \
SHARED_INIT=det \
bash /code/EdgeCrafter/ecdetpose/scripts/infer_inference_only.sh
```

也可以改成 pose 初始化共享部分：

```bash
SHARED_INIT=pose bash /code/EdgeCrafter/ecdetpose/scripts/infer_inference_only.sh
```

## 共享微调后推理

训练产物默认保存在 `outputs/ecdetpose_l/last.pth`。推理：

```bash
RESUME=/code/EdgeCrafter/outputs/ecdetpose_l/last.pth \
INPUT=/path/to/image_or_video.jpg \
bash /code/EdgeCrafter/ecdetpose/scripts/infer_finetuned.sh
```

输出文件会在输入文件同目录生成，后缀为 `_torch_detpose_inference`。

## 重要说明

`inference-only` 能验证工程链路和速度收益，但两个单任务 head 看到的共享特征分布不完全一致，精度不代表最终效果。正式方案应使用 `train.py` 做共享微调。

## 只有检测标注的下游微调

如果下游数据没有人体关键点标注，可以使用 det-only finetune：训练时只计算检测损失，冻结 pose decoder；推理时仍然并联输出检测和 pose。

person_car_animal_sample_10 示例：

```bash
bash /code/EdgeCrafter/ecdetpose/scripts/train_detonly_person_car_animal_sample_10.sh
```

默认配置：

```text
/code/EdgeCrafter/ecdetpose/configs/ecdetpose/ecdetpose_l_person_car_animal_85_detonly_sample_10.yml
```

训练后推理：

```bash
CONFIG=/code/EdgeCrafter/ecdetpose/configs/ecdetpose/ecdetpose_l_person_car_animal_85_detonly_sample_10.yml \
RESUME=/code/EdgeCrafter/outputs/ecdetpose_l_person_car_animal_85_detonly_sample_10/last.pth \
INPUT=/path/to/image_or_video.jpg \
bash /code/EdgeCrafter/ecdetpose/scripts/infer_finetuned.sh
```

这个模式里：

- `shared backbone + encoder` 默认从 pose checkpoint 初始化并冻结，最大限度保持 pose 输出特征分布。
- `det_decoder` 从检测 checkpoint 初始化并训练到 85 类。
- `pose_decoder` 从 pose checkpoint 初始化并冻结。
- 没有 keypoints 标注也可以训练，pose 输出能力来自原始 pose checkpoint。

如果检测效果需要继续提升，可以在 stage1 训练后做一个保守的 stage2：

```bash
bash /code/EdgeCrafter/ecdetpose/scripts/train_detonly_person_car_animal_sample_10_stage2.sh
```

stage2 会从 stage1 的 `last.pth` resume，继续冻结 pose decoder，但用 `1e-6` 的极小学习率解冻 `backbone + encoder`，让共享特征轻微适配检测任务。
