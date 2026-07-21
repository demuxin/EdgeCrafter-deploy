联合标注已生成：
[训练集 COCO](/code/EdgeCrafter/dataset/body_pose/annotations_multitask/instances_train.json)：6,404 图、16,027 检测框、11,960 个可见关键点实例
[验证集 COCO](/code/EdgeCrafter/dataset/body_pose/annotations_multitask/instances_val.json)：1,926 图、4,445 检测框、3,424 个可见关键点实例
合并脚本按图片和 IoU >= 0.95 对齐 XML 检测框与 annotations_keypoint 的关键点框：[build_multitask_coco.py](/code/EdgeCrafter/dataset/body_pose/tools/build_multitask_coco.py)。无可见关键点的人框仍参与检测，但不会进入姿态损失。
主配置：[ecdetpose_l_body_pose_multitask.yml](/code/EdgeCrafter/ecdetpose/configs/ecdetpose/ecdetpose_l_body_pose_multitask.yml)
关键超参数：640x640、全局 batch size 16、72 epochs、AdamW（检测/姿态头 1e-4，共享 backbone/encoder 2.5e-6）、里程碑 [54, 66]、AMP、EMA、检测与姿态损失权重均为 1.0。两个 head 都使用 10 个动作类别，使检测和关键点评估的类别空间一致。

训练脚本：[train_body_pose_multitask.sh](/code/EdgeCrafter/ecdetpose/scripts/train_body_pose_multitask.sh)


# 重新生成检测与联合 COCO 标注
bash /code/EdgeCrafter/ecdetpose/scripts/train_body_pose_multitask.sh prepare

# 单卡训练
bash /code/EdgeCrafter/ecdetpose/scripts/train_body_pose_multitask.sh train

# 四卡训练
GPUS=4 bash /code/EdgeCrafter/ecdetpose/scripts/train_body_pose_multitask.sh train

# 同时评估 bbox AP 和 keypoint AP
RESUME=/code/EdgeCrafter/ecdetpose/output/ecdetpose_l_body_pose_multitask/best.pth \
bash /code/EdgeCrafter/ecdetpose/scripts/train_body_pose_multitask.sh eval


项目数据管线已支持 pose_mask，确保检测分支保留狗、牵绳等无关键点目标，姿态分支只接收有效人体关键点实例。已完成单 GPU 联合前向和损失计算验证，以及 bbox/keypoints 联合 COCO evaluator 验证。