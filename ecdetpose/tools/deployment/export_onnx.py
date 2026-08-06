"""
ECDetPose ONNX export: single merged output tensor (in-graph geometric association).

The exported model takes images [B, 3, H, W] and outputs one tensor
[B, N, 6 + 3*K] (merged_output mode), one row per detection query:
    [0]        class id (float)
    [1:5]      box xyxy, normalized [0, 1]
    [5]        confidence
    [6:6+3K]   keypoints K x (x, y, vis), normalized; vis=0 -> no keypoints

The keypoints are attached to det boxes by in-graph geometric association
(keypoint-bbox vs det-box IoU), thresholds come from the config:
    ECDetPose.merge_iou_thresh    (default 0.45)
    ECDetPose.merge_det_thresh    (default 0.3)
Zero precision loss: the inference path is unchanged, only the output format
is merged. Rows are sorted by confidence descending.

No postprocessor is included: the consumer applies threshold / top-k /
coordinate rescaling outside the graph.

Usage:
    python tools/deployment/export_onnx.py \
        -c configs/ecdetpose/ecdetpose_l_body_pose_multitask_ecdet_matched.yml \
        -r /path/to/best.pth --check --verify --simplify
"""

import argparse
import os
import sys
import warnings

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../..'))

import torch
import torch.nn as nn

from engine.core import YAMLConfig

# 已知安全的警告抑制：
# - DeprecationWarning: torch.onnx 默认 legacy TorchScript 导出器（2.9 起提示新导出器，legacy 仍可用且本模型已验证）
# - TracerWarning: 来自模型内的固有逻辑（固定输入尺寸的 resize 常量、结构决定的维度分支），
#   在"输入尺寸 = eval_spatial_size"的部署假设下安全（见 docs/export_deployment.md 部署注意事项）
warnings.filterwarnings("ignore", category=DeprecationWarning, module="torch.onnx")
warnings.filterwarnings("ignore", category=torch.jit.TracerWarning)


def main(args):
    cfg = YAMLConfig(args.config, resume=args.resume)

    # 强制开启单输出融合（必须在 cfg.model 首次访问前设置，模型按此配置构建）
    cfg.yaml_cfg['ECDetPose']['merged_output'] = True

    if args.resume:
        cfg.yaml_cfg['ViTAdapter']['skip_load_backbone'] = True
        checkpoint = torch.load(args.resume, map_location='cpu')
        if 'ema' in checkpoint:
            state = checkpoint['ema']['module']
        elif 'model' in checkpoint:
            state = checkpoint['model']
        else:
            state = checkpoint
        cfg.model.load_state_dict(state)
    else:
        print('not load model.state_dict, use default init state dict...')

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = cfg.model.deploy()

        def forward(self, images):
            return self.model(images)

    model = Model()

    # 导出前验证：指定 batch 的前向（默认 1；--batch 2 可验证几何关联的 batch 兼容性）
    img_size = cfg.yaml_cfg['eval_spatial_size']
    data = torch.rand(args.batch, 3, *img_size)
    with torch.no_grad():
        out = model(data)
    K = (out.shape[-1] - 6) // 3
    assert out.dim() == 3 and out.shape[-1] == 6 + 3 * K, f"unexpected merged shape {tuple(out.shape)}"
    print(f'merged output shape: {tuple(out.shape)}  (num_body_points={K}, batch={args.batch})')

    output_file = args.output or (
        args.resume.replace('.pth', '.onnx') if args.resume else 'ecdetpose.onnx'
    )
    torch.onnx.export(
        model,
        (data,),
        output_file,
        input_names=['images'],
        output_names=['output'],
        dynamic_axes={'images': {0: 'N'}, 'output': {0: 'N'}},
        opset_version=args.opset,
        verbose=False,
        do_constant_folding=True,
    )
    print(f'Exported onnx model to {output_file}')

    if args.check:
        import onnx
        onnx_model = onnx.load(output_file)
        onnx.checker.check_model(onnx_model)
        print('Check export onnx model done...')

    if args.simplify:
        import onnx
        import onnxsim
        onnx_model = onnx.load(output_file)
        onnx_model, check = onnxsim.simplify(onnx_model)
        assert check, 'Simplified model check failed'
        onnx.save(onnx_model, output_file)
        print('Simplify onnx model done...')

    if args.verify:
        import onnxruntime as ort
        sess = ort.InferenceSession(output_file, providers=['CPUExecutionProvider'])
        ort_out = sess.run(None, {'images': data.numpy()})[0]
        max_err = float((torch.tensor(ort_out) - out).abs().max())
        print(f'onnxruntime vs torch 最大误差: {max_err:.2e}')
        assert max_err < args.verify_tol, \
            f'output mismatch: max_err={max_err:.2e} > tol={args.verify_tol:.2e}'
        print('Verify onnx model vs torch done...')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='ECDetPose ONNX export (merged output)')
    parser.add_argument('-c', '--config', type=str,
                        default='/code/EdgeCrafter/ecdetpose/configs/ecdetpose/ecdetpose_l_body_pose_multitask_ecdet_matched.yml')
    parser.add_argument('-r', '--resume', type=str, help='multitask checkpoint path')
    parser.add_argument('-o', '--output', type=str, default=None, help='output onnx path')
    parser.add_argument('--opset', type=int, default=18,
                        help='opset version (scatter_add -> ScatterElements reduction 需 >= 16)')
    parser.add_argument('--batch', type=int, default=1, help='export-time forward batch (验证 batch 兼容性)')
    parser.add_argument('--check', action='store_true', help='run onnx.checker after export')
    parser.add_argument('--simplify', action='store_true', help='simplify with onnxsim after export')
    parser.add_argument('--verify', action='store_true',
                        help='verify onnxruntime output vs torch (max error check)')
    parser.add_argument('--verify-tol', type=float, default=1e-4, help='verify max error tolerance')
    main(parser.parse_args())

# 使用示例（含端到端验证）：
# python tools/deployment/export_onnx.py \
#   -c configs/ecdetpose/ecdetpose_l_body_pose_multitask_ecdet_matched.yml \
#   -r output/ecdetpose_l_body_pose_multitask_det_test/best.pth \
#   -o output/ecdetpose_l_body_pose_multitask_det_test/ecdetpose.onnx \
#   --batch 2 --check --verify --simplify
# 输出 [B, 300, 6+3K] 单张量，dynamic batch，无 postprocessor；
# 关键点由图内几何关联挂载（merge_iou_thresh / merge_det_thresh 来自配置）。
