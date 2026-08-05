"""
Train EdgeCrafter with one shared backbone/encoder and parallel detection/pose heads.
"""

import argparse
import os
import sys
import warnings

# cuBLAS reads this setting when CUDA is initialized. Keep direct invocations
# consistent with the training shell script as well.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("NVIDIA_TF32_OVERRIDE", "0")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from engine.core import YAMLConfig, yaml_utils
from engine.misc import dist_utils
from engine.solver import TASKS


warnings.filterwarnings("ignore")
warnings.filterwarnings("always", message=".*stop_epoch.*")


def main(args):
    dist_utils.setup_distributed(
        args.print_rank,
        args.print_method,
        seed=args.seed,
        deterministic=args.deterministic,
    )

    update_dict = yaml_utils.parse_cli(args.update)
    update_dict.update(
        {
            key: value
            for key, value in args.__dict__.items()
            if key not in ["update"] and value is not None
        }
    )

    cfg = YAMLConfig(args.config, **update_dict)
    print("cfg: ", cfg.__dict__)

    solver = TASKS[cfg.yaml_cfg["task"]](cfg)
    if args.test_only:
        solver.val()
    else:
        solver.fit()

    dist_utils.cleanup()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ECDetPose training")
    parser.add_argument("-c", "--config", type=str, default="/code/EdgeCrafter/ecdetpose/configs/ecdetpose/ecdetpose_l_coco.yml")
    parser.add_argument("-r", "--resume", type=str, help="resume a multitask checkpoint")
    parser.add_argument("-t", "--tuning", type=str, help="initialize model weights from a multitask checkpoint")
    parser.add_argument("--det-tuning", type=str, help="initialize detection branch from checkpoint")
    parser.add_argument("--pose-tuning", type=str, help="initialize pose branch from checkpoint")
    parser.add_argument("--shared-init", choices=["det", "pose"], help="checkpoint source for shared backbone/encoder")
    parser.add_argument("-d", "--device", type=str, help="device")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--deterministic",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="enable deterministic CUDA kernels where PyTorch provides them",
    )
    parser.add_argument("--use-amp", action="store_true", default=None)
    parser.add_argument("--output-dir", type=str)
    parser.add_argument("--summary-dir", type=str)
    parser.add_argument("--test-only", action="store_true", default=False)
    parser.add_argument("-u", "--update", nargs="+", help="update yaml config, e.g. train_dataloader.total_batch_size=8")
    parser.add_argument("--print-method", type=str, default="builtin")
    parser.add_argument("--print-rank", type=int, default=0)
    parser.add_argument("--local-rank", type=int)
    main(parser.parse_args())
