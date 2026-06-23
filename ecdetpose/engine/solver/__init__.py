from typing import Dict

from ._solver import BaseSolver
from .detpose_solver import DetPoseSolver

TASKS: Dict[str, BaseSolver] = {
    "det_pose": DetPoseSolver,
}
