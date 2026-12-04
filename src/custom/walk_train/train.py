"""Train the fast walking policy (mjlab + rsl_rl), using the Lab6 jump project's environment.

    J=~/Desktop/robotAI/실습/Lab6_Learning_Robotics/2026_make_ai_robot_humanoid_jump
    cd $J && .venv/bin/python <src>/custom/walk_train/train.py --env.scene.num-envs 4096 \
        --agent.logger tensorboard
Fine-tune (small velocities), resumed from v1:
    HAIC_WALK_TASK=Haic-Walk-Fast-G1-Fine .venv/bin/python <src>/custom/walk_train/train.py \
        --agent.resume True --agent.load-run 2026-12-04_10-57-34_fast_v1 \
        --agent.load-checkpoint model_5999.pt --agent.max-iterations 1000 --agent.run-name fine_v2
Logs / checkpoints: $J/logs/rsl_rl/haic_walk_fast/<run>/model_N.pt
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import mjlab  # noqa: E402
import mjlab.tasks  # noqa: E402,F401
import tyro  # noqa: E402
from mjlab.scripts.train import TrainConfig, launch_training  # noqa: E402

import task  # noqa: E402  (registers TASK_ID)


def main() -> None:
    task_id = os.environ.get("HAIC_WALK_TASK", task.TASK_ID)   # task.FINE_TASK_ID for the fine-tune
    default = TrainConfig.from_task(task_id)
    args = tyro.cli(TrainConfig, default=default, config=mjlab.TYRO_FLAGS)
    launch_training(task_id=task_id, args=args)


if __name__ == "__main__":
    main()
