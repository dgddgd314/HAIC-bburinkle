"""Fast G1 walking task (mjlab), drop-in for the TA's 29-DoF velocity policy wrapper.

The competition runs every walking policy through ros2_bridge/tools/g1_walk_policy_29dof.py
(outside custom/, fixed).  This task reproduces that wrapper's contract exactly:

  obs (98) = base ang vel (body) 3 | projected gravity 3 | command 3 | gait phase sin,cos 2
             | joint pos - DEFAULT_POS 29 | joint vel 29 | last action 29          (no scaling)
  action (29) -> joint target = DEFAULT_POS + ACTION_SCALE * action, PD gains KP/KD, 50 Hz
  same joint order, gains and action scale as mjlab's G1 (checked), DEFAULT_POS from the wrapper,
  competition feet (4 spheres per foot), gravity 9.8, elliptic cone, impratio 10.

The wrapper clips the command it feeds the policy to vx [-0.5, 1.0], vy +-0.5, wz +-1.0.  To go
faster the policy is trained so that the command it SEES is the real target divided by
CMD_SCALE: command 1.0 = 2.0 m/s forward, wz 1.0 = 2.0 rad/s.  Navigators must send
v_real / CMD_SCALE on /cmd_vel (custom/walk_train/README.md).
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, fields, replace

import torch
from mjlab.asset_zoo.robots import get_g1_robot_cfg
from mjlab.envs import mdp as envs_mdp
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity import mdp as vel_mdp
from mjlab.tasks.velocity.config.g1.env_cfgs import unitree_g1_flat_env_cfg
from mjlab.tasks.velocity.config.g1.rl_cfg import unitree_g1_ppo_runner_cfg
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.tasks.velocity.mdp.velocity_command import UniformVelocityCommand
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner
from mjlab.utils.noise import UniformNoiseCfg as Unoise

TASK_ID = "Haic-Walk-Fast-G1"

# command the policy sees = real velocity / CMD_SCALE   (vx m/s, vy m/s, wz rad/s)
CMD_SCALE = (2.0, 1.0, 2.0)
# what the wrapper lets through, in policy units -> real ranges below
WRAPPER_CLIP = ((-0.5, 1.0), (-0.5, 0.5), (-1.0, 1.0))
GAIT_PERIOD = 0.6

JOINTS = (
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint", "left_elbow_joint", "left_wrist_roll_joint",
    "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint", "right_elbow_joint", "right_wrist_roll_joint",
    "right_wrist_pitch_joint", "right_wrist_yaw_joint",
)
DEFAULT_POS = (-0.1, 0, 0, 0.3, -0.2, 0, -0.1, 0, 0, 0.3, -0.2, 0,
               0, 0, 0, 0.35, 0.18, 0, 0.87, 0, 0, 0,
               0.35, -0.18, 0, 0.87, 0, 0, 0)

# physics: competition dt 0.002 x 10; mjlab default 0.005 x 4 trains ~2.5x faster
HAIC_FINE_DT = os.environ.get("HAIC_FINE_DT") == "1"


def real_range(axis: int, lo_frac: float = 1.0, hi_frac: float = 1.0) -> tuple[float, float]:
    lo, hi = WRAPPER_CLIP[axis]
    return (lo * CMD_SCALE[axis] * lo_frac, hi * CMD_SCALE[axis] * hi_frac)


# ------------------------------------------------------------------ observations
def scaled_command(env, command_name: str = "twist") -> torch.Tensor:
    cmd = env.command_manager.get_command(command_name)
    scale = torch.tensor(CMD_SCALE, device=cmd.device, dtype=cmd.dtype)
    return cmd / scale


def gait_phase(env, command_name: str = "twist") -> torch.Tensor:
    cmd = scaled_command(env, command_name)
    t = env.episode_length_buf.to(cmd.dtype) * env.step_dt
    ph = 2.0 * math.pi * torch.remainder(t / GAIT_PERIOD, 1.0)
    out = torch.stack((torch.sin(ph), torch.cos(ph)), dim=-1)
    moving = (torch.linalg.norm(cmd, dim=-1, keepdim=True) >= 0.1).to(cmd.dtype)
    return out * moving


def _haic_feet_spec():
    """G1 with the competition feet: 4 contact spheres (r 5 mm) per foot instead of 7 capsules
    (g1_dex_sensors_missions.xml, class "foot"); checked against the simulator's compiled model."""
    import mujoco
    from mjlab.asset_zoo.robots.unitree_g1.g1_constants import get_spec

    spec = get_spec()
    for side in ("left", "right"):
        body = spec.body(f"{side}_ankle_roll_link")
        for g in list(body.geoms):
            if g.name.startswith(f"{side}_foot") and g.name.endswith("_collision"):
                spec.delete(g)
        for k, pos in enumerate(((-0.05, 0.025, -0.03), (-0.05, -0.025, -0.03),
                                 (0.12, 0.03, -0.03), (0.12, -0.03, -0.03)), start=1):
            g = body.add_geom()
            g.name = f"{side}_foot{k}_collision"
            g.type = mujoco.mjtGeom.mjGEOM_SPHERE
            g.size = [0.005, 0, 0]
            g.pos = list(pos)
    return spec


def robot_cfg():
    cfg = get_g1_robot_cfg()
    init = replace(cfg.init_state, joint_pos={j: float(v) for j, v in zip(JOINTS, DEFAULT_POS)})
    return replace(cfg, spec_fn=_haic_feet_spec, init_state=init)


def env_cfg(play: bool = False):
    cfg = unitree_g1_flat_env_cfg(play=play)
    cfg.scene.entities = {"robot": robot_cfg()}

    # physics as in the competition scene (val_861.xml)
    cfg.sim.mujoco.gravity = (0.0, 0.0, -9.8)
    cfg.sim.mujoco.cone = "elliptic"
    cfg.sim.mujoco.impratio = 10.0
    if HAIC_FINE_DT:
        cfg.sim.mujoco.timestep = 0.002
        cfg.decimation = 10

    # actor: exactly the wrapper's 98 values, in its order
    old = cfg.observations["actor"].terms
    cfg.observations["actor"].terms = {
        "base_ang_vel": ObservationTermCfg(func=envs_mdp.base_ang_vel,
                                           noise=Unoise(n_min=-0.2, n_max=0.2)),
        "projected_gravity": ObservationTermCfg(func=envs_mdp.projected_gravity,
                                                noise=Unoise(n_min=-0.05, n_max=0.05)),
        "command": ObservationTermCfg(func=scaled_command, params={"command_name": "twist"}),
        "phase": ObservationTermCfg(func=gait_phase, params={"command_name": "twist"}),
        "joint_pos": old["joint_pos"],
        "joint_vel": old["joint_vel"],
        "actions": old["actions"],
    }
    # critic keeps privileged terms; its command is in policy units too
    critic = cfg.observations["critic"].terms
    critic["command"] = ObservationTermCfg(func=scaled_command, params={"command_name": "twist"})
    critic["phase"] = ObservationTermCfg(func=gait_phase, params={"command_name": "twist"})

    # feet: 4 spheres now
    cfg.events["foot_friction"].params["asset_cfg"].geom_names = tuple(
        f"{side}_foot{i}_collision" for side in ("left", "right") for i in range(1, 5))

    # commands in REAL units, inside what the wrapper can express
    twist = cfg.commands["twist"]
    assert isinstance(twist, UniformVelocityCommandCfg)
    twist.ranges.lin_vel_x = real_range(0, 0.5, 0.5)
    twist.ranges.lin_vel_y = real_range(1)
    twist.ranges.ang_vel_z = real_range(2, 0.5, 0.5)
    stages = [
        {"step": 0, "lin_vel_x": real_range(0, 0.5, 0.5), "lin_vel_y": real_range(1),
         "ang_vel_z": real_range(2, 0.5, 0.5)},
        {"step": 1500 * 24, "lin_vel_x": real_range(0, 0.8, 0.75), "ang_vel_z": real_range(2, 0.75, 0.75)},
        {"step": 3000 * 24, "lin_vel_x": real_range(0), "ang_vel_z": real_range(2)},
    ]
    if play:
        twist.ranges.lin_vel_x = real_range(0)
        twist.ranges.ang_vel_z = real_range(2)
    else:
        cfg.curriculum["command_vel"].params["velocity_stages"] = stages
    return cfg


def rl_cfg():
    cfg = unitree_g1_ppo_runner_cfg()
    cfg.experiment_name = "haic_walk_fast"
    cfg.max_iterations = 6000
    return cfg


# ------------------------------------------------------------------ fine-tune: small velocities
# v1 (6000 it) ignored commands below ~0.1 policy units (0.2 m/s forward, 0.3 m/s sideways): the
# tracking reward (std 0.5 m/s) pays 96 % for standing still at 0.1 m/s and small commands were
# rare.  Mission 3 places the robot to a few cm before each jump, so that dead zone matters.
FINE_TASK_ID = "Haic-Walk-Fast-G1-Fine"
SMALL_FRAC = 0.3                     # share of commands drawn small
SMALL_RANGES = ((-0.3, 0.4), (-0.3, 0.3), (-0.5, 0.5))   # real m/s, m/s, rad/s


class SmallCmdVelocityCommand(UniformVelocityCommand):
    def _resample_command(self, env_ids: torch.Tensor) -> None:
        super()._resample_command(env_ids)
        r = torch.rand(len(env_ids), device=self.device)
        ids = env_ids[r < SMALL_FRAC]
        if len(ids) == 0:
            return
        for axis, (lo, hi) in enumerate(SMALL_RANGES):
            self.vel_command_b[ids, axis] = torch.empty(len(ids), device=self.device).uniform_(lo, hi)
        if self.cfg.heading_command:
            self.is_heading_env[ids] = False
        self.is_standing_env[ids] = False
        self.is_forward_env[ids] = False
        self.vel_command_w[ids] = self.vel_command_b[ids]


@dataclass(kw_only=True)
class SmallCmdVelocityCommandCfg(UniformVelocityCommandCfg):
    def build(self, env):
        return SmallCmdVelocityCommand(self, env)


def fine_env_cfg(play: bool = False):
    cfg = env_cfg(play=play)
    twist = cfg.commands["twist"]
    small = SmallCmdVelocityCommandCfg(**{f.name: getattr(twist, f.name) for f in fields(twist)})
    small.ranges.lin_vel_x, small.ranges.ang_vel_z = real_range(0), real_range(2)
    cfg.commands["twist"] = small
    # resumed runs restart the step counter: keep the final ranges from the start
    cfg.curriculum.pop("command_vel", None)
    # precise tracking: standing still at 0.1 m/s now loses most of this reward
    cfg.rewards["track_linear_velocity_fine"] = RewardTermCfg(
        func=vel_mdp.track_linear_velocity, weight=1.0,
        params={"command_name": "twist", "std": 0.1})
    cfg.rewards["track_angular_velocity_fine"] = RewardTermCfg(
        func=vel_mdp.track_angular_velocity, weight=0.5,
        params={"command_name": "twist", "std": 0.2})
    return cfg


register_mjlab_task(
    task_id=TASK_ID,
    env_cfg=env_cfg(),
    play_env_cfg=env_cfg(play=True),
    rl_cfg=rl_cfg(),
    runner_cls=VelocityOnPolicyRunner,
)
register_mjlab_task(
    task_id=FINE_TASK_ID,
    env_cfg=fine_env_cfg(),
    play_env_cfg=fine_env_cfg(play=True),
    rl_cfg=rl_cfg(),
    runner_cls=VelocityOnPolicyRunner,
)
