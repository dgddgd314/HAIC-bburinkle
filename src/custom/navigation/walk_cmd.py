"""Real velocities -> /cmd_vel for whichever walking policy robot.yaml selects.

The TA wrapper clips the command the walking policy sees to vx [-0.5, 1.0], vy +-0.5, wz +-1.0.
Our fast policy (custom/walk_train) reads that command as real / SCALE, so a real 1.8 m/s is sent
as 0.9.  With the bundled policy (walking.policy: null) the scale is 1.

    from navigation.walk_cmd import send, LIMITS
    send(mission, 1.6, 0.0, 1.2)        # real m/s, m/s, rad/s
"""
from __future__ import annotations

import os
from pathlib import Path

import yaml

ROBOT_YAML = Path(__file__).resolve().parents[1] / "robot.yaml"
# ONNX file name (relative to custom/) -> real velocity per command unit (vx, vy, wz)
POLICY_SCALES = {
    "models/walk_fast.onnx": (2.0, 1.0, 2.0),
}
WRAPPER_CLIP = ((-0.5, 1.0), (-0.5, 0.5), (-1.0, 1.0))


def _policy() -> str | None:
    try:
        data = yaml.safe_load(ROBOT_YAML.read_text()) or {}
        return (data.get("walking") or {}).get("policy")
    except (OSError, yaml.YAMLError):
        return None


POLICY = _policy()
SCALE = POLICY_SCALES.get(POLICY or "", (1.0, 1.0, 1.0))
# real limits the policy can be asked for: ((vx_min, vx_max), (vy_min, vy_max), (wz_min, wz_max))
LIMITS = tuple((lo * s, hi * s) for (lo, hi), s in zip(WRAPPER_CLIP, SCALE))
FAST = SCALE[0] > 1.0
# smallest real command that actually moves the robot from standing (vx, vy, wz); below it the
# policy just stands.  Fast policy (fine-tune, from standing, eval_walk): forward moves from 0.2 m/s,
# sideways from 0.25 m/s. 우회전 입력 -0.45/-0.50은 보행 후 정지한 발 자세에 따라 멎는다.
# 여섯 정지 시점에서 양방향 회전이 확인된 ±0.55(배율 2 → 1.1 rad/s)를 사용한다.
MIN_MOVE = (0.25, 0.3, 1.1) if FAST else (0.1, 0.1, 0.15)


# TA notice 12/16 (3): the simulator falls back to its built-in controller when our joint commands
# stop for 0.2 s (sim) or G1 respawns. That controller also reads /cmd_vel, so motion commands go
# only to our walking node on its own topic; on /cmd_vel the built-in one then just holds G1 still
# (stationary_idle). Mission.stop() still sends zeros on /cmd_vel, which our node also obeys.
TEAM_TOPIC = "/team5/walk_cmd"
USE_TEAM_TOPIC = os.environ.get("HAIC_TA_WALK") != "1"      # testing only: built-in walking


def _team_pub(mission):
    pub = vars(mission).get("_team5_walk_pub")          # not getattr: a Mock invents attributes
    if pub is None and USE_TEAM_TOPIC:
        try:
            from rclpy.node import Node
            from geometry_msgs.msg import Twist
        except ImportError:
            return None
        if not isinstance(mission, Node) or type(mission).__module__.startswith("unittest"):
            return None                                      # unit tests: a mock mission
        pub = mission.create_publisher(Twist, TEAM_TOPIC, 10)
        mission._team5_walk_pub, mission._team5_twist = pub, Twist
    return pub


def send(mission, vx: float = 0.0, vy: float = 0.0, wz: float = 0.0) -> None:
    """Command real body-frame velocities (m/s, m/s, rad/s)."""
    vals = []
    for v, (lo, hi), s in zip((vx, vy, wz), LIMITS, SCALE):
        vals.append(max(lo, min(hi, float(v))) / s)
    pub = _team_pub(mission)
    if pub is None:
        mission.cmd_vel(*vals)
        return
    t = mission._team5_twist()
    t.linear.x, t.linear.y, t.angular.z = vals
    pub.publish(t)
