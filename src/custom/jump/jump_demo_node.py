"""Demo: G1 jumps in place in the competition simulator with the Lab 6 jump policy.

    python main.py --sim-only                                   # terminal 1
    python custom/jump/jump_demo_node.py --target 0.5           # terminal 2

Sequence: estimator warm-up under the walking policy -> ramp the joints to the jump
policy's default pose -> policy standby -> jump request -> recovery -> release
(stop /g1/joint_command, the walking policy takes over again after 0.2 s).
One policy step per /joint_states message (50 Hz sim time = the policy rate).
Observations come from on-board sensors only (StateEstimator).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from jump.jump_core import JOINTS, JumpPolicy, StateEstimator  # noqa: E402

import rclpy  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.parameter import Parameter  # noqa: E402
from rclpy.qos import qos_profile_sensor_data  # noqa: E402
from rclpy.time import Time  # noqa: E402
from sensor_msgs.msg import Imu, JointState  # noqa: E402

DEFAULT_BUNDLE = Path.home() / "Desktop/robotAI/실습/Lab6_Learning_Robotics/share_my_jump/my_jump_9999"


class JumpDemo(Node):
    def __init__(self, a):
        super().__init__("jump_demo", parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)])
        self.a = a
        self.pol = JumpPolicy(Path(a.policy))
        self.est = StateEstimator()
        self.pub = self.create_publisher(JointState, "/g1/joint_command", 10)
        self.create_subscription(JointState, "/joint_states", self.on_joints, qos_profile_sensor_data)
        self.create_subscription(Imu, "/imu", self.on_imu, qos_profile_sensor_data)
        self.last_imu = None
        self.t0 = None
        self.stage = "warmup"
        self.target = None          # what we last commanded (None: walking policy in control)
        self.q_ramp0 = None
        self.done_at = None
        self.requested = False
        self.get_logger().info(f"jump demo: target {a.target} m, policy {a.policy}")

    def on_imu(self, m: Imu):
        t = Time.from_msg(m.header.stamp).nanoseconds * 1e-9
        dt = 0.01 if self.last_imu is None else min(max(t - self.last_imu, 0.0), 0.05)
        self.last_imu = t
        self.est.imu_update([m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z],
                            [m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z], dt)

    def on_joints(self, m: JointState):
        idx = {n: i for i, n in enumerate(m.name)}
        try:
            q = np.array([m.position[idx[n]] for n in JOINTS])
            qd = np.array([m.velocity[idx[n]] for n in JOINTS])
        except KeyError:
            return
        t = Time.from_msg(m.header.stamp).nanoseconds * 1e-9
        if self.t0 is None:
            self.t0 = t
        t -= self.t0
        e = self.est.update(q, qd, target=self.target)
        a = self.a
        if self.stage == "warmup":
            if t >= a.warmup:
                self.stage, self.q_ramp0, self.t_stage = "ramp", q.copy(), t
                self.get_logger().info(f"ramp to jump pose (h {e.height:.3f} m)")
            return
        if self.stage == "ramp":
            s = min(1.0, (t - self.t_stage) / a.ramp)
            s = s * s * (3 - 2 * s)
            self.send(self.q_ramp0 + s * (self.pol.default - self.q_ramp0))
            if s >= 1.0:
                self.stage, self.t_stage = "policy", t
                self.get_logger().info("policy in control (standby)")
            return
        if self.stage == "policy":
            if not self.requested and t - self.t_stage >= a.standby:
                self.pol.request(a.target)
                self.requested = True
                self.get_logger().info(f"JUMP {a.target} m")
            tilt = float(np.arccos(np.clip(-e.gravity[2], -1, 1)))
            tgt = self.pol.step(e.lin_vel, self.est.w, e.gravity, q, qd, e.height, e.contact,
                                est_inputs=dict(lin_vel=e.lin_vel, ang_vel=self.est.w, tilt=tilt))
            self.send(tgt)
            if int(t * 50) % 5 == 0:
                self.get_logger().info(
                    f"t {t:5.2f} phase {self.pol.phase} h {e.height:.3f} v {e.lin_vel.round(2)} "
                    f"contact {e.contact.astype(int)} tilt {np.degrees(tilt):.0f}")
            if self.requested and self.pol.phase in (0, 4) and self.done_at is None:
                self.done_at = t
                self.get_logger().info("landed and recovered")
            if self.done_at is not None and t - self.done_at >= a.hold:
                self.stage = "released"
                self.target = None
                self.get_logger().info("released to the walking policy")
            if t - self.t_stage > a.standby + 8.0:            # safety: give control back anyway
                self.stage, self.target = "released", None
                self.get_logger().warning("timeout, released")

    def send(self, positions):
        self.target = np.asarray(positions, float)
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = list(JOINTS)
        msg.position = [float(v) for v in self.target]
        self.pub.publish(msg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=float, default=0.5, help="jump distance (m), 0-2")
    ap.add_argument("--policy", default=str(DEFAULT_BUNDLE))
    ap.add_argument("--warmup", type=float, default=1.0)
    ap.add_argument("--ramp", type=float, default=0.8)
    ap.add_argument("--standby", type=float, default=1.5)
    ap.add_argument("--hold", type=float, default=1.5)
    a = ap.parse_args()
    rclpy.init()
    node = JumpDemo(a)
    try:
        while rclpy.ok() and node.stage != "released":
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node.destroy_node()
            rclpy.shutdown()
        except Exception:  # noqa: BLE001
            pass


if __name__ == "__main__":
    main()
