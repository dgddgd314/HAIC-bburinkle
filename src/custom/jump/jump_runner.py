"""Run the jump policy from inside a mission (one jump per call, blocking).

    from custom.jump.jump_runner import JumpRunner
    jr = JumpRunner(mission, bundle_dir)      # subscribes /joint_states + /imu
    res = jr.jump(1.25)                       # stand still -> ramp -> standby -> jump -> recover -> release

The policy runs in the /joint_states callback (one step per message, 50 Hz sim time) in
its own callback group, so it does not wait behind TF or other mission callbacks.
While /g1/joint_command flows the walking policy is paused; we stop publishing to hand
control back (the walking policy restarts 0.2 s later).
"""
from __future__ import annotations

import json
import math
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import Empty

from .jump_core import JOINTS, JumpPolicy, StateEstimator


@dataclass
class JumpResult:
    ok: bool                 # policy went through the whole jump and recovered
    reason: str
    max_tilt_deg: float
    duration: float


HANDOVER_S = float(os.environ.get("JUMP_HANDOVER_S", "2.0"))   # s after touchdown without recovery
HOP_N = int(os.environ.get("JUMP_HOP_N", "3"))       # airborne samples after the landing -> hand over (0: off)
PUSH_VZ = 0.8                                       # m/s up in the push-off: its end, the toes roll
ONE_FOOT_S = float(os.environ.get("JUMP_ONE_FOOT_S", "0.25"))  # s of one-foot stance after landing


class JumpRunner:
    RAMP = 0.1               # s, walking pose -> jump default pose (a slow open-loop ramp tips G1 over:
                             #    the walking policy leaves a 3-5 cm narrower stance than the jump default)
    STANDBY = 1.0            # s, policy balances in the default pose before the request (offline 12/12 at 1.0 after a slow approach)
    HOLD = 0.3               # s, policy keeps standing after it reports recovered
    IMU_SYNC_TOL = 0.0025    # s: IMU stamps within one physics step (2 ms) count as the same instant
    TIMEOUT = 8.0            # s after the request: give control back anyway

    def __init__(self, mission, bundle: Path, log=None):
        self.m = mission
        self.log = log or getattr(mission, "log", print)
        self.bundle = Path(bundle)
        self.pol = JumpPolicy(self.bundle)
        self.est = StateEstimator()
        self.lock = threading.Lock()
        self.stage = "idle"               # idle | ramp | policy | done
        self.target_cmd = None            # PD targets we last sent (None: walking policy in control)
        self.last_imu = None
        self.pending_js = None            # joint states waiting for the IMU sample of the same instant
        self.last_q = None
        self.respawned = False
        self.done = threading.Event()
        self.result = None
        self.trace = []                   # per policy step: (t, stage, phase, h, contact, tilt, |v|)
        grp = MutuallyExclusiveCallbackGroup()
        self.pub = mission.create_publisher(JointState, "/g1/joint_command", 10)
        mission.create_subscription(JointState, "/joint_states", self._on_joints, qos_profile_sensor_data,
                                    callback_group=grp)
        mission.create_subscription(Imu, "/imu", self._on_imu, qos_profile_sensor_data, callback_group=grp)
        mission.create_subscription(Empty, "/g1/respawned", self._on_respawned, qos_profile_sensor_data,
                                    callback_group=grp)
        self.log(f"[jump] policy {self.bundle.name} (zero lin vel: {self.pol.zero_lin_vel})")

    def stance(self, q):
        """Feet in the pelvis frame from joint angles: left-right fore/aft and sideways offsets (m),
        foot yaw of each foot and their mean, relative to the pelvis heading (deg)."""
        m = self.est.m
        if not hasattr(self, "_kd"):
            self._kd = mujoco.MjData(m)
        d = self._kd
        d.qpos[:] = 0
        d.qpos[3] = 1.0
        d.qpos[self.est.qadr] = q
        mujoco.mj_kinematics(m, d)
        (lx, ly, _), (rx, ry, _) = (d.xpos[b] for b in self.est.feet)
        yaws = [np.degrees(np.arctan2(d.xmat[b].reshape(3, 3)[1, 0], d.xmat[b].reshape(3, 3)[0, 0]))
                for b in self.est.feet]
        return dict(fore=lx - rx, side=ly - ry, yaw_l=yaws[0], yaw_r=yaws[1], yaw_mean=(yaws[0] + yaws[1]) / 2)

    @staticmethod
    def _fmt_stance(st):
        return (f"left-right fore/aft {100 * st['fore']:+.1f} cm, width {100 * st['side']:.1f} cm, "
                f"foot yaw L {st['yaw_l']:+.1f} / R {st['yaw_r']:+.1f} deg")

    # ------------------------------------------------------------------ public
    def ready(self, timeout: float = 5.0) -> bool:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if self.last_q is not None and self.est.g is not None:
                return True
            time.sleep(0.05)
        return False

    def jump(self, target: float) -> JumpResult:
        """Blocking. Call while G1 stands still under the walking policy."""
        if not self.ready():
            return JumpResult(False, "no /joint_states or /imu", 0.0, 0.0)
        with self.lock:
            self.pol = JumpPolicy(self.bundle)          # fresh phase cue + action history
            self.est.v[:] = 0.0                          # standing: zero velocity, height from the legs
            self.est.h = None
            self.jump_target = float(target)
            self.q_ramp0 = self.last_q.copy()
            self.t_stage = None
            self.requested = False
            self.t_req = None
            self.recovered_at = None
            self.air_t = None                            # first sample of the flight (no foot contact)
            self.touch_t = None                          # first contact after the flight
            self.one_t = None                            # start of a one-foot stance after landing
            self.still_t = None                          # start of a still two-foot stance after landing
            self.hops = 0                                # airborne samples after the landing
            self.max_tilt = 0.0
            self.yaw_turn = 0.0                          # pelvis yaw change from ramp start to the request
            self.t_prev = None
            self.respawned = False
            self.result = None
            self.trace = []
            self.raw = []
            self.imu_log = [] if os.environ.get("JUMP_TRACE") else None
            self.done.clear()
            self.stage = "ramp"
        self.log(f"[jump] jump {target:.2f} m; stance before ramp: {self._fmt_stance(self.stance(self.q_ramp0))}")
        # sim time runs at ~0.35x real time under load: the wall-clock guard must be generous
        if not self.done.wait(4.0 * (self.RAMP + self.STANDBY + self.TIMEOUT) + 10.0):
            with self.lock:
                self._finish(False, "no joint states (stalled)")
        return self.result

    # ------------------------------------------------------------------ callbacks
    def _on_respawned(self, _msg):
        self.respawned = True

    def _on_imu(self, m: Imu):
        try:
            self._imu(m)
        except Exception as e:  # noqa: BLE001  never let a callback error kill the mission's executor
            self._callback_error("imu", e)

    def _on_joints(self, m: JointState):
        try:
            self._joints(m)
        except Exception as e:  # noqa: BLE001
            self._callback_error("joint_states", e)

    def _callback_error(self, what, e):
        if not getattr(self, "_err_logged", False):
            self._err_logged = True
            self.log(f"[jump] {what} callback error: {type(e).__name__}: {e}")

    def _imu(self, m: Imu):
        t = Time.from_msg(m.header.stamp).nanoseconds * 1e-9
        with self.lock:                  # jump() resets the estimator from the mission thread
            dt = 0.01 if self.last_imu is None else min(max(t - self.last_imu, 0.0), 0.05)
            self.last_imu = t
            if getattr(self, "imu_log", None) is not None and self.stage not in ("idle", "done"):
                self.imu_log.append((t, time.perf_counter(),                 # JUMP_TRACE only
                                     m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z,
                                     m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z,
                                     m.orientation.w, m.orientation.x, m.orientation.y, m.orientation.z))
            self.est.imu_update([m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z],
                                [m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z], dt)
            p = self.pending_js
            if p is not None and t >= p[4] - self.IMU_SYNC_TOL:
                self.pending_js = None
            else:
                p = None
        if p is not None:
            self._process_joints(*p)

    def _joints(self, m: JointState):
        self._w0 = time.perf_counter()
        idx = {n: i for i, n in enumerate(m.name)}
        try:
            q = np.array([m.position[idx[n]] for n in JOINTS])
            qd = np.array([m.velocity[idx[n]] for n in JOINTS])
        except (KeyError, IndexError):
            return
        t = Time.from_msg(m.header.stamp).nanoseconds * 1e-9
        # The sim publishes /imu (100 Hz) and /joint_states (50 Hz) at the same sim instant, but the
        # same-instant IMU sample usually reaches us after the joint states (real sim: the newest IMU
        # was 10 ms old at 95 % of the updates). The policy was trained with both from the same
        # instant, and offline a 10 ms old IMU drops the jumps from 9/9 to 1/9: wait for it.
        with self.lock:
            p, self.pending_js = self.pending_js, None       # never got its IMU: run it now
            wait = self.last_imu is not None and self.last_imu < t - self.IMU_SYNC_TOL
            if wait:
                self.pending_js = (m, idx, q, qd, t)
        if p is not None:
            self._process_joints(*p)
        if not wait:
            self._process_joints(m, idx, q, qd, t)

    def _process_joints(self, m, idx, q, qd, t):
        with self.lock:
            self.last_q = q
            effort = None
            if self.target_cmd is not None and len(m.effort) == len(m.name):
                measured = np.asarray([m.effort[idx[n]] for n in JOINTS[:12]])
                if np.isfinite(measured).all():
                    effort = measured
            odo = "normal"
            if self.stage == "policy" and self.requested and self.est.r_imu is not None and self.est.g is not None:
                vz = float(-self.est.g @ (self.est.v - np.cross(self.est.w, self.est.r_imu)))
                if self.pol.phase == 1 and vz > PUSH_VZ:
                    odo = "push"
                elif self.pol.phase == 2:
                    odo = "flight"
            e = self.est.update(q, qd, target=self.target_cmd, effort=effort, odo=odo)
            if self.stage == "idle" or self.stage == "done":
                return
            if self.respawned:
                self._finish(False, "respawned")
                return
            if self.t_stage is None:
                self.t_stage = t
            if os.environ.get("JUMP_TRACE"):
                try:
                    eff = [m.effort[idx[n]] for n in JOINTS]
                except (KeyError, IndexError):
                    eff = []
                self.raw.append([t, q.tolist(), qd.tolist(), list(eff), None, self.last_imu, time.perf_counter()])
            ts = t - self.t_stage
            if not self.requested:
                if self.t_prev is not None:
                    self.yaw_turn += float(self.est.w[2]) * (t - self.t_prev)
                self.t_prev = t
            self.trace.append([t, self.stage, self.pol.phase, float(e.height), tuple(int(c) for c in e.contact),
                               float(np.degrees(np.arccos(np.clip(-e.gravity[2], -1, 1)))),
                               float(np.linalg.norm(e.lin_vel)),
                               self.m.get_clock().now().nanoseconds * 1e-9 - t, 0.0])
            if self.stage == "ramp":
                s = min(1.0, ts / self.RAMP)
                s = s * s * (3 - 2 * s)
                self._send(self.q_ramp0 + s * (self.pol.default - self.q_ramp0))
                if s >= 1.0:
                    self.stage, self.t_stage = "policy", t
                return
            # policy
            tilt = float(np.arccos(np.clip(-e.gravity[2], -1, 1)))
            self.max_tilt = max(self.max_tilt, tilt)
            if not self.requested and ts >= self.STANDBY:
                self.pol.request(self.jump_target)
                self.requested, self.t_req = True, t
                self.log(f"[jump] at request: pelvis turned {np.degrees(self.yaw_turn):+.1f} deg since the ramp; "
                         f"stance {self._fmt_stance(self.stance(q))}")
            self._send(self.pol.step(e.lin_vel, self.est.w, e.gravity, q, qd, e.height, e.contact,
                                     est_inputs=dict(lin_vel=e.lin_vel, ang_vel=self.est.w, tilt=tilt)))
            if self.requested and self.recovered_at is None and self.pol.phase in (0, 4) and t - self.t_req > 0.3:
                self.recovered_at = t
            if self.requested:
                airborne = not any(e.contact)
                if airborne:
                    if self.air_t is None:
                        self.air_t = t
                elif self.air_t is not None:
                    # contact after a real flight (>= 0.15 s; the push-off flickers for 20-60 ms)
                    if self.touch_t is None and t - self.air_t >= 0.15:
                        self.touch_t = t
                    self.air_t = None
            # 12/17: twice the policy landed, stood on one foot without finishing its phase and tipped
            # over 1.5-2 s later (good jumps finish 0.8-0.9 s after touchdown, slowest 1.5 s): hand
            # back to the walking policy, which steps to catch itself
            # 12/17 batch 14: handed over at 1.3 s on one foot, tilt 15 deg and growing -> the walking
            # policy staggered (57 deg) and fell. A sustained one-foot stance is the early sign
            # (good jumps: at most ~0.14 s of single support): hand over as soon as it lasts ONE_FOOT_S
            if self.touch_t is not None and t - self.touch_t > 0.25 and sum(e.contact) == 1:
                if self.one_t is None:
                    self.one_t = t
            else:
                self.one_t = None
            one_foot = self.one_t is not None and t - self.one_t >= ONE_FOOT_S
            # 12/17 jump bench: falls came from the policy hopping in place after the landing; handing
            # over to the walking policy on the 3rd airborne sample after touchdown + 0.1 s cut the
            # falls 1.5 % -> 0.4 % (900 jumps 1.40-1.75 m, walk_node taking over)
            if self.touch_t is not None and t - self.touch_t > 0.1 and not any(e.contact):
                self.hops += 1
            hop = HOP_N > 0 and self.hops >= HOP_N
            # standing still on both feet but the policy has not closed its phase: that is a recovery
            # (good jumps: still from ~1.0 s after touchdown, phase closes ~0.1 s later)
            if (self.touch_t is not None and t - self.touch_t > 0.6 and sum(e.contact) == 2
                    and tilt < math.radians(6.0) and float(np.linalg.norm(e.lin_vel)) < 0.3):
                if self.still_t is None:
                    self.still_t = t
            else:
                self.still_t = None
            if self.recovered_at is None and self.still_t is not None and t - self.still_t >= 0.4:
                self._finish(True, f"stable {t - self.touch_t:.1f} s after touchdown (phase {self.pol.phase})")
                return
            if (HANDOVER_S > 0 and self.recovered_at is None and self.touch_t is not None
                    and (one_foot or hop or t - self.touch_t > HANDOVER_S) and tilt < math.radians(25.0)):
                self._finish(True, f"handover {t - self.touch_t:.1f} s after touchdown (phase {self.pol.phase}"
                                   f"{', one foot' if one_foot else ''}{', hop' if hop else ''}, tilt {math.degrees(tilt):.0f} deg)")
                return
            if self.recovered_at is not None and t - self.recovered_at >= self.HOLD:
                self._finish(True, "recovered")
            elif self.requested and t - self.t_req > self.TIMEOUT:
                if self.recovered_at is not None:    # back to standing, just slow: not a failure
                    self._finish(True, "recovered (slow)")
                else:
                    self._finish(False, f"timeout (phase {self.pol.phase})")

    # ------------------------------------------------------------------ helpers
    def _send(self, positions):
        if self.trace:
            self.trace[-1][8] = time.perf_counter() - self._w0
        if getattr(self, "raw", None) and self.raw[-1][4] is None:
            self.raw[-1][4] = [float(v) for v in positions]
        self.target_cmd = np.asarray(positions, float)
        msg = JointState()
        msg.header.stamp = self.m.get_clock().now().to_msg()
        msg.name = list(JOINTS)
        msg.position = [float(v) for v in self.target_cmd]
        self.pub.publish(msg)

    def _finish(self, ok: bool, reason: str):
        """Called with the lock held. Stops publishing -> walking policy takes over."""
        dur = 0.0 if self.t_req is None or self.last_imu is None else self.last_imu - self.t_req
        self.result = JumpResult(ok, reason, float(np.degrees(self.max_tilt)), dur)
        self.stage = "done"
        self.target_cmd = None
        self.done.set()
        out = os.environ.get("JUMP_TRACE")          # debug only: dump the per-step trace
        if out:
            with open(out, "a") as f:
                f.write(json.dumps(dict(target=self.jump_target, reason=reason, trace=self.trace, raw=self.raw, imu=self.imu_log,
                                    kp=self.est.kp.tolist(), kd=self.est.kd.tolist())) + "\n")
