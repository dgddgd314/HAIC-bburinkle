"""Jump policy (Lab 6, 103-dim obs) on the competition G1, from on-board sensors only.

The competition gives joint states and the pelvis IMU (gyro + accelerometer), but the
policy also wants pelvis linear velocity, pelvis height and foot contacts. StateEstimator
gets them from leg kinematics (stance foot fixed on a flat floor at z = 0) fused with the
accelerometer (flight). JumpPolicy builds the observation, runs the ONNX net and keeps the
phase cue (Prepare -> Flight) the way the Lab runtime does.
"""
from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np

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
G = 9.8                   # val_861.xml gravity
SRC = Path(__file__).resolve().parents[2]
G1_XML = SRC / "environment/robots/mujoco/g1/models/g1_dex_sensors_missions.xml"


class StateEstimator:
    """Pelvis height, IMU-site linear velocity (pelvis frame), foot contacts, gravity dir.

    contact: ground force on each foot from measured leg joint effort, or the PD
             torque estimate when the joint-state message does not provide effort.
    height:  stance foot on a flat floor at z = 0 (true on both sides of the gaps);
             accelerometer integration while both feet are in the air.
    velocity: leg odometry (stance foot does not move) + accelerometer.
    """

    F_ON, F_OFF = 40.0, 20.0      # N, normal force hysteresis for contact
    F_LOADED = 120.0              # N, a foot this loaded touches even if the height estimate says 6-20 cm up
    F_SURE = 250.0                # N, a foot this loaded touches whatever the height estimate says
    F_PUSH = 200.0                # N, end of the push-off: only a foot this loaded is a fixed stance foot

    def __init__(self, m_free=None, xml: Path = G1_XML):
        self.m = mujoco.MjModel.from_xml_path(str(xml))
        self.d = mujoco.MjData(self.m)
        m = self.m
        jid = [m.joint(n).id for n in JOINTS]
        self.qadr, self.dadr = m.jnt_qposadr[jid], m.jnt_dofadr[jid]
        act = [next(i for i in range(m.nu) if m.actuator_trnid[i, 0] == j) for j in jid]
        self.kp = m.actuator_gainprm[act, 0].copy()
        self.kd = -m.actuator_biasprm[act, 2].copy()
        self.tau_max = np.where(m.actuator_forcelimited[act], m.actuator_forcerange[act, 1], np.inf)
        self.leg_dofs = [self.dadr[0:6], self.dadr[6:12]]
        self.imu = m.site("imu_in_pelvis").id
        feet = [m.body(f"{s}_ankle_roll_link").id for s in ("left", "right")]
        # sole contact points: the 4 small collision spheres under each foot
        self.soles = []
        for f in feet:
            pts = [(g, float(m.geom_size[g][0])) for g in range(m.ngeom)
                   if m.geom_bodyid[g] == f and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE
                   and m.geom_contype[g]]
            if not pts:
                raise RuntimeError("no foot contact spheres in the G1 model")
            self.soles.append(pts)
        self.feet = feet
        self.reset()

    def reset(self, height: float | None = None):
        self.g = None                             # gravity direction in pelvis frame
        self.v = np.zeros(3)                      # pelvis-origin velocity, pelvis frame
        self.h = height                           # pelvis origin height
        self.contact = np.ones(2, bool)
        self.force = np.zeros(2)
        self.lin_vel = np.zeros(3)
        self.height = 0.75 if height is None else height
        self.gravity = np.array([0.0, 0.0, -1.0])
        self.foot_z = np.zeros(2)
        self.w = np.zeros(3)
        self.r_imu = None

    def _kin(self, q, qd):
        d = self.d
        d.qpos[:] = 0; d.qpos[3] = 1.0
        d.qpos[self.qadr] = q
        d.qvel[:] = 0; d.qvel[self.dadr] = qd
        mujoco.mj_kinematics(self.m, d)
        mujoco.mj_comPos(self.m, d)
        r_imu = d.site_xpos[self.imu].copy()
        out = []              # per foot: lowest sole point, its velocity, 3x6 jacobian of sole centre
        jac = np.zeros((3, self.m.nv))
        for k, pts in enumerate(self.soles):
            low = min((d.geom_xpos[g] + r * self.g for g, r in pts), key=lambda p: -self.g @ p)
            b = self.feet[k]
            mujoco.mj_jac(self.m, d, jac, None, low, b)
            v = jac @ d.qvel
            centre = np.mean([d.geom_xpos[g] for g, _ in pts], axis=0)
            mujoco.mj_jac(self.m, d, jac, None, centre, b)
            out.append((low, v, jac[:, self.leg_dofs[k]].copy(), d.xmat[b].reshape(3, 3)[:, 2].copy()))
        return out, r_imu

    def imu_update(self, gyro, acc, dt):
        """High rate (every /imu message): attitude and IMU-site velocity propagation."""
        w = np.asarray(gyro, float)
        a = np.asarray(acc, float)
        na = np.linalg.norm(a)
        if self.g is None:
            self.g = -a / na if na > 1e-3 else np.array([0.0, 0.0, -1.0])
            self.w = w
            return
        self.w = w
        self.g = self.g - np.cross(w, self.g) * dt
        if na > 1e-3 and abs(na - G) < 0.5 and np.linalg.norm(w) < 0.3:   # only when ~static
            k = 0.02 * (1.0 - abs(na - G) / 0.5)
            self.g = (1 - k) * self.g + k * (-a / na)
        self.g /= np.linalg.norm(self.g)
        # IMU-site velocity in the pelvis frame: dv/dt = a_spec + g G - w x v
        self.v = self.v + (a + self.g * G - np.cross(w, self.v)) * dt
        if self.h is not None and self.r_imu is not None:
            v_pel = self.v - np.cross(w, self.r_imu)
            self.h += float(-self.g @ v_pel) * dt

    def update(self, q, qd, target=None, effort=None, odo="normal"):
        """odo: "normal"; "push" = end of the push-off (only a firmly loaded foot is fixed);
        "flight" = flight phase (only a clearly loaded foot is fixed)."""
        """Policy rate: contacts from leg torques, leg-odometry corrections.
        target: the joint position targets in effect (what we last commanded)."""
        if self.g is None:
            return self
        q = np.asarray(q, float); qd = np.asarray(qd, float)
        w = self.w
        up = -self.g
        feet, r_imu = self._kin(q, qd)
        self.r_imu = r_imu
        if target is not None:
            tau = effort
            if tau is None:
                tau = np.clip(self.kp * (np.asarray(target) - q) - self.kd * qd, -self.tau_max, self.tau_max)
            for k, (_, _, J, _) in enumerate(feet):
                F = -np.linalg.lstsq(J.T, tau[6 * k:6 * k + 6], rcond=None)[0]
                self.force[k] = up @ F
            if self.h is not None:                      # a foot far above the floor is not touching it
                fz = np.array([self.h + up @ p for p, _, _, _ in feet])
                # 12/17: twice the flight height estimate ended 4-10 cm high, so loaded feet (180-290 N
                # on both) never counted as near, the height never got corrected and the policy stayed
                # in its flight phase until it fell. A clearly loaded foot (in flight the legs read
                # < 0 N) counts as touching within 0.20 m
                near = (fz < 0.06) | ((fz < 0.20) & (self.force > self.F_LOADED)) | (self.force > self.F_SURE)
            else:
                near = np.ones(2, bool)
            contact = np.where((self.force > self.F_ON) & near, True,
                               np.where((self.force < self.F_OFF) | ~near, False, self.contact))
            weight = np.clip((self.force - self.F_OFF) / 100.0, 0.0, 1.0) * contact
        else:
            contact = np.ones(2, bool)
            weight = np.ones(2)
        if self.h is None:                              # start: standing on the floor
            self.h = -min(up @ p for p, _, _, _ in feet)
        # 12/17 jump bench (sim model, GT): at the end of the push-off the toes roll while the legs
        # still read 50-200 N, leg odometry took the foot as fixed and the take-off speed came out up
        # to 1 m/s low -> in flight the height read 20-50 cm low and the landings were hard (falls).
        # Fixed feet only when firmly loaded there: height error at touchdown max 0.45 -> 0.28 m
        if odo == "push":
            weight = weight * (self.force > self.F_PUSH)
        elif odo == "flight":
            weight = weight * (self.force > self.F_LOADED)
        if weight.sum() > 0.05:
            # stance foot fixed: v_pelvis = -(w x p + v_rel), v_imu = v_pelvis + w x r_imu
            vs = np.array([-(vr + np.cross(w, p)) + np.cross(w, r_imu) for p, vr, _, _ in feet])
            v_leg = (weight[:, None] * vs).sum(0) / weight.sum()
            self.v_leg = v_leg
            self.vs = vs
            k = 0.7 * min(1.0, weight.sum())
            self.v = (1 - k) * self.v + k * v_leg
            hs = np.array([-(up @ p) for p, _, _, _ in feet])
            h_leg = (weight * hs).sum() / weight.sum()
            self.h = (1 - 0.8 * min(1.0, weight.sum())) * self.h + 0.8 * min(1.0, weight.sum()) * h_leg
        self.contact = contact
        self.height = float(self.h)
        self.lin_vel = self.v.copy()
        self.gravity = self.g.copy()
        self.foot_z = np.array([self.h + up @ p for p, _, _, _ in feet])
        return self


class JumpPolicy:
    def __init__(self, bundle: Path, zero_lin_vel: bool | None = None):
        """zero_lin_vel: policy trained without a velocimeter (HAIC_DEPLOY): feed zeros.
        None = read the marker file haic_deploy in the bundle."""
        import onnxruntime as ort
        bundle = Path(bundle)
        self.zero_lin_vel = (bundle / "haic_deploy").exists() if zero_lin_vel is None else zero_lin_vel
        self.cfg = json.loads((bundle / "config.json").read_text())
        names = tuple(n.split("/", 1)[-1] for n in self.cfg["joint_names"])
        if names != JOINTS:
            raise ValueError("policy joint order differs from the competition G1")
        o = ort.SessionOptions(); o.intra_op_num_threads = 1; o.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(str(bundle / "policy.onnx"), sess_options=o,
                                         providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name
        self.default = np.array(self.cfg["default_joint_pos"])
        self.scale = np.array(self.cfg["action_scale"])
        self.dt = 0.005 * self.cfg["decimation"]           # 50 Hz
        self.fsm = _Cue(self.cfg["fsm"], self.dt)
        self.action = np.zeros(29, np.float32)

    def request(self, target: float):
        self.fsm.request(float(np.clip(target, 0.0, 2.0)))

    def step(self, lin_vel, ang_vel, gravity, q, qd, height, contact, est_inputs=None):
        """One 50 Hz step. Returns 29 joint position targets (JOINTS order)."""
        self.fsm.update(contact, height, est_inputs or {})
        if self.zero_lin_vel:
            lin_vel = np.zeros(3)
        obs = np.concatenate([lin_vel, ang_vel, gravity, np.asarray(q) - self.default, qd, self.action,
                              [height], np.asarray(contact, np.float32), self.fsm.cue()]).astype(np.float32)
        a = self.sess.run(None, {self.inp: obs[None]})[0][0]
        clip = self.cfg.get("clip_actions")
        self.action = a if clip is None else np.clip(a, -clip, clip)
        return self.default + self.scale * self.action

    @property
    def phase(self):
        return self.fsm.phase


class _Cue:
    """Phase cue of the Lab runtime: 0 Standby, 1 Prepare, 2 Flight, 3 Recovery, 4 Done."""

    def __init__(self, cfg, dt):
        self.c, self.dt = cfg, dt
        self.phase, self.target, self.time = 0, 1.0, 0.0
        self.pending = None
        self.air = 0
        self.h0 = 0.0
        self.stable_t = 0.0
        self.landed_at = None
        self.flight_started = 0.0

    def request(self, target):
        self.pending = target

    def update(self, contact, height, inp):
        c = self.c
        contact = np.asarray(contact, bool)
        if self.pending is not None:
            self.target, self.pending = self.pending, None
            self.phase, self.time, self.air = 1, 0.0, 0
            self.h0 = height
            return
        if self.phase >= 1:
            self.time += self.dt
        self.air = self.air + 1 if not contact.any() else 0
        lv = np.linalg.norm(inp.get("lin_vel", np.zeros(3)))
        av = np.linalg.norm(inp.get("ang_vel", np.zeros(3)))
        stable = contact.all() and lv < c["stable_lin_vel"] and av < c["stable_ang_vel"] \
            and inp.get("tilt", 0.0) < c["stable_tilt"]
        self.stable_t = self.stable_t + self.dt if stable else 0.0
        if self.phase == 1 and self.air >= c["takeoff_air_ticks"] and height - self.h0 >= c["takeoff_min_rise"] \
                and inp.get("tilt", 0.0) < c["takeoff_max_tilt"]:
            self.phase = 2
            self.flight_started = self.time
        elif self.phase == 2 and contact.all():
            # Long M3 jumps can report two loaded feet while the pelvis is still
            # rising. Keep the flight cue through the measured pre-landing interval.
            if self.target < 1.60 or self.time - self.flight_started >= 0.38:
                self.phase, self.stable_t = 3, 0.0
        elif self.phase == 3 and self.air == 0 and self.stable_t >= c["recovery_stable_s"]:
            self.phase = 4
        elif self.phase == 4 and stable:
            self.phase = 0

    def cue(self):
        if self.phase in (1, 2):
            return np.array([self.phase == 1, self.phase == 2, self.target, self.time], np.float32)
        return np.zeros(4, np.float32)
