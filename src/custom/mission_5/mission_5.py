#!/usr/bin/env python3
"""Run the team's M5 policy using the published Panda sensors."""

import os
import sys
import time
from pathlib import Path

import numpy as np

SRC_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SRC_ROOT))
from mission_api import Mission, MissionResult, run_standalone

PROMPT = "Pick up the wooden pencil and place it inside the gray square pencil holder."
# Policy calls (5 actions x 0.1 s each). 60 ran out before the release on the laptop (12/15).
MAX_CHUNKS = 150


class Mission5(Mission):
    MISSION = 5

    def run(self) -> MissionResult:
        """Replan from two camera frames and encoder-based forward kinematics."""
        import mujoco
        from rclpy.qos import qos_profile_sensor_data
        from scipy.spatial.transform import Rotation
        from sensor_msgs.msg import Image, JointState
        from std_msgs.msg import Float64MultiArray
        from websockets.sync.client import connect

        from custom.mission_5 import msgpack_numpy

        self.begin_mission(5)
        xml = SRC_ROOT / "environment/robots/description/franka_description/libero_panda/panda.xml"
        model = mujoco.MjModel.from_xml_path(str(xml))
        data = mujoco.MjData(model)
        latest = {}

        def store(key, msg):
            """Keep the newest sample and its receipt time."""
            latest[key] = (time.monotonic(), msg)

        for key, topic, kind in (
            ("image", "/panda/agentview/image_raw", Image),
            ("wrist_image", "/panda/wrist_camera/image_raw", Image),
            ("joint", "/panda/joint_states", JointState),
        ):
            self.create_subscription(kind, topic, lambda msg, k=key: store(k, msg), qos_profile_sensor_data)
        command = self.create_publisher(Float64MultiArray, "/panda/eef_delta_command", 1)
        # pace the actions in SIM time: the demonstrations were recorded at 10 Hz sim time
        # (gen_demos.py); 0.1 s wall at the laptop's ~0.5 real-time factor sent them twice as often
        from rosgraph_msgs.msg import Clock
        sim = {"t": None}

        def on_clock(msg):
            sim["t"] = msg.clock.sec + msg.clock.nanosec * 1e-9

        self.create_subscription(Clock, "/clock", on_clock, qos_profile_sensor_data)

        def wait_sim(dt):
            t0, w0 = sim["t"], time.monotonic()
            while time.monotonic() - w0 < 5 * dt:      # wall cap: no clock -> wall pacing
                if t0 is None:
                    if time.monotonic() - w0 >= dt:
                        return
                elif sim["t"] is not None and sim["t"] - t0 >= dt:
                    return
                time.sleep(0.005)
        uri = os.environ.get("M5_POLICY_URL", "ws://127.0.0.1:18055")
        from custom.gpu.gpu_link import wait_for_server
        wait_for_server(uri, log=self.log)
        for attempt in range(3):                      # the GPU server can be slow to answer
            try:
                ws = connect(uri, compression=None, open_timeout=30)
                break
            except (TimeoutError, OSError) as exc:
                self.log(f"[M5] policy server connect failed ({type(exc).__name__}); retry {attempt + 1}/3")
                time.sleep(2.0)
        else:
            raise TimeoutError("M5 policy server did not answer")
        with ws:
            ws.recv(timeout=10)  # OpenPI sends metadata before the first observation.
            closed = False
            release_steps = 0
            for chunk in range(MAX_CHUNKS):
                deadline = time.monotonic() + 10
                while len(latest) < 3 or min(v[0] for v in latest.values()) < time.monotonic() - 2:
                    if time.monotonic() > deadline:
                        raise TimeoutError("M5 Panda sensor timeout")
                    time.sleep(0.05)
                joint = latest["joint"][1]
                positions = dict(zip(joint.name, joint.position))
                for idx in range(model.njnt):
                    data.qpos[model.jnt_qposadr[idx]] = positions[model.joint(idx).name]
                mujoco.mj_kinematics(model, data)
                site = data.site("gripper0_grip_site")
                base = data.body("robot0_base")
                axes = base.xmat.reshape(3, 3).T
                pose = Rotation.from_matrix(axes @ site.xmat.reshape(3, 3)).as_rotvec()
                state = [*(axes @ (site.xpos - base.xpos)), *pose,
                         positions["gripper0_finger_joint1"], positions["gripper0_finger_joint2"]]
                obs = {"observation/state": np.asarray(state, dtype=np.float32), "prompt": PROMPT}
                for key in ("image", "wrist_image"):
                    msg = latest[key][1]
                    if msg.encoding != "rgb8":
                        raise ValueError(f"Unexpected Panda image encoding {msg.encoding}")
                    rows = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)
                    obs["observation/" + key] = rows[:, :msg.width * 3].reshape(msg.height, msg.width, 3)
                ws.send(msgpack_numpy.packb(obs))
                reply = ws.recv(timeout=90)
                if isinstance(reply, str):
                    raise RuntimeError(reply)
                actions = np.asarray(msgpack_numpy.unpackb(reply)["actions"])
                if actions.shape != (10, 7) or not np.isfinite(actions).all():
                    raise ValueError("Invalid M5 policy response")
                for dx, dy, dz, rx, ry, rz, grip in np.clip(actions[:5], -1, 1):
                    command.publish(Float64MultiArray(data=[dy, -dx, dz, ry, -rx, rz, grip]))
                    time.sleep(0.1)   # wall pacing: sim-time 0.1 s failed 6/6 (12/16)
                    if closed and grip < 0:
                        release_steps += 1
                        fingers = latest["joint"][1]
                        opening = dict(zip(fingers.name, fingers.position))
                        if release_steps >= 10 and opening["gripper0_finger_joint1"] > 0.03:
                            # Clear the holder after the learned release, keeping both fingers open.
                            # (the referee counts any pencil-Panda contact as still held: let the pencil
                            # drop with the fingers open, then lift well clear of its top)
                            for _ in range(4):
                                command.publish(Float64MultiArray(data=[0., 0., 0., 0., 0., 0., -1.]))
                                time.sleep(0.12)
                            for _ in range(16):
                                command.publish(Float64MultiArray(data=[0., 0., 0.4, 0., 0., 0., -1.]))
                                time.sleep(0.15)
                            self.log(f"[M5] released after {chunk + 1} policy calls")
                            return self.result()
                    else:
                        release_steps = 0
                    closed |= grip >= 0
        self.log(f"[M5] stopped at the {MAX_CHUNKS}-call limit (closed={closed}, release steps={release_steps})")
        return self.result()


if __name__ == "__main__":
    raise SystemExit(run_standalone(Mission5))
