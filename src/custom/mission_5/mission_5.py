#!/usr/bin/env python3
"""Run the team's M5 policy using the published Panda sensors."""

import math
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
# Placing (arm base frame, m; from the 202 demonstrations): the pencil hangs straight down at the hand,
# is carried at z 0.36 and let go at z 0.24 over the middle of the holder.
# release ~1 cm higher (hand stops ~0.262): at 0.25 a pencil held 35 deg tilted had its tip 3.5 cm
# below the rim, was pushed through the far wall and fell off the desk (12/18, H3 log)
CARRY_Z, RELEASE_Z = 0.35, 0.252
DESK_RIM = 0.15                 # holder rim height above the desk, arm base frame (desk z 0)
TIP_BIAS_X = 0.02
REGRASP = 0                     # re-grasp after a miss: 12/18 c026 lost it again and hit the 150-call limit (621 s)
START_HAND = (0.452, 0.0, 0.261)     # hand at the first policy call (arm base frame)
BESIDE_R = 0.07                      # pencil end this far from the holder middle at the rim: beside it (outer half width 0.063)
GUIDE_R = 0.12                       # hand this close to the holder with the pencil: place it


class Mission5(Mission):
    MISSION = 5

    def run(self) -> MissionResult:
        """Replan from two camera frames and encoder-based forward kinematics."""
        import mujoco
        from rclpy.qos import qos_profile_sensor_data
        from scipy.spatial.transform import Rotation
        from sensor_msgs.msg import Image, JointState
        from std_msgs.msg import Float64MultiArray
        from PIL import Image as PILImage
        from websockets.sync.client import connect
        from websockets.exceptions import ConnectionClosed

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
                # no keepalive pings: on the slow uplink (12/18) a ping waited behind the images and
                # timed out after 20 s, closing the link mid-task; recv(timeout=90) still guards
                ws = connect(uri, compression=None, open_timeout=30, ping_interval=None)
                break
            except (TimeoutError, OSError) as exc:
                self.log(f"[M5] policy server connect failed ({type(exc).__name__}); retry {attempt + 1}/3")
                time.sleep(2.0)
        else:
            raise TimeoutError("M5 policy server did not answer")
        hand_site, hand_base = data.site("gripper0_grip_site"), data.body("robot0_base")

        def hand():
            """Encoders -> hand position, approach axis and finger opening in the arm base frame."""
            msg = latest["joint"][1]
            q = dict(zip(msg.name, msg.position))
            for i in range(model.njnt):
                data.qpos[model.jnt_qposadr[i]] = q[model.joint(i).name]
            mujoco.mj_kinematics(model, data)
            to_base = hand_base.xmat.reshape(3, 3).T
            return (to_base @ (hand_site.xpos - hand_base.xpos),
                    to_base @ hand_site.xmat.reshape(3, 3)[:, 2], q["gripper0_finger_joint1"])

        def move(dx, dy, dz, grip, wait=0.1):
            """One hand step in the arm base frame (metres), as the policy's actions are sent."""
            dx, dy, dz = (float(np.clip(v / 0.05, -0.4, 0.4)) for v in (dx, dy, dz))
            command.publish(Float64MultiArray(data=[dy, -dx, dz, 0., 0., 0., float(grip)]))
            time.sleep(wait)

        def back_off():
            """Clear the holder after the release (the referee counts any pencil-Panda contact as held)."""
            for _ in range(4):
                move(0., 0., 0., -1, wait=0.12)
            for _ in range(16):
                move(0., 0., 0.02, -1, wait=0.15)

        def restart_pose():
            """After a missed grasp: open hand straight up to the start height, then over to the start
            point, so the policy picks again as from its first call (12/18 random r7: it went on from the
            desk, swept the pencil off and ran out its 150 calls)."""
            for _ in range(40):
                p = hand()[0]
                if p[2] > START_HAND[2] - 0.012:
                    break
                move(0., 0., START_HAND[2] - p[2], -1)
            for _ in range(40):
                p = hand()[0]
                ex, ey = START_HAND[0] - p[0], START_HAND[1] - p[1]
                if np.hypot(ex, ey) < 0.015:
                    break
                move(ex, ey, START_HAND[2] - p[2], -1)

        def pencil_on_desk():
            """After letting go: is the pencil lying on the desk instead of standing in the holder?
            Yellow pixels outside the holder's box: demonstrations 27-137 in the holder, 304-438 on the desk."""
            import cv2
            from custom.mission_5.holder import holder_mask
            time.sleep(0.5)
            msg = latest["image"][1]
            im = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)[:, :msg.width * 3]
            im = im.reshape(msg.height, msg.width, 3)
            r, g, b = (im[:, :, k].astype(int) for k in range(3))
            yellow = ((r > 170) & (g > 110) & (b < 90) & (r - b > 110)).astype(np.uint8)
            hm = holder_mask(im)
            box = np.zeros_like(hm)
            if hm.any():
                x0, y0, w, h = cv2.boundingRect(hm)
                box[max(0, y0 - 6):y0 + h + 3, max(0, x0 - 4):x0 + w + 4] = 1
            outside = int((yellow & (1 - box)).sum())
            self.log(f"[M5] check after release: {outside} pencil pixels outside the holder")
            return outside > 200

        def rgb_now():
            if not latest.get("image"):
                return None
            im = latest["image"][1]
            return np.frombuffer(im.data, dtype=np.uint8).reshape(im.height, im.step)[
                :, :im.width * 3].reshape(im.height, im.width, 3)

        def go(tx, ty, goal_z, ticks=60):
            """Hand to (tx, ty, goal_z): sideways only above the rim, down only over the target.
            -> (hand, off, stuck, lost)."""
            stuck, prev_z = 0, None
            for _ in range(ticks):
                p, _, finger = hand()
                if finger < 0.004:
                    return p, 1.0, False, True
                ex, ey, ez = tx - p[0], ty - p[1], goal_z - p[2]
                off = float(np.hypot(ex, ey))
                if off < 0.012 and abs(ez) < 0.012:
                    return p, off, False, False
                if goal_z < p[2] and off < 0.03 and prev_z is not None:
                    stuck = stuck + 1 if prev_z - p[2] < 0.002 else 0
                    if stuck >= 6:
                        return p, off, True, False
                prev_z = p[2] if goal_z < p[2] else None
                move(ex, ey, ez if goal_z > p[2] or off < 0.03 else 0., 1)
            return p, off, False, False

        def place(x, y):
            """Bring the carried pencil's lower end over the holder, lower it and let go. False: pencil lost.
            The policy carries the pencil up to 35 deg tilted, its tip 11-17 cm off the hand (12/18 c026):
            the tip is found in the camera image (pencil_line) and the hand moved to put it over the middle.
            If lowering stops above the release height the pencil sits on the rim: lift and shift."""
            from custom.mission_5.holder import pencil_tip
            tries = [(0.02 * math.cos(a), 0.02 * math.sin(a)) for a in np.arange(8) * math.pi / 4]
            tx, ty = x, y
            # the carried tip read in the image can be several cm off where it comes down
            # (12/18 random r1: aimed 0.5 cm off, then sat on the rim 5 cm +x, five times over):
            # what a rim look shows is added to the next carried looks
            bias = np.zeros(2)
            for attempt in range(7):
                aimed = False
                p, off, _, lost = go(tx, ty, CARRY_Z)
                if lost:
                    return False
                release_z = RELEASE_Z
                for _ in range(3):                      # the pencil swings after a move: look again
                    time.sleep(0.3)
                    p = hand()[0]
                    img = rgb_now()
                    # carried, the tip hangs ~0.17 m below the grip site (12/18 logs); the wooden point is
                    # not yellow, so the yellow end reads ~2 cm short towards the camera (3 rim checks)
                    tz = max(DESK_RIM + 0.005, p[2] - 0.17)
                    tip = None if img is None else pencil_tip(img, tz, p)
                    tip = None if tip is None else (tip[0] + TIP_BIAS_X + bias[0], tip[1] + bias[1], tz)
                    if os.environ.get("M5_SAVE_DIR") and img is not None:
                        np.savez(os.path.join(os.environ["M5_SAVE_DIR"], f"line_{time.time():.0f}.npz"),
                                 rgb=img, hand=np.asarray(p), holder=np.array([x, y]))
                    if tip is None:
                        self.log("[M5] pencil tip not found in the image")
                        break
                    dx, dy = x - tip[0], y - tip[1]
                    if np.hypot(tx + dx - x, ty + dy - y) > 0.2:
                        self.log(f"[M5] tip estimate ({tip[0]:.3f}, {tip[1]:.3f}, {tip[2]:.3f}) too far; not used")
                        break
                    # tip 3 cm below the rim at release; never lower than the old release height
                    self.log(f"[M5] pencil tip at ({tip[0]:.3f}, {tip[1]:.3f}, {tip[2]:.3f}), hand "
                             f"({p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f}); tip {np.hypot(dx, dy) * 100:.1f} cm off")
                    if np.hypot(dx, dy) < 0.012:
                        aimed = True
                        break
                    tx, ty = tx + dx, ty + dy
                    p, off, _, lost = go(tx, ty, CARRY_Z)
                    if lost:
                        return False
                p, off, stuck, lost = go(tx, ty, release_z)
                if lost:
                    return False
                self.log(f"[M5] placing: hand ({p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f}), "
                         f"holder ({x:.3f}, {y:.3f}), off {off * 100:.1f} cm")
                if not stuck and off <= 0.04 and p[2] < release_z + 0.03:
                    # down at the release height: check that the pencil went in, not down beside the
                    # holder (12/18 random r3: after a rim correction of +5.0/+2.2 cm it was let go
                    # beside the holder). In the holder its yellow end shows at the rim inside the
                    # opening (or is hidden); beside it the yellow end shows past the outer wall.
                    img = rgb_now()
                    tip = None if img is None else pencil_tip(img, DESK_RIM, p)
                    tip = None if tip is None else (tip[0] + TIP_BIAS_X, tip[1])
                    miss = None if tip is None else float(np.hypot(tip[0] - x, tip[1] - y))
                    if miss is None or miss < BESIDE_R or attempt == 6:
                        break
                    if aimed:
                        bias = bias + 0.5 * (np.array(tip) - (x, y))
                        n = np.hypot(*bias)
                        if n > 0.10:
                            bias *= 0.10 / n
                    tx, ty = p[0] + (x - tip[0]), p[1] + (y - tip[1])
                    self.log(f"[M5] pencil beside the holder, tip seen at ({tip[0]:.3f}, {tip[1]:.3f}), "
                             f"{miss * 100:.1f} cm from the middle; lifting, carried-tip correction "
                             f"({bias[0] * 100:+.1f}, {bias[1] * 100:+.1f}) cm")
                    continue
                img = rgb_now()
                tip = None if img is None else pencil_tip(img, DESK_RIM, p)
                tip = None if tip is None else (tip[0] + TIP_BIAS_X, tip[1])
                if tip is not None and 0.02 < np.hypot(tip[0] - x, tip[1] - y) < 0.12:
                    tx, ty = p[0] + (x - tip[0]), p[1] + (y - tip[1])
                    if aimed:                          # the carried look said "over the middle"
                        bias = bias + (np.array(tip) - (x, y))
                        n = np.hypot(*bias)
                        if n > 0.10:
                            bias *= 0.10 / n
                    self.log(f"[M5] pencil on the rim, tip seen at ({tip[0]:.3f}, {tip[1]:.3f}); "
                             f"moving the hand to ({tx:.3f}, {ty:.3f}), carried-tip correction "
                             f"({bias[0] * 100:+.1f}, {bias[1] * 100:+.1f}) cm")
                else:
                    ox, oy = tries[attempt % len(tries)]
                    tx, ty = tx + ox, ty + oy
                    self.log("[M5] pencil stopped above the holder; lifting and shifting 2 cm")
            else:
                return False
            for _ in range(15):
                move(0., 0., 0., -1)
                if hand()[2] > 0.03:
                    break
            return True

        with ws:
            ws.recv(timeout=10)  # OpenPI sends metadata before the first observation.
            closed = False
            release_steps = 0
            holder, carried = None, False
            retries = 0
            for chunk in range(MAX_CHUNKS):
                deadline = time.monotonic() + 10
                while len(latest) < 3 or min(v[0] for v in latest.values()) < time.monotonic() - 2:
                    if time.monotonic() > deadline:
                        raise TimeoutError("M5 Panda sensor timeout")
                    time.sleep(0.05)
                if chunk == 0:
                    from custom.mission_5.holder import find_holder
                    first = latest["image"][1]
                    rows = np.frombuffer(first.data, dtype=np.uint8).reshape(first.height, first.step)
                    seen = find_holder(rows[:, :first.width * 3].reshape(first.height, first.width, 3))
                    if seen is not None and seen[3] > 0.85 and 0.2 < seen[0] < 0.8 and abs(seen[1]) < 0.45:
                        holder = seen[:2]
                    self.log("[M5] holder " + ("not found" if seen is None else
                             f"at ({seen[0]:.3f}, {seen[1]:.3f}), overlap {seen[3]:.2f}")
                             + ("" if holder else ": placing left to the policy"))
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
                    image = rows[:, :msg.width * 3].reshape(msg.height, msg.width, 3)
                    if msg.height == msg.width:
                        # the server's own first step (openpi resize_with_pad: PIL bilinear to 224), done
                        # here so less goes up a slow line (12/18: 0.1 MB/s, 5-13 s per call)
                        image = np.asarray(PILImage.fromarray(image).resize((224, 224), PILImage.BILINEAR))
                    obs["observation/" + key] = image
                if os.environ.get("M5_DEBUG"):
                    self.log(f"[M5] call {chunk + 1}: hand {np.round(state[:3], 3).tolist()}, "
                             f"finger {state[6]:.4f}, closed {closed}")
                # a call takes 1.6-6 s on this uplink; a stalled one (12/18: 90 s wait, mission ran out of
                # time) is dropped after 25 s and sent again on a new connection
                for link_try in range(4):
                    try:
                        ws.send(msgpack_numpy.packb(obs))
                        reply = ws.recv(timeout=25)
                        break
                    except (ConnectionClosed, TimeoutError, OSError) as exc:
                        if link_try == 3:
                            raise
                        self.log(f"[M5] policy link dropped ({type(exc).__name__}); reconnecting")
                        time.sleep(1.0)
                        try:
                            ws = connect(uri, compression=None, open_timeout=30, ping_interval=None)
                            ws.recv(timeout=10)
                        except (ConnectionClosed, TimeoutError, OSError):
                            pass
                if isinstance(reply, str):
                    raise RuntimeError(reply)
                actions = np.asarray(msgpack_numpy.unpackb(reply)["actions"])
                if actions.shape != (10, 7) or not np.isfinite(actions).all():
                    raise ValueError("Invalid M5 policy response")
                for dx, dy, dz, rx, ry, rz, grip in np.clip(actions[:5], -1, 1):
                    command.publish(Float64MultiArray(data=[dy, -dx, dz, ry, -rx, rz, grip]))
                    time.sleep(0.1)   # wall pacing: sim-time 0.1 s failed 6/6 (12/16)
                    p, approach, finger = hand()
                    if closed and grip >= 0 and finger > 0.006 and p[2] > 0.2:
                        carried = True
                    elif carried and finger < 0.004:
                        self.log("[M5] pencil lost on the way")
                        carried = False
                    if (holder and carried and grip >= 0 and abs(approach[2]) < 0.2 and p[2] > 0.2
                            and np.hypot(holder[0] - p[0], holder[1] - p[1]) < GUIDE_R):
                        # the policy brought the pencil upright to the holder but can let go 5 cm beside a
                        # far one (12/18, 3 of 3): finish over the position seen by the camera
                        if place(*holder):
                            back_off()
                            self.log(f"[M5] released after {chunk + 1} policy calls")
                            if retries < REGRASP and pencil_on_desk():
                                self.log("[M5] the pencil fell beside the holder: picking it up again")
                                retries += 1
                                carried = closed = False
                                break
                            return self.result()
                        carried = closed = False
                        break
                    if closed and grip < 0:
                        release_steps += 1
                        if release_steps >= 10 and finger > 0.03:
                            if not carried:
                                # opened again without a pencil (12/18: counted as placed after 5 calls)
                                self.log("[M5] hand opened without the pencil; back to the start pose")
                                restart_pose()
                                closed, release_steps = False, 0
                                break
                            back_off()
                            self.log(f"[M5] released after {chunk + 1} policy calls")
                            if retries < REGRASP and pencil_on_desk():
                                self.log("[M5] the pencil fell beside the holder: picking it up again")
                                retries += 1
                                carried = closed = False
                                release_steps = 0
                                break
                            return self.result()
                    else:
                        release_steps = 0
                    closed |= grip >= 0
        self.log(f"[M5] stopped at the {MAX_CHUNKS}-call limit (closed={closed}, release steps={release_steps})")
        return self.result()


if __name__ == "__main__":
    raise SystemExit(run_standalone(Mission5))
