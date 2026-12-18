"""Mission 2 cone colours from the head camera.

The three cone *positions* are fixed (README 4, coordinate table); only the colour order
is random and has to come from the sensor. We project each cone position into the colour
image with our own localisation (TF map -> camera_color_optical_frame) and the camera
intrinsics, then classify the pixels there by hue.

    det = ConeDetector(mission)          # in Mission.__init__ (subscribes the camera)
    order = det.observe()                # {"left": "blue", "middle": "green", "right": "orange"}
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np

from custom.perception.camera import camera_pitch_correction

CONE_SLOTS = {"left": (14.0, 24.8), "middle": (15.5, 24.8), "right": (17.0, 24.8)}
COLORS = ("green", "blue", "orange")
CAMERA_FRAME = "camera_color_optical_frame"


def hue_class(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-pixel colour class (-1 none, 0 green, 1 blue, 2 orange) and saturation."""
    x = rgb.reshape(-1, 3).astype(np.float32) / 255.0
    mx, mn = x.max(1), x.min(1)
    d = mx - mn + 1e-6
    r, g, b = x[:, 0], x[:, 1], x[:, 2]
    h = np.where(mx == r, ((g - b) / d) % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) * 60
    s = d / (mx + 1e-6)
    cls = np.full(len(x), -1)
    ok = (s > 0.35) & (mx > 0.15)
    cls[ok & (h >= 75) & (h < 165)] = 0                     # green
    cls[ok & (h >= 190) & (h < 260)] = 1                    # blue
    cls[ok & ((h >= 8) & (h < 45))] = 2                     # orange
    return cls.reshape(rgb.shape[:2]), s.reshape(rgb.shape[:2])


class ConeDetector:
    def __init__(self, mission, log=None):
        """콘 색 판독에 필요한 영상 구독과 카메라 자세 보정을 준비한다."""
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import CameraInfo, Image
        self.m = mission
        self.log = log or getattr(mission, "log", print)
        self.img = None
        self.K = None
        self.camera_correction = camera_pitch_correction()
        mission.create_subscription(Image, "/camera/color/image_raw", self._on_img, qos_profile_sensor_data)
        mission.create_subscription(CameraInfo, "/camera/camera_info", self._on_info, qos_profile_sensor_data)

    def _on_img(self, msg):
        if msg.encoding not in ("rgb8", "bgr8"):
            return
        a = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, 3)
        self.img = (a[:, :, ::-1] if msg.encoding == "bgr8" else a).copy(), time.monotonic(), msg.header.stamp

    def _on_info(self, msg):
        self.K = np.array(msg.k, float).reshape(3, 3)

    def _camera_pose(self, stamp=None):
        """설정한 하향 각도를 반영한 광학 좌표계의 지도 자세를 반환한다 (stamp: 영상을 찍은 시각)."""
        from rclpy.time import Time
        try:
            t = self.m._tf().lookup_transform("map", CAMERA_FRAME,
                                              Time() if stamp is None else Time.from_msg(stamp)).transform
        except Exception:                                             # noqa: BLE001
            return None
        q = t.rotation
        x, y, z, w = q.x, q.y, q.z, q.w
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                      [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                      [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        return R @ self.camera_correction, np.array([t.translation.x, t.translation.y, t.translation.z])

    def _project(self, p, R, t):
        c = R.T @ (np.asarray(p) - t)
        if c[2] <= 0.1:
            return None
        u = self.K @ (c / c[2])
        return u[0], u[1], c[2]

    def classify_once(self, debug_path: str | None = None, img=None, at_stamp: bool = False):
        """{slot: (colour or None, votes)} from the latest image, or None if not ready.
        at_stamp: use the camera pose of the moment the image was taken."""
        img = img or self.img
        if img is None or self.K is None:
            return None
        pose = self._camera_pose(img[2] if at_stamp else None)
        if pose is None:
            return None
        R, t = pose
        rgb = img[0]
        H, W = rgb.shape[:2]
        cls, _ = hue_class(rgb)
        out = {}
        boxes = {}
        for slot, (cx, cy) in CONE_SLOTS.items():
            pts = [self._project((cx, cy, z), R, t) for z in (0.05, 0.25, 0.45)]
            pts = [p for p in pts if p is not None]
            if not pts:
                out[slot] = (None, np.zeros(3)); continue
            us = [p[0] for p in pts]; vs = [p[1] for p in pts]
            depth = pts[0][2]
            half = max(4, int(0.15 * self.K[0, 0] / depth))         # ~0.15 m half width
            u0, u1 = int(min(us)) - half, int(max(us)) + half
            v0, v1 = int(min(vs)) - half, int(max(vs)) + half
            u0c, u1c, v0c, v1c = max(0, u0), min(W, u1), max(0, v0), min(H, v1)
            if u1c <= u0c or v1c <= v0c:
                out[slot] = (None, np.zeros(3)); continue
            win = cls[v0c:v1c, u0c:u1c]
            votes = np.array([(win == k).sum() for k in range(3)], float)
            colour = COLORS[int(votes.argmax())] if votes.max() >= 15 else None
            out[slot] = (colour, votes)
            boxes[slot] = (u0c, v0c, u1c, v1c)
        if debug_path:
            self._save_debug(rgb, boxes, out, debug_path)
        return out

    def observe(self, timeout: float = 10.0, frames: int = 5, debug_dir: str | None = None):
        """Vote across fresh images and return slots with a distinct, directly observed colour."""
        debug_dir = debug_dir or os.environ.get("HAIC_DEBUG_DIR")
        view = time.monotonic_ns()
        end = time.monotonic() + timeout
        total = {s: np.zeros(3) for s in CONE_SLOTS}
        n = 0
        last_stamp = self.img[1] if self.img is not None else None
        stamp_until = time.monotonic() + 0.5 * timeout      # no pose at the image times: use the latest
        while time.monotonic() < end and n < frames:
            if self.img is not None and self.img[1] != last_stamp:
                img = self.img
                last_stamp = img[1]
                dbg = str(Path(debug_dir) / f"cones_{view}_{n}.png") if debug_dir else None
                # the pose of that instant arrives up to a few 0.1 s after the image. With the latest
                # pose and G1 still swinging out of a turn, one frame read the neighbour's cone
                # (12/18: blue was voted left and middle, G1 stopped one cone off)
                r, wait = None, min(end, time.monotonic() + 0.8)
                while r is None and time.monotonic() < wait:
                    r = self.classify_once(dbg, img, at_stamp=time.monotonic() < stamp_until)
                    if r is None:
                        time.sleep(0.03)
                if r is not None:
                    for s, (_, v) in r.items():
                        total[s] += v
                    n += 1
                    if self._smeared(total):
                        self.log("[cones] one colour in two places, starting over: " + ", ".join(
                            f"{s}: g{int(v[0])} b{int(v[1])} o{int(v[2])}" for s, v in total.items()))
                        total, n = {s: np.zeros(3) for s in CONE_SLOTS}, 0
            time.sleep(0.02)
        if n == 0:
            self.log("[cones] no camera image / camera TF")
            return {}
        # Accept a visible slot on its own. A clipped or occluded neighbour has no vote.
        order = {}
        for slot, votes in total.items():
            runner_up, best = np.argsort(votes)[-2:]
            if votes[best] >= 15 * n and votes[best] >= 2 * votes[runner_up]:
                order[slot] = COLORS[best]
        order = {slot: color for slot, color in order.items() if list(order.values()).count(color) == 1}
        # Two distinct strong readings constrain the permutation. For a clipped
        # third cone, require one frame's worth of supporting pixels and the same hue margin.
        if len(order) == 2:
            remaining_slot, = CONE_SLOTS.keys() - order.keys()
            remaining_color, = set(COLORS) - set(order.values())
            votes = total[remaining_slot]
            runner_up, best = np.argsort(votes)[-2:]
            if COLORS[best] == remaining_color and votes[best] >= 15 and votes[best] >= 2 * votes[runner_up]:
                order[remaining_slot] = remaining_color
        self.log(f"[cones] {n} frames, votes " +
                 ", ".join(f"{s}: g{int(v[0])} b{int(v[1])} o{int(v[2])}" for s, v in total.items()) +
                 f" -> {order}")
        return order

    @staticmethod
    def _smeared(total) -> bool:
        """True if a colour has many votes in two slots: the frames do not line up with the cones."""
        v = np.sort(np.array(list(total.values())), axis=0)          # per colour, over the slots
        return bool(np.any((v[-2] >= 30) & (v[-2] > 0.2 * v[-1])))

    @staticmethod
    def _save_debug(rgb, boxes, out, path):
        try:
            from PIL import Image, ImageDraw
            im = Image.fromarray(rgb)
            dr = ImageDraw.Draw(im)
            for s, (u0, v0, u1, v1) in boxes.items():
                dr.rectangle([u0, v0, u1, v1], outline=(255, 0, 255), width=2)
                dr.text((u0, max(0, v0 - 12)), f"{s}:{out[s][0]}", fill=(255, 0, 255))
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            im.save(path)
        except Exception:                                             # noqa: BLE001
            pass


def slot_of(order: dict, colour: str):
    for s, c in order.items():
        if c == colour:
            return s
    return None


def goal_for(slot: str):
    """Mission 2 success box centre: 0.75 m in front of the cone, towards the door (-y)."""
    cx, cy = CONE_SLOTS[slot]
    return cx, cy - 0.75
