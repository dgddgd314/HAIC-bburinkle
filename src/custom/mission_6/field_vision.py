"""미션 6 깊이 카메라 인식: 공(경기장·골 안)과 골키퍼 위치.

깊이 영상(32FC1, 컬러와 같은 광학 좌표계)을 우리 위치 추정 TF(map -> 카메라)로 world 점으로 바꾼 뒤
  공  : 바닥에서 5~24 cm 높이로 튀어나온 점 덩어리(반지름 0.11 m). 바닥의 흰 고리는 높이가 없어 걸러짐.
  골키퍼: 골라인 앞 y 2.2~3.0, 높이 0.5~1.4 m 점들의 x 중앙값.
"""
from __future__ import annotations

import math
import threading
import time

import numpy as np

from custom.perception.camera import camera_pitch_correction

CAMERA_FRAME = "camera_color_optical_frame"
FIELD = (5.75, 12.75, 3.0, 10.25)          # 공을 찾는 경기장 범위(벽 밑동 제외), world x0 x1 y0 y1
GOAL_BOX = (6.85, 11.65, 0.70, 2.10)       # 골 안 전체(그물·기둥은 구 맞춤 오차로 걸러짐)
BALL_R = 0.11


class FieldVision:
    def __init__(self, mission, step: int = 2):
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import CameraInfo, Image
        self.m = mission
        self.camera_correction = camera_pitch_correction()
        self.step = step
        self.lock = threading.Lock()
        self.depth = None                    # (array, sim stamp, wall time)
        self.K = None
        mission.create_subscription(Image, "/camera/depth/image_raw", self._on_depth, qos_profile_sensor_data)
        mission.create_subscription(CameraInfo, "/camera/camera_info", self._on_info, qos_profile_sensor_data)

    def _on_depth(self, msg):
        if msg.encoding != "32FC1":
            return
        a = np.frombuffer(msg.data, np.float32).reshape(msg.height, msg.width)
        with self.lock:
            self.depth = (a.copy(), msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9, time.monotonic())

    def _on_info(self, msg):
        self.K = np.array(msg.k, float).reshape(3, 3)

    def _camera(self, stamp=None):
        """map -> 카메라. stamp(sim s)가 있으면 그 영상을 찍은 시각의 자세(움직이는 중에도 맞게)."""
        from rclpy.duration import Duration
        from rclpy.time import Time
        buf = self.m._tf()
        t = None
        if stamp is not None:
            try:
                t = buf.lookup_transform("map", CAMERA_FRAME, Time(nanoseconds=int(stamp * 1e9)),
                                         timeout=Duration(seconds=0.3)).transform
            except Exception:                                         # noqa: BLE001
                t = None
        if t is None:
            try:
                t = buf.lookup_transform("map", CAMERA_FRAME, Time()).transform
            except Exception:                                         # noqa: BLE001
                return None
        q = t.rotation
        x, y, z, w = q.x, q.y, q.z, q.w
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                      [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                      [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        return R @ self.camera_correction, np.array([t.translation.x, t.translation.y, t.translation.z])

    def points(self, newer_than: float = 0.0, timeout: float = 2.0):
        """(world 점 N x 3, 카메라 위치, sim 시각) — newer_than(wall) 이후 받은 깊이 영상."""
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            with self.lock:
                d = self.depth
            if d is not None and d[2] > newer_than and self.K is not None:
                img, stamp, _ = d
                cam = self._camera(stamp)
                if cam is None:
                    return None
                s = self.step
                z = img[::s, ::s]
                v, u = np.mgrid[0:img.shape[0]:s, 0:img.shape[1]:s]
                ok = np.isfinite(z) & (z > 0.2) & (z < 9.0)
                z, u, v = z[ok], u[ok], v[ok]
                K = self.K
                c = np.stack(((u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z), 1)
                R, t = self._level(c, *cam)
                return c @ R.T + t, t, stamp
            time.sleep(0.01)
        return None

    @staticmethod
    def _level(c, R0, t0, iters: int = 60):
        """바닥 평면(RANSAC)으로 카메라 기울기·높이 보정. TF의 roll/pitch는 몇 도 틀려 바닥이 기울어 보인다.
        yaw와 x, y는 TF 그대로."""
        if len(c) < 3:
            return R0, t0
        up_c = R0.T @ np.array([0.0, 0.0, 1.0])                 # TF가 말하는 위쪽(카메라 좌표)
        rng = np.random.default_rng(1)
        sub = c[rng.choice(len(c), min(len(c), 3000), replace=False)]
        best, best_n = None, 0
        for _ in range(iters):
            a, b, d = sub[rng.choice(len(sub), 3, replace=False)]
            n = np.cross(b - a, d - a)
            if np.linalg.norm(n) < 1e-6:
                continue
            n /= np.linalg.norm(n)
            if n @ up_c < 0:
                n = -n
            if n @ up_c < math.cos(math.radians(15)):           # 바닥 후보만(벽 제외)
                continue
            h = -(n @ a)                                         # 카메라 높이
            if not 0.8 < h < 1.6:
                continue
            k = (np.abs(sub @ n + h) < 0.02).sum()
            if k > best_n:
                best, best_n = (n, h), k
        if best is None or best_n < 200:
            return R0, t0
        n, h = best
        inl = sub[np.abs(sub @ n + h) < 0.02]                    # 최소제곱 다듬기
        A = np.column_stack((inl, np.ones(len(inl))))
        _, _, vt = np.linalg.svd(A, full_matrices=False)
        n, h = vt[-1, :3], vt[-1, 3]
        s_ = np.linalg.norm(n); n, h = n / s_, h / s_
        if n @ up_c < 0:
            n, h = -n, -h
        # R0 n -> z 로 돌리는 최소 회전
        nw = R0 @ n
        ax = np.cross(nw, [0.0, 0.0, 1.0]); sn = np.linalg.norm(ax); cs = nw[2]
        if sn > 1e-9:
            ax /= sn
            Kx = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
            Q = np.eye(3) + sn * Kx + (1 - cs) * Kx @ Kx
        else:
            Q = np.eye(3)
        return Q @ R0, np.array([t0[0], t0[1], h])

    @staticmethod
    def _ball_in(p, cam, box, min_pts, structure=True):
        """box 안 공 후보 -> ((x, y), 점 수) 또는 None. 반지름 0.11 m 구(중심 높이 0.11)에 맞춰 중심을 구하고,
        맞춤 오차가 크면(평평한 그물·벽) 버린다. 화면 가장자리에 잘린 공도 중심이 쏠리지 않는다."""
        x0, x1, y0, y1 = box
        m = ((p[:, 2] > 0.04) & (p[:, 2] < 0.25) & (p[:, 0] > x0) & (p[:, 0] < x1)
             & (p[:, 1] > y0) & (p[:, 1] < y1))
        q = p[m]
        if len(q) < min_pts:
            return None
        # 가장 빽빽한 덩어리 하나만 본다(여러 덩어리를 시험하면 경기장·골 안 잡동사니가 구에 맞아 오인식: 12/10 시험)
        sub = q if len(q) <= 400 else q[np.random.default_rng(0).choice(len(q), 400, replace=False)]
        d2 = ((sub[:, None, :2] - sub[None, :, :2]) ** 2).sum(-1)
        seed = sub[(d2 < 0.15 ** 2).sum(1).argmax(), :2]
        return FieldVision._fit(p, cam, q[((q[:, :2] - seed) ** 2).sum(1) < 0.2 ** 2], min_pts, structure)

    @staticmethod
    def _fit(p, cam, c, min_pts, structure):
        """덩어리 c에 반지름 0.11 m 구(중심 높이 0.11)를 맞춘다. 공이 아니면 None."""
        if len(c) < min_pts:
            return None
        # 구 맞춤(가우스-뉴턴): 중심 (cx, cy, 0.11), 반지름 0.11
        away = c[:, :2].mean(0) - cam[:2]
        ctr = c[:, :2].mean(0) + 0.06 * away / max(np.linalg.norm(away), 1e-6)
        for _ in range(15):
            dv = c - np.array([ctr[0], ctr[1], BALL_R])
            dist = np.linalg.norm(dv, axis=1) + 1e-9
            r = dist - BALL_R
            J = -dv[:, :2] / dist[:, None]
            step = np.linalg.lstsq(J, -r, rcond=None)[0]
            ctr = ctr + np.clip(step, -0.1, 0.1)
            if np.abs(step).max() < 1e-4:
                break
        rms = float(np.sqrt(np.mean((np.linalg.norm(c - np.array([ctr[0], ctr[1], BALL_R]), axis=1) - BALL_R) ** 2)))
        if rms > 0.02 or np.linalg.norm(c[:, :2].mean(0) - ctr) > 0.12 or c[:, 2].max() < 0.13:
            return None
        if structure:
            # 벽·기둥 밑동 제외: 공 바로 위 0.3-1.0 m에 점이 있으면 공이 아니다
            near = np.hypot(p[:, 0] - ctr[0], p[:, 1] - ctr[1]) < 0.25
            if (near & (p[:, 2] > 0.3) & (p[:, 2] < 1.0)).sum() > 5:
                return None
        return (float(ctr[0]), float(ctr[1])), len(c)

    def ball(self, frames: int = 3, box=FIELD, min_pts: int = 8, newer_than: float = 0.0):
        """경기장(기본) 또는 box 안 공 중심 (x, y) — 여러 장의 중앙값. 못 찾으면 None.
        newer_than(monotonic s): 이 시각 뒤에 들어온 영상만(같은 영상을 두 번 쓰지 않게)."""
        found, t = [], newer_than
        for _ in range(frames):
            r = self.points(newer_than=t)
            if r is None:
                break
            t = time.monotonic()
            p, cam, _ = r
            # 골 안은 그물 뒷면이 공 바로 뒤에 있어 구조물 조건을 쓰지 않는다(기둥은 box 여유로 제외)
            b = self._ball_in(p, cam, box, min_pts, structure=box is FIELD)
            if b is not None:
                found.append(b[0])
        if not found:
            return None
        return tuple(np.median(np.array(found), 0))

    def keeper(self, newer_than: float = 0.0):
        """(sim 시각, 골키퍼 중심 x) 또는 None."""
        r = self.points(newer_than=newer_than)
        if r is None:
            return None
        p, _, stamp = r
        m = (p[:, 1] > 2.2) & (p[:, 1] < 3.0) & (p[:, 2] > 0.5) & (p[:, 2] < 1.4) & (p[:, 0] > 6.4) & (p[:, 0] < 12.1)
        if m.sum() < 15:
            return None
        xs = p[m, 0]
        lo, hi = np.percentile(xs, 5), np.percentile(xs, 95)
        if not 0.45 <= hi - lo <= 0.9:      # 골키퍼(폭 0.7)가 화면 끝에 잘리거나 다른 것과 섞이면 버린다
            return None
        return stamp, 0.5 * (lo + hi)
