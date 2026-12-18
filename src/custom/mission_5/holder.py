"""Where is the pencil holder? One look of the fixed Panda camera -> (x, y, yaw) in the arm base frame.

The holder is the only bluish-grey thing on the desk. Its outline is compared with the outline of a
square box of the holder's size standing on the desk, seen through our own camera (pose and field of
view from custom/robot.yaml); the box position with the best overlap is the answer.
"""
from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
import yaml

HALF, HEIGHT = 0.063, 0.150               # outer half width, height of the holder (m)
CORNER = 0.018                            # rounded vertical edges
DESK_Z = 0.0                         # desk top in the arm base frame


def camera():
    cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "robot.yaml").read_text())
    c = cfg["sensors"]["panda"]["agentview"]
    w, x, y, z = np.asarray(c["quat"], float) / np.linalg.norm(c["quat"])
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    return np.asarray(c["pos"], float), R, float(c["fovy"])


def holder_mask(rgb: np.ndarray) -> np.ndarray:
    """Largest bluish-grey blob (the arm is neutral grey/white/black, the desk is brown)."""
    r, g, b = (rgb[:, :, k].astype(int) for k in range(3))
    m = ((b - r >= 5) & (b - r <= 60) & (b >= g) & (b > 25) & (b < 175)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return np.zeros(m.shape, np.uint8)
    k = 1 + int(st[1:, cv2.CC_STAT_AREA].argmax())
    blob = (lab == k).astype(np.uint8)
    cnt, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = np.zeros_like(blob)
    cv2.fillPoly(out, [cv2.convexHull(np.vstack(cnt))], 1)
    return out


def find_holder(rgb: np.ndarray):
    """-> (x, y, yaw, overlap 0..1) or None."""
    pos, R, fovy = camera()
    H, W = rgb.shape[:2]
    mask = holder_mask(rgb)
    if mask.sum() < 400:
        return None
    S = 4                                                     # sub-pixel outline
    big = cv2.resize(mask, (W * S, H * S), interpolation=cv2.INTER_LINEAR)
    f = 0.5 * H * S / math.tan(math.radians(fovy) / 2)
    a = np.linspace(0, 2 * math.pi, 24, endpoint=False)
    ring = np.c_[np.cos(a), np.sin(a)] * CORNER
    ring += np.sign(np.round(ring, 9) + 1e-12) * (HALF - CORNER)
    box = np.vstack([np.c_[ring, np.full(24, z)] for z in (DESK_Z, DESK_Z + HEIGHT)])

    def outline(x, y, yaw):
        c, s = math.cos(yaw), math.sin(yaw)
        p = np.c_[c * box[:, 0] - s * box[:, 1] + x, s * box[:, 0] + c * box[:, 1] + y, box[:, 2]]
        q = (p - pos) @ R                                     # camera looks along -z, y up
        uv = np.c_[W * S / 2 + f * q[:, 0] / -q[:, 2], H * S / 2 - f * q[:, 1] / -q[:, 2]]
        return cv2.convexHull(np.round(uv).astype(np.int32))

    total = int(big.sum())

    def overlap(v):
        m = np.zeros_like(big)
        cv2.fillPoly(m, [outline(*v)], 1)
        inter = int((m & big).sum())
        return inter / (total + int(m.sum()) - inter)

    vs, us = np.nonzero(mask)
    d = R @ np.array([(us.mean() - W / 2) / (f / S), -(vs.mean() - H / 2) / (f / S), -1.0])
    t = (DESK_Z + HEIGHT / 2 - pos[2]) / d[2]
    best = [pos[0] + t * d[0], pos[1] + t * d[1], 0.0]
    score = overlap(best)
    for step, turn in ((0.03, 0.2), (0.015, 0.1), (0.007, 0.07), (0.003, 0.04), (0.0015, 0.02)):
        moved = True
        while moved:
            moved = False
            for k, dv in ((0, step), (0, -step), (1, step), (1, -step), (2, turn), (2, -turn)):
                v = list(best)
                v[k] += dv
                s = overlap(v)
                if s > score + 1e-6 and abs(v[2]) < 0.6:
                    best, score, moved = v, s, True
    return best[0], best[1], best[2], score


def pencil_mask(rgb: np.ndarray) -> np.ndarray:
    r, g, b = (rgb[:, :, k].astype(int) for k in range(3))
    return ((r > 170) & (g > 110) & (b < 90) & (r - b > 110)).astype(np.uint8)


def pencil_tip(rgb: np.ndarray, z: float, hand=None):
    """Lowest end of the yellow pencil in the agentview image, put on the plane z (base frame).
    Only the yellow blob nearest the hand counts (the light floor at the image edge is yellow too).
    -> (x, y) or None."""
    pos, R, fovy = camera()
    H, W = rgb.shape[:2]
    f = 0.5 * H / math.tan(math.radians(fovy) / 2)
    m = cv2.morphologyEx(pencil_mask(rgb), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return None
    if hand is not None:
        q = (np.asarray(hand, float) - pos) @ R
        hu, hv = W / 2 + f * q[0] / -q[2], H / 2 - f * q[1] / -q[2]
        ys, xs = np.nonzero(m)
        k = lab[ys, xs]
        dist = np.full(n, np.inf)
        np.minimum.at(dist, k, np.hypot(xs - hu, ys - hv))
        dist[0] = np.inf
        keep = np.nonzero(dist < 45)[0]               # the fingers cut the pencil in two blobs
        if len(keep) == 0:
            return None
    else:
        keep = [1 + int(st[1:, cv2.CC_STAT_AREA].argmax())]
    vs, us = np.nonzero(np.isin(lab, keep))
    if len(vs) < 30:
        return None
    k = np.argsort(vs)[-6:]                                  # lowest pixels = the end below the hand
    u, v = float(us[k].mean()), float(vs[k].mean())
    d = R @ np.array([(u - W / 2) / f, -(v - H / 2) / f, -1.0])
    if abs(d[2]) < 1e-6:
        return None
    t = (z - pos[2]) / d[2]
    return float(pos[0] + t * d[0]), float(pos[1] + t * d[1])
