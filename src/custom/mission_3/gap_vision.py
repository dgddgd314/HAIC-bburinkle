"""Measure the middle opening on the eastern lane with the G1 depth camera."""
from itertools import permutations

import numpy as np


def middle_gap_candidates():
    """공개된 다섯 폭과 발판 폭으로 가능한 세 번째 틈의 양쪽 경계를 구한다."""
    bands = set()
    for first, second, third in permutations((0.35, 0.50, 0.65, 0.75, 0.85), 3):
        north = round(19.60 - first - second - 2 * 1.15, 2)
        bands.add((round(north - third, 2), north))
    return sorted(bands)


MIDDLE_GAPS = middle_gap_candidates()


def measure_middle_gap(depth, intrinsics, rotation, translation):
    """지도상의 바닥 예상 깊이와 관측 깊이를 비교해 틈의 남쪽·북쪽 경계를 고른다."""
    ys = np.arange(14.70, 16.85, 0.02)
    x, y = np.meshgrid(np.linspace(11.86, 12.63, 20), ys)
    floor = np.stack((x, y, np.zeros_like(x)), axis=-1)
    camera = (floor - translation) @ rotation
    projected = camera @ np.reshape(intrinsics, (3, 3)).T
    uv = np.rint(projected[..., :2] / np.maximum(projected[..., 2:], 1e-6)).astype(int)
    u, v = uv[..., 0], uv[..., 1]
    visible = ((camera[..., 2] > 0) & (u >= 0) & (u < depth.shape[1])
               & (v >= 0) & (v < depth.shape[0]))
    delta = np.full(x.shape, np.nan)
    measured = depth[v[visible], u[visible]]
    delta[visible] = np.where(measured > 0, measured - camera[..., 2][visible], np.nan)
    height = -delta * translation[2] / np.maximum(camera[..., 2], 1e-6)
    floor_hits = np.sum(np.abs(height) < 0.07, axis=1) >= 5
    pit_hits = np.sum(height < -0.10, axis=1) >= 5
    known = floor_hits ^ pit_hits
    if pit_hits.sum() < 7 or known.sum() < len(ys) // 2:
        return None
    scores = []
    for south, north in MIDDLE_GAPS:
        if not (np.any(floor_hits & (ys < south)) and np.any(floor_hits & (ys > north))):
            continue
        predicted = (ys > south) & (ys < north)
        mismatch = np.count_nonzero(known & (predicted != pit_hits))
        scores.append((mismatch, south, north))
    if not scores:
        return None
    errors, south, north = min(scores)
    if errors > 0.15 * known.sum():
        return None
    # Jump across the whole plausible opening when adjacent widths fit the frame.
    plausible = [(lo, hi) for loss, lo, hi in scores if loss <= errors + 1]
    south = min(lo for lo, _ in plausible)
    north = max(hi for _, hi in plausible)
    if north - south > 0.90:
        return None
    return south, north
