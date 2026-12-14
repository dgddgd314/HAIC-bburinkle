"""Mission 3: find the gap order of the cliff course with the head LiDAR.

12/4 hidden rule: the five gap widths (0.35 / 0.50 / 0.65 / 0.75 / 0.85 m) come in a random
order (entrance -> exit). The geometry is public (README): six 1.15 m walkways across the room,
the first one's south edge at y 19.60, and the gaps between them, so an order fixes every
gap's y band. The bypass beside each gap alternates west / east whatever the width, so gaps at
positions 1, 3, 5 still span the east column (jump) and 2, 4 do not (walk past).

We never read the scenario file (rule 1): the order is fitted to LiDAR points. Points over the
middle of the room (x 7.0-11.5, where every position has a hole) are binned along y into floor
hits (at walkway height) and pit hits (> 0.6 m below it). The pit under the course is one basin
(real sim): a ray through a gap hits its bottom under the NEXT walkways, so a pit hit is binned
where its ray crossed the walkway height, i.e. where it went through the gap. Each of the 120 permutations predicts
which y bins are floor and which are holes; the one that contradicts the fewest points wins.
Blind spots (near the robot, occluded pit bottoms) do not matter much: the widths always sum to
3.10 m, so seeing most of the course pins down the rest.
"""

from __future__ import annotations

import itertools
import math

import numpy as np

GAP_WIDTHS = (0.35, 0.50, 0.65, 0.75, 0.85)   # stock order, entrance -> exit
WALK_WIDTH = 1.15
WALK_Y = (10.75, 20.75)                        # walkable surface, south / north edge
FIT_X = (7.0, 11.5)                            # every position has a hole here (holes: 6.65-13 / 5.5-11.85)
FIT_Y = (WALK_Y[0] + 0.05, WALK_Y[1] - 0.05)
BIN = 0.02                                     # m, y histogram
FLOOR_TOL = 0.20                               # |z - floor| for a floor hit
PIT_DROP = 0.60                                # below floor for a pit hit (pits are 1.5 m deep)
EDGE_MARGIN = 0.04                             # bins this close to a predicted edge are not scored
ORDERS = list(itertools.permutations(GAP_WIDTHS))


def gap_bands(order) -> list[tuple[float, float]]:
    """(y_south, y_north) of each gap, entrance (north) -> exit (south)."""
    bands = []
    north = WALK_Y[1] - WALK_WIDTH
    for w in order:
        bands.append((north - w, north))
        north = north - w - WALK_WIDTH
    return bands


_CENTERS = np.arange(FIT_Y[0], FIT_Y[1], BIN) + 0.5 * BIN
# Each cloud carries its own small y offset (localizer jitter, cloud/TF timing: -0.15..+0.10 m seen
# in the real sim), so every order is scored with the best shift per cloud.
SHIFT_MAX = 0.24
SHIFTS = np.arange(-SHIFT_MAX, SHIFT_MAX + 1e-9, BIN)
CAP = 20.0                                     # evidence per bin (one dense bin must not dominate)
BAD_CLOUD = 0.10                               # a cloud no order explains better than this: dropped


def _masks(order, shift=0.0):
    """(inside a hole, well clear of every edge) per bin, the course shifted by `shift` in y."""
    hole = np.zeros(_CENTERS.shape, bool)
    clear = np.ones(_CENTERS.shape, bool)
    for s, n in gap_bands(order):
        s, n = s + shift, n + shift
        hole |= (_CENTERS > s) & (_CENTERS < n)
        clear &= (np.abs(_CENTERS - s) > EDGE_MARGIN) & (np.abs(_CENTERS - n) > EDGE_MARGIN)
    return hole, clear


_MASKS = [_masks(o) for o in ORDERS]
_HOLE = np.zeros((len(ORDERS), len(SHIFTS), len(_CENTERS)), np.float32)   # hole & clear
_WALK = np.zeros_like(_HOLE)                                             # walkway & clear
for _i, _o in enumerate(ORDERS):
    for _k, _d in enumerate(SHIFTS):
        _h, _c = _masks(_o, _d)
        _HOLE[_i, _k] = _h & _c
        _WALK[_i, _k] = ~_h & _c


class GapFinder:
    """Accumulates map-frame points (one histogram per cloud) and fits the gap order."""

    def __init__(self) -> None:
        self.floor = np.zeros(_CENTERS.shape)      # totals, for coverage()
        self.pit = np.zeros(_CENTERS.shape)
        self.clouds = []                           # [(floor hist, pit hist)] of the kept clouds
        self.n_clouds = 0
        self.n_dropped = 0

    def add(self, pts_map: np.ndarray, origin=None) -> bool:
        """pts_map: (N, 3) points in the map (= world) frame; origin: the sensor position (map).
        False if the cloud was dropped (too few points, or inconsistent with every order)."""
        room = ((pts_map[:, 0] > 5.6) & (pts_map[:, 0] < 12.9)
                & (pts_map[:, 1] > WALK_Y[0]) & (pts_map[:, 1] < WALK_Y[1]))
        p = pts_map[room]
        if len(p) < 20:
            return False
        z = p[:, 2]
        # walkway height: the strongest level in the upper part (map z may carry a small offset)
        hist, edges = np.histogram(z, bins=np.arange(z.min() - 0.05, z.max() + 0.1, 0.05))
        # the head LiDAR is ~1.3 m above the walkways and ~2.8 m above the pit bottom
        top = edges[:-1] > (origin[2] - 2.0 if origin is not None else np.median(z) - 0.3)
        fz = float(edges[np.argmax(np.where(top, hist, -1))] + 0.025)
        fl = p[np.abs(z - fz) < FLOOR_TOL]
        pit = p[z < fz - PIT_DROP]
        if origin is not None and len(pit):
            o = np.asarray(origin, float)
            s = (o[2] - fz) / np.maximum(o[2] - pit[:, 2], 1e-6)   # ray fraction at walkway height
            pit = o + s[:, None] * (pit - o)
        hs = []
        for pts in (fl, pit):
            pts = pts[(pts[:, 0] > FIT_X[0]) & (pts[:, 0] < FIT_X[1])
                      & (pts[:, 1] > FIT_Y[0]) & (pts[:, 1] < FIT_Y[1])]
            idx = ((pts[:, 1] - FIT_Y[0]) / BIN).astype(int).clip(0, len(_CENTERS) - 1)
            hs.append(np.bincount(idx, minlength=len(_CENTERS)).astype(float))
        f, q = hs
        n = np.minimum(f, CAP).sum() + np.minimum(q, CAP).sum()
        if n < 50 or self._cloud_costs(f, q).min() > BAD_CLOUD * n:
            self.n_dropped += 1
            return False
        self.clouds.append((f, q))
        self.floor += f
        self.pit += q
        self.n_clouds += 1
        return True

    @staticmethod
    def _cloud_costs(f, q):
        """(orders, shifts) contradicting evidence of one cloud."""
        return _HOLE @ np.minimum(f, CAP).astype(np.float32) + _WALK @ np.minimum(q, CAP).astype(np.float32)

    def fit(self, *, focus_gap=None):
        """(best order, its cost, runner-up cost, points used). Cost = contradicting points
        (floor hits inside a predicted hole + pit hits on a predicted walkway), summed over the
        clouds, each at its own best y shift. With focus_gap, compare against the best order
        that gives that gap a different width."""
        total = np.zeros(len(ORDERS))
        n = 0.0
        for f, q in self.clouds:
            total += self._cloud_costs(f, q).min(axis=1)
            n += np.minimum(f, CAP).sum() + np.minimum(q, CAP).sum()
        order = np.argsort(total)
        best, second = int(order[0]), int(order[1])
        if focus_gap is not None:
            width = ORDERS[best][focus_gap]
            second = next(int(i) for i in order[1:] if ORDERS[i][focus_gap] != width)
        return ORDERS[best], float(total[best]), float(total[second]), float(n)

    def coverage(self) -> str:
        """Debug: y ranges with floor hits ('-') and pit hits ('#'), 10 cm per char, north first."""
        chars = []
        for k in range(len(_CENTERS) - 1, -1, -5):
            sl = slice(max(0, k - 4), k + 1)
            fl, pt = self.floor[sl].sum(), self.pit[sl].sum()
            chars.append("#" if pt > fl and pt > 0 else "-" if fl > 0 else ".")
        return "".join(chars)


def cloud_to_map(xyz: np.ndarray, transform) -> np.ndarray:
    """Points in the sensor frame -> map frame with a geometry_msgs Transform."""
    t, q = transform.translation, transform.rotation
    x, y, z, w = q.x, q.y, q.z, q.w
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    return xyz @ R.T + np.array([t.x, t.y, t.z])


def cloud_xyz(msg) -> np.ndarray:
    off = {f.name: f.offset for f in msg.fields}
    raw = np.frombuffer(bytes(msg.data), dtype=np.uint8).reshape(-1, msg.point_step)
    cols = [raw[:, off[k]:off[k] + 4].copy().view("<f4").reshape(-1) for k in ("x", "y", "z")]
    p = np.stack(cols, axis=1).astype(np.float64)
    p = p[np.isfinite(p).all(axis=1)]
    return p[np.linalg.norm(p, axis=1) > 0.3]


def jump_bias(width: float) -> float:
    """Extra jump length per gap width (tuned on the stock course with the IMU-synced runner:
    0.35 -> 0.40, 0.65 -> 0.17, 0.85 -> 0.10), linear in between."""
    xs, ys = (0.35, 0.65, 0.85), (0.40, 0.17, 0.10)
    return float(np.interp(width, xs, ys))


def describe(order) -> str:
    return " | ".join(f"{w:.2f}" for w in order)


def _selftest():
    """Synthetic check: noisy floor / pit points of a random order, a blind zone under the robot,
    4 clouds each shifted by up to +-0.18 m in y."""
    rng = np.random.default_rng(0)
    ok = 0
    for trial in range(200):
        true = ORDERS[rng.integers(len(ORDERS))]
        ys = rng.uniform(WALK_Y[0], WALK_Y[1], 4000)
        ys = ys[(ys < 19.9) | (ys > 20.4)]          # blind zone under the robot (entrance walkway)
        xs = rng.uniform(FIT_X[0], FIT_X[1], len(ys))
        hole = np.zeros(len(ys), bool)
        for s, n in gap_bands(true):
            hole |= (ys > s) & (ys < n)
        keep = rng.uniform(size=len(ys)) < np.where(hole, 0.3, 1.0)   # pits partly occluded
        z = np.where(hole, -1.5, 0.0) + rng.normal(0, 0.03, len(ys)) + 0.07
        g = GapFinder()
        pts = np.stack([xs, ys, z], 1)[keep]
        for part in np.array_split(rng.permutation(len(pts)), 4):    # 4 clouds, each shifted
            c = pts[part].copy()
            c[:, 1] += rng.uniform(-0.18, 0.18)
            g.add(c)
        best, c0, c1, _ = g.fit()
        ok += best == true
    print(f"selftest {ok}/200")
    return ok == 200


if __name__ == "__main__":
    raise SystemExit(0 if _selftest() else 1)
