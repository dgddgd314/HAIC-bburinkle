"""Grid path planning + path following for G1 on the structural map.

    from custom.navigation.nav import Navigator
    nav = Navigator(mission)                 # mission: a mission_api.Mission
    ok = nav.go_to(x, y, tol=0.2)            # plans, walks, stops; True when within tol

Planning: A* on architecture_nav_safe (0.25 m margin) at 10 cm, 8-connected, plus a cost
for walking near walls (clearance_m), then line-of-sight shortcutting.
Following: turn toward a lookahead point, walk forward when roughly facing it.
"""
from __future__ import annotations

import heapq
import math
import time
from pathlib import Path

import numpy as np

from custom.navigation.walk_cmd import MIN_MOVE, send as send_cmd

MAP_DIR = Path(__file__).resolve().parents[1] / "maps_structural"
RES0, OX, OY = 0.02, 5.0, -0.5            # source grid: 2 cm, lower-left world (5.0, -0.5)


class GridMap:
    def __init__(self, cell: float = 0.10, extra_margin: float = 0.0):
        safe = np.load(MAP_DIR / "architecture_nav_safe.npy")
        clear = np.load(MAP_DIR / "clearance_m.npy")
        k = int(round(cell / RES0))
        h, w = safe.shape[0] // k, safe.shape[1] // k
        blk = (safe[:h * k, :w * k] != 0).reshape(h, k, w, k).any(axis=(1, 3))
        cl = clear[:h * k, :w * k].reshape(h, k, w, k).min(axis=(1, 3))
        if extra_margin > 0:
            blk |= cl < 0.25 + extra_margin
        self.blocked, self.clear, self.cell = blk, cl, cell

    def to_cell(self, x: float, y: float) -> tuple[int, int]:
        return int((y - OY) // self.cell), int((x - OX) // self.cell)

    def to_world(self, r: int, c: int) -> tuple[float, float]:
        return OX + (c + 0.5) * self.cell, OY + (r + 0.5) * self.cell

    def inside(self, r, c) -> bool:
        return 0 <= r < self.blocked.shape[0] and 0 <= c < self.blocked.shape[1]

    def free(self, r, c) -> bool:
        return self.inside(r, c) and not self.blocked[r, c]

    def nearest_free(self, r, c, max_cells: int = 15):
        if self.free(r, c):
            return r, c
        best = None
        for d in range(1, max_cells + 1):
            for dr in range(-d, d + 1):
                for dc in range(-d, d + 1):
                    if max(abs(dr), abs(dc)) == d and self.free(r + dr, c + dc):
                        dist = math.hypot(dr, dc)
                        if best is None or dist < best[0]:
                            best = (dist, r + dr, c + dc)
            if best:
                return best[1], best[2]
        return None

    def plan(self, start_xy, goal_xy, wall_weight: float = 0.6):
        """World waypoints from start to goal, or None."""
        s = self.nearest_free(*self.to_cell(*start_xy))
        g = self.nearest_free(*self.to_cell(*goal_xy))
        if s is None or g is None:
            return None
        nbr = [(dr, dc, math.hypot(dr, dc)) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if dr or dc]
        # stepping costs more where clearance is small (prefer the middle of corridors/doors)
        pen = 1.0 + wall_weight * np.clip(1.0 - self.clear / 1.0, 0, 1)
        dist = {s: 0.0}
        prev = {}
        pq = [(0.0, s)]
        while pq:
            f, cur = heapq.heappop(pq)
            if cur == g:
                break
            d0 = dist[cur]
            if f - math.hypot(cur[0] - g[0], cur[1] - g[1]) > d0 + 1e-9:
                continue
            for dr, dc, step in nbr:
                n = (cur[0] + dr, cur[1] + dc)
                if not self.free(*n):
                    continue
                if dr and dc and not (self.free(cur[0] + dr, cur[1]) and self.free(cur[0], cur[1] + dc)):
                    continue                              # no corner cutting
                nd = d0 + step * pen[n]
                if nd < dist.get(n, math.inf):
                    dist[n], prev[n] = nd, cur
                    heapq.heappush(pq, (nd + math.hypot(n[0] - g[0], n[1] - g[1]), n))
        if g not in dist:
            return None
        cells = [g]
        while cells[-1] != s:
            cells.append(prev[cells[-1]])
        cells.reverse()
        cells = self._shortcut(cells)
        pts = [self.to_world(*c) for c in cells]
        pts[-1] = tuple(goal_xy) if self.free(*self.to_cell(*goal_xy)) else pts[-1]
        return pts

    def _line_free(self, a, b, min_clear: float = 0.4) -> bool:
        """Straight segment stays on free cells and keeps min_clear from walls
        (relaxed to the endpoints' own clearance when they are closer than that)."""
        need = min(min_clear, self.clear[a] - 1e-3, self.clear[b] - 1e-3)
        n = int(max(abs(b[0] - a[0]), abs(b[1] - a[1])) * 2) + 1
        for t in np.linspace(0, 1, n + 1):
            r, c = a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t
            for rr, cc in ((math.floor(r), math.floor(c)), (math.ceil(r), math.ceil(c))):
                if not self.free(rr, cc) or self.clear[rr, cc] < need:
                    return False
        return True

    def _shortcut(self, cells):
        out, i = [cells[0]], 0
        while i < len(cells) - 1:
            j = len(cells) - 1
            while j > i + 1 and not self._line_free(cells[i], cells[j]):
                j -= 1
            out.append(cells[j])
            i = j
        return out


class Navigator:
    """Walks a mission's G1 along planned paths using self.pose() and self.cmd_vel()."""

    # braking: the walking wrapper ramps the command down (~2.4 m/s^2 real with the fast policy) and
    # the robot lags behind it, so plan with a softer deceleration
    DECEL = 0.8                              # m/s^2 (1.4 overshot a cone box by 0.21 m at 1.8 m/s)
    NEAR = 0.7                               # m: closer than this, move holonomically (no turning)
    W_ICP = 0.9                              # rad/s: 1.2-1.6 made the ICP localizer lose lock (cone room)

    def __init__(self, mission, grid: GridMap | None = None, *, v_max: float = 0.5,
                 w_max: float = 0.7, lookahead: float = 0.6, log=None):
        self.m = mission
        self.grid = grid or GridMap()
        self.v_max, self.w_max = v_max, w_max
        # look further ahead when walking fast (fewer zig-zags on the path)
        self.look = max(lookahead, 0.45 * v_max)
        self.log = log or getattr(mission, "log", print)
        self._status = None                 # last /localization/status JSON (our localizer node)
        from std_msgs.msg import String
        mission.create_subscription(String, "/localization/status", self._on_status, 10)

    def _on_status(self, msg):
        import json
        try:
            self._status = (time.monotonic(), json.loads(msg.data))
        except ValueError:
            pass

    def wait_localized(self, timeout: float = 20.0) -> bool:
        """Block until /localization/status says ok and not searching (e.g. right after
        a respawn the TF can still hold the pre-teleport pose for a moment)."""
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            st = self._status
            if st is not None and time.monotonic() - st[0] < 1.0:
                s = st[1]
                if s.get("ok") and not s.get("searching"):
                    return True
            self.m.stop()
            time.sleep(0.1)
        self.log("[nav] localization not ready, continuing anyway")
        return False

    def fresh(self, max_age: float = 1.0) -> bool:
        """Our localizer published a status within max_age s (wall). It runs once per LiDAR scan,
        after the odometry: a stale status means the pose is frozen (12/7: the scan pipeline stalled
        in the corridor and G1 walked on blind for 100 s with the same pose)."""
        st = self._status
        return st is not None and time.monotonic() - st[0] < max_age

    def _wait_fresh(self, what: str, deadline: float, abort=None) -> bool:
        """Stop until the pose updates again. False if the deadline passed meanwhile."""
        t0 = time.monotonic()
        self.log(f"[nav] {what}: pose not updating, stopped")
        while not self.fresh():
            self.m.stop()
            if time.monotonic() > deadline or (abort is not None and abort()):
                return False
            time.sleep(0.05)
        self.log(f"[nav] {what}: pose updating again after {time.monotonic() - t0:.1f} s")
        return True

    def pose(self, wait: float = 2.0):
        end = time.monotonic() + wait
        while time.monotonic() < end:
            p = self.m.pose(timeout=0.2)
            if p is not None:
                return p
            time.sleep(0.05)
        return None

    def go_to(self, x: float, y: float, tol: float = 0.2, timeout: float = 120.0,
              final_yaw: float | None = None, then=(), abort=None, log_every: float = 0.0) -> bool:
        """then: extra waypoints walked straight after (x, y) without stopping there;
        abort: callable, True -> stop and return False (e.g. G1 respawned)."""
        self.wait_localized()
        p = self.pose(5.0)
        if p is None:
            self.log("[nav] no pose (map -> pelvis TF missing)")
            return False
        path = self.grid.plan((p[0], p[1]), (x, y))
        if path is None:
            self.log(f"[nav] no path from ({p[0]:.2f}, {p[1]:.2f}) to ({x:.2f}, {y:.2f})")
            return False
        path = list(path) + [tuple(w) for w in then]
        self.log(f"[nav] path {len(path)} pts: " + " -> ".join(f"({a:.1f},{b:.1f})" for a, b in path))
        ok = self.follow(path, tol, timeout, abort, log_every)
        if ok and final_yaw is not None:
            ok = self.turn_to(final_yaw)
        return ok

    def follow(self, path, tol: float, timeout: float, abort=None, log_every: float = 0.0) -> bool:
        deadline = time.monotonic() + timeout
        seg = 0
        gx, gy = path[-1]
        lost_since = None
        t_log = time.monotonic()
        try:
            while time.monotonic() < deadline:
                if abort is not None and abort():
                    return False
                if self._status is not None and not self.fresh():
                    if not self._wait_fresh("follow", deadline, abort):
                        break
                    continue
                p = self.m.pose(timeout=0.2)
                if p is None:
                    self.m.stop()
                    lost_since = lost_since or time.monotonic()
                    if time.monotonic() - lost_since > 5.0:
                        self.log("[nav] pose lost for 5 s")
                        return False
                    continue
                lost_since = None
                x, y, yaw = p
                if log_every and time.monotonic() - t_log >= log_every:
                    t_log = time.monotonic()
                    self.log(f"[nav]   at ({x:.2f}, {y:.2f}, {math.degrees(yaw):.0f} deg)")
                dg = math.hypot(gx - x, gy - y)
                if dg < tol:
                    return True
                if dg < self.NEAR:
                    # short correction (e.g. after an overshoot): walk there in the body frame
                    # instead of spinning round, keep the current heading
                    c, s = math.cos(yaw), math.sin(yaw)
                    bx, by = c * (gx - x) + s * (gy - y), -s * (gx - x) + c * (gy - y)
                    sp = max(MIN_MOVE[0], min(0.6, 1.2 * dg))   # below MIN_MOVE the policy stands
                    vx, vy = bx / dg * sp, by / dg * sp
                    k = max(-vx / 0.4, abs(vy) / 0.35, 1.0)      # backwards <= 0.4, sideways <= 0.35
                    send_cmd(self.m, vx / k, vy / k, 0.0)
                    time.sleep(0.05)
                    continue
                # advance along the path: lookahead point on the remaining polyline
                while seg < len(path) - 2 and math.hypot(path[seg + 1][0] - x, path[seg + 1][1] - y) < self.look:
                    seg += 1
                tx, ty = self._lookahead(path, seg, x, y)
                heading = math.atan2(ty - y, tx - x)
                err = math.atan2(math.sin(heading - yaw), math.cos(heading - yaw))
                w_lim = min(self.w_max, self.W_ICP)
                wz = max(-w_lim, min(w_lim, 1.5 * err))
                # forward speed: slow when facing away or close to the goal
                v_stop = math.sqrt(2.0 * self.DECEL * max(0.0, dg - 0.5 * tol))
                # reach the holonomic last stretch (NEAR) at ~0.5 m/s: arriving faster, the policy
                # walks on a step or two after the stop (mission 2 stopped 0.1-0.2 m past the goal)
                v_stop = min(v_stop, 0.5 + 1.2 * max(0.0, dg - self.NEAR))
                v = min(self.v_max, v_stop, 0.5 + dg) * max(0.0, math.cos(err)) ** 3
                # sharp corner ahead (> ~57 deg): arrive at it at ~0.5 m/s, or G1 swings wide
                if seg + 2 < len(path):
                    (ax, ay), (bx_, by_), (cx, cy) = path[seg], path[seg + 1], path[seg + 2]
                    turn = abs(math.atan2(math.sin(math.atan2(cy - by_, cx - bx_) - math.atan2(by_ - ay, bx_ - ax)),
                                          math.cos(math.atan2(cy - by_, cx - bx_) - math.atan2(by_ - ay, bx_ - ax))))
                    if turn > 1.0:
                        v = min(v, 0.5 + 0.8 * max(0.0, math.hypot(bx_ - x, by_ - y) - self.look))
                v = max(v, MIN_MOVE[0]) if abs(err) < 0.35 else (0.0 if abs(err) > 0.8 else v)
                # small lateral correction near the goal (G1 can strafe)
                vy = 0.0
                if dg < 0.6:
                    ly = -math.sin(yaw) * (gx - x) + math.cos(yaw) * (gy - y)
                    vy = max(-0.2, min(0.2, 0.8 * ly))
                send_cmd(self.m, v, vy, wz)
                time.sleep(0.05)
            self.log("[nav] timeout")
            return False
        finally:
            self.m.stop()

    def _lookahead(self, path, seg, x, y):
        for i in range(seg, len(path) - 1):
            ax, ay = path[i]
            bx, by = path[i + 1]
            dx, dy = bx - ax, by - ay
            L2 = dx * dx + dy * dy
            if L2 < 1e-9:
                continue
            # farthest point on this segment within the lookahead circle
            fx, fy = ax - x, ay - y
            b = 2 * (fx * dx + fy * dy)
            c = fx * fx + fy * fy - self.look ** 2
            disc = b * b - 4 * L2 * c
            if disc >= 0:
                t = (-b + math.sqrt(disc)) / (2 * L2)
                if 0 <= t <= 1:
                    return ax + t * dx, ay + t * dy
        return path[-1]

    def turn_to(self, yaw_goal: float, tol_deg: float = 5.0, timeout: float = 15.0) -> bool:
        deadline = time.monotonic() + timeout
        try:
            while time.monotonic() < deadline:
                if self._status is not None and not self.fresh():
                    if not self._wait_fresh("turn", deadline):
                        break
                    continue
                p = self.m.pose(timeout=0.2)
                if p is None:
                    continue
                err = math.atan2(math.sin(yaw_goal - p[2]), math.cos(yaw_goal - p[2]))
                if abs(math.degrees(err)) < tol_deg:
                    return True
                w_lim = min(self.w_max, self.W_ICP)
                wz = max(-w_lim, min(w_lim, 1.5 * err))
                if abs(wz) < MIN_MOVE[2]:                 # smaller turn commands do not move the policy
                    wz = math.copysign(MIN_MOVE[2], err)
                send_cmd(self.m, 0.0, 0.0, wz)
                time.sleep(0.05)
            return False
        finally:
            self.m.stop()

    def stop_at(self, x: float, y: float, tol: float = 0.08, tries: int = 2, rest: float = 0.8) -> float:
        """Call after go_to: stand still, measure, and nudge back if the stop drifted. Returns the
        final distance (inf without a pose)."""
        d = float("inf")
        for k in range(tries + 1):
            self.settle(rest)
            p = self.pose(1.0)
            if p is None:
                return d
            d = math.hypot(x - p[0], y - p[1])
            self.log(f"[nav] stop {k}: ({p[0]:.2f}, {p[1]:.2f}), {d:.2f} m from ({x:.2f}, {y:.2f})")
            if d < tol or k == tries:
                return d
            # stop the nudge halfway: G1 drifts on after the stop (a full nudge overshot 0.09 -> 0.08 m)
            self._nudge(x, y, max(0.5 * tol, 0.5 * d))
        return d

    def _nudge(self, x: float, y: float, tol: float, timeout: float = 4.0) -> None:
        """Short slow holonomic step towards (x, y), heading kept."""
        deadline = time.monotonic() + timeout
        try:
            while time.monotonic() < deadline:
                p = self.m.pose(timeout=0.2)
                if p is None:
                    continue
                ex, ey = x - p[0], y - p[1]
                d = math.hypot(ex, ey)
                if d < tol:
                    return
                c, s = math.cos(p[2]), math.sin(p[2])
                bx, by = c * ex + s * ey, -s * ex + c * ey
                sp = max(MIN_MOVE[1], min(0.35, 1.0 * d))    # below MIN_MOVE the policy stands
                send_cmd(self.m, bx / d * sp, by / d * sp, 0.0)
                time.sleep(0.05)
        finally:
            self.m.stop()

    def settle(self, seconds: float = 1.0):
        """Stand still so the walking policy comes to rest before the referee judges."""
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.m.stop()
            time.sleep(0.1)
