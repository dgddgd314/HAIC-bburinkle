#!/usr/bin/env python3

from __future__ import annotations

import sys
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[2]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import math
import os  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402

from std_msgs.msg import Empty  # noqa: E402

from mission_api import Mission, MissionResult, run_standalone  # noqa: E402
from custom.navigation.nav import Navigator  # noqa: E402

GOAL_TOL = 0.10        # stop this close (success radius is 0.5 m; stop_at then corrects to 0.06)
V_MAX, W_MAX = 1.8, 1.6          # real m/s, rad/s (fast walking policy, navigation/walk_cmd.py)
RETRY_TOL = 0.30       # after settling, walk again if drifted farther than this


class Mission1(Mission):
    MISSION = 1

    def __init__(self) -> None:
        super().__init__()
        # a respawn (G1 back at (16, 11)) interrupts the walk; run() then starts over from there
        self.respawned = threading.Event()
        self.create_subscription(Empty, "/g1/respawned", lambda _m: self.respawned.set(), 10)
        self.nav = Navigator(self, v_max=V_MAX, w_max=W_MAX, interrupted=self.respawned)
        # brake a little earlier than the shared defaults: G1 coasted 0.26 m past the goal and
        # stepped back (12/16). Be at 0.5 m/s 2 m before the goal (default: at 0.7 m; 1 m changed little).
        self.nav.SLOW_AT = float(os.environ.get("M1_SLOW_AT", "2.0"))
        self.nav.NEAR_V = float(os.environ.get("M1_NEAR_V", "0.5"))
        self.nav.NEAR_VMAX = 0.5

    def run(self) -> MissionResult:
        """명령 좌표까지 경로를 따라 이동한 후 정지 위치를 보정한다."""
        self.begin_mission(1)
        goal = self.params.get("goal") or self.m1_goal
        self.log(f"[mission 1] goal {goal}")
        if not goal:
            self.log("[mission 1] no goal given")
            return self.result()
        gx, gy = float(goal[0]), float(goal[1])

        t0 = time.monotonic()
        restarts, attempt = 0, 0
        while attempt < 3:
            if not self.nav.go_to(gx, gy, tol=GOAL_TOL, timeout=150.0):
                # 12/16: after a respawn the walk stopped ("pose not updating", then "outside
                # lookahead") and mission 1 gave up 6.7 m short: wait for the new fix and go again
                if restarts >= 3 or time.monotonic() - t0 > 120.0:
                    # lying on the floor? the respawn comes 5 s (sim) after the fall
                    if not self.respawned.wait(12.0):
                        break
                    restarts, t0 = 0, time.monotonic()
                restarts += 1
                self.stop()
                respawned = self.respawned.is_set()
                self.respawned.clear()
                time.sleep(1.5 if respawned else 0.6)
                self.log(f"[mission 1] walk stopped{' (respawned)' if respawned else ''}; "
                         f"starting again ({restarts}/3)")
                continue
            self.nav.stop_at(gx, gy)                 # come to rest (and correct the stop) before judging
            p = self.nav.pose()
            if p is None:
                break
            d = math.hypot(gx - p[0], gy - p[1])
            self.log(f"[mission 1] attempt {attempt + 1}: at ({p[0]:.2f}, {p[1]:.2f}), "
                     f"{d:.2f} m from goal, {time.monotonic() - t0:.0f} s")
            if d <= RETRY_TOL:
                break
            attempt += 1
        self.stop()
        return self.result()


if __name__ == "__main__":
    raise SystemExit(run_standalone(Mission1))
