"""Pulse the final yaw correction and confirm the heading after stopping (shared by missions 2, 3, 6)."""
import math
import time

from custom.navigation.walk_cmd import LIMITS, MIN_MOVE, send


def turn_to_stopped(nav, yaw_goal, tol_deg=5.0, timeout=15.0, label="M6"):
    """방향 변화가 4초간 없으면 이번 회전의 최소 입력을 제한적으로 높인다."""
    deadline = time.monotonic() + timeout
    progress_yaw = None
    progress_at = time.monotonic()
    turn_floor = MIN_MOVE[2]
    stretch, last_yaw = 1.0, None   # pulses lengthen while G1 does not turn (standing feet)
    try:
        while time.monotonic() < deadline:
            if nav.interrupted is not None and nav.interrupted.is_set():
                return False
            pose = nav.m.pose(timeout=0.2)
            if pose is None:
                nav.m.stop()
                continue
            yaw = pose[2]
            error = math.atan2(math.sin(yaw_goal - yaw), math.cos(yaw_goal - yaw))
            if abs(math.degrees(error)) < tol_deg:
                nav.settle(0.5)
                stopped = nav.m.pose(timeout=0.2)
                if stopped is not None:
                    remaining = math.atan2(math.sin(yaw_goal - stopped[2]),
                                           math.cos(yaw_goal - stopped[2]))
                    if abs(math.degrees(remaining)) < tol_deg:
                        return True
                    nav.log(f"[{label}] Turn coast: target={math.degrees(yaw_goal):.1f}, "
                             f"stopped={math.degrees(stopped[2]):.1f}")
                continue
            now = time.monotonic()
            pulse_seconds = 0.12
            progress = (None if progress_yaw is None else
                        math.atan2(math.sin(yaw - progress_yaw), math.cos(yaw - progress_yaw)))
            if progress is None or abs(progress) > math.radians(3):
                progress_yaw, progress_at = yaw, now
            elif now - progress_at > 4:
                turn_floor = min(MIN_MOVE[2] + 0.4, LIMITS[2][1], turn_floor + 0.2)
                progress_at = now
                pulse_seconds = 0.30
                nav.log(f"[{label}] Turn recovery: yaw={math.degrees(yaw):.1f}, "
                         f"target={math.degrees(yaw_goal):.1f}, minimum={turn_floor:.2f}")
            speed = max(turn_floor, min(nav.w_max, nav.W_ICP, 1.5 * abs(error)))
            send(nav.m, 0.0, 0.0, math.copysign(speed, error))
            if abs(error) < math.radians(25):
                if last_yaw is not None:
                    turned = abs(math.atan2(math.sin(yaw - last_yaw), math.cos(yaw - last_yaw)))
                    stretch = 1.0 if turned > math.radians(1.5) else min(stretch * 1.6, 8.0)
                last_yaw = yaw
                until = time.monotonic() + pulse_seconds * stretch
                while time.monotonic() < until:       # keep the command fresh (0.5 s timeout)
                    send(nav.m, 0.0, 0.0, math.copysign(speed, error))
                    time.sleep(0.05)
                nav.settle(0.45)
            else:
                last_yaw = None
                time.sleep(0.05)
        nav.log(f"[{label}] Turn timeout: target={math.degrees(yaw_goal):.1f}, pose={nav.pose()}")
        return False
    finally:
        nav.m.stop()
