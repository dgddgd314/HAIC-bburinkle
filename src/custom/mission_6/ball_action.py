"""Contact strategy for M6. Positions and distances use map-frame metres."""

import copy
import math
import time

from custom.navigation.nav import GridMap
from custom.navigation.walk_cmd import send

# 골대 앞에서는 공을 두 발 사이보다 오른발 중심 가까이에 두어 옆면 접촉을 줄인다.
PUSH_FOOT_OFFSET = 0.10
# 정지·방향 보정 후에도 경로로 복귀할 수 있게 준비 지점에 벽 여유를 남긴다.
STANCE_WALL_CLEARANCE = 0.55


def contact_pose(nav):
    """벽 쪽 위치 추정이 경계를 벗어나면 정지 후 새 관측으로 재확인한다."""
    pose = nav.pose()
    if pose is not None and not nav.grid.free(*nav.grid.to_cell(*pose[:2])):
        nav.m.stop()
        nav.settle(1.0)
        if nav.interrupted is not None and nav.interrupted.is_set():
            return None
        previous = pose
        pose = nav.pose()
        nav.log(f"[M6] Contact pose recheck after stop: {previous} -> {pose}")
    return pose if pose is not None and nav.grid.free(*nav.grid.to_cell(*pose[:2])) else None


def drive_line(nav, end, heading, speed, timeout=30, stop_distance=0.02, min_correction=0.0, origin=None):
    """센서 자세로 직선과 방향을 유지하며 접촉 구간에서는 일정한 보행 속도를 낸다."""
    pose = contact_pose(nav)
    if pose is None or not nav.grid.segment_free(*pose[:2], *end):
        nav.log(f"[M6] Contact segment blocked: pose={pose}, end={end}")
        return False
    start = pose[:2] if origin is None else origin
    length = math.dist(start, end)
    if length < 0.02:
        return True
    dx, dy = ((end[i] - start[i]) / length for i in range(2))
    deadline = time.monotonic() + timeout
    try:
        while time.monotonic() < deadline:
            if nav.interrupted is not None and nav.interrupted.is_set():
                return False
            pose = contact_pose(nav)
            if pose is None:
                nav.log(f"[M6] Contact left safe map: pose={pose}, end={end}")
                return False
            x, y, yaw = pose
            if (end[0] - x) * dx + (end[1] - y) * dy < stop_distance:
                return True
            cross = -(x - start[0]) * dy + (y - start[1]) * dx
            correction = max(-0.3, min(0.3, 1.5 * cross))
            if abs(cross) > 0.025 and abs(correction) < min_correction:
                correction = math.copysign(min_correction, cross)
            vx, vy = speed * dx + correction * dy, speed * dy - correction * dx
            c, s = math.cos(yaw), math.sin(yaw)
            error = math.atan2(math.sin(heading - yaw), math.cos(heading - yaw))
            send(nav.m, c * vx + s * vy, -s * vx + c * vy,
                 max(-0.7, min(0.7, 1.5 * error)))
            time.sleep(0.05)
        nav.log(f"[M6] Contact timeout: pose={nav.pose()}, end={end}")
        return False
    finally:
        nav.m.stop()


class WalkingPush:
    """Walk straight through the observed ball for one short contact."""
    stance_distance = 2.1  # 하향 카메라로 접촉 전에 공을 다시 볼 수 있는 준비 거리.
    cross_speed = 1.0  # 골키퍼 통과 보행 입력과 몸통 도착 시각 추정에 함께 사용한다.

    def execute(self, nav, ball, direction):
        """정지 관측으로 출발 위치를 확인한 뒤 짧게 밀고 다음 관측을 위해 멈춘다."""
        pose = contact_pose(nav)
        if pose is None:
            nav.log("[M6] Advance has no safe contact pose after recheck")
            return False
        start = pose[:2]
        end = (ball[0] + 0.30 * direction[0], ball[1] + 0.30 * direction[1])
        if not nav.grid.segment_free(*start, *end):
            nav.log(f"[M6] Advance segment blocked: start={start}, end={end}")
            return False
        if nav.interrupted is not None and nav.interrupted.is_set():
            return False
        nav.log(f"[M6] Advance segment: start={start}, end={end}")
        return nav.follow([start, end], tol=0.08, timeout=120)

    def setup(self, nav, ball, direction):
        """골키퍼 통로 앞에서는 작은 접촉으로 발사 위치까지 공을 옮긴다."""
        # 통로 앞 여유가 있을 때 두 발의 접촉을 허용하고, 가까워지면 한 번만 짧게 친다.
        overrun = 0.2 if ball[1] > 4.1 else -0.2
        end = tuple(b + overrun * d for b, d in zip(ball, direction))
        return drive_line(nav, end, math.atan2(direction[1], direction[0]), 0.4)

    def cross(self, nav, ball, direction):
        """정지 관성 여유를 남기며 골키퍼 통로를 통과할 접촉 속도를 유지한다."""
        # 보행 입력의 점진 감속과 정지 후 이동을 포함해 골키퍼보다 앞에서 제동한다.
        stop_y = max(3.8, ball[1] + 0.3)
        gap = max(0.0, (stop_y - ball[1] - PUSH_FOOT_OFFSET * direction[0]) / -direction[1]) if ball[1] >= 2.9 else 0.0
        end = (ball[0] - gap * direction[0] - PUSH_FOOT_OFFSET * direction[1],
               ball[1] - gap * direction[1] + PUSH_FOOT_OFFSET * direction[0])
        completed = drive_line(nav, end, math.atan2(direction[1], direction[0]), self.cross_speed)
        nav.log(f"[M6] Keeper contact stopped: target={end}, pose={nav.pose()}, completed={completed}")
        return completed


def escape_wall_boundary(nav, inward, heading, axis=0):
    """벽 기준선에서 한 셀 벗어난 경우에만 방향을 유지해 경기장 안쪽으로 탈출한다."""
    pose = nav.pose()
    if pose is None:
        return False
    if nav.grid.free(*nav.grid.to_cell(*pose[:2])):
        return True
    row, col = nav.grid.to_cell(*pose[:2])
    angle = math.atan2(math.sin(heading - pose[2]), math.cos(heading - pose[2]))
    if (not nav.grid.inside(row, col) or nav.grid.clear[row, col] < 0.05
            or abs(angle) > math.radians(15)):
        return False
    end = list(pose[:2])
    end[axis] += inward * 0.35
    end = tuple(end)
    er, ec = nav.grid.to_cell(*end)
    if not nav.grid.inside(er, ec) or nav.grid.clear[er, ec] < 0.3:
        return False
    escape = copy.copy(nav)
    escape.grid = copy.copy(nav.grid)
    escape.grid.blocked = nav.grid.blocked & (nav.grid.clear < 0.05)
    if not escape.grid.segment_free(*pose[:2], *end):
        return False
    nav.log(f"[M6] Wall boundary escape inward: pose={pose}, end={end}")
    if not drive_line(escape, end, heading, 0.35, timeout=12):
        return False
    nav.settle(0.5)
    pose = nav.pose()
    return pose is not None and nav.grid.free(*nav.grid.to_cell(*pose[:2]))


def recover_north_wall(nav, ball, fine):
    """북쪽 벽에서는 남쪽을 바라보고 벽을 따라 정렬한 뒤 공을 남쪽으로 꺼낸다."""
    row, col = fine.to_cell(*ball)
    line_y = None
    for offset in range(-40, 56):
        y = fine.to_world(row + offset, col)[1]
        if fine.free(row + offset, col):
            line_y = y
        elif line_y is not None:
            break
    if line_y is None:
        return False
    # 정지·옆걸음 뒤 밀림을 고려해 벽 여유를 두고, 공 뒤 30 cm보다 멀리 들어가지 않는다.
    line_y = min(line_y - 0.12, ball[1] + 0.30)
    stance = None
    preferred = 1 if ball[0] < 9.25 else -1
    for sweep in (preferred, -preferred):
        for gap in (0.7, 0.5, 0.35):
            candidate = (ball[0] - sweep * gap, line_y)
            staging = (candidate[0], line_y - 0.8)
            end = (ball[0] if line_y - ball[1] > 0.12 else ball[0] + sweep * 0.7, line_y)
            r, c = fine.to_cell(*staging)
            if (fine.inside(r, c) and fine.clear[r, c] >= STANCE_WALL_CLEARANCE
                    and fine.segment_free(*candidate, *end)):
                stance = candidate
                break
        if stance is not None:
            break
    if stance is None:
        return False
    walker = copy.copy(nav)
    walker.grid = fine
    heading = -math.pi / 2
    nav.log(f"[M6] North wall recovery: ball={ball}, stance={stance}, end={end}")
    if not nav.go_to(*staging, tol=0.08, timeout=90) or not nav.turn_to(heading, timeout=60):
        return False
    if not drive_line(walker, stance, heading, 0.25, stop_distance=0.08):
        return False
    nav.settle(0.5)
    nav.log(f"[M6] North wall stance settled: {nav.pose()}")
    if not drive_line(walker, end, heading, 0.35, min_correction=0.25, origin=stance):
        if not escape_wall_boundary(walker, -1, heading, axis=1):
            return False
    nav.settle(0.3)
    nav.log(f"[M6] North wall sweep settled: {nav.pose()}")
    if not drive_line(walker, (end[0], ball[1] - 1.0), heading, 0.5):
        if (not escape_wall_boundary(walker, -1, heading, axis=1)
                or not drive_line(walker, (end[0], ball[1] - 1.0), heading, 0.5)):
            return False
    views = [(ball[0] + sign * 2.0, ball[1] - 1.3) for sign in (sweep, -sweep)]
    view = next((p for p in views if nav.grid.free(*nav.grid.to_cell(*p))), None)
    if view is None or not nav.go_to(*view, tol=0.12, timeout=90):
        return False
    if not nav.turn_to(math.atan2(ball[1] - view[1], end[0] - view[0]), tol_deg=15, timeout=30):
        nav.log("[M6] North wall recovery complete; continuing visual search from current heading")
    return nav.interrupted is None or not nav.interrupted.is_set()


def recover_wall(nav, ball):
    """가까운 벽의 안쪽을 바라본 채 벽을 따라 정렬하고 앞으로 걸어 공을 꺼낸다."""
    fine = GridMap(cell=0.02)
    # 안쪽을 바라본 자세의 등·뒤꿈치 여유. 이 자세를 유지하는 회수 구간에서만 사용한다.
    fine.blocked &= fine.clear < 0.12
    row, col = fine.to_cell(*ball)
    if not fine.inside(row, col) or fine.clear[row, col] > 1.1:
        return False
    inward = 1 if ball[0] < 9.25 else -1
    # 구조 지도에서 북쪽 벽과 옆 벽까지 거리를 비교해 회수 방향을 선택한다.
    north = next((n for n in range(1, 101) if not fine.free(row + n, col)), math.inf)
    side = next((n for n in range(1, 101) if not fine.free(row, col - inward * n)), math.inf)
    if ball[1] > 8.9 and north < side:
        return recover_north_wall(nav, ball, fine)
    # 공이 접촉 후에도 굴러갈 여유를 확인해 북쪽 구석으로 계속 몰지 않는다.
    probe_x = ball[0] + inward * 0.8
    sweep = 1 if fine.segment_free(probe_x, ball[1], probe_x, ball[1] + 2.4) else -1
    line_x = None
    for offset in range(40, -26, -1):
        x = fine.to_world(row, col + inward * offset)[0]
        if fine.segment_free(x, ball[1] - sweep * 0.8, x, ball[1] + sweep * 0.9):
            line_x = x
        elif line_x is not None:
            break
    if line_x is None:
        if north * fine.cell <= 1.1:
            return recover_north_wall(nav, ball, fine)
        return False
    # 실제 벽 회수에서 7.4 cm의 벽 쪽 편차가 발생했다. 안전 경계 앞에 여유를 둔다.
    line_x += inward * 0.04
    # 방향을 고정한 몸통의 뒤쪽 폭(약 7 cm)까지 추종 편차를 허용하고 능동적으로 복귀한다.
    fine.blocked &= fine.clear < 0.08
    walker = copy.copy(nav)
    walker.grid = fine
    heading = 0 if inward > 0 else math.pi
    # 옆 벽을 향해 정렬하는 준비 지점은 수직 벽에서도 팔·보행 여유를 확보한다.
    stance = None
    for gap in (0.7, 0.5, 0.35):
        candidate = (line_x, ball[1] - sweep * gap)
        staging = (line_x + inward * 0.8, candidate[1])
        sr, sc = fine.to_cell(*staging)
        if fine.inside(sr, sc) and fine.clear[sr, sc] >= STANCE_WALL_CLEARANCE:
            stance = candidate
            break
    if stance is None:
        nav.log(f"[M6] Wall preparation has no corner clearance: ball={ball}")
        if north * fine.cell <= 1.1:
            return recover_north_wall(nav, ball, fine)
        return False
    # 벽에서 한 발 떨어진 공은 그 뒤에 설 수 있으므로 더 훑지 않고 정면으로 민다.
    clear_of_wall = inward * (ball[0] - line_x) > 0.12
    end = (line_x, ball[1] if clear_of_wall else ball[1] + sweep * 0.7)
    nav.log(f"[M6] Wall recovery: ball={ball}, stance={stance}, end={end}")
    # 벽에서 떨어진 곳에서 먼저 방향을 맞추고, 벽 옆에서는 회전하지 않는다.
    if not nav.go_to(*staging, tol=0.08, timeout=90) or not nav.turn_to(heading, timeout=60):
        return False
    if not drive_line(walker, stance, heading, 0.25, stop_distance=0.08):
        return False
    nav.settle(0.5)
    nav.log(f"[M6] Wall stance settled: {nav.pose()}")
    if not drive_line(walker, end, heading, 0.35, min_correction=0.25, origin=stance):
        if not escape_wall_boundary(walker, inward, heading):
            return False
    nav.settle(0.3)
    nav.log(f"[M6] Wall sweep settled: {nav.pose()}")
    exit_point = (ball[0] + inward * 1.0, end[1])
    if not drive_line(walker, exit_point, heading, 0.5):
        if (not escape_wall_boundary(walker, inward, heading)
                or not drive_line(walker, exit_point, heading, 0.5)):
            return False
    # 공이 굴러간 방향을 따라가지 않고 옆으로 떨어져 재관측한다.
    views = [(ball[0] + inward * 1.3, end[1] + sweep * dy) for dy in (2.0, -2.0)]
    view = next((point for point in views if nav.grid.free(*nav.grid.to_cell(*point))), None)
    if view is None or not nav.go_to(*view, tol=0.12, timeout=90):
        return False
    if not nav.turn_to(math.atan2(end[1] - view[1], ball[0] - view[0]), tol_deg=15, timeout=30):
        nav.log("[M6] Wall recovery complete; continuing visual search from current heading")
    return nav.interrupted is None or not nav.interrupted.is_set()


def recover_wall_kick(nav, ball, kick):
    """벽과 평행하게 정렬해 기존 학습 접촉을 실험하는 선택 모듈이다."""
    fine = GridMap(cell=0.02)
    row, col = fine.to_cell(*ball)
    if not fine.inside(row, col) or fine.clear[row, col] > 1.1:
        return False
    fine.blocked &= fine.clear < 0.18
    inward = 1 if ball[0] < 9.25 else -1
    heading = -inward * math.pi / 2
    # 자유 공간 actor를 시험할 때 벽과 몸 사이의 정지 여유를 확보한다.
    target = (ball[0] + inward * 0.18, ball[1] + inward * 0.35)
    staging = (target[0] + inward * 0.8, target[1])
    if not nav.go_to(*staging, tol=0.08, timeout=90) or not nav.turn_to(heading, timeout=60):
        return False
    walker = copy.copy(nav)
    walker.grid = fine
    nav.log(f"[M6] Wall learned contact: ball={ball}, target={target}, heading={heading:.3f}")
    if not drive_line(walker, target, heading, 0.3, stop_distance=0.12):
        return False
    nav.settle(0.5)
    if (not nav.turn_to(heading, timeout=60)
            or not kick.align(nav, target, heading, position_tolerance=0.03, yaw_tolerance_deg=5)
            or not kick.execute_aligned(nav, ball)):
        return False
    pose = nav.pose()
    if pose is None:
        return False
    exit_point = (ball[0] + inward * 0.9, pose[1])
    if not drive_line(walker, exit_point, heading, 0.35):
        return False
    nav.settle(0.4)
    views = [(ball[0] + inward * 2.0, ball[1] + dy) for dy in (1.8, -1.8)]
    view = next((point for point in views if nav.grid.free(*nav.grid.to_cell(*point))), None)
    if view is None or not nav.go_to(*view, tol=0.12, timeout=90):
        return False
    aim = (ball[0] + inward * 0.8, ball[1] - inward)
    return nav.turn_to(math.atan2(aim[1] - view[1], aim[0] - view[0]), timeout=60)
