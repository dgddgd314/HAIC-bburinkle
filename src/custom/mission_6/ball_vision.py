"""Estimate a grounded soccer ball centre from a registered depth image."""
import numpy as np
from scipy import ndimage

RADIUS = 0.11


def locate_ball(depth, intrinsics, rotation, translation, rgb=None):
    """Separate the ball's neutral colours and require a solid curved depth surface."""
    # Sampling every second pixel still resolves the ball at the far side of the pitch.
    rows, cols = np.indices(depth[::2, ::2].shape)
    z = depth[::2, ::2]
    fx, fy, cx, cy = (intrinsics[i] for i in (0, 4, 2, 5))
    optical = np.stack(((2 * cols - cx) * z / fx, (2 * rows - cy) * z / fy, z), axis=-1)
    world = optical @ rotation.T + translation
    x, y, h = world.transpose(2, 0, 1)
    # 높이를 먼저 자르면 골대 하단이 공 크기의 조각으로 남는다.
    # 바닥 위 물체 전체를 연결한 뒤 아래의 크기 검사로 긴 구조물을 제외한다.
    mask = ((x > 5.5) & (x < 13) & (y > 0.55) & (y < 10.5)
            & (h > 0.045) & (z > 0))
    if rgb is not None:
        # 검정·흰색 공을 녹색 벽/잔디와 분리한다. 골망과 선은 뒤의 형상 검사로 제외한다.
        colour = rgb[::2, ::2].astype(float)
        brightest, darkest = colour.max(axis=-1), colour.min(axis=-1)
        mask &= brightest - darkest <= 0.25 * brightest
    # Split a ball touching the projected net at depth jumps before labelling objects.
    # The 8 cm neighbourhood limit is smaller than the ball radius.
    mask &= ndimage.maximum_filter(z, size=3) - ndimage.minimum_filter(z, size=3) < 0.08
    labels, _ = ndimage.label(mask, structure=np.ones((3, 3)))
    best = None
    for label, box in enumerate(ndimage.find_objects(labels), start=1):
        if box is None:
            continue
        component = labels[box] == label
        # 구의 투영은 채워진 원판이다. 성긴 골망이 작은 구면 조각으로 맞춰지는 것을 막는다.
        box_area = (box[0].stop - box[0].start) * (box[1].stop - box[1].start)
        if component.sum() < 0.5 * box_area:
            continue
        # Depth-discontinuity pixels were removed above, leaving the interior surface.
        points = world[box][component]
        if len(points) < 12 or np.ptp(points, axis=0).max() > 0.28:
            continue
        # Subtract the centroid before solving the sphere equations for its centre.
        mean = points.mean(axis=0)
        delta = points - mean
        squared = (delta ** 2).sum(axis=1)
        offset, _, rank, singular = np.linalg.lstsq(2 * delta, squared - squared.mean(), rcond=None)
        centre = mean + offset
        # 수치상 rank=3이어도 거의 평면인 점들은 구의 중심을 안정적으로 결정하지 못한다.
        if rank < 3 or singular[-1] < 0.15 * singular[0] or abs(centre[2] - RADIUS) > 0.06:
            continue
        radii = np.linalg.norm(points - centre, axis=1)
        error = np.sqrt(np.mean((radii - RADIUS) ** 2))
        if error < 0.018 and (best is None or error < best[0]):
            best = error, tuple(centre[:2])
    return None if best is None else best[1]


def locate_keeper(depth, intrinsics, rotation, translation):
    """Estimate the visible keeper's horizontal centre from depth above the goal front."""
    rows, cols = np.indices(depth[::4, ::4].shape)
    z = depth[::4, ::4]
    fx, fy, cx, cy = (intrinsics[i] for i in (0, 4, 2, 5))
    optical = np.stack(((4 * cols - cx) * z / fx, (4 * rows - cy) * z / fy, z), axis=-1)
    world = optical @ rotation.T + translation
    x, y, h = world.transpose(2, 0, 1)
    # Ignore the ground ball, posts and net; inspect the raised obstacle ahead of the goal.
    points = x[(x > 6.9) & (x < 11.6) & (y > 2.0) & (y < 3.0)
               & (h > 0.35) & (h < 1.7) & (z > 0)]
    if len(points) < 30:
        return None
    return float(np.median(points))


def inside_goal(ball):
    """Check the published scoring bounds for a ball observed on the ground."""
    return 6.82 <= ball[0] <= 11.68 and 0.66 <= ball[1] <= 1.96
