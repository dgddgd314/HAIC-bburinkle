"""Estimate a grounded soccer ball centre from a registered depth image."""
import numpy as np
from scipy import ndimage

RADIUS = 0.11


def locate_ball(depth, intrinsics, rotation, translation):
    """Fit the public ball geometry to isolated depth components on the pitch."""
    # Sampling every second pixel still resolves the ball at the far side of the pitch.
    rows, cols = np.indices(depth[::2, ::2].shape)
    z = depth[::2, ::2]
    fx, fy, cx, cy = (intrinsics[i] for i in (0, 4, 2, 5))
    optical = np.stack(((2 * cols - cx) * z / fx, (2 * rows - cy) * z / fy, z), axis=-1)
    world = optical @ rotation.T + translation
    x, y, h = world.transpose(2, 0, 1)
    mask = ((x > 5.5) & (x < 13) & (y > 0.55) & (y < 10.5)
            & (h > 0.045) & (h < 0.28) & (z > 0))
    labels, _ = ndimage.label(mask, structure=np.ones((3, 3)))
    best = None
    for label, box in enumerate(ndimage.find_objects(labels), start=1):
        if box is None:
            continue
        points = world[box][labels[box] == label]
        if len(points) < 12 or np.ptp(points, axis=0).max() > 0.28:
            continue
        # Subtract the centroid before solving the sphere equations for its centre.
        mean = points.mean(axis=0)
        delta = points - mean
        squared = (delta ** 2).sum(axis=1)
        offset, _, rank, _ = np.linalg.lstsq(2 * delta, squared - squared.mean(), rcond=None)
        centre = mean + offset
        if rank < 3 or abs(centre[2] - RADIUS) > 0.06:
            continue
        radii = np.linalg.norm(points - centre, axis=1)
        error = np.sqrt(np.mean((radii - RADIUS) ** 2))
        if error < 0.018 and (best is None or error < best[0]):
            best = error, tuple(centre[:2])
    return None if best is None else best[1]
