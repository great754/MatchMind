"""Experimental ground-plane projections for the offline Computer Vision player."""

import math

import cv2
import numpy as np
from scipy.optimize import least_squares

from src.vision.world.field_motion import field_image
from src.vision.world.pitch_geometry import PitchGeometry

FIELD = PitchGeometry()


def footprint(h, width, height):
    """Clip in pitch space, including when a distant corner is behind the camera."""
    if not np.isfinite(h).all() or abs(np.linalg.det(h)) < 1e-14:
        return None
    p = np.linalg.inv(h)
    # Choose the half-space facing the camera using the lower centre of the image.
    if h[2] @ [width / 2, height * 0.8, 1] < 0:
        p = -p
    x, y, z = p
    polygon = np.array(
        [[0.0, 0.0, 1.0], [105.0, 0.0, 1.0], [105.0, 68.0, 1.0], [0.0, 68.0, 1.0]]
    )
    for edge in (x, width * z - x, y, height * z - y):
        out = []
        a = polygon[-1]
        for b in polygon:
            da, db = edge @ a, edge @ b
            if (da < 0) != (db < 0):
                out.append(a + (b - a) * da / (da - db))
            if db >= 0:
                out.append(b)
            a = b
        if len(out) < 3:
            return None
        polygon = np.array(out)
    if cv2.contourArea(polygon[:, :2].astype(np.float32)) < 40:
        return None
    return polygon[:, :2].round(3).tolist()


def camera(params):
    """Project the 105 x 68 plane into normalized image coordinates."""
    aim_x, aim_y, focal, cx, cy, height, roll = params
    forward = np.array([aim_x - cx, aim_y - cy, height])
    forward /= np.linalg.norm(forward)
    right = np.array([-forward[1], forward[0], 0.0])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    c, s = math.cos(roll), math.sin(roll)
    axes = np.array([right * c + down * s, down * c - right * s, forward])
    plane = np.array([[1.0, 0.0, -cx], [0.0, 1.0, -cy], [0.0, 0.0, height]])
    return (
        np.array([[focal, 0, 0.5], [0, focal * 16 / 9, 0.5], [0, 0, 1]]) @ axes @ plane
    )


def fit(groups, *, multistart=False):
    """Fit a broadcast camera to TVCalib line and arc pixels at 960 x 540."""
    lines, arcs = [], []
    for name, raw in groups.items():
        pixels = np.array(raw)
        if name in FIELD.segments:
            a, b = FIELD.segments[name]
            l = np.cross([*a, 1], [*b, 1])
            lines.append((l / np.linalg.norm(l[:2]), pixels))
        elif name in FIELD.circle_centers:
            x, y = FIELD.circle_centers[name]
            arcs.append(
                (
                    np.array(
                        [[1, 0, -x], [0, 1, -y], [-x, -y, x * x + y * y - 9.15**2]]
                    ),
                    pixels,
                )
            )
    if len(lines) < 2 or (len(lines) < 4 and not arcs):
        return None
    if len({tuple(np.abs(l[:2])) for l, _ in lines}) < 2:
        return None

    # Split distinct pixels before resampling so fitting and checking never share pixels.
    def sample(parity):
        return np.stack(
            [
                p[parity::2][np.linspace(0, len(p[parity::2]) - 1, 20, dtype=int)]
                for _, p in lines + arcs
            ]
        )

    if (
        cv2.contourArea(cv2.convexHull(sample(0).reshape(-1, 2).astype(np.float32)))
        < 0.035
    ):
        return None
    equations = np.stack([l for l, _ in lines])
    circles = np.array([q for q, _ in arcs])
    train, check = sample(0), sample(1)

    def residuals(h, points):
        line = equations @ h
        err = (points[: len(lines)] * line[:, None, :2]).sum(axis=2) + line[:, 2, None]
        distances = err / np.linalg.norm(line[:, :2] / [960, 540], axis=1)[:, None]
        if arcs:
            q = h.T @ circles @ h
            pix = points[len(lines) :]
            grad = pix @ q[:, :2, :] + q[:, None, 2, :]
            value = (grad[:, :, :2] * pix).sum(axis=2) + grad[:, :, 2]
            distances = np.vstack(
                [
                    distances,
                    value
                    / (2 * np.linalg.norm(grad[:, :, :2] / [960, 540], axis=2) + 1e-9),
                ]
            )
        return distances

    def objective(params):
        prior = (params[3:] - [52.5, 94.0, 22.0, 0.0]) / [2.0, 7.0, 4.0, 0.008]
        return np.r_[residuals(np.linalg.inv(camera(params)), train).ravel(), prior * 4]

    side = sum(("right" in name) - ("left" in name) for name in groups)
    target = (
        52.5
        if "Circle central" in groups and abs(side) < 4
        else (86 if side > 0 else 19)
    )
    fits = []
    seeds = [(target, 34, 94, 1.1), (target, 34, 110, 1.65)]
    if multistart:
        # Off-centre broadcasts can trap a centre-field start in a local
        # minimum. Try both orientations and different touchline depths.
        seeds += [
            (x, y, d, z)
            for x in (38, 67)
            for y, d, z in ((24, 86, 1.5), (28, 90, 1.6), (40, 85, 1.4), (44, 88, 1.5))
        ]
    for aim_x, aim_y, distance, focal in seeds:
        start = [aim_x, aim_y, focal, 52.5, distance, 22.0, 0.0]
        res = least_squares(
            objective,
            start,
            loss="soft_l1",
            f_scale=5,
            max_nfev=65,
            bounds=(
                [-8, -2, 0.48, 40, 75, 9, -0.07],
                [113, 70, 4.0, 65, 146, 50, 0.07],
            ),
        )
        h = np.linalg.inv(camera(res.x))
        # Broadcast edits can crop and recenter the image. Refine a projective
        # warp around the camera solution when enough markings are present.
        if len(lines) + len(arcs) >= 5 or len(lines) >= 3 and arcs:

            def refine(delta, base=h):
                warp = np.eye(3) + np.r_[delta, 0].reshape(3, 3)
                return np.r_[residuals(base @ warp, train).ravel(), delta * 25]

            delta = least_squares(
                refine, np.zeros(8), loss="soft_l1", f_scale=4, max_nfev=40
            ).x
            h = h @ (np.eye(3) + np.r_[delta, 0].reshape(3, 3))
        held = abs(residuals(h, check))
        good = np.median(held, axis=1) < 10
        if multistart and not good.all():
            continue
        if good.sum() < max(3, len(held) - 1) or not good[: len(lines)].any():
            continue
        if good.sum() < 4 and not good[len(lines) :].any():
            continue
        if np.mean(held[good]) > 10 or np.quantile(held[good], 0.9) > 20:
            continue
        if np.linalg.det(h) / (h[2] @ [0.5, 0.7, 1]) ** 3 <= 0:
            continue
        if footprint(h, 1, 1) is not None:
            fits.append((float(held.mean()) if multistart else res.cost, h))
    if len(fits) < (3 if multistart else 2):
        return None
    grid = np.array([[[x, y] for x in (0.2, 0.5, 0.8) for y in (0.35, 0.55, 0.8)]])
    fits.sort(key=lambda pair: pair[0])
    projections = [cv2.perspectiveTransform(grid, h) for _, h in fits]
    agree = [
        np.quantile(np.linalg.norm(p - projections[0], axis=2), 0.9) <= 3
        for p in projections
    ]
    if sum(agree) < (max(3, len(fits) * 0.6) if multistart else 2):
        return None
    return min(fits, key=lambda f: f[0])[1]


def motion(before, after):
    """Estimate a short similarity step on stationary, player-masked field features."""
    gray, mask, scale = before
    current, valid, _ = after
    points = cv2.goodFeaturesToTrack(gray, 400, 0.001, 6, mask=mask)
    if points is None or len(points) < 12:
        return None
    nxt, ok, _ = cv2.calcOpticalFlowPyrLK(gray, current, points, None)
    back, rev, _ = cv2.calcOpticalFlowPyrLK(current, gray, nxt, None)
    x, y = np.rint(nxt[:, 0]).astype(int).T
    inside = (x >= 0) & (y >= 0) & (x < gray.shape[1]) & (y < gray.shape[0])
    inside[inside] &= valid[y[inside], x[inside]] > 0
    good = (
        inside
        & (ok[:, 0] > 0)
        & (rev[:, 0] > 0)
        & (np.linalg.norm(points[:, 0] - back[:, 0], axis=1) < 1)
    )
    if good.sum() < 12:
        return None
    a, b = points[good, 0], nxt[good, 0]
    m, inliers = cv2.estimateAffinePartial2D(a, b, ransacReprojThreshold=1.8)
    if m is None or inliers.sum() < 12 or inliers.mean() < 0.65:
        return None
    if cv2.contourArea(cv2.convexHull(a[inliers.ravel() > 0])) < gray.size * 0.035:
        return None
    if not 0.95 < np.linalg.norm(m[0, :2]) < 1.05 or abs(m[1, 0]) > 0.04:
        return None
    m[:, 2] /= scale
    return np.vstack([m, [0.0, 0.0, 1.0]])


def measure(video, frames):
    previous = None
    steps = []
    for frame in frames:
        ok, image = video.read()
        if not ok:
            raise ValueError("Missing preview frame")
        current = field_image(image, [p["box"] for p in frame["players"]])
        steps.append(motion(previous, current) if previous is not None else None)
        previous = current
    return steps


def link(anchors, steps, width, height, fps):
    """Propagate at most one second through supported motion in each direction."""
    scale = np.diag([1 / width, 1 / height, 1])
    estimates = [[] for _ in steps]
    for index, matrix in anchors.items():
        base = np.asarray(matrix) @ scale
        estimates[index].append((0, base))
        for sign in [-1, 1]:
            h = base
            for age in range(1, round(fps) + 1):
                j = index + sign * age
                if not 0 <= j < len(steps) or j in anchors:
                    break
                step = steps[j if sign > 0 else j + 1]
                if step is None:
                    break
                h = h @ (np.linalg.inv(step) if sign > 0 else step)
                estimates[j].append((age, h))
    sample = np.array(
        [[[x * width, y * height] for x in (0.2, 0.5, 0.8) for y in (0.4, 0.65, 0.85)]]
    )
    for solutions in estimates:
        if not solutions:
            yield None
            continue
        age, h = solutions[0]
        if len(solutions) == 2:
            other_age, other = solutions[1]
            a, b = [cv2.perspectiveTransform(sample, m) for m in (h, other)]
            if np.quantile(np.linalg.norm(a - b, axis=2), 0.9) > 4:
                yield None
                continue
            target = (a * other_age + b * age) / (age + other_age)
            h, _ = cv2.findHomography(sample, target, 0)
            if h is None:
                yield None
                continue
        yield (h, "motion" if age else "landmarks")


def mapping(solution, width, height):
    if solution is None:
        return None
    h, source = solution
    region = footprint(h, width, height)
    if region is None:
        return None
    # Positive homogeneous depth is required for projected points.
    h = h / (h[2] @ [width / 2, height * 0.8, 1])
    if not np.isfinite(h).all() or np.linalg.det(h) <= 0:
        return None
    return {"h": h.flatten().tolist(), "region": region, "source": source}
