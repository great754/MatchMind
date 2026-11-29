"""Past-only temporal sampling for soccer broadcasts."""
from __future__ import annotations
import math
import numpy as np


def history_spacing(fps: float, reference_fps: float = 25.0) -> int:
    if not math.isfinite(fps) or fps <= 0 or not math.isfinite(reference_fps) or reference_fps <= 0:
        raise ValueError('Finite positive fps values are required')
    return max(1, int(math.floor(fps / reference_fps + .5)))


def context_indices(frame: int, fps: float, epochs: list[int] | tuple[int, ...], reference_fps: float = 25.0) -> tuple[int, int, int]:
    """Return t-2,t-1,t without future pixels or crossing a camera epoch.

    At a video/epoch boundary the earliest available image is repeated.  The
    caller can therefore distinguish no motion evidence from invented motion.
    """
    if not 0 <= frame < len(epochs):
        raise ValueError('Frame lies outside the source clock')
    step = history_spacing(fps, reference_fps)
    epoch = epochs[frame]
    start = frame
    while start and epochs[start - 1] == epoch:
        start -= 1
    return tuple(max(start, frame - delay * step) for delay in (2, 1, 0))


def temporal_stack(images: list[np.ndarray] | tuple[np.ndarray, ...]) -> np.ndarray:
    """Oldest-to-current BGR frames -> 15-channel RGB + signed motion input.

    The five RGB groups are t-2, t-1, t, (t-1)-(t-2), and t-(t-1).  Differences
    are bounded and contain no future frame.  This is intentionally distinct
    from the nine-channel M22 input while retaining a small-ball motion cue.
    """
    if len(images) != 3 or any(not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3 for image in images):
        raise ValueError('Exactly three HxWx3 images are required')
    if len({image.shape for image in images}) != 1:
        raise ValueError('Temporal source images must share geometry')
    rgb = [image[..., ::-1].astype(np.float32) / 255.0 for image in images]
    # Map signed difference to [0, 1], retaining direction but avoiding a
    # separate normalization convention at inference.
    diff = [(rgb[1] - rgb[0] + 1.) / 2., (rgb[2] - rgb[1] + 1.) / 2.]
    return np.concatenate(rgb + diff, axis=2).transpose(2, 0, 1).astype(np.float32, copy=False)
