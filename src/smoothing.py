"""
Step 2: clean up the raw keypoint trajectories.

Raw pose output jitters by a few pixels from frame to frame and sometimes
drops a joint (low confidence) during fast motion or occlusion. For each
fencer and each joint coordinate we:
  1. discard points whose confidence is below a threshold,
  2. fill short gaps (up to `max_gap` frames) by linear interpolation,
  3. apply a Savitzky-Golay filter: fit a low-order polynomial by least
     squares in a sliding window and keep its centre value. Unlike a moving
     average it preserves the sharp peaks of fast moves such as lunges.
Longer gaps stay NaN so later steps know the joint was really missing.
"""
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from keypoints import KP_NAMES


def _odd(n):
    n = int(round(n))
    return n if n % 2 == 1 else n + 1


def smooth_track(track, fps, conf_thr=0.3, max_gap_s=0.15,
                 window_s=0.15, polyorder=2):
    """Smooth one fencer's keypoints. `track` holds that fencer's rows.

    The track is first reindexed to every frame between its first and last
    detection, so missing frames become explicit gaps."""
    track = track.set_index("frame").sort_index()
    full = range(track.index.min(), track.index.max() + 1)
    track = track.reindex(full)
    track.index.name = "frame"

    max_gap = max(1, int(round(max_gap_s * fps)))
    window = _odd(max(window_s * fps, polyorder + 2))   # odd, > polyorder

    for name in KP_NAMES:
        c = track[f"{name}_c"]
        for axis in ("x", "y"):
            col = f"{name}_{axis}"
            s = track[col].where(c >= conf_thr)               # 1. drop weak points
            s = s.interpolate(limit=max_gap, limit_area="inside")  # 2. fill gaps
            track[col] = _savgol_segments(s.to_numpy(), window, polyorder)  # 3.
    track["time_s"] = track.index / fps
    return track.reset_index()


def _savgol_segments(values, window, polyorder):
    """Apply Savitzky-Golay separately to each run of valid (non-NaN) values,
    so filtering never smears across a long gap."""
    out = values.copy()
    valid = ~np.isnan(values)
    if not valid.any():
        return out
    edges = np.flatnonzero(np.diff(np.concatenate([[0], valid.astype(int), [0]])))
    for start, stop in zip(edges[::2], edges[1::2]):
        seg = values[start:stop]
        if len(seg) >= window:
            out[start:stop] = savgol_filter(seg, window, polyorder)
    return out


def smooth_all(df, fps, **kwargs):
    """Smooth every fencer in a selected-fencer DataFrame."""
    parts = []
    for fencer, track in df.groupby("fencer"):
        sm = smooth_track(track, fps, **kwargs)
        sm["fencer"] = fencer
        parts.append(sm)
    return pd.concat(parts, ignore_index=True) if parts else df
