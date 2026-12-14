"""
Turn labelled videos into training examples.

Inputs
  labels CSV (see labels/MOVES.md): one row per action
      video, fencer, start_s, end_s, label, [person], labeller, notes
  outputs/<video>/features.csv written by run_pipeline.py

Every frame inside a labelled interval gets that label; frames outside any
interval are unlabelled and never used. Classification works on short
sliding windows centred on a labelled frame, so each example sees the
motion around that moment (advance vs. retreat cannot be told from a
single frame).

Each window gives two representations of the same data:
  X_stats  per-feature mean, std, min, max and (last - first): for the
           rule-based, SVM and random-forest classifiers
  X_seq    the window resampled to a fixed number of time steps, so clips
           at 30 and 60 fps look the same: for the temporal network
"""
from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = [
    "front_knee_deg", "back_knee_deg", "sword_elbow_deg", "arm_extension",
    "stance_width", "foot_order", "hip_height", "torso_lean_deg",
    "hip_vel", "hip_acc", "front_ankle_vel", "back_ankle_vel",
]
STATS = ["mean", "std", "min", "max", "delta"]
IGNORE_LABELS = {"unsure", ""}


def load_labels(path):
    lab = pd.read_csv(path, dtype={"video": str})
    lab["label"] = lab["label"].astype(str).str.strip().str.lower()
    lab = lab[~lab["label"].isin(IGNORE_LABELS)].copy()
    if "person" not in lab or lab["person"].isna().all():
        # Without names, treat each (video, fencer) as a different person
        lab["person"] = lab["video"] + "#" + lab["fencer"].astype(str)
    lab["person"] = lab["person"].fillna(lab["video"] + "#" + lab["fencer"].astype(str))
    return lab


def frame_labels(feats, lab_rows):
    """Label column for one fencer's features (NaN where unlabelled)."""
    y = pd.Series(np.nan, index=feats.index, dtype=object)
    person = pd.Series(np.nan, index=feats.index, dtype=object)
    for r in lab_rows.itertuples(index=False):
        m = (feats.time_s >= r.start_s) & (feats.time_s <= r.end_s)
        y[m] = r.label
        person[m] = r.person
    return y, person


def stats_names(features=FEATURES):
    return [f"{f}__{s}" for f in features for s in STATS]


def window_stats(w):
    """w: (T, F) window, may contain NaN. Returns a flat (F*5,) vector."""
    with np.errstate(all="ignore"):
        first = pd.DataFrame(w).bfill().iloc[0].to_numpy()
        last = pd.DataFrame(w).ffill().iloc[-1].to_numpy()
        out = np.stack([np.nanmean(w, 0), np.nanstd(w, 0), np.nanmin(w, 0),
                        np.nanmax(w, 0), last - first], axis=1)
    return out.reshape(-1)


def resample(w, n):
    """Linearly resample a (T, F) window to (n, F), filling NaN gaps first."""
    df = pd.DataFrame(w).interpolate(limit_direction="both")
    t_old = np.linspace(0, 1, len(df))
    t_new = np.linspace(0, 1, n)
    return np.stack([np.interp(t_new, t_old, df[c].to_numpy()) for c in df], axis=1)


def build_windows(feats, fps, window_s=0.5, stride_s=1 / 15, seq_len=16,
                  max_nan=0.3, centres=None):
    """Sliding windows over one fencer's per-frame features.

    `centres` (frame indices) defaults to every `stride_s` seconds.
    Returns (centre_rows, X_stats, X_seq) for windows with at most
    `max_nan` missing values."""
    F = feats[FEATURES].to_numpy(dtype=float)
    half = max(1, int(round(window_s * fps / 2)))
    step = max(1, int(round(stride_s * fps)))
    if centres is None:
        centres = range(half, len(F) - half, step)
    rows, xs, xq = [], [], []
    for c in centres:
        if c - half < 0 or c + half >= len(F):
            continue
        w = F[c - half:c + half + 1]
        if np.isnan(w).mean() > max_nan:
            continue
        rows.append(c)
        xs.append(window_stats(w))
        xq.append(resample(w, seq_len))
    if not rows:
        return [], np.empty((0, len(FEATURES) * len(STATS))), np.empty((0, seq_len, len(FEATURES)))
    return rows, np.vstack(xs), np.stack(xq)


def build_dataset(labels_csv, outputs_dir="outputs", window_s=0.5, stride_s=1 / 15,
                  seq_len=16):
    """All labelled windows from all labelled videos.

    Returns a dict with X_stats, X_seq, y, person, video, fencer, time_s."""
    lab = load_labels(labels_csv)
    parts = {k: [] for k in ("X_stats", "X_seq", "y", "person", "video", "fencer", "time_s")}
    missing = []
    for video, vlab in lab.groupby("video"):
        fcsv = Path(outputs_dir) / video / "features.csv"
        if not fcsv.exists():
            missing.append(video)
            continue
        allf = pd.read_csv(fcsv)
        fps = 1.0 / np.median(np.diff(allf.time_s.unique()))
        for fencer, flab in vlab.groupby("fencer"):
            feats = allf[allf.fencer == fencer].sort_values("frame").reset_index(drop=True)
            if feats.empty:
                continue
            y, person = frame_labels(feats, flab)
            centres = [i for i in range(len(feats)) if isinstance(y[i], str)]
            step = max(1, int(round(stride_s * fps)))
            centres = centres[::step]
            rows, xs, xq = build_windows(feats, fps, window_s, stride_s, seq_len,
                                         centres=centres)
            if not rows:
                continue
            parts["X_stats"].append(xs)
            parts["X_seq"].append(xq)
            parts["y"] += [y[r] for r in rows]
            parts["person"] += [person[r] for r in rows]
            parts["video"] += [video] * len(rows)
            parts["fencer"] += [fencer] * len(rows)
            parts["time_s"] += feats.time_s.iloc[rows].tolist()
    if missing:
        print("WARNING: no features.csv for (run run_pipeline.py first):", ", ".join(missing))
    if not parts["y"]:
        raise SystemExit("No labelled windows found. Check video names in the labels CSV "
                         "match the folders in outputs/.")
    data = {"X_stats": np.vstack(parts["X_stats"]), "X_seq": np.concatenate(parts["X_seq"])}
    for k in ("y", "person", "video", "fencer", "time_s"):
        data[k] = np.array(parts[k])
    return data
