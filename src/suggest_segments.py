"""
Labelling helper: pre-fill the start and end times of each action.

For every processed video it finds the stretches where the fencer is
moving (hips or feet moving, or stance changing) and the still stretches
between them, and writes them to a CSV in the labels format with the
`label` column LEFT EMPTY. A person then watches outputs/<video>/overlay.mp4
(which shows the time in the corner), types the move for each row, and
fixes any boundary that is off. The tool never guesses the move: the labels
are the ground truth the classifiers are scored against, so they must come
from a person.

    python src/suggest_segments.py --outputs outputs --out labels/to_label.csv
    python src/suggest_segments.py --videos PXL_20261202_003518543 --person Alex
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def segments(feats, fps, move_thr=0.8, min_move_s=0.15, merge_gap_s=0.12,
             min_still_s=0.3, pad_s=0.05):
    """Return a list of (start_s, end_s, kind) with kind 'moving' or 'still'."""
    t = feats.time_s.to_numpy()
    hip = feats.hip_vel.abs().fillna(0).to_numpy()
    feet = np.maximum(feats.front_ankle_vel.abs().fillna(0), feats.back_ankle_vel.abs().fillna(0)).to_numpy()
    dstance = np.abs(np.gradient(feats.stance_width.interpolate(limit_direction="both").to_numpy())) * fps
    activity = np.maximum.reduce([hip, 0.6 * feet, dstance])
    k = max(1, int(0.1 * fps))
    activity = pd.Series(activity).rolling(k, center=True, min_periods=1).mean().to_numpy()
    moving = activity > move_thr

    # runs of moving frames, merge small gaps, drop tiny blips
    runs, start = [], None
    for i, m in enumerate(np.append(moving, False)):
        if m and start is None:
            start = i
        elif not m and start is not None:
            runs.append([start, i - 1]); start = None
    merged = []
    for r in runs:
        if merged and (r[0] - merged[-1][1]) / fps <= merge_gap_s:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    merged = [r for r in merged if (r[1] - r[0] + 1) / fps >= min_move_s]

    out, last_end = [], t[0]
    pad = pad_s
    for a, b in merged:
        s, e = max(t[0], t[a] - pad), min(t[-1], t[b] + pad)
        if s - last_end >= min_still_s:
            out.append((round(last_end, 2), round(s, 2), "still"))
        out.append((round(s, 2), round(e, 2), "moving"))
        last_end = e
    if t[-1] - last_end >= min_still_s:
        out.append((round(last_end, 2), round(t[-1], 2), "still"))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outputs", default="outputs")
    ap.add_argument("--videos", nargs="*", help="only these videos (folder names in outputs/)")
    ap.add_argument("--person", default="", help="fill the person column with this name")
    ap.add_argument("--out", default="labels/to_label.csv")
    ap.add_argument("--move-thr", type=float, default=0.8,
                    help="activity threshold in torso lengths/s (lower = more sensitive)")
    args = ap.parse_args()

    folders = sorted(p for p in Path(args.outputs).iterdir() if (p / "features.csv").exists())
    if args.videos:
        folders = [p for p in folders if p.name in args.videos]
    rows = []
    for folder in folders:
        f = pd.read_csv(folder / "features.csv")
        fps = 1.0 / np.median(np.diff(f.time_s.unique()))
        for fencer, g in f.groupby("fencer"):
            g = g.sort_values("frame").reset_index(drop=True)
            for s, e, kind in segments(g, fps, args.move_thr):
                rows.append({"video": folder.name, "fencer": fencer, "person": args.person,
                             "start_s": s, "end_s": e, "label": "", "labeller": "",
                             "notes": "still - probably en_garde" if kind == "still" else "moving"})
    out = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    n_mov = (out.notes == "moving").sum() if len(out) else 0
    print(f"{len(folders)} videos, {len(out)} segments ({n_mov} moving) -> {args.out}")


if __name__ == "__main__":
    main()
