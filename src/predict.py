"""
Label every frame of a processed video with the trained model and render
the final demo video (skeleton + predicted move above each fencer).

    python src/predict.py "data/videos/Jose McMaster A 1.mp4"

Needs outputs/<video>/features.csv and keypoints_smooth.csv (from
run_pipeline.py) and results/model.joblib (from evaluate.py). Writes
outputs/<video>/predictions.csv and outputs/<video>/labelled.mp4.
"""
import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset import build_windows                          # noqa: E402
from overlay import render_overlay                         # noqa: E402


def smooth_labels(labels, k):
    """Majority vote in a sliding window of k frames, to remove one-frame
    flickers between classes."""
    out = labels.copy()
    half = k // 2
    for i in range(len(labels)):
        seg = [l for l in labels[max(0, i - half):i + half + 1] if l is not None]
        if seg:
            vals, counts = np.unique(seg, return_counts=True)
            out[i] = vals[counts.argmax()]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--outputs", default="outputs")
    ap.add_argument("--model", default="results/model.joblib")
    ap.add_argument("--vote", type=float, default=0.3, help="label smoothing window (s)")
    ap.add_argument("--no-video", action="store_true")
    args = ap.parse_args()

    video = Path(args.video)
    folder = Path(args.outputs) / video.stem
    bundle = joblib.load(args.model)
    feats_all = pd.read_csv(folder / "features.csv")
    sm = pd.read_csv(folder / "keypoints_smooth.csv")
    fps = 1.0 / np.median(np.diff(feats_all.time_s.unique()))

    rows, labels = [], {}
    for fencer, feats in feats_all.groupby("fencer"):
        feats = feats.sort_values("frame").reset_index(drop=True)
        centres, xs, xq = build_windows(feats, fps, bundle["window_s"], stride_s=1 / fps,
                                        centres=range(len(feats)))
        X = xs if bundle["kind"] == "stats" else xq
        pred = np.array([None] * len(feats), dtype=object)
        if len(centres):
            pred[centres] = bundle["model"].predict(X)
        pred = smooth_labels(pred, max(1, int(args.vote * fps)))
        for i, p in enumerate(pred):
            f = int(feats.frame.iloc[i])
            rows.append({"fencer": fencer, "frame": f, "time_s": feats.time_s.iloc[i], "label": p})
            if p is not None:
                labels[(int(fencer), f)] = p.replace("_", " ")

    pd.DataFrame(rows).to_csv(folder / "predictions.csv", index=False)
    print(f"{bundle['name']}: predictions -> {folder / 'predictions.csv'}")
    if not args.no_video:
        render_overlay(video, folder / "labelled.mp4", sm, feats_all, labels)
        print(f"video -> {folder / 'labelled.mp4'}")


if __name__ == "__main__":
    main()
