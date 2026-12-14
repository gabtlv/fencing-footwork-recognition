"""
Step 4: visual outputs.
  - render_overlay: the input video with each fencer's skeleton, an id tag and
    a few live feature readouts drawn on top. When a classifier exists, its
    per-frame label can be passed in and is drawn above the fencer.
  - plot_features: a time-series figure of the main features, useful both for
    debugging and as a report figure.
"""
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from keypoints import SKELETON

COLORS = [(255, 140, 0), (0, 200, 255), (120, 220, 60), (200, 80, 255)]  # BGR


def _p(row, name):
    x, y = row.get(f"{name}_x"), row.get(f"{name}_y")
    if x is None or y is None or np.isnan(x) or np.isnan(y):
        return None
    return int(round(x)), int(round(y))


def render_overlay(video_path, out_path, smoothed, features=None, labels=None):
    """Write `out_path` (mp4). `labels` is an optional dict
    {(fencer, frame): "lunge"} produced by a classifier."""
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    thick = max(2, int(round(min(w, h) / 360)))
    font_scale = max(0.5, min(w, h) / 900)

    pose = {(int(r.fencer), int(r.frame)): r._asdict()
            for r in smoothed.itertuples(index=False)}
    feat = ({} if features is None else
            {(int(r.fencer), int(r.frame)): r._asdict()
             for r in features.itertuples(index=False)})
    fencers = sorted(smoothed["fencer"].unique()) if len(smoothed) else []

    frame_idx = 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        for fid in fencers:
            row = pose.get((fid, frame_idx))
            if row is None:
                continue
            color = COLORS[fid % len(COLORS)]
            for a, b in SKELETON:
                pa, pb = _p(row, a), _p(row, b)
                if pa and pb:
                    cv2.line(img, pa, pb, color, thick, cv2.LINE_AA)
            for name in ("l_wrist", "r_wrist", "l_ankle", "r_ankle", "l_knee", "r_knee"):
                pt = _p(row, name)
                if pt:
                    cv2.circle(img, pt, thick + 2, color, -1, cv2.LINE_AA)

            anchor = _p(row, "nose") or _p(row, "l_shoulder") or _p(row, "r_shoulder")
            if anchor is None:
                continue
            text = [f"Fencer {fid}"]
            if labels is not None and (fid, frame_idx) in labels:
                text[0] += f": {labels[(fid, frame_idx)].upper()}"
            fr = feat.get((fid, frame_idx))
            if fr is not None:
                text.append(f"knee {fr['front_knee_deg']:.0f}deg  "
                            f"hip v {fr['hip_vel']:+.1f}/s")
            x, y = anchor[0] - 60, max(20, anchor[1] - 40 - 28 * len(text))
            for i, t in enumerate(text):
                yy = y + int(i * 30 * font_scale)
                cv2.putText(img, t, (x, yy), cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                            (0, 0, 0), thick + 3, cv2.LINE_AA)
                cv2.putText(img, t, (x, yy), cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                            color, thick, cv2.LINE_AA)
        # Time stamp in the corner so labellers can read exact times
        stamp = f"t = {frame_idx / fps:7.3f} s   frame {frame_idx}"
        cv2.putText(img, stamp, (12, int(32 * font_scale) + 8), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
        cv2.putText(img, stamp, (12, int(32 * font_scale) + 8), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, (255, 255, 255), thick, cv2.LINE_AA)
        writer.write(img)
        frame_idx += 1
    cap.release()
    writer.release()


def plot_features(features, out_path):
    """Plot the key features over time, one column per fencer."""
    plt.rcParams.update({"font.size": 9, "savefig.dpi": 300, "savefig.bbox": "tight"})
    keys = [("front_knee_deg", "Front knee (deg)"),
            ("stance_width", "Stance width (torso)"),
            ("arm_extension", "Arm extension (torso)"),
            ("hip_vel", "Hip velocity (torso/s)")]
    fencers = sorted(features["fencer"].unique())
    fig, axes = plt.subplots(len(keys), len(fencers), sharex=True, squeeze=False,
                             figsize=(4.5 * len(fencers), 1.6 * len(keys)))
    for j, fid in enumerate(fencers):
        d = features[features.fencer == fid]
        for i, (k, label) in enumerate(keys):
            ax = axes[i, j]
            ax.plot(d.time_s, d[k], lw=1)
            ax.set_ylabel(label if j == 0 else "")
            ax.grid(alpha=0.3)
        axes[0, j].set_title(f"Fencer {fid}")
        axes[-1, j].set_xlabel("Time (s)")
    fig.savefig(out_path)
    plt.close(fig)
