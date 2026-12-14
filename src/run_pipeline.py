"""
Run the full extraction pipeline on one video, or on every video in a folder.

    python src/run_pipeline.py data/videos/clip01.mp4
    python src/run_pipeline.py data/videos/ --fencers 1 --model yolo11m-pose.pt

For each video `<name>` this writes, into outputs/<name>/:
    keypoints_raw.csv       every tracked person, unfiltered
    keypoints_smooth.csv    selected fencers after gap filling + smoothing
    features.csv            per-frame fencing features (see features.py)
    features.png            feature time-series plot
    overlay.mp4             video with skeletons and live readouts
    info.json               fps, resolution, settings used
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd                                            # noqa: E402
from pose_extract import (run_pose_tracking, select_fencers,   # noqa: E402
                          read_video_info, add_appearance_scores)
from smoothing import smooth_all                               # noqa: E402
from features import compute_all                               # noqa: E402
from overlay import render_overlay, plot_features              # noqa: E402

VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}


def process(video, out_root, args):
    video = Path(video)
    out = Path(out_root) / video.stem
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    raw_csv = out / "keypoints_raw.csv"
    if args.reuse_raw and raw_csv.exists():
        # Skip the slow pose step and re-run only selection onwards
        print(f"[{video.name}] reusing {raw_csv.name}")
        raw, info = pd.read_csv(raw_csv), read_video_info(video)
        if "on_strip" not in raw:
            raw = add_appearance_scores(raw, video)
            raw.to_csv(raw_csv, index=False)
    else:
        print(f"[{video.name}] pose estimation + tracking ...")
        raw, info = run_pose_tracking(video, args.model, args.conf, args.imgsz, args.device)
        raw.to_csv(raw_csv, index=False)
    if raw.empty:
        print(f"[{video.name}] no people detected - skipped")
        return

    use_app = args.kit_filter == "on" or (args.kit_filter == "auto" and args.fencers == 2)
    sel = select_fencers(raw, info["n_frames"], args.fencers, fps=info["fps"],
                         appearance=use_app)
    sm = smooth_all(sel, info["fps"], conf_thr=args.kp_conf,
                    max_gap_s=args.max_gap, window_s=args.window)
    sm.to_csv(out / "keypoints_smooth.csv", index=False)

    # Facing: with two fencers on a strip, the left one faces right (+1) and
    # the right one faces left (-1). Otherwise estimate it, or use --facing.
    if args.facing != "auto":
        facing = 1.0 if args.facing == "right" else -1.0
    elif sm["fencer"].nunique() == 2:
        facing = {0: 1.0, 1: -1.0}
    else:
        facing = None
    feats = compute_all(sm, info["fps"], facing)
    feats.to_csv(out / "features.csv", index=False)

    if not args.no_plot:
        plot_features(feats, out / "features.png")
    if not args.no_video:
        print(f"[{video.name}] rendering overlay ...")
        render_overlay(video, out / "overlay.mp4", sm, feats)

    info.update(vars(args) | {"video": str(video), "seconds": round(time.time() - t0, 1),
                              "fencers_found": int(sm["fencer"].nunique())})
    info.pop("input", None)
    (out / "info.json").write_text(json.dumps(info, indent=2, default=str))
    print(f"[{video.name}] done in {info['seconds']} s -> {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="video file or folder of videos")
    ap.add_argument("--out", default="outputs", help="output root folder")
    ap.add_argument("--model", default="yolo11n-pose.pt",
                    help="YOLO pose weights (n = fastest, m/l/x = more accurate)")
    ap.add_argument("--fencers", type=int, default=2, help="people to keep (1 or 2)")
    ap.add_argument("--facing", choices=["auto", "left", "right"], default="auto",
                    help="direction the fencer faces (single-fencer clips)")
    ap.add_argument("--conf", type=float, default=0.25, help="person detection threshold")
    ap.add_argument("--kp-conf", type=float, default=0.3, help="keypoint confidence threshold")
    ap.add_argument("--max-gap", type=float, default=0.15, help="longest gap to fill (s)")
    ap.add_argument("--window", type=float, default=0.15, help="Savitzky-Golay window (s)")
    ap.add_argument("--imgsz", type=int, default=960, help="inference image size")
    ap.add_argument("--device", default=None, help="e.g. cpu, 0 (GPU), mps")
    ap.add_argument("--no-video", action="store_true", help="skip overlay.mp4")
    ap.add_argument("--no-plot", action="store_true", help="skip features.png")
    ap.add_argument("--kit-filter", choices=["auto", "on", "off"], default="auto",
                    help="keep only people in white kit standing on the strip "
                         "(auto = on for 2-fencer bouts, off for single-fencer drills)")
    ap.add_argument("--reuse-raw", action="store_true",
                    help="reuse outputs/<video>/keypoints_raw.csv instead of re-running pose")
    args = ap.parse_args()

    src = Path(args.input)
    videos = ([p for p in sorted(src.iterdir()) if p.suffix.lower() in VIDEO_EXT]
              if src.is_dir() else [src])
    if not videos:
        sys.exit(f"No videos found in {src}")
    for v in videos:
        process(v, args.out, args)


if __name__ == "__main__":
    main()
