"""
Step 1 of the pipeline: video -> raw 2D keypoints for every tracked person.

A pretrained YOLO-Pose model detects people and their 17 COCO keypoints in
each frame, and a multi-object tracker (ByteTrack) links detections across
frames so each person keeps the same track id. Nothing here is trained by us.

Fencing videos often contain referees, coaches and fencers on other strips,
so after the full pass we keep only the K "main" tracks (default K = 2): the
people who are both large in the frame and present for most of the video.
They are renamed fencer 0 (left side of the frame) and fencer 1 (right side).
"""
import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

from keypoints import KP_NAMES, KP, kp_columns


def read_video_info(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return {"fps": fps, "n_frames": n, "width": w, "height": h}


def kit_whiteness(hsv, kxy, box):
    """Fraction of torso pixels that are white (low saturation, high value).

    Fencers wear white jackets; referees, coaches and most spectators do
    not. The torso region is the box spanned by the shoulders and hips."""
    pts = kxy[[KP["l_shoulder"], KP["r_shoulder"], KP["l_hip"], KP["r_hip"]]]
    pts = pts[(pts > 0).all(axis=1)]
    if len(pts) >= 3 and np.ptp(pts[:, 1]) > 4:
        x0, y0 = pts.min(axis=0)
        x1, y1 = pts.max(axis=0)
        if x1 - x0 < 6:                      # side view: shoulders overlap
            cx, half = (x0 + x1) / 2, 0.15 * (box[2] - box[0])
            x0, x1 = cx - half, cx + half
    else:                                    # fall back to the box centre
        bw, bh = box[2] - box[0], box[3] - box[1]
        x0, x1 = box[0] + 0.3 * bw, box[2] - 0.3 * bw
        y0, y1 = box[1] + 0.2 * bh, box[1] + 0.5 * bh
    h, w = hsv.shape[:2]
    x0, x1 = int(max(0, x0)), int(min(w, x1))
    y0, y1 = int(max(0, y0)), int(min(h, y1))
    patch = hsv[y0:y1, x0:x1].reshape(-1, 3)
    if len(patch) == 0:
        return np.nan
    return float(np.mean((patch[:, 1] < 70) & (patch[:, 2] > 140)))


def strip_score(hsv, kxy, kc, box, conf_thr=0.3):
    """Fraction of floor pixels just below the ankles that look like the
    piste (metallic grey: low saturation, bright). Fencers stand on the
    strip; spectators stand on the surrounding (usually coloured) floor."""
    h_img, w_img = hsv.shape[:2]
    bh = box[3] - box[1]
    vals = []
    for name in ("l_ankle", "r_ankle"):
        j = KP[name]
        if kc[j] < conf_thr:
            continue
        x, y = kxy[j]
        x0, x1 = int(max(0, x - 0.04 * bh)), int(min(w_img, x + 0.04 * bh))
        y0, y1 = int(max(0, y + 0.02 * bh)), int(min(h_img, y + 0.08 * bh))
        patch = hsv[y0:y1, x0:x1].reshape(-1, 3)
        if len(patch):
            vals.append(np.mean((patch[:, 1] < 45) & (patch[:, 2] > 120)))
    return float(np.mean(vals)) if vals else np.nan


def add_appearance_scores(df, video_path):
    """Compute kit_white / on_strip for an existing keypoints_raw.csv
    (for CSVs made before these scores existed)."""
    df = df.copy()
    df["kit_white"], df["on_strip"] = np.nan, np.nan
    by_frame = {f: g for f, g in df.groupby("frame")}
    cap = cv2.VideoCapture(str(video_path))
    f = 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        if f in by_frame:
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            for idx, r in by_frame[f].iterrows():
                kxy = np.array([[r[f"{n}_x"], r[f"{n}_y"]] for n in KP_NAMES])
                kc = np.array([r[f"{n}_c"] for n in KP_NAMES])
                box = r[["box_x1", "box_y1", "box_x2", "box_y2"]].to_numpy(float)
                df.at[idx, "kit_white"] = kit_whiteness(hsv, kxy, box)
                df.at[idx, "on_strip"] = strip_score(hsv, kxy, kc, box)
        f += 1
    cap.release()
    return df


def run_pose_tracking(video_path, model_name="yolo11n-pose.pt", conf=0.25,
                      imgsz=960, device=None):
    """Run YOLO-Pose + ByteTrack over the whole video.

    Returns a long-format DataFrame with one row per (frame, person):
    frame, track_id, box_x1..box_y2, box_conf, then x/y/confidence per joint.
    """
    model = YOLO(model_name)
    info = read_video_info(video_path)
    rows = []
    stream = model.track(source=str(video_path), stream=True, persist=True,
                         tracker="bytetrack.yaml", conf=conf, imgsz=imgsz,
                         device=device, verbose=False)
    for frame_idx, res in enumerate(stream):
        if res.boxes is None or res.boxes.id is None or res.keypoints is None:
            continue
        ids = res.boxes.id.int().cpu().numpy()
        boxes = res.boxes.xyxy.cpu().numpy()
        bconf = res.boxes.conf.cpu().numpy()
        kxy = res.keypoints.xy.cpu().numpy()          # (people, 17, 2)
        kc = (res.keypoints.conf.cpu().numpy() if res.keypoints.conf is not None
              else np.ones(kxy.shape[:2]))           # (people, 17)
        hsv = cv2.cvtColor(res.orig_img, cv2.COLOR_BGR2HSV)
        for p in range(len(ids)):
            row = {"frame": frame_idx, "track_id": int(ids[p]),
                   "kit_white": kit_whiteness(hsv, kxy[p], boxes[p]),
                   "on_strip": strip_score(hsv, kxy[p], kc[p], boxes[p]),
                   "box_x1": boxes[p, 0], "box_y1": boxes[p, 1],
                   "box_x2": boxes[p, 2], "box_y2": boxes[p, 3],
                   "box_conf": float(bconf[p])}
            for j, name in enumerate(KP_NAMES):
                row[f"{name}_x"] = kxy[p, j, 0]
                row[f"{name}_y"] = kxy[p, j, 1]
                row[f"{name}_c"] = kc[p, j]
            rows.append(row)

    cols = ["frame", "track_id", "kit_white", "on_strip", "box_x1", "box_y1", "box_x2", "box_y2",
            "box_conf"] + kp_columns()
    df = pd.DataFrame(rows, columns=cols)
    df["time_s"] = df["frame"] / info["fps"]
    return df, info


def select_fencers(df, n_frames, max_people=2, fps=30.0, min_score=0.3, appearance=True,
                   max_jump=0.4, reacquire_s=0.5, max_gap=2.5):
    """Pick the fencers out of everyone the tracker found.

    Competition video contains referees, coaches and spectators, and the
    tracker's ids often break when fencers cross each other or someone
    walks past. So instead of trusting ids for the whole video we:
      1. keep only people who look like fencers: torso mostly white
         (fencing kit, removes referees) and feet on the grey metallic
         strip (removes spectators); scored per track by the median of
         whiteness x on-strip over its frames;
      2. start from the `max_people` tallest white people: the fencers on
         the filmed strip are the closest to the camera;
      3. follow each fencer frame by frame ("slots"), matching to the
         detection with the smallest change in hip position and apparent
         size (both relative to body height).
         A slot that loses its fencer for `reacquire_s` seconds re-attaches
         to the unclaimed white person of similar size who is closest to
         the other fencer (spectators stand away from the action).
      4. the two fencers are never more than `max_gap` body heights apart
         horizontally; if they are, the smaller one is treated as a wrong
         match (a spectator) and its slot is re-picked.
    With appearance=False (drills in normal clothes, no strip) step 1 is
    skipped and the largest people are followed.
    Slots are finally numbered left to right by median hip x.
    """
    if df.empty:
        return df.assign(fencer=pd.Series(dtype=int))
    d = df.copy()
    d["h"] = d.box_y2 - d.box_y1
    d["hx"] = (d.l_hip_x + d.r_hip_x) / 2
    d["hy"] = (d.l_hip_y + d.r_hip_y) / 2
    if appearance and "kit_white" in d:
        # "fencer-likeness" of each track = median over its frames of
        # (white kit) x (feet on the strip). Referees fail the first test,
        # spectators in white usually fail the second.
        fs = d["kit_white"].fillna(0)
        if "on_strip" in d:
            fs = fs * d["on_strip"].fillna(d["on_strip"].median())
        d["fscore"] = fs.groupby(d.track_id).transform("median")
        d = d[d.fscore >= min_score]
    else:
        d["fscore"] = 1.0
    if d.empty:
        return df.iloc[0:0].assign(fencer=pd.Series(dtype=int))

    by_frame = {f: g for f, g in d.groupby("frame")}

    slots = [None] * max_people          # last matched row for each slot
    lost = [0] * max_people
    reacq = int(reacquire_s * fps)
    chosen = []
    for f in range(int(d.frame.min()), int(d.frame.max()) + 1):
        g = by_frame.get(f)
        if g is None:
            lost = [l + 1 for l in lost]
            continue
        # most fencer-like and largest first
        free = g.assign(rank=g.fscore * g.h).sort_values("rank", ascending=False)
        taken = set()
        # match existing slots greedily, closest first
        pairs = []
        for k, last in enumerate(slots):
            if last is None:
                continue
            # cost = hip displacement + change in apparent size, both relative
            # to body height. The size term stops the near and far fencer
            # swapping when they overlap in an end-on camera view.
            dist = (np.hypot(free.hx - last.hx, free.hy - last.hy) / last.h
                    + np.abs(free.h - last.h) / last.h)
            for idx, dv in dist.items():
                pairs.append((dv, k, idx))
        done = set()
        for dv, k, idx in sorted(pairs):
            if k in done or idx in taken or dv > max_jump * (1 + lost[k] / fps):
                continue
            done.add(k); taken.add(idx)
            slots[k] = free.loc[idx]; lost[k] = 0
            chosen.append((idx, k))
        # Fencers on the same strip are never far apart horizontally. If the
        # two matched people are, the smaller one is a spectator the slot
        # drifted onto: release that slot so it is re-picked below.
        if max_people == 2 and len(done) == 2:
            a, b = slots
            if abs(a.hx - b.hx) > max_gap * max(a.h, b.h):
                k = 0 if a.h < b.h else 1
                bad = slots[k].name
                chosen = [c for c in chosen if c != (bad, k)]
                taken.discard(bad); done.discard(k)
                slots[k] = None; lost[k] = reacq

        for k in range(max_people):
            if k in done:
                continue
            lost[k] += 1
            if slots[k] is None or lost[k] > reacq:
                # Re-attach to an unclaimed white person. The two fencers
                # always stay close to each other on the strip, so prefer the
                # person nearest the OTHER fencer; spectators stand off to the
                # side. Without another fencer, fall back to the tallest.
                min_h = 0 if slots[k] is None else 0.85 * slots[k].h
                rest = [i for i in free.index
                        if i not in taken and free.at[i, "h"] >= min_h]
                others = [slots[j] for j in range(max_people)
                          if j != k and slots[j] is not None and lost[j] == 0]
                if rest and others:
                    o = others[0]
                    gap = {i: abs(free.at[i, "hx"] - o.hx) / o.h for i in rest}
                    rest = sorted([i for i in rest if gap[i] < max_gap], key=gap.get)
                if rest:
                    idx = rest[0]
                    taken.add(idx); slots[k] = free.loc[idx]; lost[k] = 0
                    chosen.append((idx, k))

    if not chosen:
        return df.iloc[0:0].assign(fencer=pd.Series(dtype=int))
    idx, k = zip(*chosen)
    out = d.loc[list(idx)].copy()
    out["fencer"] = list(k)
    order = out.groupby("fencer")["hx"].median().sort_values().index
    out["fencer"] = out.fencer.map({old: new for new, old in enumerate(order)})
    return (out.drop(columns=["h", "hx", "hy", "fscore", "rank"], errors="ignore")
               .sort_values(["fencer", "frame"]).reset_index(drop=True))
