"""
Step 3: turn smoothed keypoints into fencing-meaningful features.

Pixel coordinates depend on the fencer's size, distance from the camera and
position in the frame, so every length is divided by the fencer's torso
length (shoulder-centre to hip-centre, median over the clip), and every
horizontal direction is multiplied by the fencer's facing direction
(+1 = facing right, -1 = facing left). After this, "forward" is always
positive and distances are measured in torso lengths.

Per-frame features (one row per fencer per frame):
  front_knee_deg, back_knee_deg   interior knee angles
  sword_elbow_deg                 elbow angle of the forward (sword) arm
  arm_extension                   forward reach of the sword wrist past the shoulder
  stance_width                    horizontal ankle-to-ankle distance
  foot_order                      signed version: < 0 when the back foot passes
                                  the front foot (fleche crossover)
  hip_height                      height of hips above the ankles (drops in a lunge)
  torso_lean_deg                  forward lean of the torso from vertical
  hip_vel, hip_acc                forward velocity / acceleration of the hips
  front_ankle_vel, back_ankle_vel forward velocity of each foot
All velocities are in torso lengths per second.
"""
import numpy as np
import pandas as pd


def _pt(df, name):
    return df[[f"{name}_x", f"{name}_y"]].to_numpy(dtype=float)


def joint_angle(a, b, c):
    """Interior angle ABC in degrees for arrays of 2D points (N, 2):
    theta = arccos( (BA . BC) / (|BA| |BC|) )."""
    ba, bc = a - b, c - b
    cos = np.sum(ba * bc, axis=1) / (np.linalg.norm(ba, axis=1)
                                     * np.linalg.norm(bc, axis=1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def estimate_facing(track):
    """+1 if the fencer faces the right of the frame, -1 if left.

    In a side view the nose sits in front of the ears, so the sign of
    (nose_x - ear_centre_x), taken as a median over the clip, gives the
    facing direction. Falls back to the sign of the forward wrist offset."""
    ear_x = track[["l_ear_x", "r_ear_x"]].mean(axis=1)
    d = (track["nose_x"] - ear_x).median()
    if np.isnan(d) or abs(d) < 1e-6:
        sh_x = track[["l_shoulder_x", "r_shoulder_x"]].mean(axis=1)
        wr_x = track[["l_wrist_x", "r_wrist_x"]].max(axis=1)
        d = (wr_x - sh_x).median()
    return 1.0 if (np.isnan(d) or d >= 0) else -1.0


def compute_features(track, fps, facing=None):
    """Features for ONE fencer's smoothed track (rows ordered by frame)."""
    track = track.sort_values("frame").reset_index(drop=True)
    f = estimate_facing(track) if facing is None else float(facing)

    sh_mid = (_pt(track, "l_shoulder") + _pt(track, "r_shoulder")) / 2
    hip_mid = (_pt(track, "l_hip") + _pt(track, "r_hip")) / 2
    torso = np.linalg.norm(sh_mid - hip_mid, axis=1)
    scale = np.nanmedian(torso) if np.isfinite(torso).any() else np.nan

    # Lead leg and sword arm are fixed for the whole clip (decided by the
    # median position), NOT re-chosen every frame. Otherwise the "front" foot
    # would swap during a fleche and the foot crossover could never be seen.
    la, ra = _pt(track, "l_ankle"), _pt(track, "r_ankle")
    left_lead = np.nanmedian((la[:, 0] - ra[:, 0]) * f) > 0
    left_front = np.full(len(track), bool(left_lead))
    def pick(left_name, right_name, left_mask):
        L, R = _pt(track, left_name), _pt(track, right_name)
        return np.where(left_mask[:, None], L, R), np.where(left_mask[:, None], R, L)

    fh, bh = pick("l_hip", "r_hip", left_front)
    fk, bk = pick("l_knee", "r_knee", left_front)
    fa, ba = pick("l_ankle", "r_ankle", left_front)

    lw, rw = _pt(track, "l_wrist"), _pt(track, "r_wrist")
    left_sword = np.full(len(track), bool(np.nanmedian((lw[:, 0] - rw[:, 0]) * f) > 0))
    ss, _ = pick("l_shoulder", "r_shoulder", left_sword)
    se, _ = pick("l_elbow", "r_elbow", left_sword)
    sw, _ = pick("l_wrist", "r_wrist", left_sword)

    ankle_mid_y = (fa[:, 1] + ba[:, 1]) / 2
    torso_vec = sh_mid - hip_mid                          # image y points down
    lean = np.degrees(np.arctan2(torso_vec[:, 0] * f, -torso_vec[:, 1]))

    dt = 1.0 / fps
    fwd = lambda x: np.gradient(x * f, dt) / scale       # forward velocity

    feats = pd.DataFrame({
        "frame": track["frame"].to_numpy(),
        "time_s": track["frame"].to_numpy() / fps,
        "front_knee_deg": joint_angle(fh, fk, fa),
        "back_knee_deg": joint_angle(bh, bk, ba),
        "sword_elbow_deg": joint_angle(ss, se, sw),
        "arm_extension": (sw[:, 0] - ss[:, 0]) * f / scale,
        "stance_width": np.abs(fa[:, 0] - ba[:, 0]) / scale,
        # signed: positive = lead foot in front, negative = feet crossed (fleche)
        "foot_order": (fa[:, 0] - ba[:, 0]) * f / scale,
        "hip_height": (ankle_mid_y - hip_mid[:, 1]) / scale,
        "torso_lean_deg": lean,
        "hip_vel": fwd(hip_mid[:, 0]),
        "front_ankle_vel": fwd(fa[:, 0]),
        "back_ankle_vel": fwd(ba[:, 0]),
    })
    feats["hip_acc"] = np.gradient(feats["hip_vel"].to_numpy(), dt)
    feats["facing"] = f
    feats["torso_px"] = scale
    return feats


def compute_all(smoothed, fps, facing=None):
    """Features for every fencer. `facing` may be None (estimate per fencer),
    a number (+1/-1 for everyone) or a dict {fencer: +1/-1}."""
    parts = []
    for fencer, track in smoothed.groupby("fencer"):
        fval = facing.get(fencer) if isinstance(facing, dict) else facing
        fc = compute_features(track, fps, fval)
        fc.insert(0, "fencer", fencer)
        parts.append(fc)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
