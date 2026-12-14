"""
COCO-17 keypoint layout used by YOLO-Pose, plus small helpers shared by the
other modules. Every module refers to joints by name through this file, so
switching pose models later only means editing this mapping.
"""

KP_NAMES = [
    "nose", "l_eye", "r_eye", "l_ear", "r_ear",
    "l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist",
    "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle",
]
KP = {name: i for i, name in enumerate(KP_NAMES)}

# Bones drawn on the overlay video (pairs of joint names)
SKELETON = [
    ("l_shoulder", "r_shoulder"), ("l_hip", "r_hip"),
    ("l_shoulder", "l_hip"), ("r_shoulder", "r_hip"),
    ("l_shoulder", "l_elbow"), ("l_elbow", "l_wrist"),
    ("r_shoulder", "r_elbow"), ("r_elbow", "r_wrist"),
    ("l_hip", "l_knee"), ("l_knee", "l_ankle"),
    ("r_hip", "r_knee"), ("r_knee", "r_ankle"),
    ("nose", "l_eye"), ("nose", "r_eye"), ("l_eye", "l_ear"), ("r_eye", "r_ear"),
]


def kp_columns():
    """Column names for one person's keypoints in the CSV files:
    nose_x, nose_y, nose_c, l_eye_x, ..."""
    cols = []
    for name in KP_NAMES:
        cols += [f"{name}_x", f"{name}_y", f"{name}_c"]
    return cols
