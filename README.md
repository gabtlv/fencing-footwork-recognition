# Fencing Footwork Recognition

CPS 843 (Introduction to Computer Vision) final project, Toronto Metropolitan University, Fall 2026.

**Team:** Gabrell Talavera, [Teammate 2], [Teammate 3]

Given an ordinary video of a fencer, the system tracks their body with a pretrained pose estimator and labels the footwork they are doing frame by frame (en garde, advance, retreat, lunge, ...). The output is the input video with each fencer's skeleton and predicted move drawn on top.

## Pipeline

```
video ──► YOLO-Pose + ByteTrack ──► keep the fencers ──► gap filling + Savitzky–Golay
      ──► fencing features (angles, stance, velocities) ──► classifier ──► labelled overlay video
```

| Stage | File | Status |
|---|---|---|
| Pose estimation and tracking | `src/pose_extract.py` | done |
| Smoothing | `src/smoothing.py` | done |
| Features | `src/features.py` | done |
| Overlay video and plots | `src/overlay.py` | done |
| Labelling format | `labels/` | done |
| Training windows from labels | `src/dataset.py` | done |
| Classifiers (rules / SVM / RF / TCN) | `src/classifiers.py` | done |
| Evaluation, tables and figures | `src/evaluate.py` | done |
| Labelled demo video | `src/predict.py` | done |

## Setup

Python 3.10–3.12 is recommended.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
pip install torch          # optional, only for the TCN model
```

The pose weights (`yolo11n-pose.pt`, about 6 MB) download automatically on the first run.

## Usage

Put videos in `data/videos/` (this folder is git-ignored, so videos are never committed), then:

```bash
# one video, two fencers on a strip
python src/run_pipeline.py data/videos/bout01.mp4

# a whole folder of single-fencer drill clips, more accurate pose model
python src/run_pipeline.py data/videos/ --fencers 1 --model yolo11m-pose.pt
```

Each video gets a folder in `outputs/<video name>/`:

| File | Contents |
|---|---|
| `keypoints_raw.csv` | every tracked person, 17 COCO keypoints (x, y, confidence) per frame |
| `keypoints_smooth.csv` | the selected fencers after gap filling and smoothing |
| `features.csv` | per-frame features, one row per fencer per frame |
| `features.png` | time-series plot of the main features |
| `overlay.mp4` | video with skeletons and live feature readouts |
| `info.json` | fps, resolution and the settings used |

Useful options: `--fencers 1|2`, `--facing left|right` (single-fencer clips if auto-detection is wrong), `--model yolo11{n,s,m,l,x}-pose.pt`, `--device 0` (GPU), `--no-video` (faster).

Already ran a video and only want to redo the steps after pose estimation (much faster)? Add `--reuse-raw`.

**Competition footage:** the fencers are picked out automatically. People in white kit (this removes the referee) whose feet are on the grey metallic strip (this removes spectators) are kept, then followed frame by frame using position and apparent size.

## Training and evaluation

1. Label the clips in `labels/labels.csv` (format: `labels/labels_template.csv`, definitions: `labels/MOVES.md`). Fill in the `person` column with the fencer's name so the evaluation can hold out whole people.
2. Train and evaluate every model:

```bash
python src/evaluate.py --labels labels/labels.csv
# also test drills -> competition transfer:
python src/evaluate.py --labels labels/labels.csv --test-videos "Jose McMaster A 1" "Ved McMaster A 3"
```

This writes `results/`: `results_table.tex` (accuracy and macro-F1 per model, leave-one-person-out), `transfer_table.tex`, `dataset_summary.tex`, `per_class_f1.csv`, `confusion_*.png`, `feature_importance.png`, and `model.joblib` (the best model).

3. Make the labelled demo video:

```bash
python src/predict.py "data/videos/Jose McMaster A 1.mp4"
```

which writes `outputs/<video>/labelled.mp4` and `predictions.csv`.

Models compared (all on 0.5 s windows of the features below):
- **Rule-based:** fencing rules (e.g. lunge = front knee bends + stance widens + fast forward hips), with thresholds tuned on the training folds
- **SVM (RBF)** and **random forest** on window statistics (mean, std, min, max, change)
- **TCN:** a small dilated 1D convolutional network on the feature sequence (needs PyTorch, skipped if not installed)

## Features

All lengths are divided by the fencer's torso length and all horizontal directions are flipped so that "forward" is positive. That way the features do not depend on the fencer's size, distance from the camera or which way they face.

| Feature | Meaning |
|---|---|
| `front_knee_deg`, `back_knee_deg` | interior knee angles |
| `sword_elbow_deg`, `arm_extension` | sword-arm bend and forward reach |
| `stance_width` | horizontal distance between the feet |
| `foot_order` | signed version, negative when the back foot passes the front foot (flèche) |
| `hip_height` | hips above ankles (drops in a lunge) |
| `torso_lean_deg` | forward lean of the torso |
| `hip_vel`, `hip_acc` | forward velocity and acceleration of the hips (torso lengths/s) |
| `front_ankle_vel`, `back_ankle_vel` | forward velocity of each foot |

## Labelling

See `labels/MOVES.md` for the move definitions and `labels/labels_template.csv` for the format: one row per action, with the video name, fencer id, start and end time in seconds, and the move.

## Filming guidelines

- 60 fps or higher, camera on a tripod, side-on to the strip at hip height
- Fencer at least a third of the frame height, good lighting, plain background if possible
- For training clips: one fencer, one move type per clip, several repetitions

## Data and privacy

Videos are not included in this repository. Footage was recorded with the consent of the people filmed. Any public clips used are listed with their source URLs in `labels/sources.csv`.

## References

- K. Zhu, A. Wong, J. McPhee, "FenceNet: Fine-grained Footwork Recognition in Fencing," CVPR Workshops, 2022.
- F. Malawski, B. Kwolek, "Recognition of action dynamics in fencing using multimodal cues," *Image and Vision Computing*, 2018.
- Z. Chen, Z. Wang, "FERA: A Pose-Based Semantic Pipeline for Automated Foil Fencing Refereeing," arXiv:2509.18527, 2025.
- Ultralytics YOLO pose models and ByteTrack tracker, https://github.com/ultralytics/ultralytics
