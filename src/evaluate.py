"""
Train and evaluate every classifier, and write the report's tables/figures.

    python src/evaluate.py --labels labels/labels.csv
    python src/evaluate.py --labels labels/labels.csv --test-videos "Jose McMaster A 1" "Ved McMaster A 3"

Protocol: leave-one-person-out cross-validation on all labelled videos
NOT listed in --test-videos (each fencer is the test set once, the model
never sees that person during training). If --test-videos is given, every
model is also trained on all other videos and tested on those videos
(e.g. drills -> competition transfer).

Writes to results/:
  results_table.csv / .tex      accuracy and macro-F1 (mean +- std over folds)
  per_class_f1.csv              F1 of each class for each model
  transfer_table.csv / .tex     (if --test-videos) transfer results
  confusion_<model>.png         confusion matrix of each model (all folds pooled)
  feature_importance.png        top features of the random forest
  dataset_summary.csv / .tex    windows per class, people, videos
  model.joblib                  best model retrained on all data (for predict.py)
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, f1_score, confusion_matrix,
                             ConfusionMatrixDisplay)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset import build_dataset, stats_names               # noqa: E402
from classifiers import MODELS                                # noqa: E402

CLASS_ORDER = ["en_garde", "advance", "retreat", "lunge", "recovery", "fleche"]


def ordered(labels):
    present = set(labels)
    return [c for c in CLASS_ORDER if c in present] + sorted(present - set(CLASS_ORDER))


def subset(data, mask):
    return {k: v[mask] for k, v in data.items()}


def X_of(data, kind):
    return data["X_stats"] if kind == "stats" else data["X_seq"]


def lopo(data, models):
    """Leave-one-person-out. Returns fold scores and pooled predictions."""
    people = np.unique(data["person"])
    if len(people) < 2:
        raise SystemExit("Need labelled actions from at least 2 different people "
                         "for leave-one-person-out evaluation.")
    folds, pooled = [], {m: np.empty(len(data["y"]), dtype=object) for m in models}
    for p in people:
        te = data["person"] == p
        tr = ~te
        if len(np.unique(data["y"][tr])) < 2:
            continue
        for name, (make, kind) in models.items():
            clf = make().fit(X_of(data, kind)[tr], data["y"][tr])
            pred = clf.predict(X_of(data, kind)[te])
            pooled[name][te] = pred
            folds.append({"model": name, "person": p, "n": int(te.sum()),
                          "acc": accuracy_score(data["y"][te], pred),
                          "f1": f1_score(data["y"][te], pred, average="macro", zero_division=0)})
        print(f"  fold done: test person = {p} ({int(te.sum())} windows)")
    return pd.DataFrame(folds), pooled


def fmt(m, s):
    return f"{m:.1f} $\\pm$ {s:.1f}"


def write_tex_table(df, path, caption_cols, first="Method"):
    lines = ["\\begin{tabular}{@{}l" + "c" * (len(caption_cols)) + "@{}}", "\\toprule",
             first + " & " + " & ".join(caption_cols) + " \\\\", "\\midrule"]
    for _, r in df.iterrows():
        lines.append(" & ".join(str(v) for v in r.values) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    Path(path).write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", default="labels/labels.csv")
    ap.add_argument("--outputs", default="outputs", help="folder written by run_pipeline.py")
    ap.add_argument("--out", default="results")
    ap.add_argument("--test-videos", nargs="*", default=[],
                    help="videos held out entirely for a transfer test")
    ap.add_argument("--window", type=float, default=0.5, help="window length (s)")
    ap.add_argument("--models", nargs="*", default=list(MODELS), help="subset of models to run")
    ap.add_argument("--group", choices=["person", "video"], default="person",
                    help="hold out one person at a time (default) or one clip at a time "
                         "(use 'video' when all clips show the same fencer)")
    ap.add_argument("--report-dir", default=None,
                    help="also copy the .tex tables and key figures here (the report folder)")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    models = {k: v for k, v in MODELS.items() if k in args.models}
    data = build_dataset(args.labels, args.outputs, window_s=args.window)
    unit = "People"
    if args.group == "video":
        # Leave-one-CLIP-out: every window of a clip stays on the same side
        data["person"] = data["video"].copy()
        unit = "Clips"

    is_test = np.isin(data["video"], args.test_videos)
    dev, test = subset(data, ~is_test), subset(data, is_test)
    classes = ordered(dev["y"])

    # ---- dataset summary
    summ = (pd.DataFrame({"class": dev["y"], "person": dev["person"]})
              .groupby("class").agg(windows=("person", "size"), people=("person", "nunique"))
              .reindex(classes))
    summ.loc["Total"] = [len(dev["y"]), len(np.unique(dev["person"]))]
    summ.to_csv(out / "dataset_summary.csv")
    summ.index = [c.replace("_", " ").capitalize() if c != "Total" else c for c in summ.index]
    write_tex_table(summ.reset_index(), out / "dataset_summary.tex", ["Windows", unit],
                    first="Action")
    print(summ)

    # ---- leave-one-person-out
    print(f"Leave-one-{unit[:-1].lower()}-out over {len(np.unique(dev['person']))} {unit.lower()} ...")
    folds, pooled = lopo(dev, models)
    folds.to_csv(out / "folds.csv", index=False)
    agg = folds.groupby("model", sort=False).agg(acc_m=("acc", "mean"), acc_s=("acc", "std"),
                                                 f1_m=("f1", "mean"), f1_s=("f1", "std")).fillna(0)
    table = pd.DataFrame({
        "Method": agg.index,
        "Accuracy (%)": [fmt(100 * m, 100 * s) for m, s in zip(agg.acc_m, agg.acc_s)],
        "Macro-F1": [f"{m:.2f} $\\pm$ {s:.2f}" for m, s in zip(agg.f1_m, agg.f1_s)],
    })
    table.to_csv(out / "results_table.csv", index=False)
    write_tex_table(table, out / "results_table.tex", ["Accuracy (\\%)", "Macro-F1"])
    print(table.to_string(index=False))

    per_class = pd.DataFrame({m: f1_score(dev["y"], pooled[m], labels=classes, average=None,
                                          zero_division=0) for m in models}, index=classes)
    per_class.round(3).to_csv(out / "per_class_f1.csv")

    for m in models:
        cm = confusion_matrix(dev["y"], pooled[m], labels=classes, normalize="true")
        fig, ax = plt.subplots(figsize=(4.2, 3.6))
        ConfusionMatrixDisplay(cm, display_labels=[c.replace("_", " ") for c in classes]).plot(
            ax=ax, cmap="Blues", values_format=".2f", colorbar=False)
        ax.set_title(m, fontsize=10)
        plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
        fig.tight_layout()
        fig.savefig(out / f"confusion_{m.split()[0].lower().replace('-', '_')}.png", dpi=300)
        plt.close(fig)

    # ---- random forest feature importance
    if "Random forest" in models:
        rf = models["Random forest"][0]().fit(dev["X_stats"], dev["y"])
        imp = pd.Series(rf[-1].feature_importances_, index=stats_names()).nlargest(15)[::-1]
        fig, ax = plt.subplots(figsize=(4.5, 3.8))
        ax.barh([s.replace("__", " ") for s in imp.index], imp.values)
        ax.set_xlabel("Importance")
        ax.set_title("Random forest: top 15 features", fontsize=10)
        fig.tight_layout()
        fig.savefig(out / "feature_importance.png", dpi=300)
        plt.close(fig)

    # ---- transfer test (e.g. drills -> competition)
    if len(test["y"]):
        rows = []
        for name, (make, kind) in models.items():
            clf = make().fit(X_of(dev, kind), dev["y"])
            pred = clf.predict(X_of(test, kind))
            rows.append({"Method": name,
                         "Accuracy (%)": f"{100 * accuracy_score(test['y'], pred):.1f}",
                         "Macro-F1": f"{f1_score(test['y'], pred, average='macro', zero_division=0):.2f}"})
        tt = pd.DataFrame(rows)
        tt.to_csv(out / "transfer_table.csv", index=False)
        write_tex_table(tt, out / "transfer_table.tex", ["Accuracy (\\%)", "Macro-F1"])
        print("Transfer test on", ", ".join(args.test_videos))
        print(tt.to_string(index=False))

    # ---- save the best model, retrained on all development data
    best = agg.f1_m.idxmax()
    make, kind = models[best]
    final = make().fit(X_of(dev, kind), dev["y"])
    joblib.dump({"model": final, "kind": kind, "name": best, "window_s": args.window,
                 "classes": classes}, out / "model.joblib")
    (out / "summary.json").write_text(json.dumps(
        {"best_model": best, "people": int(len(np.unique(dev["person"]))),
         "windows": int(len(dev["y"])), "window_s": args.window}, indent=2))
    print(f"Best model: {best} -> {out / 'model.joblib'}")

    # Figures the report includes under fixed names
    tag = lambda m: m.split()[0].lower().replace("-", "_")
    shutil.copy(out / f"confusion_{tag(best)}.png", out / "confusion_best.png")
    if args.report_dir:
        rd = Path(args.report_dir)
        rd.mkdir(parents=True, exist_ok=True)
        for f in ["results_table.tex", "transfer_table.tex", "dataset_summary.tex",
                  "confusion_best.png", "feature_importance.png"]:
            if (out / f).exists():
                shutil.copy(out / f, rd / f)
        (rd / "best_model.tex").write_text(best + "\\endinput\n")
        print(f"Copied tables and figures to {rd}")


if __name__ == "__main__":
    main()
