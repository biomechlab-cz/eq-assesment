"""Focal multi-task dual-path benchmark.

Improvements over v1:
  - Focal loss for quality BCE (gamma=2.0)
  - Criteria filtering (excludes near-zero-variance criteria like toe_direction)
  - Exercise-conditioned quality head
  - Separate learning rates per model component
  - Gradient clipping
  - Data augmentation (amplitude scaling, Gaussian noise, feature dropout)
  - Per-criterion threshold tuning on validation set

Usage:
    python experiments/train_focal.py
"""

import json
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import torch

from utils.models.focal import FocalModel
from utils.quality_training import ALL_CRITERIA
from utils.focal_training import (
    DEFAULT_FOCAL_CONFIG,
    DEVICE,
    compute_focal_metrics,
    load_focal_data,
    run_focal_loso,
)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
DATA_DIR = os.path.join(os.path.dirname(__file__), "../../data/processed")

WINDOW_SIZES = ["3s", "5s"]
ALPHAS = [0.5, 1.0, 2.0]


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print(f"Device: {DEVICE}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Criteria: {len(ALL_CRITERIA)}")
    print()

    for ws in WINDOW_SIZES:
        print(f"Loading data for window={ws}...")
        (windows, features, exercise_labels_str, y,
         quality_targets, quality_mask, participants, le) = load_focal_data(ws, DATA_DIR)
        n_classes = len(le.classes_)
        n_criteria = len(ALL_CRITERIA)
        print(f"  Samples: {len(y)}, Classes: {n_classes}, Criteria: {n_criteria}")

        for alpha in ALPHAS:
            fname = f"focal_aug_alpha{alpha}_{ws}.json"
            fpath = os.path.join(RESULTS_DIR, fname)

            if os.path.exists(fpath):
                with open(fpath) as f:
                    m = json.load(f)
                print(f"  SKIP alpha={alpha}/{ws} (exists, "
                      f"ex_acc={m['exercise']['accuracy']}, "
                      f"q_f1={m['quality']['overall_macro_f1']})")
                continue

            config = DEFAULT_FOCAL_CONFIG.copy()
            config["alpha"] = alpha
            config["augment"] = True
            config["tune_thresholds"] = True

            print(f"\n{'='*60}")
            print(f"Focal MultiTask | Window: {ws} | Alpha: {alpha}")
            print(f"  focal_gamma={config['focal_gamma']}, "
                  f"augment={config['augment']}, "
                  f"tune_thresholds={config['tune_thresholds']}")
            print(f"{'='*60}")

            def model_factory(nc=n_classes, ncrit=n_criteria):
                return FocalModel(
                    n_channels=20, n_features=302,
                    n_classes=nc, n_criteria=ncrit,
                )

            t0 = time.time()
            exercise_results, quality_results, extra_info = run_focal_loso(
                model_factory,
                windows, features, y, exercise_labels_str,
                quality_targets, quality_mask, participants,
                config=config, device=DEVICE,
            )
            elapsed = time.time() - t0

            metrics = compute_focal_metrics(
                exercise_results, quality_results, le,
                active_criteria=extra_info.get("active_criteria"),
            )
            metrics["model"] = "Focal-aug-MultiTask"
            metrics["window"] = ws
            metrics["alpha"] = alpha
            metrics["n_samples"] = len(y)
            metrics["training_time_s"] = round(elapsed, 1)
            metrics["config"] = {
                "focal_gamma": config["focal_gamma"],
                "filter_criteria": config["filter_criteria"],
                "separate_lrs": config["separate_lrs"],
                "augment": config["augment"],
                "aug_amplitude": config["aug_amplitude"],
                "aug_noise_std": config["aug_noise_std"],
                "aug_feat_dropout": config["aug_feat_dropout"],
                "tune_thresholds": config["tune_thresholds"],
            }

            with open(fpath, "w") as f:
                json.dump(metrics, f, indent=2)

            ex = metrics["exercise"]
            q = metrics["quality"]
            print(f"\nExercise: acc={ex['accuracy']:.4f}, F1={ex['macro_f1']:.4f}")
            print(f"Quality:  overall_F1={q['overall_macro_f1']:.4f} "
                  f"(all={q['overall_macro_f1_all']:.4f})")
            if extra_info.get("filtered_criteria"):
                print(f"Filtered: {extra_info['filtered_criteria']}")
            for ex_name, ex_m in q["per_exercise"].items():
                print(f"  {ex_name}: F1={ex_m['macro_f1']:.4f}")
            print(f"Time: {elapsed:.1f}s")

    print("\nDone!")


if __name__ == "__main__":
    main()
