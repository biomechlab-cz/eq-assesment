"""Baseline multi-task dual-path benchmark.

Trains the BaselineModel (exercise classification + quality assessment) via LOSO.
Tests multiple window sizes and alpha values.

Usage:
    python experiments/train_baseline.py
"""

import json
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import torch

from utils.models.baseline import BaselineModel
from utils.quality_training import ALL_CRITERIA
from utils.baseline_training import (
    DEFAULT_BASELINE_CONFIG,
    DEVICE,
    compute_baseline_metrics,
    load_baseline_data,
    run_baseline_loso,
)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
DATA_DIR = os.path.join(os.path.dirname(__file__), "../../data/processed")

WINDOW_SIZES = ["2s", "3s", "4s", "5s"]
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
         quality_targets, quality_mask, participants, le) = load_baseline_data(ws, DATA_DIR)
        n_classes = len(le.classes_)
        n_criteria = len(ALL_CRITERIA)
        print(f"  Samples: {len(y)}, Classes: {n_classes}, Criteria: {n_criteria}")

        for alpha in ALPHAS:
            fname = f"baseline_alpha{alpha}_{ws}.json"
            fpath = os.path.join(RESULTS_DIR, fname)

            if os.path.exists(fpath):
                with open(fpath) as f:
                    m = json.load(f)
                print(f"  SKIP alpha={alpha}/{ws} (exists, "
                      f"ex_acc={m['exercise']['accuracy']}, "
                      f"q_f1={m['quality']['overall_macro_f1']})")
                continue

            config = DEFAULT_BASELINE_CONFIG.copy()
            config["alpha"] = alpha

            print(f"\n{'='*60}")
            print(f"Baseline MultiTask | Window: {ws} | Alpha: {alpha}")
            print(f"{'='*60}")

            def model_factory(nc=n_classes, ncrit=n_criteria):
                return BaselineModel(
                    n_channels=20, n_features=302,
                    n_classes=nc, n_criteria=ncrit,
                )

            t0 = time.time()
            exercise_results, quality_results = run_baseline_loso(
                model_factory,
                windows, features, y, exercise_labels_str,
                quality_targets, quality_mask, participants,
                config=config, device=DEVICE,
            )
            elapsed = time.time() - t0

            metrics = compute_baseline_metrics(exercise_results, quality_results, le)
            metrics["model"] = "Baseline-MultiTask"
            metrics["window"] = ws
            metrics["alpha"] = alpha
            metrics["n_samples"] = len(y)
            metrics["training_time_s"] = round(elapsed, 1)

            with open(fpath, "w") as f:
                json.dump(metrics, f, indent=2)

            ex = metrics["exercise"]
            q = metrics["quality"]
            print(f"\nExercise: acc={ex['accuracy']:.4f}, F1={ex['macro_f1']:.4f}")
            print(f"Quality:  overall_F1={q['overall_macro_f1']:.4f}")
            for ex_name, ex_m in q["per_exercise"].items():
                print(f"  {ex_name}: F1={ex_m['macro_f1']:.4f}")
            print(f"Time: {elapsed:.1f}s")

    print("\nDone!")


if __name__ == "__main__":
    main()
