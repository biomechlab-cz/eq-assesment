"""Multimodal multi-task 4-path benchmark: signal + features + synergy + images.

Usage:
    python experiments/train_multimodal.py
"""

import json
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import torch

from utils.models.multimodal import MultimodalModel
from utils.quality_training import ALL_CRITERIA
from utils.multimodal_training import (
    DEFAULT_MULTIMODAL_CONFIG,
    DEVICE,
    compute_multimodal_metrics,
    load_multimodal_data,
    run_multimodal_loso,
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
        (windows, features, synergy, images, exercise_labels_str,
         y, quality_targets, quality_mask, participants, le) = load_multimodal_data(ws, DATA_DIR)
        n_classes = len(le.classes_)
        n_criteria = len(ALL_CRITERIA)
        n_synergy = synergy.shape[1]
        has_images = images is not None
        print(f"  Samples: {len(y)}, Synergy: {n_synergy}, Images: {has_images}")

        for alpha in ALPHAS:
            fname = f"multimodal_alpha{alpha}_{ws}.json"
            fpath = os.path.join(RESULTS_DIR, fname)

            if os.path.exists(fpath):
                with open(fpath) as f:
                    m = json.load(f)
                print(f"  SKIP alpha={alpha}/{ws} (exists, "
                      f"ex_acc={m['exercise']['accuracy']}, "
                      f"q_f1={m['quality']['overall_macro_f1']})")
                continue

            config = DEFAULT_MULTIMODAL_CONFIG.copy()
            config["alpha"] = alpha

            print(f"\n{'='*60}")
            print(f"Multimodal | Window: {ws} | Alpha: {alpha}")
            print(f"  images={has_images}, synergy={n_synergy}feat, augment={config['augment']}")
            print(f"{'='*60}")

            def model_factory(nc=n_classes, ncrit=n_criteria, ns=n_synergy,
                              hi=has_images):
                return MultimodalModel(
                    n_channels=20, n_features=302, n_synergy=ns,
                    n_classes=nc, n_criteria=ncrit,
                    use_images=hi, use_synergy=True,
                )

            t0 = time.time()
            exercise_results, quality_results, extra_info = run_multimodal_loso(
                model_factory,
                windows, features, synergy, images,
                y, exercise_labels_str,
                quality_targets, quality_mask, participants,
                config=config, device=DEVICE,
            )
            elapsed = time.time() - t0

            metrics = compute_multimodal_metrics(
                exercise_results, quality_results, le,
                active_criteria=extra_info.get("active_criteria"),
            )
            metrics["model"] = "Multimodal-4Path"
            metrics["window"] = ws
            metrics["alpha"] = alpha
            metrics["n_samples"] = len(y)
            metrics["training_time_s"] = round(elapsed, 1)
            metrics["config"] = {
                "use_images": has_images,
                "use_synergy": True,
                "n_synergy_features": n_synergy,
                "augment": config["augment"],
                "tune_thresholds": config["tune_thresholds"],
                "focal_gamma": config["focal_gamma"],
            }

            with open(fpath, "w") as f:
                json.dump(metrics, f, indent=2)

            ex = metrics["exercise"]
            q = metrics["quality"]
            print(f"\nExercise: acc={ex['accuracy']:.4f}, F1={ex['macro_f1']:.4f}")
            print(f"Quality:  F1={q['overall_macro_f1']:.4f} (all={q['overall_macro_f1_all']:.4f})")
            for ex_name, ex_m in q["per_exercise"].items():
                print(f"  {ex_name}: F1={ex_m['macro_f1']:.4f}")
            print(f"Time: {elapsed:.1f}s")

    print("\nDone!")


if __name__ == "__main__":
    main()
