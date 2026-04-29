"""Ablation study: systematically remove each v4 innovation to quantify contribution.

Configurations tested (all at 5s, alpha=1.0, LOSO):
  1. v4_full             - all innovations
  2. no_multigran        - standard CNN-BiGRU instead of multi-granularity patches
  3. no_gated_fusion     - concat fusion instead of gated
  4. no_contrastive      - skip contrastive pre-training
  5. no_synergy_dev      - only 35 base synergy features, no deviation
  6. no_images           - disable image path
  7. no_synergy          - disable synergy path entirely
  8. signal_only         - only signal + features (no synergy, no images)

Usage:
    python experiments/ablation.py
"""

import json
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import numpy as np
import torch

from utils.models.proposed import ProposedModel
from utils.quality_training import ALL_CRITERIA
from utils.proposed_training import (
    DEFAULT_PROPOSED_CONFIG,
    DEVICE,
    compute_proposed_metrics,
    load_proposed_data,
    run_proposed_loso,
    compute_synergy_deviation,
    ProposedDataset,
    SYNERGY_H_COLS,
)
from utils.focal_training import (
    compute_criteria_mask, _compute_pos_weight_masked, FocalBCEWithLogitsLoss,
)
from utils.training import normalize_data

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
DATA_DIR = os.path.join(os.path.dirname(__file__), "../../data/processed")

WS = "5s"
ALPHA = 1.0


ABLATIONS = [
    {"name": "v4_full", "use_multigran": True, "use_gated_fusion": True,
     "contrastive_pretrain_epochs": 10, "use_synergy_dev": True,
     "use_images": True, "use_synergy": True},
    {"name": "no_multigran", "use_multigran": False, "use_gated_fusion": True,
     "contrastive_pretrain_epochs": 10, "use_synergy_dev": True,
     "use_images": True, "use_synergy": True},
    {"name": "no_gated_fusion", "use_multigran": True, "use_gated_fusion": False,
     "contrastive_pretrain_epochs": 10, "use_synergy_dev": True,
     "use_images": True, "use_synergy": True},
    {"name": "no_contrastive", "use_multigran": True, "use_gated_fusion": True,
     "contrastive_pretrain_epochs": 0, "use_synergy_dev": True,
     "use_images": True, "use_synergy": True},
    {"name": "no_synergy_dev", "use_multigran": True, "use_gated_fusion": True,
     "contrastive_pretrain_epochs": 10, "use_synergy_dev": False,
     "use_images": True, "use_synergy": True},
    {"name": "no_images", "use_multigran": True, "use_gated_fusion": True,
     "contrastive_pretrain_epochs": 10, "use_synergy_dev": True,
     "use_images": False, "use_synergy": True},
    {"name": "no_synergy", "use_multigran": True, "use_gated_fusion": True,
     "contrastive_pretrain_epochs": 10, "use_synergy_dev": False,
     "use_images": True, "use_synergy": False},
    {"name": "signal_only", "use_multigran": True, "use_gated_fusion": True,
     "contrastive_pretrain_epochs": 10, "use_synergy_dev": False,
     "use_images": False, "use_synergy": False},
]


def build_synergy_array(synergy_df, exercise_labels_str, quality_df, use_dev):
    """Build synergy feature array with or without deviation features."""
    syn_arr = synergy_df.values.astype(np.float32)
    if use_dev:
        syn_dev = compute_synergy_deviation(synergy_df, exercise_labels_str, quality_df, SYNERGY_H_COLS)
        synergy_full = np.concatenate([syn_arr, syn_dev], axis=1).astype(np.float32)
    else:
        synergy_full = syn_arr
    return synergy_full


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    print(f"Device: {DEVICE}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Window: {WS}, Alpha: {ALPHA}")
    print()

    print(f"Loading data...")
    (windows, features, synergy_df, images, exercise_labels_str,
     y, quality_targets, quality_mask, quality_df, participants, le) = load_proposed_data(WS, DATA_DIR)
    n_classes = len(le.classes_)
    n_criteria = len(ALL_CRITERIA)
    print(f"Samples: {len(y)}, Images available: {images is not None}")
    print()

    for ab in ABLATIONS:
        name = ab["name"]
        fname = f"ablation_v4_{name}_{WS}.json"
        fpath = os.path.join(RESULTS_DIR, fname)

        if os.path.exists(fpath):
            with open(fpath) as f:
                m = json.load(f)
            print(f"SKIP {name} (exists, ex={m['exercise']['accuracy']}, q={m['quality']['overall_macro_f1']})")
            continue

        print(f"\n{'='*60}")
        print(f"Ablation: {name}")
        print(f"  multigran={ab['use_multigran']}, gated={ab['use_gated_fusion']}, "
              f"contrastive={ab['contrastive_pretrain_epochs']}, synergy_dev={ab['use_synergy_dev']}, "
              f"images={ab['use_images']}, synergy={ab['use_synergy']}")
        print(f"{'='*60}")

        # Build appropriate synergy array
        synergy_full = build_synergy_array(synergy_df, exercise_labels_str, quality_df, ab["use_synergy_dev"])
        n_synergy_total = synergy_full.shape[1]
        n_synergy_dev = n_synergy_total - 35

        # Select images based on ablation
        use_images = ab["use_images"] and images is not None
        images_input = images if use_images else None

        config = DEFAULT_PROPOSED_CONFIG.copy()
        config["alpha"] = ALPHA
        config["use_multigran"] = ab["use_multigran"]
        config["use_gated_fusion"] = ab["use_gated_fusion"]
        config["contrastive_pretrain_epochs"] = ab["contrastive_pretrain_epochs"]

        def model_factory(n_syn_total, nc=n_classes, ncrit=n_criteria, ab_cfg=ab, hi=use_images):
            return ProposedModel(
                n_channels=20, n_features=302,
                n_synergy=35, n_synergy_dev=n_syn_total - 35,
                n_classes=nc, n_criteria=ncrit,
                use_images=hi, use_synergy=ab_cfg["use_synergy"],
                use_multigran=ab_cfg["use_multigran"],
                use_gated_fusion=ab_cfg["use_gated_fusion"],
            )

        # If synergy is disabled, we need a dummy synergy array
        if not ab["use_synergy"]:
            # Use minimal synergy array but model won't use it
            synergy_full_run = synergy_full
        else:
            synergy_full_run = synergy_full

        t0 = time.time()

        # We can't directly reuse run_proposed_loso because it computes synergy_dev internally.
        # Instead, patch the synergy_df to control what goes in.
        # Simplest: we pass synergy_full_run (without deviation) as synergy_df, and
        # override the deviation concatenation by using a modified load path.
        # Use the existing run loop but with precomputed synergy:
        exercise_results, quality_results, extra_info = _run_with_precomputed_synergy(
            model_factory, windows, features, synergy_full_run, images_input,
            y, exercise_labels_str, quality_targets, quality_mask, participants,
            config=config, device=DEVICE,
        )
        elapsed = time.time() - t0

        metrics = compute_proposed_metrics(
            exercise_results, quality_results, le,
            active_criteria=extra_info.get("active_criteria"),
        )
        metrics["model"] = f"Proposed-ablation-{name}"
        metrics["window"] = WS
        metrics["alpha"] = ALPHA
        metrics["training_time_s"] = round(elapsed, 1)
        metrics["ablation_config"] = ab

        with open(fpath, "w") as f:
            json.dump(metrics, f, indent=2)

        ex = metrics["exercise"]
        q = metrics["quality"]
        print(f"\n{name}: Exercise acc={ex['accuracy']:.4f}, F1={ex['macro_f1']:.4f}")
        print(f"         Quality F1={q['overall_macro_f1']:.4f}")
        print(f"         Time: {elapsed:.1f}s")

    print("\n\nAblation Summary:")
    print("-" * 75)
    print(f"{'Configuration':<22} {'Ex Acc':>10} {'Ex F1':>10} {'Q F1':>10} {'Time':>10}")
    print("-" * 75)
    for ab in ABLATIONS:
        name = ab["name"]
        fpath = os.path.join(RESULTS_DIR, f"ablation_v4_{name}_{WS}.json")
        if os.path.exists(fpath):
            with open(fpath) as f:
                m = json.load(f)
            ex = m["exercise"]
            q = m["quality"]
            t = m.get("training_time_s", 0)
            print(f"{name:<22} {ex['accuracy']:>10.4f} {ex['macro_f1']:>10.4f} {q['overall_macro_f1']:>10.4f} {t:>9.0f}s")


# ============================================================================
# Runner with pre-computed synergy (bypasses run_proposed_loso's deviation computation)
# ============================================================================

def _run_with_precomputed_synergy(model_factory, windows, features, synergy_full, images,
                                  y, exercise_labels_str, quality_targets, quality_mask, participants,
                                  config, device):
    """Run LOSO with pre-computed synergy features array (not DataFrame)."""
    from sklearn.metrics import accuracy_score, f1_score
    from torch.utils.data import DataLoader
    from utils.proposed_training import train_proposed_fold, _tune_thresholds
    from utils.focal_training import _compute_pos_weight_masked, compute_criteria_mask

    has_images = images is not None

    active_criteria, _ = compute_criteria_mask(quality_targets, quality_mask, config.get("min_variance", 0.005))

    aug_kw = {
        "augment": config.get("augment", False),
        "aug_amplitude": config.get("aug_amplitude", 0.2),
        "aug_noise_std": config.get("aug_noise_std", 0.05),
        "aug_feat_dropout": config.get("aug_feat_dropout", 0.1),
    }

    unique_pids = np.unique(participants)
    all_ex_true, all_ex_pred = [], []
    per_fold_ex_acc = {}
    all_q_true, all_q_pred, all_q_mask_out, all_q_ex_labels = [], [], [], []
    per_fold_q_f1 = {}

    for pid in unique_pids:
        t0 = time.time()
        test_mask = participants == pid
        train_mask = ~test_mask
        if test_mask.sum() == 0 or train_mask.sum() == 0:
            continue

        win_tr, win_te = normalize_data(windows[train_mask], windows[test_mask])
        feat_tr, feat_te = normalize_data(features[train_mask], features[test_mask])
        syn_tr, syn_te = normalize_data(synergy_full[train_mask], synergy_full[test_mask])
        img_tr = images[train_mask] if has_images else None
        img_te = images[test_mask] if has_images else None

        y_train, y_test = y[train_mask], y[test_mask]
        qt_train, qt_test = quality_targets[train_mask], quality_targets[test_mask]
        qm_train, qm_test = quality_mask[train_mask], quality_mask[test_mask]
        ex_str_test = exercise_labels_str[test_mask]

        pos_weight = _compute_pos_weight_masked(qt_train, qm_train).to(device)
        fold_config = {**config, "pos_weight": pos_weight}

        val_loader = None
        n_train = len(y_train)
        n_val = max(1, int(n_train * 0.1))
        if n_train > 10:
            perm = np.random.RandomState(42).permutation(n_train)
            val_idx, tr_idx = perm[:n_val], perm[n_val:]

            val_ds = ProposedDataset(
                win_tr[val_idx], feat_tr[val_idx], syn_tr[val_idx],
                img_tr[val_idx] if has_images else None,
                y_train[val_idx], qt_train[val_idx], qm_train[val_idx])
            val_ds.eval()
            val_loader = DataLoader(val_ds, batch_size=config["batch_size"], shuffle=False)
            train_ds = ProposedDataset(
                win_tr[tr_idx], feat_tr[tr_idx], syn_tr[tr_idx],
                img_tr[tr_idx] if has_images else None,
                y_train[tr_idx], qt_train[tr_idx], qm_train[tr_idx], **aug_kw)
        else:
            train_ds = ProposedDataset(win_tr, feat_tr, syn_tr, img_tr,
                                     y_train, qt_train, qm_train, **aug_kw)

        train_loader = DataLoader(train_ds, batch_size=config["batch_size"], shuffle=True,
                                  drop_last=len(train_ds) > config["batch_size"])
        test_ds = ProposedDataset(win_te, feat_te, syn_te, img_te,
                                y_test, qt_test, qm_test)
        test_ds.eval()
        test_loader = DataLoader(test_ds, batch_size=config["batch_size"], shuffle=False)

        model = model_factory(synergy_full.shape[1]).to(device)
        best_val, best_ex, best_q = train_proposed_fold(
            model, train_loader, val_loader, fold_config, device,
            has_images, active_criteria)

        fold_thresholds = np.full(quality_targets.shape[1], 0.5)
        if config.get("tune_thresholds", False) and val_loader is not None:
            fold_thresholds = _tune_thresholds(model, val_loader, device, has_images, active_criteria)

        model.eval()
        fold_ex_preds, fold_q_preds, fold_q_targets, fold_q_masks = [], [], [], []
        thresh_t = torch.tensor(fold_thresholds, dtype=torch.float32)
        with torch.no_grad():
            for batch in test_loader:
                win_b, feat_b, syn_b, img_b, _, q_tgt_b, q_msk_b = batch
                win_b, feat_b, syn_b = win_b.to(device), feat_b.to(device), syn_b.to(device)
                img_d = img_b.to(device) if has_images else None
                ex_logits, q_logits = model(win_b, feat_b, syn_b, img_d)
                fold_ex_preds.append(ex_logits.argmax(1).cpu().numpy())
                fold_q_preds.append((q_logits.sigmoid().cpu() > thresh_t).float().numpy())
                fold_q_targets.append(q_tgt_b.numpy())
                fold_q_masks.append(q_msk_b.numpy())

        fold_ex_preds = np.concatenate(fold_ex_preds)
        fold_q_preds = np.concatenate(fold_q_preds)
        fold_q_targets = np.concatenate(fold_q_targets)
        fold_q_masks = np.concatenate(fold_q_masks)

        fold_ex_acc = accuracy_score(y_test, fold_ex_preds)
        per_fold_ex_acc[str(pid)] = float(fold_ex_acc)
        all_ex_true.extend(y_test)
        all_ex_pred.extend(fold_ex_preds)

        q_f1s = []
        for j in range(fold_q_targets.shape[1]):
            if active_criteria is not None and not active_criteria[j]:
                continue
            valid = fold_q_masks[:, j] == 1
            if valid.sum() > 0:
                q_f1s.append(f1_score(fold_q_targets[valid, j], fold_q_preds[valid, j], zero_division=0))
        fold_q_f1 = np.mean(q_f1s) if q_f1s else 0.0
        per_fold_q_f1[str(pid)] = float(fold_q_f1)

        all_q_true.append(fold_q_targets)
        all_q_pred.append(fold_q_preds)
        all_q_mask_out.append(fold_q_masks)
        all_q_ex_labels.append(ex_str_test)

        elapsed = time.time() - t0
        val_str = f"val={best_val:.3f} " if val_loader else ""
        print(f"  P{pid}: {val_str}ex={fold_ex_acc:.4f} q={fold_q_f1:.4f} ({elapsed:.1f}s)")

    exercise_results = {
        "y_true": np.array(all_ex_true), "y_pred": np.array(all_ex_pred),
        "per_fold_acc": per_fold_ex_acc,
    }
    quality_results = {
        "y_true": np.concatenate(all_q_true), "y_pred": np.concatenate(all_q_pred),
        "mask": np.concatenate(all_q_mask_out),
        "exercise_labels": np.concatenate(all_q_ex_labels),
        "per_fold_f1": per_fold_q_f1,
    }
    extra_info = {"active_criteria": active_criteria, "has_images": has_images,
                  "n_synergy_total": synergy_full.shape[1]}
    return exercise_results, quality_results, extra_info


if __name__ == "__main__":
    main()
