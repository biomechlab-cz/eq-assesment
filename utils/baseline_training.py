"""Multi-task LOSO training for the baseline dual-path model (exercise + quality)."""

import json
import os
import pickle
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader, Dataset

from utils.quality_training import (
    ALL_CRITERIA,
    EXERCISE_CRITERIA,
    prepare_global_targets,
)
from utils.training import normalize_data

DEFAULT_BASELINE_CONFIG = {
    "epochs": 60,
    "batch_size": 32,
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "patience": 12,
    "alpha": 1.0,  # quality loss weight
}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================================
# Dataset
# ============================================================================

class BaselineDataset(Dataset):
    """Dataset for multi-task training: returns (windows, features, exercise_label, quality_targets, quality_mask)."""

    def __init__(self, windows, features, exercise_labels, quality_targets, quality_mask):
        self.windows = torch.tensor(windows, dtype=torch.float32)
        self.features = torch.tensor(features, dtype=torch.float32)
        self.exercise_labels = torch.tensor(exercise_labels, dtype=torch.long)
        self.quality_targets = torch.tensor(quality_targets, dtype=torch.float32)
        self.quality_mask = torch.tensor(quality_mask, dtype=torch.float32)

    def __len__(self):
        return len(self.exercise_labels)

    def __getitem__(self, idx):
        return (
            self.windows[idx],
            self.features[idx],
            self.exercise_labels[idx],
            self.quality_targets[idx],
            self.quality_mask[idx],
        )


# ============================================================================
# Data loading
# ============================================================================

def load_baseline_data(ws, data_dir="data/processed"):
    """Load all data needed for multi-task training.

    Returns:
        windows: (N, seq_len, 20) float32
        features: (N, 302) float32
        exercise_labels_str: (N,) string array
        y: (N,) int encoded exercise labels
        quality_targets: (N, 29) float32
        quality_mask: (N, 29) float32
        participants: (N,) array
        le: LabelEncoder
    """
    with open(os.path.join(data_dir, f"windowed_{ws}.pkl"), "rb") as f:
        wind_pkl = pickle.load(f)
    with open(os.path.join(data_dir, f"features_{ws}.pkl"), "rb") as f:
        feat_pkl = pickle.load(f)

    windows = wind_pkl["data"].astype(np.float32)
    features = feat_pkl["features"].values.astype(np.float32)
    exercise_labels_str = feat_pkl["exercise_labels"]
    quality_df = feat_pkl["quality_labels"]
    participants = feat_pkl["participant_ids"]

    le = LabelEncoder()
    le.fit(np.sort(np.unique(exercise_labels_str)))
    y = le.transform(exercise_labels_str)

    quality_targets, quality_mask = prepare_global_targets(quality_df, exercise_labels_str)

    return windows, features, exercise_labels_str, y, quality_targets, quality_mask, participants, le


# ============================================================================
# Training
# ============================================================================

def _compute_pos_weight_masked(targets, mask):
    """Compute pos_weight from masked training targets."""
    targets_t = torch.tensor(targets, dtype=torch.float32)
    mask_t = torch.tensor(mask, dtype=torch.float32)
    n_pos = (targets_t * mask_t).sum(dim=0)
    n_total = mask_t.sum(dim=0)
    n_neg = n_total - n_pos
    pos_weight = n_neg / n_pos.clamp(min=1.0)
    pos_weight = pos_weight.clamp(max=10.0)
    pos_weight[n_total == 0] = 1.0
    return pos_weight


def _val_combined_metric(model, val_loader, device, exercise_weight=0.5):
    """Compute combined validation metric: weighted sum of exercise acc + quality macro F1."""
    model.eval()
    all_ex_true, all_ex_pred = [], []
    all_q_true, all_q_pred, all_q_mask = [], [], []

    with torch.no_grad():
        for windows, features, ex_labels, q_targets, q_mask in val_loader:
            windows = windows.to(device)
            features = features.to(device)
            ex_logits, q_logits = model(windows, features)

            all_ex_true.append(ex_labels.numpy())
            all_ex_pred.append(ex_logits.argmax(dim=1).cpu().numpy())
            all_q_true.append(q_targets.numpy())
            all_q_pred.append((q_logits.sigmoid() > 0.5).float().cpu().numpy())
            all_q_mask.append(q_mask.numpy())

    all_ex_true = np.concatenate(all_ex_true)
    all_ex_pred = np.concatenate(all_ex_pred)
    all_q_true = np.concatenate(all_q_true)
    all_q_pred = np.concatenate(all_q_pred)
    all_q_mask = np.concatenate(all_q_mask)

    ex_acc = accuracy_score(all_ex_true, all_ex_pred)

    f1s = []
    for j in range(all_q_true.shape[1]):
        valid = all_q_mask[:, j] == 1
        if valid.sum() > 0:
            f1s.append(f1_score(all_q_true[valid, j], all_q_pred[valid, j], zero_division=0))
    q_f1 = np.mean(f1s) if f1s else 0.0

    return exercise_weight * ex_acc + (1 - exercise_weight) * q_f1, ex_acc, q_f1


def train_baseline_fold(model, train_loader, val_loader, config, device=DEVICE):
    """Train multi-task model for one LOSO fold.

    Returns:
        best_val_combined: float
        best_val_ex_acc: float
        best_val_q_f1: float
    """
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config["epochs"]
    )
    exercise_criterion = nn.CrossEntropyLoss()
    quality_criterion = nn.BCEWithLogitsLoss(
        pos_weight=config.get("pos_weight"),
        reduction="none",
    )
    alpha = config.get("alpha", 1.0)

    best_val_combined = 0.0
    best_val_ex_acc = 0.0
    best_val_q_f1 = 0.0
    best_state = None
    patience_counter = 0

    for epoch in range(config["epochs"]):
        model.train()
        for windows, features, ex_labels, q_targets, q_mask in train_loader:
            windows = windows.to(device)
            features = features.to(device)
            ex_labels = ex_labels.to(device)
            q_targets = q_targets.to(device)
            q_mask = q_mask.to(device)

            optimizer.zero_grad()
            ex_logits, q_logits = model(windows, features)

            ex_loss = exercise_criterion(ex_logits, ex_labels)
            q_loss_per_element = quality_criterion(q_logits, q_targets)
            q_loss = (q_loss_per_element * q_mask).sum() / q_mask.sum().clamp(min=1.0)

            loss = ex_loss + alpha * q_loss
            loss.backward()
            optimizer.step()

        scheduler.step()

        if val_loader is not None:
            combined, ex_acc, q_f1 = _val_combined_metric(model, val_loader, device)
            if combined > best_val_combined:
                best_val_combined = combined
                best_val_ex_acc = ex_acc
                best_val_q_f1 = q_f1
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= config["patience"]:
                    break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.to(device)
    return best_val_combined, best_val_ex_acc, best_val_q_f1


# ============================================================================
# LOSO loop
# ============================================================================

def run_baseline_loso(
    model_factory,
    windows,
    features,
    y,
    exercise_labels_str,
    quality_targets,
    quality_mask,
    participants,
    config=None,
    device=DEVICE,
    verbose=True,
):
    """Full LOSO cross-validation for multi-task model.

    Returns:
        exercise_results: dict with y_true, y_pred, per_fold_acc
        quality_results: dict with y_true, y_pred, mask, exercise_labels, per_fold_f1
    """
    if config is None:
        config = DEFAULT_BASELINE_CONFIG.copy()

    unique_pids = np.unique(participants)

    # Exercise tracking
    all_ex_true, all_ex_pred = [], []
    per_fold_ex_acc = {}

    # Quality tracking
    all_q_true, all_q_pred, all_q_mask, all_q_ex_labels = [], [], [], []
    per_fold_q_f1 = {}

    for pid in unique_pids:
        t0 = time.time()
        test_mask = participants == pid
        train_mask = ~test_mask

        if test_mask.sum() == 0 or train_mask.sum() == 0:
            continue

        # Normalize
        win_tr, win_te = normalize_data(windows[train_mask], windows[test_mask])
        feat_tr, feat_te = normalize_data(features[train_mask], features[test_mask])
        y_train, y_test = y[train_mask], y[test_mask]
        qt_train, qt_test = quality_targets[train_mask], quality_targets[test_mask]
        qm_train, qm_test = quality_mask[train_mask], quality_mask[test_mask]
        ex_str_test = exercise_labels_str[test_mask]

        # Pos weight from training set
        pos_weight = _compute_pos_weight_masked(qt_train, qm_train).to(device)
        fold_config = {**config, "pos_weight": pos_weight}

        # Validation split (10% random)
        val_loader = None
        n_train = len(y_train)
        n_val = max(1, int(n_train * 0.1))
        if n_train > 10:
            perm = np.random.RandomState(42).permutation(n_train)
            val_idx, tr_idx = perm[:n_val], perm[n_val:]

            val_ds = BaselineDataset(
                win_tr[val_idx], feat_tr[val_idx], y_train[val_idx],
                qt_train[val_idx], qm_train[val_idx]
            )
            val_loader = DataLoader(val_ds, batch_size=config["batch_size"], shuffle=False)

            train_ds = BaselineDataset(
                win_tr[tr_idx], feat_tr[tr_idx], y_train[tr_idx],
                qt_train[tr_idx], qm_train[tr_idx]
            )
        else:
            train_ds = BaselineDataset(win_tr, feat_tr, y_train, qt_train, qm_train)

        train_loader = DataLoader(
            train_ds, batch_size=config["batch_size"], shuffle=True,
            drop_last=len(train_ds) > config["batch_size"]
        )

        # Test set
        test_ds = BaselineDataset(win_te, feat_te, y_test, qt_test, qm_test)
        test_loader = DataLoader(test_ds, batch_size=config["batch_size"], shuffle=False)

        # Fresh model
        model = model_factory().to(device)
        best_combined, best_ex, best_q = train_baseline_fold(
            model, train_loader, val_loader, fold_config, device
        )

        # Predict
        model.eval()
        fold_ex_preds, fold_q_preds, fold_q_targets, fold_q_masks = [], [], [], []
        with torch.no_grad():
            for windows_b, features_b, ex_labels_b, q_targets_b, q_mask_b in test_loader:
                windows_b = windows_b.to(device)
                features_b = features_b.to(device)
                ex_logits, q_logits = model(windows_b, features_b)

                fold_ex_preds.append(ex_logits.argmax(dim=1).cpu().numpy())
                fold_q_preds.append((q_logits.sigmoid() > 0.5).float().cpu().numpy())
                fold_q_targets.append(q_targets_b.numpy())
                fold_q_masks.append(q_mask_b.numpy())

        fold_ex_preds = np.concatenate(fold_ex_preds)
        fold_q_preds = np.concatenate(fold_q_preds)
        fold_q_targets = np.concatenate(fold_q_targets)
        fold_q_masks = np.concatenate(fold_q_masks)

        # Exercise metrics
        fold_ex_acc = accuracy_score(y_test, fold_ex_preds)
        per_fold_ex_acc[str(pid)] = float(fold_ex_acc)
        all_ex_true.extend(y_test)
        all_ex_pred.extend(fold_ex_preds)

        # Quality metrics
        q_f1s = []
        for j in range(fold_q_targets.shape[1]):
            valid = fold_q_masks[:, j] == 1
            if valid.sum() > 0:
                q_f1s.append(f1_score(fold_q_targets[valid, j], fold_q_preds[valid, j], zero_division=0))
        fold_q_f1 = np.mean(q_f1s) if q_f1s else 0.0
        per_fold_q_f1[str(pid)] = float(fold_q_f1)

        all_q_true.append(fold_q_targets)
        all_q_pred.append(fold_q_preds)
        all_q_mask.append(fold_q_masks)
        all_q_ex_labels.append(ex_str_test)

        elapsed = time.time() - t0
        if verbose:
            val_str = f"val={best_combined:.3f} " if val_loader else ""
            print(f"  P{pid}: {val_str}ex_acc={fold_ex_acc:.4f} q_f1={fold_q_f1:.4f} ({elapsed:.1f}s)")

    exercise_results = {
        "y_true": np.array(all_ex_true),
        "y_pred": np.array(all_ex_pred),
        "per_fold_acc": per_fold_ex_acc,
    }
    quality_results = {
        "y_true": np.concatenate(all_q_true),
        "y_pred": np.concatenate(all_q_pred),
        "mask": np.concatenate(all_q_mask),
        "exercise_labels": np.concatenate(all_q_ex_labels),
        "per_fold_f1": per_fold_q_f1,
    }
    return exercise_results, quality_results


# ============================================================================
# Metrics
# ============================================================================

def compute_baseline_metrics(exercise_results, quality_results, le):
    """Compute comprehensive metrics for both tasks.

    Returns dict with 'exercise' and 'quality' sub-dicts.
    """
    # --- Exercise metrics ---
    y_true = exercise_results["y_true"]
    y_pred = exercise_results["y_pred"]
    per_fold_acc = exercise_results["per_fold_acc"]

    class_names = list(le.classes_)
    int_labels = list(range(len(class_names)))

    ex_metrics = {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
        "per_class_f1": {
            cn: round(float(f), 4)
            for cn, f in zip(class_names, f1_score(y_true, y_pred, average=None, labels=int_labels))
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=int_labels).tolist(),
        "class_names": class_names,
        "per_fold_accuracy": {k: round(v, 4) for k, v in per_fold_acc.items()},
    }

    # --- Quality metrics ---
    q_true = quality_results["y_true"]
    q_pred = quality_results["y_pred"]
    q_mask = quality_results["mask"]
    q_ex_labels = quality_results["exercise_labels"]
    per_fold_f1 = quality_results["per_fold_f1"]

    # Overall per-criterion
    overall_per_criterion = {}
    overall_f1s = []
    for j, name in enumerate(ALL_CRITERIA):
        valid = q_mask[:, j] == 1
        if valid.sum() > 0:
            f = float(f1_score(q_true[valid, j], q_pred[valid, j], zero_division=0))
            p = float(precision_score(q_true[valid, j], q_pred[valid, j], zero_division=0))
            r = float(recall_score(q_true[valid, j], q_pred[valid, j], zero_division=0))
            overall_per_criterion[name] = {
                "precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4),
                "support_pos": int(q_true[valid, j].sum()),
                "support_total": int(valid.sum()),
            }
            overall_f1s.append(f)

    overall_macro_f1 = float(np.mean(overall_f1s)) if overall_f1s else 0.0

    # Per-exercise breakdown
    criterion_to_idx = {c: i for i, c in enumerate(ALL_CRITERIA)}
    per_exercise = {}
    for exercise_name, criteria in EXERCISE_CRITERIA.items():
        ex_mask = q_ex_labels == exercise_name
        if ex_mask.sum() == 0:
            continue
        col_indices = [criterion_to_idx[c] for c in criteria]
        ex_true = q_true[ex_mask][:, col_indices]
        ex_pred = q_pred[ex_mask][:, col_indices]

        ex_f1s = []
        ex_per_crit = {}
        for k, col_name in enumerate(criteria):
            f = float(f1_score(ex_true[:, k], ex_pred[:, k], zero_division=0))
            p = float(precision_score(ex_true[:, k], ex_pred[:, k], zero_division=0))
            r = float(recall_score(ex_true[:, k], ex_pred[:, k], zero_division=0))
            ex_per_crit[col_name] = {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4)}
            ex_f1s.append(f)

        hamming = float((ex_true == ex_pred).mean())
        exact_match = float((ex_true == ex_pred).all(axis=1).mean())

        per_exercise[exercise_name] = {
            "macro_f1": round(float(np.mean(ex_f1s)), 4),
            "hamming_accuracy": round(hamming, 4),
            "exact_match_ratio": round(exact_match, 4),
            "per_criterion": ex_per_crit,
        }

    q_metrics = {
        "overall_macro_f1": round(overall_macro_f1, 4),
        "overall_per_criterion": overall_per_criterion,
        "per_exercise": per_exercise,
        "per_fold_f1": {k: round(v, 4) for k, v in per_fold_f1.items()},
        "criteria": ALL_CRITERIA,
    }

    return {"exercise": ex_metrics, "quality": q_metrics}
