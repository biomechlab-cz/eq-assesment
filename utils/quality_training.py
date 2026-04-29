"""Training infrastructure for quality criteria prediction (binary multi-label)."""

import json
import os
import pickle
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, precision_score, recall_score
from torch.utils.data import DataLoader

from utils.data import (
    EMGQualityCombinedDataset,
    EMGQualityDataset,
    EMGQualityGlobalCombinedDataset,
    EMGQualityGlobalDataset,
)
from utils.training import normalize_data

# ============================================================================
# Exercise criteria definitions
# ============================================================================

EXERCISE_CRITERIA = {
    "Burpees": [
        "jump_height", "transition_to_squat_I", "squat_depth",
        "transition_to_plank_I", "plank_position", "body_down_to_floor",
        "transition_to_plank_II", "transition_to_squat_II",
        "movement_fluidity", "technique", "hold_and_tempo",
    ],
    "Jump squats": [
        "foot_position", "toe_direction", "squat_depth", "knee_joint_axis",
        "ankle_joint_axis", "spine_alignment", "head_axis", "landing",
        "movement_fluidity", "technique", "hold_and_tempo",
    ],
    "Lunge": [
        "lower_limb_position", "center_of_gravity", "spine_alignment",
        "head_axis", "knee_joint_axis", "movement_fluidity", "stability",
        "technique", "tempo",
    ],
    "Push-ups": [
        "hand_position", "finger_direction", "elbow_position", "pushup_depth",
        "full_range_of_motion", "spine_alignment", "head_axis", "hip_angle",
        "movement_fluidity", "technique", "tempo",
    ],
    "Standard squat": [
        "foot_position", "toe_direction", "feet", "ankle_joint_axis",
        "squat_depth", "knee_joint_axis", "spine_alignment", "head_axis",
        "movement_fluidity", "technique", "tempo",
    ],
    "Wide squat": [
        "foot_position", "toe_direction", "feet", "ankle_joint_axis",
        "squat_depth", "knee_joint_axis", "spine_alignment", "head_axis",
        "movement_fluidity", "technique", "tempo",
    ],
}

ALL_CRITERIA = sorted(set(c for criteria in EXERCISE_CRITERIA.values() for c in criteria))
# 29 unique criteria

DEFAULT_QUALITY_CONFIG = {
    "epochs": 50,
    "batch_size": 64,
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "patience": 10,
}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================================
# Data loading
# ============================================================================

def load_quality_data(ws, data_dir="data/processed"):
    """Load windowed + feature data with quality labels.

    Returns:
        windows: (N, seq_len, 20) float32
        features: (N, 302) float32
        exercise_labels: (N,) string array
        quality_df: (N, 30) DataFrame with quality columns
        participants: (N,) array of participant IDs
    """
    with open(os.path.join(data_dir, f"windowed_{ws}.pkl"), "rb") as f:
        wind_pkl = pickle.load(f)
    with open(os.path.join(data_dir, f"features_{ws}.pkl"), "rb") as f:
        feat_pkl = pickle.load(f)

    windows = wind_pkl["data"].astype(np.float32)
    features = feat_pkl["features"].values.astype(np.float32)
    exercise_labels = feat_pkl["exercise_labels"]
    quality_df = feat_pkl["quality_labels"]
    participants = feat_pkl["participant_ids"]

    return windows, features, exercise_labels, quality_df, participants


def prepare_per_exercise_targets(quality_df, exercise_labels, exercise_name):
    """Extract quality targets for a single exercise.

    Returns:
        indices: integer indices into the full dataset for this exercise
        targets: (N_ex, n_criteria) float32 array of binary targets
        criteria: list of criteria column names
    """
    criteria = EXERCISE_CRITERIA[exercise_name]
    mask = exercise_labels == exercise_name
    indices = np.where(mask)[0]
    targets = quality_df.iloc[indices][criteria].values.astype(np.float32)
    # NaN shouldn't exist within an exercise's own criteria, but safety:
    targets = np.nan_to_num(targets, nan=0.0)
    return indices, targets, criteria


def prepare_global_targets(quality_df, exercise_labels):
    """Build global target matrix and mask for all exercises.

    Returns:
        targets: (N, 29) float32 array — binary targets (0 where masked)
        mask: (N, 29) float32 array — 1 for valid criteria, 0 for N/A
    """
    n = len(exercise_labels)
    n_criteria = len(ALL_CRITERIA)
    targets = np.zeros((n, n_criteria), dtype=np.float32)
    mask = np.zeros((n, n_criteria), dtype=np.float32)

    criterion_to_idx = {c: i for i, c in enumerate(ALL_CRITERIA)}

    for exercise_name, criteria in EXERCISE_CRITERIA.items():
        ex_mask = exercise_labels == exercise_name
        for col in criteria:
            j = criterion_to_idx[col]
            vals = quality_df.loc[ex_mask, col].values.astype(np.float32)
            vals = np.nan_to_num(vals, nan=0.0)
            targets[ex_mask, j] = vals
            mask[ex_mask, j] = 1.0

    return targets, mask


# ============================================================================
# Dataset helpers
# ============================================================================

def _make_quality_dataset(input_mode, win, feat, targets):
    """Create per-exercise quality dataset."""
    if input_mode == "windowed":
        return EMGQualityDataset(win, targets)
    elif input_mode == "features":
        return EMGQualityDataset(feat, targets)
    else:  # combined
        return EMGQualityCombinedDataset(win, feat, targets)


def _make_global_quality_dataset(input_mode, win, feat, targets, mask):
    """Create global quality dataset with mask."""
    if input_mode == "windowed":
        return EMGQualityGlobalDataset(win, targets, mask)
    elif input_mode == "features":
        return EMGQualityGlobalDataset(feat, targets, mask)
    else:  # combined
        return EMGQualityGlobalCombinedDataset(win, feat, targets, mask)


# ============================================================================
# Training
# ============================================================================

def _compute_pos_weight(targets):
    """Compute pos_weight for BCEWithLogitsLoss from training targets.

    Returns tensor of shape (n_criteria,) with n_neg/n_pos per criterion.
    """
    targets_t = torch.tensor(targets, dtype=torch.float32)
    n_pos = targets_t.sum(dim=0)
    n_neg = targets_t.shape[0] - n_pos
    # Avoid division by zero
    pos_weight = n_neg / n_pos.clamp(min=1.0)
    # Cap extreme weights
    pos_weight = pos_weight.clamp(max=10.0)
    return pos_weight


def _compute_pos_weight_masked(targets, mask):
    """Compute pos_weight from masked training targets."""
    targets_t = torch.tensor(targets, dtype=torch.float32)
    mask_t = torch.tensor(mask, dtype=torch.float32)
    n_pos = (targets_t * mask_t).sum(dim=0)
    n_total = mask_t.sum(dim=0)
    n_neg = n_total - n_pos
    pos_weight = n_neg / n_pos.clamp(min=1.0)
    pos_weight = pos_weight.clamp(max=10.0)
    # For criteria with no samples, set weight to 1
    pos_weight[n_total == 0] = 1.0
    return pos_weight


def _val_macro_f1(model, val_loader, device, masked=False):
    """Compute macro F1 on validation set."""
    model.eval()
    all_targets, all_preds = [], []
    all_masks = [] if masked else None

    with torch.no_grad():
        for batch in val_loader:
            if masked:
                *inputs, targets, mask = [b.to(device) for b in batch]
                all_masks.append(mask.cpu().numpy())
            else:
                *inputs, targets = [b.to(device) for b in batch]
            logits = model(*inputs)
            preds = (logits.sigmoid() > 0.5).float()
            all_targets.append(targets.cpu().numpy())
            all_preds.append(preds.cpu().numpy())

    all_targets = np.concatenate(all_targets)
    all_preds = np.concatenate(all_preds)

    if masked:
        all_masks = np.concatenate(all_masks)
        # Compute F1 only on valid criteria
        f1s = []
        for j in range(all_targets.shape[1]):
            valid = all_masks[:, j] == 1
            if valid.sum() > 0:
                f1s.append(f1_score(all_targets[valid, j], all_preds[valid, j], zero_division=0))
        return np.mean(f1s) if f1s else 0.0
    else:
        return f1_score(all_targets, all_preds, average="macro", zero_division=0)


def train_quality_fold(model, train_loader, val_loader, config, device=DEVICE, masked=False):
    """Train a quality model for one LOSO fold with early stopping on macro F1.

    Args:
        model: QualityModel (already on device)
        train_loader: DataLoader
        val_loader: DataLoader (can be None)
        config: dict with epochs, lr, weight_decay, patience
        device: torch device
        masked: if True, last element in batch is a mask tensor

    Returns:
        best_val_f1: float (0.0 if no val_loader)
    """
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config["epochs"]
    )
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=config.get("pos_weight", None),
        reduction="none",
    )

    best_val_f1 = 0.0
    best_state = None
    patience_counter = 0

    for epoch in range(config["epochs"]):
        model.train()
        for batch in train_loader:
            if masked:
                *inputs, targets, mask = [b.to(device) for b in batch]
            else:
                *inputs, targets = [b.to(device) for b in batch]

            optimizer.zero_grad()
            logits = model(*inputs)
            loss_per_element = criterion(logits, targets)

            if masked:
                loss = (loss_per_element * mask).sum() / mask.sum().clamp(min=1.0)
            else:
                loss = loss_per_element.mean()

            loss.backward()
            optimizer.step()
        scheduler.step()

        # Validation
        if val_loader is not None:
            val_f1 = _val_macro_f1(model, val_loader, device, masked=masked)
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= config["patience"]:
                    break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.to(device)
    return best_val_f1


# ============================================================================
# LOSO loops
# ============================================================================

def run_quality_loso_per_exercise(
    model_factory,
    windows,
    features,
    exercise_labels,
    quality_df,
    participants,
    exercise_name,
    input_mode="windowed",
    config=None,
    device=DEVICE,
    verbose=True,
):
    """LOSO cross-validation for per-exercise quality prediction.

    Returns:
        all_y_true: (N_ex, n_criteria) array
        all_y_pred: (N_ex, n_criteria) array
        per_fold_f1: dict {str(pid): float}
        criteria: list of criteria names
    """
    if config is None:
        config = DEFAULT_QUALITY_CONFIG.copy()

    indices, targets, criteria = prepare_per_exercise_targets(
        quality_df, exercise_labels, exercise_name
    )

    ex_windows = windows[indices]
    ex_features = features[indices]
    ex_participants = participants[indices]

    unique_pids = np.unique(ex_participants)
    all_y_true, all_y_pred = [], []
    per_fold_f1 = {}

    for pid in unique_pids:
        t0 = time.time()
        test_mask = ex_participants == pid
        train_mask = ~test_mask

        if test_mask.sum() == 0 or train_mask.sum() == 0:
            continue

        # Normalize
        win_tr, win_te = normalize_data(ex_windows[train_mask], ex_windows[test_mask])
        feat_tr, feat_te = normalize_data(ex_features[train_mask], ex_features[test_mask])
        tgt_train, tgt_test = targets[train_mask], targets[test_mask]

        # Pos weight from training set
        pos_weight = _compute_pos_weight(tgt_train).to(device)
        fold_config = {**config, "pos_weight": pos_weight}

        # Validation split (10% random, no stratification for multi-label)
        val_loader = None
        n_train = len(tgt_train)
        n_val = max(1, int(n_train * 0.1))
        if n_train > 10:
            perm = np.random.RandomState(42).permutation(n_train)
            val_idx, tr_idx = perm[:n_val], perm[n_val:]

            val_ds = _make_quality_dataset(
                input_mode, win_tr[val_idx], feat_tr[val_idx], tgt_train[val_idx]
            )
            val_loader = DataLoader(val_ds, batch_size=config["batch_size"], shuffle=False)

            train_ds = _make_quality_dataset(
                input_mode, win_tr[tr_idx], feat_tr[tr_idx], tgt_train[tr_idx]
            )
        else:
            train_ds = _make_quality_dataset(input_mode, win_tr, feat_tr, tgt_train)

        train_loader = DataLoader(
            train_ds, batch_size=config["batch_size"], shuffle=True, drop_last=len(train_ds) > config["batch_size"]
        )

        # Test set
        test_ds = _make_quality_dataset(input_mode, win_te, feat_te, tgt_test)
        test_loader = DataLoader(test_ds, batch_size=config["batch_size"], shuffle=False)

        # Fresh model
        model = model_factory().to(device)
        best_val = train_quality_fold(model, train_loader, val_loader, fold_config, device)

        # Predict
        model.eval()
        fold_preds = []
        with torch.no_grad():
            for batch in test_loader:
                *inputs, _ = [b.to(device) for b in batch]
                logits = model(*inputs)
                preds = (logits.sigmoid() > 0.5).float()
                fold_preds.append(preds.cpu().numpy())

        fold_preds = np.concatenate(fold_preds)
        fold_f1 = f1_score(tgt_test, fold_preds, average="macro", zero_division=0)
        per_fold_f1[str(pid)] = float(fold_f1)

        all_y_true.append(tgt_test)
        all_y_pred.append(fold_preds)

        elapsed = time.time() - t0
        if verbose:
            val_str = f"val_f1={best_val:.4f} " if val_loader else ""
            print(f"  P{pid}: {val_str}test_f1={fold_f1:.4f} ({elapsed:.1f}s)")

    all_y_true = np.concatenate(all_y_true)
    all_y_pred = np.concatenate(all_y_pred)
    return all_y_true, all_y_pred, per_fold_f1, criteria


def run_quality_loso_global(
    model_factory,
    windows,
    features,
    exercise_labels,
    quality_df,
    participants,
    input_mode="windowed",
    config=None,
    device=DEVICE,
    verbose=True,
):
    """LOSO cross-validation for global (masked) quality prediction.

    Returns:
        all_y_true: (N, 29) array
        all_y_pred: (N, 29) array
        all_mask: (N, 29) array
        all_exercise_labels: (N,) array
        per_fold_f1: dict {str(pid): float}
    """
    if config is None:
        config = DEFAULT_QUALITY_CONFIG.copy()

    targets, mask = prepare_global_targets(quality_df, exercise_labels)

    unique_pids = np.unique(participants)
    all_y_true, all_y_pred, all_masks, all_ex_labels = [], [], [], []
    per_fold_f1 = {}

    for pid in unique_pids:
        t0 = time.time()
        test_idx = participants == pid
        train_idx = ~test_idx

        if test_idx.sum() == 0 or train_idx.sum() == 0:
            continue

        # Normalize
        win_tr, win_te = normalize_data(windows[train_idx], windows[test_idx])
        feat_tr, feat_te = normalize_data(features[train_idx], features[test_idx])
        tgt_train, tgt_test = targets[train_idx], targets[test_idx]
        mask_train, mask_test = mask[train_idx], mask[test_idx]

        # Pos weight from training set
        pos_weight = _compute_pos_weight_masked(tgt_train, mask_train).to(device)
        fold_config = {**config, "pos_weight": pos_weight}

        # Validation split
        val_loader = None
        n_train = len(tgt_train)
        n_val = max(1, int(n_train * 0.1))
        if n_train > 10:
            perm = np.random.RandomState(42).permutation(n_train)
            val_idx, tr_idx = perm[:n_val], perm[n_val:]

            val_ds = _make_global_quality_dataset(
                input_mode, win_tr[val_idx], feat_tr[val_idx],
                tgt_train[val_idx], mask_train[val_idx]
            )
            val_loader = DataLoader(val_ds, batch_size=config["batch_size"], shuffle=False)

            train_ds = _make_global_quality_dataset(
                input_mode, win_tr[tr_idx], feat_tr[tr_idx],
                tgt_train[tr_idx], mask_train[tr_idx]
            )
        else:
            train_ds = _make_global_quality_dataset(
                input_mode, win_tr, feat_tr, tgt_train, mask_train
            )

        train_loader = DataLoader(
            train_ds, batch_size=config["batch_size"], shuffle=True,
            drop_last=len(train_ds) > config["batch_size"]
        )

        # Test set
        test_ds = _make_global_quality_dataset(
            input_mode, win_te, feat_te, tgt_test, mask_test
        )
        test_loader = DataLoader(test_ds, batch_size=config["batch_size"], shuffle=False)

        # Fresh model
        model = model_factory().to(device)
        best_val = train_quality_fold(
            model, train_loader, val_loader, fold_config, device, masked=True
        )

        # Predict
        model.eval()
        fold_preds, fold_targets, fold_masks = [], [], []
        with torch.no_grad():
            for batch in test_loader:
                *inputs, tgts, msk = [b.to(device) for b in batch]
                logits = model(*inputs)
                preds = (logits.sigmoid() > 0.5).float()
                fold_preds.append(preds.cpu().numpy())
                fold_targets.append(tgts.cpu().numpy())
                fold_masks.append(msk.cpu().numpy())

        fold_preds = np.concatenate(fold_preds)
        fold_targets = np.concatenate(fold_targets)
        fold_masks = np.concatenate(fold_masks)

        # Masked macro F1
        f1s = []
        for j in range(fold_targets.shape[1]):
            valid = fold_masks[:, j] == 1
            if valid.sum() > 0:
                f1s.append(f1_score(fold_targets[valid, j], fold_preds[valid, j], zero_division=0))
        fold_f1 = np.mean(f1s) if f1s else 0.0
        per_fold_f1[str(pid)] = float(fold_f1)

        all_y_true.append(fold_targets)
        all_y_pred.append(fold_preds)
        all_masks.append(fold_masks)
        all_ex_labels.append(exercise_labels[test_idx])

        elapsed = time.time() - t0
        if verbose:
            val_str = f"val_f1={best_val:.4f} " if val_loader else ""
            print(f"  P{pid}: {val_str}test_f1={fold_f1:.4f} ({elapsed:.1f}s)")

    all_y_true = np.concatenate(all_y_true)
    all_y_pred = np.concatenate(all_y_pred)
    all_masks = np.concatenate(all_masks)
    all_ex_labels = np.concatenate(all_ex_labels)
    return all_y_true, all_y_pred, all_masks, all_ex_labels, per_fold_f1


# ============================================================================
# Metrics
# ============================================================================

def compute_quality_metrics(y_true, y_pred, criteria_names):
    """Compute per-criterion and aggregate quality metrics.

    Args:
        y_true: (N, C) binary array
        y_pred: (N, C) binary array
        criteria_names: list of C criterion names

    Returns:
        dict with per_criterion metrics, hamming_accuracy, exact_match_ratio, macro_f1
    """
    per_criterion = {}
    f1s = []
    for j, name in enumerate(criteria_names):
        p = float(precision_score(y_true[:, j], y_pred[:, j], zero_division=0))
        r = float(recall_score(y_true[:, j], y_pred[:, j], zero_division=0))
        f = float(f1_score(y_true[:, j], y_pred[:, j], zero_division=0))
        support_pos = int(y_true[:, j].sum())
        per_criterion[name] = {
            "precision": round(p, 4),
            "recall": round(r, 4),
            "f1": round(f, 4),
            "support_pos": support_pos,
            "support_total": len(y_true),
        }
        f1s.append(f)

    # Hamming accuracy: fraction of correct individual predictions
    hamming_acc = float((y_true == y_pred).mean())

    # Exact match: fraction of samples where all criteria match
    exact_match = float((y_true == y_pred).all(axis=1).mean())

    macro_f1 = float(np.mean(f1s))

    return {
        "macro_f1": round(macro_f1, 4),
        "hamming_accuracy": round(hamming_acc, 4),
        "exact_match_ratio": round(exact_match, 4),
        "per_criterion": per_criterion,
    }


def compute_global_quality_metrics(y_true, y_pred, mask, exercise_labels):
    """Compute quality metrics for the global model, broken down per exercise.

    Returns:
        dict with overall metrics + per_exercise breakdown
    """
    # Overall (masked)
    overall_f1s = []
    overall_per_criterion = {}
    for j, name in enumerate(ALL_CRITERIA):
        valid = mask[:, j] == 1
        if valid.sum() > 0:
            f = float(f1_score(y_true[valid, j], y_pred[valid, j], zero_division=0))
            p = float(precision_score(y_true[valid, j], y_pred[valid, j], zero_division=0))
            r = float(recall_score(y_true[valid, j], y_pred[valid, j], zero_division=0))
            overall_per_criterion[name] = {
                "precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4),
                "support_pos": int(y_true[valid, j].sum()),
                "support_total": int(valid.sum()),
            }
            overall_f1s.append(f)

    overall_macro_f1 = float(np.mean(overall_f1s)) if overall_f1s else 0.0

    # Per exercise
    per_exercise = {}
    criterion_to_idx = {c: i for i, c in enumerate(ALL_CRITERIA)}

    for exercise_name, criteria in EXERCISE_CRITERIA.items():
        ex_mask = exercise_labels == exercise_name
        if ex_mask.sum() == 0:
            continue
        col_indices = [criterion_to_idx[c] for c in criteria]
        ex_true = y_true[ex_mask][:, col_indices]
        ex_pred = y_pred[ex_mask][:, col_indices]
        per_exercise[exercise_name] = compute_quality_metrics(ex_true, ex_pred, criteria)

    return {
        "overall_macro_f1": round(overall_macro_f1, 4),
        "overall_per_criterion": overall_per_criterion,
        "per_exercise": per_exercise,
        "criteria": ALL_CRITERIA,
    }
