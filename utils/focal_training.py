"""Multi-task LOSO training v2: focal loss, criteria filtering, separate LRs."""

import json
import os
import pickle
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as torch_f
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader, Dataset

from utils.quality_training import (
    ALL_CRITERIA,
    EXERCISE_CRITERIA,
    prepare_global_targets,
)
from utils.training import normalize_data

DEFAULT_FOCAL_CONFIG = {
    "epochs": 60,
    "batch_size": 32,
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "patience": 12,
    "alpha": 1.0,              # quality loss weight
    # --- v2 additions ---
    "focal_gamma": 2.0,        # focal loss gamma (0 = standard BCE)
    "filter_criteria": True,   # exclude near-zero-variance criteria
    "min_variance": 0.005,     # minimum variance threshold (catches truly constant criteria)
    "separate_lrs": True,      # per-component learning rates
    "lr_signal": 1e-3,         # signal path LR
    "lr_feature": 5e-4,        # feature path LR (converges faster)
    "lr_fusion": 1e-3,         # fusion LR
    "lr_heads": 1e-3,          # task heads LR
    # --- v2.1 additions ---
    "augment": False,          # data augmentation
    "aug_amplitude": 0.2,      # amplitude scaling range (1 ± this)
    "aug_noise_std": 0.05,     # Gaussian noise std for windows
    "aug_feat_dropout": 0.1,   # random feature zeroing probability
    "tune_thresholds": False,  # per-criterion threshold tuning on val set
}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================================
# Focal loss
# ============================================================================

class FocalBCEWithLogitsLoss(nn.Module):
    """Binary focal loss for imbalanced multi-label classification.

    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

    When gamma=0, this reduces to standard BCEWithLogitsLoss.
    """

    def __init__(self, gamma=2.0, pos_weight=None, reduction="none"):
        super().__init__()
        self.gamma = gamma
        self.pos_weight = pos_weight
        self.reduction = reduction

    def forward(self, logits, targets):
        # Standard BCE per element (no reduction)
        bce = torch_f.binary_cross_entropy_with_logits(
            logits, targets, reduction="none"
        )

        if self.gamma == 0:
            # Apply pos_weight manually if gamma=0
            if self.pos_weight is not None:
                pw = self.pos_weight.to(logits.device)
                weight = targets * pw + (1 - targets)
                loss = bce * weight
            else:
                loss = bce
        else:
            probs = torch.sigmoid(logits)
            p_t = targets * probs + (1 - targets) * (1 - probs)
            focal_weight = (1 - p_t) ** self.gamma

            # pos_weight: up-weight positive class
            if self.pos_weight is not None:
                pw = self.pos_weight.to(logits.device)
                class_weight = targets * pw + (1 - targets)
                loss = focal_weight * class_weight * bce
            else:
                loss = focal_weight * bce

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


# ============================================================================
# Dataset
# ============================================================================

class FocalDataset(Dataset):
    """Dataset for multi-task training with optional augmentation."""

    def __init__(self, windows, features, exercise_labels, quality_targets, quality_mask,
                 augment=False, aug_amplitude=0.2, aug_noise_std=0.05, aug_feat_dropout=0.1):
        self.windows = torch.tensor(windows, dtype=torch.float32)
        self.features = torch.tensor(features, dtype=torch.float32)
        self.exercise_labels = torch.tensor(exercise_labels, dtype=torch.long)
        self.quality_targets = torch.tensor(quality_targets, dtype=torch.float32)
        self.quality_mask = torch.tensor(quality_mask, dtype=torch.float32)
        self.augment = augment
        self.aug_amplitude = aug_amplitude
        self.aug_noise_std = aug_noise_std
        self.aug_feat_dropout = aug_feat_dropout

    def __len__(self):
        return len(self.exercise_labels)

    def __getitem__(self, idx):
        windows = self.windows[idx]
        features = self.features[idx]

        if self.augment and self.training_mode:
            # Amplitude scaling per channel: multiply by random factor in [1-a, 1+a]
            n_channels = windows.shape[1]
            scale = 1.0 + (torch.rand(1, n_channels) * 2 - 1) * self.aug_amplitude
            windows = windows * scale

            # Gaussian noise on windows
            if self.aug_noise_std > 0:
                windows = windows + torch.randn_like(windows) * self.aug_noise_std

            # Random feature dropout
            if self.aug_feat_dropout > 0:
                feat_mask = (torch.rand_like(features) > self.aug_feat_dropout).float()
                features = features * feat_mask

        return (
            windows,
            features,
            self.exercise_labels[idx],
            self.quality_targets[idx],
            self.quality_mask[idx],
        )

    @property
    def training_mode(self):
        """Augmentation only during training."""
        return getattr(self, '_training', True)

    def train(self):
        self._training = True

    def eval(self):
        self._training = False


# ============================================================================
# Criteria filtering
# ============================================================================

def compute_criteria_mask(quality_targets, quality_mask, min_variance=0.01):
    """Identify criteria with enough variance to be learnable.

    Returns:
        active_criteria: boolean array (n_criteria,) — True if criterion is active
        n_filtered: number of criteria filtered out
    """
    n_criteria = quality_targets.shape[1]
    active = np.ones(n_criteria, dtype=bool)

    for j in range(n_criteria):
        valid = quality_mask[:, j] == 1
        if valid.sum() < 10:
            active[j] = False
            continue
        vals = quality_targets[valid, j]
        variance = vals.var()
        if variance < min_variance:
            active[j] = False

    return active, int((~active).sum())


# ============================================================================
# Data loading
# ============================================================================

def load_focal_data(ws, data_dir="data/processed"):
    """Load all data needed for multi-task training v2.

    Returns same as v1 load_baseline_data.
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


def _tune_thresholds(model, val_loader, device, active_criteria=None, n_thresholds=21):
    """Find optimal per-criterion thresholds on validation set.

    Tests thresholds from 0.2 to 0.8 and picks the one maximizing F1 per criterion.
    Returns array of shape (n_criteria,) with optimal thresholds.
    """
    model.eval()
    all_q_true, all_q_probs, all_q_mask = [], [], []

    with torch.no_grad():
        for windows, features, _, q_targets, q_mask in val_loader:
            windows = windows.to(device)
            features = features.to(device)
            _, q_logits = model(windows, features)
            all_q_true.append(q_targets.numpy())
            all_q_probs.append(q_logits.sigmoid().cpu().numpy())
            all_q_mask.append(q_mask.numpy())

    all_q_true = np.concatenate(all_q_true)
    all_q_probs = np.concatenate(all_q_probs)
    all_q_mask = np.concatenate(all_q_mask)

    n_criteria = all_q_true.shape[1]
    thresholds = np.linspace(0.2, 0.8, n_thresholds)
    best_thresholds = np.full(n_criteria, 0.5)

    for j in range(n_criteria):
        if active_criteria is not None and not active_criteria[j]:
            continue
        valid = all_q_mask[:, j] == 1
        if valid.sum() < 5:
            continue

        true_j = all_q_true[valid, j]
        probs_j = all_q_probs[valid, j]

        best_f1 = -1.0
        for t in thresholds:
            pred_j = (probs_j > t).astype(np.float32)
            f = f1_score(true_j, pred_j, zero_division=0)
            if f > best_f1:
                best_f1 = f
                best_thresholds[j] = t

    return best_thresholds


def _build_optimizer(model, config):
    """Build optimizer with optional per-component learning rates."""
    if config.get("separate_lrs", False):
        param_groups = [
            {"params": list(model.signal_conv.parameters()) +
                       list(model.signal_gru.parameters()) +
                       list(model.signal_attention.parameters()) +
                       list(model.signal_proj.parameters()),
             "lr": config["lr_signal"]},
            {"params": list(model.feature_path.parameters()),
             "lr": config["lr_feature"]},
            {"params": list(model.fusion.parameters()),
             "lr": config["lr_fusion"]},
            {"params": list(model.exercise_head.parameters()) +
                       list(model.quality_head.parameters()),
             "lr": config["lr_heads"]},
        ]
        return torch.optim.Adam(param_groups, weight_decay=config["weight_decay"])
    else:
        return torch.optim.Adam(
            model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"]
        )


def _val_combined_metric(model, val_loader, device, active_criteria=None, exercise_weight=0.5):
    """Compute combined validation metric."""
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
        # Skip filtered criteria
        if active_criteria is not None and not active_criteria[j]:
            continue
        valid = all_q_mask[:, j] == 1
        if valid.sum() > 0:
            f1s.append(f1_score(all_q_true[valid, j], all_q_pred[valid, j], zero_division=0))
    q_f1 = np.mean(f1s) if f1s else 0.0

    return exercise_weight * ex_acc + (1 - exercise_weight) * q_f1, ex_acc, q_f1


def train_focal_fold(model, train_loader, val_loader, config, device=DEVICE,
                       active_criteria=None):
    """Train multi-task model v2 for one LOSO fold.

    Returns:
        best_val_combined, best_val_ex_acc, best_val_q_f1
    """
    optimizer = _build_optimizer(model, config)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config["epochs"]
    )

    exercise_criterion = nn.CrossEntropyLoss()

    gamma = config.get("focal_gamma", 0.0)
    quality_criterion = FocalBCEWithLogitsLoss(
        gamma=gamma,
        pos_weight=config.get("pos_weight"),
        reduction="none",
    )
    alpha = config.get("alpha", 1.0)

    # Build criteria loss mask (on device) to zero out filtered criteria
    criteria_loss_mask = None
    if active_criteria is not None:
        criteria_loss_mask = torch.tensor(
            active_criteria, dtype=torch.float32
        ).to(device)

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
            # Apply both exercise-mask and criteria-filter mask
            effective_mask = q_mask
            if criteria_loss_mask is not None:
                effective_mask = effective_mask * criteria_loss_mask.unsqueeze(0)
            q_loss = (q_loss_per_element * effective_mask).sum() / effective_mask.sum().clamp(min=1.0)

            loss = ex_loss + alpha * q_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        scheduler.step()

        if val_loader is not None:
            combined, ex_acc, q_f1 = _val_combined_metric(
                model, val_loader, device, active_criteria
            )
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

def run_focal_loso(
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
    """Full LOSO cross-validation for multi-task model v2.

    Returns:
        exercise_results, quality_results, extra_info
    """
    if config is None:
        config = DEFAULT_FOCAL_CONFIG.copy()

    # --- Criteria filtering ---
    active_criteria = None
    filtered_names = []
    if config.get("filter_criteria", False):
        active_criteria, n_filtered = compute_criteria_mask(
            quality_targets, quality_mask,
            min_variance=config.get("min_variance", 0.01)
        )
        filtered_names = [ALL_CRITERIA[i] for i in range(len(ALL_CRITERIA)) if not active_criteria[i]]
        if verbose:
            print(f"  Criteria filtering: {n_filtered} filtered out of {len(ALL_CRITERIA)}")
            if filtered_names:
                print(f"  Filtered: {filtered_names}")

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

        # Augmentation settings
        use_aug = config.get("augment", False)
        aug_kw = {
            "augment": use_aug,
            "aug_amplitude": config.get("aug_amplitude", 0.2),
            "aug_noise_std": config.get("aug_noise_std", 0.05),
            "aug_feat_dropout": config.get("aug_feat_dropout", 0.1),
        }

        # Validation split (10% random)
        val_loader = None
        n_train = len(y_train)
        n_val = max(1, int(n_train * 0.1))
        if n_train > 10:
            perm = np.random.RandomState(42).permutation(n_train)
            val_idx, tr_idx = perm[:n_val], perm[n_val:]

            val_ds = FocalDataset(
                win_tr[val_idx], feat_tr[val_idx], y_train[val_idx],
                qt_train[val_idx], qm_train[val_idx]
            )
            val_ds.eval()  # no augmentation on val
            val_loader = DataLoader(val_ds, batch_size=config["batch_size"], shuffle=False)

            train_ds = FocalDataset(
                win_tr[tr_idx], feat_tr[tr_idx], y_train[tr_idx],
                qt_train[tr_idx], qm_train[tr_idx], **aug_kw
            )
        else:
            train_ds = FocalDataset(win_tr, feat_tr, y_train, qt_train, qm_train, **aug_kw)

        train_loader = DataLoader(
            train_ds, batch_size=config["batch_size"], shuffle=True,
            drop_last=len(train_ds) > config["batch_size"]
        )

        # Test set
        test_ds = FocalDataset(win_te, feat_te, y_test, qt_test, qm_test)
        test_loader = DataLoader(test_ds, batch_size=config["batch_size"], shuffle=False)

        # Fresh model
        model = model_factory().to(device)
        best_combined, best_ex, best_q = train_focal_fold(
            model, train_loader, val_loader, fold_config, device,
            active_criteria=active_criteria,
        )

        # Threshold tuning on val set
        fold_thresholds = np.full(quality_targets.shape[1], 0.5)
        if config.get("tune_thresholds", False) and val_loader is not None:
            fold_thresholds = _tune_thresholds(
                model, val_loader, device, active_criteria
            )

        # Predict
        model.eval()
        fold_ex_preds, fold_q_preds, fold_q_targets, fold_q_masks = [], [], [], []
        thresh_t = torch.tensor(fold_thresholds, dtype=torch.float32)
        with torch.no_grad():
            for windows_b, features_b, ex_labels_b, q_targets_b, q_mask_b in test_loader:
                windows_b = windows_b.to(device)
                features_b = features_b.to(device)
                ex_logits, q_logits = model(windows_b, features_b)

                fold_ex_preds.append(ex_logits.argmax(dim=1).cpu().numpy())
                q_probs = q_logits.sigmoid().cpu()
                fold_q_preds.append((q_probs > thresh_t).float().numpy())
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

        # Quality metrics (only active criteria)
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
    extra_info = {
        "active_criteria": active_criteria,
        "filtered_criteria": filtered_names,
    }
    return exercise_results, quality_results, extra_info


# ============================================================================
# Metrics
# ============================================================================

def compute_focal_metrics(exercise_results, quality_results, le, active_criteria=None):
    """Compute comprehensive metrics for both tasks.

    If active_criteria provided, filtered criteria are excluded from macro averages
    but still reported individually (marked as filtered).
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
    active_f1s = []
    all_f1s = []
    for j, name in enumerate(ALL_CRITERIA):
        valid = q_mask[:, j] == 1
        is_active = active_criteria[j] if active_criteria is not None else True
        if valid.sum() > 0:
            f = float(f1_score(q_true[valid, j], q_pred[valid, j], zero_division=0))
            p = float(precision_score(q_true[valid, j], q_pred[valid, j], zero_division=0))
            r = float(recall_score(q_true[valid, j], q_pred[valid, j], zero_division=0))
            overall_per_criterion[name] = {
                "precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4),
                "support_pos": int(q_true[valid, j].sum()),
                "support_total": int(valid.sum()),
                "filtered": not is_active,
            }
            all_f1s.append(f)
            if is_active:
                active_f1s.append(f)

    # Macro F1 over active criteria only
    active_macro_f1 = float(np.mean(active_f1s)) if active_f1s else 0.0
    # Also report "all" macro F1 for comparability with v1
    all_macro_f1 = float(np.mean(all_f1s)) if all_f1s else 0.0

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
        ex_active_f1s = []
        ex_per_crit = {}
        for k, col_name in enumerate(criteria):
            f = float(f1_score(ex_true[:, k], ex_pred[:, k], zero_division=0))
            p = float(precision_score(ex_true[:, k], ex_pred[:, k], zero_division=0))
            r = float(recall_score(ex_true[:, k], ex_pred[:, k], zero_division=0))
            global_idx = criterion_to_idx[col_name]
            is_active = active_criteria[global_idx] if active_criteria is not None else True
            ex_per_crit[col_name] = {
                "precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4),
                "filtered": not is_active,
            }
            ex_f1s.append(f)
            if is_active:
                ex_active_f1s.append(f)

        hamming = float((ex_true == ex_pred).mean())
        exact_match = float((ex_true == ex_pred).all(axis=1).mean())

        per_exercise[exercise_name] = {
            "macro_f1": round(float(np.mean(ex_active_f1s)) if ex_active_f1s else 0.0, 4),
            "macro_f1_all": round(float(np.mean(ex_f1s)) if ex_f1s else 0.0, 4),
            "hamming_accuracy": round(hamming, 4),
            "exact_match_ratio": round(exact_match, 4),
            "per_criterion": ex_per_crit,
        }

    q_metrics = {
        "overall_macro_f1": round(active_macro_f1, 4),
        "overall_macro_f1_all": round(all_macro_f1, 4),
        "overall_per_criterion": overall_per_criterion,
        "per_exercise": per_exercise,
        "per_fold_f1": {k: round(v, 4) for k, v in per_fold_f1.items()},
        "criteria": ALL_CRITERIA,
        "filtered_criteria": [ALL_CRITERIA[i] for i in range(len(ALL_CRITERIA))
                              if active_criteria is not None and not active_criteria[i]],
        "n_active_criteria": int(active_criteria.sum()) if active_criteria is not None else len(ALL_CRITERIA),
    }

    return {"exercise": ex_metrics, "quality": q_metrics}
