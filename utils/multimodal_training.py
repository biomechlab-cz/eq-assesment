"""Multi-task LOSO training v3: 4-path model with synergy + image modalities."""

import os
import pickle
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader

from utils.data import MultimodalDataset
from utils.quality_training import (
    ALL_CRITERIA,
    EXERCISE_CRITERIA,
    prepare_global_targets,
)
from utils.focal_training import (
    FocalBCEWithLogitsLoss,
    compute_criteria_mask,
    _compute_pos_weight_masked,
)
from utils.training import normalize_data

DEFAULT_MULTIMODAL_CONFIG = {
    "epochs": 60,
    "batch_size": 32,
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "patience": 12,
    "alpha": 1.0,
    "focal_gamma": 2.0,
    "filter_criteria": True,
    "min_variance": 0.005,
    "separate_lrs": True,
    "lr_signal": 1e-3,
    "lr_feature": 5e-4,
    "lr_fusion": 1e-3,
    "lr_heads": 1e-3,
    "lr_synergy": 5e-4,
    "lr_image": 1e-3,
    "augment": True,
    "aug_amplitude": 0.2,
    "aug_noise_std": 0.05,
    "aug_feat_dropout": 0.1,
    "tune_thresholds": True,
}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================================
# Data loading
# ============================================================================

def load_multimodal_data(ws, data_dir="data/processed"):
    """Load all modalities for v3 training.

    Returns:
        windows, features, synergy, images (or None), exercise_labels_str,
        y, quality_targets, quality_mask, participants, le
    """
    with open(os.path.join(data_dir, f"windowed_{ws}.pkl"), "rb") as f:
        wind_pkl = pickle.load(f)
    with open(os.path.join(data_dir, f"features_{ws}.pkl"), "rb") as f:
        feat_pkl = pickle.load(f)
    with open(os.path.join(data_dir, f"synergy_{ws}.pkl"), "rb") as f:
        syn_pkl = pickle.load(f)

    # Images — optional
    img_path = os.path.join(data_dir, f"images_{ws}.pkl")
    images = None
    if os.path.exists(img_path):
        with open(img_path, "rb") as f:
            img_pkl = pickle.load(f)
        images = img_pkl["data"].astype(np.float32)

    windows = wind_pkl["data"].astype(np.float32)
    features = feat_pkl["features"].values.astype(np.float32)
    synergy = syn_pkl["features"].values.astype(np.float32)
    exercise_labels_str = feat_pkl["exercise_labels"]
    quality_df = feat_pkl["quality_labels"]
    participants = feat_pkl["participant_ids"]

    le = LabelEncoder()
    le.fit(np.sort(np.unique(exercise_labels_str)))
    y = le.transform(exercise_labels_str)

    quality_targets, quality_mask = prepare_global_targets(quality_df, exercise_labels_str)

    return (windows, features, synergy, images, exercise_labels_str,
            y, quality_targets, quality_mask, participants, le)


# ============================================================================
# Optimizer
# ============================================================================

def _build_optimizer_v3(model, config):
    """Build optimizer with per-component learning rates for v3."""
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
        if model.use_synergy:
            param_groups.append({
                "params": list(model.synergy_path.parameters()),
                "lr": config.get("lr_synergy", 5e-4),
            })
        if model.use_images:
            param_groups.append({
                "params": list(model.image_cnn.parameters()) +
                         list(model.image_proj.parameters()),
                "lr": config.get("lr_image", 1e-3),
            })
        return torch.optim.Adam(param_groups, weight_decay=config["weight_decay"])
    else:
        return torch.optim.Adam(
            model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"]
        )


# ============================================================================
# Validation metric
# ============================================================================

def _tune_thresholds_v3(model, val_loader, device, has_images, active_criteria=None, n_thresholds=21):
    """Find optimal per-criterion thresholds on validation set (v3 dataset format)."""
    model.eval()
    all_q_true, all_q_probs, all_q_mask = [], [], []

    with torch.no_grad():
        for batch in val_loader:
            win, feat, syn, img, _, q_targets, q_mask = batch
            win, feat, syn = win.to(device), feat.to(device), syn.to(device)
            img_d = img.to(device) if has_images else None
            _, q_logits = model(win, feat, syn, img_d)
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


def _val_combined_metric_v3(model, val_loader, device, has_images, active_criteria=None):
    model.eval()
    all_ex_true, all_ex_pred = [], []
    all_q_true, all_q_pred, all_q_mask = [], [], []

    with torch.no_grad():
        for batch in val_loader:
            win, feat, syn, img, ex_lab, q_tgt, q_msk = batch
            win, feat, syn = win.to(device), feat.to(device), syn.to(device)
            img_d = img.to(device) if has_images else None

            ex_logits, q_logits = model(win, feat, syn, img_d)

            all_ex_true.append(ex_lab.numpy())
            all_ex_pred.append(ex_logits.argmax(dim=1).cpu().numpy())
            all_q_true.append(q_tgt.numpy())
            all_q_pred.append((q_logits.sigmoid() > 0.5).float().cpu().numpy())
            all_q_mask.append(q_msk.numpy())

    all_ex_true = np.concatenate(all_ex_true)
    all_ex_pred = np.concatenate(all_ex_pred)
    all_q_true = np.concatenate(all_q_true)
    all_q_pred = np.concatenate(all_q_pred)
    all_q_mask = np.concatenate(all_q_mask)

    ex_acc = accuracy_score(all_ex_true, all_ex_pred)
    f1s = []
    for j in range(all_q_true.shape[1]):
        if active_criteria is not None and not active_criteria[j]:
            continue
        valid = all_q_mask[:, j] == 1
        if valid.sum() > 0:
            f1s.append(f1_score(all_q_true[valid, j], all_q_pred[valid, j], zero_division=0))
    q_f1 = np.mean(f1s) if f1s else 0.0

    return 0.5 * ex_acc + 0.5 * q_f1, ex_acc, q_f1


# ============================================================================
# Fold training
# ============================================================================

def train_multimodal_fold(model, train_loader, val_loader, config, device, has_images,
                       active_criteria=None):
    optimizer = _build_optimizer_v3(model, config)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["epochs"])

    exercise_criterion = nn.CrossEntropyLoss()
    quality_criterion = FocalBCEWithLogitsLoss(
        gamma=config.get("focal_gamma", 2.0),
        pos_weight=config.get("pos_weight"),
        reduction="none",
    )
    alpha = config.get("alpha", 1.0)

    criteria_loss_mask = None
    if active_criteria is not None:
        criteria_loss_mask = torch.tensor(active_criteria, dtype=torch.float32).to(device)

    best_val_combined = 0.0
    best_val_ex_acc = 0.0
    best_val_q_f1 = 0.0
    best_state = None
    patience_counter = 0

    for epoch in range(config["epochs"]):
        model.train()
        for batch in train_loader:
            win, feat, syn, img, ex_lab, q_tgt, q_msk = batch
            win = win.to(device)
            feat = feat.to(device)
            syn = syn.to(device)
            img_d = img.to(device) if has_images else None
            ex_lab = ex_lab.to(device)
            q_tgt = q_tgt.to(device)
            q_msk = q_msk.to(device)

            optimizer.zero_grad()
            ex_logits, q_logits = model(win, feat, syn, img_d)

            ex_loss = exercise_criterion(ex_logits, ex_lab)
            q_loss_per = quality_criterion(q_logits, q_tgt)
            effective_mask = q_msk
            if criteria_loss_mask is not None:
                effective_mask = effective_mask * criteria_loss_mask.unsqueeze(0)
            q_loss = (q_loss_per * effective_mask).sum() / effective_mask.sum().clamp(min=1.0)

            loss = ex_loss + alpha * q_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        scheduler.step()

        if val_loader is not None:
            combined, ex_acc, q_f1 = _val_combined_metric_v3(
                model, val_loader, device, has_images, active_criteria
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

def run_multimodal_loso(
    model_factory, windows, features, synergy, images,
    y, exercise_labels_str, quality_targets, quality_mask, participants,
    config=None, device=DEVICE, verbose=True,
):
    if config is None:
        config = DEFAULT_MULTIMODAL_CONFIG.copy()

    has_images = images is not None

    # Criteria filtering
    active_criteria = None
    filtered_names = []
    if config.get("filter_criteria", False):
        active_criteria, n_filtered = compute_criteria_mask(
            quality_targets, quality_mask, config.get("min_variance", 0.005)
        )
        filtered_names = [ALL_CRITERIA[i] for i in range(len(ALL_CRITERIA)) if not active_criteria[i]]
        if verbose:
            print(f"  Criteria filtering: {n_filtered} filtered, {int(active_criteria.sum())} active")

    unique_pids = np.unique(participants)
    all_ex_true, all_ex_pred = [], []
    per_fold_ex_acc = {}
    all_q_true, all_q_pred, all_q_mask, all_q_ex_labels = [], [], [], []
    per_fold_q_f1 = {}

    aug_kw = {
        "augment": config.get("augment", False),
        "aug_amplitude": config.get("aug_amplitude", 0.2),
        "aug_noise_std": config.get("aug_noise_std", 0.05),
        "aug_feat_dropout": config.get("aug_feat_dropout", 0.1),
    }

    for pid in unique_pids:
        t0 = time.time()
        test_mask = participants == pid
        train_mask = ~test_mask
        if test_mask.sum() == 0 or train_mask.sum() == 0:
            continue

        # Normalize each modality
        win_tr, win_te = normalize_data(windows[train_mask], windows[test_mask])
        feat_tr, feat_te = normalize_data(features[train_mask], features[test_mask])
        syn_tr, syn_te = normalize_data(synergy[train_mask], synergy[test_mask])

        img_tr = images[train_mask] if has_images else None
        img_te = images[test_mask] if has_images else None

        y_train, y_test = y[train_mask], y[test_mask]
        qt_train, qt_test = quality_targets[train_mask], quality_targets[test_mask]
        qm_train, qm_test = quality_mask[train_mask], quality_mask[test_mask]
        ex_str_test = exercise_labels_str[test_mask]

        pos_weight = _compute_pos_weight_masked(qt_train, qm_train).to(device)
        fold_config = {**config, "pos_weight": pos_weight}

        # Val split
        val_loader = None
        n_train = len(y_train)
        n_val = max(1, int(n_train * 0.1))
        if n_train > 10:
            perm = np.random.RandomState(42).permutation(n_train)
            val_idx, tr_idx = perm[:n_val], perm[n_val:]

            val_ds = MultimodalDataset(
                win_tr[val_idx], feat_tr[val_idx], syn_tr[val_idx],
                img_tr[val_idx] if has_images else None,
                y_train[val_idx], qt_train[val_idx], qm_train[val_idx],
            )
            val_ds.eval()
            val_loader = DataLoader(val_ds, batch_size=config["batch_size"], shuffle=False)

            train_ds = MultimodalDataset(
                win_tr[tr_idx], feat_tr[tr_idx], syn_tr[tr_idx],
                img_tr[tr_idx] if has_images else None,
                y_train[tr_idx], qt_train[tr_idx], qm_train[tr_idx],
                **aug_kw,
            )
        else:
            train_ds = MultimodalDataset(
                win_tr, feat_tr, syn_tr, img_tr,
                y_train, qt_train, qm_train, **aug_kw,
            )

        train_loader = DataLoader(
            train_ds, batch_size=config["batch_size"], shuffle=True,
            drop_last=len(train_ds) > config["batch_size"],
        )

        test_ds = MultimodalDataset(win_te, feat_te, syn_te, img_te,
                                y_test, qt_test, qm_test)
        test_ds.eval()
        test_loader = DataLoader(test_ds, batch_size=config["batch_size"], shuffle=False)

        model = model_factory().to(device)
        best_combined, best_ex, best_q = train_multimodal_fold(
            model, train_loader, val_loader, fold_config, device,
            has_images, active_criteria,
        )

        # Threshold tuning
        fold_thresholds = np.full(quality_targets.shape[1], 0.5)
        if config.get("tune_thresholds", False) and val_loader is not None:
            fold_thresholds = _tune_thresholds_v3(
                model, val_loader, device, has_images, active_criteria
            )

        # Predict
        model.eval()
        fold_ex_preds, fold_q_preds, fold_q_targets, fold_q_masks = [], [], [], []
        thresh_t = torch.tensor(fold_thresholds, dtype=torch.float32)
        with torch.no_grad():
            for batch in test_loader:
                win_b, feat_b, syn_b, img_b, _, q_tgt_b, q_msk_b = batch
                win_b = win_b.to(device)
                feat_b = feat_b.to(device)
                syn_b = syn_b.to(device)
                img_d = img_b.to(device) if has_images else None

                ex_logits, q_logits = model(win_b, feat_b, syn_b, img_d)
                fold_ex_preds.append(ex_logits.argmax(dim=1).cpu().numpy())
                q_probs = q_logits.sigmoid().cpu()
                fold_q_preds.append((q_probs > thresh_t).float().numpy())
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
        "has_images": has_images,
    }
    return exercise_results, quality_results, extra_info


# ============================================================================
# Metrics (reuse v2 metrics function)
# ============================================================================

from utils.focal_training import compute_focal_metrics as compute_multimodal_metrics  # noqa: E402
