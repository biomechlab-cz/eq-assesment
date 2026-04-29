"""Multi-task LOSO training v4: 3-path model, all innovations, no images.

Innovations:
1. Multi-Granularity Temporal Patches (in model)
2. Synergy deviation from reference patterns (computed per fold)
3. Cross-Modal Gated Fusion (in model)
4. Contrastive pre-training before multi-task fine-tuning
"""

import os
import pickle
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader, Dataset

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
from utils.focal_training import compute_focal_metrics as compute_proposed_metrics
from utils.models.proposed import SupConLoss
from utils.training import normalize_data

DEFAULT_PROPOSED_CONFIG = {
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
    "augment": True,
    "aug_amplitude": 0.2,
    "aug_noise_std": 0.05,
    "aug_feat_dropout": 0.1,
    "tune_thresholds": True,
    # v4 innovations
    "use_multigran": True,
    "use_gated_fusion": True,
    "contrastive_pretrain_epochs": 10,
    "contrastive_lr": 5e-4,
    "contrastive_temperature": 0.1,
}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SYNERGY_H_COLS = [f"synergy{c}_{m}_weight"
                  for c in range(3)
                  for m in ["biceps", "triceps", "gastro", "rectus"]]


# ============================================================================
# Innovation 2: Synergy Deviation Features
# ============================================================================

def compute_synergy_deviation(synergy_features, exercise_labels, quality_df,
                              synergy_col_names, reference_mask=None):
    """Compute deviation of each window's synergy from reference (high-quality) patterns.

    Returns: (N, 15) float32 array of deviation features.
    """
    N = len(exercise_labels)
    deviation = np.zeros((N, 15), dtype=np.float32)

    if hasattr(synergy_features, 'values'):
        syn_vals = synergy_features.values
    else:
        syn_vals = synergy_features

    all_cols = list(synergy_features.columns) if hasattr(synergy_features, 'columns') else None
    if all_cols is not None:
        h_indices = [all_cols.index(c) for c in SYNERGY_H_COLS if c in all_cols]
    else:
        h_indices = list(range(12))

    h_weights = syn_vals[:, h_indices]

    if reference_mask is None:
        if 'overall quality' in quality_df.columns:
            qs = quality_df['overall quality'].values
            reference_mask = qs >= 9
        else:
            reference_mask = np.ones(N, dtype=bool)

    unique_exercises = np.unique(exercise_labels)
    for ex in unique_exercises:
        ex_mask = exercise_labels == ex
        ref_mask = ex_mask & reference_mask
        if ref_mask.sum() < 3:
            ref_mask = ex_mask

        ref_h = h_weights[ref_mask].mean(axis=0)
        ref_h_reshaped = ref_h.reshape(3, 4)

        ex_indices = np.where(ex_mask)[0]
        for idx in ex_indices:
            h = h_weights[idx].reshape(3, 4)

            for c in range(3):
                norm_h = np.linalg.norm(h[c])
                norm_ref = np.linalg.norm(ref_h_reshaped[c])
                if norm_h > 1e-8 and norm_ref > 1e-8:
                    deviation[idx, c] = 1.0 - np.dot(h[c], ref_h_reshaped[c]) / (norm_h * norm_ref)
                else:
                    deviation[idx, c] = 1.0

            for c in range(3):
                deviation[idx, 3 + c] = np.linalg.norm(h[c] - ref_h_reshaped[c])

            flat_h = h.flatten()
            flat_ref = ref_h.flatten()
            norm_fh = np.linalg.norm(flat_h)
            norm_fr = np.linalg.norm(flat_ref)
            if norm_fh > 1e-8 and norm_fr > 1e-8:
                deviation[idx, 6] = 1.0 - np.dot(flat_h, flat_ref) / (norm_fh * norm_fr)
            deviation[idx, 7] = np.linalg.norm(flat_h - flat_ref)

            for c in range(3):
                var_h = h[c].var()
                var_ref = ref_h_reshaped[c].var()
                deviation[idx, 8 + c] = var_h / var_ref if var_ref > 1e-8 else 1.0

            diff = np.abs(flat_h - flat_ref)
            deviation[idx, 11] = diff.mean()
            deviation[idx, 12] = diff.std()
            deviation[idx, 13] = diff.max()
            deviation[idx, 14] = diff.max() - diff.min()

    return np.nan_to_num(deviation, nan=0.0, posinf=10.0, neginf=0.0)


# ============================================================================
# Dataset (3-path: windows, features, synergy)
# ============================================================================

class ProposedDataset(Dataset):
    def __init__(self, windows, features, synergy_full,
                 exercise_labels, quality_targets, quality_mask,
                 augment=False, aug_amplitude=0.2, aug_noise_std=0.05, aug_feat_dropout=0.1):
        self.windows = torch.tensor(windows, dtype=torch.float32)
        self.features = torch.tensor(features, dtype=torch.float32)
        self.synergy_full = torch.tensor(synergy_full, dtype=torch.float32)
        self.exercise_labels = torch.tensor(exercise_labels, dtype=torch.long)
        self.quality_targets = torch.tensor(quality_targets, dtype=torch.float32)
        self.quality_mask = torch.tensor(quality_mask, dtype=torch.float32)
        self.augment = augment
        self.aug_amplitude = aug_amplitude
        self.aug_noise_std = aug_noise_std
        self.aug_feat_dropout = aug_feat_dropout
        self._training = True

    def __len__(self):
        return len(self.exercise_labels)

    def __getitem__(self, idx):
        windows = self.windows[idx]
        features = self.features[idx]
        synergy = self.synergy_full[idx]

        if self.augment and self._training:
            n_ch = windows.shape[1]
            scale = 1.0 + (torch.rand(1, n_ch) * 2 - 1) * self.aug_amplitude
            windows = windows * scale
            if self.aug_noise_std > 0:
                windows = windows + torch.randn_like(windows) * self.aug_noise_std
            if self.aug_feat_dropout > 0:
                feat_mask = (torch.rand_like(features) > self.aug_feat_dropout).float()
                features = features * feat_mask

        return (windows, features, synergy,
                self.exercise_labels[idx], self.quality_targets[idx], self.quality_mask[idx])

    def train(self):
        self._training = True

    def eval(self):
        self._training = False


# ============================================================================
# Data loading
# ============================================================================

def load_proposed_data(ws, data_dir="data/processed"):
    with open(os.path.join(data_dir, f"windowed_{ws}.pkl"), "rb") as f:
        wind_pkl = pickle.load(f)
    with open(os.path.join(data_dir, f"features_{ws}.pkl"), "rb") as f:
        feat_pkl = pickle.load(f)
    with open(os.path.join(data_dir, f"synergy_{ws}.pkl"), "rb") as f:
        syn_pkl = pickle.load(f)

    windows = wind_pkl["data"].astype(np.float32)
    features = feat_pkl["features"].values.astype(np.float32)
    synergy_df = syn_pkl["features"]
    exercise_labels_str = feat_pkl["exercise_labels"]
    quality_df = feat_pkl["quality_labels"]
    participants = feat_pkl["participant_ids"]

    le = LabelEncoder()
    le.fit(np.sort(np.unique(exercise_labels_str)))
    y = le.transform(exercise_labels_str)

    quality_targets, quality_mask = prepare_global_targets(quality_df, exercise_labels_str)

    return (windows, features, synergy_df, exercise_labels_str,
            y, quality_targets, quality_mask, quality_df, participants, le)


# ============================================================================
# Optimizer
# ============================================================================

def _build_optimizer(model, config):
    if not config.get("separate_lrs", False):
        return torch.optim.Adam(model.parameters(), lr=config["lr"],
                                weight_decay=config["weight_decay"])

    groups = []
    if model.use_multigran:
        groups.append({"params": list(model.signal_encoder.parameters()),
                       "lr": config["lr_signal"]})
    else:
        groups.append({"params": list(model.signal_conv.parameters()) +
                                 list(model.signal_gru.parameters()) +
                                 list(model.signal_attention.parameters()) +
                                 list(model.signal_proj.parameters()),
                       "lr": config["lr_signal"]})

    groups.append({"params": list(model.feature_path.parameters()), "lr": config["lr_feature"]})
    groups.append({"params": list(model.fusion.parameters()), "lr": config["lr_fusion"]})
    groups.append({"params": list(model.exercise_head.parameters()) +
                             list(model.quality_head.parameters()) +
                             list(model.contrastive_proj.parameters()),
                   "lr": config["lr_heads"]})

    if model.use_synergy:
        groups.append({"params": list(model.synergy_path.parameters()),
                       "lr": config.get("lr_synergy", 5e-4)})

    return torch.optim.Adam(groups, weight_decay=config["weight_decay"])


# ============================================================================
# Threshold tuning
# ============================================================================

def _tune_thresholds(model, val_loader, device, active_criteria=None):
    model.eval()
    all_q_true, all_q_probs, all_q_mask = [], [], []

    with torch.no_grad():
        for win, feat, syn, _, q_tgt, q_msk in val_loader:
            win, feat, syn = win.to(device), feat.to(device), syn.to(device)
            _, q_logits = model(win, feat, syn)
            all_q_true.append(q_tgt.numpy())
            all_q_probs.append(q_logits.sigmoid().cpu().numpy())
            all_q_mask.append(q_msk.numpy())

    all_q_true = np.concatenate(all_q_true)
    all_q_probs = np.concatenate(all_q_probs)
    all_q_mask = np.concatenate(all_q_mask)

    thresholds = np.linspace(0.2, 0.8, 21)
    best_thresholds = np.full(all_q_true.shape[1], 0.5)

    for j in range(all_q_true.shape[1]):
        if active_criteria is not None and not active_criteria[j]:
            continue
        valid = all_q_mask[:, j] == 1
        if valid.sum() < 5:
            continue
        true_j = all_q_true[valid, j]
        probs_j = all_q_probs[valid, j]
        best_f1 = -1.0
        for t in thresholds:
            f = f1_score(true_j, (probs_j > t).astype(np.float32), zero_division=0)
            if f > best_f1:
                best_f1 = f
                best_thresholds[j] = t

    return best_thresholds


# ============================================================================
# Validation metric
# ============================================================================

def _val_combined_v4(model, val_loader, device, active_criteria=None):
    model.eval()
    all_ex_true, all_ex_pred, all_q_true, all_q_pred, all_q_mask = [], [], [], [], []

    with torch.no_grad():
        for win, feat, syn, ex_lab, q_tgt, q_msk in val_loader:
            win, feat, syn = win.to(device), feat.to(device), syn.to(device)
            ex_logits, q_logits = model(win, feat, syn)
            all_ex_true.append(ex_lab.numpy())
            all_ex_pred.append(ex_logits.argmax(1).cpu().numpy())
            all_q_true.append(q_tgt.numpy())
            all_q_pred.append((q_logits.sigmoid() > 0.5).float().cpu().numpy())
            all_q_mask.append(q_msk.numpy())

    ex_acc = accuracy_score(np.concatenate(all_ex_true), np.concatenate(all_ex_pred))
    q_true = np.concatenate(all_q_true)
    q_pred = np.concatenate(all_q_pred)
    q_mask = np.concatenate(all_q_mask)

    f1s = []
    for j in range(q_true.shape[1]):
        if active_criteria is not None and not active_criteria[j]:
            continue
        valid = q_mask[:, j] == 1
        if valid.sum() > 0:
            f1s.append(f1_score(q_true[valid, j], q_pred[valid, j], zero_division=0))
    q_f1 = np.mean(f1s) if f1s else 0.0

    return 0.5 * ex_acc + 0.5 * q_f1, ex_acc, q_f1


# ============================================================================
# Contrastive Pre-Training (Innovation 4)
# ============================================================================

def _contrastive_pretrain(model, train_loader, config, device):
    n_epochs = config.get("contrastive_pretrain_epochs", 10)
    if n_epochs <= 0:
        return

    lr = config.get("contrastive_lr", 5e-4)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    supcon = SupConLoss(temperature=config.get("contrastive_temperature", 0.1))

    model.train()
    for epoch in range(n_epochs):
        for win, feat, syn, ex_lab, _, _ in train_loader:
            win, feat, syn = win.to(device), feat.to(device), syn.to(device)
            ex_lab = ex_lab.to(device)

            optimizer.zero_grad()
            embeddings = model.contrastive_forward(win, feat, syn)
            loss = supcon(embeddings, ex_lab)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()


# ============================================================================
# Fold Training
# ============================================================================

def train_proposed_fold(model, train_loader, val_loader, config, device,
                       active_criteria=None):
    _contrastive_pretrain(model, train_loader, config, device)

    optimizer = _build_optimizer(model, config)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["epochs"])

    ex_criterion = nn.CrossEntropyLoss()
    q_criterion = FocalBCEWithLogitsLoss(
        gamma=config.get("focal_gamma", 2.0),
        pos_weight=config.get("pos_weight"),
        reduction="none",
    )
    alpha = config.get("alpha", 1.0)

    criteria_mask_t = None
    if active_criteria is not None:
        criteria_mask_t = torch.tensor(active_criteria, dtype=torch.float32).to(device)

    best_val = 0.0
    best_ex = 0.0
    best_q = 0.0
    best_state = None
    patience = 0

    for epoch in range(config["epochs"]):
        model.train()
        for win, feat, syn, ex_lab, q_tgt, q_msk in train_loader:
            win, feat, syn = win.to(device), feat.to(device), syn.to(device)
            ex_lab, q_tgt, q_msk = ex_lab.to(device), q_tgt.to(device), q_msk.to(device)

            optimizer.zero_grad()
            ex_logits, q_logits = model(win, feat, syn)

            ex_loss = ex_criterion(ex_logits, ex_lab)
            q_loss_per = q_criterion(q_logits, q_tgt)
            eff_mask = q_msk
            if criteria_mask_t is not None:
                eff_mask = eff_mask * criteria_mask_t.unsqueeze(0)
            q_loss = (q_loss_per * eff_mask).sum() / eff_mask.sum().clamp(min=1.0)

            loss = ex_loss + alpha * q_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        scheduler.step()

        if val_loader is not None:
            combined, ex_acc, q_f1 = _val_combined_v4(model, val_loader, device, active_criteria)
            if combined > best_val:
                best_val, best_ex, best_q = combined, ex_acc, q_f1
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience = 0
            else:
                patience += 1
                if patience >= config["patience"]:
                    break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.to(device)
    return best_val, best_ex, best_q


# ============================================================================
# LOSO Loop
# ============================================================================

def run_proposed_loso(
    model_factory, windows, features, synergy_df,
    y, exercise_labels_str, quality_targets, quality_mask,
    quality_df, participants, config=None, device=DEVICE, verbose=True,
):
    if config is None:
        config = DEFAULT_PROPOSED_CONFIG.copy()

    # Criteria filtering
    active_criteria = None
    filtered_names = []
    if config.get("filter_criteria", False):
        active_criteria, n_filt = compute_criteria_mask(
            quality_targets, quality_mask, config.get("min_variance", 0.005))
        filtered_names = [ALL_CRITERIA[i] for i in range(len(ALL_CRITERIA)) if not active_criteria[i]]
        if verbose:
            print(f"  Criteria: {n_filt} filtered, {int(active_criteria.sum())} active")

    # Compute synergy deviation
    synergy_arr = synergy_df.values.astype(np.float32)
    if verbose:
        print("  Computing synergy deviation features...")
    syn_dev = compute_synergy_deviation(synergy_df, exercise_labels_str, quality_df, SYNERGY_H_COLS)
    synergy_full = np.concatenate([synergy_arr, syn_dev], axis=1).astype(np.float32)
    n_synergy_total = synergy_full.shape[1]
    if verbose:
        print(f"  Synergy: {synergy_arr.shape[1]} base + {syn_dev.shape[1]} deviation = {n_synergy_total}")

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

            val_ds = ProposedDataset(
                win_tr[val_idx], feat_tr[val_idx], syn_tr[val_idx],
                y_train[val_idx], qt_train[val_idx], qm_train[val_idx])
            val_ds.eval()
            val_loader = DataLoader(val_ds, batch_size=config["batch_size"], shuffle=False)
            train_ds = ProposedDataset(
                win_tr[tr_idx], feat_tr[tr_idx], syn_tr[tr_idx],
                y_train[tr_idx], qt_train[tr_idx], qm_train[tr_idx], **aug_kw)
        else:
            train_ds = ProposedDataset(win_tr, feat_tr, syn_tr,
                                     y_train, qt_train, qm_train, **aug_kw)

        train_loader = DataLoader(train_ds, batch_size=config["batch_size"], shuffle=True,
                                  drop_last=len(train_ds) > config["batch_size"])
        test_ds = ProposedDataset(win_te, feat_te, syn_te,
                                y_test, qt_test, qm_test)
        test_ds.eval()
        test_loader = DataLoader(test_ds, batch_size=config["batch_size"], shuffle=False)

        model = model_factory(n_synergy_total).to(device)
        best_val, best_ex, best_q = train_proposed_fold(
            model, train_loader, val_loader, fold_config, device, active_criteria)

        # Threshold tuning
        fold_thresholds = np.full(quality_targets.shape[1], 0.5)
        if config.get("tune_thresholds", False) and val_loader is not None:
            fold_thresholds = _tune_thresholds(model, val_loader, device, active_criteria)

        # Predict
        model.eval()
        fold_ex_preds, fold_q_preds, fold_q_targets, fold_q_masks = [], [], [], []
        thresh_t = torch.tensor(fold_thresholds, dtype=torch.float32)
        with torch.no_grad():
            for win_b, feat_b, syn_b, _, q_tgt_b, q_msk_b in test_loader:
                win_b, feat_b, syn_b = win_b.to(device), feat_b.to(device), syn_b.to(device)
                ex_logits, q_logits = model(win_b, feat_b, syn_b)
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
        if verbose:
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
    extra_info = {
        "active_criteria": active_criteria, "filtered_criteria": filtered_names,
        "n_synergy_total": n_synergy_total,
    }
    return exercise_results, quality_results, extra_info
