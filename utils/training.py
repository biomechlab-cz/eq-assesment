"""Training infrastructure for PyTorch LOSO cross-validation."""

import json
import os
import pickle
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader

from utils.data import EMGCombinedDataset, EMGFeatureDataset, EMGWindowedDataset

DEFAULT_CONFIG = {
    "epochs": 50,
    "batch_size": 64,
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "patience": 10,
}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_data(ws, data_dir="data/processed"):
    """Load windowed and feature pickles for a given window size.

    Returns:
        windows: (N, window_size, 20) float32 array
        features: (N, 302) float32 array
        y: (N,) int array (encoded labels)
        participants: (N,) array of participant IDs
        le: fitted LabelEncoder (sorted classes)
    """
    with open(os.path.join(data_dir, f"windowed_{ws}.pkl"), "rb") as f:
        wind_pkl = pickle.load(f)
    with open(os.path.join(data_dir, f"features_{ws}.pkl"), "rb") as f:
        feat_pkl = pickle.load(f)

    windows = wind_pkl["data"].astype(np.float32)
    features = feat_pkl["features"].values.astype(np.float32)
    exercise_labels = feat_pkl["exercise_labels"]
    participants = feat_pkl["participant_ids"]

    le = LabelEncoder()
    le.fit(np.sort(np.unique(exercise_labels)))
    y = le.transform(exercise_labels)

    return windows, features, y, participants, le


def normalize_data(X_train, X_test):
    """Channel-wise z-score normalization.

    Handles both 3D (N, seq_len, C) windowed and 2D (N, F) feature arrays.
    """
    if X_train.ndim == 3:
        # Per-channel normalization for windowed data
        mean = X_train.mean(axis=(0, 1), keepdims=True)
        std = X_train.std(axis=(0, 1), keepdims=True)
    else:
        # Per-feature normalization
        mean = X_train.mean(axis=0, keepdims=True)
        std = X_train.std(axis=0, keepdims=True)

    std = np.where(std < 1e-8, 1.0, std)
    return (X_train - mean) / std, (X_test - mean) / std


def train_one_fold(model, train_loader, val_loader, config, device=DEVICE):
    """Train a model for one fold with early stopping.

    Args:
        model: nn.Module (already on device)
        train_loader: DataLoader for training
        val_loader: DataLoader for validation (can be None)
        config: dict with epochs, lr, weight_decay, patience

    Returns:
        best_val_acc: float (0.0 if no val_loader)
    """
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config["epochs"]
    )
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0.0
    best_state = None
    patience_counter = 0

    for epoch in range(config["epochs"]):
        # Training
        model.train()
        for batch in train_loader:
            *inputs, targets = [b.to(device) for b in batch]
            optimizer.zero_grad()
            logits = model(*inputs)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
        scheduler.step()

        # Validation
        if val_loader is not None:
            model.eval()
            correct, total = 0, 0
            with torch.no_grad():
                for batch in val_loader:
                    *inputs, targets = [b.to(device) for b in batch]
                    logits = model(*inputs)
                    preds = logits.argmax(dim=1)
                    correct += (preds == targets).sum().item()
                    total += targets.size(0)
            val_acc = correct / total

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= config["patience"]:
                    break

    # Restore best model
    if best_state is not None:
        model.load_state_dict(best_state)
    model.to(device)
    return best_val_acc


def _make_dataset(input_mode, win, feat, labels):
    """Create a single dataset based on input mode."""
    if input_mode == "windowed":
        return EMGWindowedDataset(win, labels)
    elif input_mode == "features":
        return EMGFeatureDataset(feat, labels)
    else:  # combined
        return EMGCombinedDataset(win, feat, labels)


def run_loso_pytorch(
    model_factory,
    windows,
    features,
    y,
    participants,
    input_mode="windowed",
    config=None,
    device=DEVICE,
    verbose=True,
):
    """Full LOSO cross-validation loop.

    Args:
        model_factory: callable returning a fresh nn.Module
        windows: (N, seq_len, 20) array
        features: (N, 302) array
        y: (N,) int labels
        participants: (N,) participant IDs
        input_mode: "windowed", "features", or "combined"
        config: training config dict (uses DEFAULT_CONFIG if None)
        device: torch device
        verbose: print per-fold progress

    Returns:
        all_y_true: array of true labels
        all_y_pred: array of predicted labels
        per_fold_acc: dict {str(pid): float}
    """
    if config is None:
        config = DEFAULT_CONFIG.copy()

    unique_pids = np.unique(participants)
    all_y_true, all_y_pred = [], []
    per_fold_acc = {}

    for pid in unique_pids:
        t0 = time.time()
        test_mask = participants == pid
        train_mask = ~test_mask

        # Normalize
        win_tr, win_te = normalize_data(windows[train_mask], windows[test_mask])
        feat_tr, feat_te = normalize_data(features[train_mask], features[test_mask])
        y_train, y_test = y[train_mask], y[test_mask]

        # Stratified val split (10%) from training set
        val_loader = None
        try:
            sss = StratifiedShuffleSplit(n_splits=1, test_size=0.1, random_state=42)
            tr_idx, val_idx = next(sss.split(np.zeros(len(y_train)), y_train))

            val_win = win_tr[val_idx]
            val_feat = feat_tr[val_idx]
            val_y = y_train[val_idx]
            win_tr_split = win_tr[tr_idx]
            feat_tr_split = feat_tr[tr_idx]
            y_train_split = y_train[tr_idx]

            val_ds = _make_dataset(input_mode, val_win, val_feat, val_y)
            val_loader = DataLoader(val_ds, batch_size=config["batch_size"], shuffle=False)

            train_ds = _make_dataset(input_mode, win_tr_split, feat_tr_split, y_train_split)
        except ValueError:
            # Not enough samples for stratified split — use all training data
            train_ds = _make_dataset(input_mode, win_tr, feat_tr, y_train)

        train_loader = DataLoader(
            train_ds, batch_size=config["batch_size"], shuffle=True, drop_last=True
        )

        # Test set
        test_ds = _make_dataset(input_mode, win_te, feat_te, y_test)
        test_loader = DataLoader(test_ds, batch_size=config["batch_size"], shuffle=False)

        # Fresh model per fold
        model = model_factory().to(device)
        best_val = train_one_fold(model, train_loader, val_loader, config, device)

        # Predict
        model.eval()
        fold_preds = []
        with torch.no_grad():
            for batch in test_loader:
                *inputs, targets = [b.to(device) for b in batch]
                logits = model(*inputs)
                fold_preds.append(logits.argmax(dim=1).cpu().numpy())

        fold_preds = np.concatenate(fold_preds)
        fold_acc = accuracy_score(y_test, fold_preds)
        per_fold_acc[str(pid)] = fold_acc

        all_y_true.extend(y_test)
        all_y_pred.extend(fold_preds)

        elapsed = time.time() - t0
        if verbose:
            val_str = f"val={best_val:.4f} " if val_loader else ""
            print(f"  P{pid}: {val_str}test={fold_acc:.4f} ({elapsed:.1f}s)")

    return np.array(all_y_true), np.array(all_y_pred), per_fold_acc


def compute_metrics(y_true, y_pred, per_fold_acc, le):
    """Compute metrics in the same JSON format as the scikit benchmark."""
    class_names = list(le.classes_)
    int_labels = list(range(len(class_names)))

    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro"))
    per_class = f1_score(y_true, y_pred, average=None, labels=int_labels)
    per_class_f1 = {cn: float(f) for cn, f in zip(class_names, per_class)}
    cm = confusion_matrix(y_true, y_pred, labels=int_labels).tolist()

    return {
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "per_class_f1": {k: round(v, 4) for k, v in per_class_f1.items()},
        "confusion_matrix": cm,
        "class_names": class_names,
        "per_fold_accuracy": {k: round(v, 4) for k, v in per_fold_acc.items()},
    }
