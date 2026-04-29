"""PyTorch Dataset classes for EMG exercise data."""

import numpy as np
import torch
from torch.utils.data import Dataset


# ============================================================================
# Augmentation transforms
# ============================================================================

class AmplitudeAugmentation:
    """Channel-wise random scaling and offset augmentation.

    For each sample, each channel is independently:
      - Scaled by a random factor in [scale_min, scale_max]
      - Shifted by a random offset in [-offset_max, offset_max]

    This forces models to learn scale-invariant features.
    """

    def __init__(self, scale_range=(0.5, 2.0), offset_range=0.1, p=0.8):
        self.scale_min, self.scale_max = scale_range
        self.offset_range = offset_range
        self.p = p

    def __call__(self, x):
        """x: (seq_len, n_channels) tensor"""
        if torch.rand(1).item() > self.p:
            return x
        n_channels = x.shape[1]
        scales = torch.empty(1, n_channels).uniform_(self.scale_min, self.scale_max)
        offsets = torch.empty(1, n_channels).uniform_(-self.offset_range, self.offset_range)
        return x * scales + offsets


class TimeWarping:
    """Simple time warping by random resampling."""

    def __init__(self, sigma=0.2, p=0.5):
        self.sigma = sigma
        self.p = p

    def __call__(self, x):
        """x: (seq_len, n_channels) tensor"""
        if torch.rand(1).item() > self.p:
            return x
        seq_len = x.shape[0]
        # Random speed changes
        warp = torch.cumsum(torch.randn(seq_len) * self.sigma + 1.0, dim=0)
        warp = warp / warp[-1] * (seq_len - 1)
        warp = warp.clamp(0, seq_len - 1)

        # Interpolate
        idx_floor = warp.long().clamp(0, seq_len - 2)
        frac = (warp - idx_floor.float()).unsqueeze(1)
        return x[idx_floor] * (1 - frac) + x[idx_floor + 1] * frac


class GaussianNoise:
    """Add random Gaussian noise."""

    def __init__(self, sigma=0.05, p=0.5):
        self.sigma = sigma
        self.p = p

    def __call__(self, x):
        if torch.rand(1).item() > self.p:
            return x
        return x + torch.randn_like(x) * self.sigma


class EMGWindowedDataset(Dataset):
    """Dataset for windowed time-series data.

    Args:
        windows: (N, window_size, 20) array
        labels: (N,) integer array
    """

    def __init__(self, windows, labels):
        self.windows = torch.tensor(windows, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.windows[idx], self.labels[idx]


class EMGFeatureDataset(Dataset):
    """Dataset for extracted feature vectors.

    Args:
        features: (N, 302) array
        labels: (N,) integer array
    """

    def __init__(self, features, labels):
        self.features = torch.tensor(features, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]


class EMGCombinedDataset(Dataset):
    """Dataset providing both windowed data and features.

    Args:
        windows: (N, window_size, 20) array
        features: (N, 302) array
        labels: (N,) integer array
    """

    def __init__(self, windows, features, labels):
        self.windows = torch.tensor(windows, dtype=torch.float32)
        self.features = torch.tensor(features, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.windows[idx], self.features[idx], self.labels[idx]


class EMGAugmentedDataset(Dataset):
    """Windowed dataset with on-the-fly augmentation.

    Args:
        windows: (N, window_size, 20) array
        labels: (N,) integer array
        transforms: list of callable transforms applied sequentially
    """

    def __init__(self, windows, labels, transforms=None):
        self.windows = torch.tensor(windows, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)
        self.transforms = transforms or []

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        x = self.windows[idx].clone()
        for t in self.transforms:
            x = t(x)
        return x, self.labels[idx]


class EMGQualityDataset(Dataset):
    """Dataset for per-exercise quality prediction (binary multi-label).

    Args:
        data: (N, ...) array — windows (N, seq_len, 20) or features (N, F)
        quality_targets: (N, n_criteria) binary array
    """

    def __init__(self, data, quality_targets):
        self.data = torch.tensor(data, dtype=torch.float32)
        self.targets = torch.tensor(quality_targets, dtype=torch.float32)

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, idx):
        return self.data[idx], self.targets[idx]


class EMGQualityCombinedDataset(Dataset):
    """Dataset for per-exercise quality prediction with combined inputs.

    Args:
        windows: (N, seq_len, 20) array
        features: (N, F) array
        quality_targets: (N, n_criteria) binary array
    """

    def __init__(self, windows, features, quality_targets):
        self.windows = torch.tensor(windows, dtype=torch.float32)
        self.features = torch.tensor(features, dtype=torch.float32)
        self.targets = torch.tensor(quality_targets, dtype=torch.float32)

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, idx):
        return self.windows[idx], self.features[idx], self.targets[idx]


class EMGQualityGlobalDataset(Dataset):
    """Dataset for global quality prediction with mask (binary multi-label).

    Args:
        data: (N, ...) array — windows or features
        quality_targets: (N, 29) binary array (NaN-filled for non-applicable)
        quality_mask: (N, 29) binary mask (1 = valid criterion for this exercise)
    """

    def __init__(self, data, quality_targets, quality_mask):
        self.data = torch.tensor(data, dtype=torch.float32)
        self.targets = torch.tensor(quality_targets, dtype=torch.float32)
        self.mask = torch.tensor(quality_mask, dtype=torch.float32)

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, idx):
        return self.data[idx], self.targets[idx], self.mask[idx]


class EMGQualityGlobalCombinedDataset(Dataset):
    """Dataset for global quality prediction with combined inputs and mask.

    Args:
        windows: (N, seq_len, 20) array
        features: (N, F) array
        quality_targets: (N, 29) binary array
        quality_mask: (N, 29) binary mask
    """

    def __init__(self, windows, features, quality_targets, quality_mask):
        self.windows = torch.tensor(windows, dtype=torch.float32)
        self.features = torch.tensor(features, dtype=torch.float32)
        self.targets = torch.tensor(quality_targets, dtype=torch.float32)
        self.mask = torch.tensor(quality_mask, dtype=torch.float32)

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, idx):
        return self.windows[idx], self.features[idx], self.targets[idx], self.mask[idx]


class EMGDANNDataset(Dataset):
    """Dataset for DANN training — returns (windows, exercise_label, participant_id).

    Args:
        windows: (N, window_size, 20) array
        labels: (N,) integer exercise labels
        participant_ids: (N,) integer participant IDs (encoded 0..N_participants-1)
        transforms: optional augmentation transforms
    """

    def __init__(self, windows, labels, participant_ids, transforms=None):
        self.windows = torch.tensor(windows, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)
        self.pids = torch.tensor(participant_ids, dtype=torch.long)
        self.transforms = transforms or []

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        x = self.windows[idx].clone()
        for t in self.transforms:
            x = t(x)
        return x, self.labels[idx], self.pids[idx]


# ============================================================================
# v3 Multi-Modal Datasets
# ============================================================================

class EMGImageDataset(Dataset):
    """Dataset for RP+GASF+GADF image data.

    Args:
        images: (N, 12, 64, 64) array — 4 muscles × 3 channels (RP/GASF/GADF)
        labels: (N,) integer array
    """

    def __init__(self, images, labels):
        self.images = torch.tensor(images, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.images[idx], self.labels[idx]


class EMGSynergyDataset(Dataset):
    """Dataset for NMF muscle synergy features.

    Args:
        features: (N, 35) array
        labels: (N,) integer array
    """

    def __init__(self, features, labels):
        self.features = torch.tensor(features, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]


class MultimodalDataset(Dataset):
    """Full multi-modal dataset for Multimodal multi-task training.

    Args:
        windows: (N, seq_len, 20) array
        features: (N, 302) array
        synergy: (N, 35) array
        images: (N, 12, 64, 64) array or None
        exercise_labels: (N,) integer array
        quality_targets: (N, 29) float array
        quality_mask: (N, 29) float array
        augment: bool — enable augmentation on windows/features
        aug_amplitude: float — amplitude scaling range
        aug_noise_std: float — Gaussian noise std for windows
        aug_feat_dropout: float — feature zeroing probability
    """

    def __init__(self, windows, features, synergy, images,
                 exercise_labels, quality_targets, quality_mask,
                 augment=False, aug_amplitude=0.2, aug_noise_std=0.05, aug_feat_dropout=0.1):
        self.windows = torch.tensor(windows, dtype=torch.float32)
        self.features = torch.tensor(features, dtype=torch.float32)
        self.synergy = torch.tensor(synergy, dtype=torch.float32)
        self.images = torch.tensor(images, dtype=torch.float32) if images is not None else None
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
        synergy = self.synergy[idx]
        images = self.images[idx] if self.images is not None else torch.zeros(1)

        if self.augment and self._training:
            n_ch = windows.shape[1]
            scale = 1.0 + (torch.rand(1, n_ch) * 2 - 1) * self.aug_amplitude
            windows = windows * scale
            if self.aug_noise_std > 0:
                windows = windows + torch.randn_like(windows) * self.aug_noise_std
            if self.aug_feat_dropout > 0:
                feat_mask = (torch.rand_like(features) > self.aug_feat_dropout).float()
                features = features * feat_mask

        return (
            windows, features, synergy, images,
            self.exercise_labels[idx],
            self.quality_targets[idx],
            self.quality_mask[idx],
        )

    def train(self):
        self._training = True

    def eval(self):
        self._training = False
