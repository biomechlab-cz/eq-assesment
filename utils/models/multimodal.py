"""Multimodal multi-task 4-path network: signal + features + synergy + images."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Attention(nn.Module):
    """Learnable query vector attention over sequence dimension."""

    def __init__(self, hidden_size):
        super().__init__()
        self.query = nn.Parameter(torch.randn(hidden_size))

    def forward(self, x):
        scores = torch.matmul(x, self.query) / (x.size(-1) ** 0.5)
        weights = F.softmax(scores, dim=1).unsqueeze(-1)
        return (x * weights).sum(dim=1)


class SharedMuscleCNN(nn.Module):
    """Lightweight 2D CNN shared across 4 muscles for RP/GASF/GADF images.

    Input: (B*4, 3, 64, 64) -> Output: (B*4, 64)
    """

    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )

    def forward(self, x):
        return self.conv(x).squeeze(-1).squeeze(-1)  # (B*4, 64)


class MultimodalModel(nn.Module):
    """Multi-Task 4-Path model: signal + features + synergy + images.

    Signal path:   (B, seq_len, 20) -> CNN-BiGRU-Attention -> (B, 256)
    Feature path:  (B, 302)         -> MLP                 -> (B, 128)
    Synergy path:  (B, 35)          -> MLP                 -> (B, 64)
    Image path:    (B, 12, 64, 64)  -> SharedMuscleCNN     -> (B, 128)

    Fusion: concat -> Linear -> 256-dim shared
    Exercise head: 256 -> 6
    Quality head:  (256+6) -> 128 -> 29  (exercise-conditioned)

    Args:
        n_channels: signal input channels (default 20)
        n_features: hand-crafted features (default 302)
        n_synergy: NMF synergy features (default 35)
        n_classes: exercise classes (default 6)
        n_criteria: quality criteria (default 29)
        hidden_size: GRU hidden size (default 128)
        use_images: enable image path (default True)
        use_synergy: enable synergy path (default True)
    """

    def __init__(self, n_channels=20, n_features=302, n_synergy=35,
                 n_classes=6, n_criteria=29, hidden_size=128,
                 use_images=True, use_synergy=True):
        super().__init__()
        self.n_classes = n_classes
        self.n_criteria = n_criteria
        self.use_images = use_images
        self.use_synergy = use_synergy

        # --- Signal path (CNN-BiGRU-Attention) ---
        self.signal_conv = nn.Sequential(
            nn.Conv1d(n_channels, 64, kernel_size=7, padding=3),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Dropout(0.2),
            nn.Conv1d(64, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Dropout(0.2),
        )
        self.signal_gru = nn.GRU(
            input_size=128, hidden_size=hidden_size, num_layers=2,
            batch_first=True, bidirectional=True, dropout=0.3,
        )
        self.signal_attention = Attention(hidden_size * 2)
        self.signal_proj = nn.Sequential(
            nn.Dropout(0.3), nn.Linear(hidden_size * 2, 256), nn.ReLU(),
        )

        # --- Feature path (MLP) ---
        self.feature_path = nn.Sequential(
            nn.Linear(n_features, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.2),
        )

        # --- Synergy path (MLP) ---
        if use_synergy:
            self.synergy_path = nn.Sequential(
                nn.Linear(n_synergy, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.2),
                nn.Linear(64, 64), nn.BatchNorm1d(64), nn.ReLU(),
            )

        # --- Image path (shared 2D CNN) ---
        if use_images:
            self.image_cnn = SharedMuscleCNN()
            self.image_proj = nn.Sequential(
                nn.Linear(4 * 64, 128), nn.ReLU(), nn.Dropout(0.2),
            )

        # --- Fusion ---
        fusion_dim = 256 + 128  # signal + features
        if use_synergy:
            fusion_dim += 64
        if use_images:
            fusion_dim += 128
        self.fusion = nn.Sequential(
            nn.Linear(fusion_dim, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3),
        )

        # --- Exercise head ---
        self.exercise_head = nn.Linear(256, n_classes)

        # --- Quality head (exercise-conditioned) ---
        self.quality_head = nn.Sequential(
            nn.Linear(256 + n_classes, 128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, n_criteria),
        )

    def _encode_signal(self, windows):
        x = windows.permute(0, 2, 1)
        x = self.signal_conv(x)
        x = x.permute(0, 2, 1)
        out, _ = self.signal_gru(x)
        ctx = self.signal_attention(out)
        return self.signal_proj(ctx)

    def _encode_features(self, features):
        return self.feature_path(features)

    def _encode_synergy(self, synergy):
        return self.synergy_path(synergy)

    def _encode_images(self, images):
        B = images.shape[0]
        # (B, 12, 64, 64) -> (B, 4, 3, 64, 64) -> (B*4, 3, 64, 64)
        x = images.reshape(B, 4, 3, images.shape[2], images.shape[3])
        x = x.reshape(B * 4, 3, images.shape[2], images.shape[3])
        feats = self.image_cnn(x)  # (B*4, 64)
        feats = feats.reshape(B, 4 * 64)  # (B, 256)
        return self.image_proj(feats)  # (B, 128)

    def forward(self, windows, features, synergy=None, images=None):
        """Multi-task forward pass.

        Returns:
            exercise_logits: (B, n_classes)
            quality_logits: (B, n_criteria)
        """
        parts = [
            self._encode_signal(windows),
            self._encode_features(features),
        ]
        if self.use_synergy and synergy is not None:
            parts.append(self._encode_synergy(synergy))
        if self.use_images and images is not None:
            parts.append(self._encode_images(images))

        shared = self.fusion(torch.cat(parts, dim=1))
        exercise_logits = self.exercise_head(shared)

        exercise_probs = F.softmax(exercise_logits.detach(), dim=1)
        quality_input = torch.cat([shared, exercise_probs], dim=1)
        quality_logits = self.quality_head(quality_input)

        return exercise_logits, quality_logits
