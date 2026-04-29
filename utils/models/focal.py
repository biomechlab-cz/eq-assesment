"""Focal multi-task dual-path network with exercise-conditioned quality head."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Attention(nn.Module):
    """Learnable query vector attention over sequence dimension."""

    def __init__(self, hidden_size):
        super().__init__()
        self.query = nn.Parameter(torch.randn(hidden_size))

    def forward(self, x):
        """x: (B, seq_len, hidden_size) -> (B, hidden_size)"""
        scores = torch.matmul(x, self.query) / (x.size(-1) ** 0.5)
        weights = F.softmax(scores, dim=1).unsqueeze(-1)
        return (x * weights).sum(dim=1)


class FocalModel(nn.Module):
    """Multi-Task Dual-Path model v2 with exercise-conditioned quality head.

    Improvements over v1:
    - Exercise-conditioned quality head: exercise embedding concatenated with
      shared representation before quality prediction
    - Gradient reversal prevention: exercise head gradients don't flow back
      through quality conditioning (detached softmax)

    Signal path: CNN blocks -> BiGRU -> Attention -> 256-dim
    Feature path: MLP 302 -> 256 -> 128-dim
    Fusion: concat(256, 128) = 384 -> 256-dim shared representation
    Exercise head: 256 -> 6 (CrossEntropyLoss)
    Quality head: (256 + 6) -> 128 -> n_criteria (masked focal/BCE loss)

    Args:
        n_channels: input channels for signal path (default 20)
        n_features: number of hand-crafted features (default 302)
        n_classes: number of exercise classes (default 6)
        n_criteria: number of quality criteria (default 29)
        hidden_size: GRU hidden size (default 128)
    """

    def __init__(self, n_channels=20, n_features=302, n_classes=6, n_criteria=29, hidden_size=128):
        super().__init__()
        self.n_classes = n_classes
        self.n_criteria = n_criteria

        # --- Signal path (CNNBiGRUAttention) ---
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
            input_size=128,
            hidden_size=hidden_size,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.3,
        )
        self.signal_attention = Attention(hidden_size * 2)  # 256
        self.signal_proj = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(hidden_size * 2, 256),
            nn.ReLU(),
        )

        # --- Feature path (MLP) ---
        self.feature_path = nn.Sequential(
            nn.Linear(n_features, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.2),
        )

        # --- Fusion ---
        self.fusion = nn.Sequential(
            nn.Linear(256 + 128, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
        )

        # --- Exercise classification head ---
        self.exercise_head = nn.Linear(256, n_classes)

        # --- Exercise-conditioned quality head ---
        # Takes shared (256) + exercise probs (n_classes) = 256 + n_classes
        self.quality_head = nn.Sequential(
            nn.Linear(256 + n_classes, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, n_criteria),
        )

    def _encode_signal(self, windows):
        """Encode signal path: (B, seq_len, 20) -> (B, 256)."""
        x = windows.permute(0, 2, 1)       # (B, 20, seq_len)
        x = self.signal_conv(x)             # (B, 128, seq_len/4)
        x = x.permute(0, 2, 1)             # (B, seq_len/4, 128)
        out, _ = self.signal_gru(x)         # (B, seq_len/4, 256)
        ctx = self.signal_attention(out)    # (B, 256)
        return self.signal_proj(ctx)        # (B, 256)

    def _encode_features(self, features):
        """Encode feature path: (B, 302) -> (B, 128)."""
        return self.feature_path(features)

    def _fuse(self, signal_feat, feature_feat):
        """Fuse signal and feature representations: -> (B, 256)."""
        fused = torch.cat([signal_feat, feature_feat], dim=1)  # (B, 384)
        return self.fusion(fused)  # (B, 256)

    def forward(self, windows, features):
        """Multi-task forward pass with exercise-conditioned quality.

        Args:
            windows: (B, seq_len, 20)
            features: (B, 302)

        Returns:
            exercise_logits: (B, n_classes)
            quality_logits: (B, n_criteria)
        """
        signal_feat = self._encode_signal(windows)
        feature_feat = self._encode_features(features)
        shared = self._fuse(signal_feat, feature_feat)

        exercise_logits = self.exercise_head(shared)

        # Condition quality head on exercise prediction (detached to prevent
        # quality loss from affecting exercise classification path)
        exercise_probs = F.softmax(exercise_logits.detach(), dim=1)
        quality_input = torch.cat([shared, exercise_probs], dim=1)
        quality_logits = self.quality_head(quality_input)

        return exercise_logits, quality_logits

    def predict_exercise(self, windows, features):
        """Exercise classification only (for inference)."""
        signal_feat = self._encode_signal(windows)
        feature_feat = self._encode_features(features)
        shared = self._fuse(signal_feat, feature_feat)
        return self.exercise_head(shared)

    def predict_quality(self, windows, features):
        """Quality assessment only (for inference)."""
        signal_feat = self._encode_signal(windows)
        feature_feat = self._encode_features(features)
        shared = self._fuse(signal_feat, feature_feat)
        exercise_logits = self.exercise_head(shared)
        exercise_probs = F.softmax(exercise_logits, dim=1)
        quality_input = torch.cat([shared, exercise_probs], dim=1)
        return self.quality_head(quality_input)
