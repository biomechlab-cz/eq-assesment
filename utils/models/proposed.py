"""Proposed multi-task 3-path network with 4 innovations:
1. Multi-Granularity Temporal Patches (signal path)
2. Synergy deviation from reference patterns (synergy path)
3. Cross-Modal Gated Fusion (replaces concatenation)
4. Contrastive pre-training support (shared encoder)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================================
# Building blocks
# ============================================================================

class Attention(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.query = nn.Parameter(torch.randn(hidden_size))

    def forward(self, x):
        scores = torch.matmul(x, self.query) / (x.size(-1) ** 0.5)
        weights = F.softmax(scores, dim=1).unsqueeze(-1)
        return (x * weights).sum(dim=1)


# ============================================================================
# Innovation 1: Multi-Granularity Temporal Patch Encoder
# ============================================================================

class MultiGranularityEncoder(nn.Module):
    """Process signal at multiple temporal resolutions with patch attention.

    Splits the signal into patches at 3 granularities, processes each with
    shared 1D CNN, then applies cross-granularity self-attention.

    Input: (B, seq_len, n_channels) -> Output: (B, 256)
    """

    def __init__(self, n_channels=20, hidden_size=128, patch_sizes=(25, 50, 100)):
        super().__init__()
        self.patch_sizes = patch_sizes
        self.n_channels = n_channels

        # Shared patch encoder (1D CNN per patch)
        self.patch_conv = nn.Sequential(
            nn.Conv1d(n_channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.patch_proj = nn.Linear(64, hidden_size)

        # Granularity-specific positional embeddings
        self.gran_embeddings = nn.ParameterList([
            nn.Parameter(torch.randn(1, 1, hidden_size) * 0.02)
            for _ in patch_sizes
        ])

        # Cross-granularity self-attention
        self.self_attn = nn.MultiheadAttention(
            embed_dim=hidden_size, num_heads=4, dropout=0.1, batch_first=True
        )
        self.attn_norm = nn.LayerNorm(hidden_size)
        self.attn_ff = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 2), nn.GELU(),
            nn.Dropout(0.1), nn.Linear(hidden_size * 2, hidden_size),
        )
        self.ff_norm = nn.LayerNorm(hidden_size)

        # Final projection
        self.final_attention = Attention(hidden_size)
        self.proj = nn.Sequential(
            nn.Dropout(0.3), nn.Linear(hidden_size, 256), nn.ReLU(),
        )

    def _extract_patches(self, x, patch_size):
        """Extract non-overlapping patches. x: (B, seq_len, C) -> (B, n_patches, C, patch_size)"""
        B, T, C = x.shape
        n_patches = T // patch_size
        x_trimmed = x[:, :n_patches * patch_size, :]
        return x_trimmed.reshape(B, n_patches, patch_size, C).permute(0, 1, 3, 2)

    def forward(self, windows):
        B = windows.shape[0]
        all_patch_embeddings = []

        for gi, ps in enumerate(self.patch_sizes):
            if windows.shape[1] < ps:
                continue
            patches = self._extract_patches(windows, ps)
            n_patches = patches.shape[1]

            flat = patches.reshape(B * n_patches, self.n_channels, ps)
            encoded = self.patch_conv(flat).squeeze(-1)
            projected = self.patch_proj(encoded).reshape(B, n_patches, -1)
            projected = projected + self.gran_embeddings[gi]
            all_patch_embeddings.append(projected)

        tokens = torch.cat(all_patch_embeddings, dim=1)

        attn_out, _ = self.self_attn(tokens, tokens, tokens)
        tokens = self.attn_norm(tokens + attn_out)
        ff_out = self.attn_ff(tokens)
        tokens = self.ff_norm(tokens + ff_out)

        aggregated = self.final_attention(tokens)
        return self.proj(aggregated)


# ============================================================================
# Innovation 3: Cross-Modal Gated Fusion
# ============================================================================

class GatedFusion(nn.Module):
    """Learned per-sample gating across modalities.

    Args:
        modality_dims: list of dims for each modality embedding
        output_dim: fused output dimension
    """

    def __init__(self, modality_dims, output_dim=256):
        super().__init__()
        self.n_modalities = len(modality_dims)
        total_dim = sum(modality_dims)

        self.projections = nn.ModuleList([
            nn.Sequential(nn.Linear(d, output_dim), nn.ReLU())
            for d in modality_dims
        ])

        self.gate = nn.Sequential(
            nn.Linear(total_dim, output_dim),
            nn.ReLU(),
            nn.Linear(output_dim, self.n_modalities),
        )

        self.fusion_bn = nn.BatchNorm1d(output_dim)
        self.fusion_dropout = nn.Dropout(0.3)

    def forward(self, modality_embeddings):
        projected = [proj(emb) for proj, emb in zip(self.projections, modality_embeddings)]

        concat = torch.cat(modality_embeddings, dim=1)
        gate_logits = self.gate(concat)
        gate_weights = F.softmax(gate_logits, dim=1)

        stacked = torch.stack(projected, dim=1)
        weights = gate_weights.unsqueeze(-1)
        fused = (stacked * weights).sum(dim=1)

        return self.fusion_dropout(self.fusion_bn(fused))


# ============================================================================
# Innovation 4: Supervised Contrastive Loss
# ============================================================================

class SupConLoss(nn.Module):
    """Supervised contrastive loss for pre-training."""

    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, features, labels):
        device = features.device
        B = features.shape[0]
        if B <= 1:
            return torch.tensor(0.0, device=device)

        sim = torch.matmul(features, features.T) / self.temperature
        labels = labels.unsqueeze(1)
        mask = (labels == labels.T).float()
        self_mask = torch.eye(B, device=device)
        mask = mask - self_mask

        sim_max, _ = sim.max(dim=1, keepdim=True)
        sim = sim - sim_max.detach()

        exp_sim = torch.exp(sim) * (1 - self_mask)
        log_sum_exp = torch.log(exp_sim.sum(dim=1, keepdim=True) + 1e-8)

        log_prob = sim - log_sum_exp
        pos_log_prob = (log_prob * mask).sum(dim=1)
        n_pos = mask.sum(dim=1).clamp(min=1)
        loss = -(pos_log_prob / n_pos).mean()

        return loss


# ============================================================================
# Main Model
# ============================================================================

class ProposedModel(nn.Module):
    """Proposed: 3-path multi-task model with all innovations.

    Innovation 1: Multi-Granularity signal encoder
    Innovation 2: Synergy deviation features
    Innovation 3: Cross-Modal Gated Fusion
    Innovation 4: Contrastive pre-training support

    Paths:
        Signal:  (B, seq_len, 20) -> MultiGranularityEncoder -> (B, 256)
        Feature: (B, 302)         -> MLP                     -> (B, 128)
        Synergy: (B, 50)          -> MLP                     -> (B, 64)
        Fusion:  GatedFusion(256, 128, 64) -> (B, 256) shared
        Exercise head: Linear(256 -> 6)
        Quality head:  MLP(256+6 -> 128 -> 29) exercise-conditioned

    Args:
        n_channels: signal channels (20)
        n_features: hand-crafted features (302)
        n_synergy: NMF synergy features (35)
        n_synergy_dev: synergy deviation features (15)
        n_classes: exercise classes (6)
        n_criteria: quality criteria (29)
        use_synergy: enable synergy path
        use_multigran: use multi-granularity encoder vs standard CNN-BiGRU
        use_gated_fusion: use gated fusion vs concatenation
    """

    def __init__(self, n_channels=20, n_features=302, n_synergy=35,
                 n_synergy_dev=15, n_classes=6, n_criteria=29,
                 hidden_size=128, use_synergy=True,
                 use_multigran=True, use_gated_fusion=True):
        super().__init__()
        self.n_classes = n_classes
        self.n_criteria = n_criteria
        self.use_synergy = use_synergy
        self.use_multigran = use_multigran
        self.use_gated_fusion = use_gated_fusion

        # --- Signal path ---
        if use_multigran:
            self.signal_encoder = MultiGranularityEncoder(
                n_channels=n_channels, hidden_size=hidden_size,
                patch_sizes=(25, 50, 100),
            )
        else:
            self.signal_conv = nn.Sequential(
                nn.Conv1d(n_channels, 64, 7, padding=3), nn.BatchNorm1d(64), nn.ReLU(),
                nn.MaxPool1d(2), nn.Dropout(0.2),
                nn.Conv1d(64, 128, 5, padding=2), nn.BatchNorm1d(128), nn.ReLU(),
                nn.MaxPool1d(2), nn.Dropout(0.2),
            )
            self.signal_gru = nn.GRU(128, hidden_size, 2, batch_first=True,
                                     bidirectional=True, dropout=0.3)
            self.signal_attention = Attention(hidden_size * 2)
            self.signal_proj = nn.Sequential(
                nn.Dropout(0.3), nn.Linear(hidden_size * 2, 256), nn.ReLU())

        signal_out_dim = 256

        # --- Feature path ---
        self.feature_path = nn.Sequential(
            nn.Linear(n_features, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.2),
        )
        feature_out_dim = 128

        # --- Synergy path (Innovation 2: includes deviation features) ---
        synergy_out_dim = 0
        if use_synergy:
            total_synergy = n_synergy + n_synergy_dev
            self.synergy_path = nn.Sequential(
                nn.Linear(total_synergy, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.2),
                nn.Linear(64, 64), nn.BatchNorm1d(64), nn.ReLU(),
            )
            synergy_out_dim = 64

        # --- Fusion (Innovation 3) ---
        modality_dims = [signal_out_dim, feature_out_dim]
        if use_synergy:
            modality_dims.append(synergy_out_dim)

        if use_gated_fusion:
            self.fusion = GatedFusion(modality_dims, output_dim=256)
        else:
            total_dim = sum(modality_dims)
            self.fusion = nn.Sequential(
                nn.Linear(total_dim, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3))

        # --- Exercise head ---
        self.exercise_head = nn.Linear(256, n_classes)

        # --- Quality head (exercise-conditioned) ---
        self.quality_head = nn.Sequential(
            nn.Linear(256 + n_classes, 128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, n_criteria),
        )

        # --- Contrastive projection head (Innovation 4) ---
        self.contrastive_proj = nn.Sequential(
            nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 64),
        )

    def _encode_signal(self, windows):
        if self.use_multigran:
            return self.signal_encoder(windows)
        else:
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

    def extract_shared(self, windows, features, synergy=None):
        """Extract shared 256-dim representation (for contrastive pre-training)."""
        parts = [self._encode_signal(windows), self._encode_features(features)]
        if self.use_synergy and synergy is not None:
            parts.append(self._encode_synergy(synergy))

        if self.use_gated_fusion:
            return self.fusion(parts)
        else:
            return self.fusion(torch.cat(parts, dim=1))

    def contrastive_forward(self, windows, features, synergy=None):
        """Forward pass for contrastive pre-training. Returns L2-normalized embeddings."""
        shared = self.extract_shared(windows, features, synergy)
        proj = self.contrastive_proj(shared)
        return F.normalize(proj, dim=1)

    def forward(self, windows, features, synergy=None):
        shared = self.extract_shared(windows, features, synergy)
        exercise_logits = self.exercise_head(shared)

        exercise_probs = F.softmax(exercise_logits.detach(), dim=1)
        quality_input = torch.cat([shared, exercise_probs], dim=1)
        quality_logits = self.quality_head(quality_input)

        return exercise_logits, quality_logits
