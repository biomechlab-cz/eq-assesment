"""Explainability / Interpretability analysis for proposed model.

Key XAI hooks in v4 architecture:
1. GATED FUSION WEIGHTS — per-sample importance of each modality (signal/features/synergy)
2. MULTI-GRANULARITY ATTENTION — which temporal scale matters for a sample
3. SYNERGY DEVIATION — inherently interpretable (distance from "correct" patterns)
4. EXERCISE-CONDITIONED QUALITY — ablation: quality prediction w/ vs w/o correct exercise
5. INTEGRATED GRADIENTS — attribution for signal/feature inputs
"""

import numpy as np
import torch
import torch.nn.functional as F


# ============================================================================
# 1. Gated Fusion Modality Importance
# ============================================================================

def extract_gate_weights(model, windows, features, synergy, device="cuda"):
    """Extract per-sample modality importance from GatedFusion.

    Returns:
        gate_weights: (B, n_modalities) softmax weights
        modality_names: list of modality names in order
    """
    model.eval()
    if not model.use_gated_fusion:
        raise ValueError("Model does not use gated fusion")

    with torch.no_grad():
        sig = model._encode_signal(windows.to(device))
        feat = model._encode_features(features.to(device))
        parts = [sig, feat]
        names = ["signal", "features"]

        if model.use_synergy and synergy is not None:
            parts.append(model._encode_synergy(synergy.to(device)))
            names.append("synergy")

        # GatedFusion.gate: takes concat, outputs (B, n_modalities)
        concat = torch.cat(parts, dim=1)
        gate_logits = model.fusion.gate(concat)
        gate_weights = F.softmax(gate_logits, dim=1)

    return gate_weights.cpu().numpy(), names


def gate_importance_by_exercise(model, dataset, exercise_names, device="cuda"):
    """Aggregate gate weights per exercise class.

    Returns:
        dict: {exercise_name: (n_modalities,) mean gate weights}
    """
    from torch.utils.data import DataLoader
    loader = DataLoader(dataset, batch_size=64, shuffle=False)

    all_gates, all_labels = [], []
    for batch in loader:
        win, feat, syn, ex_lab = batch[0], batch[1], batch[2], batch[3]
        gates, names = extract_gate_weights(model, win, feat, syn, device)
        all_gates.append(gates)
        all_labels.append(ex_lab.numpy())

    gates = np.concatenate(all_gates)
    labels = np.concatenate(all_labels)

    per_exercise = {}
    for i, name in enumerate(exercise_names):
        mask = labels == i
        if mask.sum() > 0:
            per_exercise[name] = gates[mask].mean(axis=0)

    return per_exercise, names


# ============================================================================
# 2. Multi-Granularity Patch Attention
# ============================================================================

def extract_patch_attention(model, windows, device="cuda"):
    """Extract attention weights across temporal granularities.

    Returns:
        patch_weights: (B, total_patches) final attention weights
        granularity_sizes: patch sizes at each granularity
    """
    model.eval()
    if not model.use_multigran:
        raise ValueError("Model does not use multi-granularity encoder")

    encoder = model.signal_encoder
    B = windows.shape[0]
    windows = windows.to(device)

    with torch.no_grad():
        all_patch_embeddings = []
        granularity_spans = []  # (start_idx, n_patches, patch_size) per granularity
        current_idx = 0

        for gi, ps in enumerate(encoder.patch_sizes):
            if windows.shape[1] < ps:
                continue
            patches = encoder._extract_patches(windows, ps)
            n_patches = patches.shape[1]
            flat = patches.reshape(B * n_patches, encoder.n_channels, ps)
            encoded = encoder.patch_conv(flat).squeeze(-1)
            projected = encoder.patch_proj(encoded).reshape(B, n_patches, -1)
            projected = projected + encoder.gran_embeddings[gi]
            all_patch_embeddings.append(projected)
            granularity_spans.append((current_idx, n_patches, ps))
            current_idx += n_patches

        tokens = torch.cat(all_patch_embeddings, dim=1)
        attn_out, _ = encoder.self_attn(tokens, tokens, tokens)
        tokens = encoder.attn_norm(tokens + attn_out)
        ff_out = encoder.attn_ff(tokens)
        tokens = encoder.ff_norm(tokens + ff_out)

        # Extract final attention weights (Attention module)
        scores = torch.matmul(tokens, encoder.final_attention.query)
        scores = scores / (tokens.size(-1) ** 0.5)
        patch_weights = F.softmax(scores, dim=1)

    return patch_weights.cpu().numpy(), granularity_spans


def granularity_importance(model, dataset, device="cuda"):
    """Aggregate attention weights per granularity level.

    Returns:
        gran_weights: (n_granularities,) average weight per granularity
        gran_sizes: list of patch sizes
    """
    from torch.utils.data import DataLoader
    loader = DataLoader(dataset, batch_size=64, shuffle=False)

    gran_sums = None
    gran_counts = None
    spans = None

    for batch in loader:
        win = batch[0]
        weights, batch_spans = extract_patch_attention(model, win, device)
        # weights: (B, total_patches)
        if spans is None:
            spans = batch_spans
            gran_sums = np.zeros(len(spans))
            gran_counts = np.zeros(len(spans))

        # Sum weights per granularity
        for gi, (start, n_p, ps) in enumerate(spans):
            gran_sums[gi] += weights[:, start:start + n_p].sum()
            gran_counts[gi] += weights.shape[0] * n_p

    # Normalize by total patches (higher = more attention per patch)
    gran_weights = gran_sums / gran_counts
    gran_sizes = [s[2] for s in spans]
    return gran_weights, gran_sizes


# ============================================================================
# 3. Synergy Deviation Analysis
# ============================================================================

def analyze_synergy_deviation(synergy_full, exercise_labels_str, quality_df,
                               quality_threshold=9):
    """Analyze how synergy deviation correlates with quality.

    synergy_full: (N, 50) array — last 15 dims are deviation features

    Returns:
        dict with:
        - per_exercise_mean_deviation: mean deviation score per exercise
        - correlation_with_quality: Pearson r per deviation feature
        - high_vs_low_quality_separation: effect size
    """
    deviation = synergy_full[:, 35:]  # last 15 dims
    N = len(exercise_labels_str)

    if 'overall quality' in quality_df.columns:
        quality = quality_df['overall quality'].values
    else:
        return {}

    dev_names = [
        "cos_dist_c0", "cos_dist_c1", "cos_dist_c2",
        "l2_dist_c0", "l2_dist_c1", "l2_dist_c2",
        "cos_dist_total", "l2_dist_total",
        "var_ratio_c0", "var_ratio_c1", "var_ratio_c2",
        "diff_mean", "diff_std", "diff_max", "diff_range",
    ]

    # Correlation with quality
    correlations = {}
    for i, name in enumerate(dev_names):
        valid = ~(np.isnan(deviation[:, i]) | np.isnan(quality))
        if valid.sum() > 10:
            c = np.corrcoef(deviation[valid, i], quality[valid])[0, 1]
            correlations[name] = float(c) if np.isfinite(c) else 0.0
        else:
            correlations[name] = 0.0

    # Per-exercise mean deviation
    per_exercise = {}
    for ex in np.unique(exercise_labels_str):
        mask = exercise_labels_str == ex
        per_exercise[ex] = {
            "mean_cos_dist_total": float(deviation[mask, 6].mean()),
            "mean_l2_dist_total": float(deviation[mask, 7].mean()),
            "n_samples": int(mask.sum()),
        }

    # High vs low quality separation (Cohen's d on total deviation)
    high_mask = quality >= quality_threshold
    low_mask = quality < quality_threshold
    effect_sizes = {}
    for i, name in enumerate(dev_names):
        h = deviation[high_mask, i]
        l = deviation[low_mask, i]
        if len(h) > 5 and len(l) > 5:
            pooled_std = np.sqrt((h.var() + l.var()) / 2)
            if pooled_std > 1e-8:
                d = (l.mean() - h.mean()) / pooled_std  # positive = deviation higher for low quality
                effect_sizes[name] = float(d)

    return {
        "per_exercise_deviation": per_exercise,
        "quality_correlations": correlations,
        "effect_sizes_low_vs_high_quality": effect_sizes,
    }


# ============================================================================
# 4. Exercise-Conditioned Quality Ablation
# ============================================================================

def ablate_exercise_conditioning(model, dataset, device="cuda"):
    """Compare quality predictions with correct vs wrong exercise conditioning.

    Shows how much the exercise-conditioned quality head depends on
    correct exercise classification.
    """
    from torch.utils.data import DataLoader
    loader = DataLoader(dataset, batch_size=32, shuffle=False)

    normal_preds, shuffled_preds, true_targets, masks = [], [], [], []

    model.eval()
    with torch.no_grad():
        for batch in loader:
            win, feat, syn, ex_lab, q_tgt, q_msk = batch
            win, feat, syn = win.to(device), feat.to(device), syn.to(device)
            ex_lab_d = ex_lab.to(device)

            # Normal path
            shared = model.extract_shared(win, feat, syn)
            ex_logits = model.exercise_head(shared)
            ex_probs = F.softmax(ex_logits.detach(), dim=1)
            q_input = torch.cat([shared, ex_probs], dim=1)
            normal_q = model.quality_head(q_input).sigmoid()

            # With true exercise (one-hot)
            true_onehot = F.one_hot(ex_lab_d, num_classes=model.n_classes).float()
            q_input_true = torch.cat([shared, true_onehot], dim=1)
            true_q = model.quality_head(q_input_true).sigmoid()

            # With shuffled exercise
            perm = torch.randperm(ex_lab.shape[0]).to(device)
            shuf_onehot = true_onehot[perm]
            q_input_shuf = torch.cat([shared, shuf_onehot], dim=1)
            shuf_q = model.quality_head(q_input_shuf).sigmoid()

            normal_preds.append(normal_q.cpu().numpy())
            shuffled_preds.append(shuf_q.cpu().numpy())
            true_targets.append(q_tgt.numpy())
            masks.append(q_msk.numpy())

    from sklearn.metrics import f1_score
    normal_preds = (np.concatenate(normal_preds) > 0.5).astype(np.float32)
    shuffled_preds = (np.concatenate(shuffled_preds) > 0.5).astype(np.float32)
    true_targets = np.concatenate(true_targets)
    masks = np.concatenate(masks)

    def macro_f1(preds, targets, mask):
        f1s = []
        for j in range(preds.shape[1]):
            valid = mask[:, j] == 1
            if valid.sum() > 0:
                f1s.append(f1_score(targets[valid, j], preds[valid, j], zero_division=0))
        return np.mean(f1s) if f1s else 0.0

    return {
        "normal_f1": macro_f1(normal_preds, true_targets, masks),
        "shuffled_exercise_f1": macro_f1(shuffled_preds, true_targets, masks),
        "dependence": macro_f1(normal_preds, true_targets, masks) - macro_f1(shuffled_preds, true_targets, masks),
    }


# ============================================================================
# 5. Integrated Gradients for Feature/Signal Attribution
# ============================================================================

def integrated_gradients(model, inputs_tuple, target_class, n_steps=50,
                         target="exercise", device="cuda"):
    """Compute integrated gradients attribution for model inputs.

    Args:
        model: ProposedModel
        inputs_tuple: (windows, features, synergy) — single sample, already on device
        target_class: target class index (exercise) or criterion index (quality)
        target: "exercise" or "quality"
    """
    model.eval()
    windows, features, synergy = inputs_tuple

    # Baseline = zeros
    baselines = [torch.zeros_like(x) if x is not None else None for x in inputs_tuple]

    # Integrate
    scaled_inputs = []
    for step in range(n_steps + 1):
        alpha = step / n_steps
        interp = tuple(
            b + alpha * (x - b) if x is not None else None
            for x, b in zip(inputs_tuple, baselines)
        )
        scaled_inputs.append(interp)

    # Compute gradients at each step
    total_grads = [torch.zeros_like(x) if x is not None else None for x in inputs_tuple]

    for interp in scaled_inputs:
        interp_vars = tuple(
            x.clone().detach().requires_grad_(True) if x is not None else None
            for x in interp
        )
        ex_logits, q_logits = model(*interp_vars)

        if target == "exercise":
            score = ex_logits[:, target_class].sum()
        else:
            score = q_logits[:, target_class].sum()

        grads = torch.autograd.grad(score, [v for v in interp_vars if v is not None])
        gi = 0
        for i, x in enumerate(interp_vars):
            if x is not None:
                total_grads[i] = total_grads[i] + grads[gi]
                gi += 1

    # Average gradients, multiply by (input - baseline)
    attributions = []
    for i, (x, b, g) in enumerate(zip(inputs_tuple, baselines, total_grads)):
        if x is not None:
            avg_grad = g / (n_steps + 1)
            attr = (x - b) * avg_grad
            attributions.append(attr.detach().cpu().numpy())
        else:
            attributions.append(None)

    return attributions  # [windows_attr, features_attr, synergy_attr]
