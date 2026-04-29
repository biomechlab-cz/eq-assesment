"""Run XAI analysis and save results."""
import sys, os, json, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import numpy as np
import torch
import torch.nn as nn
from utils.models.proposed import ProposedModel
from utils.quality_training import ALL_CRITERIA
from utils.proposed_training import (
    DEFAULT_PROPOSED_CONFIG, DEVICE,
    load_proposed_data, compute_synergy_deviation, SYNERGY_H_COLS,
    ProposedDataset, _contrastive_pretrain, _build_optimizer,
    train_proposed_fold,
)
from utils.focal_training import (
    FocalBCEWithLogitsLoss, _compute_pos_weight_masked, compute_criteria_mask,
)
from utils.training import normalize_data
from utils.xai import (
    extract_gate_weights,
    extract_patch_attention,
    analyze_synergy_deviation,
    integrated_gradients,
)
from sklearn.metrics import f1_score, accuracy_score
from torch.utils.data import DataLoader

WS = "5s"
OUT = "experiments/results/xai_results.json"

print(f"Device: {DEVICE}")
print(f"Loading {WS} data...")

(windows, features, synergy_df, exercise_labels_str,
 y, quality_targets, quality_mask, quality_df, participants, le) = load_proposed_data(WS, "data/processed")

# Compute synergy full
syn_arr = synergy_df.values.astype(np.float32)
syn_dev = compute_synergy_deviation(synergy_df, exercise_labels_str, quality_df, SYNERGY_H_COLS)
synergy_full = np.concatenate([syn_arr, syn_dev], axis=1).astype(np.float32)

# Train single-fold model (leave out P1) for XAI
test_pid = 1
test_mask = participants == test_pid
train_mask = ~test_mask

win_tr, win_te = normalize_data(windows[train_mask], windows[test_mask])
feat_tr, feat_te = normalize_data(features[train_mask], features[test_mask])
syn_tr, syn_te = normalize_data(synergy_full[train_mask], synergy_full[test_mask])

active_criteria, _ = compute_criteria_mask(quality_targets, quality_mask, 0.005)
nc, ncrit = len(le.classes_), len(ALL_CRITERIA)

train_ds = ProposedDataset(win_tr, feat_tr, syn_tr,
                          y[train_mask], quality_targets[train_mask], quality_mask[train_mask],
                          augment=True)
train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, drop_last=True)

test_ds = ProposedDataset(win_te, feat_te, syn_te,
                         y[test_mask], quality_targets[test_mask], quality_mask[test_mask])
test_ds.eval()

model = ProposedModel(n_channels=20, n_features=302, n_synergy=35, n_synergy_dev=15,
                    n_classes=nc, n_criteria=ncrit, use_synergy=True,
                    use_multigran=True, use_gated_fusion=True).to(DEVICE)

print(f"Training single-fold model ({sum(p.numel() for p in model.parameters()):,} params)...")
config = DEFAULT_PROPOSED_CONFIG.copy()
config['epochs'] = 40
config['contrastive_pretrain_epochs'] = 8
pos_weight = _compute_pos_weight_masked(quality_targets[train_mask], quality_mask[train_mask]).to(DEVICE)
config['pos_weight'] = pos_weight

val_ds = ProposedDataset(win_tr[:120], feat_tr[:120], syn_tr[:120],
                        y[train_mask][:120], quality_targets[train_mask][:120],
                        quality_mask[train_mask][:120])
val_ds.eval()
val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)

best_val, best_ex, best_q = train_proposed_fold(
    model, train_loader, val_loader, config, DEVICE, active_criteria)
print(f"Trained: val={best_val:.3f}")

xai_results = {}

# ============================================================================
# 1. Gate weights per exercise
# ============================================================================
print("\n1. Extracting gate weights per exercise...")
full_ds = ProposedDataset(win_tr, feat_tr, syn_tr,
                         y[train_mask], quality_targets[train_mask], quality_mask[train_mask])
full_ds.eval()
full_loader = DataLoader(full_ds, batch_size=64, shuffle=False)

all_gates, all_labels = [], []
for batch in full_loader:
    win, feat, syn, ex_lab, _, _ = batch
    gates, mod_names = extract_gate_weights(model, win, feat, syn, DEVICE)
    all_gates.append(gates)
    all_labels.append(ex_lab.numpy())

all_gates = np.concatenate(all_gates)
all_labels = np.concatenate(all_labels)

gate_per_ex = {}
for i, name in enumerate(le.classes_):
    mask = all_labels == i
    if mask.sum() > 0:
        gate_per_ex[name] = all_gates[mask].mean(axis=0).tolist()

# Overall mean
gate_overall = all_gates.mean(axis=0).tolist()

xai_results["gate_weights"] = {
    "modality_names": mod_names,
    "per_exercise": gate_per_ex,
    "overall_mean": gate_overall,
}

print(f"  Modalities: {mod_names}")
for ex, w in gate_per_ex.items():
    dominant = mod_names[int(np.argmax(w))]
    print(f"  {ex:<20} {' '.join(f'{m}={v:.3f}' for m,v in zip(mod_names,w))} -> dominant: {dominant}")

# ============================================================================
# 2. Multi-granularity attention
# ============================================================================
print("\n2. Multi-granularity attention...")

gran_sums = None
gran_counts = None
spans = None

for batch in full_loader:
    win = batch[0]  # windows from ProposedDataset (6-tuple)
    weights, batch_spans = extract_patch_attention(model, win, DEVICE)
    if spans is None:
        spans = batch_spans
        gran_sums = np.zeros(len(spans))
        gran_counts = np.zeros(len(spans))
    for gi, (start, n_p, ps) in enumerate(spans):
        gran_sums[gi] += weights[:, start:start + n_p].sum()
        gran_counts[gi] += weights.shape[0] * n_p

gran_weights = (gran_sums / gran_counts).tolist()
gran_sizes = [s[2] for s in spans]

xai_results["granularity_attention"] = {
    "patch_sizes": gran_sizes,
    "mean_attention_per_patch": gran_weights,
}

for ps, w in zip(gran_sizes, gran_weights):
    print(f"  Patch {ps} samples ({ps/200:.2f}s): avg attention = {w:.5f}")

# ============================================================================
# 3. Synergy deviation analysis
# ============================================================================
print("\n3. Synergy deviation vs quality...")
syn_analysis = analyze_synergy_deviation(synergy_full, exercise_labels_str, quality_df, 9)

xai_results["synergy_deviation"] = {
    "quality_correlations": syn_analysis["quality_correlations"],
    "effect_sizes": syn_analysis.get("effect_sizes_low_vs_high_quality", {}),
    "per_exercise_deviation": syn_analysis["per_exercise_deviation"],
}

print("  Top correlations with quality:")
for name, r in sorted(syn_analysis["quality_correlations"].items(), key=lambda x: abs(x[1]), reverse=True)[:5]:
    print(f"    {name:<22} r={r:+.3f}")

print("  Top effect sizes (low vs high quality):")
for name, d in sorted(syn_analysis.get("effect_sizes_low_vs_high_quality", {}).items(),
                       key=lambda x: abs(x[1]), reverse=True)[:5]:
    print(f"    {name:<22} d={d:+.3f}")

# ============================================================================
# 4. Exercise conditioning ablation
# ============================================================================
print("\n4. Exercise conditioning ablation...")
test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)
import torch.nn.functional as F

normal_preds, shuffled_preds, true_targets, masks_out = [], [], [], []
model.eval()
with torch.no_grad():
    for batch in test_loader:
        win, feat, syn, ex_lab, q_tgt, q_msk = batch
        win, feat, syn = win.to(DEVICE), feat.to(DEVICE), syn.to(DEVICE)
        shared = model.extract_shared(win, feat, syn)
        ex_logits = model.exercise_head(shared)

        # Normal
        ex_probs = F.softmax(ex_logits.detach(), dim=1)
        q_in = torch.cat([shared, ex_probs], dim=1)
        normal_q = model.quality_head(q_in).sigmoid()

        # Shuffled
        perm = torch.randperm(ex_lab.shape[0])
        shuf_onehot = F.one_hot(ex_lab[perm], num_classes=nc).float().to(DEVICE)
        q_in_shuf = torch.cat([shared, shuf_onehot], dim=1)
        shuf_q = model.quality_head(q_in_shuf).sigmoid()

        normal_preds.append((normal_q.cpu() > 0.5).float().numpy())
        shuffled_preds.append((shuf_q.cpu() > 0.5).float().numpy())
        true_targets.append(q_tgt.numpy())
        masks_out.append(q_msk.numpy())

normal_preds = np.concatenate(normal_preds)
shuffled_preds = np.concatenate(shuffled_preds)
true_targets = np.concatenate(true_targets)
masks_all = np.concatenate(masks_out)

def macro_f1(preds, targets, mask):
    f1s = []
    for j in range(preds.shape[1]):
        valid = mask[:, j] == 1
        if valid.sum() > 0:
            f1s.append(f1_score(targets[valid, j], preds[valid, j], zero_division=0))
    return float(np.mean(f1s)) if f1s else 0.0

normal_f1 = macro_f1(normal_preds, true_targets, masks_all)
shuffled_f1 = macro_f1(shuffled_preds, true_targets, masks_all)

xai_results["exercise_conditioning_ablation"] = {
    "normal_f1": round(normal_f1, 4),
    "shuffled_exercise_f1": round(shuffled_f1, 4),
    "dependence_drop": round(normal_f1 - shuffled_f1, 4),
}

print(f"  Normal Q F1:   {normal_f1:.4f}")
print(f"  Shuffled Q F1: {shuffled_f1:.4f}")
print(f"  Dependence:    {normal_f1 - shuffled_f1:+.4f}")

# ============================================================================
# Save
# ============================================================================
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w") as f:
    json.dump(xai_results, f, indent=2)
print(f"\nXAI results saved to {OUT}")
