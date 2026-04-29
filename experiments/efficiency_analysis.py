"""Model complexity + inference efficiency analysis."""

import os
import sys
import time
import json

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import torch
import numpy as np

from utils.models.baseline import BaselineModel
from utils.models.focal import FocalModel
from utils.models.multimodal import MultimodalModel
from utils.models.proposed import ProposedModel


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT = "experiments/results/efficiency_results.json"


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def measure_inference(model, inputs_fn, n_warmup=10, n_runs=100, device=DEVICE):
    """Measure inference time per sample (batch size 1 and 32)."""
    model.eval()
    results = {}
    for batch_size in [1, 32]:
        inputs = inputs_fn(batch_size, device)
        # Warmup
        with torch.no_grad():
            for _ in range(n_warmup):
                _ = model(*inputs)
        if device.type == "cuda":
            torch.cuda.synchronize()
        # Measure
        t0 = time.perf_counter()
        with torch.no_grad():
            for _ in range(n_runs):
                _ = model(*inputs)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        time_per_batch_ms = (elapsed / n_runs) * 1000
        time_per_sample_ms = time_per_batch_ms / batch_size
        results[f"batch_{batch_size}"] = {
            "time_per_batch_ms": round(time_per_batch_ms, 3),
            "time_per_sample_ms": round(time_per_sample_ms, 4),
        }
    return results


def v1_inputs(B, device):
    return (torch.randn(B, 1000, 20, device=device),
            torch.randn(B, 302, device=device))


def v3_inputs(B, device):
    return (torch.randn(B, 1000, 20, device=device),
            torch.randn(B, 302, device=device),
            torch.randn(B, 35, device=device),
            torch.randn(B, 12, 64, 64, device=device))


def v4_inputs(B, device):
    return (torch.randn(B, 1000, 20, device=device),
            torch.randn(B, 302, device=device),
            torch.randn(B, 50, device=device),
            torch.randn(B, 12, 64, 64, device=device))


def main():
    print("=" * 75)
    print("MODEL COMPLEXITY & INFERENCE EFFICIENCY ANALYSIS")
    print("=" * 75)
    print(f"Device: {DEVICE}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print()

    configs = [
        ("Baseline (dual-path)", BaselineModel(n_channels=20, n_features=302,
                                           n_classes=6, n_criteria=29), v1_inputs),
        ("Focal (+ conditioned)", FocalModel(n_channels=20, n_features=302,
                                                n_classes=6, n_criteria=29), v1_inputs),
        ("Multimodal (4-path)", MultimodalModel(n_channels=20, n_features=302, n_synergy=35,
                                          n_classes=6, n_criteria=29,
                                          use_images=True, use_synergy=True), v3_inputs),
        ("Proposed (all innov)", ProposedModel(n_channels=20, n_features=302,
                                             n_synergy=35, n_synergy_dev=15,
                                             n_classes=6, n_criteria=29,
                                             use_images=True, use_synergy=True,
                                             use_multigran=True, use_gated_fusion=True), v4_inputs),
    ]

    results = {}
    print(f"{'Model':<30} {'Params':>12} {'MB':>8} {'B=1 (ms)':>10} {'B=32 (ms/sample)':>18}")
    print("-" * 85)
    for name, model, inputs_fn in configs:
        model = model.to(DEVICE)
        n_params = count_params(model)
        mem_mb = n_params * 4 / (1024 * 1024)  # float32
        inf = measure_inference(model, inputs_fn)
        b1 = inf["batch_1"]["time_per_batch_ms"]
        b32 = inf["batch_32"]["time_per_sample_ms"]
        results[name] = {
            "params": n_params,
            "size_mb_fp32": round(mem_mb, 2),
            "inference": inf,
        }
        print(f"{name:<30} {n_params:>12,} {mem_mb:>8.2f} {b1:>10.3f} {b32:>18.4f}")
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {OUT}")


if __name__ == "__main__":
    main()
