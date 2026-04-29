"""Statistical analysis of Proposed vs baselines.

Computes:
1. Wilcoxon signed-rank tests on per-fold F1 scores (v4 vs each baseline)
2. Cohen's d effect sizes
3. 95% confidence intervals (bootstrap)
4. Per-subject consistency analysis
5. Per-criterion performance breakdown

Saves results to experiments/results/stats_results.json
"""

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import numpy as np
from scipy import stats


RESULTS_DIR = "experiments/results"
OUTPUT_DIR = "experiments/results"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_result(name):
    """Load a result JSON, return None if missing."""
    path = os.path.join(RESULTS_DIR, name)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def cohens_d(x, y):
    """Compute Cohen's d effect size (paired samples)."""
    diff = np.asarray(x) - np.asarray(y)
    return float(np.mean(diff) / np.std(diff, ddof=1)) if np.std(diff, ddof=1) > 0 else 0.0


def bootstrap_ci(values, n_boot=10000, ci=0.95):
    """Bootstrap confidence interval for mean."""
    values = np.asarray(values)
    rng = np.random.default_rng(42)
    boots = [rng.choice(values, size=len(values), replace=True).mean() for _ in range(n_boot)]
    alpha = (1 - ci) / 2
    return float(np.quantile(boots, alpha)), float(np.quantile(boots, 1 - alpha))


def wilcoxon_test(x, y):
    """Paired Wilcoxon signed-rank test."""
    try:
        stat, p = stats.wilcoxon(x, y, zero_method="wilcox", alternative="two-sided")
        return float(stat), float(p)
    except Exception as e:
        return None, None


def get_per_fold_scores(result, task="exercise"):
    """Extract per-fold scores as list."""
    if result is None:
        return None
    if task == "exercise":
        d = result["exercise"]["per_fold_accuracy"]
    else:
        d = result["quality"]["per_fold_f1"]
    # Sort by participant ID (numeric)
    sorted_pids = sorted(d.keys(), key=int)
    return [d[p] for p in sorted_pids]


def main():
    print("=" * 75)
    print("STATISTICAL ANALYSIS: Proposed vs baselines")
    print("=" * 75)

    # Target: best v4 config on exercise (1s, alpha=1.0) and quality (4s, alpha=0.5)
    # Also 5s, alpha=1.0 for balanced
    models = {
        # Key metric: best of each version on 5s (common window for comparison)
        "v4 (1s, a=1.0) [best ex]": "proposed_alpha1.0_1s.json",
        "v4 (4s, a=0.5) [best q]":  "proposed_alpha0.5_4s.json",
        "v4 (5s, a=1.0)":           "proposed_alpha1.0_5s.json",
        "v4 (3s, a=1.0)":           "proposed_alpha1.0_3s.json",
        "v3 (5s, a=1.0)":           "multimodal_alpha1.0_5s.json",
        "v2+aug (5s, a=1.0)":       "focal_aug_alpha1.0_5s.json",
        "v2 (5s, a=1.0)":           "focal_alpha1.0_5s.json",
        "v1 (5s, a=1.0)":           "baseline_alpha1.0_5s.json",
    }

    results = {name: load_result(fname) for name, fname in models.items()}
    results = {k: v for k, v in results.items() if v is not None}
    print(f"\nLoaded {len(results)} models")

    # Reference model for comparisons
    reference_key = "v4 (5s, a=1.0)"
    if reference_key not in results:
        reference_key = list(results.keys())[0]
    print(f"Reference: {reference_key}\n")

    stats_out = {}

    # ========================================================================
    # 1. Per-fold scores and summary statistics
    # ========================================================================
    print("=" * 75)
    print("1. PER-FOLD SUMMARY (Mean ± Std, 95% CI) - EXERCISE ACCURACY")
    print("=" * 75)
    print(f"{'Model':<28} {'Mean':>8} {'Std':>8} {'95% CI':>20}")
    print("-" * 75)

    summary_ex = {}
    for name, r in results.items():
        scores = get_per_fold_scores(r, "exercise")
        mean, std = np.mean(scores), np.std(scores, ddof=1)
        ci_low, ci_high = bootstrap_ci(scores)
        summary_ex[name] = {"mean": mean, "std": std, "ci": (ci_low, ci_high), "scores": scores}
        print(f"{name:<28} {mean:>8.4f} {std:>8.4f} [{ci_low:.4f}, {ci_high:.4f}]")

    print()
    print("=" * 75)
    print("QUALITY F1")
    print("=" * 75)
    print(f"{'Model':<28} {'Mean':>8} {'Std':>8} {'95% CI':>20}")
    print("-" * 75)

    summary_q = {}
    for name, r in results.items():
        scores = get_per_fold_scores(r, "quality")
        mean, std = np.mean(scores), np.std(scores, ddof=1)
        ci_low, ci_high = bootstrap_ci(scores)
        summary_q[name] = {"mean": mean, "std": std, "ci": (ci_low, ci_high), "scores": scores}
        print(f"{name:<28} {mean:>8.4f} {std:>8.4f} [{ci_low:.4f}, {ci_high:.4f}]")

    stats_out["summary_exercise"] = {k: {kk: (list(vv) if isinstance(vv, tuple) else vv)
                                          for kk, vv in v.items()} for k, v in summary_ex.items()}
    stats_out["summary_quality"] = {k: {kk: (list(vv) if isinstance(vv, tuple) else vv)
                                         for kk, vv in v.items()} for k, v in summary_q.items()}

    # ========================================================================
    # 2. Wilcoxon signed-rank tests (v4 vs baselines)
    # ========================================================================
    print("\n" + "=" * 75)
    print("2. WILCOXON SIGNED-RANK TEST: v4 (5s, a=1.0) vs baselines")
    print("=" * 75)

    ref_ex = summary_ex[reference_key]["scores"]
    ref_q = summary_q[reference_key]["scores"]

    print(f"\n{'Comparison':<38} {'W_ex':>8} {'p_ex':>10} {'d_ex':>8} {'W_q':>8} {'p_q':>10} {'d_q':>8}")
    print("-" * 100)

    wilcoxon_out = {}
    for name in results:
        if name == reference_key:
            continue
        ex_scores = summary_ex[name]["scores"]
        q_scores = summary_q[name]["scores"]

        w_ex, p_ex = wilcoxon_test(ref_ex, ex_scores)
        w_q, p_q = wilcoxon_test(ref_q, q_scores)
        d_ex = cohens_d(ref_ex, ex_scores)
        d_q = cohens_d(ref_q, q_scores)

        wilcoxon_out[f"{reference_key} vs {name}"] = {
            "exercise": {"W": w_ex, "p": p_ex, "cohens_d": d_ex},
            "quality": {"W": w_q, "p": p_q, "cohens_d": d_q},
        }

        p_ex_str = f"{p_ex:.4f}" if p_ex is not None else "  N/A"
        p_q_str = f"{p_q:.4f}" if p_q is not None else "  N/A"
        stars_ex = "***" if p_ex and p_ex < 0.001 else ("**" if p_ex and p_ex < 0.01 else ("*" if p_ex and p_ex < 0.05 else ""))
        stars_q = "***" if p_q and p_q < 0.001 else ("**" if p_q and p_q < 0.01 else ("*" if p_q and p_q < 0.05 else ""))
        print(f"vs {name:<35} {w_ex if w_ex is not None else 'N/A':>8} {p_ex_str:>10}{stars_ex:<3} "
              f"{d_ex:>+8.3f} {w_q if w_q is not None else 'N/A':>8} {p_q_str:>10}{stars_q:<3} {d_q:>+8.3f}")

    print("\nSignif: * p<0.05, ** p<0.01, *** p<0.001")
    print("Positive d = v4 > baseline; Negative d = baseline > v4")

    stats_out["wilcoxon_tests"] = wilcoxon_out

    # ========================================================================
    # 3. Per-subject analysis: consistency
    # ========================================================================
    print("\n" + "=" * 75)
    print("3. PER-SUBJECT ANALYSIS (v4 5s a=1.0)")
    print("=" * 75)

    ref = results[reference_key]
    per_fold_ex = ref["exercise"]["per_fold_accuracy"]
    per_fold_q = ref["quality"]["per_fold_f1"]

    print(f"\n{'P':>4} {'Ex Acc':>10} {'Q F1':>10}")
    print("-" * 30)
    for pid in sorted(per_fold_ex.keys(), key=int):
        print(f"P{pid:<3} {per_fold_ex[pid]:>10.4f} {per_fold_q[pid]:>10.4f}")

    # Identify outliers (>1 std below mean)
    ex_vals = np.array(list(per_fold_ex.values()))
    q_vals = np.array(list(per_fold_q.values()))
    ex_low = ex_vals.mean() - ex_vals.std()
    q_low = q_vals.mean() - q_vals.std()

    print(f"\nOutlier folds (>1 std below mean):")
    for pid in sorted(per_fold_ex.keys(), key=int):
        if per_fold_ex[pid] < ex_low:
            print(f"  P{pid}: exercise acc={per_fold_ex[pid]:.4f} (threshold={ex_low:.4f})")
        if per_fold_q[pid] < q_low:
            print(f"  P{pid}: quality f1={per_fold_q[pid]:.4f} (threshold={q_low:.4f})")

    stats_out["per_subject_exercise"] = per_fold_ex
    stats_out["per_subject_quality"] = per_fold_q

    # ========================================================================
    # 4. Per-criterion quality performance
    # ========================================================================
    print("\n" + "=" * 75)
    print("4. PER-CRITERION QUALITY PERFORMANCE (v4 5s a=1.0)")
    print("=" * 75)

    overall_crit = ref["quality"]["overall_per_criterion"]
    print(f"\n{'Criterion':<28} {'P':>8} {'R':>8} {'F1':>8} {'Support':>10} {'Filtered':>10}")
    print("-" * 75)
    criterion_stats = {}
    for crit, metrics in sorted(overall_crit.items(), key=lambda x: -x[1]["f1"]):
        flt = "YES" if metrics.get("filtered", False) else ""
        support = f"{metrics['support_pos']}/{metrics['support_total']}"
        print(f"{crit:<28} {metrics['precision']:>8.4f} {metrics['recall']:>8.4f} "
              f"{metrics['f1']:>8.4f} {support:>10} {flt:>10}")
        criterion_stats[crit] = metrics

    stats_out["per_criterion"] = criterion_stats

    # ========================================================================
    # 5. Per-exercise quality performance
    # ========================================================================
    print("\n" + "=" * 75)
    print("5. PER-EXERCISE QUALITY PERFORMANCE (v4 5s a=1.0)")
    print("=" * 75)

    per_ex = ref["quality"]["per_exercise"]
    print(f"\n{'Exercise':<18} {'Macro F1':>10} {'Hamming':>10} {'Exact':>10}")
    print("-" * 55)
    for ex, em in per_ex.items():
        print(f"{ex:<18} {em['macro_f1']:>10.4f} {em['hamming_accuracy']:>10.4f} {em['exact_match_ratio']:>10.4f}")

    stats_out["per_exercise_quality"] = per_ex

    # ========================================================================
    # Save
    # ========================================================================
    output_path = os.path.join(OUTPUT_DIR, "stats_results.json")
    with open(output_path, "w") as f:
        json.dump(stats_out, f, indent=2)
    print(f"\nStatistics saved to {output_path}")


if __name__ == "__main__":
    main()
