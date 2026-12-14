"""Generates analytical Fig. 2(a,b,c) from Eq. 7 and real local benchmark charts into assets/."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cmcv.aggregator import (
    analytical_union_fp_rate,
    scope_adjusted_theta_plus,
    target_per_page_fp_rate,
)

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "figure.dpi": 300,
    }
)


def plot_fig2_analytical_aggregation(assets_dir: Path) -> Path:
    """Reproduce analytical Fig. 2(a, b, c) for Eq. 7 multi-page aggregation."""
    ks = np.arange(1, 11)
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2))

    # Fig 2(a): Union false-positive rate 1 - (1 - alpha)^|J_i|
    ax = axes[0]
    for alpha in [0.02, 0.05, 0.08, 0.12]:
        ys = [analytical_union_fp_rate(int(k), alpha) for k in ks]
        ax.plot(ks, ys, marker="o", linewidth=2, label=rf"$\alpha_\tau = {alpha:.2f}$")
    ax.set_title("(a) Multi-Page Union FP Rate (Eq. 7)")
    ax.set_xlabel(r"Candidate Scope Size $|J_i|$")
    ax.set_ylabel(r"$1 - (1 - \alpha_\tau)^{|J_i|}$")
    ax.set_xticks(ks)
    ax.set_ylim(0, 0.78)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(frameon=True)

    # Fig 2(b): Target per-page FP rate 1 - (1 - eps)^(1/|J_i|)
    ax = axes[1]
    for eps in [0.01, 0.05, 0.10]:
        ys = [target_per_page_fp_rate(int(k), eps) for k in ks]
        ax.plot(ks, ys, marker="s", linewidth=2, label=rf"$\epsilon = {eps:.2f}$")
    ax.set_title(r"(b) Target Per-Page Rate $1-(1-\epsilon)^{1/|J_i|}$")
    ax.set_xlabel(r"Candidate Scope Size $|J_i|$")
    ax.set_ylabel("Per-Page FP Budget")
    ax.set_xticks(ks)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(frameon=True)

    # Fig 2(c): Scope-dependent threshold theta_tau^+(|J_i|)
    ax = axes[2]
    type_specs = [
        ("ocr", 0.70, 0.05),
        ("obj", 0.65, 0.06),
        ("attr", 0.62, 0.07),
        ("spa", 0.60, 0.06),
        ("cnt", 0.55, 0.08),
    ]
    for name, base_t, alpha in type_specs:
        ys = [scope_adjusted_theta_plus(base_t, int(k), alpha_base=alpha) for k in ks]
        ax.plot(ks, ys, marker="^", linewidth=2, label=rf"$\theta^+_{{{name}}}(|J_i|)$")
    ax.set_title(r"(c) Scope-Dependent Threshold $\theta^+_\tau(|J_i|)$")
    ax.set_xlabel(r"Candidate Scope Size $|J_i|$")
    ax.set_ylabel(r"Threshold $\theta^+_\tau(|J_i|)$")
    ax.set_xticks(ks)
    ax.set_ylim(0.50, 1.00)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(frameon=True, ncol=2)

    fig.tight_layout()
    out_path = assets_dir / "fig2_analytical_aggregation.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_ablation_comparison(data: dict, assets_dir: Path) -> Path:
    """Plot Claim F1 (Contradicted), Abstention Acc, and FCR across all Table 6 ablations."""
    abl_data = data["combined_ablations"]
    order = [
        "full_cmcv",
        "no_typed_routing",
        "no_geometry_layer",
        "binary_verdict",
        "fixed_theta_plus",
        "no_page_binding",
        "full_history",
    ]
    labels = [
        "Full\nCMCV",
        "No Typed\nRouting",
        "No Geom.\nLayer",
        "Binary\nVerdict",
        "Fixed\nθ+(1)",
        "No Page\nBinding",
        "Full\nHistory",
    ]
    f1_contra = [abl_data[k]["contradicted_f1"] for k in order]
    abst_acc = [abl_data[k]["abstention_accuracy"] for k in order]
    fcr = [abl_data[k]["false_correction_rate"] for k in order]

    x = np.arange(len(order))
    w = 0.26

    fig, ax = plt.subplots(figsize=(11.5, 4.6))
    b1 = ax.bar(x - w, f1_contra, width=w, label="Contradicted F1 (↑)", color="#2b6cb0")
    b2 = ax.bar(x, abst_acc, width=w, label="Abstention Acc. (↑)", color="#2f855a")
    b3 = ax.bar(x + w, fcr, width=w, label="False-Correction Rate (↓)", color="#c53030")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.015,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    ax.set_title(
        "Table 6 Ablation Study — Local Controlled Benchmark (CPU Reference Backend)",
        pad=28,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("Score")
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=3,
        frameon=True,
    )

    fig.tight_layout()
    out_path = assets_dir / "ablation_comparison.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_multiturn_drift(data: dict, assets_dir: Path) -> Path:
    """Plot R4 History-Induced Drift DR across turns T1-T5."""
    r4 = data["r4_drift"]
    turns = ["T1", "T2", "T3", "T4", "T5"]
    full_cmcv = r4["full_cmcv"]["per_turn_drift_rate"]
    full_hist = r4["full_history"]["per_turn_drift_rate"]

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.plot(
        turns,
        full_hist,
        marker="o",
        linewidth=2.3,
        color="#c53030",
        label=f"Full History Ablation (DR = {r4['full_history']['history_induced_drift_rate']:.2f})",
    )
    ax.plot(
        turns,
        full_cmcv,
        marker="s",
        linewidth=2.3,
        color="#2b6cb0",
        label=f"Full CMCV Verified-Only History Eq. 9 (DR = {r4['full_cmcv']['history_induced_drift_rate']:.2f})",
    )
    ax.set_title("R4 Multi-Turn Dialogue Drift (Eq. 10) Across Turns T1–T5")
    ax.set_xlabel("Dialogue Turn")
    ax.set_ylabel("Turn Error / Drift Rate")
    ax.set_ylim(-0.05, 1.12)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="center right", frameon=True)

    fig.tight_layout()
    out_path = assets_dir / "multiturn_drift.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_latency_breakdown(data: dict, assets_dir: Path) -> Path:
    """Plot per-stage verification latency: uncached vs index-time cached."""
    lat = data["latency_profile"]
    stages = [
        ("Stage 1\nDecompose", "stage1_decompose_ms"),
        ("Stage 2\nVerify", "stage2_verify_ms"),
        ("Stage 3\nAggregate", "stage3_aggregate_ms"),
        ("Stage 4\nMitigate", "stage4_mitigate_ms"),
        ("Stage 4\nRe-verify", "stage4_reverify_ms"),
        ("Total\nCMCV", "total_verification_ms"),
    ]
    labels = [s[0] for s in stages]
    uncached = [lat["uncached_mean_ms"][s[1]] for s in stages]
    cached = [lat["cached_mean_ms"][s[1]] for s in stages]

    x = np.arange(len(stages))
    w = 0.35

    fig, ax = plt.subplots(figsize=(9.5, 4.3))
    b1 = ax.bar(x - w / 2, uncached, width=w, label="Uncached (ms)", color="#dd6b20")
    b2 = ax.bar(x + w / 2, cached, width=w, label="Index-Time Cached (ms)", color="#2f855a")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + max(uncached) * 0.015,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    ax.set_title("Per-Stage Latency Breakdown: Uncached vs. Index-Time Cached (CPU Backend)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Mean Latency per Turn (ms)")
    ax.set_ylim(0.0, max(uncached) * 1.18)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=True)

    fig.tight_layout()
    out_path = assets_dir / "latency_breakdown.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_all_figures(
    results_dir: Path | str = "results",
    assets_dir: Path | str = "assets",
) -> list[Path]:
    """Generate all 4 high-DPI PNG charts into `assets/`."""
    r_dir = Path(results_dir)
    a_dir = Path(assets_dir)
    a_dir.mkdir(parents=True, exist_ok=True)

    generated: list[Path] = [plot_fig2_analytical_aggregation(a_dir)]

    bench_json = r_dir / "local_benchmark_results.json"
    if not bench_json.exists():
        from benchmarks.run_local_benchmark import run_all_local_benchmarks

        run_all_local_benchmarks(output_dir=r_dir)

    data = json.loads(bench_json.read_text(encoding="utf-8"))
    generated.append(plot_ablation_comparison(data, a_dir))
    generated.append(plot_multiturn_drift(data, a_dir))
    generated.append(plot_latency_breakdown(data, a_dir))
    return generated


if __name__ == "__main__":
    paths = generate_all_figures()
    for p in paths:
        print(f"Saved {p}")
