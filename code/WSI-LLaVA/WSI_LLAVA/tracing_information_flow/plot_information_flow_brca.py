"""
Plot information-flow results for WSI-LLaVA on TCGA-BRCA.
Uses the FG-TRACER quantification formula, adapted to one model and
one report-generation task.

Usage:
    python plot_information_flow_brca.py --answer_path <result_directory> --out_dir <plot_directory>

"""
import argparse
import glob
import json
import os

import numpy as np
import matplotlib.pyplot as plt

EPS = 1e-15
BLOCK_TYPES = ["last_to_last", "image_to_last", "question_to_last", "image_to_question"]
# Labels adapted to WSI-LLaVA's token groups:
# "image" = the 576 WSI tokens, "question"/"text" = the report text.
CURVE_LABELS = {
    "last_to_last": "Last \u21db Last",
    "image_to_last": "WSI \u21db Last",
    "question_to_last": "Text \u21db Last",
    "image_to_question": "WSI \u21db Text",
}
COLORS = {
    "last_to_last": "red",
    "image_to_last": "orange",
    "question_to_last": "green",
    "image_to_question": "purple",
}


def _delta(p2_values, p1):
    """Relative change in answer probability, in percent (report Equation 2)."""
    return [((p - p1) / p1) * 100 for p in p2_values]


def compute_sample_curves(sample_probs, sample_id=None):
    """
    Compute per-sample Delta curves for the four masking interventions.

    Return the curves and any block types containing non-finite probabilities,
    so they can be reported and excluded before aggregation.
    """
    n_tokens = len(sample_probs["full_attention"])
    p1 = 1.0
    for _, prob in sample_probs["full_attention"]:
        p1 = p1 * (prob ** (1 / n_tokens))
    p1 = p1 + EPS

    curves = {}
    bad_block_types = []
    for block_type in BLOCK_TYPES:
        n_layers = len(sample_probs[block_type][0][1])
        if not all(np.isfinite(probs).all() for _, probs in sample_probs[block_type]):
            bad_block_types.append(block_type)
            if sample_id:
                print(f"  WARNING: non-finite probability found in '{sample_id}' / '{block_type}' -- excluded from the aggregate for this block type.")
            continue
        p2 = [1.0] * n_layers
        for _, probs in sample_probs[block_type]:
            p2 = [(a * (b ** (1 / n_tokens))) for a, b in zip(p2, probs)]
        curves[block_type] = _delta(p2, p1)
    return curves, bad_block_types


def load_all_samples(answer_path):
    paths = sorted(glob.glob(os.path.join(answer_path, "*.json")))
    samples = {}
    for path in paths:
        sample_id = os.path.splitext(os.path.basename(path))[0]
        with open(path, "r", encoding="utf-8") as f:
            samples[sample_id] = json.load(f)
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--answer_path", type=str, required=True, help="Directory with the per-sample result JSONs")
    parser.add_argument("--out_dir", type=str, default="./tracing_information_flow/visualization", help="Where to save the plots")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    samples = load_all_samples(args.answer_path)
    print(f"Loaded {len(samples)} samples from {args.answer_path}")

    per_sample_curves = {bt: [] for bt in BLOCK_TYPES}
    excluded = {bt: [] for bt in BLOCK_TYPES}
    for sample_id, sample_probs in samples.items():
        curves, bad_block_types = compute_sample_curves(sample_probs, sample_id=sample_id)
        for bt in BLOCK_TYPES:
            if bt in curves:
                per_sample_curves[bt].append(curves[bt])
            else:
                excluded[bt].append(sample_id)

    for bt in BLOCK_TYPES:
        if excluded[bt]:
            print(f"{bt}: {len(excluded[bt])}/{len(samples)} samples excluded (non-finite values): {excluded[bt]}")

    n_layers = len(per_sample_curves[BLOCK_TYPES[0]][0])
    layers = np.arange(n_layers)

    mean_curves = {bt: np.mean(per_sample_curves[bt], axis=0) for bt in BLOCK_TYPES}
    std_curves = {bt: np.std(per_sample_curves[bt], axis=0) for bt in BLOCK_TYPES}

    # ---- Figure 1: mean curve per block type, with +/- 1 std band, averaged over all 23 samples ----
    fig, ax = plt.subplots(figsize=(9, 6))
    for bt in BLOCK_TYPES:
        mean = mean_curves[bt]
        std = std_curves[bt]
        ax.plot(layers, mean, color=COLORS[bt], label=CURVE_LABELS[bt], linewidth=2.2)
        ax.fill_between(layers, mean - std, mean + std, color=COLORS[bt], alpha=0.15)
    ax.set_xlabel("Layer")
    ax.set_ylabel("Change in probability (%)")
    ax.set_title(f"Information flow on TCGA-BRCA report generation (WSI-LLaVA, k=9, n={len(samples)})")
    ax.grid(True)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "brca_information_flow_mean.pdf"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(args.out_dir, "brca_information_flow_mean.png"), dpi=150, bbox_inches="tight")
    print(f"Saved {os.path.join(args.out_dir, 'brca_information_flow_mean.pdf')}")

    # ---- Figure 2: one panel per block type, individual sample curves (thin) + mean (bold) ----
    fig2, axes = plt.subplots(2, 2, figsize=(12, 9), sharex=True, sharey=True)
    for ax, bt in zip(axes.flat, BLOCK_TYPES):
        for curve in per_sample_curves[bt]:
            ax.plot(layers, curve, color=COLORS[bt], alpha=0.25, linewidth=1)
        ax.plot(layers, mean_curves[bt], color=COLORS[bt], linewidth=3, label="media")
        ax.set_title(CURVE_LABELS[bt])
        ax.grid(True)
    for ax in axes[-1]:
        ax.set_xlabel("Layer")
    for ax in axes[:, 0]:
        ax.set_ylabel("Change in probability (%)")
    fig2.suptitle(f"Per-sample dispersion, n={len(samples)} campioni BRCA")
    fig2.tight_layout()
    fig2.savefig(os.path.join(args.out_dir, "brca_information_flow_per_sample.pdf"), dpi=300, bbox_inches="tight")
    fig2.savefig(os.path.join(args.out_dir, "brca_information_flow_per_sample.png"), dpi=150, bbox_inches="tight")
    print(f"Saved {os.path.join(args.out_dir, 'brca_information_flow_per_sample.pdf')}")

    # ---- Numeric summary, for the report ----
    summary = {}
    for bt in BLOCK_TYPES:
        mean = mean_curves[bt]
        summary[bt] = {
            "n_samples_used": len(per_sample_curves[bt]),
            "excluded_samples": excluded[bt],
            "min_percent_change": float(np.min(mean)),
            "layer_of_min": int(np.argmin(mean)),
            "max_percent_change": float(np.max(mean)),
            "layer_of_max": int(np.argmax(mean)),
            "mean_over_all_layers": float(np.mean(mean)),
        }
    summary_path = os.path.join(args.out_dir, "brca_information_flow_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved {summary_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()