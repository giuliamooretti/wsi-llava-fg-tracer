"""
Ablation over the layer-window size k. FG-TRACER's own ablation covers k in
{3,5,7,9,11,15}; the main results use only k=9. Reruns the 23 samples at
k=3 and k=15 and checks whether the two headline findings are robust to
this choice:
  (1) layer-level: does the text-to-last channel still dominate, and does
      the small-but-real image-to-last effect still show the same shape?
  (2) word-level: do the same words still show high/low WSI reliance,
      regardless of window size?

Reuses the Delta formula and aggregation from plot_figures.py and
analysis1_word_flow.py, repeated across three answer_path directories.

Produces Figure 14 (k_ablation_layer_flow_all: all four channels, used in the
report), its two-channel version k_ablation_layer_flow (text-to-last and
image-to-last only, used in the presentation), and Figure 15
(k_ablation_word_ranking).

Usage (from report/):
    python scripts/analysis6_k_ablation.py --k3_path <k=3 results dir> --k9_path <k=9 results dir> --k15_path <k=15 results dir> --out_dir ./fig
"""
import argparse
import glob
import json
import os

import numpy as np
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EPS = 1e-15
BLOCK_TYPES = ["last_to_last", "image_to_last", "question_to_last", "image_to_question"]
CURVE_LABELS = {
    "last_to_last": "Last ↛ Last",
    "image_to_last": "WSI ↛ Last",
    "question_to_last": "Text ↛ Last",
    "image_to_question": "WSI ↛ Text",
}
K_COLORS = {3: "#9467bd", 9: "#ff7f0e", 15: "#2ca02c"}


def _delta(p2_values, p1):
    return [((p - p1) / p1) * 100 for p in p2_values]


def load_all_samples(answer_path):
    paths = sorted(glob.glob(os.path.join(answer_path, "*.json")))
    samples = {}
    for path in paths:
        sample_id = os.path.splitext(os.path.basename(path))[0]
        with open(path, "r", encoding="utf-8") as f:
            samples[sample_id] = json.load(f)
    return samples


def compute_sample_curves(sample_probs):
    n_tokens = len(sample_probs["full_attention"])
    p1 = 1.0
    for _, prob in sample_probs["full_attention"]:
        p1 = p1 * (prob ** (1 / n_tokens))
    p1 = p1 + EPS
    curves = {}
    for block_type in BLOCK_TYPES:
        if not all(np.isfinite(probs).all() for _, probs in sample_probs[block_type]):
            continue
        n_layers = len(sample_probs[block_type][0][1])
        p2 = [1.0] * n_layers
        for _, probs in sample_probs[block_type]:
            p2 = [(a * (b ** (1 / n_tokens))) for a, b in zip(p2, probs)]
        curves[block_type] = _delta(p2, p1)
    return curves


def mean_curves_for_k(samples):
    per_bt = {bt: [] for bt in BLOCK_TYPES}
    for sample_id, data in samples.items():
        curves = compute_sample_curves(data)
        for bt, curve in curves.items():
            per_bt[bt].append(curve)
    return {bt: np.mean(np.array(v), axis=0) for bt, v in per_bt.items() if v}


def aggregate_by_word(samples, min_count=3, channel="image_to_last"):
    agg = {}
    for sample_id, data in samples.items():
        full_attn = data["full_attention"]
        n_tokens = len(full_attn)
        for idx in range(n_tokens):
            word_raw, p1 = full_attn[idx]
            word = word_raw.strip().lower()
            if not word:
                continue
            _, probs = data[channel][idx]
            if not np.isfinite(probs).all():
                continue
            d = _delta(probs, p1 + EPS)
            if word not in agg:
                agg[word] = {"sum": np.array(d), "count": 1}
            else:
                agg[word]["sum"] = agg[word]["sum"] + np.array(d)
                agg[word]["count"] += 1
    out = {}
    for word, d in agg.items():
        if d["count"] < min_count:
            continue
        mean_curve = d["sum"] / d["count"]
        out[word] = float(np.min(mean_curve))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--k3_path", type=str, required=True)
    parser.add_argument("--k9_path", type=str, required=True)
    parser.add_argument("--k15_path", type=str, required=True)
    parser.add_argument("--out_dir", type=str, default="./fig")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    paths = {3: args.k3_path, 9: args.k9_path, 15: args.k15_path}
    samples_by_k = {k: load_all_samples(p) for k, p in paths.items()}
    for k, s in samples_by_k.items():
        print(f"k={k}: loaded {len(s)} samples")

    # --- (1) layer-level mean curves per k ---
    mean_curves_by_k = {k: mean_curves_for_k(s) for k, s in samples_by_k.items()}

    print("\nMean Delta across all 32 layers, per block type and k:")
    summary = {"layer_level": {}, "word_level": {}}
    for bt in BLOCK_TYPES:
        summary["layer_level"][bt] = {}
        line = f"  {bt:20s}"
        for k in (3, 9, 15):
            curve = mean_curves_by_k[k].get(bt)
            if curve is None:
                line += f"  k={k}: N/A"
                continue
            m = float(np.mean(curve))
            summary["layer_level"][bt][str(k)] = m
            line += f"  k={k}: {m:7.2f}%"
        print(line)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, bt in zip(axes, ["question_to_last", "image_to_last"]):
        for k in (3, 9, 15):
            curve = mean_curves_by_k[k].get(bt)
            if curve is None:
                continue
            ax.plot(np.arange(len(curve)), curve, color=K_COLORS[k], label=f"k={k}", linewidth=2)
        ax.axhline(0, color="black", linewidth=0.6)
        ax.set_xlabel("Layer")
        ax.set_ylabel(f"{CURVE_LABELS[bt]} $\\Delta$ (%)")
        ax.set_title(CURVE_LABELS[bt])
        ax.grid(True, alpha=0.3)
        ax.legend(frameon=False)
    fig.suptitle("Mean $\\Delta$ per layer for different window sizes $k$")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "k_ablation_layer_flow.pdf"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(args.out_dir, "k_ablation_layer_flow.png"), dpi=150, bbox_inches="tight")
    print(f"\nSaved {os.path.join(args.out_dir, 'k_ablation_layer_flow.pdf')}")

    # Same comparison for all four channels (report version; the two-panel
    # figure above, with the two channels behind the main findings, is the
    # one used in the presentation). Panel order as in Figure 4.
    fig_all, axes_all = plt.subplots(2, 2, figsize=(11, 8.4))
    for ax, bt in zip(axes_all.flat, BLOCK_TYPES):
        for k in (3, 9, 15):
            curve = mean_curves_by_k[k].get(bt)
            if curve is None:
                continue
            ax.plot(np.arange(len(curve)), curve, color=K_COLORS[k], label=f"k={k}", linewidth=2)
        ax.axhline(0, color="black", linewidth=0.6)
        ax.set_title(CURVE_LABELS[bt])
        ax.grid(True, alpha=0.3)
        ax.legend(frameon=False)
    for ax in axes_all[-1]:
        ax.set_xlabel("Layer")
    for ax in axes_all[:, 0]:
        ax.set_ylabel("Mean $\\Delta$ (%)")
    fig_all.suptitle("Mean $\\Delta$ per layer for different window sizes $k$")
    fig_all.tight_layout()
    fig_all.savefig(os.path.join(args.out_dir, "k_ablation_layer_flow_all.pdf"), dpi=300, bbox_inches="tight")
    fig_all.savefig(os.path.join(args.out_dir, "k_ablation_layer_flow_all.png"), dpi=150, bbox_inches="tight")
    print(f"Saved {os.path.join(args.out_dir, 'k_ablation_layer_flow_all.pdf')}")

    # --- (2) word-level ranking stability across k ---
    word_min_by_k = {k: aggregate_by_word(s) for k, s in samples_by_k.items()}
    common_words = set(word_min_by_k[3]) & set(word_min_by_k[9]) & set(word_min_by_k[15])
    print(f"\n{len(common_words)} words/fragments with count >= 3 in all three k values")

    words_sorted = sorted(common_words)
    v9 = [word_min_by_k[9][w] for w in words_sorted]
    v3 = [word_min_by_k[3][w] for w in words_sorted]
    v15 = [word_min_by_k[15][w] for w in words_sorted]
    rho_3_9, p_3_9 = spearmanr(v3, v9)
    rho_9_15, p_9_15 = spearmanr(v9, v15)
    print(f"Spearman(k=3 word ranking, k=9 word ranking) = {rho_3_9:.3f} (p={p_3_9:.2e})")
    # Section 4.2: same ranking on image-to-text, the channel FG-TRACER uses for words
    i2t = aggregate_by_word(samples_by_k[9], channel="image_to_question")
    print(f"Spearman(image-to-last, image-to-text word ranking, k=9) = {spearmanr(v9, [i2t[w] for w in words_sorted])[0]:.3f}")
    print("  most image-to-text dependent:", [(w, round(i2t[w], 2)) for w in sorted(words_sorted, key=i2t.get)[:5]])
    print(f"Spearman(k=9 word ranking, k=15 word ranking) = {rho_9_15:.3f} (p={p_9_15:.2e})")
    summary["word_level"] = {
        "n_common_words": len(common_words),
        "spearman_k3_vs_k9": {"rho": float(rho_3_9), "p": float(p_3_9)},
        "spearman_k9_vs_k15": {"rho": float(rho_9_15), "p": float(p_9_15)},
    }

    fig2, (axa, axb) = plt.subplots(1, 2, figsize=(10, 4.5))
    axa.scatter(v9, v3, alpha=0.6, s=20, color="#9467bd")
    axa.set_xlabel("Min $\\Delta$ at k=9 (%)")
    axa.set_ylabel("Min $\\Delta$ at k=3 (%)")
    axa.set_title(f"Spearman $\\rho$ = {rho_3_9:.2f}")
    axa.grid(True, alpha=0.3)
    axb.scatter(v9, v15, alpha=0.6, s=20, color="#2ca02c")
    axb.set_xlabel("Min $\\Delta$ at k=9 (%)")
    axb.set_ylabel("Min $\\Delta$ at k=15 (%)")
    axb.set_title(f"Spearman $\\rho$ = {rho_9_15:.2f}")
    axb.grid(True, alpha=0.3)
    fig2.suptitle(f"WSI ↛ Last $\\Delta$ per word, k=9 vs. k=3 and k=15 ({len(common_words)} words/fragments)")
    fig2.tight_layout()
    fig2.savefig(os.path.join(args.out_dir, "k_ablation_word_ranking.pdf"), dpi=300, bbox_inches="tight")
    fig2.savefig(os.path.join(args.out_dir, "k_ablation_word_ranking.png"), dpi=150, bbox_inches="tight")
    print(f"Saved {os.path.join(args.out_dir, 'k_ablation_word_ranking.pdf')}")

    out_json = os.path.join(args.out_dir, "..", "analysis6_k_ablation.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved {out_json}")


if __name__ == "__main__":
    main()
