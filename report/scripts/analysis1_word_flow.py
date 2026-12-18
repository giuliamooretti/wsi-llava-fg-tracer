"""
Plots a few high-flow and low-flow words/fragments on image-to-last, the
direct channel from the WSI to the generated token and the one with the larger
sequence-level effect (image-to-text stays within [-0.70%, 0.68%]; see report
Sections 4.1 and 4.2).

Reuses the per-token Delta / word-aggregation logic from word_analysis_brca.py
and plot_figures.py's make_word_histogram.

Produces Figure 7 (word_flow_per_layer). When a token is only part of a word,
the label shows its most common whole word in the 23 reports, token in bold.

Usage (from report/):
    python scripts/analysis1_word_flow.py --answer_path <dir with the 23 result JSONs> --gt_path brca_reports_min.json --out_dir ./fig
"""
import argparse
import glob
import json
import os
from collections import Counter

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from plot_figures import bold_token, split_words

EPS = 1e-15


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


def aggregate_by_word(samples, reports, min_count=3):
    agg = {}
    parts_seen = {}
    for sample_id, data in samples.items():
        full_attn = data["full_attention"]
        n_tokens = len(full_attn)
        parts = split_words([w for w, _ in full_attn], reports[sample_id])
        for idx in range(n_tokens):
            word_raw, p1 = full_attn[idx]
            word = word_raw.strip().lower()
            if not word:
                continue
            _, probs = data["image_to_last"][idx]
            if not np.isfinite(probs).all():
                continue
            d = _delta(probs, p1 + EPS)
            parts_seen.setdefault(word, Counter())[tuple(x.lower() for x in parts[idx])] += 1
            if word not in agg:
                agg[word] = {"sum": np.array(d), "count": 1}
            else:
                agg[word]["sum"] = agg[word]["sum"] + np.array(d)
                agg[word]["count"] += 1

    rows = []
    for word, d in agg.items():
        if d["count"] < min_count:
            continue
        mean_curve = d["sum"] / d["count"]
        rows.append({"word": word, "parts": parts_seen[word].most_common(1)[0][0], "count": d["count"], "min": float(np.min(mean_curve)), "mean": float(np.mean(mean_curve)), "curve": mean_curve.tolist()})
    rows.sort(key=lambda r: r["min"])
    return rows


def make_layer_curve_figure(high_flow, low_flow, out_dir, n_curves=3):
    fig, ax = plt.subplots(figsize=(8, 5))
    n_layers = len(high_flow[0]["curve"])
    layers = np.arange(n_layers)
    for r in high_flow[:n_curves]:
        ax.plot(layers, r["curve"], label=f"{bold_token(r['parts'])} (high flow)", linewidth=2)
    for r in low_flow[:n_curves]:
        ax.plot(layers, r["curve"], label=f"{bold_token(r['parts'])} (low flow)", linewidth=2, linestyle="--")
    ax.axhline(0, color="black", linewidth=0.6)
    ax.set_xlabel("Layer")
    ax.set_ylabel("WSI ↛ Last $\\Delta$ (%)")
    ax.set_title("$\\Delta$ per layer for high- and low-flow words")
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "word_flow_per_layer.pdf"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(out_dir, "word_flow_per_layer.png"), dpi=150, bbox_inches="tight")
    print(f"Saved {os.path.join(out_dir, 'word_flow_per_layer.pdf')}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--answer_path", type=str, required=True)
    parser.add_argument("--gt_path", type=str, default="brca_reports_min.json", help="brca_reports_min.json (id, report)")
    parser.add_argument("--out_dir", type=str, default="./fig")
    parser.add_argument("--min_count", type=int, default=3)
    parser.add_argument("--n_each", type=int, default=6, help="How many high-flow and low-flow words to list (the first 3 of each are plotted)")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    samples = load_all_samples(args.answer_path)
    print(f"Loaded {len(samples)} samples")
    with open(args.gt_path, "r", encoding="utf-8") as f:
        reports = {row["id"]: row["report"] for row in json.load(f)}
    rows = aggregate_by_word(samples, reports, min_count=args.min_count)
    print(f"{len(rows)} distinct words/fragments with count >= {args.min_count}")

    high_flow = rows[:args.n_each]                                   # most negative min-Delta
    low_flow = sorted(rows, key=lambda r: abs(r["mean"]))[:args.n_each]  # closest to 0 mean-Delta

    print("\nHigh-flow words:")
    for r in high_flow:
        print(f"  {'|'.join(r['parts']):<22} count={r['count']:>3} min={r['min']:.2f} mean={r['mean']:.2f}")
    print("\nLow-flow words:")
    for r in low_flow:
        print(f"  {'|'.join(r['parts']):<22} count={r['count']:>3} min={r['min']:.2f} mean={r['mean']:.2f}")

    make_layer_curve_figure(high_flow, low_flow, args.out_dir)


if __name__ == "__main__":
    main()
