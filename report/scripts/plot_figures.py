"""
Builds the report's data figures from the 23-sample results in ../results/.
Reuses the exact same Delta formula as the cluster-side
plot_information_flow_brca.py / word_analysis_brca.py (no reimplementation of
the math): geometric-mean aggregation over tokens for the per-sample curves,
and the same per-token Delta for the single-report example.

Produces (figure numbers as in the report):
  - Figure 3, brca_information_flow_mean: panel (a) all four intervention
    types on the same scale, panel (b) zoom on the three small channels.
  - Figure 4, brca_information_flow_per_sample: one panel per intervention
    type, each on its own y-scale, individual samples behind the mean.
  - Figure 5, brca_word_delta_histogram: image-to-last Delta (min over
    layers) over every distinct word/fragment with count >= 3.
  - Figure 6, brca_token_spike_example: per-token image-to-last Delta across
    one full example report. When a token is only part of a word, the label
    shows the whole word with the token in bold.

Style is plain matplotlib defaults (3.10.8): do not change rcParams.

Usage (from report/):
    python scripts/plot_figures.py --answer_path <dir with the 23 result JSONs> --gt_path brca_reports_min.json --out_dir ./fig
"""
import argparse
import glob
import json
import os
import re

import numpy as np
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
COLORS = {
    "last_to_last": "#d62728",
    "image_to_last": "#ff7f0e",
    "question_to_last": "#2ca02c",
    "image_to_question": "#9467bd",
}


def _delta(p2_values, p1):
    """Relative change in answer probability, in percent (report Equation 2)."""
    return [((p - p1) / p1) * 100 for p in p2_values]


def compute_sample_curves(sample_probs, sample_id=None):
    """Per-sample Delta curve (one value per layer) for each block type.
    Mirrors plot_information_flow_brca.py's compute_sample_curves exactly.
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
                print(f"  WARNING: non-finite probability in '{sample_id}' / '{block_type}', excluded.")
            continue
        p2 = [1.0] * n_layers
        for _, probs in sample_probs[block_type]:
            p2 = [(a * (b ** (1 / n_tokens))) for a, b in zip(p2, probs)]
        curves[block_type] = _delta(p2, p1)
    return curves, bad_block_types


def normalize(s):
    return "".join(ch.lower() for ch in s if ch.isalnum())


def split_words(tokens, text):
    """(before, token, after) for each generated token, where before and after
    are the rest of the word it belongs to, e.g. ("", "ep", "ithelial") or
    ("infiltr", "ative", ""). Tokens carry no spaces, so word boundaries come
    from aligning them to the report text."""
    if normalize("".join(tokens)) != normalize(text):
        raise SystemExit("tokens and report text do not align")
    char_pos = [i for i, ch in enumerate(text) if ch.isalnum()]
    parts, pos = [], 0
    for token in tokens:
        n = len(normalize(token))
        if n == 0:
            parts.append(("", token.strip(), ""))
            continue
        start, end = char_pos[pos], char_pos[pos + n - 1] + 1
        pos += n
        before = re.search(r"[A-Za-z]*$", text[:start]).group()
        after = re.match(r"[A-Za-z]*", text[end:]).group()
        parts.append((before, text[start:end], after))
    return parts


def bold_token(part):
    """Plot label: the whole word with the token in bold, or plain text if the
    token already is a whole word."""
    before, token, after = part
    if not before and not after:
        return token
    return before + r"$\mathbf{" + token + "}$" + after


def load_all_samples(answer_path):
    paths = sorted(glob.glob(os.path.join(answer_path, "*.json")))
    samples = {}
    for path in paths:
        sample_id = os.path.splitext(os.path.basename(path))[0]
        with open(path, "r", encoding="utf-8") as f:
            samples[sample_id] = json.load(f)
    return samples


def make_flow_figure(samples, out_dir):
    per_sample_curves = {bt: [] for bt in BLOCK_TYPES}
    excluded = {bt: [] for bt in BLOCK_TYPES}
    for sample_id, sample_probs in samples.items():
        curves, _ = compute_sample_curves(sample_probs, sample_id=sample_id)
        for bt in BLOCK_TYPES:
            if bt in curves:
                per_sample_curves[bt].append(curves[bt])
            else:
                excluded[bt].append(sample_id)

    n_layers = len(per_sample_curves[BLOCK_TYPES[0]][0])
    layers = np.arange(n_layers)
    mean_curves = {bt: np.mean(per_sample_curves[bt], axis=0) for bt in BLOCK_TYPES}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    for bt in BLOCK_TYPES:
        ax1.plot(layers, mean_curves[bt], color=COLORS[bt], label=CURVE_LABELS[bt], linewidth=2.2)
    ax1.set_xlabel("Layer")
    ax1.set_ylabel("Mean $\\Delta$ (%)")
    ax1.set_title("(a) All four channels")
    ax1.grid(True, alpha=0.4)
    ax1.legend(frameon=False, fontsize=9)

    small_bts = ["image_to_last", "last_to_last", "image_to_question"]
    for bt in small_bts:
        for curve in per_sample_curves[bt]:  # not drawn (see Figure 4), they only set the y-range
            ax2.update_datalim(np.column_stack([layers, curve]))
        ax2.plot(layers, mean_curves[bt], color=COLORS[bt], label=CURVE_LABELS[bt], linewidth=2.4)
    ax2.axhline(0, color="black", linewidth=0.6)
    ax2.set_xlabel("Layer")
    ax2.set_title("(b) Zoom on the three small channels")
    ax2.grid(True, alpha=0.4)
    # legend in the same channel order as panel (a); drawing order is unchanged
    handles, labels = ax2.get_legend_handles_labels()
    order = [small_bts.index(bt) for bt in BLOCK_TYPES if bt in small_bts]
    ax2.legend([handles[i] for i in order], [labels[i] for i in order], frameon=False, fontsize=9, loc="upper right")

    n_text_to_last = len(per_sample_curves["question_to_last"])
    fig.suptitle(f"Mean $\\Delta$ per layer (k=9, {len(samples)} samples; {n_text_to_last} for Text ↛ Last)")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "brca_information_flow_mean.pdf"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(out_dir, "brca_information_flow_mean.png"), dpi=150, bbox_inches="tight")
    print(f"Saved {os.path.join(out_dir, 'brca_information_flow_mean.pdf')}")
    for bt in BLOCK_TYPES:
        if excluded[bt]:
            print(f"{bt}: excluded {excluded[bt]}")


def make_per_sample_figure(samples, out_dir):
    """Four-panel version of the cluster-side per-sample dispersion plot, fixed
    to use an independent y-scale per panel (the original shared one scale
    across all four, which made WSI-to-last/last-to-last/WSI-to-text look like
    flat lines near zero)."""
    per_sample_curves = {bt: [] for bt in BLOCK_TYPES}
    for sample_id, sample_probs in samples.items():
        curves, _ = compute_sample_curves(sample_probs, sample_id=sample_id)
        for bt in BLOCK_TYPES:
            if bt in curves:
                per_sample_curves[bt].append(curves[bt])

    n_layers = len(per_sample_curves[BLOCK_TYPES[0]][0])
    layers = np.arange(n_layers)
    mean_curves = {bt: np.mean(per_sample_curves[bt], axis=0) for bt in BLOCK_TYPES}

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for ax, bt in zip(axes.flat, BLOCK_TYPES):
        for curve in per_sample_curves[bt]:
            ax.plot(layers, curve, color=COLORS[bt], alpha=0.25, linewidth=1)
        ax.plot(layers, mean_curves[bt], color=COLORS[bt], linewidth=3, label="mean")
        ax.axhline(0, color="black", linewidth=0.5)
        ax.set_title(f"{CURVE_LABELS[bt]}  (n={len(per_sample_curves[bt])})")
        ax.grid(True, alpha=0.4)
    for ax in axes[-1]:
        ax.set_xlabel("Layer")
    for ax in axes[:, 0]:
        ax.set_ylabel("$\\Delta$ (%)")
    fig.suptitle("Individual samples (thin) and mean (bold), k=9")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "brca_information_flow_per_sample.pdf"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(out_dir, "brca_information_flow_per_sample.png"), dpi=150, bbox_inches="tight")
    print(f"Saved {os.path.join(out_dir, 'brca_information_flow_per_sample.pdf')}")


def make_word_histogram(samples, out_dir, min_count=3):
    """Distribution of image-to-last Delta (min over layers) over every word/
    fragment seen at least `min_count` times across all 23 reports. Reuses the
    exact per-token Delta and aggregation-by-decoded-string logic from
    word_analysis_brca.py."""
    agg = {}
    for sample_id, data in samples.items():
        full_attn = data["full_attention"]
        n_tokens = len(full_attn)
        for idx in range(n_tokens):
            word_raw, p1 = full_attn[idx]
            word = word_raw.strip().lower()
            if not word:
                continue
            _, probs = data["image_to_last"][idx]
            if not np.isfinite(probs).all():
                continue
            d = _delta(probs, p1 + EPS)
            if word not in agg:
                agg[word] = {"sum": np.array(d), "count": 1}
            else:
                agg[word]["sum"] = agg[word]["sum"] + np.array(d)
                agg[word]["count"] += 1

    mins = []
    for word, d in agg.items():
        if d["count"] < min_count:
            continue
        mean_curve = d["sum"] / d["count"]
        mins.append(float(np.min(mean_curve)))

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(mins, bins=30, color=COLORS["image_to_last"], edgecolor="white")
    ax.set_xlabel("WSI ↛ Last $\\Delta$, min over layers (%)")
    ax.set_ylabel("Number of words/fragments")
    ax.set_title(f"{len(mins)} words/fragments (count ≥ {min_count})")
    ax.axvline(0, color="black", linewidth=0.6)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "brca_word_delta_histogram.pdf"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(out_dir, "brca_word_delta_histogram.png"), dpi=150, bbox_inches="tight")
    print(f"Saved {os.path.join(out_dir, 'brca_word_delta_histogram.pdf')}")
    n_below_5 = sum(1 for v in mins if v < -5)
    n_below_20 = sum(1 for v in mins if v < -20)
    print(f"Words/fragments: {len(mins)} total, {n_below_5} below -5%, {n_below_20} below -20%")


def make_spike_figure(samples, reports, out_dir, example_id):
    if example_id not in samples:
        raise SystemExit(f"--example_id {example_id!r} not found. Available ids:\n" + "\n".join(samples.keys()))

    data = samples[example_id]
    full_attn = data["full_attention"]
    n_tokens = len(full_attn)
    words = []
    img_last_min_delta = []
    for idx in range(n_tokens):
        word_raw, p1 = full_attn[idx]
        _, probs = data["image_to_last"][idx]
        words.append(word_raw)
        if not np.isfinite(probs).all():
            img_last_min_delta.append(0.0)
            continue
        d = _delta(probs, p1 + EPS)
        img_last_min_delta.append(float(np.min(d)))

    parts = split_words(words, reports[example_id])

    fig, ax = plt.subplots(figsize=(13, 4.2))
    x = np.arange(n_tokens)
    ax.bar(x, img_last_min_delta, color=COLORS["image_to_last"], width=0.85)
    ax.axhline(0, color="black", linewidth=0.6)
    ax.set_xlabel("Token position")
    ax.set_ylabel("$\\Delta$, min over layers (%)")
    ax.set_title(f"WSI ↛ Last $\\Delta$ per token ({example_id.split('-01Z')[0].split('-02Z')[0].replace('Report_', '')})")
    ax.grid(True, axis="y", alpha=0.3)

    order = np.argsort(img_last_min_delta)
    annotated = 0
    for i in order:
        if img_last_min_delta[i] >= -8 or annotated >= 8:
            break
        ax.annotate(
            bold_token(parts[i]),
            (i, img_last_min_delta[i]),
            textcoords="offset points", xytext=(0, -12), ha="center",
            fontsize=8,
        )
        annotated += 1
    # leave room below the deepest bar so its label stays inside the axes
    y_lo, y_hi = ax.get_ylim()
    y_min = min(img_last_min_delta)
    ax.set_ylim(min(y_lo, y_min - 0.12 * (y_hi - y_min)), y_hi)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "brca_token_spike_example.pdf"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(out_dir, "brca_token_spike_example.png"), dpi=150, bbox_inches="tight")
    print(f"Saved {os.path.join(out_dir, 'brca_token_spike_example.pdf')}")
    print(f"Example: {example_id}, {n_tokens} tokens, min delta {min(img_last_min_delta):.1f} at word {words[int(np.argmin(img_last_min_delta))]!r}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--answer_path", type=str, required=True, help="Directory with the 23 per-sample result JSONs (results/report_brca_main_k9_20261115/ in the synced repo)")
    parser.add_argument("--gt_path", type=str, default="brca_reports_min.json", help="brca_reports_min.json (id, report)")
    parser.add_argument("--out_dir", type=str, default="./fig", help="Where to save the figures (default: ./fig, i.e. report/fig/ when run from report/)")
    parser.add_argument("--example_id", type=str, default="Report_TCGA-AR-A1AL-01Z-00-DX1.0970370F-6D4B-449A-AF33-76355DD99F91-1_1", help="Sample id to use for the per-token spike figure")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    samples = load_all_samples(args.answer_path)
    print(f"Loaded {len(samples)} samples from {args.answer_path}")

    with open(args.gt_path, "r", encoding="utf-8") as f:
        reports = {row["id"]: row["report"] for row in json.load(f)}

    make_flow_figure(samples, args.out_dir)
    make_per_sample_figure(samples, args.out_dir)
    make_spike_figure(samples, reports, args.out_dir, args.example_id)
    make_word_histogram(samples, args.out_dir)


if __name__ == "__main__":
    main()
