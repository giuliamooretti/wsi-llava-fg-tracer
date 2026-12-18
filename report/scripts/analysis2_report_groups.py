"""
Splits the 23 reports into three groups by image-to-last flow (high/medium/
low) and checks whether low-flow reports follow the shared template more
closely than high-flow ones. Token count is reported alongside, to rule out
a length confound.

Template adherence, for each report, is its average pairwise word-set
Jaccard similarity against the other 22 reports' `report` text (lowercased,
whitespace-tokenized, punctuation stripped): no hand-picked "template
phrases".

As a second measure, each report is also scored with sentence BLEU-4, so that
word order and repeated phrases count and not only the shared vocabulary. BLEU
is computed against all the other 22 reports at once, as multiple references
(as in Self-BLEU), not against one report at a time and then averaged: in a
pairwise comparison the brevity penalty and the n-gram precision depend on how
different the two lengths are (reports range from 65 to 115 words), while with
multiple references the brevity penalty uses the closest reference length.
BLEU is only printed: figures and JSON use Jaccard.

Produces Figure 8 (template_adherence_by_group) and Figure 9
(template_adherence_scatter).

Usage (from report/):
    python scripts/analysis2_report_groups.py --answer_path <dir with the 23 result JSONs> --gt_path brca_reports_min.json --out_dir ./fig
"""
import argparse
import glob
import json
import os
import re
from collections import Counter

import numpy as np
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EPS = 1e-15
GROUP_NAMES = {"high_flow": "high flow", "medium_flow": "medium flow", "low_flow": "low flow"}
WORD_RE = re.compile(r"[a-z]+")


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


def image_to_last_sample_mean(data):
    n_tokens = len(data["full_attention"])
    p1 = 1.0
    for _, prob in data["full_attention"]:
        p1 = p1 * (prob ** (1 / n_tokens))
    p1 = p1 + EPS
    probs_list = data["image_to_last"]
    n_layers = len(probs_list[0][1])
    if not all(np.isfinite(probs).all() for _, probs in probs_list):
        return None
    p2 = [1.0] * n_layers
    for _, probs in probs_list:
        p2 = [(a * (b ** (1 / n_tokens))) for a, b in zip(p2, probs)]
    curve = _delta(p2, p1)
    return float(np.mean(curve))


def word_set(text):
    return set(WORD_RE.findall(text.lower()))


def jaccard(a, b):
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def bleu4(hyp, refs):
    """Sentence BLEU-4 of one word list against several reference word lists:
    n-gram counts clipped by their maximum count in any reference, brevity
    penalty from the reference length closest to the hypothesis (the shorter
    one on ties), add-one smoothing for n > 1. Same values as nltk's
    sentence_bleu with SmoothingFunction().method2."""
    log_precisions = []
    for n in range(1, 5):
        h = Counter(zip(*(hyp[i:] for i in range(n))))
        r = Counter()
        for ref in refs:
            r |= Counter(zip(*(ref[i:] for i in range(n))))
        add = 0 if n == 1 else 1
        matches, total = sum((h & r).values()) + add, sum(h.values()) + add
        if matches == 0:
            return 0.0
        log_precisions.append(np.log(matches / total))
    closest = min((abs(len(ref) - len(hyp)), len(ref)) for ref in refs)[1]
    brevity = min(1.0, np.exp(1 - closest / len(hyp)))
    return float(brevity * np.exp(np.mean(log_precisions)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--answer_path", type=str, required=True)
    parser.add_argument("--gt_path", type=str, required=True, help="brca_reports_min.json (id, report, gt_report)")
    parser.add_argument("--out_dir", type=str, default="./fig")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    samples = load_all_samples(args.answer_path)
    with open(args.gt_path, "r", encoding="utf-8") as f:
        gt_rows = json.load(f)
    report_text = {row["id"]: row["report"] for row in gt_rows}

    word_sets = {sid: word_set(text) for sid, text in report_text.items()}

    word_lists = {sid: WORD_RE.findall(text.lower()) for sid, text in report_text.items()}

    rows = []
    for sample_id, data in samples.items():
        mean_delta = image_to_last_sample_mean(data)
        if mean_delta is None:
            continue
        n_tokens = len(data["full_attention"])
        if sample_id not in word_sets:
            continue
        others = [jaccard(word_sets[sample_id], word_sets[other_id]) for other_id in word_sets if other_id != sample_id]
        template_score = float(np.mean(others))
        rows.append({"id": sample_id, "mean_delta": mean_delta, "n_tokens": n_tokens, "template_score": template_score,
                     "bleu_score": bleu4(word_lists[sample_id], [word_lists[o] for o in word_lists if o != sample_id])})

    rows.sort(key=lambda r: r["mean_delta"])  # most negative (highest flow) first
    n = len(rows)
    third = n // 3
    groups = {
        "high_flow": rows[:third],
        "medium_flow": rows[third:2 * third],
        "low_flow": rows[2 * third:],
    }

    print(f"n={n} reports, groups of {third}/{third}/{n - 2 * third}\n")
    summary = {}
    for g_name, g_rows in groups.items():
        mean_deltas = [r["mean_delta"] for r in g_rows]
        n_tokens_list = [r["n_tokens"] for r in g_rows]
        template_scores = [r["template_score"] for r in g_rows]
        summary[g_name] = {
            "n": len(g_rows),
            "mean_delta_avg": float(np.mean(mean_deltas)),
            "n_tokens_avg": float(np.mean(n_tokens_list)),
            "template_score_avg": float(np.mean(template_scores)),
            "ids": [r["id"][:30] for r in g_rows],
        }
        print(f"{g_name:12s} n={len(g_rows):2d}  mean_delta_avg={np.mean(mean_deltas):7.3f}  "
              f"n_tokens_avg={np.mean(n_tokens_list):6.1f}  template_score_avg={np.mean(template_scores):.4f}")
        for r in g_rows:
            print(f"    {r['id'][:40]:40s} delta={r['mean_delta']:7.3f}  n_tokens={r['n_tokens']:4d}  template={r['template_score']:.4f}")

    all_deltas = [r["mean_delta"] for r in rows]
    all_templates = [r["template_score"] for r in rows]
    rho, pval = spearmanr(all_deltas, all_templates)
    print(f"\nSpearman correlation (flow vs. template adherence, n={n} individual reports): "
          f"rho={rho:.3f}, p={pval:.4f}")
    summary["spearman"] = {"rho": float(rho), "p": float(pval), "n": n}

    print("\nSame check with multi-reference BLEU-4 (other 22 reports as references) instead of Jaccard:")
    for g_name, g_rows in groups.items():
        print(f"{g_name:12s} bleu_score_avg={np.mean([r['bleu_score'] for r in g_rows]):.4f}")
    rho_bleu, p_bleu = spearmanr(all_deltas, [r["bleu_score"] for r in rows])
    print(f"Spearman correlation (flow vs. BLEU-4 adherence, n={n}): rho={rho_bleu:.3f}, p={p_bleu:.4f}")

    out_json = os.path.join(args.out_dir, "..", "analysis2_report_groups.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved {out_json}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    g_names = list(groups.keys())
    colors = ["#ff7f0e", "#2ca02c", "#1f77b4"]

    ax1.bar([GROUP_NAMES[g] for g in g_names], [summary[g]["template_score_avg"] for g in g_names], color=colors)
    ax1.set_ylabel("Template adherence (mean Jaccard)")
    ax1.set_title("Template adherence")

    ax2.bar([GROUP_NAMES[g] for g in g_names], [summary[g]["n_tokens_avg"] for g in g_names], color=colors)
    ax2.set_ylabel("Mean report length (tokens)")
    ax2.set_title("Report length")

    fig.suptitle("23 reports in three groups by WSI ↛ Last flow")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "template_adherence_by_group.pdf"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(args.out_dir, "template_adherence_by_group.png"), dpi=150, bbox_inches="tight")
    print(f"Saved {os.path.join(args.out_dir, 'template_adherence_by_group.pdf')}")

    group_of = {}
    for g_name, g_rows in groups.items():
        for r in g_rows:
            group_of[r["id"]] = g_name
    color_of = {"high_flow": "#ff7f0e", "medium_flow": "#2ca02c", "low_flow": "#1f77b4"}

    fig2, (ax3, ax4) = plt.subplots(1, 2, figsize=(11, 4.8))
    for r in rows:
        c = color_of[group_of[r["id"]]]
        ax3.scatter(r["mean_delta"], r["template_score"], color=c, s=40)
        ax4.scatter(r["mean_delta"], r["n_tokens"], color=c, s=40)
    ax3.set_xlabel("WSI ↛ Last $\\Delta$, mean over layers (%)")
    ax3.set_ylabel("Template adherence (mean Jaccard)")
    ax3.set_title("Template adherence per report")
    ax3.grid(True, alpha=0.3)
    ax3.annotate(f"Spearman $\\rho$={rho:.2f}, $p$={pval:.2f}", xy=(0.03, 0.03), xycoords="axes fraction", fontsize=9)
    ax4.set_xlabel("WSI ↛ Last $\\Delta$, mean over layers (%)")
    ax4.set_ylabel("Report length (tokens)")
    ax4.set_title("Length per report")
    ax4.grid(True, alpha=0.3)
    rho_len, p_len = spearmanr(all_deltas, [r["n_tokens"] for r in rows])
    print(f"Spearman correlation (flow vs. report length, n={n}): rho={rho_len:.3f}, p={p_len:.4f}")
    ax4.annotate(f"Spearman $\\rho$={rho_len:.2f}, $p$={p_len:.2f}", xy=(0.03, 0.03), xycoords="axes fraction", fontsize=9)
    handles = [plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=color_of[g], markersize=8, label=GROUP_NAMES[g]) for g in groups]
    fig2.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig2.tight_layout()
    fig2.savefig(os.path.join(args.out_dir, "template_adherence_scatter.pdf"), dpi=300, bbox_inches="tight")
    fig2.savefig(os.path.join(args.out_dir, "template_adherence_scatter.png"), dpi=150, bbox_inches="tight")
    print(f"Saved {os.path.join(args.out_dir, 'template_adherence_scatter.pdf')}")


if __name__ == "__main__":
    main()
