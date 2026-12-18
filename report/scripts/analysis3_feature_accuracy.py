"""
Per-report diagnostic-feature accuracy, checked against WSI-to-last flow: do
reports with higher WSI flow also get more diagnostic features right?

For each report, over the 6 features (diagnosis, grade,
vascular_lymphovascular_invasion, nuclear_pleomorphism, mitotic_activity,
glandular_tubular_formation), count only features where
gt_features[f]["label"] != -1 (the ground-truth report describes that
feature). A feature is correct if pred_features[f]["label"] ==
gt_features[f]["label"]; a feature the ground truth describes but the
prediction didn't extract (pred label null/not_extracted) counts as an error.

Produces Figure 10 (feature_accuracy_by_group) and Figure 11
(feature_accuracy_scatter).

Usage (from report/):
    python scripts/analysis3_feature_accuracy.py --answer_path <dir with the 23 result JSONs> --features_path brca_features_min.json --out_dir ./fig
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
GROUP_NAMES = {"high_flow": "high flow", "medium_flow": "medium flow", "low_flow": "low flow"}
FEATURES = [
    "diagnosis",
    "grade",
    "vascular_lymphovascular_invasion",
    "nuclear_pleomorphism",
    "mitotic_activity",
    "glandular_tubular_formation",
]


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


def feature_accuracy(gt_features, pred_features):
    n_total, n_correct = 0, 0
    per_feature_correct = {}
    for feat in FEATURES:
        gt = gt_features.get(feat, {})
        if gt.get("label", -1) == -1:
            continue
        n_total += 1
        pred = pred_features.get(feat, {})
        correct = pred.get("label") == gt["label"]
        n_correct += int(correct)
        per_feature_correct[feat] = correct
    if n_total == 0:
        return None, 0, per_feature_correct
    return n_correct / n_total, n_total, per_feature_correct


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--answer_path", type=str, required=True)
    parser.add_argument("--features_path", type=str, required=True, help="brca_features_min.json (id, gt_features, pred_features)")
    parser.add_argument("--out_dir", type=str, default="./fig")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    samples = load_all_samples(args.answer_path)
    with open(args.features_path, "r", encoding="utf-8") as f:
        feature_rows = json.load(f)
    features_by_id = {row["id"]: row for row in feature_rows}

    rows = []
    feature_tally = {feat: {"n": 0, "correct": 0} for feat in FEATURES}
    skipped_no_features = []
    for sample_id, data in samples.items():
        mean_delta = image_to_last_sample_mean(data)
        if mean_delta is None or sample_id not in features_by_id:
            continue
        row = features_by_id[sample_id]
        acc, n_total, per_feature_correct = feature_accuracy(row["gt_features"], row["pred_features"])
        if acc is None:
            skipped_no_features.append(sample_id)
            continue
        for feat, correct in per_feature_correct.items():
            feature_tally[feat]["n"] += 1
            feature_tally[feat]["correct"] += int(correct)
        rows.append({"id": sample_id, "mean_delta": mean_delta, "accuracy": acc, "n_features": n_total})

    rows.sort(key=lambda r: r["mean_delta"])  # most negative (highest flow) first
    n = len(rows)
    third = n // 3
    groups = {
        "high_flow": rows[:third],
        "medium_flow": rows[third:2 * third],
        "low_flow": rows[2 * third:],
    }

    print(f"n={n} reports with >=1 gt feature (skipped {len(skipped_no_features)}: {skipped_no_features})\n")
    summary = {}
    for g_name, g_rows in groups.items():
        accs = [r["accuracy"] for r in g_rows]
        summary[g_name] = {
            "n": len(g_rows),
            "mean_delta_avg": float(np.mean([r["mean_delta"] for r in g_rows])),
            "accuracy_avg": float(np.mean(accs)),
            "ids": [r["id"][:30] for r in g_rows],
        }
        print(f"{g_name:12s} n={len(g_rows):2d}  accuracy_avg={np.mean(accs):.4f}")
        for r in g_rows:
            print(f"    {r['id'][:40]:40s} delta={r['mean_delta']:7.3f}  accuracy={r['accuracy']:.3f}  n_features={r['n_features']}")

    print("\nPer-feature accuracy (across all reports, feature-level):")
    for feat in FEATURES:
        t = feature_tally[feat]
        if t["n"] == 0:
            continue
        print(f"  {feat:35s} {t['correct']:2d}/{t['n']:2d} = {t['correct'] / t['n']:.3f}")

    all_deltas = [r["mean_delta"] for r in rows]
    all_accs = [r["accuracy"] for r in rows]
    rho, pval = spearmanr(all_deltas, all_accs)
    print(f"\nSpearman correlation (flow vs. feature accuracy, n={n} individual reports): "
          f"rho={rho:.3f}, p={pval:.4f}")
    summary["spearman"] = {"rho": float(rho), "p": float(pval), "n": n}

    out_json = os.path.join(args.out_dir, "..", "analysis3_feature_accuracy.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved {out_json}")

    fig, ax = plt.subplots(figsize=(6, 4.5))
    g_names = list(groups.keys())
    colors = ["#ff7f0e", "#2ca02c", "#1f77b4"]
    ax.bar([GROUP_NAMES[g] for g in g_names], [summary[g]["accuracy_avg"] for g in g_names], color=colors)
    ax.set_ylabel("Mean diagnostic-feature accuracy")
    ax.set_title("Diagnostic-feature accuracy by flow group")
    ax.set_ylim(0, 1.05)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "feature_accuracy_by_group.pdf"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(args.out_dir, "feature_accuracy_by_group.png"), dpi=150, bbox_inches="tight")
    print(f"Saved {os.path.join(args.out_dir, 'feature_accuracy_by_group.pdf')}")

    group_of = {}
    for g_name, g_rows in groups.items():
        for r in g_rows:
            group_of[r["id"]] = g_name
    color_of = {"high_flow": "#ff7f0e", "medium_flow": "#2ca02c", "low_flow": "#1f77b4"}

    fig2, ax2 = plt.subplots(figsize=(6, 4.8))
    for r in rows:
        c = color_of[group_of[r["id"]]]
        ax2.scatter(r["mean_delta"], r["accuracy"], color=c, s=40)
    ax2.set_xlabel("WSI ↛ Last $\\Delta$, mean over layers (%)")
    ax2.set_ylabel("Diagnostic-feature accuracy")
    ax2.set_title("Diagnostic-feature accuracy per report")
    ax2.grid(True, alpha=0.3)
    ax2.annotate(f"Spearman $\\rho$={rho:.2f}, $p$={pval:.2f}", xy=(0.97, 0.03), xycoords="axes fraction", ha="right", fontsize=9)
    handles = [plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=color_of[g], markersize=8, label=GROUP_NAMES[g]) for g in groups]
    fig2.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.08))
    fig2.tight_layout()
    fig2.savefig(os.path.join(args.out_dir, "feature_accuracy_scatter.pdf"), dpi=300, bbox_inches="tight")
    fig2.savefig(os.path.join(args.out_dir, "feature_accuracy_scatter.png"), dpi=150, bbox_inches="tight")
    print(f"Saved {os.path.join(args.out_dir, 'feature_accuracy_scatter.pdf')}")


if __name__ == "__main__":
    main()
