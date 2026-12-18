"""
Does a wrong diagnostic feature correspond to low WSI reliance at the tokens
that state it?

Per-token decoding loses word boundaries ("Sub-word fragments" in the
report's Limitations), so token text cannot be matched to a feature's
`evidence` string by naive word splitting. Concatenating every token's
alphanumeric-only, lowercased characters, in order, reproduces the full
report text's alphanumeric-only, lowercased characters exactly, for all 23
samples, which gives an exact, if coarse, character-level alignment: find
the `evidence` substring in the report text, convert its character span to
this normalized coordinate system, and take every token whose own span
overlaps it.

A `pred_features[feature]["evidence"]` string sometimes joins two
non-adjacent report fragments with "...", so it is split on that marker
first and each piece is located independently; a piece that cannot be found
verbatim (paraphrased evidence, rare) is skipped and counted, not silently
ignored.

Produces Figure 12 (evidence_delta_by_correctness) and Figure 13
(evidence_overlay_example).

Usage (from report/):
    python scripts/analysis4_feature_overlay.py --answer_path <dir with the 23 result JSONs> --gt_path brca_reports_min.json --features_path brca_features_min.json --out_dir ./fig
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
FEATURES = [
    "diagnosis",
    "grade",
    "vascular_lymphovascular_invasion",
    "nuclear_pleomorphism",
    "mitotic_activity",
    "glandular_tubular_formation",
]
COLOR_CORRECT = "#2ca02c"
COLOR_WRONG = "#d62728"
COLOR_DELTA = "#1f77b4"


def _delta(p2_values, p1):
    return [((p - p1) / p1) * 100 for p in p2_values]


def normalize(s):
    return "".join(ch.lower() for ch in s if ch.isalnum())


def load_all_samples(answer_path):
    paths = sorted(glob.glob(os.path.join(answer_path, "*.json")))
    samples = {}
    for path in paths:
        sample_id = os.path.splitext(os.path.basename(path))[0]
        with open(path, "r", encoding="utf-8") as f:
            samples[sample_id] = json.load(f)
    return samples


def per_token_delta(data):
    full_attn = data["full_attention"]
    deltas = []
    for idx in range(len(full_attn)):
        _, p1 = full_attn[idx]
        _, probs = data["image_to_last"][idx]
        if not np.isfinite(probs).all():
            deltas.append(0.0)
            continue
        d = _delta(probs, p1 + EPS)
        deltas.append(float(np.min(d)))
    return deltas


def build_token_ranges(tokens):
    ranges = []
    pos = 0
    for w in tokens:
        n = len(normalize(w))
        ranges.append((pos, pos + n))
        pos += n
    return ranges


def find_evidence_spans(report_text, evidence, token_ranges):
    """Returns (list of (start_tok_idx, end_tok_idx) spans, n_pieces_found, n_pieces_total)."""
    pieces = [p.strip() for p in re.split(r"\.\.\.|…", evidence)]
    pieces = [p for p in pieces if p]
    spans = []
    n_found = 0
    for piece in pieces:
        idx = report_text.lower().find(piece.lower())
        if idx == -1:
            continue
        n_found += 1
        start_char, end_char = idx, idx + len(piece)
        norm_start = len(normalize(report_text[:start_char]))
        norm_end = norm_start + len(normalize(report_text[start_char:end_char]))
        tok_start, tok_end = None, None
        for ti, (ts, te) in enumerate(token_ranges):
            if te > norm_start and ts < norm_end:
                if tok_start is None:
                    tok_start = ti
                tok_end = ti + 1
        if tok_start is not None:
            spans.append((tok_start, tok_end))
    return spans, n_found, len(pieces)


def bootstrap_difference(rows, n_boot=10000):
    """Mean of incorrect minus mean of correct features, resampling whole reports."""
    ids = sorted({r["id"] for r in rows})
    correct = [[r["mean_delta"] for r in rows if r["id"] == i and r["correct"]] for i in ids]
    wrong = [[r["mean_delta"] for r in rows if r["id"] == i and not r["correct"]] for i in ids]

    def difference(picked):
        return np.mean(sum((wrong[j] for j in picked), [])) - np.mean(sum((correct[j] for j in picked), []))

    rng = np.random.default_rng(0)
    boot = [difference(rng.integers(0, len(ids), len(ids))) for _ in range(n_boot)]
    low, high = np.percentile(boot, [2.5, 97.5])
    return float(difference(range(len(ids)))), float(low), float(high)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--answer_path", type=str, required=True)
    parser.add_argument("--gt_path", type=str, required=True, help="brca_reports_min.json (id, report)")
    parser.add_argument("--features_path", type=str, required=True, help="brca_features_min.json (id, gt_features, pred_features)")
    parser.add_argument("--out_dir", type=str, default="./fig")
    parser.add_argument("--example_id", type=str, default="Report_TCGA-D8-A1JE-01Z-00-DX1.714805A1-E337-46DA-88D9-6CE4B4E3C2D0-1_1")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    samples = load_all_samples(args.answer_path)
    with open(args.gt_path, "r", encoding="utf-8") as f:
        report_by_id = {row["id"]: row["report"] for row in json.load(f)}
    with open(args.features_path, "r", encoding="utf-8") as f:
        features_by_id = {row["id"]: row for row in json.load(f)}

    rows = []
    n_pieces_found_total, n_pieces_total = 0, 0
    n_features_unmatched = 0

    for sample_id, data in samples.items():
        if sample_id not in report_by_id or sample_id not in features_by_id:
            continue
        tokens = [w for w, _ in data["full_attention"]]
        deltas = per_token_delta(data)
        token_ranges = build_token_ranges(tokens)
        report_text = report_by_id[sample_id]
        frow = features_by_id[sample_id]
        gt_features, pred_features = frow["gt_features"], frow["pred_features"]

        for feat in FEATURES:
            gt = gt_features.get(feat, {})
            if gt.get("label", -1) == -1:
                continue
            pred = pred_features.get(feat, {})
            evidence = pred.get("evidence")
            if not evidence:
                continue
            correct = pred.get("label") == gt["label"]
            spans, n_found, n_total = find_evidence_spans(report_text, evidence, token_ranges)
            n_pieces_found_total += n_found
            n_pieces_total += n_total
            if not spans:
                n_features_unmatched += 1
                continue
            tok_idxs = sorted({i for s, e in spans for i in range(s, e)})
            mean_delta = float(np.mean([deltas[i] for i in tok_idxs]))
            rows.append({"id": sample_id, "feature": feat, "correct": correct, "mean_delta": mean_delta, "n_tokens": len(tok_idxs)})

    print(f"Evidence pieces matched verbatim: {n_pieces_found_total}/{n_pieces_total}")
    print(f"Feature-evidence instances with >=1 matched token: {len(rows)} (unmatched: {n_features_unmatched})\n")

    correct_deltas = [r["mean_delta"] for r in rows if r["correct"]]
    wrong_deltas = [r["mean_delta"] for r in rows if not r["correct"]]
    print(f"Correct features   n={len(correct_deltas):3d}  mean Delta={np.mean(correct_deltas):7.3f}  median={np.median(correct_deltas):7.3f}")
    print(f"Incorrect features n={len(wrong_deltas):3d}  mean Delta={np.mean(wrong_deltas):7.3f}  median={np.median(wrong_deltas):7.3f}")
    diff, low, high = bootstrap_difference(rows)
    print(f"Incorrect minus correct: {diff:.2f}, 95% bootstrap interval over reports [{low:.2f}, {high:.2f}]")

    summary = {
        "n_matched": len(rows),
        "n_unmatched_features": n_features_unmatched,
        "evidence_pieces_matched": n_pieces_found_total,
        "evidence_pieces_total": n_pieces_total,
        "correct": {"n": len(correct_deltas), "mean": float(np.mean(correct_deltas)), "median": float(np.median(correct_deltas))},
        "incorrect": {"n": len(wrong_deltas), "mean": float(np.mean(wrong_deltas)), "median": float(np.median(wrong_deltas))},
        "incorrect_minus_correct": {"mean": diff, "ci95_low": low, "ci95_high": high},
    }
    out_json = os.path.join(args.out_dir, "..", "analysis4_feature_overlay.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved {out_json}")

    # Figure 12: correct vs. incorrect box/strip comparison
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    positions = [1, 2]
    bp = ax.boxplot([correct_deltas, wrong_deltas], positions=positions, widths=0.5, showmeans=True)
    for i, vals in enumerate([correct_deltas, wrong_deltas]):
        jitter = np.random.default_rng(0).uniform(-0.08, 0.08, size=len(vals))
        ax.scatter(np.full(len(vals), positions[i]) + jitter, vals, alpha=0.5, s=18,
                   color=COLOR_CORRECT if i == 0 else COLOR_WRONG)
    ax.set_xticks(positions)
    ax.set_xticklabels([f"Correct\n(n={len(correct_deltas)})", f"Incorrect\n(n={len(wrong_deltas)})"])
    ax.set_ylabel("Mean WSI ↛ Last $\\Delta$ over evidence\ntokens, min over layers (%)")
    ax.set_title("Correctly vs. incorrectly\npredicted features")
    ax.axhline(0, color="black", linewidth=0.6)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "evidence_delta_by_correctness.pdf"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(args.out_dir, "evidence_delta_by_correctness.png"), dpi=150, bbox_inches="tight")
    print(f"Saved {os.path.join(args.out_dir, 'evidence_delta_by_correctness.pdf')}")

    # Figure 13: one annotated example report
    if args.example_id not in samples:
        print(f"\n--example_id {args.example_id!r} not found, skipping example figure.")
        return
    data = samples[args.example_id]
    tokens = [w for w, _ in data["full_attention"]]
    deltas = per_token_delta(data)
    token_ranges = build_token_ranges(tokens)
    report_text = report_by_id.get(args.example_id, "")
    frow = features_by_id.get(args.example_id, {"gt_features": {}, "pred_features": {}})

    fig2, ax2 = plt.subplots(figsize=(12.87, 4.4))
    x = np.arange(len(tokens))
    ax2.bar(x, deltas, color=COLOR_DELTA, width=0.85, zorder=3)
    ax2.axhline(0, color="black", linewidth=0.8)

    legend_handles = {}
    for feat in FEATURES:
        gt = frow["gt_features"].get(feat, {})
        if gt.get("label", -1) == -1:
            continue
        pred = frow["pred_features"].get(feat, {})
        evidence = pred.get("evidence")
        if not evidence:
            continue
        correct = pred.get("label") == gt["label"]
        spans, _, _ = find_evidence_spans(report_text, evidence, token_ranges)
        color = COLOR_CORRECT if correct else COLOR_WRONG
        label_key = "correct feature" if correct else "incorrect feature"
        for s, e in spans:
            patch = ax2.axvspan(s - 0.5, e - 0.5, color=color, alpha=0.18, zorder=1)
            legend_handles.setdefault(label_key, patch)

    ax2.set_xlabel("Token position")
    ax2.set_ylabel("$\\Delta$, min over layers (%)")
    ax2.set_title(f"WSI ↛ Last $\\Delta$ per token, with feature evidence ({args.example_id.split('-01Z')[0].split('-02Z')[0].replace('Report_', '')})")
    ax2.grid(True, axis="y", alpha=0.3)
    order = [k for k in ("incorrect feature", "correct feature") if k in legend_handles]
    ax2.legend([legend_handles[k] for k in order], order, frameon=False, loc="lower left")
    fig2.tight_layout()
    fig2.savefig(os.path.join(args.out_dir, "evidence_overlay_example.pdf"), dpi=300, bbox_inches="tight")
    fig2.savefig(os.path.join(args.out_dir, "evidence_overlay_example.png"), dpi=150, bbox_inches="tight")
    print(f"Saved {os.path.join(args.out_dir, 'evidence_overlay_example.pdf')}")


if __name__ == "__main__":
    main()
