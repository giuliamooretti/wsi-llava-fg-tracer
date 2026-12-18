"""
Analyze information flow at the word level across the 23 TCGA-BRCA reports.
Adapted from FG-TRACER's word analysis, this script computes token-level
Delta values and aggregates them by decoded token string.

Because decoded tokens are treated independently, SentencePiece subword
fragments may appear as separate entries.

Usage:
    python word_analysis_brca.py --answer_path <result_directory> --out_dir <output_directory> --min_count 3
"""
import argparse
import glob
import json
import os

import numpy as np

BLOCK_TYPES = ["last_to_last", "image_to_last", "question_to_last", "image_to_question"]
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--answer_path", type=str, required=True)
    parser.add_argument("--out_dir", type=str, default="./tracing_information_flow/visualization")
    parser.add_argument("--min_count", type=int, default=3, help="Only report tokens/fragments seen at least this many times across the 23 samples")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    samples = load_all_samples(args.answer_path)
    print(f"Loaded {len(samples)} samples from {args.answer_path}")

    agg = {}  # word -> {bt: [sum of per-layer deltas]} + count + skipped
    n_occurrences = 0
    n_skipped_nonfinite = 0

    for sample_id, data in samples.items():
        full_attn = data["full_attention"]
        n_tokens = len(full_attn)
        for idx in range(n_tokens):
            word_raw, p1 = full_attn[idx]
            word = word_raw.strip().lower()
            if not word:
                continue

            bad = False
            per_bt_delta = {}
            for bt in BLOCK_TYPES:
                _, probs = data[bt][idx]
                if not np.isfinite(probs).all():
                    bad = True
                    break
                per_bt_delta[bt] = _delta(probs, p1 + EPS)
            if bad:
                n_skipped_nonfinite += 1
                continue

            n_occurrences += 1
            if word not in agg:
                agg[word] = {bt: np.array(per_bt_delta[bt]) for bt in BLOCK_TYPES}
                agg[word]["count"] = 1
            else:
                for bt in BLOCK_TYPES:
                    agg[word][bt] = agg[word][bt] + np.array(per_bt_delta[bt])
                agg[word]["count"] += 1

    print(f"Total token occurrences processed: {n_occurrences} (skipped for non-finite values: {n_skipped_nonfinite})")
    print(f"Distinct word/fragment strings: {len(agg)}")

    # Average, and compute a single "WSI dependence" summary score per word
    rows = []
    for word, d in agg.items():
        count = d["count"]
        if count < args.min_count:
            continue
        means = {bt: (d[bt] / count) for bt in BLOCK_TYPES}
        rows.append({
            "word": word,
            "count": count,
            "image_to_last_mean": float(np.mean(means["image_to_last"])),
            "image_to_last_min": float(np.min(means["image_to_last"])),
            "question_to_last_mean": float(np.mean(means["question_to_last"])),
            "last_to_last_mean": float(np.mean(means["last_to_last"])),
            "image_to_question_mean": float(np.mean(means["image_to_question"])),
        })

    rows.sort(key=lambda r: r["image_to_last_min"])  # most WSI-dependent first (most negative)

    out_path = os.path.join(args.out_dir, "brca_word_analysis.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    print(f"Saved {out_path} ({len(rows)} words/fragments with count >= {args.min_count})")

    print(f"\nTop 15 MOST WSI-dependent words/fragments (by min image_to_last delta):")
    print(f"{'word':<20} {'count':>6} {'img->last (min)':>16} {'img->last (mean)':>17} {'text->last (mean)':>18}")
    for r in rows[:15]:
        print(f"{r['word']:<20} {r['count']:>6} {r['image_to_last_min']:>16.2f} {r['image_to_last_mean']:>17.2f} {r['question_to_last_mean']:>18.2f}")

    print(f"\nTop 15 LEAST WSI-dependent words/fragments (closest to 0 mean image_to_last delta):")
    least = sorted(rows, key=lambda r: abs(r["image_to_last_mean"]))[:15]
    for r in least:
        print(f"{r['word']:<20} {r['count']:>6} {r['image_to_last_min']:>16.2f} {r['image_to_last_mean']:>17.2f} {r['question_to_last_mean']:>18.2f}")


if __name__ == "__main__":
    main()