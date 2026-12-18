"""
Regenerates every figure of the report produced from data (Figures 3-15), by
running the six plotting scripts in order with the right inputs. Figures 1 and
2 are taken from the WSI-LLaVA and FG-TRACER papers and have no script.

Inputs:
    ../results/report_brca_main_k9_20261115/    23 result JSONs, k=9 (main results)
    ../results/report_brca_main_k3_20261121/    23 result JSONs, k=3 (Section 4.6)
    ../results/report_brca_main_k15_20261121/   23 result JSONs, k=15 (Section 4.6)
    brca_reports_min.json, brca_features_min.json

Outputs: the figures in --out_dir (default ./fig, overwriting them) and the
analysis JSONs in the folder above it (report/ for the default). The numbers
quoted in the report are printed along the way.

Usage (from report/):
    python scripts/make_all_figures.py
    python scripts/make_all_figures.py --out_dir <other folder>
"""
import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results_dir", type=str, default=os.path.join("..", "results"))
    parser.add_argument("--out_dir", type=str, default="./fig")
    args = parser.parse_args()

    k = {n: os.path.join(args.results_dir, d) for n, d in
         [(3, "report_brca_main_k3_20261121"), (9, "report_brca_main_k9_20261115"), (15, "report_brca_main_k15_20261121")]}
    for path in list(k.values()) + ["brca_reports_min.json", "brca_features_min.json"]:
        if not os.path.exists(path):
            sys.exit(f"Missing input: {path} (run this script from report/)")

    common = ["--answer_path", k[9], "--out_dir", args.out_dir]
    reports = ["--gt_path", "brca_reports_min.json"]
    features = ["--features_path", "brca_features_min.json"]
    runs = [
        ("plot_figures.py", common + reports),                       # Figures 3-6
        ("analysis1_word_flow.py", common + reports),                # Figure 7
        ("analysis2_report_groups.py", common + reports),            # Figures 8-9
        ("analysis3_feature_accuracy.py", common + features),        # Figures 10-11
        ("analysis4_feature_overlay.py", common + reports + features),  # Figures 12-13
        ("analysis6_k_ablation.py", ["--k3_path", k[3], "--k9_path", k[9], "--k15_path", k[15],
                                     "--out_dir", args.out_dir]),    # Figures 14-15
    ]
    for script, script_args in runs:
        print(f"\n===== {script} =====", flush=True)
        subprocess.run([sys.executable, os.path.join(HERE, script)] + script_args, check=True)


if __name__ == "__main__":
    main()
