#!/bin/bash
#SBATCH --job-name=full_attention_parity
#SBATCH --partition=all_usr_prod
#SBATCH --constraint="gpu_RTX_A5000_24G|gpu_A40_45G"
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/work/ai4bio2026/explainability_wsi_llava/logs/full_attention_parity_%j.out
#SBATCH --account=ai4bio2026

set -euo pipefail
source /work/ai4bio2026/explainability_wsi_llava/wsi-tracer-env/bin/activate
cd /work/ai4bio2026/explainability_wsi_llava/WSI-LLaVA/WSI_LLAVA

python tracing_information_flow/validate_full_attention_parity.py \
    --checkpoint_dir /work/ai4bio2026/explainability_wsi_llava/checkpoint_fixed \
    --image_dir /work/ai4bio2026/data_information_flow/WSI_Bench_pt \
    --data_path /work/ai4bio2026/data_information_flow/dataset/brca_reports.json \
    --result_path /work/ai4bio2026/explainability_wsi_llava/results/report_brca_attention_blocking \
    --num_tokens 3
