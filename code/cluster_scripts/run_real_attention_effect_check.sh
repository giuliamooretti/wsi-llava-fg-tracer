#!/bin/bash
#SBATCH --job-name=real_mask_effect
#SBATCH --partition=all_usr_prod
#SBATCH --constraint="gpu_RTX_A5000_24G|gpu_A40_45G"
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/work/ai4bio2026/explainability_wsi_llava/logs/real_attention_effect_%j.out
#SBATCH --account=ai4bio2026

set -euo pipefail
source /work/ai4bio2026/explainability_wsi_llava/wsi-tracer-env/bin/activate
cd /work/ai4bio2026/explainability_wsi_llava/WSI-LLaVA/WSI_LLAVA

python tracing_information_flow/validate_real_attention_effect.py \
    --checkpoint_dir /work/ai4bio2026/explainability_wsi_llava/checkpoint_fixed \
    --image_dir /work/ai4bio2026/data_information_flow/WSI_Bench_pt \
    --data_path /work/ai4bio2026/data_information_flow/dataset/brca_reports.json \
    --num_tokens 3 \
    --k 9
