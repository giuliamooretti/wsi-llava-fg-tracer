#!/bin/bash
#SBATCH --job-name=debug_nan_a42u
#SBATCH --partition=all_usr_prod
#SBATCH --constraint="gpu_A40_45G|gpu_L40S_45G|gpu_RTX6000_24G|gpu_RTX_A5000_24G"
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/work/ai4bio2026/explainability_wsi_llava/logs/debug_nan_a42u_%j.out
#SBATCH --account=ai4bio2026

source /work/ai4bio2026/explainability_wsi_llava/wsi-tracer-env/bin/activate
cd /work/ai4bio2026/explainability_wsi_llava/WSI-LLaVA/WSI_LLAVA

python tracing_information_flow/debug_nan_a42u.py \
    --checkpoint_dir /work/ai4bio2026/explainability_wsi_llava/checkpoint_fixed \
    --image_dir /work/ai4bio2026/data_information_flow/WSI_Bench_pt \
    --data_path /work/ai4bio2026/explainability_wsi_llava/dataset_single_rerun.json \
    --k 9
