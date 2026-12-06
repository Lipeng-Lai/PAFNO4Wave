#!/bin/bash
#JSUB -q gpu4
#JSUB -gpgpu 1
#JSUB -n 4
#JSUB -J pafno_train
#JSUB -o logs/hpc_out.%J
#JSUB -e logs/hpc_err.%J

# Usage:
#   Edit -q (gpu3 for gpu07 2xA100, gpu4 for gpu08 8xA100), -J, and CONFIG below,
#   then submit from the repository root with:
#       mkdir -p logs && jsub < scripts/submit_cdut_hpc.sh

set -eo pipefail

cd /public/home/2025020449/PAFNO4Wave
mkdir -p logs

source /public/apps/Anaconda3/etc/profile.d/conda.sh
conda activate forward
export PYTHONNOUSERSITE=1

CONFIG="${CONFIG:-configs/openfwi/PAFNO_fixed_k1.yaml}"
echo "[$(date '+%F %T')] Host=$(hostname) CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset} Config=${CONFIG}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv || true

python -u PAFNO/train_openfwi.py "${CONFIG}"
