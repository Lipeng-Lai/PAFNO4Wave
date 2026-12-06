#!/bin/bash
#JSUB -q gpu1
#JSUB -m gpu02
#JSUB -gpgpu 1
#JSUB -n 4
#JSUB -J pafno_k5_a100
#JSUB -o logs/a100_k5.%J.out
#JSUB -e logs/a100_k5.%J.err

set -eo pipefail
cd /public/home/2025020449/PAFNO4Wave
mkdir -p logs
source /public/apps/Anaconda3/etc/profile.d/conda.sh
conda activate forward
export PYTHONNOUSERSITE=1
echo "[$(date '+%F %T')] Host=$(hostname) GPU=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv || true
python -u PAFNO/train_openfwi.py configs/openfwi/a100_ablation/fixed_k5.yaml
