#!/bin/bash
#SBATCH --job-name=openai-tree
#SBATCH --partition=interactive_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:30:00
#SBATCH --comment=accept_cost
#SBATCH --output=logs/%x-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export LMOD_PAGER=cat PAGER=cat PYTHONDONTWRITEBYTECODE=1
module load python/3.11.9
: "${QWEN_WORK:?Set the directory containing the existing Python venv}"
OPENAI_RUN="runs/openai_full_tree_${SLURM_JOB_ID}"
mkdir -p "$OPENAI_RUN"
cp one_shot_tree.py "$OPENAI_RUN/"
"$QWEN_WORK/venv/bin/python" -u "$OPENAI_RUN/one_shot_tree.py" \
  --provider openai --model gpt-5.4 --effort medium --max-output-tokens 48000 --run-dir "$OPENAI_RUN"
