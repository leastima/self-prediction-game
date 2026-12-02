#!/bin/bash
#SBATCH --job-name=openai-focused
#SBATCH --partition=agentic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=03:00:00
#SBATCH --comment=accept_cost
#SBATCH --output=logs/%x-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export LMOD_PAGER=cat PAGER=cat PYTHONDONTWRITEBYTECODE=1
module load python/3.11.9
: "${QWEN_WORK:?Set existing Python environment directory}"
: "${SOURCE_RUN:?Set stopped source run}"
FOCUSED_RUN="runs/openai_focused_${SLURM_JOB_ID}"
mkdir -p "$FOCUSED_RUN"
cp one_shot_tree.py supplement_experiment.py openai_stability.py openai_focused_sampling.py "$FOCUSED_RUN/"
sha256sum "$FOCUSED_RUN/"*.py > "$FOCUSED_RUN/source_sha256.txt"
"$QWEN_WORK/venv/bin/python" -u "$FOCUSED_RUN/openai_focused_sampling.py" \
 --source-run "$SOURCE_RUN" --run-dir "$FOCUSED_RUN" --total-token-limit 3000000
