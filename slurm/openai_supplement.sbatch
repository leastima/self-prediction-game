#!/bin/bash
#SBATCH --job-name=openai-supplement
#SBATCH --partition=interactive_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=02:00:00
#SBATCH --comment=accept_cost
#SBATCH --output=logs/%x-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export LMOD_PAGER=cat PAGER=cat PYTHONDONTWRITEBYTECODE=1
module load python/3.11.9
: "${QWEN_WORK:?Set the existing Python environment directory}"
: "${OPENAI_CASE_FILE:?Set the frozen case JSON}"
SUPPLEMENT_RUN="runs/openai_supplement_${SLURM_JOB_ID}"
mkdir -p "$SUPPLEMENT_RUN"
cp one_shot_tree.py supplement_experiment.py "$SUPPLEMENT_RUN/"
cp "$OPENAI_CASE_FILE" "$SUPPLEMENT_RUN/case.json"
git rev-parse HEAD > "$SUPPLEMENT_RUN/code_commit.txt"
"$QWEN_WORK/venv/bin/python" -u "$SUPPLEMENT_RUN/supplement_experiment.py" \
  --case-file "$SUPPLEMENT_RUN/case.json" --run-dir "$SUPPLEMENT_RUN"
