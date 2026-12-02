#!/bin/bash
#SBATCH --job-name=openai-stability
#SBATCH --partition=agentic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=06:00:00
#SBATCH --comment=accept_cost
#SBATCH --output=logs/%x-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export LMOD_PAGER=cat PAGER=cat PYTHONDONTWRITEBYTECODE=1
module load python/3.11.9
: "${QWEN_WORK:?Set existing Python environment directory}"
: "${OPENAI_CASE_FILE:?Set frozen case JSON}"
STABILITY_RUN="runs/openai_stability_${SLURM_JOB_ID}"
mkdir -p "$STABILITY_RUN"
cp one_shot_tree.py supplement_experiment.py openai_stability.py "$STABILITY_RUN/"
cp "$OPENAI_CASE_FILE" "$STABILITY_RUN/case.json"
git rev-parse HEAD > "$STABILITY_RUN/code_commit.txt"
sha256sum "$STABILITY_RUN/"*.py > "$STABILITY_RUN/source_sha256.txt"
"$QWEN_WORK/venv/bin/python" -u "$STABILITY_RUN/openai_stability.py" \
  --case-file "$STABILITY_RUN/case.json" --run-dir "$STABILITY_RUN" \
  --token-limit 3000000 --concurrency 6
