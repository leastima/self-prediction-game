#!/bin/bash
#SBATCH --job-name=qwen-budget-setup
#SBATCH --partition=agentic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:45:00
#SBATCH --comment=accept_cost
#SBATCH --output=logs/%x-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export LMOD_PAGER=cat PAGER=cat PYTHONDONTWRITEBYTECODE=1
module load python/3.11.9
: "${QWEN_BUDGET_WORK:?Set a NEW environment directory}"
: "${QWEN_WORK:?Set the EXISTING model environment directory}"
if [[ "$QWEN_BUDGET_WORK" == "$QWEN_WORK" || -e "$QWEN_BUDGET_WORK/venv" ]]; then
  echo 'Refusing to overwrite an existing environment' >&2; exit 1
fi
mkdir -p "$QWEN_BUDGET_WORK"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$QWEN_BUDGET_WORK/uv-cache}"
export TMPDIR="$QWEN_BUDGET_WORK/tmp"
mkdir -p "$TMPDIR"
python -m venv "$QWEN_BUDGET_WORK/venv"
"$QWEN_BUDGET_WORK/venv/bin/python" -m pip install --disable-pip-version-check uv
"$QWEN_BUDGET_WORK/venv/bin/uv" pip install --python "$QWEN_BUDGET_WORK/venv/bin/python" -r requirements-budget-server.txt
"$QWEN_BUDGET_WORK/venv/bin/python" -m pip check
"$QWEN_BUDGET_WORK/venv/bin/python" -m pip freeze > "$QWEN_BUDGET_WORK/requirements.lock.txt"
cp "$QWEN_WORK/model.json" "$QWEN_BUDGET_WORK/model.json"
cp requirements-budget-server.txt "$QWEN_BUDGET_WORK/"
echo QWEN_BUDGET_INSTALL_COMPLETE
