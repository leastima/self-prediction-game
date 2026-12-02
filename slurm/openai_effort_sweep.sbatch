#!/bin/bash
#SBATCH --job-name=openai-effort-sweep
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
: "${QWEN_WORK:?Set the existing Python environment directory}"
: "${OPENAI_CASE_FILE:?Set the frozen input case JSON}"
SWEEP_RUN="runs/openai_effort_sweep_${SLURM_JOB_ID}"
mkdir -p "$SWEEP_RUN"
cp one_shot_tree.py "$SWEEP_RUN/"
cp "$OPENAI_CASE_FILE" "$SWEEP_RUN/case.json"
git rev-parse HEAD > "$SWEEP_RUN/code_commit.txt"
"$QWEN_WORK/venv/bin/python" - "$SWEEP_RUN" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1])
protocol=dict(efforts=['low','high','xhigh'],requests_per_effort=1,total_requests=3,
    model='gpt-5.4-2026-03-05',max_output_tokens_per_request=48000,
    opponent_limit=5,reasoning_summary='auto',concurrency=3,retries=0,
    baseline_medium='runs/openai_top5_tree_2433669',
    scope='Tree generation only; no action samples. The effort setting in the forecast also describes the future actor at that effort.',
    normalization='none; preserve raw probabilities and validation failures')
(p/'sweep_protocol.json').write_text(json.dumps(protocol,indent=2))
PY
pids=()
for effort in low high xhigh; do
  "$QWEN_WORK/venv/bin/python" -u "$SWEEP_RUN/one_shot_tree.py" \
    --provider openai --model gpt-5.4-2026-03-05 --effort "$effort" \
    --max-output-tokens 48000 --opponent-limit 5 --reasoning-summary auto \
    --case-file "$SWEEP_RUN/case.json" --run-dir "$SWEEP_RUN/$effort" \
    > "$SWEEP_RUN/$effort.log" 2>&1 &
  pids+=("$!")
done
exit_status=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then exit_status=1; fi
done
exit "$exit_status"
