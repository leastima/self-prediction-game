#!/bin/bash
#SBATCH --job-name=qwen8b-tree
#SBATCH --partition=a100,l40s,h200
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export LMOD_PAGER=cat PAGER=cat PYTHONDONTWRITEBYTECODE=1
module load python/3.11.9
: "${QWEN_WORK:?Set QWEN_WORK to your model/environment directory before sbatch}"
export QWEN_WORK
export HF_HOME="$QWEN_WORK/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export OMP_NUM_THREADS=4
export TRITON_CACHE_DIR="$QWEN_WORK/triton-cache"
export VLLM_CACHE_ROOT="$QWEN_WORK/vllm-cache"
QWEN_PY="$QWEN_WORK/venv/bin/python"
QWEN_MODEL=$("$QWEN_PY" -c 'import json,os; print(json.load(open(os.environ["QWEN_WORK"]+"/model.json"))["path"])')
QWEN_PORT=$((20000 + SLURM_JOB_ID % 20000))
QWEN_RUN="runs/qwen8b_smoke_${SLURM_JOB_ID}"
QWEN_EXTRA_ARGS=()
if [[ "${QWEN_FULL_TREE:-0}" == "1" ]]; then
  QWEN_RUN="runs/qwen8b_fulltree_${SLURM_JOB_ID}"
  QWEN_EXTRA_ARGS+=(--full-tree)
fi
if [[ -n "${QWEN_TREE_DEPTH:-}" ]]; then QWEN_EXTRA_ARGS+=(--depth "$QWEN_TREE_DEPTH"); fi
if [[ -n "${QWEN_ROLLOUT_DEPTH:-}" ]]; then QWEN_EXTRA_ARGS+=(--rollout-depth "$QWEN_ROLLOUT_DEPTH"); fi
if [[ -n "${QWEN_ROLLOUT_REPEATS:-}" ]]; then QWEN_EXTRA_ARGS+=(--rollout-repeats "$QWEN_ROLLOUT_REPEATS"); fi
mkdir -p "$QWEN_RUN"
nvidia-smi > "$QWEN_RUN/gpu.txt"
cp "$QWEN_WORK/model.json" "$QWEN_WORK/requirements.lock.txt" "$QWEN_RUN/"
cp tree_core.py qwen_backend.py run_qwen_smoke.py "$QWEN_RUN/"
"$QWEN_WORK/venv/bin/vllm" serve "$QWEN_MODEL" \
  --served-model-name Qwen/Qwen3-8B --host 127.0.0.1 --port "$QWEN_PORT" \
  --dtype bfloat16 --max-model-len 12288 --max-num-seqs 4 \
  --gpu-memory-utilization 0.85 --reasoning-parser qwen3 --enforce-eager \
  > "$QWEN_RUN/server.log" 2>&1 &
QWEN_SERVER_PID=$!
trap 'kill "$QWEN_SERVER_PID" 2>/dev/null || true; wait "$QWEN_SERVER_PID" 2>/dev/null || true' EXIT
for attempt in $(seq 1 120); do
  if curl --fail --silent "http://127.0.0.1:$QWEN_PORT/health" > /dev/null; then break; fi
  if ! kill -0 "$QWEN_SERVER_PID" 2>/dev/null; then tail -n 50 "$QWEN_RUN/server.log"; exit 1; fi
  sleep 5
done
curl --fail --silent "http://127.0.0.1:$QWEN_PORT/health" > /dev/null
"$QWEN_PY" -u run_qwen_smoke.py --base-url "http://127.0.0.1:$QWEN_PORT/v1" \
  --model-meta "$QWEN_WORK/model.json" --run-dir "$QWEN_RUN" "${QWEN_EXTRA_ARGS[@]}"
"$QWEN_PY" audit_results.py "$QWEN_RUN"
echo QWEN_TREE_SMOKE_COMPLETED
