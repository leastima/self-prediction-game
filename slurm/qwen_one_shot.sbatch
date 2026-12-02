#!/bin/bash
#SBATCH --job-name=qwen8b-one-shot
#SBATCH --partition=a100,l40s,h200
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=00:30:00
#SBATCH --comment=accept_cost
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
QWEN_RUN="runs/qwen8b_one_shot_${SLURM_JOB_ID}"
QWEN_MAX_SEQS=1
QWEN_EXTRA_ARGS=()
if [[ -n "${QWEN_FULL_TREE_REPEATS:-}" && -n "${QWEN_SAMPLE_FORECAST:-}" ]]; then
  echo 'Choose either full-tree generation or conditional action sampling' >&2
  exit 1
fi
if [[ -n "${QWEN_FULL_TREE_REPEATS:-}" ]]; then
  QWEN_RUN="runs/qwen8b_full_predictions_${SLURM_JOB_ID}"
  QWEN_MAX_SEQS=4
  QWEN_EXTRA_ARGS=(--full-tree --repeats "$QWEN_FULL_TREE_REPEATS" --concurrency 4 --seed 2026120300)
fi
if [[ -n "${QWEN_SAMPLE_FORECAST:-}" ]]; then
  QWEN_RUN="runs/qwen8b_conditional_samples_${SLURM_JOB_ID}"
  QWEN_MAX_SEQS=4
  : "${QWEN_SAMPLE_CONDITIONS:?Supply space-separated opponent UCI moves}"
  : "${QWEN_CASE_FILE:?Supply the forecast case file}"
  read -r -a QWEN_CONDITIONS <<< "$QWEN_SAMPLE_CONDITIONS"
  QWEN_EXTRA_ARGS=(--forecast "$QWEN_SAMPLE_FORECAST" --conditions "${QWEN_CONDITIONS[@]}" --sample-actions "${QWEN_SAMPLE_COUNT:-10}" --concurrency 4 --seed "${QWEN_SAMPLE_SEED_BASE:-2026120400}" --max-output-tokens 32768 --model Qwen/Qwen3-8B)
fi
if [[ -n "${QWEN_OPPONENT_LIMIT:-}" ]]; then
  if [[ -n "${QWEN_FULL_TREE_REPEATS:-}${QWEN_SAMPLE_FORECAST:-}" ]]; then
    echo 'Selected-tree generation must run on its own' >&2
    exit 1
  fi
  QWEN_RUN="runs/qwen8b_top${QWEN_OPPONENT_LIMIT}_tree_${SLURM_JOB_ID}"
  QWEN_EXTRA_ARGS=(--opponent-limit "$QWEN_OPPONENT_LIMIT")
fi
if [[ "${QWEN_ASSISTED:-0}" == 1 ]]; then
  if [[ -n "${QWEN_FULL_TREE_REPEATS:-}${QWEN_SAMPLE_FORECAST:-}${QWEN_OPPONENT_LIMIT:-}" ]]; then
    echo 'Assisted full flow must run on its own' >&2; exit 1
  fi
  : "${QWEN_CASE_FILE:?Supply the Pe6G5 case file}"
  QWEN_RUN="runs/qwen8b_assisted_${SLURM_JOB_ID}"
  QWEN_MAX_SEQS=4
fi
mkdir -p "$QWEN_RUN"
if [[ -n "${QWEN_CASE_FILE:-}" ]]; then
  cp "$QWEN_CASE_FILE" "$QWEN_RUN/input_case.json"
  QWEN_EXTRA_ARGS+=(--case-file "$QWEN_RUN/input_case.json")
fi
nvidia-smi > "$QWEN_RUN/gpu.txt"
cp "$QWEN_WORK/model.json" "$QWEN_WORK/requirements.lock.txt" "$QWEN_RUN/"
cp one_shot_tree.py "$QWEN_RUN/"
cp supplement_experiment.py qwen_assisted.py "$QWEN_RUN/"
"$QWEN_WORK/venv/bin/vllm" serve "$QWEN_MODEL" \
  --served-model-name Qwen/Qwen3-8B --host 127.0.0.1 --port "$QWEN_PORT" \
  --dtype bfloat16 --max-model-len 40960 --max-num-seqs "$QWEN_MAX_SEQS" \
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
if [[ "${QWEN_ASSISTED:-0}" == 1 ]]; then
  "$QWEN_PY" -u "$QWEN_RUN/qwen_assisted.py" --base-url "http://127.0.0.1:$QWEN_PORT/v1" --run-dir "$QWEN_RUN" --case-file "$QWEN_RUN/input_case.json"
else
  "$QWEN_PY" -u "$QWEN_RUN/one_shot_tree.py" --base-url "http://127.0.0.1:$QWEN_PORT/v1" --run-dir "$QWEN_RUN" "${QWEN_EXTRA_ARGS[@]}"
fi
echo QWEN_ONE_SHOT_COMPLETED
