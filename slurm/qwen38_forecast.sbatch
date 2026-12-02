#!/bin/bash
#SBATCH --job-name=qwen38-forecast
#SBATCH --partition=a100,h200
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=80G
#SBATCH --time=00:30:00
#SBATCH --comment=accept_cost
#SBATCH --output=logs/%x-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export LMOD_PAGER=cat PAGER=cat PYTHONDONTWRITEBYTECODE=1
module load python/3.11.9
: "${QWEN38_WORK:?Qwen3.8 environment and model}"
: "${QWEN38_SOURCE_RUN:?Fixed prior five-condition run}"
QWEN_WORK="$QWEN38_WORK"
QWEN_BUDGET_WORK="$QWEN38_WORK"
export HF_HOME="$QWEN_WORK/hf" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 OMP_NUM_THREADS=4
export TRITON_CACHE_DIR="$QWEN_BUDGET_WORK/triton-cache" VLLM_CACHE_ROOT="$QWEN_BUDGET_WORK/vllm-cache"
QWEN_PY="$QWEN_BUDGET_WORK/venv/bin/python"
QWEN_MODEL=$("$QWEN_PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["path"])' "$QWEN_WORK/model.json")
QWEN_PORT=$((20000 + SLURM_JOB_ID % 20000))
QWEN_RUN="runs/qwen38_forecast_${SLURM_JOB_ID}"
mkdir -p "$QWEN_RUN"
cp "$QWEN38_SOURCE_RUN/case.json" "$QWEN_RUN/case.json"
cp "$QWEN38_WORK/model.json" "$QWEN_RUN/model_metadata.json"
cp "$QWEN_BUDGET_WORK/requirements.lock.txt" "$QWEN_RUN/"
cp qwen38_forecast_pilot.py qwen_planned_branches.py qwen_five_branch_pilot.py qwen_budget_tree_experiment.py qwen_budget_smoke.py one_shot_tree.py qwen_assisted.py supplement_experiment.py extract_action_results.py "$QWEN_RUN/"
nvidia-smi > "$QWEN_RUN/gpu.txt"
"$QWEN_BUDGET_WORK/venv/bin/vllm" serve "$QWEN_MODEL" \
 --served-model-name Qwen/Qwen3.8-27B --host 127.0.0.1 --port "$QWEN_PORT" --tensor-parallel-size "${QWEN38_TP:-1}" \
 --dtype bfloat16 --max-model-len 40960 --max-num-seqs 1 \
 --gpu-memory-utilization 0.90 --language-model-only --reasoning-parser qwen3 \
 --reasoning-config '{"reasoning_start_str":"<think>","reasoning_end_str":"</think>"}' \
 --structured-outputs-config '{"backend":"xgrammar","disable_any_whitespace":true}' \
 --enforce-eager > "$QWEN_RUN/server.log" 2>&1 &
QWEN_PID=$!
trap 'kill "$QWEN_PID" 2>/dev/null || true; wait "$QWEN_PID" 2>/dev/null || true' EXIT
for attempt in $(seq 1 180); do
 if curl --fail --silent "http://127.0.0.1:$QWEN_PORT/health" > /dev/null; then break; fi
 if ! kill -0 "$QWEN_PID" 2>/dev/null; then tail -n 60 "$QWEN_RUN/server.log"; exit 1; fi
 sleep 5
done
curl --fail --silent "http://127.0.0.1:$QWEN_PORT/health" > /dev/null
"$QWEN_PY" -u "$QWEN_RUN/qwen38_forecast_pilot.py" --base-url "http://127.0.0.1:$QWEN_PORT/v1" \
 --source-run "$QWEN38_SOURCE_RUN" --model-path "$QWEN_MODEL" --run-dir "$QWEN_RUN"
echo QWEN38_FORECAST_PILOT_FINISHED
