#!/bin/bash
#SBATCH --job-name=qwen38-budget-sample
#SBATCH --partition=l40s
#SBATCH --gres=gpu:2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=80G
#SBATCH --time=02:30:00
#SBATCH --exclude=gl105,gl110
#SBATCH --comment=accept_cost
#SBATCH --output=logs/%x-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export LMOD_PAGER=cat PAGER=cat PYTHONDONTWRITEBYTECODE=1
module load python/3.11.9
: "${QWEN38_WORK:?Qwen3.8 environment and model}"
: "${QWEN38_SOURCE_RUN:?Completed three-forecast 27B pilot}"
export HF_HOME="$QWEN38_WORK/hf" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 OMP_NUM_THREADS=4
export TRITON_CACHE_DIR="$QWEN38_WORK/triton-cache" VLLM_CACHE_ROOT="$QWEN38_WORK/vllm-cache"
QWEN_PY="$QWEN38_WORK/venv/bin/python"
QWEN_MODEL=$("$QWEN_PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["path"])' "$QWEN38_WORK/model.json")
QWEN_PORT=$((20000 + SLURM_JOB_ID % 20000))
QWEN_RUN="runs/qwen38_budget_sampling_${SLURM_JOB_ID}"
mkdir -p "$QWEN_RUN"
cp "$QWEN38_SOURCE_RUN/case.json" "$QWEN_RUN/case.json"
cp "$QWEN38_WORK/model.json" "$QWEN_RUN/model_metadata.json"
cp "$QWEN38_WORK/requirements.lock.txt" "$QWEN_RUN/"
cp qwen38_budget_sampling.py qwen38_forecast_pilot.py qwen_budget_tree_experiment.py qwen_budget_smoke.py one_shot_tree.py qwen_assisted.py supplement_experiment.py extract_action_results.py "$QWEN_RUN/"
sha256sum "$QWEN_RUN/"*.py > "$QWEN_RUN/source_sha256.txt"
nvidia-smi > "$QWEN_RUN/gpu.txt"
"$QWEN38_WORK/venv/bin/vllm" serve "$QWEN_MODEL" \
 --served-model-name Qwen/Qwen3.8-27B --host 127.0.0.1 --port "$QWEN_PORT" --tensor-parallel-size 2 \
 --dtype bfloat16 --max-model-len 40960 --max-num-seqs 4 \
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
"$QWEN_PY" -u "$QWEN_RUN/qwen38_budget_sampling.py" --base-url "http://127.0.0.1:$QWEN_PORT/v1" \
 --source-run "$QWEN38_SOURCE_RUN" --model-path "$QWEN_MODEL" --run-dir "$QWEN_RUN"
echo QWEN38_BUDGET_SAMPLING_FINISHED
