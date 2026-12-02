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
if [[ -n "${OPENAI_OPPONENT_LIMIT:-}" ]]; then
  OPENAI_RUN="runs/openai_top${OPENAI_OPPONENT_LIMIT}_tree_${SLURM_JOB_ID}"
fi
if [[ -n "${OPENAI_SAMPLE_FORECAST:-}" ]]; then
  OPENAI_RUN="runs/openai_action_samples_${SLURM_JOB_ID}"
fi
if [[ "${OPENAI_SINGLE_NODE:-0}" == "1" ]]; then
  OPENAI_RUN="runs/openai_single_node_${SLURM_JOB_ID}"
fi
mkdir -p "$OPENAI_RUN"
cp one_shot_tree.py "$OPENAI_RUN/"
extra_args=()
if [[ -n "${OPENAI_OPPONENT_LIMIT:-}" ]]; then
  extra_args+=(--opponent-limit "$OPENAI_OPPONENT_LIMIT")
fi
if [[ "${OPENAI_SINGLE_NODE:-0}" == "1" ]]; then
  extra_args+=(--single-node --fixed-current-move "${OPENAI_FIXED_CURRENT_MOVE:?Specify fixed current move}")
fi
if [[ "${OPENAI_COMPARE_CANDIDATES:-0}" == "1" ]]; then
  extra_args+=(--compare-candidates)
fi
if [[ -n "${OPENAI_REASONING_SUMMARY:-}" ]]; then
  extra_args+=(--reasoning-summary "$OPENAI_REASONING_SUMMARY")
fi
if [[ "${OPENAI_DIRECT_PROBABILITIES:-0}" == "1" ]]; then
  extra_args+=(--direct-probabilities)
fi
if [[ -n "${OPENAI_CASE_FILE:-}" ]]; then
  cp "$OPENAI_CASE_FILE" "$OPENAI_RUN/input_case.json"
  extra_args+=(--case-file "$OPENAI_RUN/input_case.json")
fi
if [[ -n "${OPENAI_SAMPLE_CONDITION:-}" ]]; then
  extra_args+=(--condition "$OPENAI_SAMPLE_CONDITION")
fi
if [[ -n "${OPENAI_SAMPLE_FORECAST:-}" ]]; then
  sample_args=()
  if [[ -n "${OPENAI_SAMPLE_CONDITIONS:-}" ]]; then
    read -r -a sample_conditions <<< "$OPENAI_SAMPLE_CONDITIONS"
    sample_args+=(--conditions "${sample_conditions[@]}")
  fi
  "$QWEN_WORK/venv/bin/python" -u "$OPENAI_RUN/one_shot_tree.py" \
    --provider openai --model gpt-5.4-2026-03-05 --effort "${OPENAI_EFFORT:-medium}" --max-output-tokens 48000 \
    --run-dir "$OPENAI_RUN" --forecast "$OPENAI_SAMPLE_FORECAST" --sample-actions "${OPENAI_SAMPLE_COUNT:-5}" \
    --concurrency "${OPENAI_SAMPLE_CONCURRENCY:-2}" "${extra_args[@]}" "${sample_args[@]}"
  exit
fi
"$QWEN_WORK/venv/bin/python" -u "$OPENAI_RUN/one_shot_tree.py" \
  --provider openai --model gpt-5.4 --effort "${OPENAI_EFFORT:-medium}" --max-output-tokens 48000 --run-dir "$OPENAI_RUN" "${extra_args[@]}"
