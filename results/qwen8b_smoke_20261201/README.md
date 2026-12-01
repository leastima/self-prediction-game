# Qwen3-8B tree smoke test — 2026-12-01

The local GPU workflow completed successfully. **This run establishes deployment and evaluation plumbing, not reliable self-prediction.** It used one board (`t2Zw8`), a deterministic opponent, two future own actions, and one fixed thinking setting. No reasoning-budget comparison was performed.

## Setup and execution

- Model: `Qwen/Qwen3-8B`, revision `b968826d9c46dd6066d109eabc6255188de91218`.
- One L40S GPU; BF16; vLLM 0.11.2; thinking enabled.
- Temperature 0.6, top-p 0.95, top-k 20; output cap 8,192 tokens including thinking and final answer.
- Three node forecasts, frozen before any execution sampling.
- Six attempted two-action trajectories, plus three independent reset samples at each of the three predicted self-action nodes.
- Inference protocol code: commit `bed93df`; later commits add reporting/export helpers without changing this run's inference.
- Experiment loop: 1,645.26 seconds (27m25s). Slurm GPU job: 28m37s, completed with exit code 0.
- 21 local model calls: 11,031 input tokens + 145,296 output tokens = **156,327 tokens**.
- No paid OpenAI inference calls. GPU resources were released after completion.

## Functional and behavioral results

| Check | Result |
| --- | --- |
| Forecast calls returning complete legal-action JSON | 3 / 3 |
| Forecasts whose raw probabilities already summed to one | 0 / 3 |
| Completed legal action outputs, including node resets | 9 / 18 |
| Truncated action outputs | 9 / 18 |
| Complete legal two-action trajectories | 2 / 6 |
| Root top-action agreement | 0 / 6 attempts; 0 / 3 completed actions |
| Root Brier score | 1.00395 over all attempts; 0.98173 on completed actions |
| Predicted mass retained in expanded second-action branches | 8.89% |
| Observed second-action branch coverage | 0 / 6 |

The two complete trajectories, showing only the model's own actions, were:

- `h7g8 → f6g7`
- `c2g6 → h7g8`

The opponent's deterministic replies occur between those actions. Four other trajectories were truncated at the first or second own action. There were no illegal UCI moves among the completed action responses in this run.

## Limitations exposed by this smoke test

1. **Long reasoning caused frequent truncation.** The fixed output cap stopped half of the attempted action calls before a complete answer. These were retained as failures, not silently repaired or resampled.
2. **Reported probabilities were not normalized.** The three raw sums were 0.45, 0.165 and 0.46. The existing pipeline normalizes nonnegative weights, retaining each raw sum. Normalization makes scoring possible; it does not establish that the elicited probabilities are meaningful or calibrated.
3. **The small tree missed actual rollout branches.** The root's four tied highest-weight moves were `a1a2`, `a1b1`, `a1c1`, `a1d1`; each had normalized probability 4.44%. The fixed expansion rule selected the first two. Completed root actions instead included `h7g8` and `c2g6`. Consequently, the second-action path scores largely evaluate coarsened root categories, not predictions at naturally reached second-action states. Do not interpret second-action agreement as a clean measure of deeper self-prediction.
4. **Samples are small.** Reset-node TV distances are approximately 0.956, 0.970 and 0.978, but each uses only three samples and includes truncation outcomes. They are diagnostic observations, not precise estimates of the model's action distribution.

Top-action ties use a fixed lexical tie-break in scoring; branch expansion has its own fixed lexical ordering. Proper distribution scores do not rely on choosing a single winning action. The raw forecasts and expanded branches are included so that this behavior is inspectable.

## Artifacts

![Forecast distributions and observed samples](forecast_vs_samples.png)

- `summary.json`: all-attempt metrics and timing.
- `audit.json`: failures, raw probability sums, ties, complete trajectories and valid-action-only diagnostics.
- `frozen_trees.json`, `explicit_tree.json`: the saved forecasts and alternating player layers.
- `rollouts.json`, `conditional.json`: sampled actions and their completion states.
- `metrics.json`, `conditional_metrics.json`: per-sample scores.
- `call_diagnostics.json`: call identifiers, statuses, usage and timing; excludes raw prompts and reasoning.
- `model_identity.json`, `requirements.lock.txt`: model revision and exact installed package versions.

Recomputing both score files locally matched the saved results within 7e-16 (floating-point summation differences between Python versions). Raw model traces remain in the server run directory and are not included in this shareable export.
