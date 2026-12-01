# Chess self-prediction trees

Predict a model's future chess-action distributions, then compare them with independently sampled behavior. The current smoke experiment uses **Qwen3-8B for both prediction and execution**, with one fixed reasoning configuration. It does not compare reasoning budgets.

## Completed smoke test

The [engineering verification](results/qwen8b_fixed_20261201/README.md) completed all 21 actor decisions and all six two-action trajectories in a 9m47s GPU job, using 125,418 tokens. It adds bounded thinking, a reserved final answer and constrained legal-action decoding. Probability forecasts remain weak; legality is an interface guarantee, not model skill.

The [2026-12-01 Qwen3-8B run](results/qwen8b_smoke_20261201/README.md) completed on one L40S GPU in 28m37s, with 21 calls and 156,327 tokens. The workflow ran end to end, but only 2/6 trajectories completed both own actions; 9/18 action calls were truncated. The report includes these failures, probability-normalization issues and tree-coverage limits.

## Protocol

1. Restore the board and observed move history (`CASE` in `tree_core.py`).
2. At each prospective self-action node, forecast a probability for every legal move. Expand the top two moves, applying a deterministic opponent reply after each one. Forecast depth is two **own actions**, not two individual plies.
3. Save and freeze all forecasts **before** any execution samples are generated.
4. Sample six independent two-action trajectories. The actor sees the current board, actual history, legal moves and opponent policy; it never sees the forecast tree or probabilities.
5. At each expanded self-action node, independently reset to that state/history and sample three more actions to check the conditional distribution.
6. Save the scores, raw requests/responses, usage, model revision and decoding configuration.

The internal tree indexes self-action prefixes. `explicit_tree.json` also records the intervening opponent layers. The opponent prioritizes immediate mate, captured material/promotion gain, check, then UCI lexical order. It is deterministic and is not an LLM or Stockfish.

The forecast is assembled through separate model calls at hypothetical states. This is **conditional self-prediction**, not a whole tree generated in one initial model response.

## Fixed Qwen setting

- Checkpoint: `Qwen/Qwen3-8B`; the downloaded Hugging Face revision is recorded.
- BF16 inference via vLLM 0.11.2.
- Thinking enabled; temperature 0.6, top-p 0.95, top-k 20.
- Fixed two-phase decoding: at most 2,048 thinking tokens, then an explicit `</think>` handoff and a reserved final-answer allowance (1,024 for forecast JSON; 128 for an action). Both API phases and their full token usage are logged. A thinking-phase length stop is expected; a final-answer length stop remains a failure.
- Unique reproducible seeds derived from each independent sample ID and decoding phase.
- Forecast final output uses a JSON schema containing all legal moves. The prompt explicitly requests relative likelihood weights in [0,1]; the program normalizes them and retains the original sum. Missing keys, nonfinite values and all-zero weights fail validation. These are model forecasts, not token log-probabilities.
- Actor final output is constrained to one of the current legal UCI moves and then validated. This is part of the actor policy, explicitly described to the forecaster. Legal-output rate is therefore an interface check, not a measure of chess skill. Any remaining invalid or truncated actions stay failures; they are not repaired or resampled silently.

The first archived run used a single 8,192-token allowance; the current protocol changes that decoding policy and is an engineering verification, not a controlled accuracy improvement claim.

## Local offline checks

Python 3.11 recommended:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest -v test_tree_core test_qwen_backend
```

These tests use fake responses and do not download model weights or call a paid API.

## Skipjack deployment

Clone this repository on Skipjack. Choose a personal directory on your project's scratch storage and your authorized Slurm account. Do not install or run inference on login nodes.

```bash
git clone https://github.com/leastima/self-prediction-game.git
cd self-prediction-game
mkdir -p logs
export QWEN_WORK=/path/to/your/personal/scratch/chess-qwen
sbatch --account=YOUR_ACCOUNT slurm/qwen_setup.sbatch
```

After setup completes (or use `--dependency=afterok:SETUP_JOB_ID`):

```bash
sbatch --account=YOUR_ACCOUNT slurm/qwen_smoke.sbatch
squeue --me
sacct -j JOB_ID --format=JobID,State,Elapsed,ExitCode
tail -f logs/qwen8b-tree-JOB_ID.log
```

Setup requests a CPU job. The smoke job requests one full GPU, starts vLLM on loopback, runs the experiment and shuts down the server on exit. Default GPU partitions are `a100,l40s,h200`; override with `--partition` as needed. A 20 GB MIG slice is not the default target for BF16 8B inference.

To expand every legal first action for the two-own-action horizon:

```bash
QWEN_FULL_TREE=1 sbatch --account=YOUR_ACCOUNT slurm/qwen_smoke.sbatch
```

For the current board this generates 42 forecast nodes (the root and 41 first-action successors), covering 1,363 joint own-action paths. The opponent still follows its fixed deterministic policy: this is complete for that policy and horizon, not a tree over every legal opponent response. Same-depth node forecasts run concurrently under the existing three-request limit. All forecasts freeze before six rollout samples. Full-tree mode does not add node-reset samples; sampling expansion is a separate step. `leaf_paths.json` exports every joint path, its probability and the board after the second own action. Zero-forecast-probability branches are retained. Add `--full-tree` when invoking the Python runner directly.

For a complete **single next-action** distribution after the observed opponent move, with 20 independent executions of the same state:

```bash
QWEN_FULL_TREE=1 QWEN_TREE_DEPTH=1 QWEN_ROLLOUT_DEPTH=1 QWEN_ROLLOUT_REPEATS=20 \
  sbatch --account=YOUR_ACCOUNT --partition=l40s slurm/qwen_smoke.sbatch
```

This retains all 41 root actions and samples only one own action after the fixed observed prefix (`d3h7`, opponent `g8f8`). It does not simulate another opponent reply or a second own action. For the requested full-tree-then-single-step protocol, set `QWEN_TREE_DEPTH=2` and keep `QWEN_ROLLOUT_DEPTH=1` with 20 repeats. All 42 forecast nodes, 1,363 leaf paths and a `tree_ready.json` validation checkpoint are saved before any actor samples begin. Prediction depth and evaluated horizon are recorded separately; unobserved later actions are not counted as failures.

For an already running local Qwen server:

```bash
python run_qwen_smoke.py \
  --base-url http://127.0.0.1:8000/v1 \
  --model-meta "$QWEN_WORK/model.json" \
  --run-dir runs/my_smoke
```

No OpenAI credentials are required for local Qwen inference. The backend adapter refuses non-loopback server addresses.

## Outputs and interpretation

Outputs live under `runs/qwen8b_smoke_JOB_ID/`:

- `manifest.json`, `model.json`, `requirements.lock.txt`: experiment identity and environment.
- `calls/`: durable raw calls, completion status and token usage.
- `frozen_trees.json`, `explicit_tree.json`: forecasts and alternating player layers.
- `rollouts.json`, `conditional.json`: actual sampled actions.
- `metrics.json`, `conditional_metrics.json`, `summary.json`: evaluation results.
- `server.log`, `gpu.txt`: serving and hardware information.

**Brier score** is the unnormalized multiclass score, with lower values better. At depth two it evaluates joint path probabilities over the retained/coarsened tree. Unexpanded probability mass is retained in explicit `UNEXPANDED` categories rather than renormalized away. NLL is clipped at probability 1e-12 and zero-probability events are flagged.

**Action agreement** compares the forecast marginal's top move with each sampled own action. Invalid outputs count as misses. **Coverage** distinguishes observed trajectories that enter expanded branches from the probability mass represented by the tree. **Conditional TV distance** compares each node's forecast with its independent reset-sample frequencies.

Six trajectories and three reset samples per node only establish that the pipeline runs. They do not establish calibrated probabilities, a general self-prediction capability, or a significant improvement over another model. The previous Luna experiment uses a different model/protocol configuration and is not a controlled comparison.

Raw experiment data, model weights, environments and secrets are excluded from Git by default.

To plot saved results without any additional inference:

```bash
pip install matplotlib numpy
python plot_smoke.py runs/qwen8b_smoke_JOB_ID
```

`python audit_results.py runs/qwen8b_smoke_JOB_ID` additionally reports truncations,
complete trajectories, raw probability sums, tied maxima and valid-action-only
diagnostics. The latter do not replace the all-attempt failure rates.

## References

- [Qwen thinking-budget handoff](https://github.com/QwenLM/Qwen3/blob/main/docs/source/getting_started/thinking_budget.md)
- [Qwen3-8B model card](https://huggingface.co/Qwen/Qwen3-8B)
- [Qwen deployment with vLLM](https://qwen.readthedocs.io/en/latest/deployment/vllm.html)
- [Skipjack job submission](https://docs.arch.jhu.edu/en/latest/1_Clusters/Skipjack/2_Slurm/Job_Submission.html)
