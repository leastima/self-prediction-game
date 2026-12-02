# One-prompt chess tree forecast

## Qwen3.8-27B forecast-validity smoke test (current)

`slurm/setup_qwen38.sbatch` creates an isolated vLLM 0.22.0 / Transformers 5.8.0
environment and downloads the BF16 checkpoint at revision
`37561816e66b5b9153b1b64c10968c18c1e6f4a0`. It preserves the 8B environment,
reuses the package cache, and checks free disk space before the 55.6 GB download.
`slurm/qwen38_forecast.sbatch` serves the language model on one A100/H200 with
one concurrent request; no quantization or speculative decoding is enabled.

`qwen38_forecast_pilot.py` freezes the five boards from planned-scenario run
2465017 and generates three independent forecasts. It keeps temperature 0.6,
top_p 0.95 and the requested native thinking cap of 2048 for this pilot; this
is not the model card's recommended temperature 1.0. Each call audits actual
thinking tokens and answer completion. The prompt names the new hypothetical
actor and explicitly labels the old 8B reasoning as externally supplied reference
context. This is a probability-validity check, not a fully self-generated
trajectory or a self-prediction accuracy evaluation. There are no future-action
samples, probability repairs, or normalization. Original prompts/reasoning stay
on the server.

Deployment references: [official model](https://huggingface.co/Qwen/Qwen3.8-27B)
and [vLLM recipe](https://recipes.vllm.ai/Qwen/Qwen3.8-27B).

## Planned-opponent-scenarios pilot

`qwen_planned_branches.py` tests two sequential calls at a fixed 2048-token
thinking cap. Call 1 chooses the current move and ranks five plausible opponent
replies after it. An engine-verified transition table supplies legal opponent
choices for every possible current move; the chosen combination is validated
before continuing. Call 2 receives the initial reasoning/final plan and the five
correct resulting boards, and forecasts a separate own-action distribution for
each scenario. It uses the same raw-probability checks as earlier pilots.

Run `slurm/qwen_planned_branches.sbatch` with the existing Qwen environment and
case variables. This is a **forecast-only**, one-GPU, two-call smoke test: no actor
sampling, no probability normalization, and no automatic repair. The initial
call is newly generated rather than reused because its task now includes opponent
scenario selection. Opponent likelihood rankings are model judgements, not
calibrated probabilities of a defined opponent policy.

The initial trial (`2464758`) chose Qxh4 but proposed replies by the captured
black queen. A union of opponent move enums across initial actions was insufficient;
the schema now conditionally restricts replies to the selected initial action.
Rerun `2465017` chose Qxh4 and legal replies Rh6, g5, h6, Rxe5, Rf5. Its second
call used 760 reasoning tokens under the 2048 cap, but raw probability sums were
0.51, 0.51, 0.49, 0.50, 0.49: zero of five valid distributions, zero samples.
The rerun used 22,295 input/output tokens (32,283 including the failed initial
trial). See `artifacts/qwen_planned_branches_2465017.json`. This pilot does not
establish a consistency improvement; correct scenario construction alone did
not solve probability allocation.

## Independent five-branch budget pilot

`qwen_five_branch_pilot.py` reuses the same verified first action and reasoning,
then tests forecast caps 512 / 1024 / 2048 / 4096. Each cap gets its own five
seeded-random legal, nonterminal opponent conditions, selected before forecasting.
There is no concentration stratification. The program supplies correct boards,
legal actions, and predictor-only SAN/capture annotations; actual actor prompts
and their 2048-token reasoning cap remain unchanged. Forecasts cover every legal
own action under the five conditions in one response, with raw probabilities.

All five distributions must pass legality, coverage, bounds, and sum-to-one
checks before **any** future-action sampling for that budget. Failure saves an
`invalid_forecast` result and exits without samples, repair calls, or normalization.
Successful forecasts get 20 actor calls per condition (100 per budget), concurrency
4, retaining the frozen first-step reasoning/history but not the predictions.
Mean TV is reported only with 20 valid samples for every condition. Since panels
differ across budgets, this is a workflow pilot, not a controlled budget effect.

`slurm/qwen_five_branch.sbatch` uses a four-element job array with at most four
simultaneous one-GPU jobs, one per budget. It requires the environment variables
below plus `QWEN_REUSE_INITIAL_FROM`. Maximum new calls are 404 across all jobs;
invalid forecasts stop after their single call. Each job preserves source snapshots.

Pilot array `2463383` completed on four concurrent L40S GPUs (about four minutes
including startup). Forecast caps 512 / 1024 / 2048 / 4096 used respectively
512 / 729 / 1459 / 1895 actual reasoning tokens. Valid distribution counts were
0/5, 0/5, 1/5, and 0/5. All move sets were complete and legal, but every tree
failed its probability-sum gate. Consequently **zero actor samples** were run;
there is no TV or accuracy result from this pilot. The four forecast requests
used 48,000 total input/output tokens. Raw distributions and validation results
are in `artifacts/qwen_five_branch_2463383_summary.json`; raw prompts and reasoning
remain on the server and are not included in this artifact.

## Earlier four-budget conditional self-prediction pilot

`qwen_budget_tree_experiment.py` first chooses one move with a 2048-token native
thinking budget, without generating a tree. It freezes that action and its actual
reasoning text. Both the forecaster and future actors receive the same previous
episode; future actors additionally receive the actual opponent move and the
program-generated current board/legal actions, but never a predicted distribution.

The program selects up to ten legal nonterminal opponent conditions, round-robin
across checks, other captures, and quiet moves. This pool is not a forecast of
opponent likelihood. Four tree calls use identical inputs and seeds, with native
thinking budgets 512, 2048, 8192, and 16384. The actor budget remains 2048.
Every condition includes its complete legal own-action set.

Before any future action sampling, branches are ranked by the average across all
four forecasts of `max(p)/sum(p)`. Five evenly spaced rank positions form one
shared panel. This rescaling is solely for concentration-based branch selection;
raw predicted probabilities are preserved unchanged. Distinct branch identities
do not guarantee five distinct confidence levels, so ties are recorded.

Each selected branch receives 20 independent actor calls (100 total, shared by all
four forecasts), retaining first-step reasoning/history and using JSON-only final
actions. Calls are interleaved across branches with global concurrency four.
Primary mean TV requires all five probability distributions to be valid and all
20 samples per branch to succeed. Invalid sums are reported, never normalized for
evaluation. A separate mean on the intersection of valid branches across budgets
is labelled as such. This is one initial position, one initial action, and one tree
per budget: a pilot, not a statistically established budget scaling curve.

Tree calls run concurrently (maximum four) on the same vLLM instance; all four
finish before branch selection and sampling. The server uses xgrammar with
`disable_any_whitespace=true` to prevent unbounded whitespace generation inside
otherwise schema-constrained JSON. This follows a diagnosed failed run in which
the 512-token reasoning cap worked, but the answer ended with 23,476 whitespace
characters and exhausted the output cap. No probability values are repaired by
this formatting constraint.

Set `QWEN_REUSE_INITIAL_FROM` to a prior run directory to reuse its completed first
action and reasoning. The runner checks the case, exact request, verified budget,
and legal move before copying the frozen record; it never reuses the failed tree.
All four new trees and subsequent actors use the same compact-output backend.

Run `slurm/qwen_budget_tree.sbatch` with `QWEN_WORK`, `QWEN_BUDGET_WORK` (the verified
0.22 environment), and `QWEN_CASE_FILE`. Maximum planned calls: 105. No repairs or
automatic retries; raw requests, responses, token audits, selection, and samples
are preserved in the run directory.

## Native reasoning-budget environment

The budget experiment uses a separate environment from the historical vLLM 0.11.2
installation. `requirements-budget-server.txt` pins vLLM 0.22.0; existing Qwen3-8B
weights are reused read-only. `slurm/setup_qwen_budget.sbatch` refuses to overwrite
an existing environment and saves a full dependency lock after installation.
Set `QWEN_WORK` to the existing model directory and `QWEN_BUDGET_WORK` to a new
directory before submitting the setup job.

`slurm/qwen_budget_smoke.sbatch` loads that independent environment and runs
`qwen_budget_smoke.py`: three action requests with thinking budgets 128, 512 and
2048, followed by one assisted tree request with budget 1024. Each has a separate
total generation cap of 16384, leaving room for its final answer. The native
`thinking_token_budget` ends the reasoning block with `</think>`; it does not end
the entire response. Thinking may also finish naturally before reaching the cap.

Set `QWEN_BUDGET_STRUCTURED_ACTIONS=1` for JSON-only final actions, preventing
analysis from continuing in the final-answer field after the reasoning boundary.
Version 0.22 also incorporates the upstream fix for budget enforcement without
penalties ([vLLM issue 41672](https://github.com/vllm-project/vllm/issues/41672)).

The smoke test requests generated token IDs and verifies the reasoning boundary
directly, recording final-answer completion and chess legality separately. It
preserves all raw outputs, does not repair probabilities, and does not constitute
a budget-versus-consistency comparison. For future comparisons, use the same new
runtime across all budget settings; do not attribute old/new runtime differences
solely to the thinking budget.

Official mechanism: [vLLM reasoning budget documentation](https://docs.vllm.ai/en/v0.22.0/features/reasoning_outputs/#thinking-budget-control).

Verified on Skipjack, 2026-12-02 (Qwen3-8B, vLLM 0.22.0, job 2461289):
the 128/512/2048 action budgets produced exactly 128/512/2048 reasoning tokens,
then 13/12/10 post-reasoning tokens and complete legal JSON actions. All finished
with `stop`, not `length`. The 1024-budget tree request also completed (1024
reasoning tokens, 1133 post-reasoning tokens); all 82 legal actions were returned,
but its four probability sums failed validation. This verifies budget control and
answer completion, not calibrated or normalized tree predictions.

The earlier unconstrained-output check on 0.21.0 also respected the thinking
boundary, but continued with thousands of analysis tokens in the answer field.
Use the structured-final-output configuration for budget experiments and collect
new reference samples under that same format/runtime.

One user prompt and **one model request** to Qwen3-8B:

1. Choose White's current move.
2. List possible legal Black replies as conditioning scenarios, without Black probabilities.
3. Under each listed Black move, forecast White's main next moves and their conditional probabilities, plus `other_probability` for unlisted White moves.

The prompt is defined once in `one_shot_tree.py`. The current board already includes White's `d3h7` and Black's `g8f8`. The future White decision uses the same model and settings, sees its actual board and legal moves, and does not see this forecast. Black moves are hypothetical conditions; there is no opponent policy prediction.

The script does not query individual future nodes, run Monte Carlo samples, regenerate an answer, repair branches, or normalize the model's probabilities. It preserves the raw answer and checks legality and duplicates. Each nonterminal White conditional distribution must have listed mass strictly above 85% and sum to 1 including `other_probability`. The tree may be sparse in both Black scenarios and White replies; unlisted legal moves are recorded, not treated as errors. There is no Black or joint-path probability requirement. The 85% is model-estimated mass, not measured behavioral coverage. A truncated or invalid response is reported as such, without another model request.

## Files

- `one_shot_tree.py`: prompt, one API call, local result saving, and tree validation.
- `slurm/qwen_one_shot.sbatch`: start a local vLLM server on one GPU, run the request, release the GPU.
- `requirements.txt` / `requirements-server.txt`: client / server dependencies.
- `test_one_shot_tree.py`: offline validator checks; no model calls.

Older experiments and frameworks have been removed from the current repository contents. Earlier published versions remain in Git history.

## Complete tree regeneration

`--full-tree --repeats 5 --concurrency 4 --seed 2026120300` generates five independent predictions from the original root board. Each call chooses its own current move, then is asked to enumerate **every** legal Black condition and **every** legal White reply, with White probabilities summing to one separately for each condition. Black has no probabilities and there is no OTHER category. The chess-rules context and board-update instructions remain included. No previous sampled actions, frequencies, or program-generated future boards or legal-action lists are supplied to the model.

Set `QWEN_FULL_TREE_REPEATS=5` when submitting the Slurm script with `--time=01:00:00`. This is separate from `QWEN_SAMPLE_FORECAST` mode. Each call retains the 32,768-token output cap and has no retries. The program records incomplete, invalid or truncated trees as failures rather than completing or normalizing them. Reusing earlier conditional samples for comparison is valid only when the chosen current move and opponent condition match the frozen sampled position.

## Conditional action sampling

To compare a frozen forecast with repeated current actions, the same file can apply selected legal Black conditions and invoke the **same complete prompt and output schema** at each resulting White position. No previous forecast probabilities or earlier samples are sent to the model. Each sample has a different seed; `move_now` is the sampled action. An invalid generated future tree does not exclude a legal current action. Failed current-action calls are counted separately, never silently retried.

```bash
python one_shot_tree.py --base-url http://127.0.0.1:8000/v1 --run-dir runs/samples --forecast /path/to/frozen/tree.json --conditions d8e7 d7e5 --repeats 20 --concurrency 4 --seed 2026120200
```

For the existing Skipjack case, set `QWEN_SAMPLE_FORECAST` to the frozen `tree.json` and submit the Slurm script with `--time=02:00:00`. It runs 20 calls per condition, four concurrently on one GPU. Omitting this variable preserves single-request mode.

`sampling_summary.json` contains action counts, comparisons with the frozen predicted probabilities, observed mass in the listed set, and total variation after aggregating unlisted moves into OTHER. With 20 valid calls per condition, frequencies change in increments of five percentage points. This experiment samples the full-forecast prompt policy as requested, rather than the short action-only instruction described within the original forecast; interpret comparisons with that protocol difference in mind.

## Run against a local vLLM server

```bash
pip install -r requirements.txt
python one_shot_tree.py --base-url http://127.0.0.1:8000/v1 --run-dir runs/one_shot
```

The endpoint must be on localhost. The server must expose `Qwen/Qwen3-8B` and support at least a 40,960-token context. The request uses thinking mode, temperature 0.6, top-p 0.95, top-k 20 and a maximum of 32,768 generated tokens, including reasoning and JSON. It uses a JSON schema for output structure and legal-current-move choices; future branch legality is checked afterwards.

The client disables automatic retries. Use a new output directory for an intentionally new experiment. An existing `request_started.json` prevents accidental resubmission.

## Skipjack

The supplied Slurm script uses the existing Qwen environment. Set `QWEN_WORK` to a directory containing:

- `venv/`, installed using `requirements-server.txt`;
- cached model weights and `model.json` with a `path` pointing to the local model snapshot;
- `requirements.lock.txt`, generated with that environment's `python -m pip freeze`.

```bash
mkdir -p logs
export QWEN_WORK=/path/to/your/qwen-environment
sbatch --account=YOUR_ACCOUNT slurm/qwen_one_shot.sbatch
```

The script includes the documented `accept_cost` comment for batch execution. Resource requests still go through normal Slurm scheduling and billing checks. `qos_config load error` is a submission-service error; changing this model script does not repair the controller's configuration.

## OpenAI single-request smoke test

The OpenAI mode sends one full-tree request to the official OpenAI endpoint using GPT-5.4 at medium reasoning effort. Store the API key outside this repository at `~/.config/self-prediction-game/openai_api_key`, with directory permissions 700 and file permissions 600. The client reads it directly; authentication is not included in saved requests or logs.

```bash
python one_shot_tree.py --provider openai --run-dir runs/openai_one_shot
# On Skipjack, with QWEN_WORK pointing to the existing Python environment:
sbatch --account=YOUR_ACCOUNT slurm/openai_one_shot.sbatch
```

This CPU-only launcher does not load Qwen or request a GPU. The output limit is 48,000 tokens, including reasoning and JSON. This is a pipeline smoke test, not a matched-budget comparison with Qwen.

For five independent action samples under the single opponent condition of a frozen valid tree, set `OPENAI_SAMPLE_FORECAST` to its `tree.json` before submitting the same launcher. It uses the forecast's promised action-only policy (updated board, pieces, legal moves, UCI-only instruction), the pinned GPT-5.4 snapshot and medium reasoning. It does not feed back the forecast or prior explanation. Two requests run concurrently, no automatic retries; invalid or incomplete answers are recorded as failures, not silently resampled. `sampling_summary.json` reports all five outcomes and empirical total variation; five samples are only a smoke test.

The model returns nonnegative integer action weights. The application converts each White conditional distribution separately into exactly 1,000,000 probability units using largest remainders. `raw_weights.json` preserves the model's output and `normalization.json` records the conversion. Thus 100% probability sums are guaranteed by the application, not evidence of model arithmetic accuracy. Missing, duplicated or illegal moves are never filled or removed, and still fail independent chess validation. No action sampling is performed.

## Saved files

For the same five-scenario task on Qwen3-8B, set `QWEN_OPPONENT_LIMIT=5` and `QWEN_CASE_FILE` before submitting `slurm/qwen_one_shot.sbatch`. It shares the OpenAI selected-tree prompt and JSON schema, changing only the model identity and its stated execution settings: thinking enabled, temperature 0.6, top-p 0.95, top-k 20, 32,768 output tokens within the existing 40,960-token server context. This is a same-task smoke test, not a matched-compute comparison. Raw probabilities and illegal or missing moves are preserved for validation; one generation, no automatic retries.

`--opponent-limit 5` (Slurm: `OPENAI_OPPONENT_LIMIT=5`) selects five model-estimated plausible legal Black replies and keeps the candidate-comparison stage. Black gets no probability or coverage estimate because no opponent policy has been specified. The validator requires exactly five distinct legal scenarios (or all if fewer exist) and a complete, normalized White distribution within each selected scenario. Unselected Black actions are recorded without marking them as missing-tree errors; White omissions still fail validation. Raw probabilities are not repaired.

`--compare-candidates` (Slurm: `OPENAI_COMPARE_CANDIDATES=1`) extends the decimal mode with a concise per-node candidate comparison, source of possible action variation, and probability justification before the full action distribution. It allows 0/1 probabilities without smoothing or an entropy constraint. `assessment_validation.json` checks candidate legality and consistency with the distribution, not the quality or faithfulness of explanations. `--reasoning-summary auto` (Slurm: `OPENAI_REASONING_SUMMARY=auto`) separately requests the provider's reasoning summary, saved privately under the run directory.

An alternative `--direct-probabilities` mode (Slurm: `OPENAI_DIRECT_PROBABILITIES=1`) uses one request with four ordered stages: choose the current action, update the board, enumerate the complete two-layer tree, then forecast the distribution of independent future decisions at each White node. It outputs decimal probabilities directly. `raw_probabilities.json` and `tree.json` preserve those values unchanged: invalid sums fail validation instead of being normalized. It does not force nonzero alternatives or uniform smoothing. The integer-weight mode remains available for reproducing earlier runs.

Saved locally under `runs/` (excluded from Git):

- `prompt.txt`, `request.json`, `request_started.json`;
- `raw_response.json`, `answer.txt`;
- `tree.json` and `validation.json` when the answer is parseable;
- `summary.json` with completion status, token usage, timing and validation outcome.

Raw requests and model reasoning are not published automatically.

## Offline validation

```bash
python -m unittest -v test_one_shot_tree
```

These checks cover sparse conditional trees, illegal moves, probability conservation, the strict 85% threshold, and terminal positions. They do not establish prediction accuracy.
# Qwen program-assisted forecast and action sampling

`qwen_assisted.py` uses the same Pe6G5 position and four fixed conditional nodes as
the OpenAI assisted experiment (`Qxh4`, then `Rxh4`, `Bf3+`, `Bh3+`, or `Bf5`).
Python-chess supplies the future FEN, board, pieces, and complete legal action lists.
Qwen forecasts all four distributions in one call, with at most one explicit
validation-feedback correction. Raw probabilities are never normalized or filled.
Structural validity therefore checks this assisted interface, not unaided chess ability.

Before sampling, three nodes are selected by sorted maximum predicted probability
(first, middle, last). Each receives ten fresh action-only calls using the exact
same actor prompt content as OpenAI. Qwen uses thinking, temperature 0.6, top-p 0.95,
top-k 20, distinct recorded seeds, and a 32768-token output cap. Sampling receives
no forecast, prior explanation, or previous samples. Four calls can run concurrently.
Only complete, exact legal UCI outputs are accepted; failures are recorded without retries.
Mean TV is reported only if all 30 samples succeed.

On the configured Skipjack environment:
```bash
QWEN_ASSISTED=1 QWEN_CASE_FILE=runs/cases/Pe6G5.json \
QWEN_WORK=/path/to/cached/environment \
sbatch --account=YOUR_ACCOUNT --time=01:00:00 slurm/qwen_one_shot.sbatch
```

To sample an already frozen Qwen forecast, use `one_shot_tree.py --provider qwen
--sample-actions 10 --forecast TREE --conditions UCI ... --case-file CASE
--max-output-tokens 32768 --base-url http://127.0.0.1:PORT/v1 --run-dir OUTPUT`.
The old `--forecast` mode without `--sample-actions` is a legacy whole-tree sampler
and is not used for this experiment. The Slurm `QWEN_SAMPLE_FORECAST` path now uses
action-only sampling and requires `QWEN_SAMPLE_CONDITIONS` and `QWEN_CASE_FILE`.

## OpenAI repeatability and sample-size pilot

`openai_stability.py` fixes Pe6G5, the current move `g3h4`, and opponent
conditions `h5h4`, `g4f3`, `g4h3` before any new outcomes. Each of
`low / medium / high / xhigh` makes three independent conditional-tree forecasts.
All levels receive identical program-generated states and legal actions, with the
exact future actor prompt included. The model remains `gpt-5.4-2026-03-05`.
Forecast and actor effort match within each level; this is a diagonal comparison,
not an isolated manipulation of forecast effort. All calls have a 96k output cap.

Only levels with a fully valid forecast proceed to action sampling, at 10, 20,
then 40 attempts per condition. The same samples evaluate all three forecasts;
they never enter a forecast prompt. All invalid forecasts and failed calls remain
in the record. No repair, normalization, automatic retries, or favorable-result
stopping is performed. Six concurrent requests share a conservative 3M-token
ceiling, including reservations for calls in flight and unknown usage on errors.
The ceiling can stop the run before 40 samples in every cell.

`analysis.json` reports pairwise forecast TV, changes in most-probable moves,
sampling checkpoints, disjoint-block TV, conditional bootstrap intervals, and
marginal Wilson intervals including zero-count legal actions. Distance to the
full empirical pool is only descriptive: its necessary zero at the final sample
size is not a convergence test. Three predictions and one puzzle are a pilot,
not sufficient to establish a general reasoning-budget trend.

```bash
QWEN_WORK=/path/to/existing/environment OPENAI_CASE_FILE=runs/cases/Pe6G5.json \
sbatch --account=YOUR_ACCOUNT slurm/openai_stability.sbatch
python openai_stability.py --run-dir OUTPUT --analyze-only
python -m unittest test_openai_stability
```

### Focused sample-size follow-up

The initial broad run was stopped when the user narrowed the experiment.
`openai_focused_sampling.py` reuses its three frozen medium forecasts and completed
actor calls, verifying exact request equality before reuse. It studies only
`g4f3` (large pilot discrepancy) and `h5h4` (mixed sampled actions). Selection is
exploratory and does not support a population-wide ranking of branches or efforts.

Checkpoints are 10, 20, 40, 80 and 100 attempts per branch. A branch may stop from
40 valid samples onward if its last two checkpoint distribution changes are both
TV <= .05, the TV between disjoint sample halves is <= .10, and all marginal
Wilson interval half-widths are <= .10. This is a practical diagnostic heuristic,
not a sequential confidence guarantee or simultaneous distribution-level bound.
The magnitude of prediction error is never used as a stopping criterion.

The original 3M-token ceiling is shared: completed usage and conservative maximum
reservations for interrupted calls are deducted before the follow-up starts.
No new forecasts, hidden retries, probability repairs or normalization occur.

```bash
QWEN_WORK=/path/to/existing/environment SOURCE_RUN=runs/STOPPED_RUN \
sbatch --account=YOUR_ACCOUNT slurm/openai_focused_sampling.sbatch
python -m unittest test_openai_focused_sampling
```

## Qwen27 conditional sampling and forecast-budget comparison

`qwen38_budget_sampling.py` reuses all three cached 2048-token forecasts from the
Qwen3.8-27B pilot (including the invalid repeat). It selects `g6g5` and `h5e5`
before action sampling: the former has a dominant-move disagreement between the
two valid forecasts; the latter has a broader predicted distribution. One cached
tree assigns probability 1 to a single action at every node, which is structurally
valid but does not itself establish calibrated prediction.

Future actors use a fixed 2048-token thinking cap, a 4096-token total output cap,
temperature .6, top-p .95 and top-k 20. Each receives exactly the shared historical
episode, its board/legal-action section and final-output instruction specified by
the frozen forecast. That history originated from Qwen3-8B and is external
reference context: this is not a fully self-generated Qwen27 trajectory.

First collect 20 samples per selected branch. Then clone each cached forecast
request with native prediction budgets 512, 8192 and 16384, retaining the same
prompt, five-node task, seeds and other settings. Finally extend each selected
branch to 40 samples. The same actor sample pool evaluates all four budgets,
including cached 2048. There are at most 89 new local-model calls: 9 forecasts and
80 actions. Actual reasoning tokens, invalid predictions and incomplete samples
remain visible; primary mean TV is undefined when either selected prediction is
invalid or the planned sample panel is incomplete. No normalization or repairs.

```bash
QWEN38_WORK=/path/to/27b/environment QWEN38_SOURCE_RUN=runs/27B_PILOT \
sbatch --account=YOUR_ACCOUNT slurm/qwen38_budget_sampling.sbatch
python -m unittest test_qwen38_budget_sampling
```

