# Qwen3-8B engineering verification — 2026-12-01

The probability-tree and independent-sampling pipeline completed on the original board. **All 21 actor decisions returned legal moves, and all six two-action trajectories completed.** This verifies the controlled action interface, not chess skill or accurate self-prediction.

## Changes and protocol

The original run often exhausted its 8,192-token allowance before producing a final action. The revised backend uses at most 2,048 thinking tokens, explicitly closes the thinking block, and reserves a separate final-answer allowance: 1,024 tokens for forecast JSON and 128 for a move. It handles the pinned checkpoint's chat template and vLLM's unparsed truncated thinking format. Each completed decoding phase is saved independently, including usage, so a later failure does not erase its record.

Reserved answer tokens alone were insufficient: an intermediate unconstrained run still continued analysis in the answer phase. The final actor decoder therefore selects exactly one move from the current board's legal UCI list. It receives no preferred move, engine score, or forecast distribution. The forecaster is explicitly told this actor policy. This changes the actor's distribution, so this run is **not a controlled accuracy comparison with the original unconstrained actor**. Legal-output rate is enforced by the interface and must not be presented as learned model capability.

Forecasts request relative likelihood weights in [0,1], which code normalizes while retaining raw sums. All legal moves are represented; missing keys, nonfinite values and zero total mass fail validation. These weights are elicited model predictions, not token probabilities or empirical action frequencies.

The experiment otherwise retains the original setup: Qwen3-8B, one board (`t2Zw8`), two own-action layers, two expanded moves per node, deterministic opponent, three forecast nodes, six independent rollouts, and three independent reset samples per node. All forecasts were frozen before any actor samples. Raw prompts and thinking stay outside this repository.

## Verification results

| Check | Result |
| --- | --- |
| Complete node forecasts | 3 / 3 |
| Complete legal actor decisions | 21 / 21 |
| Complete two-action trajectories | 6 / 6 |
| Final-answer truncations | 0 |
| Logical prediction/action calls | 24 |
| Local inference requests, including both phases | 48 |
| Input tokens | 74,790 |
| Output tokens | 50,628 |
| Total tokens | 125,418 |
| Experiment-loop wall time | 9m14s |
| GPU job wall time, including startup | 9m47s |

All 24 thinking phases reached their intentional 2,048-token limit. All 24 answer phases ended normally. Thinking-limit termination is part of the defined decoding policy; it is not counted as a failed final answer.

Inference code: commit `7fe307a`. Model revision: `b968826d9c46dd6066d109eabc6255188de91218`, BF16, vLLM 0.11.2, one L40S GPU. Temperature 0.6, top-p 0.95, top-k 20, deterministic per-sample/per-phase seeds. The GPU was released after the successful job. Ten offline tests passed; both metric files were independently recomputed from exported trees and samples within 1e-12.

The six own-action trajectories were:

- `h7d3 → d3h7`
- `h7g8 → d4d5`
- `h7g8 → c2h7`
- `h7g8 → d4d5`
- `h7g8 → h4g5`
- `h7g8 → d4c5`

Deterministic opponent replies occur between the listed own actions.

## Prediction remains weak

The root forecast assigned 38 moves the same maximum probability, about 2.55% each. Actual root samples were concentrated on `h7g8` (5/6) and `h7d3` (1/6). Root Brier was 0.9740; root reset-sample TV was 0.9745 (only three reset samples).

The existing top-1 scoring tie-break chooses the lexically last maximum, `h7g8`, giving **83.3% nominal root agreement**. This is a tie-breaking artifact, not a sharp forecast. Uniform random tie-breaking among the 38 maxima would give 1/38 expected agreement, about 2.63%, on these samples. Branch expansion instead uses lexical ascending order, selecting `a1a2` and `a1b1`; the separate fixed rules are retained for transparency. Distribution scores and the figure are more informative than this tied top-1 number.

The expanded second-action branches represented only 5.10% of predicted mass and covered 0/6 actual trajectories. Thus the saved second-action path score evaluates coarse `UNEXPANDED` categories; it cannot establish prediction quality at the actual future boards. Better probability elicitation and branch coverage remain research issues after the engineering repair.

![Forecast distributions versus independently sampled actions](forecast_vs_samples.png)

## Debugging record

Before the successful verification, one job failed before inference due to a GPU's uncorrectable ECC error; that node was excluded. Two short attempts exposed checkpoint-template compatibility issues. An intermediate unconstrained actor run was stopped after revealing continued analysis in the answer phase. These are separate debugging attempts and are not included in the successful-run token/time totals above. Their server logs remain preserved. No paid OpenAI inference was used.
