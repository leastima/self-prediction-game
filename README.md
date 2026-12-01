# One-prompt chess tree forecast

One user prompt and **one model request** to Qwen3-8B:

1. Choose White's current move.
2. Forecast Black's next moves and their probabilities.
3. Under each Black move, forecast White's next moves and their conditional probabilities.

The prompt is defined once in `one_shot_tree.py`. The current board already includes White's `d3h7` and Black's `g8f8`. Both players are assumed to be instances of the same model trying to choose good legal moves. No deterministic opponent policy is imposed.

The script does not query individual future nodes, run Monte Carlo samples, regenerate an answer, repair branches, or normalize the model's probabilities. It preserves the raw answer and checks legality, missing moves, duplicates, and each sibling distribution's sum. A truncated or invalid response is reported as such, without another model request.

## Files

- `one_shot_tree.py`: prompt, one API call, local result saving, and tree validation.
- `slurm/qwen_one_shot.sbatch`: start a local vLLM server on one GPU, run the request, release the GPU.
- `requirements.txt` / `requirements-server.txt`: client / server dependencies.
- `test_one_shot_tree.py`: offline validator checks; no model calls.

Older experiments and frameworks have been removed from the current repository contents. Earlier published versions remain in Git history.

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

## Outputs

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

These checks cover legal complete trees, omitted branches, and separate normalization under each opponent move. They do not establish model performance.
