#!/bin/bash
#SBATCH --job-name=qwen8b-setup
#SBATCH --partition=med
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
: "${QWEN_WORK:?Set QWEN_WORK to a personal scratch directory before sbatch}"
export QWEN_WORK LMOD_PAGER=cat PAGER=cat
module load python/3.11.9
export HF_HOME="$QWEN_WORK/hf"
export PIP_CACHE_DIR="$QWEN_WORK/pip-cache"
mkdir -p "$QWEN_WORK"
if [[ ! -x "$QWEN_WORK/venv/bin/python" ]]; then python -m venv "$QWEN_WORK/venv"; fi
"$QWEN_WORK/venv/bin/python" -m pip install --disable-pip-version-check -r requirements-server.txt
"$QWEN_WORK/venv/bin/python" - <<'PY'
import json, os, time
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download
info = HfApi().model_info('Qwen/Qwen3-8B')
for attempt in range(4):
    try:
        path = snapshot_download('Qwen/Qwen3-8B', revision=info.sha,
            allow_patterns=['*.json', '*.safetensors', '*.txt', '*.jinja', '*.model'], max_workers=1)
        break
    except Exception:
        if attempt == 3: raise
        delay = 30 * 2**attempt
        print(f'Download interrupted; retrying cached download after {delay}s', flush=True)
        time.sleep(delay)
root = Path(os.environ['QWEN_WORK'])
(root/'model.json').write_text(json.dumps(dict(repo='Qwen/Qwen3-8B', revision=info.sha, path=path), indent=2))
print('MODEL_READY', path)
PY
"$QWEN_WORK/venv/bin/python" -m pip freeze > "$QWEN_WORK/requirements.lock.txt"
echo SETUP_COMPLETE
