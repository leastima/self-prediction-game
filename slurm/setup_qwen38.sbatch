#!/bin/bash
#SBATCH --job-name=qwen38-setup
#SBATCH --partition=agentic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:45:00
#SBATCH --comment=accept_cost
#SBATCH --output=logs/%x-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export LMOD_PAGER=cat PAGER=cat PYTHONDONTWRITEBYTECODE=1
module load python/3.11.9
: "${QWEN38_WORK:?New model/environment directory}"
: "${QWEN38_UV:?Existing uv executable}"
: "${UV_CACHE_DIR:?Existing package cache}"
if [[ -e "$QWEN38_WORK/venv" ]]; then echo 'Refusing to overwrite environment'; exit 1; fi
mkdir -p "$QWEN38_WORK/tmp"
export TMPDIR="$QWEN38_WORK/tmp"
export HF_HOME="$QWEN38_WORK/hf" HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=120
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
python -m venv "$QWEN38_WORK/venv"
"$QWEN38_UV" pip install --python "$QWEN38_WORK/venv/bin/python" --link-mode hardlink -r requirements-qwen38-server.txt
"$QWEN38_WORK/venv/bin/python" -m pip check
"$QWEN38_WORK/venv/bin/python" -m pip freeze > "$QWEN38_WORK/requirements.lock.txt"
"$QWEN38_WORK/venv/bin/python" -u - <<'PY'
import os,json,pathlib,shutil
from huggingface_hub import snapshot_download
root=pathlib.Path(os.environ['QWEN38_WORK'])
free=shutil.disk_usage(root).free
if free < 80_000_000_000:raise RuntimeError(f'Insufficient free space with reserve: {free} bytes')
revision='37561816e66b5b9153b1b64c10968c18c1e6f4a0'
print('Starting pinned Qwen3.8-27B download; weights approximately 55.6 GB',flush=True)
path=snapshot_download('Qwen/Qwen3.8-27B',revision=revision,max_workers=4,
    allow_patterns=['*.json','*.jinja','*.txt','*.model','*.tiktoken','*.safetensors'])
(root/'model.json').write_text(json.dumps(dict(model='Qwen/Qwen3.8-27B',revision=revision,path=path),indent=2))
from transformers import AutoTokenizer,AutoConfig
tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
cfg=AutoConfig.from_pretrained(path,local_files_only=True)
print('CONFIG_READY',cfg.model_type,'thinking tokens',tok.convert_tokens_to_ids('<think>'),tok.convert_tokens_to_ids('</think>'),flush=True)
PY
echo QWEN38_SETUP_COMPLETE
