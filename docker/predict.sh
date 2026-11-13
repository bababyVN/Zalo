#!/bin/bash
set -euo pipefail
cd /code
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONHASHSEED=42
export LD_LIBRARY_PATH="$(python3 -c 'import site; from pathlib import Path; print(":".join(str(p) for s in site.getsitepackages() for p in Path(s).glob("nvidia/*/lib")))'):${LD_LIBRARY_PATH:-}"
exec python3 -m lifemate.offline_infer --data /data --output /result/submission.jsonl "$@"
