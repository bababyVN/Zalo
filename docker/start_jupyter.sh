#!/bin/bash
set -euo pipefail
cd /code
export LD_LIBRARY_PATH="$(python3 -c 'import site; from pathlib import Path; print(":".join(str(p) for s in site.getsitepackages() for p in Path(s).glob("nvidia/*/lib")))'):${LD_LIBRARY_PATH:-}"
exec jupyter lab --port=9777 --ip=0.0.0.0 --allow-root --no-browser --IdentityProvider.token=zac2026
