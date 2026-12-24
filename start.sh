#!/usr/bin/env bash
set -euo pipefail
cd /home/lorenzo/ltx-dwd-lab
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PYTHON="/run/media/lorenzo/Storage4 500GB/FeymanField-standalone/vendor/feyman-engine/app/env/bin/python"
exec "$PYTHON" server.py
