#!/usr/bin/env bash
# Optional Apple Silicon runtime, installed outside the release and memory store.
set -euo pipefail
if [[ "$(uname -sm)" != "Darwin arm64" ]]; then
  echo "MLX requires an Apple Silicon Mac" >&2
  exit 1
fi
root="${1:-${MEMORYH_MODEL_DIR:-$HOME/.cache/memoryh/models}}"
mkdir -p "$root"
python="$root/mlx/bin/python"
if [[ ! -x "$python" ]]; then
  uv venv --no-project --python 3.12 "$root/mlx"
fi
uv pip install --python "$python" --only-binary :all: mlx==0.33.0 mlx-lm==0.32.2
"$python" -I -B - "$(dirname "$0")" "$root" <<'PY'
from pathlib import Path
import sys

from huggingface_hub import hf_hub_download

sys.path.insert(0, sys.argv[1])
from model_weights import EMBEDDING, MODEL, REVISION, SOURCE_HASHES, matches

for directory, (model, revision, hashes) in (
    ("qwen", EMBEDDING),
    ("yuanbao", (MODEL, REVISION, SOURCE_HASHES)),
):
    folder = Path(sys.argv[2]) / directory
    for name in ("config.json", "tokenizer.json", "model.safetensors"):
        path = folder / name
        if not path.exists():
            hf_hub_download(model, name, revision=revision, local_dir=folder)
        if not matches(path, hashes[name]):
            raise SystemExit(f"{path} does not match {model}@{revision}. Check the model directory.")
    print(f"Verified {model} in {folder}")
PY
