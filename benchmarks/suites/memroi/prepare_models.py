"""Prepare the Apple Silicon benchmark dependencies using MemoryH's pinned tooling."""
import argparse
import importlib.util
import os
from pathlib import Path
import platform
import sys

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("engine", type=Path)
args = parser.parse_args()
engine = args.engine.resolve(strict=True)
if (platform.system(), platform.machine()) != ("Darwin", "arm64"):
    raise SystemExit("The published recipe was tested on Apple Silicon macOS.")
for key in list(os.environ):
    if key.startswith(("MEMORYH_", "OPENAI_", "ANTHROPIC_")) or key == "ONNX_RUNTIME_LIB":
        del os.environ[key]
ggml = engine / "target/qwen-ggml-q8"
for weight in ("qwen-embedding.gguf", "yuanbao.gguf"):
    if not (ggml / weight).is_file():
        raise FileNotFoundError(f"Run scripts/prepare-ggml.py --precision q8_0 first: {weight}")
os.environ["MEMORYH_ENCODER_MPS_DIR"] = str(ggml)
os.environ["MEMORYH_YUANBAO_MPS_DIR"] = str(ggml)
sys.path.insert(0, str(engine / "scripts"))
spec = importlib.util.spec_from_file_location(
    "scann_prepare", engine / "benchmarks/suites/scann/benchmark-scann.py"
)
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)
bench.prepare(engine / "target/memoryh-models", example="locomo_runner")
