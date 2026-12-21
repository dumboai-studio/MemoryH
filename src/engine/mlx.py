"""Private MLX child. Rust sends token IDs and owns all prompt/window semantics."""
import json
import sys

import mlx.core as mx
from mlx_lm.models.qwen3 import Model, ModelArgs


def load(folder, hashes):
    # matches(), EMBEDDING and SOURCE_HASHES come from the embedded model_weights.py.
    for name in ("config.json", "tokenizer.json", "model.safetensors"):
        if not matches(folder / name, hashes[name]):
            raise ValueError(f"unexpected MLX checkpoint: {folder / name}")
    config = json.loads((folder / "config.json").read_text())
    model = Model(ModelArgs.from_dict(config))
    weights = mx.load(str(folder / "model.safetensors"))
    # Qwen's embedding checkpoint omits the outer causal-LM module.
    model.load_weights([(k if k.startswith("model.") else "model." + k, v)
                        for k, v in weights.items()])
    model.eval()
    mx.eval(model.parameters())
    return model.model


def forward(model, rows, decision):
    # Right padding cannot affect the last real token in a causal transformer.
    lengths = [len(row) for row in rows]
    width = max(lengths)
    inputs = mx.array([row + [0] * (width - len(row)) for row in rows], mx.int32)
    last = mx.array(lengths) - 1
    hidden = model(inputs)[mx.arange(len(rows)), last].astype(mx.float32)
    if decision is None:
        return hidden / mx.linalg.norm(hidden, axis=-1, keepdims=True)
    return hidden @ decision


def infer(model, rows, decision):
    # Bound padded activations even when one long input shares a mixed batch.
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]), reverse=True)
    results = [None] * len(rows)
    start = 0
    while start < len(rows):
        count = min(32, max(1, 4096 // len(rows[order[start]])))
        indices = order[start:start + count]
        values = forward(model, [rows[i] for i in indices], decision)
        for i, value in zip(indices, values.tolist(), strict=True):
            results[i] = value
        start += count
    return results


def main():
    mx.set_cache_limit(256 << 20)
    encoder, ranker = sys.argv[1:3]
    if encoder:
        qwen = load(Path(encoder), EMBEDDING[2])
    if ranker:
        yuanbao = load(Path(ranker), SOURCE_HASHES)
        no, yes = map(int, sys.argv[3:5])
        # Yuanbao ties its output projection to its input embeddings.
        weights = yuanbao.embed_tokens.weight
        decision = weights[yes].astype(mx.float32) - weights[no].astype(mx.float32)
        mx.eval(decision)
    print("true", flush=True)
    for request in sys.stdin:
        kind, rows = json.loads(request)
        if kind == "embed":
            result = infer(qwen, rows, None)
        else:
            result = infer(yuanbao, rows, decision)
        print(json.dumps(result, allow_nan=False, separators=(",", ":")), flush=True)


try:
    main()
except Exception as error:
    print(json.dumps({"error": str(error)}), flush=True)
    sys.exit(1)
