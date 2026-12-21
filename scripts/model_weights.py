"""Pinned original weights and tokenizers for the Qwen export tools."""
import hashlib
from pathlib import Path

MODEL = "Yuanbao-Search/Yuanbao-Reranker-0.6B"
REVISION = "0101299a7937a016848d8d55b092f6e31cfa312d"


def pinned(role):
    files = Path(__file__).with_name("model-weights.sha256").read_text().splitlines()
    return {
        Path(name).name: digest
        for digest, name in map(str.split, files)
        if name.startswith(role + "/")
    }


SOURCE_HASHES = {
    **pinned("yuanbao"),
    "tokenizer_config.json": "397bdca5697f44ab70a567f196203e396fc904b1891bb79fc107e304fb3d8f2c",
}

EMBEDDING = (
    "Qwen/Qwen3-Embedding-0.6B",
    "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
    {
        **pinned("qwen"),
        "tokenizer_config.json": "253153d0738ceb4c668d2eff957714dd2bea0b56de772a9fdccd96cbf517e6a0",
    },
)


def matches(path, digest):
    if not path.is_file():
        return False
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest() == digest


def prepare_source(stage, preferred, model=MODEL, revision=REVISION, hashes=SOURCE_HASHES):
    from huggingface_hub import hf_hub_download, try_to_load_from_cache

    for name, digest in hashes.items():
        local = preferred / name if preferred else None
        if local is None or not matches(local, digest):
            cached = try_to_load_from_cache(model, name, revision=revision)
            if isinstance(cached, str) and matches(Path(cached), digest):
                local = Path(cached)
            else:
                local = Path(
                    hf_hub_download(
                        model,
                        name,
                        revision=revision,
                        force_download=isinstance(cached, str),
                    )
                )
                if not matches(local, digest):
                    raise ValueError(f"{name} does not match {model}@{revision}")
        (stage / name).symlink_to(local.resolve())
