"""Fetch only the official safetensors model and tokenizer, pinned to one revision."""

import hashlib
from pathlib import Path

import requests

root = Path(".local/e5")
root.mkdir(parents=True, exist_ok=True)
repo = "intfloat/multilingual-e5-small"
info = requests.get(f"https://huggingface.co/api/models/{repo}?blobs=true", timeout=40)
info.raise_for_status()
meta = info.json()
rev = root / "revision"
if not rev.exists():
    rev.write_text(meta["sha"])
assert rev.read_text() == meta["sha"]
for item in meta["siblings"]:
    name = item["rfilename"]
    if name not in (
        "config.json",
        "model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "sentencepiece.bpe.model",
        "modules.json",
        "1_Pooling/config.json",
        "sentence_bert_config.json",
    ):
        continue
    path = root / name
    path.parent.mkdir(exist_ok=True)
    if path.exists() and path.stat().st_size == item["size"]:
        continue
    print(name, flush=True)
    tmp = path.with_suffix(".part")
    with requests.get(
        f"https://huggingface.co/{repo}/resolve/{meta['sha']}/{name}",
        stream=True,
        timeout=100,
    ) as r:
        if not r.ok:
            raise RuntimeError(r.status_code)
        with tmp.open("wb") as f:
            for chunk in r.iter_content(1048576):
                f.write(chunk)
    assert tmp.stat().st_size == item["size"]
    if "lfs" in item:
        assert (
            hashlib.file_digest(tmp.open("rb"), "sha256").hexdigest()
            == item["lfs"]["sha256"]
        )
    tmp.replace(path)
