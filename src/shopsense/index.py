import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(".local")
MODEL = ROOT / "e5"
DATA = Path("data/sample_products.csv")


def read_data():
    frame = pd.read_csv(DATA)
    if frame.isna().any().any() or not frame.asin.str.fullmatch("[A-Z0-9]{10}").all():
        raise ValueError("Invalid catalog row")
    return frame.drop_duplicates("asin").reset_index(drop=True)


def version():
    return hashlib.sha256(
        DATA.read_bytes() + (MODEL / "revision").read_bytes() + b"passage-title-v1"
    ).hexdigest()[:16]


def encoder():
    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(min(4, os.cpu_count() or 1))
    if not (MODEL / "model.safetensors").exists():
        raise RuntimeError("Run fetch_model.py before indexing")
    return SentenceTransformer(
        str(MODEL.resolve()), local_files_only=True, device="cpu"
    )


def collection():
    import chromadb
    from chromadb.config import Settings

    client = chromadb.PersistentClient(
        path=str(ROOT / "chroma"), settings=Settings(anonymized_telemetry=False)
    )
    return client.get_or_create_collection(
        "e5-" + version(), embedding_function=None, metadata={"hnsw:space": "cosine"}
    )


def build():
    start = time.perf_counter()
    df = read_data()
    model = encoder()
    db = collection()
    state = ROOT / (version() + ".json")
    elapsed = json.loads(state.read_text())["seconds"] if state.exists() else 0
    existing = set(db.get(include=[])["ids"])
    pending = df[~df.asin.isin(existing)].sort_values(
        "title", key=lambda x: x.str.len()
    )
    for i in range(0, len(pending), 256):
        block = pending.iloc[i : i + 256]
        texts = ("passage: " + block.title).tolist()
        vec = model.encode(
            texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False
        )
        db.upsert(
            ids=block.asin.tolist(),
            embeddings=vec,
            metadatas=block.to_dict("records"),
            documents=texts,
        )
        tmp = state.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(
                dict(seconds=elapsed + time.perf_counter() - start, count=db.count())
            )
        )
        tmp.replace(state)
        print(db.count(), len(df), flush=True)
    if db.count() != len(df):
        raise ValueError("Index size mismatch")
    # Export an aligned matrix for exact prefiltered scoring without ANN candidate loss.
    matrix = np.empty((len(df), 384), dtype="float32")
    positions = dict(zip(df.asin, df.index))
    for i in range(0, len(df), 2048):
        result = db.get(ids=df.asin.iloc[i : i + 2048].tolist(), include=["embeddings"])
        assert len(result["ids"]) == len(df.iloc[i : i + 2048])
        matrix[[positions[a] for a in result["ids"]]] = result["embeddings"]
    target = ROOT / (version() + ".npy")
    temp = target.with_suffix(".tmp.npy")
    np.save(temp, matrix)
    temp.replace(target)
    state.write_text(
        json.dumps(
            dict(seconds=elapsed + time.perf_counter() - start, count=db.count())
        )
    )


if __name__ == "__main__":
    build()
