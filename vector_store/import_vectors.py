"""Load exported vectors (seg_N.f32 + seg_N.jsonl) into Chroma.

Usage: python -m vector_store.import_vectors <export dir>
Safe to re-run: records are upserted by key.
"""
import json
import sys
from itertools import islice
from pathlib import Path

import chromadb
import numpy as np

from vector_store.search import CHROMA_COLLECTION, CHROMA_HOST, CHROMA_PORT

DIM = 1536
BATCH = 1000


def to_metadata(meta: dict) -> dict:
    out = {k: (json.dumps(v, ensure_ascii=False) if isinstance(v, list) else v) for k, v in meta.items()}
    return {k: v for k, v in out.items() if v is not None}


def main(export_dir: str) -> None:
    client = chromadb.HttpClient(host=CHROMA_HOST, port=CHROMA_PORT)
    collection = client.get_or_create_collection(
        CHROMA_COLLECTION,
        embedding_function=None,
        configuration={"hnsw": {"space": "cosine", "ef_construction": 200, "ef_search": 200}},
    )
    for vec_file in sorted(Path(export_dir).glob("seg_*.f32")):
        vectors = np.fromfile(vec_file, dtype=np.float32).reshape(-1, DIM)
        done = 0
        with open(vec_file.with_suffix(".jsonl")) as f:
            while rows := [json.loads(line) for line in islice(f, BATCH)]:
                collection.upsert(
                    ids=[r["key"] for r in rows],
                    embeddings=vectors[done : done + len(rows)],
                    metadatas=[to_metadata(r["metadata"]) for r in rows],
                )
                done += len(rows)
        if done != len(vectors):
            raise SystemExit(f"{vec_file}: {len(vectors)} vectors but {done} metadata rows")
        print(vec_file.name, done, flush=True)
    print("collection count:", collection.count())


if __name__ == "__main__":
    main(sys.argv[1])
