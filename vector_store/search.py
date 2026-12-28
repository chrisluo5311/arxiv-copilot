"""Paper search over the self-hosted Chroma collection."""
import json
import os
from functools import lru_cache

import chromadb
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

CHROMA_HOST = os.getenv("CHROMA_HOST", "localhost")
CHROMA_PORT = int(os.getenv("CHROMA_PORT", "8000"))
CHROMA_COLLECTION = os.getenv("CHROMA_COLLECTION", "arxiv-papers")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL")

openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


@lru_cache(maxsize=1)
def get_collection():
    client = chromadb.HttpClient(host=CHROMA_HOST, port=CHROMA_PORT)
    # Vectors are computed here with OpenAI, so Chroma needs no embedding function.
    return client.get_collection(CHROMA_COLLECTION, embedding_function=None)


def embed_with_openai(text: str) -> list[float]:
    resp = openai_client.embeddings.create(model=EMBEDDING_MODEL, input=text)
    return resp.data[0].embedding


def search_by_vector(vector: list[float], top_k: int = 5) -> list[dict]:
    resp = get_collection().query(
        query_embeddings=[vector],
        n_results=top_k,
        include=["metadatas", "distances"],
    )
    results = []
    for key, meta, distance in zip(resp["ids"][0], resp["metadatas"][0], resp["distances"][0]):
        results.append({
            "paper_id": meta.get("paper_id") or key,
            "title": meta.get("title"),
            "abstract": meta.get("abstract"),
            # Lists are stored as JSON strings in the metadata.
            "authors": json.loads(meta.get("authors") or "[]"),
            "categories": json.loads(meta.get("categories") or "[]"),
            "year": meta.get("year"),
            "score": 1.0 - distance,  # the collection uses cosine distance
            "distance": distance,
        })
    return results


def search_papers(query: str, top_k: int = 5) -> list[dict]:
    return search_by_vector(embed_with_openai(query), top_k)
