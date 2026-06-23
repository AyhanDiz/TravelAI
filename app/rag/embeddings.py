from __future__ import annotations

import hashlib
import math
import os
import re

from openai import OpenAI

EMBEDDING_DIM = 1536


def embed_texts(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    if not os.getenv("OPENAI_API_KEY"):
        return [_local_embedding(text) for text in texts]

    client = OpenAI()
    response = client.embeddings.create(
        model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
        input=texts,
    )
    return [item.embedding for item in response.data]


def _local_embedding(text: str) -> list[float]:
    vector = [0.0] * EMBEDDING_DIM
    tokens = re.findall(r"[a-z0-9]+", str(text).lower())
    if not tokens:
        return vector

    for token in tokens:
        digest = hashlib.sha1(token.encode("utf-8")).digest()
        index = int.from_bytes(digest[:4], "big") % EMBEDDING_DIM
        direction = 1.0 if digest[4] % 2 == 0 else -1.0
        weight = 1.0 + min(len(token), 12) / 12.0
        vector[index] += direction * weight

    norm = math.sqrt(sum(value * value for value in vector))
    if not norm:
        return vector
    return [value / norm for value in vector]

