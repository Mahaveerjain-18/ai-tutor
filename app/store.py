"""Per-topic persistence: data/<topicId>/{chunks.json, vectors.npy, images.json, image_vectors.npy}"""

import json
import os

import numpy as np

from . import config as C

_cache = {}


def tdir(topic_id: str) -> str:
    if not topic_id.isalnum():  # blocks path traversal like ../../etc
        raise ValueError("bad topicId")
    return os.path.join(C.DATA_DIR, topic_id)


def save(topic_id, chunks, vectors):
    d = tdir(topic_id)
    os.makedirs(d, exist_ok=True)
    json.dump(chunks, open(os.path.join(d, "chunks.json"), "w"))
    np.save(os.path.join(d, "vectors.npy"), vectors)


def load(topic_id):
    if topic_id in _cache:
        return _cache[topic_id]

    d = tdir(topic_id)
    if not os.path.exists(os.path.join(d, "chunks.json")):
        return None

    obj = (
        json.load(open(os.path.join(d, "chunks.json"))),
        np.load(os.path.join(d, "vectors.npy")),
    )
    _cache[topic_id] = obj
    return obj