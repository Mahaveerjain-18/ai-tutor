import json
import os

import numpy as np

from . import config as C, llm


def load_images(path="data/images.json"):
    items = json.load(open(path))
    for it in items:
        assert os.path.exists(
            os.path.join("static/images", it["filename"])
        ), f"missing {it['filename']}"
    return items


def image_text(it):  # what we embed: title + keywords + description
    return f"search_document: {it['title']}. {', '.join(it['keywords'])}. {it['description']}"


def build_image_index(items):
    return llm.embed([image_text(i) for i in items])


def pick_image(query, answer_text, items, img_vecs, grounded=True):
    """ONE best image or None. Score = 0.6*sim(query) + 0.4*sim(answer) + keyword bonus."""
    if not grounded:
        return None

    qv = llm.embed(["search_query: " + query, "search_query: " + answer_text[:500]])
    s = 0.6 * (img_vecs @ qv[0]) + 0.4 * (img_vecs @ qv[1])

    ql = (query + " " + answer_text).lower()
    for j, it in enumerate(items):
        s[j] += 0.03 * sum(k.lower() in ql for k in it["keywords"])  # tie-breaker only

    j = int(np.argmax(s))
    if s[j] < C.IMG_MIN_SIM:
        return None

    return {
        **items[j],
        "url": f"/static/images/{items[j]['filename']}",
        "score": round(float(s[j]), 3),
    }