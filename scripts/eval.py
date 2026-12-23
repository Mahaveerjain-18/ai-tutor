"""Run: python -m scripts.eval path/to/Sound.pdf (server not required)"""

import json
import sys

import numpy as np

from app import chunker, extract, images, llm, rag
from app import config as C

pdf = sys.argv[1]
pages = extract.extract_pages(pdf)
chunks = chunker.chunk_pages(pages)

vecs = np.vstack(
    [
        llm.embed(["search_document: " + c["text"] for c in chunks[i : i + 16]])
        for i in range(0, len(chunks), 16)
    ]
)

items = images.load_images()
iv = images.build_image_index(items)

ok_ans = ok_img = 0
with open("tests/golden.json") as f:
    gold = json.load(f)

print(f"{'question':55} top  grounded image")
for g in gold:
    r = rag.answer(g["q"], chunks, vecs)
    img = images.pick_image(g["q"], r["answer"], items, iv, r["grounded"])
    iid = img["id"] if img else None

    a_ok = (not r["grounded"]) if g.get("expect_refusal") else r["grounded"]
    i_ok = iid == g["expect_image"]
    ok_ans += a_ok
    ok_img += i_ok

    status = "OK" if a_ok and i_ok else "CHECK"
    print(f"{g['q'][:54]:55} {r['top_score']:.2f} {str(r['grounded']):8} {iid} {status}")

print(f"answer-gating {ok_ans}/{len(gold)}   image {ok_img}/{len(gold)}")