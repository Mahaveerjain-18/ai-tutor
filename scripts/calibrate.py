"""Find MIN_SIM: print top-1 cosine for in-scope vs out-of-scope questions."""

import sys

import numpy as np

from app import chunker, extract, llm

IN = [
    "How is sound produced?",
    "What is frequency?",
    "Why can't sound travel in vacuum?",
    "What is an echo?",
    "What are ultrasound uses?",
]

OUT = [
    "Who won the cricket world cup?",
    "How do I bake a cake?",
    "What is the capital of France?",
    "Explain photosynthesis",
    "Write a python loop",
]

pages = extract.extract_pages(sys.argv[1])
chunks = chunker.chunk_pages(pages)
vecs = np.vstack(
    [
        llm.embed(["search_document: " + c["text"] for c in chunks[i : i + 16]])
        for i in range(0, len(chunks), 16)
    ]
)


def top(q):
    return float((vecs @ llm.embed(["search_query: " + q])[0]).max())


i = [top(q) for q in IN]
o = [top(q) for q in OUT]

print("in-scope :", [round(x, 2) for x in i])
print("out-scope :", [round(x, 2) for x in o])
print(
    "suggested MIN_SIM ~",
    round((min(i) + max(o)) / 2, 2),
    "(if min(in) <= max(out) your retrieval/chunking needs work)",
)