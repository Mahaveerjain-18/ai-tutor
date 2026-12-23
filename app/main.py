import os
import tempfile
import uuid

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import config as C, chunker, extract, images, llm, rag, store

app = FastAPI(title="AI Tutor")
app.mount("/static", StaticFiles(directory="static"), name="static")

IMAGES = images.load_images()
IMG_VECS = None  # built lazily on first use so the server starts even if Ollama is slow


class ChatIn(BaseModel):
    topicId: str
    question: str = Field(min_length=2, max_length=500)


@app.get("/")
def home():
    return FileResponse("static/index.html")


@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(400, "Only .pdf files are accepted")

    data = await file.read()
    if len(data) > C.MAX_PDF_MB * 1024 * 1024:
        raise HTTPException(413, f"PDF larger than {C.MAX_PDF_MB} MB")
    if not data.startswith(b"%PDF"):
        raise HTTPException(400, "File is not a real PDF")

    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as t:
        t.write(data)
        path = t.name

    try:
        pages = extract.extract_pages(path)
    except ValueError as e:
        raise HTTPException(422, str(e))
    finally:
        os.unlink(path)

    chunks = chunker.chunk_pages(pages)
    if not chunks:
        raise HTTPException(422, "No usable text found")

    vecs = []
    for i in range(0, len(chunks), 16):  # batch to stay inside model limits
        vecs.append(llm.embed(["search_document: " + c["text"] for c in chunks[i : i + 16]]))

    topic_id = uuid.uuid4().hex[:12]
    store.save(topic_id, chunks, np.vstack(vecs))
    return {"topicId": topic_id, "pages": len(pages), "chunks": len(chunks)}


@app.post("/chat")
def chat(body: ChatIn):
    global IMG_VECS

    try:
        t = store.load(body.topicId)
    except ValueError:
        raise HTTPException(400, "Invalid topicId")
    if t is None:
        raise HTTPException(404, "Unknown topicId - upload a PDF first")

    chunks, vecs = t
    q = body.question.strip()
    if not q:
        raise HTTPException(400, "Empty question")

    res = rag.answer(q, chunks, vecs)

    if IMG_VECS is None:
        IMG_VECS = images.build_image_index(IMAGES)
    img = images.pick_image(q, res["answer"], IMAGES, IMG_VECS, grounded=res["grounded"])

    return {
        "answer": res["answer"],
        "image": img,
        "sources": res["sources"],
        "debug": {"top_score": round(res["top_score"], 3)},
    }


@app.get("/images/{topic_id}")
def list_images(topic_id: str):
    try:
        t = store.load(topic_id)
    except ValueError:
        raise HTTPException(400, "Invalid topicId")
    if t is None:
        raise HTTPException(404, "Unknown topicId")

    return [{**i, "url": f"/static/images/{i['filename']}"} for i in IMAGES]