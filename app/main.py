import os
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from fastapi import Request
from fastapi.staticfiles import StaticFiles

from dotenv import load_dotenv

from app.loaders import load_text_from_pdf, load_text_from_docx, load_text_from_txt
from app.ingest import chunk_text
from app.rag import embed_texts, generate_answer
from app.db import FaissStore



load_dotenv()

app = FastAPI()

templates = Jinja2Templates(directory="app/templates")
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


UPLOAD_DIR = "data/uploads"
INDEX_DIR = "data/index"
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(INDEX_DIR, exist_ok=True)

# We'll learn embedding dimension after first embed call; set a default and replace after first ingest if needed.
# For production you’d store dim in a file. Here we assume 768; if mismatch, recreate index.
DIM = 3072
store = FaissStore(
    dim=DIM,
    index_path=os.path.join(INDEX_DIR, "faiss.index"),
    meta_path=os.path.join(INDEX_DIR, "meta.json"),
)

def read_file_text(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        return load_text_from_pdf(path)
    if ext in [".docx"]:
        return load_text_from_docx(path)
    return load_text_from_txt(path)

@app.post("/admin/upload")
async def upload(file: UploadFile = File(...)):
    save_path = os.path.join(UPLOAD_DIR, file.filename)
    with open(save_path, "wb") as f:
        f.write(await file.read())

    text = read_file_text(save_path)

    if not text or not text.strip():
        return {
            "status": "error",
            "message": "No text could be extracted from this file. If it's a scanned PDF/image, you need OCR."
        }

    chunks = chunk_text(text)

    if not chunks:
        return {"status": "error", "message": "No chunks were produced from extracted text."}


    vectors = embed_texts(chunks)
    # If DIM wrong, recreate store once
    global store
    if vectors.shape[1] != store.dim:
        store = FaissStore(
            dim=vectors.shape[1],
            index_path=os.path.join(INDEX_DIR, "faiss.index"),
            meta_path=os.path.join(INDEX_DIR, "meta.json"),
        )

    metadatas = [{"source": file.filename, "text": c} for c in chunks]
    store.add(vectors, metadatas)
    store.persist()

    return {"status": "ok", "filename": file.filename, "chunks_indexed": len(chunks)}

@app.post("/chat")
async def chat(payload: dict):
    question = payload.get("message", "").strip()
    if not question:
        return {"response": "Please send a message."}

    q_vec = embed_texts([question])
    hits = store.search(q_vec, k=5)

    contexts = [{"source": h["meta"]["source"], "text": h["meta"]["text"]} for h in hits]
    answer = generate_answer(question, contexts)

    # return also sources (basic transparency)
    sources = [{"source": c["source"]} for c in contexts]
    return {"response": answer, "sources": sources}
