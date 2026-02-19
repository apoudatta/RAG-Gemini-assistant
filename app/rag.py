import os
import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pathlib import Path

load_dotenv(dotenv_path=Path(__file__).resolve().parents[1] / ".env")

client = genai.Client(
    api_key=os.environ["GEMINI_API_KEY"],
    http_options=types.HttpOptions(api_version="v1beta"),
)
# MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
# EMBED_MODEL = os.getenv("GEMINI_EMBED_MODEL", "text-embedding-004")
# In app/rag.py, update this line:
EMBED_MODEL = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")
MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")


print("EMBED_MODEL =", EMBED_MODEL)
print("MODEL =", MODEL)


def embed_texts(texts: list[str]) -> np.ndarray:
    # Batch embeddings (simple loop for clarity)
    vecs = []
    for t in texts:
        r = client.models.embed_content(
            model=EMBED_MODEL,
            contents=t,
        )
        vecs.append(r.embeddings[0].values)
    return np.array(vecs, dtype="float32")

def generate_answer(question: str, contexts: list[dict]) -> str:
    # contexts: [{"text": "...", "source": "..."}]
    context_block = "\n\n".join(
        f"[Source: {c['source']}]\n{c['text']}" for c in contexts
    )

    prompt = f"""You are a RAG assistant. Answer using ONLY the context.
If the context is not enough, say you don't know.

Context:
{context_block}

Question: {question}
Answer:"""

    r = client.models.generate_content(
        model=MODEL,
        contents=prompt
    )
    return r.text
