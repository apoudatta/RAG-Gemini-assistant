import os, json
import faiss
import numpy as np

class FaissStore:
    def __init__(self, dim: int, index_path: str, meta_path: str):
        self.dim = dim
        self.index_path = index_path
        self.meta_path = meta_path

        self.index = faiss.IndexFlatIP(dim)  # cosine-ish if vectors normalized
        self.meta = []

        if os.path.exists(index_path) and os.path.exists(meta_path):
            self.index = faiss.read_index(index_path)
            with open(meta_path, "r", encoding="utf-8") as f:
                self.meta = json.load(f)

    def add(self, vectors: np.ndarray, metadatas: list[dict]):
        faiss.normalize_L2(vectors)
        self.index.add(vectors.astype("float32"))
        self.meta.extend(metadatas)

    def search(self, query_vec: np.ndarray, k: int = 5):
        q = query_vec.astype("float32")
        faiss.normalize_L2(q)
        scores, ids = self.index.search(q, k)
        results = []
        for i, idx in enumerate(ids[0]):
            if idx == -1:
                continue
            results.append({"score": float(scores[0][i]), "meta": self.meta[idx]})
        return results

    def persist(self):
        os.makedirs(os.path.dirname(self.index_path), exist_ok=True)
        faiss.write_index(self.index, self.index_path)
        with open(self.meta_path, "w", encoding="utf-8") as f:
            json.dump(self.meta, f, ensure_ascii=False, indent=2)
