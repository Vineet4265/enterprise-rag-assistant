"""Core RAG logic: load -> chunk -> embed -> store -> retrieve -> generate."""
import os
import re
from pathlib import Path
import tempfile

import chromadb
from dotenv import load_dotenv
from openai import OpenAI
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

load_dotenv()

DATA_DIR = Path("data")
DB_DIR = "chroma_db"
COLLECTION_NAME = "enterprise_docs"
EMBED_MODEL = "all-MiniLM-L6-v2"
CHUNK_SIZE = 800      # characters per chunk
CHUNK_OVERLAP = 150   # characters shared between neighbouring chunks
TOP_K = 4
MIN_SCORE = 0.25      # ignore chunks less similar than this (0 to 1)

SYSTEM_PROMPT = (
    "You are an enterprise assistant. Answer ONLY using the context provided. "
    "If the answer is not in the context, reply exactly: "
    "\"I could not find this in the provided documents.\" "
    "Be concise. Mention the source file and page for the facts you use."
)

_embedder = None
_collection = None


def get_embedder():
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(EMBED_MODEL)
    return _embedder


def get_collection():
    global _collection
    if _collection is None:
        client = None
        for path in (DB_DIR, os.path.join(tempfile.gettempdir(), "chroma_db")):
            try:
                client = chromadb.PersistentClient(path=path)
                break
            except Exception:
                client = None
        if client is None:
            client = chromadb.EphemeralClient()
        _collection = client.get_or_create_collection(
            name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
        )
    return _collection


# ---------- 1. Load ----------
def load_file(path: Path):
    """Return a list of (page_number, text) for a PDF/TXT/MD file."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(str(path))
        return [(i + 1, page.extract_text() or "") for i, page in enumerate(reader.pages)]
    if suffix in {".txt", ".md"}:
        return [(1, path.read_text(encoding="utf-8", errors="ignore"))]
    return []


# ---------- 2. Chunk ----------
def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP):
    text = re.sub(r"\s+", " ", text).strip()
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            # try to end the chunk at a sentence boundary
            cut = text.rfind(". ", start, end)
            if cut > start + size // 2:
                end = cut + 1
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return [c for c in chunks if c]


# ---------- 3. Embed + store ----------
def ingest_file(path: Path) -> int:
    """Index one file. Re-indexing the same file replaces its old chunks."""
    collection = get_collection()
    name = path.name
    collection.delete(where={"source": name})

    ids, docs, metas = [], [], []
    for page_no, text in load_file(path):
        for i, chunk in enumerate(chunk_text(text)):
            ids.append(f"{name}-p{page_no}-c{i}")
            docs.append(chunk)
            metas.append({"source": name, "page": page_no})
    if not docs:
        return 0

    embeddings = get_embedder().encode(docs, normalize_embeddings=True).tolist()
    collection.upsert(ids=ids, documents=docs, metadatas=metas, embeddings=embeddings)
    return len(docs)


def ingest_folder(folder: Path = DATA_DIR) -> dict:
    folder.mkdir(exist_ok=True)
    return {p.name: ingest_file(p) for p in sorted(folder.iterdir()) if p.is_file()}


def list_sources():
    collection = get_collection()
    if collection.count() == 0:
        return []
    metas = collection.get(include=["metadatas"])["metadatas"]
    return sorted({m["source"] for m in metas})


# ---------- 4. Retrieve ----------
def retrieve(question: str, k: int = TOP_K, source: str | None = None):
    collection = get_collection()
    total = collection.count()
    if total == 0:
        return []
    q_emb = get_embedder().encode([question], normalize_embeddings=True).tolist()
    result = collection.query(
        query_embeddings=q_emb,
        n_results=min(k, total),
        where={"source": source} if source else None,
    )
    hits = []
    for doc, meta, dist in zip(
        result["documents"][0], result["metadatas"][0], result["distances"][0]
    ):
        score = 1 - dist  # cosine distance -> similarity
        if score >= MIN_SCORE:
            hits.append({"text": doc, "source": meta["source"], "page": meta["page"], "score": round(score, 3)})
    return hits


# ---------- 5. Generate ----------
def get_llm_client():
    api_key = os.getenv("LLM_API_KEY")
    if not api_key:
        raise RuntimeError("LLM_API_KEY is missing. Copy .env.example to .env and fill it in.")
    return OpenAI(api_key=api_key, base_url=os.getenv("LLM_BASE_URL"))


def answer(question: str, history: list | None = None, source: str | None = None):
    """Return (answer_text, hits). `history` is a list of {"role","content"} dicts."""
    hits = retrieve(question, source=source)
    if not hits:
        return "I could not find this in the provided documents.", []

    context = "\n\n".join(
        f"[Source: {h['source']}, page {h['page']}]\n{h['text']}" for h in hits
    )
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages += (history or [])[-6:]  # last few turns for follow-up questions
    messages.append(
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}
    )

    response = get_llm_client().chat.completions.create(
        model=os.getenv("LLM_MODEL", "llama-3.3-70b-versatile"),
        messages=messages,
        temperature=0.1,
    )
    return response.choices[0].message.content, hits
