"""
rag.py - the "brain" of the study assistant (no UI code here).

RAG = Retrieval-Augmented Generation:
  1. READ    : pull text out of your PDFs
  2. CHUNK   : cut the text into small overlapping pieces
  3. EMBED   : turn each piece into a list of numbers (a vector) that captures its meaning
  4. STORE   : save the vectors in a vector database (ChromaDB)
  5. SEARCH  : embed the question, find the pieces with the closest meaning
  6. ANSWER  : give those pieces + the question to the LLM and let it answer
"""

import ollama
import chromadb
from pypdf import PdfReader

# ---- Settings you can experiment with ----
# Tuned for a 2-core CPU with ~6 GB usable RAM (AMD Athlon Silver 3050U).
CHAT_MODEL = "qwen2.5:1.5b"       # the model that writes answers (small = fast + low RAM)
EMBED_MODEL = "nomic-embed-text"  # the model that turns text into vectors
DB_PATH = "study_db"              # folder where ChromaDB saves data on disk
CHUNK_SIZE = 600                  # characters per chunk (smaller = less for the LLM to read)
CHUNK_OVERLAP = 100               # characters shared between neighbouring chunks
TOP_K = 3                         # how many chunks to send to the LLM per question
CONTEXT_LENGTH = 2048             # max tokens the model holds in memory (lower = less RAM)
KEEP_ALIVE = "30m"                # keep the model loaded 30 min so it doesn't reload every question

# PersistentClient saves to disk, so your library survives restarting the app.
client = chromadb.PersistentClient(path=DB_PATH)
# "cosine" = compare vectors by the angle between them (standard for text).
collection = client.get_or_create_collection("notes", metadata={"hnsw:space": "cosine"})


# ---------- 1. READ ----------
def read_pdf(file):
    """Return a list of (page_number, text) for every page that has text."""
    reader = PdfReader(file)
    pages = []
    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        text = " ".join(text.split())  # collapse messy whitespace/newlines
        if text:
            pages.append((page_num, text))
    return pages


# ---------- 2. CHUNK ----------
def chunk_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Split text into overlapping pieces so no idea gets cut in half and lost."""
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap
    return chunks


# ---------- 3. EMBED ----------
def embed(texts):
    """Turn a list of strings into a list of vectors using Ollama."""
    return ollama.embed(model=EMBED_MODEL, input=texts, keep_alive=KEEP_ALIVE)["embeddings"]


# ---------- 4. STORE ----------
def add_pdf(file, filename):
    """Read, chunk, embed and store one PDF. Returns number of chunks added."""
    ids, docs, metas = [], [], []
    for page_num, text in read_pdf(file):
        for i, chunk in enumerate(chunk_text(text)):
            ids.append(f"{filename}-p{page_num}-c{i}")  # unique ID per chunk
            docs.append(chunk)
            metas.append({"source": filename, "page": page_num})  # used for citations

    if not docs:
        return 0  # e.g. a scanned PDF with no selectable text

    batch = 32  # embed in small batches so an 8GB laptop doesn't choke
    for start in range(0, len(docs), batch):
        end = start + batch
        # upsert = insert, or overwrite if the ID already exists (safe re-uploads)
        collection.upsert(
            ids=ids[start:end],
            documents=docs[start:end],
            embeddings=embed(docs[start:end]),
            metadatas=metas[start:end],
        )
    return len(docs)


def list_sources():
    """Names of all PDFs currently in the library."""
    metas = collection.get(include=["metadatas"])["metadatas"]
    return sorted({m["source"] for m in metas})


def clear_library():
    """Delete every chunk from the database."""
    ids = collection.get()["ids"]
    if ids:
        collection.delete(ids=ids)


# ---------- 5. SEARCH ----------
def search(query, k=TOP_K):
    """Find the k chunks whose meaning is closest to the query."""
    count = collection.count()
    if count == 0:
        return []
    result = collection.query(query_embeddings=embed([query]), n_results=min(k, count))
    hits = []
    for doc, meta, dist in zip(result["documents"][0], result["metadatas"][0], result["distances"][0]):
        hits.append({"text": doc, "source": meta["source"], "page": meta["page"], "distance": dist})
    return hits


def build_context(hits):
    """Format chunks as numbered sources the LLM can cite like [1], [2]."""
    return "\n\n".join(
        f"[{i}] ({h['source']}, page {h['page']})\n{h['text']}" for i, h in enumerate(hits, start=1)
    )


def stream_llm(prompt):
    """Send a prompt to the chat model and yield the answer word-by-word."""
    for chunk in ollama.chat(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": prompt}],
        stream=True,
        options={"num_ctx": CONTEXT_LENGTH},
        keep_alive=KEEP_ALIVE,
    ):
        yield chunk["message"]["content"]


# ---------- 6. ANSWER ----------
def answer(question, hits):
    """Answer strictly from the retrieved notes, with citations."""
    prompt = f"""You are a study assistant for an engineering student.
Answer the QUESTION using ONLY the NOTES below.
- Cite the notes you used like [1] or [2].
- If the answer is not in the notes, say exactly: "I couldn't find this in your notes."
- Keep it clear and exam-friendly: short paragraphs or bullet points.

NOTES:
{build_context(hits)}

QUESTION: {question}

ANSWER:"""
    return stream_llm(prompt)


def make_quiz(topic, num_questions=5):
    """Generate MCQs about a topic from the student's own notes."""
    hits = search(topic, k=5)
    if not hits:
        return None, []
    prompt = f"""Using ONLY the NOTES below, write {num_questions} multiple-choice questions about "{topic}".
Format each one exactly like this:

Q1. question text
A) option  B) option  C) option  D) option
Answer: letter - one-line explanation

NOTES:
{build_context(hits)}
"""
    return stream_llm(prompt), hits
