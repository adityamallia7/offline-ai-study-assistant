# 📚 Offline AI Study Assistant

Ask questions about **your own notes, syllabus and previous-year papers**, and get answers that cite the source, **fully offline**. Runs on an ordinary 8 GB laptop with no GPU and no internet once set up.

Built with **Streamlit**, **Ollama** (local LLMs) and **ChromaDB** (vector database) using RAG (Retrieval-Augmented Generation).

## ✨ Features

- 📄 **Upload PDFs**: notes, syllabus, PYQs (several at once)
- 💬 **Chat with your notes**: answers come only from your documents, with the source file shown
- 📝 **Quiz generator**: makes multiple-choice questions on any topic from your notes
- 💾 **Persistent library**: uploaded notes stay saved between restarts
- 🔒 **100% private**: nothing leaves your computer
- ⚡ **Tuned for low-end hardware**: tested on a 2-core AMD Athlon Silver 3050U with 8 GB RAM

## 🧠 How it works

```
PDF → text → small chunks → embeddings (nomic-embed-text) → ChromaDB
Question → embedding → find the 3 most similar chunks → qwen2.5:1.5b writes the answer
```

## 🚀 Setup

**1. Install [Ollama](https://ollama.com/download)** and pull the two models:

```bash
ollama pull qwen2.5:1.5b
ollama pull nomic-embed-text
```

**2. Install Python packages** (Python 3.10+):

```bash
git clone https://github.com/adityamallia7/offline-ai-study-assistant.git
cd offline-ai-study-assistant
python -m venv venv
venv\Scripts\activate        # Windows  (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt
```

**3. Run it:**

```bash
streamlit run app.py
```

It opens in your browser at `http://localhost:8501`.

## ⚙️ Settings

All tunable values are at the top of `rag.py`:

| Setting | Default | What it does |
|---|---|---|
| `CHAT_MODEL` | `qwen2.5:1.5b` | Model that writes answers. Try `qwen2.5:3b` if you have 16 GB RAM |
| `CHUNK_SIZE` | `600` | Characters per chunk |
| `TOP_K` | `3` | Chunks sent to the model per question |
| `CONTEXT_LENGTH` | `2048` | Model memory in tokens (lower = less RAM) |

## 📁 Project structure

```
app.py            Streamlit interface (upload, chat, quiz)
rag.py            PDF reading, chunking, embeddings, search, LLM calls
requirements.txt  Python dependencies
```

## ⚠️ Limitations

- Scanned / handwritten PDFs need OCR first (text is not extracted from images)
- Small models can make mistakes; always check important answers against your notes

## 📜 License

[MIT](LICENSE) © 2026 Aditya
