# JD Assistant

Ask questions about a folder of job descriptions (JDs) and get answers with the source file and page.
It can also compare your skills with one JD and show what is missing.

Everything runs on your own PC: no API keys, and no JD text leaves the machine.
New to RAG? Read [LEARNING.md](LEARNING.md), which explains every step.

## How it works

```mermaid
flowchart LR
    F[PDF, DOCX, TXT] --> I[ingest.py<br/>clean and chunk]
    I --> S[(store.py<br/>MiniLM vectors in ChromaDB)]
    W[Web page] --> A[main.py<br/>FastAPI]
    A -->|/ask| N[answer.py]
    A -->|/gap| G[gap.py]
    A -->|/chat| C[chat.py<br/>tool calling]
    C --> N
    C --> G
    N --> R[retrieval.py<br/>vectors + BM25 + RRF]
    R --> S
    G --> S
    N --> O[Ollama<br/>qwen3.5:4b]
    G --> O
    C --> O
```

## Setup

You need Python (tested with 3.14) and [Ollama](https://ollama.com).

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
ollama pull qwen3.5:4b
```

Put your JDs (`.pdf`, `.docx`, `.txt`) in `data/jds`. Name them `company_role.pdf`, because the file name is used in the search.
Git ignores the whole `data/` folder. Then build the index, and repeat this whenever the JDs change:

```powershell
python store.py
```

## Run

```powershell
uvicorn main:app
```

Open http://127.0.0.1:8000. The API documentation is at `/docs`.

| Endpoint | What it does |
|---|---|
| `GET /jds` | List the JD files |
| `POST /ask` | Answer a question, with sources |
| `POST /gap` | Compare skills with one JD |
| `POST /chat` | Let the model choose between search and gap check |

Run the tests (Ollama is not needed) with `python -m pytest`.

## Results

Retrieval on 30 questions over 14 JDs. A hit means that a chunk from the right file with the expected phrase was in the top k.

| Setup | k | Hit rate | Recall | MRR |
|---|---|---|---|---|
| Vector search only | 4 | 0.70 | 0.58 | 0.52 |
| Vector search only | 6 | 0.80 | 0.67 | 0.52 |
| Hybrid + headers + cleaning + tables | 6 | **0.97** | **0.94** | **0.80** |

Run it on your own JDs by writing `data/eval/questions.json`, then `python eval.py 6`. The format is a list of
`{"q": "the question", "expect": [["file.pdf", "phrase in the right chunk"]]}`.

## Limitations

- The 30 questions were also used to choose the settings, so the results are somewhat optimistic.
- Questions such as "which companies..." can miss a JD when many match, because only 6 chunks are read.
- The model is small. Check the cited page before you rely on an answer. Treat the gap score as a guide.
- On a CPU, an answer takes several seconds and a gap check can take a minute or more.
- Scanned PDFs are not supported (no OCR). There is no login, so do not put the server on the internet.
