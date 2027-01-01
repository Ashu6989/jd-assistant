import time
import ollama
from ingest import make_header
from retrieval import Retriever
from store import model, collection

LLM = "qwen3.5:4b"
TOP_K = 6                                     # chosen with eval.py: finds more than 4
retriever = Retriever(collection, model)      # builds the BM25 index once, at import

def retrieve(question, k=TOP_K):
    return retriever.search(question, k)

def format_context(chunks):
    """Group the chunks by JD under a heading, so the model does not mix up two roles."""
    groups = {}                               # file name -> its chunks, best file first
    for doc, m in chunks:
        groups.setdefault(m["source"], []).append(f"[{m['source']}, page {m['page']}]\n{doc}")
    return "\n\n".join(f"Job: {make_header(source)}\n" + "\n\n".join(parts)
                       for source, parts in groups.items())

def list_sources(chunks):
    sources = []
    for _, m in chunks:
        label = f"{m['source']}, page {m['page']}"
        if label not in sources:              # skip duplicates (two chunks from the same page)
            sources.append(label)
    return sources

def build_prompt(question, chunks):
    return f"""Answer the question using ONLY the job descriptions below.
If the answer is not in them, reply exactly: I couldn't find that in the JDs.
After each fact, cite its source in square brackets, like [acme_data_intern.pdf, page 1]
Each "Job:" line starts a different job. The text below it is true for that job only, so never mix two jobs.
Answer once, in a few sentences. Leave out jobs that do not match the question.
Write in plain text. Do not use markdown symbols such as ** or #.

Job descriptions:
{format_context(chunks)}

Question: {question}
Answer:"""

def ask(question):
    chunks = retrieve(question)
    response = ollama.chat(
        model=LLM,
        messages=[{"role": "user", "content": build_prompt(question, chunks)}],
        options={"temperature": 0.1, "num_ctx": 8192},   # num_ctx = how many tokens fit in one call
        think=False,
        keep_alive="30m",                     # keep the model in RAM between questions
    )
    return {"answer": response["message"]["content"], "sources": list_sources(chunks)}

if __name__ == "__main__":
    import sys
    questions = sys.argv[1:] or ["Which internships pay a monthly stipend?", "What is the capital of France?"]
    for q in questions:
        start = time.time()
        result = ask(q)
        print("Q:", q)
        print(result["answer"])
        print("Sources:", result["sources"])
        print(f"({time.time() - start:.1f} s)\n")
