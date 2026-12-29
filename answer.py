import time
import ollama
from store import model, collection

LLM = "qwen3.5:4b"

def retrieve(question, k=4):
    q = model.encode([question], normalize_embeddings=True).tolist()
    r = collection.query(query_embeddings=q, n_results=k)
    return list(zip(r["documents"][0], r["metadatas"][0]))

def build_prompt(question, chunks):
    context = "\n\n".join(f"[{m['source']}, page {m['page']}]\n{doc}" for doc, m in chunks)
    return f"""Answer the question using ONLY the job descriptions below.
If the answer is not in them, reply exactly: I couldn't find that in the JDs.
After each fact, cite its source in square brackets, like [toro_data_science_intern.docx, page 1]
Write in plain text. Do not use markdown symbols such as ** or #.

Job descriptions:
{context}

Question: {question}
Answer:"""

def ask(question):
    chunks = retrieve(question)
    response = ollama.chat(
        model=LLM,
        messages=[{"role": "user", "content": build_prompt(question, chunks)}],
        options={"temperature": 0.1},
        think=False,
    )
    sources = []
    for _, m in chunks:
        label = f"{m['source']}, page {m['page']}"
        if label not in sources:          # skip duplicates (two chunks from the same page)
            sources.append(label)
    return {"answer": response["message"]["content"], "sources": sources}

if __name__ == "__main__":
    for q in ["What does Wayfair's ML internship pay?",
              "What is the capital of France?"]:
        start = time.time()
        result = ask(q)
        print("Q:", q)
        print(result["answer"])
        print("Sources:", result["sources"])
        print(f"({time.time() - start:.1f} s)\n")