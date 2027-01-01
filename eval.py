"""Measure retrieval quality on a question set. No LLM is used, so this runs in seconds.

A retrieved chunk is RELEVANT only if it comes from the expected file AND contains the
expected phrase. Checking the file alone would count a chunk that is only a letterhead as a success."""
import json
import sys
from pathlib import Path
import chromadb
from ingest import load_folder
from retrieval import Retriever
from store import model, add_chunks

QUESTIONS = json.loads(Path("data/eval/questions.json").read_text(encoding="utf-8"))

def contains(chunk, source, phrase):
    text, meta = chunk
    return meta["source"] == source and phrase.lower() in text.lower()

def score_question(chunks, expect, k):
    """chunks = the ranking, best first. expect = list of (source, phrase) pairs."""
    top = chunks[:k]
    found = sum(any(contains(c, s, p) for c in top) for s, p in expect)
    first = next((rank for rank, c in enumerate(chunks, start=1)
                  if any(contains(c, s, p) for s, p in expect)), None)
    return {
        "file": any(c[1]["source"] == s for c in top for s, _ in expect),   # right file in the top k
        "hit": found > 0,                        # at least one relevant chunk in the top k
        "recall": found / len(expect),           # how many of the expected files were covered
        "rr": 1 / first if first else 0,         # reciprocal rank: 1st = 1, 2nd = 0.5, never = 0
    }

def evaluate(chunks, headers, k, **search_options):
    """Build a temporary in-memory index, ask every question, return the averages."""
    client = chromadb.EphemeralClient()
    if "eval" in [c.name for c in client.list_collections()]:
        client.delete_collection("eval")
    target = client.create_collection("eval")
    add_chunks(target, chunks, headers)
    retriever = Retriever(target, model, headers)
    rows = [score_question(retriever.search(q["q"], k=len(chunks), **search_options), q["expect"], k)
            for q in QUESTIONS]
    return {name: sum(r[name] for r in rows) / len(rows) for name in rows[0]}, rows

# Each line changes ONE thing compared with the line above it.
LADDER = [
    # name                          loading options                          headers  search options
    ("1 vector only (old system)",  dict(clean=False, tables=False),         False, dict(hybrid=False)),
    ("2 + BM25 hybrid with RRF",    dict(clean=False, tables=False),         False, dict(hybrid=True)),
    ("3 + chunk headers",           dict(clean=False, tables=False),         True,  dict(hybrid=True)),
    ("4 + letterhead cleaning",     dict(clean=True, tables=False),          True,  dict(hybrid=True)),
    ("5 + docx tables",             dict(clean=True, tables=True),           True,  dict(hybrid=True)),
    ("6 + max 2 chunks per file",   dict(clean=True, tables=True),           True,  dict(hybrid=True, max_per_source=2)),
    ("7 max 1 chunk per file",      dict(clean=True, tables=True),           True,  dict(hybrid=True, max_per_source=1)),
    ("size 100 (overlap 20)",       dict(chunk_size=100, overlap=20),        True,  dict(hybrid=True, max_per_source=2)),
    ("size 250 (overlap 50)",       dict(chunk_size=250, overlap=50),        True,  dict(hybrid=True, max_per_source=2)),
]

if __name__ == "__main__":
    k = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    print(f"{len(QUESTIONS)} questions, k={k}")
    print(f"{'setup':30} chunks  file@k  hit@k  recall@k  MRR")
    for name, load_options, headers, search_options in LADDER:
        chunks = load_folder("data/jds", **load_options)
        avg, rows = evaluate(chunks, headers, k, **search_options)
        print(f"{name:30} {len(chunks):6}  {avg['file']:6.2f} {avg['hit']:6.2f} {avg['recall']:9.2f} {avg['rr']:5.2f}")
        if "-v" in sys.argv:                     # also list what was not fully found
            for q, r in zip(QUESTIONS, rows):
                if r["recall"] < 1:
                    print(f"      {r['recall']:.2f}  {q['q']}")
