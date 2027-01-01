"""Find the best chunks for a question: vector search + BM25 keyword search, merged with RRF."""
import re
from rank_bm25 import BM25Okapi
from ingest import make_header

# Words that appear in almost every question and say nothing about the topic.
STOPWORDS = set("a an the is are was do does did i my me for of in on at to and or what which who "
                "how when where with by it its this that there any be can will should".split())

def tokenize(text):
    """"Need SQL & C++!" -> ["need", "sql", "c++"]. "NoSQL" stays "nosql", so it never equals "sql"."""
    words = re.findall(r"[a-z0-9+#]+", text.lower())
    return [w for w in words if w not in STOPWORDS]

def rrf(rankings, c=60):
    """Reciprocal Rank Fusion: merge several ranked lists of ids into one.
    Each list gives an id 1/(c + rank) points, so only positions matter, not raw scores."""
    points = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking, start=1):
            points[chunk_id] = points.get(chunk_id, 0) + 1 / (c + rank)
    return sorted(points, key=points.get, reverse=True)

def cap_per_source(ids, source_of, max_per_source):
    """Keep at most max_per_source chunks of each file, so one JD cannot fill every slot."""
    kept, count = [], {}
    for chunk_id in ids:
        source = source_of[chunk_id]
        if count.get(source, 0) < max_per_source:
            kept.append(chunk_id)
            count[source] = count.get(source, 0) + 1
    return kept

class Retriever:
    def __init__(self, collection, model, headers=True):
        self.collection = collection
        self.model = model
        data = collection.get()                        # every stored chunk
        self.ids = data["ids"]
        self.text_of = dict(zip(data["ids"], data["documents"]))
        self.meta_of = dict(zip(data["ids"], data["metadatas"]))
        self.source_of = {i: m["source"] for i, m in self.meta_of.items()}
        texts = [(make_header(self.source_of[i]) + " " if headers else "") + self.text_of[i]
                 for i in self.ids]
        self.bm25 = BM25Okapi([tokenize(t) for t in texts]) if texts else None

    def vector_ranking(self, question):
        """All chunk ids, closest meaning first."""
        q = self.model.encode([question], normalize_embeddings=True).tolist()
        return self.collection.query(query_embeddings=q, n_results=len(self.ids))["ids"][0]

    def bm25_ranking(self, question):
        """Chunk ids that share at least one word with the question, best first."""
        scores = self.bm25.get_scores(tokenize(question))
        order = sorted(range(len(self.ids)), key=lambda n: scores[n], reverse=True)
        return [self.ids[n] for n in order if scores[n] > 0]

    def search(self, question, k=4, hybrid=True, max_per_source=None):
        """Return the top k chunks as a list of (text, metadata)."""
        if not self.ids:
            raise RuntimeError("The index is empty. Run: python store.py")
        ids = self.vector_ranking(question)
        if hybrid:
            ids = rrf([ids, self.bm25_ranking(question)])
        if max_per_source:
            ids = cap_per_source(ids, self.source_of, max_per_source)
        return [(self.text_of[i], self.meta_of[i]) for i in ids[:k]]
