import chromadb
from sentence_transformers import SentenceTransformer
from ingest import load_folder, make_header

model = SentenceTransformer("all-MiniLM-L6-v2")          # loaded once, when this file is first imported
client = chromadb.PersistentClient(path="data/chroma")   # saved inside data/, so Git ignores it
collection = client.get_or_create_collection("jds")

def add_chunks(target, chunks, headers=True):
    """Embed the chunks and save them in the given Chroma collection."""
    texts = [c["text"] for c in chunks]
    # The header ("acme data science intern") goes into the VECTOR only. The stored text stays
    # as written in the JD, because the prompt already shows the file name above each chunk.
    to_embed = [f'{make_header(c["source"])}\n{c["text"]}' if headers else c["text"] for c in chunks]
    target.upsert(
        ids=[f'{c["source"]}-p{c["page"]}-c{c["chunk"]}' for c in chunks],
        documents=texts,
        embeddings=model.encode(to_embed, normalize_embeddings=True).tolist(),
        metadatas=[{"source": c["source"], "page": c["page"]} for c in chunks],
    )

def build_index():
    global collection
    client.delete_collection("jds")                      # start clean, so no old chunks are left behind
    collection = client.get_or_create_collection("jds")
    add_chunks(collection, load_folder("data/jds"))
    print("Stored", collection.count(), "chunks")

if __name__ == "__main__":
    build_index()                                        # run this again whenever the JDs change
