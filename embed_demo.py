import numpy as np
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")   # downloads ~90 MB the first time

sentences = [
    "Strong Python and SQL skills required",
    "Candidates should know Python and databases",
    "The internship is based in Pune",
    "Experience with machine learning models",
]
vectors = model.encode(sentences)
print(vectors.shape)

def cosine(a, b):
    # YOUR CODE (one line): dot product of a and b,
    # divided by (length of a * length of b)
    # use np.dot(a, b) and np.linalg.norm(a)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

for i in range(len(sentences)):
    for j in range(i + 1, len(sentences)):
        print(f"{cosine(vectors[i], vectors[j]):.2f}   {sentences[i]}  <->  {sentences[j]}")