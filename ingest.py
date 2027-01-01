from pathlib import Path
from pypdf import PdfReader
from docx import Document

def load_pdf(path):
    reader = PdfReader(path)
    pages = []
    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        pages.append({"source": path.name, "page": page_num, "text": text})
    return pages

def load_docx(path, tables=True):
    doc = Document(path)
    lines = [p.text for p in doc.paragraphs]
    if tables:                        # doc.paragraphs skips tables, so read them separately
        for table in doc.tables:
            for row in table.rows:    # one line per row, e.g. "Location: Pune, India"
                lines.append(": ".join(cell.text.strip() for cell in row.cells))
    return [{"source": path.name, "page": 1, "text": "\n".join(lines)}]

def remove_repeated_lines(pages):
    """Drop lines that appear on EVERY page of a file, such as a letterhead."""
    if len(pages) < 2:                # one page: nothing can repeat across pages
        return pages
    line_sets = [{line.strip() for line in p["text"].splitlines()} for p in pages]
    repeated = set.intersection(*line_sets)            # lines found on all pages
    cleaned = []
    for p in pages:
        kept = [line for line in p["text"].splitlines() if line.strip() not in repeated]
        cleaned.append({**p, "text": "\n".join(kept)})   # same page, new text
    return cleaned

def make_header(source):
    """"acme_data_intern.pdf" -> "acme data intern". Our file names say company and role."""
    return Path(source).stem.replace("_", " ")

def chunk_text(text, chunk_size=150, overlap=30):
    if chunk_size <= overlap:
        raise ValueError("chunk_size must be greater than overlap")

    words = text.split()              # "a b c" -> ["a", "b", "c"]
    if not words:                     # empty page (e.g. a scanned image)
        return []

    step = chunk_size - overlap       # how far each new chunk moves forward
    chunks = []
    for start in range(0, len(words), step):
        end = start + chunk_size
        chunks.append(" ".join(words[start:end]))   # list of words -> one string
        if end >= len(words):         # this chunk reached the end, so stop
            break
    return chunks

def load_folder(folder, chunk_size=150, overlap=30, clean=True, tables=True):
    """Read every JD and return its chunks. The switches exist so eval.py can measure
    what each improvement is worth; normal use keeps the defaults."""
    chunks = []
    for path in sorted(Path(folder).iterdir()):
        if path.suffix.lower() == ".pdf":
            pages = load_pdf(path)
        elif path.suffix.lower() == ".docx":
            pages = load_docx(path, tables)
        elif path.suffix.lower() == ".txt":
            text = path.read_text(encoding="utf-8")
            pages = [{"source": path.name, "page": 1, "text": text}]
        else:
            continue
        if clean:
            pages = remove_repeated_lines(pages)
        for page in pages:
            for i, piece in enumerate(chunk_text(page["text"], chunk_size, overlap)):
                chunks.append({"source": page["source"], "page": page["page"],
                               "chunk": i, "text": piece})
    return chunks

if __name__ == "__main__":
    chunks = load_folder("data/jds")
    print(len(chunks), "chunks")
    for c in chunks[:3]:
        print(c["source"], "| page", c["page"], "|", c["text"][:80])

    from collections import Counter
    print(Counter(c["source"] for c in chunks))
