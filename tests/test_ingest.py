import pytest
from docx import Document
from ingest import chunk_text, load_docx, make_header, remove_repeated_lines

def words(n):
    return " ".join(f"w{i}" for i in range(n))

def test_short_text_is_one_chunk():
    assert chunk_text("hello world") == ["hello world"]

def test_empty_text_gives_no_chunks():
    assert chunk_text("   ") == []

def test_chunks_overlap_and_lose_nothing():
    chunks = [c.split() for c in chunk_text(words(25), chunk_size=10, overlap=3)]
    assert all(len(c) <= 10 for c in chunks)
    for left, right in zip(chunks, chunks[1:]):
        assert left[-3:] == right[:3]                      # the last 3 words are repeated
    assert {w for c in chunks for w in c} == set(words(25).split())

def test_no_extra_chunk_when_text_fits_exactly():
    assert len(chunk_text(words(10), chunk_size=10, overlap=3)) == 1

def test_overlap_must_be_smaller_than_chunk():
    with pytest.raises(ValueError):
        chunk_text("a b c", chunk_size=10, overlap=10)

def test_repeated_letterhead_is_removed():
    pages = [{"source": "a.pdf", "page": 1, "text": "ACME Ltd \nfirst page"},
             {"source": "a.pdf", "page": 2, "text": "ACME Ltd\nsecond page"}]
    assert [p["text"] for p in remove_repeated_lines(pages)] == ["first page", "second page"]

def test_single_page_is_untouched():
    pages = [{"source": "a.pdf", "page": 1, "text": "ACME Ltd\nfirst page"}]
    assert remove_repeated_lines(pages) == pages

def test_docx_tables_are_read(tmp_path):
    doc = Document()
    doc.add_paragraph("Intro")
    table = doc.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text, table.rows[0].cells[1].text = "Location", "Pune"
    path = tmp_path / "jd.docx"
    doc.save(path)
    assert "Location: Pune" in load_docx(path)[0]["text"]
    assert "Pune" not in load_docx(path, tables=False)[0]["text"]

def test_header_comes_from_file_name():
    assert make_header("acme_data_science_intern.docx") == "acme data science intern"
