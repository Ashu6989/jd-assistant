# Learning guide: how JD Assistant works

Read this from top to bottom once. Then use the "Interview questions" parts to revise.
Every number here was measured on this project, on an i7-12700 PC with no graphics card.

The JDs are private, so companies are called Company A, B, C, D and E here. File names such as `acme_data_intern.pdf` are made up.

**Contents**
[Big picture](#the-big-picture) ·
[1 Setup](#step-1-setup) ·
[2 Loading and chunking](#step-2-loading-files-and-chunking) ·
[3 Embeddings](#step-3-embeddings) ·
[4 Vector store](#step-4-vector-store) ·
[5 LLM answer](#step-5-the-llm-answer) ·
[6 API](#step-6-the-api) ·
[7 Web page](#step-7-the-web-page) ·
[8a Gap check](#step-8a-the-skill-gap-check) ·
[8b Gap on the page](#step-8b-gap-check-in-the-api-and-page) ·
[8c Tool calling](#step-8c-tool-calling) ·
[9 Evaluation](#step-9-evaluation-and-better-retrieval) ·
[10 Tests](#step-10-tests-and-polish) ·
[11 Sharing on a LAN](#step-11-sharing-on-your-network) ·
[Glossary](#glossary) ·
[Resume and pitch](#resume-bullets)

---

## The big picture

An **LLM** (large language model) is a program that writes text by predicting the next word again
and again. It learned from public text. It has never seen the job descriptions (JDs) on your PC.

If you ask it about them anyway, it may invent an answer. That is called a **hallucination**.

**RAG** (Retrieval-Augmented Generation) fixes this. Think of an open-book exam:

- **Retrieval**: find the right pages in the book.
- **Augmented**: put those pages on the desk, next to the question.
- **Generation**: write the answer from those pages.

The student (the LLM) does not need to memorise the book. But if you open the wrong page, even a good
student gives a wrong answer. Most of the problems in this project were wrong-page problems.

```mermaid
flowchart TD
    subgraph Once["Done once: python store.py"]
        A[JD files: PDF, DOCX, TXT] --> B[Read text, remove letterhead]
        B --> C[Cut into chunks of 150 words]
        C --> D[Embedding model: text to 384 numbers]
        D --> E[(ChromaDB on disk)]
    end
    subgraph Every["Done for every question"]
        Q[Question] --> V[Vector search: same meaning]
        Q --> K[BM25 search: same words]
        E --> V
        E --> K
        V --> R[RRF merges both lists]
        K --> R
        R --> P[Prompt = rules + top 6 chunks + question]
        P --> L[qwen3.5:4b in Ollama]
        L --> O[Answer with sources]
    end
```

| File | Job |
|---|---|
| `ingest.py` | Read files, clean them, cut them into chunks |
| `store.py` | Turn chunks into vectors and save them |
| `retrieval.py` | Find the best chunks for a question |
| `answer.py` | Build the prompt and ask the LLM |
| `gap.py` | Compare your skills with one JD |
| `chat.py` | Let the LLM choose between search and gap check |
| `main.py` | The web API |
| `static/index.html` | The web page |
| `eval.py` | Measure how good the search is |
| `tests/` | Automatic checks |
| `embed_demo.py` | A small demo of embeddings |

---

## Step 1: Setup

**What was done.** A virtual environment, a Git repo, and Ollama with the model `qwen3.5:4b`.

**How.** A **virtual environment** (`.venv`) is a private folder of Python packages, so this project
cannot break another one. **Ollama** is a program that runs LLMs on your own PC and answers on a local port.
"4b" means about 4 billion **parameters**, the numbers the model learned in training.

**Why this choice.** Some JDs are marked INTERNAL, so they should not be sent to an online service.
Running locally also costs nothing. The alternative is a hosted LLM: smarter and faster, but your text leaves the PC.

**How it affects the system.** With no graphics card, the LLM is the slow part: seconds per answer, while search is nearly instant.

**Trade-offs.** A small model makes more mistakes, so the code around it must be careful.

**Interview questions**

- *Why a local model?* Privacy and zero cost. I accepted slower answers and a weaker model.
- *Why is `data/` in `.gitignore`?* It holds private JDs and my skills. Git history keeps files even after you delete them, so they must never go in.

**Try it yourself** (run everything from inside the `jd-assistant` folder)

```powershell
ollama list
```

---

## Step 2: Loading files and chunking

**What was done.** Read 14 JDs (PDF, Word and text files) and cut them into 44 **chunks**, or short pieces.

**How** (`ingest.py`). The heart of it is `chunk_text`:

```python
words = text.split()                     # cut the text at spaces
step = chunk_size - overlap              # 150 - 30 = 120
for start in range(0, len(words), step): # start at word 0, 120, 240 ...
    end = start + chunk_size             # each chunk is 150 words long
    chunks.append(" ".join(words[start:end]))
    if end >= len(words):                # reached the end, so stop
        break
```

Each chunk starts 120 words after the last one but is 150 words long. So 30 words are repeated.
This **overlap** means a sentence at the border is usually whole in at least one chunk.

Three details around it:

- `load_pdf` works page by page, so an answer can cite the page number.
- `load_docx` also reads tables. The python-docx library keeps paragraphs and tables apart, and the first version read only paragraphs.
  One Word JD had its location and team in a table, so the system could not know them.
- `remove_repeated_lines` drops lines found on every page of a file, such as a company letterhead. One chunk used to be only a letterhead.

**Why not use whole files?** Three reasons. One vector for a long file blurs many topics together.
A long prompt is slow on a CPU. And the embedding model reads only 256 tokens and ignores the rest.

A **token** is a piece of text a model reads: a short word, or part of a long one.

| Chunk size | Chunks | Average tokens | Chunks cut off at 256 tokens |
|---|---|---|---|
| 100 words | 65 | 128 | 0 |
| 150 words | 44 | 181 | 1 |
| 250 words | 31 | 244 | 15 |

With 250 words, half of the chunks lose their ending before they are embedded. No error is shown.

**Trade-offs.** Cutting by word count is simple but can split a list in the middle. Cutting at headings would be
better, but every JD has a different layout. Scanned PDFs have no text, so they would need OCR (reading text from images).

**Interview questions**

- *How did you choose the chunk size?* I tested 100, 150 and 250 on my question set. 150 gave the best MRR (explained in step 9) and fits the embedding model's limit.
- *What is overlap for?* To avoid losing facts that sit on a chunk border. The cost is some repeated text.

**Try it yourself**

```powershell
..\.venv\Scripts\python.exe ingest.py
```

---

## Step 3: Embeddings

**What was done.** Each text becomes a **vector**, a list of 384 numbers. Texts with similar meaning get similar numbers.
That list is called an **embedding**.

**How** (`embed_demo.py`). The model is `all-MiniLM-L6-v2`. To compare two vectors we use **cosine similarity**: how closely they
point in the same direction. Near 1 means similar, near 0 means unrelated.

```python
np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
```

`np.dot` multiplies matching numbers and adds them up. `np.linalg.norm` is the length of a vector.
Dividing by the lengths leaves only the direction.

Measured here:

| Sentence A | Sentence B | Similarity |
|---|---|---|
| Strong Python and SQL skills required | Candidates should know Python and databases | 0.65 |
| Strong Python and SQL skills required | The internship is based in Pune | 0.11 |

The first pair scores high although one says "SQL" and the other says "databases".

**Why this model.** It is small (about 90 MB) and fast on a CPU. Larger models are often more accurate, but slower.

**Trade-offs.** Embeddings are good at meaning and weak at exact words, names and codes. That weakness caused the SQL problem in step 9.

**Interview questions**

- *Is the embedding model the same as the LLM?* No. One turns text into numbers for search. The other writes text.
- *What does `normalize_embeddings=True` do?* It makes every vector length 1. Then the dot product is the cosine similarity, and distance gives the same order.

**Try it yourself**

```powershell
..\.venv\Scripts\python.exe embed_demo.py
```

---

## Step 4: Vector store

**What was done.** The chunks, their vectors and their labels are saved in **ChromaDB**, a database built to find the nearest vectors.

**How** (`store.py`).

- `PersistentClient(path="data/chroma")` saves to disk, so we embed only once.
- Each chunk has an id such as `acme_data_science_intern.docx-p1-c0`: file, page, chunk number.
- **Metadata** (labels) stores the file and page. We use it for citations, and to fetch all chunks of one JD.
- `build_index` deletes the old collection first. Otherwise chunks of a removed or changed file would stay behind.

**Chunk headers.** Before embedding, we add the file name as words:

```python
to_embed = [f'{make_header(c["source"])}\n{c["text"]}' ...]   # "acme data science intern" + the text
```

A chunk from the middle of a JD often never mentions the company. Now its vector carries that information.
Only the vector and the keyword index use the header. The stored text stays as written.

**Alternatives.** With 44 chunks, a plain NumPy array would also work. FAISS is a fast library without a database around it.
pgvector adds vectors to PostgreSQL. Chroma was chosen because it is simple and stores metadata too.

**Trade-offs.** Headers work because our file names are tidy. A file called `JD_final2.pdf` would not help.

**Interview questions**

- *What happens when a JD changes?* I run `store.py` again and restart the server. It rebuilds everything, which takes seconds for 14 files. With thousands I would update only changed files.
- *How do vector databases stay fast?* They use an approximate index such as HNSW, a graph that jumps towards near neighbours instead of checking every vector.

**Try it yourself**

```powershell
..\.venv\Scripts\python.exe store.py
```

---

## Step 5: The LLM answer

**What was done.** Put the best chunks and the question into one text, the **prompt**, and let the LLM answer.

**How** (`answer.py`). The prompt has four rules that matter:

1. Use ONLY the job descriptions below. This reduces hallucination.
2. If the answer is not there, reply with one exact sentence. Code and tests can check for an exact sentence.
3. Cite the file and page after each fact, so you can check it.
4. Each `Job:` line starts a different job, so never mix two jobs. Step 9 explains why this rule exists.

The settings in `ollama.chat`:

| Setting | Meaning |
|---|---|
| `temperature: 0.1` | **Temperature** controls randomness. Low = pick the most likely words. At 1.0 the wording changed on every run and the model added its own guesses |
| `think=False` | Skip the model's long hidden reasoning |
| `num_ctx: 8192` | The **context window**: how many tokens fit in one call, prompt and answer together. Too small, and text gets cut off |
| `keep_alive="30m"` | Keep the model in memory between questions |

**How it affects the system.** `think=False` was the biggest speed-up:

| Question | Thinking on | `think=False` |
|---|---|---|
| 1 | 199.7 s | 14.7 s |
| 2 | 184.3 s | 20.2 s |
| 3 | 55.2 s | 8.4 s |

Loading the model also takes time: about 18 s for a **cold start**, about 6 s when it was already loaded.

**Trade-offs.** Rules in a prompt are requests, not guarantees. A small model sometimes breaks them.

**Interview questions**

- *How do you reduce hallucinations?* Better retrieval first, then strict prompt rules, a fixed refusal sentence, low temperature and citations.
- *Why not fine-tune on the JDs?* Fine-tuning mainly teaches style or behaviour. For facts that change, RAG is easier to update and can show its source.

**Try it yourself**

```powershell
..\.venv\Scripts\python.exe answer.py "Which internships pay a monthly stipend?"
```

---

## Step 6: The API

**What was done.** An **API** lets other programs use our code over HTTP. We built it with FastAPI.

**How** (`main.py`).

```python
class Question(BaseModel):                       # what the request must look like
    question: str = Field(min_length=1, max_length=1000)

@app.post("/ask", response_model=Answer)         # POST /ask runs the function below
def ask_endpoint(q: Question):
    return ask(q.question)
```

**Pydantic** checks the request before our code runs. A missing or empty question gets error 422 automatically.

The endpoint uses `def`, not `async def`, on purpose. FastAPI runs a plain `def` in a separate thread.
Our LLM call blocks for seconds, so inside `async def` it would freeze the server for everyone.

**Why FastAPI.** Checks and a documentation page (`/docs`) come free. Flask would also work, with more manual code.

**Trade-offs.** There is no login and no request limit. That is fine on your own PC and not fine on the internet.

**Interview questions**

- *Why POST and not GET for a question?* The question goes in the request body, not in the URL, where it could end up in logs and history.
- *What limits the throughput?* The LLM. One CPU can only generate so many tokens, so extra users wait.

**Try it yourself**

```powershell
..\.venv\Scripts\python.exe -m uvicorn main:app
```

Then open http://127.0.0.1:8000/docs

---

## Step 7: The web page

**What was done.** One HTML file with a text box, a button and the answer.

**How** (`static/index.html`). JavaScript sends the question with `fetch`, waits, and shows the reply.
The button is disabled while waiting, so you cannot send the same question twice.

The key safety choice is `textContent` instead of `innerHTML`. `innerHTML` would run any HTML inside the text. If a JD contained a
script, it would run in your browser. That attack is called **XSS** (cross-site scripting). `textContent` shows it as plain text.

**Why no React?** One page with two forms does not need a framework or a build step.

**Trade-offs.** The answer appears all at once. Showing words as they are generated (**streaming**) would feel faster.

**Interview question**

- *How do you prevent XSS here?* All text from the model goes in through `textContent`, never as HTML.

---

## Step 8a: The skill gap check

**What was done.** Compare your skills with one JD: what you have, what is missing, a score and advice.

**How** (`gap.py`). This is not search. We need the WHOLE JD, so we fetch all its chunks by file name.

The reply must be data that code can use, not a paragraph. So we use **structured output**: we give Ollama a JSON schema,
made from Pydantic models, and it can only produce JSON of that shape.

```python
class Requirement(BaseModel):
    requirement: str   # e.g. "TensorFlow or PyTorch"
    required: bool     # False for "preferred" or "a plus"
    evidence: str      # words copied from your skills, or ""
```

**The score went through three versions.** This is good interview material.

| Version | Idea | Problem found |
|---|---|---|
| v1 | Two lists: have and missing | "TensorFlow or PyTorch" became two misses. Nice-to-have skills counted like required ones. It marked FastAPI as known but REST APIs as missing. It listed skills the JD never asked for |
| v2 | One list with `required` and `have` for each item | Fixed the v1 problems above. But it kept whole lines together: knowing NumPy, pandas and scikit-learn but not PyTorch made the whole line "missing". It also counted degree and marks as skills |
| v3 (now) | One item per skill, plus `evidence` checked by code | Some errors remain, listed below |

The main idea of v3 is that **the model does not decide `have`**. It must copy the words from your skills that prove it. Then plain code checks them:

```python
quote = " ".join(evidence.lower().split())              # ignore case and extra spaces
return bool(quote) and quote in " ".join(skills.lower().split())
```

If the quote is not really in your skills, the answer is "missing". The model cannot invent a skill for you.

Results with the same skills list, both on temperature 0:

| JD | v2 | v3 | What changed |
|---|---|---|---|
| Company C (AI engineer) | 67% (7 items, 43 s) | 92% (14 items, 58 s) | Only "PyTorch or TensorFlow" is missing, which is correct |
| Company D (AI/ML intern) | 62% (12 items, 63 s) | 50% (30 items, 97 s) | Each skill is counted on its own, and eligibility rules are gone |

These timings are rough: other programs were running on the PC at the time.

> **The score is only as good as the skills list.** A skill you forget to write in `data/my_skills.txt` counts as missing.

**What is still wrong in v3**

- Three Company D items from the "preferred" section were marked as required.
- "Generative AI" was marked missing although the skills describe an LLM app.
- It accepted "operating systems" as proof of "software engineering fundamentals". The code proves that the quote exists, not that it is a good match.
- "Machine learning" was left out for Company C.
- It does not always split lists. For Company A it kept some whole sentences as one item, and scored 80% from only 5 required items.

**Trade-offs.** v3 writes more text, so it is slower. Treat the score as a guide, not a fact.

**Interview questions**

- *Temperature 0 gave the same result every time. Is that good?* It is repeatable, not correct. v1 was wrong in the same way on every run.
- *Why let code compute the score?* Counting is exact in Python. LLMs are unreliable at arithmetic.
- *How do you trust the model's matches?* I make it quote its evidence and check the quote in code.

**Try it yourself**

```powershell
..\.venv\Scripts\python.exe gap.py
```

This checks the first JD. To choose others, add their file names after `gap.py`.

---

## Step 8b: Gap check in the API and page

**What was done.** Two endpoints, `GET /jds` and `POST /gap`, and a new section on the page.

**How.**

- `GET /jds` reads the file names from the collection and removes duplicates with a set. The page uses it to fill the dropdown.
- `POST /gap` takes `{source, skills}`. An unknown file gives error 404. Without that check, the code would crash with error 500.
- The page sorts items into Have, Missing (required), Missing (nice to have) and Advice. It uses `filter` on the two true/false fields.

**Why send the skills in the request?** The server does not need to store personal data, and a friend can use their own list.

**Trade-offs.** One check takes up to a minute or more, and the page only shows "Comparing...". JD requirements never change, so they
could be extracted once and saved. That would be the next speed-up.

**Interview question**

- *404 or 422: what is the difference?* 422 means the request has the wrong shape. 404 means the shape is fine but that JD does not exist.

---

## Step 8c: Tool calling

**What was done.** A `POST /chat` endpoint where the model itself chooses between two functions.

**What is tool calling?** An LLM can only write text. It cannot search files. With **tool calling**, we describe our functions to it.
It replies with a request such as "call `search_jds` with query = stipend". **Our code** runs the function and sends the result back.

An **agent** is an LLM that uses tools in a loop: choose a step, see the result, choose the next one, until done.
Ours does at most one round of tools, so it is a very small agent. Calling it a "tool-calling assistant" is more honest.

```mermaid
sequenceDiagram
    participant U as You
    participant C as chat.py
    participant M as LLM
    U->>C: Where is the Company A internship?
    C->>M: Question + descriptions of 2 tools
    M-->>C: Please call search_jds
    C->>C: Run the real Python function
    C->>M: Here is the result
    M-->>C: Final answer
    C-->>U: Answer + tools used + sources
```

**How** (`chat.py`).

- `TOOLS` describes each function in JSON. The `description` is what the model uses to choose, so its wording matters.
- `run_tool` runs the chosen function. It uses plain `if` checks on the name, so the model can never run anything else.
- `find_jd` turns a company name into the right file by counting shared words.

Three cases are handled:

| Case | What happens |
|---|---|
| No tool chosen (for example "hello") | The first reply is the answer |
| Unknown tool name | The model gets an error text and can still reply |
| Unknown company | The model gets the list of available files |

Measured here:

| Message | Tool chosen | Time |
|---|---|---|
| Hello, who are you? | none | 7.7 s |
| Where is the Company A internship located? | `search_jds` | 21.6 s |
| What skills am I missing for Google? | `check_gap`, then a polite "no JD for Google" | 16.1 s |
| What skills am I missing for the Company E internship? | `check_gap` (3 LLM calls) | 35.0 s |

**Trade-offs.** Two LLM calls instead of one, so more waiting. A gap check through chat needs three: choose, compare, write.
The model can also choose the wrong tool. So the page uses `/ask` by default and tools only when you tick the box.

**Interview questions**

- *Who runs the tool?* My code. The model only asks for it, so I control what is allowed.
- *When would you not use an agent?* When the steps are always the same. A fixed pipeline is faster, cheaper and easier to test.
- *What about a malicious JD that says "ignore your rules"?* That is **prompt injection**. Here the tools only read data, so the damage is limited to a wrong answer.

---

## Step 9: Evaluation and better retrieval

### The problem

"Which companies ask for SQL?" gave a wrong answer. Four JDs ask for SQL. Vector search returned chunks from only one file,
even with 8 chunks. Then the LLM said no JD mentions SQL.

The LLM was not the main problem. It never saw the right pages. "SQL" is one short word inside a 150-word chunk, so it barely moves that chunk's vector.

A first idea was a filter: only chunks that contain the letters "SQL". It failed, because "NoSQL" also contains them, and it broke every question not about SQL.

### First measure, then fix

Trying a few questions by hand is not proof. So there is now a set of 30 questions, each with the expected files and a phrase that must be in the chunk.

`eval.py` scores the search alone, without the LLM. That makes it quick and repeatable. It reports:

| Metric | Question it answers |
|---|---|
| **file@k** | Is a chunk from a right file in the top k? |
| **hit@k** (hit rate) | Is a chunk with the expected phrase in the top k? |
| **recall@k** | What share of ALL expected files did we find? Important for "which companies..." |
| **MRR** (mean reciprocal rank) | How high is the first right chunk? 1st place = 1, 2nd = 0.5, 3rd = 0.33, then the average |

Why file@k is not enough: a letterhead chunk from the right file counts as correct there, but it answers nothing. The old system had file@4 = 0.90 but hit@4 = 0.70.

### The fixes

**BM25** is classic keyword search. A chunk scores higher when it contains the question's words, when those words are rare in the other chunks,
and when the chunk is short. We split text into whole words, so "sql" never matches "nosql".

**Hybrid search** uses both: vectors for meaning, BM25 for exact words. Their scores are on different scales, so we cannot just add them.
**RRF** (Reciprocal Rank Fusion) uses only the positions:

```python
points[chunk_id] = points.get(chunk_id, 0) + 1 / (c + rank)   # c = 60
```

A chunk that is 1st and 3rd gets 1/61 + 1/63. A chunk that does well in both lists wins. 60 is the usual value; it stops first place from dominating.

### Results: one change at a time

30 questions. Each row adds one change to the row above, except where it says otherwise.

| Setup | hit@4 | recall@4 | hit@6 | recall@6 | MRR |
|---|---|---|---|---|---|
| 1. Vector only (old system) | 0.70 | 0.58 | 0.80 | 0.67 | 0.52 |
| 2. + BM25 hybrid with RRF | 0.80 | 0.75 | 0.90 | 0.86 | 0.66 |
| 3. + chunk headers | 0.87 | 0.80 | 0.87 | 0.84 | 0.73 |
| 4. + letterhead cleaning | 0.83 | 0.77 | 0.90 | 0.88 | 0.76 |
| **5. + Word tables (used now, with k=6)** | 0.90 | 0.83 | **0.97** | **0.94** | **0.80** |
| 6. Row 5 + at most 2 chunks per file | 0.87 | 0.79 | 0.90 | 0.87 | 0.78 |
| 7. Row 5 + at most 1 chunk per file | 0.87 | 0.80 | 0.87 | 0.80 | 0.76 |
| Row 6 with 100-word chunks | 0.90 | 0.86 | 0.93 | 0.89 | 0.73 |
| Row 6 with 250-word chunks | 0.80 | 0.78 | 0.90 | 0.87 | 0.75 |

**What this teaches**

- **Hybrid search was the biggest single gain.**
- **Not every sensible idea helps.** The limit per file was meant to bring more companies into the list. It pushed out the second or third chunk of the right file, so it is switched off.
- **Steps can dip.** Letterhead cleaning lowered hit@4 by one question but raised MRR. With 30 questions, one question is worth 0.03, so small differences may be luck.
- **From old to new** (vector only with k=4, to row 5 with k=6): hit rate 0.70 to 0.97, recall 0.58 to 0.94, MRR 0.52 to 0.80.

The size rows were measured with the 2-chunk limit on, so compare them with row 6, not row 5.

### Before and after, with the full system

Better search alone fixed the SQL question. The robotics question needed one more change, in the prompt.

| Question | Old system | Better search only | Better search + new prompt (now) |
|---|---|---|---|
| Which companies ask for SQL? | "I couldn't find that" (9.7 s) | 3 of 4 companies (21.7 s) | 3 of 4 companies (19.7 s) |
| Do I need robotics experience for the Company B roles? | Mixed up the two roles (17.2 s) | Right chunks found, but still mixed up the roles (20.3 s) | Roles kept apart (14.2 s), with one weak spot |

**What the SQL answer still misses.** Company D. Its chunk is not in the top 6, because SQL is one small item in a long list of skills.

**What the robotics question teaches.** After the search was fixed, the right text was in the prompt, and the model still gave one role the other role's sentence.
So it was now a generation problem. The fix is in `format_context`: chunks are grouped by file, with a line such as `Job: acme data science intern` above each group.
The weak spot: the JD lists robotics projects and hands-on hardware work as required, and the answer played that down with "not strictly needed".

My first version used headings like `=== JOB: ... ===`. The model copied them into its answers. Plain `Job:` lines and "answer once, in a few sentences" stopped that.

**The cost.** Six chunks instead of four means more tokens to read, so an answer is often a few seconds slower.

### Checking full answers for faithfulness

**Faithfulness** means that every claim in the answer is supported by the retrieved text. The method: take 10 answers from the final version, compare each claim with the JD
by hand, then check that the cited page really contains it. An AI assistant (Claude) did this check, so read a few yourself too.

| Result | Answers |
|---|---|
| Every claim supported by the JD | 10 of 10 |
| Also followed all the prompt rules | 9 of 10 |

The one rule-breaker was "Which JD asks for Kubernetes?". It correctly said that none do, but added a list of other jobs instead of only the fixed refusal sentence.

Two citation mistakes appeared in the SQL answer: a `.docx` ending on a file that is a PDF, and a wrong page number next to the right one.
So do not trust the citations the model writes. The "Sources" list under the answer comes from code and is always real.

Ten answers is a spot check, not proof. A larger test would use more questions and a second reviewer.


### Limits of this evaluation

- The same 30 questions were used to choose the settings and to report the result. That makes the numbers a bit optimistic. A separate, unseen set would be fairer.
- The questions were written by someone who had read the JDs. Real users word things differently.
- "Which companies..." questions are a weak spot of every top-k search. If seven JDs match and k is 6, one must be missed. Scanning all JDs is the right tool for those.

**Interview questions**

- *How do you know your RAG system is good?* I measure retrieval on its own with hit rate, recall and MRR. Then I check full answers for faithfulness.
- *Hit rate or recall?* Hit rate for questions with one answer. Recall for list questions, because finding one of four companies is not enough.
- *Why RRF and not a weighted sum?* Cosine and BM25 scores have different scales. RRF needs only ranks and no tuning.
- *What would you try next?* A **reranker**: a second model that reads the question and each chunk together and sorts the top 20 again. More accurate, but slower.

**Try it yourself** (add `-v` to see which questions fail)

```powershell
..\.venv\Scripts\python.exe eval.py 6 -v
```

---

## Step 10: Tests and polish

**What was done.** 32 automatic tests with pytest, a short `requirements.txt`, a README, and loading the models once.

**How.**

- **Chunking tests** check that no word is lost, the overlap is right, and letterheads and tables are handled.
- **Gap tests** check that only required items count and that invented evidence is rejected.
- **API tests** replace Ollama with a **mock**, a fake that returns a fixed reply. Real LLM answers are slow and can change, so they make bad tests.

**Loading once.** Python runs a file's top-level code only on the first import. So the embedding model and the BM25 index load once, when the server starts.
The `lifespan` function in `main.py` also asks Ollama to load the LLM at startup. Your first question no longer pays for the cold start.
If Ollama is off, the server still starts and prints a warning.

**Trade-offs.** Mocked tests prove that our code works, not that the answers are good. That is what step 9 is for. You need both.

**Interview question**

- *How do you test an app that uses an LLM?* Normal tests with a mocked LLM for the code, and a separate evaluation set for quality.

**Try it yourself**

```powershell
..\.venv\Scripts\python.exe -m pytest -q
```

---

## Step 11: Sharing on your network

This is only a description. Nothing on the PC was changed for it.

1. Start the server so that other devices can reach it. `0.0.0.0` means "listen on every network connection", not just this PC:

   ```powershell
   ..\.venv\Scripts\python.exe -m uvicorn main:app --host 0.0.0.0 --port 8000
   ```

2. Find your IPv4 address with `ipconfig`. It often looks like `192.168.x.x`.
3. Windows may ask whether to allow Python through the firewall. Allow **private networks** only.
4. Friends on the same Wi-Fi open `http://<your address>:8000`.

**Before you do this**

- There is no login. Anyone on that network can read answers from your JDs, including the INTERNAL ones. Remove those files first and run `store.py` again.
- Do not do this on college or public Wi-Fi.
- All users share one CPU, so they wait for each other.
- Press Ctrl+C to stop sharing.

---

## Glossary

| Word | Meaning |
|---|---|
| Agent | An LLM that chooses and uses tools in a loop until a task is done |
| API | A way for programs to talk to each other, here over HTTP |
| BM25 | Keyword search that rewards rare matching words and short texts |
| Chunk | A short piece of a document |
| Cold start | The slow first call, while a model loads into memory |
| Context window | How many tokens a model can handle in one call |
| Cosine similarity | How closely two vectors point the same way; near 1 = similar |
| Embedding | A list of numbers that stands for the meaning of a text |
| Faithfulness | Whether every claim in an answer is supported by the retrieved text |
| Hallucination | A confident answer that is made up |
| Hit rate@k | Share of questions with a right chunk in the top k |
| HNSW | A graph that finds near vectors quickly without checking all of them |
| Hybrid search | Vector search and keyword search together |
| LLM | Large language model: predicts the next token, again and again |
| Metadata | Labels stored with a chunk, such as file and page |
| Mock | A fake part used in tests |
| MRR | Average of 1/position of the first right result |
| Prompt | The full text sent to the LLM |
| Prompt injection | Text in a document that tries to give the LLM new orders |
| RAG | Find relevant text first, then let the LLM answer from it |
| Recall@k | Share of all expected results found in the top k |
| RRF | Merges ranked lists using only positions |
| Structured output | Forcing the LLM to reply in a fixed JSON shape |
| Temperature | Randomness of the LLM's word choice |
| Token | A word or part of a word, as a model reads it |
| Tool calling | The LLM asks for a function, and our code runs it |
| Vector | A list of numbers |

---

## Resume bullets

Use only what you can explain. Say that the eval set has 30 questions if someone asks.

- Built a fully local RAG assistant over 14 job descriptions (FastAPI, ChromaDB, Ollama) with cited answers and no data leaving the machine.
- Raised retrieval hit rate from 0.70 to 0.97 and MRR from 0.52 to 0.80 on a 30-question evaluation set, using hybrid BM25 and vector search with rank fusion, chunk headers and table extraction.
- Built a skill-gap checker with schema-constrained LLM output in which every matched skill is verified against the user's own text, and covered the code with 32 automated tests.

## Two-minute pitch

> During placements I had many job descriptions in different formats, and I kept re-reading them to answer simple questions. So I built JD Assistant. You ask a
> question in plain English, and it answers from the JDs and shows the source file and page.
>
> It uses RAG. I cut the documents into chunks, turn them into embeddings and store them in ChromaDB. For each question I find the best chunks and give them to a
> 4-billion-parameter model that runs locally through Ollama. I chose a local model because some of the JDs are internal.
>
> The interesting part was finding out why it failed. I asked which companies want SQL, and it said none. Four of them do. The search had never found those chunks,
> because embeddings capture meaning and are weak at exact words. So I wrote 30 test questions and measured the search on its own. I then added keyword search and merged
> both rankings. I also added the company name to each chunk and read Word tables, which I had been missing. Hit rate went from 70 to 97 percent. One idea, limiting chunks
> per company, made the results worse, so I left it out.
>
> It also compares my skills with a JD. The model has to quote the part of my skills that proves each match, and my code checks the quote. Next I would add a reranker and
> test on questions I have not tuned on.

## STAR story: the SQL question

- **Situation.** My RAG assistant answered "Which companies ask for SQL?" with "none". Four of the 14 JDs ask for it.
- **Task.** Find the real cause and fix it without breaking other questions.
- **Action.** I looked at the retrieved chunks and saw that all of them came from one company, so the search was failing, not just the LLM. A quick text filter matched "NoSQL" and
  broke other questions, so I dropped it. I wrote 30 questions with expected sources and measured hit rate, recall and MRR. Then I added one change at a time: BM25 with rank fusion, chunk headers,
  letterhead cleaning and table extraction. I rejected a per-file limit because recall fell.
- **Result.** Hit rate rose from 0.70 to 0.97 and recall from 0.58 to 0.94. The SQL question now finds 3 of the 4 companies instead of none.
- **What I learned.** Check retrieval before blaming the model, and measure every change, because some good ideas make things worse.

If you built parts of this with an AI assistant and the interviewer asks, say so. Then explain the decisions. That is what they want to hear.
