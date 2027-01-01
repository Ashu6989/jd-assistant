from contextlib import asynccontextmanager
from pathlib import Path
import ollama
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from answer import LLM, ask               # importing this loads the embedding model and BM25 once
from chat import chat, list_jds
from gap import gap_check

BASE_DIR = Path(__file__).resolve().parent   # the folder main.py is in

@asynccontextmanager
async def lifespan(app):
    """Runs once when the server starts: load the LLM into RAM so the first question is not slow."""
    try:
        ollama.generate(model=LLM, keep_alive="30m")     # no prompt = load only
    except Exception as err:                             # Ollama is off: start anyway, warn clearly
        print("Warning: could not reach Ollama:", err)
    yield

app = FastAPI(title="JD Assistant", lifespan=lifespan)

class Question(BaseModel):
    question: str = Field(min_length=1, max_length=1000)

class Answer(BaseModel):
    answer: str
    sources: list[str]

class GapRequest(BaseModel):
    source: str                               # a file name from GET /jds
    skills: str = Field(min_length=1, max_length=5000)

class GapItem(BaseModel):
    requirement: str
    required: bool
    evidence: str
    have: bool

class GapResult(BaseModel):
    source: str
    score: int
    requirements: list[GapItem]
    advice: str

class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    skills: str = Field(default="", max_length=5000)     # only needed for check_gap

class ChatAnswer(Answer):                     # answer + sources, plus the tools the model chose
    tools_used: list[str]

@app.get("/")                                 # the home page
def home():
    return FileResponse(BASE_DIR / "static" / "index.html")

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/jds", response_model=list[str])
def jds_endpoint():
    return list_jds()

@app.post("/ask", response_model=Answer)
def ask_endpoint(q: Question):
    return ask(q.question)

@app.post("/gap", response_model=GapResult)
def gap_endpoint(g: GapRequest):
    if g.source not in list_jds():
        raise HTTPException(status_code=404, detail="Unknown JD")
    return gap_check(g.source, g.skills)

@app.post("/chat", response_model=ChatAnswer)
def chat_endpoint(c: ChatRequest):
    return chat(c.question, c.skills)
