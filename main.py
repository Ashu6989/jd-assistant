from pathlib import Path
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel
from answer import ask

BASE_DIR = Path(__file__).resolve().parent   # the folder main.py is in
app = FastAPI()

class Question(BaseModel):
    question: str

class Answer(BaseModel):
    answer: str
    sources: list[str]

@app.get("/")                                 # the home page
def home():
    return FileResponse(BASE_DIR / "static" / "index.html")

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/ask", response_model=Answer)
def ask_endpoint(q: Question):
    return ask(q.question)