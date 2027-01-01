"""API tests. Ollama is replaced by fakes, so they are fast and give the same result every time."""
import pytest
from fastapi.testclient import TestClient
import answer
import chat
import main

CHUNK = ("Stipend: 10", {"source": "acme_data_science_intern.docx", "page": 1})
client = TestClient(main.app)                 # without "with", the startup code does not run

@pytest.fixture(autouse=True)
def fake_data(monkeypatch):
    """Used by every test: no real index and no real LLM."""
    monkeypatch.setattr(answer, "retrieve", lambda q: [CHUNK, CHUNK])
    monkeypatch.setattr(chat, "retrieve", lambda q: [CHUNK])
    monkeypatch.setattr(main, "list_jds", lambda: ["acme_data_science_intern.docx"])
    monkeypatch.setattr(chat, "list_jds", lambda: ["orbit_robotics.pdf", "orbit_vision.pdf", "acme_data_science_intern.docx"])
    monkeypatch.setattr(answer.ollama, "chat", lambda **kw: {"message": {"content": "10"}})

def test_health_and_home():
    assert client.get("/health").json() == {"status": "ok"}
    assert "JD Assistant" in client.get("/").text

def test_ask_returns_answer_and_unique_sources():
    body = client.post("/ask", json={"question": "Stipend?"}).json()
    assert body == {"answer": "10", "sources": ["acme_data_science_intern.docx, page 1"]}

@pytest.mark.parametrize("body", [{}, {"question": ""}])
def test_ask_rejects_bad_input(body):
    assert client.post("/ask", json=body).status_code == 422

def test_jds_list():
    assert client.get("/jds").json() == ["acme_data_science_intern.docx"]

def test_gap_unknown_jd_is_404():
    assert client.post("/gap", json={"source": "nope.pdf", "skills": "SQL"}).status_code == 404

def test_gap_ok(monkeypatch):
    result = {"source": "acme_data_science_intern.docx", "score": 100, "advice": "None",
              "requirements": [{"requirement": "SQL", "required": True, "evidence": "SQL", "have": True}]}
    monkeypatch.setattr(main, "gap_check", lambda source, skills: result)
    reply = client.post("/gap", json={"source": "acme_data_science_intern.docx", "skills": "SQL"})
    assert reply.json() == result

def fake_llm(monkeypatch, tool_calls):
    """Round 1 returns the given tool calls, round 2 returns "done". Records every message list."""
    replies = [{"role": "assistant", "content": "hi", "tool_calls": tool_calls},
               {"role": "assistant", "content": "done"}]
    seen = []
    def call(messages, tools=None):
        seen.append(list(messages))
        return replies.pop(0)
    monkeypatch.setattr(chat, "call_llm", call)
    return seen

def tool_call(name, **args):
    return {"function": {"name": name, "arguments": args}}

def test_chat_without_a_tool(monkeypatch):
    seen = fake_llm(monkeypatch, None)
    body = client.post("/chat", json={"question": "hello"}).json()
    assert body == {"answer": "hi", "sources": [], "tools_used": []}
    assert len(seen) == 1                                   # only one LLM call was needed

def test_chat_runs_the_tool_and_sends_the_result_back(monkeypatch):
    seen = fake_llm(monkeypatch, [tool_call("search_jds", query="stipend")])
    body = client.post("/chat", json={"question": "Stipend?"}).json()
    assert body["answer"] == "done"
    assert body["tools_used"] == ["search_jds(stipend)"]
    assert "Stipend: 10" in seen[1][-1]["content"]          # the tool result reached round 2

def test_chat_survives_an_unknown_tool(monkeypatch):
    seen = fake_llm(monkeypatch, [tool_call("delete_everything")])
    assert client.post("/chat", json={"question": "x"}).status_code == 200
    assert "no tool called delete_everything" in seen[1][-1]["content"]

def test_find_jd_uses_the_role_to_choose():
    names = chat.list_jds()
    assert chat.find_jd("Orbit vision", names) == "orbit_vision.pdf"
    assert chat.find_jd("Google", names) is None
