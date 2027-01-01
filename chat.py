"""Tool calling: the model reads the question and decides which of our functions to use.

Round 1: we send the question plus a description of each tool. The model replies with
         the name of a tool and its arguments (it cannot run anything itself).
We run that function in Python.
Round 2: we send the result back, and the model writes the final answer."""
import time
import ollama
from answer import LLM, format_context, list_sources, retrieve
from gap import gap_check
from store import collection

SYSTEM = """You help a student with a small set of saved job descriptions (JDs).
Use search_jds for questions about what the JDs say.
Use check_gap when the student asks how their own skills match a company, or what they are missing.
For greetings or small talk, answer directly without a tool.
Use only facts from the tool result. If they do not contain the answer, say you couldn't find it in the JDs.
After each fact from a JD, cite its source in square brackets, like [acme_data_intern.pdf, page 1]
Write in plain text, without markdown symbols."""

# What the model is told about each tool. This is JSON Schema, the same idea as Pydantic models.
TOOLS = [
    {"type": "function", "function": {
        "name": "search_jds",
        "description": "Search the saved job descriptions for facts such as skills, pay, location or eligibility.",
        "parameters": {"type": "object", "required": ["query"], "properties": {
            "query": {"type": "string", "description": "What to look for, in a few words"}}}}},
    {"type": "function", "function": {
        "name": "check_gap",
        "description": "Compare the student's own skills with one company's job description.",
        "parameters": {"type": "object", "required": ["company"], "properties": {
            "company": {"type": "string", "description": "Company name, plus the role if the company has several"}}}}},
]

def list_jds():
    """Names of all stored JD files, without duplicates."""
    return sorted({m["source"] for m in collection.get(include=["metadatas"])["metadatas"]})

def find_jd(company, names):
    """Pick the JD file whose name shares the most words with the company text."""
    wanted = set(company.lower().replace("_", " ").split())
    def overlap(name):
        return len(wanted & set(name.rsplit(".", 1)[0].split("_")))
    best = max(names, key=overlap, default=None)
    return best if best and overlap(best) > 0 else None

def run_tool(name, args, skills):
    """Run one tool. Returns (text for the model, sources). Never raises on a bad request:
    the model gets an error text instead, so it can still reply sensibly."""
    if name == "search_jds":
        query = str(args.get("query", "")).strip()
        if not query:
            return "Error: search_jds needs a query.", []
        chunks = retrieve(query)
        return format_context(chunks), list_sources(chunks)
    if name == "check_gap":
        source = find_jd(str(args.get("company", "")), list_jds())
        if source is None:
            return "Error: no JD for that company. Available files: " + ", ".join(list_jds()), []
        if not skills.strip():
            return "Error: the student has not entered any skills yet.", []
        result = gap_check(source, skills)
        have = [r["requirement"] for r in result["requirements"] if r["have"]]
        missing = [r["requirement"] for r in result["requirements"] if r["required"] and not r["have"]]
        return (f"JD: {source}\nRequired skills covered: {result['score']}%\n"
                f"Have: {', '.join(have)}\nMissing (required): {', '.join(missing)}\n"
                f"Advice: {result['advice']}"), [source]
    return f"Error: there is no tool called {name}.", []

def call_llm(messages, tools=None):
    return ollama.chat(model=LLM, messages=messages, tools=tools, think=False, keep_alive="30m",
                       options={"temperature": 0.1, "num_ctx": 8192})["message"]

def chat(question, skills=""):
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    reply = call_llm(messages, TOOLS)                       # round 1: pick a tool, or just answer
    if not reply.get("tool_calls"):
        return {"answer": reply["content"], "tools_used": [], "sources": []}

    messages.append(reply)                                  # the model must see its own request
    tools_used, sources = [], []
    for call in reply["tool_calls"]:
        name, args = call["function"]["name"], dict(call["function"]["arguments"])
        text, found = run_tool(name, args, skills)
        messages.append({"role": "tool", "tool_name": name, "content": text})
        tools_used.append(f"{name}({', '.join(str(v) for v in args.values())})")
        sources += [s for s in found if s not in sources]

    final = call_llm(messages)                              # round 2: no tools, so it has to answer
    return {"answer": final["content"], "tools_used": tools_used, "sources": sources}

if __name__ == "__main__":
    import sys
    for q in sys.argv[1:] or ["Which internships pay a monthly stipend?"]:
        start = time.time()
        result = chat(q, skills="Python, C++, SQL, pandas, NumPy, scikit-learn, FastAPI, Git, Linux")
        print("Q:", q, "\nTools:", result["tools_used"], "\n" + result["answer"],
              f"\n({time.time() - start:.1f} s)\n")
