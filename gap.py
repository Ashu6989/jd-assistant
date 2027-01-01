import json
import time
from pathlib import Path
import ollama
from pydantic import BaseModel
from store import collection

BASE_DIR = Path(__file__).resolve().parent
LLM = "qwen3.5:4b"

class Requirement(BaseModel):
    """What the model fills in for one requirement. Field order matters: the model writes
    them top to bottom, so it has to look for evidence before anything else is decided."""
    requirement: str   # worded as in the JD, e.g. "TensorFlow or PyTorch"
    required: bool     # False if the JD calls it preferred, a plus or an advantage
    evidence: str      # the words copied from your skills that cover it, or "" if none

class GapReport(BaseModel):
    requirements: list[Requirement]
    advice: str

def get_jd_text(source):
    r = collection.get(where={"source": source})       # every chunk of ONE JD
    if not r["ids"]:
        raise ValueError(f"No chunks found for {source}")
    parts = sorted(                                     # back into reading order
        zip(r["ids"], r["metadatas"], r["documents"]),
        key=lambda x: (x[1]["page"], int(x[0].rsplit("-c", 1)[1])),
    )
    return "\n".join(doc for _, _, doc in parts)

def has_evidence(evidence, skills):
    """True only if the quoted words really are in the skills text, so the model
    cannot claim a skill you never wrote down."""
    quote = " ".join(evidence.lower().split())         # ignore case and extra spaces
    return bool(quote) and quote in " ".join(skills.lower().split())

def score_requirements(requirements):
    """Percentage of the REQUIRED items you have. Nice-to-have items do not count."""
    must = [r for r in requirements if r["required"]]
    if not must:
        return 0
    return round(100 * sum(r["have"] for r in must) / len(must))

def build_gap_prompt(jd, skills):
    return f"""Compare the candidate's skills with the job description.

Job description:
{jd}

Candidate's skills:
{skills}

List the technical skills and knowledge the job description asks for.
- One item per skill: split "NumPy, pandas and SQL" into three items.
- But keep alternatives joined by "or" together as ONE item, for example "TensorFlow or PyTorch".
- Skip degrees, marks, eligibility, duties and soft skills such as communication.
- Do not add anything the job description does not ask for.
For each item:
- "required" is false if the job description calls it preferred, good to have, a plus or an advantage.
- "evidence" is the exact word or phrase copied from the candidate's skills that covers it.
  One matching alternative is enough. If nothing covers it, use an empty string.
In "advice", say in 1-2 sentences which missing required skills to learn first.
Reply as JSON matching this schema: {json.dumps(GapReport.model_json_schema())}"""

def gap_check(source, skills):
    response = ollama.chat(
        model=LLM,
        messages=[{"role": "user", "content": build_gap_prompt(get_jd_text(source), skills)}],
        format=GapReport.model_json_schema(),          # forces valid JSON of this shape
        options={"temperature": 0, "num_ctx": 8192},   # room for a long JD plus the reply
        think=False,
        keep_alive="30m",                              # keep the model in RAM between calls
    )
    report = GapReport.model_validate_json(response["message"]["content"])
    requirements = [
        {"requirement": r.requirement, "required": r.required, "evidence": r.evidence,
         "have": has_evidence(r.evidence, skills)}     # decided by code, not by the model
        for r in report.requirements
    ]
    return {"source": source, "score": score_requirements(requirements),
            "requirements": requirements, "advice": report.advice}

if __name__ == "__main__":
    import sys
    skills = (BASE_DIR / "data" / "my_skills.txt").read_text(encoding="utf-8")
    first_jd = min(m["source"] for m in collection.get(include=["metadatas"])["metadatas"])
    for source in sys.argv[1:] or [first_jd]:          # file names you typed, or the first JD
        start = time.time()
        result = gap_check(source, skills)
        reqs = result["requirements"]
        print(f"== {source} | required skills you have: {result['score']}%")
        print("Have:                  ", "; ".join(f"{r['requirement']} <- {r['evidence']}" for r in reqs if r["have"]))
        print("Missing (required):    ", "; ".join(r["requirement"] for r in reqs if r["required"] and not r["have"]))
        print("Missing (nice to have):", "; ".join(r["requirement"] for r in reqs if not r["required"] and not r["have"]))
        print("Advice:", result["advice"])
        print(f"({time.time() - start:.1f} s)\n")
