import json
import pytest
import gap
from gap import has_evidence, score_requirements

def req(required, have):
    return {"required": required, "have": have}

def test_score_counts_required_items_only():
    items = [req(True, True), req(True, False), req(False, False), req(False, True)]
    assert score_requirements(items) == 50

def test_score_without_required_items_is_zero():
    assert score_requirements([req(False, True)]) == 0

@pytest.mark.parametrize("evidence, expected", [
    ("Python", True), ("python,  sql", True), ("Java", False), ("", False), ("  ", False)])
def test_evidence_must_be_in_the_skills(evidence, expected):
    assert has_evidence(evidence, "Python, SQL") is expected

def test_gap_check_rejects_invented_evidence(monkeypatch):
    reply = {"advice": "Learn Docker.", "requirements": [
        {"requirement": "SQL", "required": True, "evidence": "SQL"},
        {"requirement": "Docker", "required": True, "evidence": "Docker"}]}     # not in the skills
    monkeypatch.setattr(gap, "get_jd_text", lambda source: "SQL and Docker")
    monkeypatch.setattr(gap.ollama, "chat", lambda **kw: {"message": {"content": json.dumps(reply)}})
    result = gap.gap_check("x.pdf", "SQL")
    assert [r["have"] for r in result["requirements"]] == [True, False]
    assert result["score"] == 50
