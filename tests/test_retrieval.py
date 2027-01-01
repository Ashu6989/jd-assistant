from retrieval import cap_per_source, rrf, tokenize

def test_sql_does_not_match_nosql():
    assert "sql" not in tokenize("We use NoSQL")
    assert "sql" in tokenize("Strong SQL skills")

def test_cpp_survives_and_stopwords_go():
    assert tokenize("What is the C++ role?") == ["c++", "role"]

def test_rrf_prefers_ids_ranked_well_in_both_lists():
    assert rrf([["a", "b", "c"], ["b", "c", "d"]])[0] == "b"

def test_cap_limits_each_source():
    source_of = {"a1": "a", "a2": "a", "a3": "a", "b1": "b"}
    assert cap_per_source(["a1", "a2", "a3", "b1"], source_of, 2) == ["a1", "a2", "b1"]
