"""Learner-written tests for rag_service.py.

Three required test functions — each has at least one real assertion.
"""

import pytest
from rag_service import (
    retrieve,
    build_prompt,
    groundedness_score,
    ABSTAIN_PHRASES,
    STOPWORDS,
)


# ---------------------------------------------------------------------------
# Test 1 — retrieve returns ≤ k dicts with the right keys
# ---------------------------------------------------------------------------

def test_retrieve_returns_k_or_fewer():
    """retrieve('any query', k=5) returns list[dict] of length <= 5
    and each dict has doc_id, title, answer_text keys."""
    results = retrieve("how do I reverse a string in Python", k=5)

    assert isinstance(results, list), "retrieve must return a list"
    assert len(results) <= 5, f"Expected ≤ 5 results, got {len(results)}"

    required_keys = {"doc_id", "title", "answer_text"}
    for item in results:
        assert isinstance(item, dict), "Each result must be a dict"
        assert required_keys.issubset(item.keys()), (
            f"Result dict missing keys. Expected {required_keys}, got {set(item.keys())}"
        )
        assert isinstance(item["doc_id"],      str), "doc_id must be a string"
        assert isinstance(item["title"],       str), "title must be a string"
        assert isinstance(item["answer_text"], str), "answer_text must be a string"


# ---------------------------------------------------------------------------
# Test 2 — build_prompt includes instruction, numbered context, and Answer:
# ---------------------------------------------------------------------------

def test_build_prompt_includes_context():
    """build_prompt produces the canonical template structure."""
    query = "What is a closure in JavaScript?"
    contexts = [
        {"doc_id": f"programmers:{i}", "title": f"Title {i}",
         "answer_text": " ".join([f"word{j}" for j in range(100)])}   # 100 tokens — truncation tested
        for i in range(1, 6)
    ]

    prompt = build_prompt(query, contexts)

    # Instruction line present
    assert 'Answer the question using only the context.' in prompt, \
        "Prompt must contain the instruction line"
    assert "I don't know" in prompt, \
        "Prompt must contain the abstention instruction"

    # Numbered context lines [1] … [5]
    for i in range(1, 6):
        assert f"[{i}] Title {i}:" in prompt, \
            f"Prompt must contain context line [{i}]"

    # Trailing Answer: present
    assert "Answer:" in prompt, "Prompt must end with 'Answer:'"

    # Query present
    assert query in prompt, "Prompt must contain the query"

    # Truncation — each answer_text was 100 tokens; only first 80 should appear
    # word79 is the 80th token (0-indexed); word80 should NOT appear
    assert "word79" in prompt, "80th token (word79) should be included"
    assert "word80" not in prompt, "81st token (word80) should be truncated away"


# ---------------------------------------------------------------------------
# Test 3 — groundedness_score ≈ 0.0 for unrelated answer
# ---------------------------------------------------------------------------

def test_groundedness_zero_for_unrelated_answer():
    """groundedness_score returns near 0.0 when answer shares no content words
    with the context."""
    answer   = "xyzzy plugh quux frobnicate"
    contexts = [
        {"answer_text": "the quick brown fox jumps over the lazy dog"},
        {"answer_text": "python is a general purpose programming language"},
    ]

    score = groundedness_score(answer, contexts)

    assert isinstance(score, float), "groundedness_score must return a float"
    assert 0.0 <= score <= 1.0, "groundedness_score must be in [0, 1]"
    assert score <= 0.1, (
        f"Expected near-zero groundedness for unrelated answer, got {score}"
    )


# ---------------------------------------------------------------------------
# Bonus test — groundedness_score = 0.0 for empty answer
# ---------------------------------------------------------------------------

def test_groundedness_zero_for_empty_answer():
    """groundedness_score returns exactly 0.0 for an empty answer string."""
    contexts = [{"answer_text": "some relevant context about programming"}]
    assert groundedness_score("", contexts) == 0.0
    assert groundedness_score("   ", contexts) == 0.0