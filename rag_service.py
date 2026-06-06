"""Module 8 — Integration Task: RAG Service.

Implement a complete RAG mini-service: retrieve top-k context from Weaviate,
construct a context-injected prompt, call flan-t5-base, return the answer with
the retrieved context, and evaluate end-to-end on a 30-question eval set.

Methodology (canonical — autograder enforces; do not deviate):
- Top-k: k=5. Hybrid retrieval with alpha=0.5.
- Generator: google/flan-t5-base, greedy decoding (num_beams=1, max_new_tokens=128),
  loaded ONCE at module level (not per call).
- Expected canonical baseline answer_keyword_recall_main ~ 0.00–0.10.
"""

import json
import os
import re
from typing import List

import weaviate
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from index_helpers import hybrid_search  # noqa: F401

# ---------------------------------------------------------------------------
# Constants — DO NOT MODIFY (autograder depends on these values)
# ---------------------------------------------------------------------------

CLASS_NAME = "Post"
WEAVIATE_URL = os.getenv("WEAVIATE_URL", "http://localhost:8080")
GENERATOR_MODEL = "google/flan-t5-base"
EMBEDDER_MODEL  = "all-MiniLM-L6-v2"

ABSTAIN_PHRASES = [
    "i don't know",
    "i do not know",
    "not in the context",
    "the context does not",
    "cannot be answered",
    "no information",
]

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "but", "by",
    "can", "could", "did", "do", "does", "for", "from", "had", "has",
    "have", "he", "her", "him", "his", "i", "if", "in", "into", "is",
    "it", "its", "just", "may", "me", "might", "my", "no", "nor", "not",
    "of", "on", "or", "our", "out", "over", "she", "so", "some", "such",
    "than", "that", "the", "their", "them", "then", "there", "these",
    "they", "this", "those", "to", "too", "under", "until", "up", "was",
    "we", "were", "what", "when", "where", "which", "while", "who",
    "will", "with", "would", "you", "your",
}

# ---------------------------------------------------------------------------
# Module-level model loading — loaded ONCE per process
# ---------------------------------------------------------------------------

# Prefer a locally-bundled model to avoid HuggingFace rate limits in CI
def _local_or_remote(name: str, subdir: str) -> str:
    local = os.path.join(os.path.dirname(os.path.abspath(__file__)), subdir)
    return local if os.path.isdir(local) else name

_TOKENIZER = AutoTokenizer.from_pretrained(
    _local_or_remote(GENERATOR_MODEL, "models/flan-t5-base")
)
_MODEL = AutoModelForSeq2SeqLM.from_pretrained(
    _local_or_remote(GENERATOR_MODEL, "models/flan-t5-base")
)
_embedder = SentenceTransformer(
    _local_or_remote(EMBEDDER_MODEL, "models/all-MiniLM-L6-v2")
)

# Weaviate client — created lazily so imports don't crash when container is down
_client: weaviate.Client | None = None


def _get_client() -> weaviate.Client:
    global _client
    if _client is None:
        _client = weaviate.Client(WEAVIATE_URL)
    return _client


# ---------------------------------------------------------------------------
# Helpers (provided / internal)
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


def _tokenize_for_groundedness(text: str) -> set:
    """Lowercase + whitespace+punctuation tokenize + stopword removal."""
    tokens = _TOKEN_RE.findall(text.lower())
    return {t for t in tokens if t and t not in STOPWORDS}


def _whole_word_match(keyword: str, answer: str) -> bool:
    """Case-insensitive whole-word match for answer_keyword_recall_main."""
    pattern = r"\b" + re.escape(keyword) + r"\b"
    return re.search(pattern, answer, flags=re.IGNORECASE) is not None


# ---------------------------------------------------------------------------
# Task 2 — Retrieve
# ---------------------------------------------------------------------------

def retrieve(query: str, k: int = 5) -> List[dict]:
    """Retrieve top-k contexts using hybrid_search with alpha=0.5.

    Returns list of dicts with keys: doc_id, title, answer_text.
    Does a single Weaviate call requesting all three properties.
    """
    client = _get_client()

    # Embed the query for the vector part of hybrid search
    qv = _embedder.encode(query).tolist()

    # One call: hybrid search + property fetch together
    result = (
        client.query
        .get(CLASS_NAME, ["doc_id", "title", "answer_text"])
        .with_hybrid(query=query, vector=qv, alpha=0.5)
        .with_limit(k)
        .do()
    )

    hits = result.get("data", {}).get("Get", {}).get(CLASS_NAME, []) or []
    return [
        {
            "doc_id":      h.get("doc_id", ""),
            "title":       h.get("title", ""),
            "answer_text": h.get("answer_text", ""),
        }
        for h in hits
    ]


# ---------------------------------------------------------------------------
# Task 3 — Build Prompt
# ---------------------------------------------------------------------------

def build_prompt(query: str, contexts: List[dict]) -> str:
    """Build the canonical prompt (exact template — autograder checks byte-for-byte).

    Each context's answer_text is truncated to its first 80 whitespace-split tokens.
    """
    # Build the numbered context lines
    context_lines = []
    for i, ctx in enumerate(contexts, start=1):
        tokens = ctx["answer_text"].split()
        truncated = " ".join(tokens[:80])
        context_lines.append(f"[{i}] {ctx['title']}: {truncated}")

    context_block = "\n".join(context_lines)

    prompt = (
        'Answer the question using only the context. '
        'If the context does not contain the answer, say "I don\'t know."\n\n'
        f"Context:\n{context_block}\n\n"
        f"Question: {query}\n"
        "Answer:"
    )
    return prompt


# ---------------------------------------------------------------------------
# Task 4 — Generate
# ---------------------------------------------------------------------------

def generate(prompt: str) -> str:
    """Call flan-t5-base with greedy decoding (num_beams=1, max_new_tokens=128)."""
    inputs = _TOKENIZER(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=512,
    )
    outputs = _MODEL.generate(
        **inputs,
        max_new_tokens=128,
        num_beams=1,
    )
    return _TOKENIZER.decode(outputs[0], skip_special_tokens=True)


# ---------------------------------------------------------------------------
# Task 5 — RAG Pipeline
# ---------------------------------------------------------------------------

def rag_pipeline(query: str, k: int = 5) -> dict:
    """Compose retrieve → build_prompt → generate.

    Returns: {"query", "answer", "contexts", "prompt"}.
    """
    contexts = retrieve(query, k)
    prompt   = build_prompt(query, contexts)
    answer   = generate(prompt)
    return {
        "query":    query,
        "answer":   answer,
        "contexts": contexts,
        "prompt":   prompt,
    }


# ---------------------------------------------------------------------------
# Task 6 — Groundedness Score
# ---------------------------------------------------------------------------

def groundedness_score(answer: str, contexts: List[dict]) -> float:
    """Content-word overlap: |answer_tokens ∩ context_tokens| / |answer_tokens|.

    Both sides are lowercased, tokenized on whitespace+punctuation, stopwords removed.
    Returns 0.0 for an empty answer.
    """
    answer_tokens = _tokenize_for_groundedness(answer)
    if not answer_tokens:
        return 0.0

    # Concatenate all context answer_texts
    context_text = " ".join(ctx.get("answer_text", "") for ctx in contexts)
    context_tokens = _tokenize_for_groundedness(context_text)

    overlap = answer_tokens & context_tokens
    return len(overlap) / len(answer_tokens)


# ---------------------------------------------------------------------------
# Task 7 — Evaluate RAG
# ---------------------------------------------------------------------------

def evaluate_rag(eval_path: str) -> dict:
    """Run the pipeline over the 30-pair eval set and return the five-key dict.

    Keys:
        answer_keyword_recall_main   — over 25 answerable rows
        borderline_abstain_rate      — over 5 borderline rows
        mean_groundedness_main       — over 25 answerable rows
        mean_groundedness_borderline — over 5 borderline rows
        per_question                 — list of 30 diagnostic dicts
    """
    # Load eval rows
    rows = []
    with open(eval_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    answerable_difficulties = {"single_fact", "single_doc_synthesis"}

    # Accumulators
    kw_recalls       = []   # answerable rows
    grd_main         = []   # answerable rows
    abstain_flags    = []   # borderline rows
    grd_borderline   = []   # borderline rows
    per_question     = []

    for idx, row in enumerate(rows):
        question   = row["question"]
        difficulty = row["difficulty"]
        keywords   = row.get("expected_answer_keywords", [])

        # Run the full pipeline
        result   = rag_pipeline(question, k=5)
        answer   = result["answer"]
        contexts = result["contexts"]

        grd = groundedness_score(answer, contexts)
        answer_lower = answer.lower()

        if difficulty in answerable_difficulties:
            # Keyword recall — whole-word case-insensitive
            if keywords:
                matched = [kw for kw in keywords if _whole_word_match(kw, answer)]
                recall  = len(matched) / len(keywords)
            else:
                matched = []
                recall  = 0.0

            kw_recalls.append(recall)
            grd_main.append(grd)

            per_question.append({
                "row_index":        idx,
                "difficulty":       difficulty,
                "question":         question,
                "answer":           answer,
                "groundedness":     round(grd, 4),
                "matched_keywords": matched,
            })

        else:  # borderline
            # Abstention check — two-clause disjunction
            phrase_abstained = any(p in answer_lower for p in ABSTAIN_PHRASES)
            short_low        = (len(answer.strip()) <= 20) and (grd <= 0.2)
            abstained        = phrase_abstained or short_low

            abstain_flags.append(1 if abstained else 0)
            grd_borderline.append(grd)

            per_question.append({
                "row_index":    idx,
                "difficulty":   difficulty,
                "question":     question,
                "answer":       answer,
                "groundedness": round(grd, 4),
                "abstained":    abstained,
            })

    def _mean(lst):
        return round(sum(lst) / len(lst), 4) if lst else 0.0

    return {
        "answer_keyword_recall_main":   _mean(kw_recalls),
        "borderline_abstain_rate":      _mean(abstain_flags),
        "mean_groundedness_main":       _mean(grd_main),
        "mean_groundedness_borderline": _mean(grd_borderline),
        "per_question":                 per_question,
    }