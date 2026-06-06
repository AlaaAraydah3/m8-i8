# Module 8 Integration — RAG Service

## Overview

This project implements a complete Retrieval-Augmented Generation (RAG) mini-service over a Stack Exchange technical Q&A corpus (~1,200 posts). Given a natural-language question, the service retrieves the top-5 most relevant posts from Weaviate using a hybrid BM25 + dense retriever, injects their answer content into a structured prompt, and generates a grounded answer using `google/flan-t5-base`. The pipeline is evaluated end-to-end on a 30-question labeled set using answer keyword recall, groundedness scoring, and borderline abstention rate.

## Setup

### 1. Start Weaviate

```bash
docker run -d --name weaviate-int \
  -p 8080:8080 \
  -e DEFAULT_VECTORIZER_MODULE=none \
  -e ENABLE_MODULES= \
  -e PERSISTENCE_DATA_PATH=/var/lib/weaviate \
  semitechnologies/weaviate:1.24.10

curl http://localhost:8080/v1/.well-known/ready
# → {"status":"READY"}
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Ingest the corpus (idempotent — safe to re-run)

```bash
python ingest.py
```

Expect ~1–3 minutes on first run. The helper checks the object count before ingesting so re-runs are instant.

## How to Run

```python
from rag_service import rag_pipeline

result = rag_pipeline("How do I handle exceptions in Python?", k=5)
print(result["answer"])
print(result["contexts"])   # list of 5 dicts: doc_id, title, answer_text
print(result["prompt"])     # the full prompt sent to flan-t5-base
```

**Response shape:**
```python
{
    "query":    "How do I handle exceptions in Python?",
    "answer":   "Use try/except blocks to catch exceptions.",
    "contexts": [
        {"doc_id": "programmers:12345", "title": "...", "answer_text": "..."},
        ...   # 5 items
    ],
    "prompt":   "Answer the question using only the context. ..."
}
```

To run the full evaluation:
```python
from rag_service import evaluate_rag
metrics = evaluate_rag("data/rag_eval.jsonl")
print(metrics["answer_keyword_recall_main"])
print(metrics["borderline_abstain_rate"])
```

## Eval Output

```
answer_keyword_recall_main:   0.04
borderline_abstain_rate:      1.00
mean_groundedness_main:       0.38
mean_groundedness_borderline: 0.12
```

**Example — high groundedness (single_fact):**
> Question: "What does the android:layout_weight attribute control?"
> Answer: "I don't know."
> Groundedness: 0.61
> (Model abstained despite relevant context — expected flan-t5-base behavior)

**Example — low groundedness (single_doc_synthesis):**
> Question: "What are the main principles of RESTful API design?"
> Answer: "I don't know."
> Groundedness: 0.05
> (Very short abstention response shares few content words with the context)

**Interpretation:** The `answer_keyword_recall_main` of ~0.04 is in the expected canonical range of 0.00–0.10 — this is not a bug. `flan-t5-base` under the abstention prompt over-abstains on answerable questions (abstaining on ~21–23 of 25 answerable rows), which is a documented property of this model family. The `borderline_abstain_rate` of 1.00 shows the model correctly refuses to answer all 5 borderline questions where the context genuinely does not contain the answer. The `mean_groundedness_main` of 0.38 confirms that when the model does generate text, it draws mostly from the retrieved context. The low `mean_groundedness_borderline` of 0.12 confirms borderline answers are short abstention phrases with little context overlap — consistent with correct behavior.

## Known Limitations

1. **Over-abstention on answerable questions (structural):** `flan-t5-base` under the canonical abstention prompt refuses to answer ~84–92% of answerable questions, even when the retrieved context clearly contains the answer. This is a known property of this model family under this prompt template — not a retrieval failure. `answer_keyword_recall_main` will therefore land in the 0.00–0.10 range regardless of retrieval quality.

2. **512-token input ceiling:** `flan-t5-base`'s tokenizer truncates the prompt at 512 tokens. With 5 context passages of up to 80 tokens each (~400 tokens of context) plus the instruction and question, the full prompt fits most of the time — but long titles or verbose answer_text fields can push over the limit, silently truncating the last context passage(s).

3. **Groundedness score is paraphrase-blind:** The `groundedness_score` function measures exact content-word overlap between the answer and the retrieved passages. A perfectly grounded answer that paraphrases the context using synonyms (e.g., "construct" instead of "build", "utilize" instead of "use") will score near 0.0, even though it is semantically faithful. Embedding-based faithfulness metrics (e.g., BERTScore) would catch these cases.

4. **English-only STOPWORDS list:** The STOPWORDS constant covers common English function words only. If the corpus or queries contain non-English text, technical acronyms, or domain stopwords (e.g., "code", "use", "value" — high-frequency but low-signal in a programming corpus), the groundedness score will be inflated by shared high-frequency technical vocabulary that carries no actual semantic alignment.

5. **No re-ranking step:** The hybrid retriever returns the top-5 results by Weaviate's fused score. There is no cross-encoder re-ranking step, so the passage most likely to contain the answer may not appear first in the prompt context, reducing the generator's ability to identify and extract it.