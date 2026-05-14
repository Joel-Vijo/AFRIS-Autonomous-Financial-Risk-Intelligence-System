"""
RAG Retrieval Quality Evaluation
──────────────────────────────────
Evaluates vector store retrieval using:
  - Context Relevance: does retrieved content relate to the query?
  - MRR (Mean Reciprocal Rank): rank of first relevant result
  - Hit Rate @ k: fraction of queries with a relevant result in top-k

Uses LLM-as-judge for relevance scoring (no labeled dataset needed).
Also supports RAGAS integration when available.
"""
from __future__ import annotations

from dataclasses import dataclass

import structlog

from core.llm_client import get_llm_client, parse_json_response
from core.vector_store import get_vector_store
from langchain_core.messages import HumanMessage, SystemMessage

log = structlog.get_logger(__name__)

RELEVANCE_JUDGE_PROMPT = """You are evaluating whether a retrieved document is relevant to a financial compliance query.

Query: {query}

Retrieved Document:
{document}

Score the relevance on a scale of 0 to 3:
  0 = Completely irrelevant
  1 = Slightly relevant
  2 = Moderately relevant
  3 = Highly relevant

Return JSON: {{"score": 0-3, "reason": "brief explanation"}}"""


@dataclass
class RAGEvalResult:
    query: str
    hit_rate_at_3: float
    mrr: float
    avg_relevance_score: float
    retrieved_count: int


def evaluate_rag_retrieval(
    test_queries: list[dict],  # [{"query": str, "relevant_keywords": list[str]}]
    k: int = 3,
    use_llm_judge: bool = True,
) -> list[RAGEvalResult]:
    """
    Evaluate RAG retrieval quality.

    Args:
        test_queries: List of {query, relevant_keywords} dicts.
                      relevant_keywords are strings that should appear
                      in a relevant document.
        k: Number of results to retrieve per query.
        use_llm_judge: Use LLM to score relevance (more accurate, costs tokens).

    Returns:
        List of RAGEvalResult per query.
    """
    vector_store = get_vector_store()
    llm = get_llm_client() if use_llm_judge else None
    results = []

    for item in test_queries:
        query = item["query"]
        keywords = [kw.lower() for kw in item.get("relevant_keywords", [])]

        retrieved = vector_store.similarity_search(query, k=k)
        hit = False
        reciprocal_rank = 0.0
        relevance_scores: list[float] = []

        for rank, doc in enumerate(retrieved, start=1):
            content_lower = doc["content"].lower()

            # Keyword-based relevance check
            is_relevant = any(kw in content_lower for kw in keywords) if keywords else False

            if is_relevant and not hit:
                hit = True
                reciprocal_rank = 1.0 / rank

            # LLM relevance scoring
            if llm:
                rel_score = _llm_relevance_score(llm, query, doc["content"])
                relevance_scores.append(rel_score / 3.0)  # normalize to 0–1

        results.append(
            RAGEvalResult(
                query=query,
                hit_rate_at_3=1.0 if hit else 0.0,
                mrr=reciprocal_rank,
                avg_relevance_score=sum(relevance_scores) / len(relevance_scores) if relevance_scores else 0.0,
                retrieved_count=len(retrieved),
            )
        )

    return results


def _llm_relevance_score(llm, query: str, document: str) -> float:
    """Use LLM to judge document relevance to query. Returns 0–3."""
    messages = [
        SystemMessage(content="You evaluate document relevance for RAG systems. Be precise and concise."),
        HumanMessage(content=RELEVANCE_JUDGE_PROMPT.format(query=query, document=document[:800])),
    ]
    try:
        response = llm.invoke(messages)
        parsed = parse_json_response(response.content)
        return float(parsed.get("score", 0))
    except Exception as exc:
        log.warning("LLM relevance scoring failed", error=str(exc))
        return 0.0


def print_rag_eval_report(results: list[RAGEvalResult]) -> None:
    print("\n" + "=" * 70)
    print("RAG RETRIEVAL EVALUATION REPORT")
    print("=" * 70)
    for r in results:
        print(f"Query:       {r.query[:60]}")
        print(f"  Hit@3:     {r.hit_rate_at_3:.2f}")
        print(f"  MRR:       {r.mrr:.3f}")
        print(f"  Relevance: {r.avg_relevance_score:.3f}")
        print()
    avg_hit = sum(r.hit_rate_at_3 for r in results) / len(results) if results else 0
    avg_mrr = sum(r.mrr for r in results) / len(results) if results else 0
    avg_rel = sum(r.avg_relevance_score for r in results) / len(results) if results else 0
    print("-" * 70)
    print(f"Avg Hit@3: {avg_hit:.3f} | Avg MRR: {avg_mrr:.3f} | Avg Relevance: {avg_rel:.3f}")
    print("=" * 70 + "\n")


# ─── Standard test queries for AML domain ────────────────────────────────────

STANDARD_TEST_QUERIES = [
    {
        "query": "OFAC sanctions SDN list AML compliance requirements",
        "relevant_keywords": ["sanctions", "ofac", "sdn", "aml"],
    },
    {
        "query": "offshore jurisdiction shell company red flags",
        "relevant_keywords": ["offshore", "shell", "bvi", "cayman"],
    },
    {
        "query": "suspicious activity report SAR filing threshold",
        "relevant_keywords": ["sar", "suspicious", "report", "filing"],
    },
    {
        "query": "politically exposed person PEP enhanced due diligence",
        "relevant_keywords": ["pep", "politically", "exposed", "due diligence"],
    },
]
