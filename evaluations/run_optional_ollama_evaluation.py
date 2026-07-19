"""Compare BM25 with optional local persisted-embedding reranking and emit a retention decision."""

import json
from pathlib import Path

from forecast_vintage_review.config import Settings
from evaluations.run_deterministic_evaluation import ranking_metrics
from forecast_vintage_review.services import build_retrieval_query, rerank_with_ollama, resolve_question_scope
from forecast_vintage_review.schemas import QuestionRequest
from forecast_vintage_review.workflow import RETRIEVER


def main() -> None:
    settings = Settings.from_environment()
    if not settings.ollama_base_url:
        print('{"status":"skipped","reason":"OLLAMA_BASE_URL is not configured"}')
        return
    cases = json.loads((Path(__file__).parent / "cases.json").read_text(encoding="utf-8"))
    bm25_rankings: list[tuple[list[str], set[str]]] = []
    semantic_rankings: list[tuple[list[str], set[str]]] = []
    for case in cases:
        if not case.get("relevant_passages"):
            continue
        resolution = resolve_question_scope(QuestionRequest(question=case["question"]))
        if resolution.request is None:
            continue
        request = resolution.request
        candidates = RETRIEVER.retrieve(build_retrieval_query(request), request.series, request.forecast_releases)
        reranked, reason = rerank_with_ollama(build_retrieval_query(request), candidates, settings)
        if reason:
            print(json.dumps({"status": "skipped", "reason": reason}))
            return
        relevant = set(case["relevant_passages"])
        bm25_rankings.append(([row.passage.citation.id for row in candidates], relevant))
        semantic_rankings.append(([row.passage.citation.id for row in reranked], relevant))
    bm25 = ranking_metrics(bm25_rankings)
    reranked = ranking_metrics(semantic_rankings)
    improves_primary_metrics = reranked["MRR"] > bm25["MRR"] and reranked["nDCG@5"] > bm25["nDCG@5"]
    print(
        json.dumps(
            {
                "status": "complete",
                "case_count": len(bm25_rankings),
                "bm25": bm25,
                "bm25_plus_embedding_reranking": reranked,
                "retention_criterion": "retain only when both MRR and nDCG@5 strictly improve over BM25",
                "retention_decision": "keep_embedding_reranker" if improves_primary_metrics else "remove_embedding_reranker",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
