"""Compare fixed-corpus BM25 retrieval with optional local persisted-embedding reranking."""

import json
from pathlib import Path

from forecast_vintage_review.config import Settings
from forecast_vintage_review.services import build_retrieval_query, rerank_with_ollama, resolve_question_scope
from forecast_vintage_review.schemas import QuestionRequest
from forecast_vintage_review.workflow import RETRIEVER


def _metrics(ranks: list[int | None]) -> dict:
    eligible = [rank for rank in ranks if rank is not None]
    return {
        "Recall@k": round(sum(rank is not None for rank in ranks) / len(ranks), 4) if ranks else None,
        "MRR": round(sum(1 / rank for rank in eligible) / len(ranks), 4) if ranks else None,
    }


def main() -> None:
    settings = Settings.from_environment()
    if not settings.ollama_base_url:
        print('{"status":"skipped","reason":"OLLAMA_BASE_URL is not configured"}')
        return
    cases = json.loads((Path(__file__).parent / "cases.json").read_text(encoding="utf-8"))
    bm25_ranks: list[int | None] = []
    semantic_ranks: list[int | None] = []
    for case in cases:
        if not case["expected_passages"]:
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
        expected = set(case["expected_passages"])
        rank = lambda rows: next((index + 1 for index, row in enumerate(rows) if row.passage.citation.id in expected), None)
        bm25_ranks.append(rank(candidates))
        semantic_ranks.append(rank(reranked))
    print(json.dumps({"status": "complete", "case_count": len(bm25_ranks), "bm25": _metrics(bm25_ranks), "bm25_plus_semantic_reranking": _metrics(semantic_ranks)}, indent=2))


if __name__ == "__main__":
    main()
