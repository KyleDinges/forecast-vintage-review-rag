"""Compare passage chunkers without changing the committed runtime corpus.

The fixed benchmark labels legacy chunk IDs. A different chunker can change those
IDs even when it retains the same source evidence, so this experiment transfers
each legacy relevance label to candidate chunks by high text-overlap on the same
release/page before measuring retrieval quality.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

from forecast_vintage_review.corpus import Passage
from forecast_vintage_review.retrieval import BM25EvidenceRetriever
from forecast_vintage_review.schemas import Citation, QuestionRequest, Series
from forecast_vintage_review.services import build_retrieval_query, resolve_question_scope


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASELINE = ROOT / "data" / "corpus" / "passages.json"
CASES_PATH = Path(__file__).with_name("cases.json")
TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


def load_passages(path: Path) -> dict[str, Passage]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {
        item["id"]: Passage(
            citation=Citation(
                id=item["id"],
                release=item["release"],
                section=item["section"],
                page=item["page"],
                excerpt=item["text"],
                source_url=item["source_url"],
                source_checksum=item["source_checksum"],
            ),
            series=tuple(Series(series) for series in item["series"]),
            text=item["text"],
        )
        for item in payload["passages"]
    }


def token_f1(reference: str, candidate: str) -> float:
    """Return set-based lexical F1 for stable evidence-label transfer."""
    reference_tokens = set(TOKEN_PATTERN.findall(reference.lower()))
    candidate_tokens = set(TOKEN_PATTERN.findall(candidate.lower()))
    if not reference_tokens or not candidate_tokens:
        return 0.0
    overlap = len(reference_tokens.intersection(candidate_tokens))
    precision = overlap / len(candidate_tokens)
    recall = overlap / len(reference_tokens)
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def transfer_labels(
    reference_ids: list[str],
    baseline: dict[str, Passage],
    candidate: dict[str, Passage],
    minimum_f1: float,
) -> set[str]:
    """Map a legacy relevant chunk to equivalent candidate chunks on its source page."""
    transferred: set[str] = set()
    for reference_id in reference_ids:
        reference = baseline[reference_id]
        matches = [
            identifier
            for identifier, passage in candidate.items()
            if passage.citation.release == reference.citation.release
            and passage.citation.page == reference.citation.page
            and token_f1(reference.text, passage.text) >= minimum_f1
        ]
        if not matches:
            raise ValueError(f"No candidate chunk reached F1 >= {minimum_f1} for {reference_id}")
        transferred.update(matches)
    return transferred


def ranking_metrics(rankings: list[tuple[list[str], set[str]]]) -> dict[str, float]:
    def recall_at(k: int) -> float:
        return sum(bool(set(ids[:k]).intersection(relevant)) for ids, relevant in rankings) / len(rankings)

    def reciprocal_rank(ids: list[str], relevant: set[str]) -> float:
        return next((1 / rank for rank, identifier in enumerate(ids, start=1) if identifier in relevant), 0.0)

    def ndcg_at_5(ids: list[str], relevant: set[str]) -> float:
        dcg = sum(1 / math.log2(rank + 1) for rank, identifier in enumerate(ids[:5], start=1) if identifier in relevant)
        ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(len(relevant), 5) + 1))
        return dcg / ideal if ideal else 0.0

    return {
        "Recall@1": round(recall_at(1), 4),
        "Recall@3": round(recall_at(3), 4),
        "Recall@5": round(recall_at(5), 4),
        "MRR": round(sum(reciprocal_rank(ids, relevant) for ids, relevant in rankings) / len(rankings), 4),
        "nDCG@5": round(sum(ndcg_at_5(ids, relevant) for ids, relevant in rankings) / len(rankings), 4),
    }


def evaluate_variant(
    baseline: dict[str, Passage],
    candidate: dict[str, Passage],
    cases: list[dict],
    minimum_f1: float,
) -> dict:
    retriever = BM25EvidenceRetriever(list(candidate.values()))
    rankings: list[tuple[list[str], set[str]]] = []
    hard_negative_rejections: list[bool] = []
    for case in cases:
        if not case.get("relevant_passages"):
            continue
        resolution = resolve_question_scope(QuestionRequest(question=case["question"]))
        if resolution.request is None:
            raise ValueError(f"Expected a resolved scope for {case['id']}")
        request = resolution.request
        relevant = transfer_labels(case["relevant_passages"], baseline, candidate, minimum_f1)
        hard_negatives = transfer_labels(case.get("hard_negative_passages", []), baseline, candidate, minimum_f1)
        ranked = retriever.search(build_retrieval_query(request), request.series, request.forecast_releases).ranked
        identifiers = [item.passage.citation.id for item in ranked]
        rankings.append((identifiers, relevant))
        first_relevant = next((rank for rank, identifier in enumerate(identifiers, start=1) if identifier in relevant), None)
        first_negative = next((rank for rank, identifier in enumerate(identifiers, start=1) if identifier in hard_negatives), None)
        hard_negative_rejections.append(first_negative is None or (first_relevant is not None and first_relevant < first_negative))

    word_counts = [len(passage.text.split()) for passage in candidate.values()]
    return {
        "passage_count": len(candidate),
        "word_count": {
            "min": min(word_counts),
            "mean": round(sum(word_counts) / len(word_counts), 2),
            "max": max(word_counts),
        },
        "retrieval_case_count": len(rankings),
        "bm25": ranking_metrics(rankings),
        "hard_negative_rejection_rate": round(sum(hard_negative_rejections) / len(hard_negative_rejections), 4),
        "label_transfer_minimum_f1": minimum_f1,
    }


def parse_variant(value: str) -> tuple[str, Path]:
    name, separator, raw_path = value.partition("=")
    if not separator or not name or not raw_path:
        raise argparse.ArgumentTypeError("Variants must use NAME=PATH format.")
    return name, Path(raw_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare retrieval metrics for alternative passage chunkers.")
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--variant", action="append", required=True, type=parse_variant, metavar="NAME=PATH")
    parser.add_argument("--minimum-f1", type=float, default=0.7)
    args = parser.parse_args()

    baseline = load_passages(args.baseline)
    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    results = {
        name: evaluate_variant(baseline, load_passages(path), cases, args.minimum_f1)
        for name, path in args.variant
    }
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
