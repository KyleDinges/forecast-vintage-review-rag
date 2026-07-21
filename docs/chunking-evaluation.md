# Passage chunking evaluation

## Decision

Use spaCy's rule-based English `sentencizer` for PDF passage boundaries, then retain the project's existing deterministic 280-word packing and 40-word overlap. The former regex splitter and LlamaIndex were evaluated but are not project dependencies because neither improved retrieval on this corpus.

## Method

All variants used the same six pinned EIA PDFs, narrative pages, cleanup rules, metadata tagging, and BM25 retrieval. The candidate corpora each contained 102 passages.

The established benchmark labels exact legacy chunk IDs. Because a chunker can legitimately alter IDs and boundaries, `evaluations/evaluate_chunking_variants.py` transfers each legacy relevance label to candidate chunks on the same release/page when lexical set-overlap F1 clears a declared threshold. This evaluates retrieval of the same source evidence rather than favoring a method that preserves old IDs.

LlamaIndex Core 0.14.23 used its native `SentenceSplitter` with a 360-token size and 52-token overlap, calibrated to the existing 102-passage corpus size. spaCy 3.8.14 used its blank English rule-based `sentencizer`; no downloaded language model is required.

## Results

At a label-transfer F1 threshold of 0.4:

| Chunker | Recall@1 | Recall@3 | Recall@5 | MRR | nDCG@5 | Hard-negative rejection |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Regex baseline | 0.4118 | 0.8824 | 0.9412 | 0.6196 | 0.6527 | 0.7647 |
| spaCy sentencizer | **0.4706** | 0.8824 | 0.9412 | **0.6520** | **0.6686** | 0.7647 |
| LlamaIndex `SentenceSplitter` | 0.3529 | 0.8235 | 0.8824 | 0.5735 | 0.6010 | 0.7647 |

The ordering was unchanged with the looser F1 threshold of 0.3. spaCy improves first-rank retrieval and ranking quality without increasing the corpus size or adding a heavyweight framework dependency.
