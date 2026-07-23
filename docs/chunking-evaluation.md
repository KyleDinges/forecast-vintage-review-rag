# Passage chunking evaluation

## Decision

Use spaCy's rule-based English `sentencizer` for PDF passage boundaries, then retain the project's existing deterministic 280-word packing and 40-word overlap. The former regex splitter and LlamaIndex were evaluated but are not project dependencies because neither improved retrieval on this corpus.

## Method

All variants used the same six pinned EIA PDFs, narrative pages, cleanup rules, metadata tagging, and BM25 retrieval. The candidate corpora each contained 102 passages.

The established benchmark labels exact legacy chunk IDs. Because a chunker can legitimately alter IDs and boundaries, `evaluations/evaluate_chunking_variants.py` transfers each legacy relevance label to candidate chunks on the same release/page when lexical set-overlap F1 clears a declared threshold. This evaluates retrieval of the same source evidence rather than favoring a method that preserves old IDs.

This transfer changes the meaning of the retrieval metrics. A single manually labeled chunk can map to multiple overlapping candidate chunks, and any transferred chunk counts as a relevant result. The experiment applies the same transfer procedure to the regex baseline, so even its metrics use expanded evidence-equivalence labels rather than the benchmark's original exact chunk IDs. Hard-negative labels are expanded by the same procedure.

Consequently, these results answer: "Did retrieval return a chunk containing sufficiently similar evidence?" They do not answer: "Did retrieval return the exact manually labeled chunk?" The values are valid for comparing chunkers within this experiment, but they are not directly comparable to the production deterministic evaluation or tokenizer experiment, both of which use the original exact-ID relevance labels. A higher Recall@1 here can partly reflect multiple acceptable transferred chunks rather than stronger exact-chunk ranking.

LlamaIndex Core 0.14.23 used its native `SentenceSplitter` with a 360-token size and 52-token overlap, calibrated to the existing 102-passage corpus size. spaCy 3.8.14 used its blank English rule-based `sentencizer`; no downloaded language model is required.

## Results

At a label-transfer F1 threshold of 0.4, using transferred evidence-equivalence labels:

| Chunker | Recall@1 | Recall@3 | Recall@5 | MRR | nDCG@5 | Hard-negative rejection |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Regex baseline | 0.4118 | 0.8824 | 0.9412 | 0.6196 | 0.6527 | 0.7647 |
| spaCy sentencizer | **0.4706** | 0.8824 | 0.9412 | **0.6520** | **0.6686** | 0.7647 |
| LlamaIndex `SentenceSplitter` | 0.3529 | 0.8235 | 0.8824 | 0.5735 | 0.6010 | 0.7647 |

The ordering was unchanged with the looser F1 threshold of 0.3. Within this transferred-label comparison, spaCy improves first-rank retrieval and ranking quality without increasing the corpus size or adding a heavyweight framework dependency.

These figures should be interpreted only as relative chunker results:

- `0.4706` Recall@1 for the spaCy sentencizer means the first result matched at least one transferred evidence-equivalent chunk in 8 of 17 cases.
- It must not be compared directly with an exact-ID Recall@1 from `run_deterministic_evaluation.py` or `evaluate_tokenizer_variants.py`.
- Changes to the F1 threshold can change how many chunks qualify as relevant, so reports should always include the threshold.
- Future runs should report the number of transferred relevant and hard-negative chunks per case alongside ranking metrics, making label expansion visible.
