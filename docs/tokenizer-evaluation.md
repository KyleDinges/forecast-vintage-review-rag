# Retrieval Tokenizer Evaluation

## Decision

Use spaCy's blank English pipeline for deterministic BM25 tokenization. Retain lowercase alphabetic and number-like tokens and filter tokens marked with spaCy's maintained `is_stop` lexical attribute. No trained language model or network access is required at runtime.

The previous production regex and custom stop-word set remain only as a named baseline in the evaluation script.

## Compared variants

- `legacy_custom`: the retired `[a-z0-9]+` regex plus the project-maintained stop-word set.
- `spacy_tokens`: spaCy English token boundaries without stop-word filtering.
- `spacy_stopwords`: spaCy English tokens with its maintained stop-word attributes.
- `spacy_lexical_stopwords`: the selected spaCy variant, restricted to alphabetic and number-like tokens.
- `llamaindex_style_bm25s`: the `bm25s` English stop-word, PyStemmer, and token-pattern defaults used by LlamaIndex's BM25 retriever.

LangChain was investigated but not added as a separate benchmark variant. Its relevant documented text splitter delegates tokenization to spaCy, so it would not provide an independent lexical analyzer for this BM25 implementation.

## Results

All results use the fixed 17-case annotated retrieval benchmark and the same metadata filtering and BM25 implementation.

| Variant | Recall@1 | Recall@3 | Recall@5 | MRR | nDCG@5 | Hard-negative rejection |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Legacy custom | 0.1765 | 0.7647 | 0.9412 | 0.4824 | 0.5979 | 0.7647 |
| spaCy tokens | 0.2353 | 0.7059 | 0.9412 | 0.4941 | 0.6053 | 0.7059 |
| spaCy stop words | 0.3529 | 0.8235 | 0.9412 | 0.5784 | 0.6697 | 0.7647 |
| **spaCy lexical stop words** | **0.3529** | **0.8235** | **0.9412** | **0.5784** | **0.6697** | **0.7647** |
| LlamaIndex-style bm25s | 0.2941 | 0.7059 | 0.9412 | 0.5206 | 0.6244 | 0.7059 |

The selected spaCy variant improves Recall@1, Recall@3, MRR, and nDCG@5 while preserving Recall@5. Restricting tokens to words and number-like values removes currency and punctuation tokens without changing ranking metrics.

These results preserve repeated query terms during BM25 scoring. Query tokens are converted to a set only when reporting `matched_terms`; the scorer receives the original token sequence so query-term frequency retains its standard BM25 contribution.

## Reproduction

```powershell
python -m evaluations.evaluate_tokenizer_variants
```
