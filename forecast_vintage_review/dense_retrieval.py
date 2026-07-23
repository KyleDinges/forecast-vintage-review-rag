"""Load the promoted dense retriever from revision-pinned local ONNX artifacts."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .retrieval import BM25EvidenceRetriever, HybridEvidenceRetriever


DENSE_MODEL = "BAAI/bge-small-en-v1.5"
DENSE_MODEL_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"


class OnnxDenseEncoder:
    """Small CPU-only BGE inference adapter with the production encoder interface."""

    def __init__(self, model_directory: Path) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(model_directory / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=512)
        self.tokenizer.enable_padding()
        session_options = ort.SessionOptions()
        session_options.enable_cpu_mem_arena = False
        session_options.enable_mem_pattern = False
        session_options.intra_op_num_threads = 1
        session_options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(model_directory / "onnx" / "model.onnx"),
            sess_options=session_options,
            providers=["CPUExecutionProvider"],
        )

    def encode(self, sentences, **kwargs) -> np.ndarray:
        """Tokenize, run BERT, CLS-pool, and L2-normalize one string or a batch."""
        single = isinstance(sentences, str)
        texts = [sentences] if single else list(sentences)
        encoded = self.tokenizer.encode_batch(texts)
        inputs = {
            "input_ids": np.asarray([item.ids for item in encoded], dtype=np.int64),
            "attention_mask": np.asarray([item.attention_mask for item in encoded], dtype=np.int64),
            "token_type_ids": np.asarray([item.type_ids for item in encoded], dtype=np.int64),
        }
        available_inputs = {item.name for item in self.session.get_inputs()}
        last_hidden_state = self.session.run(
            None, {name: value for name, value in inputs.items() if name in available_inputs}
        )[0]
        embeddings = last_hidden_state[:, 0]
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        normalized = np.divide(embeddings, norms, out=np.zeros_like(embeddings), where=norms != 0)
        return normalized[0] if single else normalized


def resolve_local_model(cache_directory: Path) -> Path:
    """Resolve only an already-cached pinned snapshot; never download at runtime."""
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            DENSE_MODEL,
            revision=DENSE_MODEL_REVISION,
            cache_dir=cache_directory,
            local_files_only=True,
            allow_patterns=["onnx/model.onnx", "tokenizer.json"],
        )
    )


def build_hybrid_retriever(
    bm25: BM25EvidenceRetriever,
    cache_directory: Path,
) -> HybridEvidenceRetriever:
    """Use cached ONNX artifacts when present and otherwise retain BM25 availability."""
    try:
        encoder = OnnxDenseEncoder(resolve_local_model(cache_directory))
        embeddings = np.asarray(encoder.encode([passage.text for passage in bm25.passages]))
        return HybridEvidenceRetriever(
            bm25=bm25,
            dense_encoder=encoder,
            passage_embeddings=embeddings,
        )
    except Exception:
        # Dense retrieval is an enhancement; dependency, cache, or ONNX load failures
        # must preserve the project's deterministic BM25 availability.
        return HybridEvidenceRetriever(bm25)
