"""High-level out-of-the-box Reranker API backed by spec-infer custom GPU engines."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
from transformers import AutoConfig, AutoTokenizer

from scripts.curate_rerank_corpus import QWEN_MID, QWEN_PREFIX_HEAD, QWEN_SUFFIX_TAIL
from scripts.export_rerankers import export_bge_m3, export_gte_modernbert, export_qwen3_reranker
from scripts.rerank_lib import LIB_PATH, ROOT, WEIGHTS_DIR, CppReranker


@dataclass(frozen=True)
class RankedDocument:
    index: int
    score: float
    text: str


_MODEL_REGISTRY = {
    "Alibaba-NLP/gte-reranker-modernbert-base": ("modernbert", "gte_modernbert", export_gte_modernbert),
    "BAAI/bge-reranker-v2-m3": ("xlmr", "bge_m3", export_bge_m3),
    "Qwen/Qwen3-Reranker-0.6B": ("qwen3", "qwen3_reranker", export_qwen3_reranker),
}


def _ensure_native_lib() -> None:
    if not LIB_PATH.exists():
        subprocess.run(["make", "-C", str(ROOT / "cpp_metal")], check=True)


class Reranker:
    """Drop-in cross-encoder reranker accelerated by custom Metal 4 GPU kernels.

    Example:
        >>> from spec_infer import Reranker
        >>> reranker = Reranker("Qwen/Qwen3-Reranker-0.6B", quant="fp16")
        >>> results = reranker.rank("how does metal 4 work?", ["doc a...", "doc b..."])
    """

    def __init__(
        self,
        model_id: str = "Alibaba-NLP/gte-reranker-modernbert-base",
        quant: str = "fp16",
        max_seq: int = 512,
        max_batch: int = 64,
    ) -> None:
        if model_id not in _MODEL_REGISTRY:
            supported = ", ".join(_MODEL_REGISTRY)
            raise ValueError(f"Unsupported model_id={model_id!r}. Supported: {supported}")
        if quant not in ("fp16", "int8"):
            raise ValueError("quant must be 'fp16' or 'int8'")

        _ensure_native_lib()
        arch, key, exporter = _MODEL_REGISTRY[model_id]
        self.model_id = model_id
        self.arch = arch
        self.quant = quant
        self.max_seq = max_seq

        weights_path = WEIGHTS_DIR / f"{key}_{quant}.bin"
        if not weights_path.exists():
            WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
            weights_path = exporter(quant=quant, force=False)

        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self._engine = CppReranker(
            arch=arch,
            weights_path=weights_path,
            max_seq=max_seq,
            max_tokens=max(16384, max_batch * max_seq),
            max_batch=max_batch,
        )
        if arch == "qwen3":
            self._qwen_head = self.tokenizer.encode(QWEN_PREFIX_HEAD, add_special_tokens=False)
            self._qwen_mid = self.tokenizer.encode(QWEN_MID, add_special_tokens=False)
            self._qwen_tail = np.asarray(
                self.tokenizer.encode(QWEN_SUFFIX_TAIL, add_special_tokens=False), dtype=np.int32
            )

    def score(self, query: str, documents: Sequence[str]) -> np.ndarray:
        """Return relevance scores for a query against a batch of documents (zero padding)."""
        docs = list(documents)
        if not docs:
            return np.empty(0, dtype=np.float32)

        if self.arch == "qwen3":
            q_toks = self.tokenizer.encode(query, add_special_tokens=False)[:96]
            pref = np.asarray(self._qwen_head + q_toks + self._qwen_mid, dtype=np.int32)
            max_doc = max(4, self.max_seq - len(pref) - len(self._qwen_tail))
            doc_enc = self.tokenizer(docs, add_special_tokens=False, truncation=True, max_length=max_doc)["input_ids"]
            sufs = [np.concatenate([np.asarray(d, dtype=np.int32), self._qwen_tail]) for d in doc_enc]
            if len(docs) >= 4:
                suf_flat = np.concatenate(sufs).astype(np.int32)
                suf_cu = np.zeros(len(sufs) + 1, dtype=np.int32)
                suf_cu[1:] = np.cumsum([len(s) for s in sufs])
                return self._engine.forward_batch_prefix_scores(pref, suf_flat, suf_cu)
            fulls = [np.concatenate([pref, s]) for s in sufs]
            flat = np.concatenate(fulls).astype(np.int32)
            cu = np.zeros(len(fulls) + 1, dtype=np.int32)
            cu[1:] = np.cumsum([len(s) for s in fulls])
            return self._engine.forward_batch_scores(flat, cu)

        enc = self.tokenizer(
            [query] * len(docs),
            docs,
            truncation=True,
            max_length=self.max_seq,
            padding=False,
            return_attention_mask=False,
        )["input_ids"]
        seqs = [np.asarray(ids, dtype=np.int32) for ids in enc]
        if len(seqs) == 1:
            return np.asarray([self._engine.forward_score(seqs[0])], dtype=np.float32)
        flat = np.concatenate(seqs).astype(np.int32)
        cu = np.zeros(len(seqs) + 1, dtype=np.int32)
        cu[1:] = np.cumsum([len(s) for s in seqs])
        return self._engine.forward_batch_scores(flat, cu)

    def rank(self, query: str, documents: Sequence[str], top_k: int | None = None) -> list[RankedDocument]:
        """Score and return documents sorted by descending relevance."""
        docs = list(documents)
        scores = self.score(query, docs)
        order = np.argsort(-scores, kind="mergesort")
        if top_k is not None:
            order = order[:top_k]
        return [RankedDocument(index=int(i), score=float(scores[i]), text=docs[int(i)]) for i in order]

    def close(self) -> None:
        self._engine.close()

    def __enter__(self) -> "Reranker":
        return self

    def __exit__(self, *args) -> None:
        self.close()
