"""Model specifications for specialized inference engines and baselines."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    key: str
    repo_id: str
    arch: str  # "modernbert", "deberta_v2", "xlmr", or "qwen3"
    positive_label_idx: int = 0
    max_length: int = 512


MODELS: dict[str, ModelSpec] = {
    "gte_modernbert": ModelSpec(
        key="gte_modernbert",
        repo_id="Alibaba-NLP/gte-reranker-modernbert-base",
        arch="modernbert",
        positive_label_idx=0,
        max_length=512,
    ),
    "bge_m3": ModelSpec(
        key="bge_m3",
        repo_id="BAAI/bge-reranker-v2-m3",
        arch="xlmr",
        positive_label_idx=0,
        max_length=512,
    ),
    "qwen3_reranker": ModelSpec(
        key="qwen3_reranker",
        repo_id="Qwen/Qwen3-Reranker-0.6B",
        arch="qwen3",
        positive_label_idx=1,
        max_length=512,
    ),
}
