"""Shared metrics and GPU-synchronized timing utilities."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Callable, Sequence

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


@dataclass
class Sample:
    text: str
    label: int


@dataclass
class LatencyStats:
    seq_len: int
    n_runs: int
    mean_ms: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    min_ms: float
    qps: float


@dataclass
class EvalResult:
    model_key: str
    engine: str
    dtype: str
    dataset: str
    n_samples: int
    accuracy: float
    f1: float
    auroc: float
    mean_ms: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    total_s: float
    max_logit_diff: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def compute_latency_stats(times_ms: Sequence[float], seq_len: int = 0) -> LatencyStats:
    arr = np.array(times_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    return LatencyStats(
        seq_len=seq_len,
        n_runs=len(times_ms),
        mean_ms=mean_ms,
        p50_ms=float(np.percentile(arr, 50)),
        p95_ms=float(np.percentile(arr, 95)),
        p99_ms=float(np.percentile(arr, 99)),
        min_ms=float(np.min(arr)),
        qps=1000.0 / mean_ms if mean_ms > 0 else 0.0,
    )


def compute_classification_metrics(
    labels: Sequence[int],
    logits: np.ndarray,
    positive_idx: int = 1,
) -> tuple[float, float, float]:
    """Return (accuracy, f1, auroc) given [N, 2] logits."""
    logits = np.asarray(logits, dtype=np.float64)
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    probs = np.exp(shifted)
    probs /= np.sum(probs, axis=-1, keepdims=True)
    pos_prob = probs[:, positive_idx]
    preds = (np.argmax(logits, axis=-1) == positive_idx).astype(int)
    y_true = np.asarray(labels, dtype=int)
    acc = float(accuracy_score(y_true, preds))
    f1 = float(f1_score(y_true, preds, zero_division=0))
    auroc = float(roc_auc_score(y_true, pos_prob)) if len(set(y_true)) > 1 else 0.0
    return acc, f1, auroc


def time_fn(
    fn: Callable[[], np.ndarray],
    warmup: int = 10,
    iters: int = 50,
    sync_fn: Callable[[], None] | None = None,
) -> tuple[np.ndarray, list[float]]:
    """Run warmup then timed iterations, returning (last_output, latencies_ms)."""
    out = None
    for _ in range(warmup):
        out = fn()
        if sync_fn:
            sync_fn()

    times_ms: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        out = fn()
        if sync_fn:
            sync_fn()
        t1 = time.perf_counter()
        times_ms.append((t1 - t0) * 1000.0)
    assert out is not None
    return out, times_ms
