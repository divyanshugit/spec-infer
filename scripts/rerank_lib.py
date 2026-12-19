"""ctypes bindings for libinfopt.dylib reranker engines + IR ranking metrics (NDCG@10, MRR@10)."""

from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LIB_PATH = ROOT / "cpp_metal" / "build" / "libinfopt.dylib"
SHADER_DIR = ROOT / "shaders"
WEIGHTS_DIR = ROOT / "weights_rerank"

_LIB: ctypes.CDLL | None = None


def get_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    lib = ctypes.CDLL(str(LIB_PATH))
    c_void_p = ctypes.c_void_p
    c_char_p = ctypes.c_char_p
    c_uint32 = ctypes.c_uint32
    c_size_t = ctypes.c_size_t
    p_i32 = ctypes.POINTER(ctypes.c_int32)
    p_f32 = ctypes.POINTER(ctypes.c_float)

    for name in ("modernbert", "xlmr", "qwen3"):
        getattr(lib, f"infopt_{name}_create_ex").argtypes = [c_char_p, c_char_p, c_uint32, c_uint32, c_uint32]
        getattr(lib, f"infopt_{name}_create_ex").restype = c_void_p
        getattr(lib, f"infopt_{name}_destroy").argtypes = [c_void_p]
        getattr(lib, f"infopt_{name}_destroy").restype = None
        getattr(lib, f"infopt_{name}_forward").argtypes = [c_void_p, p_i32, c_uint32, p_f32]
        getattr(lib, f"infopt_{name}_forward").restype = None
        getattr(lib, f"infopt_{name}_forward_batch").argtypes = [c_void_p, p_i32, p_i32, c_uint32, p_f32]
        getattr(lib, f"infopt_{name}_forward_batch").restype = None
        getattr(lib, f"infopt_{name}_allocated_bytes").argtypes = [c_void_p]
        getattr(lib, f"infopt_{name}_allocated_bytes").restype = c_size_t

    lib.infopt_qwen3_forward_batch_prefix.argtypes = [
        c_void_p, p_i32, c_uint32, p_i32, p_i32, c_uint32, p_f32,
    ]
    lib.infopt_qwen3_forward_batch_prefix.restype = None

    _LIB = lib
    return lib


class CppReranker:
    """Thin zero-copy ctypes wrapper over libinfopt.dylib engines."""

    def __init__(
        self,
        arch: str,
        weights_path: Path | str,
        max_seq: int = 512,
        max_tokens: int = 16384,
        max_batch: int = 64,
    ) -> None:
        self.arch = arch
        self.lib = get_lib()
        create_fn = getattr(self.lib, f"infopt_{arch}_create_ex")
        self._destroy_fn = getattr(self.lib, f"infopt_{arch}_destroy")
        self._fwd_fn = getattr(self.lib, f"infopt_{arch}_forward")
        self._fwd_batch_fn = getattr(self.lib, f"infopt_{arch}_forward_batch")
        self._alloc_fn = getattr(self.lib, f"infopt_{arch}_allocated_bytes")
        self._handle = create_fn(
            str(weights_path).encode("utf-8"),
            str(SHADER_DIR).encode("utf-8"),
            max_seq,
            max_tokens,
            max_batch,
        )
        if not self._handle:
            raise RuntimeError(f"Failed to create {arch} engine from {weights_path}")
        self._out1 = np.empty(2, dtype=np.float32)

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._destroy_fn(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def allocated_bytes(self) -> int:
        return int(self._alloc_fn(self._handle))

    def forward_logits(self, ids: np.ndarray) -> np.ndarray:
        arr = np.ascontiguousarray(ids, dtype=np.int32)
        self._fwd_fn(
            self._handle,
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            len(arr),
            self._out1.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return self._out1.copy()

    def forward_score(self, ids: np.ndarray) -> float:
        out = self.forward_logits(ids)
        if self.arch == "qwen3":
            return float(out[1] - out[0])  # logit(yes) - logit(no)
        return float(out[0])

    def forward_batch_logits(self, flat_ids: np.ndarray, cu_seqlens: np.ndarray) -> np.ndarray:
        flat = np.ascontiguousarray(flat_ids, dtype=np.int32)
        cu = np.ascontiguousarray(cu_seqlens, dtype=np.int32)
        B = len(cu) - 1
        out = np.empty((B, 2), dtype=np.float32)
        self._fwd_batch_fn(
            self._handle,
            flat.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            cu.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            B,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return out

    def forward_batch_scores(self, flat_ids: np.ndarray, cu_seqlens: np.ndarray) -> np.ndarray:
        out = self.forward_batch_logits(flat_ids, cu_seqlens)
        if self.arch == "qwen3":
            return out[:, 1] - out[:, 0]
        return out[:, 0]

    def forward_batch_prefix_logits(
        self,
        prefix_ids: np.ndarray,
        suffix_flat_ids: np.ndarray,
        cu_suffix_lens: np.ndarray,
    ) -> np.ndarray:
        if self.arch != "qwen3":
            raise ValueError("forward_batch_prefix is only supported for qwen3")
        pref = np.ascontiguousarray(prefix_ids, dtype=np.int32)
        suf = np.ascontiguousarray(suffix_flat_ids, dtype=np.int32)
        cu = np.ascontiguousarray(cu_suffix_lens, dtype=np.int32)
        B = len(cu) - 1
        out = np.empty((B, 2), dtype=np.float32)
        self.lib.infopt_qwen3_forward_batch_prefix(
            self._handle,
            pref.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            len(pref),
            suf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            cu.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            B,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return out

    def forward_batch_prefix_scores(
        self,
        prefix_ids: np.ndarray,
        suffix_flat_ids: np.ndarray,
        cu_suffix_lens: np.ndarray,
    ) -> np.ndarray:
        out = self.forward_batch_prefix_logits(prefix_ids, suffix_flat_ids, cu_suffix_lens)
        return out[:, 1] - out[:, 0]


def compute_ranking_metrics(
    scores: np.ndarray,
    labels: np.ndarray,
    qgroups: np.ndarray,
    k: int = 10,
) -> dict[str, float]:
    """Compute exact NDCG@k and MRR@k grouped by query id."""
    ndcgs: list[float] = []
    mrrs: list[float] = []
    uniq = np.unique(qgroups)
    discounts = 1.0 / np.log2(np.arange(2, k + 2, dtype=np.float64))
    for qg in uniq:
        mask = qgroups == qg
        s = scores[mask]
        y = labels[mask].astype(np.float64)
        if y.sum() <= 0:
            continue
        order = np.argsort(-s, kind="mergesort")[:k]
        rel = y[order]
        dcg = float(np.sum(rel * discounts[: len(rel)]))
        ideal = np.sort(y)[::-1][:k]
        idcg = float(np.sum(ideal * discounts[: len(ideal)]))
        ndcgs.append(dcg / idcg if idcg > 0 else 0.0)
        pos = np.where(rel > 0)[0]
        mrrs.append(float(1.0 / (pos[0] + 1)) if len(pos) > 0 else 0.0)
    return {
        "ndcg_at_10": round(float(np.mean(ndcgs)), 4),
        "mrr_at_10": round(float(np.mean(mrrs)), 4),
        "num_queries": len(ndcgs),
    }
