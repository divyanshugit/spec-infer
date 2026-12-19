"""Version 1 (V3): Python + Custom Metal Kernels (M5 Pro MPP + Fused Wqkv+RoPE + Fused GeGLU + BK=64 FA)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

from benchmarks.common import (
    EvalResult,
    LatencyStats,
    Sample,
    compute_classification_metrics,
    compute_latency_stats,
    time_fn,
)
from benchmarks.models import ModelSpec
from scripts.weight_io import quantize_int8_per_row


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


_SHADER_CACHE: dict[str, object] = {}


def _get_shaders():
    if not _SHADER_CACHE:
        _SHADER_CACHE["common"] = torch.mps.compile_shader(Path("shaders/common_ops.metal").read_text())
        _SHADER_CACHE["gemm"] = torch.mps.compile_shader(Path("shaders/gemm.metal").read_text())
        _SHADER_CACHE["gemm_mpp"] = torch.mps.compile_shader(Path("shaders/gemm_mpp.metal").read_text())
        _SHADER_CACHE["fqkv"] = torch.mps.compile_shader(Path("shaders/fused_qkv_mpp.metal").read_text())
        _SHADER_CACHE["attn"] = torch.mps.compile_shader(Path("shaders/attention.metal").read_text())
        _SHADER_CACHE["attn_mpp"] = torch.mps.compile_shader(Path("shaders/attention_mpp.metal").read_text())
    return (
        _SHADER_CACHE["common"],
        _SHADER_CACHE["gemm"],
        _SHADER_CACHE["gemm_mpp"],
        _SHADER_CACHE["fqkv"],
        _SHADER_CACHE["attn"],
        _SHADER_CACHE["attn_mpp"],
    )


def _make_rope_lut(max_seq: int, head_dim: int, theta: float, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    half_d = head_dim >> 1
    d = np.arange(half_d, dtype=np.float64)
    inv_freq = np.power(float(theta), -2.0 * d / float(head_dim))
    s = np.arange(max_seq, dtype=np.float64)[:, None]
    ang = s * inv_freq[None, :]
    cos_t = torch.from_numpy(np.cos(ang).astype(np.float32)).contiguous().to(device)
    sin_t = torch.from_numpy(np.sin(ang).astype(np.float32)).contiguous().to(device)
    return cos_t, sin_t


class PyMetalModernBERT:
    """Custom Metal-kernel ModernBERT (V3: Fused Wqkv+RoPE + Fused Wi+GeGLU + BK=64 MPP FA + Shape-Tuned Tiles)."""

    def __init__(self, spec: ModelSpec, quant: str = "fp16", max_seq: int = 512):
        self.spec = spec
        self.quant = quant
        self.device = torch.device("mps")
        self.common, self.gemm, self.gemm_mpp, self.fqkv, self.attn, self.attn_mpp = _get_shaders()

        self.tokenizer = AutoTokenizer.from_pretrained(spec.repo_id, local_files_only=True)
        cfg = AutoConfig.from_pretrained(spec.repo_id, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(
            spec.repo_id, dtype=torch.float32, local_files_only=True
        )
        sd = model.state_dict()

        self.H = int(cfg.hidden_size)
        self.I = int(cfg.intermediate_size)
        self.L = int(cfg.num_hidden_layers)
        self.nh = int(cfg.num_attention_heads)
        self.hd = self.H // self.nh
        self.eps = float(cfg.norm_eps)
        self.sliding_window = int(getattr(cfg, "sliding_window", getattr(cfg, "local_attention", 128) // 2))
        self.pooling = str(getattr(cfg, "classifier_pooling", "mean"))
        self.scale = float(self.hd ** -0.5)

        rope_params = getattr(cfg, "rope_parameters", None) or {}
        full_theta = float(
            rope_params.get("full_attention", {}).get("rope_theta", getattr(cfg, "global_rope_theta", 160000.0) or 160000.0)
        )
        local_theta = float(
            rope_params.get("sliding_attention", {}).get("rope_theta", getattr(cfg, "local_rope_theta", 10000.0) or 10000.0)
        )
        self.cos_full, self.sin_full = _make_rope_lut(max_seq, self.hd, full_theta, self.device)
        self.cos_local, self.sin_local = _make_rope_lut(max_seq, self.hd, local_theta, self.device)

        layer_types = getattr(cfg, "layer_types", None)
        if layer_types is None:
            every_n = int(getattr(cfg, "global_attn_every_n_layers", 3))
            layer_types = ["full_attention" if (i % every_n == 0) else "sliding_attention" for i in range(self.L)]
        self.is_sliding = [lt == "sliding_attention" for lt in layer_types]

        def to_lin(t: torch.Tensor, allow_q: bool = True):
            if quant == "int8" and allow_q:
                q, s = quantize_int8_per_row(t.cpu().numpy())
                return (torch.from_numpy(q).to(self.device), torch.from_numpy(s).to(self.device))
            return t.half().contiguous().to(self.device)

        self.emb_w = sd["model.embeddings.tok_embeddings.weight"].half().contiguous().to(self.device)
        self.emb_ln = sd["model.embeddings.norm.weight"].half().contiguous().to(self.device)

        self.layers = []
        for i in range(self.L):
            p = f"model.layers.{i}"
            attn_ln = sd[f"{p}.attn_norm.weight"].half().contiguous().to(self.device) if f"{p}.attn_norm.weight" in sd else None
            self.layers.append({
                "attn_ln": attn_ln,
                "wqkv": to_lin(sd[f"{p}.attn.Wqkv.weight"]),
                "wo": to_lin(sd[f"{p}.attn.Wo.weight"]),
                "mlp_ln": sd[f"{p}.mlp_norm.weight"].half().contiguous().to(self.device),
                "wi": to_lin(sd[f"{p}.mlp.Wi.weight"]),
                "w_mlp_o": to_lin(sd[f"{p}.mlp.Wo.weight"]),
            })

        self.final_ln = sd["model.final_norm.weight"].half().contiguous().to(self.device)
        self.head_dense = sd["head.dense.weight"].half().contiguous().to(self.device)
        self.head_ln = sd["head.norm.weight"].half().contiguous().to(self.device)
        cls_w = sd["classifier.weight"].half().contiguous()
        cls_b = sd["classifier.bias"].half().contiguous()
        if cls_w.shape[0] == 1:
            cls_w = torch.cat([cls_w, torch.zeros_like(cls_w)], dim=0)
            cls_b = torch.cat([cls_b, torch.zeros_like(cls_b)], dim=0)
        self.cls_w = cls_w.to(self.device)
        self.cls_b = cls_b.to(self.device)
        self.dummy_half = torch.zeros(max(self.H, 2 * self.I, 3 * self.H), dtype=torch.float16, device=self.device)

        # Reusable scratchpads (no buf_qkv, no buf_wi!)
        self.max_seq = max_seq
        self.buf_x = torch.empty((max_seq, self.H), dtype=torch.float16, device=self.device)
        self.buf_norm = torch.empty((max_seq, self.H), dtype=torch.float16, device=self.device)
        self.buf_q = torch.empty((self.nh, max_seq, self.hd), dtype=torch.float16, device=self.device)
        self.buf_k = torch.empty((self.nh, max_seq, self.hd), dtype=torch.float16, device=self.device)
        self.buf_v = torch.empty((self.nh, max_seq, self.hd), dtype=torch.float16, device=self.device)
        self.buf_attn = torch.empty((max_seq, self.H), dtype=torch.float16, device=self.device)
        self.buf_act = torch.empty((max_seq, self.I), dtype=torch.float16, device=self.device)
        self.buf_pool = torch.empty((self.H,), dtype=torch.float16, device=self.device)
        self.buf_head = torch.empty((self.H,), dtype=torch.float16, device=self.device)
        self.buf_head_ln = torch.empty((self.H,), dtype=torch.float16, device=self.device)
        self.buf_logits = torch.empty((2,), dtype=torch.float16, device=self.device)
        torch.mps.synchronize()

    @property
    def engine_name(self) -> str:
        return f"py_metal_{self.quant}"

    def _linear(self, A, W, C, M: int, N: int, K: int, epilogue: int = 0, bias=None, residual=None):
        b = bias if bias is not None else self.dummy_half
        r = residual if residual is not None else self.dummy_half
        if isinstance(W, tuple):
            Wq, Ws = W
            if M == 1:
                self.gemm.gemv_int8(A, Wq, Ws, b, r, C, N, K, epilogue, threads=(_ceil_div(N, 4) * 128,), group_size=(128,))
            elif M <= 32:
                self.gemm_mpp.mpp_gemm_int8_16x32(
                    A, Wq, Ws, b, r, C, M, N, K, epilogue,
                    threads=(_ceil_div(N, 32) * 64, _ceil_div(M, 16)), group_size=(64, 1),
                )
            elif M <= 64:
                self.gemm_mpp.mpp_gemm_int8_32x64(
                    A, Wq, Ws, b, r, C, M, N, K, epilogue,
                    threads=(_ceil_div(N, 64) * 128, _ceil_div(M, 32)), group_size=(128, 1),
                )
            else:
                self.gemm_mpp.mpp_gemm_int8_64x64(
                    A, Wq, Ws, b, r, C, M, N, K, epilogue,
                    threads=(_ceil_div(N, 64) * 128, _ceil_div(M, 64)), group_size=(128, 1),
                )
        else:
            if M == 1:
                self.gemm.gemv_fp16(A, W, b, r, C, N, K, epilogue, threads=(_ceil_div(N, 4) * 128,), group_size=(128,))
            elif M <= 32:
                self.gemm_mpp.mpp_gemm_fp16_16x32(
                    A, W, b, r, C, M, N, K, epilogue,
                    threads=(_ceil_div(N, 32) * 64, _ceil_div(M, 16)), group_size=(64, 1),
                )
            elif M <= 64:
                self.gemm_mpp.mpp_gemm_fp16_32x64(
                    A, W, b, r, C, M, N, K, epilogue,
                    threads=(_ceil_div(N, 64) * 128, _ceil_div(M, 32)), group_size=(128, 1),
                )
            elif M <= 256 or N < 128:
                self.gemm_mpp.mpp_gemm_fp16_64x64(
                    A, W, b, r, C, M, N, K, epilogue,
                    threads=(_ceil_div(N, 64) * 128, _ceil_div(M, 64)), group_size=(128, 1),
                )
            else:
                self.gemm_mpp.mpp_gemm_fp16_64x128(
                    A, W, b, r, C, M, N, K, epilogue,
                    threads=(_ceil_div(N, 128) * 128, _ceil_div(M, 64)), group_size=(128, 1),
                )

    def _fused_wqkv_rope(self, A, Wqkv, cos_t, sin_t, S: int):
        nh, H = self.nh, self.H
        if isinstance(Wqkv, tuple):
            Wq, Ws = Wqkv
            if S <= 32:
                self.fqkv.mpp_modernbert_wqkv_rope_int8_16(
                    A, Wq, Ws, cos_t, sin_t, self.buf_q, self.buf_k, self.buf_v, S, nh, H,
                    threads=(3 * nh * 64, _ceil_div(S, 16)), group_size=(64, 1),
                )
            elif S <= 96:
                self.fqkv.mpp_modernbert_wqkv_rope_int8_32(
                    A, Wq, Ws, cos_t, sin_t, self.buf_q, self.buf_k, self.buf_v, S, nh, H,
                    threads=(3 * nh * 128, _ceil_div(S, 32)), group_size=(128, 1),
                )
            else:
                self.fqkv.mpp_modernbert_wqkv_rope_int8_64(
                    A, Wq, Ws, cos_t, sin_t, self.buf_q, self.buf_k, self.buf_v, S, nh, H,
                    threads=(3 * nh * 128, _ceil_div(S, 64)), group_size=(128, 1),
                )
        else:
            if S <= 32:
                self.fqkv.mpp_modernbert_wqkv_rope_fp16_16(
                    A, Wqkv, cos_t, sin_t, self.buf_q, self.buf_k, self.buf_v, S, nh, H,
                    threads=(3 * nh * 64, _ceil_div(S, 16)), group_size=(64, 1),
                )
            elif S <= 96:
                self.fqkv.mpp_modernbert_wqkv_rope_fp16_32(
                    A, Wqkv, cos_t, sin_t, self.buf_q, self.buf_k, self.buf_v, S, nh, H,
                    threads=(3 * nh * 128, _ceil_div(S, 32)), group_size=(128, 1),
                )
            else:
                self.fqkv.mpp_modernbert_wqkv_rope_fp16_64(
                    A, Wqkv, cos_t, sin_t, self.buf_q, self.buf_k, self.buf_v, S, nh, H,
                    threads=(3 * nh * 128, _ceil_div(S, 64)), group_size=(128, 1),
                )

    def _fused_geglu(self, A, Wi, C, M: int, I: int, K: int):
        if isinstance(Wi, tuple):
            Wq, Ws = Wi
            if M <= 32:
                self.gemm_mpp.mpp_gemm_geglu_int8_16x32(
                    A, Wq, Ws, C, M, I, K,
                    threads=(_ceil_div(I, 32) * 64, _ceil_div(M, 16)), group_size=(64, 1),
                )
            elif M <= 96:
                self.gemm_mpp.mpp_gemm_geglu_int8_32x64(
                    A, Wq, Ws, C, M, I, K,
                    threads=(_ceil_div(I, 64) * 128, _ceil_div(M, 32)), group_size=(128, 1),
                )
            else:
                self.gemm_mpp.mpp_gemm_geglu_int8_64x64(
                    A, Wq, Ws, C, M, I, K,
                    threads=(_ceil_div(I, 64) * 128, _ceil_div(M, 64)), group_size=(128, 1),
                )
        else:
            if M <= 32:
                self.gemm_mpp.mpp_gemm_geglu_fp16_16x32(
                    A, Wi, C, M, I, K,
                    threads=(_ceil_div(I, 32) * 64, _ceil_div(M, 16)), group_size=(64, 1),
                )
            elif M <= 96:
                self.gemm_mpp.mpp_gemm_geglu_fp16_32x64(
                    A, Wi, C, M, I, K,
                    threads=(_ceil_div(I, 64) * 128, _ceil_div(M, 32)), group_size=(128, 1),
                )
            else:
                self.gemm_mpp.mpp_gemm_geglu_fp16_64x64(
                    A, Wi, C, M, I, K,
                    threads=(_ceil_div(I, 64) * 128, _ceil_div(M, 64)), group_size=(128, 1),
                )

    def forward_ids(self, input_ids_1d: torch.Tensor) -> np.ndarray:
        S = int(input_ids_1d.shape[0])
        H, I, nh = self.H, self.I, self.nh

        self.common.modernbert_embed_ln_simd_fp16(
            input_ids_1d, self.emb_w, self.emb_ln, self.buf_x, S, H, self.eps,
            threads=(S * 32,), group_size=(32,),
        )

        for idx, layer in enumerate(self.layers):
            if idx == 0:
                attn_in = self.buf_x
            else:
                self.common.layernorm_simd_fp16(
                    self.buf_x, layer["attn_ln"], self.dummy_half, self.buf_norm, S, H, self.eps, 0,
                    threads=(S * 32,), group_size=(32,),
                )
                attn_in = self.buf_norm

            cos_t = self.cos_local if self.is_sliding[idx] else self.cos_full
            sin_t = self.sin_local if self.is_sliding[idx] else self.sin_full
            self._fused_wqkv_rope(attn_in, layer["wqkv"], cos_t, sin_t, S)

            win = self.sliding_window if self.is_sliding[idx] else 0
            if S <= 32:
                self.attn.modernbert_flash_attn_d64_fp16(
                    self.buf_q, self.buf_k, self.buf_v, self.buf_attn, S, S, nh, win, self.scale,
                    threads=(_ceil_div(S, 4) * 128, nh), group_size=(128, 1),
                )
            else:
                self.attn_mpp.mpp_modernbert_fa_32x64(
                    self.buf_q, self.buf_k, self.buf_v, self.buf_attn, S, nh, win, self.scale,
                    threads=(_ceil_div(S, 32) * 128, nh), group_size=(128, 1),
                )

            self._linear(self.buf_attn, layer["wo"], self.buf_x, S, H, H, epilogue=2, residual=self.buf_x)

            self.common.layernorm_simd_fp16(
                self.buf_x, layer["mlp_ln"], self.dummy_half, self.buf_norm, S, H, self.eps, 0,
                threads=(S * 32,), group_size=(32,),
            )
            self._fused_geglu(self.buf_norm, layer["wi"], self.buf_act, S, I, H)
            self._linear(self.buf_act, layer["w_mlp_o"], self.buf_x, S, H, I, epilogue=2, residual=self.buf_x)

        self.common.layernorm_simd_fp16(
            self.buf_x, self.final_ln, self.dummy_half, self.buf_norm, S, H, self.eps, 0,
            threads=(S * 32,), group_size=(32,),
        )
        if self.pooling == "mean":
            self.common.mean_pool_fp16(
                self.buf_norm, self.buf_pool, S, H,
                threads=(H,), group_size=(min(H, 256),),
            )
            pooled = self.buf_pool
        else:
            pooled = self.buf_norm[0]

        self._linear(pooled, self.head_dense, self.buf_head, 1, H, H, epilogue=4, bias=self.dummy_half)
        self.common.layernorm_simd_fp16(
            self.buf_head, self.head_ln, self.dummy_half, self.buf_head_ln, 1, H, self.eps, 0,
            threads=(32,), group_size=(32,),
        )
        self._linear(self.buf_head_ln, self.cls_w, self.buf_logits, 1, 2, H, epilogue=1, bias=self.cls_b)
        return self.buf_logits.float().cpu().numpy()[None, :]

    def predict_ids(self, input_ids: np.ndarray, attention_mask: np.ndarray | None = None) -> np.ndarray:
        ids = torch.from_numpy(input_ids[0].astype(np.int32)).to(self.device)
        return self.forward_ids(ids)

    def benchmark_seq_lens(
        self,
        seq_lens: Sequence[int] = (32, 64, 128, 256, 512),
        warmup: int = 10,
        iters: int = 40,
    ) -> list[LatencyStats]:
        results: list[LatencyStats] = []
        for s in seq_lens:
            ids = torch.randint(10, 10000, (s,), dtype=torch.int32, device=self.device)
            _, times = time_fn(lambda: self.forward_ids(ids), warmup=warmup, iters=iters, sync_fn=torch.mps.synchronize)
            results.append(compute_latency_stats(times, seq_len=s))
        return results

    def evaluate_dataset(
        self,
        samples: Sequence[Sample],
        dataset_name: str,
        ref_logits: np.ndarray | None = None,
    ) -> tuple[EvalResult, np.ndarray]:
        encoded = [
            self.tokenizer(s.text, return_tensors="np", truncation=True, max_length=self.spec.max_length)
            for s in samples
        ]
        for enc in encoded[:5]:
            self.predict_ids(enc["input_ids"])
            torch.mps.synchronize()

        logits_list = []
        times_ms = []
        t_start = time.perf_counter()
        for enc in encoded:
            t0 = time.perf_counter()
            out = self.predict_ids(enc["input_ids"])
            torch.mps.synchronize()
            t1 = time.perf_counter()
            logits_list.append(out[0])
            times_ms.append((t1 - t0) * 1000.0)
        total_s = time.perf_counter() - t_start

        logits_arr = np.stack(logits_list, axis=0)
        labels = [s.label for s in samples]
        acc, f1, auroc = compute_classification_metrics(labels, logits_arr, self.spec.positive_label_idx)
        stats = compute_latency_stats(times_ms)
        max_diff = float(np.max(np.abs(logits_arr - ref_logits))) if ref_logits is not None else None
        return (
            EvalResult(
                model_key=self.spec.key,
                engine=self.engine_name,
                dtype=self.quant,
                dataset=dataset_name,
                n_samples=len(samples),
                accuracy=acc,
                f1=f1,
                auroc=auroc,
                mean_ms=stats.mean_ms,
                p50_ms=stats.p50_ms,
                p95_ms=stats.p95_ms,
                p99_ms=stats.p99_ms,
                total_s=total_s,
                max_logit_diff=max_diff,
            ),
            logits_arr,
        )
