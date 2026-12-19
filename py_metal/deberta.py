"""Version 1 (V3): Python + Custom Metal Kernels (M5 Pro MPP + Fused Wqkv+Split + 2-Pass BK=64 Disentangled FA)."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F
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
from scripts.export_deberta import build_bucket_1d
from scripts.weight_io import quantize_int8_per_row


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


_DEBERTA_SHADER_CACHE: dict[str, object] = {}


def _get_shaders():
    if not _DEBERTA_SHADER_CACHE:
        _DEBERTA_SHADER_CACHE["common"] = torch.mps.compile_shader(Path("shaders/common_ops.metal").read_text())
        _DEBERTA_SHADER_CACHE["gemm"] = torch.mps.compile_shader(Path("shaders/gemm.metal").read_text())
        _DEBERTA_SHADER_CACHE["gemm_mpp"] = torch.mps.compile_shader(Path("shaders/gemm_mpp.metal").read_text())
        _DEBERTA_SHADER_CACHE["fqkv"] = torch.mps.compile_shader(Path("shaders/fused_qkv_mpp.metal").read_text())
        _DEBERTA_SHADER_CACHE["deberta"] = torch.mps.compile_shader(Path("shaders/deberta_attn.metal").read_text())
        _DEBERTA_SHADER_CACHE["attn_mpp"] = torch.mps.compile_shader(Path("shaders/attention_mpp.metal").read_text())
    return (
        _DEBERTA_SHADER_CACHE["common"],
        _DEBERTA_SHADER_CACHE["gemm"],
        _DEBERTA_SHADER_CACHE["gemm_mpp"],
        _DEBERTA_SHADER_CACHE["fqkv"],
        _DEBERTA_SHADER_CACHE["deberta"],
        _DEBERTA_SHADER_CACHE["attn_mpp"],
    )


class PyMetalDebertaV3:
    def __init__(self, spec: ModelSpec, quant: str = "fp16", max_seq: int = 512, cls_only_last: bool = True):
        self.spec = spec
        self.quant = quant
        self.cls_only_last = cls_only_last
        self.device = torch.device("mps")
        self.common, self.gemm, self.gemm_mpp, self.fqkv, self.deb, self.attn_mpp = _get_shaders()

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
        self.eps = float(cfg.layer_norm_eps)
        self.max_pos = int(cfg.max_position_embeddings)
        self.bucket_size = int(cfg.position_buckets)
        self.bucket_offset = self.max_pos - 1
        self.scale = float(1.0 / math.sqrt(3.0 * self.hd))

        def to_lin(t: torch.Tensor, allow_q: bool = True):
            if quant == "int8" and allow_q:
                q, s = quantize_int8_per_row(t.cpu().numpy())
                return (torch.from_numpy(q).to(self.device), torch.from_numpy(s).to(self.device))
            return t.half().contiguous().to(self.device)

        self.emb_w = sd["deberta.embeddings.word_embeddings.weight"].half().contiguous().to(self.device)
        self.emb_ln_w = sd["deberta.embeddings.LayerNorm.weight"].half().contiguous().to(self.device)
        self.emb_ln_b = sd["deberta.embeddings.LayerNorm.bias"].half().contiguous().to(self.device)
        self.bucket_1d_np = build_bucket_1d(self.max_pos, self.bucket_size)
        self.bucket_1d = torch.from_numpy(self.bucket_1d_np).to(self.device)

        rel_emb = sd["deberta.encoder.rel_embeddings.weight"]
        rel_emb_ln = F.layer_norm(
            rel_emb,
            (self.H,),
            sd["deberta.encoder.LayerNorm.weight"],
            sd["deberta.encoder.LayerNorm.bias"],
            eps=self.eps,
        )

        self.layers = []
        for i in range(self.L):
            p = f"deberta.encoder.layer.{i}"
            qw, qb = sd[f"{p}.attention.self.query_proj.weight"], sd[f"{p}.attention.self.query_proj.bias"]
            kw, kb = sd[f"{p}.attention.self.key_proj.weight"], sd[f"{p}.attention.self.key_proj.bias"]
            vw, vb = sd[f"{p}.attention.self.value_proj.weight"], sd[f"{p}.attention.self.value_proj.bias"]

            pos_q = F.linear(rel_emb_ln, qw, qb).view(512, self.nh, self.hd).transpose(0, 1).contiguous()
            pos_k = F.linear(rel_emb_ln, kw, kb).view(512, self.nh, self.hd).transpose(0, 1).contiguous()

            entry = {
                "pos_q": pos_q.half().to(self.device),
                "pos_k": pos_k.half().to(self.device),
                "wo": to_lin(sd[f"{p}.attention.output.dense.weight"]),
                "bo": sd[f"{p}.attention.output.dense.bias"].half().contiguous().to(self.device),
                "aln_w": sd[f"{p}.attention.output.LayerNorm.weight"].half().contiguous().to(self.device),
                "aln_b": sd[f"{p}.attention.output.LayerNorm.bias"].half().contiguous().to(self.device),
                "wi": to_lin(sd[f"{p}.intermediate.dense.weight"]),
                "bi": sd[f"{p}.intermediate.dense.bias"].half().contiguous().to(self.device),
                "wf": to_lin(sd[f"{p}.output.dense.weight"]),
                "bf": sd[f"{p}.output.dense.bias"].half().contiguous().to(self.device),
                "fln_w": sd[f"{p}.output.LayerNorm.weight"].half().contiguous().to(self.device),
                "fln_b": sd[f"{p}.output.LayerNorm.bias"].half().contiguous().to(self.device),
            }
            if i < self.L - 1 or not cls_only_last:
                entry["wqkv"] = to_lin(torch.cat([qw, kw, vw], dim=0))
                entry["bqkv"] = torch.cat([qb, kb, vb], dim=0).half().contiguous().to(self.device)
            else:
                entry["wq"] = to_lin(qw)
                entry["bq"] = qb.half().contiguous().to(self.device)
                entry["wkv"] = to_lin(torch.cat([kw, vw], dim=0))
                entry["bkv"] = torch.cat([kb, vb], dim=0).half().contiguous().to(self.device)
            self.layers.append(entry)

        self.pool_w = sd["pooler.dense.weight"].half().contiguous().to(self.device)
        self.pool_b = sd["pooler.dense.bias"].half().contiguous().to(self.device)
        self.cls_w = sd["classifier.weight"].half().contiguous().to(self.device)
        self.cls_b = sd["classifier.bias"].half().contiguous().to(self.device)
        self.dummy_half = torch.zeros(max(self.H, self.I, 3 * self.H), dtype=torch.float16, device=self.device)

        self.buf_x = torch.empty((max_seq, self.H), dtype=torch.float16, device=self.device)
        self.buf_y = torch.empty((max_seq, self.H), dtype=torch.float16, device=self.device)
        self.buf_q = torch.empty((self.nh, max_seq, self.hd), dtype=torch.float16, device=self.device)
        self.buf_k = torch.empty((self.nh, max_seq, self.hd), dtype=torch.float16, device=self.device)
        self.buf_v = torch.empty((self.nh, max_seq, self.hd), dtype=torch.float16, device=self.device)
        self.buf_c2p = torch.empty((self.nh, max_seq, 512), dtype=torch.float16, device=self.device)
        self.buf_p2c = torch.empty((self.nh, max_seq, 512), dtype=torch.float16, device=self.device)
        self.buf_attn = torch.empty((max_seq, self.H), dtype=torch.float16, device=self.device)
        self.buf_ffn = torch.empty((max_seq, self.I), dtype=torch.float16, device=self.device)
        self.buf_pool = torch.empty((self.H,), dtype=torch.float16, device=self.device)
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

    def _fused_qkv(self, A, W, bias, o0, o1, o2, S: int, num_parts: int):
        nh, H = self.nh, self.H
        if isinstance(W, tuple):
            Wq, Ws = W
            if S <= 32:
                self.fqkv.mpp_deberta_wqkv_split_int8_16(
                    A, Wq, Ws, bias, o0, o1, o2, S, nh, H, num_parts,
                    threads=(num_parts * nh * 64, _ceil_div(S, 16)), group_size=(64, 1),
                )
            elif S <= 96:
                self.fqkv.mpp_deberta_wqkv_split_int8_32(
                    A, Wq, Ws, bias, o0, o1, o2, S, nh, H, num_parts,
                    threads=(num_parts * nh * 128, _ceil_div(S, 32)), group_size=(128, 1),
                )
            else:
                self.fqkv.mpp_deberta_wqkv_split_int8_64(
                    A, Wq, Ws, bias, o0, o1, o2, S, nh, H, num_parts,
                    threads=(num_parts * nh * 128, _ceil_div(S, 64)), group_size=(128, 1),
                )
        else:
            if S <= 32:
                self.fqkv.mpp_deberta_wqkv_split_fp16_16(
                    A, W, bias, o0, o1, o2, S, nh, H, num_parts,
                    threads=(num_parts * nh * 64, _ceil_div(S, 16)), group_size=(64, 1),
                )
            elif S <= 96:
                self.fqkv.mpp_deberta_wqkv_split_fp16_32(
                    A, W, bias, o0, o1, o2, S, nh, H, num_parts,
                    threads=(num_parts * nh * 128, _ceil_div(S, 32)), group_size=(128, 1),
                )
            else:
                self.fqkv.mpp_deberta_wqkv_split_fp16_64(
                    A, W, bias, o0, o1, o2, S, nh, H, num_parts,
                    threads=(num_parts * nh * 128, _ceil_div(S, 64)), group_size=(128, 1),
                )

    def forward_ids(self, input_ids_1d: torch.Tensor) -> np.ndarray:
        S = int(input_ids_1d.shape[0])
        H, I, nh = self.H, self.I, self.nh

        b_lo = int(self.bucket_1d_np[self.bucket_offset - (S - 1)])
        b_hi = int(self.bucket_1d_np[self.bucket_offset + (S - 1)])
        B_span = b_hi - b_lo + 1

        self.common.deberta_embed_ln_simd_fp16(
            input_ids_1d, self.emb_w, self.emb_ln_w, self.emb_ln_b, self.buf_x, S, H, self.eps,
            threads=(S * 32,), group_size=(32,),
        )

        for i, layer in enumerate(self.layers):
            is_last_cls = self.cls_only_last and (i == self.L - 1)
            S_q = 1 if is_last_cls else S

            if not is_last_cls:
                self._fused_qkv(self.buf_x, layer["wqkv"], layer["bqkv"], self.buf_q, self.buf_k, self.buf_v, S, 3)
            else:
                self._linear(self.buf_x, layer["wq"], self.buf_q, 1, H, H, epilogue=1, bias=layer["bq"])
                self._fused_qkv(self.buf_x, layer["wkv"], layer["bkv"], self.buf_k, self.buf_v, self.dummy_half, S, 2)

            if S_q == 1 or S <= 32:
                self.deb.deberta_disentangled_attn_d64_fp16(
                    self.buf_q, self.buf_k, self.buf_v, layer["pos_k"], layer["pos_q"], self.bucket_1d,
                    self.buf_attn, S_q, S, nh, self.bucket_offset, self.scale,
                    threads=(_ceil_div(S_q, 4) * 128, nh), group_size=(128, 1),
                )
            else:
                self.attn_mpp.mpp_deberta_pos_scores(
                    self.buf_q, self.buf_k, layer["pos_k"], layer["pos_q"], self.buf_c2p, self.buf_p2c,
                    S, nh, b_lo, B_span,
                    threads=(_ceil_div(B_span, 64) * 128, _ceil_div(S, 64), 2 * nh), group_size=(128, 1, 1),
                )
                self.attn_mpp.mpp_deberta_fa_32x64_2pass(
                    self.buf_q, self.buf_k, self.buf_v, self.buf_c2p, self.buf_p2c, self.bucket_1d,
                    self.buf_attn, S, nh, self.bucket_offset, b_lo, B_span, self.scale,
                    threads=(_ceil_div(S, 32) * 128, nh), group_size=(128, 1),
                )

            self._linear(self.buf_attn, layer["wo"], self.buf_y, S_q, H, H, epilogue=3, bias=layer["bo"], residual=self.buf_x)
            self.common.layernorm_simd_fp16(
                self.buf_y, layer["aln_w"], layer["aln_b"], self.buf_x, S_q, H, self.eps, 1,
                threads=(S_q * 32,), group_size=(32,),
            )

            self._linear(self.buf_x, layer["wi"], self.buf_ffn, S_q, I, H, epilogue=4, bias=layer["bi"])
            self._linear(self.buf_ffn, layer["wf"], self.buf_y, S_q, H, I, epilogue=3, bias=layer["bf"], residual=self.buf_x)
            self.common.layernorm_simd_fp16(
                self.buf_y, layer["fln_w"], layer["fln_b"], self.buf_x, S_q, H, self.eps, 1,
                threads=(S_q * 32,), group_size=(32,),
            )

        self._linear(self.buf_x, self.pool_w, self.buf_pool, 1, H, H, epilogue=4, bias=self.pool_b)
        self._linear(self.buf_pool, self.cls_w, self.buf_logits, 1, 2, H, epilogue=1, bias=self.cls_b)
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
