"""Apple MLX baselines (Metal-native compiled FP16 and FP32) for ModernBERT and DeBERTa-v3."""

from __future__ import annotations

import math
import time
from typing import Sequence

import mlx.core as mx
import mlx.nn as nn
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


def _np_to_mx(t: torch.Tensor, dtype: mx.Dtype) -> mx.array:
    return mx.array(t.detach().cpu().numpy()).astype(dtype)


class MLXModernBERT:
    def __init__(self, spec: ModelSpec, dtype_name: str = "fp16"):
        self.dtype = mx.float16 if dtype_name == "fp16" else mx.float32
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
        self.scale = float(self.hd ** -0.5)
        self.sliding_window = int(getattr(cfg, "sliding_window", getattr(cfg, "local_attention", 128) // 2))
        self.pooling = str(getattr(cfg, "classifier_pooling", "mean"))

        rope_params = getattr(cfg, "rope_parameters", None) or {}
        self.full_theta = float(
            rope_params.get("full_attention", {}).get("rope_theta", getattr(cfg, "global_rope_theta", 160000.0) or 160000.0)
        )
        self.local_theta = float(
            rope_params.get("sliding_attention", {}).get("rope_theta", getattr(cfg, "local_rope_theta", 10000.0) or 10000.0)
        )
        layer_types = getattr(cfg, "layer_types", None)
        if layer_types is None:
            every_n = int(getattr(cfg, "global_attn_every_n_layers", 3))
            layer_types = ["full_attention" if (i % every_n == 0) else "sliding_attention" for i in range(self.L)]
        self.is_sliding = [lt == "sliding_attention" for lt in layer_types]

        d = self.dtype
        self.emb_w = _np_to_mx(sd["model.embeddings.tok_embeddings.weight"], d)
        self.emb_ln = _np_to_mx(sd["model.embeddings.norm.weight"], d)
        self.layers = []
        for i in range(self.L):
            p = f"model.layers.{i}"
            self.layers.append({
                "attn_ln": _np_to_mx(sd[f"{p}.attn_norm.weight"], d) if f"{p}.attn_norm.weight" in sd else None,
                "wqkv": _np_to_mx(sd[f"{p}.attn.Wqkv.weight"].T, d),
                "wo": _np_to_mx(sd[f"{p}.attn.Wo.weight"].T, d),
                "mlp_ln": _np_to_mx(sd[f"{p}.mlp_norm.weight"], d),
                "wi": _np_to_mx(sd[f"{p}.mlp.Wi.weight"].T, d),
                "w_mlp_o": _np_to_mx(sd[f"{p}.mlp.Wo.weight"].T, d),
            })
        self.final_ln = _np_to_mx(sd["model.final_norm.weight"], d)
        self.head_dense = _np_to_mx(sd["head.dense.weight"].T, d)
        self.head_ln = _np_to_mx(sd["head.norm.weight"], d)
        self.cls_w = _np_to_mx(sd["classifier.weight"].T, d)
        self.cls_b = _np_to_mx(sd["classifier.bias"], d)
        mx.eval(self.emb_w, self.emb_ln, self.final_ln, self.head_dense, self.head_ln, self.cls_w, self.cls_b)

        self._mask_cache: dict[int, mx.array] = {}
        self._compiled_forward = mx.compile(self._forward_impl)

    def _get_sliding_mask(self, S: int) -> mx.array:
        m = self._mask_cache.get(S)
        if m is None:
            idx = mx.arange(S)
            dist = mx.abs(idx[:, None] - idx[None, :])
            m = mx.where(dist <= self.sliding_window, mx.array(0.0, dtype=self.dtype), mx.array(-1e4, dtype=self.dtype))
            m = m[None, None, :, :]
            mx.eval(m)
            self._mask_cache[S] = m
        return m

    def _forward_impl(self, ids: mx.array, sliding_mask: mx.array) -> mx.array:
        S = ids.shape[0]
        x = self.emb_w[ids]  # [S, H]
        x = mx.fast.layer_norm(x, self.emb_ln, None, self.eps)

        for i, layer in enumerate(self.layers):
            h = x if i == 0 else mx.fast.layer_norm(x, layer["attn_ln"], None, self.eps)
            qkv = h @ layer["wqkv"]  # [S, 3*H]
            qkv = qkv.reshape(S, 3, self.nh, self.hd)
            q = mx.transpose(qkv[:, 0], (1, 0, 2))[None]  # [1, nh, S, hd]
            k = mx.transpose(qkv[:, 1], (1, 0, 2))[None]
            v = mx.transpose(qkv[:, 2], (1, 0, 2))[None]

            theta = self.local_theta if self.is_sliding[i] else self.full_theta
            q = mx.fast.rope(q, self.hd, traditional=False, base=theta, scale=1.0, offset=0)
            k = mx.fast.rope(k, self.hd, traditional=False, base=theta, scale=1.0, offset=0)

            mask = sliding_mask if (self.is_sliding[i] and S > self.sliding_window + 1) else None
            attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
            attn = mx.transpose(attn[0], (1, 0, 2)).reshape(S, self.H)
            x = x + (attn @ layer["wo"])

            m_in = mx.fast.layer_norm(x, layer["mlp_ln"], None, self.eps)
            wi = m_in @ layer["wi"]
            u, g = wi[:, : self.I], wi[:, self.I :]
            x = x + ((nn.gelu(u) * g) @ layer["w_mlp_o"])

        x = mx.fast.layer_norm(x, self.final_ln, None, self.eps)
        pooled = mx.mean(x, axis=0) if self.pooling == "mean" else x[0]
        h_out = nn.gelu(pooled @ self.head_dense)
        h_out = mx.fast.layer_norm(h_out, self.head_ln, None, self.eps)
        logits = h_out @ self.cls_w + self.cls_b
        return logits

    def __call__(self, ids: mx.array) -> mx.array:
        S = int(ids.shape[0])
        mask = self._get_sliding_mask(S)
        return self._compiled_forward(ids, mask)


def _build_deberta_bucket_table(max_len: int, bucket_size: int = 256, max_position: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """Precompute exact HF DeBERTa-v2 c2p and p2c bucket index tables [max_len, max_len]."""
    q = np.arange(max_len)[:, None]
    k = np.arange(max_len)[None, :]
    rel = q - k  # [max_len, max_len]
    mid = bucket_size // 2
    sign = np.sign(rel)
    abs_pos = np.where((rel < mid) & (rel > -mid), mid - 1, np.abs(rel))
    log_pos = np.ceil(np.log(abs_pos / mid) / np.log((max_position - 1) / mid) * (mid - 1)) + mid
    bucket = np.where(abs_pos <= mid, rel, log_pos * sign).astype(np.int64)
    c2p = np.clip(bucket + bucket_size, 0, bucket_size * 2 - 1).astype(np.int32)
    # p2c_pos = clamp(-r_pos + att_span) where r_pos for (k, q) is bucket(k - q)
    # After transpose, entry (q, k) uses -bucket(k - q) + att_span
    p2c = np.clip(-bucket.T + bucket_size, 0, bucket_size * 2 - 1).astype(np.int32)
    return c2p, p2c


class MLXDebertaV2:
    def __init__(self, spec: ModelSpec, dtype_name: str = "fp16"):
        self.dtype = mx.float16 if dtype_name == "fp16" else mx.float32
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
        self.bucket_size = int(cfg.position_buckets)
        self.max_pos = int(cfg.max_position_embeddings)
        self.scale = 1.0 / math.sqrt(3.0 * self.hd)

        d = self.dtype
        self.emb_w = _np_to_mx(sd["deberta.embeddings.word_embeddings.weight"], d)
        self.emb_ln_w = _np_to_mx(sd["deberta.embeddings.LayerNorm.weight"], d)
        self.emb_ln_b = _np_to_mx(sd["deberta.embeddings.LayerNorm.bias"], d)

        # Static rel_embeddings normalized via encoder.LayerNorm (compute in fp32 then cast)
        rel_emb = sd["deberta.encoder.rel_embeddings.weight"]
        rel_ln_w = sd["deberta.encoder.LayerNorm.weight"]
        rel_ln_b = sd["deberta.encoder.LayerNorm.bias"]
        rel_emb_ln = torch.nn.functional.layer_norm(rel_emb, (self.H,), rel_ln_w, rel_ln_b, eps=self.eps)
        self.rel_emb_ln = _np_to_mx(rel_emb_ln, d)

        self.layers = []
        for i in range(self.L):
            p = f"deberta.encoder.layer.{i}"
            qw, qb = sd[f"{p}.attention.self.query_proj.weight"], sd[f"{p}.attention.self.query_proj.bias"]
            kw, kb = sd[f"{p}.attention.self.key_proj.weight"], sd[f"{p}.attention.self.key_proj.bias"]
            vw, vb = sd[f"{p}.attention.self.value_proj.weight"], sd[f"{p}.attention.self.value_proj.bias"]

            # Precompute static pos_Q and pos_K for MLX too? Keep standard HF behavior for fair OG MLX baseline,
            # computing pos_Q/pos_K dynamically just like HF PyTorch!
            self.layers.append({
                "qw": _np_to_mx(qw.T, d), "qb": _np_to_mx(qb, d),
                "kw": _np_to_mx(kw.T, d), "kb": _np_to_mx(kb, d),
                "vw": _np_to_mx(vw.T, d), "vb": _np_to_mx(vb, d),
                "ow": _np_to_mx(sd[f"{p}.attention.output.dense.weight"].T, d),
                "ob": _np_to_mx(sd[f"{p}.attention.output.dense.bias"], d),
                "aln_w": _np_to_mx(sd[f"{p}.attention.output.LayerNorm.weight"], d),
                "aln_b": _np_to_mx(sd[f"{p}.attention.output.LayerNorm.bias"], d),
                "iw": _np_to_mx(sd[f"{p}.intermediate.dense.weight"].T, d),
                "ib": _np_to_mx(sd[f"{p}.intermediate.dense.bias"], d),
                "fw": _np_to_mx(sd[f"{p}.output.dense.weight"].T, d),
                "fb": _np_to_mx(sd[f"{p}.output.dense.bias"], d),
                "fln_w": _np_to_mx(sd[f"{p}.output.LayerNorm.weight"], d),
                "fln_b": _np_to_mx(sd[f"{p}.output.LayerNorm.bias"], d),
            })

        self.pool_w = _np_to_mx(sd["pooler.dense.weight"].T, d)
        self.pool_b = _np_to_mx(sd["pooler.dense.bias"], d)
        self.cls_w = _np_to_mx(sd["classifier.weight"].T, d)
        self.cls_b = _np_to_mx(sd["classifier.bias"], d)

        c2p_full, p2c_full = _build_deberta_bucket_table(self.max_pos, self.bucket_size, self.max_pos)
        self.c2p_full = mx.array(c2p_full)
        self.p2c_full = mx.array(p2c_full)
        mx.eval(self.emb_w, self.rel_emb_ln, self.c2p_full, self.p2c_full)
        self._compiled_forward = mx.compile(self._forward_impl)

    def _forward_impl(self, ids: mx.array, c2p_idx: mx.array, p2c_idx: mx.array) -> mx.array:
        S = ids.shape[0]
        x = mx.fast.layer_norm(self.emb_w[ids], self.emb_ln_w, self.emb_ln_b, self.eps)
        scale = mx.array(self.scale, dtype=self.dtype)

        for layer in self.layers:
            q = (x @ layer["qw"] + layer["qb"]).reshape(S, self.nh, self.hd).transpose(1, 0, 2)
            k = (x @ layer["kw"] + layer["kb"]).reshape(S, self.nh, self.hd).transpose(1, 0, 2)
            v = (x @ layer["vw"] + layer["vb"]).reshape(S, self.nh, self.hd).transpose(1, 0, 2)

            pos_q = (self.rel_emb_ln @ layer["qw"] + layer["qb"]).reshape(512, self.nh, self.hd).transpose(1, 0, 2)
            pos_k = (self.rel_emb_ln @ layer["kw"] + layer["kb"]).reshape(512, self.nh, self.hd).transpose(1, 0, 2)

            # c2c + c2p + p2c
            scores = (q @ k.transpose(0, 2, 1)) * scale
            c2p_all = (q @ pos_k.transpose(0, 2, 1)) * scale  # [nh, S, 512]
            c2p = mx.take_along_axis(c2p_all, c2p_idx[None, :, :], axis=-1)
            p2c_all = (k @ pos_q.transpose(0, 2, 1)) * scale  # [nh, S, 512]
            p2c = mx.take_along_axis(p2c_all, p2c_idx[None, :, :], axis=-1).transpose(0, 2, 1)

            probs = mx.softmax((scores + c2p + p2c).astype(mx.float32), axis=-1).astype(self.dtype)
            ctx = (probs @ v).transpose(1, 0, 2).reshape(S, self.H)
            attn_out = ctx @ layer["ow"] + layer["ob"]
            x = mx.fast.layer_norm(x + attn_out, layer["aln_w"], layer["aln_b"], self.eps)

            ffn = nn.gelu(x @ layer["iw"] + layer["ib"]) @ layer["fw"] + layer["fb"]
            x = mx.fast.layer_norm(x + ffn, layer["fln_w"], layer["fln_b"], self.eps)

        pooled = nn.gelu(x[0] @ self.pool_w + self.pool_b)
        logits = pooled @ self.cls_w + self.cls_b
        return logits

    def __call__(self, ids: mx.array) -> mx.array:
        S = int(ids.shape[0])
        c2p = self.c2p_full[:S, :S]
        # Note: before transpose, p2c_all[h, k, q] indexes -bucket(k-q)+256, which is p2c_full.T[k, q]
        # Let's index p2c_raw[k, q] = clamp(-bucket(k - q) + 256)
        p2c_raw = self.p2c_full[:S, :S].T
        return self._compiled_forward(ids, c2p, p2c_raw)


class MLXBaselineRunner:
    def __init__(self, spec: ModelSpec, dtype: str = "fp16"):
        self.spec = spec
        self.dtype_name = dtype
        self.tokenizer = AutoTokenizer.from_pretrained(spec.repo_id, local_files_only=True)
        if spec.arch == "modernbert":
            self.model = MLXModernBERT(spec, dtype_name=dtype)
        elif spec.arch == "deberta_v2":
            self.model = MLXDebertaV2(spec, dtype_name=dtype)
        else:
            raise ValueError(f"Unsupported arch: {spec.arch}")

    @property
    def engine_name(self) -> str:
        return f"mlx_{self.dtype_name}"

    def predict_ids(self, input_ids: np.ndarray, attention_mask: np.ndarray | None = None) -> np.ndarray:
        ids = mx.array(input_ids[0].astype(np.int32))
        logits = self.model(ids)
        mx.eval(logits)
        return np.array(logits, dtype=np.float32)[None, :]

    def benchmark_seq_lens(
        self,
        seq_lens: Sequence[int] = (32, 64, 128, 256, 512),
        warmup: int = 10,
        iters: int = 40,
    ) -> list[LatencyStats]:
        results: list[LatencyStats] = []
        rng = np.random.default_rng(0)
        for s in seq_lens:
            ids = mx.array(rng.integers(10, 10000, size=(s,), dtype=np.int32))
            mx.eval(ids)

            def _run() -> np.ndarray:
                out = self.model(ids)
                mx.eval(out)
                return np.array(out, dtype=np.float32)

            _, times = time_fn(_run, warmup=warmup, iters=iters)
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

        logits_list = []
        times_ms = []
        t_start = time.perf_counter()
        for enc in encoded:
            t0 = time.perf_counter()
            out = self.predict_ids(enc["input_ids"])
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
                dtype=self.dtype_name,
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
