"""Complete 4-scenario Search/RAG Cross-Encoder Reranking Benchmark Suite on Apple M5 Pro.

Models:
  1. Alibaba-NLP/gte-reranker-modernbert-base  (149M, ModernBERT, sliding window 64)
  2. BAAI/bge-reranker-v2-m3                   (568M, XLM-RoBERTa-large, [CLS]-only Layer 23)
  3. Qwen/Qwen3-Reranker-0.6B                  (596M, Qwen3 GQA causal LLM, shared query-prefix KV + 2-row lm_head)

Scenarios:
  1. B=1 latency sweep (S=32..512) + MS MARCO validation NDCG@10 & MRR@10 parity + 2-stage rerank cascade
  2. Batch scaling (B=1..64) on 75k Search/RAG corpus: ragged varlen vs padded MPS/MLX, INT8->FP16 crossover,
     AND Qwen3 shared query-prefix KV vs full re-prefill
  3. 50,000-request simultaneous burst (B=32): FIFO MPS vs length-sorted MPS vs cold ragged Metal 4 vs
     Qwen3 shared-prefix KV burst vs 2-stage cascade vs Zipfian exact LRU query-passage cache
  (Scenario 4: 1,000,000-request sustained soak runs in standalone scripts/bench_rerank_soak.py for clean RSS/Metal tracking.)
"""

from __future__ import annotations

import gc
import json
import math
import os
import sys
import time
from collections import OrderedDict
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks.baselines.mlx_runner import MLXModernBERT
from benchmarks.models import ModelSpec
from py_metal.modernbert import PyMetalModernBERT
from scripts.rerank_lib import WEIGHTS_DIR, CppReranker, compute_ranking_metrics

CORPUS_DIR = ROOT / "data" / "rerank_corpus"
OUT_DIR = ROOT / "results"

MODELS = {
    "gte_modernbert": {
        "repo_id": "Alibaba-NLP/gte-reranker-modernbert-base",
        "arch": "modernbert",
        "params_m": 149.0,
        "pad_id": 50283,
    },
    "bge_m3": {
        "repo_id": "BAAI/bge-reranker-v2-m3",
        "arch": "xlmr",
        "params_m": 568.0,
        "pad_id": 1,
    },
    "qwen3_reranker": {
        "repo_id": "Qwen/Qwen3-Reranker-0.6B",
        "arch": "qwen3",
        "params_m": 596.0,
        "pad_id": 151643,
        "no_id": 2152,
        "yes_id": 9693,
    },
}


def stats_ms(times_ms: list[float] | np.ndarray) -> dict[str, float]:
    a = np.asarray(times_ms, dtype=np.float64)
    return {
        "p50_ms": round(float(np.percentile(a, 50)), 3),
        "p95_ms": round(float(np.percentile(a, 95)), 3),
        "p99_ms": round(float(np.percentile(a, 99)), 3),
        "mean_ms": round(float(a.mean()), 3),
    }


def _np_to_mx(t: torch.Tensor, dtype: mx.Dtype) -> mx.array:
    return mx.array(t.detach().cpu().numpy()).astype(dtype)


# ---------------------------------------------------------------------------
# Apple MLX FP16 baselines for BGE-M3 (XLM-RoBERTa) and Qwen3-Reranker-0.6B
# ---------------------------------------------------------------------------

class MLXXlmr:
    def __init__(self, repo_id: str):
        self.dtype = mx.float16
        cfg = AutoConfig.from_pretrained(repo_id, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(repo_id, dtype=torch.float32, local_files_only=True)
        sd = model.state_dict()
        self.H = int(cfg.hidden_size)
        self.L = int(cfg.num_hidden_layers)
        self.nh = int(cfg.num_attention_heads)
        self.hd = self.H // self.nh
        self.eps = float(cfg.layer_norm_eps)
        self.scale = float(self.hd ** -0.5)
        self.pad_off = int(cfg.pad_token_id) + 1
        d = self.dtype

        pos_w = sd["roberta.embeddings.position_embeddings.weight"].numpy()
        tt_w = sd["roberta.embeddings.token_type_embeddings.weight"].numpy()[0]
        self.emb_w = _np_to_mx(sd["roberta.embeddings.word_embeddings.weight"], d)
        self.pos_baked = mx.array((pos_w[self.pad_off : self.pad_off + 512] + tt_w[None, :])).astype(d)
        self.emb_ln_w = _np_to_mx(sd["roberta.embeddings.LayerNorm.weight"], d)
        self.emb_ln_b = _np_to_mx(sd["roberta.embeddings.LayerNorm.bias"], d)
        self.layers = []
        for i in range(self.L):
            p = f"roberta.encoder.layer.{i}"
            wq = sd[f"{p}.attention.self.query.weight"]
            bq = sd[f"{p}.attention.self.query.bias"]
            wk = sd[f"{p}.attention.self.key.weight"]
            bk = sd[f"{p}.attention.self.key.bias"]
            wv = sd[f"{p}.attention.self.value.weight"]
            bv = sd[f"{p}.attention.self.value.bias"]
            self.layers.append({
                "wqkv": _np_to_mx(torch.cat([wq, wk, wv], dim=0).T, d),
                "bqkv": _np_to_mx(torch.cat([bq, bk, bv], dim=0), d),
                "wo": _np_to_mx(sd[f"{p}.attention.output.dense.weight"].T, d),
                "bo": _np_to_mx(sd[f"{p}.attention.output.dense.bias"], d),
                "aln_w": _np_to_mx(sd[f"{p}.attention.output.LayerNorm.weight"], d),
                "aln_b": _np_to_mx(sd[f"{p}.attention.output.LayerNorm.bias"], d),
                "wi": _np_to_mx(sd[f"{p}.intermediate.dense.weight"].T, d),
                "bi": _np_to_mx(sd[f"{p}.intermediate.dense.bias"], d),
                "wf": _np_to_mx(sd[f"{p}.output.dense.weight"].T, d),
                "bf": _np_to_mx(sd[f"{p}.output.dense.bias"], d),
                "fln_w": _np_to_mx(sd[f"{p}.output.LayerNorm.weight"], d),
                "fln_b": _np_to_mx(sd[f"{p}.output.LayerNorm.bias"], d),
            })
        self.hd_w = _np_to_mx(sd["classifier.dense.weight"].T, d)
        self.hd_b = _np_to_mx(sd["classifier.dense.bias"], d)
        self.out_w = _np_to_mx(sd["classifier.out_proj.weight"].T, d)
        self.out_b = _np_to_mx(sd["classifier.out_proj.bias"], d)
        mx.eval(self.emb_w, self.pos_baked, self.out_w)
        self._compiled_1 = mx.compile(self._fwd_single)
        self._compiled_b = mx.compile(self._fwd_batch)

    def _fwd_single(self, ids: mx.array) -> mx.array:
        S = ids.shape[0]
        x = self.emb_w[ids] + self.pos_baked[:S]
        x = mx.fast.layer_norm(x, self.emb_ln_w, self.emb_ln_b, self.eps)
        for ly in self.layers:
            qkv = (x @ ly["wqkv"] + ly["bqkv"]).reshape(S, 3, self.nh, self.hd)
            q = mx.transpose(qkv[:, 0], (1, 0, 2))[None]
            k = mx.transpose(qkv[:, 1], (1, 0, 2))[None]
            v = mx.transpose(qkv[:, 2], (1, 0, 2))[None]
            attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)
            attn = mx.transpose(attn[0], (1, 0, 2)).reshape(S, self.H)
            x = mx.fast.layer_norm(x + attn @ ly["wo"] + ly["bo"], ly["aln_w"], ly["aln_b"], self.eps)
            f = nn.gelu(x @ ly["wi"] + ly["bi"])
            x = mx.fast.layer_norm(x + f @ ly["wf"] + ly["bf"], ly["fln_w"], ly["fln_b"], self.eps)
        h = mx.tanh(x[0] @ self.hd_w + self.hd_b)
        return (h @ self.out_w + self.out_b)[0]

    def _fwd_batch(self, ids: mx.array, attn_mask: mx.array) -> mx.array:
        B, S = ids.shape
        x = self.emb_w[ids] + self.pos_baked[:S][None, :, :]
        x = mx.fast.layer_norm(x, self.emb_ln_w, self.emb_ln_b, self.eps)
        mask = mx.where(attn_mask[:, None, None, :] > 0, mx.array(0.0, dtype=self.dtype), mx.array(-1e4, dtype=self.dtype))
        for ly in self.layers:
            qkv = (x @ ly["wqkv"] + ly["bqkv"]).reshape(B, S, 3, self.nh, self.hd)
            q = mx.transpose(qkv[:, :, 0], (0, 2, 1, 3))
            k = mx.transpose(qkv[:, :, 1], (0, 2, 1, 3))
            v = mx.transpose(qkv[:, :, 2], (0, 2, 1, 3))
            attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
            attn = mx.transpose(attn, (0, 2, 1, 3)).reshape(B, S, self.H)
            x = mx.fast.layer_norm(x + attn @ ly["wo"] + ly["bo"], ly["aln_w"], ly["aln_b"], self.eps)
            f = nn.gelu(x @ ly["wi"] + ly["bi"])
            x = mx.fast.layer_norm(x + f @ ly["wf"] + ly["bf"], ly["fln_w"], ly["fln_b"], self.eps)
        h = mx.tanh(x[:, 0, :] @ self.hd_w + self.hd_b)
        return (h @ self.out_w + self.out_b)[:, 0]

    def forward_score(self, ids_np: np.ndarray) -> float:
        out = self._compiled_1(mx.array(ids_np, dtype=mx.int32))
        mx.eval(out)
        return float(out.item())

    def forward_batch_scores(self, ids_np: np.ndarray, mask_np: np.ndarray) -> np.ndarray:
        out = self._compiled_b(mx.array(ids_np, dtype=mx.int32), mx.array(mask_np, dtype=mx.int32))
        mx.eval(out)
        return np.asarray(out, dtype=np.float32)


class MLXQwen3Reranker:
    def __init__(self, repo_id: str, no_id: int = 2152, yes_id: int = 9693):
        self.dtype = mx.float16
        cfg = AutoConfig.from_pretrained(repo_id, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(repo_id, dtype=torch.float32, local_files_only=True)
        sd = model.state_dict()
        self.H = int(cfg.hidden_size)
        self.I = int(cfg.intermediate_size)
        self.L = int(cfg.num_hidden_layers)
        self.nh = int(cfg.num_attention_heads)
        self.nkv = int(cfg.num_key_value_heads)
        self.hd = int(cfg.head_dim)
        self.eps = float(cfg.rms_norm_eps)
        self.scale = float(self.hd ** -0.5)
        rope_params = getattr(cfg, "rope_parameters", None) or {}
        self.rope_theta = float(rope_params.get("rope_theta", getattr(cfg, "rope_theta", 1000000.0) or 1000000.0))
        self.no_id = no_id
        self.yes_id = yes_id
        d = self.dtype

        self.emb_w = _np_to_mx(sd["model.embed_tokens.weight"], d)
        self.layers = []
        for i in range(self.L):
            p = f"model.layers.{i}"
            self.layers.append({
                "in_norm": _np_to_mx(sd[f"{p}.input_layernorm.weight"], d),
                "wq": _np_to_mx(sd[f"{p}.self_attn.q_proj.weight"].T, d),
                "wk": _np_to_mx(sd[f"{p}.self_attn.k_proj.weight"].T, d),
                "wv": _np_to_mx(sd[f"{p}.self_attn.v_proj.weight"].T, d),
                "qn": _np_to_mx(sd[f"{p}.self_attn.q_norm.weight"], d),
                "kn": _np_to_mx(sd[f"{p}.self_attn.k_norm.weight"], d),
                "wo": _np_to_mx(sd[f"{p}.self_attn.o_proj.weight"].T, d),
                "post_norm": _np_to_mx(sd[f"{p}.post_attention_layernorm.weight"], d),
                "wg": _np_to_mx(sd[f"{p}.mlp.gate_proj.weight"].T, d),
                "wu": _np_to_mx(sd[f"{p}.mlp.up_proj.weight"].T, d),
                "wd": _np_to_mx(sd[f"{p}.mlp.down_proj.weight"].T, d),
            })
        self.final_norm = _np_to_mx(sd["model.norm.weight"], d)
        lm_w = sd["lm_head.weight"] if "lm_head.weight" in sd else sd["model.embed_tokens.weight"]
        # Standard MLX CausalLM projects full vocab on the last token (fair vs HF logits_to_keep=1)
        self.lm_head = _np_to_mx(lm_w.T, d)
        mx.eval(self.emb_w, self.final_norm, self.lm_head)
        self._compiled_1 = mx.compile(self._fwd_single)
        self._compiled_b = mx.compile(self._fwd_batch)

    def _fwd_single(self, ids: mx.array) -> mx.array:
        S = ids.shape[0]
        x = self.emb_w[ids]  # [S, H]
        for ly in self.layers:
            h = mx.fast.rms_norm(x, ly["in_norm"], self.eps)
            q = (h @ ly["wq"]).reshape(1, S, self.nh, self.hd)
            k = (h @ ly["wk"]).reshape(1, S, self.nkv, self.hd)
            v = (h @ ly["wv"]).reshape(1, S, self.nkv, self.hd)
            q = mx.fast.rms_norm(q, ly["qn"], self.eps)
            k = mx.fast.rms_norm(k, ly["kn"], self.eps)
            q = mx.transpose(q, (0, 2, 1, 3))
            k = mx.transpose(k, (0, 2, 1, 3))
            v = mx.transpose(v, (0, 2, 1, 3))
            q = mx.fast.rope(q, self.hd, traditional=False, base=self.rope_theta, scale=1.0, offset=0)
            k = mx.fast.rope(k, self.hd, traditional=False, base=self.rope_theta, scale=1.0, offset=0)
            attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask="causal")
            attn = mx.transpose(attn[0], (1, 0, 2)).reshape(S, self.nh * self.hd)
            x = x + attn @ ly["wo"]
            m = mx.fast.rms_norm(x, ly["post_norm"], self.eps)
            x = x + (nn.silu(m @ ly["wg"]) * (m @ ly["wu"])) @ ly["wd"]
        last = mx.fast.rms_norm(x[-1], self.final_norm, self.eps)
        logits = last @ self.lm_head
        return logits[self.yes_id] - logits[self.no_id]

    def _fwd_batch(self, ids: mx.array, last_pos: mx.array) -> mx.array:
        # Left-pad or right-pad causal: right-pad works identically with causal mask because each token
        # at pos <= last_pos[b] only attends to <= pos (all real tokens, zero pad tokens!).
        B, S = ids.shape
        x = self.emb_w[ids]
        for ly in self.layers:
            h = mx.fast.rms_norm(x, ly["in_norm"], self.eps)
            q = (h @ ly["wq"]).reshape(B, S, self.nh, self.hd)
            k = (h @ ly["wk"]).reshape(B, S, self.nkv, self.hd)
            v = (h @ ly["wv"]).reshape(B, S, self.nkv, self.hd)
            q = mx.fast.rms_norm(q, ly["qn"], self.eps)
            k = mx.fast.rms_norm(k, ly["kn"], self.eps)
            q = mx.transpose(q, (0, 2, 1, 3))
            k = mx.transpose(k, (0, 2, 1, 3))
            v = mx.transpose(v, (0, 2, 1, 3))
            q = mx.fast.rope(q, self.hd, traditional=False, base=self.rope_theta, scale=1.0, offset=0)
            k = mx.fast.rope(k, self.hd, traditional=False, base=self.rope_theta, scale=1.0, offset=0)
            attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask="causal")
            attn = mx.transpose(attn, (0, 2, 1, 3)).reshape(B, S, self.nh * self.hd)
            x = x + attn @ ly["wo"]
            m = mx.fast.rms_norm(x, ly["post_norm"], self.eps)
            x = x + (nn.silu(m @ ly["wg"]) * (m @ ly["wu"])) @ ly["wd"]
        b_idx = mx.arange(B)
        last = mx.fast.rms_norm(x[b_idx, last_pos, :], self.final_norm, self.eps)
        logits = last @ self.lm_head
        return logits[:, self.yes_id] - logits[:, self.no_id]

    def forward_score(self, ids_np: np.ndarray) -> float:
        out = self._compiled_1(mx.array(ids_np, dtype=mx.int32))
        mx.eval(out)
        return float(out.item())

    def forward_batch_scores(self, ids_np: np.ndarray, last_pos_np: np.ndarray) -> np.ndarray:
        out = self._compiled_b(mx.array(ids_np, dtype=mx.int32), mx.array(last_pos_np, dtype=mx.int32))
        mx.eval(out)
        return np.asarray(out, dtype=np.float32)


class MLXModernBERTBatched(MLXModernBERT):
    """Add padded batch scoring to existing MLXModernBERT for fair Scenario 2 comparison."""

    def __init__(self, repo_id: str):
        spec = ModelSpec(key="gte_modernbert", repo_id=repo_id, arch="modernbert")
        super().__init__(spec, dtype_name="fp16")
        self._compiled_batch = mx.compile(self._forward_batch_impl)

    def _forward_batch_impl(self, ids: mx.array, attn_mask: mx.array) -> mx.array:
        B, S = ids.shape
        x = self.emb_w[ids]
        x = mx.fast.layer_norm(x, self.emb_ln, None, self.eps)
        pad_bias = mx.where(attn_mask[:, None, None, :] > 0, mx.array(0.0, dtype=self.dtype), mx.array(-1e4, dtype=self.dtype))
        idx = mx.arange(S)
        dist = mx.abs(idx[:, None] - idx[None, :])
        slide_bias = mx.where(dist <= self.sliding_window, mx.array(0.0, dtype=self.dtype), mx.array(-1e4, dtype=self.dtype))[None, None, :, :]
        comb_slide = pad_bias + slide_bias
        for i, layer in enumerate(self.layers):
            h = x if i == 0 else mx.fast.layer_norm(x, layer["attn_ln"], None, self.eps)
            qkv = (h @ layer["wqkv"]).reshape(B, S, 3, self.nh, self.hd)
            q = mx.transpose(qkv[:, :, 0], (0, 2, 1, 3))
            k = mx.transpose(qkv[:, :, 1], (0, 2, 1, 3))
            v = mx.transpose(qkv[:, :, 2], (0, 2, 1, 3))
            theta = self.local_theta if self.is_sliding[i] else self.full_theta
            q = mx.fast.rope(q, self.hd, traditional=False, base=theta, scale=1.0, offset=0)
            k = mx.fast.rope(k, self.hd, traditional=False, base=theta, scale=1.0, offset=0)
            mask = comb_slide if (self.is_sliding[i] and S > self.sliding_window + 1) else pad_bias
            attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
            attn = mx.transpose(attn, (0, 2, 1, 3)).reshape(B, S, self.H)
            x = x + attn @ layer["wo"]
            m_in = mx.fast.layer_norm(x, layer["mlp_ln"], None, self.eps)
            wi = m_in @ layer["wi"]
            g, u = mx.split(wi, 2, axis=-1)
            x = x + (nn.gelu(g) * u) @ layer["w_mlp_o"]
        x = mx.fast.layer_norm(x, self.final_ln, None, self.eps)
        if self.pooling == "cls":
            pooled = x[:, 0, :]
        else:
            m_f = attn_mask.astype(self.dtype)[:, :, None]
            pooled = mx.sum(x * m_f, axis=1) / mx.maximum(mx.sum(m_f, axis=1), mx.array(1.0, dtype=self.dtype))
        h = nn.gelu(mx.fast.layer_norm(pooled @ self.head_dense, self.head_ln, None, self.eps))
        return (h @ self.cls_w + self.cls_b)[:, 0]

    def forward_score(self, ids_np: np.ndarray) -> float:
        out = self._forward_single_1(ids_np)
        return float(out)

    def _forward_single_1(self, ids_np: np.ndarray) -> float:
        S = len(ids_np)
        ids_mx = mx.array(ids_np, dtype=mx.int32)
        mask = self._get_sliding_mask(S)
        logits = self._compiled_forward(ids_mx, mask)
        mx.eval(logits)
        return float(logits[0].item())

    def forward_batch_scores(self, ids_np: np.ndarray, mask_np: np.ndarray) -> np.ndarray:
        out = self._compiled_batch(mx.array(ids_np, dtype=mx.int32), mx.array(mask_np, dtype=mx.int32))
        mx.eval(out)
        return np.asarray(out, dtype=np.float32)


# ---------------------------------------------------------------------------
# Helpers for loading corpus & packing batches
# ---------------------------------------------------------------------------

def load_eval(tag: str) -> dict:
    fname = "eval_qwen3.npz" if tag == "qwen3_reranker" else f"eval_{tag}.npz"
    d = np.load(CORPUS_DIR / fname)
    return {k: d[k] for k in d.files}


def load_scale(tag: str) -> dict:
    fname = "scale_qwen3.npz" if tag == "qwen3_reranker" else f"scale_{tag}.npz"
    d = np.load(CORPUS_DIR / fname)
    return {k: d[k] for k in d.files}


def slice_ragged(flat: np.ndarray, offs: np.ndarray, idxs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    seqs = [flat[offs[i] : offs[i + 1]] for i in idxs]
    out_flat = np.concatenate(seqs).astype(np.int32)
    cu = np.zeros(len(seqs) + 1, dtype=np.int32)
    cu[1:] = np.cumsum([len(s) for s in seqs])
    return out_flat, cu


def slice_padded(flat: np.ndarray, offs: np.ndarray, idxs: np.ndarray, pad_id: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    seqs = [flat[offs[i] : offs[i + 1]] for i in idxs]
    lens = np.asarray([len(s) for s in seqs], dtype=np.int32)
    S_max = int(lens.max())
    B = len(seqs)
    arr = np.full((B, S_max), pad_id, dtype=np.int32)
    mask = np.zeros((B, S_max), dtype=np.int32)
    for b, s in enumerate(seqs):
        arr[b, : len(s)] = s
        mask[b, : len(s)] = 1
    waste = 100.0 * (1.0 - float(lens.sum()) / float(B * S_max))
    return arr, mask, lens - 1, waste


def build_torch_model(tag: str, device: str, dtype: torch.dtype):
    repo_id = MODELS[tag]["repo_id"]
    if tag == "qwen3_reranker":
        m = AutoModelForCausalLM.from_pretrained(repo_id, dtype=dtype, local_files_only=True).to(device)
    else:
        m = AutoModelForSequenceClassification.from_pretrained(repo_id, dtype=dtype, local_files_only=True).to(device)
    m.eval()
    return m


def torch_score_single(model, tag: str, ids_t: torch.Tensor) -> float:
    with torch.no_grad():
        if tag == "qwen3_reranker":
            lg = model(input_ids=ids_t, logits_to_keep=1, use_cache=False).logits[0, -1]
            return float((lg[9693] - lg[2152]).item())
        return float(model(input_ids=ids_t).logits[0, 0].item())


def torch_score_batch(model, tag: str, ids_t: torch.Tensor, mask_t: torch.Tensor, last_pos_t: torch.Tensor | None = None) -> np.ndarray:
    with torch.no_grad():
        if tag == "qwen3_reranker":
            # Right-padded causal: each sequence's true final token is at last_pos_t[b] and only attends to <= last_pos_t[b] (zero pad!).
            # Use model.model(...) -> norm -> gather last_pos -> lm_head (exact, standard HF, avoids scoring all S*151k logits!)
            hs = model.model(input_ids=ids_t, use_cache=False).last_hidden_state
            b_idx = torch.arange(ids_t.shape[0], device=ids_t.device)
            last_h = hs[b_idx, last_pos_t, :]
            lg = model.lm_head(last_h)
            sc = (lg[:, 9693] - lg[:, 2152]).float().cpu().numpy()
            return sc
        lg = model(input_ids=ids_t, attention_mask=mask_t).logits[:, 0]
        return lg.float().cpu().numpy()


def cleanup() -> None:
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    mx.clear_cache()


# ---------------------------------------------------------------------------
# SCENARIO 1: B=1 latency sweep (S=32..512) + MS MARCO NDCG@10 & MRR@10 + Cascade
# ---------------------------------------------------------------------------

def run_scenario_1() -> dict:
    print("\n" + "=" * 72)
    print("SCENARIO 1: B=1 latency sweep (S=32..512) + MS MARCO NDCG@10 / MRR@10")
    print("=" * 72, flush=True)
    res: dict = {"models": {}, "cascade_eval": {}}
    seq_lens = [32, 64, 128, 256, 512]
    eval_scores_cache: dict[str, dict[str, np.ndarray]] = {}

    for tag, info in MODELS.items():
        print(f"\n--- Model: {tag} ({info['repo_id']}) ---", flush=True)
        ev = load_eval(tag)
        flat = ev["full_flat"] if tag == "qwen3_reranker" else ev["flat_ids"]
        offs = ev["full_offsets"] if tag == "qwen3_reranker" else ev["offsets"]
        labels = ev["labels"]
        qgroups = ev["qgroups"]
        n_ev = len(labels)
        ev_seqs = [flat[offs[i] : offs[i + 1]] for i in range(n_ev)]

        # Deterministic dummy tokens per length (valid token IDs < 20000)
        rng = np.random.default_rng(123)
        synth = {S: rng.integers(100, 15000, size=S, dtype=np.int32) for S in seq_lens}
        # Set CLS/SEP-like valid ids
        if tag == "gte_modernbert":
            for S in seq_lens:
                synth[S][0] = 50281
                synth[S][-1] = 50282
        elif tag == "bge_m3":
            for S in seq_lens:
                synth[S][0] = 0
                synth[S][-1] = 2

        m_res: dict = {"repo_id": info["repo_id"], "params_m": info["params_m"], "engines": {}}
        ref_scores: np.ndarray | None = None

        # 1a. PyTorch MPS FP32 & FP16
        for ename, dt in [("torch_mps_fp32", torch.float32), ("torch_mps_fp16", torch.float16)]:
            print(f"  [{tag}] {ename}...", flush=True)
            model = build_torch_model(tag, "mps", dt)
            sweep = {}
            for S in seq_lens:
                t_in = torch.from_numpy(synth[S][None, :].astype(np.int64)).to("mps")
                for _ in range(5):
                    _ = torch_score_single(model, tag, t_in)
                torch.mps.synchronize()
                iters = 30 if S <= 256 else 18
                times = []
                for _ in range(iters):
                    t0 = time.perf_counter()
                    _ = torch_score_single(model, tag, t_in)
                    torch.mps.synchronize()
                    times.append((time.perf_counter() - t0) * 1e3)
                sweep[str(S)] = stats_ms(times)

            # Eval NDCG@10 / MRR@10 on all 1,686 MS MARCO val pairs (in clean B=16 batches for speed)
            scores = np.empty(n_ev, dtype=np.float32)
            for i in range(0, n_ev, 16):
                idx = np.arange(i, min(n_ev, i + 16))
                arr, mask, lp, _ = slice_padded(flat, offs, idx, info["pad_id"])
                sc = torch_score_batch(
                    model, tag,
                    torch.from_numpy(arr.astype(np.int64)).to("mps"),
                    torch.from_numpy(mask.astype(np.int64)).to("mps"),
                    torch.from_numpy(lp.astype(np.int64)).to("mps"),
                )
                scores[idx] = sc
            torch.mps.synchronize()
            if ref_scores is None:
                ref_scores = scores.copy()
            rank = compute_ranking_metrics(scores, labels, qgroups)
            rank["max_score_diff"] = round(float(np.max(np.abs(scores - ref_scores))), 4)
            m_res["engines"][ename] = {"sweep_b1": sweep, "ranking": rank}
            print(f"    S=128 p50={sweep['128']['p50_ms']} ms | S=512 p50={sweep['512']['p50_ms']} ms | NDCG@10={rank['ndcg_at_10']} MRR@10={rank['mrr_at_10']}", flush=True)
            del model
            cleanup()

        # 1b. PyTorch CPU FP32 (S=128 reference latency)
        print(f"  [{tag}] torch_cpu_fp32 (S=128)...", flush=True)
        cpu_model = build_torch_model(tag, "cpu", torch.float32)
        t_in = torch.from_numpy(synth[128][None, :].astype(np.int64))
        for _ in range(2):
            _ = torch_score_single(cpu_model, tag, t_in)
        times = []
        for _ in range(8):
            t0 = time.perf_counter()
            _ = torch_score_single(cpu_model, tag, t_in)
            times.append((time.perf_counter() - t0) * 1e3)
        m_res["engines"]["torch_cpu_fp32"] = {"sweep_b1": {"128": stats_ms(times)}}
        print(f"    S=128 p50={m_res['engines']['torch_cpu_fp32']['sweep_b1']['128']['p50_ms']} ms", flush=True)
        del cpu_model
        cleanup()

        # 1c. Apple MLX FP16
        print(f"  [{tag}] mlx_fp16...", flush=True)
        if tag == "gte_modernbert":
            mlx_m = MLXModernBERTBatched(info["repo_id"])
        elif tag == "bge_m3":
            mlx_m = MLXXlmr(info["repo_id"])
        else:
            mlx_m = MLXQwen3Reranker(info["repo_id"])
        sweep = {}
        for S in seq_lens:
            for _ in range(5):
                _ = mlx_m.forward_score(synth[S])
            iters = 40 if S <= 256 else 25
            times = []
            for _ in range(iters):
                t0 = time.perf_counter()
                _ = mlx_m.forward_score(synth[S])
                times.append((time.perf_counter() - t0) * 1e3)
            sweep[str(S)] = stats_ms(times)
        scores = np.empty(n_ev, dtype=np.float32)
        for i in range(0, n_ev, 16):
            idx = np.arange(i, min(n_ev, i + 16))
            arr, mask, lp, _ = slice_padded(flat, offs, idx, info["pad_id"])
            if tag == "qwen3_reranker":
                scores[idx] = mlx_m.forward_batch_scores(arr, lp)
            else:
                scores[idx] = mlx_m.forward_batch_scores(arr, mask)
        rank = compute_ranking_metrics(scores, labels, qgroups)
        rank["max_score_diff"] = round(float(np.max(np.abs(scores - ref_scores))), 4)
        m_res["engines"]["mlx_fp16"] = {"sweep_b1": sweep, "ranking": rank}
        print(f"    S=128 p50={sweep['128']['p50_ms']} ms | S=512 p50={sweep['512']['p50_ms']} ms | NDCG@10={rank['ndcg_at_10']} MRR@10={rank['mrr_at_10']}", flush=True)
        del mlx_m
        cleanup()

        # 1d. Python + Custom Metal (gte_modernbert, demonstrates Python dispatch overhead vs C++ single CB)
        if tag == "gte_modernbert":
            spec = ModelSpec(key=tag, repo_id=info["repo_id"], arch="modernbert")
            for q in ("fp16", "int8"):
                ename = f"py_metal_{q}"
                print(f"  [{tag}] {ename}...", flush=True)
                pm = PyMetalModernBERT(spec, quant=q, max_seq=512)
                sweep = {}
                for S in seq_lens:
                    t_in = torch.from_numpy(synth[S]).to("mps")
                    for _ in range(5):
                        _ = pm.forward_ids(t_in)
                    torch.mps.synchronize()
                    times = []
                    for _ in range(30):
                        t0 = time.perf_counter()
                        _ = pm.forward_ids(t_in)
                        torch.mps.synchronize()
                        times.append((time.perf_counter() - t0) * 1e3)
                    sweep[str(S)] = stats_ms(times)
                m_res["engines"][ename] = {"sweep_b1": sweep}
                print(f"    S=128 p50={sweep['128']['p50_ms']} ms | S=512 p50={sweep['512']['p50_ms']} ms", flush=True)
                del pm
                cleanup()

        # 1e. Custom C++ Metal 4 (FP16 & INT8)
        eval_scores_cache[tag] = {}
        for q in ("fp16", "int8"):
            ename = f"cpp_metal_{q}"
            print(f"  [{tag}] {ename}...", flush=True)
            eng = CppReranker(info["arch"], WEIGHTS_DIR / f"{tag}_{q}.bin", max_seq=512, max_tokens=16384, max_batch=64)
            sweep = {}
            for S in seq_lens:
                for _ in range(8):
                    _ = eng.forward_score(synth[S])
                iters = 50 if S <= 256 else 30
                times = []
                for _ in range(iters):
                    t0 = time.perf_counter()
                    _ = eng.forward_score(synth[S])
                    times.append((time.perf_counter() - t0) * 1e3)
                sweep[str(S)] = stats_ms(times)

            # Eval NDCG@10 / MRR@10 via ragged batch (B=16) + verify B=1 latency on real MS MARCO eval pairs
            scores = np.empty(n_ev, dtype=np.float32)
            for i in range(0, n_ev, 16):
                idx = np.arange(i, min(n_ev, i + 16))
                f_b, cu_b = slice_ragged(flat, offs, idx)
                scores[idx] = eng.forward_batch_scores(f_b, cu_b)
            rank = compute_ranking_metrics(scores, labels, qgroups)
            rank["max_score_diff"] = round(float(np.max(np.abs(scores - ref_scores))), 4)
            eval_scores_cache[tag][q] = scores

            # Also verify Qwen3 shared query-prefix KV ranking parity across all 200 MS MARCO queries!
            entry = {
                "sweep_b1": sweep,
                "ranking": rank,
                "metal_alloc_mb": round(eng.allocated_bytes() / (1024 * 1024), 1),
            }
            if tag == "qwen3_reranker":
                pref_scores = np.empty(n_ev, dtype=np.float32)
                q_times_full = []
                q_times_pref = []
                for qg in np.unique(qgroups):
                    idx = np.where(qgroups == qg)[0]
                    qidx = int(ev["pair_qidx"][idx[0]])
                    p_ids = ev["pref_flat"][ev["pref_offsets"][qidx] : ev["pref_offsets"][qidx + 1]]
                    s_flat, s_cu = slice_ragged(ev["suf_flat"], ev["suf_offsets"], idx)
                    f_flat, f_cu = slice_ragged(flat, offs, idx)

                    t0 = time.perf_counter()
                    _ = eng.forward_batch_scores(f_flat, f_cu)
                    q_times_full.append((time.perf_counter() - t0) * 1e3)

                    t0 = time.perf_counter()
                    ps = eng.forward_batch_prefix_scores(p_ids, s_flat, s_cu)
                    q_times_pref.append((time.perf_counter() - t0) * 1e3)
                    pref_scores[idx] = ps

                prank = compute_ranking_metrics(pref_scores, labels, qgroups)
                prank["max_score_diff_vs_fp32"] = round(float(np.max(np.abs(pref_scores - ref_scores))), 4)
                prank["max_score_diff_vs_full"] = round(float(np.max(np.abs(pref_scores - scores))), 4)
                entry["prefix_eval_200q"] = {
                    "ranking": prank,
                    "per_query_full_ms": stats_ms(q_times_full),
                    "per_query_prefix_ms": stats_ms(q_times_pref),
                    "query_speedup": round(float(np.mean(q_times_full) / np.mean(q_times_pref)), 3),
                }
                print(
                    f"    [prefix 200q] full={np.mean(q_times_full):.2f}ms -> prefix={np.mean(q_times_pref):.2f}ms "
                    f"({entry['prefix_eval_200q']['query_speedup']}x) | NDCG@10={prank['ndcg_at_10']} MRR@10={prank['mrr_at_10']}",
                    flush=True,
                )

            m_res["engines"][ename] = entry
            print(
                f"    S=128 p50={sweep['128']['p50_ms']} ms | S=512 p50={sweep['512']['p50_ms']} ms | "
                f"NDCG@10={rank['ndcg_at_10']} MRR@10={rank['mrr_at_10']} (max_diff={rank['max_score_diff']})",
                flush=True,
            )
            eng.close()
            cleanup()

        res["models"][tag] = m_res

    # 1f. 2-Stage Search/RAG Cascade on the 200 MS MARCO queries (gte_modernbert FP16 -> top-K escalated to qwen3 FP16 prefix)
    print("\n--- 2-Stage Search/RAG Cascade (200 MS MARCO queries, 1,686 pairs) ---", flush=True)
    ev_g = load_eval("gte_modernbert")
    ev_q = load_eval("qwen3_reranker")
    g_scores = eval_scores_cache["gte_modernbert"]["fp16"]
    q_scores = eval_scores_cache["qwen3_reranker"]["fp16"]
    labels = ev_g["labels"]
    qgroups = ev_g["qgroups"]

    eng_g = CppReranker("modernbert", WEIGHTS_DIR / "gte_modernbert_fp16.bin", max_seq=512, max_tokens=8192, max_batch=32)
    eng_q = CppReranker("qwen3", WEIGHTS_DIR / "qwen3_reranker_fp16.bin", max_seq=512, max_tokens=8192, max_batch=32)

    # Warmup
    for qg in range(5):
        idx = np.where(qgroups == qg)[0]
        fg, cg = slice_ragged(ev_g["flat_ids"], ev_g["offsets"], idx)
        _ = eng_g.forward_batch_scores(fg, cg)
        qidx = int(ev_q["pair_qidx"][idx[0]])
        p_ids = ev_q["pref_flat"][ev_q["pref_offsets"][qidx] : ev_q["pref_offsets"][qidx + 1]]
        sf, sc = slice_ragged(ev_q["suf_flat"], ev_q["suf_offsets"], idx[:3])
        _ = eng_q.forward_batch_prefix_scores(p_ids, sf, sc)

    # Baseline: all pairs through Qwen3 full vs Qwen3 prefix vs GTE only
    for top_k in [2, 3, 4]:
        casc_scores = np.full(len(labels), -1e4, dtype=np.float32)
        q_lat_ms = []
        esc_total = 0
        for qg in np.unique(qgroups):
            idx = np.where(qgroups == qg)[0]
            t0 = time.perf_counter()
            fg, cg = slice_ragged(ev_g["flat_ids"], ev_g["offsets"], idx)
            s1 = eng_g.forward_batch_scores(fg, cg)
            k_eff = min(top_k, len(idx))
            top_local = np.argsort(-s1)[:k_eff]
            top_global = idx[top_local]
            qidx = int(ev_q["pair_qidx"][idx[0]])
            p_ids = ev_q["pref_flat"][ev_q["pref_offsets"][qidx] : ev_q["pref_offsets"][qidx + 1]]
            sf, sc = slice_ragged(ev_q["suf_flat"], ev_q["suf_offsets"], top_global)
            s2 = eng_q.forward_batch_prefix_scores(p_ids, sf, sc)
            q_lat_ms.append((time.perf_counter() - t0) * 1e3)
            esc_total += k_eff
            # Keep Stage-1 ordering for non-escalated tail below escalated top-K
            casc_scores[idx] = s1 - 100.0
            casc_scores[top_global] = s2
        rank = compute_ranking_metrics(casc_scores, labels, qgroups)
        esc_pct = round(100.0 * esc_total / len(labels), 1)
        res["cascade_eval"][f"top_{top_k}"] = {
            "top_k": top_k,
            "escalated_pairs": esc_total,
            "escalation_pct": esc_pct,
            "ranking": rank,
            "per_query_ms": stats_ms(q_lat_ms),
            "total_200q_ms": round(float(np.sum(q_lat_ms)), 2),
        }
        print(
            f"  Cascade top-{top_k} ({esc_pct}% escalated): mean_q={np.mean(q_lat_ms):.2f} ms | "
            f"NDCG@10={rank['ndcg_at_10']} MRR@10={rank['mrr_at_10']}",
            flush=True,
        )
    eng_g.close()
    eng_q.close()
    cleanup()

    (OUT_DIR / "scenario1.json").write_text(json.dumps(res, indent=2))
    return res


# ---------------------------------------------------------------------------
# SCENARIO 2: Batch scaling (B=1..64) on 75k variable-length corpus + Qwen3 prefix scaling
# ---------------------------------------------------------------------------

def run_scenario_2() -> dict:
    print("\n" + "=" * 72)
    print("SCENARIO 2: Batch scaling (B=1..64) — Ragged vs Padded, INT8->FP16, Qwen3 Prefix KV")
    print("=" * 72, flush=True)
    res: dict = {"models": {}, "qwen3_query_prefix_scaling": {}}
    batch_sizes = [1, 4, 8, 16, 32, 64]
    rng = np.random.default_rng(7)

    for tag, info in MODELS.items():
        print(f"\n--- Batch scaling: {tag} ---", flush=True)
        sc = load_scale(tag)
        flat = sc["full_flat"] if tag == "qwen3_reranker" else sc["flat_ids"]
        offs = sc["full_offsets"] if tag == "qwen3_reranker" else sc["offsets"]
        N = len(offs) - 1
        # Pre-sample fixed shuffled indices so every engine sees IDENTICAL variable-length batches!
        perm = rng.permutation(N)

        m_res: dict = {"batches": {}}
        # Build fixed batch index lists per B
        batches_by_b: dict[int, list[np.ndarray]] = {}
        for B in batch_sizes:
            n_batches = 24 if B <= 8 else (16 if B <= 32 else 10)
            batches_by_b[B] = [perm[i * B : (i + 1) * B] for i in range(n_batches)]
            m_res["batches"][str(B)] = {}

        # 2a. PyTorch MPS FP16 (padded)
        print(f"  [{tag}] torch_mps_fp16 (padded)...", flush=True)
        t_model = build_torch_model(tag, "mps", torch.float16)
        for B in batch_sizes:
            b_list = batches_by_b[B]
            # Warmup
            for idxs in b_list[:2]:
                arr, mask, lp, _ = slice_padded(flat, offs, idxs, info["pad_id"])
                _ = torch_score_batch(
                    t_model, tag,
                    torch.from_numpy(arr.astype(np.int64)).to("mps"),
                    torch.from_numpy(mask.astype(np.int64)).to("mps"),
                    torch.from_numpy(lp.astype(np.int64)).to("mps"),
                )
            torch.mps.synchronize()
            times = []
            wastes = []
            for idxs in b_list[2:]:
                arr, mask, lp, w = slice_padded(flat, offs, idxs, info["pad_id"])
                wastes.append(w)
                ids_t = torch.from_numpy(arr.astype(np.int64)).to("mps")
                mask_t = torch.from_numpy(mask.astype(np.int64)).to("mps")
                lp_t = torch.from_numpy(lp.astype(np.int64)).to("mps")
                torch.mps.synchronize()
                t0 = time.perf_counter()
                _ = torch_score_batch(t_model, tag, ids_t, mask_t, lp_t)
                torch.mps.synchronize()
                times.append((time.perf_counter() - t0) * 1e3)
            st = stats_ms(times)
            rps = round(float(B * 1000.0 / st["mean_ms"]), 1)
            m_res["batches"][str(B)]["torch_mps_fp16"] = {**st, "rps": rps, "pad_waste_pct": round(float(np.mean(wastes)), 1)}
            print(f"    B={B:2d}: {rps:7.1f} req/s  p50={st['p50_ms']:6.2f} ms  pad_waste={np.mean(wastes):.1f}%", flush=True)
        del t_model
        cleanup()

        # 2b. Apple MLX FP16 (padded)
        print(f"  [{tag}] mlx_fp16 (padded)...", flush=True)
        if tag == "gte_modernbert":
            mlx_m = MLXModernBERTBatched(info["repo_id"])
        elif tag == "bge_m3":
            mlx_m = MLXXlmr(info["repo_id"])
        else:
            mlx_m = MLXQwen3Reranker(info["repo_id"])
        for B in batch_sizes:
            b_list = batches_by_b[B]
            for idxs in b_list[:2]:
                arr, mask, lp, _ = slice_padded(flat, offs, idxs, info["pad_id"])
                _ = mlx_m.forward_batch_scores(arr, lp if tag == "qwen3_reranker" else mask)
            times = []
            for idxs in b_list[2:]:
                arr, mask, lp, _ = slice_padded(flat, offs, idxs, info["pad_id"])
                t0 = time.perf_counter()
                _ = mlx_m.forward_batch_scores(arr, lp if tag == "qwen3_reranker" else mask)
                times.append((time.perf_counter() - t0) * 1e3)
            st = stats_ms(times)
            rps = round(float(B * 1000.0 / st["mean_ms"]), 1)
            m_res["batches"][str(B)]["mlx_fp16"] = {**st, "rps": rps}
            print(f"    B={B:2d}: {rps:7.1f} req/s  p50={st['p50_ms']:6.2f} ms", flush=True)
        del mlx_m
        cleanup()

        # 2c. Custom C++ Metal 4 FP16 & INT8 (zero-padding ragged varlen!)
        for q in ("fp16", "int8"):
            ename = f"cpp_metal_{q}"
            print(f"  [{tag}] {ename} (ragged varlen)...", flush=True)
            eng = CppReranker(info["arch"], WEIGHTS_DIR / f"{tag}_{q}.bin", max_seq=512, max_tokens=20480, max_batch=64)
            for B in batch_sizes:
                b_list = batches_by_b[B]
                for idxs in b_list[:2]:
                    fb, cub = slice_ragged(flat, offs, idxs)
                    _ = eng.forward_batch_scores(fb, cub)
                times = []
                for idxs in b_list[2:]:
                    fb, cub = slice_ragged(flat, offs, idxs)
                    t0 = time.perf_counter()
                    _ = eng.forward_batch_scores(fb, cub)
                    times.append((time.perf_counter() - t0) * 1e3)
                st = stats_ms(times)
                rps = round(float(B * 1000.0 / st["mean_ms"]), 1)
                m_res["batches"][str(B)][ename] = {**st, "rps": rps, "pad_waste_pct": 0.0}
                print(f"    B={B:2d}: {rps:7.1f} req/s  p50={st['p50_ms']:6.2f} ms", flush=True)
            eng.close()
            cleanup()

        res["models"][tag] = m_res

    # 2d. Qwen3 Shared Query-Prefix KV Scaling (realistic RAG: 1 query + B=1,4,8,16,32 candidate passages!)
    print("\n--- Qwen3-Reranker-0.6B Shared Query-Prefix KV Scaling (1 query x B passages) ---", flush=True)
    sc_q = load_scale("qwen3_reranker")
    # Pick queries with >= 16 passages (from BEIR FiQA/SciFact/NFCorpus where each query has 16 passages; duplicate suffix pool for B=32)
    qgroups = sc_q["qgroups"]
    uniq_qg, counts = np.unique(qgroups, return_counts=True)
    big_qgs = uniq_qg[counts >= 16][:24]
    pref_batch_sizes = [1, 4, 8, 16, 32]

    # Build query groups of size B
    q_groups_data: dict[int, list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]]] = {}
    for B in pref_batch_sizes:
        items = []
        for qg in big_qgs:
            idxs = np.where(qgroups == qg)[0]
            if len(idxs) < B:
                idxs = np.resize(idxs, B)
            else:
                idxs = idxs[:B]
            qidx = int(sc_q["pair_qidx"][idxs[0]])
            p_ids = sc_q["pref_flat"][sc_q["pref_offsets"][qidx] : sc_q["pref_offsets"][qidx + 1]]
            s_flat, s_cu = slice_ragged(sc_q["suf_flat"], sc_q["suf_offsets"], idxs)
            f_flat, f_cu = slice_ragged(sc_q["full_flat"], sc_q["full_offsets"], idxs)
            arr, mask, lp, w = slice_padded(sc_q["full_flat"], sc_q["full_offsets"], idxs, 151643)
            items.append((p_ids, s_flat, s_cu, f_flat, f_cu, arr, lp, w))
        q_groups_data[B] = items
        res["qwen3_query_prefix_scaling"][str(B)] = {}

    # PyTorch MPS FP16 on exact same query groups
    t_model = build_torch_model("qwen3_reranker", "mps", torch.float16)
    for B in pref_batch_sizes:
        items = q_groups_data[B]
        for it in items[:2]:
            _ = torch_score_batch(t_model, "qwen3_reranker",
                                  torch.from_numpy(it[5].astype(np.int64)).to("mps"), None,
                                  torch.from_numpy(it[6].astype(np.int64)).to("mps"))
        torch.mps.synchronize()
        times, wastes = [], []
        for it in items[2:]:
            ids_t = torch.from_numpy(it[5].astype(np.int64)).to("mps")
            lp_t = torch.from_numpy(it[6].astype(np.int64)).to("mps")
            wastes.append(it[7])
            torch.mps.synchronize()
            t0 = time.perf_counter()
            _ = torch_score_batch(t_model, "qwen3_reranker", ids_t, None, lp_t)
            torch.mps.synchronize()
            times.append((time.perf_counter() - t0) * 1e3)
        st = stats_ms(times)
        res["qwen3_query_prefix_scaling"][str(B)]["torch_mps_fp16"] = {
            **st, "rps": round(float(B * 1000.0 / st["mean_ms"]), 1), "pad_waste_pct": round(float(np.mean(wastes)), 1)
        }
    del t_model
    cleanup()

    # C++ Metal 4 FP16 & INT8: Full ragged vs Shared Query-Prefix KV
    for q in ("fp16", "int8"):
        eng = CppReranker("qwen3", WEIGHTS_DIR / f"qwen3_reranker_{q}.bin", max_seq=512, max_tokens=20480, max_batch=64)
        for B in pref_batch_sizes:
            items = q_groups_data[B]
            for it in items[:2]:
                _ = eng.forward_batch_scores(it[3], it[4])
                _ = eng.forward_batch_prefix_scores(it[0], it[1], it[2])
            t_full, t_pref = [], []
            for it in items[2:]:
                t0 = time.perf_counter()
                _ = eng.forward_batch_scores(it[3], it[4])
                t_full.append((time.perf_counter() - t0) * 1e3)
                t0 = time.perf_counter()
                _ = eng.forward_batch_prefix_scores(it[0], it[1], it[2])
                t_pref.append((time.perf_counter() - t0) * 1e3)
            sf = stats_ms(t_full)
            sp = stats_ms(t_pref)
            rps_f = round(float(B * 1000.0 / sf["mean_ms"]), 1)
            rps_p = round(float(B * 1000.0 / sp["mean_ms"]), 1)
            res["qwen3_query_prefix_scaling"][str(B)][f"cpp_metal_{q}_ragged"] = {**sf, "rps": rps_f}
            res["qwen3_query_prefix_scaling"][str(B)][f"cpp_metal_{q}_prefix"] = {
                **sp, "rps": rps_p, "speedup_vs_ragged": round(rps_p / rps_f, 3)
            }
            print(
                f"  [qwen3 {q}] B={B:2d}: ragged={rps_f:6.1f} req/s ({sf['p50_ms']:5.2f}ms) -> "
                f"prefix={rps_p:6.1f} req/s ({sp['p50_ms']:5.2f}ms, {rps_p/rps_f:.2f}x)",
                flush=True,
            )
        eng.close()
        cleanup()

    (OUT_DIR / "scenario2.json").write_text(json.dumps(res, indent=2))
    return res


# ---------------------------------------------------------------------------
# SCENARIO 3: 50,000-request simultaneous burst (B=32)
# ---------------------------------------------------------------------------

def make_zipf_stream(n_req: int, pool_size: int, seed: int = 99) -> np.ndarray:
    """Realistic search traffic: 75% unique long-tail pairs + 25% hot repeated Zipfian (query, passage) pairs."""
    rng = np.random.default_rng(seed)
    # 5000 hot pairs sampled with Zipfian skew (~25% repeat rate across 50k requests)
    is_hot = rng.random(n_req) < 0.30
    hot_ranks = rng.zipf(1.35, size=n_req) % 4096
    cold_ids = rng.integers(4096, pool_size, size=n_req)
    return np.where(is_hot, hot_ranks, cold_ids).astype(np.int32)


def run_scenario_3() -> dict:
    print("\n" + "=" * 72)
    print("SCENARIO 3: 50,000-request simultaneous burst (B=32) on 75k Search/RAG corpus")
    print("=" * 72, flush=True)
    N_BURST = 50000
    B = 32
    res: dict = {"burst_requests": N_BURST, "batch_size": B, "configs": {}}
    rng = np.random.default_rng(42)

    # --- A. gte_modernbert (149M): FULL 50,000-request burst across all 4 serving strategies ---
    sc_g = load_scale("gte_modernbert")
    flat_g, offs_g, lens_g, hashes_g = sc_g["flat_ids"], sc_g["offsets"], sc_g["lengths"], sc_g["hashes"]
    fifo_order = rng.permutation(len(lens_g))[:N_BURST]
    sorted_order = fifo_order[np.argsort(lens_g[fifo_order])]

    # A1 & A2: PyTorch MPS FP16 FIFO vs Length-Sorted
    print("\n--- gte_modernbert: PyTorch MPS FP16 (FIFO vs length-sorted) ---", flush=True)
    t_model = build_torch_model("gte_modernbert", "mps", torch.float16)
    for label, order in [("gte_torch_mps_fifo", fifo_order), ("gte_torch_mps_sorted", sorted_order)]:
        # Warmup
        for k in range(3):
            arr, mask, _, _ = slice_padded(flat_g, offs_g, order[k * B : (k + 1) * B], 50283)
            _ = torch_score_batch(t_model, "gte_modernbert",
                                  torch.from_numpy(arr.astype(np.int64)).to("mps"),
                                  torch.from_numpy(mask.astype(np.int64)).to("mps"))
        torch.mps.synchronize()
        # Probe throughput on first 3200 requests to decide full 50k vs 10k timed run
        t_probe = time.perf_counter()
        for i in range(0, 3200, B):
            arr, mask, _, _ = slice_padded(flat_g, offs_g, order[i : i + B], 50283)
            _ = torch_score_batch(t_model, "gte_modernbert",
                                  torch.from_numpy(arr.astype(np.int64)).to("mps"),
                                  torch.from_numpy(mask.astype(np.int64)).to("mps"))
        torch.mps.synchronize()
        probe_rps = 3200.0 / (time.perf_counter() - t_probe)
        run_n = N_BURST if probe_rps >= 300.0 else 10000
        print(f"  {label}: probe={probe_rps:.1f} req/s -> running {run_n:,} requests...", flush=True)

        b_times, wastes = [], []
        t_start = time.perf_counter()
        for i in range(0, run_n, B):
            idx = order[i : min(run_n, i + B)]
            arr, mask, _, w = slice_padded(flat_g, offs_g, idx, 50283)
            wastes.append(w)
            t0 = time.perf_counter()
            _ = torch_score_batch(t_model, "gte_modernbert",
                                  torch.from_numpy(arr.astype(np.int64)).to("mps"),
                                  torch.from_numpy(mask.astype(np.int64)).to("mps"))
            torch.mps.synchronize()
            b_times.append((time.perf_counter() - t0) * 1e3)
        elapsed = time.perf_counter() - t_start
        rps = run_n / elapsed
        res["configs"][label] = {
            "model": "gte_modernbert",
            "measured_requests": run_n,
            "elapsed_sec": round(elapsed, 2),
            "drain_50k_sec": round(N_BURST / rps, 2),
            "throughput_rps": round(rps, 1),
            "pad_waste_pct": round(float(np.mean(wastes)), 1),
            "batch_ms": stats_ms(b_times),
        }
        print(f"    done: {rps:.1f} req/s | 50k drain={N_BURST/rps:.1f}s | pad_waste={np.mean(wastes):.1f}%", flush=True)
    del t_model
    cleanup()

    # A3 & A4: C++ Metal 4 FP16 Cold Ragged (full 50k) + Zipfian Exact LRU Cache (full 50k)
    print("\n--- gte_modernbert: C++ Metal 4 FP16 Cold Ragged & Zipfian LRU (full 50,000) ---", flush=True)
    eng_g = CppReranker("modernbert", WEIGHTS_DIR / "gte_modernbert_fp16.bin", max_seq=512, max_tokens=20480, max_batch=64)
    for k in range(3):
        fb, cub = slice_ragged(flat_g, offs_g, fifo_order[k * B : (k + 1) * B])
        _ = eng_g.forward_batch_scores(fb, cub)

    b_times = []
    t_start = time.perf_counter()
    for i in range(0, N_BURST, B):
        idx = fifo_order[i : min(N_BURST, i + B)]
        fb, cub = slice_ragged(flat_g, offs_g, idx)
        t0 = time.perf_counter()
        _ = eng_g.forward_batch_scores(fb, cub)
        b_times.append((time.perf_counter() - t0) * 1e3)
    elapsed = time.perf_counter() - t_start
    rps = N_BURST / elapsed
    res["configs"]["gte_cpp_metal_cold"] = {
        "model": "gte_modernbert",
        "measured_requests": N_BURST,
        "elapsed_sec": round(elapsed, 2),
        "drain_50k_sec": round(elapsed, 2),
        "throughput_rps": round(rps, 1),
        "pad_waste_pct": 0.0,
        "batch_ms": stats_ms(b_times),
    }
    print(f"  gte_cpp_metal_cold: {rps:.1f} req/s | 50k drain={elapsed:.2f}s | p50={stats_ms(b_times)['p50_ms']}ms", flush=True)

    # Zipfian LRU (8,192 capacity) on 50,000 requests
    zipf_stream = make_zipf_stream(N_BURST, len(lens_g))
    lru: OrderedDict[int, float] = OrderedDict()
    LRU_CAP = 8192
    hits = 0
    gpu_evals = 0
    b_times = []
    miss_buf: list[int] = []
    t_start = time.perf_counter()
    for pos in range(N_BURST):
        idx_i = int(zipf_stream[pos])
        h = int(hashes_g[idx_i])
        if h in lru:
            lru.move_to_end(h)
            hits += 1
        else:
            miss_buf.append(idx_i)
            if len(miss_buf) == B or pos == N_BURST - 1:
                arr_idx = np.asarray(miss_buf, dtype=np.int32)
                fb, cub = slice_ragged(flat_g, offs_g, arr_idx)
                t0 = time.perf_counter()
                scores = eng_g.forward_batch_scores(fb, cub)
                b_times.append((time.perf_counter() - t0) * 1e3)
                gpu_evals += len(miss_buf)
                for m_idx, sc_v in zip(miss_buf, scores):
                    mh = int(hashes_g[m_idx])
                    lru[mh] = float(sc_v)
                    if len(lru) > LRU_CAP:
                        lru.popitem(last=False)
                miss_buf.clear()
    elapsed = time.perf_counter() - t_start
    rps = N_BURST / elapsed
    hit_pct = round(100.0 * hits / N_BURST, 1)
    res["configs"]["gte_cpp_metal_lru"] = {
        "model": "gte_modernbert",
        "measured_requests": N_BURST,
        "elapsed_sec": round(elapsed, 2),
        "drain_50k_sec": round(elapsed, 2),
        "throughput_rps": round(rps, 1),
        "cache_hit_pct": hit_pct,
        "gpu_evals": gpu_evals,
        "batch_ms": stats_ms(b_times),
    }
    print(f"  gte_cpp_metal_lru:  {rps:.1f} req/s | 50k drain={elapsed:.2f}s | hit_rate={hit_pct}%", flush=True)
    eng_g.close()
    cleanup()

    # --- B. bge_m3 (568M): FIFO PyTorch MPS vs C++ Metal 4 FP16 Ragged ---
    print("\n--- bge_m3 (568M): PyTorch MPS FIFO vs C++ Metal 4 FP16 Ragged ---", flush=True)
    sc_b = load_scale("bge_m3")
    flat_b, offs_b, lens_b = sc_b["flat_ids"], sc_b["offsets"], sc_b["lengths"]
    t_bge = build_torch_model("bge_m3", "mps", torch.float16)
    for k in range(2):
        arr, mask, _, _ = slice_padded(flat_b, offs_b, fifo_order[k * B : (k + 1) * B], 1)
        _ = torch_score_batch(t_bge, "bge_m3",
                              torch.from_numpy(arr.astype(np.int64)).to("mps"),
                              torch.from_numpy(mask.astype(np.int64)).to("mps"))
    torch.mps.synchronize()
    run_n = 6400  # 200 batches of B=32 (very accurate steady-state for 568M PyTorch FIFO)
    b_times, wastes = [], []
    t_start = time.perf_counter()
    for i in range(0, run_n, B):
        idx = fifo_order[i : min(run_n, i + B)]
        arr, mask, _, w = slice_padded(flat_b, offs_b, idx, 1)
        wastes.append(w)
        t0 = time.perf_counter()
        _ = torch_score_batch(t_bge, "bge_m3",
                              torch.from_numpy(arr.astype(np.int64)).to("mps"),
                              torch.from_numpy(mask.astype(np.int64)).to("mps"))
        torch.mps.synchronize()
        b_times.append((time.perf_counter() - t0) * 1e3)
    elapsed = time.perf_counter() - t_start
    rps = run_n / elapsed
    res["configs"]["bge_torch_mps_fifo"] = {
        "model": "bge_m3",
        "measured_requests": run_n,
        "elapsed_sec": round(elapsed, 2),
        "drain_50k_sec": round(N_BURST / rps, 2),
        "throughput_rps": round(rps, 1),
        "pad_waste_pct": round(float(np.mean(wastes)), 1),
        "batch_ms": stats_ms(b_times),
    }
    print(f"  bge_torch_mps_fifo: {rps:.1f} req/s | 50k drain={N_BURST/rps:.1f}s | pad_waste={np.mean(wastes):.1f}%", flush=True)
    del t_bge
    cleanup()

    eng_b = CppReranker("xlmr", WEIGHTS_DIR / "bge_m3_fp16.bin", max_seq=512, max_tokens=20480, max_batch=64)
    for k in range(3):
        fb, cub = slice_ragged(flat_b, offs_b, fifo_order[k * B : (k + 1) * B])
        _ = eng_b.forward_batch_scores(fb, cub)
    # Probe speed to choose 50k vs 12.8k
    t_p = time.perf_counter()
    for k in range(20):
        fb, cub = slice_ragged(flat_b, offs_b, fifo_order[k * B : (k + 1) * B])
        _ = eng_b.forward_batch_scores(fb, cub)
    probe_rps = (20 * B) / (time.perf_counter() - t_p)
    run_n = N_BURST if probe_rps >= 350.0 else 16000
    print(f"  bge_cpp_metal_cold: probe={probe_rps:.1f} req/s -> running {run_n:,} requests...", flush=True)
    b_times = []
    t_start = time.perf_counter()
    for i in range(0, run_n, B):
        idx = fifo_order[i : min(run_n, i + B)]
        fb, cub = slice_ragged(flat_b, offs_b, idx)
        t0 = time.perf_counter()
        _ = eng_b.forward_batch_scores(fb, cub)
        b_times.append((time.perf_counter() - t0) * 1e3)
    elapsed = time.perf_counter() - t_start
    rps = run_n / elapsed
    res["configs"]["bge_cpp_metal_cold"] = {
        "model": "bge_m3",
        "measured_requests": run_n,
        "elapsed_sec": round(elapsed, 2),
        "drain_50k_sec": round(N_BURST / rps, 2),
        "throughput_rps": round(rps, 1),
        "pad_waste_pct": 0.0,
        "batch_ms": stats_ms(b_times),
    }
    print(f"    done: {rps:.1f} req/s | 50k drain={N_BURST/rps:.1f}s", flush=True)
    eng_b.close()
    cleanup()

    # --- C. Qwen3-Reranker-0.6B: PyTorch MPS FIFO vs C++ Metal 4 Ragged vs C++ Metal 4 Shared-Prefix KV Burst! ---
    print("\n--- qwen3_reranker (596M): MPS FIFO vs Metal 4 Ragged vs Shared Query-Prefix KV Burst ---", flush=True)
    sc_q = load_scale("qwen3_reranker")
    # Build natural query-grouped burst from corpus (queries in natural RAG order, ~8-16 passages per query!)
    qgroups_q = sc_q["qgroups"]
    # First 50,000 pairs in corpus are naturally grouped by query (60k MS MARCO + 15k BEIR) — shuffle at QUERY level!
    uniq_qg = np.unique(qgroups_q)
    rng_q = np.random.default_rng(101)
    shuf_qg = rng_q.permutation(uniq_qg)
    # Build map qg -> indices
    order_by_qg = np.argsort(qgroups_q, kind="mergesort")
    qg_sorted = qgroups_q[order_by_qg]
    starts = np.searchsorted(qg_sorted, shuf_qg, side="left")
    ends = np.searchsorted(qg_sorted, shuf_qg, side="right")
    query_groups_burst: list[np.ndarray] = []
    total_q_pairs = 0
    for s_i, e_i in zip(starts, ends):
        idxs = order_by_qg[s_i:e_i]
        if len(idxs) == 0:
            continue
        query_groups_burst.append(idxs)
        total_q_pairs += len(idxs)
        if total_q_pairs >= N_BURST:
            break

    # C1. PyTorch MPS FP16 FIFO (4,800 pairs at B=32)
    t_qw = build_torch_model("qwen3_reranker", "mps", torch.float16)
    for k in range(2):
        arr, _, lp, _ = slice_padded(sc_q["full_flat"], sc_q["full_offsets"], fifo_order[k * B : (k + 1) * B], 151643)
        _ = torch_score_batch(t_qw, "qwen3_reranker",
                              torch.from_numpy(arr.astype(np.int64)).to("mps"), None,
                              torch.from_numpy(lp.astype(np.int64)).to("mps"))
    torch.mps.synchronize()
    run_n_q = 4800
    b_times, wastes = [], []
    t_start = time.perf_counter()
    for i in range(0, run_n_q, B):
        idx = fifo_order[i : min(run_n_q, i + B)]
        arr, _, lp, w = slice_padded(sc_q["full_flat"], sc_q["full_offsets"], idx, 151643)
        wastes.append(w)
        t0 = time.perf_counter()
        _ = torch_score_batch(t_qw, "qwen3_reranker",
                              torch.from_numpy(arr.astype(np.int64)).to("mps"), None,
                              torch.from_numpy(lp.astype(np.int64)).to("mps"))
        torch.mps.synchronize()
        b_times.append((time.perf_counter() - t0) * 1e3)
    elapsed = time.perf_counter() - t_start
    rps = run_n_q / elapsed
    res["configs"]["qwen3_torch_mps_fifo"] = {
        "model": "qwen3_reranker",
        "measured_requests": run_n_q,
        "elapsed_sec": round(elapsed, 2),
        "drain_50k_sec": round(N_BURST / rps, 2),
        "throughput_rps": round(rps, 1),
        "pad_waste_pct": round(float(np.mean(wastes)), 1),
        "batch_ms": stats_ms(b_times),
    }
    print(f"  qwen3_torch_mps_fifo: {rps:.1f} req/s | 50k drain={N_BURST/rps:.1f}s | pad_waste={np.mean(wastes):.1f}%", flush=True)
    del t_qw
    cleanup()

    # C2 & C3: C++ Metal 4 FP16 Ragged vs Shared Query-Prefix KV
    eng_q = CppReranker("qwen3", WEIGHTS_DIR / "qwen3_reranker_fp16.bin", max_seq=512, max_tokens=20480, max_batch=64)
    for k in range(3):
        fb, cub = slice_ragged(sc_q["full_flat"], sc_q["full_offsets"], fifo_order[k * B : (k + 1) * B])
        _ = eng_q.forward_batch_scores(fb, cub)

    run_n_qr = 12800
    b_times = []
    t_start = time.perf_counter()
    for i in range(0, run_n_qr, B):
        idx = fifo_order[i : min(run_n_qr, i + B)]
        fb, cub = slice_ragged(sc_q["full_flat"], sc_q["full_offsets"], idx)
        t0 = time.perf_counter()
        _ = eng_q.forward_batch_scores(fb, cub)
        b_times.append((time.perf_counter() - t0) * 1e3)
    elapsed = time.perf_counter() - t_start
    rps = run_n_qr / elapsed
    res["configs"]["qwen3_cpp_metal_ragged"] = {
        "model": "qwen3_reranker",
        "measured_requests": run_n_qr,
        "elapsed_sec": round(elapsed, 2),
        "drain_50k_sec": round(N_BURST / rps, 2),
        "throughput_rps": round(rps, 1),
        "pad_waste_pct": 0.0,
        "batch_ms": stats_ms(b_times),
    }
    print(f"  qwen3_cpp_metal_ragged: {rps:.1f} req/s | 50k drain={N_BURST/rps:.1f}s", flush=True)

    # Shared Query-Prefix KV over query-grouped burst (12,800+ pairs across real queries)
    q_times = []
    done_pairs = 0
    t_start = time.perf_counter()
    for idxs in query_groups_burst:
        qidx = int(sc_q["pair_qidx"][idxs[0]])
        p_ids = sc_q["pref_flat"][sc_q["pref_offsets"][qidx] : sc_q["pref_offsets"][qidx + 1]]
        sf, scu = slice_ragged(sc_q["suf_flat"], sc_q["suf_offsets"], idxs)
        t0 = time.perf_counter()
        _ = eng_q.forward_batch_prefix_scores(p_ids, sf, scu)
        q_times.append((time.perf_counter() - t0) * 1e3)
        done_pairs += len(idxs)
        if done_pairs >= 12800:
            break
    elapsed = time.perf_counter() - t_start
    rps = done_pairs / elapsed
    res["configs"]["qwen3_cpp_metal_prefix"] = {
        "model": "qwen3_reranker",
        "measured_requests": done_pairs,
        "elapsed_sec": round(elapsed, 2),
        "drain_50k_sec": round(N_BURST / rps, 2),
        "throughput_rps": round(rps, 1),
        "avg_docs_per_query": round(done_pairs / len(q_times), 2),
        "query_ms": stats_ms(q_times),
    }
    print(f"  qwen3_cpp_metal_prefix: {rps:.1f} req/s | 50k drain={N_BURST/rps:.1f}s (avg {done_pairs/len(q_times):.1f} docs/query)", flush=True)

    # --- D. 2-Stage Search/RAG Cascade Burst (full 50,000 pairs: gte_modernbert -> top-3 escalated to qwen3_prefix!) ---
    print("\n--- 2-Stage Search/RAG Cascade Burst (full 50,000 pairs: GTE -> top-3 Qwen3 prefix) ---", flush=True)
    eng_g = CppReranker("modernbert", WEIGHTS_DIR / "gte_modernbert_fp16.bin", max_seq=512, max_tokens=20480, max_batch=64)
    # Warmup
    fb, cub = slice_ragged(flat_g, offs_g, query_groups_burst[0])
    _ = eng_g.forward_batch_scores(fb, cub)

    # Batch stage-1 GTE across multiple queries up to B=32 for high GPU occupancy, then escalate top-3 per query to Qwen3 prefix!
    done_pairs = 0
    esc_pairs = 0
    t_start = time.perf_counter()
    # Stage 1 + Stage 2 interleaved per 4-query micro-batch (~36 pairs -> B~32 for GTE, then top-3 per query into Qwen3 prefix)
    q_buf: list[np.ndarray] = []
    q_buf_len = 0
    for gi, idxs in enumerate(query_groups_burst):
        q_buf.append(idxs)
        q_buf_len += len(idxs)
        if q_buf_len >= B or gi == len(query_groups_burst) - 1:
            all_idx = np.concatenate(q_buf)
            fg, cg = slice_ragged(flat_g, offs_g, all_idx)
            s1_all = eng_g.forward_batch_scores(fg, cg)
            pos = 0
            for q_idxs in q_buf:
                n_q = len(q_idxs)
                s1 = s1_all[pos : pos + n_q]
                pos += n_q
                k_eff = min(3, n_q)
                top_global = q_idxs[np.argsort(-s1)[:k_eff]]
                qidx = int(sc_q["pair_qidx"][top_global[0]])
                p_ids = sc_q["pref_flat"][sc_q["pref_offsets"][qidx] : sc_q["pref_offsets"][qidx + 1]]
                sf, scu = slice_ragged(sc_q["suf_flat"], sc_q["suf_offsets"], top_global)
                _ = eng_q.forward_batch_prefix_scores(p_ids, sf, scu)
                esc_pairs += k_eff
            done_pairs += len(all_idx)
            q_buf.clear()
            q_buf_len = 0
            if done_pairs >= N_BURST:
                break
    elapsed = time.perf_counter() - t_start
    rps = done_pairs / elapsed
    res["configs"]["cascade_gte_to_qwen3_prefix"] = {
        "model": "gte_modernbert + qwen3_reranker (top-3 prefix)",
        "measured_requests": done_pairs,
        "escalated_pairs": esc_pairs,
        "escalation_pct": round(100.0 * esc_pairs / done_pairs, 1),
        "elapsed_sec": round(elapsed, 2),
        "drain_50k_sec": round(N_BURST / rps, 2),
        "throughput_rps": round(rps, 1),
    }
    print(
        f"  cascade_gte_to_qwen3_prefix: {rps:.1f} req/s | 50k drain={N_BURST/rps:.1f}s "
        f"({100.0*esc_pairs/done_pairs:.1f}% escalated)",
        flush=True,
    )
    eng_g.close()
    eng_q.close()
    cleanup()

    (OUT_DIR / "scenario3.json").write_text(json.dumps(res, indent=2))
    return res


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()
    s1 = run_scenario_1()
    s2 = run_scenario_2()
    s3 = run_scenario_3()
    combined = {
        "hardware": "Apple M5 Pro (20-core GPU, Metal 4 MPP, 48 GB unified memory)",
        "scenario1": s1,
        "scenario2": s2,
        "scenario3": s3,
        "total_bench_sec": round(time.perf_counter() - t_all, 1),
    }
    (OUT_DIR / "scenarios_1_2_3.json").write_text(json.dumps(combined, indent=2))
    print(f"\nALL SCENARIOS 1-3 COMPLETED in {combined['total_bench_sec']}s -> {OUT_DIR}/scenarios_1_2_3.json", flush=True)


if __name__ == "__main__":
    main()
