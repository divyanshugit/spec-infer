"""Export DeBERTa-v3 HF checkpoint to INFOPT01 binary bundle (FP16 and INT8 weight-only).

Precomputes static pos_K and pos_Q per layer (eliminating 24 x [512,768]@[768,768] GEMMs at inference!),
fuses Q/K/V projections into Wqkv, and precomputes the 1D log-bucket lookup table.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForSequenceClassification

from benchmarks.models import MODELS, ModelSpec
from scripts.weight_io import quantize_int8_per_row, save_infopt_bundle


def build_bucket_1d(max_pos: int = 512, bucket_size: int = 256) -> np.ndarray:
    """1D lookup table indexed by (q - k + (max_pos - 1)) -> bucket in [0, 2*bucket_size - 1]."""
    rel = np.arange(-(max_pos - 1), max_pos, dtype=np.int64)
    mid = bucket_size // 2
    sign = np.sign(rel)
    abs_pos = np.where((rel < mid) & (rel > -mid), mid - 1, np.abs(rel))
    log_pos = np.ceil(np.log(abs_pos / mid) / np.log((max_pos - 1) / mid) * (mid - 1)) + mid
    bucket = np.where(abs_pos <= mid, rel, log_pos * sign).astype(np.int64)
    idx = np.clip(bucket + bucket_size, 0, bucket_size * 2 - 1).astype(np.int32)
    return idx


def export_deberta(spec: ModelSpec, quant: str = "fp16", force: bool = False) -> Path:
    out_path = Path(f"weights/{spec.key}_{quant}.bin")
    if out_path.exists() and not force:
        return out_path

    cfg = AutoConfig.from_pretrained(spec.repo_id, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        spec.repo_id, dtype=torch.float32, local_files_only=True
    )
    sd = model.state_dict()

    H = int(cfg.hidden_size)
    I = int(cfg.intermediate_size)
    L = int(cfg.num_hidden_layers)
    nh = int(cfg.num_attention_heads)
    hd = H // nh
    eps = float(cfg.layer_norm_eps)
    max_pos = int(cfg.max_position_embeddings)
    bucket_size = int(cfg.position_buckets)

    meta = {
        "arch": "deberta_v2",
        "quant": quant,
        "hidden_size": H,
        "intermediate_size": I,
        "num_hidden_layers": L,
        "num_attention_heads": nh,
        "head_dim": hd,
        "vocab_size": int(cfg.vocab_size),
        "max_pos": max_pos,
        "position_buckets": bucket_size,
        "norm_eps": eps,
        "num_labels": int(cfg.num_labels),
    }

    tensors: dict[str, np.ndarray] = {}

    def add_linear(dst_name: str, w_tensor: torch.Tensor, quantize_this: bool) -> None:
        w_np = w_tensor.detach().cpu().numpy()
        if quant == "int8" and quantize_this:
            q, s = quantize_int8_per_row(w_np)
            tensors[f"{dst_name}.q"] = q
            tensors[f"{dst_name}.s"] = s
        else:
            tensors[dst_name] = w_np.astype(np.float16)

    # Embeddings
    tensors["emb.weight"] = sd["deberta.embeddings.word_embeddings.weight"].cpu().numpy().astype(np.float16)
    tensors["emb.ln_w"] = sd["deberta.embeddings.LayerNorm.weight"].cpu().numpy().astype(np.float16)
    tensors["emb.ln_b"] = sd["deberta.embeddings.LayerNorm.bias"].cpu().numpy().astype(np.float16)

    # 1D bucket table stored as INT32 (or uint16; we'll store uint16 as fp16-typed raw bytes? No, INT32 is supported natively or cast in Metal! Let's check—use INT32 in bucket_1d or update shader to uint16/int32!)
    # Store as INT32 (tiny 4KB buffer, cleanest!)
    tensors["bucket_1d"] = build_bucket_1d(max_pos, bucket_size).astype(np.int32)

    # Static normalized relative embeddings [512, H]
    rel_emb = sd["deberta.encoder.rel_embeddings.weight"]
    rel_ln_w = sd["deberta.encoder.LayerNorm.weight"]
    rel_ln_b = sd["deberta.encoder.LayerNorm.bias"]
    rel_emb_ln = F.layer_norm(rel_emb, (H,), rel_ln_w, rel_ln_b, eps=eps)  # [512, H]

    for i in range(L):
        p = f"deberta.encoder.layer.{i}"
        qw, qb = sd[f"{p}.attention.self.query_proj.weight"], sd[f"{p}.attention.self.query_proj.bias"]
        kw, kb = sd[f"{p}.attention.self.key_proj.weight"], sd[f"{p}.attention.self.key_proj.bias"]
        vw, vb = sd[f"{p}.attention.self.value_proj.weight"], sd[f"{p}.attention.self.value_proj.bias"]

        # Precompute static pos_Q and pos_K [nh, 512, hd] in FP32 -> FP16!
        pos_q = F.linear(rel_emb_ln, qw, qb).view(512, nh, hd).transpose(0, 1).contiguous()
        pos_k = F.linear(rel_emb_ln, kw, kb).view(512, nh, hd).transpose(0, 1).contiguous()
        tensors[f"l{i}.pos_q"] = pos_q.cpu().numpy().astype(np.float16)
        tensors[f"l{i}.pos_k"] = pos_k.cpu().numpy().astype(np.float16)

        if i < L - 1:
            # Fuse Q, K, V into single Wqkv [3H, H] + bqkv [3H]
            wqkv = torch.cat([qw, kw, vw], dim=0)
            bqkv = torch.cat([qb, kb, vb], dim=0)
            add_linear(f"l{i}.wqkv", wqkv, True)
            tensors[f"l{i}.bqkv"] = bqkv.cpu().numpy().astype(np.float16)
        else:
            # Final layer: separate Wq (for token 0 only!) and fused Wkv (for all S tokens!)
            add_linear(f"l{i}.wq", qw, True)
            tensors[f"l{i}.bq"] = qb.cpu().numpy().astype(np.float16)
            wkv = torch.cat([kw, vw], dim=0)
            bkv = torch.cat([kb, vb], dim=0)
            add_linear(f"l{i}.wkv", wkv, True)
            tensors[f"l{i}.bkv"] = bkv.cpu().numpy().astype(np.float16)

        add_linear(f"l{i}.wo", sd[f"{p}.attention.output.dense.weight"], True)
        tensors[f"l{i}.bo"] = sd[f"{p}.attention.output.dense.bias"].cpu().numpy().astype(np.float16)
        tensors[f"l{i}.aln_w"] = sd[f"{p}.attention.output.LayerNorm.weight"].cpu().numpy().astype(np.float16)
        tensors[f"l{i}.aln_b"] = sd[f"{p}.attention.output.LayerNorm.bias"].cpu().numpy().astype(np.float16)

        add_linear(f"l{i}.wi", sd[f"{p}.intermediate.dense.weight"], True)
        tensors[f"l{i}.bi"] = sd[f"{p}.intermediate.dense.bias"].cpu().numpy().astype(np.float16)
        add_linear(f"l{i}.wf", sd[f"{p}.output.dense.weight"], True)
        tensors[f"l{i}.bf"] = sd[f"{p}.output.dense.bias"].cpu().numpy().astype(np.float16)
        tensors[f"l{i}.fln_w"] = sd[f"{p}.output.LayerNorm.weight"].cpu().numpy().astype(np.float16)
        tensors[f"l{i}.fln_b"] = sd[f"{p}.output.LayerNorm.bias"].cpu().numpy().astype(np.float16)

    # Pooler + Classifier (tiny, keep FP16)
    add_linear("pool.w", sd["pooler.dense.weight"], False)
    tensors["pool.b"] = sd["pooler.dense.bias"].cpu().numpy().astype(np.float16)
    add_linear("cls.w", sd["classifier.weight"], False)
    tensors["cls.b"] = sd["classifier.bias"].cpu().numpy().astype(np.float16)

    save_infopt_bundle(out_path, meta, tensors)
    print(f"Exported {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")
    return out_path


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Export a DeBERTa-v3 HF checkpoint to INFOPT01 format.")
    parser.add_argument("--key", default="deberta_v3_base")
    parser.add_argument("--repo-id", default="cross-encoder/nli-deberta-v3-base")
    parser.add_argument("--quant", choices=["fp16", "int8", "both"], default="both")
    args = parser.parse_args()
    spec = ModelSpec(key=args.key, repo_id=args.repo_id, arch="deberta_v2")
    quants = ("fp16", "int8") if args.quant == "both" else (args.quant,)
    for q in quants:
        export_deberta(spec, quant=q, force=True)
