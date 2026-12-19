"""Export ModernBERT HF checkpoints to INFOPT01 binary bundles (FP16 and INT8 weight-only)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForSequenceClassification

from benchmarks.models import MODELS, ModelSpec
from scripts.weight_io import quantize_int8_per_row, save_infopt_bundle


def export_modernbert(spec: ModelSpec, quant: str = "fp16", force: bool = False) -> Path:
    out_path = Path(f"weights/{spec.key}_{quant}.bin")
    if out_path.exists() and not force:
        return out_path

    cfg = AutoConfig.from_pretrained(spec.repo_id, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        spec.repo_id, dtype=torch.float32, local_files_only=True
    )
    sd = model.state_dict()

    rope_params = getattr(cfg, "rope_parameters", None) or {}
    full_theta = float(
        rope_params.get("full_attention", {}).get("rope_theta", getattr(cfg, "global_rope_theta", 160000.0) or 160000.0)
    )
    local_theta = float(
        rope_params.get("sliding_attention", {}).get("rope_theta", getattr(cfg, "local_rope_theta", 10000.0) or 10000.0)
    )

    layer_types = getattr(cfg, "layer_types", None)
    if layer_types is None:
        every_n = int(getattr(cfg, "global_attn_every_n_layers", 3))
        layer_types = [
            "full_attention" if (i % every_n == 0) else "sliding_attention"
            for i in range(cfg.num_hidden_layers)
        ]

    meta = {
        "arch": "modernbert",
        "quant": quant,
        "hidden_size": int(cfg.hidden_size),
        "intermediate_size": int(cfg.intermediate_size),
        "num_hidden_layers": int(cfg.num_hidden_layers),
        "num_attention_heads": int(cfg.num_attention_heads),
        "head_dim": int(cfg.hidden_size // cfg.num_attention_heads),
        "vocab_size": int(cfg.vocab_size),
        "sliding_window": int(getattr(cfg, "sliding_window", getattr(cfg, "local_attention", 128) // 2)),
        "full_rope_theta": full_theta,
        "local_rope_theta": local_theta,
        "norm_eps": float(cfg.norm_eps),
        "classifier_pooling": str(getattr(cfg, "classifier_pooling", "mean")),
        "num_labels": int(cfg.num_labels),
        "is_sliding": [1 if lt == "sliding_attention" else 0 for lt in layer_types],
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

    # Embeddings (always FP16 for fast indexed gather; only S rows are ever read)
    tensors["emb.weight"] = sd["model.embeddings.tok_embeddings.weight"].cpu().numpy().astype(np.float16)
    tensors["emb.norm"] = sd["model.embeddings.norm.weight"].cpu().numpy().astype(np.float16)

    for i in range(cfg.num_hidden_layers):
        p = f"model.layers.{i}"
        if f"{p}.attn_norm.weight" in sd:
            tensors[f"l{i}.attn_norm"] = sd[f"{p}.attn_norm.weight"].cpu().numpy().astype(np.float16)
        add_linear(f"l{i}.wqkv", sd[f"{p}.attn.Wqkv.weight"], True)
        add_linear(f"l{i}.wo", sd[f"{p}.attn.Wo.weight"], True)
        tensors[f"l{i}.mlp_norm"] = sd[f"{p}.mlp_norm.weight"].cpu().numpy().astype(np.float16)
        add_linear(f"l{i}.wi", sd[f"{p}.mlp.Wi.weight"], True)
        add_linear(f"l{i}.w_mlp_o", sd[f"{p}.mlp.Wo.weight"], True)

    tensors["final_norm"] = sd["model.final_norm.weight"].cpu().numpy().astype(np.float16)
    # Keep tiny classifier head in FP16 for exact logits
    add_linear("head.dense", sd["head.dense.weight"], False)
    tensors["head.norm"] = sd["head.norm.weight"].cpu().numpy().astype(np.float16)
    add_linear("classifier.weight", sd["classifier.weight"], False)
    tensors["classifier.bias"] = sd["classifier.bias"].cpu().numpy().astype(np.float16)

    save_infopt_bundle(out_path, meta, tensors)
    print(f"Exported {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")
    return out_path


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Export a ModernBERT HF checkpoint to INFOPT01 format.")
    parser.add_argument("--key", default="gte_modernbert")
    parser.add_argument("--repo-id", default="Alibaba-NLP/gte-reranker-modernbert-base")
    parser.add_argument("--quant", choices=["fp16", "int8", "both"], default="both")
    args = parser.parse_args()
    spec = ModelSpec(key=args.key, repo_id=args.repo_id, arch="modernbert")
    quants = ("fp16", "int8") if args.quant == "both" else (args.quant,)
    for q in quants:
        export_modernbert(spec, quant=q, force=True)
