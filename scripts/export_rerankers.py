"""Export the 3 open-weights RAG/Search rerankers (FP16 & INT8) to INFOPT01 bundles."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.weight_io import quantize_int8_per_row, save_infopt_bundle

WEIGHTS_DIR = ROOT / "weights_rerank"


def pad_out_to_2(w: np.ndarray, b: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray | None]:
    """Pad [1, H] classifier head to [2, H] (row 1 = 0) so standard 2-output kernels work cleanly."""
    if w.shape[0] == 1:
        w = np.concatenate([w, np.zeros_like(w)], axis=0)
        if b is not None:
            b = np.concatenate([b, np.zeros_like(b)], axis=0)
    return w, b


def export_gte_modernbert(quant: str = "fp16", force: bool = False) -> Path:
    repo_id = "Alibaba-NLP/gte-reranker-modernbert-base"
    out_path = WEIGHTS_DIR / f"gte_modernbert_{quant}.bin"
    if out_path.exists() and not force:
        return out_path

    cfg = AutoConfig.from_pretrained(repo_id, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(repo_id, dtype=torch.float32, local_files_only=True)
    sd = model.state_dict()

    rope_params = getattr(cfg, "rope_parameters", None) or {}
    full_theta = float(rope_params.get("full_attention", {}).get("rope_theta", getattr(cfg, "global_rope_theta", 160000.0) or 160000.0))
    local_theta = float(rope_params.get("sliding_attention", {}).get("rope_theta", getattr(cfg, "local_rope_theta", 10000.0) or 10000.0))
    layer_types = getattr(cfg, "layer_types", None)
    if layer_types is None:
        every_n = int(getattr(cfg, "global_attn_every_n_layers", 3))
        layer_types = ["full_attention" if (i % every_n == 0) else "sliding_attention" for i in range(cfg.num_hidden_layers)]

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

    def add_linear(dst: str, w_np: np.ndarray, allow_q: bool) -> None:
        if quant == "int8" and allow_q:
            q, s = quantize_int8_per_row(w_np)
            tensors[f"{dst}.q"] = q
            tensors[f"{dst}.s"] = s
        else:
            tensors[dst] = w_np.astype(np.float16)

    tensors["emb.weight"] = sd["model.embeddings.tok_embeddings.weight"].cpu().numpy().astype(np.float16)
    tensors["emb.norm"] = sd["model.embeddings.norm.weight"].cpu().numpy().astype(np.float16)
    for i in range(cfg.num_hidden_layers):
        p = f"model.layers.{i}"
        if f"{p}.attn_norm.weight" in sd:
            tensors[f"l{i}.attn_norm"] = sd[f"{p}.attn_norm.weight"].cpu().numpy().astype(np.float16)
        add_linear(f"l{i}.wqkv", sd[f"{p}.attn.Wqkv.weight"].cpu().numpy(), True)
        add_linear(f"l{i}.wo", sd[f"{p}.attn.Wo.weight"].cpu().numpy(), True)
        tensors[f"l{i}.mlp_norm"] = sd[f"{p}.mlp_norm.weight"].cpu().numpy().astype(np.float16)
        add_linear(f"l{i}.wi", sd[f"{p}.mlp.Wi.weight"].cpu().numpy(), True)
        add_linear(f"l{i}.w_mlp_o", sd[f"{p}.mlp.Wo.weight"].cpu().numpy(), True)

    tensors["final_norm"] = sd["model.final_norm.weight"].cpu().numpy().astype(np.float16)
    add_linear("head.dense", sd["head.dense.weight"].cpu().numpy(), False)
    tensors["head.norm"] = sd["head.norm.weight"].cpu().numpy().astype(np.float16)
    cls_w, cls_b = pad_out_to_2(sd["classifier.weight"].cpu().numpy(), sd["classifier.bias"].cpu().numpy())
    add_linear("classifier.weight", cls_w, False)
    tensors["classifier.bias"] = cls_b.astype(np.float16)

    save_infopt_bundle(out_path, meta, tensors)
    print(f"Exported {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")
    return out_path


def export_bge_m3(quant: str = "fp16", max_seq: int = 512, force: bool = False) -> Path:
    repo_id = "BAAI/bge-reranker-v2-m3"
    out_path = WEIGHTS_DIR / f"bge_m3_{quant}.bin"
    if out_path.exists() and not force:
        return out_path

    cfg = AutoConfig.from_pretrained(repo_id, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(repo_id, dtype=torch.float32, local_files_only=True)
    sd = model.state_dict()

    meta = {
        "arch": "xlmr",
        "quant": quant,
        "hidden_size": int(cfg.hidden_size),
        "intermediate_size": int(cfg.intermediate_size),
        "num_hidden_layers": int(cfg.num_hidden_layers),
        "num_attention_heads": int(cfg.num_attention_heads),
        "head_dim": int(cfg.hidden_size // cfg.num_attention_heads),
        "vocab_size": int(cfg.vocab_size),
        "norm_eps": float(cfg.layer_norm_eps),
        "num_labels": int(cfg.num_labels),
    }

    tensors: dict[str, np.ndarray] = {}

    def add_linear(dst: str, w_np: np.ndarray, allow_q: bool) -> None:
        if quant == "int8" and allow_q:
            q, s = quantize_int8_per_row(w_np)
            tensors[f"{dst}.q"] = q
            tensors[f"{dst}.s"] = s
        else:
            tensors[dst] = w_np.astype(np.float16)

    # Bake RoBERTa/XLM-R position offset (pad_token_id + 1 = 2) + token_type_embeddings[0]!
    pad_off = int(cfg.pad_token_id) + 1
    pos_w = sd["roberta.embeddings.position_embeddings.weight"].cpu().numpy()
    tt_w = sd["roberta.embeddings.token_type_embeddings.weight"].cpu().numpy()[0]
    pos_baked = (pos_w[pad_off : pad_off + max_seq] + tt_w[None, :]).astype(np.float16)

    tensors["emb.weight"] = sd["roberta.embeddings.word_embeddings.weight"].cpu().numpy().astype(np.float16)
    tensors["emb.pos_baked"] = pos_baked
    tensors["emb.ln_w"] = sd["roberta.embeddings.LayerNorm.weight"].cpu().numpy().astype(np.float16)
    tensors["emb.ln_b"] = sd["roberta.embeddings.LayerNorm.bias"].cpu().numpy().astype(np.float16)

    L = int(cfg.num_hidden_layers)
    for i in range(L):
        p = f"roberta.encoder.layer.{i}"
        wq = sd[f"{p}.attention.self.query.weight"].cpu().numpy()
        bq = sd[f"{p}.attention.self.query.bias"].cpu().numpy()
        wk = sd[f"{p}.attention.self.key.weight"].cpu().numpy()
        bk = sd[f"{p}.attention.self.key.bias"].cpu().numpy()
        wv = sd[f"{p}.attention.self.value.weight"].cpu().numpy()
        bv = sd[f"{p}.attention.self.value.bias"].cpu().numpy()

        if i < L - 1:
            add_linear(f"l{i}.wqkv", np.concatenate([wq, wk, wv], axis=0), True)
            tensors[f"l{i}.bqkv"] = np.concatenate([bq, bk, bv], axis=0).astype(np.float16)
        else:
            # Layer 23: separate wq (for [CLS] only) and wkv (for all tokens)
            add_linear(f"l{i}.wq", wq, True)
            tensors[f"l{i}.bq"] = bq.astype(np.float16)
            add_linear(f"l{i}.wkv", np.concatenate([wk, wv], axis=0), True)
            tensors[f"l{i}.bkv"] = np.concatenate([bk, bv], axis=0).astype(np.float16)

        add_linear(f"l{i}.wo", sd[f"{p}.attention.output.dense.weight"].cpu().numpy(), True)
        tensors[f"l{i}.bo"] = sd[f"{p}.attention.output.dense.bias"].cpu().numpy().astype(np.float16)
        tensors[f"l{i}.aln_w"] = sd[f"{p}.attention.output.LayerNorm.weight"].cpu().numpy().astype(np.float16)
        tensors[f"l{i}.aln_b"] = sd[f"{p}.attention.output.LayerNorm.bias"].cpu().numpy().astype(np.float16)

        add_linear(f"l{i}.wi", sd[f"{p}.intermediate.dense.weight"].cpu().numpy(), True)
        tensors[f"l{i}.bi"] = sd[f"{p}.intermediate.dense.bias"].cpu().numpy().astype(np.float16)
        add_linear(f"l{i}.wf", sd[f"{p}.output.dense.weight"].cpu().numpy(), True)
        tensors[f"l{i}.bf"] = sd[f"{p}.output.dense.bias"].cpu().numpy().astype(np.float16)
        tensors[f"l{i}.fln_w"] = sd[f"{p}.output.LayerNorm.weight"].cpu().numpy().astype(np.float16)
        tensors[f"l{i}.fln_b"] = sd[f"{p}.output.LayerNorm.bias"].cpu().numpy().astype(np.float16)

    add_linear("head.dense", sd["classifier.dense.weight"].cpu().numpy(), False)
    tensors["head.dense_b"] = sd["classifier.dense.bias"].cpu().numpy().astype(np.float16)
    out_w, out_b = pad_out_to_2(sd["classifier.out_proj.weight"].cpu().numpy(), sd["classifier.out_proj.bias"].cpu().numpy())
    add_linear("head.out", out_w, False)
    tensors["head.out_b"] = out_b.astype(np.float16)

    save_infopt_bundle(out_path, meta, tensors)
    print(f"Exported {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")
    return out_path


def export_qwen3_reranker(quant: str = "fp16", force: bool = False) -> Path:
    repo_id = "Qwen/Qwen3-Reranker-0.6B"
    out_path = WEIGHTS_DIR / f"qwen3_reranker_{quant}.bin"
    if out_path.exists() and not force:
        return out_path

    cfg = AutoConfig.from_pretrained(repo_id, local_files_only=True)
    tok = AutoTokenizer.from_pretrained(repo_id, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(repo_id, dtype=torch.float32, local_files_only=True)
    sd = model.state_dict()

    yes_id = int(tok.convert_tokens_to_ids("yes"))
    no_id = int(tok.convert_tokens_to_ids("no"))
    rope_params = getattr(cfg, "rope_parameters", None) or {}
    rope_theta = float(rope_params.get("rope_theta", getattr(cfg, "rope_theta", 1000000.0) or 1000000.0))

    meta = {
        "arch": "qwen3_reranker",
        "quant": quant,
        "hidden_size": int(cfg.hidden_size),
        "intermediate_size": int(cfg.intermediate_size),
        "num_hidden_layers": int(cfg.num_hidden_layers),
        "num_attention_heads": int(cfg.num_attention_heads),
        "num_key_value_heads": int(cfg.num_key_value_heads),
        "head_dim": int(cfg.head_dim),
        "vocab_size": int(cfg.vocab_size),
        "rope_theta": rope_theta,
        "rms_eps": float(cfg.rms_norm_eps),
        "no_token_id": no_id,
        "yes_token_id": yes_id,
    }

    tensors: dict[str, np.ndarray] = {}

    def add_linear(dst: str, w_np: np.ndarray, allow_q: bool) -> None:
        if quant == "int8" and allow_q:
            q, s = quantize_int8_per_row(w_np)
            tensors[f"{dst}.q"] = q
            tensors[f"{dst}.s"] = s
        else:
            tensors[dst] = w_np.astype(np.float16)

    emb_w = sd["model.embed_tokens.weight"].cpu().numpy()
    tensors["emb.weight"] = emb_w.astype(np.float16)

    L = int(cfg.num_hidden_layers)
    for i in range(L):
        p = f"model.layers.{i}"
        tensors[f"l{i}.in_norm"] = sd[f"{p}.input_layernorm.weight"].cpu().numpy().astype(np.float16)
        wq = sd[f"{p}.self_attn.q_proj.weight"].cpu().numpy()
        wk = sd[f"{p}.self_attn.k_proj.weight"].cpu().numpy()
        wv = sd[f"{p}.self_attn.v_proj.weight"].cpu().numpy()
        if i < L - 1:
            add_linear(f"l{i}.wqkv", np.concatenate([wq, wk, wv], axis=0), True)
        else:
            add_linear(f"l{i}.wq", wq, True)
            add_linear(f"l{i}.wkv", np.concatenate([wk, wv], axis=0), True)
        tensors[f"l{i}.q_norm"] = sd[f"{p}.self_attn.q_norm.weight"].cpu().numpy().astype(np.float16)
        tensors[f"l{i}.k_norm"] = sd[f"{p}.self_attn.k_norm.weight"].cpu().numpy().astype(np.float16)
        add_linear(f"l{i}.wo", sd[f"{p}.self_attn.o_proj.weight"].cpu().numpy(), True)

        tensors[f"l{i}.post_norm"] = sd[f"{p}.post_attention_layernorm.weight"].cpu().numpy().astype(np.float16)
        wg = sd[f"{p}.mlp.gate_proj.weight"].cpu().numpy()
        wu = sd[f"{p}.mlp.up_proj.weight"].cpu().numpy()
        add_linear(f"l{i}.w_gu", np.concatenate([wg, wu], axis=0), True)
        add_linear(f"l{i}.w_down", sd[f"{p}.mlp.down_proj.weight"].cpu().numpy(), True)

    tensors["final_norm"] = sd["model.norm.weight"].cpu().numpy().astype(np.float16)

    # Task-specific win: prune lm_head from [151669, 1024] (310 MB) -> [2, 1024] (4 KB)!
    lm_w = sd["lm_head.weight"].cpu().numpy() if "lm_head.weight" in sd else emb_w
    lm_2 = np.stack([lm_w[no_id], lm_w[yes_id]], axis=0)
    add_linear("lm_head_2", lm_2, False)

    save_infopt_bundle(out_path, meta, tensors)
    print(f"Exported {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)  [no_id={no_id}, yes_id={yes_id}]")
    return out_path


def main() -> None:
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    for q in ("fp16", "int8"):
        export_gte_modernbert(q, force=True)
        export_bge_m3(q, force=True)
        export_qwen3_reranker(q, force=True)


if __name__ == "__main__":
    main()
