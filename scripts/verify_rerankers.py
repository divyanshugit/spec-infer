"""Verify numerical parity of all 3 Metal 4 rerankers (B=1, ragged varlen, and Qwen3 shared-prefix KV) vs PyTorch FP32."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.curate_rerank_corpus import QWEN_MID, QWEN_PREFIX_HEAD, QWEN_SUFFIX_TAIL
from scripts.rerank_lib import WEIGHTS_DIR, CppReranker

TEST_QUERY = "how does Apple Metal 4 tensor matrix multiplication work on Apple Silicon?"
TEST_DOCS = [
    "Metal 4 introduces Metal Performance Primitives (MPP) matmul2d executing directly on Apple GPU tensor cores with FP16 and BF16 inputs.",
    "To bake sourdough bread at home, feed your starter 12 hours before mixing flour, water, and salt.",
    "Apple Silicon unified memory lets CPU and GPU read the same zero-copy buffer without PCIe transfers, which helps memory-bandwidth-bound inference.",
    "The Eiffel Tower in Paris was completed in 1889 as the entrance arch for the World's Fair.",
    "Ragged variable-length FlashAttention eliminates padding waste when batching queries and passages of widely differing token counts, saving both FLOPs and DRAM reads across every layer of a transformer encoder or decoder.",
]


def verify_encoder(tag: str, arch: str, repo_id: str) -> None:
    print(f"\n=== Verifying {tag} ({repo_id}) ===")
    tok = AutoTokenizer.from_pretrained(repo_id, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(repo_id, dtype=torch.float32, local_files_only=True)
    model.eval()

    seqs = []
    ref_scores = []
    with torch.no_grad():
        for doc in TEST_DOCS:
            ids = tok(TEST_QUERY, doc, truncation=True, max_length=512)["input_ids"]
            seqs.append(np.asarray(ids, dtype=np.int32))
            inp = torch.tensor([ids], dtype=torch.long)
            out = model(input_ids=inp).logits[0, 0].item()
            ref_scores.append(out)
    ref = np.asarray(ref_scores, dtype=np.float32)

    flat = np.concatenate(seqs).astype(np.int32)
    cu = np.zeros(len(seqs) + 1, dtype=np.int32)
    cu[1:] = np.cumsum([len(s) for s in seqs])

    for quant in ("fp16", "int8"):
        eng = CppReranker(arch, WEIGHTS_DIR / f"{tag}_{quant}.bin", max_seq=512, max_tokens=4096, max_batch=16)
        s1 = np.asarray([eng.forward_score(s) for s in seqs], dtype=np.float32)
        sb = eng.forward_batch_scores(flat, cu)
        diff1 = np.max(np.abs(s1 - ref))
        diffb = np.max(np.abs(sb - ref))
        diff1b = np.max(np.abs(s1 - sb))
        print(f"  [{quant}] ref={np.round(ref, 3)}")
        print(f"  [{quant}] B=1={np.round(s1, 3)}  max_diff={diff1:.4f}")
        print(f"  [{quant}] B=5={np.round(sb, 3)}  max_diff={diffb:.4f}  (|B1-B5|={diff1b:.4f})")
        eng.close()


def verify_qwen3() -> None:
    repo_id = "Qwen/Qwen3-Reranker-0.6B"
    print(f"\n=== Verifying qwen3_reranker ({repo_id}) ===")
    tok = AutoTokenizer.from_pretrained(repo_id, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(repo_id, dtype=torch.float32, local_files_only=True)
    model.eval()
    no_id = tok.convert_tokens_to_ids("no")
    yes_id = tok.convert_tokens_to_ids("yes")

    pref_ids = np.asarray(
        tok.encode(QWEN_PREFIX_HEAD + TEST_QUERY + QWEN_MID, add_special_tokens=False),
        dtype=np.int32,
    )
    tail_ids = np.asarray(tok.encode(QWEN_SUFFIX_TAIL, add_special_tokens=False), dtype=np.int32)

    full_seqs = []
    suf_seqs = []
    ref_logits = []
    with torch.no_grad():
        for doc in TEST_DOCS:
            d_ids = np.asarray(tok.encode(doc, add_special_tokens=False), dtype=np.int32)
            suf = np.concatenate([d_ids, tail_ids])
            full = np.concatenate([pref_ids, suf])
            suf_seqs.append(suf)
            full_seqs.append(full)
            inp = torch.tensor([full.tolist()], dtype=torch.long)
            lg = model(input_ids=inp).logits[0, -1, [no_id, yes_id]].numpy()
            ref_logits.append(lg)
    ref_lg = np.asarray(ref_logits, dtype=np.float32)
    ref_sc = ref_lg[:, 1] - ref_lg[:, 0]

    full_flat = np.concatenate(full_seqs).astype(np.int32)
    full_cu = np.zeros(len(full_seqs) + 1, dtype=np.int32)
    full_cu[1:] = np.cumsum([len(s) for s in full_seqs])

    suf_flat = np.concatenate(suf_seqs).astype(np.int32)
    suf_cu = np.zeros(len(suf_seqs) + 1, dtype=np.int32)
    suf_cu[1:] = np.cumsum([len(s) for s in suf_seqs])

    for quant in ("fp16", "int8"):
        eng = CppReranker("qwen3", WEIGHTS_DIR / f"qwen3_reranker_{quant}.bin", max_seq=512, max_tokens=4096, max_batch=16)
        l1 = np.asarray([eng.forward_logits(s) for s in full_seqs], dtype=np.float32)
        lb = eng.forward_batch_logits(full_flat, full_cu)
        lp = eng.forward_batch_prefix_logits(pref_ids, suf_flat, suf_cu)

        s1 = l1[:, 1] - l1[:, 0]
        sb = lb[:, 1] - lb[:, 0]
        sp = lp[:, 1] - lp[:, 0]

        print(f"  [{quant}] ref_score={np.round(ref_sc, 3)}  (no/yes[0]={np.round(ref_lg[0], 3)})")
        print(f"  [{quant}] B=1      ={np.round(s1, 3)}  max_logit_diff={np.max(np.abs(l1 - ref_lg)):.4f}  score_diff={np.max(np.abs(s1 - ref_sc)):.4f}")
        print(f"  [{quant}] B=5 var  ={np.round(sb, 3)}  max_logit_diff={np.max(np.abs(lb - ref_lg)):.4f}  score_diff={np.max(np.abs(sb - ref_sc)):.4f}")
        print(f"  [{quant}] B=5 pref ={np.round(sp, 3)}  max_logit_diff={np.max(np.abs(lp - ref_lg)):.4f}  score_diff={np.max(np.abs(sp - ref_sc)):.4f}  (|pref-B1|={np.max(np.abs(lp - l1)):.4f})")
        eng.close()


if __name__ == "__main__":
    verify_encoder("gte_modernbert", "modernbert", "Alibaba-NLP/gte-reranker-modernbert-base")
    verify_encoder("bge_m3", "xlmr", "BAAI/bge-reranker-v2-m3")
    verify_qwen3()
