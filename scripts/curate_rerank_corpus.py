"""Curate public MS MARCO + BEIR search/RAG reranking eval & 75k scale corpus."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer

OUT_DIR = Path(__file__).resolve().parents[1] / "data" / "rerank_corpus"
GTE_ID = "Alibaba-NLP/gte-reranker-modernbert-base"
BGE_ID = "BAAI/bge-reranker-v2-m3"
QWEN_ID = "Qwen/Qwen3-Reranker-0.6B"

# Official Qwen3-Reranker instruction + chat template (exact from Qwen3-Reranker-0.6B model card)
QWEN_PREFIX_HEAD = (
    "<|im_start|>system\n"
    "Judge whether the Document meets the requirements based on the Query and the Instruct provided. "
    "Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n"
    "<|im_start|>user\n"
    "<Instruct>: Given a web search query, retrieve relevant passages that answer the query\n"
    "<Query>: "
)
QWEN_MID = "\n<Document>: "
QWEN_SUFFIX_TAIL = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def clean(s: str | None) -> str:
    return " ".join(str(s or "").strip().split())


def pack_pairs_encoder(tok, queries: list[str], passages: list[str], max_len: int = 512) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    flat_chunks: list[np.ndarray] = []
    lens: list[int] = []
    chunk = 4096
    for i in range(0, len(queries), chunk):
        enc = tok(
            queries[i : i + chunk],
            passages[i : i + chunk],
            truncation=True,
            max_length=max_len,
            padding=False,
            return_attention_mask=False,
        )
        for ids in enc["input_ids"]:
            arr = np.asarray(ids, dtype=np.int32)
            flat_chunks.append(arr)
            lens.append(len(arr))
    flat_ids = np.concatenate(flat_chunks).astype(np.int32)
    lens_arr = np.asarray(lens, dtype=np.int32)
    offsets = np.zeros(len(lens) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(lens_arr, dtype=np.int64)
    return flat_ids, offsets, lens_arr


def pack_pairs_qwen3(tok, queries: list[str], passages: list[str], max_len: int = 512):
    """Tokenize Qwen3-Reranker pairs into BOTH full sequences AND exact (prefix_ids, suffix_ids) splits!"""
    head_ids = tok.encode(QWEN_PREFIX_HEAD, add_special_tokens=False)
    mid_ids = tok.encode(QWEN_MID, add_special_tokens=False)
    tail_ids = tok.encode(QWEN_SUFFIX_TAIL, add_special_tokens=False)

    # Deduplicate query prefixes so we encode each unique query once
    uniq_q_map: dict[str, int] = {}
    q_pref_list: list[np.ndarray] = []
    q_ids_for_pair: list[int] = []
    for q in queries:
        qid = uniq_q_map.get(q)
        if qid is None:
            qid = len(q_pref_list)
            uniq_q_map[q] = qid
            q_toks = tok.encode(q, add_special_tokens=False)[:96]
            q_pref_list.append(np.asarray(head_ids + q_toks + mid_ids, dtype=np.int32))
        q_ids_for_pair.append(qid)

    # Batch-tokenize all passages
    doc_toks_all: list[list[int]] = []
    chunk = 4096
    for i in range(0, len(passages), chunk):
        enc = tok(passages[i : i + chunk], add_special_tokens=False, truncation=True, max_length=max_len)
        doc_toks_all.extend(enc["input_ids"])

    full_chunks: list[np.ndarray] = []
    full_lens: list[int] = []
    suf_chunks: list[np.ndarray] = []
    suf_lens: list[int] = []

    tail_arr = np.asarray(tail_ids, dtype=np.int32)
    tail_len = len(tail_arr)
    for qid, dtoks in zip(q_ids_for_pair, doc_toks_all):
        pref = q_pref_list[qid]
        max_doc = max(4, max_len - len(pref) - tail_len)
        d_arr = np.asarray(dtoks[:max_doc], dtype=np.int32)
        suf = np.concatenate([d_arr, tail_arr])
        full = np.concatenate([pref, suf])
        suf_chunks.append(suf)
        suf_lens.append(len(suf))
        full_chunks.append(full)
        full_lens.append(len(full))

    pref_flat = np.concatenate(q_pref_list).astype(np.int32)
    pref_lens = np.asarray([len(x) for x in q_pref_list], dtype=np.int32)
    pref_offs = np.zeros(len(pref_lens) + 1, dtype=np.int64)
    pref_offs[1:] = np.cumsum(pref_lens, dtype=np.int64)

    suf_flat = np.concatenate(suf_chunks).astype(np.int32)
    suf_lens_arr = np.asarray(suf_lens, dtype=np.int32)
    suf_offs = np.zeros(len(suf_lens) + 1, dtype=np.int64)
    suf_offs[1:] = np.cumsum(suf_lens_arr, dtype=np.int64)

    full_flat = np.concatenate(full_chunks).astype(np.int32)
    full_lens_arr = np.asarray(full_lens, dtype=np.int32)
    full_offs = np.zeros(len(full_lens) + 1, dtype=np.int64)
    full_offs[1:] = np.cumsum(full_lens_arr, dtype=np.int64)

    return {
        "full_flat": full_flat,
        "full_offsets": full_offs,
        "full_lengths": full_lens_arr,
        "pref_flat": pref_flat,
        "pref_offsets": pref_offs,
        "pref_lengths": pref_lens,
        "suf_flat": suf_flat,
        "suf_offsets": suf_offs,
        "suf_lengths": suf_lens_arr,
        "pair_qidx": np.asarray(q_ids_for_pair, dtype=np.int32),
    }


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Ranking evaluation set: 200 queries from microsoft/ms_marco v1.1 validation (each has ~8-10 passages + is_selected)
    print("Loading microsoft/ms_marco v1.1 validation for NDCG@10 / MRR@10 eval...")
    val_ds = load_dataset("microsoft/ms_marco", "v1.1", split="validation")
    eval_queries: list[str] = []
    eval_passages: list[str] = []
    eval_labels: list[int] = []
    eval_qgroups: list[int] = []  # query group id for NDCG@10 / MRR@10!

    q_count = 0
    for row in val_ds:
        q = clean(row["query"])
        p_texts = row["passages"]["passage_text"]
        p_sel = row["passages"]["is_selected"]
        if not q or len(p_texts) < 4 or sum(p_sel) == 0 or sum(p_sel) == len(p_sel):
            continue
        for pt, sel in zip(p_texts, p_sel):
            pt_c = clean(pt)
            if not pt_c:
                continue
            eval_queries.append(q)
            eval_passages.append(pt_c)
            eval_labels.append(int(sel))
            eval_qgroups.append(q_count)
        q_count += 1
        if q_count >= 200:
            break
    print(f"Eval set: {q_count} MS MARCO queries, {len(eval_queries)} (query, passage) pairs, {sum(eval_labels)} positives")

    # 2. Large scale corpus (75,000 unique (query, passage) pairs grouped by query!)
    #    ~60,000 from MS MARCO v1.1 train + ~15,000 longer passages from BEIR (FiQA + SciFact + NFCorpus)
    print("Building 75,000-pair scale corpus (MS MARCO + BEIR FiQA/SciFact/NFCorpus)...")
    scale_queries: list[str] = []
    scale_passages: list[str] = []
    scale_qgroups: list[int] = []
    scale_hashes: list[int] = []
    seen: set[str] = set()
    cur_qg = 0

    # Add MS MARCO train queries (~7,500 queries * ~8 passages = ~60,000 pairs)
    tr_ds = load_dataset("microsoft/ms_marco", "v1.1", split="train", streaming=True)
    for row in tr_ds:
        q = clean(row["query"])
        p_texts = row["passages"]["passage_text"]
        if not q or len(p_texts) < 4:
            continue
        added_any = False
        for pt in p_texts:
            pt_c = clean(pt)
            if len(pt_c) < 12:
                continue
            key = f"{q}\t{pt_c}".lower()
            h = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
            h_hex = h.hex()
            if h_hex in seen:
                continue
            seen.add(h_hex)
            scale_queries.append(q)
            scale_passages.append(pt_c)
            scale_qgroups.append(cur_qg)
            scale_hashes.append(int.from_bytes(h, "little"))
            added_any = True
        if added_any:
            cur_qg += 1
        if len(scale_queries) >= 60000:
            break
    print(f"  After MS MARCO train: {len(scale_queries):,} pairs across {cur_qg:,} queries")

    # Add longer technical/financial/biomedical passages from BEIR (FiQA, SciFact, NFCorpus)
    rng = np.random.default_rng(42)
    for ds_name, target_n in [("mteb/fiqa", 9000), ("mteb/scifact", 3500), ("mteb/nfcorpus", 2500)]:
        try:
            q_ds = load_dataset(ds_name, "queries", split="queries")
            c_ds = load_dataset(ds_name, "corpus", split="corpus")
            q_list = [clean(r["text"]) for r in q_ds if clean(r["text"])]
            c_list = [clean((r.get("title", "") + " " + r.get("text", ""))) for r in c_ds if clean(r.get("text", ""))]
            rng.shuffle(q_list)
            rng.shuffle(c_list)
            added = 0
            # Group 16 passages per query for realistic RAG reranking bursts (long passages 100-512 tokens!)
            ci = 0
            for q in q_list:
                if added >= target_n:
                    break
                got = 0
                for _ in range(16):
                    if added >= target_n or len(scale_queries) >= 75000:
                        break
                    pt_c = c_list[ci % len(c_list)]
                    ci += 1
                    key = f"{q}\t{pt_c}".lower()
                    h = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
                    h_hex = h.hex()
                    if h_hex in seen:
                        continue
                    seen.add(h_hex)
                    scale_queries.append(q)
                    scale_passages.append(pt_c)
                    scale_qgroups.append(cur_qg)
                    scale_hashes.append(int.from_bytes(h, "little"))
                    added += 1
                    got += 1
                if got:
                    cur_qg += 1
            print(f"  After {ds_name}: {len(scale_queries):,} pairs (+{added:,})")
        except Exception as e:
            print(f"  Skipping {ds_name}: {e}")

    # Top up to exact 75,000 if needed from MS MARCO
    if len(scale_queries) < 75000:
        for row in load_dataset("microsoft/ms_marco", "v1.1", split="train", streaming=True):
            q = clean(row["query"])
            for pt in row["passages"]["passage_text"]:
                pt_c = clean(pt)
                if len(pt_c) < 12:
                    continue
                key = f"{q}\t{pt_c}".lower()
                h = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
                h_hex = h.hex()
                if h_hex in seen:
                    continue
                seen.add(h_hex)
                scale_queries.append(q)
                scale_passages.append(pt_c)
                scale_qgroups.append(cur_qg)
                scale_hashes.append(int.from_bytes(h, "little"))
                if len(scale_queries) >= 75000:
                    break
            cur_qg += 1
            if len(scale_queries) >= 75000:
                break

    meta = {
        "eval_queries": q_count,
        "eval_pairs": len(eval_queries),
        "eval_positives": int(sum(eval_labels)),
        "scale_pairs": len(scale_queries),
        "scale_unique_queries": cur_qg,
    }

    # Tokenize eval + scale for all 3 models
    for tag, mid in [("gte_modernbert", GTE_ID), ("bge_m3", BGE_ID)]:
        print(f"Tokenizing eval & 75k scale for {tag}...")
        tok = AutoTokenizer.from_pretrained(mid, local_files_only=True)
        ef, eo, el = pack_pairs_encoder(tok, eval_queries, eval_passages, 512)
        np.savez(OUT_DIR / f"eval_{tag}.npz", flat_ids=ef, offsets=eo, lengths=el,
                 labels=np.asarray(eval_labels, dtype=np.int8), qgroups=np.asarray(eval_qgroups, dtype=np.int32))
        sf, so, sl = pack_pairs_encoder(tok, scale_queries, scale_passages, 512)
        np.savez(OUT_DIR / f"scale_{tag}.npz", flat_ids=sf, offsets=so, lengths=sl,
                 qgroups=np.asarray(scale_qgroups, dtype=np.int32), hashes=np.asarray(scale_hashes, dtype=np.uint64))
        meta[f"scale_{tag}_tokens"] = {
            "total": int(len(sf)),
            "mean": round(float(sl.mean()), 2),
            "p50": round(float(np.median(sl)), 1),
            "p95": round(float(np.percentile(sl, 95)), 1),
            "max": int(sl.max()),
        }
        print(f"  {tag}: scale mean={sl.mean():.1f}, p50={np.median(sl):.0f}, p95={np.percentile(sl,95):.0f}, max={sl.max()}")

    print("Tokenizing eval & 75k scale for qwen3_reranker (full + prefix/suffix split)...")
    qtok = AutoTokenizer.from_pretrained(QWEN_ID, local_files_only=True)
    qe = pack_pairs_qwen3(qtok, eval_queries, eval_passages, 512)
    np.savez(OUT_DIR / "eval_qwen3.npz", **qe,
             labels=np.asarray(eval_labels, dtype=np.int8), qgroups=np.asarray(eval_qgroups, dtype=np.int32))
    qs = pack_pairs_qwen3(qtok, scale_queries, scale_passages, 512)
    np.savez(OUT_DIR / "scale_qwen3.npz", **qs,
             qgroups=np.asarray(scale_qgroups, dtype=np.int32), hashes=np.asarray(scale_hashes, dtype=np.uint64))
    fl, pl, sl = qs["full_lengths"], qs["pref_lengths"], qs["suf_lengths"]
    meta["scale_qwen3_tokens"] = {
        "full_mean": round(float(fl.mean()), 2),
        "full_p50": round(float(np.median(fl)), 1),
        "full_p95": round(float(np.percentile(fl, 95)), 1),
        "pref_mean": round(float(pl.mean()), 2),
        "suf_mean": round(float(sl.mean()), 2),
        "max": int(fl.max()),
    }
    print(f"  qwen3: full_mean={fl.mean():.1f} (pref_mean={pl.mean():.1f} + suf_mean={sl.mean():.1f}), p95={np.percentile(fl,95):.0f}")

    (OUT_DIR / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Curated reranking corpus in {time.perf_counter() - t0:.1f}s -> {OUT_DIR}")


if __name__ == "__main__":
    main()
