"""Official BEIR test-split reranking benchmark (SciFact, NFCorpus, FiQA): BM25 top-20 -> Metal 4 cross-encoder reranking.

Evaluates official BEIR test qrels (NDCG@10 & MRR@10) across:
  - First-stage BM25 (k1=0.9, b=0.4) top-20 retrieval over the full BEIR corpus
  - Alibaba-NLP/gte-reranker-modernbert-base  (cpp_metal FP16 & INT8)
  - BAAI/bge-reranker-v2-m3                   (cpp_metal FP16 & INT8)
  - Qwen/Qwen3-Reranker-0.6B                  (cpp_metal FP16 & INT8 with shared query-prefix KV across all 20 docs!)
  - 2-Stage Search/RAG Cascade                (gte_modernbert FP16 -> top-5 escalated to qwen3_reranker FP16 prefix KV)
  - Plus PyTorch MPS FP32 reference parity check on BEIR SciFact (300 queries / 6,000 pairs)
"""

from __future__ import annotations

import gc
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.curate_rerank_corpus import QWEN_MID, QWEN_PREFIX_HEAD, QWEN_SUFFIX_TAIL
from scripts.rerank_lib import WEIGHTS_DIR, CppReranker

OUT_DIR = ROOT / "results"

TOKEN_RE = re.compile(r"[a-z0-9]+")

BEIR_DATASETS = [
    ("scifact", "mteb/scifact", "test", "Given a scientific claim, retrieve documents that support or refute the claim"),
    ("nfcorpus", "mteb/nfcorpus", "test", "Given a medical/nutrition query, retrieve relevant biomedical passages"),
    ("fiqa", "mteb/fiqa", "test", "Given a financial question, retrieve user replies that best answer the question"),
]


def tokenize_bm25(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def bm25_retrieve_top_k(
    corpus_ids: list[str],
    corpus_texts: list[str],
    queries: list[tuple[str, str]],
    top_k: int = 20,
    k1: float = 0.9,
    b: float = 0.4,
) -> dict[str, list[tuple[str, float]]]:
    """Fast pure-Python inverted-index Okapi BM25 top-k retrieval."""
    N = len(corpus_ids)
    postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
    doc_lens = np.empty(N, dtype=np.float32)

    for di, txt in enumerate(corpus_texts):
        toks = tokenize_bm25(txt)
        doc_lens[di] = len(toks)
        if not toks:
            continue
        for term, tf in Counter(toks).items():
            postings[term].append((di, tf))

    avgdl = float(doc_lens.mean()) if N > 0 else 1.0
    idf: dict[str, float] = {}
    for term, plist in postings.items():
        df = len(plist)
        idf[term] = math.log(1.0 + (N - df + 0.5) / (df + 0.5))

    results: dict[str, list[tuple[str, float]]] = {}
    for qid, qtext in queries:
        scores: dict[int, float] = defaultdict(float)
        for term in set(tokenize_bm25(qtext)):
            plist = postings.get(term)
            if not plist:
                continue
            w_idf = idf[term]
            for di, tf in plist:
                dl = doc_lens[di]
                denom = tf + k1 * (1.0 - b + b * dl / avgdl)
                scores[di] += w_idf * (tf * (k1 + 1.0)) / denom
        if len(scores) >= top_k:
            top_items = sorted(scores.items(), key=lambda x: -x[1])[:top_k]
        else:
            top_items = sorted(scores.items(), key=lambda x: -x[1])
            seen = {di for di, _ in top_items}
            for di in range(N):
                if di not in seen:
                    top_items.append((di, 0.0))
                    if len(top_items) == top_k:
                        break
        results[qid] = [(corpus_ids[di], float(sc)) for di, sc in top_items]
    return results


def eval_beir_ndcg_mrr(
    rankings: dict[str, list[tuple[str, float]]],
    qrels: dict[str, dict[str, float]],
    k: int = 10,
) -> dict[str, float]:
    """Official BEIR graded NDCG@10 (2^rel - 1 gain) + MRR@10 against full qrels ground truth."""
    discounts = 1.0 / np.log2(np.arange(2, k + 2, dtype=np.float64))
    ndcgs, mrrs = [], []
    for qid, rel_map in qrels.items():
        pos_rels = sorted([v for v in rel_map.values() if v > 0], reverse=True)
        if not pos_rels:
            continue
        ideal_k = pos_rels[:k]
        idcg = float(np.sum([(2.0**r - 1.0) * discounts[i] for i, r in enumerate(ideal_k)]))
        ranked = rankings.get(qid, [])[:k]
        dcg = 0.0
        rr = 0.0
        for i, (did, _) in enumerate(ranked):
            r = float(rel_map.get(did, 0.0))
            if r > 0:
                dcg += (2.0**r - 1.0) * discounts[i]
                if rr == 0.0:
                    rr = 1.0 / (i + 1)
        ndcgs.append(dcg / idcg if idcg > 0 else 0.0)
        mrrs.append(rr)
    return {
        "ndcg_at_10": round(float(np.mean(ndcgs)), 4),
        "mrr_at_10": round(float(np.mean(mrrs)), 4),
        "num_queries": len(ndcgs),
    }


def load_beir_split(hf_name: str, split: str):
    q_ds = load_dataset(hf_name, "queries", split="queries")
    c_ds = load_dataset(hf_name, "corpus", split="corpus")
    r_ds = load_dataset(hf_name, "default", split=split)

    q_map = {str(r["_id"]): " ".join(str(r["text"]).split()) for r in q_ds}
    c_ids, c_texts = [], []
    c_map: dict[str, str] = {}
    for r in c_ds:
        cid = str(r["_id"])
        txt = " ".join(((r.get("title") or "") + " " + (r.get("text") or "")).split())
        c_ids.append(cid)
        c_texts.append(txt)
        c_map[cid] = txt

    qrels: dict[str, dict[str, float]] = defaultdict(dict)
    for r in r_ds:
        sc = float(r["score"])
        if sc > 0:
            qrels[str(r["query-id"])][str(r["corpus-id"])] = sc

    eval_queries = [(qid, q_map[qid]) for qid in qrels.keys() if qid in q_map]
    return c_ids, c_texts, c_map, eval_queries, qrels


def tokenize_encoder_groups(tok, queries: list[tuple[str, str]], bm25_res: dict[str, list[tuple[str, float]]], c_map: dict[str, str], max_len: int = 512):
    q_list, d_list, dids_per_q = [], [], []
    for qid, qtxt in queries:
        cands = bm25_res[qid]
        dids_per_q.append([d for d, _ in cands])
        for did, _ in cands:
            q_list.append(qtxt)
            d_list.append(c_map[did])
    flat_chunks, lens = [], []
    for i in range(0, len(q_list), 2048):
        enc = tok(q_list[i : i + 2048], d_list[i : i + 2048], truncation=True, max_length=max_len, padding=False, return_attention_mask=False)
        for ids in enc["input_ids"]:
            arr = np.asarray(ids, dtype=np.int32)
            flat_chunks.append(arr)
            lens.append(len(arr))
    flat = np.concatenate(flat_chunks).astype(np.int32)
    lens_arr = np.asarray(lens, dtype=np.int32)
    offs = np.zeros(len(lens) + 1, dtype=np.int64)
    offs[1:] = np.cumsum(lens_arr, dtype=np.int64)
    return flat, offs, lens_arr, dids_per_q


def tokenize_qwen3_groups(tok, queries: list[tuple[str, str]], bm25_res: dict[str, list[tuple[str, float]]], c_map: dict[str, str], max_len: int = 512):
    head_ids = tok.encode(QWEN_PREFIX_HEAD, add_special_tokens=False)
    mid_ids = tok.encode(QWEN_MID, add_special_tokens=False)
    tail_arr = np.asarray(tok.encode(QWEN_SUFFIX_TAIL, add_special_tokens=False), dtype=np.int32)
    tail_len = len(tail_arr)

    groups = []
    all_docs = []
    for qid, qtxt in queries:
        for did, _ in bm25_res[qid]:
            all_docs.append(c_map[did])
    doc_toks = []
    for i in range(0, len(all_docs), 2048):
        enc = tok(all_docs[i : i + 2048], add_special_tokens=False, truncation=True, max_length=max_len)
        doc_toks.extend(enc["input_ids"])

    pos = 0
    for qid, qtxt in queries:
        q_toks = tok.encode(qtxt, add_special_tokens=False)[:96]
        pref = np.asarray(head_ids + q_toks + mid_ids, dtype=np.int32)
        max_doc = max(4, max_len - len(pref) - tail_len)
        cands = bm25_res[qid]
        dids = [d for d, _ in cands]
        sufs = []
        for _ in cands:
            d_arr = np.asarray(doc_toks[pos][:max_doc], dtype=np.int32)
            pos += 1
            sufs.append(np.concatenate([d_arr, tail_arr]))
        suf_flat = np.concatenate(sufs).astype(np.int32)
        suf_cu = np.zeros(len(sufs) + 1, dtype=np.int32)
        suf_cu[1:] = np.cumsum([len(s) for s in sufs])
        groups.append((qid, dids, pref, suf_flat, suf_cu))
    return groups


def score_encoder_cpp(eng: CppReranker, flat: np.ndarray, offs: np.ndarray, queries: list[tuple[str, str]], dids_per_q: list[list[str]], k_cand: int = 20):
    n_q = len(queries)
    n_total = n_q * k_cand
    scores = np.empty(n_total, dtype=np.float32)
    # Warmup
    seqs = [flat[offs[i] : offs[i + 1]] for i in range(min(32, n_total))]
    cu = np.zeros(len(seqs) + 1, dtype=np.int32)
    cu[1:] = np.cumsum([len(s) for s in seqs])
    _ = eng.forward_batch_scores(np.concatenate(seqs), cu)

    t0 = time.perf_counter()
    for qi in range(n_q):
        base = qi * k_cand
        seqs = [flat[offs[base + j] : offs[base + j + 1]] for j in range(k_cand)]
        f_b = np.concatenate(seqs).astype(np.int32)
        cu_b = np.zeros(k_cand + 1, dtype=np.int32)
        cu_b[1:] = np.cumsum([len(s) for s in seqs])
        scores[base : base + k_cand] = eng.forward_batch_scores(f_b, cu_b)
    elapsed = time.perf_counter() - t0

    rankings: dict[str, list[tuple[str, float]]] = {}
    for qi, (qid, _) in enumerate(queries):
        base = qi * k_cand
        dids = dids_per_q[qi]
        sc = scores[base : base + k_cand]
        order = np.argsort(-sc, kind="mergesort")
        rankings[qid] = [(dids[j], float(sc[j])) for j in order]
    return rankings, scores, elapsed


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tok_gte = AutoTokenizer.from_pretrained("Alibaba-NLP/gte-reranker-modernbert-base", local_files_only=True)
    tok_bge = AutoTokenizer.from_pretrained("BAAI/bge-reranker-v2-m3", local_files_only=True)
    tok_qwen = AutoTokenizer.from_pretrained("Qwen/Qwen3-Reranker-0.6B", local_files_only=True)

    # Load all 3 Metal 4 engines once (FP16 & INT8)
    all_out: dict = {"top_k_candidates": 20, "datasets": {}}

    prepared = {}
    for name, hf_name, split, _ in BEIR_DATASETS:
        print(f"\n=== Preparing BEIR {name} ({hf_name}) ===", flush=True)
        t0 = time.perf_counter()
        c_ids, c_texts, c_map, eval_queries, qrels = load_beir_split(hf_name, split)
        bm25_res = bm25_retrieve_top_k(c_ids, c_texts, eval_queries, top_k=20)
        bm25_metrics = eval_beir_ndcg_mrr(bm25_res, qrels, k=10)
        print(
            f"  {name}: {len(eval_queries)} queries, {len(c_ids):,} docs, {len(eval_queries)*20:,} pairs | "
            f"BM25 NDCG@10={bm25_metrics['ndcg_at_10']} MRR@10={bm25_metrics['mrr_at_10']} ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )
        gte_tok = tokenize_encoder_groups(tok_gte, eval_queries, bm25_res, c_map, 512)
        bge_tok = tokenize_encoder_groups(tok_bge, eval_queries, bm25_res, c_map, 512)
        qwen_groups = tokenize_qwen3_groups(tok_qwen, eval_queries, bm25_res, c_map, 512)
        prepared[name] = {
            "eval_queries": eval_queries,
            "qrels": qrels,
            "bm25_res": bm25_res,
            "gte_tok": gte_tok,
            "bge_tok": bge_tok,
            "qwen_groups": qwen_groups,
        }
        all_out["datasets"][name] = {
            "hf_name": hf_name,
            "num_corpus_docs": len(c_ids),
            "num_queries": len(eval_queries),
            "num_pairs": len(eval_queries) * 20,
            "mean_tokens_gte": round(float(gte_tok[2].mean()), 1),
            "mean_tokens_bge": round(float(bge_tok[2].mean()), 1),
            "bm25": bm25_metrics,
            "models": {},
        }

    # Evaluate GTE ModernBERT (FP16 & INT8) across all 3 BEIR benchmarks
    gte_fp16_scores_by_ds: dict[str, np.ndarray] = {}
    for q in ("fp16", "int8"):
        eng = CppReranker("modernbert", WEIGHTS_DIR / f"gte_modernbert_{q}.bin", max_seq=512, max_tokens=20480, max_batch=64)
        for name, _, _, _ in BEIR_DATASETS:
            p = prepared[name]
            flat, offs, _, dids_per_q = p["gte_tok"]
            ranks, sc, elapsed = score_encoder_cpp(eng, flat, offs, p["eval_queries"], dids_per_q, 20)
            m = eval_beir_ndcg_mrr(ranks, p["qrels"], 10)
            m["elapsed_sec"] = round(elapsed, 2)
            m["pairs_per_sec"] = round((len(p["eval_queries"]) * 20) / elapsed, 1)
            m["ms_per_query_20docs"] = round((elapsed * 1000.0) / len(p["eval_queries"]), 2)
            all_out["datasets"][name]["models"][f"gte_modernbert_{q}"] = m
            if q == "fp16":
                gte_fp16_scores_by_ds[name] = sc
            print(f"  [BEIR {name}] gte_modernbert_{q}: NDCG@10={m['ndcg_at_10']} MRR@10={m['mrr_at_10']} | {m['ms_per_query_20docs']} ms/query ({m['pairs_per_sec']} pairs/s)", flush=True)
        eng.close()

    # Evaluate BGE-M3 (FP16 & INT8) across all 3 BEIR benchmarks
    for q in ("fp16", "int8"):
        eng = CppReranker("xlmr", WEIGHTS_DIR / f"bge_m3_{q}.bin", max_seq=512, max_tokens=20480, max_batch=64)
        for name, _, _, _ in BEIR_DATASETS:
            p = prepared[name]
            flat, offs, _, dids_per_q = p["bge_tok"]
            ranks, _, elapsed = score_encoder_cpp(eng, flat, offs, p["eval_queries"], dids_per_q, 20)
            m = eval_beir_ndcg_mrr(ranks, p["qrels"], 10)
            m["elapsed_sec"] = round(elapsed, 2)
            m["pairs_per_sec"] = round((len(p["eval_queries"]) * 20) / elapsed, 1)
            m["ms_per_query_20docs"] = round((elapsed * 1000.0) / len(p["eval_queries"]), 2)
            all_out["datasets"][name]["models"][f"bge_m3_{q}"] = m
            print(f"  [BEIR {name}] bge_m3_{q}:         NDCG@10={m['ndcg_at_10']} MRR@10={m['mrr_at_10']} | {m['ms_per_query_20docs']} ms/query ({m['pairs_per_sec']} pairs/s)", flush=True)
        eng.close()

    # Evaluate Qwen3-Reranker-0.6B (FP16 & INT8 with shared query-prefix KV across all 20 docs!) + 2-stage cascade!
    for q in ("fp16", "int8"):
        eng = CppReranker("qwen3", WEIGHTS_DIR / f"qwen3_reranker_{q}.bin", max_seq=512, max_tokens=20480, max_batch=64)
        # Warmup
        _, _, pref0, sf0, scu0 = prepared["scifact"]["qwen_groups"][0]
        _ = eng.forward_batch_prefix_scores(pref0, sf0, scu0)
        for name, _, _, _ in BEIR_DATASETS:
            p = prepared[name]
            groups = p["qwen_groups"]
            rankings: dict[str, list[tuple[str, float]]] = {}
            t0 = time.perf_counter()
            for qid, dids, pref, suf_flat, suf_cu in groups:
                sc = eng.forward_batch_prefix_scores(pref, suf_flat, suf_cu)
                order = np.argsort(-sc, kind="mergesort")
                rankings[qid] = [(dids[j], float(sc[j])) for j in order]
            elapsed = time.perf_counter() - t0
            m = eval_beir_ndcg_mrr(rankings, p["qrels"], 10)
            m["elapsed_sec"] = round(elapsed, 2)
            m["pairs_per_sec"] = round((len(groups) * 20) / elapsed, 1)
            m["ms_per_query_20docs"] = round((elapsed * 1000.0) / len(groups), 2)
            all_out["datasets"][name]["models"][f"qwen3_prefix_{q}"] = m
            print(f"  [BEIR {name}] qwen3_prefix_{q}:   NDCG@10={m['ndcg_at_10']} MRR@10={m['mrr_at_10']} | {m['ms_per_query_20docs']} ms/query ({m['pairs_per_sec']} pairs/s)", flush=True)

            # 2-Stage Cascade on FP16: GTE scores all 20 -> escalate top-5 to Qwen3 shared-prefix KV!
            if q == "fp16":
                gte_sc = gte_fp16_scores_by_ds[name]
                casc_rankings: dict[str, list[tuple[str, float]]] = {}
                t_c = time.perf_counter()
                for qi, (qid, dids, pref, suf_flat, suf_cu) in enumerate(groups):
                    s1 = gte_sc[qi * 20 : (qi + 1) * 20]
                    top5 = np.argsort(-s1, kind="mergesort")[:5]
                    sub_sufs = [suf_flat[suf_cu[j] : suf_cu[j + 1]] for j in top5]
                    sub_flat = np.concatenate(sub_sufs).astype(np.int32)
                    sub_cu = np.zeros(len(sub_sufs) + 1, dtype=np.int32)
                    sub_cu[1:] = np.cumsum([len(s) for s in sub_sufs])
                    s2 = eng.forward_batch_prefix_scores(pref, sub_flat, sub_cu)
                    comb = s1 - 100.0
                    comb[top5] = s2
                    order = np.argsort(-comb, kind="mergesort")
                    casc_rankings[qid] = [(dids[j], float(comb[j])) for j in order]
                stage2_sec = time.perf_counter() - t_c
                stage1_sec = all_out["datasets"][name]["models"]["gte_modernbert_fp16"]["elapsed_sec"]
                tot_sec = stage1_sec + stage2_sec
                cm = eval_beir_ndcg_mrr(casc_rankings, p["qrels"], 10)
                cm["escalation_pct"] = 25.0
                cm["elapsed_sec"] = round(tot_sec, 2)
                cm["ms_per_query_20docs"] = round((tot_sec * 1000.0) / len(groups), 2)
                cm["speedup_vs_qwen3_prefix"] = round(elapsed / tot_sec, 2)
                all_out["datasets"][name]["models"]["cascade_gte_to_qwen3_top5"] = cm
                print(
                    f"  [BEIR {name}] cascade top-5 (25%): NDCG@10={cm['ndcg_at_10']} MRR@10={cm['mrr_at_10']} | "
                    f"{cm['ms_per_query_20docs']} ms/query ({cm['speedup_vs_qwen3_prefix']}x vs full Qwen3 prefix)",
                    flush=True,
                )
        eng.close()

    # PyTorch MPS FP32 official parity check on BEIR SciFact (300 queries / 6,000 pairs) for all 3 models!
    print("\n=== PyTorch MPS FP32 Parity Check on BEIR SciFact (300 queries / 6,000 pairs) ===", flush=True)
    sf = prepared["scifact"]
    for tag, repo_id, pad_id in [
        ("gte_modernbert", "Alibaba-NLP/gte-reranker-modernbert-base", 50283),
        ("bge_m3", "BAAI/bge-reranker-v2-m3", 1),
    ]:
        flat, offs, _, dids_per_q = sf["gte_tok"] if tag == "gte_modernbert" else sf["bge_tok"]
        m_pt = AutoModelForSequenceClassification.from_pretrained(repo_id, dtype=torch.float32, local_files_only=True).to("mps").eval()
        rankings: dict[str, list[tuple[str, float]]] = {}
        t0 = time.perf_counter()
        with torch.no_grad():
            for qi, (qid, _) in enumerate(sf["eval_queries"]):
                base = qi * 20
                seqs = [flat[offs[base + j] : offs[base + j + 1]] for j in range(20)]
                smax = max(len(s) for s in seqs)
                arr = np.full((20, smax), pad_id, dtype=np.int64)
                msk = np.zeros((20, smax), dtype=np.int64)
                for j, s in enumerate(seqs):
                    arr[j, : len(s)] = s
                    msk[j, : len(s)] = 1
                sc = m_pt(input_ids=torch.from_numpy(arr).to("mps"), attention_mask=torch.from_numpy(msk).to("mps")).logits[:, 0].float().cpu().numpy()
                dids = dids_per_q[qi]
                order = np.argsort(-sc, kind="mergesort")
                rankings[qid] = [(dids[j], float(sc[j])) for j in order]
        torch.mps.synchronize()
        elapsed = time.perf_counter() - t0
        mt = eval_beir_ndcg_mrr(rankings, sf["qrels"], 10)
        mt["elapsed_sec"] = round(elapsed, 2)
        mt["ms_per_query_20docs"] = round((elapsed * 1000.0) / len(sf["eval_queries"]), 2)
        all_out["datasets"]["scifact"]["models"][f"{tag}_torch_mps_fp32"] = mt
        print(f"  [BEIR scifact] {tag}_torch_mps_fp32: NDCG@10={mt['ndcg_at_10']} MRR@10={mt['mrr_at_10']} | {mt['ms_per_query_20docs']} ms/query", flush=True)
        del m_pt
        gc.collect()
        torch.mps.empty_cache()

    # Compute 3-dataset BEIR average NDCG@10!
    avg = {}
    for key in ["bm25", "gte_modernbert_fp16", "gte_modernbert_int8", "bge_m3_fp16", "bge_m3_int8", "qwen3_prefix_fp16", "qwen3_prefix_int8", "cascade_gte_to_qwen3_top5"]:
        vals = []
        for name, _, _, _ in BEIR_DATASETS:
            if key == "bm25":
                vals.append(all_out["datasets"][name]["bm25"]["ndcg_at_10"])
            else:
                vals.append(all_out["datasets"][name]["models"][key]["ndcg_at_10"])
        avg[key] = round(float(np.mean(vals)), 4)
    all_out["beir_avg_ndcg_at_10"] = avg
    print("\n=== BEIR 3-Dataset Average NDCG@10 (SciFact + NFCorpus + FiQA, 1,271 queries / 25,420 pairs) ===")
    for k, v in avg.items():
        print(f"  {k:28s}: {v:.4f}")

    (OUT_DIR / "beir_eval.json").write_text(json.dumps(all_out, indent=2))
    print(f"\nSaved -> {OUT_DIR}/beir_eval.json", flush=True)


if __name__ == "__main__":
    main()
