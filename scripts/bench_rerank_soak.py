"""Scenario 4: 1,000,000-request sustained soak on Apple M5 Pro (standalone process for clean RSS & Metal memory tracking)."""

from __future__ import annotations

import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.rerank_lib import WEIGHTS_DIR, CppReranker

CORPUS_DIR = ROOT / "data" / "rerank_corpus"
OUT_DIR = ROOT / "results"


def get_rss_mb() -> float:
    # On macOS ru_maxrss is in bytes; read exact current RSS via ps for live (non-peak) tracking
    import subprocess
    out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())]).decode().strip()
    return round(int(out) / 1024.0, 1)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TOTAL_REQS = 1_000_000
    WINDOW = 50_000
    B = 32

    sc = np.load(CORPUS_DIR / "scale_gte_modernbert.npz")
    flat = sc["flat_ids"]
    offs = sc["offsets"]
    N = len(offs) - 1

    # Pre-slice reusable ragged batches from the 75,000-pair Search/RAG corpus so Python slicing overhead stays tiny
    rng = np.random.default_rng(2026)
    perm = rng.permutation(N)
    n_pool_batches = (N // B)
    pool_flat = []
    pool_cu = []
    for bi in range(n_pool_batches):
        idxs = perm[bi * B : (bi + 1) * B]
        seqs = [flat[offs[i] : offs[i + 1]] for i in idxs]
        pool_flat.append(np.concatenate(seqs).astype(np.int32))
        cu = np.zeros(B + 1, dtype=np.int32)
        cu[1:] = np.cumsum([len(s) for s in seqs])
        pool_cu.append(cu)

    eng = CppReranker("modernbert", WEIGHTS_DIR / "gte_modernbert_fp16.bin", max_seq=512, max_tokens=20480, max_batch=64)
    # Warmup
    for bi in range(10):
        _ = eng.forward_batch_scores(pool_flat[bi], pool_cu[bi])

    base_metal_mb = round(eng.allocated_bytes() / (1024 * 1024), 1)
    base_rss_mb = get_rss_mb()
    print(f"Starting 1,000,000-request soak (gte_modernbert FP16 ragged B={B}) | base_metal={base_metal_mb} MB | base_rss={base_rss_mb} MB", flush=True)

    checkpoints = []
    all_batch_ms = []
    done = 0
    bi = 0
    t_global = time.perf_counter()

    while done < TOTAL_REQS:
        win_target = min(TOTAL_REQS, done + WINDOW)
        win_times = []
        t_win = time.perf_counter()
        win_reqs = 0
        while done < win_target:
            idx_b = bi % n_pool_batches
            bi += 1
            t0 = time.perf_counter()
            _ = eng.forward_batch_scores(pool_flat[idx_b], pool_cu[idx_b])
            dt_ms = (time.perf_counter() - t0) * 1e3
            win_times.append(dt_ms)
            all_batch_ms.append(dt_ms)
            done += B
            win_reqs += B
        w_sec = time.perf_counter() - t_win
        w_rps = win_reqs / w_sec
        metal_mb = round(eng.allocated_bytes() / (1024 * 1024), 1)
        rss_mb = get_rss_mb()
        a = np.asarray(win_times, dtype=np.float64)
        cp = {
            "requests": done,
            "elapsed_sec": round(time.perf_counter() - t_global, 2),
            "window_rps": round(w_rps, 1),
            "batch_p50_ms": round(float(np.percentile(a, 50)), 3),
            "batch_p99_ms": round(float(np.percentile(a, 99)), 3),
            "rss_mb": rss_mb,
            "metal_alloc_mb": metal_mb,
        }
        checkpoints.append(cp)
        print(
            f"  [{done:7,d}/1,000,000] t={cp['elapsed_sec']:6.1f}s | {cp['window_rps']:7.1f} req/s | "
            f"p50={cp['batch_p50_ms']:5.2f}ms p99={cp['batch_p99_ms']:5.2f}ms | metal={metal_mb}MB rss={rss_mb}MB",
            flush=True,
        )

    total_sec = time.perf_counter() - t_global
    a_all = np.asarray(all_batch_ms, dtype=np.float64)
    win_rps_list = [c["window_rps"] for c in checkpoints]
    peak_rps = max(win_rps_list)
    last_rps = win_rps_list[-1]
    drift_pct = round(100.0 * (last_rps - peak_rps) / peak_rps, 2)
    metal_leak_mb = round(checkpoints[-1]["metal_alloc_mb"] - base_metal_mb, 2)

    out = {
        "model": "Alibaba-NLP/gte-reranker-modernbert-base",
        "engine": "cpp_metal_fp16 (ragged B=32)",
        "total_requests": done,
        "batch_size": B,
        "total_batches": len(all_batch_ms),
        "total_sec": round(total_sec, 2),
        "overall_rps": round(done / total_sec, 1),
        "peak_window_rps": peak_rps,
        "first_window_rps": win_rps_list[0],
        "last_window_rps": last_rps,
        "thermal_drift_pct": drift_pct,
        "batch_p50_ms": round(float(np.percentile(a_all, 50)), 3),
        "batch_p95_ms": round(float(np.percentile(a_all, 95)), 3),
        "batch_p99_ms": round(float(np.percentile(a_all, 99)), 3),
        "batch_p999_ms": round(float(np.percentile(a_all, 99.9)), 3),
        "base_metal_alloc_mb": base_metal_mb,
        "final_metal_alloc_mb": checkpoints[-1]["metal_alloc_mb"],
        "metal_leak_mb": metal_leak_mb,
        "base_rss_mb": base_rss_mb,
        "final_rss_mb": checkpoints[-1]["rss_mb"],
        "checkpoints": checkpoints,
    }
    (OUT_DIR / "scenario4_soak.json").write_text(json.dumps(out, indent=2))
    print(
        f"\nSOAK COMPLETE: {done:,} reqs in {total_sec:.1f}s ({out['overall_rps']} req/s) | "
        f"drift={drift_pct:+.2f}% | p99.9={out['batch_p999_ms']}ms | metal_leak={metal_leak_mb} MB",
        flush=True,
    )
    eng.close()


if __name__ == "__main__":
    main()
