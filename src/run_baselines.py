#!/usr/bin/env python3
import os, time, json, argparse
import numpy as np, h5py, psutil
import faiss

def mem_mb():
    return psutil.Process().memory_info().rss / (1024 * 1024)

# ---- Flexible loader: picks train/base, test/query, and optional GT ----
def _ensure(a): return a[()] if hasattr(a, "__getitem__") and hasattr(a, "shape") else np.asarray(a)

CAND_BASE  = ["train", "base", "xb"]
CAND_QUERY = ["test", "query", "xq"]
CAND_GT_I  = ["neighbors", "gt", "I", "gtI"]
CAND_GT_D  = ["distances", "D", "gtD"]

def _pick_key(h, candidates):
    for k in candidates:
        if k in h: return k
    return None

def load_hdf5(path, cap_base=None, cap_query=None, gt_k=100):
    with h5py.File(path, "r") as h:
        kb = _pick_key(h, CAND_BASE)
        kq = _pick_key(h, CAND_QUERY)
        if kb is None or kq is None:
            raise KeyError(f"Could not find base/query in {path}. Keys={list(h.keys())}")

        xb = _ensure(h[kb])
        xq = _ensure(h[kq])
        if cap_base:  xb = xb[:cap_base]
        if cap_query: xq = xq[:cap_query]
        xb = xb.astype(np.float32); xq = xq.astype(np.float32)

        # Try to load GT if present
        kgI = _pick_key(h, CAND_GT_I)
        kgD = _pick_key(h, CAND_GT_D)
        if kgI is not None and kgD is not None:
            gt_I = _ensure(h[kgI])[:len(xq)]
            gt_D = _ensure(h[kgD])[:len(xq)]
        else:
            # Build exact GT
            d = xb.shape[1]
            flat = faiss.IndexFlatL2(d)
            flat.add(xb)
            gt_D, gt_I = flat.search(xq, gt_k)

    return xb, xq, gt_I, gt_D

# ---- Metrics ----
def recall_at_k(I_pred, I_true, k=10):
    k = min(k, I_true.shape[1])
    hits = 0
    for i in range(I_pred.shape[0]):
        hits += len(set(I_pred[i, :k]).intersection(set(I_true[i, :k])))
    return hits / (I_pred.shape[0] * k)

def bench_search(index, xq, k=10, warmup=2):
    n = len(xq)
    if n == 0: return None
    # warm-up on a tiny slice
    for _ in range(warmup):
        index.search(xq[:min(16, n)], k)
    t0 = time.time()
    D, I = index.search(xq, k)
    t1 = time.time()
    return D, I, n / (t1 - t0), (t1 - t0)

# ---- Baselines ----
def run_ivfflat(xb, xq, nlist=1024, probes=(1,2,4,8,16,32,64), k=10):
    d = xb.shape[1]
    quant = faiss.IndexFlatL2(d)
    index = faiss.IndexIVFFlat(quant, d, nlist, faiss.METRIC_L2)
    t0 = time.time(); index.train(xb); t1 = time.time()
    index.add(xb);    t2 = time.time()
    build = {"train_s": t1 - t0, "add_s": t2 - t1, "ram_MB": mem_mb()}
    out = []
    for p in probes:
        index.nprobe = int(p)
        _, I, qps, lat = bench_search(index, xq, k=k)
        out.append({"method":"IVFFlat","nprobe":int(p),"qps":qps,"latency_s":lat})
    return build, out

def run_hnswflat(xb, xq, M=32, efC=200, ef_list=(16,32,64,96,128), k=10):
    d = xb.shape[1]
    index = faiss.IndexHNSWFlat(d, M)
    index.hnsw.efConstruction = int(efC)
    t0 = time.time(); index.add(xb); t1 = time.time()
    build = {"build_s": t1 - t0, "ram_MB": mem_mb()}
    out = []
    for ef in ef_list:
        index.hnsw.efSearch = int(ef)
        _, I, qps, lat = bench_search(index, xq, k=k)
        out.append({"method":"HNSWFlat","efSearch":int(ef),"qps":qps,"latency_s":lat})
    return build, out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--cap_base", type=int, default=1_000_000)
    ap.add_argument("--cap_query", type=int, default=5_000)
    ap.add_argument("--nlist", type=int, default=1024)
    ap.add_argument("--out",   required=True)
    ap.add_argument("--target_recall", type=float, default=0.95)
    args = ap.parse_args()

    xb, xq, gt_I, gt_D = load_hdf5(args.data, args.cap_base, args.cap_query, gt_k=100)

    ivfb, ivf_rows   = run_ivfflat(xb, xq, nlist=args.nlist)
    hnswb, hnsw_rows = run_hnswflat(xb, xq)

    # Attach recall@10 to rows (compute using same index to keep settings consistent)
    # IVFFlat recall
    d = xb.shape[1]
    quant = faiss.IndexFlatL2(d)
    ivf_idx = faiss.IndexIVFFlat(quant, d, args.nlist, faiss.METRIC_L2)
    ivf_idx.train(xb); ivf_idx.add(xb)
    for r in ivf_rows:
        ivf_idx.nprobe = int(r["nprobe"])
        _, I, _, _ = bench_search(ivf_idx, xq, k=10)
        r["recall@10"] = recall_at_k(I, gt_I, k=10)

    # HNSW recall
    hnsw_idx = faiss.IndexHNSWFlat(d, 32); hnsw_idx.hnsw.efConstruction=200; hnsw_idx.add(xb)
    for r in hnsw_rows:
        hnsw_idx.hnsw.efSearch = int(r["efSearch"])
        _, I, _, _ = bench_search(hnsw_idx, xq, k=10)
        r["recall@10"] = recall_at_k(I, gt_I, k=10)

    out = {
        "dataset": os.path.basename(args.data),
        "shapes": {"xb": list(xb.shape), "xq": list(xq.shape)},
        "ivfflat_build": ivfb,
        "hnsw_build": hnswb,
        "ivfflat": ivf_rows,
        "hnswflat": hnsw_rows,
        "k_eval": 10,
        "target_recall": args.target_recall
    }
    os.makedirs(os.path.dirname(os.path.expanduser(args.out)), exist_ok=True)
    with open(os.path.expanduser(args.out), "w") as f:
        json.dump(out, f, indent=2)
    print("Wrote", os.path.expanduser(args.out))

if __name__ == "__main__":
    main()
