#!/usr/bin/env python3
import os, time, json, argparse
import numpy as np, h5py, psutil
import faiss

try:
    from tqdm import tqdm
except Exception:
    tqdm = lambda x, **k: x

def mem_mb():
    return psutil.Process().memory_info().rss / (1024 * 1024)

# ------- Loader (same as baselines) -------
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

        kgI = _pick_key(h, CAND_GT_I)
        kgD = _pick_key(h, CAND_GT_D)
        if kgI is not None and kgD is not None:
            gt_I = _ensure(h[kgI])[:len(xq)]
        else:
            d = xb.shape[1]
            flat = faiss.IndexFlatL2(d); flat.add(xb)
            _, gt_I = flat.search(xq, gt_k)
    return xb, xq, gt_I

# ------- Metrics -------
def recall_at_k(I_pred, I_true, k=10):
    k = min(k, I_true.shape[1])
    hits = 0
    for i in range(I_pred.shape[0]):
        hits += len(set(I_pred[i, :k]).intersection(set(I_true[i, :k])))
    return hits / (I_pred.shape[0] * k)

def bench(index, xq, k=10, nprobe=None, warmup=2):
    # unwrap for nprobe
    inner = index
    if isinstance(inner, faiss.IndexRefineFlat): inner = inner.base_index
    if isinstance(inner, faiss.IndexPreTransform): inner = inner.index
    if nprobe is not None and isinstance(inner, faiss.IndexIVF):
        inner.nprobe = int(nprobe)
    n = len(xq)
    for _ in range(warmup):
        index.search(xq[:min(16, n)], k)
    t0 = time.time(); D, I = index.search(xq, k); t1 = time.time()
    return D, I, n / (t1 - t0), (t1 - t0)

# ------- Builders -------
def build_ivfpq_index(d, nlist, m, nbits, use_opq):
    quant = faiss.IndexFlatL2(d)
    base  = faiss.IndexIVFPQ(quant, d, nlist, m, nbits)
    if not use_opq:
        return base
    # OPQ pipeline
    opq_m = faiss.OPQMatrix(d, m)
    pipe  = faiss.IndexPreTransform()
    pipe.append_transform(opq_m)
    pipe.append_index(base)
    return pipe

def add_refine(index):
    return faiss.IndexRefineFlat(index)

def build_ivfsq_index(d, nlist, qtype="SQ8"):
    quant = faiss.IndexFlatL2(d)
    if qtype.upper() == "SQ8":
        sq = faiss.IndexIVFScalarQuantizer(quant, d, nlist, faiss.ScalarQuantizer.QT_8bit, faiss.METRIC_L2)
    elif qtype.upper() == "SQ4":
        sq = faiss.IndexIVFScalarQuantizer(quant, d, nlist, faiss.ScalarQuantizer.QT_4bit, faiss.METRIC_L2)
    else:
        raise ValueError(f"Unknown qtype: {qtype}")
    return sq

# ------- Main -------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--cap_base", type=int, default=1_000_000)
    ap.add_argument("--cap_query", type=int, default=5_000)
    ap.add_argument("--nlist", type=int, default=1024)
    ap.add_argument("--train_cap", type=int, default=200_000)
    ap.add_argument("--target_recall", type=float, default=0.95)
    ap.add_argument("--out", required=True)

    # Grid knobs
    ap.add_argument("--m_list", default="32,64")
    ap.add_argument("--nbits_list", default="8")
    ap.add_argument("--nprobe_list", default="2,4,8,16,32")
    ap.add_argument("--opq_list", default="0,1")
    ap.add_argument("--refine_list", default="0,1")
    ap.add_argument("--sq_qtypes", default="SQ8")

    # Optional single-run override (if provided, run only this config)
    ap.add_argument("--single", action="store_true")
    ap.add_argument("--type", choices=["IVFPQ","IVFSQ"])
    ap.add_argument("--m", type=int)
    ap.add_argument("--nbits", type=int, choices=[4,8])
    ap.add_argument("--qtype", type=str, default="SQ8")
    ap.add_argument("--nprobe", type=int)
    ap.add_argument("--opq", type=int, choices=[0,1], default=0)
    ap.add_argument("--refine", type=int, choices=[0,1], default=0)

    args = ap.parse_args()

    xb, xq, gt_I = load_hdf5(os.path.expanduser(args.data), args.cap_base, args.cap_query, gt_k=100)
    d = xb.shape[1]

    runs = []
    os.makedirs(os.path.dirname(os.path.expanduser(args.out)), exist_ok=True)

    def do_ivfpq(m, nbits, opq, refine, nprobe):
        idx = build_ivfpq_index(d, args.nlist, m, nbits, bool(opq))
        Xtrain = xb if args.train_cap is None else xb[:args.train_cap]
        t0 = time.time(); idx.train(Xtrain); t1 = time.time()
        idx.add(xb); t2 = time.time()
        if refine: idx = add_refine(idx)
        D,I,qps,lat = bench(idx, xq, k=10, nprobe=nprobe)
        rec = recall_at_k(I, gt_I, k=10)
        runs.append({
            "type":"IVFPQ","m":m,"nbits":nbits,
            "opq":bool(opq),"refine":bool(refine),
            "nprobe":int(nprobe),
            "qps":qps,"latency_s":lat,"recall@10":rec,
            "train_s":t1-t0,"add_s":t2-t1,"ram_MB":mem_mb()
        })

    def do_ivfsq(qtype, nprobe):
        idx = build_ivfsq_index(d, args.nlist, qtype=qtype)
        Xtrain = xb if args.train_cap is None else xb[:args.train_cap]
        t0 = time.time(); idx.train(Xtrain); t1 = time.time()
        idx.add(xb); t2 = time.time()
        D,I,qps,lat = bench(idx, xq, k=10, nprobe=nprobe)
        rec = recall_at_k(I, gt_I, k=10)
        runs.append({
            "type":"IVFSQ","qtype":qtype,"nprobe":int(nprobe),
            "qps":qps,"latency_s":lat,"recall@10":rec,
            "train_s":t1-t0,"add_s":t2-t1,"ram_MB":mem_mb()
        })

    if args.single:
        if args.type == "IVFPQ":
            do_ivfpq(args.m, args.nbits, args.opq, args.refine, args.nprobe)
        elif args.type == "IVFSQ":
            do_ivfsq(args.qtype, args.nprobe)
    else:
        m_list       = [int(x) for x in args.m_list.split(",") if x.strip()]
        nbits_list   = [int(x) for x in args.nbits_list.split(",") if x.strip()]
        nprobe_list  = [int(x) for x in args.nprobe_list.split(",") if x.strip()]
        opq_list     = [int(x) for x in args.opq_list.split(",") if x.strip()]
        refine_list  = [int(x) for x in args.refine_list.split(",") if x.strip()]
        sq_qtypes    = [x.strip() for x in args.sq_qtypes.split(",") if x.strip()]

        # IVFPQ grid
        for m in tqdm(m_list, desc="IVFPQ-m"):
            for nb in nbits_list:
                for op in opq_list:
                    for rf in refine_list:
                        # train once per (m,nb,op,rf), then sweep nprobe
                        idx = build_ivfpq_index(d, args.nlist, m, nb, bool(op))
                        Xtrain = xb if args.train_cap is None else xb[:args.train_cap]
                        t0 = time.time(); idx.train(Xtrain); t1 = time.time()
                        idx.add(xb); t2 = time.time()
                        trained = {"train_s":t1-t0, "add_s":t2-t1}
                        if rf: idx = add_refine(idx)
                        for npv in nprobe_list:
                            D,I,qps,lat = bench(idx, xq, k=10, nprobe=npv)
                            rec = recall_at_k(I, gt_I, k=10)
                            runs.append({
                                "type":"IVFPQ","m":m,"nbits":nb,
                                "opq":bool(op),"refine":bool(rf),
                                "nprobe":int(npv),
                                "qps":qps,"latency_s":lat,"recall@10":rec,
                                **trained, "ram_MB":mem_mb()
                            })
                        del idx  # free memory between configs

        # IVFSQ grid
        for q in tqdm(sq_qtypes, desc="IVFSQ-qtype"):
            idx = build_ivfsq_index(d, args.nlist, qtype=q)
            Xtrain = xb if args.train_cap is None else xb[:args.train_cap]
            t0 = time.time(); idx.train(Xtrain); t1 = time.time()
            idx.add(xb); t2 = time.time()
            trained = {"train_s":t1-t0, "add_s":t2-t1}
            for npv in nprobe_list:
                D,I,qps,lat = bench(idx, xq, k=10, nprobe=npv)
                rec = recall_at_k(I, gt_I, k=10)
                runs.append({
                    "type":"IVFSQ","qtype":q,"nprobe":int(npv),
                    "qps":qps,"latency_s":lat,"recall@10":rec,
                    **trained, "ram_MB":mem_mb()
                })

    out = {
        "dataset": os.path.basename(args.data),
        "nlist": args.nlist,
        "k_eval": 10,
        "target_recall": args.target_recall,
        "runs": runs
    }
    with open(os.path.expanduser(args.out), "w") as f:
        json.dump(out, f, indent=2)
    print("Wrote", os.path.expanduser(args.out), "runs=", len(runs))

if __name__ == "__main__":
    main()
