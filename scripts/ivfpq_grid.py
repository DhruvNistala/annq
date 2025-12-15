import os, json, time, argparse
import numpy as np, h5py
import faiss

CAND_BASE=("base","train"); CAND_QUERY=("query","test"); CAND_GT=("neighbors","gtI","I")
def _ensure(a): return a[()] if hasattr(a, "__array__") else np.array(a)
def _pick_key(h,cands):
    for k in cands:
        if k in h: return k
    return None

def load_hdf5(path, cap_base, cap_query, gt_k=100):
    with h5py.File(path,"r") as h:
        kb=_pick_key(h,CAND_BASE); kq=_pick_key(h,CAND_QUERY); kg=_pick_key(h,CAND_GT)
        if kb is None or kq is None: raise KeyError(f"Could not find base/query. Keys={list(h.keys())}")
        xb=_ensure(h[kb])[:cap_base].astype(np.float32)
        xq=_ensure(h[kq])[:cap_query].astype(np.float32)
        if kg and kg in h: gt=_ensure(h[kg])[:cap_query]
        else:
            d=xb.shape[1]; idx=faiss.IndexFlatL2(d); idx.add(xb); _,gt=idx.search(xq, gt_k)
        return xb,xq,gt

def recall_at_10(I, gt):
    k=min(10, gt.shape[1], I.shape[1])
    return float(np.mean([len(set(I[i,:k]).intersection(set(gt[i,:k]))) / k for i in range(I.shape[0])]))

def set_nprobe(index, nprobe):
    inner=index
    if isinstance(inner, faiss.IndexRefineFlat): inner=inner.base_index
    if isinstance(inner, faiss.IndexPreTransform): inner=inner.index
    if isinstance(inner, faiss.IndexIVF): inner.nprobe=int(nprobe)

def bench(index, xq, k=10, nprobe=None):
    if nprobe is not None: set_nprobe(index, nprobe)
    _=index.search(xq[:min(100,len(xq))], k)
    t0=time.time(); D,I=index.search(xq, k); lat=time.time()-t0
    return D,I,len(xq)/lat,lat

def build_ivfpq(d, nlist, m, nbits, opq=False):
    quant=faiss.IndexFlatL2(d)
    base=faiss.IndexIVFPQ(quant, d, nlist, m, nbits)
    if not opq: return base
    opq_m=faiss.OPQMatrix(d, m)
    pipe=faiss.IndexPreTransform()
    pipe.append_transform(opq_m); pipe.append_index(base)
    return pipe

def add_refine(idx): return faiss.IndexRefineFlat(idx)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--cap_base", type=int, default=200000)
    ap.add_argument("--cap_query", type=int, default=1000)
    ap.add_argument("--nlist", type=int, default=4096)
    ap.add_argument("--m_list", type=str, default="64,96,128")
    ap.add_argument("--nbits", type=int, default=8)
    ap.add_argument("--nprobe_list", type=str, default="32,64")
    ap.add_argument("--opq", type=int, default=1)
    ap.add_argument("--refine", type=int, default=0)
    ap.add_argument("--out", required=True)
    a=ap.parse_args()

    xb,xq,gt=load_hdf5(os.path.expanduser(a.data), a.cap_base, a.cap_query)
    d=xb.shape[1]
    m_list=[int(x) for x in a.m_list.split(",") if x.strip()]
    nplist=[int(x) for x in a.nprobe_list.split(",") if x.strip()]
    runs=[]
    for m in m_list:
        idx=build_ivfpq(d, a.nlist, m, a.nbits, bool(a.opq))
        t0=time.time(); idx.train(xb); train_s=time.time()-t0
        if a.refine: idx=add_refine(idx)
        t0=time.time(); idx.add(xb); add_s=time.time()-t0
        for np in nplist:
            D,I,qps,lat=bench(idx, xq, k=10, nprobe=np)
            r=recall_at_10(I, gt)
            runs.append(dict(type="IVFPQ", m=m, nbits=a.nbits, opq=bool(a.opq),
                             refine=bool(a.refine), nprobe=np, qps=qps, latency_s=lat,
                             recall@10=r, train_s=train_s, add_s=add_s))
    os.makedirs(os.path.dirname(os.path.expanduser(a.out)), exist_ok=True)
    with open(os.path.expanduser(a.out),"w") as f:
        json.dump({"runs":runs}, f, indent=2)
    print("WROTE", a.out, "runs=", len(runs))

if __name__=="__main__":
    main()