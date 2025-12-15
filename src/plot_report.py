#!/usr/bin/env python3
import json, argparse, os
import matplotlib.pyplot as plt

def loadj(p): 
    p = os.path.expanduser(p)
    with open(p, "r") as f: 
        return json.load(f)

def savefig(path):
    os.makedirs(os.path.dirname(os.path.expanduser(path)), exist_ok=True)
    plt.savefig(os.path.expanduser(path), bbox_inches="tight", dpi=200)
    plt.close()

def pick_at_target(rows, key, tgt):
    rows = sorted(rows, key=lambda r: r[key])
    ok = [r for r in rows if r.get("recall@10",0) >= tgt]
    return ok[0] if ok else rows[-1]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline_json", required=True)
    ap.add_argument("--quant_json",    required=True)
    ap.add_argument("--outdir",        required=True)
    ap.add_argument("--quant_extra",   nargs="*", default=[])
    a = ap.parse_args()

    B = loadj(a.baseline_json)
    Q = loadj(a.quant_json)
    for extra in a.quant_extra:
        try:
            E = loadj(extra)
            Q["runs"].extend(E.get("runs", []))
        except Exception:
            pass

    tgt = B.get("target_recall", 0.95)
    outdir = os.path.expanduser(a.outdir)
    os.makedirs(outdir, exist_ok=True)

    # IVFFlat curves
    ivf = sorted(B["ivfflat"], key=lambda r: r["nprobe"])
    plt.figure()
    plt.plot([r["nprobe"] for r in ivf], [r["recall@10"] for r in ivf], marker="o")
    plt.axhline(tgt, ls="--")
    plt.xlabel("nprobe"); plt.ylabel("recall@10"); 
    savefig(f"{outdir}/ivfflat_recall_vs_nprobe.png")

    plt.figure()
    plt.plot([r["nprobe"] for r in ivf], [r["qps"] for r in ivf], marker="o")
    plt.xlabel("nprobe"); plt.ylabel("QPS")
    savefig(f"{outdir}/ivfflat_qps_vs_nprobe.png")

    # HNSW curves (if present)
    if "hnswflat" in B and B["hnswflat"]:
        hns = sorted(B["hnswflat"], key=lambda r: r["efSearch"])
        plt.figure()
        plt.plot([r["efSearch"] for r in hns], [r["recall@10"] for r in hns], marker="o")
        plt.axhline(tgt, ls="--")
        plt.xlabel("efSearch"); plt.ylabel("recall@10")
        savefig(f"{outdir}/hnsw_recall_vs_ef.png")

        plt.figure()
        plt.plot([r["efSearch"] for r in hns], [r["qps"] for r in hns], marker="o")
        plt.xlabel("efSearch"); plt.ylabel("QPS")
        savefig(f"{outdir}/hnsw_qps_vs_ef.png")

    # Baseline matched-recall bar
    best_ivf = pick_at_target(B["ivfflat"], "nprobe", tgt)
    best_hns = pick_at_target(B["hnswflat"], "efSearch", tgt) if "hnswflat" in B else None
    plt.figure()
    names = ["IVFFlat"]; vals = [best_ivf["qps"]]
    title = [f"IVF r={best_ivf['recall@10']:.3f}"]
    if best_hns:
        names.append("HNSWFlat"); vals.append(best_hns["qps"]); title.append(f"HNSW r={best_hns['recall@10']:.3f}")
    plt.bar(names, vals)
    plt.title(f"~Target recall {tgt}  |  " + "  ".join(title))
    savefig(f"{outdir}/baselines_bar.png")

    # Quant recall vs QPS (series per (type,m,bits,opq,refine,qtype))
    plt.figure()
    series = {}
    for r in Q.get("runs", []):
        key = (r.get("type"), r.get("m"), r.get("nbits"), r.get("opq"), r.get("refine"), r.get("qtype"))
        series.setdefault(key, []).append((r["qps"], r["recall@10"]))
    for k, pts in series.items():
        pts = sorted(pts)  # by QPS
        xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
        label = f"{k[0]} m={k[1]} bits={k[2]} opq={k[3]} ref={k[4]} q={k[5]}"
        plt.plot(xs, ys, marker='o', label=label)
    plt.axhline(tgt, ls="--")
    plt.xlabel("QPS"); plt.ylabel("recall@10"); plt.legend(fontsize=7, loc="lower right")
    savefig(f"{outdir}/quant_recall_vs_qps.png")

    open(f"{outdir}/summary.txt","w").write("Done\n")
    print("Wrote", outdir)

if __name__ == "__main__":
    main()
