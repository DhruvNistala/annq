# Adaptive Quantization for ANN Search – Repository Overview

## Purpose

This repository studies **how to maximize throughput (QPS) at a fixed recall target** for approximate nearest neighbor (ANN) search by choosing and tuning **quantization strategies**. We evaluate classic baselines and quantized indexes, sweep the relevant knobs, and summarize performance at matched recall.

The central question: *Given a desired recall (e.g., 0.95 @ k=10), which index family and parameterization yields the highest queries-per-second?*

## Problem Setting

ANN systems trade accuracy for speed and memory. Quantization compresses vectors and accelerates search, but it can reduce recall in a data-dependent way. The goal is to identify **best practices** for:

* **IndexIVFPQ** (Product Quantization, optional OPQ pre-transform; optional re-ranking via `IndexRefineFlat`)
* **IndexIVFSQ** (Scalar Quantization)
* Comparison against strong non-quantized baselines:

  * **IndexIVFFlat** (coarse inverted file, full-precision residuals)
  * **IndexHNSWFlat** (graph-based, full-precision)

We report **recall@10**, **QPS**, **latency**, and basic resource costs (build times, approximate RAM) while varying the appropriate knobs.

## Datasets

Experiments use standard vector workloads in HDF5 format:

* **SIFT-128** (Euclidean): millions of 128-D descriptors
* **GIST-960** (Euclidean): millions of 960-D descriptors

The code expects HDF5 keys commonly seen in public releases:

* base vectors: `base` or `train`
* query vectors: `query` or `test`
* ground truth neighbors: `neighbors` / `gtI` / `I` (optional; computed if absent)

Ground truth is computed with exact L2 on a subset when not provided.

## Methods and Tunable Knobs

### Baselines

* **IVFFlat**

  * Knob: `nprobe` (number of inverted lists probed per query)
* **HNSWFlat**

  * Knobs: `efSearch` (search breadth), `M` (graph connectivity; fixed here), `efConstruction` (build-time)

### Quantized Indexes

* **IVFPQ** (Product Quantization)

  * Knobs: `m` (sub-quantizers), `nbits` per sub-vector, `nprobe`
  * Options: **OPQ** pre-transform (rotates/whitens data before PQ), **Refine** re-ranking (`IndexRefineFlat`) to recover precision on shortlisted candidates
* **IVFSQ** (Scalar Quantization)

  * Knobs: quantizer type (SQ8 used here), `nprobe`

**OPQ** improves PQ codebook quality by learning an orthonormal transform that redistributes variance.
**Refine** runs a final exact distance check on a small candidate set to regain recall with modest overhead.

## Repository Layout

```
src/
  run_baselines.py   # Builds and benchmarks IVFFlat and HNSWFlat sweeps
  run_quant.py       # Sweeps IVFPQ/IVFSQ (with OPQ and Refine options), records metrics
  plot_report.py     # Turns JSON outputs into plots and text summaries

scripts/
  ivfpq_grid.py      # Lightweight grid search for IVFPQ (m, nprobe, OPQ, Refine)

results/             # JSON logs produced by the runners (per dataset)
plots/               # Matplotlib PNGs and compact PDFs per dataset
tables/              # CSV summaries of “winners at target recall”
```

### What each component does

* **`run_baselines.py`**

  * Loads vectors and (if needed) computes ground truth.
  * Trains/builds **IVFFlat** and **HNSWFlat**.
  * Sweeps `nprobe` (IVFFlat) and `efSearch` (HNSW).
  * Measures recall@10, QPS, latency; records build time.
  * Writes one JSON per dataset.

* **`run_quant.py`**

  * Loads vectors and ground truth (or computes it).
  * Sweeps **IVFSQ** and **IVFPQ** over preset grids:

    * IVFSQ: `nprobe`
    * IVFPQ: `m`, `nprobe`, optional **OPQ**, optional **Refine**
  * Measures recall@10, QPS, latency; records training/add times and approximate RAM.
  * Writes JSON containing all runs.

* **`ivfpq_grid.py`**

  * Minimal grid runner to quickly test selected `m`×`nprobe` settings for IVFPQ.
  * Shares the same data-loading and metric conventions.

* **`plot_report.py`**

  * Generates:

    * Recall vs. `nprobe` and QPS vs. `nprobe` (IVFFlat)
    * Recall/QPS vs. `efSearch` (HNSW)
    * Recall vs. QPS scatter for IVFPQ and IVFSQ
    * A simple “winners at target recall” bar chart
  * Writes a short `summary.txt` and a compact PDF with the figures.

## Metrics

* **Recall@10:** fraction of queries whose top-10 results contain the true neighbors (from ground truth).
* **QPS:** queries per second over the full query set (after a short warmup).
* **Latency:** wall-clock search time per query batch divided by query count.
* **Build times:** training and add times for indexes that require them.
* **Approximate RAM:** process RSS at measurement time (best-effort).

All metrics are computed consistently across methods to ensure fair matched-recall comparisons.

## Summary of Findings (illustrative)

* **Baselines** establish the recall-throughput frontier per dataset.

  * Increasing `nprobe` (IVFFlat) monotonically improves recall but reduces QPS.
  * Increasing `efSearch` (HNSW) has a similar recall/throughput trade-off.

* **IVFSQ (SQ8)** often reaches the target recall with good QPS, particularly on higher-dimensional data (e.g., GIST-960), making it a strong, simple baseline for quantized indexes.

* **IVFPQ** benefits from **OPQ** and, when needed, **Refine** re-ranking to close the last recall gap while retaining high QPS. The optimal `m` and `nprobe` are dataset-dependent:

  * Larger `m` increases code resolution (better recall) at additional memory and training cost.
  * Higher `nprobe` improves recall but reduces QPS; OPQ can reduce the `nprobe` needed.
  * Refine can restore near-full precision on shortlisted candidates with small overhead.

* **Matched-recall selection** (e.g., 0.95@10): the repository includes helpers that pick the fastest configuration per method family at the target recall and summarize those “winners.”

## Design Choices

* **HDF5 I/O with key fallbacks**: the loaders accept either `base/query` or `train/test` and detect ground truth if present. This makes the runners robust across common dataset releases.
* **Consistent metric code paths**: identical warmup, search, and scoring logic across all index families.
* **Separation of concerns**: runners write JSON logs; the plotting stage consumes those logs to produce figures and summaries.

## Limitations

* The grids for IVFPQ and IVFSQ are finite; more exhaustive sweeps may find better corners.
* GPU FAISS variants are not included in this repository’s core runners.
* Approximate RAM measurement is best-effort and should be treated as indicative.

## Recommended Extensions

* **HNSW with PQ payloads (HNSWPQ)** for a space-efficient graph baseline.
* **Deeper OPQ/PQ sweeps** (vary `m`, `nbits`, and training sizes) and **multi-stage refine**.
* **GPU backends** for end-to-end comparisons on accelerators.
* **Recall at multiple k** and **recall-throughput curves** under fixed latency budgets.
* **Additional datasets** with different intrinsic dimensionality and cluster structure.

## Acknowledgments

This work relies on **FAISS** for indexing and search, standard **SIFT/GIST** workloads in HDF5 format, and common Python tools for data handling and plotting.
