# GeoGPU-Bench

CPU vs. GPU benchmarking prototype for environmental and geoanthropological time-series workflows.

`GeoGPU-Bench` is an exploratory, AI-assisted personal research software project investigating GPU-accelerated feature extraction on synthetic environmental time-series data using CPU (NumPy) and GPU (PyTorch with CUDA). Inspired by lag and rolling-window feature engineering from my B.Sc. Physics thesis, it focuses on understanding performance trade-offs, numerical consistency, VRAM usage, and host-device transfer overhead rather than production-grade kernel engineering.

> **Authorship & Scope Note:** This repository is a learning and prototyping exercise built with LLM assistance for code drafting and iteration. My primary contributions are experimental design, benchmark interpretation, transfer-overhead analysis, and numerical validation; I do not claim production expertise in writing custom CUDA kernels from scratch.

## Project Objectives

- Build a CPU baseline for environmental time-series feature extraction.
- Evaluate an AI-assisted GPU prototype in PyTorch/CUDA and compare execution times across dataset scales.
- Separate host-to-device (H2D), GPU compute, and device-to-host (D2H) timings.
- Monitor peak GPU memory (VRAM) consumption.
- Verify numerical consistency between CPU and GPU outputs.
- Identify primary performance bottlenecks.

## Implemented Features

The benchmark generates synthetic environmental time-series data with **8,760 hourly observations per site** and computes:

- **24-hour lag:** value from 24 time steps earlier.
- **24-hour rolling mean:** moving average over a 24-hour window (using `float64` accumulation inside cumulative sums over `float32` inputs/outputs).

## Implementations & Environment

| Component | Details |
| :--- | :--- |
| CPU reference | Python, NumPy (benchmarked separately; exact versions in notebook) |
| GPU prototype | PyTorch with CUDA (cumulative sums for rolling-mean calculation) |
| Data generation | NumPy (synthetic series) |
| Analysis & plots | Python, Pandas, Matplotlib |
| GPU hardware | NVIDIA Tesla T4 (~14.56 GiB VRAM) in Google Colab |

Exact package versions, driver details, and runtime metadata should be logged alongside future runs for full reproducibility.

## Benchmark Methodology

Evaluated across four scales (**100, 500, 2,000, and 5,000 sites**, each with 8,760 hourly steps) using CUDA events and synchronization to account for asynchronous execution:

- **H2D:** host-to-GPU transfer time.
- **Compute:** GPU feature calculation time.
- **D2H:** GPU-to-host transfer time.
- **End-to-end:** total GPU time including transfers (`H2D + Compute + D2H`).
- **Speedup:** `CPU time / GPU end-to-end time`.
- **Peak VRAM:** maximum allocated GPU memory during the run.

## Results

### CPU vs. GPU Performance

| Sites | CPU (ms) | GPU Compute (ms) | GPU End-to-End (ms) | Speedup |
| ---: | ---: | ---: | ---: | ---: |
| 100 | 12.28 | 0.77 | 3.67 | 3.35x |
| 500 | 104.00 | 2.82 | 15.13 | 6.87x |
| 2,000 | 526.64 | 10.37 | 113.07 | 4.66x |
| 5,000 | 942.23 | 24.67 | 281.14 | 3.35x |

### GPU Transfer & Compute Breakdown

| Sites | H2D (ms) | Compute (ms) | D2H (ms) | Total (ms) | Peak VRAM (MiB) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 0.98 | 0.77 | 1.91 | 3.67 | 36.7 |
| 500 | 3.86 | 2.82 | 8.45 | 15.13 | 186.1 |
| 2,000 | 15.03 | 10.37 | 87.68 | 113.07 | 736.5 |
| 5,000 | 37.16 | 24.67 | 219.31 | 281.14 | 1840.5 |

### Key Observations

- End-to-end GPU execution is faster than the NumPy baseline across all tested sizes, though speedup is non-monotonic.
- At 5,000 sites, D2H transfer dominates total GPU time (~78% of end-to-end runtime), making data movement the main bottleneck in this prototype.
- Keeping intermediate tensors resident on GPU and reducing round-trips are the clearest next levers.

## Numerical Validation

CPU and GPU outputs are compared for both lag and rolling-mean features. Using `float64` accumulation inside the rolling-mean cumulative sum helps mitigate rounding drift relative to `float32` inputs/outputs.

## Repository Structure

```text
GeoGPU-Bench/
├── README.md
├── LICENSE
├── .gitignore
├── notebooks/
│   ├── geocpu.ipynb
│   ├── geogpu.ipynb
│   └── Results_Visualization.ipynb
└── results/
    ├── cpu/
    ├── gpu/
   └── cpu_gpu_comparison.png
```    
## Reproducibility

Requires a CUDA-capable GPU (tested on Colab T4):

1. Run `notebooks/geocpu.ipynb` to generate the CPU baseline.
2. Run `notebooks/geogpu.ipynb` on a GPU runtime for the PyTorch/CUDA benchmark.
3. Run `notebooks/Results_Visualization.ipynb` to aggregate results and regenerate `results/cpu_gpu_comparison.png`.

## Limitations & Future Work

- Synthetic data and single-GPU Colab runs (no multi-node or Slurm HPC evaluation yet).
- No custom kernels (Numba CUDA / CUDA C++) or low-level Nsight profiling yet.
- Future steps: test larger scales, minimize H2D/D2H transfers, add automated environment/version logging, and evaluate workflows on HPC infrastructure.
