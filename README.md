# GeoGPU-Bench

Reproducible benchmarking and GPU-porting prototype for meteorological and geoanthropological time-series workflows (inspired by lag and rolling-window feature engineering from my B.Sc. physics thesis).

## Status
- [x] Environment baseline documented (CPU runtime)
- [x] CPU reference implementation (`lags` + rolling mean)
- [x] GPU target environment verified (`Tesla T4`, CUDA available)
- [ ] GPU port (`CuPy` / `Numba CUDA` / `PyTorch`) & numerical parity tests
- [ ] Profiling, memory/transfer breakdown, and scaling benchmarks
- [ ] Optional ML/LLM inference note & Slurm template

## Reference Environment (Current)
- **OS:** Linux (`x86_64`, `glibc 2.39`)
- **CPU:** Intel(R) Xeon @ 2.20 GHz (2 visible cores)
- **RAM:** ~12 GiB total (~11 GiB available, 0 B swap)
- **Python:** 3.13.18
- **Key packages:** NumPy 2.4.6, PyTorch 2.14.1+cpu (`CUDA available: False` on CPU runtime)
- **GPU target:** NVIDIA Tesla T4 (~14.56 GiB VRAM), CUDA available via Google Colab

## GPU Benchmark Status (Pending Run)
- **Contract:** `float32` input/output, `float64` cumulative sum (`lag=24`, `window=24`, `n_hours=8760`), separated H2D / compute (`torch.cuda.Event`) / D2H timing.
- **Artifacts to populate:** `results/gpu_scaling.csv` and `results/gpu_scaling_meta.json`.

| `n_sites` | `h2d_ms` | `compute_ms` | `d2h_ms` | `total_ms` | `peak_vram_mib` |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `100` | TBD | TBD | TBD | TBD | TBD |
| `500` | TBD | TBD | TBD | TBD | TBD |
| `2000` | TBD | TBD | TBD | TBD | TBD |
| `5000` | TBD | TBD | TBD | TBD | TBD |

## Planned Repository Layout
```text
geogpu-bench/
├── README.md
├── requirements.txt
├── src/
│   ├── __init__.py
│   ├── data.py
│   ├── cpu_baseline.py
│   └── gpu_kernels.py
├── benchmarks/
│   └── run_bench.py
├── tests/
│   └── test_parity.py
└── slurm/
    └── bench_t4.sbatch
