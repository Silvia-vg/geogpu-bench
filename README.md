# GeoGPU-Bench

Reproducible benchmarking and GPU-porting prototype for meteorological and geoanthropological time-series workflows (inspired by lag and rolling-window feature engineering from my B.Sc. physics thesis).

## Status
- [x] Environment baseline documented (CPU runtime)
- [x] CPU reference implementation (`lags` + rolling mean)
- [ ] GPU port (`CuPy` / `Numba CUDA` / `PyTorch`) & numerical parity tests
- [ ] Profiling, memory/transfer breakdown, and scaling benchmarks
- [ ] Optional ML/LLM inference note & Slurm template

## Reference Environment (Current)
- **OS:** Linux (`x86_64`, `glibc 2.39`)
- **CPU:** Intel(R) Xeon @ 2.20 GHz (2 visible cores)
- **RAM:** ~12 GiB total (~11 GiB available, 0 B swap)
- **Python:** 3.13.18
- **Key packages:** NumPy 2.4.6, PyTorch 2.14.1+cpu (`CUDA available: False`)
- **GPU target:** NVIDIA Tesla T4 (pending queue availability in Colab / fallback to Kaggle)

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
