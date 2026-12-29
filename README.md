# GeoGPU-Bench

**CPU vs GPU benchmarking for environmental and geoanthropological time-series workflows.**

GeoGPU-Bench is a personal research software project exploring GPU-accelerated computing for scientific time-series workflows. It implements and benchmarks feature extraction on synthetic environmental time-series data using CPU (NumPy) and GPU (PyTorch with CUDA).

The project is inspired by lag and rolling-window feature engineering from my B.Sc. Physics thesis and aims to explore performance, numerical consistency, memory usage, and data-transfer overhead in GPU-accelerated scientific computing.

## Project Objectives

- Implement a CPU reference for time-series feature extraction.
- Port the computation to a GPU using PyTorch and CUDA.
- Compare CPU and GPU execution times across increasing dataset sizes.
- Measure host-to-device (H2D), GPU computation, and device-to-host (D2H) transfer times.
- Monitor GPU memory consumption.
- Check numerical consistency between CPU and GPU outputs.
- Identify potential performance bottlenecks.

## Implemented Features

The benchmark processes synthetic environmental time-series data with 8,760 hourly observations per site.

Two features are calculated:

- **24-hour lag:** retrieves the value from 24 time steps earlier.
- **24-hour rolling mean:** calculates a moving average over a 24-hour window.

### Implementations

| Component | Technology |
|---|---|
| CPU reference | Python, NumPy |
| GPU implementation | PyTorch with CUDA |
| GPU hardware | NVIDIA Tesla T4 |
| Data generation | NumPy |
| Benchmark analysis and visualization | Python, Pandas, Matplotlib |

The GPU implementation uses CUDA-enabled PyTorch operations, including cumulative sums for rolling-window calculations.

## Benchmark Environment

The experiments were conducted using Google Colab.

**GPU environment**
- GPU: NVIDIA Tesla T4
- Available GPU memory: approximately 14.56 GiB
- CUDA: available through the Colab GPU runtime
- GPU framework: PyTorch

**CPU reference environment**

The CPU implementation was benchmarked separately from the GPU experiment. Environment and package information are documented in the corresponding notebook.

Exact software versions and hardware information should be recorded alongside the benchmark results for reproducibility.

## Benchmark Methodology

The implementations were evaluated using four dataset sizes:

- 100 sites
- 500 sites
- 2,000 sites
- 5,000 sites

Each site contains 8,760 hourly observations.

The GPU benchmark separates execution time into:

- **H2D:** transfer from host memory to GPU memory.
- **Compute:** GPU feature calculation.
- **D2H:** transfer of results back to host memory.
- **End-to-end:** total GPU execution time, including transfers.

CUDA events and synchronization are used for GPU timing to account for asynchronous CUDA execution.

Peak GPU memory consumption is also recorded.

## Results

### CPU vs GPU performance

| Sites | CPU (ms) | GPU compute (ms) | GPU end-to-end (ms) | Speedup |
|---:|---:|---:|---:|---:|
| 100 | 12.28 | 0.77 | 3.67 | 3.35x |
| 500 | 104.00 | 2.82 | 15.13 | 6.87x |
| 2,000 | 526.64 | 10.37 | 113.07 | 4.66x |
| 5,000 | 942.23 | 24.67 | 281.14 | 3.35x |

Speedup is calculated as CPU execution time divided by GPU end-to-end execution time.

The GPU implementation outperformed the CPU reference across all tested dataset sizes, including host-to-device and device-to-host transfers.

### GPU transfer and computation breakdown

| Sites | H2D (ms) | Compute (ms) | D2H (ms) | Total (ms) | Peak VRAM (MiB) |
|---:|---:|---:|---:|---:|---:|
| 100 | 0.98 | 0.77 | 1.91 | 3.67 | 36.7 |
| 500 | 3.86 | 2.82 | 8.45 | 15.13 | 186.1 |
| 2,000 | 15.03 | 10.37 | 87.68 | 113.07 | 736.5 |
| 5,000 | 37.16 | 24.67 | 219.31 | 281.14 | 1840.5 |

### Performance observations

The experiments show that:

- GPU execution is faster than the CPU reference for all tested dataset sizes.
- GPU speedup does not increase monotonically with dataset size.
- Device-to-host transfers become a significant component of total GPU execution time at larger scales.
- At 5,000 sites, D2H transfer time dominates the GPU execution breakdown.

These results suggest that data movement is an important performance limitation in the current implementation.

Keeping intermediate data on the GPU and reducing unnecessary transfers are potential optimization strategies for future work.

## Numerical Validation

The project includes CPU/GPU output comparisons to check numerical consistency for the lag and rolling-mean features.

The cumulative sum used in the GPU rolling-mean implementation uses float64 accumulation, while the input and output data use float32.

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

The notebooks contain the data generation, CPU and GPU implementations, benchmarking procedures, and result analysis.

To reproduce the experiments:

1. Open `notebooks/geocpu.ipynb` and execute the CPU benchmark.
2. Open `notebooks/geogpu.ipynb` in a Google Colab GPU runtime and execute the GPU benchmark.
3. Run `notebooks/Results_Visualization.ipynb` to load the saved results and generate the CPU/GPU comparison.

A CUDA-capable NVIDIA GPU is required to reproduce the GPU experiment.

## Limitations and Future Work

This project is an initial GPU-porting and benchmarking prototype.

Potential extensions include:

- Testing larger datasets and additional scaling scenarios.
- Reducing host-device data transfers.
- Exploring custom GPU kernels with Numba CUDA or CUDA C++.
- Profiling GPU execution in greater detail.
- Evaluating performance on HPC systems using Slurm.
- Exploring GPU acceleration for additional scientific workloads.

## Author

Personal research software project developed to explore GPU-accelerated scientific computing, performance benchmarking, and reproducible computational workflows.
