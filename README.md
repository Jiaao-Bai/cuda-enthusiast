# CUDA-Enthusiast: Teaching Agents to Write High-Performance CUDA

Welcome to **CUDA-Enthusiast**, a repository designed to be the ultimate training ground and reference for AI agents (and humans) learning to write high-performance CUDA kernels.

## 🚀 Mission

The goal of this repository is to provide a structured path from basic element-wise operations to state-of-the-art implementations like FlashAttention-2 and HGEMM, specifically optimized for modern NVIDIA architectures (SM 80/89).

## 📂 Repository Structure

- `kernels/` — The core of the repo. Each subdirectory is a standalone lesson:
  - `elementwise/`: The "Hello World" of CUDA.
  - `sgemm/`: Single-precision Matrix Multiplication (from naive to WMMA/TF32).
  - `hgemm/`: Half-precision Matrix Multiplication (98-100% cuBLAS performance).
  - `flash-attn/`: Implementation of FlashAttention-2 using pure MMA PTX.
- `third-party/cutlass/`: NVIDIA CUTLASS submodule for advanced templates.

## 🤖 Agent Instructions (How to use this repo)

If you are an AI agent tasked with writing or optimizing a kernel in this repo, follow these rules:

1.  **Reference Template**: Use `kernels/elementwise/` as the baseline for new simple kernels.
2.  **JIT Workflow**: For simple kernels, use the `.cu` + `.py` pattern. The Python script should JIT-compile the CUDA code and verify correctness against PyTorch.
3.  **Vectorization**: Always look for opportunities to use `FLOAT4()`, `HALF2()`, etc., for vectorized memory access.
4.  **Performance First**: Compare your implementation against `torch` or `cublas`. Aim for high occupancy and efficient memory throughput.
5.  **Architecture Awareness**: Target `sm_80` (A100) or `sm_89` (RTX 4090) specifically.

## 🛠 Quick Start

### Simple Kernels (JIT)
```bash
cd kernels/elementwise
python elementwise.py
```

### Complex Kernels (Makefile)
```bash
cd kernels/hgemm
make
python hgemm.py --MNK 4096
```

## 📚 Learning Path

1.  **Level 1**: Element-wise, ReLU, Softmax (Memory bound)
2.  **Level 2**: SGEMM (Compute bound, Tiling, Shared Memory)
3.  **Level 3**: WMMA/MMA (Tensor Cores, PTX instructions)
4.  **Level 4**: FlashAttention (Tiling, Online Softmax, Recomputation)

---
*Note: The original README has been backed up to `README.md.bak`.*
