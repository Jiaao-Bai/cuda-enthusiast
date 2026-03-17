# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

CUDA-Enthusiast is a collection of 200+ CUDA kernel implementations with PyTorch bindings, organized as a learning resource. It covers Tensor/CUDA Cores across FP32/TF32/FP16/BF16/FP8 data types. The two flagship components are HGEMM (achieving 98-100% of cuBLAS performance) and FlashAttention-2 using pure MMA PTX instructions.

## Repository Structure

- `kernels/` — All CUDA kernel implementations, each in its own subdirectory (e.g., `elementwise/`, `softmax/`, `sgemm/`, `hgemm/`, `flash-attn/`)
- `third-party/cutlass/` — NVIDIA CUTLASS submodule (used by hgemm and flash-attn)
- `ffpa-attn/`, `HGEMM/` — Git submodules for standalone repos

## Kernel Pattern

Each kernel directory follows a consistent pattern:
- `<name>.cu` — CUDA kernel implementations with PyTorch C++ extension bindings (`torch/extension.h`, pybind11 `PYBIND11_MODULE`)
- `<name>.py` — Python benchmark/test script that JIT-compiles the `.cu` file via `torch.utils.cpp_extension.load()` and compares against PyTorch reference

**Simple kernels** (elementwise, relu, softmax, etc.): single `.cu` + `.py` pair, compiled at runtime via PyTorch JIT.

**Complex kernels** (hgemm, flash-attn): have `makefile`, `setup.py`, `pybind/` directory, `utils/` headers, and multiple `.cu` variants organized into subdirectories (`mma/basic/`, `mma/swizzle/`, `cutlass/`, `wmma/`, `naive/`).

## Build & Run Commands

### Simple kernels (JIT-compiled via PyTorch)
```bash
cd kernels/<name>
python <name>.py          # JIT-compiles .cu and runs benchmark
```
Common CUDA flags used: `-O3 -U__CUDA_NO_HALF_OPERATORS__ -U__CUDA_NO_HALF_CONVERSIONS__ -U__CUDA_NO_HALF2_OPERATORS__ -U__CUDA_NO_BFLOAT16_CONVERSIONS__ --expt-relaxed-constexpr --expt-extended-lambda --use_fast_math`

### HGEMM (makefile-based)
```bash
cd kernels/hgemm
make                      # Build all default targets
make mma_tn_89            # Build specific target for SM 89
make mma_tn_89_debug      # Debug build with -DHGEMM_MMA_DEBUG
make clean
# Or via PyTorch extension:
python hgemm.py --MNK 4096 --warmup 2 --iters 10
```

### Flash-Attention (makefile-based)
```bash
cd kernels/flash-attn
# Similar makefile structure to hgemm
```

### HGEMM/Flash-Attn setup.py install
```bash
cd kernels/hgemm   # or kernels/flash-attn
python setup.py install
```

## Formatting & Pre-commit

- **C++/CUDA**: clang-format v18 with `--style=file` (no `.clang-format` file in repo; `third-party/`, `slides/` excluded via `.clang-format-ignore`)
- **Python**: black (line-length=80), isort
- **Notebooks**: nbstripout (keeps output)
- Pre-commit also checks: trailing whitespace, end-of-file fixer, large files, merge conflicts, private keys, no-commit-to-branch (main)

```bash
pip3 install pre-commit
pre-commit install
pre-commit run --all-files
```

## Key Architecture Details

- NVCC target architectures: `sm_80` (A100/A30/L20) and `sm_89` (RTX 4090/Ada)
- C++ standard: C++17
- CUTLASS include paths: `third-party/cutlass/include` and `third-party/cutlass/tools/util/include`
- HGEMM makefile flags: `-O2`, `--expt-relaxed-constexpr`, `-lcublas`
- Common CUDA macros: `FLOAT4()`, `HALF2()`, `BFLOAT2()`, `LDST128BITS()`, `INT4()` for vectorized memory access
- Submodules must be initialized: `git submodule update --init --recursive --force`

## Contributing a New Kernel

Follow `kernels/elementwise/` as the reference template. Create a directory under `kernels/` with a `.cu` file (with pybind11 bindings) and a `.py` benchmark script.
