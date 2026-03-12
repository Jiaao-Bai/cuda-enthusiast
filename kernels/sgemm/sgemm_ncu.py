# Usage:
#   python3 sgemm_ncu.py                                           # 默认 sgemm_cublas_tf32, 8192x8192x8192
#   python3 sgemm_ncu.py --kernel sgemm_naive_f32                  # 换 kernel
#   python3 sgemm_ncu.py --kernel sgemm_cublas --M 4096 --N 4096 --K 4096  # 自定义尺寸
#   python3 sgemm_ncu.py --kernel sgemm_wmma_m16n16k8_mma4x2_warp2x4_stages --stages 3  # staged kernel
#   python3 sgemm_ncu.py --iters 10                                # 多次迭代测 TFLOPS
#
# ncu profiling:
#   ncu --launch-skip 1 --launch-count 1 --set full -o profile python3 sgemm_ncu.py
#   ncu --launch-skip 1 --launch-count 1 --set full -o profile python3 sgemm_ncu.py --kernel sgemm_naive_f32

import argparse
import time

import torch
from torch.utils.cpp_extension import load

torch.set_grad_enabled(False)

lib = load(
    name="sgemm_lib",
    sources=[
        "sgemm.cu",
        "sgemm_async.cu",
        "sgemm_wmma_tf32_stage.cu",
        "sgemm_cublas.cu",
    ],
    extra_cuda_cflags=[
        "-O3",
        "-U__CUDA_NO_HALF_OPERATORS__",
        "-U__CUDA_NO_HALF_CONVERSIONS__",
        "-U__CUDA_NO_HALF2_OPERATORS__",
        "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
        "--expt-relaxed-constexpr",
        "--expt-extended-lambda",
        "--use_fast_math",
    ],
    extra_cflags=["-std=c++17"],
)

# 所有可选 kernel，名字 -> (函数, 是否需要 stages 参数)
KERNELS = {
    "sgemm_naive_f32":                             (lib.sgemm_naive_f32, False),
    "sgemm_t_8x8_sliced_k_f32x4":                 (lib.sgemm_t_8x8_sliced_k_f32x4, False),
    "sgemm_t_8x8_sliced_k_f32x4_bcf":             (lib.sgemm_t_8x8_sliced_k_f32x4_bcf, False),
    "sgemm_t_8x8_sliced_k_f32x4_bcf_dbuf":        (lib.sgemm_t_8x8_sliced_k_f32x4_bcf_dbuf, False),
    "sgemm_cublas":                                (lib.sgemm_cublas, False),
    "sgemm_wmma_m16n16k8_mma4x2_warp2x4_stages":  (lib.sgemm_wmma_m16n16k8_mma4x2_warp2x4_stages, True),
    "sgemm_wmma_m16n16k8_mma4x2_warp2x4_stages_dsmem": (lib.sgemm_wmma_m16n16k8_mma4x2_warp2x4_stages_dsmem, True),
    "sgemm_cublas_tf32":                           (lib.sgemm_cublas_tf32, False),
}


def main():
    parser = argparse.ArgumentParser(
        description="sgemm ncu profiling helper",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--kernel", type=str, default="sgemm_cublas_tf32",
        help="kernel name to profile, available:\n  " + "\n  ".join(KERNELS.keys()),
    )
    parser.add_argument("--M", type=int, default=8192)
    parser.add_argument("--N", type=int, default=8192)
    parser.add_argument("--K", type=int, default=8192)
    parser.add_argument("--stages", type=int, default=2, help="pipeline stages (only for staged kernels)")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--iters", type=int, default=1, help="iterations for tflops measurement")
    args = parser.parse_args()

    assert args.kernel in KERNELS, (
        f"unknown kernel: {args.kernel}\navailable: {list(KERNELS.keys())}"
    )

    M, N, K = args.M, args.N, args.K
    func, need_stages = KERNELS[args.kernel]

    a = torch.randn((M, K), dtype=torch.float).cuda()
    b = torch.randn((K, N), dtype=torch.float).cuda()
    c = torch.randn((M, N), dtype=torch.float).cuda()
    torch.cuda.synchronize()

    def call():
        if need_stages:
            func(a, b, c, args.stages, False, 1)
        else:
            func(a, b, c)

    # warmup
    for _ in range(args.warmup):
        call()
    torch.cuda.synchronize()

    # timed run
    start = time.time()
    for _ in range(args.iters):
        call()
    torch.cuda.synchronize()
    elapsed_ms = (time.time() - start) * 1000
    mean_ms = elapsed_ms / args.iters

    tflops = (2 * M * N * K) * 1e-9 / mean_ms
    print(f"[{args.kernel}] M={M}, N={N}, K={K}, "
          f"time={mean_ms:.4f}ms, TFLOPS={tflops:.2f}")


if __name__ == "__main__":
    main()
