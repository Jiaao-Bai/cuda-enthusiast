import time
from functools import partial
from typing import Optional

import torch
from torch.utils.cpp_extension import load

torch.set_grad_enabled(False)

# Load the CUDA kernel as a python module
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


def run_benchmark(
    perf_func: callable,
    a: torch.Tensor,
    b: torch.Tensor,
    tag: str,
    out: Optional[torch.Tensor] = None,
    stages: int = -1,
    swizzle: bool = False,
    swizzle_stride: int = 1,
    warmup: int = 2,
    iters: int = 20,
    show_all: bool = False,
):
    M, K, N = a.size(0), a.size(1), b.size(1)

    if M > 1024 or K >= 1024 or N > 1024:
        iters = 10

    if swizzle:
        swizzle_stride = int((int(N / 8) // 256) * 256)
        swizzle_stride = swizzle_stride if swizzle_stride >= 256 else 1
        swizzle = swizzle if swizzle_stride >= 256 else False
    else:
        swizzle_stride = 1

    def call():
        if stages > 1:
            perf_func(a, b, out, stages, swizzle, swizzle_stride)
        elif out is not None:
            perf_func(a, b, out)
        else:
            return perf_func(a, b)

    if out is not None:
        out.fill_(0)
    for _ in range(warmup):
        call()

    torch.cuda.synchronize()
    start = time.time()
    for _ in range(iters):
        result = call()
    torch.cuda.synchronize()
    elapsed_ms = (time.time() - start) * 1000
    mean_ms = elapsed_ms / iters

    if out is None:
        out = result

    out_val = out.flatten()[:2].detach().cpu().numpy().tolist()
    out_val = [f"{round(v, 8):<12}"[:10] for v in out_val]
    tflops = (2 * M * N * K) * 1e-9 / mean_ms
    swizzle_info = "NOOP" if swizzle_stride == 1 else swizzle_stride

    return tag, out_val, mean_ms, tflops, swizzle_info


def print_results(results):
    max_tflops = -1
    for tag, out_val, mean_ms, tflops, swizzle_info in results:
        label = f"out_{tag}"
        time_str = f"{mean_ms:<12.4f}"[:8]
        base = (
            f"{label:>35}: {out_val}, time:{time_str}ms, "
            f"swizzle: {swizzle_info:<4}, TFLOPS: {tflops:<6.2f}"
        )
        if tflops > max_tflops:
            if max_tflops > 0:
                improve = (tflops - max_tflops) / max_tflops * 100
            else:
                improve = 0
            max_tflops = tflops
            print(f"{base}(+{improve:.2f}%)")
        else:
            print(base)


def main():
    Ms = [4096, 8192, 16384]
    Ns = [4096, 8192, 16384]
    Ks = [2048, 4096, 8192]
    MAX_M, MAX_N, MAX_K = max(Ms), max(Ns), max(Ks)

    # Pre-allocate for fast profiling.
    A = torch.randn((MAX_M, MAX_K), dtype=torch.float).cuda()
    B = torch.randn((MAX_K, MAX_N), dtype=torch.float).cuda()
    C = torch.randn((MAX_M, MAX_N), dtype=torch.float).cuda()
    torch.cuda.synchronize()

    for M in Ms:
        for N in Ns:
            for K in Ks:
                print("-" * 130)
                print(" " * 55 + f"M={M}, N={N}, K={K}")
                a = A[:M, :K].contiguous()
                b = B[:K, :N].contiguous()
                c = C[:M, :N].contiguous()
                torch.cuda.synchronize()

                results = []

                """
                # CUDA Cores FP32
                # results.append(run_benchmark(lib.sgemm_naive_f32, a, b, "f32(naive)", c))
                results.append(run_benchmark(lib.sgemm_t_8x8_sliced_k_f32x4, a, b, "f32x4(t8x8sk)", c))
                results.append(run_benchmark(lib.sgemm_t_8x8_sliced_k_f32x4_bcf, a, b, "f32x4(t8x8bcf)", c))
                results.append(run_benchmark(lib.sgemm_t_8x8_sliced_k_f32x4_bcf_dbuf, a, b, "f32x4(t8x8dbuf)", c))
                results.append(run_benchmark(lib.sgemm_cublas, a, b, "f32(cublas)", c))
                results.append(run_benchmark(partial(torch.matmul, out=c), a, b, "f32_th"))
                """

                print("-" * 62 + "WMMA" + "-" * 64)
                for s in [2, 3, 4]:
                    results.append(
                        run_benchmark(
                            lib.sgemm_wmma_m16n16k8_mma4x2_warp2x4_stages,
                            a, b,
                            f"tf32(mma2x4+warp2x4+stage{s})",
                            c, stages=s,
                        )
                    )

                """
                for s in [2, 3]:
                    results.append(
                        run_benchmark(
                            lib.sgemm_wmma_m16n16k8_mma4x2_warp2x4_stages_dsmem,
                            a, b,
                            f"tf32(mma2x4+...+stage{s}+dsmem)",
                            c, stages=s,
                        )
                    )
                for s in [2, 3]:
                    results.append(
                        run_benchmark(
                            lib.sgemm_wmma_m16n16k8_mma4x2_warp2x4_stages,
                            a, b,
                            f"tf32(mma2x4+...+stage{s}+swizzle)",
                            c, stages=s, swizzle=True,
                        )
                    )
                for s in [2, 3]:
                    results.append(
                        run_benchmark(
                            lib.sgemm_wmma_m16n16k8_mma4x2_warp2x4_stages_dsmem,
                            a, b,
                            f"tf32(...+stage{s}+dsmem+swizzle)",
                            c, stages=s, swizzle=True,
                        )
                    )
                results.append(run_benchmark(lib.sgemm_cublas_tf32, a, b, "tf32(cublas+tf32)", c))
                """

                print_results(results)
                torch.cuda.synchronize()
                print("-" * 130)


if __name__ == "__main__":
    main()
