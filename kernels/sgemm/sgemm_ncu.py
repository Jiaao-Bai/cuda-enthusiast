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

M, N, K = 8192, 8192, 8192

a = torch.randn((M, K), dtype=torch.float).cuda()
b = torch.randn((K, N), dtype=torch.float).cuda()
c = torch.randn((M, N), dtype=torch.float).cuda()
torch.cuda.synchronize()

# warmup
lib.sgemm_cublas_tf32(a, b, c)
torch.cuda.synchronize()

# 只跑一次，供 ncu 采样
lib.sgemm_cublas_tf32(a, b, c)
torch.cuda.synchronize()

print("done")
