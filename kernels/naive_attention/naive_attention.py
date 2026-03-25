import torch
import torch.nn.functional as F
from torch.utils.cpp_extension import load

torch.set_grad_enabled(False)

lib = load(
    name="naive_attention",
    sources=["naive_attention.cu"],
    extra_cuda_cflags=[
        "-O2",
        "-U__CUDA_NO_HALF_OPERATORS__",
        "-U__CUDA_NO_HALF_CONVERSIONS__",
        "--expt-relaxed-constexpr",
    ],
    extra_cflags=["-std=c++17", "-DBUILD_TORCH_EXTENSION"],
    verbose=False,
)


def run_test(B, H, N, D, atol=1e-2):
    Q = torch.randn(B, H, N, D, device="cuda", dtype=torch.float16)
    K = torch.randn(B, H, N, D, device="cuda", dtype=torch.float16)
    V = torch.randn(B, H, N, D, device="cuda", dtype=torch.float16)

    out_kernel = lib.naive_attention_forward(Q, K, V)
    out_ref = F.scaled_dot_product_attention(Q, K, V)

    max_diff = (out_kernel.float() - out_ref.float()).abs().max().item()
    passed = max_diff < atol
    status = "PASS" if passed else "FAIL"
    print(f"[{status}] B={B},H={H},N={N},D={D}  max_diff={max_diff:.6f}")
    return passed


print("naive attention vs F.scaled_dot_product_attention")
print("-" * 55)
all_pass = True
for B, H, N, D in [
    (1, 1, 64, 64),
    (1, 1, 128, 64),
    (2, 4, 64, 128),
    (1, 8, 256, 32),
]:
    all_pass &= run_test(B, H, N, D)

print("-" * 55)
print("All tests passed!" if all_pass else "Some tests FAILED.")
