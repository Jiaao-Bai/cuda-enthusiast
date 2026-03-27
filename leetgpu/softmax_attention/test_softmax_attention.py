import torch
import ctypes
import tempfile
import subprocess
import os
import math

def compile_kernel():
    src = os.path.join(os.path.dirname(__file__), "softmax_attention.cu")
    out = os.path.join(tempfile.gettempdir(), "softmax_attention.so")
    subprocess.run(
        ["nvcc", "-shared", "-Xcompiler", "-fPIC", "-o", out, src],
        check=True,
    )
    return ctypes.CDLL(out)

def reference_attention(Q, K, V):
    d = Q.shape[1]
    scores = Q @ K.T / math.sqrt(d)
    weights = torch.softmax(scores, dim=-1)
    return weights @ V

def test(M, N, d, lib, atol=1e-3, rtol=1e-3):
    Q = torch.randn(M, d, device="cuda", dtype=torch.float32)
    K = torch.randn(N, d, device="cuda", dtype=torch.float32)
    V = torch.randn(N, d, device="cuda", dtype=torch.float32)
    output = torch.zeros(M, d, device="cuda", dtype=torch.float32)

    lib.solve(
        ctypes.c_void_p(Q.data_ptr()),
        ctypes.c_void_p(K.data_ptr()),
        ctypes.c_void_p(V.data_ptr()),
        ctypes.c_void_p(output.data_ptr()),
        ctypes.c_int(M),
        ctypes.c_int(N),
        ctypes.c_int(d),
    )
    torch.cuda.synchronize()

    ref = reference_attention(Q, K, V)
    if torch.allclose(output, ref, atol=atol, rtol=rtol):
        print(f"  PASS  M={M}, N={N}, d={d}, max_diff={torch.max(torch.abs(output - ref)).item():.6f}")
    else:
        print(f"  FAIL  M={M}, N={N}, d={d}, max_diff={torch.max(torch.abs(output - ref)).item():.6f}")

if __name__ == "__main__":
    print("Compiling kernel...")
    lib = compile_kernel()
    print("Running tests...")
    test(1, 1, 64, lib)
    test(4, 4, 64, lib)
    test(8, 16, 64, lib)
    test(16, 32, 128, lib)
    test(32, 64, 128, lib)
    test(1, 128, 256, lib)
