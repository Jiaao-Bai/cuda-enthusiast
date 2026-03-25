#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <float.h>
#include <stdio.h>
#ifdef BUILD_TORCH_EXTENSION
#include <torch/extension.h>
#endif

// ============================================================
// Naive Attention Kernel
// O = softmax(Q @ K^T / sqrt(d)) @ V
//
// Layout: [batch, num_heads, seq_len, head_dim] — all row-major
//
// Grid : (batch * num_heads * seq_len) blocks  — one block per query row
// Block: head_dim threads  (assumed <= 1024 and power of 2)
// ============================================================

template <int kHeadDim>
__global__ void naive_attention_kernel(
    const half* __restrict__ Q,   // [B, H, N, D]
    const half* __restrict__ K,   // [B, H, N, D]
    const half* __restrict__ V,   // [B, H, N, D]
    half*       __restrict__ O,   // [B, H, N, D]
    int N,                        // seq_len
    float scale)                  // 1 / sqrt(head_dim)
{
    // ----------------------------------------------------------
    // 1. Figure out which query row this block is responsible for
    // ----------------------------------------------------------
    const int q_idx  = blockIdx.x;          // flat index: batch * H * N + head * N + row
    const int tid    = threadIdx.x;         // one thread per head_dim element

    // Base pointers for this (batch, head) slice
    // blockIdx.x encodes: batch*H*N + head*N + q_row
    // The slice base is just (blockIdx.x / N) * N * kHeadDim in Q/K/V
    const int slice  = q_idx / N;           // which (batch, head) pair
    const int q_row  = q_idx % N;           // which query row within that slice

    const half* q_ptr = Q + slice * N * kHeadDim + q_row * kHeadDim;  // shape [kHeadDim]
    const half* k_ptr = K + slice * N * kHeadDim;                      // shape [N, kHeadDim]
    const half* v_ptr = V + slice * N * kHeadDim;                      // shape [N, kHeadDim]
    half*       o_ptr = O + slice * N * kHeadDim + q_row * kHeadDim;  // shape [kHeadDim]

    // ----------------------------------------------------------
    // Shared memory layout:
    //   s_scores [N]         — raw dot products (before softmax)
    //   s_reduce [kHeadDim]  — reused for block reductions
    // ----------------------------------------------------------
    extern __shared__ float smem[];
    float* s_scores = smem;               // [N]
    float* s_reduce = smem + N;           // [kHeadDim]  — for block reduce

    // ----------------------------------------------------------
    // Step 1: s_scores[k] = dot(Q[q_row], K[k]) * scale,  for k in [0, N)
    //
    // Each key row k is handled sequentially in the outer loop.
    // Inside, threads split the head_dim dimension: thread tid
    // accumulates q[tid] * k[tid], then we block-reduce to get the dot product.
    // ----------------------------------------------------------
    for (int k = 0; k < N; k++) {
        const half* k_row = k_ptr + k * kHeadDim;

        // Each thread computes one element of the dot product
        float partial = (float)q_ptr[tid] * (float)k_row[tid];

        // Block reduce: sum across all kHeadDim threads
        s_reduce[tid] = partial;
        __syncthreads();

        // Tree reduction within the block
        for (int stride = kHeadDim / 2; stride > 0; stride >>= 1) {
            if (tid < stride)
                s_reduce[tid] += s_reduce[tid + stride];
            __syncthreads();
        }

        // tid=0 writes the final dot product
        if (tid == 0)
            s_scores[k] = s_reduce[0] * scale;
        __syncthreads();
    }

    // ----------------------------------------------------------
    // Step 2a: Find global max for numerical stability
    //
    // Each thread takes a strided slice of s_scores, finds local max,
    // then we block-reduce to find the global max.
    // ----------------------------------------------------------
    float local_max = -FLT_MAX;
    for (int k = tid; k < N; k += kHeadDim)
        local_max = fmaxf(local_max, s_scores[k]);

    s_reduce[tid] = local_max;
    __syncthreads();

    for (int stride = kHeadDim / 2; stride > 0; stride >>= 1) {
        if (tid < stride)
            s_reduce[tid] = fmaxf(s_reduce[tid], s_reduce[tid + stride]);
        __syncthreads();
    }
    float global_max = s_reduce[0];  // broadcast: all threads read same value
    __syncthreads();

    // ----------------------------------------------------------
    // Step 2b: exp(score - max) and sum
    //
    // Each thread handles a strided slice, overwrites s_scores in place.
    // ----------------------------------------------------------
    float local_sum = 0.0f;
    for (int k = tid; k < N; k += kHeadDim) {
        float e = expf(s_scores[k] - global_max);
        s_scores[k] = e;
        local_sum += e;
    }

    s_reduce[tid] = local_sum;
    __syncthreads();

    for (int stride = kHeadDim / 2; stride > 0; stride >>= 1) {
        if (tid < stride)
            s_reduce[tid] += s_reduce[tid + stride];
        __syncthreads();
    }
    float global_sum = s_reduce[0];
    __syncthreads();

    // ----------------------------------------------------------
    // Step 3: O[q_row, tid] = sum_k( softmax[k] * V[k, tid] )
    //
    // Thread tid is responsible for output dimension tid.
    // It walks over all N key/value rows and accumulates.
    // ----------------------------------------------------------
    float out = 0.0f;
    for (int k = 0; k < N; k++) {
        float w = s_scores[k] / global_sum;           // normalized softmax weight
        out += w * (float)v_ptr[k * kHeadDim + tid];  // V[k, tid]
    }

    o_ptr[tid] = (half)out;
}

// ============================================================
// Host launcher
// ============================================================
void naive_attention_forward(
    const half* Q, const half* K, const half* V, half* O,
    int batch, int num_heads, int seq_len, int head_dim)
{
    const float scale   = 1.0f / sqrtf((float)head_dim);
    const int   grid    = batch * num_heads * seq_len;  // one block per query row
    const int   block   = head_dim;                     // one thread per head_dim element
    // smem: s_scores[N] + s_reduce[kHeadDim], all float
    const size_t smem   = (seq_len + head_dim) * sizeof(float);

    switch (head_dim) {
        case 32:
            naive_attention_kernel<32> <<<grid, block, smem>>>(Q, K, V, O, seq_len, scale);
            break;
        case 64:
            naive_attention_kernel<64> <<<grid, block, smem>>>(Q, K, V, O, seq_len, scale);
            break;
        case 128:
            naive_attention_kernel<128><<<grid, block, smem>>>(Q, K, V, O, seq_len, scale);
            break;
        default:
            printf("Unsupported head_dim: %d (use 32, 64, or 128)\n", head_dim);
            return;
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
        printf("CUDA error: %s\n", cudaGetErrorString(err));
}

// ============================================================
// Minimal test (compile with: nvcc -o test naive_attention.cu)
// ============================================================
int main() {
    const int B = 1, H = 1, N = 64, D = 64;
    const int total = B * H * N * D;

    half *hQ, *hK, *hV, *hO;
    half *dQ, *dK, *dV, *dO;

    hQ = new half[total]; hK = new half[total];
    hV = new half[total]; hO = new half[total];

    // Fill with small random values
    for (int i = 0; i < total; i++) {
        hQ[i] = (half)(((float)(rand() % 100) / 100.0f) - 0.5f);
        hK[i] = (half)(((float)(rand() % 100) / 100.0f) - 0.5f);
        hV[i] = (half)(((float)(rand() % 100) / 100.0f) - 0.5f);
    }

    cudaMalloc(&dQ, total * sizeof(half));
    cudaMalloc(&dK, total * sizeof(half));
    cudaMalloc(&dV, total * sizeof(half));
    cudaMalloc(&dO, total * sizeof(half));

    cudaMemcpy(dQ, hQ, total * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemcpy(dK, hK, total * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemcpy(dV, hV, total * sizeof(half), cudaMemcpyHostToDevice);

    naive_attention_forward(dQ, dK, dV, dO, B, H, N, D);
    cudaDeviceSynchronize();

    cudaMemcpy(hO, dO, total * sizeof(half), cudaMemcpyDeviceToHost);

    printf("O[0..7]: ");
    for (int i = 0; i < 8; i++) printf("%.4f ", (float)hO[i]);
    printf("\n");
    printf("Done.\n");

    delete[] hQ; delete[] hK; delete[] hV; delete[] hO;
    cudaFree(dQ); cudaFree(dK); cudaFree(dV); cudaFree(dO);
    return 0;
}

// ============================================================
// PyTorch binding
// ============================================================
#ifdef BUILD_TORCH_EXTENSION
torch::Tensor naive_attention_forward_pt(
    torch::Tensor Q, torch::Tensor K, torch::Tensor V)
{
    TORCH_CHECK(Q.is_cuda() && K.is_cuda() && V.is_cuda(),
                "Q, K, V must be CUDA tensors");
    TORCH_CHECK(Q.scalar_type() == torch::kHalf,
                "Only FP16 is supported");
    TORCH_CHECK(Q.dim() == 4, "Expected [B, H, N, D] layout");

    const int B = Q.size(0), H = Q.size(1);
    const int N = Q.size(2), D = Q.size(3);
    auto O = torch::empty_like(Q);

    naive_attention_forward(
        reinterpret_cast<half*>(Q.data_ptr<at::Half>()),
        reinterpret_cast<half*>(K.data_ptr<at::Half>()),
        reinterpret_cast<half*>(V.data_ptr<at::Half>()),
        reinterpret_cast<half*>(O.data_ptr<at::Half>()),
        B, H, N, D);

    return O;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("naive_attention_forward", &naive_attention_forward_pt,
          "Naive attention forward pass (CUDA, FP16)");
}
#endif  // BUILD_TORCH_EXTENSION
