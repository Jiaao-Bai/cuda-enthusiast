#include <cuda_runtime.h>
// softmax ((q @ k^t) * (1 / sqrt(d))) @ v
// softmax(Q @ K^T / sqrt(d)) @ V
__global__ void softmax_attention(const float* Q, const float* K,
                                  const float* V, float* output, int M, int N,
                                  int d, float scaled) {
    const float* q_ptr = Q + blockIdx.x * d;
    const float* k_ptr;
    const float* v_ptr;
    float* output_ptr = output + blockIdx.x * d;

    int stride_base = 1;
    while (stride_base < d) stride_base <<= 1;
    stride_base >>= 1;

    extern __shared__ float smem[];
    float* smem_d_ptr = smem;
    float* smem_n_ptr = smem + d;

    //(q @ k^t) * (1 / sqrt(d))
    for (int i = 0; i < N; i++) {
        k_ptr = K + i * d;
        smem_d_ptr[threadIdx.x] = q_ptr[threadIdx.x] * k_ptr[threadIdx.x];
        __syncthreads();
        for (int stride = stride_base; stride > 0; stride >>= 1) {
            if (threadIdx.x < stride && (threadIdx.x + stride) < d) {
                smem_d_ptr[threadIdx.x] += smem_d_ptr[threadIdx.x + stride];
            }
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            smem_n_ptr[i] = smem_d_ptr[threadIdx.x] * scaled;
        }
    }
    //make sure smem_n_ptr is ready
    __syncthreads();

    // softmax (smem_n_ptr)
    // find max smem_n_ptr
    float max = -INFINITY;
    float sum = 0;

    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        max = fmaxf(max, smem_n_ptr[i]);
    }
    smem_d_ptr[threadIdx.x] = max;
    __syncthreads();
    for (int stride = stride_base; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride && (threadIdx.x + stride) < d) {
            smem_d_ptr[threadIdx.x] = 
                fmaxf(smem_d_ptr[threadIdx.x], smem_d_ptr[threadIdx.x + stride]);
        }
        __syncthreads();
    }
    max = smem_d_ptr[0];

    //sum(exp(smem_n_ptr[i] - max))
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        smem_n_ptr[i] = expf(smem_n_ptr[i] - max);
        sum += smem_n_ptr[i];
    }
    smem_d_ptr[threadIdx.x] = sum;
    __syncthreads();
    for (int stride = stride_base; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride && (threadIdx.x + stride) < d) {
            smem_d_ptr[threadIdx.x] += smem_d_ptr[threadIdx.x + stride];
        }
        __syncthreads();
    }
    sum = smem_d_ptr[0];

    // smem_n_ptr[i] / sum
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        smem_n_ptr[i] /= sum;
    }
    __syncthreads();

    // smem_n_ptr[i] @ V
    sum = 0;
    for (int i = 0; i < N; i++) {
        v_ptr = V + i * d;
        sum += smem_n_ptr[i] * v_ptr[threadIdx.x];
    }

    //write back result
    output_ptr[threadIdx.x] = sum;
}

// Q, K, V, output are device pointers
extern "C" void solve(const float* Q, const float* K, const float* V,
                       float* output, int M, int N, int d) {
  float scaled = 1.0f / sqrtf(d);
  int grid = M;
  int block = d;
  int smem = (d + N) * sizeof(float);
  softmax_attention<<<grid, block, smem>>>(Q, K, V, output, M, N, d, scaled);
  return;
}
