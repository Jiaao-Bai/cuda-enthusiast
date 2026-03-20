#include <algorithm>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <float.h>
#include <mma.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <torch/extension.h>
#include <torch/types.h>
#include <vector>

using namespace nvcuda;

#define WARP_SIZE 32
#define DEVICE_INLINE __device__ inline
#define HOST_DEVICE_INLINE __device__ __host__ inline
#define INT4(value) (reinterpret_cast<int4 *>(&(value))[0])
#define FLOAT4(value) (reinterpret_cast<float4 *>(&(value))[0])
#define HALF2(value) (reinterpret_cast<half2 *>(&(value))[0])
#define BFLOAT2(value) (reinterpret_cast<__nv_bfloat162 *>(&(value))[0])
#define LDST32BITS(value) (reinterpret_cast<half2 *>(&(value))[0])
#define LDST64BITS(value) (reinterpret_cast<float2 *>(&(value))[0])
#define LDST128BITS(value) (reinterpret_cast<float4 *>(&(value))[0])
#define CP_ASYNC_COMMIT_GROUP() asm volatile("cp.async.commit_group;\n" ::)
#define CP_ASYNC_WAIT_ALL() asm volatile("cp.async.wait_all;\n" ::)
#define CP_ASYNC_WAIT_GROUP(n)                                                 \
  asm volatile("cp.async.wait_group %0;\n" ::"n"(n))
// ca(cache all, L1 + L2): support 4, 8, 16 bytes, cg(cache global, L2): only
// support 16 bytes.
#define CP_ASYNC_CA(dst, src, bytes)                                           \
  asm volatile(                                                                \
      "cp.async.ca.shared.global.L2::128B [%0], [%1], %2;\n" ::"r"(dst),       \
      "l"(src), "n"(bytes))
#define CP_ASYNC_CG(dst, src, bytes)                                           \
  asm volatile(                                                                \
      "cp.async.cg.shared.global.L2::128B [%0], [%1], %2;\n" ::"r"(dst),       \
      "l"(src), "n"(bytes))
// Support A and B matrix with row-major inorder to compare with the kernels
// using CUDA Cores in sgemm.cu and sgemm_async.cu. also need flag when
// compiling.

HOST_DEVICE_INLINE
int div_ceil(int a, int b) { return (a % b != 0) ? (a / b + 1) : (a / b); }

// ============================================================================
// 可调参数说明及性能指标推导 (以默认配置为例)
// ============================================================================
//
// 【硬件固定参数】(TF32 WMMA m16n16k8, 不可调)
//   WMMA_M = 16, WMMA_N = 16, WMMA_K = 8
//
// 【可调参数】
//   BLOCK_WARPS_M: block内warp在M方向的排布数量 (默认4)
//   BLOCK_WARPS_N: block内warp在N方向的排布数量 (默认2)
//   WARP_TILES_M:  每个warp在M方向负责的WMMA tile数 (默认2)
//   WARP_TILES_N:  每个warp在N方向负责的WMMA tile数 (默认4)
//   A_PAD/B_PAD:   shared memory padding列数，缓解bank conflict (默认0)
//   K_STAGE:       异步拷贝流水线级数 (默认2, 即double buffer)
//
// 【Block Tile大小】
//   BLOCK_M = WMMA_M * BLOCK_WARPS_M * WARP_TILES_M = 16 * 4 * 2 = 128
//   BLOCK_N = WMMA_N * BLOCK_WARPS_N * WARP_TILES_N = 16 * 2 * 4 = 128
//   BLOCK_K = WMMA_K = 8
//   每个block计算C的一个128x128子块
//
// 【线程数与Warp数】
//   warps_per_block   = BLOCK_WARPS_M * BLOCK_WARPS_N = 4 * 2 = 8
//   threads_per_block = warps_per_block * 32 = 256
//
// 【每个Warp的计算量】
//   每个warp负责 WARP_TILES_M x WARP_TILES_N = 2 x 4 = 8 个WMMA tile
//   即每个warp算出 (2*16) x (4*16) = 32 x 64 的子块
//   每个warp每次K迭代的FMA次数: 8 * (16*16*8) = 16384 次FP32 FMA
//
// 【每个Thread的计算压力】
//   每个thread每次K迭代的FMA次数: 16384 / 32 = 512 次FP32 FMA
//   对比: 若WARP_TILES改为1x1, 则每thread仅 16*16*8/32 = 64 次
//   WARP_TILES越大 → 单thread计算量越大 → 计算密度越高(更容易隐藏访存延迟)
//
// 【寄存器压力】
//   A_frag: WARP_TILES_M = 2 个fragment
//   B_frag: WARP_TILES_N = 4 个fragment
//   C_frag: WARP_TILES_M * WARP_TILES_N = 2 * 4 = 8 个fragment (accumulator)
//   总共 2 + 4 + 8 = 14 个fragment, 每个fragment约8个寄存器(TF32)
//   约 14 * 8 = 112 个寄存器/thread (仅fragment部分)
//   WARP_TILES越大 → C_frag越多 → 寄存器压力越大 → 可能降低occupancy
//
// 【计算访存比 (Arithmetic Intensity)】
//   每次K迭代(BLOCK_K=8):
//     计算量: BLOCK_M * BLOCK_N * BLOCK_K * 2 = 128*128*8*2 = 262144 FLOPs
//     访存量: (BLOCK_M*BLOCK_K + BLOCK_K*BLOCK_N) * 4 bytes
//           = (128*8 + 8*128) * 4 = 8192 bytes
//     计算访存比 = 262144 / 8192 = 32 FLOPs/byte
//   BLOCK_M, BLOCK_N越大 → 计算访存比越高(A和B的数据复用率越高)
//   具体: ratio = 2*BLOCK_M*BLOCK_N / (4*(BLOCK_M+BLOCK_N))
//        = 2*128*128 / (4*256) = 32 FLOPs/byte
//
// 【Shared Memory用量】(每个stage)
//   s_a: BLOCK_M * (BLOCK_K + A_PAD) * sizeof(float) = 128*(8+0)*4 = 4 KB
//   s_b: BLOCK_K * (BLOCK_N + B_PAD) * sizeof(float) = 8*(128+0)*4 = 4 KB
//   单stage合计: 4 + 4 = 8 KB
//   K_STAGE=2: 8*2 = 16 KB  (< 48KB静态smem上限)
//   K_STAGE=3: 8*3 = 24 KB
//   K_STAGE=4: 8*4 = 32 KB
//   K_STAGE=5: 8*5 = 40 KB  (接近48KB上限, dsmem版本可用96KB)
//   A_PAD/B_PAD > 0时, smem会相应增大:
//     A_PAD=4: s_a增至 128*(8+4)*4 = 6 KB/stage, 额外 +2KB/stage
//     B_PAD=4: s_b增至 8*(128+4)*4 = 4.125 KB/stage, 额外 +0.125KB/stage
//     B_PAD的smem开销远小于A_PAD (8*B_PAD vs 128*A_PAD)
//
// 【Bank Conflict 分析】
//   shared memory 有32个bank，每个bank宽4 bytes(1个float)。
//   地址按bank交错: float[i] 在 bank i%32。
//   同一warp内多个thread访问同一bank的不同地址 → bank conflict(串行化)。
//   bank conflict 主要发生在 wmma::load_matrix_sync 从 smem 读取数据时。
//
//   s_a[128][8+A_PAD] — load_matrix_sync 读16行x8列, stride = 8+A_PAD:
//     A_PAD=0: stride=8,  8 mod 32=8, 每4行回到同一组bank → ~2-way conflict
//     A_PAD=4: stride=12, 12 mod 32=12, 周期=32/gcd(12,32)=8行 → 仍然~2-way
//     结论: A_PAD对s_a帮助不大，因为每行只有8个元素，行stride太短。
//           而且A_PAD的smem开销巨大(128*A_PAD*4 bytes/stage)，性价比极低。
//           因此 A_PAD=0 是最佳选择。
//
//   s_b[8][128+B_PAD] — load_matrix_sync 读8行x16列, stride = 128+B_PAD:
//     B_PAD=0: stride=128, 128 mod 32=0  → 所有行同列映射到同一bank → 8-way!
//     B_PAD=4: stride=132, 132 mod 32=4  → 8行偏移: 0,4,8,12,16,20,24,28 全不同 → 无conflict!
//     B_PAD=8: stride=136, 136 mod 32=8  → 8行偏移: 0,8,16,24,0,8,16,24 → 2-way
//     结论: B_PAD=4 完全消除s_b的bank conflict，smem开销极小(仅8*4*4=128 bytes/stage)。
//
//   最优策略: A_PAD=0, B_PAD=4
//
// ============================================================================

// stage2/3/4 (stage2=double buffers+copy async)
// 1. When using shared memory exceeds 48 KB, dynamic shared memory needs to be
// used, i.e., declare a block of dynamic shared memory with extern shared half
// smem[];. When calling the kernel, the size of the dynamic shared memory needs
// to be specified, and smem addressing should be used in a one-dimensional
// array manner.
// 2. Improve L2 Cache locality (Thread Block Swizzle):
// https://zhuanlan.zhihu.com/p/555339335
// 3. __launch_bounds__: avoid error 'too many resources required for launch'
// reference: https://blog.csdn.net/feng__shuai/article/details/124395023
template <const int BLOCK_WARPS_M = 4, const int BLOCK_WARPS_N = 2,
          const int WARP_TILES_M = 2, const int WARP_TILES_N = 4,
          const int A_PAD = 0, const int B_PAD = 0, const int K_STAGE = 2,
          const bool BLOCK_SWIZZLE = false>
__global__ void
sgemm_wmma_m16n16k8_mma4x2_warp2x4_stages_kernel(float *A, float *B, float *C,
                                                 int M, int N, int K) {
  // TF32 WMMA指令的固定shape，硬件不可调
  constexpr int WMMA_M = 16;
  constexpr int WMMA_N = 16;
  constexpr int WMMA_K = 8;
  // 256 threads(8 warps) per block.
  // const int bx = blockIdx.x;
  // BLOCK_SWIZZLE 0/1 控制是否使用 block swizzle
  const int bx = ((int)BLOCK_SWIZZLE) * blockIdx.z * gridDim.x + blockIdx.x;
  const int by = blockIdx.y;
  const int NUM_K_TILES = div_ceil(K, WMMA_K);
  constexpr int BLOCK_M = WMMA_M * BLOCK_WARPS_M * WARP_TILES_M; // 16x4*2=128
  constexpr int BLOCK_N = WMMA_N * BLOCK_WARPS_N * WARP_TILES_N; // 16x2*4=128
  constexpr int BLOCK_K = WMMA_K;                                 // 8
  __shared__ float s_a[K_STAGE][BLOCK_M][BLOCK_K + A_PAD],
      s_b[K_STAGE][BLOCK_K][BLOCK_N + B_PAD];

  // 要保证相同的warp下thread执行相同的指令
  const int tid = threadIdx.y * blockDim.x + threadIdx.x;
  const int warp_id = tid / WARP_SIZE; // 0~7 warp_id within block
  const int warp_m = warp_id / 2;      // 0,1,2,3
  const int warp_n = warp_id % 2;      // 0,1

  // 先计算shared memory中的索引
  // tid和需要加载的smem s_a[BLOCK_M][BLOCK_K] 之间的索引关系, BLOCK_M=128
  // BLOCK_K=8 按行读取 A行主序。对于s_a每行8个数据，每个线程读取4个，需要2个线程；
  // 总共128行，需要128x2刚好256线程
  int load_smem_a_m = tid / 2;                // row 0~127
  int load_smem_a_k = (tid % 2 == 0) ? 0 : 4; // col 0,4
  // tid和需要加载的smem s_b[BLOCK_K][BLOCK_N] 之间的索引关系 BLOCK_K=8
  // BLOCK_N=128 按行读取 B行主序
  // 对于s_b每行128个数据，每个线程读4个数据，需要32个线程；总共8行，需要32x8=256个线程
  int load_smem_b_k = tid / 32;       // row 0~7
  int load_smem_b_n = (tid % 32) * 4; // col 0,4,...,124,...
  // 再计算全局内存中的索引
  // 要加载到s_a中的元素对应到A全局内存中的行数
  // 每个block负责出C中大小为BLOCK_M*BLOCK_N的块
  int load_gmem_a_m = by * BLOCK_M + load_smem_a_m; // global row of a and c
  int load_gmem_b_n = bx * BLOCK_N + load_smem_b_n; // global col of b and c

  wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float>
      C_frag[WARP_TILES_M][WARP_TILES_N];

#pragma unroll
  for (int i = 0; i < WARP_TILES_M; ++i) {
#pragma unroll
    for (int j = 0; j < WARP_TILES_N; ++j) {
      wmma::fill_fragment(C_frag[i][j], 0.0);
    }
  }

#pragma unroll
  for (int k = 0; k < (K_STAGE - 1); ++k) {         // 0, 1
    int load_gmem_a_k = k * WMMA_K + load_smem_a_k; // global col of a
    int load_gmem_a_addr = load_gmem_a_m * K + load_gmem_a_k;
    int load_gmem_b_k = k * WMMA_K + load_smem_b_k; // global row of b
    int load_gmem_b_addr = load_gmem_b_k * N + load_gmem_b_n;

    uint32_t load_smem_a_ptr =
        __cvta_generic_to_shared(&s_a[k][load_smem_a_m][load_smem_a_k]);
    CP_ASYNC_CG(load_smem_a_ptr, &A[load_gmem_a_addr], 16);

    uint32_t load_smem_b_ptr =
        __cvta_generic_to_shared(&s_b[k][load_smem_b_k][load_smem_b_n]);
    CP_ASYNC_CG(load_smem_b_ptr, &B[load_gmem_b_addr], 16);

    CP_ASYNC_COMMIT_GROUP();
  }

  CP_ASYNC_WAIT_GROUP(K_STAGE - 2); // s2->0, s3->1, s4->2
  __syncthreads();

#pragma unroll
  for (int k = (K_STAGE - 1); k < NUM_K_TILES; k++) {
    // s2/4 can use bitwise ops but s3 can not, so, we use mod
    // ops for all stages kernel. s2: (k + 1)&1, s4: (k + 1)&3
    // s3: (k + 1) % 3
    int smem_sel = (k + 1) % K_STAGE; // s3 k 2->0, k 3->1, k 4->2...
    int smem_sel_next = k % K_STAGE;  // s3 k 2->2, k 3->0, k 4->1...

    // k * WMMA_K, WMMA_K=16 -> (k << 4)
    int load_gmem_a_k = k * WMMA_K + load_smem_a_k; // global col of a
    int load_gmem_a_addr = load_gmem_a_m * K + load_gmem_a_k;
    int load_gmem_b_k = k * WMMA_K + load_smem_b_k; // global row of b
    int load_gmem_b_addr = load_gmem_b_k * N + load_gmem_b_n;

    // load stage 2, k start from 2
    uint32_t load_smem_a_ptr = __cvta_generic_to_shared(
        &s_a[smem_sel_next][load_smem_a_m][load_smem_a_k]);
    CP_ASYNC_CG(load_smem_a_ptr, &A[load_gmem_a_addr], 16);

    uint32_t load_smem_b_ptr = __cvta_generic_to_shared(
        &s_b[smem_sel_next][load_smem_b_k][load_smem_b_n]);
    CP_ASYNC_CG(load_smem_b_ptr, &B[load_gmem_b_addr], 16);
    CP_ASYNC_COMMIT_GROUP();

    wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K,
                   wmma::precision::tf32, wmma::row_major>
        A_frag[WARP_TILES_M];
    wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K,
                   wmma::precision::tf32, wmma::row_major>
        B_frag[WARP_TILES_N];

// compute stage 0
#pragma unroll
    for (int i = 0; i < WARP_TILES_M; ++i) {
      // load 2 tiles -> reg, smem a -> frags a, warp_m 0~3
      const int warp_smem_a_m = warp_m * (WMMA_M * WARP_TILES_M) + i * WMMA_M;
      wmma::load_matrix_sync(A_frag[i], &s_a[smem_sel][warp_smem_a_m][0],
                             BLOCK_K + A_PAD);
    }

#pragma unroll
    for (int j = 0; j < WARP_TILES_N; ++j) {
      // load 4 tiles -> reg, smem b -> frags b, warp_n 0~2
      const int warp_smem_b_n = warp_n * (WMMA_N * WARP_TILES_N) + j * WMMA_N;
      wmma::load_matrix_sync(B_frag[j], &s_b[smem_sel][0][warp_smem_b_n],
                             BLOCK_N + B_PAD);
    }

#pragma unroll
    for (int i = 0; i < WARP_TILES_M; ++i) {
#pragma unroll
      for (int j = 0; j < WARP_TILES_N; ++j) {
        wmma::mma_sync(C_frag[i][j], A_frag[i], B_frag[j], C_frag[i][j]);
      }
    }

    CP_ASYNC_WAIT_GROUP(K_STAGE - 2);
    __syncthreads();
  }

  // make sure all memory issues ready.
  if ((K_STAGE - 2) > 0) {
    CP_ASYNC_WAIT_GROUP(0);
    __syncthreads();
  }
  // processing last (K_STAGE-1) k iters.
  {
#pragma unroll
    for (int k = 0; k < (K_STAGE - 1); k++) {
      const int stage_sel = ((NUM_K_TILES - (K_STAGE - 1) + k) % K_STAGE);
      wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K,
                     wmma::precision::tf32, wmma::row_major>
          A_frag[WARP_TILES_M];
      wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K,
                     wmma::precision::tf32, wmma::row_major>
          B_frag[WARP_TILES_N];

#pragma unroll
      for (int i = 0; i < WARP_TILES_M; ++i) {
        // load 2 tiles -> reg, smem a -> frags a, warp_m 0~3
        const int warp_smem_a_m =
            warp_m * (WMMA_M * WARP_TILES_M) + i * WMMA_M;
        wmma::load_matrix_sync(A_frag[i], &s_a[stage_sel][warp_smem_a_m][0],
                               BLOCK_K + A_PAD);
      }

#pragma unroll
      for (int j = 0; j < WARP_TILES_N; ++j) {
        // load 4 tiles -> reg, smem b -> frags b, warp_n 0~2
        const int warp_smem_b_n =
            warp_n * (WMMA_N * WARP_TILES_N) + j * WMMA_N;
        wmma::load_matrix_sync(B_frag[j], &s_b[stage_sel][0][warp_smem_b_n],
                               BLOCK_N + B_PAD);
      }

#pragma unroll
      for (int i = 0; i < WARP_TILES_M; ++i) {
#pragma unroll
        for (int j = 0; j < WARP_TILES_N; ++j) {
          wmma::mma_sync(C_frag[i][j], A_frag[i], B_frag[j], C_frag[i][j]);
        }
      }
    }
  }

// finally, store back to C matrix.
#pragma unroll
  for (int i = 0; i < WARP_TILES_M; ++i) {
#pragma unroll
    for (int j = 0; j < WARP_TILES_N; ++j) {
      const int store_gmem_a_m =
          by * BLOCK_M + warp_m * (WMMA_M * WARP_TILES_M) + i * WMMA_M;
      const int store_gmem_a_n =
          bx * BLOCK_N + warp_n * (WMMA_N * WARP_TILES_N) + j * WMMA_N;
      wmma::store_matrix_sync(C + store_gmem_a_m * N + store_gmem_a_n,
                              C_frag[i][j], N, wmma::mem_row_major);
    }
  }
}

// stage2/3/4 (stage2=double buffers+copy async)
// 1. When using shared memory exceeds 48 KB, dynamic shared memory needs to be
// used, i.e., declare a block of dynamic shared memory with extern shared half
// smem[];. When calling the kernel, the size of the dynamic shared memory needs
// to be specified, and smem addressing should be used in a one-dimensional
// array manner.
// 2. Improve L2 Cache locality (Thread Block Swizzle):
// https://zhuanlan.zhihu.com/p/555339335
// 3. __launch_bounds__: avoid error 'too many resources required for launch'
// reference: https://blog.csdn.net/feng__shuai/article/details/124395023
template <const int BLOCK_WARPS_M = 4, const int BLOCK_WARPS_N = 2,
          const int WARP_TILES_M = 2, const int WARP_TILES_N = 4,
          const int A_PAD = 0, const int B_PAD = 0, const int K_STAGE = 2,
          const bool BLOCK_SWIZZLE = false>
__global__ void sgemm_wmma_m16n16k8_mma4x2_warp2x4_stages_dsmem_kernel(
    float *A, float *B, float *C, int M, int N, int K) {
  // TF32 WMMA指令的固定shape，硬件不可调
  constexpr int WMMA_M = 16;
  constexpr int WMMA_N = 16;
  constexpr int WMMA_K = 8;
  // 256 threads(8 warps) per block.
  // const int bx = blockIdx.x;
  // BLOCK_SWIZZLE 0/1 控制是否使用 block swizzle
  const int bx = ((int)BLOCK_SWIZZLE) * blockIdx.z * gridDim.x + blockIdx.x;
  const int by = blockIdx.y;
  const int NUM_K_TILES = div_ceil(K, WMMA_K);
  constexpr int BLOCK_M = WMMA_M * BLOCK_WARPS_M * WARP_TILES_M; // 16x4*2=128
  constexpr int BLOCK_N = WMMA_N * BLOCK_WARPS_N * WARP_TILES_N; // 16x2*4=128
  constexpr int BLOCK_K = WMMA_K;                                 // 8
  // s2: 2*128*(8+4)*4=12KB, 2*8*(128+4)*4=8.25KB,   ~21KB
  // s3: 3*128*(8+4)*4=18KB, 3*8*(128+4)*4=12.375KB, ~31KB
  // s4: 4*128*(8+4)*4=24KB, 4*8*(128+4)*4=16.5KB,   ~41KB
  extern __shared__ float smem[];
  float *s_a = smem;
  float *s_b = smem + K_STAGE * BLOCK_M * (BLOCK_K + A_PAD);
  constexpr int s_a_stage_offset = BLOCK_M * (BLOCK_K + A_PAD);
  constexpr int s_b_stage_offset = BLOCK_K * (BLOCK_N + B_PAD);

  // 要保证相同的warp下thread执行相同的指令
  const int tid = threadIdx.y * blockDim.x + threadIdx.x;
  const int warp_id = tid / WARP_SIZE; // 0~7 warp_id within block
  const int warp_m = warp_id / 2;      // 0,1,2,3
  const int warp_n = warp_id % 2;      // 0,1

  // 先计算shared memory中的索引
  // tid和需要加载的smem s_a[BLOCK_M][BLOCK_K] 之间的索引关系, BLOCK_M=128
  // BLOCK_K=8 按行读取 A行主序。对于s_a每行8个数据，每个线程读取4个，需要2个线程；
  // 总共128行，需要128x2刚好256线程
  int load_smem_a_m = tid / 2;                // row 0~127
  int load_smem_a_k = (tid % 2 == 0) ? 0 : 4; // col 0,4
  // tid和需要加载的smem s_b[BLOCK_K][BLOCK_N] 之间的索引关系 BLOCK_K=8
  // BLOCK_N=128 按行读取 B行主序
  // 对于s_b每行128个数据，每个线程读4个数据，需要32个线程；总共8行，需要32x8=256个线程
  int load_smem_b_k = tid / 32;       // row 0~7
  int load_smem_b_n = (tid % 32) * 4; // col 0,4,...,124,...
  // 再计算全局内存中的索引
  // 要加载到s_a中的元素对应到A全局内存中的行数
  // 每个block负责出C中大小为BLOCK_M*BLOCK_N的块
  int load_gmem_a_m = by * BLOCK_M + load_smem_a_m; // global row of a and c
  int load_gmem_b_n = bx * BLOCK_N + load_smem_b_n; // global col of b and c

  wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float>
      C_frag[WARP_TILES_M][WARP_TILES_N];

#pragma unroll
  for (int i = 0; i < WARP_TILES_M; ++i) {
#pragma unroll
    for (int j = 0; j < WARP_TILES_N; ++j) {
      wmma::fill_fragment(C_frag[i][j], 0.0);
    }
  }

  // only cvta smem base ptr once for cp.async.
  uint32_t smem_a_base_ptr = __cvta_generic_to_shared(s_a);
  uint32_t smem_b_base_ptr = __cvta_generic_to_shared(s_b);

#pragma unroll
  for (int k = 0; k < (K_STAGE - 1); ++k) {         // 0, 1
    int load_gmem_a_k = k * WMMA_K + load_smem_a_k; // global col of a
    int load_gmem_a_addr = load_gmem_a_m * K + load_gmem_a_k;
    int load_gmem_b_k = k * WMMA_K + load_smem_b_k; // global row of b
    int load_gmem_b_addr = load_gmem_b_k * N + load_gmem_b_n;

    uint32_t load_smem_a_ptr =
        (smem_a_base_ptr +
         (k * s_a_stage_offset +
          load_smem_a_m * (BLOCK_K + A_PAD) + load_smem_a_k) *
             sizeof(float));
    CP_ASYNC_CG(load_smem_a_ptr, &A[load_gmem_a_addr], 16);

    uint32_t load_smem_b_ptr =
        (smem_b_base_ptr +
         (k * s_b_stage_offset +
          load_smem_b_k * (BLOCK_N + B_PAD) + load_smem_b_n) *
             sizeof(float));
    CP_ASYNC_CG(load_smem_b_ptr, &B[load_gmem_b_addr], 16);

    CP_ASYNC_COMMIT_GROUP();
  }

  CP_ASYNC_WAIT_GROUP(K_STAGE - 2); // s2->0, s3->1, s4->2
  __syncthreads();

#pragma unroll
  for (int k = (K_STAGE - 1); k < NUM_K_TILES; k++) {
    // s2/4 can use bitwise ops but s3 can not, so, we use mod
    // ops for all stages kernel. s2: (k + 1)&1, s4: (k + 1)&3
    // s3: (k + 1) % 3
    int smem_sel = (k + 1) % K_STAGE; // s3 k 2->0, k 3->1, k 4->2...
    int smem_sel_next = k % K_STAGE;  // s3 k 2->2, k 3->0, k 4->1...

    // k * WMMA_K, WMMA_K=16 -> (k << 4)
    int load_gmem_a_k = k * WMMA_K + load_smem_a_k; // global col of a
    int load_gmem_a_addr = load_gmem_a_m * K + load_gmem_a_k;
    int load_gmem_b_k = k * WMMA_K + load_smem_b_k; // global row of b
    int load_gmem_b_addr = load_gmem_b_k * N + load_gmem_b_n;

    // load stage 2, k start from 2
    uint32_t load_smem_a_ptr =
        (smem_a_base_ptr + (smem_sel_next * s_a_stage_offset +
                            load_smem_a_m * (BLOCK_K + A_PAD) + load_smem_a_k) *
                               sizeof(float));
    CP_ASYNC_CG(load_smem_a_ptr, &A[load_gmem_a_addr], 16);

    uint32_t load_smem_b_ptr =
        (smem_b_base_ptr + (smem_sel_next * s_b_stage_offset +
                            load_smem_b_k * (BLOCK_N + B_PAD) + load_smem_b_n) *
                               sizeof(float));
    CP_ASYNC_CG(load_smem_b_ptr, &B[load_gmem_b_addr], 16);
    CP_ASYNC_COMMIT_GROUP();

    wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K,
                   wmma::precision::tf32, wmma::row_major>
        A_frag[WARP_TILES_M];
    wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K,
                   wmma::precision::tf32, wmma::row_major>
        B_frag[WARP_TILES_N];

// compute stage 0
#pragma unroll
    for (int i = 0; i < WARP_TILES_M; ++i) {
      // load 2 tiles -> reg, smem a -> frags a, warp_m 0~3
      int warp_smem_a_m = warp_m * (WMMA_M * WARP_TILES_M) + i * WMMA_M;
      float *load_smem_a_frag_ptr =
          (s_a + smem_sel * s_a_stage_offset +
           warp_smem_a_m * (BLOCK_K + A_PAD) +
           0); // BLOCK_K=WMMA_K=8
      wmma::load_matrix_sync(A_frag[i], load_smem_a_frag_ptr, BLOCK_K + A_PAD);
    }

#pragma unroll
    for (int j = 0; j < WARP_TILES_N; ++j) {
      // load 4 tiles -> reg, smem b -> frags b, warp_n 0~2
      int warp_smem_b_n = warp_n * (WMMA_N * WARP_TILES_N) + j * WMMA_N;
      float *load_smem_b_frag_ptr =
          (s_b + smem_sel * s_b_stage_offset + 0 * (BLOCK_N + B_PAD) +
           warp_smem_b_n); // BLOCK_K=WMMA_K=8
      wmma::load_matrix_sync(B_frag[j], load_smem_b_frag_ptr, BLOCK_N + B_PAD);
    }

#pragma unroll
    for (int i = 0; i < WARP_TILES_M; ++i) {
#pragma unroll
      for (int j = 0; j < WARP_TILES_N; ++j) {
        wmma::mma_sync(C_frag[i][j], A_frag[i], B_frag[j], C_frag[i][j]);
      }
    }

    CP_ASYNC_WAIT_GROUP(K_STAGE - 2);
    __syncthreads();
  }

  // make sure all memory issues ready.
  if ((K_STAGE - 2) > 0) {
    CP_ASYNC_WAIT_GROUP(0);
    __syncthreads();
  }
  // processing last (K_STAGE-1) k iters.
  {
#pragma unroll
    for (int k = 0; k < (K_STAGE - 1); k++) {
      const int stage_sel = ((NUM_K_TILES - (K_STAGE - 1) + k) % K_STAGE);
      wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K,
                     wmma::precision::tf32, wmma::row_major>
          A_frag[WARP_TILES_M];
      wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K,
                     wmma::precision::tf32, wmma::row_major>
          B_frag[WARP_TILES_N];

#pragma unroll
      for (int i = 0; i < WARP_TILES_M; ++i) {
        // load 2 tiles -> reg, smem a -> frags a, warp_m 0~3
        int warp_smem_a_m = warp_m * (WMMA_M * WARP_TILES_M) + i * WMMA_M;
        float *load_smem_a_frag_ptr =
            (s_a + stage_sel * s_a_stage_offset +
             warp_smem_a_m * (BLOCK_K + A_PAD) +
             0); // BLOCK_K=WMMA_K=8
        wmma::load_matrix_sync(A_frag[i], load_smem_a_frag_ptr, BLOCK_K + A_PAD);
      }

#pragma unroll
      for (int j = 0; j < WARP_TILES_N; ++j) {
        // load 4 tiles -> reg, smem b -> frags b, warp_n 0~2
        int warp_smem_b_n = warp_n * (WMMA_N * WARP_TILES_N) + j * WMMA_N;
        float *load_smem_b_frag_ptr =
            (s_b + stage_sel * s_b_stage_offset + 0 * (BLOCK_N + B_PAD) +
             warp_smem_b_n); // BLOCK_K=WMMA_K=8
        wmma::load_matrix_sync(B_frag[j], load_smem_b_frag_ptr,
                               BLOCK_N + B_PAD);
      }

#pragma unroll
      for (int i = 0; i < WARP_TILES_M; ++i) {
#pragma unroll
        for (int j = 0; j < WARP_TILES_N; ++j) {
          wmma::mma_sync(C_frag[i][j], A_frag[i], B_frag[j], C_frag[i][j]);
        }
      }
    }
  }

// finally, store back to C matrix.
#pragma unroll
  for (int i = 0; i < WARP_TILES_M; ++i) {
#pragma unroll
    for (int j = 0; j < WARP_TILES_N; ++j) {
      const int store_gmem_a_m =
          by * BLOCK_M + warp_m * (WMMA_M * WARP_TILES_M) + i * WMMA_M;
      const int store_gmem_a_n =
          bx * BLOCK_N + warp_n * (WMMA_N * WARP_TILES_N) + j * WMMA_N;
      wmma::store_matrix_sync(C + store_gmem_a_m * N + store_gmem_a_n,
                              C_frag[i][j], N, wmma::mem_row_major);
    }
  }
}

#define STRINGFY(str) #str
#define TORCH_BINDING_COMMON_EXTENSION(func)                                   \
  m.def(STRINGFY(func), &func, STRINGFY(func));

#define CHECK_TORCH_TENSOR_DTYPE(T, th_type)                                   \
  if (((T).options().dtype() != (th_type))) {                                  \
    std::cout << "Tensor Info:" << (T).options() << std::endl;                 \
    throw std::runtime_error("values must be " #th_type);                      \
  }

#define CHECK_TORCH_TENSOR_SHAPE(T, S0, S1)                                    \
  if (((T).size(0) != (S0)) || ((T).size(1) != (S1))) {                        \
    throw std::runtime_error("Tensor size mismatch!");                         \
  }

// 128x128 w/o dynamic smem
#define LAUNCH_16168_STAGE_SWIZZLE_KERNEL(stages, stride)                      \
  {                                                                            \
    const int N_SWIZZLE = (N + (stride) - 1) / (stride);                       \
    dim3 block(THREADS_PER_BLOCK);                                             \
    dim3 grid((div_ceil(N, BLOCK_N) + N_SWIZZLE - 1) / N_SWIZZLE,              \
              div_ceil(M, BLOCK_M),                                            \
              N_SWIZZLE);                                                      \
    sgemm_wmma_m16n16k8_mma4x2_warp2x4_stages_kernel<                          \
        BLOCK_WARPS_M, BLOCK_WARPS_N, WARP_TILES_M,                              \
        WARP_TILES_N, A_PAD, B_PAD, (stages), true>                             \
        <<<grid, block>>>(reinterpret_cast<float *>(a.data_ptr()),             \
                          reinterpret_cast<float *>(b.data_ptr()),             \
                          reinterpret_cast<float *>(c.data_ptr()), M, N, K);   \
  }

#define LAUNCH_16168_STAGE_NO_SWIZZLE_KERNEL(stages)                           \
  {                                                                            \
    dim3 block(THREADS_PER_BLOCK);                                             \
    dim3 grid(div_ceil(N, BLOCK_N), div_ceil(M, BLOCK_M));                     \
    sgemm_wmma_m16n16k8_mma4x2_warp2x4_stages_kernel<                          \
        BLOCK_WARPS_M, BLOCK_WARPS_N, WARP_TILES_M,                              \
        WARP_TILES_N, A_PAD, B_PAD, (stages), false>                            \
        <<<grid, block>>>(reinterpret_cast<float *>(a.data_ptr()),             \
                          reinterpret_cast<float *>(b.data_ptr()),             \
                          reinterpret_cast<float *>(c.data_ptr()), M, N, K);   \
  }

// 128x128 w dynamic smem, 98304=96KB < Ampere, Ada, Hopper ...
#define LAUNCH_16168_STAGE_SWIZZLE_DSMEM_KERNEL(stages, stride)                \
  {                                                                            \
    const int smem_max_size =                                                  \
        ((stages) * BLOCK_M * (BLOCK_K + A_PAD) * sizeof(float) +              \
         (stages) * BLOCK_K * (BLOCK_N + B_PAD) * sizeof(float));              \
    cudaFuncSetAttribute(                                                      \
        sgemm_wmma_m16n16k8_mma4x2_warp2x4_stages_dsmem_kernel<                \
            BLOCK_WARPS_M, BLOCK_WARPS_N,                                        \
            WARP_TILES_M, WARP_TILES_N, A_PAD, B_PAD, (stages), true>,          \
        cudaFuncAttributeMaxDynamicSharedMemorySize, 98304);                   \
    const int N_SWIZZLE = (N + (stride) - 1) / (stride);                       \
    dim3 block(THREADS_PER_BLOCK);                                             \
    dim3 grid((div_ceil(N, BLOCK_N) + N_SWIZZLE - 1) / N_SWIZZLE,              \
              div_ceil(M, BLOCK_M),                                            \
              N_SWIZZLE);                                                      \
    sgemm_wmma_m16n16k8_mma4x2_warp2x4_stages_dsmem_kernel<                    \
        BLOCK_WARPS_M, BLOCK_WARPS_N, WARP_TILES_M,                              \
        WARP_TILES_N, A_PAD, B_PAD, (stages), true>                             \
        <<<grid, block, smem_max_size>>>(                                      \
            reinterpret_cast<float *>(a.data_ptr()),                           \
            reinterpret_cast<float *>(b.data_ptr()),                           \
            reinterpret_cast<float *>(c.data_ptr()), M, N, K);                 \
  }

#define LAUNCH_16168_STAGE_NO_SWIZZLE_DSMEM_KERNEL(stages)                     \
  {                                                                            \
    const int smem_max_size =                                                  \
        ((stages) * BLOCK_M * (BLOCK_K + A_PAD) * sizeof(float) +              \
         (stages) * BLOCK_K * (BLOCK_N + B_PAD) * sizeof(float));              \
    cudaFuncSetAttribute(                                                      \
        sgemm_wmma_m16n16k8_mma4x2_warp2x4_stages_dsmem_kernel<                \
            BLOCK_WARPS_M, BLOCK_WARPS_N,                                        \
            WARP_TILES_M, WARP_TILES_N, A_PAD, B_PAD, (stages), false>,         \
        cudaFuncAttributeMaxDynamicSharedMemorySize, 98304);                   \
    dim3 block(THREADS_PER_BLOCK);                                             \
    dim3 grid(div_ceil(N, BLOCK_N), div_ceil(M, BLOCK_M));                     \
    sgemm_wmma_m16n16k8_mma4x2_warp2x4_stages_dsmem_kernel<                    \
        BLOCK_WARPS_M, BLOCK_WARPS_N, WARP_TILES_M,                              \
        WARP_TILES_N, A_PAD, B_PAD, (stages), false>                            \
        <<<grid, block, smem_max_size>>>(                                      \
            reinterpret_cast<float *>(a.data_ptr()),                           \
            reinterpret_cast<float *>(b.data_ptr()),                           \
            reinterpret_cast<float *>(c.data_ptr()), M, N, K);                 \
  }

// 128x128 w/o dynamic smem
void sgemm_wmma_m16n16k8_mma4x2_warp2x4_stages(torch::Tensor a, torch::Tensor b,
                                               torch::Tensor c, int stages,
                                               bool swizzle,
                                               int swizzle_stride) {
  CHECK_TORCH_TENSOR_DTYPE(a, torch::kFloat32)
  CHECK_TORCH_TENSOR_DTYPE(b, torch::kFloat32)
  CHECK_TORCH_TENSOR_DTYPE(c, torch::kFloat32)
  const int M = a.size(0);
  const int K = a.size(1);
  const int N = b.size(1);
  CHECK_TORCH_TENSOR_SHAPE(a, M, K)
  CHECK_TORCH_TENSOR_SHAPE(b, K, N)
  CHECK_TORCH_TENSOR_SHAPE(c, M, N)

  constexpr int WMMA_M = 16;            // TF32 WMMA指令的M维大小，硬件固定16
  constexpr int WMMA_N = 16;            // TF32 WMMA指令的N维大小，硬件固定16
  constexpr int WMMA_K = 8;             // TF32 WMMA指令的K维大小，硬件固定8
  constexpr int BLOCK_WARPS_M = 4;      // block内warp在M方向的排布数量
  constexpr int BLOCK_WARPS_N = 2;      // block内warp在N方向的排布数量，共4x2=8个warp
  constexpr int WARP_TILES_M = 2;       // 每个warp在M方向负责的WMMA tile数量
  constexpr int WARP_TILES_N = 4;       // 每个warp在N方向负责的WMMA tile数量，共2x4=8个tile
  // s_a 2 ways bank conflicts within warp, after pad 4 -> 2 ways bank
  // conflicts. s_b 8 ways bank conflicts within warp, after pad 4 -> 4 ways
  // bank conflicts. so, the best padding policy for s_a and s_b is A_PAD=0,
  // B_PAD=0/4/8. B_PAD consume 16x~ less smem than A_PAD, 8xB_PAD vs 128xA_PAD.
  constexpr int A_PAD = 0;              // s_a的padding列数，用于缓解bank conflict
  constexpr int B_PAD = 0;              // s_b的padding列数，用于缓解bank conflict
  constexpr int THREADS_PER_BLOCK =     // 每个block的线程数: 4x2x32=256
      (BLOCK_WARPS_M * BLOCK_WARPS_N * WARP_SIZE);
  constexpr int BLOCK_M = WMMA_M * BLOCK_WARPS_M * WARP_TILES_M; // 16x4x2=128
  constexpr int BLOCK_N = WMMA_N * BLOCK_WARPS_N * WARP_TILES_N; // 16x2x4=128
  constexpr int BLOCK_K = WMMA_K;       // 8
  // 各stage配置下的shared memory用量:
  // s2: 2*128*(8)*4=8KB,  2*8*(128+0~4)*4=8.25KB,   12~13KB
  // s3: 3*128*(8)*4=12KB, 3*8*(128+0~4)*4=12.375KB, 24~25KB
  // s4: 4*128*(8)*4=16KB, 4*8*(128+0~4)*4=16.5KB,   32~33KB

  if (swizzle) {
    assert(swizzle_stride % 256 == 0);
    switch (stages) {
    case 2:
      LAUNCH_16168_STAGE_SWIZZLE_KERNEL(2, swizzle_stride);
      break;
    case 3:
      LAUNCH_16168_STAGE_SWIZZLE_KERNEL(3, swizzle_stride);
      break;
    case 4:
      LAUNCH_16168_STAGE_SWIZZLE_KERNEL(4, swizzle_stride);
      break;
    default:
      LAUNCH_16168_STAGE_SWIZZLE_KERNEL(2, swizzle_stride);
      break;
    }
  } else {
    switch (stages) {
    case 2:
      LAUNCH_16168_STAGE_NO_SWIZZLE_KERNEL(2);
      break;
    case 3:
      LAUNCH_16168_STAGE_NO_SWIZZLE_KERNEL(3);
      break;
    case 4:
      LAUNCH_16168_STAGE_NO_SWIZZLE_KERNEL(4);
      break;
    default:
      LAUNCH_16168_STAGE_NO_SWIZZLE_KERNEL(2);
      break;
    }
  }
}

// 128x128 with dynamic smem
void sgemm_wmma_m16n16k8_mma4x2_warp2x4_stages_dsmem(torch::Tensor a,
                                                     torch::Tensor b,
                                                     torch::Tensor c,
                                                     int stages, bool swizzle,
                                                     int swizzle_stride) {
  CHECK_TORCH_TENSOR_DTYPE(a, torch::kFloat32)
  CHECK_TORCH_TENSOR_DTYPE(b, torch::kFloat32)
  CHECK_TORCH_TENSOR_DTYPE(c, torch::kFloat32)
  const int M = a.size(0);
  const int K = a.size(1);
  const int N = b.size(1);
  CHECK_TORCH_TENSOR_SHAPE(a, M, K)
  CHECK_TORCH_TENSOR_SHAPE(b, K, N)
  CHECK_TORCH_TENSOR_SHAPE(c, M, N)

  constexpr int WMMA_M = 16;            // TF32 WMMA指令的M维大小，硬件固定16
  constexpr int WMMA_N = 16;            // TF32 WMMA指令的N维大小，硬件固定16
  constexpr int WMMA_K = 8;             // TF32 WMMA指令的K维大小，硬件固定8
  constexpr int BLOCK_WARPS_M = 4;      // block内warp在M方向的排布数量
  constexpr int BLOCK_WARPS_N = 2;      // block内warp在N方向的排布数量，共4x2=8个warp
  constexpr int WARP_TILES_M = 2;       // 每个warp在M方向负责的WMMA tile数量
  constexpr int WARP_TILES_N = 4;       // 每个warp在N方向负责的WMMA tile数量，共2x4=8个tile
  // s_a 2 ways bank conflicts within warp, after pad 4 -> 2 ways bank
  // conflicts. s_b 8 ways bank conflicts within warp, after pad 4 -> 4 ways
  // bank conflicts. so, the best padding policy for s_a and s_b is A_PAD=0,
  // B_PAD=0/4/8. B_PAD consume 16x~ less smem than A_PAD, 8xB_PAD vs 128xA_PAD.
  constexpr int A_PAD = 0;              // s_a的padding列数，用于缓解bank conflict
  constexpr int B_PAD = 0;              // s_b的padding列数，用于缓解bank conflict
  constexpr int THREADS_PER_BLOCK =     // 每个block的线程数: 4x2x32=256
      (BLOCK_WARPS_M * BLOCK_WARPS_N * WARP_SIZE);
  constexpr int BLOCK_M = WMMA_M * BLOCK_WARPS_M * WARP_TILES_M; // 16x4x2=128
  constexpr int BLOCK_N = WMMA_N * BLOCK_WARPS_N * WARP_TILES_N; // 16x2x4=128
  constexpr int BLOCK_K = WMMA_K;       // 8
  // 各stage配置下的shared memory用量:
  // s2: 2*128*(8)*4=8KB,  2*8*(128+0~4)*4=8.25KB,   12~13KB
  // s3: 3*128*(8)*4=12KB, 3*8*(128+0~4)*4=12.375KB, 24~25KB
  // s4: 4*128*(8)*4=16KB, 4*8*(128+0~4)*4=16.5KB,   32~33KB

  if (swizzle) {
    assert(swizzle_stride % 256 == 0);
    switch (stages) {
    case 2:
      LAUNCH_16168_STAGE_SWIZZLE_DSMEM_KERNEL(2, swizzle_stride);
      break;
    case 3:
      LAUNCH_16168_STAGE_SWIZZLE_DSMEM_KERNEL(3, swizzle_stride);
      break;
    case 4:
      LAUNCH_16168_STAGE_SWIZZLE_DSMEM_KERNEL(4, swizzle_stride);
      break;
    case 5:
      LAUNCH_16168_STAGE_SWIZZLE_DSMEM_KERNEL(5, swizzle_stride);
      break;
    default:
      LAUNCH_16168_STAGE_SWIZZLE_DSMEM_KERNEL(2, swizzle_stride);
      break;
    }
  } else {
    switch (stages) {
    case 2:
      LAUNCH_16168_STAGE_NO_SWIZZLE_DSMEM_KERNEL(2);
      break;
    case 3:
      LAUNCH_16168_STAGE_NO_SWIZZLE_DSMEM_KERNEL(3);
      break;
    case 4:
      LAUNCH_16168_STAGE_NO_SWIZZLE_DSMEM_KERNEL(4);
      break;
    case 5:
      LAUNCH_16168_STAGE_NO_SWIZZLE_DSMEM_KERNEL(5);
      break;
    default:
      LAUNCH_16168_STAGE_NO_SWIZZLE_DSMEM_KERNEL(2);
      break;
    }
  }
}
