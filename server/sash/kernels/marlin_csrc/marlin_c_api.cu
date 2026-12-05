/*
 * Pure C-ABI W4A16 Marlin Tensor Core CUDA kernels (SM80 / SM86 / SM89 / SM120).
 *
 * Zero dependencies on PyTorch headers, libtorch, or pybind11.
 * Compiles into a standalone Windows .dll or Linux .so usable directly from Python
 * ctypes with torch.Tensor.data_ptr() and torch.cuda.current_stream().cuda_stream,
 * including inside CUDA Graph capture.
 */

#include "marlin_c_api.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

constexpr int kApiVersion = 1;

// Threadblock tiling: 4 warps, 1 warp = 16 columns along N -> 64 columns per CTA.
constexpr int kWarpsPerBlock = 4;
constexpr int kThreadsPerBlock = kWarpsPerBlock * 32;  // 128
constexpr int kBlockN = 64;
constexpr int kTileM = 16;       // M-rows processed per warp per MMA tile
constexpr int kTileK = 16;       // K-elements per MMA k16 instruction
constexpr int kMaxMTiles = 4;    // Up to 64 rows per CTA

// Split-K persistent scratch layout inside `workspace`:
//   [0 .. kMaxLockTiles * 4) : int32 atomic completion counters (must start at 0)
//   [kLocksBytes ..)         : float32 partial accumulators [tile_idx][split_idx][16][64]
constexpr int kMaxLockTiles = 2048;
constexpr int kLocksBytes = kMaxLockTiles * static_cast<int>(sizeof(int));
constexpr int kPartialSlotFloats = kTileM * kBlockN;  // 1024 floats = 4096 bytes
constexpr int kMaxPartialSlots = 4096;                // 16 MB partials
constexpr int kRecommendedWorkspaceBytes =
    kLocksBytes + kMaxPartialSlots * kPartialSlotFloats * static_cast<int>(sizeof(float));

template <typename T>
struct DtypeTraits;

template <>
struct DtypeTraits<__half> {
    static __device__ __forceinline__ uint32_t bias_magic() { return 0x64006400u; }  // (1024, 1024)
    static __device__ __forceinline__ __half2 zero_offset() {
        return __floats2half2_rn(-1032.0f, -1032.0f);  // -(1024 + zp=8)
    }
    static __device__ __forceinline__ uint32_t packed_from_pair(float a, float b) {
        __half2 h = __floats2half2_rn(a, b);
        return *reinterpret_cast<const uint32_t*>(&h);
    }
    static __device__ __forceinline__ uint32_t mul_scale(uint32_t packed_val, __half s) {
        __half2 v = *reinterpret_cast<const __half2*>(&packed_val);
        __half2 sv = __half2half2(s);
        __half2 out = __hmul2(v, sv);
        return *reinterpret_cast<const uint32_t*>(&out);
    }
    static __device__ __forceinline__ uint32_t dequant_two(uint32_t w, int shift, __half s) {
        uint32_t raw = ((w >> shift) & 0x000F000Fu) | bias_magic();
        __half2 sub = __hadd2(*reinterpret_cast<const __half2*>(&raw), zero_offset());
        __half2 scaled = __hmul2(sub, __half2half2(s));
        return *reinterpret_cast<const uint32_t*>(&scaled);
    }
    static __device__ __forceinline__ void mma_m16n8k16(
        const uint32_t a[4],
        const uint32_t b[2],
        float c[4]
    ) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0, %1, %2, %3}, "
            "{%4, %5, %6, %7}, "
            "{%8, %9}, "
            "{%0, %1, %2, %3};\n"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
              "r"(b[0]), "r"(b[1]));
#else
        (void)a; (void)b; (void)c;
#endif
    }
};

template <>
struct DtypeTraits<__nv_bfloat16> {
    static __device__ __forceinline__ uint32_t bias_magic() { return 0x43004300u; }  // (128, 128)
    static __device__ __forceinline__ __nv_bfloat162 zero_offset() {
        return __floats2bfloat162_rn(-136.0f, -136.0f);  // -(128 + zp=8)
    }
    static __device__ __forceinline__ uint32_t packed_from_pair(float a, float b) {
        __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
        return *reinterpret_cast<const uint32_t*>(&v);
    }
    static __device__ __forceinline__ uint32_t dequant_two(uint32_t w, int shift, __nv_bfloat16 s) {
        uint32_t raw = ((w >> shift) & 0x000F000Fu) | bias_magic();
        __nv_bfloat162 sub = __hadd2(
            *reinterpret_cast<const __nv_bfloat162*>(&raw),
            zero_offset()
        );
        __nv_bfloat162 scaled = __hmul2(sub, __bfloat162bfloat162(s));
        return *reinterpret_cast<const uint32_t*>(&scaled);
    }
    static __device__ __forceinline__ void mma_m16n8k16(
        const uint32_t a[4],
        const uint32_t b[2],
        float c[4]
    ) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, "
            "{%4, %5, %6, %7}, "
            "{%8, %9}, "
            "{%0, %1, %2, %3};\n"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
              "r"(b[0]), "r"(b[1]));
#else
        (void)a; (void)b; (void)c;
#endif
    }
};

__device__ __forceinline__ void cp_async_16B(void* smem_ptr, const void* gmem_ptr, bool pred) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    if (pred) {
        asm volatile(
            "cp.async.cg.shared.global [%0], [%1], 16;\n"
            :
            : "r"(smem_addr), "l"(gmem_ptr));
    } else {
        *reinterpret_cast<uint4*>(smem_ptr) = make_uint4(0, 0, 0, 0);
    }
#else
    if (pred) {
        *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
    } else {
        *reinterpret_cast<uint4*>(smem_ptr) = make_uint4(0, 0, 0, 0);
    }
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" :::);
#endif
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
#endif
}

__device__ __forceinline__ uint32_t extract_gptq_nibble(
    const uint32_t* __restrict__ qweight_kn,
    int k_row,
    int n_col,
    int size_n
) {
    uint32_t word = qweight_kn[(k_row >> 3) * size_n + n_col];
    return (word >> ((k_row & 7) * 4)) & 0xFu;
}

__global__ void repack_gptq_int4_kernel(
    const uint32_t* __restrict__ qweight_kn,
    uint32_t* __restrict__ out_marlin,
    int size_k,
    int size_n
) {
    // 1 block (32 threads = 1 warp) repacks one 16 (K) x 16 (N) tile into 32 contiguous uint32s.
    int k_tile = blockIdx.y;
    int n_tile = blockIdx.x;
    int lane = threadIdx.x;

    int group_id = lane >> 2;  // 0..7
    int t = lane & 3;          // 0..3

    int k_base = k_tile * kTileK;
    int col0 = n_tile * 16 + group_id;
    int col1 = col0 + 8;

    int k0_e = k_base + t * 2;
    int k0_o = k0_e + 1;
    int k1_e = k0_e + 8;
    int k1_o = k1_e + 1;

    uint32_t packed = 0;
    // Low 16 bits hold even-K nibbles; high 16 bits hold odd-K nibbles.
    // Within each half: +0=col0_k0, +4=col0_k1, +8=col1_k0, +12=col1_k1.
    packed |= extract_gptq_nibble(qweight_kn, k0_e, col0, size_n) << 0;
    packed |= extract_gptq_nibble(qweight_kn, k1_e, col0, size_n) << 4;
    packed |= extract_gptq_nibble(qweight_kn, k0_e, col1, size_n) << 8;
    packed |= extract_gptq_nibble(qweight_kn, k1_e, col1, size_n) << 12;

    packed |= extract_gptq_nibble(qweight_kn, k0_o, col0, size_n) << 16;
    packed |= extract_gptq_nibble(qweight_kn, k1_o, col0, size_n) << 20;
    packed |= extract_gptq_nibble(qweight_kn, k0_o, col1, size_n) << 24;
    packed |= extract_gptq_nibble(qweight_kn, k1_o, col1, size_n) << 28;

    int n_tiles = size_n >> 4;
    out_marlin[(k_tile * n_tiles + n_tile) * 32 + lane] = packed;
}

template <typename DType, int BLOCK_M>
__global__ void w4a16_marlin_gemm_kernel(
    const DType* __restrict__ A,
    const uint32_t* __restrict__ B_marlin,
    DType* __restrict__ C,
    const DType* __restrict__ scales,
    int* __restrict__ locks,
    float* __restrict__ partials,
    int M,
    int N,
    int K,
    int group_size,
    int split_k,
    int k_tiles_per_split
) {
    static_assert(BLOCK_M % kTileM == 0 && BLOCK_M <= kMaxMTiles * kTileM, "Invalid BLOCK_M");
    constexpr int kMTiles = BLOCK_M / kTileM;
    // Stride 24 = 16 + 8 avoids shared memory bank conflicts for ldsm/manual A loads.
    constexpr int kAStride = 24;
    // Double-buffered A tile [2][BLOCK_M][kAStride] + epilogue FP32 reduce buffer [kTileM][kBlockN]
    __shared__ DType smem_A[2][BLOCK_M][kAStride];
    __shared__ float smem_out[kTileM][kBlockN + 4];

    const int n_block = blockIdx.x;
    const int m_block = blockIdx.y;
    const int s_idx = blockIdx.z;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group_id = lane >> 2;  // 0..7
    const int t = lane & 3;          // 0..3

    const int m_base = m_block * BLOCK_M;
    const int n_base = n_block * kBlockN;
    const int n_tile = n_block * 4 + warp_id;  // 16-col N tile owned by this warp
    const int n_tiles_total = N >> 4;

    const int total_k_tiles = K >> 4;
    const int k_tile_start = s_idx * k_tiles_per_split;
    if (k_tile_start >= total_k_tiles) {
        return;
    }
    const int k_tile_end = min(total_k_tiles, k_tile_start + k_tiles_per_split);

    // Zero accumulators: [kMTiles][2 sub-N tiles (m16n8)][4 fp32]
    float acc[kMTiles][2][4];
    #pragma unroll
    for (int mt = 0; mt < kMTiles; ++mt) {
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            acc[mt][nt][0] = 0.0f;
            acc[mt][nt][1] = 0.0f;
            acc[mt][nt][2] = 0.0f;
            acc[mt][nt][3] = 0.0f;
        }
    }

    // Helper lambda to async-copy A[m_base : m_base + BLOCK_M, kt*16 : kt*16 + 16] into stage `buf`.
    // 16 bf16/fp16 per row = 32 bytes = 2 threads * 16 bytes per row.
    // Across 128 threads, each step copies 64 rows; since BLOCK_M <= 64, 1 pass suffices!
    auto issue_load_a = [&](int buf, int kt) {
        int row = threadIdx.x >> 1;      // 0..63
        int col8 = (threadIdx.x & 1) * 8;
        if (row < BLOCK_M) {
            int gm = m_base + row;
            int gk = kt * kTileK + col8;
            const void* gptr = A + static_cast<size_t>(gm) * K + gk;
            void* sptr = &smem_A[buf][row][col8];
            cp_async_16B(sptr, gptr, gm < M);
        }
        cp_async_commit();
    };

    int stage = 0;
    issue_load_a(stage, k_tile_start);

    for (int kt = k_tile_start; kt < k_tile_end; ++kt) {
        int next_stage = stage ^ 1;
        if (kt + 1 < k_tile_end) {
            issue_load_a(next_stage, kt + 1);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        // Coalesced load of 16x16 weight tile + per-group scales for this warp.
        uint32_t w_pack = B_marlin[(kt * n_tiles_total + n_tile) * 32 + lane];
        int g_idx = (kt * kTileK) / group_size;
        int col0 = n_tile * 16 + group_id;
        DType s0 = scales[static_cast<size_t>(g_idx) * N + col0];
        DType s1 = scales[static_cast<size_t>(g_idx) * N + col0 + 8];

        uint32_t b0[2];
        uint32_t b1[2];
        b0[0] = DtypeTraits<DType>::dequant_two(w_pack, 0, s0);
        b0[1] = DtypeTraits<DType>::dequant_two(w_pack, 4, s0);
        b1[0] = DtypeTraits<DType>::dequant_two(w_pack, 8, s1);
        b1[1] = DtypeTraits<DType>::dequant_two(w_pack, 12, s1);

        #pragma unroll
        for (int mt = 0; mt < kMTiles; ++mt) {
            int r0 = mt * kTileM + group_id;
            int r1 = r0 + 8;
            int k0 = t * 2;
            int k1 = k0 + 8;

            uint32_t a_frag[4];
            a_frag[0] = *reinterpret_cast<const uint32_t*>(&smem_A[stage][r0][k0]);
            a_frag[1] = *reinterpret_cast<const uint32_t*>(&smem_A[stage][r1][k0]);
            a_frag[2] = *reinterpret_cast<const uint32_t*>(&smem_A[stage][r0][k1]);
            a_frag[3] = *reinterpret_cast<const uint32_t*>(&smem_A[stage][r1][k1]);

            DtypeTraits<DType>::mma_m16n8k16(a_frag, b0, acc[mt][0]);
            DtypeTraits<DType>::mma_m16n8k16(a_frag, b1, acc[mt][1]);
        }

        __syncthreads();
        stage = next_stage;
    }

    if (split_k == 1) {
        // Direct write to C via smem staging -> coalesced global stores.
        #pragma unroll
        for (int mt = 0; mt < kMTiles; ++mt) {
            int c0 = warp_id * 16 + t * 2;
            int c1 = c0 + 8;
            int r0 = group_id;
            int r1 = group_id + 8;

            smem_out[r0][c0]     = acc[mt][0][0];
            smem_out[r0][c0 + 1] = acc[mt][0][1];
            smem_out[r1][c0]     = acc[mt][0][2];
            smem_out[r1][c0 + 1] = acc[mt][0][3];

            smem_out[r0][c1]     = acc[mt][1][0];
            smem_out[r0][c1 + 1] = acc[mt][1][1];
            smem_out[r1][c1]     = acc[mt][1][2];
            smem_out[r1][c1 + 1] = acc[mt][1][3];
            __syncthreads();

            int tile_m_base = m_base + mt * kTileM;
            for (int idx = threadIdx.x; idx < kTileM * kBlockN; idx += kThreadsPerBlock) {
                int lr = idx / kBlockN;
                int lc = idx % kBlockN;
                int gm = tile_m_base + lr;
                if (gm < M) {
                    C[static_cast<size_t>(gm) * N + (n_base + lc)] =
                        DType(smem_out[lr][lc]);
                }
            }
            __syncthreads();
        }
        return;
    }

    // Split-K > 1 (small-M decode path; kMTiles == 1 since BLOCK_M == 16):
    // Step 1: Write FP32 partials into this CTA's exclusive slot in workspace.
    const int tile_idx = m_block * gridDim.x + n_block;
    float* my_slot = partials + static_cast<size_t>(tile_idx * split_k + s_idx) * kPartialSlotFloats;

    int c0 = warp_id * 16 + t * 2;
    int c1 = c0 + 8;
    int r0 = group_id;
    int r1 = group_id + 8;

    smem_out[r0][c0]     = acc[0][0][0];
    smem_out[r0][c0 + 1] = acc[0][0][1];
    smem_out[r1][c0]     = acc[0][0][2];
    smem_out[r1][c0 + 1] = acc[0][0][3];

    smem_out[r0][c1]     = acc[0][1][0];
    smem_out[r0][c1 + 1] = acc[0][1][1];
    smem_out[r1][c1]     = acc[0][1][2];
    smem_out[r1][c1 + 1] = acc[0][1][3];
    __syncthreads();

    for (int idx = threadIdx.x; idx < kPartialSlotFloats; idx += kThreadsPerBlock) {
        int lr = idx / kBlockN;
        int lc = idx % kBlockN;
        my_slot[idx] = smem_out[lr][lc];
    }
    __threadfence();
    __syncthreads();

    // Step 2: Last split-K CTA finishes deterministic FP32 reduction, writes C, resets lock.
    __shared__ int is_last;
    if (threadIdx.x == 0) {
        int done = atomicAdd(&locks[tile_idx], 1) + 1;
        is_last = (done == split_k) ? 1 : 0;
    }
    __syncthreads();

    if (!is_last) {
        return;
    }

    float* base_partials = partials + static_cast<size_t>(tile_idx * split_k) * kPartialSlotFloats;
    for (int idx = threadIdx.x; idx < kPartialSlotFloats; idx += kThreadsPerBlock) {
        int lr = idx / kBlockN;
        int lc = idx % kBlockN;
        int gm = m_base + lr;
        if (gm < M) {
            float sum = 0.0f;
            for (int s = 0; s < split_k; ++s) {
                sum += base_partials[s * kPartialSlotFloats + idx];
            }
            C[static_cast<size_t>(gm) * N + (n_base + lc)] = DType(sum);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        locks[tile_idx] = 0;  // Self-clean for deterministic CUDA Graph replay
    }
}

int choose_split_k(int M, int N, int K, bool has_workspace) {
    if (!has_workspace || M > 32) {
        return 1;
    }
    int n_blocks = N / kBlockN;
    int m_blocks = (M + kTileM - 1) / kTileM;
    int total_tiles = m_blocks * n_blocks;
    if (total_tiles <= 0 || total_tiles > kMaxLockTiles) {
        return 1;
    }
    int total_k_tiles = K >> 4;
    int target_split = (M <= 8) ? 8 : 4;
    if (n_blocks >= 128 && target_split > 4) {
        target_split = 4;
    }
    while (target_split > 1) {
        bool fits_slots = (total_tiles * target_split) <= kMaxPartialSlots;
        bool enough_k = total_k_tiles >= target_split * 2;
        if (fits_slots && enough_k) {
            return target_split;
        }
        target_split >>= 1;
    }
    return 1;
}

template <typename DType>
int launch_gemm_typed(
    const void* A,
    const void* B,
    void* C,
    const void* scales,
    void* workspace,
    int M,
    int N,
    int K,
    int group_size,
    cudaStream_t stream
) {
    int split_k = choose_split_k(M, N, K, workspace != nullptr);
    int block_m = (split_k > 1 || M <= 16) ? 16 : (M <= 32 ? 32 : 64);

    int n_blocks = N / kBlockN;
    int m_blocks = (M + block_m - 1) / block_m;
    int total_k_tiles = K >> 4;
    int k_tiles_per_split = (total_k_tiles + split_k - 1) / split_k;
    int active_splits = (total_k_tiles + k_tiles_per_split - 1) / k_tiles_per_split;
    if (active_splits < split_k) {
        // Ensure lock count equals the exact number of launched split CTAs per tile.
        split_k = active_splits;
    }

    dim3 grid(n_blocks, m_blocks, split_k);
    dim3 block(kThreadsPerBlock);

    int* locks = workspace ? reinterpret_cast<int*>(workspace) : nullptr;
    float* partials = workspace
        ? reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(workspace) + kLocksBytes)
        : nullptr;

    const DType* a_ptr = reinterpret_cast<const DType*>(A);
    const uint32_t* b_ptr = reinterpret_cast<const uint32_t*>(B);
    DType* c_ptr = reinterpret_cast<DType*>(C);
    const DType* s_ptr = reinterpret_cast<const DType*>(scales);

    if (block_m == 16) {
        w4a16_marlin_gemm_kernel<DType, 16><<<grid, block, 0, stream>>>(
            a_ptr, b_ptr, c_ptr, s_ptr, locks, partials, M, N, K, group_size, split_k, k_tiles_per_split);
    } else if (block_m == 32) {
        w4a16_marlin_gemm_kernel<DType, 32><<<grid, block, 0, stream>>>(
            a_ptr, b_ptr, c_ptr, s_ptr, locks, partials, M, N, K, group_size, split_k, k_tiles_per_split);
    } else {
        w4a16_marlin_gemm_kernel<DType, 64><<<grid, block, 0, stream>>>(
            a_ptr, b_ptr, c_ptr, s_ptr, locks, partials, M, N, K, group_size, split_k, k_tiles_per_split);
    }
    return (cudaGetLastError() == cudaSuccess) ? LUMINE2_MARLIN_OK : LUMINE2_MARLIN_ERR_CUDA;
}

}  // namespace

extern "C" {

int marlin_c_api_version(void) {
    return kApiVersion;
}

const char* marlin_last_error_string(int err_code) {
    switch (err_code) {
        case LUMINE2_MARLIN_OK:
            return "ok";
        case LUMINE2_MARLIN_ERR_INVALID_ARG:
            return "invalid argument or shape alignment (requires M>0, N%64==0, K%128==0, group_size in {32,64,128})";
        case LUMINE2_MARLIN_ERR_UNSUPPORTED:
            return "unsupported dtype_flag (use 0 for fp16, 1 for bf16)";
        case LUMINE2_MARLIN_ERR_CUDA:
            return cudaGetErrorString(cudaGetLastError());
        default:
            return "unknown error";
    }
}

int marlin_recommended_workspace_bytes(int max_m, int max_n, int max_k) {
    (void)max_m;
    (void)max_n;
    (void)max_k;
    return kRecommendedWorkspaceBytes;
}

int marlin_repack_gptq_int4(
    const void* qweight_kn,
    void* out_marlin,
    int size_k,
    int size_n,
    void* cuda_stream
) {
    if (!qweight_kn || !out_marlin || size_k <= 0 || size_n <= 0 ||
        (size_k % 128) != 0 || (size_n % 64) != 0) {
        return LUMINE2_MARLIN_ERR_INVALID_ARG;
    }
    dim3 grid(size_n / 16, size_k / 16);
    dim3 block(32);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream);
    repack_gptq_int4_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const uint32_t*>(qweight_kn),
        reinterpret_cast<uint32_t*>(out_marlin),
        size_k,
        size_n
    );
    return (cudaGetLastError() == cudaSuccess) ? LUMINE2_MARLIN_OK : LUMINE2_MARLIN_ERR_CUDA;
}

int marlin_w4a16_gemm(
    const void* A,
    const void* B,
    void* C,
    const void* scales,
    void* workspace,
    int M,
    int N,
    int K,
    int group_size,
    int dtype_flag,
    void* cuda_stream
) {
    if (!A || !B || !C || !scales || M <= 0 || N <= 0 || K <= 0 ||
        (N % 64) != 0 || (K % 128) != 0 ||
        (group_size != 32 && group_size != 64 && group_size != 128)) {
        return LUMINE2_MARLIN_ERR_INVALID_ARG;
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream);
    if (dtype_flag == LUMINE2_MARLIN_DTYPE_FP16) {
        return launch_gemm_typed<__half>(A, B, C, scales, workspace, M, N, K, group_size, stream);
    }
    if (dtype_flag == LUMINE2_MARLIN_DTYPE_BF16) {
        return launch_gemm_typed<__nv_bfloat16>(A, B, C, scales, workspace, M, N, K, group_size, stream);
    }
    return LUMINE2_MARLIN_ERR_UNSUPPORTED;
}

}  // extern "C"
