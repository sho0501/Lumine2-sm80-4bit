#ifndef LUMINE2_MARLIN_C_API_H_
#define LUMINE2_MARLIN_C_API_H_

#ifdef _WIN32
#define LUMINE2_MARLIN_EXPORT __declspec(dllexport)
#else
#define LUMINE2_MARLIN_EXPORT __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Supported dtype_flag values for marlin_w4a16_gemm. */
#define LUMINE2_MARLIN_DTYPE_FP16 0
#define LUMINE2_MARLIN_DTYPE_BF16 1

/* Status return codes (0 == success). */
#define LUMINE2_MARLIN_OK 0
#define LUMINE2_MARLIN_ERR_INVALID_ARG -1
#define LUMINE2_MARLIN_ERR_UNSUPPORTED -2
#define LUMINE2_MARLIN_ERR_CUDA -3

/** Return ABI version implemented by this shared library (currently 1). */
LUMINE2_MARLIN_EXPORT int marlin_c_api_version(void);

/** Return a human-readable description for a status code returned by this library. */
LUMINE2_MARLIN_EXPORT const char* marlin_last_error_string(int err_code);

/**
 * Return recommended byte size for the persistent split-K scratch workspace
 * passed to marlin_w4a16_gemm(). Safe to share across layers on the same GPU
 * stream; deterministic and self-cleaning for CUDA Graph capture.
 */
LUMINE2_MARLIN_EXPORT int marlin_recommended_workspace_bytes(
    int max_m,
    int max_n,
    int max_k
);

/**
 * Repack GPTQ INT4 weight tensor [size_k / 8, size_n] (row-major int32, 8 nibbles
 * along K per int32, symmetric zp=8) into MMA-native Marlin layout [size_k / 16, size_n * 2]
 * (same total int32 count: (size_k / 8) * size_n).
 *
 * Requirements: size_k % 128 == 0, size_n % 64 == 0, non-null device pointers.
 */
LUMINE2_MARLIN_EXPORT int marlin_repack_gptq_int4(
    const void* qweight_kn,
    void* out_marlin,
    int size_k,
    int size_n,
    void* cuda_stream
);

/**
 * Run W4A16 GEMM: C[M, N] = A[M, K] * dequant(B_marlin, scales)^T (note: B_marlin
 * holds repacked KxN weights with scales[K / group_size, N]).
 *
 * Parameters:
 *   A           - device pointer to [M, K] activation (FP16 or BF16 row-major)
 *   B           - device pointer to repacked Marlin weight produced by marlin_repack_gptq_int4
 *   C           - device pointer to [M, N] output (same dtype as A, row-major)
 *   scales      - device pointer to [K / group_size, N] group scales (same dtype as A, row-major)
 *   workspace   - optional zero-initialized scratch workspace (>= marlin_recommended_workspace_bytes)
 *                 used for CUDA-graph-safe split-K decode; pass NULL to force split_k=1
 *   M, N, K     - matrix dimensions (M > 0, N % 64 == 0, K % 128 == 0)
 *   group_size  - quantization group size (32, 64, or 128)
 *   dtype_flag  - 0 for FP16 (__half), 1 for BF16 (__nv_bfloat16)
 *   cuda_stream - raw cudaStream_t cast to void* (0 / NULL uses default stream)
 */
LUMINE2_MARLIN_EXPORT int marlin_w4a16_gemm(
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
);

#ifdef __cplusplus
}
#endif

#endif /* LUMINE2_MARLIN_C_API_H_ */
