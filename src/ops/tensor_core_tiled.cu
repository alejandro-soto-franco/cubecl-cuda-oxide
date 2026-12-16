// The README gives the CUDA 12.9 build command for the embedded PTX.

namespace {

constexpr unsigned WARP_M = 32;
constexpr unsigned WARP_N = 32;
constexpr unsigned WARPS_M = 2;
constexpr unsigned WARPS_N = 2;
// The Rust launcher uses the same block and tile dimensions.
constexpr unsigned TILE_M = WARPS_M * WARP_M;
constexpr unsigned TILE_N = WARPS_N * WARP_N;
constexpr unsigned TILE_K = 32;
constexpr unsigned THREADS = 32 * WARPS_M * WARPS_N;
constexpr unsigned SHARED_STRIDE = TILE_K + 4;

__device__ __forceinline__ unsigned tf32(float x) {
    unsigned result;
    asm("cvt.rn.tf32.f32 %0, %1;" : "=r"(result) : "f"(x));
    return result;
}

__device__ __forceinline__ void mma(float (&c)[4], const unsigned (&a)[4],
                                     const unsigned (&b)[2]) {
    asm("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

template <unsigned Rows>
__device__ __forceinline__ void load_tile(
    unsigned (&tile)[Rows][SHARED_STRIDE], const float* input,
    unsigned row_start, unsigned k_start, unsigned stride) {
    // Each group of eight threads reads a contiguous row of the K tile.
    #pragma unroll
    for (unsigned i = threadIdx.x; i < Rows * TILE_K / 4; i += THREADS) {
        const unsigned r = i / (TILE_K / 4);
        const unsigned k = (i % (TILE_K / 4)) * 4;
        const auto address = __cvta_generic_to_global(input + (row_start + r) * stride + k_start + k);
        float x, y, z, w;
        asm("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
            : "=f"(x), "=f"(y), "=f"(z), "=f"(w) : "l"(address) : "memory");
        const unsigned shared = __cvta_generic_to_shared(&tile[r][k]);
        asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};"
            :: "r"(shared), "r"(tf32(x)), "r"(tf32(y)), "r"(tf32(z)), "r"(tf32(w)) : "memory");
    }
}

__device__ __forceinline__ void store_pair(float* out, float first, float second) {
    const auto address = __cvta_generic_to_global(out);
    asm volatile("st.global.v2.f32 [%0], {%1,%2};"
                 :: "l"(address), "f"(first), "f"(second) : "memory");
}

} // namespace

// The launcher admits only full tiles with 16-byte aligned inputs and contiguous K.
extern "C" __global__ __launch_bounds__(THREADS) void forge_tf32_tiled(
    const float* __restrict__ lhs, const float* __restrict__ rhs,
    const float* __restrict__ bias, float* __restrict__ output,
    const unsigned* __restrict__ info) {
    // Four padding elements rotate the shared bank used by each row.
    __shared__ __align__(16) unsigned a_s[TILE_M][SHARED_STRIDE];
    __shared__ __align__(16) unsigned b_s[TILE_N][SHARED_STRIDE];

    const unsigned n = info[1];
    const unsigned inner = info[2];
    const unsigned a_stride = info[3];
    const unsigned b_stride = info[6];
    const unsigned bias_stride = info[7];
    const unsigned mode = info[8];
    const unsigned block_m = blockIdx.y * TILE_M;
    const unsigned block_n = blockIdx.x * TILE_N;
    const unsigned warp = threadIdx.x >> 5;
    const unsigned warp_m = (warp / WARPS_N) * WARP_M;
    const unsigned warp_n = (warp % WARPS_N) * WARP_N;
    // A fragment lane owns two rows and two output columns.
    const unsigned group = (threadIdx.x & 31) >> 2;
    const unsigned lane = threadIdx.x & 3;
    float accum[WARP_M / 16][WARP_N / 8][4] = {};

    for (unsigned kb = 0; kb < inner; kb += TILE_K) {
        load_tile(a_s, lhs, block_m, kb, a_stride);
        load_tile(b_s, rhs, block_n, kb, b_stride);
        __syncthreads();

        #pragma unroll
        for (unsigned k = 0; k < TILE_K; k += 8) {
            unsigned a[WARP_M / 16][4];
            unsigned b[WARP_N / 8][2];
            #pragma unroll
            for (unsigned i = 0; i < WARP_M / 16; ++i) {
                const unsigned r = warp_m + i * 16 + group;
                a[i][0] = a_s[r][k + lane];
                a[i][1] = a_s[r + 8][k + lane];
                a[i][2] = a_s[r][k + lane + 4];
                a[i][3] = a_s[r + 8][k + lane + 4];
            }
            #pragma unroll
            for (unsigned j = 0; j < WARP_N / 8; ++j) {
                const unsigned r = warp_n + j * 8 + group;
                b[j][0] = b_s[r][k + lane];
                b[j][1] = b_s[r][k + lane + 4];
            }
            #pragma unroll
            for (unsigned i = 0; i < WARP_M / 16; ++i) {
                #pragma unroll
                for (unsigned j = 0; j < WARP_N / 8; ++j) {
                    mma(accum[i][j], a[i], b[j]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (unsigned j = 0; j < WARP_N / 8; ++j) {
        const unsigned col = block_n + warp_n + j * 8 + lane * 2;
        const float b0 = mode ? bias[col * bias_stride] : 0.0f;
        const float b1 = mode ? bias[(col + 1) * bias_stride] : 0.0f;
        #pragma unroll
        for (unsigned i = 0; i < WARP_M / 16; ++i) {
            const unsigned row = block_m + warp_m + i * 16 + group;
            #pragma unroll
            for (unsigned v = 0; v < 4; ++v) {
                float& value = accum[i][j][v];
                if (mode) value += v & 1 ? b1 : b0;
                if (mode == 2 && value <= 0.0f) value = 0.0f;
            }
            store_pair(output + row * n + col, accum[i][j][0], accum[i][j][1]);
            store_pair(output + (row + 8) * n + col, accum[i][j][2], accum[i][j][3]);
        }
    }
}
