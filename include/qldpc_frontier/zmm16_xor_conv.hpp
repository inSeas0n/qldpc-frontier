#pragma once
// Pure header-only C++20 AVX-512 / AVX2 / Scalar 16-lane ZMM16 XOR-Convolution Engine
// Zero external dependencies. Enforces Wall H4: zero-FMA contraction (/fp:precise) for exact parity.
//
// Mathematical operation (Guided Frontier Algorithm 1, |b| <= 4 => 2^4 = 16 states = 1 ZMM register):
//   P_{t-1}[u] = (1 - q) * P_t[u] + q * P_t[u ^ mu]   for all u in 0..15, mu in 0..15.

#include <array>
#include <cstdint>
#include <cstring>

#if defined(_MSC_VER)
#include <intrin.h>
#include <immintrin.h>
#elif defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#include <immintrin.h>
#include <cpuid.h>
#endif

// Zero-FMA contraction guard (Wall H4: bit-exact IEEE-754 parity between SIMD and scalar)
#if defined(_MSC_VER)
#pragma float_control(precise, on, push)
#pragma fp_contract(off)
#elif defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize("fp-contract=off")
#endif

namespace qldpc_frontier {

enum class SimdBackend : int32_t {
    Scalar = 0,
    AVX2 = 1,
    AVX512 = 2,
};

// Runtime CPUID + OSXSAVE check so AVX-512 / AVX2 paths never SIGILL on unsupported hosts.
inline SimdBackend detect_best_simd_backend() noexcept {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    int cpu_info[4] = {0, 0, 0, 0};
    __cpuid(cpu_info, 0);
    const int max_leaf = cpu_info[0];
    if (max_leaf < 7) return SimdBackend::Scalar;

    __cpuid(cpu_info, 1);
    const bool osxsave = (cpu_info[2] & (1 << 27)) != 0;
    const bool avx = (cpu_info[2] & (1 << 28)) != 0;
    if (!osxsave || !avx) return SimdBackend::Scalar;

    const uint64_t xcr0 = _xgetbv(0);
    const bool ymm_ok = (xcr0 & 0x6ULL) == 0x6ULL;
    const bool zmm_ok = (xcr0 & 0xE6ULL) == 0xE6ULL;

    __cpuidex(cpu_info, 7, 0);
    const bool has_avx2 = (cpu_info[1] & (1 << 5)) != 0;
    const bool has_avx512f = (cpu_info[1] & (1 << 16)) != 0;

#if defined(__AVX512F__)
    if (has_avx512f && zmm_ok) return SimdBackend::AVX512;
#endif
#if defined(__AVX2__) || defined(__AVX512F__)
    if (has_avx2 && ymm_ok) return SimdBackend::AVX2;
#endif
    (void)has_avx512f;
    (void)zmm_ok;
    (void)has_avx2;
    (void)ymm_ok;
    return SimdBackend::Scalar;
#elif defined(__GNUC__) || defined(__clang__)
#if defined(__AVX512F__)
    if (__builtin_cpu_supports("avx512f")) return SimdBackend::AVX512;
#endif
#if defined(__AVX2__)
    if (__builtin_cpu_supports("avx2")) return SimdBackend::AVX2;
#endif
    return SimdBackend::Scalar;
#else
    return SimdBackend::Scalar;
#endif
}

// Compile-time 64-byte aligned XOR permutation tables for u -> u ^ mu (mu in 0..15).
struct alignas(64) XorPermTables {
    alignas(64) int32_t perm16_i32[16][16];
    alignas(64) int64_t perm8_i64[8][8];
    alignas(32) int32_t perm8_i32[8][8];

    constexpr XorPermTables() : perm16_i32{}, perm8_i64{}, perm8_i32{} {
        for (int mu = 0; mu < 16; ++mu) {
            for (int u = 0; u < 16; ++u) {
                perm16_i32[mu][u] = u ^ mu;
            }
        }
        for (int mu = 0; mu < 8; ++mu) {
            for (int u = 0; u < 8; ++u) {
                perm8_i64[mu][u] = static_cast<int64_t>(u ^ mu);
                perm8_i32[mu][u] = static_cast<int32_t>(u ^ mu);
            }
        }
    }
};

inline constexpr XorPermTables kXorPerm{};

// ---------------------------------------------------------------------------
// Scalar Reference Implementations (Canonical Zero-FMA Ground Truth)
// ---------------------------------------------------------------------------

inline void zmm16_xor_conv_step_f32_scalar(
    const float* __restrict in_p,
    float* __restrict out_p,
    float q,
    uint8_t mu) noexcept {
    const uint8_t m = mu & 0x0Fu;
    if (m == 0u) {
        if (out_p != in_p) std::memcpy(out_p, in_p, 16 * sizeof(float));
        return;
    }
    const float one_minus_q = 1.0f - q;
    alignas(64) float tmp[16];
    for (uint8_t u = 0; u < 16; ++u) {
        const float a = one_minus_q * in_p[u];
        const float b = q * in_p[u ^ m];
        tmp[u] = a + b;
    }
    std::memcpy(out_p, tmp, 16 * sizeof(float));
}

inline void zmm16_xor_conv_step_f64_scalar(
    const double* __restrict in_p,
    double* __restrict out_p,
    double q,
    uint8_t mu) noexcept {
    const uint8_t m = mu & 0x0Fu;
    if (m == 0u) {
        if (out_p != in_p) std::memcpy(out_p, in_p, 16 * sizeof(double));
        return;
    }
    const double one_minus_q = 1.0 - q;
    alignas(64) double tmp[16];
    for (uint8_t u = 0; u < 16; ++u) {
        const double a = one_minus_q * in_p[u];
        const double b = q * in_p[u ^ m];
        tmp[u] = a + b;
    }
    std::memcpy(out_p, tmp, 16 * sizeof(double));
}

// ---------------------------------------------------------------------------
// AVX2 Fallback Implementations (2x YMM float32, 4x YMM float64)
// ---------------------------------------------------------------------------

#if defined(__AVX2__) || defined(__AVX512F__)
inline void zmm16_xor_conv_step_f32_avx2(
    const float* __restrict in_p,
    float* __restrict out_p,
    float q,
    uint8_t mu) noexcept {
    const uint8_t m = mu & 0x0Fu;
    if (m == 0u) {
        if (out_p != in_p) std::memcpy(out_p, in_p, 16 * sizeof(float));
        return;
    }
    const __m256 v_lo = _mm256_loadu_ps(in_p);
    const __m256 v_hi = _mm256_loadu_ps(in_p + 8);
    const __m256i v_idx = _mm256_load_si256(reinterpret_cast<const __m256i*>(kXorPerm.perm8_i32[m & 7u]));
    const __m256 v_q = _mm256_set1_ps(q);
    const __m256 v_omq = _mm256_set1_ps(1.0f - q);

    __m256 p_lo, p_hi;
    if ((m & 8u) == 0u) {
        p_lo = _mm256_permutevar8x32_ps(v_lo, v_idx);
        p_hi = _mm256_permutevar8x32_ps(v_hi, v_idx);
    } else {
        p_lo = _mm256_permutevar8x32_ps(v_hi, v_idx);
        p_hi = _mm256_permutevar8x32_ps(v_lo, v_idx);
    }
    const __m256 o_lo = _mm256_add_ps(_mm256_mul_ps(v_omq, v_lo), _mm256_mul_ps(v_q, p_lo));
    const __m256 o_hi = _mm256_add_ps(_mm256_mul_ps(v_omq, v_hi), _mm256_mul_ps(v_q, p_hi));
    _mm256_storeu_ps(out_p, o_lo);
    _mm256_storeu_ps(out_p + 8, o_hi);
}

inline __m256d permute4_xor_pd(__m256d v, uint8_t m2) noexcept {
    switch (m2 & 3u) {
        case 0u: return v;
        case 1u: return _mm256_permute4x64_pd(v, 0xB1); // [1,0,3,2]
        case 2u: return _mm256_permute4x64_pd(v, 0x4E); // [2,3,0,1]
        default: return _mm256_permute4x64_pd(v, 0x1B); // [3,2,1,0]
    }
}

inline void zmm16_xor_conv_step_f64_avx2(
    const double* __restrict in_p,
    double* __restrict out_p,
    double q,
    uint8_t mu) noexcept {
    const uint8_t m = mu & 0x0Fu;
    if (m == 0u) {
        if (out_p != in_p) std::memcpy(out_p, in_p, 16 * sizeof(double));
        return;
    }
    const __m256d v[4] = {
        _mm256_loadu_pd(in_p),
        _mm256_loadu_pd(in_p + 4),
        _mm256_loadu_pd(in_p + 8),
        _mm256_loadu_pd(in_p + 12),
    };
    const __m256d v_q = _mm256_set1_pd(q);
    const __m256d v_omq = _mm256_set1_pd(1.0 - q);
    const uint8_t blk_xor = static_cast<uint8_t>(m >> 2u);
    const uint8_t lane_xor = static_cast<uint8_t>(m & 3u);
    for (uint8_t b = 0; b < 4; ++b) {
        const __m256d p = permute4_xor_pd(v[b ^ blk_xor], lane_xor);
        const __m256d o = _mm256_add_pd(_mm256_mul_pd(v_omq, v[b]), _mm256_mul_pd(v_q, p));
        _mm256_storeu_pd(out_p + b * 4, o);
    }
}
#else
inline void zmm16_xor_conv_step_f32_avx2(
    const float* __restrict in_p, float* __restrict out_p, float q, uint8_t mu) noexcept {
    zmm16_xor_conv_step_f32_scalar(in_p, out_p, q, mu);
}
inline void zmm16_xor_conv_step_f64_avx2(
    const double* __restrict in_p, double* __restrict out_p, double q, uint8_t mu) noexcept {
    zmm16_xor_conv_step_f64_scalar(in_p, out_p, q, mu);
}
#endif

// ---------------------------------------------------------------------------
// AVX-512 Single-Register ZMM16 Implementations (Pure AVX-512F vpermps/vpermpd)
// ---------------------------------------------------------------------------

#if defined(__AVX512F__)
inline void zmm16_xor_conv_step_f32_avx512(
    const float* __restrict in_p,
    float* __restrict out_p,
    float q,
    uint8_t mu) noexcept {
    const uint8_t m = mu & 0x0Fu;
    if (m == 0u) {
        if (out_p != in_p) std::memcpy(out_p, in_p, 16 * sizeof(float));
        return;
    }
    // ENTIRE 16-lane |b| <= 4 table fits in ONE 512-bit ZMM register!
    const __m512 v_p = _mm512_loadu_ps(in_p);
    const __m512i v_idx = _mm512_load_si512(reinterpret_cast<const void*>(kXorPerm.perm16_i32[m]));
    const __m512 v_perm = _mm512_permutexvar_ps(v_idx, v_p);
    const __m512 v_omq = _mm512_set1_ps(1.0f - q);
    const __m512 v_q = _mm512_set1_ps(q);
    // Explicit mul + add (no FMA contraction under /fp:precise) for bit-exact scalar parity
    const __m512 v_out = _mm512_add_ps(_mm512_mul_ps(v_omq, v_p), _mm512_mul_ps(v_q, v_perm));
    _mm512_storeu_ps(out_p, v_out);
}

inline void zmm16_xor_conv_step_f64_avx512(
    const double* __restrict in_p,
    double* __restrict out_p,
    double q,
    uint8_t mu) noexcept {
    const uint8_t m = mu & 0x0Fu;
    if (m == 0u) {
        if (out_p != in_p) std::memcpy(out_p, in_p, 16 * sizeof(double));
        return;
    }
    const __m512d v_lo = _mm512_loadu_pd(in_p);
    const __m512d v_hi = _mm512_loadu_pd(in_p + 8);
    const __m512i v_idx = _mm512_load_si512(reinterpret_cast<const void*>(kXorPerm.perm8_i64[m & 7u]));
    const __m512d v_omq = _mm512_set1_pd(1.0 - q);
    const __m512d v_q = _mm512_set1_pd(q);

    __m512d p_lo, p_hi;
    if ((m & 8u) == 0u) {
        p_lo = _mm512_permutexvar_pd(v_idx, v_lo);
        p_hi = _mm512_permutexvar_pd(v_idx, v_hi);
    } else {
        p_lo = _mm512_permutexvar_pd(v_idx, v_hi);
        p_hi = _mm512_permutexvar_pd(v_idx, v_lo);
    }
    const __m512d o_lo = _mm512_add_pd(_mm512_mul_pd(v_omq, v_lo), _mm512_mul_pd(v_q, p_lo));
    const __m512d o_hi = _mm512_add_pd(_mm512_mul_pd(v_omq, v_hi), _mm512_mul_pd(v_q, p_hi));
    _mm512_storeu_pd(out_p, o_lo);
    _mm512_storeu_pd(out_p + 8, o_hi);
}
#else
inline void zmm16_xor_conv_step_f32_avx512(
    const float* __restrict in_p, float* __restrict out_p, float q, uint8_t mu) noexcept {
    zmm16_xor_conv_step_f32_avx2(in_p, out_p, q, mu);
}
inline void zmm16_xor_conv_step_f64_avx512(
    const double* __restrict in_p, double* __restrict out_p, double q, uint8_t mu) noexcept {
    zmm16_xor_conv_step_f64_avx2(in_p, out_p, q, mu);
}
#endif

// ---------------------------------------------------------------------------
// Dispatched Single-Step & In-Register Multi-Column Backward Suffix Pass
// ---------------------------------------------------------------------------

inline void zmm16_xor_conv_step_f32(
    const float* __restrict in_p,
    float* __restrict out_p,
    float q,
    uint8_t mu,
    SimdBackend backend) noexcept {
    switch (backend) {
        case SimdBackend::AVX512:
            zmm16_xor_conv_step_f32_avx512(in_p, out_p, q, mu);
            return;
        case SimdBackend::AVX2:
            zmm16_xor_conv_step_f32_avx2(in_p, out_p, q, mu);
            return;
        case SimdBackend::Scalar:
        default:
            zmm16_xor_conv_step_f32_scalar(in_p, out_p, q, mu);
            return;
    }
}

inline void zmm16_xor_conv_step_f64(
    const double* __restrict in_p,
    double* __restrict out_p,
    double q,
    uint8_t mu,
    SimdBackend backend) noexcept {
    switch (backend) {
        case SimdBackend::AVX512:
            zmm16_xor_conv_step_f64_avx512(in_p, out_p, q, mu);
            return;
        case SimdBackend::AVX2:
            zmm16_xor_conv_step_f64_avx2(in_p, out_p, q, mu);
            return;
        case SimdBackend::Scalar:
        default:
            zmm16_xor_conv_step_f64_scalar(in_p, out_p, q, mu);
            return;
    }
}

// Backward suffix pass for one block `b` over n_cols columns in sweep order:
// Writes P_{t, b}[0..15] for t = 0..n_cols into `out_tables[t * 16 .. t * 16 + 15]`,
// where P_{n_cols, b}(u) = 1[u == 0] and P_{t-1, b} = conv(P_{t, b}, q[t-1], mu[t-1]).
// Register-resident inner loop when AVX-512 is active!
inline void backward_suffix_conv_block_f32(
    int32_t n_cols,
    const float* __restrict q_col,
    const uint8_t* __restrict mu_col,
    float* __restrict out_tables,
    SimdBackend backend) noexcept {
    alignas(64) float cur[16] = {
        1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
    };
    std::memcpy(out_tables + static_cast<size_t>(n_cols) * 16u, cur, 16 * sizeof(float));

#if defined(__AVX512F__)
    if (backend == SimdBackend::AVX512) {
        __m512 v_cur = _mm512_load_ps(cur);
        for (int32_t t = n_cols - 1; t >= 0; --t) {
            const uint8_t m = mu_col[t] & 0x0Fu;
            if (m != 0u) {
                const float q = q_col[t];
                const __m512i v_idx = _mm512_load_si512(reinterpret_cast<const void*>(kXorPerm.perm16_i32[m]));
                const __m512 v_perm = _mm512_permutexvar_ps(v_idx, v_cur);
                v_cur = _mm512_add_ps(
                    _mm512_mul_ps(_mm512_set1_ps(1.0f - q), v_cur),
                    _mm512_mul_ps(_mm512_set1_ps(q), v_perm));
            }
            _mm512_storeu_ps(out_tables + static_cast<size_t>(t) * 16u, v_cur);
        }
        return;
    }
#endif
    for (int32_t t = n_cols - 1; t >= 0; --t) {
        const uint8_t m = mu_col[t] & 0x0Fu;
        if (m != 0u) {
            zmm16_xor_conv_step_f32(cur, cur, q_col[t], m, backend);
        }
        std::memcpy(out_tables + static_cast<size_t>(t) * 16u, cur, 16 * sizeof(float));
    }
}

inline void backward_suffix_conv_block_f64(
    int32_t n_cols,
    const double* __restrict q_col,
    const uint8_t* __restrict mu_col,
    double* __restrict out_tables,
    SimdBackend backend) noexcept {
    alignas(64) double cur[16] = {
        1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    };
    std::memcpy(out_tables + static_cast<size_t>(n_cols) * 16u, cur, 16 * sizeof(double));

#if defined(__AVX512F__)
    if (backend == SimdBackend::AVX512) {
        __m512d v_lo = _mm512_load_pd(cur);
        __m512d v_hi = _mm512_load_pd(cur + 8);
        for (int32_t t = n_cols - 1; t >= 0; --t) {
            const uint8_t m = mu_col[t] & 0x0Fu;
            if (m != 0u) {
                const double q = q_col[t];
                const __m512i v_idx = _mm512_load_si512(reinterpret_cast<const void*>(kXorPerm.perm8_i64[m & 7u]));
                const __m512d v_omq = _mm512_set1_pd(1.0 - q);
                const __m512d v_q = _mm512_set1_pd(q);
                __m512d p_lo, p_hi;
                if ((m & 8u) == 0u) {
                    p_lo = _mm512_permutexvar_pd(v_idx, v_lo);
                    p_hi = _mm512_permutexvar_pd(v_idx, v_hi);
                } else {
                    p_lo = _mm512_permutexvar_pd(v_idx, v_hi);
                    p_hi = _mm512_permutexvar_pd(v_idx, v_lo);
                }
                v_lo = _mm512_add_pd(_mm512_mul_pd(v_omq, v_lo), _mm512_mul_pd(v_q, p_lo));
                v_hi = _mm512_add_pd(_mm512_mul_pd(v_omq, v_hi), _mm512_mul_pd(v_q, p_hi));
            }
            _mm512_storeu_pd(out_tables + static_cast<size_t>(t) * 16u, v_lo);
            _mm512_storeu_pd(out_tables + static_cast<size_t>(t) * 16u + 8u, v_hi);
        }
        return;
    }
#endif
    for (int32_t t = n_cols - 1; t >= 0; --t) {
        const uint8_t m = mu_col[t] & 0x0Fu;
        if (m != 0u) {
            zmm16_xor_conv_step_f64(cur, cur, q_col[t], m, backend);
        }
        std::memcpy(out_tables + static_cast<size_t>(t) * 16u, cur, 16 * sizeof(double));
    }
}

} // namespace qldpc_frontier

#if defined(_MSC_VER)
#pragma float_control(pop)
#elif defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif
