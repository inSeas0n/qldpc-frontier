#pragma once
// Pure header-only C++20 Exact GF(2) Pauli-Tableau SEC Verifier & Deterministic DEM Shot Sampler.
// Zero external dependencies. Enforces Wall H3 (fail-closed crosstalk/disjointness verification)
// and Wall H5 (sealed-seed Xoshiro256** / SplitMix64 circuit shot generation).

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

namespace qldpc_frontier {

// Deterministic SplitMix64 + Xoshiro256** PRNG for sealed-seed Monte Carlo circuit sampling.
struct SealedRng {
    uint64_t s[4];

    static uint64_t splitmix64(uint64_t& x) noexcept {
        uint64_t z = (x += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    explicit SealedRng(uint64_t seed) noexcept {
        uint64_t st = seed;
        s[0] = splitmix64(st);
        s[1] = splitmix64(st);
        s[2] = splitmix64(st);
        s[3] = splitmix64(st);
    }

    static uint64_t rotl(uint64_t x, int k) noexcept {
        return (x << k) | (x >> (64 - k));
    }

    uint64_t next_u64() noexcept {
        const uint64_t result = rotl(s[1] * 5ULL, 7) * 9ULL;
        const uint64_t t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = rotl(s[3], 45);
        return result;
    }

    // Uniform double in [0, 1) with 53 bits of precision.
    double next_uniform() noexcept {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }
};

struct SecVerifyCppReport {
    bool valid = false;
    int32_t per_tick_collisions = 0;
    int32_t x_to_z_crosstalk = 0;
    int32_t z_to_x_crosstalk = 0;
    int32_t stab_mismatch_x = 0;
    int32_t stab_mismatch_z = 0;
};

// Exact Heisenberg Pauli-tableau SEC verification over CNOT tick layers.
// Qubits: [0..n_data-1] data, [n_data..n_data+n_x-1] X-ancillas, [n_data+n_x..n_q-1] Z-ancillas.
// `tick_offsets` has length depth+1; gates k in [tick_offsets[t], tick_offsets[t+1]) are (ctrl[k], tgt[k]).
inline SecVerifyCppReport verify_sec_schedule_tableau(
    int32_t n_data,
    int32_t n_x,
    int32_t n_z,
    const uint8_t* hx_row_major, // shape (n_x, n_data)
    const uint8_t* hz_row_major, // shape (n_z, n_data)
    int32_t depth,
    const int32_t* tick_offsets,
    const int32_t* gate_ctrls,
    const int32_t* gate_tgts) {
    SecVerifyCppReport rep{};
    const int32_t n_q = n_data + n_x + n_z;
    const int32_t words = (n_q + 63) / 64;

    // 1. Per-tick qubit disjointness check
    std::vector<uint8_t> used(static_cast<size_t>(n_q), 0);
    for (int32_t t = 0; t < depth; ++t) {
        std::fill(used.begin(), used.end(), 0);
        for (int32_t k = tick_offsets[t]; k < tick_offsets[t + 1]; ++k) {
            const int32_t c = gate_ctrls[k];
            const int32_t g = gate_tgts[k];
            if (c < 0 || c >= n_q || g < 0 || g >= n_q || c == g || used[c] || used[g]) {
                rep.per_tick_collisions += 1;
            }
            if (c >= 0 && c < n_q) used[c] = 1;
            if (g >= 0 && g < n_q) used[g] = 1;
        }
    }

    // 2. Bit-packed Heisenberg propagation of X_ancilla and Z_ancilla generators
    auto get_bit = [](const std::vector<uint64_t>& tab, int32_t row, int32_t w_stride, int32_t q) -> uint64_t {
        return (tab[static_cast<size_t>(row) * w_stride + (q >> 6)] >> (q & 63)) & 1ULL;
    };
    auto xor_bit = [](std::vector<uint64_t>& tab, int32_t row, int32_t w_stride, int32_t q, uint64_t val) {
        tab[static_cast<size_t>(row) * w_stride + (q >> 6)] ^= (val << (q & 63));
    };

    std::vector<uint64_t> x_tab(static_cast<size_t>(n_x) * words, 0ULL);
    for (int32_t i = 0; i < n_x; ++i) {
        xor_bit(x_tab, i, words, n_data + i, 1ULL);
    }

    std::vector<uint64_t> z_tab(static_cast<size_t>(n_z) * words, 0ULL);
    for (int32_t i = 0; i < n_z; ++i) {
        xor_bit(z_tab, i, words, n_data + n_x + i, 1ULL);
    }

    for (int32_t t = 0; t < depth; ++t) {
        for (int32_t k = tick_offsets[t]; k < tick_offsets[t + 1]; ++k) {
            const int32_t c = gate_ctrls[k];
            const int32_t g = gate_tgts[k];
            if (c < 0 || c >= n_q || g < 0 || g >= n_q) continue;
            // CNOT(c, g): X_c -> X_c X_g, Z_g -> Z_c Z_g
            for (int32_t i = 0; i < n_x; ++i) {
                const uint64_t xc = get_bit(x_tab, i, words, c);
                if (xc) xor_bit(x_tab, i, words, g, 1ULL);
            }
            for (int32_t i = 0; i < n_z; ++i) {
                const uint64_t zg = get_bit(z_tab, i, words, g);
                if (zg) xor_bit(z_tab, i, words, c, 1ULL);
            }
        }
    }

    // 3. Audit X-ancilla final states
    for (int32_t i = 0; i < n_x; ++i) {
        bool x2z = false;
        for (int32_t q = n_data + n_x; q < n_q; ++q) {
            if (get_bit(x_tab, i, words, q)) {
                x2z = true;
                break;
            }
        }
        if (x2z) rep.x_to_z_crosstalk += 1;

        bool mismatch = false;
        for (int32_t q = 0; q < n_data; ++q) {
            if (get_bit(x_tab, i, words, q) != static_cast<uint64_t>(hx_row_major[i * n_data + q] & 1u)) {
                mismatch = true;
                break;
            }
        }
        for (int32_t a = 0; a < n_x; ++a) {
            const uint64_t expected = (a == i) ? 1ULL : 0ULL;
            if (get_bit(x_tab, i, words, n_data + a) != expected) {
                mismatch = true;
                break;
            }
        }
        if (mismatch) rep.stab_mismatch_x += 1;
    }

    // 4. Audit Z-ancilla final states
    for (int32_t i = 0; i < n_z; ++i) {
        bool z2x = false;
        for (int32_t q = n_data; q < n_data + n_x; ++q) {
            if (get_bit(z_tab, i, words, q)) {
                z2x = true;
                break;
            }
        }
        if (z2x) rep.z_to_x_crosstalk += 1;

        bool mismatch = false;
        for (int32_t q = 0; q < n_data; ++q) {
            if (get_bit(z_tab, i, words, q) != static_cast<uint64_t>(hz_row_major[i * n_data + q] & 1u)) {
                mismatch = true;
                break;
            }
        }
        for (int32_t a = 0; a < n_z; ++a) {
            const uint64_t expected = (a == i) ? 1ULL : 0ULL;
            if (get_bit(z_tab, i, words, n_data + n_x + a) != expected) {
                mismatch = true;
                break;
            }
        }
        if (mismatch) rep.stab_mismatch_z += 1;
    }

    rep.valid = (rep.per_tick_collisions == 0 && rep.x_to_z_crosstalk == 0 &&
                 rep.z_to_x_crosstalk == 0 && rep.stab_mismatch_x == 0 &&
                 rep.stab_mismatch_z == 0);
    return rep;
}

// Compact correlated circuit DEM representation for ultra-fast shot sampling & cross-sector Bayes updates.
struct CorrelatedDem {
    int32_t n_mechs = 0;
    int32_t m_target = 0;
    int32_t n_target = 0;
    int32_t m_helper = 0;
    int32_t n_helper = 0;
    int32_t k_logical = 0;

    // Mechanism table (length n_mechs)
    std::vector<double> mech_probs;
    std::vector<int32_t> mech_to_target; // -1 if empty in target sector
    std::vector<int32_t> mech_to_helper; // -1 if empty in helper sector

    // Target sector column sparse incidence (CSC): col j touches dets target_col_rows[off[j]..off[j+1])
    std::vector<int32_t> target_col_offsets;
    std::vector<int32_t> target_col_rows;
    std::vector<uint64_t> target_col_obs; // up to 64 logical observables (covers Mitten k=60!)
    std::vector<double> target_probs;
    std::vector<int32_t> target_col_rounds;

    // Helper sector column sparse incidence (CSC)
    std::vector<int32_t> helper_col_offsets;
    std::vector<int32_t> helper_col_rows;
    std::vector<double> helper_probs;
    std::vector<int32_t> helper_col_rounds;
};

struct SampledShot {
    std::vector<uint8_t> syn_target;
    std::vector<uint8_t> syn_helper;
    uint64_t true_logical = 0ULL;
};

// Sample `n_shots` exact circuit-level shots from a correlated DEM under a sealed 64-bit seed.
inline void sample_dem_shots(
    const CorrelatedDem& dem,
    uint64_t seed,
    int32_t n_shots,
    std::vector<uint8_t>& out_syn_target, // shape (n_shots, m_target)
    std::vector<uint8_t>& out_syn_helper, // shape (n_shots, m_helper)
    std::vector<uint64_t>& out_logicals) {
    out_syn_target.assign(static_cast<size_t>(n_shots) * dem.m_target, 0u);
    out_syn_helper.assign(static_cast<size_t>(n_shots) * dem.m_helper, 0u);
    out_logicals.assign(static_cast<size_t>(n_shots), 0ULL);

    SealedRng rng(seed);
    for (int32_t s = 0; s < n_shots; ++s) {
        uint8_t* st = out_syn_target.data() + static_cast<size_t>(s) * dem.m_target;
        uint8_t* sh = out_syn_helper.data() + static_cast<size_t>(s) * dem.m_helper;
        uint64_t log_mask = 0ULL;
        for (int32_t i = 0; i < dem.n_mechs; ++i) {
            if (rng.next_uniform() < dem.mech_probs[i]) {
                const int32_t tc = dem.mech_to_target[i];
                if (tc >= 0) {
                    for (int32_t k = dem.target_col_offsets[tc]; k < dem.target_col_offsets[tc + 1]; ++k) {
                        st[dem.target_col_rows[k]] ^= 1u;
                    }
                    log_mask ^= dem.target_col_obs[tc];
                }
                const int32_t hc = dem.mech_to_helper[i];
                if (hc >= 0) {
                    for (int32_t k = dem.helper_col_offsets[hc]; k < dem.helper_col_offsets[hc + 1]; ++k) {
                        sh[dem.helper_col_rows[k]] ^= 1u;
                    }
                }
            }
        }
        out_logicals[s] = log_mask;
    }
}

} // namespace qldpc_frontier
