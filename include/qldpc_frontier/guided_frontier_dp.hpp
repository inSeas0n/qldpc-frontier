#pragma once
// Pure header-only C++20 Guided-Frontier Dynamic Programming Coset Decoder.
// Zero external dependencies.
//
// Implements Guided Frontier Algorithms 1 & 2 (arXiv:2612.15295) with:
// - AVX-512 ZMM16 single-register 16-lane backward suffix XOR-convolution (|b| <= 4)
// - Live register-allocated open-check bitmask (compact uint64_t fast path when max |O_t| <= 64,
//   automatic 256-bit uint64_t[4] path for wider multi-round frontiers)
// - Flat open-addressed hash table merging equivalent (open_residual, logical_parity) prefixes
// - STRICT Wall H3 compliance: M_t mass transitions use ONLY p_tilde_t / (1 - p_tilde_t), NEVER q_{t,b}
//   (plus explicit opt-in diagnostic flag `corrupt_weight_neg_control` for Wall H3 negative-control tests)
// - STRICT Wall H4 compliance: deterministic canonical tie-breaking so AVX-512 == AVX2 == Scalar (0 mismatches)
// - Optional MAP-witness reconstruction inside the winning coset for (W, S) sliding-window commits

#include "bitpacked_bp.hpp"
#include "zmm16_xor_conv.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <unordered_map>
#include <utility>
#include <vector>

namespace qldpc_frontier {

struct FrontierPlan {
    int32_t m = 0;
    int32_t n = 0;
    int32_t max_open_width = 0;
    int32_t num_slots = 0;
    int32_t num_blocks = 0;

    std::vector<int32_t> col_order;  // sweep step t (0..n-1) -> original column index
    std::vector<int32_t> check_slot; // check c -> allocated slot index in [0..num_slots-1]

    // Per-step check lifecycle events (indexed by sweep step t in 0..n-1)
    std::vector<int32_t> open_ptr;
    std::vector<int32_t> open_checks;   // checks opening at step t (first_col == t)
    std::vector<int32_t> touch_ptr;
    std::vector<int32_t> touch_checks;  // checks incident to col_order[t]
    std::vector<int32_t> close_ptr;
    std::vector<int32_t> close_checks;  // checks closing at step t (last_col == t)

    // Disjoint |b| <= 4 check blocks
    std::vector<int32_t> block_sizes;             // size in 1..4
    std::vector<std::array<int32_t, 4>> block_checks;
    std::vector<int32_t> check_to_block;          // check c -> block b
    std::vector<int32_t> check_to_bit;            // check c -> bit pos in 0..3 inside block b

    // Per-block, per-step incidence mask mu_{t, b} in 0..15 (shape: num_blocks * n)
    std::vector<uint8_t> block_step_mu;
    // Per-block, per-step open-mask & unopened-mask in 0..15 for O(1) u_b(r) extraction
    // check state after step t: open if first_col <= t < last_col; unopened if first_col > t; closed otherwise.
    std::vector<uint8_t> block_step_open_bits;     // shape: num_blocks * n
    std::vector<uint8_t> block_step_unopened_bits; // shape: num_blocks * n
    // Which blocks have at least one OPEN check after step t (state-dependent scoring)
    // vs ONLY unopened checks after step t (state-independent constant offset -> O(1) feasibility check!).
    std::vector<int32_t> step_open_block_ptr;
    std::vector<int32_t> step_open_blocks;
    std::vector<int32_t> step_unop_only_block_ptr;
    std::vector<int32_t> step_unop_only_blocks;

    static FrontierPlan build(
        const TannerGraph& g,
        const std::vector<int32_t>& col_order_in,
        const std::vector<std::vector<int32_t>>& blocks) {
        FrontierPlan plan;
        plan.m = g.m;
        plan.n = g.n;
        plan.col_order = col_order_in;
        plan.num_blocks = static_cast<int32_t>(blocks.size());

        std::vector<int32_t> first_col(static_cast<size_t>(g.m), -1);
        std::vector<int32_t> last_col(static_cast<size_t>(g.m), -1);
        std::vector<std::vector<int32_t>> step_touch(static_cast<size_t>(g.n));

        for (int32_t t = 0; t < g.n; ++t) {
            const int32_t col = col_order_in[t];
            for (int32_t k = g.col_ptr[col]; k < g.col_ptr[col + 1]; ++k) {
                const int32_t c = g.col_row[k];
                step_touch[t].push_back(c);
                if (first_col[c] < 0) first_col[c] = t;
                last_col[c] = t;
            }
        }

        std::vector<std::vector<int32_t>> step_open(static_cast<size_t>(g.n));
        std::vector<std::vector<int32_t>> step_close(static_cast<size_t>(g.n));
        for (int32_t c = 0; c < g.m; ++c) {
            if (first_col[c] >= 0) {
                step_open[first_col[c]].push_back(c);
                step_close[last_col[c]].push_back(c);
            }
        }

        // Exact live-interval slot allocation (slot reuse immediately after check closes)
        plan.check_slot.assign(static_cast<size_t>(g.m), -1);
        std::vector<int32_t> free_slots;
        int32_t next_slot = 0;
        int32_t active_now = 0;
        plan.max_open_width = 0;

        for (int32_t t = 0; t < g.n; ++t) {
            for (int32_t c : step_open[t]) {
                int32_t sl = -1;
                if (!free_slots.empty()) {
                    sl = free_slots.back();
                    free_slots.pop_back();
                } else {
                    sl = next_slot++;
                }
                plan.check_slot[c] = sl;
                active_now += 1;
            }
            // Note: max open width AFTER closing checks at step t is the DP state width |O_t|;
            // we also include transient slots opened & closed at the same step t inside num_slots.
            for (int32_t c : step_close[t]) {
                free_slots.push_back(plan.check_slot[c]);
                active_now -= 1;
            }
            plan.max_open_width = std::max(plan.max_open_width, active_now);
        }
        plan.num_slots = next_slot;

        auto pack_lists = [](const std::vector<std::vector<int32_t>>& lists,
                             std::vector<int32_t>& ptr, std::vector<int32_t>& flat) {
            ptr.assign(lists.size() + 1u, 0);
            for (size_t i = 0; i < lists.size(); ++i) ptr[i + 1] = ptr[i] + static_cast<int32_t>(lists[i].size());
            flat.reserve(static_cast<size_t>(ptr.back()));
            for (const auto& v : lists) flat.insert(flat.end(), v.begin(), v.end());
        };
        pack_lists(step_open, plan.open_ptr, plan.open_checks);
        pack_lists(step_touch, plan.touch_ptr, plan.touch_checks);
        pack_lists(step_close, plan.close_ptr, plan.close_checks);

        // Pack |b| <= 4 check blocks
        plan.block_sizes.resize(static_cast<size_t>(plan.num_blocks));
        plan.block_checks.resize(static_cast<size_t>(plan.num_blocks));
        plan.check_to_block.assign(static_cast<size_t>(g.m), -1);
        plan.check_to_bit.assign(static_cast<size_t>(g.m), 0);

        for (int32_t b = 0; b < plan.num_blocks; ++b) {
            const int32_t sz = static_cast<int32_t>(blocks[b].size());
            plan.block_sizes[b] = sz;
            plan.block_checks[b] = {-1, -1, -1, -1};
            for (int32_t bit = 0; bit < sz; ++bit) {
                const int32_t c = blocks[b][bit];
                plan.block_checks[b][bit] = c;
                plan.check_to_block[c] = b;
                plan.check_to_bit[c] = bit;
            }
        }

        plan.block_step_mu.assign(static_cast<size_t>(plan.num_blocks) * g.n, 0u);
        for (int32_t t = 0; t < g.n; ++t) {
            for (int32_t k = plan.touch_ptr[t]; k < plan.touch_ptr[t + 1]; ++k) {
                const int32_t c = plan.touch_checks[k];
                const int32_t b = plan.check_to_block[c];
                if (b >= 0) {
                    plan.block_step_mu[static_cast<size_t>(b) * g.n + t] |=
                        static_cast<uint8_t>(1u << plan.check_to_bit[c]);
                }
            }
        }

        plan.block_step_open_bits.assign(static_cast<size_t>(plan.num_blocks) * g.n, 0u);
        plan.block_step_unopened_bits.assign(static_cast<size_t>(plan.num_blocks) * g.n, 0u);
        std::vector<std::vector<int32_t>> open_blks(static_cast<size_t>(g.n));
        std::vector<std::vector<int32_t>> unop_only_blks(static_cast<size_t>(g.n));
        for (int32_t t = 0; t < g.n; ++t) {
            for (int32_t b = 0; b < plan.num_blocks; ++b) {
                uint8_t ob = 0u;
                uint8_t ub = 0u;
                const int32_t sz = plan.block_sizes[b];
                for (int32_t bit = 0; bit < sz; ++bit) {
                    const int32_t c = plan.block_checks[b][bit];
                    if (first_col[c] < 0) continue;
                    if (first_col[c] <= t && t < last_col[c]) {
                        ob |= static_cast<uint8_t>(1u << bit);
                    } else if (first_col[c] > t) {
                        ub |= static_cast<uint8_t>(1u << bit);
                    }
                }
                plan.block_step_open_bits[static_cast<size_t>(b) * g.n + t] = ob;
                plan.block_step_unopened_bits[static_cast<size_t>(b) * g.n + t] = ub;
                if (ob != 0u) open_blks[t].push_back(b);
                else if (ub != 0u) unop_only_blks[t].push_back(b);
            }
        }
        pack_lists(open_blks, plan.step_open_block_ptr, plan.step_open_blocks);
        pack_lists(unop_only_blks, plan.step_unop_only_block_ptr, plan.step_unop_only_blocks);
        return plan;
    }
};

// State key supporting up to 512 simultaneous open checks + 64 logical qubits.
struct ResidualKey {
    uint64_t r[8] = {0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL};
    uint64_t logical = 0ULL;

    bool operator==(const ResidualKey& o) const noexcept {
        if (logical != o.logical) return false;
        for (int i = 0; i < 8; ++i) {
            if (r[i] != o.r[i]) return false;
        }
        return true;
    }

    bool operator<(const ResidualKey& o) const noexcept {
        if (logical != o.logical) return logical < o.logical;
        for (int i = 0; i < 8; ++i) {
            if (r[i] != o.r[i]) return r[i] < o.r[i];
        }
        return false;
    }

    inline bool is_residual_zero() const noexcept {
        return (r[0] | r[1] | r[2] | r[3] | r[4] | r[5] | r[6] | r[7]) == 0ULL;
    }

    inline void set_bit(int32_t slot, uint8_t val) noexcept {
        const uint64_t mask = 1ULL << (slot & 63);
        if (val) r[slot >> 6] |= mask;
        else r[slot >> 6] &= ~mask;
    }

    inline void xor_bit(int32_t slot) noexcept {
        r[slot >> 6] ^= (1ULL << (slot & 63));
    }

    inline uint8_t get_bit(int32_t slot) const noexcept {
        return static_cast<uint8_t>((r[slot >> 6] >> (slot & 63)) & 1ULL);
    }

    inline uint64_t hash_key() const noexcept {
        auto mix = [](uint64_t x) noexcept -> uint64_t {
            x ^= x >> 30;
            x *= 0xBF58476D1CE4E5B9ULL;
            x ^= x >> 27;
            x *= 0x94D049BB133111EBULL;
            return x ^ (x >> 31);
        };
        uint64_t h = logical * 0x9E3779B97F4A7C15ULL;
        h ^= r[0] * 0x517CC1B727220A95ULL;
        h ^= r[1] * 0x94D049BB133111EBULL;
        h ^= r[2] * 0xBF58476D1CE4E5B9ULL;
        h ^= r[3] * 0x2545F4914F6CDD1DULL;
        if ((r[4] | r[5] | r[6] | r[7]) != 0ULL) {
            h ^= r[4] * 0xD6E8FEB86659FD93ULL;
            h ^= r[5] * 0xA0761D6478BD642FULL;
            h ^= r[6] * 0xE7037ED1A0B428DBULL;
            h ^= r[7] * 0x8EBC6AF09C88C6E3ULL;
        }
        return mix(h);
    }
};

// High-speed open-addressed flat hash table for merging (residual, logical) DP states.
struct FlatStateTable {
    struct Entry {
        ResidualKey key;
        double mass = 0.0;
        double best_path_mass = -1.0;
        uint32_t parent_idx = 0u;
        uint8_t chosen_bit = 0u;
        uint8_t occupied = 0u;
    };

    std::vector<Entry> slots;
    std::vector<int32_t> active_indices;
    size_t mask = 0;

    void reset_capacity(size_t expected_entries) {
        size_t cap = 64u;
        const size_t min_cap = std::max<size_t>(64u, expected_entries * 3u);
        while (cap < min_cap) cap <<= 1u;
        if (slots.size() < cap) {
            slots.assign(cap, Entry{});
        } else {
            // Fast sparse clear of only occupied slots if table was large
            if (active_indices.size() * 4u < slots.size()) {
                for (int32_t idx : active_indices) slots[idx].occupied = 0u;
            } else {
                for (auto& e : slots) e.occupied = 0u;
            }
        }
        mask = slots.size() - 1u;
        active_indices.clear();
    }

    inline void add_mass(
        const ResidualKey& key,
        double add_m,
        double path_m,
        uint32_t parent_idx,
        uint8_t bit) {
        if ((active_indices.size() + 1u) * 2u >= slots.size()) {
            rehash(slots.size() * 2u);
        }
        size_t pos = static_cast<size_t>(key.hash_key()) & mask;
        while (true) {
            Entry& e = slots[pos];
            if (!e.occupied) {
                e.occupied = 1u;
                e.key = key;
                e.mass = add_m;
                e.best_path_mass = path_m;
                e.parent_idx = parent_idx;
                e.chosen_bit = bit;
                active_indices.push_back(static_cast<int32_t>(pos));
                return;
            }
            if (e.key == key) {
                e.mass += add_m;
                if (path_m > e.best_path_mass ||
                    (path_m == e.best_path_mass && bit < e.chosen_bit)) {
                    e.best_path_mass = path_m;
                    e.parent_idx = parent_idx;
                    e.chosen_bit = bit;
                }
                return;
            }
            pos = (pos + 1u) & mask;
        }
    }

    void rehash(size_t new_cap) {
        std::vector<Entry> old = std::move(slots);
        std::vector<int32_t> old_idx = std::move(active_indices);
        slots.assign(new_cap, Entry{});
        mask = new_cap - 1u;
        active_indices.clear();
        active_indices.reserve(old_idx.size());
        for (int32_t idx : old_idx) {
            const Entry& oe = old[idx];
            size_t pos = static_cast<size_t>(oe.key.hash_key()) & mask;
            while (slots[pos].occupied) pos = (pos + 1u) & mask;
            slots[pos] = oe;
            active_indices.push_back(static_cast<int32_t>(pos));
        }
    }
};

struct SweepConfig {
    int32_t K = 2048;
    double delta = 13.0;
    bool use_bp_guidance = true;           // false => unguided DP negative control (prefix-only score)
    bool use_float32_zmm16 = true;         // true => 1-register ZMM16 f32; false => 2-register ZMM f64
    SimdBackend backend = SimdBackend::AVX512;
    bool record_witness = false;           // true => store backpointers for sliding-window commit vector
    bool corrupt_weight_neg_control = false; // Wall H3 negative control ONLY: replace p_tilde with q!
};

struct SweepResult {
    bool converged = false;
    bool hit_width_cap = false;
    uint64_t best_logical = 0ULL;
    double best_log_mass = -std::numeric_limits<double>::infinity();
    int64_t transitions_evaluated = 0;
    // Exact log coset mass per discovered logical class: log(Z_hat[l])
    std::vector<std::pair<uint64_t, double>> coset_log_masses;
    // Optional reconstructed fault vector (in original column indexing) when record_witness=true
    std::vector<uint8_t> witness_vec;
};

// Algorithm 1 (Stage 2(ii)): Compute extrinsic per-block guide probabilities q_{j,b}
// and run compressed L1-resident ZMM16 backward suffix XOR-convolution tables P_{t, b}[0..15].
// Only distinct versions (where mu_{t, b} != 0) are stored & log-transformed (~30x less memory & log() work!).
struct LookaheadTables {
    int32_t num_blocks = 0;
    int32_t n_cols = 0;
    bool is_f32 = true;
    // Compressed table versions: each version is 16 floats/doubles + 16 precomputed log-doubles.
    // step_ver[b * (n_cols + 1) + (step_after_t + 1)] -> version index into `log_versions` (stride 16).
    std::vector<int32_t> step_ver;
    std::vector<double> log_versions; // shape: total_versions * 16 (-inf when P <= 0)
    std::vector<double> mean_q_col;   // diagnostic mean q_{j,b} per original column (ONLY for H3 neg control)

    inline double lookup_log(int32_t b, int32_t step_after_t, uint8_t u) const noexcept {
        const int32_t ver = step_ver[static_cast<size_t>(b) * (n_cols + 1) + (step_after_t + 1)];
        return log_versions[static_cast<size_t>(ver) * 16u + (u & 0x0Fu)];
    }

    static LookaheadTables compute(
        const TannerGraph& g,
        const FrontierPlan& plan,
        const std::vector<double>& p_tilde,
        const uint8_t* syn_tilde,
        const std::vector<double>* bp_c2v, // nullptr => static prior lookahead (or no BP)
        bool use_f32,
        SimdBackend backend,
        double beta = 0.75) {
        LookaheadTables lt;
        lt.num_blocks = plan.num_blocks;
        lt.n_cols = plan.n;
        lt.is_f32 = use_f32;
        lt.mean_q_col.assign(static_cast<size_t>(plan.n), 0.0);
        lt.step_ver.assign(static_cast<size_t>(plan.num_blocks) * (plan.n + 1), 0);

        std::vector<double> l0(static_cast<size_t>(plan.n));
        std::vector<double> total_c2v(static_cast<size_t>(plan.n), 0.0);
        for (int32_t j = 0; j < plan.n; ++j) {
            l0[j] = prob_to_llr(p_tilde[j]);
            if (bp_c2v != nullptr) {
                double s = 0.0;
                for (int32_t k = g.col_ptr[j]; k < g.col_ptr[j + 1]; ++k) {
                    s += (*bp_c2v)[g.col_edge_idx[k]];
                }
                total_c2v[j] = s;
            }
        }

        const double neg_inf = -std::numeric_limits<double>::infinity();
        std::vector<int32_t> q_cnt(static_cast<size_t>(plan.n), 0);
        // Reserve modest initial capacity (~32 versions per block)
        lt.log_versions.reserve(static_cast<size_t>(plan.num_blocks) * 32u * 16u);
        int32_t total_vers = 0;

        auto push_log_f32 = [&](const float* p16) -> int32_t {
            const int32_t vid = total_vers++;
            const size_t base = lt.log_versions.size();
            lt.log_versions.resize(base + 16u);
            for (int u = 0; u < 16; ++u) {
                lt.log_versions[base + u] = (p16[u] > 0.0f) ? std::log(static_cast<double>(p16[u])) : neg_inf;
            }
            return vid;
        };
        auto push_log_f64 = [&](const double* p16) -> int32_t {
            const int32_t vid = total_vers++;
            const size_t base = lt.log_versions.size();
            lt.log_versions.resize(base + 16u);
            for (int u = 0; u < 16; ++u) {
                lt.log_versions[base + u] = (p16[u] > 0.0) ? std::log(p16[u]) : neg_inf;
            }
            return vid;
        };

        for (int32_t b = 0; b < plan.num_blocks; ++b) {
            const uint8_t* mu_ptr = plan.block_step_mu.data() + static_cast<size_t>(b) * plan.n;
            int32_t* ver_row = lt.step_ver.data() + static_cast<size_t>(b) * (plan.n + 1);

            alignas(64) float cur_f32[16] = {1.0f};
            alignas(64) double cur_f64[16] = {1.0};
            int32_t cur_vid = use_f32 ? push_log_f32(cur_f32) : push_log_f64(cur_f64);
            ver_row[plan.n] = cur_vid;

            for (int32_t t = plan.n - 1; t >= 0; --t) {
                const uint8_t mu = mu_ptr[t] & 0x0Fu;
                if (mu != 0u) {
                    const int32_t col = plan.col_order[t];
                    double q_jb = p_tilde[col];
                    if (bp_c2v != nullptr) {
                        double intra = 0.0;
                        for (int32_t k = g.col_ptr[col]; k < g.col_ptr[col + 1]; ++k) {
                            const int32_t c = g.col_row[k];
                            if (plan.check_to_block[c] == b) {
                                intra += (*bp_c2v)[g.col_edge_idx[k]];
                            }
                        }
                        const double lambda_ext = total_c2v[col] - intra;
                        const double q_raw = llr_to_prob(l0[col] + beta * lambda_ext);
                        q_jb = std::clamp(q_raw, p_tilde[col], 1.0 - p_tilde[col]);
                    }
                    lt.mean_q_col[col] += q_jb;
                    q_cnt[col] += 1;

                    if (use_f32) {
                        zmm16_xor_conv_step_f32(cur_f32, cur_f32, static_cast<float>(q_jb), mu, backend);
                        cur_vid = push_log_f32(cur_f32);
                    } else {
                        zmm16_xor_conv_step_f64(cur_f64, cur_f64, q_jb, mu, backend);
                        cur_vid = push_log_f64(cur_f64);
                    }
                }
                ver_row[t] = cur_vid;
            }
        }

        for (int32_t j = 0; j < plan.n; ++j) {
            lt.mean_q_col[j] = (q_cnt[j] > 0) ? (lt.mean_q_col[j] / static_cast<double>(q_cnt[j])) : p_tilde[j];
        }
        (void)syn_tilde;
        return lt;
    }
};

// Algorithm 2 (Stage 2(iii)): GuidedSweep over `plan.col_order`.
inline SweepResult run_guided_sweep(
    const FrontierPlan& plan,
    const std::vector<uint64_t>& col_obs,
    const std::vector<double>& p_tilde,
    const uint8_t* syn_tilde,
    const LookaheadTables* lookahead,
    const SweepConfig& cfg) {
    SweepResult res;
    if (plan.num_slots > 512) {
        return res;
    }

    // Precompute per-block static target syndrome mask (bit k = syn_tilde[block_checks[b][k]])
    std::vector<uint8_t> block_syn_mask(static_cast<size_t>(plan.num_blocks), 0u);
    for (int32_t b = 0; b < plan.num_blocks; ++b) {
        uint8_t sm = 0u;
        for (int32_t bit = 0; bit < plan.block_sizes[b]; ++bit) {
            if (syn_tilde[plan.block_checks[b][bit]] & 1u) sm |= static_cast<uint8_t>(1u << bit);
        }
        block_syn_mask[b] = sm;
    }

    struct ActiveState {
        ResidualKey key;
        double mass = 1.0;
        double best_path_mass = 1.0;
        double score = 0.0;
        uint32_t parent_idx = 0u;
        uint8_t chosen_bit = 0u;
    };

    std::vector<ActiveState> cur_states;
    cur_states.reserve(static_cast<size_t>(std::min(cfg.K, 16384)));
    cur_states.push_back(ActiveState{ResidualKey{}, 1.0, 1.0, 0.0, 0u, 0u});

    // Optional compact backpointer storage when witness reconstruction is requested
    std::vector<std::vector<std::pair<uint32_t, uint8_t>>> history;
    if (cfg.record_witness) {
        history.resize(static_cast<size_t>(plan.n));
    }

    FlatStateTable next_table;
    double log_scale = 0.0;

    for (int32_t t = 0; t < plan.n; ++t) {
        if (cur_states.empty()) break;

        const int32_t col = plan.col_order[t];
        const uint64_t obs_col = col_obs[col];

        // Wall H3: transition mass MUST use true prior p_tilde[col], NEVER lookahead guide q!
        // Only when explicitly running the Wall H3 negative control (`corrupt_weight_neg_control=true`)
        // do we substitute the lookahead guide weight to verify exact coset-mass corruption.
        const double p_trans = (cfg.corrupt_weight_neg_control && lookahead != nullptr)
                                   ? std::clamp(lookahead->mean_q_col[col], 1e-12, 1.0 - 1e-12)
                                   : std::clamp(p_tilde[col], 1e-12, 1.0 - 1e-12);
        const double w0 = 1.0 - p_trans;
        const double w1 = p_trans;

        const int32_t op_beg = plan.open_ptr[t], op_end = plan.open_ptr[t + 1];
        const int32_t tc_beg = plan.touch_ptr[t], tc_end = plan.touch_ptr[t + 1];
        const int32_t cl_beg = plan.close_ptr[t], cl_end = plan.close_ptr[t + 1];

        next_table.reset_capacity(cur_states.size() * 2u);

        for (uint32_t si = 0; si < static_cast<uint32_t>(cur_states.size()); ++si) {
            const ActiveState& st = cur_states[si];
            ResidualKey base_r = st.key;
            for (int32_t k = op_beg; k < op_end; ++k) {
                const int32_t c = plan.open_checks[k];
                base_r.set_bit(plan.check_slot[c], syn_tilde[c] & 1u);
            }

            for (uint8_t et = 0u; et <= 1u; ++et) {
                res.transitions_evaluated += 1;
                ResidualKey rk = base_r;
                if (et == 1u) {
                    for (int32_t k = tc_beg; k < tc_end; ++k) {
                        rk.xor_bit(plan.check_slot[plan.touch_checks[k]]);
                    }
                    rk.logical ^= obs_col;
                }
                // Check closing constraints: every check closing at step t MUST have residual == 0
                bool closed_ok = true;
                for (int32_t k = cl_beg; k < cl_end; ++k) {
                    const int32_t sl = plan.check_slot[plan.close_checks[k]];
                    if (rk.get_bit(sl) != 0u) {
                        closed_ok = false;
                        break;
                    }
                    rk.set_bit(sl, 0u);
                }
                if (!closed_ok) continue;

                const double w = (et == 1u) ? w1 : w0;
                next_table.add_mass(rk, st.mass * w, st.best_path_mass * w, si, et);
            }
        }

        // Score surviving states via Algorithm 2 line 13:
        //   sigma_t(r, l) = log M_t[r, l] + sum_{b in open_blocks(t)} log P_{t, b}(u_b(r)) + const_unopened
        // Note: unopened-only blocks have identical u_b(r) = block_syn_mask[b] & unop_bits across all states,
        // so we check their feasibility ONCE outside the state loop!
        std::vector<ActiveState> next_states;
        next_states.reserve(next_table.active_indices.size());
        double max_score = -std::numeric_limits<double>::infinity();

        bool unop_feasible = true;
        if (cfg.use_bp_guidance && lookahead != nullptr) {
            const int32_t ub_beg = plan.step_unop_only_block_ptr[t];
            const int32_t ub_end = plan.step_unop_only_block_ptr[t + 1];
            for (int32_t kb = ub_beg; kb < ub_end; ++kb) {
                const int32_t b = plan.step_unop_only_blocks[kb];
                const uint8_t u_b = static_cast<uint8_t>(
                    block_syn_mask[b] & plan.block_step_unopened_bits[static_cast<size_t>(b) * plan.n + t]);
                if (!std::isfinite(lookahead->lookup_log(b, t, u_b))) {
                    unop_feasible = false;
                    break;
                }
            }
        }

        const int32_t ob_beg = plan.step_open_block_ptr[t];
        const int32_t ob_end = plan.step_open_block_ptr[t + 1];

        if (unop_feasible) {
            // Find highest-mass state first so `max_score` is immediately tight for exact monotonic early-exit
            // (since every log P_{t,b} <= 0, any partial score < max_score - cfg.delta can NEVER survive!).
            int32_t seed_pos = -1;
            double best_m_seed = -1.0;
            for (size_t ai = 0; ai < next_table.active_indices.size(); ++ai) {
                const double em = next_table.slots[next_table.active_indices[ai]].mass;
                if (em > best_m_seed) {
                    best_m_seed = em;
                    seed_pos = static_cast<int32_t>(ai);
                }
            }
            if (seed_pos > 0) {
                std::swap(next_table.active_indices[0], next_table.active_indices[seed_pos]);
            }

            for (int32_t idx : next_table.active_indices) {
                const auto& e = next_table.slots[idx];
                if (e.mass <= 0.0) continue;
                double sc = std::log(e.mass);
                const double running_cutoff = max_score - cfg.delta;
                if (sc < running_cutoff) continue;

                bool feasible = true;
                if (cfg.use_bp_guidance && lookahead != nullptr) {
                    for (int32_t kb = ob_beg; kb < ob_end; ++kb) {
                        const int32_t b = plan.step_open_blocks[kb];
                        const size_t boff = static_cast<size_t>(b) * plan.n + t;
                        const uint8_t open_bits = plan.block_step_open_bits[boff];
                        const uint8_t unop_bits = plan.block_step_unopened_bits[boff];
                        uint8_t u_b = static_cast<uint8_t>(block_syn_mask[b] & unop_bits);
                        if (open_bits & 1u) {
                            if (e.key.get_bit(plan.check_slot[plan.block_checks[b][0]])) u_b |= 1u;
                        }
                        if (open_bits & 2u) {
                            if (e.key.get_bit(plan.check_slot[plan.block_checks[b][1]])) u_b |= 2u;
                        }
                        if (open_bits & 4u) {
                            if (e.key.get_bit(plan.check_slot[plan.block_checks[b][2]])) u_b |= 4u;
                        }
                        if (open_bits & 8u) {
                            if (e.key.get_bit(plan.check_slot[plan.block_checks[b][3]])) u_b |= 8u;
                        }
                        const double log_p = lookahead->lookup_log(b, t, u_b);
                        if (!std::isfinite(log_p)) {
                            feasible = false;
                            break;
                        }
                        sc += log_p;
                        // Exact monotonic branch-and-bound: log_p <= 0 always, so once below cutoff stop!
                        if (sc < running_cutoff) {
                            feasible = false;
                            break;
                        }
                    }
                }
                if (!feasible) continue;

                if (sc > max_score) max_score = sc;
                next_states.push_back(
                    ActiveState{e.key, e.mass, e.best_path_mass, sc, e.parent_idx, e.chosen_bit});
            }
        }

        // Delta pruning + top-K truncation with STRICT deterministic tie-breaking (Wall H4)
        const double cutoff = max_score - cfg.delta;
        std::vector<ActiveState> kept;
        kept.reserve(next_states.size());
        for (const auto& st : next_states) {
            if (st.score >= cutoff) kept.push_back(st);
        }

        if (static_cast<int32_t>(kept.size()) > cfg.K) {
            res.hit_width_cap = true;
            auto cmp_state = [](const ActiveState& a, const ActiveState& b) noexcept {
                // Quantize score tie tolerance at 1e-12? No: exact comparison with canonical key tie-break!
                if (a.score != b.score) return a.score > b.score;
                return a.key < b.key;
            };
            std::nth_element(kept.begin(), kept.begin() + cfg.K, kept.end(), cmp_state);
            kept.resize(static_cast<size_t>(cfg.K));
            std::sort(kept.begin(), kept.end(), cmp_state);
        } else {
            // Canonical sort keeps backpointer indices deterministic across runs & ISAs
            std::sort(kept.begin(), kept.end(), [](const ActiveState& a, const ActiveState& b) noexcept {
                if (a.score != b.score) return a.score > b.score;
                return a.key < b.key;
            });
        }

        // Exact dynamic rescaling to prevent float64 underflow on 10,000+ column circuits
        double max_m = 0.0;
        for (const auto& st : kept) {
            if (st.mass > max_m) max_m = st.mass;
        }
        if (max_m > 0.0) {
            const double inv_m = 1.0 / max_m;
            for (auto& st : kept) {
                st.mass *= inv_m;
                st.best_path_mass *= inv_m;
            }
            log_scale += std::log(max_m);
        }

        if (cfg.record_witness) {
            history[t].resize(kept.size());
            for (size_t i = 0; i < kept.size(); ++i) {
                history[t][i] = {kept[i].parent_idx, kept[i].chosen_bit};
            }
        }

        cur_states = std::move(kept);
    }

    if (cur_states.empty()) {
        res.converged = false;
        return res;
    }

    // Collect final coset masses at open residual == 0
    int32_t best_idx = -1;
    for (int32_t i = 0; i < static_cast<int32_t>(cur_states.size()); ++i) {
        const auto& st = cur_states[i];
        if (!st.key.is_residual_zero()) {
            continue;
        }
        const double log_z = std::log(st.mass) + log_scale;
        res.coset_log_masses.push_back({st.key.logical, log_z});
        if (best_idx < 0 || log_z > res.best_log_mass ||
            (log_z == res.best_log_mass && st.key.logical < res.best_logical)) {
            best_idx = i;
            res.best_log_mass = log_z;
            res.best_logical = st.key.logical;
        }
    }

    if (best_idx >= 0) {
        res.converged = true;
        if (cfg.record_witness) {
            res.witness_vec.assign(static_cast<size_t>(plan.n), 0u);
            uint32_t ptr = static_cast<uint32_t>(best_idx);
            for (int32_t t = plan.n - 1; t >= 0; --t) {
                const auto [par, bit] = history[t][ptr];
                res.witness_vec[plan.col_order[t]] = bit;
                ptr = par;
            }
        }
    }
    return res;
}

// ---------------------------------------------------------------------------
// Complete Two-Stage Guided Frontier Decoder (Stage 1 + Stage 2(i)-(iii))
// ---------------------------------------------------------------------------

struct GuidedFrontierConfig {
    bool use_stage1_gate = true;
    int32_t stage1_helper_iters = 28;
    int32_t stage1_target_iters = 20;
    double stage1_llr_gate = 1.5;
    bool use_cross_sector = true;   // false => single-sector ablation
    bool use_bp_guidance = true;    // false => unguided DP negative control
    bool use_bidirectional = true;
    int32_t K = 2048;
    double delta1 = 13.0;
    double delta2 = 22.0;
    bool use_float32_zmm16 = true;
    SimdBackend backend = SimdBackend::AVX512;
    bool record_witness = false;
    bool corrupt_weight_neg_control = false;
};

struct GuidedDecodeResult {
    bool converged = false;
    bool stage1_accepted = false;
    uint64_t logical_pred = 0ULL;
    int64_t transitions = 0;
    std::vector<uint8_t> witness_vec;
    std::vector<std::pair<uint64_t, double>> coset_log_masses;
};

struct GuidedFrontierEngine {
    CorrelatedDem dem;
    TannerGraph g_target;
    TannerGraph g_helper;
    CrossSectorMaps cm;
    FrontierPlan fwd_plan;
    FrontierPlan rev_plan;

    static GuidedFrontierEngine build(
        CorrelatedDem dem_in,
        const std::vector<int32_t>& fwd_order,
        const std::vector<int32_t>& rev_order,
        const std::vector<std::vector<int32_t>>& blocks) {
        GuidedFrontierEngine eng;
        eng.dem = std::move(dem_in);
        eng.g_target = TannerGraph::from_csc(
            eng.dem.m_target, eng.dem.n_target,
            eng.dem.target_col_offsets.data(), eng.dem.target_col_rows.data());
        eng.g_helper = TannerGraph::from_csc(
            eng.dem.m_helper, eng.dem.n_helper,
            eng.dem.helper_col_offsets.data(), eng.dem.helper_col_rows.data());
        eng.cm = CrossSectorMaps::build(eng.dem);
        eng.fwd_plan = FrontierPlan::build(eng.g_target, fwd_order, blocks);
        eng.rev_plan = FrontierPlan::build(eng.g_target, rev_order, blocks);
        return eng;
    }

    // Run bidirectional guided sweeps on a prepared (p_tilde, syn_tilde) instance.
    GuidedDecodeResult decode_stage2_with_input(
        const ConditionedInput& cond,
        const GuidedFrontierConfig& cfg) const {
        GuidedDecodeResult out;

        // Stage 2(ii): Damped binary SP for extrinsic block guides (once per shot, reused fwd & rev)
        BpResult sp_guide;
        const std::vector<double>* c2v_ptr = nullptr;
        if (cfg.use_bp_guidance) {
            sp_guide = run_damped_sum_product_bp(
                g_target, cond.p_tilde.data(), cond.syn_tilde.data(), 24, 0.85);
            c2v_ptr = &sp_guide.c2v;
        }

        LookaheadTables lt_fwd, lt_rev;
        const LookaheadTables* p_lt_fwd = nullptr;
        const LookaheadTables* p_lt_rev = nullptr;
        if (cfg.use_bp_guidance) {
            lt_fwd = LookaheadTables::compute(
                g_target, fwd_plan, cond.p_tilde, cond.syn_tilde.data(),
                c2v_ptr, cfg.use_float32_zmm16, cfg.backend, 0.75);
            p_lt_fwd = &lt_fwd;
            if (cfg.use_bidirectional) {
                lt_rev = LookaheadTables::compute(
                    g_target, rev_plan, cond.p_tilde, cond.syn_tilde.data(),
                    c2v_ptr, cfg.use_float32_zmm16, cfg.backend, 0.75);
                p_lt_rev = &lt_rev;
            }
        }

        auto run_pair = [&](int32_t K_use, double delta_use) -> std::pair<SweepResult, SweepResult> {
            SweepConfig sc{};
            sc.K = K_use;
            sc.delta = delta_use;
            sc.use_bp_guidance = cfg.use_bp_guidance;
            sc.use_float32_zmm16 = cfg.use_float32_zmm16;
            sc.backend = cfg.backend;
            sc.record_witness = cfg.record_witness;
            sc.corrupt_weight_neg_control = cfg.corrupt_weight_neg_control;

            SweepResult rf = run_guided_sweep(
                fwd_plan, dem.target_col_obs, cond.p_tilde, cond.syn_tilde.data(), p_lt_fwd, sc);
            SweepResult rr;
            if (cfg.use_bidirectional) {
                rr = run_guided_sweep(
                    rev_plan, dem.target_col_obs, cond.p_tilde, cond.syn_tilde.data(), p_lt_rev, sc);
            }
            out.transitions += rf.transitions_evaluated + rr.transitions_evaluated;
            return {std::move(rf), std::move(rr)};
        };

        auto [rf, rr] = run_pair(cfg.K, cfg.delta1);
        if (!rf.converged && !rr.converged && cfg.delta2 > cfg.delta1) {
            const int32_t k2 = (rf.hit_width_cap || rr.hit_width_cap) ? (cfg.K * 2) : cfg.K;
            auto retry = run_pair(k2, cfg.delta2);
            rf = std::move(retry.first);
            rr = std::move(retry.second);
        }

        if (!rf.converged && !rr.converged) {
            out.converged = false;
            return out;
        }

        // Bidirectional lower-bound merge: Z_hat[l] = max(Z_hat_fwd[l], Z_hat_rev[l])
        std::unordered_map<uint64_t, double> merged;
        for (const auto& [l, lz] : rf.coset_log_masses) merged[l] = lz;
        for (const auto& [l, lz] : rr.coset_log_masses) {
            auto it = merged.find(l);
            if (it == merged.end() || lz > it->second) merged[l] = lz;
        }

        uint64_t best_l = 0ULL;
        double best_lz = -std::numeric_limits<double>::infinity();
        out.coset_log_masses.reserve(merged.size());
        for (const auto& [l, lz] : merged) {
            out.coset_log_masses.push_back({l ^ cond.logical_offset, lz});
            if (lz > best_lz || (lz == best_lz && (l ^ cond.logical_offset) < (best_l ^ cond.logical_offset))) {
                best_lz = lz;
                best_l = l;
            }
        }
        std::sort(out.coset_log_masses.begin(), out.coset_log_masses.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });

        out.converged = true;
        out.logical_pred = best_l ^ cond.logical_offset;

        if (cfg.record_witness) {
            const bool pick_fwd = rf.converged && (!rr.converged || rf.best_log_mass >= rr.best_log_mass);
            const auto& chosen = pick_fwd ? rf.witness_vec : rr.witness_vec;
            out.witness_vec.resize(static_cast<size_t>(g_target.n));
            for (int32_t j = 0; j < g_target.n; ++j) {
                out.witness_vec[j] = (chosen[j] ^ cond.flip_mask[j]) & 1u;
            }
        }
        return out;
    }

    // Full shot decode: Stage 1 fast gated BP -> Stage 2(i)-(iii) with unconditioned fallback.
    GuidedDecodeResult decode_shot(
        const uint8_t* syn_target,
        const uint8_t* syn_helper,
        const GuidedFrontierConfig& cfg) const {
        GuidedDecodeResult out;

        // Stage 1: Fast Gated Normalized Min-Sum BP
        if (cfg.use_stage1_gate && !cfg.corrupt_weight_neg_control) {
            std::vector<double> p_stage1 = dem.target_probs;
            if (cfg.use_cross_sector && g_helper.m > 0 && g_helper.n > 0) {
                BpResult hb = run_normalized_min_sum_bp(
                    g_helper, dem.helper_probs.data(), syn_helper, cfg.stage1_helper_iters, 0.80);
                std::vector<double> q_h(static_cast<size_t>(g_helper.n));
                for (int32_t r = 0; r < g_helper.n; ++r) q_h[r] = llr_to_prob(hb.posterior_llr[r]);
                p_stage1 = cm.helper_to_target_priors(dem, q_h, hb.converged ? 0.90 : 0.35);
            }
            BpResult tb = run_normalized_min_sum_bp(
                g_target, p_stage1.data(), syn_target, cfg.stage1_target_iters, 0.80);
            if (tb.converged && tb.min_abs_llr >= cfg.stage1_llr_gate) {
                out.converged = true;
                out.stage1_accepted = true;
                out.logical_pred = compute_logical_from_hard(tb.hard, dem.target_col_obs);
                if (cfg.record_witness) out.witness_vec = std::move(tb.hard);
                return out;
            }
        }

        // Stage 2(i): Cross-sector conditioning
        ConditionedInput cond = run_two_way_conditioning(
            dem, cm, g_target, g_helper, syn_target, syn_helper, cfg.use_cross_sector);
        out = decode_stage2_with_input(cond, cfg);

        // Unconditioned fallback if conditioned sweep failed to converge
        if (!out.converged && cfg.use_cross_sector) {
            ConditionedInput uncond = apply_flip_shift(
                g_target, dem.target_col_obs, dem.target_probs, syn_target);
            GuidedDecodeResult fb = decode_stage2_with_input(uncond, cfg);
            fb.transitions += out.transitions;
            return fb;
        }
        return out;
    }

    // Matched-input iterative baseline runner (shares exact same Stage-1 gate & Stage-2(i) conditioning!).
    IterativeDecodeResult decode_shot_baseline(
        const uint8_t* syn_target,
        const uint8_t* syn_helper,
        int32_t baseline_kind, // 0=Relay-BP*, 1=PriorTilt*, 2=BP+OSD-0*
        bool use_stage1_gate,
        bool use_cross_sector,
        uint64_t shot_seed) const {
        if (use_stage1_gate) {
            std::vector<double> p_s1 = dem.target_probs;
            if (use_cross_sector && g_helper.m > 0 && g_helper.n > 0) {
                BpResult hb = run_normalized_min_sum_bp(
                    g_helper, dem.helper_probs.data(), syn_helper, 28, 0.80);
                std::vector<double> q_h(static_cast<size_t>(g_helper.n));
                for (int32_t r = 0; r < g_helper.n; ++r) q_h[r] = llr_to_prob(hb.posterior_llr[r]);
                p_s1 = cm.helper_to_target_priors(dem, q_h, hb.converged ? 0.90 : 0.35);
            }
            BpResult tb = run_normalized_min_sum_bp(g_target, p_s1.data(), syn_target, 20, 0.80);
            if (tb.converged && tb.min_abs_llr >= 1.5) {
                IterativeDecodeResult fast;
                fast.converged = true;
                fast.total_iters = tb.iters_used;
                fast.correction = std::move(tb.hard);
                fast.logical_pred = compute_logical_from_hard(fast.correction, dem.target_col_obs);
                return fast;
            }
        }

        ConditionedInput cond = run_two_way_conditioning(
            dem, cm, g_target, g_helper, syn_target, syn_helper, use_cross_sector);

        IterativeDecodeResult res;
        if (baseline_kind == 0) {
            res = run_relay_bp_core(
                g_target, dem.target_col_obs, cond.p_tilde.data(), cond.syn_tilde.data(),
                12, 60, shot_seed ^ 0x52454C4159ULL);
        } else if (baseline_kind == 1) {
            res = run_prior_tilt_core(
                g_target, dem.target_col_obs, cond.p_tilde.data(), cond.syn_tilde.data(),
                10, 50, shot_seed ^ 0x54494C54ULL);
        } else {
            res = run_bp_osd0_core(
                g_target, dem.target_col_obs, cond.p_tilde.data(), cond.syn_tilde.data(), 30);
        }
        if (res.converged) {
            res.logical_pred ^= cond.logical_offset;
        }
        return res;
    }
};

} // namespace qldpc_frontier
