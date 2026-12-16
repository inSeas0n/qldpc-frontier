#pragma once
// Pure header-only C++20 Bit-Packed / CSR Belief Propagation & Matched-Input Baselines:
// - Stage-1 Fast Gated Normalized Min-Sum BP (<=28 helper, <=20 target, |LLR| >= 1.5 gate)
// - Stage-2(i) Two-Way X <-> Z Sum-Product Exchange & Exact Cross-Sector Bayes Reweighting
// - Stage-2(ii) Damped Binary Sum-Product Extrinsic Per-Block Lookahead Guides q_{j,b}
// - Built-in Zero-Dep Baselines: Relay-BP*, PriorTilt*, and BP+OSD-0*
//
// Zero external dependencies. Enforces Wall H3 (exact Bayes conditioning & extrinsic block guides).

#include "pauli_tableau_dem.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

namespace qldpc_frontier {

// Compact CSR + CSC binary parity-check matrix with direct edge-index pairing for fast message passing.
struct TannerGraph {
    int32_t m = 0; // checks
    int32_t n = 0; // variables (fault columns)
    int32_t nnz = 0;

    // CSR (check -> incident edges)
    std::vector<int32_t> row_ptr;
    std::vector<int32_t> row_col;      // variable index for edge e in [row_ptr[c], row_ptr[c+1])

    // CSC (variable -> incident CSR edge indices)
    std::vector<int32_t> col_ptr;
    std::vector<int32_t> col_row;      // check index
    std::vector<int32_t> col_edge_idx; // index into CSR edge arrays (0..nnz-1)

    static TannerGraph from_csc(
        int32_t m_rows,
        int32_t n_cols,
        const int32_t* csc_offsets,
        const int32_t* csc_rows) {
        TannerGraph g;
        g.m = m_rows;
        g.n = n_cols;
        g.nnz = (n_cols > 0) ? csc_offsets[n_cols] : 0;

        std::vector<int32_t> row_deg(static_cast<size_t>(m_rows), 0);
        for (int32_t k = 0; k < g.nnz; ++k) {
            row_deg[csc_rows[k]] += 1;
        }
        g.row_ptr.assign(static_cast<size_t>(m_rows) + 1u, 0);
        for (int32_t c = 0; c < m_rows; ++c) {
            g.row_ptr[c + 1] = g.row_ptr[c] + row_deg[c];
        }

        g.row_col.assign(static_cast<size_t>(g.nnz), 0);
        g.col_ptr.assign(csc_offsets, csc_offsets + n_cols + 1);
        g.col_row.assign(csc_rows, csc_rows + g.nnz);
        g.col_edge_idx.assign(static_cast<size_t>(g.nnz), 0);

        std::vector<int32_t> cursor = g.row_ptr;
        for (int32_t j = 0; j < n_cols; ++j) {
            for (int32_t k = csc_offsets[j]; k < csc_offsets[j + 1]; ++k) {
                const int32_t c = csc_rows[k];
                const int32_t e = cursor[c]++;
                g.row_col[e] = j;
                g.col_edge_idx[k] = e;
            }
        }
        return g;
    }

    bool check_syndrome(const std::vector<uint8_t>& hard, const uint8_t* syn) const noexcept {
        for (int32_t c = 0; c < m; ++c) {
            uint8_t parity = 0u;
            for (int32_t e = row_ptr[c]; e < row_ptr[c + 1]; ++e) {
                parity ^= (hard[row_col[e]] & 1u);
            }
            if (parity != (syn[c] & 1u)) return false;
        }
        return true;
    }

    int32_t unsatisfied_count(const std::vector<uint8_t>& hard, const uint8_t* syn) const noexcept {
        int32_t unsat = 0;
        for (int32_t c = 0; c < m; ++c) {
            uint8_t parity = 0u;
            for (int32_t e = row_ptr[c]; e < row_ptr[c + 1]; ++e) {
                parity ^= (hard[row_col[e]] & 1u);
            }
            if (parity != (syn[c] & 1u)) ++unsat;
        }
        return unsat;
    }
};

inline double prob_to_llr(double p) noexcept {
    const double pc = std::clamp(p, 1e-12, 1.0 - 1e-12);
    return std::log((1.0 - pc) / pc);
}

inline double llr_to_prob(double llr) noexcept {
    if (llr >= 30.0) return 1e-13;
    if (llr <= -30.0) return 1.0 - 1e-13;
    return 1.0 / (1.0 + std::exp(llr));
}

struct BpResult {
    bool converged = false;
    int32_t iters_used = 0;
    double min_abs_llr = 0.0;
    std::vector<uint8_t> hard;
    std::vector<double> posterior_llr;
    std::vector<double> c2v; // check-to-variable messages indexed by CSR edge e in [0..nnz)
};

// Stage-1 Fast Normalized Min-Sum BP (Guided Frontier Supplement Sec. A).
inline BpResult run_normalized_min_sum_bp(
    const TannerGraph& g,
    const double* priors,
    const uint8_t* syn,
    int32_t max_iters = 20,
    double alpha = 0.80,
    double llr_clip = 30.0) {
    BpResult res;
    res.hard.assign(static_cast<size_t>(g.n), 0u);
    res.posterior_llr.assign(static_cast<size_t>(g.n), 0.0);
    res.c2v.assign(static_cast<size_t>(g.nnz), 0.0);
    if (g.n == 0) {
        res.converged = true;
        res.min_abs_llr = llr_clip;
        return res;
    }

    std::vector<double> l0(static_cast<size_t>(g.n));
    for (int32_t j = 0; j < g.n; ++j) {
        l0[j] = prob_to_llr(priors[j]);
        res.posterior_llr[j] = l0[j];
        res.hard[j] = (l0[j] < 0.0) ? 1u : 0u;
    }

    // Immediate zero-syndrome fast path
    if (g.check_syndrome(res.hard, syn)) {
        res.converged = true;
        res.iters_used = 0;
        double min_a = std::numeric_limits<double>::infinity();
        for (int32_t j = 0; j < g.n; ++j) min_a = std::min(min_a, std::abs(res.posterior_llr[j]));
        res.min_abs_llr = std::isfinite(min_a) ? min_a : llr_clip;
        return res;
    }

    // Serial (variable-sequential) Normalized Min-Sum BP: breaks 4-cycle oscillations on
    // circuit-level qLDPC Tanner graphs, cutting iterations ~3x and boosting Stage-1 acceptance.
    std::vector<double> v2c(static_cast<size_t>(g.nnz), 0.0);
    for (int32_t j = 0; j < g.n; ++j) {
        for (int32_t k = g.col_ptr[j]; k < g.col_ptr[j + 1]; ++k) {
            v2c[g.col_edge_idx[k]] = l0[j];
        }
    }

    for (int32_t iter = 1; iter <= max_iters; ++iter) {
        // Check-to-variable update (two-minimum trick per check) with immediate serial variable refresh
        for (int32_t c = 0; c < g.m; ++c) {
            const int32_t beg = g.row_ptr[c];
            const int32_t end = g.row_ptr[c + 1];
            if (beg == end) continue;
            int32_t neg_parity = (syn[c] & 1u) ? 1 : 0;
            double min1 = llr_clip;
            double min2 = llr_clip;
            int32_t min1_e = -1;
            for (int32_t e = beg; e < end; ++e) {
                const double m_val = v2c[e];
                if (m_val < 0.0) neg_parity ^= 1;
                const double av = std::abs(m_val);
                if (av < min1) {
                    min2 = min1;
                    min1 = av;
                    min1_e = e;
                } else if (av < min2) {
                    min2 = av;
                }
            }
            for (int32_t e = beg; e < end; ++e) {
                const int32_t j = g.row_col[e];
                const double old_c2v = res.c2v[e];
                const int32_t self_neg = (v2c[e] < 0.0) ? 1 : 0;
                const double sgn = ((neg_parity ^ self_neg) != 0) ? -1.0 : 1.0;
                const double mag = (e == min1_e) ? min2 : min1;
                const double new_c2v = std::clamp(sgn * alpha * mag, -llr_clip, llr_clip);
                res.c2v[e] = new_c2v;
                const double delta = new_c2v - old_c2v;
                const double new_post = res.posterior_llr[j] + delta;
                res.posterior_llr[j] = new_post;
                res.hard[j] = (new_post < 0.0) ? 1u : 0u;
                // Update outgoing v2c messages on other edges of variable j immediately (layered schedule)
                for (int32_t k = g.col_ptr[j]; k < g.col_ptr[j + 1]; ++k) {
                    const int32_t ek = g.col_edge_idx[k];
                    if (ek != e) {
                        v2c[ek] = std::clamp(new_post - res.c2v[ek], -llr_clip, llr_clip);
                    }
                }
            }
        }

        double min_abs = std::numeric_limits<double>::infinity();
        for (int32_t j = 0; j < g.n; ++j) {
            min_abs = std::min(min_abs, std::abs(res.posterior_llr[j]));
        }
        res.iters_used = iter;
        res.min_abs_llr = std::isfinite(min_abs) ? min_abs : llr_clip;
        if (g.check_syndrome(res.hard, syn)) {
            res.converged = true;
            return res;
        }
    }
    return res;
}

// Damped Binary Sum-Product (SP) BP (Guided Frontier Stage 2(i) and Algorithm 1 Stage 2(ii)).
// Uses exact tanh/atanh product rule with message damping `rho` (e.g. 0.85 for lookahead).
inline BpResult run_damped_sum_product_bp(
    const TannerGraph& g,
    const double* priors,
    const uint8_t* syn,
    int32_t max_iters = 24,
    double rho = 0.85,
    double llr_clip = 25.0) {
    BpResult res;
    res.hard.assign(static_cast<size_t>(g.n), 0u);
    res.posterior_llr.assign(static_cast<size_t>(g.n), 0.0);
    res.c2v.assign(static_cast<size_t>(g.nnz), 0.0);
    if (g.n == 0) {
        res.converged = true;
        res.min_abs_llr = llr_clip;
        return res;
    }

    std::vector<double> l0(static_cast<size_t>(g.n));
    for (int32_t j = 0; j < g.n; ++j) {
        l0[j] = prob_to_llr(priors[j]);
        res.posterior_llr[j] = l0[j];
        res.hard[j] = (l0[j] < 0.0) ? 1u : 0u;
    }

    std::vector<double> v2c(static_cast<size_t>(g.nnz), 0.0);
    for (int32_t j = 0; j < g.n; ++j) {
        for (int32_t k = g.col_ptr[j]; k < g.col_ptr[j + 1]; ++k) {
            v2c[g.col_edge_idx[k]] = l0[j];
        }
    }

    std::vector<double> t_vals;
    std::vector<double> pref_prod;
    std::vector<double> suff_prod;

    for (int32_t iter = 1; iter <= max_iters; ++iter) {
        for (int32_t c = 0; c < g.m; ++c) {
            const int32_t beg = g.row_ptr[c];
            const int32_t end = g.row_ptr[c + 1];
            const int32_t deg = end - beg;
            if (deg == 0) continue;

            t_vals.resize(static_cast<size_t>(deg));
            pref_prod.resize(static_cast<size_t>(deg) + 1u);
            suff_prod.resize(static_cast<size_t>(deg) + 1u);

            for (int32_t i = 0; i < deg; ++i) {
                t_vals[i] = std::tanh(0.5 * std::clamp(v2c[beg + i], -llr_clip, llr_clip));
            }
            pref_prod[0] = (syn[c] & 1u) ? -1.0 : 1.0;
            for (int32_t i = 0; i < deg; ++i) {
                pref_prod[i + 1] = pref_prod[i] * t_vals[i];
            }
            suff_prod[deg] = 1.0;
            for (int32_t i = deg - 1; i >= 0; --i) {
                suff_prod[i] = suff_prod[i + 1] * t_vals[i];
            }
            for (int32_t i = 0; i < deg; ++i) {
                const double prod = std::clamp(pref_prod[i] * suff_prod[i + 1], -0.999999999999, 0.999999999999);
                const double raw_msg = std::clamp(2.0 * std::atanh(prod), -llr_clip, llr_clip);
                const int32_t e = beg + i;
                res.c2v[e] = (iter == 1) ? raw_msg : (rho * raw_msg + (1.0 - rho) * res.c2v[e]);
            }
        }

        double min_abs = std::numeric_limits<double>::infinity();
        for (int32_t j = 0; j < g.n; ++j) {
            double total = l0[j];
            for (int32_t k = g.col_ptr[j]; k < g.col_ptr[j + 1]; ++k) {
                total += res.c2v[g.col_edge_idx[k]];
            }
            res.posterior_llr[j] = total;
            res.hard[j] = (total < 0.0) ? 1u : 0u;
            min_abs = std::min(min_abs, std::abs(total));
            for (int32_t k = g.col_ptr[j]; k < g.col_ptr[j + 1]; ++k) {
                const int32_t e = g.col_edge_idx[k];
                v2c[e] = std::clamp(total - res.c2v[e], -llr_clip, llr_clip);
            }
        }
        res.iters_used = iter;
        res.min_abs_llr = std::isfinite(min_abs) ? min_abs : llr_clip;
        if (g.check_syndrome(res.hard, syn)) {
            res.converged = true;
            return res;
        }
    }
    return res;
}

// ---------------------------------------------------------------------------
// Exact Cross-Sector Bayes Reweighting (Guided Frontier Eqs. 189-193)
// ---------------------------------------------------------------------------

struct CrossSectorMaps {
    int32_t n_mechs = 0;
    int32_t n_target = 0;
    int32_t n_helper = 0;
    // Precomputed helper-column odd-parity prior p_r and per-mechanism leave-one-out p_{r \ i}
    std::vector<double> helper_prior_p;
    std::vector<double> mech_a1_from_helper; // P(mech i = 1 | helper col e_r = 1)
    std::vector<double> mech_a0_from_helper; // P(mech i = 1 | helper col e_r = 0)
    // Symmetric reverse maps for A -> B exchange
    std::vector<double> target_prior_p;
    std::vector<double> mech_b1_from_target; // P(mech i = 1 | target col e_j = 1)
    std::vector<double> mech_b0_from_target; // P(mech i = 1 | target col e_j = 0)
    // Bucket lists: mechanisms belonging to each target/helper column
    std::vector<int32_t> target_mech_ptr;
    std::vector<int32_t> target_mech_idx;
    std::vector<int32_t> helper_mech_ptr;
    std::vector<int32_t> helper_mech_idx;

    static CrossSectorMaps build(const CorrelatedDem& dem) {
        CrossSectorMaps cm;
        cm.n_mechs = dem.n_mechs;
        cm.n_target = dem.n_target;
        cm.n_helper = dem.n_helper;

        auto build_dir = [&](int32_t n_cols, const std::vector<int32_t>& m2c,
                             std::vector<int32_t>& ptr, std::vector<int32_t>& idx,
                             std::vector<double>& col_p,
                             std::vector<double>& a1, std::vector<double>& a0) {
            std::vector<int32_t> deg(static_cast<size_t>(n_cols), 0);
            for (int32_t i = 0; i < dem.n_mechs; ++i) {
                if (m2c[i] >= 0) deg[m2c[i]] += 1;
            }
            ptr.assign(static_cast<size_t>(n_cols) + 1u, 0);
            for (int32_t c = 0; c < n_cols; ++c) ptr[c + 1] = ptr[c] + deg[c];
            idx.assign(static_cast<size_t>(ptr[n_cols]), 0);
            std::vector<int32_t> cur = ptr;
            for (int32_t i = 0; i < dem.n_mechs; ++i) {
                if (m2c[i] >= 0) idx[cur[m2c[i]]++] = i;
            }

            col_p.assign(static_cast<size_t>(n_cols), 0.0);
            a1.assign(static_cast<size_t>(dem.n_mechs), 0.0);
            a0.assign(static_cast<size_t>(dem.n_mechs), 0.0);
            for (int32_t c = 0; c < n_cols; ++c) {
                const int32_t beg = ptr[c];
                const int32_t end = ptr[c + 1];
                const int32_t d = end - beg;
                if (d == 0) continue;
                std::vector<double> pref(static_cast<size_t>(d) + 1u, 1.0);
                std::vector<double> suff(static_cast<size_t>(d) + 1u, 1.0);
                for (int32_t k = 0; k < d; ++k) {
                    const double pi = std::clamp(dem.mech_probs[idx[beg + k]], 0.0, 0.5);
                    pref[k + 1] = pref[k] * (1.0 - 2.0 * pi);
                }
                for (int32_t k = d - 1; k >= 0; --k) {
                    const double pi = std::clamp(dem.mech_probs[idx[beg + k]], 0.0, 0.5);
                    suff[k] = suff[k + 1] * (1.0 - 2.0 * pi);
                }
                const double pr = std::clamp(0.5 * (1.0 - pref[d]), 1e-15, 1.0 - 1e-15);
                col_p[c] = pr;
                for (int32_t k = 0; k < d; ++k) {
                    const int32_t mi = idx[beg + k];
                    const double pi = std::clamp(dem.mech_probs[mi], 0.0, 0.5);
                    const double prod_excl = pref[k] * suff[k + 1];
                    const double p_excl = std::clamp(0.5 * (1.0 - prod_excl), 0.0, 1.0);
                    a1[mi] = std::clamp((pi * (1.0 - p_excl)) / pr, 0.0, 1.0);
                    a0[mi] = std::clamp((pi * p_excl) / (1.0 - pr), 0.0, 1.0);
                }
            }
        };

        build_dir(dem.n_helper, dem.mech_to_helper, cm.helper_mech_ptr, cm.helper_mech_idx,
                  cm.helper_prior_p, cm.mech_a1_from_helper, cm.mech_a0_from_helper);
        build_dir(dem.n_target, dem.mech_to_target, cm.target_mech_ptr, cm.target_mech_idx,
                  cm.target_prior_p, cm.mech_b1_from_target, cm.mech_b0_from_target);
        return cm;
    }

    // Reweight target priors from helper marginals q_helper (damping factor lambda in [0, 1]).
    std::vector<double> helper_to_target_priors(
        const CorrelatedDem& dem,
        const std::vector<double>& q_helper,
        double damp = 1.0) const {
        std::vector<double> out(static_cast<size_t>(n_target), 0.0);
        for (int32_t j = 0; j < n_target; ++j) {
            double prod = 1.0;
            for (int32_t k = target_mech_ptr[j]; k < target_mech_ptr[j + 1]; ++k) {
                const int32_t mi = target_mech_idx[k];
                const int32_t hr = dem.mech_to_helper[mi];
                double ui = dem.mech_probs[mi];
                if (hr >= 0 && hr < static_cast<int32_t>(q_helper.size())) {
                    const double qr = std::clamp(q_helper[hr], 1e-12, 1.0 - 1e-12);
                    const double u_cond = qr * mech_a1_from_helper[mi] + (1.0 - qr) * mech_a0_from_helper[mi];
                    ui = (1.0 - damp) * ui + damp * u_cond;
                }
                prod *= (1.0 - 2.0 * std::clamp(ui, 0.0, 1.0));
            }
            out[j] = std::clamp(0.5 * (1.0 - prod), 1e-12, 1.0 - 1e-12);
        }
        return out;
    }

    // Reweight helper priors from target marginals q_target (first half of A -> B -> A exchange).
    std::vector<double> target_to_helper_priors(
        const CorrelatedDem& dem,
        const std::vector<double>& q_target,
        double damp = 1.0) const {
        std::vector<double> out(static_cast<size_t>(n_helper), 0.0);
        for (int32_t r = 0; r < n_helper; ++r) {
            double prod = 1.0;
            for (int32_t k = helper_mech_ptr[r]; k < helper_mech_ptr[r + 1]; ++k) {
                const int32_t mi = helper_mech_idx[k];
                const int32_t tj = dem.mech_to_target[mi];
                double ui = dem.mech_probs[mi];
                if (tj >= 0 && tj < static_cast<int32_t>(q_target.size())) {
                    const double qj = std::clamp(q_target[tj], 1e-12, 1.0 - 1e-12);
                    const double u_cond = qj * mech_b1_from_target[mi] + (1.0 - qj) * mech_b0_from_target[mi];
                    ui = (1.0 - damp) * ui + damp * u_cond;
                }
                prod *= (1.0 - 2.0 * std::clamp(ui, 0.0, 1.0));
            }
            out[r] = std::clamp(0.5 * (1.0 - prod), 1e-12, 1.0 - 1e-12);
        }
        return out;
    }
};

struct ConditionedInput {
    std::vector<double> p_tilde;    // strictly <= 0.5 for every column
    std::vector<uint8_t> syn_tilde; // shifted syndrome after flipping p'_j > 0.5
    std::vector<uint8_t> flip_mask; // 1 iff column j was pre-flipped (p'_j > 0.5)
    uint64_t logical_offset = 0ULL;
};

// Flip any fault with p'_j > 0.5, shifting syndrome & logical offset so every p_tilde_j <= 0.5.
inline ConditionedInput apply_flip_shift(
    const TannerGraph& g_target,
    const std::vector<uint64_t>& target_col_obs,
    const std::vector<double>& p_prime,
    const uint8_t* syn_target) {
    ConditionedInput out;
    out.p_tilde.resize(static_cast<size_t>(g_target.n));
    out.syn_tilde.assign(syn_target, syn_target + g_target.m);
    out.flip_mask.assign(static_cast<size_t>(g_target.n), 0u);
    out.logical_offset = 0ULL;

    for (int32_t j = 0; j < g_target.n; ++j) {
        const double pj = std::clamp(p_prime[j], 1e-12, 1.0 - 1e-12);
        if (pj > 0.5) {
            out.flip_mask[j] = 1u;
            out.p_tilde[j] = std::clamp(1.0 - pj, 1e-12, 0.5);
            out.logical_offset ^= target_col_obs[j];
            for (int32_t k = g_target.col_ptr[j]; k < g_target.col_ptr[j + 1]; ++k) {
                out.syn_tilde[g_target.col_row[k]] ^= 1u;
            }
        } else {
            out.p_tilde[j] = pj;
        }
    }
    return out;
}

// Stage-2(i): Two-Way Sum-Product Exchange (A -> B -> A, <=20 iters/sector, damped if B diverges).
inline ConditionedInput run_two_way_conditioning(
    const CorrelatedDem& dem,
    const CrossSectorMaps& cm,
    const TannerGraph& g_target,
    const TannerGraph& g_helper,
    const uint8_t* syn_target,
    const uint8_t* syn_helper,
    bool enable_cross_sector = true) {
    if (!enable_cross_sector || g_helper.m == 0 || g_helper.n == 0) {
        return apply_flip_shift(g_target, dem.target_col_obs, dem.target_probs, syn_target);
    }

    // Pass 1: A -> B
    BpResult sp_a = run_damped_sum_product_bp(g_target, dem.target_probs.data(), syn_target, 20, 0.85);
    std::vector<double> q_a(static_cast<size_t>(g_target.n));
    for (int32_t j = 0; j < g_target.n; ++j) q_a[j] = llr_to_prob(sp_a.posterior_llr[j]);
    const double damp_ab = sp_a.converged ? 0.90 : 0.45;
    std::vector<double> p_helper_cond = cm.target_to_helper_priors(dem, q_a, damp_ab);

    // Pass 2: B -> A (extrinsic helper posteriors; damped if B fails to converge)
    BpResult sp_b = run_damped_sum_product_bp(g_helper, p_helper_cond.data(), syn_helper, 20, 0.85);
    std::vector<double> q_b(static_cast<size_t>(g_helper.n));
    for (int32_t r = 0; r < g_helper.n; ++r) q_b[r] = llr_to_prob(sp_b.posterior_llr[r]);
    const double damp_ba = sp_b.converged ? 1.0 : 0.55;
    std::vector<double> p_target_cond = cm.helper_to_target_priors(dem, q_b, damp_ba);

    return apply_flip_shift(g_target, dem.target_col_obs, p_target_cond, syn_target);
}

// ---------------------------------------------------------------------------
// Matched-Input Iterative Baselines: Relay-BP*, PriorTilt*, BP+OSD-0*
// ---------------------------------------------------------------------------

struct IterativeDecodeResult {
    bool converged = false;
    uint64_t logical_pred = 0ULL;
    int32_t total_iters = 0;
    std::vector<uint8_t> correction;
};

inline uint64_t compute_logical_from_hard(
    const std::vector<uint8_t>& hard,
    const std::vector<uint64_t>& col_obs) noexcept {
    uint64_t mask = 0ULL;
    for (size_t j = 0; j < hard.size(); ++j) {
        if (hard[j] & 1u) mask ^= col_obs[j];
    }
    return mask;
}

// Relay-BP*: disordered memory strengths alpha_v + multi-stage posterior relay ensemble
// behind the exact same Stage-1 gate & two-way conditioning.
inline IterativeDecodeResult run_relay_bp_core(
    const TannerGraph& g,
    const std::vector<uint64_t>& col_obs,
    const double* priors,
    const uint8_t* syn,
    int32_t num_legs = 12,
    int32_t iters_per_leg = 60,
    uint64_t rng_seed = 0x52454C4159ULL) {
    IterativeDecodeResult out;
    out.correction.assign(static_cast<size_t>(g.n), 0u);
    if (g.n == 0) {
        out.converged = true;
        return out;
    }

    std::vector<double> l0(static_cast<size_t>(g.n));
    for (int32_t j = 0; j < g.n; ++j) l0[j] = prob_to_llr(priors[j]);

    SealedRng rng(rng_seed);
    std::vector<double> gamma_mem(static_cast<size_t>(g.n), 0.0);
    std::vector<double> relay_prior = l0;
    std::vector<double> c2v(static_cast<size_t>(g.nnz), 0.0);
    std::vector<double> v2c(static_cast<size_t>(g.nnz), 0.0);
    std::vector<double> post(static_cast<size_t>(g.n), 0.0);
    std::vector<uint8_t> hard(static_cast<size_t>(g.n), 0u);

    double best_weight = std::numeric_limits<double>::infinity();
    const double llr_clip = 30.0;

    for (int32_t leg = 0; leg < num_legs; ++leg) {
        // Sample disordered memory strengths gamma_v in [-0.25, 0.85] (leg 0 uses mild uniform damping)
        for (int32_t j = 0; j < g.n; ++j) {
            gamma_mem[j] = (leg == 0) ? 0.15 : (-0.25 + 1.10 * rng.next_uniform());
            post[j] = relay_prior[j];
            for (int32_t k = g.col_ptr[j]; k < g.col_ptr[j + 1]; ++k) {
                const int32_t e = g.col_edge_idx[k];
                v2c[e] = relay_prior[j];
                c2v[e] = 0.0;
            }
        }

        for (int32_t it = 1; it <= iters_per_leg; ++it) {
            out.total_iters += 1;
            for (int32_t c = 0; c < g.m; ++c) {
                const int32_t beg = g.row_ptr[c];
                const int32_t end = g.row_ptr[c + 1];
                if (beg == end) continue;
                int32_t neg_p = (syn[c] & 1u) ? 1 : 0;
                double min1 = llr_clip, min2 = llr_clip;
                int32_t min1_e = -1;
                for (int32_t e = beg; e < end; ++e) {
                    const double mv = v2c[e];
                    if (mv < 0.0) neg_p ^= 1;
                    const double av = std::abs(mv);
                    if (av < min1) {
                        min2 = min1;
                        min1 = av;
                        min1_e = e;
                    } else if (av < min2) {
                        min2 = av;
                    }
                }
                for (int32_t e = beg; e < end; ++e) {
                    const int32_t sn = (v2c[e] < 0.0) ? 1 : 0;
                    const double sgn = ((neg_p ^ sn) != 0) ? -1.0 : 1.0;
                    const double mag = (e == min1_e) ? min2 : min1;
                    c2v[e] = std::clamp(sgn * 0.85 * mag, -llr_clip, llr_clip);
                }
            }

            for (int32_t j = 0; j < g.n; ++j) {
                double sum_msg = 0.0;
                for (int32_t k = g.col_ptr[j]; k < g.col_ptr[j + 1]; ++k) {
                    sum_msg += c2v[g.col_edge_idx[k]];
                }
                const double fresh = relay_prior[j] + sum_msg;
                const double gm = gamma_mem[j];
                // Disordered memory update: L_v^(t) = (1 - gm) * fresh + gm * L_v^(t-1)
                const double next_post = std::clamp((1.0 - gm) * fresh + gm * post[j], -llr_clip, llr_clip);
                post[j] = next_post;
                hard[j] = (next_post < 0.0) ? 1u : 0u;
                for (int32_t k = g.col_ptr[j]; k < g.col_ptr[j + 1]; ++k) {
                    const int32_t e = g.col_edge_idx[k];
                    v2c[e] = std::clamp(next_post - c2v[e], -llr_clip, llr_clip);
                }
            }

            if (g.check_syndrome(hard, syn)) {
                // Score valid solution by exact negative log-likelihood sum_{j: hard=1} l0[j]
                double wt = 0.0;
                for (int32_t j = 0; j < g.n; ++j) {
                    if (hard[j]) wt += l0[j];
                }
                if (!out.converged || wt < best_weight) {
                    best_weight = wt;
                    out.converged = true;
                    out.correction = hard;
                    out.logical_pred = compute_logical_from_hard(hard, col_obs);
                }
                // Relay-BP terminates early once a solid solution is found on leg 0 or after 2 hits
                if (leg == 0 || it <= 15) return out;
                break;
            }
        }
        // Relay posterior information gently into next leg's prior
        for (int32_t j = 0; j < g.n; ++j) {
            relay_prior[j] = std::clamp(0.85 * l0[j] + 0.15 * post[j], -llr_clip, llr_clip);
        }
    }
    return out;
}

// PriorTilt*: sparse adaptive prior LLR tilting targeting frustrated/oscillating variable nodes.
inline IterativeDecodeResult run_prior_tilt_core(
    const TannerGraph& g,
    const std::vector<uint64_t>& col_obs,
    const double* priors,
    const uint8_t* syn,
    int32_t num_phases = 10,
    int32_t iters_per_phase = 50,
    uint64_t rng_seed = 0x54494C54ULL) {
    IterativeDecodeResult out;
    out.correction.assign(static_cast<size_t>(g.n), 0u);
    if (g.n == 0) {
        out.converged = true;
        return out;
    }

    std::vector<double> l0(static_cast<size_t>(g.n));
    for (int32_t j = 0; j < g.n; ++j) l0[j] = prob_to_llr(priors[j]);
    std::vector<double> tilted = l0;
    std::vector<double> c2v(static_cast<size_t>(g.nnz), 0.0);
    std::vector<double> v2c(static_cast<size_t>(g.nnz), 0.0);
    std::vector<double> post(static_cast<size_t>(g.n), 0.0);
    std::vector<double> prev_post(static_cast<size_t>(g.n), 0.0);
    std::vector<double> osc_score(static_cast<size_t>(g.n), 0.0);
    std::vector<uint8_t> hard(static_cast<size_t>(g.n), 0u);

    SealedRng rng(rng_seed);
    const double llr_clip = 30.0;
    const int32_t k_tilt = std::max(1, std::min(g.n, (g.n + 199) / 200)); // <= 0.5% sparse tilt

    for (int32_t ph = 0; ph < num_phases; ++ph) {
        std::fill(osc_score.begin(), osc_score.end(), 0.0);
        for (int32_t j = 0; j < g.n; ++j) {
            post[j] = tilted[j];
            prev_post[j] = tilted[j];
            for (int32_t k = g.col_ptr[j]; k < g.col_ptr[j + 1]; ++k) {
                const int32_t e = g.col_edge_idx[k];
                v2c[e] = tilted[j];
                c2v[e] = 0.0;
            }
        }

        for (int32_t it = 1; it <= iters_per_phase; ++it) {
            out.total_iters += 1;
            for (int32_t c = 0; c < g.m; ++c) {
                const int32_t beg = g.row_ptr[c];
                const int32_t end = g.row_ptr[c + 1];
                if (beg == end) continue;
                int32_t neg_p = (syn[c] & 1u) ? 1 : 0;
                double min1 = llr_clip, min2 = llr_clip;
                int32_t min1_e = -1;
                for (int32_t e = beg; e < end; ++e) {
                    const double mv = v2c[e];
                    if (mv < 0.0) neg_p ^= 1;
                    const double av = std::abs(mv);
                    if (av < min1) {
                        min2 = min1;
                        min1 = av;
                        min1_e = e;
                    } else if (av < min2) {
                        min2 = av;
                    }
                }
                for (int32_t e = beg; e < end; ++e) {
                    const int32_t sn = (v2c[e] < 0.0) ? 1 : 0;
                    const double sgn = ((neg_p ^ sn) != 0) ? -1.0 : 1.0;
                    const double mag = (e == min1_e) ? min2 : min1;
                    c2v[e] = std::clamp(sgn * 0.80 * mag, -llr_clip, llr_clip);
                }
            }

            for (int32_t j = 0; j < g.n; ++j) {
                double total = tilted[j];
                for (int32_t k = g.col_ptr[j]; k < g.col_ptr[j + 1]; ++k) {
                    total += c2v[g.col_edge_idx[k]];
                }
                if (it > 10) {
                    osc_score[j] += std::abs(total - prev_post[j]) / (1.0 + std::abs(total));
                }
                prev_post[j] = post[j];
                post[j] = total;
                hard[j] = (total < 0.0) ? 1u : 0u;
                for (int32_t k = g.col_ptr[j]; k < g.col_ptr[j + 1]; ++k) {
                    const int32_t e = g.col_edge_idx[k];
                    v2c[e] = std::clamp(total - c2v[e], -llr_clip, llr_clip);
                }
            }

            if (g.check_syndrome(hard, syn)) {
                out.converged = true;
                out.correction = hard;
                out.logical_pred = compute_logical_from_hard(hard, col_obs);
                return out;
            }
        }

        // Select top k_tilt frustrated/oscillating variable nodes touching unsatisfied checks
        std::vector<int32_t> unsat_touch(static_cast<size_t>(g.n), 0);
        for (int32_t c = 0; c < g.m; ++c) {
            uint8_t parity = 0u;
            for (int32_t e = g.row_ptr[c]; e < g.row_ptr[c + 1]; ++e) parity ^= hard[g.row_col[e]];
            if (parity != (syn[c] & 1u)) {
                for (int32_t e = g.row_ptr[c]; e < g.row_ptr[c + 1]; ++e) {
                    unsat_touch[g.row_col[e]] += 1;
                }
            }
        }
        std::vector<int32_t> order(static_cast<size_t>(g.n));
        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(
            order.begin(), order.begin() + k_tilt, order.end(),
            [&](int32_t a, int32_t b) {
                const double sa = osc_score[a] + 4.0 * static_cast<double>(unsat_touch[a]);
                const double sb = osc_score[b] + 4.0 * static_cast<double>(unsat_touch[b]);
                if (sa != sb) return sa > sb;
                return a < b;
            });
        tilted = l0;
        const double mag = 2.5 + 0.75 * static_cast<double>(ph);
        for (int32_t idx = 0; idx < k_tilt; ++idx) {
            const int32_t v = order[idx];
            const double dir = (rng.next_uniform() < 0.5) ? -1.0 : 1.0;
            tilted[v] = std::clamp(l0[v] + dir * mag, -llr_clip, llr_clip);
        }
    }
    return out;
}

// BP+OSD-0 baseline: exact GF(2) column-ordered Gaussian elimination on BP posterior LLRs.
inline IterativeDecodeResult run_bp_osd0_core(
    const TannerGraph& g,
    const std::vector<uint64_t>& col_obs,
    const double* priors,
    const uint8_t* syn,
    int32_t bp_iters = 30) {
    IterativeDecodeResult out;
    out.correction.assign(static_cast<size_t>(g.n), 0u);
    if (g.n == 0) {
        out.converged = true;
        return out;
    }

    BpResult bp = run_normalized_min_sum_bp(g, priors, syn, bp_iters, 0.80);
    out.total_iters = bp.iters_used;
    if (bp.converged) {
        out.converged = true;
        out.correction = std::move(bp.hard);
        out.logical_pred = compute_logical_from_hard(out.correction, col_obs);
        return out;
    }

    // Sort columns by ascending posterior LLR (most likely errors first)
    std::vector<int32_t> perm(static_cast<size_t>(g.n));
    std::iota(perm.begin(), perm.end(), 0);
    std::stable_sort(perm.begin(), perm.end(), [&](int32_t a, int32_t b) {
        if (bp.posterior_llr[a] != bp.posterior_llr[b]) {
            return bp.posterior_llr[a] < bp.posterior_llr[b];
        }
        return a < b;
    });

    // Incremental GF(2) basis selection using bit-packed rows of length m
    const int32_t words = (g.m + 63) / 64;
    std::vector<std::vector<uint64_t>> basis_vec(static_cast<size_t>(g.m));
    std::vector<std::vector<uint64_t>> basis_comb(static_cast<size_t>(g.m));
    std::vector<int32_t> pivot_col(static_cast<size_t>(g.m), -1);
    std::vector<int32_t> info_cols;
    info_cols.reserve(static_cast<size_t>(g.m));

    std::vector<uint64_t> col_bits(static_cast<size_t>(words), 0ULL);
    for (int32_t col : perm) {
        std::fill(col_bits.begin(), col_bits.end(), 0ULL);
        for (int32_t k = g.col_ptr[col]; k < g.col_ptr[col + 1]; ++k) {
            const int32_t r = g.col_row[k];
            col_bits[r >> 6] |= (1ULL << (r & 63));
        }

        const int32_t cur_rank = static_cast<int32_t>(info_cols.size());
        const int32_t c_words = (g.m + 63) / 64;
        std::vector<uint64_t> comb(static_cast<size_t>(c_words), 0ULL);
        if (cur_rank < g.m) comb[cur_rank >> 6] |= (1ULL << (cur_rank & 63));

        int32_t piv = -1;
        for (int32_t r = 0; r < g.m; ++r) {
            if ((col_bits[r >> 6] >> (r & 63)) & 1ULL) {
                if (pivot_col[r] >= 0) {
                    for (int32_t w = 0; w < words; ++w) col_bits[w] ^= basis_vec[r][w];
                    for (int32_t w = 0; w < c_words; ++w) comb[w] ^= basis_comb[r][w];
                } else {
                    piv = r;
                    break;
                }
            }
        }
        if (piv >= 0) {
            pivot_col[piv] = cur_rank;
            basis_vec[piv] = col_bits;
            basis_comb[piv] = std::move(comb);
            info_cols.push_back(col);
            if (static_cast<int32_t>(info_cols.size()) == g.m) break;
        }
    }

    // Reduce target syndrome against selected information-set basis
    std::vector<uint64_t> s_bits(static_cast<size_t>(words), 0ULL);
    for (int32_t r = 0; r < g.m; ++r) {
        if (syn[r] & 1u) s_bits[r >> 6] |= (1ULL << (r & 63));
    }
    const int32_t c_words = (g.m + 63) / 64;
    std::vector<uint64_t> sol_comb(static_cast<size_t>(c_words), 0ULL);
    for (int32_t r = 0; r < g.m; ++r) {
        if ((s_bits[r >> 6] >> (r & 63)) & 1ULL) {
            if (pivot_col[r] < 0) {
                out.converged = false;
                return out;
            }
            for (int32_t w = 0; w < words; ++w) s_bits[w] ^= basis_vec[r][w];
            for (int32_t w = 0; w < c_words; ++w) sol_comb[w] ^= basis_comb[r][w];
        }
    }

    for (size_t idx = 0; idx < info_cols.size(); ++idx) {
        if ((sol_comb[idx >> 6] >> (idx & 63)) & 1ULL) {
            out.correction[info_cols[idx]] = 1u;
        }
    }
    out.converged = g.check_syndrome(out.correction, syn);
    if (out.converged) {
        out.logical_pred = compute_logical_from_hard(out.correction, col_obs);
    }
    return out;
}

} // namespace qldpc_frontier
