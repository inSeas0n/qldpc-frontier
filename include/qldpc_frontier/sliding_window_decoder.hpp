#pragma once
// Pure header-only C++20 Bounded-Latency (W, S) Sliding-Window Guided-Frontier Decoder.
// Zero external dependencies.
//
// Directly implements Lean Theorem T4c (`sliding_window_residual_invariance`):
//   D_pre e_pre ^ D_rem e_rem = s  <==>  D_rem e_rem = s ^ D_pre e_pre
// For each window [w_start, w_start + W), builds a compact bounded-cutwidth sub-DEM,
// decodes via AVX-512 ZMM16 Guided-Frontier with witness reconstruction, commits ONLY
// faults in the commit stride [w_start, w_start + S), accumulates L_commit e_commit,
// and XOR-shifts the remaining syndrome s_rem ^= D_commit e_commit.

#include "guided_frontier_dp.hpp"

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <unordered_map>
#include <vector>

namespace qldpc_frontier {

// Lightweight greedy deadline-cutwidth column ordering inside C++ for each sliding window.
inline std::vector<int32_t> compute_deadline_cutwidth_order_cpp(const TannerGraph& g) {
    const int32_t m = g.m;
    const int32_t n = g.n;
    std::vector<int32_t> order;
    order.reserve(static_cast<size_t>(n));
    if (n == 0) return order;

    std::vector<int32_t> rem_deg(static_cast<size_t>(m), 0);
    for (int32_t c = 0; c < m; ++c) rem_deg[c] = g.row_ptr[c + 1] - g.row_ptr[c];

    std::vector<uint8_t> is_open(static_cast<size_t>(m), 0u);
    std::vector<uint8_t> placed(static_cast<size_t>(n), 0u);
    std::vector<int32_t> open_touch(static_cast<size_t>(n), 0);

    // Deterministic start: minimum non-zero column degree
    int32_t first = 0;
    int32_t min_d = 1000000000;
    for (int32_t j = 0; j < n; ++j) {
        const int32_t d = g.col_ptr[j + 1] - g.col_ptr[j];
        if (d > 0 && d < min_d) {
            min_d = d;
            first = j;
        }
    }

    auto place_col = [&](int32_t j) {
        placed[j] = 1u;
        order.push_back(j);
        for (int32_t k = g.col_ptr[j]; k < g.col_ptr[j + 1]; ++k) {
            const int32_t c = g.col_row[k];
            const bool was_open = is_open[c] != 0u;
            rem_deg[c] -= 1;
            if (!was_open && rem_deg[c] > 0) {
                is_open[c] = 1u;
                for (int32_t e = g.row_ptr[c]; e < g.row_ptr[c + 1]; ++e) {
                    const int32_t nb = g.row_col[e];
                    if (!placed[nb]) open_touch[nb] += 1;
                }
            } else if (was_open && rem_deg[c] == 0) {
                is_open[c] = 0u;
                for (int32_t e = g.row_ptr[c]; e < g.row_ptr[c + 1]; ++e) {
                    const int32_t nb = g.row_col[e];
                    if (!placed[nb]) open_touch[nb] -= 1;
                }
            }
        }
    };

    place_col(first);
    for (int32_t step = 1; step < n; ++step) {
        int32_t best_j = -1;
        int32_t best_delta = 1000000000;
        int32_t best_neg_closed = 1000000000;
        int32_t best_min_rem = 1000000000;
        int32_t best_neg_touch = 1000000000;

        bool any_touch = false;
        for (int32_t j = 0; j < n; ++j) {
            if (!placed[j] && open_touch[j] > 0) {
                any_touch = true;
                break;
            }
        }
        for (int32_t j = 0; j < n; ++j) {
            if (placed[j]) continue;
            if (any_touch && open_touch[j] == 0) continue;
            int32_t newly_open = 0, closed = 0, touched_open = 0, min_rem = 1000000000;
            for (int32_t k = g.col_ptr[j]; k < g.col_ptr[j + 1]; ++k) {
                const int32_t c = g.col_row[k];
                const int32_t rd = rem_deg[c];
                if (is_open[c]) {
                    touched_open += 1;
                    if (rd == 1) closed += 1;
                    if (rd < min_rem) min_rem = rd;
                } else if (rd > 1) {
                    newly_open += 1;
                }
            }
            const int32_t delta = newly_open - closed;
            const int32_t neg_closed = -closed;
            const int32_t neg_touch = -touched_open;
            bool better = false;
            if (best_j < 0) better = true;
            else if (delta != best_delta) better = delta < best_delta;
            else if (neg_closed != best_neg_closed) better = neg_closed < best_neg_closed;
            else if (min_rem != best_min_rem) better = min_rem < best_min_rem;
            else if (neg_touch != best_neg_touch) better = neg_touch < best_neg_touch;
            if (better) {
                best_j = j;
                best_delta = delta;
                best_neg_closed = neg_closed;
                best_min_rem = min_rem;
                best_neg_touch = neg_touch;
            }
        }
        place_col(best_j);
    }
    return order;
}

// Disjoint |b| <= 4 check-block partitioning inside C++ for each sliding window.
inline std::vector<std::vector<int32_t>> partition_blocks_cpp(
    const TannerGraph& g,
    const std::vector<double>& probs) {
    const int32_t m = g.m;
    std::vector<std::vector<int32_t>> blocks;
    if (m == 0) return blocks;

    // Sparse weighted overlap adjacency between checks
    std::vector<std::unordered_map<int32_t, double>> ov(static_cast<size_t>(m));
    std::vector<double> strength(static_cast<size_t>(m), 0.0);
    for (int32_t j = 0; j < g.n; ++j) {
        const double w = std::clamp(probs[j], 1e-12, 0.5);
        const int32_t beg = g.col_ptr[j], end = g.col_ptr[j + 1];
        for (int32_t a = beg; a < end; ++a) {
            const int32_t ca = g.col_row[a];
            for (int32_t b = a + 1; b < end; ++b) {
                const int32_t cb = g.col_row[b];
                ov[ca][cb] += w;
                ov[cb][ca] += w;
                strength[ca] += w;
                strength[cb] += w;
            }
        }
    }

    std::vector<uint8_t> used(static_cast<size_t>(m), 0u);
    int32_t rem = m;
    while (rem > 0) {
        int32_t seed = -1;
        double best_s = -1.0;
        for (int32_t c = 0; c < m; ++c) {
            if (!used[c] && strength[c] > best_s) {
                best_s = strength[c];
                seed = c;
            }
        }
        used[seed] = 1u;
        rem -= 1;
        std::vector<int32_t> blk = {seed};
        while (blk.size() < 4u && rem > 0) {
            int32_t best_c = -1;
            double best_sc = 0.0;
            for (int32_t c = 0; c < m; ++c) {
                if (used[c]) continue;
                double sc = 0.0;
                for (int32_t bc : blk) {
                    auto it = ov[c].find(bc);
                    if (it != ov[c].end()) sc += it->second;
                }
                if (sc > best_sc) {
                    best_sc = sc;
                    best_c = c;
                }
            }
            if (best_c < 0) break;
            used[best_c] = 1u;
            rem -= 1;
            blk.push_back(best_c);
        }
        std::sort(blk.begin(), blk.end());
        blocks.push_back(std::move(blk));
    }
    return blocks;
}

struct WindowSlice {
    int32_t w_start = 0;
    int32_t w_end = 0;
    int32_t commit_end = 0;
    bool is_final = false;

    std::vector<int32_t> global_det_ids;    // local target det -> global target det
    std::vector<int32_t> global_col_ids;    // local target col -> global target col
    std::vector<uint8_t> col_is_commit;     // 1 iff local target col is committed in this window
    std::vector<int32_t> global_h_det_ids;  // local helper det -> global helper det

    GuidedFrontierEngine sub_engine;
};

struct SlidingWindowResult {
    bool converged = false;
    uint64_t logical_pred = 0ULL;
    int32_t windows_executed = 0;
    int32_t max_window_cutwidth = 0;
    int64_t total_transitions = 0;
};

struct SlidingWindowDecoder {
    int32_t num_rounds = 0;
    int32_t W = 3;
    int32_t S = 1;
    int32_t m_target_global = 0;
    int32_t m_helper_global = 0;
    TannerGraph g_target_global;
    std::vector<uint64_t> target_col_obs_global;
    std::vector<WindowSlice> windows;
    int32_t max_window_cutwidth = 0;

    static SlidingWindowDecoder build(
        const CorrelatedDem& dem,
        int32_t num_rounds_in,
        int32_t window_len,
        int32_t commit_stride,
        const std::vector<int32_t>& target_det_rounds,
        const std::vector<int32_t>& helper_det_rounds) {
        SlidingWindowDecoder sw;
        sw.num_rounds = num_rounds_in;
        sw.W = std::max(1, window_len);
        sw.S = std::clamp(commit_stride, 1, sw.W);
        sw.m_target_global = dem.m_target;
        sw.m_helper_global = dem.m_helper;
        sw.g_target_global = TannerGraph::from_csc(
            dem.m_target, dem.n_target,
            dem.target_col_offsets.data(), dem.target_col_rows.data());
        sw.target_col_obs_global = dem.target_col_obs;

        std::vector<uint8_t> col_committed(static_cast<size_t>(dem.n_target), 0u);

        for (int32_t ws = 0; ws < num_rounds_in; ws += sw.S) {
            const int32_t we = std::min(num_rounds_in + 1, ws + sw.W);
            const bool is_final = (we >= num_rounds_in + 1) || (ws + sw.W >= num_rounds_in + 1);
            const int32_t c_end = is_final ? (num_rounds_in + 1) : (ws + sw.S);

            WindowSlice slice;
            slice.w_start = ws;
            slice.w_end = we;
            slice.commit_end = c_end;
            slice.is_final = is_final;

            // Active target detectors in this window: rounds in [ws, we)
            std::vector<int32_t> t_det_map(static_cast<size_t>(dem.m_target), -1);
            for (int32_t d = 0; d < dem.m_target; ++d) {
                const int32_t dr = target_det_rounds[d];
                if (dr >= ws && (is_final || dr < we)) {
                    t_det_map[d] = static_cast<int32_t>(slice.global_det_ids.size());
                    slice.global_det_ids.push_back(d);
                }
            }

            // Active uncommitted target columns that touch >= 1 active window detector
            std::vector<int32_t> t_col_map(static_cast<size_t>(dem.n_target), -1);
            for (int32_t j = 0; j < dem.n_target; ++j) {
                if (col_committed[j]) continue;
                bool touches = false;
                for (int32_t k = dem.target_col_offsets[j]; k < dem.target_col_offsets[j + 1]; ++k) {
                    if (t_det_map[dem.target_col_rows[k]] >= 0) {
                        touches = true;
                        break;
                    }
                }
                if (!touches && is_final && dem.target_col_obs[j] != 0ULL) touches = true;
                if (touches) {
                    t_col_map[j] = static_cast<int32_t>(slice.global_col_ids.size());
                    slice.global_col_ids.push_back(j);
                    const bool is_comm = is_final || (dem.target_col_rounds[j] < c_end);
                    slice.col_is_commit.push_back(is_comm ? 1u : 0u);
                    if (is_comm) col_committed[j] = 1u;
                }
            }

            // Active helper detectors & columns in the same round range
            std::vector<int32_t> h_det_map(static_cast<size_t>(dem.m_helper), -1);
            for (int32_t d = 0; d < dem.m_helper; ++d) {
                const int32_t dr = helper_det_rounds[d];
                if (dr >= ws && (is_final || dr < we)) {
                    h_det_map[d] = static_cast<int32_t>(slice.global_h_det_ids.size());
                    slice.global_h_det_ids.push_back(d);
                }
            }
            std::vector<int32_t> h_col_map(static_cast<size_t>(dem.n_helper), -1);
            std::vector<int32_t> global_h_cols;
            for (int32_t j = 0; j < dem.n_helper; ++j) {
                bool touches = false;
                for (int32_t k = dem.helper_col_offsets[j]; k < dem.helper_col_offsets[j + 1]; ++k) {
                    if (h_det_map[dem.helper_col_rows[k]] >= 0) {
                        touches = true;
                        break;
                    }
                }
                if (touches) {
                    h_col_map[j] = static_cast<int32_t>(global_h_cols.size());
                    global_h_cols.push_back(j);
                }
            }

            // Build local CorrelatedDem for this window
            CorrelatedDem sub;
            sub.m_target = static_cast<int32_t>(slice.global_det_ids.size());
            sub.n_target = static_cast<int32_t>(slice.global_col_ids.size());
            sub.m_helper = static_cast<int32_t>(slice.global_h_det_ids.size());
            sub.n_helper = static_cast<int32_t>(global_h_cols.size());
            sub.k_logical = dem.k_logical;

            sub.target_col_offsets.assign(static_cast<size_t>(sub.n_target) + 1u, 0);
            sub.target_col_obs.resize(static_cast<size_t>(sub.n_target));
            sub.target_probs.resize(static_cast<size_t>(sub.n_target));
            sub.target_col_rounds.resize(static_cast<size_t>(sub.n_target));
            for (int32_t lj = 0; lj < sub.n_target; ++lj) {
                const int32_t gj = slice.global_col_ids[lj];
                sub.target_col_obs[lj] = dem.target_col_obs[gj];
                sub.target_probs[lj] = dem.target_probs[gj];
                sub.target_col_rounds[lj] = dem.target_col_rounds[gj];
                for (int32_t k = dem.target_col_offsets[gj]; k < dem.target_col_offsets[gj + 1]; ++k) {
                    const int32_t ld = t_det_map[dem.target_col_rows[k]];
                    if (ld >= 0) sub.target_col_rows.push_back(ld);
                }
                sub.target_col_offsets[lj + 1] = static_cast<int32_t>(sub.target_col_rows.size());
            }

            sub.helper_col_offsets.assign(static_cast<size_t>(sub.n_helper) + 1u, 0);
            sub.helper_probs.resize(static_cast<size_t>(sub.n_helper));
            sub.helper_col_rounds.resize(static_cast<size_t>(sub.n_helper));
            for (int32_t lj = 0; lj < sub.n_helper; ++lj) {
                const int32_t gj = global_h_cols[lj];
                sub.helper_probs[lj] = dem.helper_probs[gj];
                sub.helper_col_rounds[lj] = dem.helper_col_rounds[gj];
                for (int32_t k = dem.helper_col_offsets[gj]; k < dem.helper_col_offsets[gj + 1]; ++k) {
                    const int32_t ld = h_det_map[dem.helper_col_rows[k]];
                    if (ld >= 0) sub.helper_col_rows.push_back(ld);
                }
                sub.helper_col_offsets[lj + 1] = static_cast<int32_t>(sub.helper_col_rows.size());
            }

            for (int32_t mi = 0; mi < dem.n_mechs; ++mi) {
                const int32_t gtc = dem.mech_to_target[mi];
                const int32_t ghc = dem.mech_to_helper[mi];
                const int32_t ltc = (gtc >= 0) ? t_col_map[gtc] : -1;
                const int32_t lhc = (ghc >= 0) ? h_col_map[ghc] : -1;
                if (ltc >= 0 || lhc >= 0) {
                    sub.mech_probs.push_back(dem.mech_probs[mi]);
                    sub.mech_to_target.push_back(ltc);
                    sub.mech_to_helper.push_back(lhc);
                }
            }
            sub.n_mechs = static_cast<int32_t>(sub.mech_probs.size());

            TannerGraph sub_g = TannerGraph::from_csc(
                sub.m_target, sub.n_target,
                sub.target_col_offsets.data(), sub.target_col_rows.data());
            std::vector<int32_t> fwd_ord = compute_deadline_cutwidth_order_cpp(sub_g);
            std::vector<int32_t> rev_ord(fwd_ord.rbegin(), fwd_ord.rend());
            std::vector<std::vector<int32_t>> blks = partition_blocks_cpp(sub_g, sub.target_probs);

            slice.sub_engine = GuidedFrontierEngine::build(std::move(sub), fwd_ord, rev_ord, blks);
            sw.max_window_cutwidth = std::max(sw.max_window_cutwidth, slice.sub_engine.fwd_plan.max_open_width);
            sw.windows.push_back(std::move(slice));
            if (is_final) break;
        }
        return sw;
    }

    SlidingWindowResult decode_shot(
        const uint8_t* syn_target_global,
        const uint8_t* syn_helper_global,
        const GuidedFrontierConfig& base_cfg) const {
        SlidingWindowResult out;
        out.max_window_cutwidth = max_window_cutwidth;

        // Mutable residual global syndrome shifted after every commit (Lean T4c invariance!)
        std::vector<uint8_t> syn_rem(syn_target_global, syn_target_global + m_target_global);
        GuidedFrontierConfig win_cfg = base_cfg;
        win_cfg.record_witness = true;

        std::vector<uint8_t> local_syn_t;
        std::vector<uint8_t> local_syn_h;

        for (const WindowSlice& win : windows) {
            out.windows_executed += 1;
            local_syn_t.resize(win.global_det_ids.size());
            for (size_t i = 0; i < win.global_det_ids.size(); ++i) {
                local_syn_t[i] = syn_rem[win.global_det_ids[i]];
            }
            local_syn_h.resize(win.global_h_det_ids.size());
            for (size_t i = 0; i < win.global_h_det_ids.size(); ++i) {
                local_syn_h[i] = syn_helper_global[win.global_h_det_ids[i]];
            }

            // Fast Stage-1 gated BP check specifically on commit columns (avoiding false rejections
            // caused by truncated right-boundary buffer columns whose future detectors are outside W)
            GuidedDecodeResult wr;
            if (win_cfg.use_stage1_gate) {
                const auto& se = win.sub_engine;
                std::vector<double> p_s1 = se.dem.target_probs;
                if (win_cfg.use_cross_sector && se.g_helper.m > 0 && se.g_helper.n > 0 && !local_syn_h.empty()) {
                    BpResult hb = run_normalized_min_sum_bp(
                        se.g_helper, se.dem.helper_probs.data(), local_syn_h.data(),
                        win_cfg.stage1_helper_iters, 0.80);
                    std::vector<double> q_h(static_cast<size_t>(se.g_helper.n));
                    for (int32_t r = 0; r < se.g_helper.n; ++r) q_h[r] = llr_to_prob(hb.posterior_llr[r]);
                    p_s1 = se.cm.helper_to_target_priors(se.dem, q_h, hb.converged ? 0.90 : 0.35);
                }
                BpResult tb = run_normalized_min_sum_bp(
                    se.g_target, p_s1.data(), local_syn_t.data(), win_cfg.stage1_target_iters, 0.80);
                if (tb.converged) {
                    double min_commit_llr = 1e9;
                    for (size_t lj = 0; lj < win.col_is_commit.size(); ++lj) {
                        if (win.col_is_commit[lj]) {
                            min_commit_llr = std::min(min_commit_llr, std::abs(tb.posterior_llr[lj]));
                        }
                    }
                    if (min_commit_llr >= win_cfg.stage1_llr_gate) {
                        wr.converged = true;
                        wr.stage1_accepted = true;
                        wr.witness_vec = std::move(tb.hard);
                    }
                }
            }

            if (!wr.converged) {
                GuidedFrontierConfig s2_cfg = win_cfg;
                s2_cfg.use_stage1_gate = false;
                // Single forward sweep on intermediate windows bounds real-time tail latency;
                // final window retains full bidirectional sweep for maximum logical accuracy.
                s2_cfg.use_bidirectional = win.is_final;
                wr = win.sub_engine.decode_shot(
                    local_syn_t.data(),
                    local_syn_h.empty() ? nullptr : local_syn_h.data(),
                    s2_cfg);
                out.total_transitions += wr.transitions;
            }

            if (!wr.converged) {
                // Bounded-latency OSD-0 rescue strictly within this window if beam missed
                IterativeDecodeResult rescue = win.sub_engine.decode_shot_baseline(
                    local_syn_t.data(),
                    local_syn_h.empty() ? nullptr : local_syn_h.data(),
                    2, false, win_cfg.use_cross_sector,
                    0x57494E00ULL + static_cast<uint64_t>(win.w_start));
                if (!rescue.converged) {
                    out.converged = false;
                    return out;
                }
                wr.converged = true;
                wr.witness_vec = std::move(rescue.correction);
            }

            // Commit faults in [w_start, commit_end) and apply exact Lean T4c residual shift!
            for (size_t lj = 0; lj < win.global_col_ids.size(); ++lj) {
                if (!win.col_is_commit[lj]) continue;
                if (lj < wr.witness_vec.size() && (wr.witness_vec[lj] & 1u)) {
                    const int32_t gj = win.global_col_ids[lj];
                    out.logical_pred ^= target_col_obs_global[gj];
                    for (int32_t k = g_target_global.col_ptr[gj]; k < g_target_global.col_ptr[gj + 1]; ++k) {
                        syn_rem[g_target_global.col_row[k]] ^= 1u;
                    }
                }
            }
        }

        // Fail-closed global syndrome check after final commit (Wall H3)
        for (uint8_t bit : syn_rem) {
            if (bit & 1u) {
                out.converged = false;
                return out;
            }
        }
        out.converged = true;
        return out;
    }
};

} // namespace qldpc_frontier
