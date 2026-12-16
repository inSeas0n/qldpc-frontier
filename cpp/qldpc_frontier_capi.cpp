// Zero-dep C++20 AVX-512 / AVX2 / Scalar C-ABI DLL for QLDPC-Frontier.
// Compiled via MSVC: cl /nologo /LD /O2 /arch:AVX512 /std:c++20 /fp:precise /EHsc /W3

#include "qldpc_frontier/guided_frontier_dp.hpp"
#include "qldpc_frontier/pauli_tableau_dem.hpp"
#include "qldpc_frontier/sliding_window_decoder.hpp"
#include "qldpc_frontier/zmm16_xor_conv.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

#if defined(_WIN32)
#define QF_API extern "C" __declspec(dllexport)
#else
#define QF_API extern "C" __attribute__((visibility("default")))
#endif

namespace {

using Clock = std::chrono::steady_clock;

inline double elapsed_us(Clock::time_point t0, Clock::time_point t1) noexcept {
    return std::chrono::duration<double, std::micro>(t1 - t0).count();
}

struct EngineHandle {
    qldpc_frontier::GuidedFrontierEngine engine;
};

struct SlidingWindowHandle {
    qldpc_frontier::SlidingWindowDecoder decoder;
};

} // namespace

QF_API int32_t qf_detect_simd_backend() {
    return static_cast<int32_t>(qldpc_frontier::detect_best_simd_backend());
}

QF_API int32_t qf_deadline_cutwidth_order(
    int32_t m_rows,
    int32_t n_cols,
    const int32_t* csc_offsets,
    const int32_t* csc_rows,
    int32_t* out_order) {
    auto g = qldpc_frontier::TannerGraph::from_csc(m_rows, n_cols, csc_offsets, csc_rows);
    auto ord = qldpc_frontier::compute_deadline_cutwidth_order_cpp(g);
    if (!ord.empty()) {
        std::memcpy(out_order, ord.data(), ord.size() * sizeof(int32_t));
    }
    // Compute exact peak open width in C++
    std::vector<int32_t> first_c(static_cast<size_t>(m_rows), -1);
    std::vector<int32_t> last_c(static_cast<size_t>(m_rows), -1);
    for (int32_t t = 0; t < n_cols; ++t) {
        const int32_t col = ord[t];
        for (int32_t k = g.col_ptr[col]; k < g.col_ptr[col + 1]; ++k) {
            const int32_t c = g.col_row[k];
            if (first_c[c] < 0) first_c[c] = t;
            last_c[c] = t;
        }
    }
    std::vector<int32_t> diff(static_cast<size_t>(n_cols) + 1u, 0);
    for (int32_t c = 0; c < m_rows; ++c) {
        if (first_c[c] >= 0 && last_c[c] > first_c[c]) {
            diff[first_c[c]] += 1;
            diff[last_c[c]] -= 1;
        }
    }
    int32_t cur = 0, peak = 0;
    for (int32_t t = 0; t < n_cols; ++t) {
        cur += diff[t];
        if (cur > peak) peak = cur;
    }
    return peak;
}

QF_API void qf_zmm16_xor_conv_f32(
    const float* in_p, float* out_p, float q, uint8_t mu, int32_t backend_id) {
    qldpc_frontier::zmm16_xor_conv_step_f32(
        in_p, out_p, q, mu, static_cast<qldpc_frontier::SimdBackend>(backend_id));
}

QF_API void qf_zmm16_xor_conv_f64(
    const double* in_p, double* out_p, double q, uint8_t mu, int32_t backend_id) {
    qldpc_frontier::zmm16_xor_conv_step_f64(
        in_p, out_p, q, mu, static_cast<qldpc_frontier::SimdBackend>(backend_id));
}

QF_API void qf_zmm16_parity_check(
    int32_t n_steps,
    uint64_t seed,
    double* out_max_err_f32,
    double* out_max_err_f64,
    int32_t* out_bit_exact_f32,
    int32_t* out_bit_exact_f64) {
    qldpc_frontier::SealedRng rng(seed);
    const auto best = qldpc_frontier::detect_best_simd_backend();

    alignas(64) float p_f32_s[16] = {1.0f};
    alignas(64) float p_f32_v[16] = {1.0f};
    alignas(64) double p_f64_s[16] = {1.0};
    alignas(64) double p_f64_v[16] = {1.0};

    double max_e32 = 0.0;
    double max_e64 = 0.0;
    int32_t exact32 = 1;
    int32_t exact64 = 1;

    for (int32_t step = 0; step < n_steps; ++step) {
        if (step % 64 == 0) {
            // Re-initialize to sharp unit vector to exercise sparse & dense regimes across 100k steps
            std::memset(p_f32_s, 0, sizeof(p_f32_s));
            std::memset(p_f64_s, 0, sizeof(p_f64_s));
            p_f32_s[step & 15] = 1.0f;
            p_f64_s[step & 15] = 1.0;
            std::memcpy(p_f32_v, p_f32_s, sizeof(p_f32_s));
            std::memcpy(p_f64_v, p_f64_s, sizeof(p_f64_s));
        }
        const double q64 = 0.001 + 0.498 * rng.next_uniform();
        const float q32 = static_cast<float>(q64);
        const uint8_t mu = static_cast<uint8_t>((rng.next_u64() & 15ULL));

        qldpc_frontier::zmm16_xor_conv_step_f32(p_f32_s, p_f32_s, q32, mu, qldpc_frontier::SimdBackend::Scalar);
        qldpc_frontier::zmm16_xor_conv_step_f32(p_f32_v, p_f32_v, q32, mu, best);
        qldpc_frontier::zmm16_xor_conv_step_f64(p_f64_s, p_f64_s, q64, mu, qldpc_frontier::SimdBackend::Scalar);
        qldpc_frontier::zmm16_xor_conv_step_f64(p_f64_v, p_f64_v, q64, mu, best);

        for (int u = 0; u < 16; ++u) {
            const double e32 = std::abs(static_cast<double>(p_f32_v[u]) - static_cast<double>(p_f32_s[u]));
            const double e64 = std::abs(p_f64_v[u] - p_f64_s[u]);
            if (e32 > max_e32) max_e32 = e32;
            if (e64 > max_e64) max_e64 = e64;
            uint32_t b32_s = 0, b32_v = 0;
            std::memcpy(&b32_s, &p_f32_s[u], sizeof(uint32_t));
            std::memcpy(&b32_v, &p_f32_v[u], sizeof(uint32_t));
            if (b32_s != b32_v) exact32 = 0;
            uint64_t b64_s = 0, b64_v = 0;
            std::memcpy(&b64_s, &p_f64_s[u], sizeof(uint64_t));
            std::memcpy(&b64_v, &p_f64_v[u], sizeof(uint64_t));
            if (b64_s != b64_v) exact64 = 0;
        }
    }
    *out_max_err_f32 = max_e32;
    *out_max_err_f64 = max_e64;
    *out_bit_exact_f32 = exact32;
    *out_bit_exact_f64 = exact64;
}

QF_API int32_t qf_verify_sec_schedule(
    int32_t n_data,
    int32_t n_x,
    int32_t n_z,
    const uint8_t* hx_row_major,
    const uint8_t* hz_row_major,
    int32_t depth,
    const int32_t* tick_offsets,
    const int32_t* gate_ctrls,
    const int32_t* gate_tgts,
    int32_t* out_collisions,
    int32_t* out_x2z,
    int32_t* out_z2x,
    int32_t* out_stab_x,
    int32_t* out_stab_z) {
    const auto rep = qldpc_frontier::verify_sec_schedule_tableau(
        n_data, n_x, n_z, hx_row_major, hz_row_major, depth, tick_offsets, gate_ctrls, gate_tgts);
    if (out_collisions) *out_collisions = rep.per_tick_collisions;
    if (out_x2z) *out_x2z = rep.x_to_z_crosstalk;
    if (out_z2x) *out_z2x = rep.z_to_x_crosstalk;
    if (out_stab_x) *out_stab_x = rep.stab_mismatch_x;
    if (out_stab_z) *out_stab_z = rep.stab_mismatch_z;
    return rep.valid ? 1 : 0;
}

QF_API void* qf_create_engine(
    int32_t n_mechs,
    const double* mech_probs,
    const int32_t* mech_to_target,
    const int32_t* mech_to_helper,
    int32_t m_target,
    int32_t n_target,
    int32_t k_logical,
    const int32_t* target_col_offsets,
    const int32_t* target_col_rows,
    const uint64_t* target_col_obs,
    const double* target_probs,
    const int32_t* target_col_rounds,
    int32_t m_helper,
    int32_t n_helper,
    const int32_t* helper_col_offsets,
    const int32_t* helper_col_rows,
    const double* helper_probs,
    const int32_t* helper_col_rounds,
    const int32_t* fwd_order,
    const int32_t* rev_order,
    int32_t num_blocks,
    const int32_t* block_offsets,
    const int32_t* block_checks) {
    qldpc_frontier::CorrelatedDem dem;
    dem.n_mechs = n_mechs;
    dem.m_target = m_target;
    dem.n_target = n_target;
    dem.m_helper = m_helper;
    dem.n_helper = n_helper;
    dem.k_logical = k_logical;

    dem.mech_probs.assign(mech_probs, mech_probs + n_mechs);
    dem.mech_to_target.assign(mech_to_target, mech_to_target + n_mechs);
    dem.mech_to_helper.assign(mech_to_helper, mech_to_helper + n_mechs);

    const int32_t t_nnz = (n_target > 0) ? target_col_offsets[n_target] : 0;
    dem.target_col_offsets.assign(target_col_offsets, target_col_offsets + n_target + 1);
    dem.target_col_rows.assign(target_col_rows, target_col_rows + t_nnz);
    dem.target_col_obs.assign(target_col_obs, target_col_obs + n_target);
    dem.target_probs.assign(target_probs, target_probs + n_target);
    dem.target_col_rounds.assign(target_col_rounds, target_col_rounds + n_target);

    const int32_t h_nnz = (n_helper > 0) ? helper_col_offsets[n_helper] : 0;
    dem.helper_col_offsets.assign(helper_col_offsets, helper_col_offsets + n_helper + 1);
    dem.helper_col_rows.assign(helper_col_rows, helper_col_rows + h_nnz);
    dem.helper_probs.assign(helper_probs, helper_probs + n_helper);
    dem.helper_col_rounds.assign(helper_col_rounds, helper_col_rounds + n_helper);

    std::vector<int32_t> fwd(fwd_order, fwd_order + n_target);
    std::vector<int32_t> rev(rev_order, rev_order + n_target);
    std::vector<std::vector<int32_t>> blocks(static_cast<size_t>(num_blocks));
    for (int32_t b = 0; b < num_blocks; ++b) {
        blocks[b].assign(block_checks + block_offsets[b], block_checks + block_offsets[b + 1]);
    }

    auto* handle = new EngineHandle{
        qldpc_frontier::GuidedFrontierEngine::build(std::move(dem), fwd, rev, blocks)
    };
    return static_cast<void*>(handle);
}

QF_API void qf_destroy_engine(void* ptr) {
    delete static_cast<EngineHandle*>(ptr);
}

QF_API void qf_sample_shots(
    void* engine_ptr,
    uint64_t seed,
    int32_t n_shots,
    uint8_t* out_syn_target,
    uint8_t* out_syn_helper,
    uint64_t* out_logicals) {
    auto* h = static_cast<EngineHandle*>(engine_ptr);
    std::vector<uint8_t> st, sh;
    std::vector<uint64_t> lg;
    qldpc_frontier::sample_dem_shots(h->engine.dem, seed, n_shots, st, sh, lg);
    if (!st.empty()) std::memcpy(out_syn_target, st.data(), st.size());
    if (!sh.empty()) std::memcpy(out_syn_helper, sh.data(), sh.size());
    if (!lg.empty()) std::memcpy(out_logicals, lg.data(), lg.size() * sizeof(uint64_t));
}

QF_API void qf_decode_batch_guided(
    void* engine_ptr,
    int32_t n_shots,
    const uint8_t* syn_target_batch,
    const uint8_t* syn_helper_batch,
    int32_t K,
    double delta1,
    double delta2,
    int32_t use_stage1_gate,
    int32_t use_cross_sector,
    int32_t use_bp_guidance,
    int32_t use_bidirectional,
    int32_t use_float32_zmm16,
    int32_t backend_id,
    int32_t corrupt_weight_neg_control,
    uint64_t* out_pred_logical,
    uint8_t* out_converged,
    uint8_t* out_stage1_hit,
    double* out_best_log_mass,
    double* out_shot_us) {
    auto* h = static_cast<EngineHandle*>(engine_ptr);
    qldpc_frontier::GuidedFrontierConfig cfg{};
    cfg.K = K;
    cfg.delta1 = delta1;
    cfg.delta2 = delta2;
    cfg.use_stage1_gate = (use_stage1_gate != 0);
    cfg.use_cross_sector = (use_cross_sector != 0);
    cfg.use_bp_guidance = (use_bp_guidance != 0);
    cfg.use_bidirectional = (use_bidirectional != 0);
    cfg.use_float32_zmm16 = (use_float32_zmm16 != 0);
    cfg.backend = static_cast<qldpc_frontier::SimdBackend>(backend_id);
    cfg.corrupt_weight_neg_control = (corrupt_weight_neg_control != 0);

    const size_t mt = static_cast<size_t>(h->engine.dem.m_target);
    const size_t mh = static_cast<size_t>(h->engine.dem.m_helper);
    for (int32_t s = 0; s < n_shots; ++s) {
        const uint8_t* st = syn_target_batch + static_cast<size_t>(s) * mt;
        const uint8_t* sh = (mh > 0 && syn_helper_batch != nullptr)
                                ? (syn_helper_batch + static_cast<size_t>(s) * mh)
                                : nullptr;
        const auto t0 = Clock::now();
        const auto res = h->engine.decode_shot(st, sh, cfg);
        const auto t1 = Clock::now();
        out_pred_logical[s] = res.logical_pred;
        out_converged[s] = res.converged ? 1u : 0u;
        if (out_stage1_hit) out_stage1_hit[s] = res.stage1_accepted ? 1u : 0u;
        if (out_best_log_mass) {
            double best_lm = -1e300;
            for (const auto& [l, lm] : res.coset_log_masses) {
                if (l == res.logical_pred) {
                    best_lm = lm;
                    break;
                }
            }
            out_best_log_mass[s] = best_lm;
        }
        if (out_shot_us) out_shot_us[s] = elapsed_us(t0, t1);
    }
}

QF_API void qf_decode_batch_baseline(
    void* engine_ptr,
    int32_t n_shots,
    const uint8_t* syn_target_batch,
    const uint8_t* syn_helper_batch,
    int32_t baseline_kind, // 0=Relay-BP*, 1=PriorTilt*, 2=BP+OSD-0*
    int32_t use_stage1_gate,
    int32_t use_cross_sector,
    uint64_t seed,
    uint64_t* out_pred_logical,
    uint8_t* out_converged,
    double* out_shot_us) {
    auto* h = static_cast<EngineHandle*>(engine_ptr);
    const size_t mt = static_cast<size_t>(h->engine.dem.m_target);
    const size_t mh = static_cast<size_t>(h->engine.dem.m_helper);
    for (int32_t s = 0; s < n_shots; ++s) {
        const uint8_t* st = syn_target_batch + static_cast<size_t>(s) * mt;
        const uint8_t* sh = (mh > 0 && syn_helper_batch != nullptr)
                                ? (syn_helper_batch + static_cast<size_t>(s) * mh)
                                : nullptr;
        const auto t0 = Clock::now();
        const auto res = h->engine.decode_shot_baseline(
            st, sh, baseline_kind, use_stage1_gate != 0, use_cross_sector != 0,
            seed + static_cast<uint64_t>(s) * 0x9E3779B97F4A7C15ULL);
        const auto t1 = Clock::now();
        out_pred_logical[s] = res.logical_pred;
        out_converged[s] = res.converged ? 1u : 0u;
        if (out_shot_us) out_shot_us[s] = elapsed_us(t0, t1);
    }
}

QF_API void* qf_create_sliding_window(
    void* engine_ptr,
    int32_t num_rounds,
    int32_t W,
    int32_t S,
    const int32_t* target_det_rounds,
    const int32_t* helper_det_rounds,
    int32_t* out_max_window_cutwidth) {
    auto* eh = static_cast<EngineHandle*>(engine_ptr);
    std::vector<int32_t> tdr(target_det_rounds, target_det_rounds + eh->engine.dem.m_target);
    std::vector<int32_t> hdr(helper_det_rounds, helper_det_rounds + eh->engine.dem.m_helper);
    auto sw = qldpc_frontier::SlidingWindowDecoder::build(
        eh->engine.dem, num_rounds, W, S, tdr, hdr);
    if (out_max_window_cutwidth) *out_max_window_cutwidth = sw.max_window_cutwidth;
    return static_cast<void*>(new SlidingWindowHandle{std::move(sw)});
}

QF_API void qf_destroy_sliding_window(void* ptr) {
    delete static_cast<SlidingWindowHandle*>(ptr);
}

QF_API void qf_decode_batch_sliding_window(
    void* sw_ptr,
    int32_t n_shots,
    const uint8_t* syn_target_batch,
    const uint8_t* syn_helper_batch,
    int32_t K,
    double delta1,
    double delta2,
    int32_t use_stage1_gate,
    int32_t use_cross_sector,
    int32_t use_bp_guidance,
    int32_t use_float32_zmm16,
    int32_t backend_id,
    uint64_t* out_pred_logical,
    uint8_t* out_converged,
    double* out_shot_us) {
    auto* sh_handle = static_cast<SlidingWindowHandle*>(sw_ptr);
    qldpc_frontier::GuidedFrontierConfig cfg{};
    cfg.K = K;
    cfg.delta1 = delta1;
    cfg.delta2 = delta2;
    cfg.use_stage1_gate = (use_stage1_gate != 0);
    cfg.use_cross_sector = (use_cross_sector != 0);
    cfg.use_bp_guidance = (use_bp_guidance != 0);
    cfg.use_bidirectional = true;
    cfg.use_float32_zmm16 = (use_float32_zmm16 != 0);
    cfg.backend = static_cast<qldpc_frontier::SimdBackend>(backend_id);

    const size_t mt = static_cast<size_t>(sh_handle->decoder.m_target_global);
    const size_t mh = static_cast<size_t>(sh_handle->decoder.m_helper_global);
    for (int32_t s = 0; s < n_shots; ++s) {
        const uint8_t* st = syn_target_batch + static_cast<size_t>(s) * mt;
        const uint8_t* sh = (mh > 0 && syn_helper_batch != nullptr)
                                ? (syn_helper_batch + static_cast<size_t>(s) * mh)
                                : nullptr;
        const auto t0 = Clock::now();
        const auto res = sh_handle->decoder.decode_shot(st, sh, cfg);
        const auto t1 = Clock::now();
        out_pred_logical[s] = res.logical_pred;
        out_converged[s] = res.converged ? 1u : 0u;
        if (out_shot_us) out_shot_us[s] = elapsed_us(t0, t1);
    }
}
