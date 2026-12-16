"""Phase-1 comprehensive verification suite for QLDPC-Frontier (Walls H1-H6)."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from qldpc_frontier.bb_codes import (
    ALL_CODE_NAMES,
    best_deadline_cutwidth_order,
    compute_frontier_profile,
    get_code,
    natural_column_order,
    partition_check_blocks,
    rcm_column_order,
)
from qldpc_frontier.decoder_bridge import (
    SIMD_AVX2,
    SIMD_AVX512,
    SIMD_SCALAR,
    NativeDecoderEngine,
    evaluate_decode_metrics,
    get_native_lib,
    paired_cluster_bootstrap_ci,
    per_round_ler,
    py_zmm16_xor_conv_step,
    verify_ldpc_bposd_parity,
    verify_stim_dem_parity,
)
from qldpc_frontier.exact_distance import (
    solve_distance_cpsat,
    solve_distance_highs,
    solve_distance_z3,
    z3_verify_algebraic_invariants,
)
from qldpc_frontier.lean_emitter import (
    emit_bb_certificate,
    emit_mitten_certificate,
    write_and_verify_lean_certificate,
)
from qldpc_frontier.sec_codesign import (
    SECCrosstalkError,
    bad_interleaved_sec_schedule,
    codesign_bb_schedule,
    compile_bb_schedule,
    compile_circuit_dem,
    compile_mitten_schedule,
    ibm_depth7_schedule,
    verify_sec_schedule,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
LEAN_DIR = REPO_ROOT / "lean"


def test_bb_ladder_and_mitten_exact_invariants() -> None:
    expected = {
        "BB72": (72, 12, 6, 30, [6]),
        "BB90": (90, 8, 10, 41, [6]),
        "BB108": (108, 8, 10, 50, [6]),
        "Gross": (144, 12, 12, 66, [6]),
        "BB288": (288, 12, 18, 138, [6]),
        "Mitten300": (300, 60, 14, 120, [9]),
    }
    for name in ALL_CODE_NAMES:
        code = get_code(name)
        inv = code.verify_invariants()
        n, k, d, rank, wts = expected[name]
        assert inv["valid"], f"Invalid invariants for {name}: {inv}"
        assert (code.n, code.k, code.expected_d) == (n, k, d)
        assert inv["rank_x"] == rank and inv["rank_z"] == rank
        assert inv["ortho_nnz"] == 0
        assert inv["symplectic_ok"] is True
        assert inv["hx_lz_zero"] is True and inv["hz_lx_zero"] is True
        assert inv["x_check_weights"] == wts and inv["z_check_weights"] == wts


def test_gross_frontier_cutwidth_and_zmm16_blocks() -> None:
    gross = get_code("Gross")
    p_nat = compute_frontier_profile(gross.hz, natural_column_order(gross.hz))
    p_rcm = compute_frontier_profile(gross.hz, rcm_column_order(gross.hz))
    p_dl = best_deadline_cutwidth_order(gross.hz, n_starts=6)

    assert p_nat.max_width == 72
    assert p_rcm.max_width < p_nat.max_width
    assert p_dl.max_width <= 43  # Fits cleanly in single uint64_t (<= 64)
    assert p_dl.mean_width < p_rcm.mean_width

    blocks = partition_check_blocks(gross.hz, max_block_size=4)
    flat = [c for blk in blocks for c in blk]
    assert sorted(flat) == list(range(gross.num_z_checks))
    assert all(1 <= len(blk) <= 4 for blk in blocks)


def test_exact_distance_highs_cpsat_z3_agreement_and_smt() -> None:
    bb72 = get_code("BB72")
    r_h = solve_distance_highs(bb72.hz, bb72.lz, time_limit_sec=10.0)
    r_c = solve_distance_cpsat(bb72.hz, bb72.lz, time_limit_sec=10.0)
    r_z = solve_distance_z3(bb72.hz, bb72.lz, time_limit_sec=10.0, max_weight_search=8)

    assert r_h.exact and r_h.upper_bound == 6 and r_h.witness is not None
    assert r_c.exact and r_c.upper_bound == 6 and r_c.witness is not None
    assert r_z.exact and r_z.upper_bound == 6 and r_z.witness is not None

    z3_inv = z3_verify_algebraic_invariants()
    assert z3_inv["all_verified"] is True
    assert z3_inv["zmm16_mass_conservation"] == "unsat"
    assert z3_inv["pruned_coset_lower_bound"] == "unsat"
    assert z3_inv["weight6_hook_le3"] == "unsat"
    assert z3_inv["neg_control_weight8_hook_gt3"] == "sat"


def test_sec_heisenberg_verifier_good_bad_and_mitten() -> None:
    lib = get_native_lib()
    bb72 = get_code("BB72")
    good_s = compile_bb_schedule(bb72, ibm_depth7_schedule())
    bad_s = compile_bb_schedule(bb72, bad_interleaved_sec_schedule())

    rep_good = verify_sec_schedule(bb72, good_s)
    rep_bad = verify_sec_schedule(bb72, bad_s)
    cpp_good = lib.verify_sec_schedule_cpp(bb72, good_s)
    cpp_bad = lib.verify_sec_schedule_cpp(bb72, bad_s)

    assert rep_good.valid and rep_good.per_tick_collisions == 0 and rep_good.x_to_z_crosstalk == 0
    assert cpp_good["valid"] is True and cpp_good["x_to_z_crosstalk"] == 0

    # Wall H3 negative control: bad interleaved schedule has 0 collisions but 36/36 cross-entangled ancillas
    assert not rep_bad.valid
    assert rep_bad.per_tick_collisions == 0
    assert rep_bad.x_to_z_crosstalk == 36 and rep_bad.z_to_x_crosstalk == 36
    assert cpp_bad["valid"] is False and cpp_bad["x_to_z_crosstalk"] == 36

    with pytest.raises(SECCrosstalkError):
        compile_circuit_dem(bb72, bad_s, num_rounds=2, p=0.003)

    # Mitten [[300,60,14]] 24-layer hook-free schedule
    mitten = get_code("Mitten300")
    mit_s = compile_mitten_schedule(mitten)
    rep_mit = verify_sec_schedule(mitten, mit_s)
    cpp_mit = lib.verify_sec_schedule_cpp(mitten, mit_s)
    assert rep_mit.valid and rep_mit.per_tick_collisions == 0 and rep_mit.x_to_z_crosstalk == 0
    assert cpp_mit["valid"] is True


def test_proxima_cutwidth_codesign_depth7_vs_depth8() -> None:
    bb72 = get_code("BB72")
    res = codesign_bb_schedule(bb72, max_candidates_per_depth=4, dem_rounds=2, p=0.003, hook_time_limit_sec=0.8)
    assert res.candidates_screened >= 4
    assert res.ibm_depth7.depth == 7
    assert res.best_depth7.depth == 7
    assert res.best_depth8.depth == 8
    # Every discovered schedule must pass exact Heisenberg verification with 0 crosstalk
    assert verify_sec_schedule(bb72, compile_bb_schedule(bb72, res.best_depth7.spec)).valid
    assert verify_sec_schedule(bb72, compile_bb_schedule(bb72, res.best_depth8.spec)).valid


def test_lean_437_certificate_emitter_bb_and_mitten(tmp_path: Path) -> None:
    bb72 = get_code("BB72")
    ibm = ibm_depth7_schedule()
    r_d = solve_distance_highs(bb72.hz, bb72.lz, time_limit_sec=10.0)
    assert r_d.witness is not None

    # Emitter must fail closed on bad-interleaved schedule
    with pytest.raises(SECCrosstalkError):
        emit_bb_certificate(bb72, bad_interleaved_sec_schedule())

    # Emit & compile BB72 (with witness), Gross, BB288, and Mitten300
    for cname, with_wit in (("BB72", True), ("Gross", False), ("BB288", False)):
        c = get_code(cname)
        src = emit_bb_certificate(
            c,
            ibm,
            witness_d_mat=c.hz if with_wit else None,
            witness_l_mat=c.lz if with_wit else None,
            witness_vec=r_d.witness if with_wit else None,
        )
        aud = write_and_verify_lean_certificate(src, tmp_path / f"Cert_{cname}.lean", LEAN_DIR)
        assert aud.passed, f"Lean cert failed for {cname}:\n{aud.stdout}\n{aud.stderr}"
        assert aud.exit_code == 0
        assert not aud.forbidden_tokens_found
        assert not aud.disallowed_axioms
        max_sec = float(os.environ.get("QLDPC_LEAN_MAX_SECONDS", "5.0"))
        assert aud.compile_sec < max_sec

    mitten = get_code("Mitten300")
    aud_m = write_and_verify_lean_certificate(
        emit_mitten_certificate(mitten), tmp_path / "Cert_Mitten300.lean", LEAN_DIR
    )
    assert aud_m.passed, f"Mitten Lean cert failed:\n{aud_m.stdout}\n{aud_m.stderr}"
    assert not aud_m.forbidden_tokens_found and not aud_m.disallowed_axioms


def test_zmm16_avx512_avx2_scalar_parity_and_py_fp64() -> None:
    lib = get_native_lib()
    par = lib.run_zmm16_parity_check(n_steps=100_000, seed=0x123456789ABCDEF0)
    assert par["max_err_f32"] <= 1e-6
    assert par["max_err_f64"] <= 1e-14
    assert par["bit_exact_f32"] is True
    assert par["bit_exact_f64"] is True

    rng = np.random.default_rng(20261215)
    p_py = np.zeros(16, dtype=np.float64)
    p_py[0] = 1.0
    p_f32_512 = p_py.astype(np.float32)
    p_f64_512 = p_py.copy()
    p_f64_avx2 = p_py.copy()
    p_f64_sca = p_py.copy()

    for _ in range(1000):
        q = float(rng.uniform(0.005, 0.495))
        mu = int(rng.integers(0, 16))
        p_py = py_zmm16_xor_conv_step(p_py, q, mu)
        p_f32_512 = lib.zmm16_xor_conv_f32(p_f32_512, q, mu, SIMD_AVX512)
        p_f64_512 = lib.zmm16_xor_conv_f64(p_f64_512, q, mu, SIMD_AVX512)
        p_f64_avx2 = lib.zmm16_xor_conv_f64(p_f64_avx2, q, mu, SIMD_AVX2)
        p_f64_sca = lib.zmm16_xor_conv_f64(p_f64_sca, q, mu, SIMD_SCALAR)

    assert float(np.max(np.abs(p_py - p_f64_512))) <= 1e-14
    assert float(np.max(np.abs(p_py - p_f64_avx2))) <= 1e-14
    assert float(np.max(np.abs(p_py - p_f64_sca))) <= 1e-14
    assert float(np.max(np.abs(p_py - p_f32_512.astype(np.float64)))) <= 1e-6
    assert abs(float(p_f64_512.sum()) - 1.0) <= 1e-14


def test_guided_frontier_zero_mismatches_sliding_window_and_baselines() -> None:
    bb72 = get_code("BB72")
    sched = compile_bb_schedule(bb72, ibm_depth7_schedule())
    dem = compile_circuit_dem(bb72, sched, num_rounds=3, p=0.004, noise_model="y_biased", basis="Z")

    with NativeDecoderEngine(dem) as eng:
        st, sh, lg = eng.sample_shots(seed=2026, n_shots=80)
        # Wall H4: 0 decoded-coset mismatches between AVX-512 and Scalar
        r_avx = eng.decode_guided(
            st, sh, k_cap=256, delta1=13.0, delta2=18.0, use_stage1_gate=False, backend=SIMD_AVX512
        )
        r_sca = eng.decode_guided(
            st, sh, k_cap=256, delta1=13.0, delta2=18.0, use_stage1_gate=False, backend=SIMD_SCALAR
        )
        assert np.array_equal(r_avx.pred_logical, r_sca.pred_logical)
        assert np.array_equal(r_avx.converged, r_sca.converged)

        # Sliding-window (W=3, S=1)
        with eng.build_sliding_window(window_len=3, commit_stride=1) as sw:
            r_sw = sw.decode_batch(st, sh, k_cap=128, delta1=13.0, delta2=18.0, backend=SIMD_AVX512)
        assert np.all(r_sw.converged == 1)

        # Matched-input baselines + ablations
        r_rel = eng.decode_baseline(st, sh, baseline="relay_bp", seed=2026)
        r_pt = eng.decode_baseline(st, sh, baseline="prior_tilt", seed=2026)
        r_osd = eng.decode_baseline(st, sh, baseline="bp_osd0", seed=2026)
        r_1s = eng.decode_guided(st, sh, k_cap=256, delta1=13.0, delta2=18.0, use_cross_sector=False)
        r_ung = eng.decode_guided(
            st, sh, k_cap=256, delta1=13.0, delta2=13.0, use_stage1_gate=False, use_bp_guidance=False
        )
        assert np.all(r_osd.converged == 1)
        for r in (r_avx, r_sw, r_rel, r_pt, r_osd, r_1s, r_ung):
            m = evaluate_decode_metrics(r, lg, num_rounds=3)
            assert m["batch_size"] == 1
            assert 0.0 <= m["per_round_ler"] <= 1.0
            assert m["p50_us_per_round"] <= m["p95_us_per_round"] <= m["p99_us_per_round"]


def test_wall_h3_corrupted_weight_exact_coset_mass_neg_control() -> None:
    bb72 = get_code("BB72")
    dem = compile_circuit_dem(bb72, compile_bb_schedule(bb72, ibm_depth7_schedule()), num_rounds=1, p=0.01, basis="Z")
    with NativeDecoderEngine(dem) as eng:
        st, sh, _ = eng.sample_shots(seed=31415, n_shots=32)
        nz_idx = int(np.flatnonzero(st.any(axis=1))[0])
        s_t = st[nz_idx : nz_idx + 1]
        s_h = sh[nz_idx : nz_idx + 1]
        r_true = eng.decode_guided(
            s_t,
            s_h,
            k_cap=4096,
            delta1=40.0,
            delta2=40.0,
            use_stage1_gate=False,
            use_cross_sector=False,
            use_bidirectional=False,
            use_float32_zmm16=False,
            backend=SIMD_AVX512,
            corrupt_weight_neg_control=False,
        )
        r_bad = eng.decode_guided(
            s_t,
            s_h,
            k_cap=4096,
            delta1=40.0,
            delta2=40.0,
            use_stage1_gate=False,
            use_cross_sector=False,
            use_bidirectional=False,
            use_float32_zmm16=False,
            backend=SIMD_AVX512,
            corrupt_weight_neg_control=True,
        )
        assert r_true.best_log_mass is not None and r_bad.best_log_mass is not None
        rel_err = float(abs(np.expm1(float(r_bad.best_log_mass[0]) - float(r_true.best_log_mass[0]))))
        assert rel_err > 1e-3, f"Expected corrupted-weight mass error > 1e-3, got {rel_err}"


def test_stim_and_ldpc_parity() -> None:
    bb72 = get_code("BB72")
    sched = compile_bb_schedule(bb72, ibm_depth7_schedule())
    stim_rep = verify_stim_dem_parity(bb72, sched, num_rounds=2, p=0.003, basis="Z")
    assert stim_rep["passed"] is True
    if stim_rep["available"]:
        assert stim_rep["only_ours"] == 0 and stim_rep["only_stim"] == 0

    dem = compile_circuit_dem(bb72, sched, num_rounds=2, p=0.003, basis="Z")
    with NativeDecoderEngine(dem) as eng:
        st, _, lg = eng.sample_shots(seed=777, n_shots=24)
    ldpc_rep = verify_ldpc_bposd_parity(dem, st, lg, max_shots=24)
    assert ldpc_rep["passed"] is True


def test_wall_h5_paired_cluster_bootstrap_and_ler() -> None:
    assert abs(per_round_ler(0, 100, 10) - 0.0) < 1e-15
    assert abs(per_round_ler(100, 100, 10) - 1.0) < 1e-15
    fa = np.zeros(200, dtype=bool)
    fb = np.zeros(200, dtype=bool)
    # Distribute failures across all 20 clusters (cluster_size=10): 2 total for A vs 40 total for B
    fa[::100] = True
    fb[::5] = True
    ci = paired_cluster_bootstrap_ci(fa, fb, num_rounds=4, cluster_size=10, n_boot=5000, seed=123)
    assert ci["n_boot"] == 5000
    assert ci["diff_a_minus_b_ci95"][1] < 0.0
    assert ci["p_a_better_than_b"] > 0.99
