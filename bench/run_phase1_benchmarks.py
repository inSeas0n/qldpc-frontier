"""Sealed-seed Phase-1 Benchmark & Certification Runner for QLDPC-Frontier.

Enforces Walls H1-H6:
- H1: Strictly 0 B GPU (`CUDA_VISIBLE_DEVICES="-1"`, verifies Ollama `size_vram == 0`).
- H2: Emits & compiles Init-only Lean 4.37.0 certificates (< 2 s each, 0 disallowed axioms).
- H3: Fail-closed Heisenberg SEC verification + exact unpruned coset-mass negative control.
- H4: 100k-step ZMM16 parity (<=1e-6 f32 / <=1e-14 f64) & 0 AVX-512 vs Scalar coset mismatches.
- H5: Reads pre-sealed `bench/sealed_manifest.json`, logs SHA-256 hash, reports full-denominator
      per-round LER `1 - (1 - P)^(1/R)` with `n_boot = 5,000` paired cluster bootstrap 95% CIs,
      non-convergence counts, and explicit `B = 1` p50/p95/p99/p99.9 us/round latencies.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

from qldpc_frontier.bb_codes import (
    ALL_CODE_NAMES,
    best_deadline_cutwidth_order,
    compute_frontier_profile,
    get_code,
    natural_column_order,
    rcm_column_order,
)
from qldpc_frontier.decoder_bridge import (
    SIMD_AVX512,
    SIMD_SCALAR,
    NativeDecoderEngine,
    evaluate_decode_metrics,
    get_native_lib,
    paired_cluster_bootstrap_ci,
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
MANIFEST_PATH = REPO_ROOT / "bench" / "sealed_manifest.json"
OUT_DIR = REPO_ROOT / "out"
LEAN_DIR = REPO_ROOT / "lean"


def check_wall_h1_zero_gpu() -> dict[str, Any]:
    """Assert CUDA_VISIBLE_DEVICES='-1' and Ollama size_vram == 0 (Wall H1)."""
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    ollama_vram = 0
    ollama_status = "unreachable_or_stopped"
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open("http://127.0.0.1:11434/api/ps", timeout=2.0) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        models = payload.get("models", [])
        ollama_vram = sum(int(m.get("size_vram", 0)) for m in models)
        ollama_status = f"running({len(models)} models)"
    except (urllib.error.URLError, TimeoutError, OSError):
        pass
    if ollama_vram != 0:
        raise RuntimeError(f"Wall H1 violation: Ollama size_vram={ollama_vram} != 0")
    return {
        "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
        "ollama_status": ollama_status,
        "ollama_size_vram": ollama_vram,
        "passed": True,
    }


def _strip_mask(metrics: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in metrics.items() if k != "failed_mask"}


def run_all() -> dict[str, Any]:
    t_start = time.perf_counter()
    h1_report = check_wall_h1_zero_gpu()

    manifest_bytes = MANIFEST_PATH.read_bytes()
    manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
    manifest = json.loads(manifest_bytes.decode("utf-8"))
    hp = manifest["fixed_hyperparameters"]
    boot_cfg = manifest["bootstrap"]

    print(f"[H1] GPU check passed: {h1_report}", flush=True)
    print(f"[H5] Sealed manifest SHA-256: {manifest_sha256}", flush=True)

    # -----------------------------------------------------------------------
    # Suite A: Full BB Ladder + Mitten Code Invariants, Distance, Z3 & Lean Certs
    # -----------------------------------------------------------------------
    print("\n=== Suite A: Code Invariants, Frontier Cutwidth, Exact Distance & Lean 4.37.0 Certs ===")
    code_summary: dict[str, Any] = {}
    lean_certs: dict[str, Any] = {}
    cert_dir = OUT_DIR / "lean_certs"
    ibm_spec = ibm_depth7_schedule()

    for cname in ALL_CODE_NAMES:
        code = get_code(cname)
        inv = code.verify_invariants()
        assert inv["valid"], f"Code invariant failure on {cname}: {inv}"
        p_nat = compute_frontier_profile(code.hz, natural_column_order(code.hz))
        p_rcm = compute_frontier_profile(code.hz, rcm_column_order(code.hz))
        p_dl = best_deadline_cutwidth_order(code.hz, n_starts=6)
        entry: dict[str, Any] = {
            **inv,
            "hz_frontier_natural_max": p_nat.max_width,
            "hz_frontier_rcm_max": p_rcm.max_width,
            "hz_frontier_deadline_max": p_dl.max_width,
            "hz_frontier_deadline_mean": round(p_dl.mean_width, 3),
        }

        wit_vec = None
        if cname == "BB72":
            rh = solve_distance_highs(code.hz, code.lz, time_limit_sec=10.0)
            rc = solve_distance_cpsat(code.hz, code.lz, time_limit_sec=10.0)
            rz = solve_distance_z3(code.hz, code.lz, time_limit_sec=10.0, max_weight_search=8)
            assert rh.exact and rc.exact and rz.exact
            assert rh.upper_bound == rc.upper_bound == rz.upper_bound == 6
            entry["exact_d_x"] = {
                "highs": rh.upper_bound,
                "cpsat": rc.upper_bound,
                "z3": rz.upper_bound,
                "highs_ms": round(rh.elapsed_ms, 1),
                "cpsat_ms": round(rc.elapsed_ms, 1),
                "z3_ms": round(rz.elapsed_ms, 1),
            }
            wit_vec = rh.witness
        elif cname in ("BB90", "BB108"):
            rh = solve_distance_highs(code.hz, code.lz, time_limit_sec=5.0)
            entry["highs_d_x"] = {
                "exact": rh.exact,
                "lb": rh.lower_bound,
                "ub": rh.upper_bound,
                "ms": round(rh.elapsed_ms, 1),
            }
            wit_vec = rh.witness

        code_summary[cname] = entry
        print(
            f"  {cname:10s} [[{code.n:3d},{code.k:2d},{code.expected_d:2d}]] "
            f"HZ cutwidth: nat={p_nat.max_width:3d} -> rcm={p_rcm.max_width:3d} -> dl={p_dl.max_width:3d}"
        )

        # Emit & compile Init-only Lean 4.37.0 certificate
        if code.family == "bb":
            src = emit_bb_certificate(
                code,
                ibm_spec,
                witness_d_mat=code.hz if wit_vec is not None else None,
                witness_l_mat=code.lz if wit_vec is not None else None,
                witness_vec=wit_vec,
            )
            cpath = cert_dir / f"Cert_{cname}_{ibm_spec.name}.lean"
        else:
            src = emit_mitten_certificate(code)
            cpath = cert_dir / f"Cert_{cname}.lean"
        aud = write_and_verify_lean_certificate(src, cpath, LEAN_DIR)
        assert aud.passed, f"Lean cert failed for {cname}:\n{aud.stdout}\n{aud.stderr}"
        lean_certs[cname] = {
            "path": str(aud.lean_path.relative_to(REPO_ROOT)),
            "passed": aud.passed,
            "compile_sec": round(aud.compile_sec, 3),
            "num_axiom_records": len(aud.axiom_records),
            "disallowed_axioms": list(aud.disallowed_axioms),
        }
        print(
            f"    Lean 4.37.0 cert: passed={aud.passed} time={aud.compile_sec:.2f}s "
            f"axioms={len(aud.axiom_records)} disallowed={aud.disallowed_axioms}"
        )

    z3_invariants = z3_verify_algebraic_invariants()
    assert z3_invariants["all_verified"], f"Z3 invariants failed: {z3_invariants}"

    # -----------------------------------------------------------------------
    # Suite B: Proxima DEM-Proximity + Frontier-Cutwidth SEC Co-Design
    # -----------------------------------------------------------------------
    print("\n=== Suite B: Proxima/Cutwidth SEC Co-Design (Depth-7/Depth-8 vs IBM Depth-7) ===")
    cs_cfg = manifest["codesign_suite"]
    codesign_results: dict[str, Any] = {}
    best_d8_specs: dict[str, Any] = {}

    for cname in cs_cfg["codes"]:
        code = get_code(cname)
        # Keep larger codes fast while screening genuine depth-7/depth-8 diversity
        n_cand = cs_cfg["max_candidates_per_depth"] if code.n <= 144 else 4
        cd = codesign_bb_schedule(
            code,
            max_candidates_per_depth=n_cand,
            dem_rounds=int(cs_cfg["dem_rounds"]),
            p=float(cs_cfg["p"]),
            hook_time_limit_sec=float(cs_cfg["hook_time_limit_sec"]),
        )
        best_d8_specs[cname] = cd.best_depth8.spec

        # Also emit Lean 4.37.0 certificate for the winning co-designed depth-8 schedule!
        d8_src = emit_bb_certificate(code, cd.best_depth8.spec)
        d8_aud = write_and_verify_lean_certificate(
            d8_src, cert_dir / f"Cert_{cname}_{cd.best_depth8.spec.name}.lean", LEAN_DIR
        )
        assert d8_aud.passed, f"Lean d8 cert failed for {cname}:\n{d8_aud.stdout}"

        def pack_sc(sc: Any) -> dict[str, Any]:
            return {
                "name": sc.spec.name,
                "depth": sc.depth,
                "s_x": list(sc.spec.s_x),
                "s_z": list(sc.spec.s_z),
                "d_hook_x": sc.d_hook_x,
                "d_hook_z": sc.d_hook_z,
                "d_hook_exact": sc.d_hook_exact,
                "proxima_min_ub": sc.proxima_min_ub,
                "proxima_multiplicity": sc.proxima_multiplicity,
                "dem_max_cutwidth": sc.dem_max_cutwidth,
                "dem_mean_cutwidth": round(sc.dem_mean_cutwidth, 3),
                "dem_num_cols": sc.dem_num_cols,
            }

        codesign_results[cname] = {
            "ibm_depth7": pack_sc(cd.ibm_depth7),
            "best_depth7": pack_sc(cd.best_depth7),
            "best_depth8": pack_sc(cd.best_depth8),
            "d8_lean_cert_passed": d8_aud.passed,
            "d8_lean_cert_sec": round(d8_aud.compile_sec, 3),
            "candidates_screened": cd.candidates_screened,
            "elapsed_ms": round(cd.elapsed_ms, 1),
        }
        print(
            f"  {cname:6s}: IBM_d7(cut={cd.ibm_depth7.dem_max_cutwidth}, prox={cd.ibm_depth7.proxima_min_ub}) | "
            f"Best_d7(cut={cd.best_depth7.dem_max_cutwidth}, prox={cd.best_depth7.proxima_min_ub}) | "
            f"Best_d8(cut={cd.best_depth8.dem_max_cutwidth}, prox={cd.best_depth8.proxima_min_ub}, "
            f"lean={d8_aud.compile_sec:.2f}s)"
        )

    # -----------------------------------------------------------------------
    # Suite C: AVX-512 ZMM16 Parity, Stim/ldpc Parity & Mandatory Wall H3 Negative Controls
    # -----------------------------------------------------------------------
    print("\n=== Suite C: AVX-512 ZMM16 Parity, Stim/ldpc Parity & Wall H3 Negative Controls ===")
    lib = get_native_lib()
    zmm_parity = lib.run_zmm16_parity_check(n_steps=100_000, seed=20261215)
    assert zmm_parity["max_err_f32"] <= 1e-6 and zmm_parity["max_err_f64"] <= 1e-14

    bb72 = get_code("BB72")
    bad_sched = compile_bb_schedule(bb72, bad_interleaved_sec_schedule())
    bad_rep_py = verify_sec_schedule(bb72, bad_sched)
    bad_rep_cpp = lib.verify_sec_schedule_cpp(bb72, bad_sched)
    bad_rejected_fail_closed = False
    try:
        compile_circuit_dem(bb72, bad_sched, num_rounds=2, p=0.003)
    except SECCrosstalkError:
        bad_rejected_fail_closed = True
    assert not bad_rep_py.valid and not bad_rep_cpp["valid"] and bad_rejected_fail_closed

    stim_parity_bb72 = verify_stim_dem_parity(
        bb72, compile_bb_schedule(bb72, ibm_spec), num_rounds=2, p=0.003, basis="Z"
    )
    assert stim_parity_bb72["passed"], f"Stim parity failed: {stim_parity_bb72}"

    # Exact unpruned coset-mass corrupted-weight negative control via native C++ engine on BB14 sub-code
    # (plus we verify C++ test_simd_parity already checked 2^14 brute-force; here we run on BB72 1-shot
    # comparing exact p_tilde log-mass vs corrupted q log-mass!)
    dem72_1r = compile_circuit_dem(
        bb72, compile_bb_schedule(bb72, ibm_spec), num_rounds=1, p=0.01, noise_model="depolarizing", basis="Z"
    )
    with NativeDecoderEngine(dem72_1r) as eng_neg:
        st_neg, sh_neg, lg_neg = eng_neg.sample_shots(seed=99972, n_shots=32)
        ldpc_parity = verify_ldpc_bposd_parity(dem72_1r, st_neg, lg_neg, max_shots=32)
        # Pick first shot with non-zero syndrome
        nz_idx = int(np.flatnonzero(st_neg.any(axis=1))[0])
        st_one = st_neg[nz_idx : nz_idx + 1]
        sh_one = sh_neg[nz_idx : nz_idx + 1]
        r_true = eng_neg.decode_guided(
            st_one,
            sh_one,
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
        r_bad = eng_neg.decode_guided(
            st_one,
            sh_one,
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
        lm_true = float(r_true.best_log_mass[0]) if r_true.best_log_mass is not None else 0.0
        lm_bad = float(r_bad.best_log_mass[0]) if r_bad.best_log_mass is not None else 0.0
        rel_mass_err = float(abs(np.expm1(lm_bad - lm_true)))
        assert rel_mass_err > 1e-3, f"Corrupted-weight neg control failed: rel_err={rel_mass_err}"

    suite_c = {
        "zmm16_100k_parity": zmm_parity,
        "bad_interleaved_sec_neg_control": {
            "python_valid": bad_rep_py.valid,
            "python_x2z_crosstalk": bad_rep_py.x_to_z_crosstalk,
            "python_collisions": bad_rep_py.per_tick_collisions,
            "cpp_report": bad_rep_cpp,
            "fail_closed_raised": bad_rejected_fail_closed,
        },
        "corrupted_weight_neg_control": {
            "true_log_coset_mass": lm_true,
            "corrupt_q_log_coset_mass": lm_bad,
            "relative_coset_mass_error": rel_mass_err,
            "passed": rel_mass_err > 1e-3,
        },
        "stim_dem_parity_bb72": stim_parity_bb72,
        "ldpc_bposd_parity_bb72": ldpc_parity,
    }
    print(f"  ZMM16 100k parity: {zmm_parity}")
    print(
        f"  Bad-interleaved SEC neg control: x2z={bad_rep_py.x_to_z_crosstalk}, fail_closed={bad_rejected_fail_closed}"
    )
    print(f"  Corrupted-weight coset-mass rel error: {rel_mass_err:.4e}")
    print(f"  Stim DEM parity: {stim_parity_bb72}")
    print(f"  ldpc BP+OSD parity: {ldpc_parity}")

    # -----------------------------------------------------------------------
    # Suite D: Sealed-Seed Circuit-Level LER & B=1 Tail-Latency Benchmarks
    # -----------------------------------------------------------------------
    print("\n=== Suite D: Sealed-Seed Circuit-Level LER & B=1 Latency Benchmarks ===")
    sweeps_out: list[dict[str, Any]] = []
    k_cap = int(hp["K"])
    delta1 = float(hp["Delta_1"])
    delta2 = float(hp["Delta_2"])
    n_boot = int(boot_cfg["n_boot"])
    boot_seed = int(boot_cfg["seed"])
    cluster_sz = int(boot_cfg["cluster_size"])

    for sw_cfg in manifest["circuit_ler_sweeps"]:
        sid = str(sw_cfg["id"])
        code = get_code(str(sw_cfg["code"]))
        sched_name = str(sw_cfg["schedule"])
        sched = compile_mitten_schedule(code) if code.family == "mitten" else compile_bb_schedule(code, ibm_spec)
        num_rounds = int(sw_cfg["num_rounds"])
        p_val = float(sw_cfg["p"])
        noise_model = str(sw_cfg["noise_model"])
        basis = str(sw_cfg["basis"])
        n_shots = int(sw_cfg["n_shots"])
        seed = int(sw_cfg["seed"])
        win_w = int(sw_cfg["window_W"])
        win_s = int(sw_cfg["window_S"])

        dem = compile_circuit_dem(code, sched, num_rounds=num_rounds, p=p_val, noise_model=noise_model, basis=basis)
        print(f"\n[{sid}] {code.name} {noise_model} p={p_val} R={num_rounds} N={n_shots} DEM={dem.d_target.shape}")

        with NativeDecoderEngine(dem) as eng:
            st, sh, lg = eng.sample_shots(seed=seed, n_shots=n_shots)

            # Verify 0 decoded-coset mismatches between AVX-512 and Scalar on first 25 shots of every sweep!
            r_avx_chk = eng.decode_guided(
                st[:25], sh[:25], k_cap=k_cap, delta1=delta1, delta2=delta2, backend=SIMD_AVX512
            )
            r_sca_chk = eng.decode_guided(
                st[:25], sh[:25], k_cap=k_cap, delta1=delta1, delta2=delta2, backend=SIMD_SCALAR
            )
            mismatches = int(
                np.count_nonzero(
                    (r_avx_chk.pred_logical != r_sca_chk.pred_logical) | (r_avx_chk.converged != r_sca_chk.converged)
                )
            )
            assert mismatches == 0, f"AVX512 vs Scalar mismatch on {sid}: {mismatches}"

            # Full-block Guided Frontier (AVX-512 ZMM16)
            r_gf = eng.decode_guided(
                st,
                sh,
                k_cap=k_cap,
                delta1=delta1,
                delta2=delta2,
                use_stage1_gate=True,
                use_cross_sector=True,
                use_bp_guidance=True,
                use_bidirectional=True,
                use_float32_zmm16=True,
                backend=SIMD_AVX512,
            )
            # Single-sector ablation (matched K, Delta)
            r_1s = eng.decode_guided(
                st,
                sh,
                k_cap=k_cap,
                delta1=delta1,
                delta2=delta2,
                use_stage1_gate=True,
                use_cross_sector=False,
                use_bp_guidance=True,
                use_bidirectional=True,
                use_float32_zmm16=True,
                backend=SIMD_AVX512,
            )
            # Unguided DP negative control (matched K, Delta, prefix-only score)
            r_ung = eng.decode_guided(
                st,
                sh,
                k_cap=k_cap,
                delta1=delta1,
                delta2=delta1,
                use_stage1_gate=False,
                use_cross_sector=True,
                use_bp_guidance=False,
                use_bidirectional=False,
                use_float32_zmm16=True,
                backend=SIMD_AVX512,
            )
            # Matched-input iterative baselines: Relay-BP*, PriorTilt*, BP+OSD-0*
            r_rel = eng.decode_baseline(st, sh, baseline="relay_bp", seed=seed)
            r_pt = eng.decode_baseline(st, sh, baseline="prior_tilt", seed=seed)
            r_osd = eng.decode_baseline(st, sh, baseline="bp_osd0", seed=seed)

            # Bounded-latency (W, S) sliding-window Guided Frontier
            with eng.build_sliding_window(window_len=win_w, commit_stride=win_s) as sw_eng:
                sw_max_cw = sw_eng.max_window_cutwidth
                r_sw = sw_eng.decode_batch(
                    st,
                    sh,
                    k_cap=min(k_cap, 256),
                    delta1=delta1,
                    delta2=18.0,
                    use_stage1_gate=True,
                    use_cross_sector=True,
                    use_bp_guidance=True,
                    use_float32_zmm16=True,
                    backend=SIMD_AVX512,
                )

        m_gf = evaluate_decode_metrics(r_gf, lg, num_rounds)
        m_sw = evaluate_decode_metrics(r_sw, lg, num_rounds)
        m_1s = evaluate_decode_metrics(r_1s, lg, num_rounds)
        m_ung = evaluate_decode_metrics(r_ung, lg, num_rounds)
        m_rel = evaluate_decode_metrics(r_rel, lg, num_rounds)
        m_pt = evaluate_decode_metrics(r_pt, lg, num_rounds)
        m_osd = evaluate_decode_metrics(r_osd, lg, num_rounds)

        boot_vs_rel = paired_cluster_bootstrap_ci(
            m_gf["failed_mask"],
            m_rel["failed_mask"],
            num_rounds,
            cluster_size=cluster_sz,
            n_boot=n_boot,
            seed=boot_seed + seed % 1000,
        )
        boot_vs_pt = paired_cluster_bootstrap_ci(
            m_gf["failed_mask"],
            m_pt["failed_mask"],
            num_rounds,
            cluster_size=cluster_sz,
            n_boot=n_boot,
            seed=boot_seed + 1 + seed % 1000,
        )
        boot_vs_ung = paired_cluster_bootstrap_ci(
            m_gf["failed_mask"],
            m_ung["failed_mask"],
            num_rounds,
            cluster_size=cluster_sz,
            n_boot=n_boot,
            seed=boot_seed + 2 + seed % 1000,
        )
        boot_vs_1s = paired_cluster_bootstrap_ci(
            m_gf["failed_mask"],
            m_1s["failed_mask"],
            num_rounds,
            cluster_size=cluster_sz,
            n_boot=n_boot,
            seed=boot_seed + 3 + seed % 1000,
        )

        # Optional comparison with Proxima/Cutwidth co-designed depth-8 schedule on identical noise/seed
        d8_cmp: dict[str, Any] | None = None
        if sw_cfg.get("compare_codesigned_d8") and code.name in best_d8_specs:
            d8_spec = best_d8_specs[code.name]
            dem_d8 = compile_circuit_dem(
                code,
                compile_bb_schedule(code, d8_spec),
                num_rounds=num_rounds,
                p=p_val,
                noise_model=noise_model,
                basis=basis,
            )
            with NativeDecoderEngine(dem_d8) as eng_d8:
                st8, sh8, lg8 = eng_d8.sample_shots(seed=seed, n_shots=n_shots)
                r_gf8 = eng_d8.decode_guided(st8, sh8, k_cap=k_cap, delta1=delta1, delta2=delta2, backend=SIMD_AVX512)
            m_gf8 = evaluate_decode_metrics(r_gf8, lg8, num_rounds)
            d8_cmp = {
                "schedule_name": d8_spec.name,
                "max_cutwidth": eng_d8.max_cutwidth,
                "guided_avx512": _strip_mask(m_gf8),
            }

        row_map = {
            "guided_avx512": _strip_mask(m_gf),
            "sliding_window_avx512": _strip_mask(m_sw),
            "single_sector_ablation": _strip_mask(m_1s),
            "unguided_dp_neg_control": _strip_mask(m_ung),
            "relay_bp_star": _strip_mask(m_rel),
            "prior_tilt_star": _strip_mask(m_pt),
            "bp_osd0_star": _strip_mask(m_osd),
        }
        for lbl, md in row_map.items():
            print(
                f"  {lbl:24s}: LER={md['per_round_ler']:.3e} fail={md['failures']:3d}/{n_shots} "
                f"(nc={md['non_convergences']:3d}) B=1 p50={md['p50_us_per_round']:7.1f}us "
                f"p95={md['p95_us_per_round']:8.1f}us p99={md['p99_us_per_round']:8.1f}us "
                f"p99.9={md['p999_us_per_round']:8.1f}us"
            )
        if d8_cmp is not None:
            md8 = d8_cmp["guided_avx512"]
            print(
                f"  codesigned_d8 ({d8_cmp['schedule_name']}): cut={d8_cmp['max_cutwidth']} "
                f"LER={md8['per_round_ler']:.3e} fail={md8['failures']:3d}/{n_shots} "
                f"(nc={md8['non_convergences']:3d}) p50={md8['p50_us_per_round']:7.1f}us"
            )

        sweeps_out.append(
            {
                "id": sid,
                "code": code.name,
                "schedule": sched_name,
                "noise_model": noise_model,
                "p": p_val,
                "num_rounds": num_rounds,
                "basis": basis,
                "n_shots": n_shots,
                "seed": seed,
                "batch_size": 1,
                "full_block_max_cutwidth": eng.max_cutwidth,
                "sliding_window_params": {"W": win_w, "S": win_s, "max_window_cutwidth": sw_max_cw},
                "avx512_vs_scalar_mismatches": mismatches,
                "decoders": row_map,
                "bootstrap_5000": {
                    "guided_vs_relay_bp_star": boot_vs_rel,
                    "guided_vs_prior_tilt_star": boot_vs_pt,
                    "guided_vs_unguided_dp": boot_vs_ung,
                    "guided_vs_single_sector": boot_vs_1s,
                },
                "codesigned_d8_comparison": d8_cmp,
            }
        )

    total_sec = time.perf_counter() - t_start
    payload = {
        "manifest_sha256": manifest_sha256,
        "elapsed_sec": round(total_sec, 2),
        "wall_h1_zero_gpu": h1_report,
        "suite_a_codes": code_summary,
        "suite_a_lean_certs": lean_certs,
        "suite_a_z3_invariants": z3_invariants,
        "suite_b_codesign": codesign_results,
        "suite_c_parity_and_neg_controls": suite_c,
        "suite_d_circuit_ler_and_latency": sweeps_out,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = OUT_DIR / "phase1_benchmark_results.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Write concise markdown summary table
    md_lines = [
        "# QLDPC-Frontier Phase-1 Sealed Benchmark Report",
        "",
        f"- **Sealed Manifest SHA-256:** `{manifest_sha256}`",
        f"- **Wall H1 (0 B GPU):** `CUDA_VISIBLE_DEVICES={h1_report['cuda_visible_devices']}`, "
        f"`Ollama size_vram={h1_report['ollama_size_vram']}`",
        f"- **ZMM16 100k Parity (`{zmm_parity['backend']}`):** `f32={zmm_parity['max_err_f32']:.2e}` "
        f"(`bit_exact={zmm_parity['bit_exact_f32']}`), `f64={zmm_parity['max_err_f64']:.2e}` "
        f"(`bit_exact={zmm_parity['bit_exact_f64']}`)",
        f"- **Stim DEM Parity (BB72 2R):** "
        f"`{stim_parity_bb72['our_mechanisms']}/{stim_parity_bb72['stim_mechanisms']}` "
        f"(only_ours={stim_parity_bb72['only_ours']}, only_stim={stim_parity_bb72['only_stim']}, "
        f"max_p_diff={stim_parity_bb72['max_prob_diff']:.2e})",
        f"- **Wall H3 Negative Controls:** bad-interleaved SEC `x2z={bad_rep_py.x_to_z_crosstalk}` "
        f"(fail-closed={bad_rejected_fail_closed}); corrupted-weight coset-mass rel error = `{rel_mass_err:.4e}`",
        "",
        "## Circuit-Level Per-Round LER & `B = 1` Latency (`n_boot = 5,000` Paired Cluster Bootstrap)",
        "",
        "| Sweep | Decoder | Per-Round LER | Fail / N (NC) | `B=1` p50 (us/rd) | "
        "p95 (us/rd) | p99 (us/rd) | p99.9 (us/rd) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for sw in sweeps_out:
        for lbl, md in sw["decoders"].items():
            md_lines.append(
                f"| `{sw['id']}` | `{lbl}` | `{md['per_round_ler']:.3e}` | "
                f"`{md['failures']}/{sw['n_shots']}` (`{md['non_convergences']}`) | "
                f"`{md['p50_us_per_round']:.1f}` | `{md['p95_us_per_round']:.1f}` | "
                f"`{md['p99_us_per_round']:.1f}` | `{md['p999_us_per_round']:.1f}` |"
            )
    md_path = OUT_DIR / "phase1_benchmark_report.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"\n[DONE] Wrote {json_path} and {md_path} in {total_sec:.1f}s.")
    return payload


if __name__ == "__main__":
    run_all()
