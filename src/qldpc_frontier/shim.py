"""Ergonomic drop-in API for QLDPC-Frontier verification, co-design, Lean certification, and decoding."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from qldpc_frontier.bb_codes import (
    ALL_CODE_NAMES,
    best_deadline_cutwidth_order,
    get_code,
)
from qldpc_frontier.decoder_bridge import (
    SIMD_NAMES,
    SIMD_SCALAR,
    NativeDecoderEngine,
    evaluate_decode_metrics,
    get_native_lib,
)
from qldpc_frontier.exact_distance import solve_distance_highs
from qldpc_frontier.lean_emitter import (
    LeanCertificateAudit,
    emit_bb_certificate,
    emit_mitten_certificate,
    write_and_verify_lean_certificate,
)
from qldpc_frontier.sec_codesign import (
    CodesignResult,
    MonomialBBSchedule,
    SECCrosstalkError,
    bad_interleaved_sec_schedule,
    codesign_bb_schedule,
    compile_bb_schedule,
    compile_circuit_dem,
    compile_mitten_schedule,
    ibm_depth7_schedule,
    verify_sec_schedule,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_LEAN_DIR = REPO_ROOT / "lean"


@dataclass(frozen=True)
class VerificationSummary:
    """Combined Python + C++20 Heisenberg SEC verification and frontier-cutwidth summary."""

    code_name: str
    n: int
    k: int
    expected_d: int
    schedule_name: str
    depth: int
    sec_valid: bool
    per_tick_collisions: int
    x_to_z_crosstalk: int
    z_to_x_crosstalk: int
    cpp_valid: bool
    deadline_max_cutwidth: int
    deadline_mean_cutwidth: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DecodeSummary:
    """Matched-shot C++20 Guided-Frontier vs BP+OSD0 summary with SIMD parity check."""

    code_name: str
    schedule_name: str
    noise_model: str
    p: float
    num_rounds: int
    n_shots: int
    backend: str
    guided_ler: float
    guided_fails: int
    guided_non_converged: int
    guided_p50_us_per_round: float
    bposd0_ler: float
    bposd0_fails: int
    bposd0_p50_us_per_round: float
    simd_parity_zero_mismatches: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _resolve_bb_schedule(schedule: str | MonomialBBSchedule) -> MonomialBBSchedule:
    if isinstance(schedule, MonomialBBSchedule):
        return schedule
    key = schedule.strip().lower()
    if key in ("ibm_depth7", "ibm_depth7_ref", "ibm"):
        return ibm_depth7_schedule()
    if key in ("bad_interleaved", "bad_interleaved_neg_control", "bad"):
        return bad_interleaved_sec_schedule()
    raise ValueError(
        f"Unknown BB schedule {schedule!r}; expected 'ibm_depth7', 'bad_interleaved', or MonomialBBSchedule"
    )


def verify_code_and_schedule(
    code_name: str = "BB72",
    schedule: str | MonomialBBSchedule = "ibm_depth7",
    *,
    fail_closed: bool = True,
) -> VerificationSummary:
    """Verify CSS algebraic invariants and exact Heisenberg SEC commutation in Python & C++20."""
    code = get_code(code_name)
    inv = code.verify_invariants()
    if not inv["valid"]:
        raise ValueError(f"Code {code_name} failed CSS invariants: {inv}")

    if code.family == "mitten":
        sched = compile_mitten_schedule(code)
    else:
        spec = _resolve_bb_schedule(schedule)
        sched = compile_bb_schedule(code, spec)

    py_rep = verify_sec_schedule(code, sched)
    lib = get_native_lib()
    cpp_rep = lib.verify_sec_schedule_cpp(code, sched)
    dl = best_deadline_cutwidth_order(code.hz, n_starts=4)

    summary = VerificationSummary(
        code_name=code.name,
        n=code.n,
        k=code.k,
        expected_d=code.expected_d,
        schedule_name=sched.name,
        depth=sched.depth,
        sec_valid=bool(py_rep.valid),
        per_tick_collisions=int(py_rep.per_tick_collisions),
        x_to_z_crosstalk=int(py_rep.x_to_z_crosstalk),
        z_to_x_crosstalk=int(py_rep.z_to_x_crosstalk),
        cpp_valid=bool(cpp_rep["valid"]),
        deadline_max_cutwidth=int(dl.max_width),
        deadline_mean_cutwidth=float(dl.mean_width),
    )
    if fail_closed and (not summary.sec_valid or not summary.cpp_valid):
        raise SECCrosstalkError(
            f"SEC schedule {sched.name!r} for {code.name} failed Heisenberg verification "
            f"(collisions={summary.per_tick_collisions}, x2z={summary.x_to_z_crosstalk}, "
            f"z2x={summary.z_to_x_crosstalk})"
        )
    return summary


def codesign_schedule(
    code_name: str = "BB72",
    *,
    max_candidates_per_depth: int = 4,
    dem_rounds: int = 2,
    p: float = 0.003,
    hook_time_limit_sec: float = 0.8,
) -> CodesignResult:
    """Run Proxima/Cutwidth depth-7 vs depth-8 SEC schedule co-design on a BB code."""
    code = get_code(code_name)
    return codesign_bb_schedule(
        code,
        max_candidates_per_depth=max_candidates_per_depth,
        dem_rounds=dem_rounds,
        p=p,
        hook_time_limit_sec=hook_time_limit_sec,
    )


def certify_code_to_lean(
    code_name: str = "BB72",
    out_dir: str | Path = "lean/certs",
    *,
    schedule: str | MonomialBBSchedule = "ibm_depth7",
    include_witness: bool = False,
    lean_dir: str | Path | None = None,
) -> LeanCertificateAudit:
    """Emit and kernel-verify a standalone Pure-Init Lean 4.37.0 code/schedule certificate."""
    code = get_code(code_name)
    out_root = Path(out_dir)
    lean_root = Path(lean_dir) if lean_dir is not None else DEFAULT_LEAN_DIR

    witness_vec = None
    if include_witness:
        dist_res = solve_distance_highs(code.hz, code.lz, time_limit_sec=10.0)
        if dist_res.witness is None:
            raise RuntimeError(f"HiGHS did not produce a logical witness for {code.name}")
        witness_vec = dist_res.witness

    if code.family == "mitten":
        src = emit_mitten_certificate(
            code,
            witness_d_mat=code.hz if witness_vec is not None else None,
            witness_l_mat=code.lz if witness_vec is not None else None,
            witness_vec=witness_vec,
        )
        out_path = out_root / f"Cert_{code.name}.lean"
    else:
        spec = _resolve_bb_schedule(schedule)
        src = emit_bb_certificate(
            code,
            spec,
            witness_d_mat=code.hz if witness_vec is not None else None,
            witness_l_mat=code.lz if witness_vec is not None else None,
            witness_vec=witness_vec,
        )
        out_path = out_root / f"Cert_{code.name}_{spec.name}.lean"

    audit = write_and_verify_lean_certificate(src, out_path, lean_root)
    if not audit.passed:
        raise RuntimeError(
            f"Lean 4.37.0 certificate verification failed for {out_path}:\n"
            f"STDOUT:\n{audit.stdout}\nSTDERR:\n{audit.stderr}"
        )
    return audit


def decode_syndrome_shots(
    code_name: str = "BB72",
    *,
    schedule: str | MonomialBBSchedule = "ibm_depth7",
    noise_model: str = "depolarizing",
    p: float = 0.005,
    num_rounds: int = 3,
    n_shots: int = 32,
    seed: int = 2026,
    k_cap: int = 128,
) -> DecodeSummary:
    """Sample circuit-level shots and decode with C++20 Guided-Frontier + Scalar parity + BP+OSD0."""
    code = get_code(code_name)
    if code.family == "mitten":
        sched = compile_mitten_schedule(code)
    else:
        sched = compile_bb_schedule(code, _resolve_bb_schedule(schedule))
    dem = compile_circuit_dem(code, sched, num_rounds=num_rounds, p=p, noise_model=noise_model, basis="Z")

    lib = get_native_lib()
    best_backend = int(lib.detect_simd_backend())
    backend_name = SIMD_NAMES.get(best_backend, "Scalar")

    with NativeDecoderEngine(dem) as eng:
        st, sh, lg = eng.sample_shots(seed=seed, n_shots=n_shots)
        r_best = eng.decode_guided(
            st,
            sh,
            k_cap=k_cap,
            delta1=13.0,
            delta2=18.0,
            use_stage1_gate=False,
            backend=best_backend,
        )
        r_scalar = eng.decode_guided(
            st,
            sh,
            k_cap=k_cap,
            delta1=13.0,
            delta2=18.0,
            use_stage1_gate=False,
            backend=SIMD_SCALAR,
        )
        r_osd = eng.decode_baseline(st, sh, baseline="bp_osd0", seed=seed)

    parity_ok = bool(
        np.array_equal(r_best.pred_logical, r_scalar.pred_logical)
        and np.array_equal(r_best.converged, r_scalar.converged)
    )
    m_guided = evaluate_decode_metrics(r_best, lg, num_rounds=num_rounds)
    m_osd = evaluate_decode_metrics(r_osd, lg, num_rounds=num_rounds)

    return DecodeSummary(
        code_name=code.name,
        schedule_name=sched.name,
        noise_model=noise_model,
        p=float(p),
        num_rounds=int(num_rounds),
        n_shots=int(n_shots),
        backend=backend_name,
        guided_ler=float(m_guided["per_round_ler"]),
        guided_fails=int(m_guided["failures"]),
        guided_non_converged=int(m_guided["non_convergences"]),
        guided_p50_us_per_round=float(m_guided["p50_us_per_round"]),
        bposd0_ler=float(m_osd["per_round_ler"]),
        bposd0_fails=int(m_osd["failures"]),
        bposd0_p50_us_per_round=float(m_osd["p50_us_per_round"]),
        simd_parity_zero_mismatches=parity_ok,
    )


__all__ = [
    "ALL_CODE_NAMES",
    "DecodeSummary",
    "SECCrosstalkError",
    "VerificationSummary",
    "certify_code_to_lean",
    "codesign_schedule",
    "decode_syndrome_shots",
    "verify_code_and_schedule",
]
