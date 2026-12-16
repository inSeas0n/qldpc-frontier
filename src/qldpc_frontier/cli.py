"""Command-line interface for QLDPC-Frontier (`qldpc`)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

from qldpc_frontier.bb_codes import ALL_CODE_NAMES
from qldpc_frontier.lean_emitter import verify_existing_lean_certificate
from qldpc_frontier.shim import (
    REPO_ROOT,
    SECCrosstalkError,
    codesign_schedule,
    decode_syndrome_shots,
    verify_code_and_schedule,
)


def _cmd_verify_certs(args: argparse.Namespace) -> int:
    lean_dir = Path(args.lean_dir).resolve()
    certs_dir = Path(args.certs_dir).resolve()
    cert_files = sorted(certs_dir.glob("*.lean"))
    if not cert_files:
        print(json.dumps({"error": f"No .lean certificates found in {certs_dir}"}))
        return 1

    max_sec = float(args.max_seconds)
    results: list[dict[str, Any]] = []
    all_ok = True
    for cf in cert_files:
        aud = verify_existing_lean_certificate(cf, lean_dir)
        within_budget = aud.compile_sec <= max_sec
        ok = aud.passed and within_budget
        if not ok:
            all_ok = False
        results.append(
            {
                "cert": cf.name,
                "passed": ok,
                "exit_code": aud.exit_code,
                "compile_sec": round(aud.compile_sec, 3),
                "axiom_records": len(aud.axiom_records),
                "disallowed_axioms": list(aud.disallowed_axioms),
                "forbidden_tokens": list(aud.forbidden_tokens_found),
            }
        )
    payload = {
        "certs_dir": str(certs_dir),
        "total": len(results),
        "passed": sum(1 for r in results if r["passed"]),
        "max_seconds_budget": max_sec,
        "all_passed": all_ok,
        "certificates": results,
    }
    print(json.dumps(payload, indent=2))
    return 0 if all_ok else 1


def _cmd_verify_sec(args: argparse.Namespace) -> int:
    try:
        summary = verify_code_and_schedule(
            code_name=args.code,
            schedule=args.schedule,
            fail_closed=False,
        )
    except (ValueError, SECCrosstalkError) as exc:
        print(json.dumps({"error": str(exc)}, indent=2))
        return 1
    print(json.dumps(summary.to_dict(), indent=2))
    return 0 if (summary.sec_valid and summary.cpp_valid) else 1


def _cmd_codesign(args: argparse.Namespace) -> int:
    res = codesign_schedule(
        code_name=args.code,
        max_candidates_per_depth=args.candidates,
        dem_rounds=args.rounds,
        p=args.p,
        hook_time_limit_sec=args.hook_timeout,
    )
    payload = {
        "code": res.code_name,
        "candidates_screened": res.candidates_screened,
        "elapsed_ms": round(res.elapsed_ms, 1),
        "ibm_depth7": {
            "name": res.ibm_depth7.spec.name,
            "depth": res.ibm_depth7.depth,
            "d_hook_x": res.ibm_depth7.d_hook_x,
            "d_hook_z": res.ibm_depth7.d_hook_z,
            "dem_max_cutwidth": res.ibm_depth7.dem_max_cutwidth,
            "dem_mean_cutwidth": round(res.ibm_depth7.dem_mean_cutwidth, 3),
        },
        "best_depth7": {
            "name": res.best_depth7.spec.name,
            "depth": res.best_depth7.depth,
            "d_hook_x": res.best_depth7.d_hook_x,
            "d_hook_z": res.best_depth7.d_hook_z,
            "dem_max_cutwidth": res.best_depth7.dem_max_cutwidth,
            "dem_mean_cutwidth": round(res.best_depth7.dem_mean_cutwidth, 3),
        },
        "best_depth8": {
            "name": res.best_depth8.spec.name,
            "depth": res.best_depth8.depth,
            "d_hook_x": res.best_depth8.d_hook_x,
            "d_hook_z": res.best_depth8.d_hook_z,
            "dem_max_cutwidth": res.best_depth8.dem_max_cutwidth,
            "dem_mean_cutwidth": round(res.best_depth8.dem_mean_cutwidth, 3),
        },
    }
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_decode_demo(args: argparse.Namespace) -> int:
    summary = decode_syndrome_shots(
        code_name=args.code,
        noise_model=args.noise,
        p=args.p,
        num_rounds=args.rounds,
        n_shots=args.shots,
        seed=args.seed,
        k_cap=args.k_cap,
    )
    print(json.dumps(summary.to_dict(), indent=2))
    return 0 if summary.simd_parity_zero_mismatches else 1


def _cmd_audit_summary(args: argparse.Namespace) -> int:
    root = Path(args.repo_root).resolve()
    manifest_path = root / "bench" / "sealed_manifest.json"
    results_path = root / "bench" / "phase1_benchmark_results.json"
    certs_dir = root / "lean" / "certs"

    manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    results = json.loads(results_path.read_text(encoding="utf-8"))
    recorded_sha = results.get("manifest_sha256", "")
    sha_match = manifest_sha == recorded_sha

    suite_c = results.get("suite_c_parity_and_neg_controls", {})
    z3_inv = results.get("suite_a_z3_invariants", {})
    cert_count = len(list(certs_dir.glob("*.lean"))) if certs_dir.is_dir() else 0

    summary = {
        "manifest_sha256": manifest_sha,
        "manifest_sha256_matches_results": sha_match,
        "wall_h1_zero_gpu": results.get("wall_h1_zero_gpu", {}),
        "codes_verified": list(results.get("suite_a_codes", {}).keys()),
        "promoted_lean_certs": cert_count,
        "z3_all_verified": bool(z3_inv.get("all_verified", False)),
        "zmm16_100k_parity": suite_c.get("zmm16_100k_parity", {}),
        "stim_dem_parity_bb72": suite_c.get("stim_dem_parity_bb72", {}),
        "bad_interleaved_sec_caught": bool(
            suite_c.get("bad_interleaved_sec_neg_control", {}).get("fail_closed_raised", False)
        ),
        "corrupted_weight_neg_control_passed": bool(
            suite_c.get("corrupted_weight_neg_control", {}).get("passed", False)
        ),
        "circuit_ler_sweeps": len(results.get("suite_d_circuit_ler_and_latency", [])),
    }
    print(json.dumps(summary, indent=2))
    return 0 if (sha_match and summary["z3_all_verified"] and cert_count == 14) else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="qldpc",
        description="QLDPC-Frontier: Proof-Carrying qLDPC Compiler & AVX-512 Guided-Frontier Decoder CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_vc = sub.add_parser("verify-certs", help="Compile and axiom-audit all promoted Lean 4.37.0 certificates")
    p_vc.add_argument("--lean-dir", default=str(REPO_ROOT / "lean"))
    p_vc.add_argument("--certs-dir", default=str(REPO_ROOT / "lean" / "certs"))
    p_vc.add_argument("--max-seconds", type=float, default=float(os.environ.get("QLDPC_LEAN_MAX_SECONDS", "15.0")))
    p_vc.set_defaults(func=_cmd_verify_certs)

    p_vs = sub.add_parser("verify-sec", help="Verify CSS code & Heisenberg SEC schedule in Python and C++20")
    p_vs.add_argument("--code", default="BB72", choices=list(ALL_CODE_NAMES))
    p_vs.add_argument("--schedule", default="ibm_depth7")
    p_vs.set_defaults(func=_cmd_verify_sec)

    p_cd = sub.add_parser("codesign", help="Run Proxima/Cutwidth depth-7 vs depth-8 SEC schedule co-design")
    p_cd.add_argument("--code", default="BB72", choices=["BB72", "BB90", "BB108", "Gross", "BB288"])
    p_cd.add_argument("--candidates", type=int, default=4)
    p_cd.add_argument("--rounds", type=int, default=2)
    p_cd.add_argument("--p", type=float, default=0.003)
    p_cd.add_argument("--hook-timeout", type=float, default=0.8)
    p_cd.set_defaults(func=_cmd_codesign)

    p_dd = sub.add_parser("decode-demo", help="Run live C++20 Guided-Frontier vs BP+OSD0 decode + SIMD parity check")
    p_dd.add_argument("--code", default="BB72", choices=list(ALL_CODE_NAMES))
    p_dd.add_argument("--noise", default="depolarizing", choices=["depolarizing", "si1000", "y_biased"])
    p_dd.add_argument("--p", type=float, default=0.005)
    p_dd.add_argument("--rounds", type=int, default=3)
    p_dd.add_argument("--shots", type=int, default=32)
    p_dd.add_argument("--seed", type=int, default=2026)
    p_dd.add_argument("--k-cap", type=int, default=128)
    p_dd.set_defaults(func=_cmd_decode_demo)

    p_as = sub.add_parser("audit-summary", help="Verify sealed manifest SHA-256 and print Phase-1 audit summary")
    p_as.add_argument("--repo-root", default=str(REPO_ROOT))
    p_as.set_defaults(func=_cmd_audit_summary)

    return parser


def main(argv: list[str] | None = None) -> int:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
