"""Drop-in Python shim, CLI, promoted Lean 4.37.0 certificate, and manifest integrity tests."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

from qldpc_frontier import (
    SECCrosstalkError,
    __version__,
    certify_code_to_lean,
    decode_syndrome_shots,
    verify_code_and_schedule,
)
from qldpc_frontier.cli import main as cli_main
from qldpc_frontier.lean_emitter import verify_existing_lean_certificate

REPO_ROOT = Path(__file__).resolve().parent.parent
LEAN_DIR = REPO_ROOT / "lean"
CERTS_DIR = LEAN_DIR / "certs"


def test_version_and_shim_verify_sec_good_and_fail_closed() -> None:
    assert __version__ == "1.0.0"

    bb = verify_code_and_schedule("BB72", "ibm_depth7")
    assert bb.sec_valid and bb.cpp_valid
    assert bb.x_to_z_crosstalk == 0 and bb.per_tick_collisions == 0
    assert bb.deadline_max_cutwidth <= 24

    mit = verify_code_and_schedule("Mitten300")
    assert mit.sec_valid and mit.cpp_valid and mit.depth == 24

    with pytest.raises(SECCrosstalkError):
        verify_code_and_schedule("BB72", "bad_interleaved", fail_closed=True)

    bad = verify_code_and_schedule("BB72", "bad_interleaved", fail_closed=False)
    assert not bad.sec_valid and not bad.cpp_valid
    assert bad.x_to_z_crosstalk == 36


def test_shim_decode_syndrome_shots_simd_parity() -> None:
    summary = decode_syndrome_shots(
        "BB72",
        noise_model="depolarizing",
        p=0.005,
        num_rounds=3,
        n_shots=24,
        seed=2026,
        k_cap=128,
    )
    assert summary.simd_parity_zero_mismatches is True
    assert 0.0 <= summary.guided_ler <= 1.0
    assert 0.0 <= summary.bposd0_ler <= 1.0
    assert summary.guided_p50_us_per_round > 0.0


def test_shim_certify_code_to_lean(tmp_path: Path) -> None:
    aud = certify_code_to_lean("BB72", tmp_path, schedule="ibm_depth7", include_witness=True, lean_dir=LEAN_DIR)
    assert aud.passed
    assert aud.exit_code == 0
    assert not aud.forbidden_tokens_found
    assert not aud.disallowed_axioms
    assert len(aud.axiom_records) >= 10


def test_all_fourteen_promoted_lean_certs_verify() -> None:
    cert_files = sorted(CERTS_DIR.glob("*.lean"))
    assert len(cert_files) == 14, f"Expected 14 promoted certs, found {len(cert_files)}"
    max_sec = float(os.environ.get("QLDPC_LEAN_MAX_SECONDS", "15.0"))
    for cf in cert_files:
        aud = verify_existing_lean_certificate(cf, LEAN_DIR)
        assert aud.passed, f"Promoted cert failed {cf.name}:\n{aud.stdout}\n{aud.stderr}"
        assert aud.exit_code == 0
        assert not aud.forbidden_tokens_found
        assert not aud.disallowed_axioms
        assert aud.compile_sec < max_sec


def test_sealed_manifest_sha256_and_cli_commands(capsys: pytest.CaptureFixture[str]) -> None:
    manifest_bytes = (REPO_ROOT / "bench" / "sealed_manifest.json").read_bytes()
    assert b"\r\n" not in manifest_bytes
    digest = hashlib.sha256(manifest_bytes).hexdigest()

    results = json.loads((REPO_ROOT / "bench" / "phase1_benchmark_results.json").read_text(encoding="utf-8"))
    report = (REPO_ROOT / "bench" / "phase1_benchmark_report.md").read_text(encoding="utf-8")
    assert results["manifest_sha256"] == digest
    assert digest in report

    rc_audit = cli_main(["audit-summary"])
    out_audit = json.loads(capsys.readouterr().out)
    assert rc_audit == 0
    assert out_audit["manifest_sha256_matches_results"] is True
    assert out_audit["promoted_lean_certs"] == 14
    assert out_audit["z3_all_verified"] is True

    rc_good = cli_main(["verify-sec", "--code", "BB72", "--schedule", "ibm_depth7"])
    out_good = json.loads(capsys.readouterr().out)
    assert rc_good == 0 and out_good["sec_valid"] is True

    rc_bad = cli_main(["verify-sec", "--code", "BB72", "--schedule", "bad_interleaved"])
    out_bad = json.loads(capsys.readouterr().out)
    assert rc_bad == 1 and out_bad["x_to_z_crosstalk"] == 36

    rc_dec = cli_main(["decode-demo", "--code", "BB72", "--shots", "12", "--k-cap", "64"])
    out_dec = json.loads(capsys.readouterr().out)
    assert rc_dec == 0 and out_dec["simd_parity_zero_mismatches"] is True
