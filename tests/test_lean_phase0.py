"""Phase-0 Lean 4.37.0 pure Init-only proof tower & 8/8 negative-control verification suite."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
LEAN_DIR = REPO_ROOT / "lean"
NEG_DIR = LEAN_DIR / "neg"

POSITIVE_MODULES = [
    "BivariateCSS",
    "PauliTableauSEC",
    "GuidedFrontierDP",
    "SlidingWindowAndProximity",
    "VerifyAxioms",
]

EXPECTED_NEG_FILES = [
    "neg_t1_noncommuting_css.lean",
    "neg_t1_bad_symplectic_pair.lean",
    "neg_t2_odd_overlap_crosstalk.lean",
    "neg_t2_weight8_hook_exceeds3.lean",
    "neg_t3_nonbijective_lane_map.lean",
    "neg_t3_corrupted_weight_breaks_coset.lean",
    "neg_t4_nonzero_syndrome_not_logical.lean",
    "neg_t4_missing_window_shift.lean",
]

FORBIDDEN_TOKENS = ("sorry", "native_decide", "Lean.ofReduceBool", "Lean.trustCompiler", "import Mathlib", "axiom ")
ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}


def _run_lake_lean(rel_path: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["lake", "env", "lean", "-D", "warningAsError=true", "-D", "warn.sorry=true", rel_path],
        cwd=LEAN_DIR,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )


def test_lake_build_positive_tower() -> None:
    proc = subprocess.run(
        ["lake", "build"],
        cwd=LEAN_DIR,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc.returncode == 0, f"lake build failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_positive_sources_pure_init_no_forbidden_tokens() -> None:
    for mod in POSITIVE_MODULES:
        src = (LEAN_DIR / f"{mod}.lean").read_text(encoding="utf-8")
        # Strip block and line comments before checking forbidden tokens
        stripped = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
        stripped = re.sub(r"--[^\n]*", "", stripped)
        for tok in FORBIDDEN_TOKENS:
            assert tok not in stripped, f"Forbidden token {tok!r} found in {mod}.lean"


def test_verify_axioms_strict_zero_forbidden() -> None:
    proc = _run_lake_lean("VerifyAxioms.lean")
    assert proc.returncode == 0, f"VerifyAxioms.lean failed:\n{proc.stdout}\n{proc.stderr}"
    # Rejoin multi-line wrapped `#print axioms` records starting with `'QLDPCFrontier.`
    records: list[str] = []
    for raw in proc.stdout.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("'"):
            records.append(line)
        elif records:
            records[-1] += " " + line
    assert len(records) == 17, f"Expected 17 #print axioms records, got {len(records)}:\n{proc.stdout}"
    for rec in records:
        if "does not depend on any axioms" in rec:
            continue
        m = re.search(r"depends on axioms:\s*\[([^\]]+)\]", rec)
        assert m, f"Unexpected axiom record: {rec}"
        used = {a.strip() for a in m.group(1).split(",") if a.strip()}
        disallowed = used - ALLOWED_AXIOMS
        assert not disallowed, f"Disallowed axioms {disallowed} in record: {rec}"


def test_all_eight_negative_controls_fail_elaboration() -> None:
    for fname in EXPECTED_NEG_FILES:
        fpath = NEG_DIR / fname
        assert fpath.is_file(), f"Missing negative control {fpath}"
        proc = _run_lake_lean(f"neg/{fname}")
        combined = proc.stdout + "\n" + proc.stderr
        assert proc.returncode == 1, f"{fname} expected rc=1, got {proc.returncode}:\n{combined}"
        # Must fail due to elaboration/tactic proof failure, NOT missing import or syntax crash
        assert "unknown module prefix" not in combined, f"Import error in {fname}:\n{combined}"
        assert "expected token" not in combined, f"Syntax error in {fname}:\n{combined}"
        assert any(
            k in combined
            for k in (
                "proved that the proposition",
                "evaluated to `false`",
                "omega could not prove",
                "type mismatch",
                "failed to synthesize",
                "unsolved goals",
                "tactic 'decide' failed",
            )
        ), f"{fname} did not show expected elaboration failure:\n{combined}"
