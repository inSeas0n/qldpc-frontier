# QLDPC-Frontier Agent Invariants

- **Strict `0 B` GPU Wall (`H1`):** Run all C++20, Z3/HiGHS/CP-SAT, Stim/`ldpc`, Python, and Lean 4.37.0 checks strictly on CPU (`CUDA_VISIBLE_DEVICES="-1"`).
- **Zero-TCB Pure-`Init` Lean 4.37.0 (`H2`):** Every `.lean` module and emitted certificate in `lean/certs/` compiles standalone under `lake env lean -D warningAsError=true -D warn.sorry=true` with `0` Mathlib, `0` `sorryAx`, `0` `native_decide`, `0` `grind`; `#print axioms` stays within `{propext, Classical.choice, Quot.sound}` or empty.
- **Fail-Closed SEC & Accounting Integrity (`H3`):** Never emit a DEM or Lean certificate for a schedule with non-zero X/Z ancilla crosstalk (`SECCrosstalkError`); count every decoder non-convergence strictly as a logical failure in per-round LER `1 - (1 - P)^(1/R)`.
- **Bit-Exact Zero-FMA Native SIMD (`H4`):** Compile `cpp/qldpc_frontier_capi.cpp` with `-ffp-contract=off` (GCC/Clang) or `/fp:precise` (MSVC), preserving `0.00e+00` bit-exact `f32`/`f64` ZMM16 parity and `0` AVX-512/Scalar decoded-coset mismatches.
- **Verify:** `lake -d lean build`, `uv run --no-sync ruff check src tests bench`, `uv run --no-sync ty check src tests bench`, `uv run --no-sync python -m pytest -v`.
