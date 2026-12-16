<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/hero-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/hero-light.svg">
    <img alt="QLDPC-Frontier v1.0.0: Proof-Carrying qLDPC Compiler and AVX-512 ZMM16 Decoder" src="assets/hero-light.svg" width="100%">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/inSeas0n/qldpc-frontier/releases/tag/v1.0.0"><img src="https://img.shields.io/github/v/release/inSeas0n/qldpc-frontier?style=flat-square&color=1a73e8&label=Release" alt="Release v1.0.0"></a>
  <a href="https://doi.org/10.5281/zenodo.25275054"><img src="https://img.shields.io/badge/v1.0.0_DOI-10.5281%2Fzenodo.25275054-1a73e8?style=flat-square" alt="v1.0.0 DOI"></a>
  <a href="https://github.com/inSeas0n/qldpc-frontier/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/inSeas0n/qldpc-frontier/ci.yml?branch=main&style=flat-square&label=CI" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT_%2F_CC0--1.0-188038?style=flat-square" alt="Licenses: MIT and CC0-1.0"></a>
  <a href="https://jordanendres.com/systems"><img src="https://img.shields.io/badge/Hub-jordanendres.com-7472fe?style=flat-square" alt="Systems Hub"></a>
  <a href="llms.txt"><img src="https://img.shields.io/badge/Agent_Index-llms.txt-0f9d58?style=flat-square" alt="Agent Index"></a>
</p>

<!-- fleet:constellation:start -->
> **[@inSeas0n Research Constellation](https://github.com/inSeas0n)** · [Pillar III · Formal Verification & Silicon](https://jordanendres.com/systems) · Related: [`kernelguard-frontier`](https://github.com/inSeas0n/kernelguard-frontier) · [`bpfcert-frontier`](https://github.com/inSeas0n/bpfcert-frontier) · [`safebarrier-av`](https://github.com/inSeas0n/safebarrier-av) · [`zklut-frontier`](https://github.com/inSeas0n/zklut-frontier) · [Agent Index](llms.txt) · [All Repos](https://github.com/inSeas0n/inSeas0n/blob/main/docs/CATALOG.md)
<!-- fleet:constellation:end -->

# QLDPC-Frontier (`v1.0.0`): Proof-Carrying Quantum LDPC Circuit-Distance Certification, SEC Co-Design & AVX-512 ZMM16 Decoder

**Pure-`Init` Lean 4.37.0 Proof Tower + `14` Emitted Code/Schedule Certificates + Proxima/Cutwidth SEC Co-Design + Header-Only `C++20 AVX-512` `ZMM16` Guided-Frontier & Sliding-Window Decoder (Strictly `0 B` GPU)**

Author: **Jordan D. Endres** (`Independent Researcher`, ORCID [0009-0007-1081-324X](https://orcid.org/0009-0007-1081-324X), [jordanendres.com](https://jordanendres.com)) · **Preprint:** [Technical Monograph PDF (`v1.0.0`)](https://github.com/inSeas0n/qldpc-frontier/releases/download/v1.0.0/qldpc-frontier-v1.0.0.pdf) ([LaTeX Source](paper/main.tex), CC-BY-4.0)

> **Affiliation Disclaimer:** This work is independent research by Jordan D. Endres and is not affiliated with, endorsed by, sponsored by, or officially connected to Google LLC, Google DeepMind, or Alphabet Inc. Any references to Gemini or Google products denote third-party tools used or evaluated; all trademarks belong to their respective owners.

---

## Why QLDPC-Frontier?

Fault-tolerant Bivariate Bicycle (`BB`) and non-abelian lifted-product (`Mitten`) quantum LDPC codes face four failure modes between algebraic design and circuit-level execution: (1) subtle X/Z syndrome-extraction-circuit (`SEC`) interleaving bugs can pass per-tick qubit-collision checks while silently cross-entangling every ancilla pair (`36/36` crosstalk), (2) hook errors and DEM cutwidth bottlenecks degrade effective circuit distance, (3) fast message-passing baselines (`Relay-BP`, `Prior-Tilt`, `BP+OSD0`) suffer non-convergence or elevated logical error rates under Y-biased/depolarizing circuit noise, and (4) floating-point FMA contractions break exact SIMD-to-scalar coset-mass parity.

**QLDPC-Frontier** addresses all four walls strictly on CPU (`0 B` GPU):
1. **Pure-`Init` Lean 4.37.0 Proof Tower + `14` Emitted Certificates (`lean/` + `lean/certs/`):** `17/17` audited `T1`–`T4` theorems (`0` Mathlib, `0` `sorryAx`, `0` `native_decide`, `0` `grind`), `8/8` failing negative controls (`rc = 1`), and `14/14` pre-emitted standalone Lean 4.37.0 certificates covering `BB72`, `BB90`, `BB108`, `Gross [[144,12,12]]`, `BB288 [[288,12,18]]` (IBM depth-7 & co-designed depth-8), and non-abelian `Mitten300 [[300,60,14]]` over `C_10 x S_3`.
2. **Exact Heisenberg Tableau Verifier & Proxima/Cutwidth SEC Co-Design (`src/qldpc_frontier/sec_codesign.py`, `exact_distance.py`):** Dual Python + C++20 Heisenberg verification (fail-closed on `36/36` bad-interleaved crosstalk), triple-solver exact distance agreement (`HiGHS`, `CP-SAT`, `Z3`), and `4,284/4,284` exact mechanism parity against `stim.Circuit.detector_error_model`.
3. **Header-Only `C++20 AVX-512` / `AVX2` / Scalar `ZMM16` Decoder (`include/qldpc_frontier/`):** Zero-FMA (`-ffp-contract=off` / `/fp:precise`) 16-lane XOR-convolution (`0.00e+00` bit-exact `f32`/`f64` parity across `100,000` steps), Guided-Frontier DP, Sliding-Window `(W, S)` decoding, and matched-input `Relay-BP` / `Prior-Tilt` / `BP+OSD0` baselines.
4. **Fail-Closed Drop-In API & `qldpc` CLI (`src/qldpc_frontier/shim.py`, `cli.py`):** 1-line code/SEC verification, Lean certificate emission, co-design, and live SIMD-parity decode benchmarks.

---

## 1-Line Drop-In Quickstart (CLI & Python Gate)

```bash
# Install CPU-only environment (include --extra bench for live stim & ldpc parity checks)
uv sync --extra dev --extra bench

# Re-verify all 14 promoted standalone Pure-Init Lean 4.37.0 code/schedule certs
uv run --no-sync qldpc verify-certs

# Verify Heisenberg SEC commutation (IBM depth-7 passes; bad_interleaved fails closed with 36/36 crosstalk)
uv run --no-sync qldpc verify-sec --code Gross --schedule ibm_depth7
uv run --no-sync qldpc verify-sec --code BB72 --schedule bad_interleaved

# Run live C++20 Guided-Frontier vs BP+OSD0 decode + AVX-512/Scalar zero-mismatch parity check
uv run --no-sync qldpc decode-demo --code BB72 --noise depolarizing --p 0.005 --shots 32

# Verify sealed Phase-1 manifest SHA-256 & print audit summary
uv run --no-sync qldpc audit-summary
```

```python
from qldpc_frontier import certify_code_to_lean, decode_syndrome_shots, verify_code_and_schedule

# 1. Fail-closed Python + C++20 Heisenberg SEC verification (raises SECCrosstalkError on crosstalk):
sec = verify_code_and_schedule("Gross", "ibm_depth7")
assert sec.sec_valid and sec.cpp_valid and sec.x_to_z_crosstalk == 0

# 2. Emit & kernel-verify a Pure-Init Lean 4.37.0 code + schedule + witness certificate:
cert = certify_code_to_lean("BB72", "out/tmp_certs", schedule="ibm_depth7", include_witness=True)
assert cert.passed and not cert.disallowed_axioms

# 3. Sample circuit-level shots and decode with SIMD-parity verification vs Scalar:
dec = decode_syndrome_shots("BB72", noise_model="depolarizing", p=0.005, num_rounds=3, n_shots=32)
assert dec.simd_parity_zero_mismatches
```

---

## Sealed Phase-0 & Phase-1 Verification Results (`0 B` GPU)

Pinned by LF manifest SHA-256 `837825a09c985a46e3754f7c24354e9fedf495d71111d3697c1a9b97228dcbe7` (`n_boot = 5,000` paired cluster bootstrap, `B = 1` per-shot decoding, non-convergences strictly counted as logical failures) in [`bench/sealed_manifest.json`](bench/sealed_manifest.json), [`bench/phase1_benchmark_results.json`](bench/phase1_benchmark_results.json), and [`bench/phase1_benchmark_report.md`](bench/phase1_benchmark_report.md):

| Verification Axis | Measured Outcome |
| :--- | :--- |
| **Phase-0 Lean 4.37.0 Tower (`T1`–`T4`)** | **`17 / 17`** Pure-`Init` theorems (`<= {propext, Classical.choice, Quot.sound}`, `0` Mathlib, `0` `sorryAx`) + **`8 / 8`** failing negative controls (`rc = 1`) |
| **Promoted Per-Code/Schedule Lean Certs** | **`14 / 14` PASS** in [`lean/certs/`](lean/certs/) (`BB72`, `BB90`, `BB108`, `Gross [[144,12,12]]`, `BB288 [[288,12,18]]` IBM-d7 & co-designed-d8, `Mitten300 [[300,60,14]]`) |
| **Triple-Solver Exact Distance + Z3** | `BB72` exact `d_X = 6` across **`HiGHS` (`503.8 ms`), `CP-SAT` (`669.8 ms`), `Z3` (`743.7 ms`)** · `4 / 4` Z3 algebraic & negative-control invariants verified |
| **Stim DEM & `ldpc` External Parity** | **`4,284 / 4,284`** exact BB72 2R DEM mechanism match vs `stim` (`only_ours = 0`, `only_stim = 0`, `max_prob_diff = 7.08e-06`) · `32 / 32` `ldpc` BP+OSD syndrome-valid parity |
| **AVX-512 `ZMM16` Parity & Red-Team** | **`0.00e+00`** `f32`/`f64` bit-exact parity across `100,000` steps (`0` AVX-512/Scalar coset mismatches) · Bad-interleaved SEC **`36 / 36`** crosstalk caught fail-closed · Corrupted-weight coset-mass relative error **`1.1234e+06`** caught |
| **Frontier Cutwidth Compression (`H_Z`)** | `Gross [[144,12,12]]`: natural `72` -> RCM `55` -> deadline **`42`** (fits single `uint64_t`) · `BB288`: `144` -> **`82`** · `Mitten300`: `120` -> **`86`** |

### Circuit-Level LER Highlights & Honest Accuracy-vs-Latency Pareto (`B = 1`)

| Sealed Sweep | `guided_avx512` Fail/N (NC) | `bp_osd0*` Fail/N (NC) | `relay_bp*` Fail/N (NC) | `guided_avx512` `p50` (us/rd) | `bp_osd0*` `p50` (us/rd) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `bb72_si1000_p2e3_r3` | **`1/300` (`0`)** | `1/300` (`0`) | `2/300` (`1`) | **`140.6`** | `154.3` |
| `bb72_depol_p5e3_r3` | **`2/300` (`0`)** | `5/300` (`0`) | `7/300` (`6`) | `21,009.7` | `527.7` |
| `bb72_ybias_p6e3_r3` | **`20/300` (`0`)** | `27/300` (`0`) | `34/300` (`25`) | `20,543.4` | `556.2` |
| `gross144_ybias_p5e3_r4` | **`0/160` (`0`)** | `1/160` (`0`) | `4/160` (`4`) | `111,034.2` | `3,042.9` |
| `bb288_ybias_p4e3_r4` | **`0/100` (`0`)** | `0/100` (`0`) | `7/100` (`7`) | `212,589.1` | `4,238.1` |
| `mitten300_depol_p2e3_r3` | **`3/60` (`1`)** | `4/60` (`0`) | `8/60` (`8`) | `386,124.6` | `15,475.2` |

> **Honest Trade-Off & Above-Threshold Scope Note:** On low-noise SI1000 (`bb72_si1000_p2e3_r3`), `guided_avx512` matches `bp_osd0*` accuracy (`1/300`) at lower `p50` latency (`140.6` vs `154.3 us/rd`). Under heavier depolarizing and Y-biased noise, `guided_avx512` consistently achieves the lowest LER (`0/160` on `gross144_ybias_p5e3_r4`, `2.5x` lower LER on `bb72_depol_p5e3_r3`, zero non-convergences on BB72/Gross/BB288) while spending `20–386 ms/rd` on high-accuracy coset frontier DP compared to `0.5–15.5 ms/rd` for heuristic `bp_osd0*`. On `mitten300_ybias_p3e3_r3` (`p = 0.003`), every tested decoder sits above threshold (`56/60`–`60/60` fails; see [`bench/phase1_benchmark_report.md`](bench/phase1_benchmark_report.md) for all `10` full sweeps and `p95`/`p99`/`p99.9` tails).

---

## Reproduce Everything (`0 B` GPU)

```bash
export CUDA_VISIBLE_DEVICES=-1
sha256sum -c SHA256SUMS.txt
lake -d lean build
lake -d lean env lean -D warningAsError=true -D warn.sorry=true lean/VerifyAxioms.lean
uv sync --extra dev --extra bench
uv run --no-sync ruff check src tests bench
uv run --no-sync ty check src tests bench
uv run --no-sync python -m pytest -v
```

---

## License, AI Disclosure & Citation

- **Hybrid Licensing:** Code (`src/`, `include/`, `cpp/`, `bench/*.py`, `tests/`) is licensed under the **[MIT License](LICENSE)**; formal Lean 4.37.0 proofs, emitted certificates (`lean/`), and sealed benchmark data (`bench/*.json`, `bench/*.md`) are dedicated to the public domain under **[CC0 1.0 Universal](LICENSE-DATA-CC0)**; the technical monograph preprint (`paper/`) is licensed under **[CC BY 4.0](LICENSE-DOCS-CC-BY-4.0)**.
- **AI Assistance Disclosure:** Author Jordan D. Endres used **Gemini 4 Neon xHigh** for drafting, refactoring, and verification automation; all theorems, certificates, C++20 kernels, and sealed benchmark numbers were independently machine-checked via Lean 4.37.0, Z3, HiGHS, CP-SAT, Stim, and pytest.
- **Preprint & Citation:** Download the 10-page arXiv-ready [Technical Monograph PDF (`v1.0.0`)](https://github.com/inSeas0n/qldpc-frontier/releases/download/v1.0.0/qldpc-frontier-v1.0.0.pdf) (source: [`paper/main.tex`](paper/main.tex)). See [`CITATION.cff`](CITATION.cff) and [`codemeta.json`](codemeta.json).
