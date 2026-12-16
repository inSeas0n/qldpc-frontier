"""Exact Pauli-tableau SEC verifier, circuit DEM compiler, and Proxima/Cutwidth SEC co-designer.

Enforces Wall H3:
- Every SEC schedule MUST pass exact Heisenberg Pauli-tableau verification
  (per-tick qubit disjointness AND zero X/Z ancilla cross-entanglement) fail-closed
  before DEM compilation.
- Supports circuit-level uniform depolarizing, SI1000, and Y-biased (eta_Y = 9) noise models.
- Implements joint Proxima DEM-proximity + active-frontier cutwidth SEC schedule co-design
  over depth-7 and depth-8 uniform monomial BB schedules vs IBM's depth-7 reference.
"""

from __future__ import annotations

import itertools
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from qldpc_frontier.bb_codes import (
    CSSCode,
    best_deadline_cutwidth_order,
    compute_frontier_profile,
    get_bb_monomial_neighbors,
    partition_check_blocks,
)
from qldpc_frontier.exact_distance import (
    ProximityReport,
    compute_dem_proximity,
    solve_distance_highs,
)

U8Array = NDArray[np.uint8]
F64Array = NDArray[np.float64]
I32Array = NDArray[np.int32]


class SECCrosstalkError(ValueError):
    """Raised fail-closed when an SEC schedule has qubit collisions or X/Z ancilla crosstalk."""


@dataclass(frozen=True)
class MonomialBBSchedule:
    """Uniform monomial syndrome-extraction schedule for a Bivariate-Bicycle code."""

    name: str
    depth: int
    s_x: tuple[int | None, ...]
    s_z: tuple[int | None, ...]

    def tick_maps(self) -> tuple[dict[int, int], dict[int, int]]:
        """Return (t_x, t_z) mapping neighbor direction 0..5 -> tick index 0..depth-1."""
        t_x: dict[int, int] = {}
        t_z: dict[int, int] = {}
        for t, d in enumerate(self.s_x):
            if d is not None:
                t_x[d] = t
        for t, d in enumerate(self.s_z):
            if d is not None:
                t_z[d] = t
        return t_x, t_z

    def check_monomial_algebraic_validity(self) -> tuple[bool, str]:
        """Fast algebraic check of per-tick L/R disjointness and Lean T2c even-overlap rule."""
        if len(self.s_x) != self.depth or len(self.s_z) != self.depth:
            return False, "Schedule length does not match depth"
        t_x, t_z = self.tick_maps()
        if set(t_x.keys()) != {0, 1, 2, 3, 4, 5} or set(t_z.keys()) != {0, 1, 2, 3, 4, 5}:
            return False, "Schedule must cover each direction 0..5 exactly once per sector"
        for t in range(self.depth):
            dx, dz = self.s_x[t], self.s_z[t]
            if dx is not None and dz is not None:
                if (dx < 3) == (dz < 3):
                    return False, f"Per-tick L/R data collision at tick {t}: dx={dx}, dz={dz}"
        # Lean T2c: for all p in {0,1,2} (A_{p+1}) and q in {0,1,2} (B_{q+1}):
        # (t_X(A_p) < t_Z(B_q)) == (t_X(B_q) < t_Z(A_p))
        for p in range(3):
            for q in range(3):
                lhs = t_x[p] < t_z[q]
                rhs = t_x[q + 3] < t_z[p + 3]
                if lhs != rhs:
                    return False, f"Odd-overlap X/Z crosstalk on monomial pair (A{p + 1}, B{q + 1})"
        return True, "ok"


@dataclass(frozen=True)
class SECSchedule:
    """Explicit tick-by-tick CNOT schedule over qubits [0..n-1]=data, [n..n+mx-1]=X, [n+mx..]=Z."""

    name: str
    code_name: str
    n_data: int
    n_x_anc: int
    n_z_anc: int
    ticks: tuple[tuple[tuple[int, int], ...], ...]
    monomial_spec: MonomialBBSchedule | None = None

    @property
    def depth(self) -> int:
        return len(self.ticks)

    @property
    def n_qubits(self) -> int:
        return self.n_data + self.n_x_anc + self.n_z_anc


@dataclass(frozen=True)
class SECVerificationReport:
    """Exact Heisenberg Pauli-tableau verification report for an SEC schedule."""

    schedule_name: str
    valid: bool
    per_tick_collisions: int
    x_to_z_crosstalk: int
    z_to_x_crosstalk: int
    stabilizer_mismatch_x: int
    stabilizer_mismatch_z: int
    hook_x_patterns: U8Array
    hook_z_patterns: U8Array


@dataclass(frozen=True)
class CircuitDEM:
    """Compiled circuit-level Detector Error Model with exact correlated X/Z mechanisms."""

    code_name: str
    schedule_name: str
    noise_model: str
    p: float
    num_rounds: int
    basis: str
    # Correlated mechanism list (exact Pauli-Y linkage between X and Z sectors)
    mech_det_x: tuple[tuple[int, ...], ...]
    mech_det_z: tuple[tuple[int, ...], ...]
    mech_obs_x: tuple[int, ...]  # bitmask of X-logical flips (Z-basis memory observables = L_Z)
    mech_obs_z: tuple[int, ...]  # bitmask of Z-logical flips (X-basis memory observables = L_X)
    mech_probs: F64Array
    mech_rounds: I32Array
    # Target sector (A) and helper sector (B) projected matrices
    d_target: U8Array
    l_target: U8Array
    p_target: F64Array
    target_col_rounds: I32Array
    d_helper: U8Array
    p_helper: F64Array
    helper_col_rounds: I32Array
    # Exact mechanism -> (target_col, helper_col) maps (-1 if mechanism has empty support in sector)
    mech_to_target: I32Array
    mech_to_helper: I32Array
    # Metadata
    num_det_x: int
    num_det_z: int
    k_logical: int


# ---------------------------------------------------------------------------
# Canonical Schedules (IBM Depth-7, Bad-Interleaved Neg-Control, Mitten)
# ---------------------------------------------------------------------------


def ibm_depth7_schedule() -> MonomialBBSchedule:
    """Bravyi et al. (Nature 2024) canonical depth-7 BB syndrome extraction schedule."""
    return MonomialBBSchedule(
        name="ibm_depth7_ref",
        depth=7,
        s_x=(None, 1, 4, 3, 5, 0, 2),
        s_z=(3, 5, 0, 1, 2, 4, None),
    )


def bad_interleaved_sec_schedule() -> MonomialBBSchedule:
    """Negative-control schedule: 0 per-tick collisions, but violates T2c even-overlap rule."""
    # Swapping A1 (0) and A2 (1) in s_x preserves L/R slots identically to IBM depth-7
    # (zero per-tick collisions) while breaking (t_X(A_p) < t_Z(B_q)) == (t_X(B_q) < t_Z(A_p)).
    return MonomialBBSchedule(
        name="neg_bad_interleaved_depth7",
        depth=7,
        s_x=(None, 0, 4, 3, 5, 1, 2),
        s_z=(3, 5, 0, 1, 2, 4, None),
    )


def compile_bb_schedule(code: CSSCode, spec: MonomialBBSchedule) -> SECSchedule:
    """Expand a uniform monomial BB schedule into explicit per-tick CNOT gate lists."""
    if code.family != "bb" or code.bb_params is None:
        raise ValueError(f"Expected BB code, got {code.name}")
    nbs = get_bb_monomial_neighbors(code)
    n_data = code.n
    n2 = code.bb_params.n2
    ticks: list[tuple[tuple[int, int], ...]] = []
    for t in range(spec.depth):
        gates: list[tuple[int, int]] = []
        dx = spec.s_x[t]
        dz = spec.s_z[t]
        if dx is not None:
            for i in range(n2):
                anc_x = n_data + i
                data_q = nbs["X"][i][dx]
                gates.append((anc_x, data_q))
        if dz is not None:
            for i in range(n2):
                anc_z = n_data + n2 + i
                data_q = nbs["Z"][i][dz]
                gates.append((data_q, anc_z))
        ticks.append(tuple(gates))
    return SECSchedule(
        name=spec.name,
        code_name=code.name,
        n_data=n_data,
        n_x_anc=n2,
        n_z_anc=n2,
        ticks=tuple(ticks),
        monomial_spec=spec,
    )


def compile_mitten_schedule(code: CSSCode) -> SECSchedule:
    """Expand Mitten [[300,60,14]] hook-free 24-layer (12 X + 12 Z) SE cycle schedule."""
    if code.family != "mitten" or code.mitten_params is None:
        raise ValueError(f"Expected Mitten code, got {code.name}")
    mp = code.mitten_params
    order = mp.group_order
    mul = mp.mul_table
    inv = mp.inv_table
    n_data = code.n
    n_x = code.num_x_checks

    data_offsets = {"D1": 0, "D2": order, "D3": 2 * order, "D4": 3 * order, "D5": 4 * order}
    x_offsets = {"X0": 0, "X1": order}
    z_offsets = {"Z0": 0, "Z1": order}

    ticks: list[tuple[tuple[int, int], ...]] = []
    # 12 X-check layers: CNOT(anc_x, data)
    for layer in mp.x_layer_spec:
        gates: list[tuple[int, int]] = []
        for chk_blk, data_blk, act, g_idx in layer:
            c_off = x_offsets[chk_blk]
            d_off = data_offsets[data_blk]
            g_inv = int(inv[g_idx])
            for h in range(order):
                col_local = int(mul[g_inv, h]) if act == "L" else int(mul[h, g_idx])
                gates.append((n_data + c_off + h, d_off + col_local))
        ticks.append(tuple(gates))

    # 12 Z-check layers: CNOT(data, anc_z)
    for layer in mp.z_layer_spec:
        gates = []
        for chk_blk, data_blk, act, g_idx in layer:
            c_off = z_offsets[chk_blk]
            d_off = data_offsets[data_blk]
            g_inv = int(inv[g_idx])
            for h in range(order):
                col_local = int(mul[g_inv, h]) if act == "L" else int(mul[h, g_idx])
                gates.append((d_off + col_local, n_data + n_x + c_off + h))
        ticks.append(tuple(gates))

    return SECSchedule(
        name="mitten_hook_free_24",
        code_name=code.name,
        n_data=n_data,
        n_x_anc=n_x,
        n_z_anc=code.num_z_checks,
        ticks=tuple(ticks),
        monomial_spec=None,
    )


# ---------------------------------------------------------------------------
# Exact Heisenberg Pauli-Tableau SEC Verification (Wall H3)
# ---------------------------------------------------------------------------


def verify_sec_schedule(code: CSSCode, schedule: SECSchedule) -> SECVerificationReport:
    """Exact Heisenberg Pauli-tableau verification of qubit disjointness, crosstalk & hooks."""
    n_data = code.n
    n_x = code.num_x_checks
    n_z = code.num_z_checks
    n_q = schedule.n_qubits

    # 1. Per-tick qubit disjointness
    collisions = 0
    for tick in schedule.ticks:
        used: set[int] = set()
        for c, t in tick:
            if c == t or c in used or t in used:
                collisions += 1
            used.add(c)
            used.add(t)

    # 2. Vectorized exact Heisenberg propagation of all X-ancilla initial X_a and Z-ancilla Z_a
    # Under CNOT(c, t): X_c -> X_c X_t (so x_mat[:, t] ^= x_mat[:, c])
    #                   Z_t -> Z_c Z_t (so z_mat[:, c] ^= z_mat[:, t])
    x_tab = np.zeros((n_x, n_q), dtype=np.uint8)
    x_tab[np.arange(n_x), n_data + np.arange(n_x)] = 1

    z_tab = np.zeros((n_z, n_q), dtype=np.uint8)
    z_tab[np.arange(n_z), n_data + n_x + np.arange(n_z)] = 1

    for tick in schedule.ticks:
        if not tick:
            continue
        ctrls = np.fromiter((g[0] for g in tick), dtype=np.int32, count=len(tick))
        tgts = np.fromiter((g[1] for g in tick), dtype=np.int32, count=len(tick))
        x_tab[:, tgts] ^= x_tab[:, ctrls]
        z_tab[:, ctrls] ^= z_tab[:, tgts]

    # Check X-ancilla crosstalk onto Z-ancillas and other X-ancillas
    x_on_z_anc = x_tab[:, n_data + n_x :]
    x_to_z_crosstalk = int(np.count_nonzero(x_on_z_anc.any(axis=1)))
    x_on_x_anc = x_tab[:, n_data : n_data + n_x].copy()
    x_on_x_anc[np.arange(n_x), np.arange(n_x)] ^= 1
    x_self_mismatch = int(np.count_nonzero(x_on_x_anc.any(axis=1)))
    stab_mismatch_x = int(np.count_nonzero((x_tab[:, :n_data] != code.hx).any(axis=1))) + x_self_mismatch

    # Check Z-ancilla crosstalk onto X-ancillas and other Z-ancillas
    z_on_x_anc = z_tab[:, n_data : n_data + n_x]
    z_to_x_crosstalk = int(np.count_nonzero(z_on_x_anc.any(axis=1)))
    z_on_z_anc = z_tab[:, n_data + n_x :].copy()
    z_on_z_anc[np.arange(n_z), np.arange(n_z)] ^= 1
    z_self_mismatch = int(np.count_nonzero(z_on_z_anc.any(axis=1)))
    stab_mismatch_z = int(np.count_nonzero((z_tab[:, :n_data] != code.hz).any(axis=1))) + z_self_mismatch

    # 3. Extract all single-ancilla mid-cycle hook error patterns (weight >= 2 on data)
    # Propagate backward: an X fault on X-ancilla after tick tau spreads to all data qubits
    # coupled to that ancilla in ticks > tau.
    hook_x_set: set[bytes] = set()
    hook_z_set: set[bytes] = set()
    # Build suffix propagation of X-ancillas (for X hooks) and Z-ancillas (for Z hooks)
    x_after = np.zeros((n_x, n_data), dtype=np.uint8)
    z_after = np.zeros((n_z, n_data), dtype=np.uint8)
    for tick in reversed(schedule.ticks):
        for c, t in tick:
            if n_data <= c < n_data + n_x and t < n_data:
                x_after[c - n_data, t] ^= 1
            elif c < n_data and t >= n_data + n_x:
                z_after[t - n_data - n_x, c] ^= 1
        for i in range(n_x):
            w = int(x_after[i].sum())
            if 2 <= w < int(code.hx[i].sum()):
                # Equivalent complement via stabilizer H_X[i]
                comp = (x_after[i] ^ code.hx[i]).astype(np.uint8)
                pat = x_after[i] if w <= int(comp.sum()) else comp
                if int(pat.sum()) >= 2:
                    hook_x_set.add(pat.tobytes())
        for i in range(n_z):
            w = int(z_after[i].sum())
            if 2 <= w < int(code.hz[i].sum()):
                comp = (z_after[i] ^ code.hz[i]).astype(np.uint8)
                pat = z_after[i] if w <= int(comp.sum()) else comp
                if int(pat.sum()) >= 2:
                    hook_z_set.add(pat.tobytes())

    hook_x_arr = (
        np.vstack([np.frombuffer(b, dtype=np.uint8) for b in sorted(hook_x_set)])
        if hook_x_set
        else np.zeros((0, n_data), dtype=np.uint8)
    )
    hook_z_arr = (
        np.vstack([np.frombuffer(b, dtype=np.uint8) for b in sorted(hook_z_set)])
        if hook_z_set
        else np.zeros((0, n_data), dtype=np.uint8)
    )

    valid = (
        collisions == 0
        and x_to_z_crosstalk == 0
        and z_to_x_crosstalk == 0
        and stab_mismatch_x == 0
        and stab_mismatch_z == 0
    )
    return SECVerificationReport(
        schedule_name=schedule.name,
        valid=valid,
        per_tick_collisions=collisions,
        x_to_z_crosstalk=x_to_z_crosstalk,
        z_to_x_crosstalk=z_to_x_crosstalk,
        stabilizer_mismatch_x=stab_mismatch_x,
        stabilizer_mismatch_z=stab_mismatch_z,
        hook_x_patterns=hook_x_arr,
        hook_z_patterns=hook_z_arr,
    )


def compute_hook_augmented_distance(
    code: CSSCode,
    schedule: SECSchedule,
    *,
    sector: str = "X",
    time_limit_sec: float = 10.0,
) -> tuple[int | None, bool, int]:
    """Compute exact single-cycle hook-augmented distance (data faults + ancilla hook faults)."""
    rep = verify_sec_schedule(code, schedule)
    if not rep.valid:
        raise SECCrosstalkError(
            f"Schedule {schedule.name} failed Heisenberg verification: "
            f"collisions={rep.per_tick_collisions}, x2z={rep.x_to_z_crosstalk}, z2x={rep.z_to_x_crosstalk}"
        )
    if sector.upper() == "X":
        hooks = rep.hook_x_patterns
        h_check = code.hz
        l_check = code.lz
    else:
        hooks = rep.hook_z_patterns
        h_check = code.hx
        l_check = code.lx

    # Each column is either a single-qubit data error (I_n) or a single-ancilla hook pattern
    fault_vecs = np.vstack([np.eye(code.n, dtype=np.uint8), hooks]).astype(np.uint8)
    d_mat = np.bitwise_and((h_check @ fault_vecs.T).astype(np.uint8), np.uint8(1))
    l_mat = np.bitwise_and((l_check @ fault_vecs.T).astype(np.uint8), np.uint8(1))
    res = solve_distance_highs(d_mat, l_mat, time_limit_sec=time_limit_sec)
    return res.upper_bound, res.exact, int(hooks.shape[0])


# ---------------------------------------------------------------------------
# Exact Multi-Round Pauli-Tableau Circuit DEM Compiler
# ---------------------------------------------------------------------------


def _xor_combine_prob(p1: float, p2: float) -> float:
    """Exact probability of odd parity for two independent Bernoulli faults."""
    return p1 * (1.0 - p2) + p2 * (1.0 - p1)


def _noise_channel_params(noise_model: str, p: float) -> dict[str, Any]:
    """Return 1Q, 2Q, reset, idle, and measurement fault probabilities for a named noise model."""
    nm = noise_model.strip().lower()
    if nm == "depolarizing":
        # Uniform depolarizing: D_2(p) on CNOT, D_1(p) on idle/reset, readout flip p
        p1 = (p / 3.0, p / 3.0, p / 3.0)  # (pX, pY, pZ)
        p2 = [p / 15.0] * 15  # order: (px_c, pz_c, px_t, pz_t) in 1..15
        return {
            "p2": p2,
            "p_idle": p1,
            "p_reset_x": p,  # Z-flip after PrepX (|+> -> |->)
            "p_reset_z": p,  # X-flip after PrepZ (|0> -> |1>)
            "p_meas_x": p,
            "p_meas_z": p,
            "p_final": p,
        }
    if nm == "si1000":
        # Superconducting-inspired SI1000 (Gidney / Guided Frontier Fig. S4):
        # 2Q CNOT = p, 1Q idle = p/10, resonator/meas-idle = 2p, reset = 2p, meas = 5p
        p1_idle = (p / 30.0, p / 30.0, p / 30.0)
        p2 = [p / 15.0] * 15
        return {
            "p2": p2,
            "p_idle": p1_idle,
            "p_reset_x": min(0.49, 2.0 * p),
            "p_reset_z": min(0.49, 2.0 * p),
            "p_meas_x": min(0.49, 5.0 * p),
            "p_meas_z": min(0.49, 5.0 * p),
            "p_final": min(0.49, 5.0 * p),
        }
    if nm in ("y_biased", "y-biased", "ybias"):
        # 90% Y-biased Pauli noise (eta_Y = 9: P(Y) = 0.9 p, P(X) = P(Z) = 0.05 p)
        p1 = (0.05 * p, 0.90 * p, 0.05 * p)
        # Two-qubit Y-biased channel: assign high weight to {IY, YI, YY} (codes 3, 12, 15 in 4-bit px_c|pz_c|px_t|pz_t)
        # Encoding bit order: bit0=xc, bit1=zc, bit2=xt, bit3=zt -> Y_c is 3, Y_t is 12, Y_c Y_t is 15
        w = np.full(15, 1.0, dtype=np.float64)
        for code_idx in (3, 12, 15):
            w[code_idx - 1] = 27.0  # ~87% mass on pure Y_c / Y_t / Y_c Y_t
        w = (w / w.sum()) * p
        return {
            "p2": w.tolist(),
            "p_idle": p1,
            "p_reset_x": min(0.49, 0.95 * p),
            "p_reset_z": min(0.49, 0.95 * p),
            "p_meas_x": min(0.49, p),
            "p_meas_z": min(0.49, p),
            "p_final": min(0.49, p),
        }
    raise ValueError(f"Unknown noise model {noise_model!r}; choose 'depolarizing', 'si1000', or 'y_biased'")


def compile_circuit_dem(
    code: CSSCode,
    schedule: SECSchedule,
    *,
    num_rounds: int = 3,
    p: float = 0.003,
    noise_model: str = "depolarizing",
    basis: str = "Z",
) -> CircuitDEM:
    """Compile an exact multi-round circuit-level DEM via Heisenberg Pauli propagation.

    Wall H3: verifies `schedule` fail-closed before compiling any mechanisms.
    Preserves exact correlated X/Z mechanisms (Pauli-Y linkage) so Guided Frontier Stage-2(i)
    can exploit cross-sector conditioning accurately.

    Detector indexing (per sector, across r = 0..num_rounds):
    - In Z-basis memory: Z-checks are initialized deterministically at r=0 (detectors at
      r=0, 1, ..., num_rounds-1, plus final data readout detector round r=num_rounds, total
      (num_rounds + 1) * n_z detectors). X-checks have random outcome at r=0, so X-detectors
      compare consecutive rounds (r-1, r) for r=1..num_rounds-1 (total (num_rounds - 1) * n_x).
    - In X-basis memory: symmetric role swap of X and Z.
    """
    rep = verify_sec_schedule(code, schedule)
    if not rep.valid:
        raise SECCrosstalkError(
            f"Refusing DEM compilation for invalid SEC schedule {schedule.name!r}: "
            f"collisions={rep.per_tick_collisions}, x2z={rep.x_to_z_crosstalk}, "
            f"z2x={rep.z_to_x_crosstalk}, stab_x={rep.stabilizer_mismatch_x}, "
            f"stab_z={rep.stabilizer_mismatch_z}"
        )

    b = basis.strip().upper()
    if b not in ("X", "Z"):
        raise ValueError(f"basis must be 'X' or 'Z', got {basis!r}")
    if num_rounds < 1:
        raise ValueError("num_rounds must be >= 1")

    n_data = code.n
    n_x = code.num_x_checks
    n_z = code.num_z_checks
    n_q = schedule.n_qubits
    depth = schedule.depth
    ch = _noise_channel_params(noise_model, p)

    # Precompute exact suffix propagation maps through one SEC cycle from after each tick t = 0..depth.
    # For each tick boundary tau in 0..depth (0 = start of round before tick 0; depth = end of round):
    #   prop_x[tau, q] = final X-support vector (length n_q) of a single X_q error inserted at boundary tau
    #   prop_z[tau, q] = final Z-support vector (length n_q) of a single Z_q error inserted at boundary tau
    prop_x = np.zeros((depth + 1, n_q, n_q), dtype=np.uint8)
    prop_z = np.zeros((depth + 1, n_q, n_q), dtype=np.uint8)
    cur_x = np.eye(n_q, dtype=np.uint8)
    cur_z = np.eye(n_q, dtype=np.uint8)
    prop_x[depth] = cur_x
    prop_z[depth] = cur_z
    for tau in range(depth - 1, -1, -1):
        # Prepend tick tau before cur_x / cur_z:
        # Applying CNOT(c, t) first maps X_c -> X_c X_t (row c ^= row t) and Z_t -> Z_c Z_t (row t ^= row c)
        for c, t in schedule.ticks[tau]:
            cur_x[c] ^= cur_x[t]
            cur_z[t] ^= cur_z[c]
        prop_x[tau] = cur_x.copy()
        prop_z[tau] = cur_z.copy()

    # Precompute stabilizer & logical incidence lookup tables for data errors
    hz_t = code.hz.T  # shape (n_data, n_z): X_data flips Z-checks
    hx_t = code.hx.T  # shape (n_data, n_x): Z_data flips X-checks
    lz_t = code.lz.T  # shape (n_data, k): X_data flips Z-logicals
    lx_t = code.lx.T  # shape (n_data, k): Z_data flips X-logicals

    # Detector layout:
    # For target basis Z:
    #   Z-detectors: r=0 compares mZ[0] to 0; r=1..R-1 compares mZ[r-1]^mZ[r]; r=R compares mZ[R-1]^HZ*mData
    #   X-detectors: r=1..R-1 compares mX[r-1]^mX[r]  (offset idx = (r-1)*n_x + i)
    # For target basis X: symmetric!
    num_det_z = (num_rounds + 1) * n_z if b == "Z" else max(0, num_rounds - 1) * n_z
    num_det_x = (num_rounds + 1) * n_x if b == "X" else max(0, num_rounds - 1) * n_x

    def z_meas_to_dets(meas_round: int, z_anc_vec: U8Array, data_x_after: U8Array) -> tuple[int, ...]:
        """Map an X-fault's immediate Z-ancilla flips in `meas_round` plus persistent data X-error
        into Z-detector indices across rounds."""
        # Measurement outcome flips at round r (0..R-1):
        #   at r = meas_round: flips z_anc_vec
        #   at all r > meas_round (and final readout at r = R): flips (HZ @ data_x_after) % 2
        flips_now = z_anc_vec
        flips_next = np.bitwise_and((data_x_after @ hz_t).astype(np.uint8), np.uint8(1))
        dets: list[int] = []
        if b == "Z":
            # Detector at r=0 is mZ[0]; detector at r (1..R-1) is mZ[r-1]^mZ[r]; detector at R is mZ[R-1]^mFinal
            # At r = meas_round: det = flips_now (if meas_round==0) or flips_now (since prev had 0)
            for idx in np.flatnonzero(flips_now):
                dets.append(meas_round * n_z + int(idx))
            # Transition from meas_round to meas_round + 1: flips_now ^ flips_next
            diff = flips_now ^ flips_next
            for idx in np.flatnonzero(diff):
                dets.append((meas_round + 1) * n_z + int(idx))
        else:
            # X-memory: Z-detectors only exist for r = 1..R-1 (comparing mZ[r-1] ^ mZ[r])
            if meas_round >= 1:
                for idx in np.flatnonzero(flips_now):
                    dets.append((meas_round - 1) * n_z + int(idx))
            if meas_round + 1 <= num_rounds - 1:
                diff = flips_now ^ flips_next
                for idx in np.flatnonzero(diff):
                    dets.append(meas_round * n_z + int(idx))
        dets.sort()
        return tuple(dets)

    def x_meas_to_dets(meas_round: int, x_anc_vec: U8Array, data_z_after: U8Array) -> tuple[int, ...]:
        """Map a Z-fault's immediate X-ancilla flips in `meas_round` plus persistent data Z-error
        into X-detector indices across rounds."""
        flips_now = x_anc_vec
        flips_next = np.bitwise_and((data_z_after @ hx_t).astype(np.uint8), np.uint8(1))
        dets: list[int] = []
        if b == "X":
            for idx in np.flatnonzero(flips_now):
                dets.append(meas_round * n_x + int(idx))
            diff = flips_now ^ flips_next
            for idx in np.flatnonzero(diff):
                dets.append((meas_round + 1) * n_x + int(idx))
        else:
            if meas_round >= 1:
                for idx in np.flatnonzero(flips_now):
                    dets.append((meas_round - 1) * n_x + int(idx))
            if meas_round + 1 <= num_rounds - 1:
                diff = flips_now ^ flips_next
                for idx in np.flatnonzero(diff):
                    dets.append(meas_round * n_x + int(idx))
        dets.sort()
        return tuple(dets)

    def vec_to_mask(vec: U8Array) -> int:
        mask = 0
        for idx in np.flatnonzero(vec):
            mask |= 1 << int(idx)
        return mask

    # Accumulate deduplicated mechanisms: key = (det_x, det_z, obs_x_mask, obs_z_mask) -> [prob, min_round]
    mechs: dict[tuple[tuple[int, ...], tuple[int, ...], int, int], list[Any]] = {}

    def add_fault(
        r_idx: int,
        x_end: U8Array | None,
        z_end: U8Array | None,
        prob: float,
    ) -> None:
        if prob <= 0.0:
            return
        if x_end is not None:
            dx_data = x_end[:n_data]
            z_anc = x_end[n_data + n_x :]
            det_z = z_meas_to_dets(r_idx, z_anc, dx_data)
            obs_x = vec_to_mask(np.bitwise_and((dx_data @ lz_t).astype(np.uint8), np.uint8(1))) if b == "Z" else 0
        else:
            det_z = ()
            obs_x = 0

        if z_end is not None:
            dz_data = z_end[:n_data]
            x_anc = z_end[n_data : n_data + n_x]
            det_x = x_meas_to_dets(r_idx, x_anc, dz_data)
            obs_z = vec_to_mask(np.bitwise_and((dz_data @ lx_t).astype(np.uint8), np.uint8(1))) if b == "X" else 0
        else:
            det_x = ()
            obs_z = 0

        if not det_x and not det_z and obs_x == 0 and obs_z == 0:
            return
        key = (det_x, det_z, obs_x, obs_z)
        if key in mechs:
            mechs[key][0] = _xor_combine_prob(float(mechs[key][0]), prob)
            if r_idx < mechs[key][1]:
                mechs[key][1] = r_idx
        else:
            mechs[key] = [prob, r_idx]

    def add_meas_flip(r_idx: int, sector_char: str, anc_idx: int, prob: float) -> None:
        if prob <= 0.0:
            return
        zeros_data = np.zeros(n_data, dtype=np.uint8)
        if sector_char == "Z":
            z_anc = np.zeros(n_z, dtype=np.uint8)
            z_anc[anc_idx] = 1
            det_z = z_meas_to_dets(r_idx, z_anc, zeros_data)
            det_x = ()
        else:
            x_anc = np.zeros(n_x, dtype=np.uint8)
            x_anc[anc_idx] = 1
            det_x = x_meas_to_dets(r_idx, x_anc, zeros_data)
            det_z = ()
        if not det_x and not det_z:
            return
        key = (det_x, det_z, 0, 0)
        if key in mechs:
            mechs[key][0] = _xor_combine_prob(float(mechs[key][0]), prob)
            if r_idx < mechs[key][1]:
                mechs[key][1] = r_idx
        else:
            mechs[key] = [prob, r_idx]

    # Precompute single-round independent fault locations (each location is a list of
    # mutually exclusive Pauli outcomes whose probabilities SUM if they produce the same
    # detector+observable signature, whereas distinct locations XOR-combine).
    p2_probs: list[float] = ch["p2"]
    px_i, py_i, pz_i = ch["p_idle"]

    # Each entry in `round_locations` is a tuple of (x_end_or_None, z_end_or_None, prob)
    # representing the mutually exclusive outcomes of ONE physical fault site in one round.
    round_locations: list[list[tuple[U8Array | None, U8Array | None, float]]] = []
    p_rx = float(ch["p_reset_x"])
    p_rz = float(ch["p_reset_z"])
    if p_rx > 0.0:
        for i in range(n_x):
            round_locations.append([(None, prop_z[0, n_data + i], p_rx)])
    if p_rz > 0.0:
        for i in range(n_z):
            round_locations.append([(prop_x[0, n_data + n_x + i], None, p_rz)])

    for tau in range(depth):
        active_qubits: set[int] = set()
        tau_after = tau + 1
        for c, t in schedule.ticks[tau]:
            active_qubits.add(c)
            active_qubits.add(t)
            xc = prop_x[tau_after, c]
            zc = prop_z[tau_after, c]
            xt = prop_x[tau_after, t]
            zt = prop_z[tau_after, t]
            gate_outcomes: list[tuple[U8Array | None, U8Array | None, float]] = []
            for code_bits in range(1, 16):
                pr = p2_probs[code_bits - 1]
                if pr <= 0.0:
                    continue
                has_xc = bool(code_bits & 1)
                has_zc = bool(code_bits & 2)
                has_xt = bool(code_bits & 4)
                has_zt = bool(code_bits & 8)
                xe: U8Array | None = None
                ze: U8Array | None = None
                if has_xc and has_xt:
                    xe = (xc ^ xt).astype(np.uint8)
                elif has_xc:
                    xe = xc
                elif has_xt:
                    xe = xt
                if has_zc and has_zt:
                    ze = (zc ^ zt).astype(np.uint8)
                elif has_zc:
                    ze = zc
                elif has_zt:
                    ze = zt
                gate_outcomes.append((xe, ze, pr))
            if gate_outcomes:
                round_locations.append(gate_outcomes)

        for q in range(n_data):
            if q not in active_qubits:
                xq = prop_x[tau_after, q]
                zq = prop_z[tau_after, q]
                idle_out: list[tuple[U8Array | None, U8Array | None, float]] = []
                if px_i > 0.0:
                    idle_out.append((xq, None, px_i))
                if py_i > 0.0:
                    idle_out.append((xq, zq, py_i))
                if pz_i > 0.0:
                    idle_out.append((None, zq, pz_i))
                if idle_out:
                    round_locations.append(idle_out)

    # Pre-project each outcome onto relative round-local signatures:
    #   (z_anc_flips, z_next_flips, obs_x_mask, x_anc_flips, x_next_flips, obs_z_mask)
    # so we map into any round `r_idx` in O(weight) while preserving exact mutually-exclusive summing!
    def _project_local(
        xe: U8Array | None,
        ze: U8Array | None,
    ) -> tuple[tuple[int, ...], tuple[int, ...], int, tuple[int, ...], tuple[int, ...], int]:
        if xe is not None:
            dx_data = xe[:n_data]
            z_now = xe[n_data + n_x :]
            z_nxt = np.bitwise_and((dx_data @ hz_t).astype(np.uint8), np.uint8(1))
            z_now_t = tuple(int(i) for i in np.flatnonzero(z_now))
            z_diff_t = tuple(int(i) for i in np.flatnonzero(z_now ^ z_nxt))
            ox = vec_to_mask(np.bitwise_and((dx_data @ lz_t).astype(np.uint8), np.uint8(1))) if b == "Z" else 0
        else:
            z_now_t, z_diff_t, ox = (), (), 0

        if ze is not None:
            dz_data = ze[:n_data]
            x_now = ze[n_data : n_data + n_x]
            x_nxt = np.bitwise_and((dz_data @ hx_t).astype(np.uint8), np.uint8(1))
            x_now_t = tuple(int(i) for i in np.flatnonzero(x_now))
            x_diff_t = tuple(int(i) for i in np.flatnonzero(x_now ^ x_nxt))
            oz = vec_to_mask(np.bitwise_and((dz_data @ lx_t).astype(np.uint8), np.uint8(1))) if b == "X" else 0
        else:
            x_now_t, x_diff_t, oz = (), (), 0
        return (z_now_t, z_diff_t, ox, x_now_t, x_diff_t, oz)

    # Compress identical local-signature outcomes within each single fault location first!
    LocalSig = tuple[tuple[int, ...], tuple[int, ...], int, tuple[int, ...], tuple[int, ...], int]
    loc_compressed: list[list[tuple[LocalSig, float]]] = []
    for loc in round_locations:
        sig_map: dict[LocalSig, float] = {}
        for xe, ze, pr in loc:
            sig = _project_local(xe, ze)
            if sig == ((), (), 0, (), (), 0):
                continue
            sig_map[sig] = sig_map.get(sig, 0.0) + pr
        if sig_map:
            loc_compressed.append(list(sig_map.items()))

    def _sig_to_round_key(
        r_idx: int,
        sig: LocalSig,
    ) -> tuple[tuple[int, ...], tuple[int, ...], int, int]:
        z_now_t, z_diff_t, ox, x_now_t, x_diff_t, oz = sig
        dz_list: list[int] = []
        if b == "Z":
            off0 = r_idx * n_z
            off1 = (r_idx + 1) * n_z
            for idx in z_now_t:
                dz_list.append(off0 + idx)
            for idx in z_diff_t:
                dz_list.append(off1 + idx)
        else:
            if r_idx >= 1:
                off0 = (r_idx - 1) * n_z
                for idx in z_now_t:
                    dz_list.append(off0 + idx)
            if r_idx + 1 <= num_rounds - 1:
                off1 = r_idx * n_z
                for idx in z_diff_t:
                    dz_list.append(off1 + idx)

        dx_list: list[int] = []
        if b == "X":
            off0 = r_idx * n_x
            off1 = (r_idx + 1) * n_x
            for idx in x_now_t:
                dx_list.append(off0 + idx)
            for idx in x_diff_t:
                dx_list.append(off1 + idx)
        else:
            if r_idx >= 1:
                off0 = (r_idx - 1) * n_x
                for idx in x_now_t:
                    dx_list.append(off0 + idx)
            if r_idx + 1 <= num_rounds - 1:
                off1 = r_idx * n_x
                for idx in x_diff_t:
                    dx_list.append(off1 + idx)

        dz_list.sort()
        dx_list.sort()
        return (tuple(dx_list), tuple(dz_list), ox, oz)

    # Populate across all rounds 0..num_rounds-1, summing mutually exclusive collisions at each location
    p_mx = float(ch["p_meas_x"])
    p_mz = float(ch["p_meas_z"])
    for r_idx in range(num_rounds):
        for loc_items in loc_compressed:
            if len(loc_items) == 1:
                sig, pr = loc_items[0]
                key = _sig_to_round_key(r_idx, sig)
                if key == ((), (), 0, 0):
                    continue
                if key in mechs:
                    mechs[key][0] = _xor_combine_prob(float(mechs[key][0]), pr)
                    if r_idx < mechs[key][1]:
                        mechs[key][1] = r_idx
                else:
                    mechs[key] = [pr, r_idx]
            else:
                round_loc_map: dict[tuple[tuple[int, ...], tuple[int, ...], int, int], float] = {}
                for sig, pr in loc_items:
                    key = _sig_to_round_key(r_idx, sig)
                    if key == ((), (), 0, 0):
                        continue
                    round_loc_map[key] = round_loc_map.get(key, 0.0) + pr
                for key, pr in round_loc_map.items():
                    if key in mechs:
                        mechs[key][0] = _xor_combine_prob(float(mechs[key][0]), pr)
                        if r_idx < mechs[key][1]:
                            mechs[key][1] = r_idx
                    else:
                        mechs[key] = [pr, r_idx]
        for i in range(n_x):
            add_meas_flip(r_idx, "X", i, p_mx)
        for i in range(n_z):
            add_meas_flip(r_idx, "Z", i, p_mz)

    # Final destructive data-qubit readout error at round num_rounds
    p_final = float(ch["p_final"])
    if p_final > 0.0:
        for q in range(n_data):
            if b == "Z":
                det_z = tuple(num_rounds * n_z + int(idx) for idx in np.flatnonzero(hz_t[q]))
                obs_x = vec_to_mask(lz_t[q])
                if det_z or obs_x:
                    key = ((), det_z, obs_x, 0)
                    if key in mechs:
                        mechs[key][0] = _xor_combine_prob(float(mechs[key][0]), p_final)
                    else:
                        mechs[key] = [p_final, num_rounds]
            else:
                det_x = tuple(num_rounds * n_x + int(idx) for idx in np.flatnonzero(hx_t[q]))
                obs_z = vec_to_mask(lx_t[q])
                if det_x or obs_z:
                    key = (det_x, (), 0, obs_z)
                    if key in mechs:
                        mechs[key][0] = _xor_combine_prob(float(mechs[key][0]), p_final)
                    else:
                        mechs[key] = [p_final, num_rounds]

    # Canonical deterministic ordering of mechanisms
    sorted_items = sorted(mechs.items(), key=lambda kv: (kv[1][1], kv[0]))
    n_mechs = len(sorted_items)
    mech_det_x = tuple(k[0] for k, _ in sorted_items)
    mech_det_z = tuple(k[1] for k, _ in sorted_items)
    mech_obs_x = tuple(k[2] for k, _ in sorted_items)
    mech_obs_z = tuple(k[3] for k, _ in sorted_items)
    mech_probs = np.array([float(v[0]) for _, v in sorted_items], dtype=np.float64)
    mech_rounds = np.array([int(v[1]) for _, v in sorted_items], dtype=np.int32)

    # Project onto Target Sector A (Z-detectors & L_Z for Z-basis; X-detectors & L_X for X-basis)
    # and Helper Sector B (complementary detectors), merging identical projected columns via exact XOR prob.
    target_cols: dict[tuple[tuple[int, ...], int], int] = {}
    target_probs_list: list[float] = []
    target_rounds_list: list[int] = []
    helper_cols: dict[tuple[int, ...], int] = {}
    helper_probs_list: list[float] = []
    helper_rounds_list: list[int] = []

    mech_to_target = np.full(n_mechs, -1, dtype=np.int32)
    mech_to_helper = np.full(n_mechs, -1, dtype=np.int32)

    for idx in range(n_mechs):
        pr = float(mech_probs[idx])
        rnd = int(mech_rounds[idx])
        if b == "Z":
            t_det, t_obs = mech_det_z[idx], mech_obs_x[idx]
            h_det = mech_det_x[idx]
        else:
            t_det, t_obs = mech_det_x[idx], mech_obs_z[idx]
            h_det = mech_det_z[idx]

        if t_det or t_obs != 0:
            tk = (t_det, t_obs)
            if tk in target_cols:
                cid = target_cols[tk]
                target_probs_list[cid] = _xor_combine_prob(target_probs_list[cid], pr)
                if rnd < target_rounds_list[cid]:
                    target_rounds_list[cid] = rnd
            else:
                cid = len(target_probs_list)
                target_cols[tk] = cid
                target_probs_list.append(pr)
                target_rounds_list.append(rnd)
            mech_to_target[idx] = cid

        if h_det:
            if h_det in helper_cols:
                hid = helper_cols[h_det]
                helper_probs_list[hid] = _xor_combine_prob(helper_probs_list[hid], pr)
                if rnd < helper_rounds_list[hid]:
                    helper_rounds_list[hid] = rnd
            else:
                hid = len(helper_probs_list)
                helper_cols[h_det] = hid
                helper_probs_list.append(pr)
                helper_rounds_list.append(rnd)
            mech_to_helper[idx] = hid

    m_target = num_det_z if b == "Z" else num_det_x
    m_helper = num_det_x if b == "Z" else num_det_z
    n_target = len(target_probs_list)
    n_helper = len(helper_probs_list)

    d_target = np.zeros((m_target, n_target), dtype=np.uint8)
    l_target = np.zeros((code.k, n_target), dtype=np.uint8)
    for (t_det, t_obs), cid in target_cols.items():
        for d_idx in t_det:
            d_target[d_idx, cid] = 1
        for lk in range(code.k):
            if (t_obs >> lk) & 1:
                l_target[lk, cid] = 1

    d_helper = np.zeros((m_helper, n_helper), dtype=np.uint8)
    for h_det, hid in helper_cols.items():
        for d_idx in h_det:
            d_helper[d_idx, hid] = 1

    return CircuitDEM(
        code_name=code.name,
        schedule_name=schedule.name,
        noise_model=noise_model,
        p=p,
        num_rounds=num_rounds,
        basis=b,
        mech_det_x=mech_det_x,
        mech_det_z=mech_det_z,
        mech_obs_x=mech_obs_x,
        mech_obs_z=mech_obs_z,
        mech_probs=mech_probs,
        mech_rounds=mech_rounds,
        d_target=d_target,
        l_target=l_target,
        p_target=np.array(target_probs_list, dtype=np.float64),
        target_col_rounds=np.array(target_rounds_list, dtype=np.int32),
        d_helper=d_helper,
        p_helper=np.array(helper_probs_list, dtype=np.float64),
        helper_col_rounds=np.array(helper_rounds_list, dtype=np.int32),
        mech_to_target=mech_to_target,
        mech_to_helper=mech_to_helper,
        num_det_x=num_det_x,
        num_det_z=num_det_z,
        k_logical=code.k,
    )


def build_stim_circuit_for_schedule(
    code: CSSCode,
    schedule: SECSchedule,
    *,
    num_rounds: int = 2,
    p: float = 0.003,
    basis: str = "Z",
) -> Any:
    """Emit an exact matching `stim.Circuit` for external Stim DEM parity cross-checks."""
    import importlib

    stim: Any = importlib.import_module("stim")
    rep = verify_sec_schedule(code, schedule)
    if not rep.valid:
        raise SECCrosstalkError(f"Schedule {schedule.name} failed Heisenberg verification")

    b = basis.strip().upper()
    n_data = code.n
    n_x = code.num_x_checks
    n_z = code.num_z_checks
    data_qs = list(range(n_data))
    x_qs = list(range(n_data, n_data + n_x))
    z_qs = list(range(n_data + n_x, n_data + n_x + n_z))

    circ = stim.Circuit()
    if b == "Z":
        circ.append("R", data_qs)
    else:
        circ.append("RX", data_qs)

    # Record measurement offsets for deterministic detector construction
    # Per round: we measure x_qs (n_x bits), then z_qs (n_z bits) => stride = n_x + n_z
    stride = n_x + n_z
    for r_idx in range(num_rounds):
        circ.append("RX", x_qs)
        circ.append("R", z_qs)
        if p > 0.0:
            circ.append("Z_ERROR", x_qs, p)
            circ.append("X_ERROR", z_qs, p)
        circ.append("TICK")
        for tick in schedule.ticks:
            active: set[int] = set()
            cnot_flat: list[int] = []
            for c, t in tick:
                cnot_flat.extend([c, t])
                active.add(c)
                active.add(t)
            if cnot_flat:
                circ.append("CX", cnot_flat)
                if p > 0.0:
                    circ.append("DEPOLARIZE2", cnot_flat, p)
            idle_data = [q for q in data_qs if q not in active]
            if idle_data and p > 0.0:
                circ.append("DEPOLARIZE1", idle_data, p)
            circ.append("TICK")
        if p > 0.0:
            circ.append("Z_ERROR", x_qs, p)
            circ.append("X_ERROR", z_qs, p)
        circ.append("MX", x_qs)
        circ.append("M", z_qs)
        # Emit detectors matching our canonical detector ordering:
        # After MX(x_qs) and M(z_qs), the last n_z measurements are z_qs (rec[-n_z .. -1]),
        # and the preceding n_x measurements are x_qs (rec[-(n_x+n_z) .. -n_z-1]).
        for i in range(n_x):
            cur_rec = -(n_x + n_z) + i
            if b == "X":
                if r_idx == 0:
                    circ.append("DETECTOR", [stim.target_rec(cur_rec)], [i, r_idx, 0])
                else:
                    circ.append(
                        "DETECTOR",
                        [stim.target_rec(cur_rec), stim.target_rec(cur_rec - stride)],
                        [i, r_idx, 0],
                    )
            elif r_idx >= 1:
                circ.append(
                    "DETECTOR",
                    [stim.target_rec(cur_rec), stim.target_rec(cur_rec - stride)],
                    [i, r_idx, 0],
                )
        for i in range(n_z):
            cur_rec = -n_z + i
            if b == "Z":
                if r_idx == 0:
                    circ.append("DETECTOR", [stim.target_rec(cur_rec)], [i, r_idx, 1])
                else:
                    circ.append(
                        "DETECTOR",
                        [stim.target_rec(cur_rec), stim.target_rec(cur_rec - stride)],
                        [i, r_idx, 1],
                    )
            elif r_idx >= 1:
                circ.append(
                    "DETECTOR",
                    [stim.target_rec(cur_rec), stim.target_rec(cur_rec - stride)],
                    [i, r_idx, 1],
                )

    # Final data measurement + boundary detectors + observables
    if p > 0.0:
        if b == "Z":
            circ.append("X_ERROR", data_qs, p)
        else:
            circ.append("Z_ERROR", data_qs, p)
    if b == "Z":
        circ.append("M", data_qs)
        for i in range(n_z):
            supp = np.flatnonzero(code.hz[i])
            targets = [stim.target_rec(-n_data + int(q)) for q in supp]
            targets.append(stim.target_rec(-n_data - n_z + i))
            circ.append("DETECTOR", targets, [i, num_rounds, 1])
        for lk in range(code.k):
            supp = np.flatnonzero(code.lz[lk])
            circ.append("OBSERVABLE_INCLUDE", [stim.target_rec(-n_data + int(q)) for q in supp], lk)
    else:
        circ.append("MX", data_qs)
        for i in range(n_x):
            supp = np.flatnonzero(code.hx[i])
            targets = [stim.target_rec(-n_data + int(q)) for q in supp]
            targets.append(stim.target_rec(-n_data - n_x - n_z + i))
            circ.append("DETECTOR", targets, [i, num_rounds, 0])
        for lk in range(code.k):
            supp = np.flatnonzero(code.lx[lk])
            circ.append("OBSERVABLE_INCLUDE", [stim.target_rec(-n_data + int(q)) for q in supp], lk)

    return circ


# ---------------------------------------------------------------------------
# Joint Proxima DEM-Proximity + Frontier-Cutwidth SEC Co-Designer
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ScheduleScore:
    """Joint Proxima DEM-proximity + active-frontier cutwidth evaluation of one SEC schedule."""

    spec: MonomialBBSchedule
    depth: int
    d_hook_x: int | None
    d_hook_z: int | None
    d_hook_exact: bool
    num_hooks_x: int
    num_hooks_z: int
    proxima_min_ub: int | None
    proxima_multiplicity: int
    proxima_mean: float
    dem_max_cutwidth: int
    dem_mean_cutwidth: float
    dem_num_cols: int
    dem_num_blocks: int
    witness: U8Array | None


@dataclass(frozen=True)
class CodesignResult:
    """Co-design comparison of IBM depth-7 reference vs discovered depth-7 and depth-8 schedules."""

    code_name: str
    ibm_depth7: ScheduleScore
    best_depth7: ScheduleScore
    best_depth8: ScheduleScore
    candidates_screened: int
    valid_crosstalk_free_found: int
    elapsed_ms: float


def enumerate_valid_monomial_schedules(
    depth: int,
    *,
    max_candidates: int = 64,
    include_ibm_ref: bool = True,
) -> list[MonomialBBSchedule]:
    """Synthesize diverse crosstalk-free uniform monomial BB schedules at target depth (7 or 8).

    Enforces per-tick L/R disjointness and Lean T2c `(t_X(A_p) < t_Z(B_q)) == (t_X(B_q) < t_Z(A_p))`.
    Explores diverse L/R interleaving patterns AND distinct monomial permutations (A1,A2,A3) x (B1,B2,B3)
    so hook-error pairs (`A_i + A_j`, `B_i + B_j`, `A_i + B_j`) span the full algebraic orbit.
    """
    if depth not in (7, 8):
        raise ValueError(f"depth must be 7 or 8, got {depth}")

    results: list[MonomialBBSchedule] = []
    seen: set[tuple[tuple[int | None, ...], tuple[int | None, ...]]] = set()

    if depth == 7 and include_ibm_ref:
        ref = ibm_depth7_schedule()
        results.append(ref)
        seen.add((ref.s_x, ref.s_z))

    # Build valid half-assignment templates: at each tick t, X in {None, 'L', 'R'}, Z in {None, 'L', 'R'}
    # with exactly 3 'L' and 3 'R' per sector, and never both 'L' or both 'R' at the same tick.
    half_choices = ("I", "L", "R")
    valid_patterns: list[tuple[tuple[str, ...], tuple[str, ...]]] = []

    def gen_patterns(t: int, xl: int, xr: int, zl: int, zr: int, px: list[str], pz: list[str]) -> None:
        if len(valid_patterns) >= 48:
            return
        rem = depth - t
        if xl + rem < 3 or xr + rem < 3 or zl + rem < 3 or zr + rem < 3:
            return
        if t == depth:
            if xl == 3 and xr == 3 and zl == 3 and zr == 3:
                # Check T2c orderizability: for each of the 3 X-L ticks, count how many Z-L ticks are after it;
                # that count must match the number of X-R ticks before the corresponding Z-R tick!
                xl_t = [i for i, v in enumerate(px) if v == "L"]
                xr_t = [i for i, v in enumerate(px) if v == "R"]
                zl_t = [i for i, v in enumerate(pz) if v == "L"]
                zr_t = [i for i, v in enumerate(pz) if v == "R"]
                # Match X-L index p with Z-R index p (representing same A_p), X-R index q with Z-L index q (B_q)
                # There exists a pairing iff for some permutation pi of 0..2 (matching A_p's Z-R slot) and
                # sigma of 0..2 (matching B_q's X-R slot), (xl_t[p] < zl_t[q]) == (xr_t[sigma[q]] < zr_t[pi[p]]).
                for pi in itertools.permutations(range(3)):
                    for sigma in itertools.permutations(range(3)):
                        ok = True
                        for p_i in range(3):
                            for q_i in range(3):
                                if (xl_t[p_i] < zl_t[q_i]) != (xr_t[sigma[q_i]] < zr_t[pi[p_i]]):
                                    ok = False
                                    break
                            if not ok:
                                break
                        if ok:
                            valid_patterns.append((tuple(px), tuple(pz)))
                            return
            return

        # Prioritize diverse patterns: allow idle ticks anywhere for depth=8; at ends/middle for depth=7
        for cx in half_choices:
            nxl = xl + (1 if cx == "L" else 0)
            nxr = xr + (1 if cx == "R" else 0)
            if nxl > 3 or nxr > 3:
                continue
            for cz in half_choices:
                if cx != "I" and cx == cz:
                    continue
                nzl = zl + (1 if cz == "L" else 0)
                nzr = zr + (1 if cz == "R" else 0)
                if nzl > 3 or nzr > 3:
                    continue
                px.append(cx)
                pz.append(cz)
                gen_patterns(t + 1, nxl, nxr, nzl, nzr, px, pz)
                px.pop()
                pz.pop()

    gen_patterns(0, 0, 0, 0, 0, [], [])

    # Also include known high-diversity depth-8 staggered/Proxima patterns (non-overlapping or softly interleaved)
    if depth == 8:
        extra_patterns: list[tuple[tuple[str, ...], tuple[str, ...]]] = [
            # Staggered depth-8: X leads by 2 ticks on L then R, Z staggered by 2 ticks -> rich hook diversity
            (("L", "L", "R", "R", "R", "L", "I", "I"), ("I", "R", "L", "L", "L", "R", "R", "I")),
            (("I", "L", "L", "R", "R", "R", "L", "I"), ("R", "I", "R", "L", "L", "L", "R", "I")),
            (("L", "R", "R", "L", "R", "L", "I", "I"), ("I", "L", "L", "R", "L", "R", "R", "I")),
            (("I", "L", "R", "R", "L", "R", "L", "I"), ("R", "I", "L", "L", "R", "L", "R", "I")),
            (("L", "L", "L", "R", "R", "R", "I", "I"), ("I", "I", "R", "L", "L", "L", "R", "R")),
            (("I", "I", "L", "R", "R", "R", "L", "L"), ("R", "R", "I", "L", "L", "L", "R", "I")),
        ]
        for ep in extra_patterns:
            if ep not in valid_patterns:
                valid_patterns.insert(0, ep)

    # For each valid L/R pattern, instantiate valid permutations of A=(0,1,2) and B=(3,4,5)
    a_perms = list(itertools.permutations((0, 1, 2)))
    b_perms = list(itertools.permutations((0, 1, 2)))
    cand_id = 0
    for px, pz in valid_patterns:
        xl_t = [i for i, v in enumerate(px) if v == "L"]
        xr_t = [i for i, v in enumerate(px) if v == "R"]
        zl_t = [i for i, v in enumerate(pz) if v == "L"]
        zr_t = [i for i, v in enumerate(pz) if v == "R"]

        # Find valid (pi, sigma) pairing on slot positions
        slot_pairings: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
        for pi in itertools.permutations(range(3)):
            for sigma in itertools.permutations(range(3)):
                if all(
                    (xl_t[p_i] < zl_t[q_i]) == (xr_t[sigma[q_i]] < zr_t[pi[p_i]])
                    for p_i in range(3)
                    for q_i in range(3)
                ):
                    slot_pairings.append((pi, sigma))
                    if len(slot_pairings) >= 4:
                        break
            if len(slot_pairings) >= 4:
                break

        for pi, sigma in slot_pairings:
            for a_perm in a_perms:
                for b_perm in b_perms:
                    sx_list: list[int | None] = [None] * depth
                    sz_list: list[int | None] = [None] * depth
                    for idx_p in range(3):
                        a_dir = a_perm[idx_p]
                        sx_list[xl_t[idx_p]] = a_dir
                        sz_list[zr_t[pi[idx_p]]] = a_dir + 3
                    for idx_q in range(3):
                        b_dir = b_perm[idx_q]
                        sx_list[xr_t[sigma[idx_q]]] = b_dir + 3
                        sz_list[zl_t[idx_q]] = b_dir
                    key = (tuple(sx_list), tuple(sz_list))
                    if key in seen:
                        continue
                    spec = MonomialBBSchedule(
                        name=f"monomial_d{depth}_c{cand_id:03d}",
                        depth=depth,
                        s_x=key[0],
                        s_z=key[1],
                    )
                    ok, _ = spec.check_monomial_algebraic_validity()
                    if ok:
                        seen.add(key)
                        results.append(spec)
                        cand_id += 1
                        if len(results) >= max_candidates:
                            return results
                    # Limit permutations per pattern so we sample across diverse patterns
                    if cand_id % 6 == 0:
                        break
                if len(results) >= max_candidates:
                    return results
    return results


def evaluate_bb_schedule(
    code: CSSCode,
    spec: MonomialBBSchedule,
    *,
    dem_rounds: int = 2,
    p: float = 0.003,
    noise_model: str = "depolarizing",
    hook_time_limit_sec: float = 1.5,
    proxima_seeds: int = 12,
    proxima_local_cols: int = 84,
) -> ScheduleScore:
    """Evaluate a BB monomial schedule on hook distance, Proxima DEM proximity, and frontier cutwidth."""
    sched = compile_bb_schedule(code, spec)
    d_hx, ex_x, nh_x = compute_hook_augmented_distance(code, sched, sector="X", time_limit_sec=hook_time_limit_sec)
    d_hz, ex_z, nh_z = compute_hook_augmented_distance(code, sched, sector="Z", time_limit_sec=hook_time_limit_sec)

    dem = compile_circuit_dem(code, sched, num_rounds=dem_rounds, p=p, noise_model=noise_model, basis="Z")
    # Compute Proxima DEM proximity with adaptive neighborhood enlargement (arXiv:2611.19715)
    seed_pool = sorted(
        range(dem.d_target.shape[1]),
        key=lambda j: (-int(dem.d_target[:, j].sum()), -float(dem.p_target[j]), j),
    )[: min(proxima_seeds, dem.d_target.shape[1])]
    prox: ProximityReport = compute_dem_proximity(
        dem.d_target,
        dem.l_target,
        max_local_cols=min(max(proxima_local_cols, 160), dem.d_target.shape[1]),
        per_seed_time_limit_sec=0.35,
        seed_cols=seed_pool,
    )
    if prox.min_upper_bound is None and dem.d_target.shape[1] > max(proxima_local_cols, 160):
        prox = compute_dem_proximity(
            dem.d_target,
            dem.l_target,
            max_local_cols=min(320, dem.d_target.shape[1]),
            per_seed_time_limit_sec=0.45,
            seed_cols=seed_pool[:6],
        )
    # Use C++ deadline-cutwidth fast path on large multi-round DEMs when DLL is present
    if dem.d_target.shape[1] > 400:
        try:
            from qldpc_frontier.decoder_bridge import DEFAULT_DLL_PATH, get_native_lib

            if DEFAULT_DLL_PATH.is_file():
                ord_cpp, _ = get_native_lib().deadline_cutwidth_order(dem.d_target)
                prof = compute_frontier_profile(dem.d_target, ord_cpp)
            else:
                prof = best_deadline_cutwidth_order(dem.d_target, n_starts=2)
        except Exception:
            prof = best_deadline_cutwidth_order(dem.d_target, n_starts=2)
    else:
        prof = best_deadline_cutwidth_order(dem.d_target, n_starts=3)
    blocks = partition_check_blocks(dem.d_target, dem.p_target, max_block_size=4)

    return ScheduleScore(
        spec=spec,
        depth=spec.depth,
        d_hook_x=d_hx,
        d_hook_z=d_hz,
        d_hook_exact=(ex_x and ex_z),
        num_hooks_x=nh_x,
        num_hooks_z=nh_z,
        proxima_min_ub=prox.min_upper_bound,
        proxima_multiplicity=prox.min_multiplicity,
        proxima_mean=prox.mean_proximity,
        dem_max_cutwidth=prof.max_width,
        dem_mean_cutwidth=prof.mean_width,
        dem_num_cols=int(dem.d_target.shape[1]),
        dem_num_blocks=len(blocks),
        witness=prox.witness,
    )


def _schedule_rank_key(sc: ScheduleScore) -> tuple[int, int, int, int, float, int]:
    """Joint Proxima + Cutwidth ranking key (smaller tuple is strictly better).

    1. Maximize min(d_hook_x, d_hook_z) (exact hook-augmented distance)
    2. Maximize Proxima DEM proximity lower-ceiling (larger min_upper_bound -> higher d_circ)
    3. Minimize multiplicity of minimum-proximity logical faults
    4. Minimize DEM active-check peak frontier cutwidth max |O_t|
    5. Minimize DEM mean frontier cutwidth
    6. Prefer shallower depth on exact tie
    """
    d_hook = min(
        sc.d_hook_x if sc.d_hook_x is not None else 0,
        sc.d_hook_z if sc.d_hook_z is not None else 0,
    )
    # Never inflate missing/unfound proximity (`None`) above a verified distance bound!
    prox_ub = sc.proxima_min_ub if sc.proxima_min_ub is not None else d_hook
    return (
        -d_hook,
        -prox_ub,
        sc.proxima_multiplicity,
        sc.dem_max_cutwidth,
        round(sc.dem_mean_cutwidth, 4),
        sc.depth,
    )


def codesign_bb_schedule(
    code: CSSCode,
    *,
    max_candidates_per_depth: int = 16,
    dem_rounds: int = 2,
    p: float = 0.003,
    noise_model: str = "depolarizing",
    hook_time_limit_sec: float = 1.5,
) -> CodesignResult:
    """Run joint Proxima DEM-proximity + frontier-cutwidth SEC co-design for a BB code."""
    t0 = time.perf_counter()
    cands_d7 = enumerate_valid_monomial_schedules(7, max_candidates=max_candidates_per_depth, include_ibm_ref=True)
    cands_d8 = enumerate_valid_monomial_schedules(8, max_candidates=max_candidates_per_depth, include_ibm_ref=False)

    scores_d7 = [
        evaluate_bb_schedule(
            code,
            spec,
            dem_rounds=dem_rounds,
            p=p,
            noise_model=noise_model,
            hook_time_limit_sec=hook_time_limit_sec,
        )
        for spec in cands_d7
    ]
    scores_d8 = [
        evaluate_bb_schedule(
            code,
            spec,
            dem_rounds=dem_rounds,
            p=p,
            noise_model=noise_model,
            hook_time_limit_sec=hook_time_limit_sec,
        )
        for spec in cands_d8
    ]

    ibm_score = scores_d7[0]
    best_d7 = min(scores_d7, key=_schedule_rank_key)
    best_d8 = min(scores_d8, key=_schedule_rank_key)
    total_valid = len(scores_d7) + len(scores_d8)

    return CodesignResult(
        code_name=code.name,
        ibm_depth7=ibm_score,
        best_depth7=best_d7,
        best_depth8=best_d8,
        candidates_screened=total_valid,
        valid_crosstalk_free_found=total_valid,
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
    )
