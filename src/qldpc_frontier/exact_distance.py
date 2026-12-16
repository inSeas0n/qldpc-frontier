"""Exact GF(2) code-distance, circuit-level DEM distance, and Proxima proximity solvers.

Supports three independent exact solver backends:
1. HiGHS MILP (`scipy.optimize.milp`)
2. OR-Tools CP-SAT (`ortools.sat.python.cp_model`)
3. Z3 SMT (`z3`)

All solvers enforce fail-closed verification: any candidate witness `w` is explicitly checked
against `(H @ w) % 2 == 0` and `((L @ w) % 2).any()`, and `exact=True` is set ONLY when the
backend proves optimality (never on timeout or `z3.unknown`).
"""

from __future__ import annotations

import importlib
import time
from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix

U8Array = NDArray[np.uint8]
F64Array = NDArray[np.float64]


@dataclass(frozen=True)
class DistanceResult:
    """Exact or bounded minimum-weight undetectable logical fault result."""

    exact: bool
    lower_bound: int
    upper_bound: int | None
    witness: U8Array | None
    solver: str
    status: str
    elapsed_ms: float


@dataclass(frozen=True)
class ProximityReport:
    """Proxima DEM-proximity evaluation result across seed faults."""

    min_upper_bound: int | None
    min_multiplicity: int
    mean_proximity: float
    evaluated_seeds: int
    witness: U8Array | None
    seed_bounds: dict[int, int]
    elapsed_ms: float


def verify_logical_witness(h_mat: U8Array, l_mat: U8Array, witness: U8Array) -> tuple[bool, int]:
    """Verify strictly that `witness` has zero syndrome (H w = 0 mod 2) and non-zero logical flip."""
    w = np.bitwise_and(np.asarray(witness, dtype=np.uint8), np.uint8(1))
    syn_ok = not bool(np.any((h_mat @ w) & 1))
    log_flip = bool(np.any((l_mat @ w) & 1))
    wt = int(w.sum())
    return (syn_ok and log_flip), wt


def _build_milp_matrices(
    h_mat: U8Array,
    l_mat: U8Array,
    fixed_ones: tuple[int, ...] = (),
    fixed_zeros: tuple[int, ...] = (),
) -> tuple[Any, Any, Any, Any, int, int, int]:
    """Build exact sparse MILP formulation for min wt(x) s.t. Hx = 0 (mod 2), Lx != 0 (mod 2)."""
    h = np.bitwise_and(np.asarray(h_mat, dtype=np.uint8), np.uint8(1))
    l_arr = np.bitwise_and(np.asarray(l_mat, dtype=np.uint8), np.uint8(1))
    m, n = h.shape
    k = l_arr.shape[0]
    if l_arr.shape[1] != n:
        raise ValueError(f"Column mismatch: H has {n}, L has {l_arr.shape[1]}")

    # Variables: [x (0..n-1), y_check (n..n+m-1), z_log (n+m..n+m+k-1), u_log (n+m+k..n+m+2k-1)]
    n_vars = n + m + 2 * k
    c = np.zeros(n_vars, dtype=np.float64)
    c[:n] = 1.0
    integrality = np.ones(n_vars, dtype=np.int8)

    lb = np.zeros(n_vars, dtype=np.float64)
    ub = np.ones(n_vars, dtype=np.float64)
    for r in range(m):
        deg = int(h[r].sum())
        ub[n + r] = float(deg // 2)
    for j in range(k):
        deg_l = int(l_arr[j].sum())
        ub[n + m + j] = 1.0
        ub[n + m + k + j] = float(deg_l // 2)

    for idx in fixed_ones:
        lb[idx] = 1.0
        ub[idx] = 1.0
    for idx in fixed_zeros:
        lb[idx] = 0.0
        ub[idx] = 0.0

    rows_idx: list[int] = []
    cols_idx: list[int] = []
    vals: list[float] = []
    con_lb: list[float] = []
    con_ub: list[float] = []

    row_cursor = 0
    # Check parity equations: sum_{i in H[r]} x_i - 2 * y_r = 0
    for r in range(m):
        nz = np.flatnonzero(h[r])
        if nz.size == 0:
            continue
        for col in nz:
            rows_idx.append(row_cursor)
            cols_idx.append(int(col))
            vals.append(1.0)
        rows_idx.append(row_cursor)
        cols_idx.append(n + r)
        vals.append(-2.0)
        con_lb.append(0.0)
        con_ub.append(0.0)
        row_cursor += 1

    # Logical parity equations: sum_{i in L[j]} x_i - z_j - 2 * u_j = 0
    for j in range(k):
        nz = np.flatnonzero(l_arr[j])
        for col in nz:
            rows_idx.append(row_cursor)
            cols_idx.append(int(col))
            vals.append(1.0)
        rows_idx.append(row_cursor)
        cols_idx.append(n + m + j)
        vals.append(-1.0)
        rows_idx.append(row_cursor)
        cols_idx.append(n + m + k + j)
        vals.append(-2.0)
        con_lb.append(0.0)
        con_ub.append(0.0)
        row_cursor += 1

    # Non-trivial logical flip: sum_j z_j >= 1
    for j in range(k):
        rows_idx.append(row_cursor)
        cols_idx.append(n + m + j)
        vals.append(1.0)
    con_lb.append(1.0)
    con_ub.append(float(k))
    row_cursor += 1

    a_mat = csc_matrix((vals, (rows_idx, cols_idx)), shape=(row_cursor, n_vars), dtype=np.float64)
    return c, integrality, Bounds(lb, ub), LinearConstraint(a_mat, con_lb, con_ub), n, m, k


def solve_distance_highs(
    h_mat: U8Array,
    l_mat: U8Array,
    *,
    time_limit_sec: float = 30.0,
    fixed_ones: tuple[int, ...] = (),
    fixed_zeros: tuple[int, ...] = (),
    upper_bound_cutoff: int | None = None,
) -> DistanceResult:
    """Solve exact minimum-weight logical fault via SciPy HiGHS MILP."""
    t0 = time.perf_counter()
    h = np.bitwise_and(np.asarray(h_mat, dtype=np.uint8), np.uint8(1))
    l_arr = np.bitwise_and(np.asarray(l_mat, dtype=np.uint8), np.uint8(1))
    if l_arr.shape[0] == 0:
        return DistanceResult(
            exact=True,
            lower_bound=0,
            upper_bound=None,
            witness=None,
            solver="highs",
            status="infeasible_no_logicals",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )

    c, integrality, bounds, constraint, n, _, _ = _build_milp_matrices(
        h, l_arr, fixed_ones=fixed_ones, fixed_zeros=fixed_zeros
    )
    constraints: list[Any] = [constraint]
    if upper_bound_cutoff is not None:
        wt_row = csc_matrix(
            (np.ones(n, dtype=np.float64), (np.zeros(n, dtype=np.int32), np.arange(n))),
            shape=(1, c.shape[0]),
        )
        constraints.append(LinearConstraint(wt_row, -np.inf, float(upper_bound_cutoff)))

    options: dict[str, Any] = {"time_limit": float(time_limit_sec), "mip_rel_gap": 0.0}
    res = milp(
        c=c,
        integrality=integrality,
        bounds=bounds,
        constraints=constraints,
        options=options,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    witness: U8Array | None = None
    ub_val: int | None = None
    if res.x is not None:
        cand = np.bitwise_and(np.rint(res.x[:n]).astype(np.uint8), np.uint8(1))
        ok, wt = verify_logical_witness(h, l_arr, cand)
        if ok:
            witness = cand
            ub_val = wt

    if res.status == 0 and witness is not None and ub_val is not None:
        return DistanceResult(
            exact=True,
            lower_bound=ub_val,
            upper_bound=ub_val,
            witness=witness,
            solver="highs",
            status="optimal",
            elapsed_ms=elapsed_ms,
        )
    if res.status == 2:
        return DistanceResult(
            exact=True,
            lower_bound=0,
            upper_bound=None,
            witness=None,
            solver="highs",
            status="infeasible",
            elapsed_ms=elapsed_ms,
        )

    lb_est = 0
    if getattr(res, "mip_dual_bound", None) is not None and np.isfinite(res.mip_dual_bound):
        lb_est = max(0, int(np.ceil(float(res.mip_dual_bound) - 1e-6)))
    return DistanceResult(
        exact=False,
        lower_bound=lb_est,
        upper_bound=ub_val,
        witness=witness,
        solver="highs",
        status=f"status_{res.status}:{res.message}",
        elapsed_ms=elapsed_ms,
    )


def solve_distance_cpsat(
    h_mat: U8Array,
    l_mat: U8Array,
    *,
    time_limit_sec: float = 30.0,
    num_workers: int = 4,
    fixed_ones: tuple[int, ...] = (),
    fixed_zeros: tuple[int, ...] = (),
    upper_bound_cutoff: int | None = None,
) -> DistanceResult:
    """Solve exact minimum-weight logical fault via OR-Tools CP-SAT."""
    t0 = time.perf_counter()
    cp_model: Any = importlib.import_module("ortools.sat.python.cp_model")
    h = np.bitwise_and(np.asarray(h_mat, dtype=np.uint8), np.uint8(1))
    l_arr = np.bitwise_and(np.asarray(l_mat, dtype=np.uint8), np.uint8(1))
    m, n = h.shape
    k = l_arr.shape[0]
    if k == 0:
        return DistanceResult(
            exact=True,
            lower_bound=0,
            upper_bound=None,
            witness=None,
            solver="cp-sat",
            status="infeasible_no_logicals",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )

    model = cp_model.CpModel()
    x = [model.new_bool_var(f"x_{i}") for i in range(n)]
    for idx in fixed_ones:
        model.add(x[idx] == 1)
    for idx in fixed_zeros:
        model.add(x[idx] == 0)

    for r in range(m):
        nz = np.flatnonzero(h[r])
        if nz.size == 0:
            continue
        y = model.new_int_var(0, int(nz.size // 2), f"y_{r}")
        model.add(sum(x[int(c)] for c in nz) == 2 * y)

    z_vars = [model.new_bool_var(f"z_{j}") for j in range(k)]
    for j in range(k):
        nz = np.flatnonzero(l_arr[j])
        if nz.size == 0:
            model.add(z_vars[j] == 0)
        else:
            u = model.new_int_var(0, int(nz.size // 2), f"u_{j}")
            model.add(sum(x[int(c)] for c in nz) == 2 * u + z_vars[j])

    model.add(sum(z_vars) >= 1)
    if upper_bound_cutoff is not None:
        model.add(sum(x) <= int(upper_bound_cutoff))
    model.minimize(sum(x))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(time_limit_sec)
    solver.parameters.num_search_workers = int(num_workers)
    solver.parameters.random_seed = 42
    status = solver.solve(model)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    witness: U8Array | None = None
    ub_val: int | None = None
    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        cand = np.array([int(solver.value(xi)) for xi in x], dtype=np.uint8)
        ok, wt = verify_logical_witness(h, l_arr, cand)
        if ok:
            witness = cand
            ub_val = wt

    if status == cp_model.OPTIMAL and witness is not None and ub_val is not None:
        return DistanceResult(
            exact=True,
            lower_bound=ub_val,
            upper_bound=ub_val,
            witness=witness,
            solver="cp-sat",
            status="optimal",
            elapsed_ms=elapsed_ms,
        )
    if status == cp_model.INFEASIBLE:
        return DistanceResult(
            exact=True,
            lower_bound=0,
            upper_bound=None,
            witness=None,
            solver="cp-sat",
            status="infeasible",
            elapsed_ms=elapsed_ms,
        )

    lb_val = max(0, int(np.ceil(float(solver.best_objective_bound) - 1e-6)))
    return DistanceResult(
        exact=False,
        lower_bound=lb_val,
        upper_bound=ub_val,
        witness=witness,
        solver="cp-sat",
        status=str(solver.status_name(status)),
        elapsed_ms=elapsed_ms,
    )


def solve_distance_z3(
    h_mat: U8Array,
    l_mat: U8Array,
    *,
    time_limit_sec: float = 30.0,
    max_weight_search: int | None = None,
    fixed_ones: tuple[int, ...] = (),
    fixed_zeros: tuple[int, ...] = (),
) -> DistanceResult:
    """Solve exact minimum-weight logical fault via Z3 incremental cardinality SMT (fail-closed)."""
    t0 = time.perf_counter()
    z3: Any = importlib.import_module("z3")
    h = np.bitwise_and(np.asarray(h_mat, dtype=np.uint8), np.uint8(1))
    l_arr = np.bitwise_and(np.asarray(l_mat, dtype=np.uint8), np.uint8(1))
    m, n = h.shape
    k = l_arr.shape[0]
    if k == 0:
        return DistanceResult(
            exact=True,
            lower_bound=0,
            upper_bound=None,
            witness=None,
            solver="z3",
            status="infeasible_no_logicals",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )

    base = z3.Solver()
    x = [z3.Bool(f"x_{i}") for i in range(n)]
    for idx in fixed_ones:
        base.add(x[idx])
    for idx in fixed_zeros:
        base.add(z3.Not(x[idx]))

    def xor_list(terms: list[Any]) -> Any:
        acc = terms[0]
        for term in terms[1:]:
            acc = z3.Xor(acc, term)
        return acc

    for r in range(m):
        nz = np.flatnonzero(h[r])
        if nz.size > 0:
            base.add(z3.Not(xor_list([x[int(c)] for c in nz])))

    log_flips: list[Any] = []
    for j in range(k):
        nz = np.flatnonzero(l_arr[j])
        if nz.size > 0:
            log_flips.append(xor_list([x[int(c)] for c in nz]))
    if not log_flips:
        return DistanceResult(
            exact=True,
            lower_bound=0,
            upper_bound=None,
            witness=None,
            solver="z3",
            status="infeasible",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )
    base.add(z3.Or(*log_flips))

    w_cap = n if max_weight_search is None else min(n, int(max_weight_search))
    pb_terms = [(xi, 1) for xi in x]
    lower_bound = len(fixed_ones)
    for w in range(max(1, len(fixed_ones)), w_cap + 1):
        rem_ms = int((time_limit_sec - (time.perf_counter() - t0)) * 1000.0)
        if rem_ms <= 0:
            return DistanceResult(
                exact=False,
                lower_bound=lower_bound,
                upper_bound=None,
                witness=None,
                solver="z3",
                status="timeout",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )
        base.push()
        base.set("timeout", rem_ms)
        base.add(z3.PbLe(pb_terms, w))
        chk = base.check()
        if chk == z3.sat:
            model = base.model()
            cand = np.array(
                [1 if z3.is_true(model.eval(xi, model_completion=True)) else 0 for xi in x],
                dtype=np.uint8,
            )
            base.pop()
            ok, wt = verify_logical_witness(h, l_arr, cand)
            if not ok:
                return DistanceResult(
                    exact=False,
                    lower_bound=lower_bound,
                    upper_bound=None,
                    witness=None,
                    solver="z3",
                    status="witness_verification_failed",
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                )
            return DistanceResult(
                exact=True,
                lower_bound=wt,
                upper_bound=wt,
                witness=cand,
                solver="z3",
                status="optimal",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )
        base.pop()
        if chk == z3.unsat:
            lower_bound = w + 1
            continue
        # Fail closed on z3.unknown
        return DistanceResult(
            exact=False,
            lower_bound=lower_bound,
            upper_bound=None,
            witness=None,
            solver="z3",
            status="unknown",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )

    return DistanceResult(
        exact=True,
        lower_bound=lower_bound,
        upper_bound=None,
        witness=None,
        solver="z3",
        status="infeasible_within_cap",
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
    )


def verify_code_distance(
    hx: U8Array,
    hz: U8Array,
    lx: U8Array,
    lz: U8Array,
    *,
    solver: str = "highs",
    time_limit_sec: float = 30.0,
) -> dict[str, DistanceResult]:
    """Compute X-distance (H_Z e_X = 0, L_Z e_X != 0) and Z-distance (H_X e_Z = 0, L_X e_Z != 0)."""
    dispatch = {
        "highs": solve_distance_highs,
        "cp-sat": solve_distance_cpsat,
        "z3": solve_distance_z3,
    }
    if solver not in dispatch:
        raise ValueError(f"Unknown solver {solver!r}; choose from {tuple(dispatch)}")
    fn = dispatch[solver]
    res_x = fn(hz, lz, time_limit_sec=time_limit_sec)
    res_z = fn(hx, lx, time_limit_sec=time_limit_sec)
    return {"X": res_x, "Z": res_z}


# ---------------------------------------------------------------------------
# Z3 SMT Invariant Verifiers (Spec Section 2.2)
# ---------------------------------------------------------------------------


def z3_verify_algebraic_invariants() -> dict[str, Any]:
    """Run live Z3 SMT proofs matching Spec Section 2.2 (all fail-closed on z3.unknown)."""
    z3: Any = importlib.import_module("z3")

    # 1. ZMM16 16-lane XOR-convolution probability conservation (negation must be unsat)
    s1 = z3.Solver()
    q = z3.Real("q")
    p_vars = [z3.Real(f"P_{u}") for u in range(16)]
    s1.add(q >= 0, q <= 1, z3.Sum(p_vars) == 1)
    for pv in p_vars:
        s1.add(pv >= 0)
    # Check across all 16 masks mu in 0..15 simultaneously by asserting any violation exists
    violations = []
    for mu in range(16):
        p_next = [(1 - q) * p_vars[u] + q * p_vars[u ^ mu] for u in range(16)]
        violations.append(z3.Sum(p_next) != 1)
    s1.add(z3.Or(*violations))
    zmm_status = str(s1.check())

    # 2. Pruned coset-mass lower-bound soundness (sum of kept <= full sum)
    s2 = z3.Solver()
    ms = [z3.Real(f"m_{i}") for i in range(8)]
    ks = [z3.Bool(f"k_{i}") for i in range(8)]
    for mv in ms:
        s2.add(mv >= 0)
    kept_sum = z3.Sum([z3.If(ks[i], ms[i], 0) for i in range(8)])
    s2.add(kept_sum > z3.Sum(ms))
    pruned_status = str(s2.check())

    # 3. Weight-6 BB hook-error equivalence bound: w_before + w_after = 6 => min <= 3
    s3 = z3.Solver()
    wb, wa = z3.Ints("wb wa")
    s3.add(wb >= 0, wa >= 0, wb + wa == 6)
    s3.add(z3.If(wa < wb, wa, wb) > 3)
    hook6_status = str(s3.check())

    # 4. Negative control: weight-8 check allows hook weight > 3 (must be sat with wb=4, wa=4)
    s4 = z3.Solver()
    wb2, wa2 = z3.Ints("wb2 wa2")
    s4.add(wb2 >= 0, wa2 >= 0, wb2 + wa2 == 8)
    s4.add(z3.If(wa2 < wb2, wa2, wb2) > 3)
    hook8_chk = s4.check()
    hook8_model = (
        {"wb2": s4.model().eval(wb2).as_long(), "wa2": s4.model().eval(wa2).as_long()} if hook8_chk == z3.sat else None
    )

    return {
        "zmm16_mass_conservation": zmm_status,
        "pruned_coset_lower_bound": pruned_status,
        "weight6_hook_le3": hook6_status,
        "neg_control_weight8_hook_gt3": str(hook8_chk),
        "neg_control_model": hook8_model,
        "all_verified": (
            zmm_status == "unsat" and pruned_status == "unsat" and hook6_status == "unsat" and str(hook8_chk) == "sat"
        ),
    }


# ---------------------------------------------------------------------------
# Proxima Graph-Local DEM Proximity Metric (arXiv:2611.19715 + Lean T4b)
# ---------------------------------------------------------------------------


def _bfs_local_fault_subset(
    d_mat: U8Array,
    seed_col: int,
    max_cols: int,
    max_hops: int = 3,
) -> list[int]:
    """Extract a deterministic graph-local fault neighborhood around `seed_col` in DEM `D`."""
    m, n = d_mat.shape
    if max_cols >= n:
        return list(range(n))

    col_to_dets: list[list[int]] = [np.flatnonzero(d_mat[:, j]).tolist() for j in range(n)]
    det_to_cols: list[list[int]] = [np.flatnonzero(d_mat[i, :]).tolist() for i in range(m)]

    visited_cols: list[int] = [seed_col]
    seen_cols: set[int] = {seed_col}
    seen_dets: set[int] = set()
    q: deque[tuple[int, int]] = deque([(seed_col, 0)])

    while q and len(visited_cols) < max_cols:
        col, hop = q.popleft()
        if hop >= max_hops:
            continue
        for det in col_to_dets[col]:
            if det in seen_dets:
                continue
            seen_dets.add(det)
            for nb_col in det_to_cols[det]:
                if nb_col not in seen_cols:
                    seen_cols.add(nb_col)
                    visited_cols.append(nb_col)
                    if len(visited_cols) >= max_cols:
                        break
                    q.append((nb_col, hop + 1))
            if len(visited_cols) >= max_cols:
                break

    visited_cols.sort()
    return visited_cols


def compute_dem_proximity(
    d_mat: U8Array,
    l_mat: U8Array,
    *,
    seed_cols: list[int] | None = None,
    max_local_cols: int = 96,
    max_hops: int = 3,
    per_seed_time_limit_sec: float = 0.5,
    solver: str = "highs",
) -> ProximityReport:
    """Compute Proxima DEM proximity across seed faults (bounding d_circ from above).

    For each seed fault `f_seed`, solves for the minimum-weight completion `f_comp` within
    the graph-local DEM fault subset `N(f_seed)` such that `f_seed ^ f_comp` is an
    undetectable logical fault (`D f = 0`, `L f != 0`). By Lean T4b (`proxima_proximity_upper_bound`),
    `d_circ <= 1 + wt(f_comp)`.
    """
    t0 = time.perf_counter()
    d_arr = np.bitwise_and(np.asarray(d_mat, dtype=np.uint8), np.uint8(1))
    l_arr = np.bitwise_and(np.asarray(l_mat, dtype=np.uint8), np.uint8(1))
    _, n = d_arr.shape

    if seed_cols is None:
        # Prioritize higher detector-weight (hook) columns deterministically
        col_wts = d_arr.sum(axis=0)
        order = sorted(range(n), key=lambda j: (-int(col_wts[j]), j))
        seeds = order[: min(n, 24)]
    else:
        seeds = list(seed_cols)

    solve_fn = solve_distance_highs if solver == "highs" else solve_distance_cpsat
    seed_bounds: dict[int, int] = {}
    best_ub: int | None = None
    best_witness: U8Array | None = None

    for seed in seeds:
        local_cols = _bfs_local_fault_subset(d_arr, seed, max_cols=max_local_cols, max_hops=max_hops)
        seed_local = local_cols.index(seed)
        d_sub = d_arr[:, local_cols]
        l_sub = l_arr[:, local_cols]
        # Keep only rows that touch the local subset (other rows are identically zero on local_cols)
        active_rows = np.flatnonzero(d_sub.any(axis=1))
        d_sub_active = d_sub[active_rows]

        res = solve_fn(
            d_sub_active,
            l_sub,
            time_limit_sec=per_seed_time_limit_sec,
            fixed_ones=(seed_local,),
            upper_bound_cutoff=best_ub,
        )
        if res.upper_bound is not None and res.witness is not None:
            full_w = np.zeros(n, dtype=np.uint8)
            full_w[local_cols] = res.witness
            ok, wt = verify_logical_witness(d_arr, l_arr, full_w)
            if ok:
                seed_bounds[seed] = wt
                if best_ub is None or wt < best_ub:
                    best_ub = wt
                    best_witness = full_w

    if seed_bounds and best_ub is not None:
        min_mult = sum(1 for v in seed_bounds.values() if v == best_ub)
        mean_prox = float(np.mean(list(seed_bounds.values())))
    else:
        min_mult = 0
        mean_prox = float("inf")

    return ProximityReport(
        min_upper_bound=best_ub,
        min_multiplicity=min_mult,
        mean_proximity=mean_prox,
        evaluated_seeds=len(seeds),
        witness=best_witness,
        seed_bounds=seed_bounds,
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
    )
