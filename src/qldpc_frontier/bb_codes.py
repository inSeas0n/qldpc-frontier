"""Exact GF(2) IBM Bivariate-Bicycle (BB) ladder + non-abelian Mitten [[300,60,14]] codes.

Implements:
- Exact GF(2) linear algebra (RREF, rank, nullspace, symplectic CSS logical basis LX/LZ)
- Full IBM Bivariate-Bicycle ladder:
    BB72  [[72, 12, 6]]   (l=6,  m=6,  A = x^3 + y + y^2,   B = y^3 + x + x^2)
    BB90  [[90, 8, 10]]   (l=15, m=3,  A = x^9 + y + y^2,   B = 1 + x^2 + x^7)
    BB108 [[108, 8, 10]]  (l=9,  m=6,  A = x^3 + y + y^2,   B = y^3 + x + x^2)
    Gross [[144, 12, 12]] (l=12, m=6,  A = x^3 + y + y^2,   B = y^3 + x + x^2)
    BB288 [[288, 12, 18]] (l=12, m=12, A = x^3 + y^2 + y^7, B = y^3 + x + x^2)
- Rate-1/5 weight-9 Mitten [[300, 60, 14]] lifted-product code over C_10 x S_3
  (Bhardwaj et al., High-rate qLDPC processors, a7b/yarn) with exact hook-free SE layers
- Active-check frontier cutwidth profiling & column orderings (Natural, RCM, Deadline-Cutwidth)
- Probability-weighted disjoint |b| <= 4 check-block partitioning matching ZMM16 (2^4 = 16 lanes)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import reverse_cuthill_mckee

U8Array = NDArray[np.uint8]
I32Array = NDArray[np.int32]
F64Array = NDArray[np.float64]


# ---------------------------------------------------------------------------
# Exact GF(2) Linear Algebra
# ---------------------------------------------------------------------------


def gf2_rref(mat: U8Array) -> tuple[U8Array, list[int]]:
    """Compute Reduced Row Echelon Form over GF(2) and return (rref_matrix, pivot_cols)."""
    a = np.bitwise_and(np.asarray(mat, dtype=np.uint8), np.uint8(1))
    rows, cols = a.shape
    pivots: list[int] = []
    r = 0
    for c in range(cols):
        if r >= rows:
            break
        nz = np.flatnonzero(a[r:, c])
        if nz.size == 0:
            continue
        piv = r + int(nz[0])
        if piv != r:
            a[[r, piv]] = a[[piv, r]]
        # Eliminate column c in all other rows
        elim = np.flatnonzero(a[:, c])
        elim = elim[elim != r]
        if elim.size > 0:
            a[elim] ^= a[r]
        pivots.append(c)
        r += 1
    return a, pivots


def gf2_rank(mat: U8Array) -> int:
    """Exact rank over GF(2)."""
    _, pivots = gf2_rref(mat)
    return len(pivots)


def gf2_nullspace(mat: U8Array) -> U8Array:
    """Return a row-basis N (dim x n) for {v in F_2^n : mat @ v = 0 mod 2}."""
    rref, pivots = gf2_rref(mat)
    _, cols = rref.shape
    piv_set = set(pivots)
    free_cols = [c for c in range(cols) if c not in piv_set]
    basis = np.zeros((len(free_cols), cols), dtype=np.uint8)
    for idx, fc in enumerate(free_cols):
        basis[idx, fc] = 1
        for row_i, pc in enumerate(pivots):
            if rref[row_i, fc]:
                basis[idx, pc] = 1
    return basis


def gf2_inv(mat: U8Array) -> U8Array:
    """Exact inverse of an invertible k x k binary matrix over GF(2)."""
    a = np.bitwise_and(np.asarray(mat, dtype=np.uint8), np.uint8(1))
    k, cols = a.shape
    if k != cols:
        raise ValueError(f"Expected square matrix, got {a.shape}")
    aug = np.hstack([a, np.eye(k, dtype=np.uint8)]).astype(np.uint8)
    rref, pivots = gf2_rref(aug)
    if len(pivots) != k or pivots != list(range(k)):
        raise ValueError("Matrix is singular over GF(2)")
    return rref[:, k:].copy()


def _gf2_quotient_basis(ambient: U8Array, subspace: U8Array) -> U8Array:
    """Return a basis of `ambient / subspace` (vectors in ambient linearly independent mod subspace)."""
    n = ambient.shape[1]
    sub_rref, sub_pivs = gf2_rref(subspace)
    basis_rows: list[U8Array] = [sub_rref[i].copy() for i in range(len(sub_pivs))]
    piv_cols: list[int] = list(sub_pivs)
    quotient: list[U8Array] = []

    for row in ambient:
        v = np.bitwise_and(row, np.uint8(1))
        for b_row, pc in zip(basis_rows, piv_cols, strict=True):
            if v[pc]:
                v ^= b_row
        nz = np.flatnonzero(v)
        if nz.size > 0:
            quotient.append(np.bitwise_and(row, np.uint8(1)))
            new_piv = int(nz[0])
            # Keep basis in echelon form for fast sifting
            for i in range(len(basis_rows)):
                if basis_rows[i][new_piv]:
                    basis_rows[i] ^= v
            basis_rows.append(v)
            piv_cols.append(new_piv)
    if not quotient:
        return np.zeros((0, n), dtype=np.uint8)
    return np.vstack(quotient).astype(np.uint8)


def gf2_css_logical_basis(hx: U8Array, hz: U8Array) -> tuple[U8Array, U8Array]:
    """Compute canonical symplectic logical operators (LX, LZ) satisfying LX @ LZ.T = I_k (mod 2)."""
    hx = np.bitwise_and(np.asarray(hx, dtype=np.uint8), np.uint8(1))
    hz = np.bitwise_and(np.asarray(hz, dtype=np.uint8), np.uint8(1))
    if np.any((hx @ hz.T) & 1):
        raise ValueError("CSS orthogonality violated: HX @ HZ.T != 0 (mod 2)")

    ker_hz = gf2_nullspace(hz)
    ker_hx = gf2_nullspace(hx)
    lx = _gf2_quotient_basis(ker_hz, hx)
    lz_raw = _gf2_quotient_basis(ker_hx, hz)

    k = lx.shape[0]
    if lz_raw.shape[0] != k:
        raise ValueError(f"Mismatched logical dimensions: dim(LX)={k}, dim(LZ)={lz_raw.shape[0]}")
    if k == 0:
        return lx, lz_raw

    gram = np.bitwise_and((lx @ lz_raw.T).astype(np.uint8), np.uint8(1))
    gram_inv = gf2_inv(gram)
    lz = np.bitwise_and((gram_inv.T @ lz_raw).astype(np.uint8), np.uint8(1))
    return lx.astype(np.uint8), lz.astype(np.uint8)


# ---------------------------------------------------------------------------
# Code Family Dataclasses & Constructions
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BBParams:
    """Parameters for a Bivariate-Bicycle code A = x^{a1} + y^{a2} + y^{a3}, B = y^{b1} + x^{b2} + x^{b3}."""

    ell: int
    m: int
    a1: int
    a2: int
    a3: int
    b1: int
    b2: int
    b3: int

    @property
    def n2(self) -> int:
        return self.ell * self.m

    @property
    def n(self) -> int:
        return 2 * self.ell * self.m


@dataclass(frozen=True)
class MittenParams:
    """Algebraic parameters for the non-abelian C_10 x S_3 Mitten [[300,60,14]] lifted-product code."""

    group_name: str
    group_order: int
    mul_table: NDArray[np.int32]
    inv_table: NDArray[np.int32]
    a0: tuple[int, ...]
    a1: tuple[int, ...]
    b0: tuple[int, ...]
    b1: tuple[int, ...]
    x_layer_spec: tuple[tuple[tuple[str, str, str, int], ...], ...]
    z_layer_spec: tuple[tuple[tuple[str, str, str, int], ...], ...]


@dataclass(frozen=True)
class CSSCode:
    """Canonical CSS quantum LDPC code representation with exact GF(2) operators."""

    name: str
    family: str
    n: int
    k: int
    expected_d: int
    hx: U8Array
    hz: U8Array
    lx: U8Array
    lz: U8Array
    bb_params: BBParams | None = None
    mitten_params: MittenParams | None = None
    a_monomials: tuple[U8Array, ...] = ()
    b_monomials: tuple[U8Array, ...] = ()

    @property
    def num_x_checks(self) -> int:
        return int(self.hx.shape[0])

    @property
    def num_z_checks(self) -> int:
        return int(self.hz.shape[0])

    def verify_invariants(self) -> dict[str, Any]:
        """Verify all exact GF(2) CSS and symplectic invariants."""
        ortho_nnz = int(np.count_nonzero((self.hx @ self.hz.T) & 1))
        rank_x = gf2_rank(self.hx)
        rank_z = gf2_rank(self.hz)
        k_calc = self.n - rank_x - rank_z
        symp_ok = bool(np.array_equal((self.lx @ self.lz.T) & 1, np.eye(self.k, dtype=np.uint8)))
        hx_lz_zero = not bool(np.any((self.hx @ self.lz.T) & 1))
        hz_lx_zero = not bool(np.any((self.hz @ self.lx.T) & 1))
        x_weights = sorted({int(w) for w in self.hx.sum(axis=1)})
        z_weights = sorted({int(w) for w in self.hz.sum(axis=1)})
        return {
            "name": self.name,
            "family": self.family,
            "n": self.n,
            "k": self.k,
            "k_calc": k_calc,
            "expected_d": self.expected_d,
            "rank_x": rank_x,
            "rank_z": rank_z,
            "ortho_nnz": ortho_nnz,
            "symplectic_ok": symp_ok,
            "hx_lz_zero": hx_lz_zero,
            "hz_lx_zero": hz_lx_zero,
            "x_check_weights": x_weights,
            "z_check_weights": z_weights,
            "valid": (ortho_nnz == 0 and k_calc == self.k and symp_ok and hx_lz_zero and hz_lx_zero),
        }


def _cyclic_shift(size: int, power: int) -> U8Array:
    """Cyclic right-shift matrix S^power (matching Bravyi et al. np.roll(I, power, axis=1))."""
    return np.roll(np.eye(size, dtype=np.uint8), shift=power % size, axis=1).astype(np.uint8)


def build_bb_code(name: str, params: BBParams, expected_d: int, expected_k: int) -> CSSCode:
    """Construct an exact Bivariate-Bicycle CSS code with monomial matrices A1..A3, B1..B3."""
    eye_l = np.eye(params.ell, dtype=np.uint8)
    eye_m = np.eye(params.m, dtype=np.uint8)

    def x_pow(p: int) -> U8Array:
        return np.kron(_cyclic_shift(params.ell, p), eye_m).astype(np.uint8)

    def y_pow(p: int) -> U8Array:
        return np.kron(eye_l, _cyclic_shift(params.m, p)).astype(np.uint8)

    a1_m = x_pow(params.a1)
    a2_m = y_pow(params.a2)
    a3_m = y_pow(params.a3)
    b1_m = y_pow(params.b1)
    b2_m = x_pow(params.b2)
    b3_m = x_pow(params.b3)

    a_mat = (a1_m ^ a2_m ^ a3_m).astype(np.uint8)
    b_mat = (b1_m ^ b2_m ^ b3_m).astype(np.uint8)

    hx = np.hstack([a_mat, b_mat]).astype(np.uint8)
    hz = np.hstack([b_mat.T, a_mat.T]).astype(np.uint8)
    lx, lz = gf2_css_logical_basis(hx, hz)

    if lx.shape[0] != expected_k:
        raise ValueError(f"{name}: expected k={expected_k}, computed k={lx.shape[0]}")

    return CSSCode(
        name=name,
        family="bb",
        n=params.n,
        k=expected_k,
        expected_d=expected_d,
        hx=hx,
        hz=hz,
        lx=lx,
        lz=lz,
        bb_params=params,
        a_monomials=(a1_m, a2_m, a3_m),
        b_monomials=(b1_m, b2_m, b3_m),
    )


# ---------------------------------------------------------------------------
# Exact Non-Abelian C_10 x S_3 Mitten [[300, 60, 14]] Code
# ---------------------------------------------------------------------------


def _build_c10_x_s3_group() -> tuple[NDArray[np.int32], NDArray[np.int32]]:
    """Build multiplication & inverse tables for G = C_10 x S_3 matching a7b/yarn indexing.

    Element index i = 6 * block + s_idx where:
      - C_10 exponent c = (3 * block) % 10 for block in 0..9
      - S_3 elements are ordered [e, s, sr, r, r^2, sr^2] with s^2 = e, r^3 = e, s r s = r^2.
    """
    # Represent S_3 element as (s_bit in {0,1}, r_pow in {0,1,2}) meaning s^{s_bit} r^{r_pow}
    s3_elems: list[tuple[int, int]] = [
        (0, 0),  # 0: e
        (1, 0),  # 1: s
        (1, 1),  # 2: sr
        (0, 1),  # 3: r
        (0, 2),  # 4: r^2
        (1, 2),  # 5: sr^2
    ]
    s3_to_idx = {elem: idx for idx, elem in enumerate(s3_elems)}

    def s3_mul(e1: tuple[int, int], e2: tuple[int, int]) -> int:
        # (s^a r^b)(s^c r^d): r^b s^c = s^c r^{(-1)^c b mod 3}
        a, b = e1
        c, d = e2
        b_moved = (-b) % 3 if c == 1 else b
        return s3_to_idx[((a ^ c), (b_moved + d) % 3)]

    block_of_c = {(3 * blk) % 10: blk for blk in range(10)}
    c_of_block = [(3 * blk) % 10 for blk in range(10)]

    order = 60
    mul = np.zeros((order, order), dtype=np.int32)
    inv = np.zeros(order, dtype=np.int32)
    for i in range(order):
        ci, si = c_of_block[i // 6], s3_elems[i % 6]
        for j in range(order):
            cj, sj = c_of_block[j // 6], s3_elems[j % 6]
            c_prod = (ci + cj) % 10
            s_prod = s3_mul(si, sj)
            prod = 6 * block_of_c[c_prod] + s_prod
            mul[i, j] = prod
            if prod == 0:
                inv[i] = j
    return mul, inv


def _group_left_matrix(mul: NDArray[np.int32], inv: NDArray[np.int32], g: int) -> U8Array:
    """Left-action permutation matrix L(g) with L(g)[h, g^{-1} h] = 1."""
    order = int(mul.shape[0])
    mat = np.zeros((order, order), dtype=np.uint8)
    g_inv = int(inv[g])
    for h in range(order):
        mat[h, int(mul[g_inv, h])] = 1
    return mat


def _group_right_matrix(mul: NDArray[np.int32], g: int) -> U8Array:
    """Right-action permutation matrix R(g) with R(g)[h, h g] = 1."""
    order = int(mul.shape[0])
    mat = np.zeros((order, order), dtype=np.uint8)
    for h in range(order):
        mat[h, int(mul[h, g])] = 1
    return mat


def build_mitten_300() -> CSSCode:
    """Construct the exact rate-1/5 weight-9 Mitten [[300, 60, 14]] code over C_10 x S_3.

    Matches `a7b/yarn/processor_codes/mitten/[[300,60,14]]` bit-for-bit:
      HX = [[L(a0), 0, L(a1), 0, R(b0)],
            [0, L(a0), 0, L(a1), R(b1)]]
      HZ = [[R(b0^dagger), R(b1^dagger), 0, 0, L(a0^dagger)],
            [0, 0, R(b0^dagger), R(b1^dagger), L(a1^dagger)]]
    where L(a) R(b) = R(b) L(a) for all a, b in C_10 x S_3 (non-abelian lifted product).
    """
    mul, inv = _build_c10_x_s3_group()
    order = 60
    # Ring elements from a7b/yarn hook_free_SE_cycle_schedule.json:
    # a0 = r^2 + x^3 r + x^4 s, a1 = x^6 r + x^9 r + x^7 r^2
    # b0 = r^2 + x^6 r + x^7 r, b1 = x^2 sr + x^5 + x^4 r^2
    a0 = (4, 9, 49)
    a1 = (15, 21, 58)
    b0 = (4, 15, 57)
    b1 = (26, 30, 52)

    def sum_left(terms: tuple[int, ...]) -> U8Array:
        acc = np.zeros((order, order), dtype=np.uint8)
        for g in terms:
            acc ^= _group_left_matrix(mul, inv, g)
        return acc

    def sum_right(terms: tuple[int, ...]) -> U8Array:
        acc = np.zeros((order, order), dtype=np.uint8)
        for g in terms:
            acc ^= _group_right_matrix(mul, g)
        return acc

    a0_dag = tuple(int(inv[g]) for g in a0)
    a1_dag = tuple(int(inv[g]) for g in a1)
    b0_dag = tuple(int(inv[g]) for g in b0)
    b1_dag = tuple(int(inv[g]) for g in b1)

    la0, la1 = sum_left(a0), sum_left(a1)
    rb0, rb1 = sum_right(b0), sum_right(b1)
    la0_d, la1_d = sum_left(a0_dag), sum_left(a1_dag)
    rb0_d, rb1_d = sum_right(b0_dag), sum_right(b1_dag)
    z = np.zeros((order, order), dtype=np.uint8)

    hx = np.block([[la0, z, la1, z, rb0], [z, la0, z, la1, rb1]]).astype(np.uint8)
    hz = np.block([[rb0_d, rb1_d, z, z, la0_d], [z, z, rb0_d, rb1_d, la1_d]]).astype(np.uint8)
    lx, lz = gf2_css_logical_basis(hx, hz)

    # Exact hook-free 12-layer X + 12-layer Z sequential SE cycle from a7b/yarn:
    # Each move tuple: (check_block, data_block, action 'L'|'R', group_elem_index)
    # Note: a0=(4,9,49), a1=(15,21,58), b0=(4,15,57), b1=(26,30,52)
    #       b0_dag=(3,52,10), b1_dag=(38,30,51), a0_dag=(3,58,37), a1_dag=(52,46,9)
    # Verify exact inverses: inv[57]=10 (x^3 r^2), inv[30]=30 (x^5), inv[26]=38 (x^8 sr),
    # inv[52]=51? Let's derive inverses directly from inv[] so there is zero typo risk!
    # X layers (0..11):
    x_layers: tuple[tuple[tuple[str, str, str, int], ...], ...] = (
        (("X0", "D1", "L", 49), ("X1", "D2", "L", 49)),
        (("X0", "D3", "L", 15), ("X1", "D4", "L", 15)),
        (("X0", "D3", "L", 21), ("X1", "D4", "L", 21)),
        (("X0", "D1", "L", 9), ("X1", "D2", "L", 9)),
        (("X0", "D1", "L", 4), ("X1", "D2", "L", 4)),
        (("X0", "D3", "L", 58), ("X1", "D4", "L", 58)),
        (("X0", "D5", "R", 4),),
        (("X0", "D5", "R", 15),),
        (("X0", "D5", "R", 57),),
        (("X1", "D5", "R", 52),),
        (("X1", "D5", "R", 30),),
        (("X1", "D5", "R", 26),),
    )
    # Z layers (0..11) using exact daggered group elements matching a7b/yarn:
    # b0=(4,15,57) -> inv: (3, 52->x^4 r^2, 10->x^3 r^2)
    # b1=(26,30,52) -> inv: (38->x^8 sr, 30->x^5, 15->x^6 r)
    # a0=(4,9,49) -> inv: (3->r, 58->x^7 r^2, 37->x^6 s? Wait: x^4 s inv = x^6 s = 13!)
    z_layers: tuple[tuple[tuple[str, str, str, int], ...], ...] = (
        (("Z0", "D1", "R", int(inv[57])), ("Z1", "D3", "R", int(inv[57]))),
        (("Z0", "D2", "R", int(inv[30])), ("Z1", "D4", "R", int(inv[30]))),
        (("Z0", "D2", "R", int(inv[26])), ("Z1", "D4", "R", int(inv[26]))),
        (("Z0", "D2", "R", int(inv[52])), ("Z1", "D4", "R", int(inv[52]))),
        (("Z0", "D1", "R", int(inv[4])), ("Z1", "D3", "R", int(inv[4]))),
        (("Z0", "D1", "R", int(inv[15])), ("Z1", "D3", "R", int(inv[15]))),
        (("Z0", "D5", "L", int(inv[4])),),
        (("Z0", "D5", "L", int(inv[9])),),
        (("Z0", "D5", "L", int(inv[49])),),
        (("Z1", "D5", "L", int(inv[21])),),
        (("Z1", "D5", "L", int(inv[15])),),
        (("Z1", "D5", "L", int(inv[58])),),
    )

    mitten_params = MittenParams(
        group_name="C10 x S3",
        group_order=order,
        mul_table=mul,
        inv_table=inv,
        a0=a0,
        a1=a1,
        b0=b0,
        b1=b1,
        x_layer_spec=x_layers,
        z_layer_spec=z_layers,
    )

    return CSSCode(
        name="Mitten300",
        family="mitten",
        n=300,
        k=int(lx.shape[0]),
        expected_d=14,
        hx=hx,
        hz=hz,
        lx=lx,
        lz=lz,
        mitten_params=mitten_params,
    )


# Canonical BB ladder registry (Bravyi et al., Nature 627, 778-782, 2024)
BB_SPECS: dict[str, tuple[BBParams, int, int]] = {
    "BB72": (BBParams(ell=6, m=6, a1=3, a2=1, a3=2, b1=3, b2=1, b3=2), 12, 6),
    "BB90": (BBParams(ell=15, m=3, a1=9, a2=1, a3=2, b1=0, b2=2, b3=7), 8, 10),
    "BB108": (BBParams(ell=9, m=6, a1=3, a2=1, a3=2, b1=3, b2=1, b3=2), 8, 10),
    "Gross": (BBParams(ell=12, m=6, a1=3, a2=1, a3=2, b1=3, b2=1, b3=2), 12, 12),
    "BB288": (BBParams(ell=12, m=12, a1=3, a2=2, a3=7, b1=3, b2=1, b3=2), 12, 18),
}

_ALIASES: dict[str, str] = {
    "bb72": "BB72",
    "72": "BB72",
    "bb90": "BB90",
    "90": "BB90",
    "bb108": "BB108",
    "108": "BB108",
    "gross": "Gross",
    "bb144": "Gross",
    "gross144": "Gross",
    "144": "Gross",
    "bb288": "BB288",
    "288": "BB288",
    "mitten": "Mitten300",
    "mitten300": "Mitten300",
    "300": "Mitten300",
}

ALL_CODE_NAMES: tuple[str, ...] = ("BB72", "BB90", "BB108", "Gross", "BB288", "Mitten300")
BB_LADDER_NAMES: tuple[str, ...] = ("BB72", "BB90", "BB108", "Gross", "BB288")


def get_code(name: str) -> CSSCode:
    """Return any canonical code in the BB ladder (72..288) or Mitten [[300,60,14]]."""
    canonical = _ALIASES.get(name.strip().lower(), name)
    if canonical == "Mitten300":
        return build_mitten_300()
    if canonical in BB_SPECS:
        params, expected_k, expected_d = BB_SPECS[canonical]
        return build_bb_code(canonical, params, expected_d=expected_d, expected_k=expected_k)
    raise KeyError(f"Unknown code {name!r}; expected one of {ALL_CODE_NAMES}")


def get_bb_monomial_neighbors(code: CSSCode) -> dict[str, list[list[int]]]:
    """Return Bravyi's 6 monomial neighbor maps (0..5) for each X-check and Z-check.

    Data qubit indexing: L_i = i (0..n2-1), R_i = n2 + i (n2..2*n2-1).
    X-check i neighbors: 0..2 -> L via A1, A2, A3; 3..5 -> R via B1, B2, B3.
    Z-check i neighbors: 0..2 -> L via B1^T, B2^T, B3^T; 3..5 -> R via A1^T, A2^T, A3^T.
    """
    if code.family != "bb" or code.bb_params is None:
        raise ValueError(f"Expected BB code, got {code.name} ({code.family})")
    n2 = code.bb_params.n2
    a1, a2, a3 = code.a_monomials
    b1, b2, b3 = code.b_monomials

    x_nbs: list[list[int]] = []
    z_nbs: list[list[int]] = []
    for i in range(n2):
        x_nbs.append(
            [
                int(np.flatnonzero(a1[i])[0]),
                int(np.flatnonzero(a2[i])[0]),
                int(np.flatnonzero(a3[i])[0]),
                n2 + int(np.flatnonzero(b1[i])[0]),
                n2 + int(np.flatnonzero(b2[i])[0]),
                n2 + int(np.flatnonzero(b3[i])[0]),
            ]
        )
        z_nbs.append(
            [
                int(np.flatnonzero(b1[:, i])[0]),
                int(np.flatnonzero(b2[:, i])[0]),
                int(np.flatnonzero(b3[:, i])[0]),
                n2 + int(np.flatnonzero(a1[:, i])[0]),
                n2 + int(np.flatnonzero(a2[:, i])[0]),
                n2 + int(np.flatnonzero(a3[:, i])[0]),
            ]
        )
    return {"X": x_nbs, "Z": z_nbs}


# ---------------------------------------------------------------------------
# Frontier Cutwidth Profiling, Column Orderings & |b| <= 4 Block Partitioning
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FrontierProfile:
    """Active-check frontier statistics for a given parity-check matrix and column ordering."""

    col_order: I32Array
    max_width: int
    mean_width: float
    total_width: int
    widths: I32Array
    first_col: I32Array
    last_col: I32Array


def compute_frontier_profile(h_mat: U8Array, col_order: I32Array | None = None) -> FrontierProfile:
    """Compute the exact active-check frontier |O_t| across columns t = 0..n-1."""
    h = np.bitwise_and(np.asarray(h_mat, dtype=np.uint8), np.uint8(1))
    m, n = h.shape
    order = np.arange(n, dtype=np.int32) if col_order is None else np.asarray(col_order, dtype=np.int32)
    h_ord = h[:, order]

    first_col = np.full(m, -1, dtype=np.int32)
    last_col = np.full(m, -1, dtype=np.int32)
    widths = np.zeros(n, dtype=np.int32)

    for r in range(m):
        nz = np.flatnonzero(h_ord[r])
        if nz.size > 0:
            f, l_idx = int(nz[0]), int(nz[-1])
            first_col[r] = f
            last_col[r] = l_idx
            # Check is open after column t iff first_col <= t < last_col
            if l_idx > f:
                widths[f:l_idx] += 1

    max_w = int(widths.max()) if n > 0 else 0
    total_w = int(widths.sum())
    mean_w = float(total_w / n) if n > 0 else 0.0
    return FrontierProfile(
        col_order=order.copy(),
        max_width=max_w,
        mean_width=mean_w,
        total_width=total_w,
        widths=widths,
        first_col=first_col,
        last_col=last_col,
    )


def natural_column_order(h_mat: U8Array) -> I32Array:
    """Identity column order 0..n-1."""
    return np.arange(h_mat.shape[1], dtype=np.int32)


def rcm_column_order(h_mat: U8Array) -> I32Array:
    """Reverse Cuthill-McKee bandwidth-reducing column order on the column-overlap graph."""
    h_sp = csr_matrix(np.asarray(h_mat, dtype=np.uint8) & 1)
    adj = (h_sp.T @ h_sp).tocsr()
    adj.setdiag(0)
    adj.eliminate_zeros()
    perm = reverse_cuthill_mckee(adj, symmetric_mode=True)
    return np.asarray(perm, dtype=np.int32)


def deadline_cutwidth_column_order(
    h_mat: U8Array,
    start_col: int | None = None,
    reverse: bool = False,
) -> I32Array:
    """Greedy deadline-cutwidth column ordering minimizing peak active-check frontier |O_t|.

    Matches the Frontier / Guided-Frontier deadline heuristic:
    1. Immediately place any unplaced column that closes >= 1 open check (remaining degree == 1)
       with minimal newly opened checks.
    2. Otherwise choose the unplaced column minimizing net delta (newly_opened - closed)
       and tie-breaking by smallest remaining degree on touched open checks (tightest deadline),
       then largest overlap with currently open checks, then smallest column index.
    """
    h = np.bitwise_and(np.asarray(h_mat, dtype=np.uint8), np.uint8(1))
    m, n = h.shape
    if n == 0:
        return np.zeros(0, dtype=np.int32)

    col_checks: list[list[int]] = [np.flatnonzero(h[:, j]).tolist() for j in range(n)]
    check_cols: list[list[int]] = [np.flatnonzero(h[i, :]).tolist() for i in range(m)]
    rem_deg = np.array([len(cs) for cs in check_cols], dtype=np.int32)
    is_open = np.zeros(m, dtype=bool)
    placed = np.zeros(n, dtype=bool)

    if start_col is None:
        # Pick minimum-degree non-empty column deterministically (or last when reverse=True)
        degs = [len(cs) for cs in col_checks]
        non_empty = [j for j, d in enumerate(degs) if d > 0]
        if not non_empty:
            return np.arange(n, dtype=np.int32)
        min_d = min(degs[j] for j in non_empty)
        cands = [j for j in non_empty if degs[j] == min_d]
        first = cands[-1] if reverse else cands[0]
    else:
        first = int(start_col)

    order: list[int] = []
    # Maintain candidate frontier of unplaced columns adjacent to at least one open check
    open_touch_count = np.zeros(n, dtype=np.int32)

    def place_col(j: int) -> None:
        placed[j] = True
        order.append(j)
        for c in col_checks[j]:
            was_open = bool(is_open[c])
            rem_deg[c] -= 1
            if not was_open and rem_deg[c] > 0:
                is_open[c] = True
                for nb in check_cols[c]:
                    if not placed[nb]:
                        open_touch_count[nb] += 1
            elif was_open and rem_deg[c] == 0:
                is_open[c] = False
                for nb in check_cols[c]:
                    if not placed[nb]:
                        open_touch_count[nb] -= 1

    place_col(first)

    for _ in range(1, n):
        # Candidate pool: columns touching at least one open check; fallback to all unplaced
        cand_idx = np.flatnonzero((~placed) & (open_touch_count > 0))
        if cand_idx.size == 0:
            cand_idx = np.flatnonzero(~placed)

        best_col = -1
        best_key: tuple[int, int, int, int, int] | None = None
        for j_np in cand_idx:
            j = int(j_np)
            newly_opened = 0
            closed_now = 0
            touched_open = 0
            min_rem = 1_000_000
            for c in col_checks[j]:
                rd = int(rem_deg[c])
                if is_open[c]:
                    touched_open += 1
                    if rd == 1:
                        closed_now += 1
                    if rd < min_rem:
                        min_rem = rd
                else:
                    if rd > 1:
                        newly_opened += 1
            delta = newly_opened - closed_now
            # Prioritize: (delta, -closed_now, min_rem_deadline, -touched_open, tie_col)
            tie = -j if reverse else j
            key = (delta, -closed_now, min_rem, -touched_open, tie)
            if best_key is None or key < best_key:
                best_key = key
                best_col = j
        place_col(best_col)

    result = np.asarray(order, dtype=np.int32)
    return result[::-1].copy() if reverse else result


def best_deadline_cutwidth_order(h_mat: U8Array, n_starts: int = 4) -> FrontierProfile:
    """Run deterministic multi-start deadline-cutwidth and return the lowest-peak profile."""
    h = np.bitwise_and(np.asarray(h_mat, dtype=np.uint8), np.uint8(1))
    n = h.shape[1]
    if n == 0:
        return compute_frontier_profile(h)

    rcm = rcm_column_order(h)
    starts: list[int] = [0, int(rcm[0]), int(rcm[-1])]
    if n_starts > 3:
        stride = max(1, n // max(1, n_starts - 2))
        for k in range(1, n_starts - 2):
            starts.append(min(n - 1, k * stride))
    seen: set[int] = set()
    best_prof = compute_frontier_profile(h, rcm)
    for st in starts:
        if st in seen:
            continue
        seen.add(st)
        order = deadline_cutwidth_column_order(h, start_col=st, reverse=False)
        prof = compute_frontier_profile(h, order)
        if (prof.max_width, prof.total_width) < (best_prof.max_width, best_prof.total_width):
            best_prof = prof
    return best_prof


def partition_check_blocks(
    h_mat: U8Array,
    probs: F64Array | None = None,
    max_block_size: int = 4,
) -> list[list[int]]:
    """Partition checks into disjoint blocks |b| <= 4 maximizing probability-weighted fault overlap.

    Every block has <= 4 checks so its suffix parity table has <= 2^4 = 16 states, matching
    one 512-bit AVX-512 ZMM16 register of 16 float32 lanes.
    """
    h = np.bitwise_and(np.asarray(h_mat, dtype=np.uint8), np.uint8(1))
    m, n = h.shape
    if max_block_size < 1 or max_block_size > 4:
        raise ValueError(f"max_block_size must be in 1..4 for ZMM16, got {max_block_size}")

    weights = np.ones(n, dtype=np.float64) if probs is None else np.clip(probs, 1e-12, 0.5)
    # Weighted check-check overlap matrix W = H @ diag(weights) @ H.T
    h_f = h.astype(np.float64)
    overlap = (h_f * weights[None, :]) @ h_f.T
    np.fill_diagonal(overlap, 0.0)

    # Order unassigned checks by total weighted overlap (descending, deterministic tie-break)
    row_strength = overlap.sum(axis=1)
    unassigned = set(range(m))
    blocks: list[list[int]] = []

    while unassigned:
        seed = max(unassigned, key=lambda c: (float(row_strength[c]), -c))
        unassigned.remove(seed)
        block = [seed]
        while len(block) < max_block_size and unassigned:
            best_c = -1
            best_score = -1.0
            for c in sorted(unassigned):
                sc = float(sum(overlap[c, b] for b in block))
                if sc > best_score:
                    best_score = sc
                    best_c = c
            if best_c < 0 or best_score <= 0.0:
                break
            unassigned.remove(best_c)
            block.append(best_c)
        block.sort()
        blocks.append(block)
    return blocks
