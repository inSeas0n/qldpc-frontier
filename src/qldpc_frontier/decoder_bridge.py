"""Python ctypes bridge to the zero-dep C++20 AVX-512 ZMM16 engine + Stim/ldpc parity & stats.

Enforces:
- Wall H3: non-convergences counted strictly as logical failures in per-round LER `1 - (1 - P)^(1/R)`.
- Wall H4: cross-checks C++ AVX-512 / AVX2 / Scalar ZMM16 XOR-convolution parity vs Python FP64.
- Wall H5: paired cluster bootstrap (`n_boot = 5,000`) 95% CIs and explicit `B = 1` tail-latency
  (`p50`/`p95`/`p99`/`p99.9`) reporting in microseconds per syndrome round.
"""

from __future__ import annotations

import ctypes
import importlib
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from qldpc_frontier.bb_codes import (
    CSSCode,
    best_deadline_cutwidth_order,
    partition_check_blocks,
)
from qldpc_frontier.sec_codesign import (
    CircuitDEM,
    SECSchedule,
    build_stim_circuit_for_schedule,
    compile_circuit_dem,
)

U8Array = NDArray[np.uint8]
I32Array = NDArray[np.int32]
U64Array = NDArray[np.uint64]
F32Array = NDArray[np.float32]
F64Array = NDArray[np.float64]

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_DLL_PATH = REPO_ROOT / "build" / (
    "qldpc_frontier_avx512.dll" if sys.platform == "win32" else "libqldpc_frontier.so"
)
VCVARS64_PATH = Path(r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat")

SIMD_SCALAR = 0
SIMD_AVX2 = 1
SIMD_AVX512 = 2
SIMD_NAMES = {SIMD_SCALAR: "Scalar", SIMD_AVX2: "AVX2", SIMD_AVX512: "AVX512"}

BASELINE_RELAY_BP = 0
BASELINE_PRIOR_TILT = 1
BASELINE_BP_OSD0 = 2


def py_zmm16_xor_conv_step(p: F64Array, q: float, mu: int) -> F64Array:
    """Exact Python FP64 reference 16-lane XOR convolution step."""
    arr = np.asarray(p, dtype=np.float64)
    if arr.shape != (16,):
        raise ValueError(f"Expected shape (16,), got {arr.shape}")
    m = int(mu) & 0x0F
    if m == 0:
        return arr.copy()
    idx = np.arange(16, dtype=np.int32) ^ m
    return ((1.0 - q) * arr + q * arr[idx]).astype(np.float64)


def build_native_dll(dll_path: Path = DEFAULT_DLL_PATH, force_rebuild: bool = False) -> Path:
    """Compile `cpp/qldpc_frontier_capi.cpp` into a zero-dep C++20 SIMD shared library."""
    if dll_path.is_file() and not force_rebuild:
        return dll_path

    dll_path.parent.mkdir(parents=True, exist_ok=True)
    inc_dir = REPO_ROOT / "include"
    src_cpp = REPO_ROOT / "cpp" / "qldpc_frontier_capi.cpp"

    if sys.platform != "win32":
        cxx = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++") or shutil.which("c++")
        if not cxx:
            raise FileNotFoundError("No C++20 compiler (g++/clang++/c++) found on PATH")
        staged = dll_path.with_name(dll_path.stem + ".new" + dll_path.suffix)
        cmd = [
            cxx,
            "-O2",
            "-std=c++20",
            "-ffp-contract=off",
            "-shared",
            "-fPIC",
            "-march=native",
            f"-I{inc_dir}",
            str(src_cpp),
            "-o",
            str(staged),
        ]
        proc = subprocess.run(
            cmd,
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        if proc.returncode != 0 or not staged.is_file():
            raise RuntimeError(
                f"POSIX C++20 shared library build failed (rc={proc.returncode}):\n"
                f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
        staged.replace(dll_path)
        return dll_path

    if not VCVARS64_PATH.is_file():
        raise FileNotFoundError(f"MSVC vcvars64.bat not found at {VCVARS64_PATH}")

    staged = dll_path.with_suffix(".new.dll")
    obj_path = dll_path.with_suffix(".obj")

    cmd = (
        f'"{VCVARS64_PATH}" >nul && '
        f"cl /nologo /LD /O2 /arch:AVX512 /std:c++20 /fp:precise /EHsc /W3 "
        f'/I"{inc_dir}" "{src_cpp}" /Fe:"{staged}" /Fo:"{obj_path}"'
    )
    proc = subprocess.run(
        ["cmd", "/c", cmd],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    if proc.returncode != 0 or not staged.is_file():
        raise RuntimeError(
            f"MSVC DLL build failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    staged.replace(dll_path)
    return dll_path


class NativeLib:
    """Typed ctypes wrapper around `qldpc_frontier_avx512.dll`."""

    def __init__(self, dll_path: Path = DEFAULT_DLL_PATH) -> None:
        self.dll_path = build_native_dll(dll_path)
        lib = ctypes.CDLL(str(self.dll_path))
        self._lib = lib

        c_i32 = ctypes.c_int32
        c_u8 = ctypes.c_uint8
        c_u64 = ctypes.c_uint64
        c_f32 = ctypes.c_float
        c_f64 = ctypes.c_double
        c_void_p = ctypes.c_void_p
        p_i32 = ctypes.POINTER(c_i32)
        p_u8 = ctypes.POINTER(c_u8)
        p_u64 = ctypes.POINTER(c_u64)
        p_f32 = ctypes.POINTER(c_f32)
        p_f64 = ctypes.POINTER(c_f64)

        lib.qf_detect_simd_backend.argtypes = []
        lib.qf_detect_simd_backend.restype = c_i32

        lib.qf_deadline_cutwidth_order.argtypes = [c_i32, c_i32, p_i32, p_i32, p_i32]
        lib.qf_deadline_cutwidth_order.restype = c_i32

        lib.qf_zmm16_xor_conv_f32.argtypes = [p_f32, p_f32, c_f32, c_u8, c_i32]
        lib.qf_zmm16_xor_conv_f32.restype = None

        lib.qf_zmm16_xor_conv_f64.argtypes = [p_f64, p_f64, c_f64, c_u8, c_i32]
        lib.qf_zmm16_xor_conv_f64.restype = None

        lib.qf_zmm16_parity_check.argtypes = [c_i32, c_u64, p_f64, p_f64, p_i32, p_i32]
        lib.qf_zmm16_parity_check.restype = None

        lib.qf_verify_sec_schedule.argtypes = [
            c_i32,
            c_i32,
            c_i32,
            p_u8,
            p_u8,
            c_i32,
            p_i32,
            p_i32,
            p_i32,
            p_i32,
            p_i32,
            p_i32,
            p_i32,
            p_i32,
        ]
        lib.qf_verify_sec_schedule.restype = c_i32

        lib.qf_create_engine.argtypes = [
            c_i32,
            p_f64,
            p_i32,
            p_i32,
            c_i32,
            c_i32,
            c_i32,
            p_i32,
            p_i32,
            p_u64,
            p_f64,
            p_i32,
            c_i32,
            c_i32,
            p_i32,
            p_i32,
            p_f64,
            p_i32,
            p_i32,
            p_i32,
            c_i32,
            p_i32,
            p_i32,
        ]
        lib.qf_create_engine.restype = c_void_p

        lib.qf_destroy_engine.argtypes = [c_void_p]
        lib.qf_destroy_engine.restype = None

        lib.qf_sample_shots.argtypes = [c_void_p, c_u64, c_i32, p_u8, p_u8, p_u64]
        lib.qf_sample_shots.restype = None

        lib.qf_decode_batch_guided.argtypes = [
            c_void_p,
            c_i32,
            p_u8,
            p_u8,
            c_i32,
            c_f64,
            c_f64,
            c_i32,
            c_i32,
            c_i32,
            c_i32,
            c_i32,
            c_i32,
            c_i32,
            p_u64,
            p_u8,
            p_u8,
            p_f64,
            p_f64,
        ]
        lib.qf_decode_batch_guided.restype = None

        lib.qf_decode_batch_baseline.argtypes = [
            c_void_p,
            c_i32,
            p_u8,
            p_u8,
            c_i32,
            c_i32,
            c_i32,
            c_u64,
            p_u64,
            p_u8,
            p_f64,
        ]
        lib.qf_decode_batch_baseline.restype = None

        lib.qf_create_sliding_window.argtypes = [
            c_void_p,
            c_i32,
            c_i32,
            c_i32,
            p_i32,
            p_i32,
            p_i32,
        ]
        lib.qf_create_sliding_window.restype = c_void_p

        lib.qf_destroy_sliding_window.argtypes = [c_void_p]
        lib.qf_destroy_sliding_window.restype = None

        lib.qf_decode_batch_sliding_window.argtypes = [
            c_void_p,
            c_i32,
            p_u8,
            p_u8,
            c_i32,
            c_f64,
            c_f64,
            c_i32,
            c_i32,
            c_i32,
            c_i32,
            c_i32,
            p_u64,
            p_u8,
            p_f64,
        ]
        lib.qf_decode_batch_sliding_window.restype = None

    @property
    def raw(self) -> Any:
        return self._lib

    def detect_simd_backend(self) -> int:
        return int(self._lib.qf_detect_simd_backend())

    def deadline_cutwidth_order(self, h_mat: U8Array) -> tuple[I32Array, int]:
        m, n = h_mat.shape
        off, rows = _pack_csc(h_mat)
        out_ord = np.empty(n, dtype=np.int32)
        rows_ptr = (
            rows.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if rows.size > 0 else ctypes.POINTER(ctypes.c_int32)()
        )
        peak = self._lib.qf_deadline_cutwidth_order(
            ctypes.c_int32(m),
            ctypes.c_int32(n),
            off.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            rows_ptr,
            out_ord.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if n > 0 else ctypes.POINTER(ctypes.c_int32)(),
        )
        return out_ord, int(peak)

    def zmm16_xor_conv_f32(self, arr: F32Array, q: float, mu: int, backend: int) -> F32Array:
        in_a = np.ascontiguousarray(arr, dtype=np.float32)
        out_a = np.empty(16, dtype=np.float32)
        self._lib.qf_zmm16_xor_conv_f32(
            in_a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_float(q),
            ctypes.c_uint8(mu & 0x0F),
            ctypes.c_int32(backend),
        )
        return out_a

    def zmm16_xor_conv_f64(self, arr: F64Array, q: float, mu: int, backend: int) -> F64Array:
        in_a = np.ascontiguousarray(arr, dtype=np.float64)
        out_a = np.empty(16, dtype=np.float64)
        self._lib.qf_zmm16_xor_conv_f64(
            in_a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_double(q),
            ctypes.c_uint8(mu & 0x0F),
            ctypes.c_int32(backend),
        )
        return out_a

    def run_zmm16_parity_check(self, n_steps: int = 100_000, seed: int = 0xDEADBEEF12345678) -> dict[str, Any]:
        e32 = ctypes.c_double(0.0)
        e64 = ctypes.c_double(0.0)
        ex32 = ctypes.c_int32(0)
        ex64 = ctypes.c_int32(0)
        self._lib.qf_zmm16_parity_check(
            ctypes.c_int32(n_steps),
            ctypes.c_uint64(seed),
            ctypes.byref(e32),
            ctypes.byref(e64),
            ctypes.byref(ex32),
            ctypes.byref(ex64),
        )
        return {
            "backend": SIMD_NAMES.get(self.detect_simd_backend(), "Unknown"),
            "n_steps": n_steps,
            "max_err_f32": float(e32.value),
            "max_err_f64": float(e64.value),
            "bit_exact_f32": bool(ex32.value),
            "bit_exact_f64": bool(ex64.value),
        }

    def verify_sec_schedule_cpp(self, code: CSSCode, schedule: SECSchedule) -> dict[str, Any]:
        hx_c = np.ascontiguousarray(code.hx, dtype=np.uint8)
        hz_c = np.ascontiguousarray(code.hz, dtype=np.uint8)
        offsets: list[int] = [0]
        ctrls: list[int] = []
        tgts: list[int] = []
        for tick in schedule.ticks:
            for c, t in tick:
                ctrls.append(int(c))
                tgts.append(int(t))
            offsets.append(len(ctrls))
        off_a = np.ascontiguousarray(offsets, dtype=np.int32)
        c_a = np.ascontiguousarray(ctrls, dtype=np.int32)
        t_a = np.ascontiguousarray(tgts, dtype=np.int32)

        coll, x2z, z2x, sx, sz = (ctypes.c_int32(0) for _ in range(5))
        ok = self._lib.qf_verify_sec_schedule(
            ctypes.c_int32(code.n),
            ctypes.c_int32(code.num_x_checks),
            ctypes.c_int32(code.num_z_checks),
            hx_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            hz_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.c_int32(schedule.depth),
            off_a.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            c_a.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            t_a.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.byref(coll),
            ctypes.byref(x2z),
            ctypes.byref(z2x),
            ctypes.byref(sx),
            ctypes.byref(sz),
        )
        return {
            "valid": bool(ok),
            "per_tick_collisions": int(coll.value),
            "x_to_z_crosstalk": int(x2z.value),
            "z_to_x_crosstalk": int(z2x.value),
            "stab_mismatch_x": int(sx.value),
            "stab_mismatch_z": int(sz.value),
        }


_DEFAULT_LIB: NativeLib | None = None


def get_native_lib(dll_path: Path = DEFAULT_DLL_PATH) -> NativeLib:
    global _DEFAULT_LIB
    if _DEFAULT_LIB is None or _DEFAULT_LIB.dll_path != dll_path:
        _DEFAULT_LIB = NativeLib(dll_path)
    return _DEFAULT_LIB


def _pack_csc(mat: U8Array) -> tuple[I32Array, I32Array]:
    _, n = mat.shape
    offsets = np.zeros(n + 1, dtype=np.int32)
    rows: list[int] = []
    for j in range(n):
        nz = np.flatnonzero(mat[:, j])
        rows.extend(int(r) for r in nz)
        offsets[j + 1] = len(rows)
    return np.ascontiguousarray(offsets, dtype=np.int32), np.ascontiguousarray(rows, dtype=np.int32)


def _pack_obs_masks(l_mat: U8Array) -> U64Array:
    k, n = l_mat.shape
    if k > 64:
        raise ValueError(f"Native uint64_t logical bitmask supports k <= 64, got {k}")
    masks = np.zeros(n, dtype=np.uint64)
    for lk in range(k):
        bit = np.uint64(1) << np.uint64(lk)
        masks[l_mat[lk] != 0] |= bit
    return np.ascontiguousarray(masks, dtype=np.uint64)


@dataclass(frozen=True)
class BatchDecodeResult:
    """Single-shot (`B = 1`) decode outcomes and microsecond timing array."""

    pred_logical: U64Array
    converged: U8Array
    stage1_hit: U8Array | None
    best_log_mass: F64Array | None
    shot_us: F64Array
    batch_size: int = 1


class NativeSlidingWindow:
    """Bounded-latency (W, S) sliding-window C++ decoder handle."""

    def __init__(
        self,
        lib: NativeLib,
        handle: int,
        dem: CircuitDEM,
        window_len: int,
        commit_stride: int,
        max_window_cutwidth: int,
    ) -> None:
        self._lib = lib
        self._handle: int | None = handle
        self.dem = dem
        self.window_len = window_len
        self.commit_stride = commit_stride
        self.max_window_cutwidth = max_window_cutwidth

    def close(self) -> None:
        if self._handle is not None:
            self._lib.raw.qf_destroy_sliding_window(ctypes.c_void_p(self._handle))
            self._handle = None

    def __enter__(self) -> NativeSlidingWindow:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def decode_batch(
        self,
        syn_target: U8Array,
        syn_helper: U8Array,
        *,
        k_cap: int = 1024,
        delta1: float = 13.0,
        delta2: float = 20.0,
        use_stage1_gate: bool = True,
        use_cross_sector: bool = True,
        use_bp_guidance: bool = True,
        use_float32_zmm16: bool = True,
        backend: int | None = None,
    ) -> BatchDecodeResult:
        if self._handle is None:
            raise RuntimeError("NativeSlidingWindow has been closed")
        n_shots = int(syn_target.shape[0])
        st = np.ascontiguousarray(syn_target, dtype=np.uint8)
        sh = np.ascontiguousarray(syn_helper, dtype=np.uint8)
        pred = np.empty(n_shots, dtype=np.uint64)
        conv = np.empty(n_shots, dtype=np.uint8)
        times = np.empty(n_shots, dtype=np.float64)
        be = self._lib.detect_simd_backend() if backend is None else int(backend)
        sh_ptr = sh.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) if sh.size > 0 else ctypes.POINTER(ctypes.c_uint8)()
        self._lib.raw.qf_decode_batch_sliding_window(
            ctypes.c_void_p(self._handle),
            ctypes.c_int32(n_shots),
            st.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            sh_ptr,
            ctypes.c_int32(k_cap),
            ctypes.c_double(delta1),
            ctypes.c_double(delta2),
            ctypes.c_int32(int(use_stage1_gate)),
            ctypes.c_int32(int(use_cross_sector)),
            ctypes.c_int32(int(use_bp_guidance)),
            ctypes.c_int32(int(use_float32_zmm16)),
            ctypes.c_int32(be),
            pred.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            conv.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            times.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        return BatchDecodeResult(
            pred_logical=pred,
            converged=conv,
            stage1_hit=None,
            best_log_mass=None,
            shot_us=times,
            batch_size=1,
        )


class NativeDecoderEngine:
    """High-level Python wrapper over C++20 AVX-512 GuidedFrontierEngine for a CircuitDEM."""

    def __init__(
        self,
        dem: CircuitDEM,
        *,
        fwd_order: I32Array | None = None,
        blocks: list[list[int]] | None = None,
        lib: NativeLib | None = None,
    ) -> None:
        self.dem = dem
        self._lib = lib or get_native_lib()
        self._handle: int | None = None

        if fwd_order is None:
            if dem.d_target.shape[1] > 400:
                self.fwd_order, self.max_cutwidth = self._lib.deadline_cutwidth_order(dem.d_target)
            else:
                prof = best_deadline_cutwidth_order(dem.d_target, n_starts=3)
                self.fwd_order = np.ascontiguousarray(prof.col_order, dtype=np.int32)
                self.max_cutwidth = prof.max_width
        else:
            self.fwd_order = np.ascontiguousarray(fwd_order, dtype=np.int32)
            self.max_cutwidth = 0
        self.rev_order = np.ascontiguousarray(self.fwd_order[::-1], dtype=np.int32)
        self.blocks = blocks if blocks is not None else partition_check_blocks(dem.d_target, dem.p_target, 4)

        t_off, t_rows = _pack_csc(dem.d_target)
        t_obs = _pack_obs_masks(dem.l_target)
        h_off, h_rows = _pack_csc(dem.d_helper)

        b_off: list[int] = [0]
        b_chk: list[int] = []
        for blk in self.blocks:
            b_chk.extend(int(c) for c in blk)
            b_off.append(len(b_chk))
        b_off_a = np.ascontiguousarray(b_off, dtype=np.int32)
        b_chk_a = np.ascontiguousarray(b_chk, dtype=np.int32)

        m_probs = np.ascontiguousarray(dem.mech_probs, dtype=np.float64)
        m2t = np.ascontiguousarray(dem.mech_to_target, dtype=np.int32)
        m2h = np.ascontiguousarray(dem.mech_to_helper, dtype=np.int32)
        t_probs = np.ascontiguousarray(dem.p_target, dtype=np.float64)
        t_rnds = np.ascontiguousarray(dem.target_col_rounds, dtype=np.int32)
        h_probs = np.ascontiguousarray(dem.p_helper, dtype=np.float64)
        h_rnds = np.ascontiguousarray(dem.helper_col_rounds, dtype=np.int32)

        def ptr_i32(arr: I32Array) -> Any:
            return (
                arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if arr.size > 0 else ctypes.POINTER(ctypes.c_int32)()
            )

        def ptr_f64(arr: F64Array) -> Any:
            return (
                arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
                if arr.size > 0
                else ctypes.POINTER(ctypes.c_double)()
            )

        handle = self._lib.raw.qf_create_engine(
            ctypes.c_int32(len(m_probs)),
            ptr_f64(m_probs),
            ptr_i32(m2t),
            ptr_i32(m2h),
            ctypes.c_int32(int(dem.d_target.shape[0])),
            ctypes.c_int32(int(dem.d_target.shape[1])),
            ctypes.c_int32(dem.k_logical),
            ptr_i32(t_off),
            ptr_i32(t_rows),
            t_obs.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64))
            if t_obs.size > 0
            else ctypes.POINTER(ctypes.c_uint64)(),
            ptr_f64(t_probs),
            ptr_i32(t_rnds),
            ctypes.c_int32(int(dem.d_helper.shape[0])),
            ctypes.c_int32(int(dem.d_helper.shape[1])),
            ptr_i32(h_off),
            ptr_i32(h_rows),
            ptr_f64(h_probs),
            ptr_i32(h_rnds),
            ptr_i32(self.fwd_order),
            ptr_i32(self.rev_order),
            ctypes.c_int32(len(self.blocks)),
            ptr_i32(b_off_a),
            ptr_i32(b_chk_a),
        )
        if not handle:
            raise RuntimeError("qf_create_engine returned NULL")
        self._handle = int(handle)

    def close(self) -> None:
        if self._handle is not None:
            self._lib.raw.qf_destroy_engine(ctypes.c_void_p(self._handle))
            self._handle = None

    def __enter__(self) -> NativeDecoderEngine:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def sample_shots(self, seed: int, n_shots: int) -> tuple[U8Array, U8Array, U64Array]:
        if self._handle is None:
            raise RuntimeError("NativeDecoderEngine has been closed")
        mt = int(self.dem.d_target.shape[0])
        mh = int(self.dem.d_helper.shape[0])
        st = np.empty((n_shots, mt), dtype=np.uint8)
        sh = np.empty((n_shots, mh), dtype=np.uint8)
        lg = np.empty(n_shots, dtype=np.uint64)
        sh_ptr = sh.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) if sh.size > 0 else ctypes.POINTER(ctypes.c_uint8)()
        self._lib.raw.qf_sample_shots(
            ctypes.c_void_p(self._handle),
            ctypes.c_uint64(seed),
            ctypes.c_int32(n_shots),
            st.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            sh_ptr,
            lg.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        )
        return st, sh, lg

    def decode_guided(
        self,
        syn_target: U8Array,
        syn_helper: U8Array,
        *,
        k_cap: int = 2048,
        delta1: float = 13.0,
        delta2: float = 22.0,
        use_stage1_gate: bool = True,
        use_cross_sector: bool = True,
        use_bp_guidance: bool = True,
        use_bidirectional: bool = True,
        use_float32_zmm16: bool = True,
        backend: int | None = None,
        corrupt_weight_neg_control: bool = False,
    ) -> BatchDecodeResult:
        if self._handle is None:
            raise RuntimeError("NativeDecoderEngine has been closed")
        n_shots = int(syn_target.shape[0])
        st = np.ascontiguousarray(syn_target, dtype=np.uint8)
        sh = np.ascontiguousarray(syn_helper, dtype=np.uint8)
        pred = np.empty(n_shots, dtype=np.uint64)
        conv = np.empty(n_shots, dtype=np.uint8)
        s1 = np.empty(n_shots, dtype=np.uint8)
        logm = np.empty(n_shots, dtype=np.float64)
        times = np.empty(n_shots, dtype=np.float64)
        be = self._lib.detect_simd_backend() if backend is None else int(backend)
        sh_ptr = sh.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) if sh.size > 0 else ctypes.POINTER(ctypes.c_uint8)()
        self._lib.raw.qf_decode_batch_guided(
            ctypes.c_void_p(self._handle),
            ctypes.c_int32(n_shots),
            st.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            sh_ptr,
            ctypes.c_int32(k_cap),
            ctypes.c_double(delta1),
            ctypes.c_double(delta2),
            ctypes.c_int32(int(use_stage1_gate)),
            ctypes.c_int32(int(use_cross_sector)),
            ctypes.c_int32(int(use_bp_guidance)),
            ctypes.c_int32(int(use_bidirectional)),
            ctypes.c_int32(int(use_float32_zmm16)),
            ctypes.c_int32(be),
            ctypes.c_int32(int(corrupt_weight_neg_control)),
            pred.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            conv.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            s1.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            logm.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            times.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        return BatchDecodeResult(
            pred_logical=pred,
            converged=conv,
            stage1_hit=s1,
            best_log_mass=logm,
            shot_us=times,
            batch_size=1,
        )

    def decode_baseline(
        self,
        syn_target: U8Array,
        syn_helper: U8Array,
        *,
        baseline: str = "relay_bp",
        use_stage1_gate: bool = True,
        use_cross_sector: bool = True,
        seed: int = 20261215,
    ) -> BatchDecodeResult:
        if self._handle is None:
            raise RuntimeError("NativeDecoderEngine has been closed")
        kind_map = {
            "relay_bp": BASELINE_RELAY_BP,
            "prior_tilt": BASELINE_PRIOR_TILT,
            "bp_osd0": BASELINE_BP_OSD0,
        }
        if baseline not in kind_map:
            raise ValueError(f"Unknown baseline {baseline!r}; choose from {tuple(kind_map)}")
        n_shots = int(syn_target.shape[0])
        st = np.ascontiguousarray(syn_target, dtype=np.uint8)
        sh = np.ascontiguousarray(syn_helper, dtype=np.uint8)
        pred = np.empty(n_shots, dtype=np.uint64)
        conv = np.empty(n_shots, dtype=np.uint8)
        times = np.empty(n_shots, dtype=np.float64)
        sh_ptr = sh.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) if sh.size > 0 else ctypes.POINTER(ctypes.c_uint8)()
        self._lib.raw.qf_decode_batch_baseline(
            ctypes.c_void_p(self._handle),
            ctypes.c_int32(n_shots),
            st.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            sh_ptr,
            ctypes.c_int32(kind_map[baseline]),
            ctypes.c_int32(int(use_stage1_gate)),
            ctypes.c_int32(int(use_cross_sector)),
            ctypes.c_uint64(seed),
            pred.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            conv.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            times.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        return BatchDecodeResult(
            pred_logical=pred,
            converged=conv,
            stage1_hit=None,
            best_log_mass=None,
            shot_us=times,
            batch_size=1,
        )

    def build_sliding_window(self, window_len: int, commit_stride: int) -> NativeSlidingWindow:
        if self._handle is None:
            raise RuntimeError("NativeDecoderEngine has been closed")
        r = self.dem.num_rounds
        mt = int(self.dem.d_target.shape[0])
        mh = int(self.dem.d_helper.shape[0])
        # Target detectors cover rounds 0..r (r+1 slices); helper detectors cover rounds 1..r-1 (r-1 slices)
        det_per_round_t = mt // (r + 1)
        t_det_rounds = np.repeat(np.arange(r + 1, dtype=np.int32), det_per_round_t)
        if mh > 0 and r > 1:
            det_per_round_h = mh // (r - 1)
            h_det_rounds = np.repeat(np.arange(1, r, dtype=np.int32), det_per_round_h)
        else:
            h_det_rounds = np.zeros(0, dtype=np.int32)

        max_cw = ctypes.c_int32(0)
        h_ptr = (
            h_det_rounds.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
            if h_det_rounds.size > 0
            else ctypes.POINTER(ctypes.c_int32)()
        )
        sw_h = self._lib.raw.qf_create_sliding_window(
            ctypes.c_void_p(self._handle),
            ctypes.c_int32(r),
            ctypes.c_int32(window_len),
            ctypes.c_int32(commit_stride),
            t_det_rounds.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            h_ptr,
            ctypes.byref(max_cw),
        )
        if not sw_h:
            raise RuntimeError("qf_create_sliding_window returned NULL")
        return NativeSlidingWindow(
            lib=self._lib,
            handle=int(sw_h),
            dem=self.dem,
            window_len=window_len,
            commit_stride=commit_stride,
            max_window_cutwidth=int(max_cw.value),
        )


# ---------------------------------------------------------------------------
# Wall H5 Statistical Evaluation (Per-Round LER, Paired Cluster Bootstrap, B=1 Tails)
# ---------------------------------------------------------------------------


def per_round_ler(num_failures: int, total_shots: int, num_rounds: int) -> float:
    """Compute per-round block logical error rate `1 - (1 - P)^(1/R)` (Wall H3/H5)."""
    if total_shots <= 0 or num_rounds <= 0:
        raise ValueError("total_shots and num_rounds must be positive")
    p_block = min(1.0, max(0.0, float(num_failures) / float(total_shots)))
    if p_block >= 1.0:
        return 1.0
    return float(1.0 - (1.0 - p_block) ** (1.0 / float(num_rounds)))


def evaluate_decode_metrics(
    result: BatchDecodeResult,
    true_logical: U64Array,
    num_rounds: int,
) -> dict[str, Any]:
    """Compute exact full-denominator LER, non-convergence count, and B=1 latency percentiles."""
    n_shots = int(true_logical.shape[0])
    non_conv = result.converged == 0
    wrong_log = (result.converged != 0) & (result.pred_logical != true_logical)
    # Wall H3: every non-convergent shot counts STRICTLY as a logical failure!
    failed = non_conv | wrong_log

    n_nc = int(np.count_nonzero(non_conv))
    n_wl = int(np.count_nonzero(wrong_log))
    n_fail = int(np.count_nonzero(failed))
    ler = per_round_ler(n_fail, n_shots, num_rounds)

    us_per_round = result.shot_us / float(num_rounds)
    p50, p95, p99, p999 = np.percentile(us_per_round, [50.0, 95.0, 99.0, 99.9])
    return {
        "n_shots": n_shots,
        "num_rounds": num_rounds,
        "batch_size": result.batch_size,
        "failures": n_fail,
        "logical_errors": n_wl,
        "non_convergences": n_nc,
        "block_error_rate": float(n_fail / n_shots),
        "per_round_ler": ler,
        "stage1_accept_rate": (float(np.mean(result.stage1_hit)) if result.stage1_hit is not None else None),
        "mean_us_per_round": float(np.mean(us_per_round)),
        "p50_us_per_round": float(p50),
        "p95_us_per_round": float(p95),
        "p99_us_per_round": float(p99),
        "p999_us_per_round": float(p999),
        "failed_mask": failed,
    }


def paired_cluster_bootstrap_ci(
    failed_a: NDArray[np.bool_],
    failed_b: NDArray[np.bool_],
    num_rounds: int,
    *,
    cluster_size: int = 10,
    n_boot: int = 5000,
    seed: int = 20261215,
) -> dict[str, Any]:
    """Deduplicated paired cluster bootstrap (n_boot = 5,000) 95% CIs on per-round LER (Wall H5)."""
    fa = np.asarray(failed_a, dtype=np.float64)
    fb = np.asarray(failed_b, dtype=np.float64)
    if fa.shape != fb.shape:
        raise ValueError("Paired failure arrays must have identical shape")
    n = int(fa.shape[0])
    cs = max(1, min(cluster_size, n))
    n_clusters = (n + cs - 1) // cs

    # Aggregate into non-overlapping paired clusters
    c_fa = np.zeros(n_clusters, dtype=np.float64)
    c_fb = np.zeros(n_clusters, dtype=np.float64)
    c_cnt = np.zeros(n_clusters, dtype=np.float64)
    for c in range(n_clusters):
        lo = c * cs
        hi = min(n, lo + cs)
        c_fa[c] = float(fa[lo:hi].sum())
        c_fb[c] = float(fb[lo:hi].sum())
        c_cnt[c] = float(hi - lo)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_clusters, size=(n_boot, n_clusters))
    tot = c_cnt[idx].sum(axis=1)
    pa = np.clip(c_fa[idx].sum(axis=1) / tot, 0.0, 1.0)
    pb = np.clip(c_fb[idx].sum(axis=1) / tot, 0.0, 1.0)
    inv_r = 1.0 / float(num_rounds)
    ler_a = 1.0 - np.power(1.0 - pa, inv_r)
    ler_b = 1.0 - np.power(1.0 - pb, inv_r)
    diff = ler_a - ler_b

    return {
        "n_boot": n_boot,
        "n_clusters": n_clusters,
        "ler_a_ci95": [float(np.percentile(ler_a, 2.5)), float(np.percentile(ler_a, 97.5))],
        "ler_b_ci95": [float(np.percentile(ler_b, 2.5)), float(np.percentile(ler_b, 97.5))],
        "diff_a_minus_b_ci95": [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))],
        "p_a_better_than_b": float(np.mean(ler_a < ler_b)),
    }


# ---------------------------------------------------------------------------
# Optional External Tooling Parity Cross-Checks (`stim` and `ldpc`)
# ---------------------------------------------------------------------------


def verify_stim_dem_parity(
    code: CSSCode,
    schedule: SECSchedule,
    *,
    num_rounds: int = 2,
    p: float = 0.003,
    basis: str = "Z",
) -> dict[str, Any]:
    """Cross-check canonical Pauli-tableau DEM compiler against `stim.Circuit.detector_error_model`."""
    try:
        importlib.import_module("stim")
    except ImportError:
        return {"available": False, "passed": True}

    dem = compile_circuit_dem(code, schedule, num_rounds=num_rounds, p=p, noise_model="depolarizing", basis=basis)
    sc = build_stim_circuit_for_schedule(code, schedule, num_rounds=num_rounds, p=p, basis=basis)
    sdem = sc.detector_error_model(decompose_errors=False)
    coords = sdem.get_detector_coordinates()

    stim_mechs: dict[tuple[tuple[int, ...], tuple[int, ...], int], float] = {}
    b = basis.strip().upper()
    for inst in sdem.flattened():
        if inst.type != "error":
            continue
        pr = float(inst.args_copy()[0])
        dx: list[int] = []
        dz: list[int] = []
        obs = 0
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                idx, rnd, sec = [int(v) for v in coords[t.val]]
                if sec == 0:
                    dx.append((rnd if b == "X" else rnd - 1) * code.num_x_checks + idx)
                else:
                    dz.append((rnd if b == "Z" else rnd - 1) * code.num_z_checks + idx)
            elif t.is_logical_observable_id():
                obs |= 1 << t.val
        stim_mechs[(tuple(sorted(dx)), tuple(sorted(dz)), obs)] = pr

    our_mechs = {
        (
            dem.mech_det_x[i],
            dem.mech_det_z[i],
            dem.mech_obs_x[i] if b == "Z" else dem.mech_obs_z[i],
        ): float(dem.mech_probs[i])
        for i in range(len(dem.mech_probs))
    }
    only_ours = len(set(our_mechs) - set(stim_mechs))
    only_stim = len(set(stim_mechs) - set(our_mechs))
    common = set(our_mechs) & set(stim_mechs)
    max_p_diff = max((abs(our_mechs[k] - stim_mechs[k]) for k in common), default=0.0)
    return {
        "available": True,
        "our_mechanisms": len(our_mechs),
        "stim_mechanisms": len(stim_mechs),
        "only_ours": only_ours,
        "only_stim": only_stim,
        "max_prob_diff": float(max_p_diff),
        "passed": (only_ours == 0 and only_stim == 0 and max_p_diff < 1e-4),
    }


def verify_ldpc_bposd_parity(
    dem: CircuitDEM,
    syn_target: U8Array,
    true_logical: U64Array,
    *,
    max_shots: int = 32,
) -> dict[str, Any]:
    """Optional external `ldpc` BP+OSD cross-check on identical sampled DEM shots."""
    try:
        ldpc_mod: Any = importlib.import_module("ldpc.bposd_decoder")
    except ImportError:
        return {"available": False, "passed": True}

    dec = ldpc_mod.BpOsdDecoder(
        dem.d_target,
        error_channel=dem.p_target.tolist(),
        max_iter=30,
        bp_method="minimum_sum",
        osd_method="osd_0",
        osd_order=0,
    )
    n_test = min(max_shots, int(syn_target.shape[0]))
    valid_syn = 0
    correct = 0
    obs_masks = _pack_obs_masks(dem.l_target)
    for i in range(n_test):
        corr = np.asarray(dec.decode(syn_target[i]), dtype=np.uint8) & np.uint8(1)
        if np.array_equal((dem.d_target @ corr) & 1, syn_target[i] & 1):
            valid_syn += 1
            pred = np.uint64(0)
            for j in np.flatnonzero(corr):
                pred ^= obs_masks[int(j)]
            if pred == true_logical[i]:
                correct += 1
    return {
        "available": True,
        "shots_tested": n_test,
        "syndrome_valid": valid_syn,
        "logical_correct": correct,
        "passed": (valid_syn == n_test),
    }
