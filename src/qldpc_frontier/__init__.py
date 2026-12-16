"""QLDPC-Frontier: Proof-Carrying qLDPC Compiler & AVX-512 Guided-Frontier Decoder."""

from __future__ import annotations

from qldpc_frontier.shim import (
    ALL_CODE_NAMES,
    DecodeSummary,
    SECCrosstalkError,
    VerificationSummary,
    certify_code_to_lean,
    codesign_schedule,
    decode_syndrome_shots,
    verify_code_and_schedule,
)

__version__ = "1.0.0"

__all__ = [
    "ALL_CODE_NAMES",
    "DecodeSummary",
    "SECCrosstalkError",
    "VerificationSummary",
    "__version__",
    "certify_code_to_lean",
    "codesign_schedule",
    "decode_syndrome_shots",
    "verify_code_and_schedule",
]
