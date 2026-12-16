import BivariateCSS
/-! Negative Control 2 (T1): Broken symplectic logical pairing (duplicate Z logical) fails `isSymplecticBasis`. -/
open QLDPCFrontier.BivariateCSS

def badLz422 : Fin 2 → Fin 4 → Bool
  | _, ⟨1, _⟩ => true
  | _, ⟨3, _⟩ => true
  | _, _ => false

-- Must fail elaboration: `LX * badLZ^T ≠ I_2`.
theorem neg_bad_symplectic_must_fail : isSymplecticBasis 4 2 lx422 badLz422 = true := by
  decide
