import BivariateCSS
/-! Negative Control 1 (T1): Non-commuting GF(2) matrices `A, B` break CSS orthogonality `cssRowDot = false`. -/
open QLDPCFrontier.BivariateCSS

def nonCommA : Fin 2 → Fin 2 → Bool
  | ⟨0, _⟩, ⟨0, _⟩ => true  | ⟨0, _⟩, ⟨1, _⟩ => true
  | ⟨1, _⟩, ⟨0, _⟩ => false | ⟨1, _⟩, ⟨1, _⟩ => false

def nonCommB : Fin 2 → Fin 2 → Bool
  | ⟨0, _⟩, ⟨0, _⟩ => true  | ⟨0, _⟩, ⟨1, _⟩ => false
  | ⟨1, _⟩, ⟨0, _⟩ => true  | ⟨1, _⟩, ⟨1, _⟩ => false

-- Must fail elaboration: `A * B ≠ B * A`, so `cssRowDot 2 nonCommA nonCommB 0 0 = true ≠ false`.
theorem neg_noncommuting_css_must_fail :
    ∀ i j : Fin 2, cssRowDot 2 nonCommA nonCommB i j = false := by
  decide
