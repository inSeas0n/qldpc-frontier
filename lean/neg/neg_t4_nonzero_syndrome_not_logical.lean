import SlidingWindowAndProximity
/-! Negative Control 7 (T4): A detectable fault (`D f ≠ 0`) fails `IsUndetectableLogical`. -/
open QLDPCFrontier.BivariateCSS
open QLDPCFrontier.SlidingWindowAndProximity

def detD : Fin 1 → Fin 2 → Bool := fun _ _ => true
def detL : Fin 1 → Fin 2 → Bool := fun _ i => decide (i.val = 0)
def badFault : Fin 2 → Bool := fun i => decide (i.val = 0)

-- Must fail elaboration: `dotGF2 2 (detD 0) badFault = true ≠ false`.
theorem neg_nonzero_syndrome_must_fail :
    dotGF2 2 (detD ⟨0, by decide⟩) badFault = false := by
  decide
