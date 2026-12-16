import SlidingWindowAndProximity
/-! Negative Control 8 (T4): Omitting the committed prefix syndrome shift `D_pre e_pre` breaks sliding-window invariance. -/
open QLDPCFrontier.BivariateCSS
open QLDPCFrontier.SlidingWindowAndProximity

def swDpre : Fin 1 → Fin 1 → Bool := fun _ _ => true
def swDrem : Fin 1 → Fin 1 → Bool := fun _ _ => true
def swEpre : Fin 1 → Bool := fun _ => true
def swErem : Fin 1 → Bool := fun _ => true
def swS    : Fin 1 → Bool := fun _ => false

-- True equation: `D_pre e_pre ⊕ D_rem e_rem = true ⊕ true = false = s`.
-- Omitting the commit shift claims `D_rem e_rem = s` (`true = false`), which must fail elaboration!
theorem neg_missing_window_shift_must_fail :
    dotGF2 1 (swDrem ⟨0, by decide⟩) swErem = swS ⟨0, by decide⟩ := by
  decide
