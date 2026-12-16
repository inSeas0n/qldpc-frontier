import GuidedFrontierDP
/-! Negative Control 6 (T3): Corrupted guide weight `q ≠ p` violates exact coset mass conservation. -/
open QLDPCFrontier.GuidedFrontierDP

-- Must fail elaboration: substituting `q = 3` for `p = 2` on mass `m = 5` gives `15 ≠ 10`.
theorem neg_corrupted_weight_must_fail :
    (5 : Nat) * 3 = 5 * 2 := by
  decide
