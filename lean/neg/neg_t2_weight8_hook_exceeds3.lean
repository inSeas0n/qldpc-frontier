import PauliTableauSEC
/-! Negative Control 4 (T2): Weight-8 check fails the weight-6 hook equivalence bound `min w_after w_before ≤ 3`. -/

-- Must fail elaboration: `w_before = 4, w_after = 4` gives `min 4 4 = 4 > 3`.
theorem neg_weight8_hook_bound_must_fail (w_before w_after : Nat) (h : w_before + w_after = 8) :
    Nat.min w_after w_before ≤ 3 := by
  simp only [Nat.min_def]
  split <;> omega
