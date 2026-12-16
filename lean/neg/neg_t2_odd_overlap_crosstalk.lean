import PauliTableauSEC
/-! Negative Control 3 (T2): Odd-overlap interleaved SEC (`xFirst1 = true`, `xFirst2 = false`) causes ancZ crosstalk. -/
open QLDPCFrontier.PauliTableauSEC

-- Must fail elaboration: `propagateAncX true false` has `ancZ = true ≠ false`.
theorem neg_odd_overlap_crosstalk_must_fail :
    (propagateAncX true false).ancZ = false := by
  decide
