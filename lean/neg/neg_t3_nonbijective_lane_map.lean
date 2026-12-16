import GuidedFrontierDP
/-! Negative Control 5 (T3): Non-bijective lane map (`u ↦ 0`) violates 16-lane mass conservation. -/
open QLDPCFrontier.GuidedFrontierDP

def unitLane1 : Fin 16 → Nat
  | ⟨1, _⟩ => 1
  | _ => 0

-- Must fail elaboration: collapsing all lanes to `0` drops mass on lane 1 (`0 ≠ 1`).
theorem neg_nonbijective_lane_map_must_fail :
    sum16 (fun _ => unitLane1 ⟨0, by decide⟩) = sum16 unitLane1 := by
  decide
