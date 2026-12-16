import BivariateCSS
import PauliTableauSEC
import GuidedFrontierDP
import SlidingWindowAndProximity

/-!
# Automated Axiom Audit Gate (`VerifyAxioms.lean`)

Prints kernel axioms for every top-level theorem across `T1`–`T4`.
Allowed axioms: strictly empty (`does not depend on any axioms`) or subset of standard Lean 4 kernel axioms `{propext, Classical.choice, Quot.sound}`.
Forbidden: `sorryAx`, `Lean.ofReduceBool`, `Lean.trustCompiler`, custom axioms.
-/

#print axioms QLDPCFrontier.BivariateCSS.css_orthogonality_of_commuting
#print axioms QLDPCFrontier.BivariateCSS.shiftMat_comm
#print axioms QLDPCFrontier.BivariateCSS.cyclic_bb_css_orthogonal
#print axioms QLDPCFrontier.BivariateCSS.witness_422_symplectic

#print axioms QLDPCFrontier.PauliTableauSEC.cnot_involutive
#print axioms QLDPCFrontier.PauliTableauSEC.cnot_preserves_symplectic
#print axioms QLDPCFrontier.PauliTableauSEC.interleaved_sec_zero_crosstalk_iff
#print axioms QLDPCFrontier.PauliTableauSEC.bb_weight6_hook_equiv_bound

#print axioms QLDPCFrontier.GuidedFrontierDP.xorFin16_involutive
#print axioms QLDPCFrontier.GuidedFrontierDP.sum16_xor_invariant
#print axioms QLDPCFrontier.GuidedFrontierDP.zmm16_xor_conv_conserves_mass
#print axioms QLDPCFrontier.GuidedFrontierDP.coset_merge_distributes
#print axioms QLDPCFrontier.GuidedFrontierDP.pruned_coset_lower_bound
#print axioms QLDPCFrontier.GuidedFrontierDP.corrupted_weight_breaks_exact_coset

#print axioms QLDPCFrontier.SlidingWindowAndProximity.hammingWeight_xor_le_add
#print axioms QLDPCFrontier.SlidingWindowAndProximity.proxima_proximity_upper_bound
#print axioms QLDPCFrontier.SlidingWindowAndProximity.sliding_window_residual_invariance
