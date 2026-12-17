import QLDPCFrontier

/-!
# The Theorems of QLDPC-Frontier, Restated, and Their Axioms (`Challenge.lean`)

`lake build` builds this file. Structured after the Palomar / minimal-import `Challenge.lean`
convention (Pure `Init`-only Lean 4.37.0, `0` Mathlib):
- Each definitional `example` shows by `rfl` or `Iff.rfl` how every predicate used by the main
  theorems unfolds into primitive Lean `Init` types (`Nat`, `Bool`, `Fin`, `List`).
- Each theorem `example` restates the four core paper theorem families (`T1`–`T4`, 17 theorems)
  and the first-principles certified Bivariate-Bicycle (`BB72`–`BB288`) & `Mitten300` claims
  with their full un-abbreviated types.
- Every `#guard_msgs` block fails the build unless every audited theorem depends strictly on a
  subset of `{propext, Quot.sound}` (`0` `Classical.choice`, `0` `sorryAx`, `0` `Lean.ofReduceBool`,
  `0` `Lean.trustCompiler`, `0` custom axioms).
-/

open QLDPCFrontier.BivariateCSS
open QLDPCFrontier.PauliTableauSEC
open QLDPCFrontier.GuidedFrontierDP
open QLDPCFrontier.SlidingWindowAndProximity
open QLDPCFrontier.CertifiedBBWitnesses

namespace QLDPCFrontier.Challenge

/-! ## Definitions (Definitional Unfolding Checks) -/

example (n : Nat) (u v : Fin n → Bool) :
    dotGF2 n u v = sumGF2 n (fun k => and (u k) (v k)) := rfl

example (n : Nat) (A B : Fin n → Fin n → Bool) (i j : Fin n) :
    matMulGF2 n A B i j = sumGF2 n (fun k => and (A i k) (B k j)) := rfl

example (n : Nat) (A B : Fin n → Fin n → Bool) (i j : Fin n) :
    cssRowDot n A B i j = xor (dotGF2 n (A i) (matT B j)) (dotGF2 n (B i) (matT A j)) := rfl

example (l p : Nat) (i j : Fin l) :
    shiftMat l p i j = decide ((i.val + p) % l = j.val) := rfl

example (p : Pauli2) :
    cnotConj p = { xc := p.xc, zc := xor p.zc p.zt, xt := xor p.xt p.xc, zt := p.zt } := rfl

example (p q : Pauli2) :
    symp2 p q = xor (xor (and p.xc q.zc) (and p.zc q.xc))
                    (xor (and p.xt q.zt) (and p.zt q.xt)) := rfl

example (xFirst1 xFirst2 : Bool) :
    propagateAncX xFirst1 xFirst2 =
      applySharedData2 xFirst2
        (applySharedData1 xFirst1 { ancX := true, d1 := false, d2 := false, ancZ := false }) := rfl

example (S q : Nat) (mu : Fin 16) (P : Fin 16 → Nat) (u : Fin 16) :
    zmm16XorConv S q mu P u = (S - q) * P u + q * P (xorFin16 u mu) := rfl

example (m k n : Nat) (D : Fin m → Fin n → Bool) (L : Fin k → Fin n → Bool) (f : Fin n → Bool) :
    IsUndetectableLogical m k n D L f ↔
      (∀ i : Fin m, dotGF2 n (D i) f = false) ∧ (∃ j : Fin k, dotGF2 n (L j) f = true) :=
  Iff.rfl

example (ell m px py : Nat) (i j : Fin (ell * m)) :
    xyShiftMat ell m px py i j =
      decide (((i.val / m + px) % ell) * m + (i.val % m + py) % m = j.val) := rfl

example : bb72Params = ⟨6, 6, 3, 1, 2, 3, 1, 2⟩ := rfl
example : bb90Params = ⟨15, 3, 9, 1, 2, 0, 2, 7⟩ := rfl
example : bb108Params = ⟨9, 6, 3, 1, 2, 3, 1, 2⟩ := rfl
example : grossParams = ⟨12, 6, 3, 1, 2, 3, 1, 2⟩ := rfl
example : bb288Params = ⟨12, 12, 3, 2, 7, 3, 1, 2⟩ := rfl

/-! ## Theorem Family T1: GF(2) Bivariate Cyclic Algebra & CSS Orthogonality -/

example (n : Nat) (A B : Fin n → Fin n → Bool)
    (hcomm : ∀ i j : Fin n, matMulGF2 n A B i j = matMulGF2 n B A i j) :
    ∀ i j : Fin n, cssRowDot n A B i j = false :=
  css_orthogonality_of_commuting n A B hcomm

example (l : Nat) (hl : 0 < l) (p q : Nat) (i j : Fin l) :
    matMulGF2 l (shiftMat l p) (shiftMat l q) i j =
    matMulGF2 l (shiftMat l q) (shiftMat l p) i j :=
  shiftMat_comm l hl p q i j

example (l : Nat) (hl : 0 < l) (p q : Nat) :
    ∀ i j : Fin l, cssRowDot l (shiftMat l p) (shiftMat l q) i j = false :=
  cyclic_bb_css_orthogonal l hl p q

example : isSymplecticBasis 4 2 lx422 lz422 = true :=
  witness_422_symplectic

/-! ## Theorem Family T2: Pauli-Tableau CNOT Propagation, SEC Crosstalk & Weight-6 Hook Bound -/

example (p : Pauli2) : cnotConj (cnotConj p) = p :=
  cnot_involutive p

example (p q : Pauli2) : symp2 (cnotConj p) (cnotConj q) = symp2 p q :=
  cnot_preserves_symplectic p q

example (xFirst1 xFirst2 : Bool) :
    (propagateAncX xFirst1 xFirst2).ancZ = false ↔ xFirst1 = xFirst2 :=
  interleaved_sec_zero_crosstalk_iff xFirst1 xFirst2

example (w_before w_after : Nat) (h : w_before + w_after = 6) :
    Nat.min w_after w_before ≤ 3 :=
  bb_weight6_hook_equiv_bound w_before w_after h

/-! ## Theorem Family T3: ZMM16 XOR-Convolution Mass Conservation & Zero-Bias Coset DP -/

example : ∀ (u mu : Fin 16), xorFin16 (xorFin16 u mu) mu = u :=
  xorFin16_involutive

example (mu : Fin 16) (P : Fin 16 → Nat) :
    sum16 (fun u => P (xorFin16 u mu)) = sum16 P :=
  sum16_xor_invariant mu P

example (S q : Nat) (hq : q ≤ S) (mu : Fin 16) (P : Fin 16 → Nat) :
    sum16 (zmm16XorConv S q mu P) = S * sum16 P :=
  zmm16_xor_conv_conserves_mass S q hq mu P

example (m1 m2 w : Nat) : (m1 + m2) * w = m1 * w + m2 * w :=
  coset_merge_distributes m1 m2 w

example (keep : Nat → Bool) : ∀ (ms : List Nat), sumList (ms.filter keep) ≤ sumList ms :=
  pruned_coset_lower_bound keep

example (m p q : Nat) (hm : 0 < m) (hne : q ≠ p) : m * q ≠ m * p :=
  corrupted_weight_breaks_exact_coset m p q hm hne

/-! ## Theorem Family T4: DEM Proximity Distance Bound & Sliding-Window Residual Invariance -/

example : ∀ (n : Nat) (u v : Fin n → Bool),
    hammingWeight n (fun i => xor (u i) (v i)) ≤ hammingWeight n u + hammingWeight n v :=
  hammingWeight_xor_le_add

example (m k n d_circ : Nat)
    (D : Fin m → Fin n → Bool) (L : Fin k → Fin n → Bool)
    (hdist : ∀ f : Fin n → Bool, IsUndetectableLogical m k n D L f → d_circ ≤ hammingWeight n f)
    (f_seed f_comp : Fin n → Bool)
    (hlog : IsUndetectableLogical m k n D L (fun t => xor (f_seed t) (f_comp t))) :
    d_circ ≤ hammingWeight n f_seed + hammingWeight n f_comp :=
  proxima_proximity_upper_bound m k n d_circ D L hdist f_seed f_comp hlog

example (m n1 n2 : Nat)
    (D_pre : Fin m → Fin n1 → Bool) (D_rem : Fin m → Fin n2 → Bool)
    (e_pre : Fin n1 → Bool) (e_rem : Fin n2 → Bool) (s : Fin m → Bool) :
    (∀ i : Fin m, xor (dotGF2 n1 (D_pre i) e_pre) (dotGF2 n2 (D_rem i) e_rem) = s i) ↔
    (∀ i : Fin m, dotGF2 n2 (D_rem i) e_rem = xor (s i) (dotGF2 n1 (D_pre i) e_pre)) :=
  sliding_window_residual_invariance m n1 n2 D_pre D_rem e_pre e_rem s

/-! ## Certified Bivariate-Bicycle Ladder (`BB72`–`BB288`) & `Mitten300` Claims -/

example (p : BBCodeParams) (hell : 0 < p.ell) (hm : 0 < p.m) :
    ∀ i j : Fin (p.ell * p.m), cssRowDot (p.ell * p.m) (bbA p) (bbB p) i j = false :=
  bb_css_orthogonal p hell hm

example : ∀ i j : Fin 36, cssRowDot 36 (bbA bb72Params) (bbB bb72Params) i j = false :=
  bb72_css_orthogonal

example : ∀ i j : Fin 45, cssRowDot 45 (bbA bb90Params) (bbB bb90Params) i j = false :=
  bb90_css_orthogonal

example : ∀ i j : Fin 54, cssRowDot 54 (bbA bb108Params) (bbB bb108Params) i j = false :=
  bb108_css_orthogonal

example : ∀ i j : Fin 72, cssRowDot 72 (bbA grossParams) (bbB grossParams) i j = false :=
  gross_css_orthogonal

example : ∀ i j : Fin 144, cssRowDot 144 (bbA bb288Params) (bbB bb288Params) i j = false :=
  bb288_css_orthogonal

/-- Certified `BB72 [[72, 12, 6]]` dual Z-logical commutes with all 36 X-checks. -/
example : ∀ i : Fin 36, dotGF2 72 (bbHx bb72Params i) bb72LzRow = false :=
  bb72_lz_commutes_hx

/-- Certified `BB72 [[72, 12, 6]]` weight-6 undetectable logical witness certifies `d_X ≤ 6`. -/
example (d_X : Nat)
    (hdist : ∀ f : Fin 72 → Bool,
      IsUndetectableLogical 36 1 72 (bbHz bb72Params) (fun _ => bb72LzRow) f →
      d_X ≤ hammingWeight 72 f) :
    d_X ≤ 6 :=
  bb72_distance_upper_bound_6 d_X hdist

/-- Certified `BB90 [[90, 8, 10]]` dual Z-logical commutes with all 45 X-checks and has weight 10. -/
example : (∀ i : Fin 45, dotGF2 90 (bbHx bb90Params i) bb90LzRow = false) ∧
    hammingWeight 90 bb90LzRow = 10 :=
  ⟨bb90_lz_commutes_hx, bb90_lz_weight_10⟩

/-- Certified `BB90 [[90, 8, 10]]` weight-10 undetectable logical witness certifies `d_X ≤ 10`. -/
example (d_X : Nat)
    (hdist : ∀ f : Fin 90 → Bool,
      IsUndetectableLogical 45 1 90 (bbHz bb90Params) (fun _ => bb90LzRow) f →
      d_X ≤ hammingWeight 90 f) :
    d_X ≤ 10 :=
  bb90_distance_upper_bound_10 d_X hdist

/-- Certified `BB108 [[108, 8, 10]]` dual Z-logical commutes with all 54 X-checks. -/
example : ∀ i : Fin 54, dotGF2 108 (bbHx bb108Params i) bb108LzRow = false :=
  bb108_lz_commutes_hx

/-- Certified `BB108 [[108, 8, 10]]` weight-10 undetectable logical witness certifies `d_X ≤ 10`. -/
example (d_X : Nat)
    (hdist : ∀ f : Fin 108 → Bool,
      IsUndetectableLogical 54 1 108 (bbHz bb108Params) (fun _ => bb108LzRow) f →
      d_X ≤ hammingWeight 108 f) :
    d_X ≤ 10 :=
  bb108_distance_upper_bound_10 d_X hdist

/-- Certified IBM depth-7 interleaved SEC schedule has zero ancilla crosstalk across all 9 pairs. -/
example : ∀ (p q : Fin 3),
    (propagateAncX
      (decide (ibmDepth7TickX ⟨p.val, Nat.lt_trans p.isLt (by decide)⟩ <
               ibmDepth7TickZ ⟨q.val, Nat.lt_trans q.isLt (by decide)⟩))
      (decide (ibmDepth7TickX ⟨q.val + 3, Nat.add_lt_add_right q.isLt 3⟩ <
               ibmDepth7TickZ ⟨p.val + 3, Nat.add_lt_add_right p.isLt 3⟩))).ancZ = false :=
  ibm_depth7_sec_zero_crosstalk

/-- Certified non-abelian `Mitten300 [[300, 60, 14]]` (`C_10 × S_3`) left-right action commutativity & non-commutativity. -/
example (a h b : G60) : mulG60 (mulG60 a h) b = mulG60 a (mulG60 h b) :=
  mitten300_left_right_commutes a h b

example :
    mulG60 ⟨⟨0, by decide⟩, true, ⟨0, by decide⟩⟩ ⟨⟨0, by decide⟩, false, ⟨1, by decide⟩⟩ ≠
    mulG60 ⟨⟨0, by decide⟩, false, ⟨1, by decide⟩⟩ ⟨⟨0, by decide⟩, true, ⟨0, by decide⟩⟩ :=
  mitten300_c10xs3_nonabelian

/-! ## Strict Constructive Axiom Pinning (`⊆ {propext, Quot.sound}`, `0 Classical.choice`) -/

/-- info: 'QLDPCFrontier.BivariateCSS.css_orthogonality_of_commuting' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms QLDPCFrontier.BivariateCSS.css_orthogonality_of_commuting

/-- info: 'QLDPCFrontier.BivariateCSS.shiftMat_comm' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms QLDPCFrontier.BivariateCSS.shiftMat_comm

/-- info: 'QLDPCFrontier.BivariateCSS.cyclic_bb_css_orthogonal' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms QLDPCFrontier.BivariateCSS.cyclic_bb_css_orthogonal

/-- info: 'QLDPCFrontier.BivariateCSS.witness_422_symplectic' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms QLDPCFrontier.BivariateCSS.witness_422_symplectic

/-- info: 'QLDPCFrontier.PauliTableauSEC.cnot_involutive' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms QLDPCFrontier.PauliTableauSEC.cnot_involutive

/-- info: 'QLDPCFrontier.PauliTableauSEC.cnot_preserves_symplectic' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms QLDPCFrontier.PauliTableauSEC.cnot_preserves_symplectic

/-- info: 'QLDPCFrontier.PauliTableauSEC.interleaved_sec_zero_crosstalk_iff' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms QLDPCFrontier.PauliTableauSEC.interleaved_sec_zero_crosstalk_iff

/-- info: 'QLDPCFrontier.PauliTableauSEC.bb_weight6_hook_equiv_bound' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms QLDPCFrontier.PauliTableauSEC.bb_weight6_hook_equiv_bound

/-- info: 'QLDPCFrontier.GuidedFrontierDP.xorFin16_involutive' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms QLDPCFrontier.GuidedFrontierDP.xorFin16_involutive

/-- info: 'QLDPCFrontier.GuidedFrontierDP.sum16_xor_invariant' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms QLDPCFrontier.GuidedFrontierDP.sum16_xor_invariant

/-- info: 'QLDPCFrontier.GuidedFrontierDP.zmm16_xor_conv_conserves_mass' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms QLDPCFrontier.GuidedFrontierDP.zmm16_xor_conv_conserves_mass

/-- info: 'QLDPCFrontier.GuidedFrontierDP.coset_merge_distributes' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms QLDPCFrontier.GuidedFrontierDP.coset_merge_distributes

/-- info: 'QLDPCFrontier.GuidedFrontierDP.pruned_coset_lower_bound' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms QLDPCFrontier.GuidedFrontierDP.pruned_coset_lower_bound

/-- info: 'QLDPCFrontier.GuidedFrontierDP.corrupted_weight_breaks_exact_coset' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms QLDPCFrontier.GuidedFrontierDP.corrupted_weight_breaks_exact_coset

/-- info: 'QLDPCFrontier.SlidingWindowAndProximity.hammingWeight_xor_le_add' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms QLDPCFrontier.SlidingWindowAndProximity.hammingWeight_xor_le_add

/-- info: 'QLDPCFrontier.SlidingWindowAndProximity.proxima_proximity_upper_bound' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms QLDPCFrontier.SlidingWindowAndProximity.proxima_proximity_upper_bound

/-- info: 'QLDPCFrontier.SlidingWindowAndProximity.sliding_window_residual_invariance' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms QLDPCFrontier.SlidingWindowAndProximity.sliding_window_residual_invariance

/-- info: 'QLDPCFrontier.CertifiedBBWitnesses.bb_css_orthogonal' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms QLDPCFrontier.CertifiedBBWitnesses.bb_css_orthogonal

/-- info: 'QLDPCFrontier.CertifiedBBWitnesses.bb72_css_orthogonal' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms QLDPCFrontier.CertifiedBBWitnesses.bb72_css_orthogonal

/-- info: 'QLDPCFrontier.CertifiedBBWitnesses.bb90_css_orthogonal' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms QLDPCFrontier.CertifiedBBWitnesses.bb90_css_orthogonal

/-- info: 'QLDPCFrontier.CertifiedBBWitnesses.bb108_css_orthogonal' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms QLDPCFrontier.CertifiedBBWitnesses.bb108_css_orthogonal

/-- info: 'QLDPCFrontier.CertifiedBBWitnesses.gross_css_orthogonal' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms QLDPCFrontier.CertifiedBBWitnesses.gross_css_orthogonal

/-- info: 'QLDPCFrontier.CertifiedBBWitnesses.bb288_css_orthogonal' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms QLDPCFrontier.CertifiedBBWitnesses.bb288_css_orthogonal

/-- info: 'QLDPCFrontier.CertifiedBBWitnesses.bb72_lz_commutes_hx' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms QLDPCFrontier.CertifiedBBWitnesses.bb72_lz_commutes_hx

/-- info: 'QLDPCFrontier.CertifiedBBWitnesses.bb72_distance_upper_bound_6' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms QLDPCFrontier.CertifiedBBWitnesses.bb72_distance_upper_bound_6

/-- info: 'QLDPCFrontier.CertifiedBBWitnesses.bb90_lz_commutes_hx' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms QLDPCFrontier.CertifiedBBWitnesses.bb90_lz_commutes_hx

/-- info: 'QLDPCFrontier.CertifiedBBWitnesses.bb90_lz_weight_10' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms QLDPCFrontier.CertifiedBBWitnesses.bb90_lz_weight_10

/-- info: 'QLDPCFrontier.CertifiedBBWitnesses.bb90_distance_upper_bound_10' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms QLDPCFrontier.CertifiedBBWitnesses.bb90_distance_upper_bound_10

/-- info: 'QLDPCFrontier.CertifiedBBWitnesses.bb108_lz_commutes_hx' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms QLDPCFrontier.CertifiedBBWitnesses.bb108_lz_commutes_hx

/-- info: 'QLDPCFrontier.CertifiedBBWitnesses.bb108_distance_upper_bound_10' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms QLDPCFrontier.CertifiedBBWitnesses.bb108_distance_upper_bound_10

/-- info: 'QLDPCFrontier.CertifiedBBWitnesses.ibm_depth7_sec_zero_crosstalk' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms QLDPCFrontier.CertifiedBBWitnesses.ibm_depth7_sec_zero_crosstalk

/-- info: 'QLDPCFrontier.CertifiedBBWitnesses.mitten300_left_right_commutes' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms QLDPCFrontier.CertifiedBBWitnesses.mitten300_left_right_commutes

/-- info: 'QLDPCFrontier.CertifiedBBWitnesses.mitten300_c10xs3_nonabelian' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms QLDPCFrontier.CertifiedBBWitnesses.mitten300_c10xs3_nonabelian

end QLDPCFrontier.Challenge
