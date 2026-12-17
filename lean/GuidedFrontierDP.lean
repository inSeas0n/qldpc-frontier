/-!
# T3: `ZMM16` 16-Lane XOR-Convolution Mass Conservation & Zero-Bias Coset DP (`GuidedFrontierDP.lean`)

Pure `Init`-only Lean 4.37.0 formalization (`0` Mathlib, `0 sorryAx`, `0 native_decide`).
Proves:
1. Over `Fin 16` (`|b| = 4` check blocks matching one 512-bit AVX-512 `ZMM` register of 16 floats),
   `u ↦ u ^^^ mu` is an exact involution (`xorFin16_involutive`) and preserves the 16-lane sum
   (`sum16_xor_invariant`).
2. `zmm16_xor_conv_conserves_mass`: For ANY scale `S`, ANY `q ≤ S`, ANY incidence mask `mu : Fin 16`,
   and ANY non-negative distribution `P : Fin 16 → Nat`, the single-register XOR-convolution step
   `P'[u] = (S - q) * P[u] + q * P[u ^^^ mu]` conserves exact total probability mass `S * sum16 P`.
3. `coset_merge_distributes`: Merging equivalent prefixes `(r, ℓ)` preserves exact coset-mass
   linearity under fault extensions.
4. `pruned_coset_lower_bound`: Any BP-guided pruning predicate `keep` yields a sound, unbiased
   lower bound `sumList (ms.filter keep) ≤ sumList ms` when transitions use true weights `p_t`.
5. `corrupted_weight_breaks_exact_coset`: Substituting a distinct guide weight `q ≠ p` into
   transition mass updates strictly violates exact coset mass on any non-zero state `m > 0`.
-/

namespace QLDPCFrontier.GuidedFrontierDP

/-- Exact 4-bit bitwise XOR on `Nat` (pure structural arithmetic, zero `Classical.choice`). -/
def xor4Bit (a b : Nat) : Nat :=
  (if (a % 2 != b % 2) then 1 else 0) +
  (if ((a / 2) % 2 != (b / 2) % 2) then 2 else 0) +
  (if ((a / 4) % 2 != (b / 4) % 2) then 4 else 0) +
  (if ((a / 8) % 2 != (b / 8) % 2) then 8 else 0)

theorem xor4Bit_lt_16 (a b : Nat) : xor4Bit a b < 16 := by
  unfold xor4Bit
  cases (a % 2 != b % 2) <;>
  cases ((a / 2) % 2 != (b / 2) % 2) <;>
  cases ((a / 4) % 2 != (b / 4) % 2) <;>
  cases ((a / 8) % 2 != (b / 8) % 2) <;> decide

/-- Bitwise XOR permutation on `Fin 16` (exact index map of AVX-512 `vpermps` on a 16-float ZMM). -/
def xorFin16 (u mu : Fin 16) : Fin 16 :=
  ⟨xor4Bit u.val mu.val, xor4Bit_lt_16 u.val mu.val⟩

private theorem fin16_elim (P : Fin 16 → Prop)
    (h0 : P ⟨0, by decide⟩) (h1 : P ⟨1, by decide⟩)
    (h2 : P ⟨2, by decide⟩) (h3 : P ⟨3, by decide⟩)
    (h4 : P ⟨4, by decide⟩) (h5 : P ⟨5, by decide⟩)
    (h6 : P ⟨6, by decide⟩) (h7 : P ⟨7, by decide⟩)
    (h8 : P ⟨8, by decide⟩) (h9 : P ⟨9, by decide⟩)
    (h10 : P ⟨10, by decide⟩) (h11 : P ⟨11, by decide⟩)
    (h12 : P ⟨12, by decide⟩) (h13 : P ⟨13, by decide⟩)
    (h14 : P ⟨14, by decide⟩) (h15 : P ⟨15, by decide⟩)
    (x : Fin 16) : P x := by
  rcases x with ⟨v, hv⟩
  match v, hv with
  | 0, _ => exact h0
  | 1, _ => exact h1
  | 2, _ => exact h2
  | 3, _ => exact h3
  | 4, _ => exact h4
  | 5, _ => exact h5
  | 6, _ => exact h6
  | 7, _ => exact h7
  | 8, _ => exact h8
  | 9, _ => exact h9
  | 10, _ => exact h10
  | 11, _ => exact h11
  | 12, _ => exact h12
  | 13, _ => exact h13
  | 14, _ => exact h14
  | 15, _ => exact h15
  | k + 16, hv => exact False.elim (Nat.not_lt_of_le (Nat.le_add_left 16 k) hv)

/--
**Theorem T3a (`xorFin16_involutive`):**
For every lane `u : Fin 16` and incidence mask `mu : Fin 16`, XOR-shuffling twice is the identity.
-/
theorem xorFin16_involutive : ∀ (u mu : Fin 16), xorFin16 (xorFin16 u mu) mu = u := by
  intro u mu
  rcases u with ⟨u, hu⟩
  rcases mu with ⟨m, hm⟩
  match u, hu with
  | 0, _ | 1, _ | 2, _ | 3, _ | 4, _ | 5, _ | 6, _ | 7, _
  | 8, _ | 9, _ | 10, _ | 11, _ | 12, _ | 13, _ | 14, _ | 15, _ =>
    match m, hm with
    | 0, _ | 1, _ | 2, _ | 3, _ | 4, _ | 5, _ | 6, _ | 7, _
    | 8, _ | 9, _ | 10, _ | 11, _ | 12, _ | 13, _ | 14, _ | 15, _ =>
      apply Fin.ext; dsimp only [xorFin16]; decide
    | k + 16, hm => exact False.elim (Nat.not_lt_of_le (Nat.le_add_left 16 k) hm)
  | k + 16, hu => exact False.elim (Nat.not_lt_of_le (Nat.le_add_left 16 k) hu)

/-- Explicit 16-lane sum over a `ZMM16` register (`Fin 16 → Nat`). -/
def sum16 (P : Fin 16 → Nat) : Nat :=
  P ⟨0, by decide⟩ + P ⟨1, by decide⟩ + P ⟨2, by decide⟩ + P ⟨3, by decide⟩ +
  P ⟨4, by decide⟩ + P ⟨5, by decide⟩ + P ⟨6, by decide⟩ + P ⟨7, by decide⟩ +
  P ⟨8, by decide⟩ + P ⟨9, by decide⟩ + P ⟨10, by decide⟩ + P ⟨11, by decide⟩ +
  P ⟨12, by decide⟩ + P ⟨13, by decide⟩ + P ⟨14, by decide⟩ + P ⟨15, by decide⟩

private def sum2 (a b : Nat) : Nat := a + b
private def sum4 (a b c d : Nat) : Nat := sum2 (sum2 a b) (sum2 c d)
private def sum8 (a b c d e f g h : Nat) : Nat := sum2 (sum4 a b c d) (sum4 e f g h)

private def tree16 (P : Fin 16 → Nat) : Nat :=
  sum2
    (sum8 (P ⟨0, by decide⟩) (P ⟨1, by decide⟩) (P ⟨2, by decide⟩) (P ⟨3, by decide⟩)
          (P ⟨4, by decide⟩) (P ⟨5, by decide⟩) (P ⟨6, by decide⟩) (P ⟨7, by decide⟩))
    (sum8 (P ⟨8, by decide⟩) (P ⟨9, by decide⟩) (P ⟨10, by decide⟩) (P ⟨11, by decide⟩)
          (P ⟨12, by decide⟩) (P ⟨13, by decide⟩) (P ⟨14, by decide⟩) (P ⟨15, by decide⟩))

private theorem sum16_eq_tree16 (P : Fin 16 → Nat) : sum16 P = tree16 P := by
  unfold sum16 tree16 sum8 sum4 sum2
  simp only [Nat.add_assoc]

private theorem sum2_congr {a1 a2 b1 b2 : Nat} (ha : a1 = a2) (hb : b1 = b2) :
    sum2 a1 b1 = sum2 a2 b2 := by
  rw [ha, hb]

private theorem sum2_swap (a b : Nat) : sum2 b a = sum2 a b :=
  Nat.add_comm b a

private theorem sum4_swap1 (a b c d : Nat) : sum4 b a d c = sum4 a b c d :=
  sum2_congr (sum2_swap a b) (sum2_swap c d)

private theorem sum4_swap2 (a b c d : Nat) : sum4 c d a b = sum4 a b c d :=
  sum2_swap (sum2 a b) (sum2 c d)

private theorem sum4_swap3 (a b c d : Nat) : sum4 d c b a = sum4 a b c d :=
  Eq.trans (sum4_swap2 b a d c) (sum4_swap1 a b c d)

private theorem sum8_swap1 (a b c d e f g h : Nat) :
    sum8 b a d c f e h g = sum8 a b c d e f g h :=
  sum2_congr (sum4_swap1 a b c d) (sum4_swap1 e f g h)

private theorem sum8_swap2 (a b c d e f g h : Nat) :
    sum8 c d a b g h e f = sum8 a b c d e f g h :=
  sum2_congr (sum4_swap2 a b c d) (sum4_swap2 e f g h)

private theorem sum8_swap3 (a b c d e f g h : Nat) :
    sum8 d c b a h g f e = sum8 a b c d e f g h :=
  sum2_congr (sum4_swap3 a b c d) (sum4_swap3 e f g h)

private theorem sum8_swap4 (a b c d e f g h : Nat) :
    sum8 e f g h a b c d = sum8 a b c d e f g h :=
  sum2_swap (sum4 a b c d) (sum4 e f g h)

private theorem sum8_swap5 (a b c d e f g h : Nat) :
    sum8 f e h g b a d c = sum8 a b c d e f g h :=
  Eq.trans (sum8_swap4 b a d c f e h g) (sum8_swap1 a b c d e f g h)

private theorem sum8_swap6 (a b c d e f g h : Nat) :
    sum8 g h e f c d a b = sum8 a b c d e f g h :=
  Eq.trans (sum8_swap4 c d a b g h e f) (sum8_swap2 a b c d e f g h)

private theorem sum8_swap7 (a b c d e f g h : Nat) :
    sum8 h g f e d c b a = sum8 a b c d e f g h :=
  Eq.trans (sum8_swap4 d c b a h g f e) (sum8_swap3 a b c d e f g h)

private theorem sum2_add (a1 b1 a2 b2 : Nat) :
    sum2 (a1 + a2) (b1 + b2) = sum2 a1 b1 + sum2 a2 b2 :=
  Nat.add_add_add_comm a1 a2 b1 b2

private theorem sum4_add (a1 b1 c1 d1 a2 b2 c2 d2 : Nat) :
    sum4 (a1 + a2) (b1 + b2) (c1 + c2) (d1 + d2) = sum4 a1 b1 c1 d1 + sum4 a2 b2 c2 d2 := by
  unfold sum4
  rw [sum2_add, sum2_add, sum2_add]

private theorem sum8_add (a1 b1 c1 d1 e1 f1 g1 h1 a2 b2 c2 d2 e2 f2 g2 h2 : Nat) :
    sum8 (a1 + a2) (b1 + b2) (c1 + c2) (d1 + d2) (e1 + e2) (f1 + f2) (g1 + g2) (h1 + h2) =
    sum8 a1 b1 c1 d1 e1 f1 g1 h1 + sum8 a2 b2 c2 d2 e2 f2 g2 h2 := by
  unfold sum8
  rw [sum4_add, sum4_add, sum2_add]

/--
**Theorem T3b (`sum16_xor_invariant`):**
For ANY `mu : Fin 16` and ANY lane array `P : Fin 16 → Nat`, permuting lanes by `u ↦ u ^^^ mu`
preserves the exact 16-lane sum.
-/
theorem sum16_xor_invariant (mu : Fin 16) (P : Fin 16 → Nat) :
    sum16 (fun u => P (xorFin16 u mu)) = sum16 P := by
  rw [sum16_eq_tree16, sum16_eq_tree16]
  refine fin16_elim (fun m => tree16 (fun u => P (xorFin16 u m)) = tree16 P)
    ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ mu
  · rfl
  · exact sum2_congr (sum8_swap1 ..) (sum8_swap1 ..)
  · exact sum2_congr (sum8_swap2 ..) (sum8_swap2 ..)
  · exact sum2_congr (sum8_swap3 ..) (sum8_swap3 ..)
  · exact sum2_congr (sum8_swap4 ..) (sum8_swap4 ..)
  · exact sum2_congr (sum8_swap5 ..) (sum8_swap5 ..)
  · exact sum2_congr (sum8_swap6 ..) (sum8_swap6 ..)
  · exact sum2_congr (sum8_swap7 ..) (sum8_swap7 ..)
  · exact sum2_swap _ _
  · exact Eq.trans (sum2_swap _ _) (sum2_congr (sum8_swap1 ..) (sum8_swap1 ..))
  · exact Eq.trans (sum2_swap _ _) (sum2_congr (sum8_swap2 ..) (sum8_swap2 ..))
  · exact Eq.trans (sum2_swap _ _) (sum2_congr (sum8_swap3 ..) (sum8_swap3 ..))
  · exact Eq.trans (sum2_swap _ _) (sum2_congr (sum8_swap4 ..) (sum8_swap4 ..))
  · exact Eq.trans (sum2_swap _ _) (sum2_congr (sum8_swap5 ..) (sum8_swap5 ..))
  · exact Eq.trans (sum2_swap _ _) (sum2_congr (sum8_swap6 ..) (sum8_swap6 ..))
  · exact Eq.trans (sum2_swap _ _) (sum2_congr (sum8_swap7 ..) (sum8_swap7 ..))

/-- Fixed-point scaled 16-lane XOR convolution matching Guided Frontier Algorithm 1 (`|b| = 4`). -/
def zmm16XorConv (S q : Nat) (mu : Fin 16) (P : Fin 16 → Nat) (u : Fin 16) : Nat :=
  (S - q) * P u + q * P (xorFin16 u mu)

theorem sum16_add (A B : Fin 16 → Nat) :
    sum16 (fun u => A u + B u) = sum16 A + sum16 B := by
  rw [sum16_eq_tree16, sum16_eq_tree16, sum16_eq_tree16]
  unfold tree16
  rw [sum8_add, sum8_add, sum2_add]

theorem sum16_mul_left (c : Nat) (A : Fin 16 → Nat) :
    sum16 (fun u => c * A u) = c * sum16 A := by
  simp only [sum16, Nat.mul_add]

/--
**Theorem T3c (`zmm16_xor_conv_conserves_mass`):**
For ANY positive integer scale `S`, ANY probability numerator `q ≤ S`, ANY incidence mask
`mu : Fin 16`, and ANY non-negative 16-lane table `P`, one `ZMM16` backward XOR-convolution step
conserves exact total probability mass: `sum16 (zmm16XorConv S q mu P) = S * sum16 P`.
-/
theorem zmm16_xor_conv_conserves_mass (S q : Nat) (hq : q ≤ S) (mu : Fin 16) (P : Fin 16 → Nat) :
    sum16 (zmm16XorConv S q mu P) = S * sum16 P := by
  unfold zmm16XorConv
  rw [sum16_add, sum16_mul_left, sum16_mul_left, sum16_xor_invariant mu P]
  rw [← Nat.add_mul, Nat.sub_add_cancel hq]

/--
**Theorem T3d (`coset_merge_distributes`):**
Merging two partial prefixes with identical `(open_residual, logical_parity)` into a single
accumulated mass `m1 + m2` before multiplying by transition weight `w` equals extending them
separately and summing (`exact coset DP factorization`).
-/
theorem coset_merge_distributes (m1 m2 w : Nat) :
    (m1 + m2) * w = m1 * w + m2 * w :=
  Nat.add_mul m1 m2 w

/-- Exact sum of a list of non-negative prefix masses. -/
def sumList : List Nat → Nat
  | [] => 0
  | x :: xs => x + sumList xs

/--
**Theorem T3e (`pruned_coset_lower_bound`):**
Under ANY pruning rule `keep : Nat → Bool` (including BP block lookahead scores `σ_t`),
the accumulated pruned coset mass using true transition weights is ALWAYS an exact
non-inflating lower bound on the unpruned coset mass: `sumList (ms.filter keep) ≤ sumList ms`.
-/
theorem pruned_coset_lower_bound (keep : Nat → Bool) :
    ∀ (ms : List Nat), sumList (ms.filter keep) ≤ sumList ms
  | [] => Nat.le_refl 0
  | x :: xs => by
    have ih := pruned_coset_lower_bound keep xs
    simp only [List.filter]
    cases keep x
    · simp only [sumList]
      exact Nat.le_trans ih (Nat.le_add_left _ x)
    · simp only [sumList]
      exact Nat.add_le_add_left ih x

/--
**Theorem T3f (`corrupted_weight_breaks_exact_coset`):**
If a non-zero prefix mass `m > 0` is updated with a guide probability `q ≠ p` instead of
the true prior weight `p`, exact coset calibration is strictly broken (`m * q ≠ m * p`).
-/
theorem corrupted_weight_breaks_exact_coset (m p q : Nat) (hm : 0 < m) (hne : q ≠ p) :
    m * q ≠ m * p := by
  intro heq
  exact hne (Nat.eq_of_mul_eq_mul_left hm heq)

end QLDPCFrontier.GuidedFrontierDP
