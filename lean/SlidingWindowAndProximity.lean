import BivariateCSS

/-!
# T4: DEM Proximity Distance Upper-Bound Soundness & Sliding-Window Residual Invariance (`SlidingWindowAndProximity.lean`)

Pure `Init`-only Lean 4.37.0 formalization (`0` Mathlib, `0 sorryAx`, `0 native_decide`).
Proves:
1. `hammingWeight_xor_le_add`: Exact Hamming-weight triangle inequality on `F_2^n`.
2. `proxima_proximity_upper_bound`: Any seed fault `f_seed` plus completion `f_comp` whose
   GF(2) sum is an undetectable logical fault (`D (f_seed ⊕ f_comp) = 0`, `L (f_seed ⊕ f_comp) ≠ 0`)
   certifies a mathematically sound upper bound `d_circ ≤ wt(f_seed) + wt(f_comp)` on circuit-level distance.
3. `sliding_window_residual_invariance`: Partitioning faults into committed prefix `e_pre`
   and remaining suffix `e_rem` satisfies `D_pre e_pre ⊕ D_rem e_rem = s` if and only if
   `D_rem e_rem = s ⊕ D_pre e_pre` (exact boundary syndrome shift of `(W, S)` sliding-window commits).
-/

namespace QLDPCFrontier.SlidingWindowAndProximity

open QLDPCFrontier.BivariateCSS

/-- Convert a Boolean indicator bit into `0` or `1` without dependent `Decidable` terms. -/
def boolToNat : Bool → Nat
  | false => 0
  | true => 1

private theorem boolToNat_xor_le (a b : Bool) :
    boolToNat (xor a b) ≤ boolToNat a + boolToNat b := by
  cases a <;> cases b <;> decide

/-- Recursive Hamming weight of a Boolean fault indicator vector `v : Fin n → Bool`. -/
def hammingWeight : (n : Nat) → (Fin n → Bool) → Nat
  | 0, _ => 0
  | n + 1, v =>
    hammingWeight n (fun i => v i.castSucc) + boolToNat (v (Fin.last n))

/--
**Theorem T4a (`hammingWeight_xor_le_add`):**
Exact subadditivity (triangle inequality) of Hamming weight under GF(2) vector addition.
-/
theorem hammingWeight_xor_le_add : ∀ (n : Nat) (u v : Fin n → Bool),
    hammingWeight n (fun i => xor (u i) (v i)) ≤ hammingWeight n u + hammingWeight n v
  | 0, _, _ => Nat.le_refl 0
  | n + 1, u, v => by
    have ih := hammingWeight_xor_le_add n (fun i => u i.castSucc) (fun i => v i.castSucc)
    have hstep := boolToNat_xor_le (u (Fin.last n)) (v (Fin.last n))
    simp only [hammingWeight]
    rw [Nat.add_add_add_comm]
    exact Nat.add_le_add ih hstep

/-- An undetectable logical fault in DEM `(D, L)`: zero detector syndrome and non-zero logical flip. -/
def IsUndetectableLogical
    (m k n : Nat) (D : Fin m → Fin n → Bool) (L : Fin k → Fin n → Bool)
    (f : Fin n → Bool) : Prop :=
  (∀ i : Fin m, dotGF2 n (D i) f = false) ∧
  (∃ j : Fin k, dotGF2 n (L j) f = true)

/--
**Theorem T4b (`proxima_proximity_upper_bound`):**
If `d_circ` is the exact circuit-level distance (lower-bounding every undetectable logical fault),
and a seed fault `f_seed` plus completion `f_comp` form an undetectable logical fault
`f_seed ⊕ f_comp`, then `d_circ ≤ wt(f_seed) + wt(f_comp)`.
-/
theorem proxima_proximity_upper_bound
    (m k n d_circ : Nat)
    (D : Fin m → Fin n → Bool) (L : Fin k → Fin n → Bool)
    (hdist : ∀ f : Fin n → Bool, IsUndetectableLogical m k n D L f → d_circ ≤ hammingWeight n f)
    (f_seed f_comp : Fin n → Bool)
    (hlog : IsUndetectableLogical m k n D L (fun t => xor (f_seed t) (f_comp t))) :
    d_circ ≤ hammingWeight n f_seed + hammingWeight n f_comp := by
  have h1 := hdist (fun t => xor (f_seed t) (f_comp t)) hlog
  have h2 := hammingWeight_xor_le_add n f_seed f_comp
  exact Nat.le_trans h1 h2

/--
**Theorem T4c (`sliding_window_residual_invariance`):**
In `(W, S)` sliding-window qLDPC decoding, committing prefix decision `e_pre` over boundary
checks `D_pre` preserves exact linear syndrome consistency iff the remaining window satisfies
the shifted residual syndrome `s_rem = s ⊕ D_pre e_pre`.
-/
theorem sliding_window_residual_invariance
    (m n1 n2 : Nat)
    (D_pre : Fin m → Fin n1 → Bool) (D_rem : Fin m → Fin n2 → Bool)
    (e_pre : Fin n1 → Bool) (e_rem : Fin n2 → Bool)
    (s : Fin m → Bool) :
    (∀ i : Fin m, xor (dotGF2 n1 (D_pre i) e_pre) (dotGF2 n2 (D_rem i) e_rem) = s i) ↔
    (∀ i : Fin m, dotGF2 n2 (D_rem i) e_rem = xor (s i) (dotGF2 n1 (D_pre i) e_pre)) := by
  constructor
  · intro h i
    have hi := h i
    rw [← hi]
    cases dotGF2 n1 (D_pre i) e_pre <;> cases dotGF2 n2 (D_rem i) e_rem <;> rfl
  · intro h i
    rw [h i]
    cases dotGF2 n1 (D_pre i) e_pre <;> cases s i <;> rfl

end QLDPCFrontier.SlidingWindowAndProximity
