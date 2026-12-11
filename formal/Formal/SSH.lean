/-
Copyright (c) 2026 Topological Photonic Crystal Optimizer. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Topological Photonic Crystal Optimizer Research Program
-/
module

public import Mathlib.Analysis.Complex.Norm
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
public import Mathlib.LinearAlgebra.Matrix.Determinant.Basic
public import Mathlib.LinearAlgebra.Matrix.Hermitian
public import Mathlib.Tactic

/-!
# Analytical SSH Bloch Operator, Chiral Symmetry Breaking, and Phase-Retrieval Non-Uniqueness

Formalizes the 2x2 Hermitian Bloch theory audited in `docs/LITERATURE_REVIEW.md` (§3.1,
Hotte-Kilburn 2026 Ph.D. thesis, Ch. 5 Eq. 71):

1. **General 2x2 Hermitian Bloch operator `blochOp d0 dx dy dz`** and its exact eigenvalues
   `d0 ± √(dx² + dy² + dz²)` (with explicit nonzero eigenvectors and full characteristic
   polynomial factorization).
2. **Squared-frequency SSH operator `sshSqOp C h q`** matching the equal-diagonal (`dz = 0`)
   tight-binding model `K(q)` of Hotte-Kilburn (2026), Ch. 5 Eq. 71.
3. **Chiral symmetry & breaking theorems:**
   - When `d0 = 0` and `dz = 0`, `σ_z H + H σ_z = 0` and eigenvalues pair symmetrically
     (`λ₊ + λ₋ = 0`).
   - Any `d0 ≠ 0` shifts the band midpoint (`λ₊ + λ₋ = 2 d0`); any `dz ≠ 0` breaks chiral
     anticommutation and strictly widens the splitting beyond `√(dx² + dy²)`, remaining open
     even at `dx = dy = 0` (modeling on-site hole-radius disorder or A/B wall asymmetry).
4. **Fourier phase-retrieval non-uniqueness (Hotte-Kilburn Ch. 5):**
   Swapping trivial (`v > w`) and topological (`v < w`) dimerizations leaves `‖v + w e^{i θ}‖²`
   and the squared-frequency band curves `C(θ) ± |h(θ)|` identical for all `θ : ℝ`, proving
   that bulk eigenvalues alone cannot distinguish topological from trivial dimerizations.
-/

@[expose] public section

namespace Formal.SSH

open Matrix Complex

/-- Identity Pauli matrix `σ₀`. -/
def sigma0 : Matrix (Fin 2) (Fin 2) ℂ := !![1, 0; 0, 1]

/-- Pauli matrix `σ_x`. -/
def sigmaX : Matrix (Fin 2) (Fin 2) ℂ := !![0, 1; 1, 0]

/-- Pauli matrix `σ_y`. -/
def sigmaY : Matrix (Fin 2) (Fin 2) ℂ := !![0, -I; I, 0]

/-- Chiral Pauli matrix `σ_z`. -/
def sigmaZ : Matrix (Fin 2) (Fin 2) ℂ := !![1, 0; 0, -1]

@[simp]
lemma sigmaZ_sq : sigmaZ * sigmaZ = (1 : Matrix (Fin 2) (Fin 2) ℂ) := by
  ext i j
  fin_cases i <;> fin_cases j <;> simp [sigmaZ]

/-- General 2x2 Hermitian Bloch operator `d0 σ₀ + dx σ_x + dy σ_y + dz σ_z`. -/
noncomputable def blochOp (d0 dx dy dz : ℝ) : Matrix (Fin 2) (Fin 2) ℂ :=
  (d0 : ℂ) • sigma0 + (dx : ℂ) • sigmaX + (dy : ℂ) • sigmaY + (dz : ℂ) • sigmaZ

lemma blochOp_matrix_form (d0 dx dy dz : ℝ) :
    blochOp d0 dx dy dz =
      !![(d0 : ℂ) + (dz : ℂ), (dx : ℂ) - I * (dy : ℂ);
        (dx : ℂ) + I * (dy : ℂ), (d0 : ℂ) - (dz : ℂ)] := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [blochOp, sigma0, sigmaX, sigmaY, sigmaZ] <;> ring

/-- Every `blochOp d0 dx dy dz` with real Pauli coefficients is Hermitian (`Hᴴ = H`). -/
theorem blochOp_isHermitian (d0 dx dy dz : ℝ) : (blochOp d0 dx dy dz).IsHermitian := by
  rw [Matrix.IsHermitian, blochOp_matrix_form]
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [conjTranspose_apply, star_sub, star_add, star_mul] <;> ring

/-- Squared-frequency SSH Bloch operator `K(q)` (Hotte-Kilburn 2026 Ph.D., Ch. 5 Eq. 71)
with equal diagonal term `C(q)` (`dz = 0`) and complex off-diagonal hopping `h(q)`. -/
def sshSqOp (C : ℝ → ℝ) (h : ℝ → ℂ) (q : ℝ) : Matrix (Fin 2) (Fin 2) ℂ :=
  !![(C q : ℂ), star (h q); h q, (C q : ℂ)]

/-- `sshSqOp C h q` is the `dz = 0` specialization of `blochOp`. -/
theorem sshSqOp_eq_blochOp (C : ℝ → ℝ) (h : ℝ → ℂ) (q : ℝ) :
    sshSqOp C h q = blochOp (C q) (h q).re (h q).im 0 := by
  rw [blochOp_matrix_form]
  ext i j
  fin_cases i <;> fin_cases j
  · simp [sshSqOp]
  · apply Complex.ext <;> simp [sshSqOp]
  · apply Complex.ext <;> simp [sshSqOp]
  · simp [sshSqOp]

theorem sshSqOp_isHermitian (C : ℝ → ℝ) (h : ℝ → ℂ) (q : ℝ) :
    (sshSqOp C h q).IsHermitian := by
  rw [sshSqOp_eq_blochOp]
  exact blochOp_isHermitian _ _ _ _

/-- Nearest-neighbor SSH inter-sublattice coupling `h(θ) = v + w e^{i θ}`. -/
noncomputable def sshHopping (v w theta : ℝ) : ℂ :=
  (v : ℂ) + (w : ℂ) * Complex.exp (I * theta)

/-- Nearest-neighbor squared-frequency SSH Bloch matrix `K(θ)`. -/
noncomputable def sshNN (C : ℝ → ℝ) (v w theta : ℝ) : Matrix (Fin 2) (Fin 2) ℂ :=
  sshSqOp C (sshHopping v w) theta

/-- Half-splitting `√(dx² + dy² + dz²)` of `blochOp d0 dx dy dz`. -/
noncomputable def halfSplit (dx dy dz : ℝ) : ℝ :=
  Real.sqrt (dx ^ 2 + dy ^ 2 + dz ^ 2)

/-- Upper eigenvalue `λ₊ = d0 + √(dx² + dy² + dz²)`. -/
noncomputable def lamPlus (d0 dx dy dz : ℝ) : ℝ :=
  d0 + halfSplit dx dy dz

/-- Lower eigenvalue `λ₋ = d0 - √(dx² + dy² + dz²)`. -/
noncomputable def lamMinus (d0 dx dy dz : ℝ) : ℝ :=
  d0 - halfSplit dx dy dz

lemma halfSplit_nonneg (dx dy dz : ℝ) : 0 ≤ halfSplit dx dy dz :=
  Real.sqrt_nonneg _

lemma halfSplit_sq (dx dy dz : ℝ) : (halfSplit dx dy dz) ^ 2 = dx ^ 2 + dy ^ 2 + dz ^ 2 :=
  Real.sq_sqrt (by positivity)

/-- Characteristic polynomial factorization `det (μ I₂ - H) = (μ - λ₊)(μ - λ₋)`. -/
theorem blochOp_charpoly (d0 dx dy dz : ℝ) (μ : ℂ) :
    Matrix.det (μ • (1 : Matrix (Fin 2) (Fin 2) ℂ) - blochOp d0 dx dy dz) =
      (μ - (lamPlus d0 dx dy dz : ℂ)) * (μ - (lamMinus d0 dx dy dz : ℂ)) := by
  rw [blochOp_matrix_form]
  have hmat :
      μ • (1 : Matrix (Fin 2) (Fin 2) ℂ) -
          !![(d0 : ℂ) + (dz : ℂ), (dx : ℂ) - I * (dy : ℂ);
            (dx : ℂ) + I * (dy : ℂ), (d0 : ℂ) - (dz : ℂ)] =
        !![μ - ((d0 : ℂ) + (dz : ℂ)), -((dx : ℂ) - I * (dy : ℂ));
          -((dx : ℂ) + I * (dy : ℂ)), μ - ((d0 : ℂ) - (dz : ℂ))] := by
    ext i j
    fin_cases i <;> fin_cases j <;> simp
  rw [hmat, Matrix.det_fin_two_of]
  have hs : ((halfSplit dx dy dz : ℂ)) ^ 2 =
      (dx : ℂ) ^ 2 + (dy : ℂ) ^ 2 + (dz : ℂ) ^ 2 := by
    exact_mod_cast halfSplit_sq dx dy dz
  have hI : I ^ 2 = (-1 : ℂ) := Complex.I_sq
  simp only [lamPlus, lamMinus, Complex.ofReal_add, Complex.ofReal_sub]
  linear_combination hs + (dy : ℂ) ^ 2 * hI

/-- Both `λ₊` and `λ₋` are roots of the characteristic polynomial of `blochOp`. -/
theorem lamPlus_isRoot (d0 dx dy dz : ℝ) :
    Matrix.det ((lamPlus d0 dx dy dz : ℂ) • (1 : Matrix (Fin 2) (Fin 2) ℂ) -
      blochOp d0 dx dy dz) = 0 := by
  rw [blochOp_charpoly, sub_self, zero_mul]

theorem lamMinus_isRoot (d0 dx dy dz : ℝ) :
    Matrix.det ((lamMinus d0 dx dy dz : ℂ) • (1 : Matrix (Fin 2) (Fin 2) ℂ) -
      blochOp d0 dx dy dz) = 0 := by
  rw [blochOp_charpoly, sub_self, mul_zero]

/-- Any eigenvalue `μ : ℂ` of `blochOp d0 dx dy dz` equals `λ₊` or `λ₋`. -/
theorem eigenvalue_dichotomy {d0 dx dy dz : ℝ} {μ : ℂ}
    (hdet : Matrix.det (μ • (1 : Matrix (Fin 2) (Fin 2) ℂ) - blochOp d0 dx dy dz) = 0) :
    μ = (lamPlus d0 dx dy dz : ℂ) ∨ μ = (lamMinus d0 dx dy dz : ℂ) := by
  rw [blochOp_charpoly, mul_eq_zero, sub_eq_zero, sub_eq_zero] at hdet
  exact hdet

private lemma mulVec_blochOp_eq (d0 dx dy dz : ℝ) (v₀ v₁ : ℂ) :
    blochOp d0 dx dy dz *ᵥ ![v₀, v₁] =
      ![((d0 : ℂ) + (dz : ℂ)) * v₀ + ((dx : ℂ) - I * (dy : ℂ)) * v₁,
        ((dx : ℂ) + I * (dy : ℂ)) * v₀ + ((d0 : ℂ) - (dz : ℂ)) * v₁] := by
  rw [blochOp_matrix_form]
  funext i
  match i with
  | 0 => simp [Matrix.mulVec, dotProduct, Fin.sum_univ_two]
  | 1 => simp [Matrix.mulVec, dotProduct, Fin.sum_univ_two]

/-- `lamPlus` has a nonzero eigenvector for all `(d0, dx, dy, dz) ∈ ℝ⁴`. -/
theorem lamPlus_has_eigenvector (d0 dx dy dz : ℝ) :
    ∃ v : Fin 2 → ℂ, v ≠ 0 ∧
      blochOp d0 dx dy dz *ᵥ v = (lamPlus d0 dx dy dz : ℂ) • v := by
  set s := halfSplit dx dy dz
  have hs_sq : (s : ℂ) ^ 2 = (dx : ℂ) ^ 2 + (dy : ℂ) ^ 2 + (dz : ℂ) ^ 2 := by
    exact_mod_cast halfSplit_sq dx dy dz
  have hs_nonneg : 0 ≤ s := halfSplit_nonneg dx dy dz
  by_cases hs0 : s = 0
  · refine ⟨![1, 0], ?_, ?_⟩
    · intro h
      have h0 : (1 : ℂ) = 0 := by simpa using congrFun h 0
      exact one_ne_zero h0
    · have hsum : dx ^ 2 + dy ^ 2 + dz ^ 2 = 0 := by
        have := halfSplit_sq dx dy dz
        change s ^ 2 = dx ^ 2 + dy ^ 2 + dz ^ 2 at this
        rw [hs0, zero_pow two_ne_zero] at this
        exact this.symm
      have hdx : dx = 0 := by nlinarith [sq_nonneg dx, sq_nonneg dy, sq_nonneg dz]
      have hdy : dy = 0 := by nlinarith [sq_nonneg dx, sq_nonneg dy, sq_nonneg dz]
      have hdz : dz = 0 := by nlinarith [sq_nonneg dx, sq_nonneg dy, sq_nonneg dz]
      have hs0' : halfSplit 0 0 0 = 0 := by unfold halfSplit; simp
      rw [mulVec_blochOp_eq]
      funext i
      match i with
      | 0 => simp [lamPlus, hdx, hdy, hdz, hs0']
      | 1 => simp [lamPlus, hdx, hdy, hdz, hs0']
  · by_cases hdz : 0 ≤ dz
    · refine ⟨![(dz : ℂ) + (s : ℂ), (dx : ℂ) + I * (dy : ℂ)], ?_, ?_⟩
      · intro h
        have h0 : (dz : ℂ) + (s : ℂ) = 0 := by simpa using congrFun h 0
        have h0r : dz + s = 0 := by exact_mod_cast h0
        have hs_pos : 0 < s := lt_of_le_of_ne hs_nonneg (Ne.symm hs0)
        linarith
      · rw [mulVec_blochOp_eq]
        funext i
        match i with
        | 0 =>
          simp only [lamPlus, Complex.ofReal_add, Pi.smul_apply, smul_eq_mul,
            Matrix.cons_val_zero]
          change ((d0 : ℂ) + (dz : ℂ)) * ((dz : ℂ) + (s : ℂ)) +
              ((dx : ℂ) - I * (dy : ℂ)) * ((dx : ℂ) + I * (dy : ℂ)) =
            ((d0 : ℂ) + (s : ℂ)) * ((dz : ℂ) + (s : ℂ))
          have hI : I ^ 2 = (-1 : ℂ) := Complex.I_sq
          linear_combination -hs_sq - (dy : ℂ) ^ 2 * hI
        | 1 =>
          simp only [lamPlus, Complex.ofReal_add, Pi.smul_apply, smul_eq_mul,
            Matrix.cons_val_one, Matrix.cons_val_fin_one]
          ring
    · have hdz_lt : dz < 0 := lt_of_not_ge hdz
      refine ⟨![(dx : ℂ) - I * (dy : ℂ), (s : ℂ) - (dz : ℂ)], ?_, ?_⟩
      · intro h
        have h1 : (s : ℂ) - (dz : ℂ) = 0 := by simpa using congrFun h 1
        have h1r : s - dz = 0 := by exact_mod_cast h1
        have hs_pos : 0 < s := lt_of_le_of_ne hs_nonneg (Ne.symm hs0)
        linarith
      · rw [mulVec_blochOp_eq]
        funext i
        match i with
        | 0 =>
          simp only [lamPlus, Complex.ofReal_add, Pi.smul_apply, smul_eq_mul,
            Matrix.cons_val_zero]
          change ((d0 : ℂ) + (dz : ℂ)) * ((dx : ℂ) - I * (dy : ℂ)) +
              ((dx : ℂ) - I * (dy : ℂ)) * ((s : ℂ) - (dz : ℂ)) =
            ((d0 : ℂ) + (s : ℂ)) * ((dx : ℂ) - I * (dy : ℂ))
          ring
        | 1 =>
          simp only [lamPlus, Complex.ofReal_add, Pi.smul_apply, smul_eq_mul,
            Matrix.cons_val_one, Matrix.cons_val_fin_one]
          change ((dx : ℂ) + I * (dy : ℂ)) * ((dx : ℂ) - I * (dy : ℂ)) +
              ((d0 : ℂ) - (dz : ℂ)) * ((s : ℂ) - (dz : ℂ)) =
            ((d0 : ℂ) + (s : ℂ)) * ((s : ℂ) - (dz : ℂ))
          have hI : I ^ 2 = (-1 : ℂ) := Complex.I_sq
          linear_combination -hs_sq - (dy : ℂ) ^ 2 * hI

/-- `lamMinus` has a nonzero eigenvector for all `(d0, dx, dy, dz) ∈ ℝ⁴`. -/
theorem lamMinus_has_eigenvector (d0 dx dy dz : ℝ) :
    ∃ v : Fin 2 → ℂ, v ≠ 0 ∧
      blochOp d0 dx dy dz *ᵥ v = (lamMinus d0 dx dy dz : ℂ) • v := by
  set s := halfSplit dx dy dz
  have hs_sq : (s : ℂ) ^ 2 = (dx : ℂ) ^ 2 + (dy : ℂ) ^ 2 + (dz : ℂ) ^ 2 := by
    exact_mod_cast halfSplit_sq dx dy dz
  have hs_nonneg : 0 ≤ s := halfSplit_nonneg dx dy dz
  by_cases hs0 : s = 0
  · refine ⟨![1, 0], ?_, ?_⟩
    · intro h
      have h0 : (1 : ℂ) = 0 := by simpa using congrFun h 0
      exact one_ne_zero h0
    · have hsum : dx ^ 2 + dy ^ 2 + dz ^ 2 = 0 := by
        have := halfSplit_sq dx dy dz
        change s ^ 2 = dx ^ 2 + dy ^ 2 + dz ^ 2 at this
        rw [hs0, zero_pow two_ne_zero] at this
        exact this.symm
      have hdx : dx = 0 := by nlinarith [sq_nonneg dx, sq_nonneg dy, sq_nonneg dz]
      have hdy : dy = 0 := by nlinarith [sq_nonneg dx, sq_nonneg dy, sq_nonneg dz]
      have hdz : dz = 0 := by nlinarith [sq_nonneg dx, sq_nonneg dy, sq_nonneg dz]
      have hs0' : halfSplit 0 0 0 = 0 := by unfold halfSplit; simp
      rw [mulVec_blochOp_eq]
      funext i
      match i with
      | 0 => simp [lamMinus, hdx, hdy, hdz, hs0']
      | 1 => simp [lamMinus, hdx, hdy, hdz, hs0']
  · by_cases hdz : dz ≤ 0
    · refine ⟨![(s : ℂ) - (dz : ℂ), -((dx : ℂ) + I * (dy : ℂ))], ?_, ?_⟩
      · intro h
        have h0 : (s : ℂ) - (dz : ℂ) = 0 := by simpa using congrFun h 0
        have h0r : s - dz = 0 := by exact_mod_cast h0
        have hs_pos : 0 < s := lt_of_le_of_ne hs_nonneg (Ne.symm hs0)
        linarith
      · rw [mulVec_blochOp_eq]
        funext i
        match i with
        | 0 =>
          simp only [lamMinus, Complex.ofReal_sub, Pi.smul_apply, smul_eq_mul,
            Matrix.cons_val_zero]
          change ((d0 : ℂ) + (dz : ℂ)) * ((s : ℂ) - (dz : ℂ)) +
              ((dx : ℂ) - I * (dy : ℂ)) * -((dx : ℂ) + I * (dy : ℂ)) =
            ((d0 : ℂ) - (s : ℂ)) * ((s : ℂ) - (dz : ℂ))
          have hI : I ^ 2 = (-1 : ℂ) := Complex.I_sq
          linear_combination hs_sq + (dy : ℂ) ^ 2 * hI
        | 1 =>
          simp only [lamMinus, Complex.ofReal_sub, Pi.smul_apply, smul_eq_mul,
            Matrix.cons_val_one, Matrix.cons_val_fin_one]
          change ((dx : ℂ) + I * (dy : ℂ)) * ((s : ℂ) - (dz : ℂ)) +
              ((d0 : ℂ) - (dz : ℂ)) * -((dx : ℂ) + I * (dy : ℂ)) =
            ((d0 : ℂ) - (s : ℂ)) * -((dx : ℂ) + I * (dy : ℂ))
          ring
    · have hdz_gt : 0 < dz := lt_of_not_ge hdz
      refine ⟨![-((dx : ℂ) - I * (dy : ℂ)), (s : ℂ) + (dz : ℂ)], ?_, ?_⟩
      · intro h
        have h1 : (s : ℂ) + (dz : ℂ) = 0 := by simpa using congrFun h 1
        have h1r : s + dz = 0 := by exact_mod_cast h1
        have hs_pos : 0 < s := lt_of_le_of_ne hs_nonneg (Ne.symm hs0)
        linarith
      · rw [mulVec_blochOp_eq]
        funext i
        match i with
        | 0 =>
          simp only [lamMinus, Complex.ofReal_sub, Pi.smul_apply, smul_eq_mul,
            Matrix.cons_val_zero]
          change ((d0 : ℂ) + (dz : ℂ)) * -((dx : ℂ) - I * (dy : ℂ)) +
              ((dx : ℂ) - I * (dy : ℂ)) * ((s : ℂ) + (dz : ℂ)) =
            ((d0 : ℂ) - (s : ℂ)) * -((dx : ℂ) - I * (dy : ℂ))
          ring
        | 1 =>
          simp only [lamMinus, Complex.ofReal_sub, Pi.smul_apply, smul_eq_mul,
            Matrix.cons_val_one, Matrix.cons_val_fin_one]
          change ((dx : ℂ) + I * (dy : ℂ)) * -((dx : ℂ) - I * (dy : ℂ)) +
              ((d0 : ℂ) - (dz : ℂ)) * ((s : ℂ) + (dz : ℂ)) =
            ((d0 : ℂ) - (s : ℂ)) * ((s : ℂ) + (dz : ℂ))
          have hI : I ^ 2 = (-1 : ℂ) := Complex.I_sq
          linear_combination hs_sq + (dy : ℂ) ^ 2 * hI

/-! ## Chiral Symmetry and Chiral-Symmetry Breaking -/

/-- **Chiral Symmetry Theorem (operator anticommutation):**
When `d0 = 0` and `dz = 0`, `σ_z H + H σ_z = 0`. -/
theorem chiral_anticommute (dx dy : ℝ) :
    sigmaZ * blochOp 0 dx dy 0 + blochOp 0 dx dy 0 * sigmaZ = 0 := by
  rw [blochOp_matrix_form]
  ext i j
  fin_cases i <;> fin_cases j <;> simp [sigmaZ]

/-- **Chiral Symmetry Theorem (eigenvalue pairing):**
When `d0 = 0` and `dz = 0`, the eigenvalues are symmetric around zero: `λ₊ + λ₋ = 0`. -/
theorem chiral_eigenvalues_symmetric (dx dy : ℝ) :
    lamPlus 0 dx dy 0 + lamMinus 0 dx dy 0 = 0 := by
  simp [lamPlus, lamMinus]

/-- Abstract spectral pairing: any chiral-symmetric 2x2 operator `σ_z H + H σ_z = 0`
maps an eigenvector `v ≠ 0` with eigenvalue `μ` to a nonzero eigenvector `σ_z v`
with eigenvalue `-μ`. -/
theorem chiral_eigenvector_pairing {H : Matrix (Fin 2) (Fin 2) ℂ}
    (hchiral : sigmaZ * H + H * sigmaZ = 0) {v : Fin 2 → ℂ} {μ : ℂ}
    (hv_ne : v ≠ 0) (hv : H *ᵥ v = μ • v) :
    sigmaZ *ᵥ v ≠ 0 ∧ H *ᵥ (sigmaZ *ᵥ v) = (-μ) • (sigmaZ *ᵥ v) := by
  constructor
  · intro h0
    apply hv_ne
    calc
      v = (1 : Matrix (Fin 2) (Fin 2) ℂ) *ᵥ v := by simp
      _ = (sigmaZ * sigmaZ) *ᵥ v := by rw [sigmaZ_sq]
      _ = sigmaZ *ᵥ (sigmaZ *ᵥ v) := by rw [Matrix.mulVec_mulVec]
      _ = sigmaZ *ᵥ 0 := by rw [h0]
      _ = 0 := Matrix.mulVec_zero _
  · have hmul : H * sigmaZ = - (sigmaZ * H) := eq_neg_of_add_eq_zero_right hchiral
    rw [Matrix.mulVec_mulVec, hmul, Matrix.neg_mulVec, ← Matrix.mulVec_mulVec, hv,
      Matrix.mulVec_smul, neg_smul]

/-- **Exact anticommutator characterization:** `σ_z H + H σ_z = 0` holds if and only if
both `d0 = 0` and `dz = 0`. -/
theorem chiral_anticommute_iff (d0 dx dy dz : ℝ) :
    sigmaZ * blochOp d0 dx dy dz + blochOp d0 dx dy dz * sigmaZ = 0 ↔ d0 = 0 ∧ dz = 0 := by
  rw [blochOp_matrix_form]
  constructor
  · intro h
    have h00 := congrFun (congrFun h 0) 0
    have h11 := congrFun (congrFun h 1) 1
    simp only [sigmaZ, Matrix.add_apply, Matrix.zero_apply, Matrix.mul_apply,
      Fin.sum_univ_two, Matrix.of_apply, Matrix.cons_val_zero, Matrix.cons_val_one] at h00 h11
    have h00' : (2 : ℂ) * ((d0 : ℂ) + (dz : ℂ)) = 0 := by linear_combination h00
    have h11' : (-2 : ℂ) * ((d0 : ℂ) - (dz : ℂ)) = 0 := by linear_combination h11
    have hsum : (d0 : ℂ) + (dz : ℂ) = 0 := (mul_eq_zero.mp h00').resolve_left (by norm_num)
    have hdiff : (d0 : ℂ) - (dz : ℂ) = 0 := (mul_eq_zero.mp h11').resolve_left (by norm_num)
    have hr1 : d0 + dz = 0 := by exact_mod_cast hsum
    have hr2 : d0 - dz = 0 := by exact_mod_cast hdiff
    constructor <;> linarith
  · rintro ⟨rfl, rfl⟩
    ext i j
    fin_cases i <;> fin_cases j <;> simp [sigmaZ]

/-- **Chiral-Symmetry Breaking Theorem (diagonal offset `d0 ≠ 0`):**
Any nonzero `d0` shifts the eigenvalue sum to `2 * d0` (band midpoint `d0`). -/
theorem chiral_breaking_midpoint_shift (d0 dx dy dz : ℝ) :
    lamPlus d0 dx dy dz + lamMinus d0 dx dy dz = 2 * d0 := by
  simp only [lamPlus, lamMinus]
  ring

theorem chiral_breaking_midpoint_ne_zero {d0 : ℝ} (hd0 : d0 ≠ 0) (dx dy dz : ℝ) :
    lamPlus d0 dx dy dz + lamMinus d0 dx dy dz ≠ 0 := by
  rw [chiral_breaking_midpoint_shift]
  exact mul_ne_zero two_ne_zero hd0

/-- **Chiral-Symmetry Breaking Theorem (sublattice asymmetry `dz ≠ 0`, half-splitting):**
When `dz ≠ 0`, the half-splitting `(λ₊ - λ₋)/2 = √(dx² + dy² + dz²)` strictly exceeds
`√(dx² + dy²)`. -/
theorem chiral_breaking_halfSplit_gt (dx dy : ℝ) {dz : ℝ} (hdz : dz ≠ 0) :
    Real.sqrt (dx ^ 2 + dy ^ 2) < halfSplit dx dy dz := by
  unfold halfSplit
  apply Real.sqrt_lt_sqrt (by positivity)
  have hdz2 : 0 < dz ^ 2 := sq_pos_of_ne_zero hdz
  linarith

/-- **Chiral-Symmetry Breaking Theorem (full splitting excess):**
When `dz ≠ 0`, `λ₊ - λ₋ = 2 √(dx² + dy² + dz²) > 2 √(dx² + dy²)`. -/
theorem chiral_breaking_splitting_gt (d0 dx dy : ℝ) {dz : ℝ} (hdz : dz ≠ 0) :
    Real.sqrt (dx ^ 2 + dy ^ 2) < lamPlus d0 dx dy dz - lamMinus d0 dx dy dz := by
  have hhalf : Real.sqrt (dx ^ 2 + dy ^ 2) < halfSplit dx dy dz :=
    chiral_breaking_halfSplit_gt dx dy hdz
  have hnonneg : 0 ≤ Real.sqrt (dx ^ 2 + dy ^ 2) := Real.sqrt_nonneg _
  have hdiff : lamPlus d0 dx dy dz - lamMinus d0 dx dy dz = 2 * halfSplit dx dy dz := by
    simp only [lamPlus, lamMinus]
    ring
  linarith

/-- Even when off-diagonal coupling vanishes (`dx = dy = 0`), a nonzero `dz` keeps
the gap strictly open (`λ₊ - λ₋ = 2 |dz| > 0`). -/
theorem chiral_breaking_splitting_at_zero_hopping (d0 : ℝ) {dz : ℝ} (hdz : dz ≠ 0) :
    lamPlus d0 0 0 dz - lamMinus d0 0 0 dz = 2 * |dz| ∧
      0 < lamPlus d0 0 0 dz - lamMinus d0 0 0 dz := by
  have hsplit : halfSplit 0 0 dz = |dz| := by
    simp [halfSplit, Real.sqrt_sq_eq_abs]
  have hdiff : lamPlus d0 0 0 dz - lamMinus d0 0 0 dz = 2 * halfSplit 0 0 dz := by
    simp only [lamPlus, lamMinus]
    ring
  rw [hdiff, hsplit]
  exact ⟨rfl, mul_pos two_pos (abs_pos.mpr hdz)⟩

/-! ## Fourier Phase-Retrieval Non-Uniqueness (Hotte-Kilburn 2026, Ch. 5) -/

/-- Exact norm-squared formula for nearest-neighbor SSH coupling `h(θ) = v + w e^{i θ}`. -/
theorem sshHopping_norm_sq (v w theta : ℝ) :
    ‖(v : ℂ) + (w : ℂ) * Complex.exp (I * theta)‖ ^ 2 =
      v ^ 2 + w ^ 2 + 2 * v * w * Real.cos theta := by
  rw [Complex.sq_norm]
  have hexp : Complex.exp (I * theta) = Complex.cos theta + Complex.sin theta * I := by
    rw [mul_comm I (theta : ℂ), Complex.exp_mul_I]
  have hre : ((v : ℂ) + (w : ℂ) * Complex.exp (I * theta)).re = v + w * Real.cos theta := by
    rw [hexp]
    simp [Complex.cos_ofReal_re, Complex.sin_ofReal_re]
  have him : ((v : ℂ) + (w : ℂ) * Complex.exp (I * theta)).im = w * Real.sin theta := by
    rw [hexp]
    simp [Complex.cos_ofReal_im, Complex.sin_ofReal_re]
  rw [Complex.normSq_apply, hre, him]
  have hpyth := Real.cos_sq_add_sin_sq theta
  linear_combination w ^ 2 * hpyth

/-- **Fourier Phase-Retrieval Non-Uniqueness Theorem (Hotte-Kilburn 2026, Ch. 5):**
For all `v, w, θ : ℝ`, swapping `v ↔ w` yields the exact same coupling magnitude squared
`v² + w² + 2 v w cos θ`. -/
theorem fourier_phase_retrieval_non_uniqueness (v w theta : ℝ) :
    ‖(v : ℂ) + (w : ℂ) * Complex.exp (I * theta)‖ ^ 2 =
      v ^ 2 + w ^ 2 + 2 * v * w * Real.cos theta ∧
      v ^ 2 + w ^ 2 + 2 * v * w * Real.cos theta =
        ‖(w : ℂ) + (v : ℂ) * Complex.exp (I * theta)‖ ^ 2 := by
  constructor
  · exact sshHopping_norm_sq v w theta
  · rw [sshHopping_norm_sq w v theta]
    ring

theorem sshHopping_swap_norm (v w theta : ℝ) :
    ‖sshHopping v w theta‖ = ‖sshHopping w v theta‖ := by
  have hsq : ‖sshHopping v w theta‖ ^ 2 = ‖sshHopping w v theta‖ ^ 2 := by
    have h := fourier_phase_retrieval_non_uniqueness v w theta
    simpa [sshHopping] using h.1.trans h.2
  exact (sq_eq_sq₀ (norm_nonneg _) (norm_nonneg _)).mp hsq

/-- Exact eigenvalues of the nearest-neighbor squared-frequency SSH matrix `K(θ)` are
the band curves `C(θ) ± ‖h(θ)‖`. -/
theorem sshNN_charpoly (C : ℝ → ℝ) (v w theta : ℝ) (μ : ℂ) :
    Matrix.det (μ • (1 : Matrix (Fin 2) (Fin 2) ℂ) - sshNN C v w theta) =
      (μ - ((C theta + ‖sshHopping v w theta‖ : ℝ) : ℂ)) *
        (μ - ((C theta - ‖sshHopping v w theta‖ : ℝ) : ℂ)) := by
  unfold sshNN
  rw [sshSqOp_eq_blochOp, blochOp_charpoly]
  have hsplit : halfSplit (sshHopping v w theta).re (sshHopping v w theta).im 0 =
      ‖sshHopping v w theta‖ := by
    unfold halfSplit
    rw [Complex.norm_def, Complex.normSq_apply]
    simp [sq]
  simp only [lamPlus, lamMinus, hsplit]

/-- Swapping trivial (`v > w`) and topological (`v < w`) dimerizations leaves both
squared-frequency band curves `C(θ) ± |h(θ)|` and the characteristic polynomial of `K(θ)`
identical for all `θ` and `μ`. -/
theorem sshNN_band_curves_swap_invariant (C : ℝ → ℝ) (v w theta : ℝ) :
    (C theta + ‖sshHopping v w theta‖ = C theta + ‖sshHopping w v theta‖ ∧
      C theta - ‖sshHopping v w theta‖ = C theta - ‖sshHopping w v theta‖) ∧
      ∀ μ : ℂ,
        Matrix.det (μ • (1 : Matrix (Fin 2) (Fin 2) ℂ) - sshNN C v w theta) =
          Matrix.det (μ • (1 : Matrix (Fin 2) (Fin 2) ℂ) - sshNN C w v theta) := by
  have hn := sshHopping_swap_norm v w theta
  refine ⟨⟨by rw [hn], by rw [hn]⟩, fun μ => ?_⟩
  rw [sshNN_charpoly, sshNN_charpoly, hn]

/-- Concrete witness: swapping `v = 1 < 2 = w` (topological) and `v = 2 > 1 = w` (trivial)
produces indistinguishable squared-frequency band spectra at every Bloch wavevector `θ`. -/
theorem sshNN_phase_ambiguity_witness (C : ℝ → ℝ) :
    (1 : ℝ) < 2 ∧ ∀ theta : ℝ,
      (C theta + ‖sshHopping 1 2 theta‖ = C theta + ‖sshHopping 2 1 theta‖) ∧
      (C theta - ‖sshHopping 1 2 theta‖ = C theta - ‖sshHopping 2 1 theta‖) :=
  ⟨by norm_num, fun theta => (sshNN_band_curves_swap_invariant C 1 2 theta).1⟩

end Formal.SSH
