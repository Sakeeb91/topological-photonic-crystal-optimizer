/-
Copyright (c) 2026 Topological Photonic Crystal Optimizer. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Topological Photonic Crystal Optimizer Research Program
-/
module

public import Mathlib.Analysis.Real.Sqrt
public import Mathlib.Data.Rat.Cast.Order
public import Mathlib.Tactic

/-!
# Quality-Factor Channel Additivity, Perturbation-Theory Scaling, and Minkov Disorder Ceiling

Formalizes the statistical and Q-budget laws implemented in `research/modal/tpc_plan.py`
(`pt_stats`, `_gonogo_e3`, `mirror_ratio = 10.0`, `group_ensemble`):

1. **Q-Channel Additivity & 10x Mirror-Free Bound:**
   For `1 / Q_tot = 1 / Q_rad + 1 / Q_axial` with `Q_rad, Q_axial > 0`, `Q_tot < min Q_rad Q_axial`,
   and E3's `Q_axial ≥ 10 * Q_rad` gate guarantees `(10/11) * Q_rad ≤ Q_tot < Q_rad`
   (radiation accuracy within `< 10%`), justifying `mirror_ratio = 10.0`.
2. **Perturbation-Theory Uncorrelated vs. Global CD-Bias Bound (`tpc_plan.pt_stats`):**
   Using Cauchy-Schwarz on `Fin n → ℝ`, `|∑ i, g i| ≤ √n * √(∑ i, (g i)²)` with exact
   equality characterization (`∃ c, ∀ i, g i = c`) and sign-aligned sum equality.
3. **Minkov Disorder Ceiling Theorem (Minkov et al., *Opt. Express* 21, 28233, 2013):**
   From `1 / Q(σ) = 1 / Q_nom + C * σ²` with `Q_nom, C, σ > 0`, `Q(σ) < 1 / (C * σ²)`
   (design-independent upper bound) and `Q(σ)` is strictly decreasing in `σ ≥ 0`.
4. **Computable Exact `ℚ` Channel Checker (`checkMirrorFreeRat`)** with soundness proof.
-/

@[expose] public section

namespace Formal.DisorderStats

open Finset

/-! ## 1. Q-Channel Additivity & 10x Mirror-Free Bound (`tpc_plan._gonogo_e3`) -/

/-- Total quality factor from parallel radiative and axial-leakage loss channels:
`Q_tot = 1 / (1 / Q_rad + 1 / Q_axial)`. -/
noncomputable def qTotalFromChannels (Q_rad Q_axial : ℝ) : ℝ :=
  1 / (1 / Q_rad + 1 / Q_axial)

/-- **Q-Channel Additivity Upper Bound:**
For positive `Q_rad, Q_axial`, if `1 / Q_tot = 1 / Q_rad + 1 / Q_axial`, then
`0 < Q_tot < min Q_rad Q_axial`. -/
theorem q_channel_additivity_lt_min {Q_rad Q_axial Q_tot : ℝ}
    (hrad : 0 < Q_rad) (hax : 0 < Q_axial)
    (hadd : 1 / Q_tot = 1 / Q_rad + 1 / Q_axial) :
    0 < Q_tot ∧ Q_tot < min Q_rad Q_axial := by
  have hinv_rad : 0 < 1 / Q_rad := one_div_pos.mpr hrad
  have hinv_ax : 0 < 1 / Q_axial := one_div_pos.mpr hax
  have hinv_tot : 0 < 1 / Q_tot := by rw [hadd]; linarith
  have htot_pos : 0 < Q_tot := one_div_pos.mp hinv_tot
  have hgt_rad : 1 / Q_rad < 1 / Q_tot := by rw [hadd]; linarith
  have hgt_ax : 1 / Q_axial < 1 / Q_tot := by rw [hadd]; linarith
  have hlt_rad : Q_tot < Q_rad := (one_div_lt_one_div hrad htot_pos).mp hgt_rad
  have hlt_ax : Q_tot < Q_axial := (one_div_lt_one_div hax htot_pos).mp hgt_ax
  exact ⟨htot_pos, lt_min hlt_rad hlt_ax⟩

/-- General mirror-ratio gate theorem: if `Q_axial ≥ R_gate * Q_rad` (`R_gate > 0`),
then `(R_gate / (R_gate + 1)) * Q_rad ≤ Q_tot < Q_rad`. -/
theorem q_channel_mirror_ratio_bound {Q_rad Q_axial Q_tot R_gate : ℝ}
    (hrad : 0 < Q_rad) (hax : 0 < Q_axial) (hR : 0 < R_gate)
    (hadd : 1 / Q_tot = 1 / Q_rad + 1 / Q_axial)
    (hgate : R_gate * Q_rad ≤ Q_axial) :
    (R_gate / (R_gate + 1)) * Q_rad ≤ Q_tot ∧ Q_tot < Q_rad := by
  have hlt := q_channel_additivity_lt_min hrad hax hadd
  have htot_pos : 0 < Q_tot := hlt.1
  have htot_lt_rad : Q_tot < Q_rad := lt_of_lt_of_le hlt.2 (min_le_left _ _)
  have hinv_ax_le : 1 / Q_axial ≤ 1 / (R_gate * Q_rad) :=
    one_div_le_one_div_of_le (mul_pos hR hrad) hgate
  have hinv_tot_le : 1 / Q_tot ≤ (R_gate + 1) / (R_gate * Q_rad) := by
    calc
      1 / Q_tot = 1 / Q_rad + 1 / Q_axial := hadd
      _ ≤ 1 / Q_rad + 1 / (R_gate * Q_rad) := by linarith
      _ = (R_gate + 1) / (R_gate * Q_rad) := by
        field_simp [hR.ne', hrad.ne']
  have hnum_pos : 0 < (R_gate + 1) / (R_gate * Q_rad) := by positivity
  have hdiv_le : (R_gate * Q_rad) / (R_gate + 1) ≤ Q_tot := by
    have h1 := (one_div_le_one_div hnum_pos (one_div_pos.mpr htot_pos)).mpr hinv_tot_le
    simpa [one_div_div] using h1
  have hrewrite : (R_gate / (R_gate + 1)) * Q_rad = (R_gate * Q_rad) / (R_gate + 1) := by ring
  rw [hrewrite]
  exact ⟨hdiv_le, htot_lt_rad⟩

/-- **E3 10x Mirror-Free Bound (`tpc_plan._gonogo_e3`, `mirror_ratio = 10.0`):**
When `Q_axial ≥ 10 * Q_rad`, `(10/11) * Q_rad ≤ Q_tot < Q_rad`. -/
theorem q_channel_ten_x_mirror_free_bound {Q_rad Q_axial Q_tot : ℝ}
    (hrad : 0 < Q_rad) (hax : 0 < Q_axial)
    (hadd : 1 / Q_tot = 1 / Q_rad + 1 / Q_axial)
    (hmirror : 10 * Q_rad ≤ Q_axial) :
    (10 / 11 : ℝ) * Q_rad ≤ Q_tot ∧ Q_tot < Q_rad := by
  have hb := q_channel_mirror_ratio_bound hrad hax (R_gate := 10) (by norm_num) hadd hmirror
  norm_num at hb
  exact hb

/-- Limiting-channel dichotomy (`limited_by = "mirror"` when `Q_axial < Q_rad`):
when mirror-dominated (`Q_axial < Q_rad`), `Q_tot < Q_axial < Q_rad`, so `Q_tot`
reflects mirror leakage rather than radiative `Q_rad`. -/
theorem q_channel_mirror_limited_masks_rad {Q_rad Q_axial Q_tot : ℝ}
    (hrad : 0 < Q_rad) (hax : 0 < Q_axial)
    (hadd : 1 / Q_tot = 1 / Q_rad + 1 / Q_axial)
    (hlim : Q_axial < Q_rad) :
    Q_tot < Q_axial ∧ Q_tot < Q_rad / 2 := by
  have hlt := q_channel_additivity_lt_min hrad hax hadd
  have hinv_gt : 1 / Q_rad < 1 / Q_axial := one_div_lt_one_div_of_lt hax hlim
  have hinv_tot_gt : 2 / Q_rad < 1 / Q_tot := by
    calc
      2 / Q_rad = 1 / Q_rad + 1 / Q_rad := by ring
      _ < 1 / Q_rad + 1 / Q_axial := by linarith
      _ = 1 / Q_tot := hadd.symm
  have htot_lt_half : Q_tot < Q_rad / 2 := by
    have h2pos : 0 < 2 / Q_rad := by positivity
    have h1 := one_div_lt_one_div_of_lt h2pos hinv_tot_gt
    simpa [one_div_div] using h1
  exact ⟨lt_of_lt_of_le hlt.2 (min_le_right _ _), htot_lt_half⟩

/-! ## 2. Perturbation-Theory Uncorrelated vs. Global CD-Bias Bound (`tpc_plan.pt_stats`) -/

/-- First-order sensitivity coefficient for independent per-hole disorder (`√(∑ gᵢ²)`). -/
noncomputable def radiusCoeff {n : ℕ} (g : Fin n → ℝ) : ℝ :=
  Real.sqrt (∑ i : Fin n, g i ^ 2)

/-- First-order sensitivity coefficient for global correlated CD bias (`|∑ gᵢ|`). -/
def cdBiasCoeff {n : ℕ} (g : Fin n → ℝ) : ℝ :=
  |∑ i : Fin n, g i|

/-- Triangle inequality bound and sign-aligned equality (`|∑ gᵢ| = ∑ |gᵢ|`). -/
theorem cdBiasCoeff_le_sum_abs {n : ℕ} (g : Fin n → ℝ) :
    cdBiasCoeff g ≤ ∑ i : Fin n, |g i| :=
  Finset.abs_sum_le_sum_abs g Finset.univ

theorem cdBiasCoeff_eq_sum_abs_of_nonneg {n : ℕ} {g : Fin n → ℝ} (hg : ∀ i, 0 ≤ g i) :
    cdBiasCoeff g = ∑ i : Fin n, |g i| := by
  unfold cdBiasCoeff
  have hsum_nn : 0 ≤ ∑ i : Fin n, g i := Finset.sum_nonneg fun i _ => hg i
  rw [abs_of_nonneg hsum_nn]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [abs_of_nonneg (hg i)]

theorem cdBiasCoeff_eq_sum_abs_of_nonpos {n : ℕ} {g : Fin n → ℝ} (hg : ∀ i, g i ≤ 0) :
    cdBiasCoeff g = ∑ i : Fin n, |g i| := by
  unfold cdBiasCoeff
  have hsum_np : ∑ i : Fin n, g i ≤ 0 := Finset.sum_nonpos fun i _ => hg i
  rw [abs_of_nonpos hsum_np, ← Finset.sum_neg_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [abs_of_nonpos (hg i)]

/-- **Perturbation-Theory Uncorrelated vs. Global CD-Bias Bound (`tpc_plan.pt_stats`):**
Using Cauchy-Schwarz on `Fin n → ℝ`,
`|∑ i, g i| ≤ √n * √(∑ i, (g i)²)`. -/
theorem cdBiasCoeff_le_sqrt_n_mul_radiusCoeff {n : ℕ} (g : Fin n → ℝ) :
    |∑ i : Fin n, g i| ≤ Real.sqrt n * Real.sqrt (∑ i : Fin n, g i ^ 2) := by
  have hcs := Real.sum_mul_le_sqrt_mul_sqrt (Finset.univ : Finset (Fin n)) (fun _ => (1 : ℝ)) g
  have hcs_neg := Real.sum_mul_le_sqrt_mul_sqrt
    (Finset.univ : Finset (Fin n)) (fun _ => (-1 : ℝ)) g
  have hones : ∑ _i : Fin n, (1 : ℝ) ^ 2 = (n : ℝ) := by simp
  have hnegones : ∑ _i : Fin n, (-1 : ℝ) ^ 2 = (n : ℝ) := by simp
  rw [hones] at hcs
  rw [hnegones] at hcs_neg
  simp only [one_mul, neg_one_mul, Finset.sum_neg_distrib] at hcs hcs_neg
  exact abs_le.mpr ⟨by linarith, hcs⟩

/-- **Sign-Aligned Uniform-Sensitivity Equality Condition:**
`|∑ i, g i| = √n * √(∑ i, (g i)²)` holds if and only if all hole sensitivities `g i`
are equal (uniformly sign-aligned and equal in magnitude: `∃ c, ∀ i, g i = c`). -/
theorem cdBiasCoeff_eq_sqrt_n_mul_radiusCoeff_iff {n : ℕ} (g : Fin n → ℝ) :
    |∑ i : Fin n, g i| = Real.sqrt n * Real.sqrt (∑ i : Fin n, g i ^ 2) ↔
      ∃ c : ℝ, ∀ i : Fin n, g i = c := by
  constructor
  · intro heq
    by_cases hn : n = 0
    · subst hn
      exact ⟨0, fun i => Fin.elim0 i⟩
    · have hn_pos : (0 : ℝ) < n := Nat.cast_pos.mpr (Nat.pos_of_ne_zero hn)
      have hsq : (∑ i : Fin n, g i) ^ 2 = (n : ℝ) * ∑ i : Fin n, g i ^ 2 := by
        have h1 : (|∑ i : Fin n, g i|) ^ 2 =
            (Real.sqrt n * Real.sqrt (∑ i : Fin n, g i ^ 2)) ^ 2 :=
          congrArg (· ^ 2) heq
        rw [sq_abs, mul_pow, Real.sq_sqrt (Nat.cast_nonneg n),
          Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _)] at h1
        exact h1
      set μ := (∑ i : Fin n, g i) / (n : ℝ)
      have hvar_zero : ∑ i : Fin n, (g i - μ) ^ 2 = 0 := by
        have hexp : ∑ i : Fin n, (g i - μ) ^ 2 =
            ∑ i : Fin n, (g i ^ 2 - 2 * μ * g i + μ ^ 2) := by
          refine Finset.sum_congr rfl fun i _ => ?_
          ring
        rw [hexp, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum,
          Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
        have hμ : (n : ℝ) * μ = ∑ i : Fin n, g i := by
          dsimp [μ]
          field_simp [hn_pos.ne']
        have hμ2 : (n : ℝ) * μ ^ 2 = (∑ i : Fin n, g i) ^ 2 / (n : ℝ) := by
          dsimp [μ]
          field_simp [hn_pos.ne']
        have h2 : 2 * μ * ∑ i : Fin n, g i = 2 * ((∑ i : Fin n, g i) ^ 2 / (n : ℝ)) := by
          dsimp [μ]
          ring
        rw [h2, hμ2]
        have hdiv : ∑ i : Fin n, g i ^ 2 = (∑ i : Fin n, g i) ^ 2 / (n : ℝ) := by
          field_simp [hn_pos.ne']
          linarith
        linarith
      have hconst : ∀ i ∈ (Finset.univ : Finset (Fin n)), (g i - μ) ^ 2 = 0 :=
        (Finset.sum_eq_zero_iff_of_nonneg (fun i _ => sq_nonneg (g i - μ))).mp hvar_zero
      refine ⟨μ, fun i => ?_⟩
      have hzero : g i - μ = 0 := sq_eq_zero_iff.mp (hconst i (Finset.mem_univ i))
      linarith
  · rintro ⟨c, hc⟩
    have hsum : ∑ i : Fin n, g i = (n : ℝ) * c := by
      simp [hc]
    have hsumsq : ∑ i : Fin n, g i ^ 2 = (n : ℝ) * c ^ 2 := by
      simp [hc]
    rw [hsum, hsumsq, abs_mul, abs_of_nonneg (Nat.cast_nonneg n),
      Real.sqrt_mul (Nat.cast_nonneg n), Real.sqrt_sq_eq_abs, ← mul_assoc,
      Real.mul_self_sqrt (Nat.cast_nonneg n)]

/-! ## 3. Minkov Disorder Ceiling Theorem (`tpc_plan.group_ensemble`) -/

/-- Minkov disorder scaling law `1 / Q(σ) = 1 / Q_nom + C * σ²` solved for `Q(σ)`. -/
noncomputable def minkovQ (Q_nom C sigma : ℝ) : ℝ :=
  1 / (1 / Q_nom + C * sigma ^ 2)

theorem minkovQ_pos {Q_nom C : ℝ} (hQ : 0 < Q_nom) (hC : 0 ≤ C) (sigma : ℝ) :
    0 < minkovQ Q_nom C sigma := by
  unfold minkovQ
  apply one_div_pos.mpr
  have h1 : 0 < 1 / Q_nom := one_div_pos.mpr hQ
  have h2 : 0 ≤ C * sigma ^ 2 := mul_nonneg hC (sq_nonneg sigma)
  linarith

theorem inv_minkovQ (Q_nom C sigma : ℝ) :
    1 / minkovQ Q_nom C sigma = 1 / Q_nom + C * sigma ^ 2 := by
  simp [minkovQ]

/-- **Minkov Disorder Ceiling Theorem:**
For `Q_nom > 0`, `C > 0`, `σ > 0`, `Q(σ)` is strictly bounded above by `1 / (C * σ²)` —
a design-independent disorder ceiling regardless of how high `Q_nom` is — and strictly
below `Q_nom`. -/
theorem minkov_disorder_ceiling {Q_nom C sigma : ℝ}
    (hQ : 0 < Q_nom) (hC : 0 < C) (hsig : 0 < sigma) :
    minkovQ Q_nom C sigma < 1 / (C * sigma ^ 2) ∧ minkovQ Q_nom C sigma < Q_nom := by
  have hCsig : 0 < C * sigma ^ 2 := mul_pos hC (sq_pos_of_pos hsig)
  have hinvQ : 0 < 1 / Q_nom := one_div_pos.mpr hQ
  have hdenom : 0 < 1 / Q_nom + C * sigma ^ 2 := add_pos hinvQ hCsig
  constructor
  · unfold minkovQ
    exact one_div_lt_one_div_of_lt hCsig (by linarith)
  · unfold minkovQ
    calc
      1 / (1 / Q_nom + C * sigma ^ 2) < 1 / (1 / Q_nom) :=
        one_div_lt_one_div_of_lt hinvQ (by linarith)
      _ = Q_nom := one_div_one_div Q_nom

/-- **Minkov Strict Monotonicity in `σ`:**
For fixed `Q_nom > 0` and `C > 0`, `Q(σ)` strictly decreases as disorder `σ ≥ 0` increases. -/
theorem minkovQ_strictAnti_sigma {Q_nom C σ₁ σ₂ : ℝ}
    (hQ : 0 < Q_nom) (hC : 0 < C) (h1 : 0 ≤ σ₁) (h12 : σ₁ < σ₂) :
    minkovQ Q_nom C σ₂ < minkovQ Q_nom C σ₁ := by
  have hsq : σ₁ ^ 2 < σ₂ ^ 2 := by nlinarith
  have hdenom1 : 0 < 1 / Q_nom + C * σ₁ ^ 2 := by
    have := one_div_pos.mpr hQ
    have : 0 ≤ C * σ₁ ^ 2 := mul_nonneg hC.le (sq_nonneg σ₁)
    linarith
  unfold minkovQ
  exact one_div_lt_one_div_of_lt hdenom1 (by nlinarith)

/-! ## 4. Computable Exact `ℚ` Channel Checker & Soundness (`tpc_audit`) -/

/-- Exact `ℚ` check for E3's mirror-free gate `Q_axial ≥ ratio * Q_rad` (`ratio = 10`). -/
def checkMirrorFreeRat (qRad qAxial : ℚ) (ratio : ℚ := 10) : Bool :=
  decide (0 < qRad ∧ 0 < qAxial ∧ ratio * qRad ≤ qAxial)

/-- Soundness of `checkMirrorFreeRat` at `ratio = 10`: passing the computable `ℚ` gate
certifies the exact `(10/11) * Q_rad ≤ Q_tot < Q_rad` bound in `ℝ`. -/
theorem checkMirrorFreeRat_ten_sound {qRad qAxial : ℚ}
    (hok : checkMirrorFreeRat qRad qAxial 10 = true) :
    let qr := (qRad : ℝ)
    let qa := (qAxial : ℝ)
    let qtot := qTotalFromChannels qr qa
    0 < qr ∧ 0 < qa ∧ (10 / 11 : ℝ) * qr ≤ qtot ∧ qtot < qr := by
  simp only [checkMirrorFreeRat, decide_eq_true_eq] at hok
  rcases hok with ⟨hrad, hax, hgate⟩
  have hradR : (0 : ℝ) < (qRad : ℝ) := by exact_mod_cast hrad
  have haxR : (0 : ℝ) < (qAxial : ℝ) := by exact_mod_cast hax
  have hgateR : (10 : ℝ) * (qRad : ℝ) ≤ (qAxial : ℝ) := by exact_mod_cast hgate
  have hadd : 1 / qTotalFromChannels (qRad : ℝ) (qAxial : ℝ) =
      1 / (qRad : ℝ) + 1 / (qAxial : ℝ) := by
    simp [qTotalFromChannels]
  have hb := q_channel_ten_x_mirror_free_bound hradR haxR hadd hgateR
  exact ⟨hradR, haxR, hb.1, hb.2⟩

end Formal.DisorderStats
