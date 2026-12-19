/-
Copyright (c) 2026 Topological Photonic Crystal Optimizer. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Topological Photonic Crystal Optimizer Research Program
-/
module

public import Mathlib.Analysis.Complex.Trigonometric
public import Mathlib.Data.Rat.Cast.Order
public import Mathlib.Tactic

/-!
# ANT Foundry Design-Rule Check (DRC) Bounds & Graded-Mirror Safety

Matches `research/modal/tpc_geometry.py` (`PLATFORMS`, `max_delta`, `ssh_nanobeam`,
`graded_nanobeam`, `quan_loncar_nanobeam`, `fab_check`) identically:

- **ANT NanoSOI (`si220`):** `220 nm` Si on oxide, `min_feature = 0.060 um`, `min_web = 0.060 um`.
- **ANT SiN MPW (`sin400`):** `400 nm` SiN on oxide, `min_feature = 0.120 um`, `min_web = 0.120 um`.

Contains:
1. Exact real-valued DRC specifications (`holeWeb`, `sideRail`, `maxDelta`, `maxDeltaClamped`).
2. **Graded-Mirror DRC Safety Theorem** and **Margin Monotonicity Theorem**.
3. Analytical envelope theorems showing that `ssh_nanobeam(..., wall='tanh')`,
   `graded_nanobeam`, and `quan_loncar_nanobeam` preserve DRC compliance across all holes
   despite transcendental (`tanh`, `sqrt`) profiles.
4. Computable exact `ℚ` DRC predicates used by `tpc_audit` together with machine-checked
   soundness theorems proving that a `true` audit result implies the `ℝ`-valued physical rules.
-/

@[expose] public section

namespace Formal.FoundryDRC

/-! ## Platform Rules (Exact Rational & Real Specifications) -/

/-- Exact rational ANT foundry DRC rules (lengths in micrometers). -/
structure FoundryRuleRat where
  /-- Platform identifier (`"si220"` or `"sin400"`). -/
  name : String
  /-- Minimum hole diameter / feature size in `um`. -/
  minFeature : ℚ
  /-- Minimum silicon/SiN web between adjacent holes in `um`. -/
  minWeb : ℚ
  deriving Repr, DecidableEq

/-- Real-valued ANT foundry DRC rules (lengths in micrometers). -/
structure FoundryRule where
  /-- Minimum hole diameter / feature size in `um`. -/
  minFeature : ℝ
  /-- Minimum web between adjacent holes in `um`. -/
  minWeb : ℝ

/-- Coerce an exact rational rule to its real-valued specification. -/
def FoundryRuleRat.toReal (p : FoundryRuleRat) : FoundryRule :=
  { minFeature := (p.minFeature : ℝ), minWeb := (p.minWeb : ℝ) }

/-- ANT NanoSOI: 220 nm Si on oxide; 60 nm minimum feature and 60 nm minimum web. -/
def si220Rat : FoundryRuleRat :=
  { name := "si220", minFeature := 60 / 1000, minWeb := 60 / 1000 }

/-- ANT SiN MPW: 400 nm SiN on oxide; 120 nm minimum feature and 120 nm minimum web. -/
def sin400Rat : FoundryRuleRat :=
  { name := "sin400", minFeature := 120 / 1000, minWeb := 120 / 1000 }

@[simp]
lemma si220_vals : si220Rat.minFeature = (0.060 : ℚ) ∧ si220Rat.minWeb = (0.060 : ℚ) := by
  norm_num [si220Rat]

@[simp]
lemma sin400_vals : sin400Rat.minFeature = (0.120 : ℚ) ∧ sin400Rat.minWeb = (0.120 : ℚ) := by
  norm_num [sin400Rat]

/-! ## Real-Valued Geometric DRC Primitives (`tpc_geometry.py`) -/

/-- Edge-to-edge dielectric web between adjacent holes of radii `rᵢ, rⱼ` at center-to-center
spacing `gap` (`tpc_geometry.fab_check`: `dx - r_i - r_j`). -/
noncomputable def holeWeb (gap rᵢ rⱼ : ℝ) : ℝ :=
  gap - rᵢ - rⱼ

/-- Side-rail width remaining between a hole at transverse offset `y`, radius `r`, and a waveguide
of width `w` (`tpc_geometry.fab_check`: `w / 2 - |y| - r`). -/
noncomputable def sideRail (w y r : ℝ) : ℝ :=
  w / 2 - |y| - r

lemma sideRail_zero_y (w r : ℝ) : sideRail w 0 r = (w - 2 * r) / 2 := by
  simp only [sideRail, abs_zero, sub_zero]
  ring

/-- Unclamped maximum dimerization `1 - 2 * (2*r + min_web + margin) / L`
matching `tpc_geometry.max_delta` (with `margin` in `um`, i.e., `1e-3 * margin_nm`). -/
noncomputable def maxDelta (L r minWeb margin : ℝ) : ℝ :=
  1 - 2 * (2 * r + minWeb + margin) / L

/-- Clamped maximum dimerization `max 0 (1 - 2 * (2*r + min_web + margin) / L)`, matching
`max(0.0, 1.0 - 2.0 * b_min / L)` in `tpc_geometry.max_delta`. -/
noncomputable def maxDeltaClamped (L r minWeb margin : ℝ) : ℝ :=
  max 0 (maxDelta L r minWeb margin)

/-- Exact correspondence to `tpc_geometry.max_delta` when `margin = 1e-3 * margin_nm`. -/
theorem maxDeltaClamped_eq_tpc_geometry (L r minWeb marginNm : ℝ) :
    maxDeltaClamped L r minWeb (1e-3 * marginNm) =
      max 0 (1 - 2 * (2 * r + minWeb + 1e-3 * marginNm) / L) :=
  rfl

/-! ## Graded-Mirror DRC Safety & Margin Monotonicity Theorems -/

/-- **Graded-Mirror DRC Safety Theorem:**
For `L > 0`, `r > 0`, and `0 ≤ δₙ ≤ maxDelta L r minWeb margin`,
both `aₙ = L * (1 + δₙ) / 2` and `bₙ = L * (1 - δₙ) / 2`
leave at least `minWeb + margin` dielectric web (`aₙ - 2r ≥ minWeb + margin` and
`bₙ - 2r ≥ minWeb + margin`). -/
theorem graded_mirror_drc_safe {L r minWeb margin δₙ : ℝ}
    (hL : 0 < L) (_hr : 0 < r) (hδ_nonneg : 0 ≤ δₙ)
    (hδ_le : δₙ ≤ maxDelta L r minWeb margin) :
    L * (1 + δₙ) / 2 - 2 * r ≥ minWeb + margin ∧
      L * (1 - δₙ) / 2 - 2 * r ≥ minWeb + margin := by
  have hb_ge : L * (1 - δₙ) / 2 ≥ 2 * r + minWeb + margin := by
    have h1 : 2 * (2 * r + minWeb + margin) / L ≤ 1 - δₙ := by
      unfold maxDelta at hδ_le
      linarith
    have h2 : 2 * (2 * r + minWeb + margin) ≤ L * (1 - δₙ) := by
      have hmul := mul_le_mul_of_nonneg_left h1 hL.le
      have hLne : L ≠ 0 := hL.ne'
      calc
        2 * (2 * r + minWeb + margin) = L * (2 * (2 * r + minWeb + margin) / L) := by
          field_simp [hLne]
        _ ≤ L * (1 - δₙ) := hmul
    linarith
  have ha_ge_b : L * (1 - δₙ) / 2 ≤ L * (1 + δₙ) / 2 := by
    have hsub : L * (1 + δₙ) / 2 - L * (1 - δₙ) / 2 = L * δₙ := by ring
    have hnonneg : 0 ≤ L * δₙ := mul_nonneg hL.le hδ_nonneg
    linarith
  exact ⟨by linarith, by linarith⟩

/-- Clamped version matching `tpc_geometry.max_delta` when the un-dimerized cell (`δ = 0`)
itself satisfies `2 * (2*r + minWeb + margin) ≤ L`. -/
theorem graded_mirror_drc_safe_clamped {L r minWeb margin δₙ : ℝ}
    (hL : 0 < L) (hr : 0 < r) (hbase : 2 * (2 * r + minWeb + margin) ≤ L)
    (hδ_nonneg : 0 ≤ δₙ) (hδ_le : δₙ ≤ maxDeltaClamped L r minWeb margin) :
    L * (1 + δₙ) / 2 - 2 * r ≥ minWeb + margin ∧
      L * (1 - δₙ) / 2 - 2 * r ≥ minWeb + margin := by
  have hnonneg : 0 ≤ maxDelta L r minWeb margin := by
    unfold maxDelta
    have hdiv : 2 * (2 * r + minWeb + margin) / L ≤ 1 := (div_le_one hL).mpr hbase
    linarith
  have hcl : maxDeltaClamped L r minWeb margin = maxDelta L r minWeb margin :=
    max_eq_right hnonneg
  rw [hcl] at hδ_le
  exact graded_mirror_drc_safe hL hr hδ_nonneg hδ_le

/-- **Margin Monotonicity Theorem:**
Tightening the safety margin (`margin₁ ≤ margin₂`) monotonically lowers `maxDelta`. -/
theorem maxDelta_antitone_margin {L r minWeb margin₁ margin₂ : ℝ}
    (hL : 0 < L) (hm : margin₁ ≤ margin₂) :
    maxDelta L r minWeb margin₂ ≤ maxDelta L r minWeb margin₁ := by
  unfold maxDelta
  have hnum : 2 * (2 * r + minWeb + margin₁) ≤ 2 * (2 * r + minWeb + margin₂) := by linarith
  have hdiv : 2 * (2 * r + minWeb + margin₁) / L ≤ 2 * (2 * r + minWeb + margin₂) / L :=
    div_le_div_of_nonneg_right hnum hL.le
  linarith

theorem maxDeltaClamped_antitone_margin {L r minWeb margin₁ margin₂ : ℝ}
    (hL : 0 < L) (hm : margin₁ ≤ margin₂) :
    maxDeltaClamped L r minWeb margin₂ ≤ maxDeltaClamped L r minWeb margin₁ :=
  max_le_max le_rfl (maxDelta_antitone_margin hL hm)

/-! ## Transcendental Design Envelopes (`graded_nanobeam`, `ssh_tanh`, `quan_loncar`) -/

lemma tanh_nonneg_of_nonneg {x : ℝ} (hx : 0 ≤ x) : 0 ≤ Real.tanh x := by
  rw [Real.tanh_eq]
  apply div_nonneg
  · have hle : Real.exp (-x) ≤ Real.exp x := Real.exp_le_exp.mpr (by linarith)
    linarith
  · positivity

/-- Local dimerization profile `δ(i) = δ_wall + (δ_mirror - δ_wall) * tanh((i + 0.5)/M)`
used in `tpc_geometry.graded_nanobeam`. -/
noncomputable def gradedDimerization (δ_wall δ_mirror M : ℝ) (i : ℕ) : ℝ :=
  δ_wall + (δ_mirror - δ_wall) * Real.tanh (((i : ℝ) + 0.5) / M)

lemma gradedDimerization_bounds {δ_wall δ_mirror M : ℝ}
    (hw : 0 ≤ δ_wall) (hwm : δ_wall ≤ δ_mirror) (hM : 0 < M) (i : ℕ) :
    0 ≤ gradedDimerization δ_wall δ_mirror M i ∧
      gradedDimerization δ_wall δ_mirror M i ≤ δ_mirror := by
  have hx : 0 ≤ ((i : ℝ) + 0.5) / M := by positivity
  have ht0 : 0 ≤ Real.tanh (((i : ℝ) + 0.5) / M) := tanh_nonneg_of_nonneg hx
  have ht1 : Real.tanh (((i : ℝ) + 0.5) / M) ≤ 1 := (Real.tanh_lt_one _).le
  have hdiff : 0 ≤ δ_mirror - δ_wall := sub_nonneg.mpr hwm
  unfold gradedDimerization
  constructor
  · nlinarith
  · nlinarith

/-- **Full-Chain Safety for `tpc_geometry.graded_nanobeam`:**
Every cell `i : ℕ` of `graded_nanobeam` satisfies the web DRC bound `minWeb + margin`
whenever `0 ≤ δ_wall ≤ δ_mirror ≤ maxDelta L r minWeb margin`. -/
theorem graded_nanobeam_all_webs_safe {L r minWeb margin δ_wall δ_mirror M : ℝ}
    (hL : 0 < L) (hr : 0 < r) (hw : 0 ≤ δ_wall) (hwm : δ_wall ≤ δ_mirror)
    (hm : δ_mirror ≤ maxDelta L r minWeb margin) (hM : 0 < M) (i : ℕ) :
    let δᵢ := gradedDimerization δ_wall δ_mirror M i
    holeWeb (L * (1 + δᵢ) / 2) r r ≥ minWeb + margin ∧
      holeWeb (L * (1 - δᵢ) / 2) r r ≥ minWeb + margin := by
  intro δᵢ
  have hbd := gradedDimerization_bounds hw hwm hM i
  have hsafe := graded_mirror_drc_safe hL hr hbd.1 (hbd.2.trans hm)
  simpa [holeWeb, two_mul, sub_eq_add_neg, add_assoc] using hsafe

/-- **Full-Chain Safety for `tpc_geometry.ssh_nanobeam` (`wall='tanh'`):**
Because `|tanh x| < 1`, every gap `L/2 ± ((a - b)/2) * tanh((i + 0.5)/M)` lies in
`[min a b, max a b]`, so checking `a - 2r ≥ minWeb` and `b - 2r ≥ minWeb` certifies all webs. -/
theorem ssh_tanh_all_webs_safe {a b r minWeb M : ℝ}
    (ha : holeWeb a r r ≥ minWeb) (hb : holeWeb b r r ≥ minWeb) (i : ℕ) :
    let L := a + b
    let D := ((a - b) / 2) * Real.tanh (((i : ℝ) + 0.5) / M)
    holeWeb (L / 2 - D) r r ≥ minWeb ∧ holeWeb (L / 2 + D) r r ≥ minWeb := by
  intro L D
  set t := Real.tanh (((i : ℝ) + 0.5) / M)
  have ht : |t| ≤ 1 := (Real.abs_tanh_lt_one _).le
  have ht_lo : -1 ≤ t := (abs_le.mp ht).1
  have ht_hi : t ≤ 1 := (abs_le.mp ht).2
  have hmin : min a b ≤ L / 2 - D ∧ min a b ≤ L / 2 + D := by
    by_cases hab : b ≤ a
    · have h1 : b ≤ L / 2 - D := by
        have : L / 2 - D - b = ((a - b) / 2) * (1 - t) := by
          dsimp [L, D]; ring
        have hnonneg : 0 ≤ ((a - b) / 2) * (1 - t) := by nlinarith
        linarith
      have h2 : b ≤ L / 2 + D := by
        have : L / 2 + D - b = ((a - b) / 2) * (1 + t) := by
          dsimp [L, D]; ring
        have hnonneg : 0 ≤ ((a - b) / 2) * (1 + t) := by nlinarith
        linarith
      simp only [min_eq_right hab]
      exact ⟨h1, h2⟩
    · have hba : a ≤ b := le_of_not_ge hab
      have h1 : a ≤ L / 2 - D := by
        have : L / 2 - D - a = ((b - a) / 2) * (1 + t) := by
          dsimp [L, D]; ring
        have hnonneg : 0 ≤ ((b - a) / 2) * (1 + t) := by nlinarith
        linarith
      have h2 : a ≤ L / 2 + D := by
        have : L / 2 + D - a = ((b - a) / 2) * (1 - t) := by
          dsimp [L, D]; ring
        have hnonneg : 0 ≤ ((b - a) / 2) * (1 - t) := by nlinarith
        linarith
      simp only [min_eq_left hba]
      exact ⟨h1, h2⟩
  have hmin_web : holeWeb (min a b) r r ≥ minWeb := by
    by_cases hab : b ≤ a
    · simp only [min_eq_right hab]; exact hb
    · simp only [min_eq_left (le_of_not_ge hab)]; exact ha
  unfold holeWeb at hmin_web ⊢
  exact ⟨by linarith [hmin.1], by linarith [hmin.2]⟩

/-- Quadratic-area taper radius `√(r_c² + (r_e² - r_c²) * s)`
(`tpc_geometry.quan_loncar_nanobeam`). -/
noncomputable def qlTaperRadius (r_c r_e s : ℝ) : ℝ :=
  Real.sqrt (r_c ^ 2 + (r_e ^ 2 - r_c ^ 2) * s)

theorem qlTaperRadius_bounds {r_c r_e s : ℝ}
    (hrc : 0 ≤ r_c) (hre : 0 ≤ r_e) (hs0 : 0 ≤ s) (hs1 : s ≤ 1) :
    min r_c r_e ≤ qlTaperRadius r_c r_e s ∧ qlTaperRadius r_c r_e s ≤ max r_c r_e := by
  unfold qlTaperRadius
  have hsq_lo : (min r_c r_e) ^ 2 ≤ r_c ^ 2 + (r_e ^ 2 - r_c ^ 2) * s := by
    by_cases h : r_c ≤ r_e
    · rw [min_eq_left h]
      have hsq : 0 ≤ r_e ^ 2 - r_c ^ 2 := by nlinarith
      nlinarith
    · have h' : r_e ≤ r_c := le_of_not_ge h
      rw [min_eq_right h']
      have hsq : 0 ≤ r_c ^ 2 - r_e ^ 2 := by nlinarith
      nlinarith
  have hsq_hi : r_c ^ 2 + (r_e ^ 2 - r_c ^ 2) * s ≤ (max r_c r_e) ^ 2 := by
    by_cases h : r_c ≤ r_e
    · rw [max_eq_right h]
      have hsq : 0 ≤ r_e ^ 2 - r_c ^ 2 := by nlinarith
      nlinarith
    · have h' : r_e ≤ r_c := le_of_not_ge h
      rw [max_eq_left h']
      have hsq : 0 ≤ r_c ^ 2 - r_e ^ 2 := by nlinarith
      nlinarith
  have hmin_nn : 0 ≤ min r_c r_e := le_min hrc hre
  have hmax_nn : 0 ≤ max r_c r_e := le_max_of_le_left hrc
  constructor
  · calc
      min r_c r_e = Real.sqrt ((min r_c r_e) ^ 2) := (Real.sqrt_sq hmin_nn).symm
      _ ≤ Real.sqrt (r_c ^ 2 + (r_e ^ 2 - r_c ^ 2) * s) := Real.sqrt_le_sqrt hsq_lo
  · calc
      Real.sqrt (r_c ^ 2 + (r_e ^ 2 - r_c ^ 2) * s) ≤ Real.sqrt ((max r_c r_e) ^ 2) :=
        Real.sqrt_le_sqrt hsq_hi
      _ = max r_c r_e := Real.sqrt_sq hmax_nn

/-- **Full-Chain DRC Soundness for `quan_loncar_nanobeam`:**
Bounding `2 * min r_c r_e`, `period - 2 * max r_c r_e`, and `(w - 2 * max r_c r_e)/2`
certifies every interpolated hole diameter, inter-hole web, and side rail. -/
theorem quan_loncar_all_drc_safe (rule : FoundryRule) {period r_c r_e w s₁ s₂ : ℝ}
    (hrc : 0 ≤ r_c) (hre : 0 ≤ r_e)
    (hs₁ : 0 ≤ s₁ ∧ s₁ ≤ 1) (hs₂ : 0 ≤ s₂ ∧ s₂ ≤ 1)
    (hdiam : 2 * min r_c r_e ≥ rule.minFeature)
    (hweb : period - 2 * max r_c r_e ≥ rule.minWeb)
    (hrail : (w - 2 * max r_c r_e) / 2 ≥ max rule.minFeature rule.minWeb) :
    let r₁ := qlTaperRadius r_c r_e s₁
    let r₂ := qlTaperRadius r_c r_e s₂
    2 * r₁ ≥ rule.minFeature ∧
      holeWeb period r₁ r₂ ≥ rule.minWeb ∧
      sideRail w 0 r₁ ≥ max rule.minFeature rule.minWeb := by
  intro r₁ r₂
  have hb₁ := qlTaperRadius_bounds hrc hre hs₁.1 hs₁.2
  have hb₂ := qlTaperRadius_bounds hrc hre hs₂.1 hs₂.2
  refine ⟨by linarith [hb₁.1], ?_, ?_⟩
  · unfold holeWeb
    linarith [hb₁.2, hb₂.2]
  · rw [sideRail_zero_y]
    linarith [hb₁.2]

/-! ## Computable Exact `ℚ` Checkers & Machine-Checked Soundness -/

/-- Exact `ℚ` max dimerization matching `maxDelta`. -/
def maxDeltaRat (L r minWeb margin : ℚ) : ℚ :=
  1 - 2 * (2 * r + minWeb + margin) / L

/-- Computable `ℚ` DRC check for uniform or `tanh`-tapered SSH chains (`a, b, r, w`). -/
def checkSshRat (rule : FoundryRuleRat) (a b r w : ℚ) : Bool :=
  decide (0 < a ∧ 0 < b ∧ 0 < r ∧
    rule.minFeature ≤ 2 * r ∧
    rule.minWeb ≤ a - 2 * r ∧
    rule.minWeb ≤ b - 2 * r ∧
    max rule.minFeature rule.minWeb ≤ (w - 2 * r) / 2)

/-- Computable `ℚ` DRC check for `ssh_graded` (`L, r, w, deltaWall, deltaMirror`). -/
def checkSshGradedRat (rule : FoundryRuleRat) (L r w deltaWall deltaMirror : ℚ) : Bool :=
  decide (0 < L ∧ 0 < r ∧
    0 ≤ deltaWall ∧ deltaWall ≤ deltaMirror ∧
    deltaMirror ≤ maxDeltaRat L r rule.minWeb 0 ∧
    rule.minFeature ≤ 2 * r ∧
    max rule.minFeature rule.minWeb ≤ (w - 2 * r) / 2)

/-- Computable `ℚ` DRC check for `quan_loncar` (`period, r_center, r_end, w`). -/
def checkQuanLoncarRat (rule : FoundryRuleRat) (period r_c r_e w : ℚ) : Bool :=
  decide (0 < period ∧ 0 ≤ r_c ∧ 0 ≤ r_e ∧
    rule.minFeature ≤ 2 * min r_c r_e ∧
    rule.minWeb ≤ period - 2 * max r_c r_e ∧
    max rule.minFeature rule.minWeb ≤ (w - 2 * max r_c r_e) / 2)

private lemma rat_le_real {x y : ℚ} (h : x ≤ y) : (x : ℝ) ≤ (y : ℝ) := by
  exact_mod_cast h

private lemma rat_lt_real {x y : ℚ} (h : x < y) : (x : ℝ) < (y : ℝ) := by
  exact_mod_cast h

/-- **Soundness of `checkSshRat`:** Passing the computable `ℚ` check guarantees that
the embedded real geometry satisfies hole-diameter, both bulk webs, every `tanh`-tapered web,
and side-rail rules of `rule.toReal`. -/
theorem checkSshRat_sound {rule : FoundryRuleRat} {a b r w : ℚ}
    (hok : checkSshRat rule a b r w = true) :
    let R := rule.toReal
    2 * (r : ℝ) ≥ R.minFeature ∧
      holeWeb (a : ℝ) r r ≥ R.minWeb ∧
      holeWeb (b : ℝ) r r ≥ R.minWeb ∧
      sideRail (w : ℝ) 0 r ≥ max R.minFeature R.minWeb ∧
      (∀ (M : ℝ) (i : ℕ),
        let L := (a : ℝ) + (b : ℝ)
        let D := (((a : ℝ) - (b : ℝ)) / 2) * Real.tanh (((i : ℝ) + 0.5) / M)
        holeWeb (L / 2 - D) r r ≥ R.minWeb ∧ holeWeb (L / 2 + D) r r ≥ R.minWeb) := by
  simp only [checkSshRat, decide_eq_true_eq] at hok
  rcases hok with ⟨_, _, _, hdiam, ha, hb, hrail⟩
  have hdiamR : rule.toReal.minFeature ≤ 2 * (r : ℝ) := by
    simpa [FoundryRuleRat.toReal] using rat_le_real hdiam
  have haR : holeWeb (a : ℝ) r r ≥ rule.toReal.minWeb := by
    unfold holeWeb FoundryRuleRat.toReal
    have := rat_le_real ha
    push_cast at this
    linarith
  have hbR : holeWeb (b : ℝ) r r ≥ rule.toReal.minWeb := by
    unfold holeWeb FoundryRuleRat.toReal
    have := rat_le_real hb
    push_cast at this
    linarith
  have hrailR : sideRail (w : ℝ) 0 r ≥ max rule.toReal.minFeature rule.toReal.minWeb := by
    rw [sideRail_zero_y]
    unfold FoundryRuleRat.toReal
    have := rat_le_real hrail
    push_cast at this
    exact this
  refine ⟨hdiamR, haR, hbR, hrailR, ?_⟩
  intro M i
  exact ssh_tanh_all_webs_safe haR hbR i

/-- **Soundness of `checkSshGradedRat`:** Passing the computable `ℚ` check guarantees that
every cell `i : ℕ` of `graded_nanobeam` satisfies the ANT `minWeb` rule (for any `M > 0`),
plus hole diameter and side-rail rules. -/
theorem checkSshGradedRat_sound {rule : FoundryRuleRat} {L r w δ_wall δ_mirror : ℚ}
    (hok : checkSshGradedRat rule L r w δ_wall δ_mirror = true) :
    let R := rule.toReal
    2 * (r : ℝ) ≥ R.minFeature ∧
      sideRail (w : ℝ) 0 r ≥ max R.minFeature R.minWeb ∧
      (δ_mirror : ℝ) ≤ maxDelta (L : ℝ) (r : ℝ) R.minWeb 0 ∧
      (∀ (M : ℝ), 0 < M → ∀ i : ℕ,
        let δᵢ := gradedDimerization (δ_wall : ℝ) (δ_mirror : ℝ) M i
        holeWeb ((L : ℝ) * (1 + δᵢ) / 2) r r ≥ R.minWeb ∧
          holeWeb ((L : ℝ) * (1 - δᵢ) / 2) r r ≥ R.minWeb) := by
  simp only [checkSshGradedRat, decide_eq_true_eq] at hok
  rcases hok with ⟨hL, hr, hdw, hdwm, hm, hdiam, hrail⟩
  have hLR : (0 : ℝ) < (L : ℝ) := by simpa using rat_lt_real hL
  have hrR : (0 : ℝ) < (r : ℝ) := by simpa using rat_lt_real hr
  have hdwR : (0 : ℝ) ≤ (δ_wall : ℝ) := by simpa using rat_le_real hdw
  have hdwmR : (δ_wall : ℝ) ≤ (δ_mirror : ℝ) := rat_le_real hdwm
  have hmR : (δ_mirror : ℝ) ≤ maxDelta (L : ℝ) (r : ℝ) rule.toReal.minWeb 0 := by
    have := rat_le_real hm
    unfold maxDeltaRat at this
    unfold maxDelta FoundryRuleRat.toReal
    push_cast at this
    exact this
  have hdiamR : 2 * (r : ℝ) ≥ rule.toReal.minFeature := by
    simpa [FoundryRuleRat.toReal] using rat_le_real hdiam
  have hrailR : sideRail (w : ℝ) 0 r ≥ max rule.toReal.minFeature rule.toReal.minWeb := by
    rw [sideRail_zero_y]
    have := rat_le_real hrail
    unfold FoundryRuleRat.toReal
    push_cast at this
    exact this
  refine ⟨hdiamR, hrailR, hmR, ?_⟩
  intro M hM i
  have hsafe := graded_nanobeam_all_webs_safe hLR hrR hdwR hdwmR hmR hM i
  simpa using hsafe

/-- **Soundness of `checkQuanLoncarRat`:** Passing the computable `ℚ` check guarantees that
every tapered and mirror hole in `quan_loncar_nanobeam` satisfies the real-valued ANT
diameter, web, and side-rail rules. -/
theorem checkQuanLoncarRat_sound {rule : FoundryRuleRat} {period r_c r_e w : ℚ}
    (hok : checkQuanLoncarRat rule period r_c r_e w = true) :
    ∀ {s₁ s₂ : ℝ}, 0 ≤ s₁ ∧ s₁ ≤ 1 → 0 ≤ s₂ ∧ s₂ ≤ 1 →
      let r₁ := qlTaperRadius (r_c : ℝ) (r_e : ℝ) s₁
      let r₂ := qlTaperRadius (r_c : ℝ) (r_e : ℝ) s₂
      2 * r₁ ≥ rule.toReal.minFeature ∧
        holeWeb (period : ℝ) r₁ r₂ ≥ rule.toReal.minWeb ∧
        sideRail (w : ℝ) 0 r₁ ≥ max rule.toReal.minFeature rule.toReal.minWeb := by
  simp only [checkQuanLoncarRat, decide_eq_true_eq] at hok
  rcases hok with ⟨_, hrc, hre, hdiam, hweb, hrail⟩
  have hrcR : (0 : ℝ) ≤ (r_c : ℝ) := by simpa using rat_le_real hrc
  have hreR : (0 : ℝ) ≤ (r_e : ℝ) := by simpa using rat_le_real hre
  have hdiamR : 2 * min (r_c : ℝ) (r_e : ℝ) ≥ rule.toReal.minFeature := by
    have := rat_le_real hdiam
    unfold FoundryRuleRat.toReal
    push_cast at this
    exact this
  have hwebR : (period : ℝ) - 2 * max (r_c : ℝ) (r_e : ℝ) ≥ rule.toReal.minWeb := by
    have := rat_le_real hweb
    unfold FoundryRuleRat.toReal
    push_cast at this
    exact this
  have hrailR : ((w : ℝ) - 2 * max (r_c : ℝ) (r_e : ℝ)) / 2 ≥
      max rule.toReal.minFeature rule.toReal.minWeb := by
    have := rat_le_real hrail
    unfold FoundryRuleRat.toReal
    push_cast at this
    exact this
  intro s₁ s₂ hs₁ hs₂
  exact quan_loncar_all_drc_safe rule.toReal hrcR hreR hs₁ hs₂ hdiamR hwebR hrailR

end Formal.FoundryDRC
