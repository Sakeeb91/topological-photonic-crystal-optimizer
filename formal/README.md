# Formal Verification Suite (`formal/`)

Machine-checked Lean 4 + Mathlib (`v4.36.0`) formal verification suite for the 3D topological photonic-crystal cavity research program.

> **Scope & Honest Scientific Framing:**
> Lean 4 formally verifies the **analytical SSH Bloch theory, ANT foundry DRC bounds, perturbation/disorder scaling laws, and the post-processing JSON auditor** — **NOT** the 3D C++ MEEP/MPB floating-point PDE solver. The numerical electromagnetic solver is verified separately via 3-point spatial resolution convergence (`E3c`) and finite-difference vs. shifting-boundary perturbation checks (`pt_check`). Likewise, `tpc_audit` verifies that the exact decimal parameters and Q-channel outputs recorded in E3 JSON snapshots satisfy the formally-proven-sound DRC and `10x` mirror-ratio gates using exact rational (`ℚ`) arithmetic (`Lean.JsonNumber → ℚ`).

---

## Modules & Proven Theorems (Layer 1)

All proofs compile with `--wfail` (zero warnings, zero errors, zero `sorry`) and depend solely on standard Lean axioms (`[propext, Classical.choice, Quot.sound]`), verified in [`AxiomCheck.lean`](AxiomCheck.lean).

### 1. [`Formal/SSH.lean`](Formal/SSH.lean) — Bloch Operator, Chiral Symmetry Breaking & Phase-Retrieval Ambiguity
Matches `docs/LITERATURE_REVIEW.md` §3.1 (Hotte-Kilburn 2026 Ph.D. thesis, Ch. 5 Eq. 71):

| Theorem | Statement Summary |
|---|---|
| `blochOp_isHermitian`, `sshSqOp_eq_blochOp`, `sshSqOp_isHermitian` | `blochOp d0 dx dy dz = d0 σ₀ + dx σ_x + dy σ_y + dz σ_z` is Hermitian; `sshSqOp C h q` (`K(q)` in Eq. 71) is its `dz = 0` specialization. |
| `blochOp_charpoly`, `lamPlus_has_eigenvector`, `lamMinus_has_eigenvector`, `eigenvalue_dichotomy` | Exact characteristic polynomial `(μ - λ₊)(μ - λ₋)` with `λ± = d0 ± √(dx² + dy² + dz²)`, explicit nonzero eigenvectors for all `(d0, dx, dy, dz) ∈ ℝ⁴`, and spectral exhaustion. |
| `chiral_anticommute`, `chiral_eigenvalues_symmetric`, `chiral_eigenvector_pairing` | When `d0 = 0` and `dz = 0`, `σ_z H + H σ_z = 0`, `λ₊ + λ₋ = 0`, and `σ_z` pairs every `μ`-eigenvector with a nonzero `(-μ)`-eigenvector. |
| `chiral_anticommute_iff`, `chiral_breaking_midpoint_shift`, `chiral_breaking_halfSplit_gt`, `chiral_breaking_splitting_gt`, `chiral_breaking_splitting_at_zero_hopping` | `σ_z H + H σ_z = 0 ↔ d0 = 0 ∧ dz = 0`; nonzero `d0` shifts the midpoint (`λ₊ + λ₋ = 2 d0`); nonzero `dz` widens splitting strictly above `√(dx² + dy²)` and leaves `λ₊ - λ₋ = 2\|dz\| > 0` even at `dx = dy = 0`. |
| `sshHopping_norm_sq`, `fourier_phase_retrieval_non_uniqueness`, `sshHopping_swap_norm`, `sshNN_charpoly`, `sshNN_band_curves_swap_invariant`, `sshNN_phase_ambiguity_witness` | `‖v + w e^{i θ}‖² = v² + w² + 2 v w cos θ = ‖w + v e^{i θ}‖²` for all `v, w, θ : ℝ`; swapping trivial (`v > w`) and topological (`v < w`) dimerizations yields identical squared-frequency band curves `C(θ) ± \|h(θ)\|` and characteristic polynomials, so bulk eigenvalues alone cannot distinguish topological phase. |

### 2. [`Formal/FoundryDRC.lean`](Formal/FoundryDRC.lean) — ANT Foundry DRC & Graded-Mirror Safety
Matches `research/modal/tpc_geometry.py` (`PLATFORMS`, `max_delta`, `ssh_nanobeam`, `graded_nanobeam`, `quan_loncar_nanobeam`, `fab_check`):

| Theorem | Statement Summary |
|---|---|
| `si220Rat`, `sin400Rat`, `holeWeb`, `sideRail`, `sideRail_zero_y`, `maxDeltaClamped_eq_tpc_geometry` | Exact ANT NanoSOI (`60 nm` feature/web) and ANT SiN MPW (`120 nm` feature/web) rules, `holeWeb = gap - rᵢ - rⱼ`, `sideRail w 0 r = (w - 2r)/2`, and `maxDelta L r minWeb margin = 1 - 2*(2r + minWeb + margin)/L`. |
| `graded_mirror_drc_safe`, `graded_mirror_drc_safe_clamped` | For `L > 0`, `r > 0`, `0 ≤ δₙ ≤ maxDelta L r minWeb margin`, both `aₙ = L(1 + δₙ)/2` and `bₙ = L(1 - δₙ)/2` satisfy `aₙ - 2r ≥ minWeb + margin` and `bₙ - 2r ≥ minWeb + margin`. |
| `maxDelta_antitone_margin`, `maxDeltaClamped_antitone_margin` | Tightening `margin₁ ≤ margin₂` monotonically lowers `maxDelta`. |
| `graded_nanobeam_all_webs_safe`, `ssh_tanh_all_webs_safe`, `qlTaperRadius_bounds`, `quan_loncar_all_drc_safe` | Analytical envelope proofs certifying every hole in transcendental `tanh` tapers (`graded_nanobeam`, `ssh_tanh`) and quadratic-area `sqrt` tapers (`quan_loncar_nanobeam`). |
| `checkSshRat_sound`, `checkSshGradedRat_sound`, `checkQuanLoncarRat_sound` | Machine-checked soundness bridging computable `ℚ` DRC checkers to the `ℝ`-valued full-array foundry rules. |

### 3. [`Formal/DisorderStats.lean`](Formal/DisorderStats.lean) — Q-Channel Additivity, PT Scaling & Minkov Ceiling
Matches `research/modal/tpc_plan.py` (`_gonogo_e3`, `mirror_ratio = 10.0`, `pt_stats`, `group_ensemble`):

| Theorem | Statement Summary |
|---|---|
| `q_channel_additivity_lt_min`, `q_channel_mirror_ratio_bound`, `q_channel_ten_x_mirror_free_bound`, `q_channel_mirror_limited_masks_rad` | From `1/Q_tot = 1/Q_rad + 1/Q_axial` (`Q_rad, Q_axial > 0`), `0 < Q_tot < min Q_rad Q_axial`; `Q_axial ≥ 10 Q_rad` certifies `(10/11) Q_rad ≤ Q_tot < Q_rad` (`< 10%` error), whereas `Q_axial < Q_rad` forces `Q_tot < Q_axial` and `Q_tot < Q_rad / 2`. |
| `cdBiasCoeff_le_sum_abs`, `cdBiasCoeff_eq_sum_abs_of_nonneg`, `cdBiasCoeff_eq_sum_abs_of_nonpos`, `cdBiasCoeff_le_sqrt_n_mul_radiusCoeff`, `cdBiasCoeff_eq_sqrt_n_mul_radiusCoeff_iff` | Cauchy-Schwarz on `Fin n → ℝ`: `\|∑ i, g i\| ≤ √n · √(∑ i, (g i)²)` with iff equality condition `∃ c, ∀ i, g i = c` (uniform sign-aligned sensitivity) and sign-aligned sum equality `\|∑ gᵢ\| = ∑ \|gᵢ\|`. |
| `minkovQ_pos`, `minkov_disorder_ceiling`, `minkovQ_strictAnti_sigma` | From `1/Q(σ) = 1/Q_nom + C σ²` (`Q_nom, C, σ > 0`), `Q(σ) < 1/(C σ²)` (design-independent disorder ceiling) and `Q(σ)` is strictly decreasing in `σ ≥ 0`. |
| `checkMirrorFreeRat_ten_sound` | Soundness theorem bridging computable `ℚ` `10x` gate `checkMirrorFreeRat` to the real `(10/11) Q_rad ≤ Q_tot < Q_rad` bound. |

---

## Executable E3 JSON Auditor (Layer 2: `tpc_audit`)

[`Formal/Audit.lean`](Formal/Audit.lean) and [`Main.lean`](Main.lean) build the standalone executable `tpc_audit`:
- Parses E3 `nanobeam3d` JSON files via `Lean.Data.Json` and exact `jsonNumberToRat` (`mantissa * 10^(-exponent) ∈ ℚ`, zero floating-point conversion).
- Dispatches `auditDesignFabRat` (`ssh`, `ssh_graded`, `quan_loncar`), proven sound by `auditDesignFabRat_sound_ssh`, `auditDesignFabRat_sound_sshGraded`, and `auditDesignFabRat_sound_quanLoncar`.
- Evaluates `Q_axial < Q_rad` (`limited_by`), the `10x` mirror-free gate `checkMirrorFreeRat`, channel consistency `1/Q_rad + 1/Q_axial` vs. `Q_total`, source-window containment, `px/r_min`, and E3 cross-design comparability.

---

## Building, Checking Axioms & Running `tpc_audit`

Run from `formal/` (ensure `~/.elan/bin` is on `PATH`):

```bash
# 1. Build library and executable with warnings as errors
lake build --wfail
lake build tpc_audit --wfail

# 2. Verify all 50 theorems use only [propext, Classical.choice, Quot.sound]
lake env lean AxiomCheck.lean

# 3. Audit all 111 valid nanobeam3d JSON outputs across the full campaign (default with no args scans the 36-file Modal snapshot)
python3 -c 'import glob, json, subprocess; valid=[p for p in sorted(glob.glob("../research/results/**/*.json", recursive=True)) if (lambda d: isinstance(d,dict) and d.get("kernel")=="nanobeam3d" and d.get("status")=="ok")(json.load(open(p)))]; subprocess.run(["./.lake/build/bin/tpc_audit", *valid], check=True)'
```

### Observed Output Across Full Campaign (`111` Valid `nanobeam3d` Outputs, Archived in `research/results/logs/lean4_audit_111.log`)

```text
Summary: audited=111, ANT_DRC_pass=111/111 (agrees_with_python_fab_nominal=111/111), 10x_mirror_free=62/111, limited_by_mirror=44, limited_by_radiation=67, px_on_rmin>=2=44/111, max_Q_channel_rel_err=0.000e-12
```

(On the initial Modal-only snapshot of 36 files in `research/results/modal_volume_2026-11-05/E3/nanobeam3d/`, `tpc_audit` reported `36/36` nominal DRC agreement, `1/36` `10x_mirror_free`, and `max_Q_channel_rel_err=0.000e-12`, diagnosing why the legacy uniform-mirror walls were mirror-limited.)
