# Research Program Handoff & Roadmap

**Last updated:** 2026-12-09 (16:29 EST)  
**Active working branch:** `claude/modal-experiments` (PR #5, stacked on `claude/trusting-cerf-3qix4d` PR #4; includes the 6 `formal:` Lean 4 commits `e50b19e..5c58fb4`)  
**Goal:** Establish with converged 3D MEEP/MPB simulations whether a foundry-fabricable 220 nm SOI graded-mirror SSH domain-wall cavity (`ssh_graded`) beats a fair, deterministic conventional nanobeam cavity (`quan_loncar` via `ql_recipe`) on intrinsic radiation quality factor ($Q_{\text{rad}}$) and robustness to realistic 1–3 nm fabrication disorder — and produce a publishable manuscript + verified companion artifact suitable for collaboration with Dr. Pablo Bianucci (Concordia University).

---

## 1. Read First (Cold-Start Order)

Any new agent or researcher picking up this repository cold should read these files in order:

1. **`docs/HANDOFF.md`** (this file) — live state, compute setup, and ordered "What Comes Next" plan.
2. **`docs/EXPERIMENT_LOG.md`** — source of truth for every completed E0–E3 run, manifest, cost, physics table, and verdict.
3. **`docs/LITERATURE_REVIEW.md`** — full physics case, gap map, audit of Alexis Hotte-Kilburn's 2026 Ph.D. thesis (§3.1, §7, §8), and why each experiment exists.
4. **`docs/MODAL_RUNBOOK.md`** & **`CLAUDE.md`** — experiment runner (`research/modal/app.py`, `run_local.py`), budget guard, and Modal rules.
5. **`formal/README.md`** — Lean 4 + Mathlib (`v4.36.0`) formal verification suite (50 proven theorems + exact-rational E3 JSON auditor `tpc_audit`).

---

## 2. Repository, Branch & Test Baseline

- **Branches at handoff (3 remote branches total; `deleteBranchOnMerge: true` enabled on GitHub):**
  - `claude/modal-experiments` (PR #5 `→ claude/trusting-cerf-3qix4d`) — active development branch (E0–E5 experiment kernels + Hotte-Kilburn audit `971cc36` + Lean 4 suite `e50b19e..5c58fb4` + updated `HANDOFF.md`).
  - `claude/trusting-cerf-3qix4d` (PR #4 `→ main`, tip `9ea38a3`) — earlier experiment log, result snapshots (`research/results/`), pilot scripts, and `budget_guard.sh` (has 2 commits `003e69b`, `9ea38a3` to fold in during Phase 2 merge).
  - `main` (`407df88`) — **stale pre-MEEP mock-physics codebase**; becomes the single live trunk after Phase 2 branch collapse below.
  - *(Phase 1 cleanup completed 2026-12-09: PR #3 closed; `claude/dreamy-newton-ho6psr`, `claude/lean4-formal-verification`, and `claude/review-code-011CUSEGWPp4DhiXCfDCMaNi` deleted; GitHub `deleteBranchOnMerge` enabled.)*
- **Test suite baseline (verified 2026-12-09):**
  - Run with `uv` on Python 3.11 (avoids macOS x86_64 Rust build issue on `cbor2==6.3.0` / `modal==1.7.0`):
    ```bash
    uv run --python 3.11 --with-requirements requirements.txt \
      --with pytest --with "modal<1.7" --with "cbor2<6" pytest -q
    ```
  - Result: **`127 passed`** (0 failed, 0 skipped).
- **Lean 4 verification baseline (verified 2026-12-09):**
  - Requires `~/.elan/bin` on `PATH` (Lean 4 + Mathlib `v4.36.0`).
  - Inside `formal/`:
    ```bash
    lake build --wfail
    lake build tpc_audit --wfail
    lake env lean AxiomCheck.lean      # 50 theorems; only [propext, Classical.choice, Quot.sound]
    ./.lake/build/bin/tpc_audit        # audits E3 nanobeam3d JSON snapshots in exact Q
    ```

---

## 3. Hard Compute & Budget Rules

1. **Modal budget cap (HARD LIMIT: `$10.00` total across `tpc-experiments` + `ssh-ring-smoke`):**
   - **Real spend verified:** **`$7.64`** (`$7.6365`), leaving `$2.36`. **Do NOT launch further Modal jobs** unless explicitly approved; use Google Colab High-RAM CPU instead (`$0` Modal spend).
   - **Known bug in `tpc_plan.read_program_spend`:** `modal run research/modal/app.py::spend` currently fails closed with `Billing report range limit exceeded` because hourly billing queries cannot span > 7 days (and daily queries cannot span > 31 days). If Modal billing must be checked, slice `modal billing report --json` into ≤ 31-day daily windows plus `--for today --resolution h`.
2. **Primary compute platform — Google Colab CLI (`google-colab-cli`):**
   - Installed via `uv tool install google-colab-cli` (`v0.8.1`) and authenticated.
   - **Balance as of 2026-12-09 16:22 EST:** **`1,623.02 CU`** remaining (`1.75 CU` spent on Batch 1 so far).
   - **CRITICAL HARDWARE RULE:** MEEP/MPB is **CPU/MPI-only** (no GPU backend). Always provision **High-RAM CPU** (`colab new --high-mem`: 8 vCPUs, 51 GB RAM, **`0.26 CU/hr`** per VM), **never** GPUs (which sit at 0% utilization while burning 10–75× more CUs/hr). Run MEEP with 4 MPI ranks (`mpirun -np 4`) per VM.
   - **Colab hygiene:** Always run `colab stop <session>` immediately after downloading results and verify `colab sessions` shows `0` active assignments (`0.00 CU/hr`).
3. **Scientific honesty & logging rule:**
   - Report failures, unconverged numbers, and no-go verdicts candidly.
   - Compare cavities **only** at the same spatial resolution (`res`) and when limited by the same loss channel (`limited_by == "radiation"`, `Q_axial >= 10 * Q_rad`, `q_rad_plateau == true`, and Harminv `dQ_half < 10%`).
   - After every completed batch, update `docs/EXPERIMENT_LOG.md`, copy manifests to `research/results/manifests/`, copy logs to `research/results/logs/`, commit result JSONs, re-run `formal/.lake/build/bin/tpc_audit`, and push to GitHub.

---

## 4. Where the Science Stands (2026-12-09 16:22 EST)

### Platform & Working Cell
- **Platform:** 220 nm SOI (`si220`), air top (`sub`), waveguide width `w = 0.5 µm`, ANT NanoSOI DRC rules (`min_feature = 60 nm`, `min_web = 60 nm`, ≥ 10 nm margin).
- **SiN 400 nm (`sin400`):** ruled out in E2 under ANT DRC rules.
- **Bend loss (E1):** negligible on Si for ring radius `R >= 3 µm`.
- **Working E2b unit cell:** `a = 0.2022 µm`, `b = 0.1793 µm`, `r = 0.0534 µm`, `L = 381.5 nm`, gap `33.5 nm`, web `72.5 nm` (≥ 10 nm ANT margin).

### Live E3 Batch 1 Status (In Progress on Colab High-RAM CPU)
Two Colab sessions (`tpc-ql` and `tpc-graded`, `0.52 CU/hr` combined) are running Batch 1 at `res 29` (`7 / 11` jobs finished as of 16:22 EST). Untracked manifest `research/modal/manifests/e3_graded_scan.yaml` drives the `ssh_graded` scan.

**Completed Batch 1 results (`res 29`):**
- **`ql_recipe` MPB tuning (× 4):** all 4 done in `2m 45s` (`air` & `dielectric` × `n_taper = 20, 30`, centered at `1547.08 nm`, ANT fab-safe).
- **`quan_loncar[dielectric, n_taper=20]` (`62.4 min`):** **`Q_rad = 3.52e5`**, `Q_axial = 3.19e9` (`99.99%` radiation-limited), `λ = 1561.92 nm`, `dQ_half = 10.5%`. (~**98×** jump over the old linear-taper control's `Q_rad = 3.6e3`.)
- **`quan_loncar[dielectric, n_taper=30]` (`76.1 min`):** **`Q_rad = 3.00e5`** (lower bound), `Q_axial = 7.73e10` (`100.0%` radiation-limited), `λ = 1560.25 nm`. **Harminv caveat:** `Q_half = 2.02e5 → Q_full = 3.00e5` (`dQ_half = 32.4%`, `Q/(π f T) = 149`) — `T_harm = 1000` is under-resolving this mode; true `Q_rad` is likely higher and requires longer `T_harm`.
- **`ssh_graded[Nside=40]` (`102.4 min`):** **`Q_rad = 7.36e5`** (`+32.9%` vs. `5.54e5` at `Nside=30`), **`Q_axial = 5.29e4`** (**`8.08×`** jump vs. `6.55e3` at `Nside=30`, right on the `ξ ≈ 3.6 µm` exponential trend), `Q_total = 4.94e4`, `λ = 1542.14 nm`, `dQ_half = 1.56%`. Still mirror-limited (`frac_rad = 6.7%`).

**Still running / queued in Batch 1:**
- `tpc-ql`: `quan_loncar[air, n_taper=20]` (running), `quan_loncar[air, n_taper=30]` (queued).
- `tpc-graded`: `ssh_graded[Nside=50]` (running), `ssh_graded[Nside=60]` (queued; projected `Q_axial ~ 3.4e6`, crossing into radiation-limited).

### Literature Audit & Formal Verification (Completed)
- **Hotte-Kilburn 2026 Ph.D. thesis audit** (Concordia Spectrum eprint `997934`, 133 pp., Sept 2026) + user's 2021 PHYS 497 report logged in `docs/LITERATURE_REVIEW.md` (§3.1, §7, §8, commit `971cc36`). Confirmed **0% overlap** with Paper A (thesis has 0 3D sims, 0 domain-wall cavities, 0 $Q$ studies, 0 foundry DRC, 0 Quan–Lončar controls, 0 3D Maxwell disorder ensembles; Ch. 5 finds 11% long-range coupling in holey SSH waveguides, directly explaining our 3D A/B wall splitting).
- **Lean 4 formal verification suite (`formal/`):** 50 theorems proven with `--wfail`, zero `sorry`, standard axioms only (`Formal/SSH.lean`, `Formal/FoundryDRC.lean`, `Formal/DisorderStats.lean`), plus standalone exact-rational E3 JSON auditor `tpc_audit` (`Formal/Audit.lean`, `Main.lean`), validated 36/36 against existing E3 snapshots (`0.000e-12` Q-channel error).

---

## 5. What Comes Next — Ordered Execution Plan

Execute strictly in order; do not skip convergence gates before running disorder ensembles.

### Step 1 — Close Out Colab E3 Batch 1 (Remaining 4 Jobs)
- [ ] Wait for `quan_loncar[air, n_taper=20/30]` (`tpc-ql`) and `ssh_graded[Nside=50, 60]` (`tpc-graded`) to finish and download all JSONs/logs.
- [ ] Stop both Colab VMs (`colab stop tpc-ql && colab stop tpc-graded`) and confirm `colab sessions` is empty (`0.00 CU/hr`).
- [ ] Check `ssh_graded` plateau & mirror-ratio gate:
  - Does `Nside=60` reach `Q_axial >= 10 * Q_rad` and `|ΔQ_rad| < 20%` (`q_rad_plateau = true`)?
  - If `Nside=60` is still `< 10 * Q_rad` or `Q_rad` has not plateaued within 20%, run `ssh_graded[Nside=70]` (one job, ~2.5 h, `~0.65 CU`).
- [ ] Check Harminv convergence (`dQ_half < 10%`) on the winning `quan_loncar` (e.g., `dielectric` vs. `air`, `n_taper=20` vs. `30`) and winning `ssh_graded` (`Nside=60` or `70`). Note: `quan_loncar[dielectric, n_taper=30]` already showed `dQ_half = 32.4%` at `T_harm = 1000`, so re-run winners with `T_harm = 2000–3000` (or verify `Q/(π f T)` is well-resolved) before locking in `res 29` numbers.
- [ ] Commit Batch 1 manifest (`e3_graded_scan.yaml`), JSON results, logs, and a full Batch 1 table to `docs/EXPERIMENT_LOG.md`.
- [ ] Run `formal/.lake/build/bin/tpc_audit` on the new E3 JSONs and verify `comparable=true`, `ANT_DRC_pass=100%`, and `10x_mirror_free`.
- [ ] **Phase 2 branch collapse (collapse to 1 branch = `main`):**
  1. Merge PR #4 (`claude/trusting-cerf-3qix4d → main`) — GitHub auto-deletes `claude/trusting-cerf-3qix4d` and retargets PR #5 onto `main`.
  2. Merge `main` into `claude/modal-experiments` (resolving `docs/EXPERIMENT_LOG.md` with `003e69b` cleanly), confirm `pytest` (`127+ passed`) + `lake build --wfail` + `tpc_audit`.
  3. Merge PR #5 (`claude/modal-experiments → main`) — GitHub auto-deletes `claude/modal-experiments`.
  4. Locally run `git checkout main && git pull && git fetch --prune && git branch -d claude/modal-experiments`.

### Step 2 — Batch 2: E3c 3-Point Spatial Resolution Convergence (`manifests/e3c.yaml`)
- [ ] Select the winning radiation-limited `ssh_graded` (`Nside` where `Q_axial >= 10 Q_rad` and `q_rad_plateau = true`) and winning radiation-limited `quan_loncar` control (`mode` + `n_taper`).
- [ ] Run **3 spatial resolutions** on Colab High-RAM CPU (using adequate `T_harm` so `dQ_half < 10%` at every point):
  - `res = 29` (`~1.55 px/r_min` on SSH; already run — re-run only if `T_harm` increases)
  - `res = 38` (`~2.03 px/r_min`, satisfies `px_on_rmin >= 2.0`)
  - `res = 47` (`~2.51 px/r_min`)
- [ ] Evaluate Richardson extrapolation / `E3c` gonogo gate: verify both cavities converge cleanly in `λ` and `Q_rad`, and settle the **clean intrinsic $Q_{\text{rad}}$ comparison** (does `ssh_graded` beat or match `quan_loncar` at converged resolution?).
- [ ] Log results to `docs/EXPERIMENT_LOG.md`, run `tpc_audit`, commit & push.

### Step 3 — Batch 3: E4 Matched Fabrication-Disorder Benchmark (`manifests/e4.yaml`)
*Only start after Step 2 confirms converged, radiation-limited, comparable cavities.*
- [ ] **Phase 3a — Exact Perturbation Theory (`sens3d`):**
  - Run `sens3d` (Johnson et al., PRE 65, 066611, 2002 shifting-boundary perturbation theory) on both converged cavities (`ssh_graded` and `quan_loncar`) at `res 29` (and verify at `res 38`).
  - Extract exact linear frequency-shift sensitivities `σ_λ` at `σ = 1, 2, 3 nm` across **4 distinct fabrication-disorder classes**:
    1. Per-hole uncorrelated radius jitter (`δr`)
    2. Per-hole longitudinal position jitter (`δx`)
    3. Per-hole transverse offset jitter (`δy`)
    4. Global critical-dimension (CD) bias (`Δr` correlated across all holes)
- [ ] **Phase 3b — Finite-Difference Perturbation Check (`pt_check`):**
  - Validate `sens3d` against direct 3D FDTD small perturbations on both designs to bound numerical disagreement.
- [ ] **Phase 3c — Common-Random-Number (CRN) 3D FDTD Disorder Ensembles:**
  - Run matched CRN ensembles (`N = 12` pilot → `N = 48` paper-scale on Colab High-RAM CPU, ~$0 Modal, well within remaining `~1,600 CU` budget) at realistic foundry disorder levels (`σ = 1–3 nm`).
  - Fit the Minkov disorder-loss coefficient `C` in `1/Q(σ) = 1/Q_nom + C σ²`, measure `Q_rad(σ)` survival distributions and yield (`P(Q > 1e5)`), and test whether topological protection provides a statistically significant advantage in `σ_λ` or `C` over the deterministic Quan–Lončar control.
- [ ] Log all E4 results, statistics, and verdicts to `docs/EXPERIMENT_LOG.md`, commit & push.

### Step 4 — Optional Batch 4: E5 Ring Closure (`manifests/e5.yaml`)
- [ ] If `ssh_graded` proves competitive or superior in Steps 2–3, run `supercell3d` + `ring3d` at `R = 6 µm` and `R = 10 µm` (leveraging `ssh_graded`'s compressed `ξ ≈ 3.6 µm`, which brings `5ξ ≈ 18 µm` wall separation into reach at `R ≈ 6 µm`).
- [ ] Quantify bent-cavity `Q_rad`, free spectral range, and domain-wall hybridization splitting.

### Step 5 — Repository Hygiene & Citation Audit (Before Any External Sharing)
- [ ] **Confirm single-branch cleanliness:** Ensure Phase 2 branch collapse is done (`main` is up to date, zero lingering `claude/*` branches) and follow the Permanent Branch-Hygiene Policy (§6) for every subsequent PR.
- [ ] **Clean stale mock-physics claims on `main`:** Archive or replace outdated mock-derived claims (`Q = 55,700`, "67% improvement") in `README.md`, `docs/RESEARCH_REPORT.md`, `docs/OPTIMIZATION_REPORT.md`, and `docs/EXPLORATION_RESULTS.md` so external readers (especially Prof. Bianucci) never see mock numbers presented as 3D physics.
- [ ] **Fix remaining unverified citation items in `docs/LITERATURE_REVIEW.md` §8:** verify exact authorship/DOIs for `arXiv:2608.16138`, `Liu PRA 2026`, and `Abulnaga 2025`.
- [ ] **Optional fix:** patch `tpc_plan.read_program_spend` to chunk Modal billing queries into ≤ 31-day daily windows + today's hourly rows (plus unit tests).

### Step 6 — Publication Figures, Manuscript & Prof. Pablo Bianucci Outreach
- [ ] Generate publication-grade figures (band diagrams, `Q_rad`/`Q_axial` vs. `Nside`, `E3c` resolution convergence, 4-class disorder sensitivity bar/violin plots, Minkov `1/Q(σ)` scaling, electric-field profiles).
- [ ] Draft the full private LaTeX manuscript (target venue: *Optics Express* or *Journal of Optics*, with the Lean 4 formalization + `tpc_audit` as a reproducible verification appendix) and a 2-page executive summary.
- [ ] **Outreach order (IMPORTANT):** Send the constructive collaboration email + 2-page summary / private draft to **Dr. Pablo Bianucci** (Concordia University) **BEFORE** posting to arXiv. Frame the work explicitly as completing the 3D / foundry-DRC / realistic-disorder bridge identified as future work in Hotte-Kilburn's 2026 Ph.D. thesis Ch. 7, and propose joint co-authorship + an ANT NanoSOI MPW fabrication tapeout.

---

## 6. Permanent Branch-Hygiene Policy

To keep branches to a minimum and ensure every finished branch is closed automatically:

1. **`main` is always the single live trunk.** Merge each completed milestone back into `main` via PR rather than letting `main` drift behind.
2. **At most 1 active milestone branch at a time** (2 only when parallel work touches strictly disjoint directories). Name branches semantically by milestone instead of session names:
   - `exp/e3c-convergence` → merge & delete after Batch 2 logs
   - `exp/e4-disorder` → merge & delete after Batch 3 logs
   - `exp/e5-ring` → merge & delete after Batch 4 logs
   - `docs/paper-and-cleanup` → merge & delete after mock reports are archived & manuscript draft is ready
3. **Never stack PRs (`branch B → branch A → main`).** Always branch directly from `main`.
4. **Auto-delete on merge is enabled on GitHub** (`deleteBranchOnMerge: true`). After every PR merge, run locally:
   ```bash
   git checkout main && git pull && git fetch --prune
   git branch -d <merged-branch>
   ```
5. **Close and delete abandoned/superseded branches immediately** — never leave unmerged scratch branches open on `origin`.

---

## 7. Historical Note (Pre-MEEP Phase — 2026-10-10, PR #2)

Earlier work on `claude/dreamy-newton-ho6psr` (merged to `main` in PR #2, `407df88`) fixed parameter-order bugs, negated CSV logs, hole-clearance DRC validators, and GitHub Actions CI (`95 passed` on mock physics). Those pre-MEEP mock runs (`docs/OPTIMIZATION_REPORT.md`, `docs/EXPLORATION_RESULTS.md`) are **superseded** by the 3D MEEP/MPB program on `claude/modal-experiments` and must be archived/cleaned in Step 5 before external sharing.
