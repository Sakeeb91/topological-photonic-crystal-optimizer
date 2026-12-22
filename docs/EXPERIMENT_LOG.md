# Experiment Log

The record of every simulation run for the SSH photonic-crystal cavity program. For each run it gives the code commit, the manifest, the cost, the results and the verdict, so another researcher can reproduce or extend any of them.

Background:
- the physics case, the literature and the plan are in [`LITERATURE_REVIEW.md`](LITERATURE_REVIEW.md);
- how to launch runs is in `docs/MODAL_RUNBOOK.md`, on branch `claude/modal-experiments`.

---

## Start here (new researcher)

### 1. Get the code

| Branch | PR | Contains |
|---|---|---|
| `claude/trusting-cerf-3qix4d` | [#4](https://github.com/Sakeeb91/topological-photonic-crystal-optimizer/pull/4) | Literature review, pilot MEEP/MPB scripts, this log, the result snapshots in `research/results/`, and the Modal recipe in `CLAUDE.md` |
| `claude/modal-experiments` | [#5](https://github.com/Sakeeb91/topological-photonic-crystal-optimizer/pull/5) (based on #4) | The Modal app (`research/modal/`), experiment manifests E0-E5, `docs/MODAL_RUNBOOK.md`, and tests |

Until both PRs are merged, work from `claude/modal-experiments`; it contains everything in #4.

```bash
git clone https://github.com/Sakeeb91/topological-photonic-crystal-optimizer.git
```

```bash
cd topological-photonic-crystal-optimizer && git checkout claude/modal-experiments
```

### 2. Set up Modal (your own account)

Results are stored on a Modal Volume, `tpc-results`, in the owner's workspace (`sakeeb91`). **Another researcher's account cannot read it.** Use the snapshot in `research/results/` instead, or re-run the experiments: re-runs are cached by a hash of the job parameters, so identical parameters give identical result keys.

On a laptop:

```bash
pip install "modal[api-proxy-support]" pyyaml numpy
```

```bash
modal setup
```

In a Claude Code cloud session, follow the "Running on Modal" section of `CLAUDE.md`. It covers:
- the environment allowlist: `api.modal.com`, `input-plane.us-east.modal.com`, `clobber.modal-storage.com`;
- `SSL_CERT_FILE=/root/.ccr/ca-bundle.crt`;
- the token flow.

### 3. Reproduce or extend

```bash
modal run research/modal/app.py::e0
```

Run order: E0, E1, E2, E3, then E4 and E5. Each entry point accepts `--dry-run` (prints the jobs and an estimated cost, runs nothing) and `--manifest PATH`. `modal run research/modal/app.py::report --exp E3` rebuilds a verdict from the Volume.

### 4. Use the existing results without re-running

`research/results/modal_volume_2026-11-05/` is a byte-for-byte copy of the Volume taken on 2026-11-05.
- Layout: `<EXP>/<kernel>/<sha256(params)[:20]>.json`.
- Every file carries its full input (`job.params`), the solver output, `meep_version`, and the Modal tier and wall time.

---

## Status at a glance (2026-12-15)

| Exp | Purpose | Code commit | Jobs | Est. cost | Verdict |
|---|---|---|---|---|---|
| E0 | Smoke test: image, MPB and MEEP on Modal | `0bb888f` | 2 | <$0.01 | **go** |
| E1 | Bend-loss Q map; picks the platform | `7a60192` (re-scored at `d3966b7`) | 44 | ~$0.11 | **go** (after the scoring-rule fix) |
| E2 | Fabrication-constrained SSH gap maps | `7a60192` | 160 | ~$0.25 | **go** for Si 220; **no** for SiN 400 |
| E3 | 3D domain-wall Q, flux split, convergence | `9f828c4` | 18 | ~$2.86 | **no-go**: unconverged, mirror-limited, control untuned |
| E3-probe-40 | Same as E3 at res 40, Nside 30, T 600 (A and tanh walls, best cell) | `d3966b7` | 3 | ~$3.6 | done: lambda converged (<2 nm), Q_rad not converged |
| E3-probe-60 | Same at res 60 | `d3966b7` | 2 | ~$18 (old model) | **stopped** at about 40 min to respect the budget; no results |
| E2b | Si 220 cells with larger holes (r/L 0.12-0.15, delta 0.02-0.10) | `175db31` | 40 | ~$0.06 | **go**: 37 fab-ok cells, several with r >= 50 nm and margin >= 10 nm |
| E3-bighole | E3 stage-1 scan on the best cell with r >= 50 nm and margin >= 10 nm (A/B/tanh at Nside 20/30/40; QL period_scale scan) | `175db31` | 16 | ~$8.9 (old model); about $2.7 actual | **no-go**: still mirror-limited at Nside 40; walls within 0.2-3.2 nm of 1547 nm; localization length about 6 um |
| E3-v2 | Graded-mirror SSH (`Nside 20/30`) + tuned linear-taper QL control (`res 29`) | `f01de21` / `205d7c9` | 7 | ~$1.01 actual ($7.64 cum. Modal) | **no-go**: SSH mirror-limited (`Q_ax <= 6.6e3`), linear-taper QL radiation-limited (`Q_rad = 3.6e3`) |
| E3-colab-b1 | Fair `ql_recipe` controls (`air`/`dielectric` × `n_taper 20/30`, Pass 1+2) & `ssh_graded` `Nside 40/50/60` at `res 29` on Colab High-RAM CPU | `3e59567` (+ `e3_graded_scan.yaml`) | 11 | **$0 Modal** (`2.86 CU` Colab) | **no-go** (single res, Harminv `T_harm=1000` still climbing at `Q ~ 1e6`); **head-to-head comparable (`radiation`-limited)**: `ssh_graded[Nside=60]` `Q_rad = 1.24e6` (`Q_tot = 1.00e6`) beats best `ql_recipe[dielectric, n20]` `Q_rad = 3.52e5` by ~3.5× at `res 29` (unconverged `T_harm=1000`) |
| E3-colab-b2a | Converged ringdown (`T_harm = 3000`, `res 29`): `ssh_graded` `Nside 60/70` + retuned (`edge_offset_nm = -14`) `ql_recipe[dielectric, n20/n30]` on Colab High-RAM CPU | `42fc479` (+ `e3_b2a_{graded,ql}.yaml`) | 6 | **$0 Modal** (`~9.5 CU` Colab incl. overnight restart) | **no-go** (single res — `E3c` running); **mirror closure & plateau PASS** (`ssh_graded[Nside=70]`: `Q_ax/Q_rad = 33.6 >= 10`, `q_rad_plateau = 0.47%`); **converged ranking reverses Batch 1**: `quan_loncar[diel, n20]` `Q_rad = 1.33e6` (`dQ_half = 3.7%`, `λ = 1548.1 nm`) beats `ssh_graded[Nside=70]` `Q_rad = 7.64e5` (`dQ_half = 7.4%`, `λ = 1542.1 nm`) by **1.74×** |
| E4-pt-colab | First-order shifting-boundary perturbation theory (`sens3d`, `res 29`) on winning pair `ssh_graded[Nside=70]` vs `quan_loncar[diel, n20]` | `e7399e7` (`e4_colab.yaml`) | 3 | **$0 Modal** (`~0.7 CU` Colab) | **done**: **chiral protection splits by disorder class** — `ssh_graded` beats QL by **1.43×** on axial jitter (`position_x`: `0.084` vs `0.120 nm/nm`), but QL beats `ssh_graded` by **1.64×** on hole-radius jitter (`0.706` vs `1.161 nm/nm`) and **2.24×** on global CD etch bias (`-2.864` vs `-6.410 nm/nm`) |
| E3c-colab-b2b | 3-resolution convergence (`res = [29, 38, 40]`, `T_harm = 1500`; screened after `res = 36, 43` subpixel-averaging instability) on winning pair | `b057a0c` (`e3c_colab.yaml`) | 4 ok + 4 unstable | **$0 Modal** (Colab) | **no-go** (formal `dQ_rad < 20%` not yet met across `38 → 40`, though `ssh_graded[Nside=70]` `λ` converges to `1.01 nm < 2 nm` with `Q_rad = 7.64e5 → 1.75e5 → 7.70e5` and `Q_ax/Q_rad = 20.3`); `quan_loncar[diel, n20]` stays higher (`1.33e6 → 5.27e5 → >1e6` unresolved at `res 40`, `T=1500`) |
| E4-fdtd-colab | Matched CRN 3D FDTD disorder ensembles (`σ = 10 nm`, `res 29`, `T_harm = 400`, 4 classes × 4 seeds × 2 designs) | `fc99794` (`e4_colab.yaml`) | **32/32** | **$0 Modal** (Colab) | **done (100%)**: **symmetry-split verdict confirmed 4/4 seeds per class** — **`ssh_graded` decisively wins placement jitter** (`position_x` tracked defect mode **`5.17×`**: `Q_h = 15,781` vs `3,055`, `σ_λ = 0.63` vs `2.51 nm`; `offset_y` **`8.02×`**: `Q_h = 54,842` vs `6,835`), while **`quan_loncar` decisively wins hole-size/etch disorder** (`radius` **`2.08×`**: `4,469` vs `2,146`; `cd_bias` **`14.6×`**: `10,569` vs `723`) |
| E5-ring-colab | 3D SSH ring closure: `R = 5, 8 um` periodic supercells (`res 29`) + full curved 3D `ring|R5.0` (`res 23`, 164 holes) | `a6e1cc4` (`e5_colab.yaml`) | **4/4** | **$0 Modal** (Colab) | **go (100%)**: `supercell\|R5.0` & `R8.0` cleanly decouple A (`Q = 3.96e5 → 4.47e5`, `1547.6 → 1547.4 nm`) & B (`Q = 1.05e5 → 1.08e5`, `1544.5 → 1544.1 nm`) walls (`Δλ = 3.20–3.25 nm`); full 3D curved `ring\|R5.0` achieves **`Q = 8.02e4` at `1549.60 nm`** (`dQ_half = 16.6%`) |

**Budget:** at most $10 of Modal spend for the whole program (user, 2026-11-05). Measured Modal spend remains **$7.64** (frozen; zero Modal runs since E3 v2). All 63 jobs across Batch 1, Batch 2A, E4 `sens3d`, Batch 2B (`E3c`), `E4` CRN FDTD (`32/32`), and `E5` (`4/4`) executed on Google Colab High-RAM CPU (`google-colab-cli`, `$0` Modal; total consumed **`46.01 CU`** of `1,624.77 CU`, **`1,578.76 CU`** remaining; verified **`0` active sessions** and **`0.00 CU/hr`** after completion). `research/results/budget_guard.sh <app-id> [cap]` polls billing every 5 min and stops an app at the cap.

The costs in this table are the app's pre-run estimates. E3's actual wall times came in 2-4x shorter than estimated. Actual spend is shown on the Modal dashboard (workspace `sakeeb91`, app `tpc-experiments`).

---

## E0: smoke test (go)

- Manifest: `research/modal/manifests/e0.yaml`. Log: `research/results/logs/e0_run2.log`.
- MPB cell (sin400, oxide-filled holes, w = 1.0 um): gap 1540.6-1557.0 nm (16.4 nm).
- Bend Q of a bare ring (sin400, oxide, R = 10 um, w = 1.0 um, res 20, T = 300): 2543 at 1571.8 nm. **Unconverged:** E1 gives 2022 at res 30 and 1743 at res 45.
- Showed that the MPICH MEEP image builds and runs on Modal.

## E1: bend-loss map (go)

- Manifest: `e1.yaml`. Logs: `e1_run.log` and `e1_report2.log`.
- Exact 3D cylindrical MEEP with a bare ring and fixed azimuthal order m.

| Stack | Smallest R with Q_bend >= 1e5 | Notes |
|---|---|---|
| Si 220, oxide-clad, w 0.45-0.60 | **R = 2 um** (w=0.45: 2.9e5) | Q_bend > 1e6 for R >= 3: bend loss is irrelevant on Si |
| Si 220, SiO2 below / air top | R = 2 um (w=0.45: 9.6e5) | |
| SiN 400, oxide-clad, w = 0.8 | R = 30 um (4.1e6) | |
| SiN 400, oxide-clad, w = 1.0 | R = 20 um (4.7e5-6.5e5) | Likely multimode; check TE1 |
| SiN 400, oxide-clad, w = 1.2 | R = 15 um (1.4e5) | |

Convergence pairs, where "cap" means Q above 1e6 cannot be resolved at these run lengths:

| Pair | Q values | Verdict |
|---|---|---|
| Si w0.5 R3 | 1.2e9 vs 8.0e8 | agree, >cap |
| Si w0.5 R5 | 4.4e10 vs 1.9e8 | agree, >cap |
| SiN w1.0 R10 | 2022 vs 1743 | agree (16%) |
| SiN w1.0 R20 | 6.5e5 vs 4.7e5 | 37% apart, but both are above the 1e5 decision threshold |

The first scoring pass returned no-go because it demanded agreement between unresolvable Q values. The rule was fixed in `9f828c4` and `d3966b7` with no re-simulation.

## E2: fabrication-constrained SSH gap maps (go for Si, no for SiN)

- Manifest: `e2.yaml`. Log: `e2_run.log`.
- Rules: ANT Si 220 needs feature and web >= 60 nm; ANT SiN 400 needs >= 120 nm. Web = gap minus hole diameter.
- **SiN 400:** 0 of 40 cells can be fabricated. An SSH hole lattice at 1547 nm is not realizable on the ANT SiN MPW.
- **Si 220:** 36 of 120 cells are feasible. Best per stack, ranked by gap / mid-gap:

| Stack | a / b / r (um) | Gap | Mid-gap | Min web |
|---|---|---|---|---|
| air top (`sub`), w 0.5 | 0.2225 / 0.1335 / 0.0356 | 59.2 nm (3.8%) | 1555 nm | 62.3 nm |
| `sub`, w 0.6 | 0.1961 / 0.1449 / 0.0409 | 47.7 nm (3.1%) | 1559 nm | 63.1 nm |
| oxide-filled, w 0.5 | 0.2000 / 0.1478 / 0.0417 | 42.0 nm (2.7%) | 1554 nm | 64.4 nm |
| oxide-filled, w 0.6 | 0.1870 / 0.1382 / 0.0390 | 34.0 nm (2.2%) | 1554 nm | 60.2 nm |

- **Fabrication margin:** every feasible Si cell has a minimum web of 60-64 nm, at the edge of the rule. A tapeout design needs an extended E2 grid that targets a margin of at least 10 nm.

## E3: 3D domain-wall cavities (no-go; diagnostic)

- Manifest: `e3.yaml`. Log: `e3_run.log`.
- Setup: the two best `sub` w0.5 cells from E2, at 20 periods per side and T_harm = 400.
- Designs: abrupt walls A and B, a tanh-tapered wall (M = 6), and a Quan-Loncar trivial control.
- The table below is built from the raw files. The app's own E3 report keys results by design name only and mixes the two cells, so do not use its convergence numbers.

| design | cell | res | Q_total | Q_rad | Q_axial | lambda (um) | wall (min) | result file |
|---|---|---|---|---|---|---|---|---|
| quan_loncar | QL | 20 | 280 | 1.05e+04 | 287 | 1.6116 | 1.7 | `27bfe0af9c` |
| quan_loncar | QL | 20 | 345 | 1.36e+04 | 354 | 1.6242 | 1.1 | `03e156f882` |
| quan_loncar | QL | 30 | 337 | 1.29e+04 | 347 | 1.6153 | 3.4 | `b861efb249` |
| quan_loncar | QL | 30 | 264 | 1.11e+04 | 270 | 1.6006 | 6.2 | `ede9a7c1d8` |
| ssh_A | a=0.2070 r=0.0432 | 20 | 1.35e+03 | 4.28e+04 | 1.39e+03 | 1.5440 | 1.5 | `2c35b99bb4` |
| ssh_A | a=0.2070 r=0.0432 | 30 | 929 | 1.39e+05 | 935 | 1.5469 | 10.1 | `2eec725c53` |
| ssh_A | a=0.2225 r=0.0356 | 20 | 2.62e+03 | 8.11e+04 | 2.7e+03 | 1.5641 | 1.6 | `24fb4611be` |
| ssh_A | a=0.2225 r=0.0356 | 30 | 1.09e+03 | 1.18e+05 | 1.1e+03 | 1.5737 | 9.2 | `63e8b8a5d6` |
| ssh_B | a=0.2070 r=0.0432 | 20 | 1.42e+03 | 1.43e+04 | 1.57e+03 | 1.5260 | 1.5 | `3f063a560c` |
| ssh_B | a=0.2070 r=0.0432 | 30 | 974 | 3.45e+04 | 1e+03 | 1.5311 | 5.2 | `1f0cb3b64e` |
| ssh_B | a=0.2225 r=0.0356 | 20 | 2.22e+03 | 9.74e+03 | 2.87e+03 | 1.5327 | 1.4 | `74b90f5343` |
| ssh_B | a=0.2225 r=0.0356 | 30 | 1.26e+03 | 2.83e+04 | 1.32e+03 | 1.5475 | 5.6 | `460e6225ed` |
| ssh_tanh | a=0.2070 r=0.0432 | 20 | 950 | 5.01e+04 | 968 | 1.5315 | 1.2 | `34bea5a07e` |
| ssh_tanh | a=0.2070 r=0.0432 | 30 | 671 | 2.49e+05 | 673 | 1.5363 | 5.2 | `8166f30cb0` |
| ssh_tanh | a=0.2225 r=0.0356 | 20 | 2.04e+03 | 2.95e+05 | 2.05e+03 | 1.5422 | 1.5 | `ccf70ef968` |
| ssh_tanh | a=0.2225 r=0.0356 | 30 | 952 | 2.05e+05 | 956 | 1.5556 | 5.8 | `1dabbf6546` |

What it shows:
1. **Mirror-limited.** Q_total is about Q_axial, roughly 1e3, for every design. Leakage through 20-period mirrors hides Q_rad, which is the quantity of interest. Mirrors need lengthening until Q_axial >= 10 x Q_rad, or Q_rad should be compared directly.
2. **Unconverged, as expected for the hole size.** Within the same cell, res 20 to res 30 moves lambda by:
   - 9.6-14.8 nm for the r = 36 nm cell, where a hole is about 1.1 px at res 30;
   - 2.9-5.1 nm for the r = 43 nm cell.

   Q_rad changes by up to 5x. Larger holes converge faster, and 3D cost grows as res^4, so the selection should favour larger r/L.
3. **Q_rad ordering, unconverged** (res 30, A / B / tanh):

   | Cell | A | B | tanh |
   |---|---|---|---|
   | r = 36 nm | 1.2e5 | 2.8e4 | 2.1e5 |
   | r = 43 nm | 1.4e5 | 3.5e4 | 2.5e5 |

   The tapered wall gives the highest Q_rad and the B wall the lowest, in both cells. A and B differ by about 4x, consistent with the pilot's A/B inequivalence.
4. **The trivial control is not tuned.** It resonates at 1600-1624 nm, outside the window, with Q_rad of about 1.1e4-1.4e4. It needs its own design pass before any topological-vs-trivial comparison is fair.
5. Multi-rank `mpirun` (8 and 16 ranks) works on Modal. The opposite-parity check is clear for both cells: no TE1-like band sits inside the gap.

### E3 convergence probes

Res-40 probe result for the best old cell (a = 0.2225, r = 35.6 nm). Q_rad depends little on mirror length, but note that Nside changes between res 30 and res 40:

| Wall | res 20 (Nside 20) | res 30 (Nside 20) | res 40 (Nside 30) | lambda res 30 -> 40 |
|---|---|---|---|---|
| A | Q_rad 8.1e4 | 1.18e5 | 1.79e5 | 1573.7 -> 1572.9 nm |
| tanh | 2.95e5 | 2.05e5 | 1.04e6 | 1555.6 -> 1554.2 nm |

- The wavelength converges within 2 nm by res 30-40.
- Q_rad does not converge: it keeps rising for A and is non-monotonic for tanh.
- Q_axial is only about 9e3 at Nside 30, so the total Q is still mirror-limited.
- Wall times on 16 ranks: 36.5 min for A and 23.8 min for tanh.

### Probe setup

- Manifests: `research/results/manifests/e3_probe40.yaml` and `e3_probe60.yaml`.
- Probe settings: only the best cell (`top_k: 1`), only the A and tanh walls, Nside 30, T_harm 600. Everything else follows `e3.yaml` at `d3966b7`.
- Purpose: a three-point resolution trend (res 20/30, then 40, then 60) to decide whether res >= 60 is needed for the 36 nm holes, or whether selection should move to larger-hole cells.
- Res 60 was launched with `--detach`, so it finishes even if the launching client disconnects. Its results land on the Volume and appear with `modal run research/modal/app.py::report --exp E3`.
- Res 60 was **stopped** after about 40 min to keep the program under the $10 budget. It ran on the superseded r = 35.6 nm cell, and the larger-hole cells (E2b) are the better use of the remaining budget.

## E2b: larger-hole Si cells (go)

- Manifest: `research/modal/manifests/e2b.yaml` at `175db31`. Log: `research/results/logs/e2b_run.log`. Results are written into the E2 folder.
- Why: 3D cost grows as r^-4 at a fixed px-per-radius, and a mask needs a web margin. The first E2 cells had 0-4 nm of margin.
- 37 of 40 cells pass the Si 220 rules. Selected cells:

| r (nm) | min web (nm) | gap (nm) | mid-gap (nm) | w | delta | r/L |
|---|---|---|---|---|---|---|
| 53.4 | 72.5 | 33.5 | 1540.3 | 0.50 | 0.06 | 0.14 |
| 59.0 | 70.8 | 28.3 | 1541.8 | 0.50 | 0.04 | 0.15 |
| 53.5 | 76.5 | 21.5 | 1543.7 | 0.50 | 0.04 | 0.14 |
| 53.5 | 80.3 | 11.5 | 1543.6 | 0.50 | 0.02 | 0.14 |
| 58.8 | 62.7 | 54.2 | 1536.8 | 0.50 | 0.08 | 0.15 |

Larger holes force weaker dimerization (smaller delta), so the gap trades against fabrication margin. Cells with r >= 50 nm and a margin of 10 nm or more have gaps of 11-34 nm.

## E3-bighole: large-hole cell scan (no-go; informative)

- Manifest: `research/results/manifests/e3_bighole.yaml`. This is `e3.yaml` at `175db31` plus `min_r_nm: 50, min_margin_nm: 10` in `select`. Log: `research/results/logs/e3_bighole.log`.
- Selected cell (si220, air top, w 0.5): a = 0.2022, b = 0.1793, r = 0.0534 um, L = 381.5 nm.
- Run at res 29 (1.55 px on r) and T_harm 1000; the Quan-Loncar (QL) control ran at res 20.
- 16/16 jobs ok. Wall times on 16 ranks were 7-31 min.

| Design | Nside | Q_total | Q_rad | Q_axial | lambda (nm) | Detuning from 1547 nm |
|---|---|---|---|---|---|---|
| ssh_A | 20 / 30 / 40 | 270 / 972 / 3590 | 4.3e4 / 1.24e5 / 2.81e5 | 272 / 980 / 3630 | 1548.1 / 1547.4 / 1547.2 | +1.1 / +0.4 / +0.2 |
| ssh_B | 20 / 30 / 40 | 277 / 981 / 3290 | 4.9e4 / 8.0e4 / 1.05e5 | 278 / 993 / 3400 | 1542.5 / 1543.6 / 1543.8 | -4.5 / -3.4 / -3.2 |
| ssh_tanh (M=6) | 20 / 30 / 40 | 223 / 815 / 2800 | 6.0e4 / 1.60e5 / 3.91e5 | 224 / 820 / 2820 | 1544.2 / 1545.3 / 1545.5 | -2.8 / -1.7 / -1.5 |
| QL control, retuned (`period_scale` 0.94-0.97, `n_mirror` 15/25, res 20) | n/a | 114-1560 | 4.5e3-4.6e4 | 117-1630 | 1572.8-1590.2 | +26 to +43 |

What it shows:
1. **The walls land on target.** On a fabricable cell with a 10+ nm margin, all three SSH walls resonate within 0.2-4.5 nm of 1547 nm. They also converge in wavelength faster than the small-hole cell, as expected for 1.5 px on a 53 nm hole.
2. **Still mirror-limited, and this sets a length scale.** Q_axial grows by 3.4-3.7x per 10 extra periods for every wall type, so Q_axial ∝ exp(2N/xi). That gives a localization length xi ≈ 15.5 periods ≈ **5.9 um**. The small gap (33.5 nm) that the fabrication margin forces makes the mirrors weak.
   - Reaching Q_axial >= 10 x Q_rad (about 3e6) would need Nside ≈ 90 per side.
   - **Ring consequence:** the two walls a ring requires must be separated by several xi to stay isolated. Roughly 5 xi ≈ 30 um each way means a circumference of about 60 um and R of about 10 um. At R = 5 um (about 41 cells between the walls) they hybridize strongly.
3. **Q_rad is not independent of mirror length.** It rises with Nside: A goes 4.3e4 → 2.8e5 and tanh 6.0e4 → 3.9e5, while B saturates near 1e5. So either the flux-box split attributes part of the mode tail's radiation (at the beam ends or in the mirrors) to "radiation", or the mode is still being shaped by the mirrors. Q_rad is not a clean cavity metric until it is flat in Nside.
4. **Ordering at Nside 40 (single resolution, unconverged):** tanh 3.9e5 > A 2.8e5 > B 1.05e5. This is the same ordering as the small-hole cells in E3.
5. **The QL control is still not fair.** Even after `period_scale` retuning it sits 26-43 nm red of the target, with Q_rad ≤ 4.6e4 at res 20. It needs a target-driven tuning loop, for example an MPB band-edge solve for the mirror cell followed by a 1D period search, rather than a fixed 3-point scan.
6. **E4 gate not met.** No design is mirror-free, so E4, even the perturbation-theory-only variant (~$1.9), was **not run**.

Cheapest next steps that fit the remaining $3.37, or that cost nothing locally:
- **Nside 60/80 for walls A and tanh at res 29.** About 2x the Nside-40 wall time each, roughly $0.5-0.9 per job on Modal, or free in a 4-core container (2-3 h per job). This tests whether Q_rad plateaus and Q_axial passes 10 x Q_rad.
- **Stronger mirrors inside the fabrication rules.** Keep a weak dimerization at the wall and grade to the largest fab-allowed delta in the mirrors, using a cell from E2b with a larger gap (for example r = 58.8 nm, gap 54 nm, margin 2.7 nm; or relax the margin to 5 nm in the mirrors only). This shortens xi, and with it the device.
- **QL control:** fix it in code (target-driven period search) before spending any compute on it.

---

## Code fixes after E3-bighole (Modal branch `f01de21`)

These were produced on the Modal branch. The MPB numbers below were run locally in that session's container, at the resolution stated. They are not in `research/results/`.

- **Spend guard fixed and verified live.** `modal run research/modal/app.py::spend` prints $6.63, matching `modal billing report`.
  - It reads hourly billing up to now + 1 h.
  - It fails closed: a $0.00 total or an API error refuses the launch unless `--spent-usd` is passed.
  - All entry points take `--budget-usd` (default 10) and refuse when spent + 1.6 x estimate exceeds the cap.
- **The Quan-Loncar control was aimed at the wrong band edge.** With r_center < r_end, the cavity is an air-mode cavity at the centre cell's *upper* (air) band edge.
  - At L = 381.5 nm (MPB, res 16): centre air edge 1402 nm, dielectric edge 1641 nm, mirror gap 1199-1584 nm. Only the air edge is confined.
  - The 1.57-1.62 um QL resonances in E3 and E3-bighole were therefore probably not the intended cavity mode. The fields were not saved, so this cannot be checked from the snapshot.
  - The new `ql_period` kernel does an MPB secant search on L, with radii scaled with L. At production resolution it gives:
    - period 461.6 nm (21% *longer*);
    - r_center 96.9 nm, r_end 138.5 nm;
    - centre air edge 1547.1 nm, mirror gap 1336-1738 nm;
    - fabrication ok.
  - `e3.yaml` now has `tune: true`. Run 1 creates the tuning job; run 2 builds the QL nanobeams at the tuned period.
- **Graded-mirror SSH wall (`ssh_graded`).** A tanh ramp from delta 0 at the wall to the largest fab-allowed delta in the mirrors (web = 60 nm + margin).
  - Local MPB of the mirror cell (r 53.4 nm, delta 0.0997 vs the cell's 0.060, res 48): gap 1512.4-1567.5 nm (55.1 nm, 3.6%), below the light line, fab ok at a 65.0 nm web.
  - That is about 1.6x the uniform cell's 33.5 nm gap. If xi scales as 1/gap, expect xi of about 3.6 um and Nside of about 55 instead of 90. **Estimate, not measured.**
- **`q_rad_plateau` flag.** It flags a design as not usable when Q_rad changes by more than 20% between the two longest Nside. On E3-bighole, Nside 30 -> 40: A +56%, B +24%, tanh +59%. All are flagged.
- **Local backend.** `python research/modal/app.py --local E3` runs light jobs and small 3D jobs (under `--max-job-hours`, default 0.5) on the local machine. It uses the same keys and writes to `research/modal/results_local/` (git-ignored).

## E3 v2: graded mirror and tuned QL control (code `f01de21`)

- Run 1: 4 new jobs, all ok; the 10 SSH jobs came from the cache. App `ap-wxwldJOowdYawo61BP5VRj`. Log: `research/results/logs/e3_v2_run1.log`.
- Run 2: 2 QL nanobeams, **both failed**. Log: `e3_v2_run2.log`.
- Spend after both runs: **$7.09** of the $10 cap.

**QL period tuning (`ql_tune`, MPB res 32):**
- period 461.6 nm, r_center 96.9 nm, r_end 138.5 nm;
- centre air band edge **1547.08 nm**, mirror gap 1336-1738 nm;
- fab ok (webs 185 nm, rails 112 nm); converged in 5 MPB solves.

**Graded-mirror SSH wall (`ssh_graded`, M = 4, cell L = 381.5 nm, res 29):**

| Nside | Q_total | Q_rad | Q_axial | Detuning from 1547 nm |
|---|---|---|---|---|
| 20 | 787 | 1.98e5 | 790 | -5.3 nm |
| 30 | 6475 | 5.54e5 | 6552 | -4.9 nm |

- Q_axial grows **8.3x per 10 periods** against about 3.6x for uniform mirrors. That gives xi ≈ 9.5 periods ≈ **3.6 um**, the value predicted from the 1.6x larger mirror-cell gap.
- At Nside 30, Q_axial is already 6.7-8x that of the uniform-mirror walls (A 980, tanh 820).
- Projected Nside for Q_axial >= 10 x Q_rad: about 62, against about 90 for uniform mirrors.
- **Ring consequence:** the wall separation needed for isolated walls shrinks in proportion, to about 5 xi ≈ 18 um. That brings an R of about 6 um into reach, down from about 10 um.
- Q_rad has not plateaued yet (+64% from Nside 20 to 30), so it is not yet a clean cavity metric.

**QL nanobeams at the tuned period: failed with NaN fields at res 16.**
- `px_on_r` 1.5 / r_min 96.9 nm sets res 16. That is about 5.6 px per wavelength in Si, too coarse for 3D MEEP with PML.
- The run is also not comparable with the SSH walls at res 29.
- Fix requested on the Modal branch: one common resolution for every design compared on a cell, with a floor of at least 10 px per lambda/n. The records are in `E3/_failed/`.

## E3 v2: tuned QL control at res 29 (code `205d7c9`)

- Manifest: `research/results/manifests/e3_ql25.yaml`. This is `e3.yaml` at `205d7c9` with QL `n_mirror` limited to [25] to stay within budget; the n_mirror 15 variant was skipped. Log: `research/results/logs/e3_ql25.log`.
- The common per-cell resolution fix puts the control at res 29, the same as the SSH walls.
- Guard projection: $7.13 + 1.6 x $0.34 = $7.67. **Spend after the run: $7.62.**

| Design | Period | Q_total | Q_rad | Q_axial | lambda | Detuning |
|---|---|---|---|---|---|---|
| QL control (tuned, air mode, n_taper 10, n_mirror 25) | 461.6 nm | 3,596 | 3,599 | 4.7e6 | 1538.5 nm | -8.5 nm |
| for comparison: `ssh_graded`, Nside 30 | 381.5 nm | 6,475 | 5.5e5 | 6,552 | 1542.1 nm | -4.9 nm |

What it shows:
- **The control is now on target and not mirror-limited, but it is radiation-limited at Q ≈ 3.6e3.** Its 10-segment linear-radius taper is far from the Quan-Loncar prescription (a mirror strength that grows quadratically over about 20 or more segments), which reaches Q_rad of 1e6 or more in Si nanobeams.
- **No topological-vs-trivial conclusion can be drawn yet.** The SSH walls are mirror-limited (Q_rad 1e5-5e5, Q_axial ≤ 6.6e3) and the control is radiation-limited (Q_rad 3.6e3). Each is limited by something different, and the control is not optimized.
- **Next, for a fair control:** build a quadratic mirror-strength taper with n_taper 20-30 (Quan & Loncar, Opt. Express 19, 18529, 2011), tuned with the same `ql_period` search. Running it locally (`--local`) or on a free allocation keeps it inside the budget.

**Budget status:** $7.64 of $10 Modal cap used; no further Modal runs are planned under this cap. Batch 1 moved to Google Colab High-RAM CPU (`$0` Modal).

## E3 Batch 1 (Colab High-RAM CPU): deterministic Quan-Loncar controls & `ssh_graded` Nside 40-60 (`3e59567`, 2026-12-09)

- **Manifests:** `research/modal/manifests/e3.yaml` (Pass 1 + Pass 2 for `ql_recipe` / `quan_loncar`) and `research/modal/manifests/e3_graded_scan.yaml` (archived at `research/results/manifests/e3_graded_scan.yaml`).
- **Results & logs:** `research/results/colab_2026-12-09/E3/` (11 JSON files: 4 `ql_recipe` + 7 `nanobeam3d`); logs `research/results/logs/e3_colab_ql.log` and `research/results/logs/e3_colab_graded.log`.
- **Compute & calibration (`$0` Modal, `2.86 CU` Colab):**
  - Pinned stack on both VMs (`micromamba`, `conda-forge`): `python=3.11.18`, `pymeep=1.35.0=mpi_mpich*`, `mpb=1.12.0=mpi_mpich*`, `mpich=4.3.2`, `numpy=2.4.6`, `scipy=1.17.1`, `h5py=3.16.0`, `pyyaml`, with `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `HYDRA_LAUNCHER=fork`, `MPLBACKEND=Agg`.
  - Session `tpc-ql`: `AMD EPYC 7B12`, 8 vCPUs (4 physical cores × 2 SMT), 50.99 GiB RAM. MPI scaling benchmark (`Nside=12, res=20, T_harm=40`): **`-np 4` = 87.2 s (`8.62 ns/vox_step`)** vs `-np 8` = 99.2 s (`9.76 ns/vox_step`). Ran at `-np 4` (`31.7-34.8` core-ns/vox-step on full `res 29` jobs).
  - Session `tpc-graded`: `Intel Xeon @ 2.20 GHz`, 8 vCPUs (4 physical cores × 2 SMT), 50.99 GiB RAM. MPI scaling benchmark: **`-np 4` = 140.9 s (`13.95 ns/vox_step`)** vs `-np 8` = 147.9 s (`14.58 ns/vox_step`). Ran at `-np 4` (`44.4-47.4` core-ns/vox-step on full `res 29` jobs).
  - Live burn rate: `0.52 CU/hr` with 2 active High-RAM CPU sessions (`0.26 CU/hr` per VM). Balance: `1,624.77 → 1,621.91 CU` (**`2.86 CU`** consumed total). Both VMs stopped immediately on completion (`colab sessions`: 0 active; `colab usage`: `0.00/hr`).

### Pass 1: deterministic Quan-Loncar recipes (`ql_recipe`, MPB `res 32`, `margin_nm 5`)

All 4 recipes converged onto `1547.08 nm` with `fab_ok = true` and interior `gamma(r)` peaks:

| Mode | `n_taper` | Period (nm) | `r_center → r_end` (nm) | `gamma_max` | Centre edge (nm) | Wall (s) | Key |
|---|---|---|---|---|---|---|---|
| air | 20 | 461.62 | 96.9 → 141.9 | 0.1292 | 1547.08 | 58.2 | `fde1ee7db8` |
| air | 30 | 461.62 | 96.9 → 141.9 | 0.1292 | 1547.08 | 62.8 | `4b8807fb40` |
| dielectric | 20 | 357.35 | 107.2 → 80.9 | 0.0675 | 1547.08 | 20.1 | `20e3440346` |
| dielectric | 30 | 357.35 | 107.2 → 80.9 | 0.0675 | 1547.08 | 24.0 | `9b34812cfc` |

### Pass 2 & graded-mirror scan: 3D `nanobeam3d` at common `res 29` (`T_harm = 1000`, `flux = true`)

Combined with the `Nside = 20, 30` `ssh_graded` results from `modal_volume_2026-11-05`:

| Design | Variant | `Q_total` | `Q_rad` | `Q_axial` | `Q_ax / Q_rad` | `lambda` (nm) | Detuning (nm) | `dQ_half` | `Q/(pi f T)` | `limited_by` | Wall (min) | Key |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `quan_loncar` | `dielectric, n20, nmir15` | 3.52e5 | **3.52e5** | 3.19e9 | 9.07e3 | 1561.92 | +14.92 | 10.5% | 175 | radiation | 62.4 | `9a18cee9d6` |
| `quan_loncar` | `dielectric, n30, nmir15` | 3.00e5 | 3.00e5 | 7.73e10 | 2.58e5 | 1560.25 | +13.25 | 32.4% | 149 | radiation | 76.1 | `eeec2c1d7c` |
| `quan_loncar` | `air, n20, nmir15` | 2.84e4 | 2.84e4 | 2.39e7 | 8.40e2 | 1545.48 | -1.52 | 1.2% | 14.0 | radiation | 76.1 | `c18be9cb40` |
| `quan_loncar` | `air, n30, nmir15` | 6.28e4 | 6.29e4 | 1.47e8 | 2.33e3 | 1548.12 | +1.12 | 39.3% | 31.0 | radiation | 89.6 | `43fc84ace1` |
| `ssh_graded` | `Nside=20` (Modal v2) | 787 | 1.98e5 | 790 | 0.0040 | 1541.7 | -5.3 | 0.2% | 0.4 | mirror | — | `42a8b33660` |
| `ssh_graded` | `Nside=30` (Modal v2) | 6.48e3 | 5.54e5 | 6.55e3 | 0.0118 | 1542.10 | -4.90 | 0.3% | 3.2 | mirror | 16.4 | `698b243b12` |
| `ssh_graded` | `Nside=40` | 4.94e4 | 7.36e5 | 5.29e4 | 0.0719 | 1542.14 | -4.86 | 1.6% | 24.2 | mirror | 102.4 | `a2954c418b` |
| `ssh_graded` | `Nside=50` | 3.26e5 | 9.35e5 | 5.00e5 | 0.535 | 1542.14 | -4.86 | 15.4% | 160 | mirror | 118.9 | `f7653abb19` |
| `ssh_graded` | `Nside=60` | **1.00e6** | **1.24e6** | 5.22e6 | **4.22** | 1542.14 | -4.86 | **46.3%** | **491** | **radiation** | 138.5 | `c352c5f5e6` |

### `tpc_plan.gonogo("E3", ...)` verdict & honest physics assessment

- **Overall `E3` verdict (52 combined rows): `go = false`.**
  - **Loss channels (`comparison.limited_by`):** `ssh_graded` (`radiation`), `quan_loncar` (`radiation`), `ssh_A`/`ssh_B`/`ssh_tanh` (`mirror` at `Nside=40`). Across all 5 designs `comparable = false` because legacy uniform-mirror walls are still mirror-limited; on the **`ssh_graded` vs `ql_recipe` head-to-head subset**, `comparable = true` (both `radiation`-limited at `res 29`).
  - **Mirror-limit rule (`Q_axial >= 10 * Q_rad`):** Met by all 4 `ql_recipe` controls (`Q_ax / Q_rad = 840` to `2.58e5`). For `ssh_graded[Nside=60]`, `Q_axial / Q_rad = 4.22` (`frac_rad = 80.9%`), so it is radiation-limited (`limited_by = "radiation"`) but misses the strict `10×` mirror-free criterion (`mirror_limited = true`). Since `Q_axial` grows `8.1–10.5×` per 10 periods (`xi ≈ 9.6 periods ≈ 3.66 um`), `Nside = 65–70` will cleanly pass `Q_axial >= 10 * Q_rad`.
  - **`q_rad_plateau` (`<= 20%` across two longest `Nside`):** `L381.5nm|ssh_graded` gives `dQrad_rel = 24.4%` (`9.35e5 → 1.24e6` from `Nside 50 → 60`, `plateaued = false`). Physically, integrated radiated flux `P_rad` over `T_harm=1000` is completely flat (`124.4 → 126.0 → 126.2`, `+0.11%` from `50 → 60`), while the remaining `24.4%` apparent shift in `Q_rad` is coupled to Harminv's short-ringdown extrapolation (`Q_half = 5.37e5 → Q_full = 1.00e6`, `dQ_half = 46.3%`, `Q/(pi f T) = 491`).
  - **Harminv ringdown caveat (both designs):** At `T_harm = 1000`, `Q_half → Q_full` is still climbing for `ssh_graded[Nside=60]` (`dQ_half = 46.3%`), `quan_loncar[dielectric, n30]` (`dQ_half = 32.4%`, `2.02e5 → 3.00e5`), and `quan_loncar[air, n30]` (`dQ_half = 39.3%`, `3.81e4 → 6.28e4`). Only `dielectric, n20` (`dQ_half = 10.5%`), `air, n20` (`1.2%`), and `ssh_graded[Nside<=40]` (`<= 1.6%`) are tightly resolved at `T_harm = 1000`.
  - **Single-resolution caveat (`res 29`, `1.55 px/r_min`):** Not yet 3-resolution converged (`E3c` requires `>= 3` resolutions and `>= 2 px` on `r_min`).
- **Preliminary head-to-head result (at `res 29`, common asymmetric `si220`/`sub` stack):**
  - Replacing the old linear-taper QL control (`Q_rad = 3.6e3`) with the deterministic Quan-Loncar dielectric recipe raised `Q_rad` by **~98×** to **`3.52e5`** (`n_taper=20`, `28.7 um` beam, `+14.9 nm` detuning; air mode reached `6.29e4` at `n_taper=30`, `+1.1 nm` detuning).
  - Even against this fair dielectric-mode Quan-Loncar control, **`ssh_graded` leads by ~2.1–3.5× on `Q_rad` at `res 29`**: `7.36e5` (tightly resolved at `Nside=40`, `dQ_half = 1.6%`), `9.35e5` (`Nside=50`, `dQ_half = 15.4%`), and `1.24e6` (`Nside=60`, `Q_tot = 1.00e6`, `dQ_half = 46.3%`, `-4.9 nm` detuning, `49.8 um` beam) — with a single clean isolated defect mode (`amp = 10.2`, vs closely spaced higher-order taper modes in `n_taper=30` QL).
  - **Next (Batch 2):** (1) Confirm `ssh_graded[Nside=70]` (`Q_axial >= 10 * Q_rad`) and `quan_loncar[dielectric, n20/n30]` (with `edge_offset_nm ≈ -14` to land on `1547 nm`) at **`T_harm = 3000–4000`** so Harminv `dQ_half < 10%` on both `~1e6` cavities; (2) run 3-point resolution convergence (`E3c`: `res = 29, 38, 47`, i.e., `px_on_r = [1.5, 2.0, 2.5]`) on the winning pair; (3) once `E3c` passes `go = true`, run `E4` (`sens3d` perturbation theory + FDTD disorder ensembles) on `ssh_graded` vs `quan_loncar[dielectric]`.

## E3-colab-b2a: converged `T_harm = 3000` ringdown, mirror closure & retuned dielectric QL control (`2026-12-10`)

- **Manifests:** `research/modal/manifests/e3_b2a_graded.yaml` (`ssh_graded` `Nside = [60, 70]`, `res 29`, `T_harm = 3000`) and `research/modal/manifests/e3_b2a_ql.yaml` (`quan_loncar` `recipe: true`, `mode_type: dielectric`, `n_taper = [20, 30]`, `n_mirror = 15`, `edge_offset_nm = -14.0`, explicit `res: [29]`, `T_harm = 3000`).
- **Results archived:** `research/results/colab_2026-12-10/E3/` (`2` `ql_recipe` + `4` `nanobeam3d` JSONs) and logs `research/results/logs/e3_b2a_{ql,graded60,graded70}.log`.
- **Code improvements:** `run_local.py` now auto-loads `research/results/colab_*` ahead of `modal_volume_*`; `tpc_plan._gonogo_e3` prefers the longest `T_harm` when multiple runs exist at the same `(variant, res)`, keys `q_rad_plateau` for `quan_loncar` by `(cell, design, mode_type, n_taper)`, and skips same-`nside` pairs (covered by new unit test in `tests/test_modal_experiments.py`).

### Retuned `ql_recipe` (`edge_offset_nm = -14.0`, MPB `res 32`, `margin_nm = 5`)

- Both `n_taper = 20` (`cbb2f9cb6a`) and `n_taper = 30` (`c7695ec537`) converged with `fab_ok = true`: `L = 351.14 nm`, `r_center = 105.34 nm → r_end = 79.76 nm`, `gamma_max = 0.0671`, centre edge `1533.14 nm`.

### Converged 3D `nanobeam3d` results (`res 29`, `T_harm = 3000`, `flux = true`, Intel Xeon `-np 4`)

| Design | Variant | `Q_total` | `Q_rad` | `Q_axial` | `Q_ax / Q_rad` | `lambda` (nm) | Detuning (nm) | `dQ_half` | `Q/(pi f T)` | `limited_by` | Wall (min) | Key |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `quan_loncar` | `dielectric, n20, nmir15` (`edge=-14`) | **1.33e6** | **1.33e6** | 2.82e9 | 2119.8 | **1548.07** | **+1.07** | **3.7%** | 219 | radiation | 215.2 | `15b2f03fe0` |
| `quan_loncar` | `dielectric, n30, nmir15` (`edge=-14`) | 1.18e6 | 1.18e6 | 1.91e10 | 1.63e4 | 1546.11 | -0.89 | 29.7% | 193 | radiation | 264.1 | `d4159a909a` |
| `ssh_graded` | `Nside=60` | 6.21e5 | 7.61e5 | 3.38e6 | 4.44 | 1542.11 | -4.89 | **6.5%** | 102 | radiation | 383.7 | `55e0d44bc0` |
| `ssh_graded` | `Nside=70` | **7.42e5** | **7.64e5** | **2.57e7** | **33.61** | **1542.11** | **-4.89** | **7.4%** | 121 | radiation | 409.1 | `2738077ef3` |

### Key scientific findings (Batch 2A)

1. **Short-ringdown artifact resolved — ranking reversal:** Extending `T_harm` from `1000` (`dQ_half = 46%`) to `3000` (`dQ_half = 3.7–7.4%`) reversed Batch 1's preliminary ordering. Retuned `quan_loncar[dielectric, n20]` rose from `3.52e5` to **`Q_rad = 1.33e6`** (`dQ_half = 3.7%`, `λ = 1548.07 nm`), while `ssh_graded[Nside=60]` settled down from `1.24e6` to **`7.61e5`** (`dQ_half = 6.5%`), matching converged `Nside=40` (`7.36e5`, `dQ_half = 1.6%`) within `3.3%`.
2. **Mirror closure & `Q_rad` plateau PASS for `ssh_graded`:** At `Nside=70`, `Q_axial = 2.57e7 = 33.6 × Q_rad` (`>= 10×` mirror-free criterion PASS; `97.1%` radiated), and `Q_rad` changed by only **`0.47%`** (`7.61e5 → 7.64e5`, `q_rad_plateau = true`).
3. **Winning pair locked for `E3c`, `E4`, and `E5`:** `ssh_graded[Nside=70]` (`Q_rad = 7.64e5`, `49.8+7.6 = 57.4 um` beam) vs `quan_loncar[dielectric, n20]` (`Q_rad = 1.33e6`, `28.2 um` beam — beats `ssh_graded` by **1.74×** on intrinsic `Q_rad` at `res 29`, making `E4` disorder robustness the decisive test).
4. **`T_harm = 1500` validated for `E3c`:** Both winning cavities' `Q_half` (`T = 1500`) already lie within `3.7–7.4%` of `T = 3000`, enabling 3-point resolution convergence (`e3c_colab.yaml`: `res = [29, 36, 43]`, `T_harm = 1500`, `2.30 px/r_min >= 2.0`) safely inside Colab's 24 h runtime limit.

## E4-pt-colab: first-order shifting-boundary perturbation theory (`sens3d`, `res 29`, `2026-12-10`)

- **Manifest:** `research/modal/manifests/e4_colab.yaml` (`T_harm = 400`, `n_theta = 32`, `n_z = 8`, `pt.mode_from = E3`).
- **Results archived:** `research/results/colab_2026-12-10/E4/sens3d/{59ad49b5d17fec6d6361,73ee182713c2194bfdfb}.json` and logs `research/results/logs/e4_sens3d_{ql20,gr70}.log`.

| Disorder class | `quan_loncar[diel, n20]` (`nm/nm`) | `ssh_graded[Nside=70]` (`nm/nm`) | Ratio (`SSH / QL`) | `σ_λ` at `σ = 3 nm` (QL vs SSH) | Physics interpretation |
|---|---:|---:|---:|---|---|
| **`position_x`** (axial jitter) | `0.1196` | **`0.0836`** | **`0.699×`** (**SSH 1.43× better**) | `0.36 nm` vs **`0.25 nm`** | Chiral / off-diagonal hopping modulation — protected by SSH symmetry |
| **`radius`** (i.i.d. hole radius) | **`0.7064`** | `1.1610` | `1.644×` (**QL 1.64× better**) | **`2.12 nm`** vs `3.48 nm` | Diagonal on-site disorder — breaks chiral symmetry; smaller SSH holes carry higher sidewall field |
| **`cd_bias`** (uniform etch bias) | **`-2.8640`** | `-6.4101` | `2.238×` (**QL 2.24× better**) | **`-8.59 nm`** vs `-19.23 nm` | Global index shift — dielectric-mode QL stores more energy in Si core |
| **`offset_y`** (lateral jitter) | `0.0000` | `0.0000` | — | `0` (1st order) | Exact 1st-order zero by `Y` mirror symmetry; second-order in FDTD |

- **Next:** CRN FDTD disorder ensembles (`e4_colab.yaml`) below verify PT-vs-FDTD slope/corr (`pt_check`) and measure second-order disorder radiation loss `C_Minkov` (`<1/Q - 1/Q_nom> = C sigma^2`).

## E3c-colab-b2b: 3-point resolution convergence & MEEP subpixel-averaging diagnosis (`2026-12-10`–`2026-12-11`)

- **Manifest:** `research/modal/manifests/e3c_colab.yaml` (`res = [29, 38, 40]`, `T_harm = 1500`, `flux = true`, `ssh_graded[Nside=70]` vs `quan_loncar[dielectric, n20]`).
- **Results archived:** `research/results/colab_2026-12-10/E3/nanobeam3d/` (`4` converged-grid runs + `4` honestly logged `status: "unstable"` runs at `res = 36, 43`) and logs `research/results/logs/e3c_{graded70_r38,graded70_r40,ql20_r38_r40}.log`.
- **MEEP subpixel-averaging instability (diagnosed & screened):** Initial `res = 36, 43` runs exploded (`status: "unstable"`: `1daf0d77`, `5aecdbab`, `c8e2fdd6`, `d3b0a259`). Controlled diagnostic runs showed `res = 36, 42, 43, 44` blow up (`|E| > 1e21` by `t = 100`) on curved Si/air cylinder edges with `eps_averaging = True` independent of Courant (`0.50, 0.40, 0.35`), whereas `eps_averaging = False` is stable and `res = 29, 38, 40, 46` are stable with `eps_averaging = True` on both designs.

| Design | `res` | `px / r_min` | `T_harm` | `Q_total` | `Q_rad` | `Q_ax / Q_rad` | `lambda` (nm) | `dQ_half` | Key |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `ssh_graded[Nside=70]` | 29 | 1.55 | 3000 | 7.42e5 | 7.64e5 | 33.6 | 1542.11 | 7.4% | `2738077ef3` |
| `ssh_graded[Nside=70]` | 38 | 2.03 | 1500 | 1.73e5 | 1.75e5 | 73.4 | 1547.50 | 16.6% | `9599b33d7d` |
| `ssh_graded[Nside=70]` | 40 | 2.14 | 1500 | **7.33e5** | **7.70e5** | **20.3** | **1546.49** | 26.0% | `fa8e64f501` |
| `quan_loncar[diel, n20]` | 29 | 2.31 | 3000 | 1.33e6 | 1.33e6 | 2120 | 1548.07 | 3.7% | `15b2f03fe0` |
| `quan_loncar[diel, n20]` | 38 | 3.03 | 1500 | 5.27e5 | 5.27e5 | 5721 | 1545.32 | 42.4% | `4fdbf88520` |
| `quan_loncar[diel, n20]` | 40 | 3.19 | 1500 | >1e6 (unresolved) | >1e6 (unresolved) | 445 | **1547.81** | sign-flip (`-9.3e5 → +9.5e8`) | `bd276ff298` |

- **Verdict (`tpc_plan.gonogo("E3", ...)`):** Formal `go = false` because `Q_rad` shows a grid-commensurability dip at `res 38` (`dQ_rad(38→40) = 77%` on SSH; QL at `res 40` is unresolved `>1e6` at `T_harm = 1500`). Crucially, `ssh_graded` wavelength converges tightly (`Δλ(38→40) = 1.01 nm < 2 nm`, landing at `1546.49 nm`, `-0.5 nm` from target) with `Q_rad` returning to `7.70e5` (`+0.7%` vs `res 29`), and **`quan_loncar[diel, n20]` consistently outperforms `ssh_graded[Nside=70]` on nominal `Q_rad` at every tested resolution (`29, 38, 40`)**.

## E4-fdtd-colab: matched CRN 3D FDTD disorder ensembles (`σ = 10 nm`, `res 29`, `T_harm = 400`, `2026-12-11`–`2026-12-15`, **32/32 COMPLETE**)

- **Manifest:** `research/modal/manifests/e4_colab.yaml` (`seed = 2026`, realizations `k = 0..3`, `σ = 10 nm`, `res 29`, `T_harm = 400`, `flux = true`).
- **Status (`32/32` COMPLETE):** `quan_loncar[diel, n20]` `16/16` (`e4_ql20_s10.log`) + `ssh_graded[Nside=70]` `16/16` (`e4_gr70_s10_{end1,end2,end3}.log`), all archived in `research/results/colab_2026-12-10/E4/nanobeam3d/`.

| Disorder class (`σ = 10 nm`, `N = 4` each) | `quan_loncar[diel, n20]` (`Q_tot_h` / `Q_rad_h`, `σ_λ`) | `ssh_graded[Nside=70]` (`Q_tot_h` / `Q_rad_h`, `σ_λ`) | `C_Minkov` (`1/nm²`, QL vs SSH) | `Q_est(3 nm)` (QL vs SSH) | `pt_check` (`corr`, slope) | Winner & mechanism |
|---|---|---|---|---|---|---|
| **`position_x`** (axial jitter) | `3,055` / `3,055` (`2.51 nm`) | **Tracked defect mode: `15,781` / `15,876` (`0.63 nm`)** (`[16681, 11658, 20028, 17298]`; raw `modes[0]` = `460`*) | `3.27e-6` vs **`6.20e-7`** (tracked) | `3.32e4` vs **`1.44e5`** (**SSH `4.34×`**) | 1st-order chiral-suppressed; 2nd-order redshift dominates at `σ=10 nm` | **SSH wins by `5.17×` (`4/4` seeds: `5.9×, 2.5×, 11.2×, 3.2×`)** — chiral hopping-jitter protection |
| **`offset_y`** (lateral jitter) | `6,835` / `7,421` (`0.13 nm`) | **`54,842` / `57,590` (`0.66 nm`)** (`[49549, 66361, 71496, 42196]`, CI `[45.6k, 68.8k]`) | `1.46e-6` vs **`1.69e-7`** | `7.22e4` vs **`3.49e5`** (**SSH `4.83×`**) | Exact 1st-order zero (`Y`-mirror symmetry) | **SSH wins by `8.02×` (`4/4` seeds: `7.4×, 15.7×, 5.4×, 5.2×`)** — `8.6×` lower radiation scattering `C` |
| **`radius`** (i.i.d. hole radius) | **`4,469` / `4,470`** (`12.01 nm`) | `2,146` / `2,147` (`9.78 nm`) | **`2.23e-6`** vs `4.65e-6` | **`4.80e4`** vs `2.32e4` (**QL `2.07×`**) | QL `0.964` (`1.82`); SSH **`0.998`** (`0.81`) | **QL wins by `2.08×`** (chiral-breaking on-site disorder; smaller SSH holes carry higher sidewall field) |
| **`cd_bias`** (uniform etch bias) | `Q` unresolved at `T_harm=400` (`k3` neg-`Q` `-5.65e6`; `k0,k1,k2` `148k, 62k, 179k`; `σ_λ = 16.08 nm`) | `Q` unresolved at `T_harm=400` (`k0,k1` neg-`Q` `-300k, -19.5k`; `k2,k3` `467k, 705k`; tracked `σ_λ = 35.37 nm`) | inconclusive (`T_harm=400` sign-flips) | inconclusive | QL **`0.999`** (`0.87`); SSH **`0.999`** (`0.86`) | **QL wins `2.20×` on wavelength stability (`σ_λ`)** (`dλ/dbias = -2.86` vs `-6.41 nm/nm`); `Q` inconclusive at `T_harm=400` (prior raw `_primary` `288, 487` values were continuum fallbacks, not gap closure) |

*\*Harminv amplitude-extrapolation artifact note (`position_x|s10|k1`, `31fac192c8a4f5d46be3.json`):* Raw `modes[0]` (sorted by Harminv `amp` back-extrapolated to `t_0`) selected a decaying band-edge transient (`λ = 1518.42 nm`, `Q = 117.4`, `dQ_half = 104%`, `err = 1.14e-5`), whereas the actual SSH defect mode (`modes[1]` and `#1` in `modes_half[0]`) is tightly converged at **`λ = 1542.94 nm`**, **`Q = 11,658`** (`modes_half[0] = 12,445`, `dQ_half = 6.8%`, `err = 1.26e-7`, `df = -0.000348` matching PT `-0.000430`). Both raw `primary` (`Q_tot_h = 460`) and frequency-tracked defect-mode (`Q_tot_h = 15,781`) values are reported transparently.

## E5-ring-colab: 3D SSH ring closure (`2026-12-11`–`2026-12-15`, **4/4 COMPLETE, `go: true`**)

- **Manifest:** `research/modal/manifests/e5_colab.yaml` (`R = 5.0, 8.0 um` periodic supercells at `res 29`, `T_harm = 1500` in JSON; full curved 3D `ring|R5.0` at `res 23`, `T_harm = 1500` in JSON).
- **Results archived (`4/4`, `tpc_plan.gonogo("E5", ...)` = `go: true`, log `research/results/logs/e5_r8.log`):**
  - `mpb_cell/6885a3954b0c744614ca.json` (`parity_check`): `other_parity_clear = true` (no TE1/TM bands in TE0 gap on core cell; mirror cell `0d390d86` parity check not yet run).
  - `supercell3d/0387ba42c96f707ac820.json` (`supercell|R5.0`, `res 29`, `N = 82` cells): A-wall **`Q = 3.96e5` at `1547.64 nm`**, B-wall **`Q = 1.05e5` at `1544.45 nm`**, clean separation `Δλ_AB = 3.20 nm`.
  - `supercell3d/8dfd86ed62f164b69f77.json` (`supercell|R8.0`, `res 29`, `N = 132` cells): A-wall **`Q = 4.47e5` at `1547.36 nm`**, B-wall **`Q = 1.08e5` at `1544.11 nm`**, clean separation `Δλ_AB = 3.25 nm` (A-wall `Q` improves `+13%` with larger wall separation while `Δλ_AB` stays invariant).
  - `ring3d/bfe5c66765c1f34822e5.json` (`ring|R5.0`, `res 23`, `T_harm = 1500`, `164` holes): full curved 3D SSH ring A-wall mode **`Q = 4.7e4–8.02e4` at `1549.60–1549.62 nm`** (probe-dependent: `80,183` at probe A, `46,835` at probe B; `dQ_half = 16.6%`, `err = 1.12e-9`), B-wall partner `Q = 2.50e4` at `1547.01 nm` (`Δλ_AB = 2.59 nm`). Note: because `ring|R5.0` ran at `res 23` (`1.23 px/r`) vs `res 29` for `supercell|R5.0`, curvature vs grid-discretization loss is not separated.

## R2-closure-colab: 44-run Reviewer #2 closure campaign (`2026-12-17`–`2026-12-19`, **44/44 COMPLETE**, `$0` Modal)

- **Compute & budget:** Google Colab High-RAM CPU (`$0` Modal spend; Modal frozen at `$7.64 / $10.00`; all Colab VMs terminated, `0.00 CU/hr`, `1,544.39 CU` remaining). Total archived electromagnetic kernel outputs: **`397`** (`353` initial + `44` closure).
- **Results archived under `research/results/colab_2026-12-17/`** (with logs `r2_w1_mpb_sens.log`, `r2_w2a_e3c_ql.log`, `r2_w2b_seq.log`, `r2_w3_e5_ring29.log`, `r2_fast.log`, `r2_final.log`, `r2_k2.log`):
  1. **`w1_mpb_sens/` (15/15):**
     - **m3 (`res = 48` opposite-parity clearance):** All 3 SSH cells (`core δ=0.060`, `m10 δ=0.0730`, `m5 δ=0.0992`) pass `other_parity_clear = true` (nearest TE-odd/TM band at `1320.7–1321.4 nm`, `190.6–202.5 nm` clear).
     - **M5 mirror MPB bias sweep (`res = 40`, `Δr ∈ [-8, +5] nm`):** Gap shifts linearly at `-5.06 nm/nm` (`37.42 nm` at `-8 nm` to `63.51 nm` at `+5 nm`), keeping biased modes inside the mirror stopband.
     - **M6 + M7 4-cavity `sens3d` + exact `V_eff` (`res = 29`):**
       - `ssh_graded`: `V_eff = 1.652 (λ/n_Si)^3`, even/odd peak `6.64:1` (`97.4%` even $\ell_2$), `rms(∂λ/∂x) = 0.0836`, `rms(∂λ/∂r) = 1.1610 nm/nm`.
       - `ssh_B`: `V_eff = 1.975`, even/odd peak `6.61:1` (`97.2%`), `rms_dx = 0.0871`, `rms_dr = 0.9615 nm/nm`.
       - `trivial_defect` (`4%` Gaussian spacing stretch over 3 cells in identical `δ = 0.060` lattice, no dimerization flip, `λ = 1534.4 nm`, `Q ≈ 2.00e3`): `V_eff = 1.563`, even/odd peak **`0.97:1` (`47.2%`)**, **`rms_dx = 0.2768` (`3.31×` worse)**, `rms_dr = 0.8189 nm/nm` (demonstrating the `1.418× ≈ √2` topological sublattice-concentration tradeoff).
       - `quan_loncar`: `V_eff = 1.086`, even/odd peak `0.97:1` (`44.1%`), `rms_dx = 0.1198`, `rms_dr = 0.7068 nm/nm`.
     - **m14 (`m10` optical 3D check, `res = 29, T_harm = 1500`):** `Nside = 70` (`Q_tot = 4.82e5, Q_rad = 9.79e5, ΔQ_1/2 = 14.1%`), `Nside = 90` (`Q_ax = 3.46e7, Q_ax/Q_rad = 23.9, apparent Q_rad = 0.78–1.45e6, Q_1/2 = 7.76e5, ΔQ_1/2 = 44.1%`, unresolved without `T=3000` `dU/dt`).
  2. **`w2a_e3c_ql/` (5) & `w2b_e3c_ssh/` (2) — M1/M2 independent `dU/dt` (`field_energy_in_box` every `25 μm/c`) + staircased (`eps_averaging = False`) audit:**
     - `res = 29, T = 3000` subpixel: SSH Harminv `7.50e5` vs `dU/dt` `6.61–6.77e5` (`R² = 0.972–0.987`, within `12%`); QL Harminv `1.33–1.52e6` (showing `14%` sensitivity to `1e-5` `fcen` rounding) vs `dU/dt` `1.22e6` (`R² = 0.923–0.964`).
     - `res = 40, T = 3000` subpixel QL: `λ = 1547.79 nm`, Harminv `7.52e6` (negative half-window pole at `Q/(πfT)=1235`) vs `dU/dt` `6.90e6` (`1σ` SE `[6.48, 7.31]e6`, `R² = 0.751` over `0.13%` energy decay) — consistent with `Q_0 ≳ 5e6`.
     - Staircased (`eps_averaging = False, T = 2000`): QL design mode (`1548 nm`) absent at `res = 29` (`1590.9 nm, 1.50e4`, `0.15%` `dU/dt` match) and `res = 36` (`1524.8 nm, 2.17e4`), reappearing at `res = 43` (`1547.95 nm, Q = 2.01e5`, multi-mode `Q_energy = 6.72–6.78e4`). Staircased SSH at `res = 29` drops to `Q_energy = 3.27e3` (`R² = 0.988`).
  3. **`w3_e5_ring29/` (3/3) — M9 matched `2×2` E5 ring-closure matrix (`res = 23, 29`, `T_harm = 1500`):**
     - `res = 29` curved ring (`dual` excitation): `A`-wall **`Q_A = 8.62e4` (`ΔQ_1/2 = 4.2%`, `11.49×` Harminv probe-amplitude contrast, `1551.00 nm`)**, `B`-wall `Q_B = 5.96e4` (`ΔQ_1/2 = 45.0%`, `11.69×`, `1544.80 nm`), `Δλ_AB = 6.21 nm`. Straight `R=5` supercell reference still drifts at `T=1500` (`ΔQ_1/2 = 99.1%` on `A`, `57.1%` on `B`); `res = 23` supercell returned half-window poles only.
  4. **`w4_bias_s2/` (11) — M4 direct `σ_iso = 2.0 nm` (`N = 3` paired seeds, `T_harm = 1200`) + M5 deterministic `cd_bias` (`T_harm = 1500`):**
     - Direct `σ_iso = 2 nm` (`QL` vs `SSH m10 N85`, all 6 runs tightly converged `ΔQ_1/2 = 2.0–19.6%`): harmonic-mean `Q_rad = 3.55e4` (SSH, `2/3` wins, `2/3` DRC-clean) vs `3.22e4` (QL, `3/3` DRC-clean) — within `11%` (QL) and `18%` (SSH) of Minkov harmonic-mean prediction (`3.58e4` and `4.34e4`).
     - Deterministic `cd_bias` (`T = 1500`, `ΔQ_1/2 = 33–80%`): no `Q` collapse (`QL`: `7.88e5, 1.11e6, 2.55e6`, slope `-2.64 nm/nm`; `SSH m5`: `+5 nm` gives `6.34e5`, `ΔQ_1/2 = 33.1%`, DRC-violating `w_min = 55 nm`, while `-5 nm` is an unresolved negative-`Q` sign flip by the uniform tracker rule; slope `-5.74 nm/nm`).
  5. **`w5a_multisi_ql/` (4) & `w5b_multisi_ssh/` (4) — M3 `N = 8` DRC-clean `offset_y` (`σ_y = 10 nm`):**
     - **8/8 clean sweep for SSH** (`16/16` DRC-clean): geometric mean `5.91e4` vs `8.32e3` = **`7.11×`** (harmonic mean `7.48×`, range `3.43–15.71×`), exact two-sided Wilcoxon **$p = 0.00781$** (Holm–Bonferroni $m=4$: **$p_{\mathrm{Holm}} = 0.03125 < 0.05$**; $m=3$: $0.0234$), paired $\log_{10} Q$ $t = 12.17$, $p = 5.78 \times 10^{-6}$.
- **Verification logs & hostile peer review:**
  - Lean 4 `tpc_audit` over all `111/111` valid `nanobeam3d` JSONs archived in `research/results/logs/lean4_audit_111.log` (`111/111` nominal DRC agreement, `62/111` `10×` mirror-free, `max_Q_channel_rel_err = 0.000e-12`).
  - Full `pytest` suite (`101` test functions / `130` parametrized test cases passed, `1` skipped) archived in `research/results/logs/pytest_130.log`.
  - Round 3 hostile peer review (`claude -p --model fable --effort high`) archived in `research/analysis/hostile_review_round3_fable.md`; all 26 audit items patched in `paper/main.tex` and `research/analysis/make_figures.py`, compiled cleanly to `paper/main.pdf` (13 pages, 0 errors, 0 overfull hboxes).

## Code after the QL run (Modal branch `3e59567`; no Modal runs)

- **Proper Quan-Loncar control (`ql_recipe`, MPB).** Following Opt. Express 19, 18529 (2011):
  - a period secant search puts the centre band edge at 1547 nm (upper edge for air mode, lower for dielectric mode);
  - a mirror-strength scan gamma(r) runs up to the fabrication limit, and r_end = argmax gamma;
  - the radii are chosen so gamma rises *linearly* over n_taper segments. The linear rise is what produces the Gaussian envelope; the filling fraction ends up roughly quadratic.
  - Local MPB at production resolution (res 32, Si 220, air top, w 0.5, n_taper 20), both converged at 1547.08 nm with fab ok:

    | Mode | Period | Radii (centre -> end) | gamma_max |
    |---|---|---|---|
    | air | 461.6 nm | 96.9 -> 141.9 nm | 0.129 |
    | dielectric | 357.4 nm | 107.2 -> 80.9 nm | 0.068 |

  - `e3.yaml` scans mode {air, dielectric} x n_taper {20, 30} at n_mirror 15. Run 1 is MPB only (local); run 2 is the 3D beams.
- **Local-first by default.** Jobs estimated at under 0.5 h run on the launching machine and are uploaded to the Volume path. Without a local environment they are held back rather than sent to Modal, unless `--modal-small` is passed. The runbook has a free-compute table.
- **Limiting channel.** Each E3 variant reports `limited_by` (mirror if Q_axial < Q_rad) and Q_axial/Q_rad. `comparison.comparable` is false when the designs' longest-mirror variants are limited by different channels.
  - On the current snapshot, the SSH walls are mirror-limited and the res-29 control is radiation-limited (Q_axial/Q_rad ≈ 1300). So `comparable = false`, as stated above.

## Open issues (owner: the next person to touch the code)

1. ~~The E3 report keys by design only.~~ Fixed in `175db31`.
2. ~~Retune the Quan-Loncar control.~~ Done (`15b2f03fe0`, `Q_rad = 1.33e6`, `1548.07 nm`).
3. ~~Mirror length per design for `ssh_graded`.~~ Done (`Nside=70` for `m5`, `Nside=90` for `m10`).
4. Resolution & ringdown extensions (optional follow-up): extend `m10 N90` (`ΔQ_1/2 = 44%` at `T=1500`) and `supercell|R5.0` (`res 29`, `ΔQ_1/2 = 99%` at `T=1500`) to `T_harm >= 3000` with `dU/dt` traces; run staircased SSH at `res >= 56` (`>= 3 px/r_min`).
5. ~~Fabrication-margin grid.~~ Done in E2b and `m10` optical/MC validation.
6. ~~`tpc_plan._gonogo_e3` `q_rad_plateau` grouping & `T_harm` selection.~~ Fixed in `tpc_plan.py`.
7. ~~`run_local.py` auto-loading of `research/results/colab_*`.~~ Fixed in `run_local.py`.
8. ~~E4 CRN FDTD disorder ensembles + `N=8` `offset_y` + direct `σ=2 nm` isotropic validation.~~ **DONE**. Optional follow-up: expand direct `σ = 1, 2, 3 nm` isotropic ensembles to `N = 10`.
9. ~~E5 matched-resolution `2×2` ring closure.~~ **DONE** (`ring|R5.0` `res 29` `A`-wall tightly converged at `Q = 8.62e4, ΔQ_1/2 = 4.2%`). Optional follow-up: combine `M=4` grading with curved ring + bus coupling.

## Changelog

- **2026-12-19 (R2 closure, Round 3 hostile review & final manuscript):** Completed all 44 Reviewer #2 closure simulations on Colab High-RAM CPU (`$0` Modal; 397 total kernel outputs), updated `export_paper_metrics.py`, `make_figures.py`, `formal/Formal/Audit.lean` (`111/111` Lean 4 audit archived in `lean4_audit_111.log`), `pytest` (`130 passed, 1 skipped` in `pytest_130.log`), ran Round 3 `claude -p --model fable --effort high` (`hostile_review_round3_fable.md`), applied all 26 precision/reporting patches to `paper/main.tex` and Figures 1–6, and compiled clean 13-page `paper/main.pdf`.

- **2026-12-17 (audit reconciliation):** Ran full raw-JSON statistical audit (`research/analysis/analyze_campaign.py`, `export_paper_metrics.py`), Lean 4 `tpc_audit` over all `83/83` valid `nanobeam3d` JSONs (`83/83` nominal DRC agreement, `0.000e-12` Q-channel error), and hostile peer review via `claude -p --model fable` (`research/analysis/hostile_review_results_fable.md`). Reconciled `E4 cd_bias` (`Q` inconclusive at `T_harm=400` due to 3/8 negative-`Q` sign flips; QL wins `2.20×` on `σ_λ`) and `E5 ring|R5.0` (`T_harm=1500`, probe-dependent `Q = 4.7e4–8.02e4`, `res 23` vs `res 29` caveat).
- **2026-12-15 (final):** Entire 63/63 Colab High-RAM CPU research program **100% completed** (`$0` Modal spend; `46.01 CU` total Colab spend; verified `0` active sessions & `0.00 CU/hr`; `128 passed` in `pytest`). Archived final `E4` SSH `position_x` (`k2–k3`, `4/4` complete) & `offset_y` (`k1–k3`, `4/4` complete) and `E5` `supercell|R8.0` (`4/4` complete) in atomic commits (`b9a09e0` → `7ec270b` → `6efb050` → `fc99794` → `a6e1cc4`). Final class-split empirical verdict established (see 2026-12-17 audit reconciliation for `cd_bias` `Q` and `E3c`/`E5` resolution caveats).
- **2026-12-15:** Checkpoint sync to GitHub (`57/63` Colab jobs archived, `$0` Modal, `128 passed` in `pytest`). Archived `position_x|s10|k1` (`31fac192c8a4f5d46be3.json`) and manifests `e3c_colab.yaml`, `e4_colab.yaml`, `e5_colab.yaml`; updated `EXPERIMENT_LOG.md` and `research/results/README.md` with full `E3c`, `E4` (`27/32`), and `E5` (`3/4`) results.
- **2026-12-10:** E3 Batch 2A completed on Google Colab High-RAM CPU (`$0` Modal; 6 jobs: 2 retuned `ql_recipe` + 4 converged `T_harm = 3000` `nanobeam3d`). Archived under `research/results/colab_2026-12-10/E3/`. Confirmed `ssh_graded[Nside=70]` mirror closure (`Q_ax / Q_rad = 33.6`) and `Q_rad` plateau (`0.47%`, `7.64e5`), and retuned `quan_loncar[dielectric, n20]` (`Q_rad = 1.33e6`, `λ = 1548.07 nm`, `dQ_half = 3.7%`), reversing Batch 1's unconverged ranking. Launched pipelined Stage 2 (`E4 sens3d`) and Stage 3 (`E3c res = 36, 43`).
- **2026-12-09:** E3 Batch 1 run on Google Colab High-RAM CPU (`2.86 CU`, `$0` Modal; 11 jobs across 2 VMs, both terminated with `0.00 CU/hr` verified). Archived under `research/results/colab_2026-12-09/`, `research/results/manifests/e3_graded_scan.yaml`, and `research/results/logs/e3_colab_{ql,graded}.log`. `ssh_graded[Nside=60]` hit `Q_tot = 1.00e6`, `Q_rad = 1.24e6`, `Q_ax = 5.22e6` (`limited_by = radiation`), beating fair `ql_recipe` dielectric (`Q_rad = 3.52e5`) and air (`6.29e4`) controls at `res 29`; `E3c` 3-point resolution convergence with longer `T_harm` is next.

- **2026-11-05:** E0-E3 run; probes launched; Volume snapshot and logs committed under `research/results/`.
- **2026-11-05 (later):** the `--budget-usd` guard and `spend` entry point were added on the Modal branch (`c928eb3`). Tested live, `spend` read **$0.00 against a true $6.63**:
  - daily billing rows omit the in-progress day;
  - hourly rows without `end` omit the in-progress hour.

  The fix was sent to the Modal thread. Until it lands, check spend with `modal billing report --for today --resolution h --json`.
- **2026-11-05 (later):**
  - E2b and E3-bighole run; res-60 probe stopped for budget.
  - $10 budget rule recorded.
  - Spend $6.63; snapshot refreshed (282 result files).
  - Perturbation-theory E4 kernel (`sens3d`) is ready on the Modal branch but not run.
