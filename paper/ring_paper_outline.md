# Paper 2 Outline: Coupling Light into a Topological Photonic-Crystal Ring Resonator

**Status:** Split from the pre-arXiv nanobeam draft (`paper/main.tex` on `paper/bianucci-revision`) following Prof. Pablo Bianucci's 23 Dec 2026 feedback.  
**Working title:** *Coupling Light into a Topological Photonic-Crystal Ring Resonator*  
**Central question:** Can a side-coupled bus waveguide excite an SSH domain-wall mode in a compact 3D SOI photonic-crystal microring without destroying its spatial localization, mode isolation, or quality factor?

Why this belongs in its own manuscript: in a straight nanobeam, inline coupling is geometrically constrained and straightforward. In a closed ring, the evanescent bus waveguide breaks circular symmetry locally, competes with curvature-induced grating radiation, and—unlike a conventional microring—must be placed azimuthally relative to localized wide-pair ($A$) and close-pair ($B$) domain walls.

---

## 1. Existing Archived Data (51 Outputs Already Completed)

All 51 files remain archived in the parent repository (commit `e2cc84a` / branch `main` preserves the pre-split manuscript text and figures verbatim):

### 1.1 Bare-Waveguide Cylindrical Bend Loss (45 outputs: 1 pilot + 44 sweep)
- Archive: `research/results/modal_volume_2026-11-05/E0/bend_q/` (1) and `E1/bend_q/` (44).
- **Air-clad 220 nm SOI ($w = 0.50\;\mu\text{m}$):** $Q_{\mathrm{bend}} = 6.42 \times 10^6$ at $R = 2.0\;\mu\text{m}$ and exceeds Harminv resolvability ($>10^6$) for $R \ge 3.0\;\mu\text{m}$ ($R = 5.0\;\mu\text{m}$ returns an unresolved negative pole above the resolvability cap). At $w = 0.45\;\mu\text{m}, R = 2.0\;\mu\text{m}$: $Q_{\mathrm{bend}} = 9.58 \times 10^5$.
- **Oxide-clad 220 nm SOI ($w = 0.50\;\mu\text{m}$):** $Q_{\mathrm{bend}} = 1.60 \times 10^6$ at $R = 2.0\;\mu\text{m}$; $>10^6$ at $R = 3.0$ and $5.0\;\mu\text{m}$.
- **Oxide-clad 400 nm SiN:** requires $R \ge 15\;\mu\text{m}$ ($w = 1.2\text{--}1.6\;\mu\text{m}$) to $R \ge 30\;\mu\text{m}$ ($w = 0.8\;\mu\text{m}$) to clear $Q_{\mathrm{bend}} \ge 10^5$.
- *Role in Paper 2:* establishes the bare-waveguide radiation floor showing that any $Q \lesssim 10^5$ in a compact $R \approx 5\;\mu\text{m}$ SOI ring comes from the etched grating and domain walls, not waveguide curvature alone.

### 1.2 Closed 3D SSH Microring and Straight Periodic References (6 outputs)
- Archives: `research/results/colab_2026-12-10/E5/{ring3d,supercell3d}/` (3) and `research/results/colab_2026-12-17/w3_e5_ring29/` (3).
- Note on the 3 ring runs:
  1. `bfe5c66765c1f34822e5.json` (`colab_2026-12-10`, res 23, $T_{\mathrm{harm}} = 1500$): initial single-probe res-23 ring ($Q_A = 8.02 \times 10^4$ at $1549.60\;\text{nm}$, $Q_B = 2.50 \times 10^4$ at $1547.01\;\text{nm}$).
  2. `e5_ring_R5_r23_both.json` (`colab_2026-12-17`, res 23, $T_{\mathrm{harm}} = 1500$): dual-source, dual-probe ring ($Q_A = 5.42 \times 10^4$ at $1549.60\;\text{nm}$, $8.52\times$ amplitude contrast; $Q_B = 2.35 \times 10^4$ at $1547.00\;\text{nm}$, $16.72\times$ contrast; $\Delta\lambda_{AB} = 2.60\;\text{nm}$; $\Delta Q_{1/2} = 22.4\% / 47.5\%$).
  3. `e5_ring_R5_r29_both.json` (`colab_2026-12-17`, res 29, $T_{\mathrm{harm}} = 1500$): dual-source, dual-probe ring ($R_{\mathrm{eq}} = 4.98\;\mu\text{m}$, perimeter $31.28\;\mu\text{m}$, 164 holes, $N_1 = N_2 = 41$, $r = 53.4\;\text{nm}$, $w = 500\;\text{nm}$):
     - Wide-pair ($A$) wall: $\lambda_A = 1551.00\;\text{nm}$, $Q_A = 8.62 \times 10^4$ ($Q_{1/2} = 8.26 \times 10^4$, $\Delta Q_{1/2} = 4.2\%$, $\text{err} = 2.85 \times 10^{-9}$), **$11.49\times$** probe-amplitude contrast.
     - Close-pair ($B$) wall: $\lambda_B = 1544.80\;\text{nm}$, $Q_B = 5.96 \times 10^4$ ($\Delta Q_{1/2} = 45.0\%$, $\text{err} = 3.60 \times 10^{-10}$), **$11.69\times$** probe-amplitude contrast.
     - Splitting: $\Delta\lambda_{AB} = 6.21\;\text{nm}$ (vs. $3.20\;\text{nm}$ in the straight $R_{\mathrm{eq}} = 4.98\;\mu\text{m}$ supercell, reflecting differential curvature-induced effective-index shift between dielectric-centered $A$ and air-centered $B$ walls).
- Straight periodic supercells ($T_{\mathrm{harm}} = 1500$):
  1. `e5_supercell_R5_r23.json` (res 23): full-window Harminv returned no poles; half-window $[0, 750]$ gives $Q_A = 6.80 \times 10^4$ ($1543.88\;\text{nm}$), $Q_B = 3.96 \times 10^4$ ($1540.06\;\text{nm}$).
  2. `0387ba42c96f707ac820.json` ($R_{\mathrm{eq}} = 4.98\;\mu\text{m}$, res 29): $Q_A = 3.96 \times 10^5$ ($1547.65\;\text{nm}$, $\Delta Q_{1/2} = 99.1\%$), $Q_B = 1.05 \times 10^5$ ($1544.45\;\text{nm}$, $\Delta Q_{1/2} = 57.1\%$), $\Delta\lambda_{AB} = 3.20\;\text{nm}$.
  3. `8dfd86ed62f164b69f77.json` ($R_{\mathrm{eq}} = 8.01\;\mu\text{m}$, $N_1 = N_2 = 66$, 264 holes, res 29): $Q_A = 4.47 \times 10^5$ ($1547.36\;\text{nm}$, $\Delta Q_{1/2} = 63.8\%$), $Q_B = 1.08 \times 10^5$ ($1544.11\;\text{nm}$, $\Delta Q_{1/2} = 3.3\%$), $\Delta\lambda_{AB} = 3.25\;\text{nm}$, cross-amplitude $B$-at-$A = 0.095$.
- Saved plotting script: `research/analysis/make_ring_figures.py` (contains the bend-loss panel and closed-ring layout / matched $2 \times 2$ plot moved from Paper 1).

### 1.3 Known Gaps to Resolve Before Claiming a Curvature Penalty
- Do **not** quote the apparent $4.6\times$ straight-to-ring curvature penalty for wall $A$ until the res-29 straight supercell converges ($\Delta Q_{1/2}$ is currently $99.1\%$ on wall $A$ and $57.1\%$ on wall $B$).
- Close-pair ($B$) wall in the res-29 curved ring still drifts $45.0\%$ at $T_{\mathrm{harm}} = 1500$.
- The res-23 straight reference has half-window poles only.
- Existing rings use **ungraded** $\delta = 0.060$ mirrors; combining adiabatic grading with ring closure has not yet been simulated.

---

## 2. New Simulations Required for Paper 2

All runs should use a single MEEP version with cavity field-energy decay (`field_energy_in_box`) alongside Harminv, respecting the $\ge 60\;\text{nm}$ SOI minimum feature/gap rule. Estimate compute cost with `--dry-run` before launching anything.

| Step | Simulations | Purpose / Deliverable |
|---|---|---|
| 1. Converge uncoupled baselines | Straight periodic reference ($R_{\mathrm{eq}} = 4.98\;\mu\text{m}$) and dual-probe ring at res 29, $T_{\mathrm{harm}} \ge 3000$ with $dU/dt$ | Defensible straight-to-ring curvature penalty for both walls |
| 2. Adiabatically graded ring | Replace step $\delta = 0.060$ walls with $M = 4$ graded mirrors ($\delta_{\mathrm{mirror}} = 0.073$ wide-margin and $0.099$ narrow-margin) at $R \approx 5\text{--}8\;\mu\text{m}$ | Test whether curved-ring $Q_i$ rises above $2 \times 10^5$ |
| 3. Bus-to-ring coupling gap sweep | Straight SOI bus waveguide beside wall $A$; ~6 gaps spanning $100\text{--}400\;\text{nm}$ (all $\ge 60\;\text{nm}$) | Map $Q_{\mathrm{bus}}(g)$ and locate $Q_{\mathrm{bus}} \approx Q_i$. Because the wall mode is a standing wave, a single side-coupled bus gives on-resonance transmission $T = (Q_L/Q_i)^2 = 25\%$ at $Q_{\mathrm{bus}} = Q_i$, not zero extinction. |
| 4. Azimuthal bus position sweep | Identical bus placed beside wall $A$, beside wall $B$, and midway between them ($\theta = \pi/2$) | Quantify selective single-wall excitation vs. dead-zone suppression |
| 5. Bus back-action audit | Same runs as Steps 3–4: track $\Delta\lambda_{\mathrm{bus}}$, probe-amplitude contrast, and radiation leakage into the cladding/bus | Verify the bus does not detune, hybridize, or scatter the localized state |
| 6. Phase matching & curved pulley bus | Bus width sweep ($w_{\mathrm{bus}} = 350\text{--}550\;\text{nm}$) plus one concentric pulley-coupled bus | Control effective-index mismatch and coupling length |
| 7. Through-port (and optional drop-port) spectra | Broadband transmission + flux normalization near critical coupling | Produce realistic measurable spectra (extinction ratio, loaded linewidth) |
| 8. Coupled-device disorder check | Paired hole-position/radius and ring–bus gap perturbations at $\sigma = 1\text{--}2\;\text{nm}$ | Test whether critical coupling and contrast survive fabrication error |

**Decision gate:** Execute Steps 1 and 3 first. If no foundry-legal bus gap reaches $Q_{\mathrm{bus}} \approx Q_i$ with the expected standing-wave transmission dip and $>10\times$ wall contrast intact, that negative coupling result itself becomes the centerpiece finding of Paper 2.

---

## 3. Physics & Citations to Foreground in Paper 2

- **Position-selective coupling:** Because the domain-wall mode is spatially localized with a decay length of $\xi \approx 15\text{--}16$ cells in the ungraded ring, shifting the bus azimuthally from one wall toward the midpoint or opposite wall changes the evanescent overlap drastically (an order-of-magnitude rough estimate suggests up to $\sim 10^2\times$ variation in coupling rate across half the ring, to be tested directly in Step 4).
- **Loss extraction:** Extract bus coupling $Q$ via $Q_{\mathrm{loaded}}^{-1} = Q_i^{-1} + Q_{\mathrm{bus}}^{-1}$, taking $Q_i$ from the uncoupled ring at matched grid resolution. Because a ring with $Q \approx 8.6 \times 10^4$ has a linewidth of $\sim 18\;\text{pm}$ near $1550\;\text{nm}$, extract $Q$ from time-domain ringdown/energy decay rather than coarse DFT spectral grids.
- **Citation hygiene (per Prof. Bianucci, 23 Dec 2026):**
  - Cite `hottekilburn2024implementation` (*J. Opt.* 2024) and optionally `hottekilburn2021msc` for prior 2D SSH ring resonator modeling (NOT `hottekilburn2026phd`, which treats straight waveguides and flat-band coupled-ring arrays, not single-ring SSH domain walls).
  - Cite Kathleen McGarvey-Lechable's published papers (`mcgarveylechable2014maximizing`, `mcgarveylechable2017slow`, `mcgarveylechable2018bloch`) rather than `mcgarvey2021phd`.
  - Cite the high-$Q$ photonic-crystal microring literature saved in `paper/references.bib`: `yu2021spontaneous`, `lu2022highq`, `lu2024band`, `pimbi2025full`, and `leykam2020topological`.
