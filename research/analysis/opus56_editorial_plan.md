# Editorial blueprint: `paper/main.tex` → Paper 1 (nanobeams) + Paper 2 (rings)

I read only the four permitted files and changed nothing in the repo. Numbers marked **[derived]** are my arithmetic from `main.tex` or the digest. Reproduce them in a committed script before printing them.

## 0. Fix these first: physics problems the rewrite would expose

Plainer prose will make these easier for a referee to spot. All of them can be fixed in the text without new simulations.

| # | Problem in current text | Why it matters | Fix |
|---|---|---|---|
| P1 | "Grading reduces ξ from 15.5 to 9.6 cells." | The abrupt walls use δ = 0.060 and the graded mirror uses δ = 0.0992. Scaling ξ by 1/gap alone predicts about 9.5 cells **[derived]**, so the *stronger mirror* shortens the tail, not the grading. No abrupt wall with δ = 0.0992 is reported. | "The stronger mirror shortens the tail; the gradual onset is intended to limit the radiation an abrupt change would cause." State that the two effects were not isolated. |
| P2 | "3.31× protection vs. the trivial defect in the **identical lattice**." | The trivial defect shares its lattice (δ = 0.060) with the *abrupt* wall (3.18×). The *graded* wall (3.31×) matches it in mode volume, not lattice. | "3.2× at matched lattice, 3.3× at matched mode volume." |
| P3 | "Fundamental √2 tradeoff" | The abrupt wall has the same polarization (97.2%) but only a **1.17×** radius penalty **[derived: 0.9615/0.8189]**. | Call √2 an estimate for equal total weight on half as many holes. Report 1.42× (graded) and 1.17× (abrupt, larger mode volume). |
| P4 | *Q* results "directly reflect" the sublattice mechanism. | The perturbation theory predicts *wavelength shifts*, not *Q*. It gives zero first-order shift for lateral jitter, the strongest *Q* result. No trivial-defect *Q* ensemble is reported. | Attribute only **wavelength sensitivity** to topology. Report *Q* as "topological design vs. conventional design". |
| P5 | "Like-for-like" 2 nm comparison, within 10–18% | The model constants use *Q*_tot, but the test reports *Q*_rad. In *Q*_tot the test gives 3.18×10⁴ (conventional) and 3.53×10⁴ (SSH), 11% and 19% below prediction **[derived]**. | Use *Q*_tot in the main text; keep the *Q*_rad table in Appendix B. |
| P6 | Scaling law "holds for σ ≲ 2–3 nm" | Its constants were fitted to **10 nm** ensembles. | Say so. The 2 nm runs test that extrapolation, for equal errors only. |
| P7 | "*m*=4 pre-specified classes" with *N* = 8 lateral pairs | Four lateral pairs were run first and four more were added later. | Disclose the extension. The four new pairs alone also go 4/4 to SSH (geometric mean 6.7× **[derived]**). |
| P8 | SiN "requires *L* ≈ 500 nm" | The solved cells have *L* = 469.0–486.3 nm. | Use the actual range. |
| P9 | SiO₂ index is 1.46 in Methods but 1.444 in the SiN bullet. | Internal contradiction. | Check the SiN input script, then use one value. |
| P10 | "Bandgap closure", "DRC closure", "ring closure" | In topology, "gap closure" means the gap goes to zero. | Ban "closure" outright. |

---

## 1. Title and scope

**Title:** *What Topology Does and Does Not Protect in Silicon Photonic-Crystal Nanobeam Cavities*

Alternates:
- *Topological versus Conventional Nanobeam Cavities under Realistic Fabrication Disorder*
- *Topology Redistributes Fabrication Sensitivity in Photonic-Crystal Nanobeam Cavities*

**One-sentence thesis (every section must serve it):** Topology does not make a nanobeam cavity generally robust; it trades sensitivity to hole position for sensitivity to hole size, so the dominant fabrication error decides which cavity to build.

### What moves

| Content | Destination |
|---|---|
| Section VI (rings), Fig. 6, Table V, research question 4, conclusion item 4, ring sentences in abstract and outlook | Paper 2 |
| Bend loss: Fig. 1(b), Sec. III A, Methods sentence, conclusion clause | Paper 2 |
| SiN unit-cell failure | **Paper 1 spotlight** |
| Everything else | Paper 1 main text or Appendices A–C |

**Bend loss: move it out completely, with no sentence or footnote in Paper 1.**
1. A straight beam has no bend, so the reader would ask why it is there.
2. The SiN failure is a geometric argument that stands alone. A second, unrelated penalty weakens it.
3. Paper 2 needs it as the bare-waveguide reference for the ring.

The 45 runs still appear in Appendix C's accounting.

### Output accounting (Appendix C)

| Group | Count |
|---|---|
| Unit-cell band solves | 215 |
| Conventional-cavity design solves + period scan | 7 + 1 |
| 3D field captures for perturbation theory | 6 |
| 3D nanobeam runs (111 completed, 4 diverged) | 115 |
| **Paper 1 subset** | **344 [derived]** |
| Bend loss 45, periodic supercells 3, rings 3 (Paper 2) | 51 [derived] |
| Failed pilot jobs | 2 |
| **Repository total** | **397** |

```latex
The results reported here draw on 344 archived solver outputs: 215 unit-cell
band solves, 8 solves used to design the conventional cavity, 6 field captures
for perturbation theory, and 115 three-dimensional nanobeam runs, of which 111
completed and 4 diverged numerically. The parent repository holds 397 outputs.
The remainder are 51 bend-loss, supercell, and ring calculations reserved for a
separate study and 2 failed pilot jobs.
```

Two checks against the manifest:
- The 215 band solves exceed the 200 atlas cells + 3 parity checks + 6 bias points described in the text. Identify the other 6.
- The 353/44 split between MEEP 1.35.0 and 1.36.0 covers all 397 outputs. Recount it for the 344 subset.

---

## 2. Abstract (187 words, three headline numbers)

```latex
\begin{abstract}
Topological cavities are often promoted as fabrication-tolerant alternatives to
conventional photonic-crystal resonators, but this claim is rarely tested in
three dimensions, under foundry design rules, and against a well-designed
conventional cavity. We carry out that test for telecom-wavelength nanobeams. A
standard silicon nitride foundry process turns out to be unsuitable: the pairs
of holes that open the topological band gap do not fit within its minimum
feature size. Standard silicon-on-insulator does accommodate them. There,
comparison with a nontopological defect shows what topology provides. By
confining light mainly to every other hole, it makes the resonance wavelength
about three times less sensitive to hole-position errors along the beam, but
about 1.4 times more sensitive to random hole-size errors. In full-wave
simulations of the quality factor, the topological cavity outperforms a
conventional tapered cavity when placement errors dominate and loses to it when
hole-size errors dominate. When all errors are equal, at a realistic
\SI{2}{\nano\meter}, the two perform alike, although the conventional cavity is
better when perfect. Topology thus redistributes sensitivity to disorder rather
than removing it, and the dominant fabrication error should decide which cavity
to build.
\end{abstract}
```

Do not strengthen three phrases:
- "resonance wavelength" (P4)
- "perform alike" (three pairs, not a win)
- "about 1.4 times" (P3)

---

## 3. Jargon glossary

**Rule:** main text and figures use only the right-hand column. Appendices may define a symbol once. Repository keys appear only in the data archive.

### Designs

| Current | Replacement |
|---|---|
| graded SSH, `ssh_graded` | topological cavity (first use: "graded SSH domain-wall cavity") |
| *m*₅, `0d390d86`, `mpb_parity_mirror_m5_d0099` | **narrow-margin** design (65 nm webs) |
| *m*₁₀, `mpb_m10` | **wide-margin** design (70 nm webs) |
| `a39fa233`, "core cell" | reference unit cell (δ = 0.060) |
| step-*A*, step-*B*, `ssh_B`, tanh wall | abrupt topological wall (wide-pair, close-pair, smoothed) |
| `trivial_defect`, M7, "trivial spacer defect" | nontopological defect |
| QL, `quan_loncar`, `diel`, `diel e-14`, *n*₂₀ | conventional tapered cavity |
| `air n20`, *n*₃₀ | air-mode variant, 30-hole-taper variant (appendix only) |
| *N*₇₀, *N*_side | 70 mirror periods per side |
| even-*A* / odd-*B* | strong-field / weak-field holes |

### Campaign labels

| Current | Replacement |
|---|---|
| E1 | bare-waveguide bend loss (Paper 2) |
| E2, E2b | unit-cell survey, refined unit-cell survey |
| E3, E3c | mirror-length study, convergence study |
| E4, E5 | disorder study, ring study (Paper 2) |
| B1, B2A | short-window run, long-window run |
| R2, "closure campaign/wave" | delete |
| "kernel outputs" | archived solver outputs |
| "audit", "committed", "matched closure" | check, reported, delete |
| S1–S6 on the map | S4 → "placement-limited example"; S6 → "hole-size-limited example"; delete the rest |
| `supercell\|R5.0`, `ring\|R5.0 (dual)` | straight periodic reference, ring excited at both walls (Paper 2) |

### Numerics

| Current | Replacement |
|---|---|
| DRC, DRC-clean, DRC-violating | design rules, satisfies the rules, breaks the rules |
| DRC margin | margin above the minimum feature size |
| ANT | Applied Nanotools (once), then "the foundry" |
| EBL, MPW | electron-beam lithography, multi-project wafer |
| CD bias, `detbias` | uniform hole-size bias |
| CRN, "matched CRN ensembles" | paired disorder: both cavities receive the same random draws |
| *k* = 0…7 | pair 1…8 |
| `iso2nm`, σ_iso | equal 2 nm errors in position and radius |
| Harminv *Q* | ringdown *Q* (name the method once in Methods) |
| *dU/dt*, *Q*_energy | energy-decay *Q* |
| *T*_harm | ringdown window, in ps (1000 ↔ 3.33 ps) |
| Δ*Q*₁/₂ | window drift (define in Appendix A); main text gives a range or "not converged" |
| *Q*/(π*fT*), `10πfT400` | resolvability ratio (Appendix A only) |
| res 29, r40, px/*r*_min | grid spacing: 34.5 nm, 25 nm **[derived]** |
| `epsF`, `epsT`, "subpx" | staircased grid, smoothed grid |
| `eps_averaging=False` | without subpixel smoothing |
| negative-*Q* flip | window too short to resolve the decay (full detail in the appendix) |
| PT, "PT ≡ 0" | first-order theory, zero by symmetry |
| ℓ₂ share, even *ℓ*₂ frac | share of squared sensitivity |
| Minkov budget, *C_x, C_y, C_r* | disorder-loss model (cite Minkov once), loss coefficients |
| Holm–Bonferroni, *p*_t | Appendix B only |
| "mirror-free operation" | radiation-limited (the cavity *does* have mirrors) |
| TE-even, opposite-parity clearance | the cavity's polarization, no other-polarization band near the gap |
| Pareto-optimal | best trade-off between gap and margin |
| 7.52M, 201k | 7.5×10⁶, 2.0×10⁵ |
| `fab_nominal`, `fab_ok`, `px_on_rmin>=2` | nominal geometry check, layout check, delete from prose |

---

## 4. Section-by-section blueprint

**House rules for the main text**
- Each paragraph opens with a claim in words. The mechanism comes next, then at most two or three numbers.
- No numbered lists of findings. No *p*-value except one in Section VI.
- *Q* takes two significant figures, or a range where unconverged.
- Cross-cavity *Q* ratios use one statistic: **harmonic mean of *Q*_tot**, which the loss model predicts. Geometric means stay in Appendix B.

### I. Introduction (5 short paragraphs)

1. **Hook.** "A photonic-crystal nanobeam cavity is only as good as the holes etched into it."
2. **The promise.** Topological (SSH) cavities pin a mode to a domain wall. In the ideal chain, hopping disorder cannot move its energy.
3. **The doubt.** Real photonic crystals leak, couple beyond nearest neighbors, and suffer hole-*size* errors that act like on-site disorder. Cite the critical literature, plus the 11% longer-range coupling from the thesis (Section 6).
4. **The gap.** What has been missing is one comparison with full 3D fields, foundry rules, a strong conventional cavity, *and* a nontopological defect.
5. **Three questions, then the answer.** Which platform can host it? What does topology itself change? Which cavity wins under which error? End with the thesis sentence.

Delete the 397-output inventory, the four-item list with E-labels, and the closing diagnostics paragraph.

### II. Foundry constraints and platform selection (SiN spotlight)

**Opening:** "Before asking whether a topological cavity is robust, we must ask whether it can be made."

**Physical argument.** A conventional mirror needs one hole and one web per period. An SSH mirror needs *two* of each, because its gap comes from alternating the hole spacing. At minimum feature size *F*, with circular holes of diameter ≥ *F*, the period must satisfy *L* ≥ 4*F* even with no dimerization:

```latex
The short spacing must hold one hole and one web, $b=\tfrac{L}{2}(1-\delta)\ge 2F$,
which bounds the dimerization by
\begin{equation}
  \delta \le 1-\frac{4F}{L}.
  \label{eq:packing}
\end{equation}
Silicon nitride has a low refractive index, but its Bragg period near
\SI{1550}{\nano\meter} is still only \SIrange{469}{486}{\nano\meter} in the cells
we solved. With $F=\SI{120}{\nano\meter}$, four minimum features already need
\SI{480}{\nano\meter}. Essentially no room is left for the alternation that
opens the gap.
```

| | SiN, 400 nm | SOI, 220 nm |
|---|---|---|
| Minimum feature *F* | 120 nm | 60 nm |
| 4*F* | 480 nm | 240 nm |
| Period *L* | 469–486 nm | 381.5 nm |
| Largest allowed δ **[derived]** | none to 0.013 | 0.37 |

**Two failing cells make it concrete:**
- *Widest webs:* 119.2 nm webs and 114.5 nm holes. It still breaks both rules, and the gap is only 0.87 nm.
- *Widest gap:* 23.0 nm, but the short web shrinks to 19.4 nm.

**Close with scope:** "None of the 40 cells satisfies the rules. A longer period does not help, because it moves the mode toward the oxide light line." Even at that limit (*L* ≈ 531 nm for *n* = 1.46), δ ≤ 0.10 **[derived]**.

Then add: "The limit applies to two-hole unit cells, not to silicon nitride nanobeams in general." A single-hole cell needs only 2*F* per period. We did not simulate one, so say that.

**SOI, one paragraph:** 60 nm rules leave ample room. The chosen cell has a 33 nm gap and 72.5 nm webs. No band of the other polarization lies within 190 nm of the gap.

*Moves to appendices:* 36/120 and 37/40 feasibility counts, padding comparison, bias sweep, per-stack optima.

### III. Simulation methodology (about one column)

- **Four cavities, each answering one question.**
  - Graded topological cavity: the candidate.
  - Abrupt wall: is the effect intrinsic to the wall?
  - Nontopological defect: is it topology or just a defect?
  - Conventional tapered cavity: is it worth building?
- **How *Q* is obtained.** 3D FDTD ringdown, split into mirror leakage and radiation. Keep the two *Q*-decomposition equations.
- **How sensitivity is obtained.** Shifting-boundary integral. Say in words that it predicts how far the *wavelength* moves, not how much light is lost.
- **How disorder is applied.** Both cavities receive the same random draws.
- **Reliability paragraph (keep in the main text):**

```latex
Quality factors near $10^6$ are difficult to converge. In the same runs, an
independent fit to the decay of stored energy gives values 10--12\% (topological)
and 20\% (conventional) below the ringdown result. Results also depend on the
grid (Appendix~\ref{app:numerics}). We therefore base our conclusions on paired
comparisons at a common grid and treat the ideal quality factors as estimates.
```

- **Design-effort asymmetry (keep):** the conventional cavity follows an optimized recipe; the topological one was not optimized. The comparison may therefore understate what a tuned topological design could do.

*Moves to Appendix A:* PML, Courant factor, symmetry planes, monitor bins, source bandwidth. *Appendix B:* mode tracker.

### IV. Taming narrow-gap mirrors via adiabatic grading

**Opening:** "Foundry rules force a weak mirror, and a weak mirror needs a long beam."

1. **Problem.** With δ = 0.060 the field decays over about 15–16 periods. Mirror leakage still dominates at 40 periods per side.
2. **Two separate remedies (P1).** Stronger dimerization shortens the decay to 9.6 periods. Switching it on gradually over about four cells is intended to avoid the radiation of an abrupt change. State that these were not isolated.
3. **Result.** At 70 periods the narrow-margin cavity is radiation-limited with *Q*_rad ≈ 7.6–7.7×10⁵.
4. **Room for error.** Widening the minimum web from 65 to 70 nm requires 90 periods per side. *Q*_rad is then 0.8–1.4×10⁶, not converged. Say "we find no evidence of a radiation penalty", not "without sacrificing *Q*".
5. **Price.** The conventional cavity is 2.0–2.6 times shorter, holds light more tightly (mode volume 1.09 vs. 1.65), and has a higher ideal *Q*. It also has a second resonance about 19 nm away. The topological cavities show none above the detection threshold within ±50 nm.

### V. What is actually topological? Axial protection vs. the √2 radius tradeoff

The conceptual centre. Give it the most space.

1. **Set up the control.** "Any defect traps light. To see what topology adds, we build a defect in the same lattice without reversing the dimerization."
2. **The fingerprint.** At a topological wall the field sits mainly on every other hole: a 6.6:1 peak ratio, 97% of the squared sensitivity. In the nontopological defect the ratio is 0.97:1. The abrupt wall gives the same 6.6:1, so grading is not the cause.
3. **Why it is not infinite.** Real holes couple beyond nearest neighbors. Write "consistent with", since this was not tested.
4. **What it buys.** Strong-field holes sit where the field is locally symmetric, so a small axial shift changes little. The holes that do sit on a field gradient carry little field. Sensitivity falls 3.2× (same lattice) to 3.3× (same mode volume). Against the conventional cavity the gain is only 1.4×.
5. **What it costs.** The response to a uniform size change is nearly the same in both (−6.41 vs. −6.71 nm/nm). Putting that weight on half as many holes means fewer independent errors average out:

```latex
If the same total sensitivity is shared by half as many holes, independent
errors average less effectively, and the rms shift grows by roughly $\sqrt{2}$.
We find a factor of 1.42 for the graded wall, whose mode volume matches that of
the nontopological defect, and 1.17 for the abrupt wall, whose mode volume is
larger.
```

6. **Boundary sentence (P4):** "These results concern the resonance wavelength. Whether they carry over to the quality factor is a separate question, which requires full simulations."

### VI. Full 3D disorder ensembles and realistic foundry budgets

**Opening:** "The better cavity depends on which error dominates."

1. **Position errors.** Topological cavity ahead in all 4 axial pairs (5.2×) and all 8 lateral pairs (7.5×).
   - First-order wavelength theory is silent on the lateral case, so this is a difference between *designs*, not evidence of topological protection.
   - One statistic: two-sided Wilcoxon *p* = 0.008. Disclose that four pairs were added to the original four.
   - Five of the eight pairs pass a stricter convergence cut. Those give 5.4–15.7×.
2. **Hole-size errors.** The conventional cavity wins all 4 pairs (2.1×). Its holes are twice as large, so the same nanometre error is a smaller fraction.
3. **Caveat.** At 10 nm, every topological layout in the axial and radius classes breaks the design rules. Only the lateral class is clean on both sides.
4. **Uniform bias.** The topological resonance shifts 2.2× more per nanometre. Neither cavity shows a sign of *Q* collapse, but these runs are not converged (drift 33–80%), and one topological run could not be resolved.
5. **Realistic errors.** Equal 2 nm errors: 3.5×10⁴ vs. 3.2×10⁴, topological ahead in 2 of 3 pairs. "Three pairs cannot distinguish the cavities." Both sit far below their ideal *Q*, so the conventional cavity's head start disappears.
6. **Map.** The model puts the break-even line at radius error ≈ 1.25 × placement error (95% interval 0.90–1.96). It was fitted at 10 nm and falls within 11–19% of the 2 nm runs **[derived]**.
7. **Yield.** Each web feels four independent errors, so 2 nm errors give a 4 nm web spread **[derived]**. A 10 nm margin over hundreds of webs is then too thin: 45% of layouts pass. The conventional margin is 80 nm, and every layout passes.

**Main-text ensemble table:**

| Error applied | Conv. *Q* | Topol. *Q* | Ratio (range) | Pairs won | Topol. layouts within rules |
|---|---|---|---|---|---|
| Axial, 10 nm | 3.1×10³ | 1.6×10⁴ | 5.2 (2.5–11) | 4/4 | 0/4 |
| Lateral, 10 nm | 7.7×10³ | 5.7×10⁴ | 7.5 (3.4–16) | 8/8 | 8/8 |
| Radius, 10 nm | 4.5×10³ | 2.1×10³ | 0.48 (0.22–0.86) | 0/4 | 0/4 |
| All equal, 2 nm* | 3.2×10⁴ | 3.5×10⁴ | 1.1 (0.97–1.2) | 2/3 | 2/3 |

*Wide-margin design. The other rows use the narrow-margin design. All conventional layouts satisfy the rules. The 2 nm row is *Q*_tot **[derived]**.

### VII. Practical design rules, outlook, and conclusion

```latex
\begin{table*}[t]
\caption{When to choose which cavity. Evidence is marked S (direct 3D
simulation), P (first-order theory), M (disorder-loss model), or
G (layout geometry).}
\label{tab:decision}
\begin{ruledtabular}
\begin{tabular}{lll}
If your priority or dominant error is\ldots & Choose & Because \\
\hline
Hole placement or stitching & Topological &
  Higher $Q$ in all 12 position-error pairs (S)\footnotemark[1] \\
Random hole size & Conventional &
  Higher $Q$ in all 4 pairs, about $2\times$ (S)\footnotemark[1] \\
Equal errors near \SI{2}{\nano\meter} & Either; conventional for yield &
  Similar $Q$ (S, 3 pairs); 45\% vs 100\% of layouts pass (G) \\
Absolute wavelength accuracy & Conventional &
  $2.2\times$ smaller shift under uniform size bias (S) \\
Small footprint or strong light--matter coupling & Conventional &
  At least $2\times$ shorter; smaller mode volume (S) \\
A single resonance in a wide band & Topological &
  No second mode found within \SI{\pm50}{\nano\meter} (S) \\
\SI{400}{\nano\meter} SiN with \SI{120}{\nano\meter} rules & Not SSH &
  Two holes and two webs do not fit in one period (G) \\
\end{tabular}
\end{ruledtabular}
\footnotetext[1]{At \SI{10}{\nano\meter} errors. Topological layouts broke the
design rules in the axial and radius classes.}
\end{table*}
```

**Outlook (one paragraph):** a larger 2 nm ensemble; longer ringdowns for the wide-margin design; a disorder ensemble for a *nontopological* cavity with comparable *Q*, which would test whether the *Q* advantage is topological; side-by-side fabrication with deliberate placement and etch splits. Rings get one sentence: "Closed rings, where coupling to a bus waveguide is central, will be treated separately."

**Conclusion (three sentences of substance, no list):**

```latex
Topology is not a general shield against fabrication error. In these cavities it
moves sensitivity from where the holes are to how large they are, and it demands
fine features that a standard silicon nitride process cannot provide. For
silicon nanobeams the useful question is therefore not whether a cavity is
topological, but which error the fabrication process makes most.
```

---

### Appendix A: Numerical convergence, energy-decay cross-checks, staircasing

- Solver settings, symmetry planes, monitor-bin limit (*Q*_ax > 10⁷ is a lower bound), and the untested assumption that the mirrored nominal *Q*₀ carries over to mirror-free runs.
- Definitions of window drift, resolvability ratio, and energy-decay fit.
- **Full nominal-run table** (current `tab:e3`). The caption says "complete", but these archived runs are missing:
  - SSH at 20, 30, and 50 periods
  - conventional 30-hole taper (1.18×10⁶, drift 29.7%)
  - conventional res-40 at *T* = 1500, where ringdown returned an unphysical 9.5×10⁸ with a negative half-window value
  - the abrupt-wall runs in Fig. 2(a)
- **Fix the caption claim** that every column follows the same pole. Stored energy is mode-blind. In the staircased SSH row the ringdown *Q* is 114 but the energy-decay *Q* is 3.27×10³.
- Keep visible:
  - short-window inflation (1.24×10⁶ → 7.6×10⁵)
  - 1% and 14% rerun and version sensitivity
  - the dip at res 38 in both cavities
  - SSH res-40 drift of 78.9%
  - conventional res-40 evidence (0.13% decay, *R*² = 0.75)
  - loss of the design mode on staircased grids until res 43
  - the four diverged runs

### Appendix B: Perturbation, ensemble, and statistical tables

- Full four-cavity sensitivity table (current `tab:sens3d`).
- Full ensemble table with both means, both tests, Holm corrections, drift counts, and negative half-window flags.
- **Per-pair lateral table:** the eight *Q*_tot pairs, marking which were in the original four.
- 2 nm table with *Q*_rad **and** *Q*_tot.
- Loss coefficients, *Q*₀ choices, bootstrap settings (10,000 draws, seed 2026), and intervals. State that the equal-error crossover is finite in only 90.2% of draws and its interval contains 2 nm.
- Mode-tracker rule as a three-step algorithm, with both affected cases: the rejected *Q* = 117 transient, and the SSH −5 nm run.
- Uniform-bias table. Add the undisclosed second probe value for the conventional +5 nm run: **1.14×10⁶ alongside 2.55×10⁶**.

### Appendix C: Geometry checks, software, accounting

- Full geometry table with exact values, hashes removed.
- Mirror-bias band sweep and polarization-clearance values.
- Versions, the accounting text from Section 1, and test counts.
- Lean 4, two sentences: it checks nominal layout rules and exact *Q*-channel arithmetic for the 111 completed runs. It does **not** verify the electromagnetic solver, disordered layouts, or mode tracking.

---

## 5. Tables and figures

### Tables

| Table | Location | Action |
|---|---|---|
| I. Three cavities at a glance | Main, Sec. II | Cut `tab:geometry` to narrow-margin, wide-margin, conventional. Columns: period, hole radius, min. web, holes, simulated length |
| II. What topology changes | Main, Sec. V | Cut `tab:sens3d` to 5 rows: mode volume, field contrast, axial, radius, uniform bias |
| III. Disorder outcomes | Main, Sec. VI | Table above |
| IV. When to choose which cavity | Main, Sec. VII | LaTeX above |
| Full `tab:geometry`, `tab:e3`, `tab:sens3d`, `tab:e4`, `tab:iso2`, loss coefficients | Appendices | Unabridged |
| `tab:e5` | Paper 2 | Move |

Label lengths "simulated length". 57.4, 72.7, and 28.2 µm include padding; the hole arrays are about 53.4, 68.7, and 24.2 µm **[derived]**.

### Figure 1, `make_fig1` (lines 85–219)

| Line | Change |
|---|---|
| 111 | → `"Topological cavity"` |
| 112 | → `"281 holes; blue: strong-field holes"` |
| 113 | → `"Conventional tapered cavity"` |
| 114 | → `"70 holes"` |
| 120 | → `"(a) Cavity layouts (to scale)"` |
| 155–172 | **Delete bend panel.** Save its code for Paper 2 |
| new (b) | Feature-budget bars, title `"(b) Why the nitride process fails"`. SiN: 4×120 = 480 nm against a 469–486 nm band. SOI: 4×60 = 240 nm against 381.5 nm |
| 204 | → `"SiN, 400 nm (0 of 40 fit)"` |
| 205, 206 | → `"SOI, first survey"`, `"SOI, refined survey"` |
| 207–209 | → `"Reference cell"`, `"Wide-margin mirror"`, `"Narrow-margin mirror"` |
| 207–209 data | Gaps mix two cell paddings. Use the consistent set **33.07, 39.66, 54.68** |
| 213, 214 | → `"minimum\nfeature"`; delete `"+10 nm"` |
| 217–219 | → `"Margin above minimum feature (nm)"`, `"Band gap (nm)"`, `"(c) Band gap vs. fabrication margin"` |

**Check:** the widest-web SiN cell should plot at −5.5 nm (hole-limited), not −0.8 nm (web-limited), if the axis is the minimum over all rules.

### Figure 2, `make_fig2` (lines 229–331): two panels remain

| Line | Change |
|---|---|
| 244 | Legend → `"Abrupt walls"` (one colour family), `"Narrow-margin"` |
| 248 | → `"Wide-margin (two points)"`; drop ξ |
| 250 | → `"radiation-limited above this line"` |
| 254, 284 | → `"Mirror periods per side"` |
| 255, 256 | → `"Mirror-leakage $Q$"`, `"(a) Mirror leakage"` |
| 265, 266 | → `"Radiation $Q$"`, `"Total $Q$"` |
| 273 | → `"Wide-margin (range, not converged)"` |
| 277 | Delete annotation. Show 60 periods at the long-window value; the short-window point goes to Fig. A1 |
| 280, 281 | → one direct label, `"conventional cavity, same grid"`; delete the numeric text |
| 286 | → `"(b) Radiation limit"` |
| 295–331 | **Move panel (c) to new Fig. A1** |

- The 50-period *Q*_rad (9.3×10⁵) also comes from a short window (drift 15%). Use an open marker.
- **Fig. A1 relabels:** 295 `"Conventional, smoothed"`; 297 `"Energy-decay fit"`; 300 `"Topological, smoothed"`; 303 `"not converged"`; 312 `"Conventional, staircased"`; 314 `"Topological, staircased (energy fit)"`; 316 `"lower bound only"`; 320 `"design mode returns"`; 324 delete; 329 `"Grid resolution (px/µm)"`; 331 `"Grid dependence"`.

### Figure 3, `make_fig3` (lines 341–422)

| Line | Change |
|---|---|
| 355, 356 | → `"Strong-field holes"`, `"Weak-field holes"` |
| 362 | Delete ξ from the legend; put it in the caption |
| 364 | → `"6.6 : 1"` |
| 370, 391 | → `"Sensitivity to hole radius (arb. scale)"` if normalized; otherwise keep units |
| 371 | → `"(a) Topological wall"` |
| 383, 384 | → `"Even holes"`, `"Odd holes"` |
| 385 | → `"0.97 : 1"` |
| 392 | → `"(b) Nontopological defect"` |
| 409, 410 | → `"Position error (axial)"`, `"Hole-size error"` |
| 414 | → `"3.3× less"`; add matching `"1.4× more"` over the radius bars |
| 421, 422 | → `"Wavelength shift per nm error (rms)"`, `"(c) What topology trades"` |
| ticks | `Graded wall`, `Abrupt wall`, `Nontopological`, `Conventional`; move mode volumes to Table II |

Use the same *y*-limits in (a) and (b); the comparison is the point.

### Figure 4, `make_fig4` (lines 432–541)

| Line | Change |
|---|---|
| 482–485 | → `"Topological"`, `"Topological, breaks design rules"`, delete the `×` entry, `"Conventional"` |
| 488 | Delete (Appendix A) |
| 489 | → `"5.2×"` |
| 490 | → `"7.5×"`; delete Wilcoxon text (currently a geometric 7.1×) |
| 491 | → `"0.48×"` |
| 492 | Delete `"No Q collapse"` and remove the bias column |
| 499, 500 | → `"Quality factor"`, `"(a) Same random errors, both cavities"` |
| new (b) | Shift vs. uniform hole-size bias: 3 conventional and 2 topological points, slopes −2.64 and −5.74 nm/nm. Title `"(b) Uniform hole-size bias"` |
| 520–541 | **Move to Fig. B1:** `"First-order theory"`, `"Full simulation"`, `"Uniform bias"` |

- Join each pair with a thin grey line so "same draw, both cavities" is visible.
- The topological −5 nm point has a reliable wavelength but an unresolved *Q*. Say so in the caption.

### Figure 5, `make_fig5` (lines 551–629)

| Line | Change |
|---|---|
| 581 | → `"95% interval"` |
| 582 | → `"equal errors"` |
| 586 | → `"direct simulation"` |
| 587 | Delete the numeric callout; values are in Table III |
| 596 | Drop the S-tags. Keep only `"placement-limited"` (2.5, 0.8) and `"hole-size-limited"` (0.5, 2.0) |
| 601, 602 | → `"Placement error (nm)"`, `"Hole-radius error (nm)"` |
| 603 | → `"(a) Which cavity has the higher $Q$?"`; write `"topological better"` and `"conventional better"` inside the regions |
| 619 | → `"Conventional"`, `"Narrow-margin"`, `"Wide-margin"` |
| 623, 624 | Delete both |
| 627–629 | → `"Error in position and radius (nm)"`, `"Layouts within design rules (%)"`, `"(b) Layout yield"` |

Caption must state that the map uses narrow-margin constants fitted at 10 nm, while the star is the wide-margin design at 2 nm.

### Figure 6, `make_fig6` (lines 639–727)

Move it with the saved bend panel to `make_ring_figures.py`. Remove the call and the `\includegraphics` from Paper 1.

---

## 6. Citation corrections

### `references.bib`

| Entry | Action |
|---|---|
| `mcgarvey2021phd` (118–125) | **Delete** |
| `hottekilburn2026phd` (67–74) | **Keep unchanged**; cite only for straight waveguides and CROW arrays |
| `hottekilburn2021msc` (76–83) | Keep in the file, **cite only in Paper 2**; `hottekilburn2024implementation` covers it here |
| `yu2021`, `lu2022highq`, `lu2024band`, `pimbi2025full`, `leykam2020topological` | Keep in the file; cite only in Paper 2. Uncited entries do not print |

### `main.tex`

| Line | Current problem | Action |
|---|---|---|
| 39 | All three theses cited under "photonic-crystal microring resonators" | Remove all three; keep the journal papers |
| 41 | Theses cited for "2D SSH ring proposals" | Replace the paragraph with the text below |
| 41 | "Explicitly leaving … design-rule compliance, side-by-side benchmarking … to future work" | Over-attributed. The thesis defers radiative loss, finite-device states, and fabrication disorder only |
| 405 | `mcgarvey2021phd` for wall-pair counting | Leaves with Section VI; in Paper 2 cite `hottekilburn2024implementation` |

```latex
Our work builds on studies of photonic-crystal rings and SSH structures by
McGarvey-Lechable, Hotte-Kilburn, and Bianucci. These progressed from slow-light
and Bloch--Floquet rings~\cite{mcgarveylechable2014maximizing,
mcgarveylechable2017slow,mcgarveylechable2018bloch} to an SSH ring
resonator~\cite{hottekilburn2024implementation}, reviewed in
Ref.~\cite{hottekilburn2025integrated}. For straight SSH waveguides,
Hotte-Kilburn showed that coupling beyond nearest neighbors reaches about 11\%
of the leading term when the lattice is made of holes, compared with about 2\%
for dielectric pillars~\cite{hottekilburn2026phd}. Holey nanobeams therefore
depart measurably from the ideal SSH chain. That work left radiative loss,
finite devices, and fabrication disorder open, and these are the questions we
take up here.
```

- Reuse the 11% result in Section V, paragraph 3, to motivate the finite 6.6:1 contrast.
- Ask Prof. Bianucci's permission before naming them in the acknowledgments.
- Dropping `mcgarvey2021phd` and restricting the 2026 thesis to waveguides meets their first comment in full.

---

## 7. Paper 2: contents of `paper/ring_paper_outline.md`

**Working title:** *Coupling Light into a Topological Photonic-Crystal Ring Resonator*

**Question:** Can a bus waveguide excite a domain-wall mode in a compact ring without destroying its localization or *Q*?

### Already available
- 45 bend-loss runs (SOI and SiN).
- Ring at *R* = 4.98 µm, 164 holes, 41 cells per domain, at two resolutions.
- Straight periodic references at *R* = 4.98 µm (two resolutions) and 8.01 µm.
- Best result: wide-pair wall *Q* = 8.62×10⁴ (drift 4.2%), 11.5× amplitude contrast.

### Known gaps to carry over openly
- The close-pair wall drifts 45%. The res-29 straight reference drifts 99% and 57%.
- **Do not quote the 4.6× curvature penalty** until the straight reference converges.
- The res-23 straight reference has half-window values only.
- The text counts three ring runs but Table V shows two. Identify the third.
- The ring uses ungraded mirrors.

### New simulations

| Step | Runs | Purpose |
|---|---|---|
| 1. Converge references | Straight res-29 cell and ring, window ≥ 3000, with energy decay | Defensible curvature penalty |
| 2. Graded ring | Both walls, *R* ≈ 5 µm | Can *Q* exceed 2×10⁵? |
| 3. Gap sweep | Straight bus beside a wall; about 6 gaps, 100–400 nm (≥ 60 nm rule) | Coupling *Q* vs. gap; find critical coupling |
| 4. Bus position | Beside wide-pair wall, close-pair wall, and midway | Selective excitation of one wall |
| 5. Bus back-action | Same runs: wavelength shift, amplitude contrast, added radiation | Does the bus disturb the wall? |
| 6. Phase matching | Bus width sweep, then one curved bus | Ring–bus index mismatch |
| 7. Transmission | Through-port spectra near critical coupling; optional drop port | What an experiment would measure |
| 8. Disorder | Paired errors in holes *and* gap | Robustness of the coupled device |

### Physics to foreground
- The mode is localized, so coupling should depend on *where* the bus sits, unlike in an ordinary ring. With a 15–16-cell decay length, moving from a wall to the opposite wall could change coupling by about two orders of magnitude **[derived estimate]**.
- Extract the coupling *Q* from 1/*Q*_loaded = 1/*Q*_intrinsic + 1/*Q*_bus, with the intrinsic value from the bus-free ring on the same grid.
- At *Q* ≈ 8.6×10⁴ the linewidth is about 18 pm **[derived]**. Extract *Q* from ringdown, not from the transmission grid.

**Gate:** do steps 1 and 3 first. If no gap reaches critical coupling with the contrast intact, that becomes the paper's result. Estimate the cost of each step with `--dry-run` against the $10 project cap before launching anything.

---

## 8. Data-integrity watchlist

| # | Trap | Rule |
|---|---|---|
| 1 | Ideal *Q* on different grids | Conventional: 1.33 or 1.52×10⁶ (res 29); ≳5×10⁶ (res 40, bound). Never state 7.5×10⁶ as converged |
| 2 | "> 10× *Q*/*V* advantage" | Mixes conventional res 40 with SSH res 29. Same-grid value is **2.7×** |
| 3 | Digest `dQ_half_pct` uses a different matching rule | Keep `main.tex`: **78.9%** (SSH res 40, digest 25.99), **14.1%** (wide-margin 70, digest 621.8), **66.4%** (staircased SSH, digest 257.9) |
| 4 | SSH −5 nm bias | Digest shows *Q* = 6.74×10⁵, but that is the fifth-amplitude pole. The dominant pole is −3.85×10⁶. Report **unresolved** |
| 5 | Conventional +5 nm bias | 2.55×10⁶ has a 1.14×10⁶ partner probe. Disclose both |
| 6 | Conventional −3 nm bias | Top half-window value is negative; the 80% drift is from a partner pole |
| 7 | *N* = 4 vs. *N* = 8 lateral values | Use 7.48 (harmonic), 7.11 (geometric). Digest 8.023 and *p* = 0.00424 are superseded |
| 8 | Two bootstrap blocks | Use `minkov_n8`: **1.25 [0.90, 1.96]**, **0.66 [0.41, 2.17] nm**. Not 1.276 or 0.627 |
| 9 | Crossover with res-40 *Q*₀ | 0.94 [0.58, 3.10] nm. Keep separate from row 8 |
| 10 | Harmonic vs. geometric means | Harmonic 5.2 / 7.5 / 0.48. Geometric 4.8 / 7.1 / 0.42 **[partly derived]**. Never mix |
| 11 | *Q*_rad vs. *Q*_tot at 2 nm | *Q*_rad: 3.55 vs. 3.22×10⁴ (1.10). *Q*_tot: 3.53 vs. 3.18×10⁴ (1.11) **[derived]** |
| 12 | Model vs. test design | Prediction (4.34 vs. 3.58×10⁴): narrow-margin, 70 periods. Test: wide-margin, **85** periods, whose nominal *Q* was never simulated |
| 13 | Wide-margin *Q*_rad at 90 periods | Always 0.81–1.45×10⁶ and "not converged". Its decay length (11.1 cells) is a **two-point** estimate |
| 14 | Bias slopes | Simulation: −2.64, −5.74 (2.17×). Theory: −2.86, −6.41 (2.24×). Mirror band: −5.06 |
| 15 | Conventional sensitivities | Use 0.7068 / 0.1198 (newer capture), not 0.7064 / 0.1196 |
| 16 | Energy-decay agreement | Same-run: 10–12% (SSH), 20% (conventional). The "9%" compares different runs |
| 17 | Fit windows | Staircased SSH 3.27×10³ is the last-half fit. The three-quarter fit gives 2.41×10³ |
| 18 | Gap values | 33.07 / 39.66 / 54.68 share one padding. 33.47 / 55.08 use a smaller one |
| 19 | Placement-limited 3.34× | Model output using res-29 *Q*₀, not a simulation. Mark "M" |
| 20 | Yield at 2 nm | 45% is Monte Carlo; 2/3 is three samples. The 55.5 nm web is a failure |
| 21 | Lateral-pair subset | Five of eight pairs pass the strict cut (5.4–15.7×). State the exclusion |
| 22 | SiN statement | "No SSH cell among 40 satisfies the rules", not "SiN cannot host nanobeams" |

---

## 9. Execution order (one commit each)

1. Branch; copy ring and bend material into `ring_paper_outline.md` and `make_ring_figures.py`.
2. Fix citations (Section 6) and compile.
3. Create Appendices A–C by **moving** tables verbatim. Change no numbers.
4. Add the missing convergence rows and the +5 nm partner value.
5. Commit a script for every **[derived]** value.
6. Rewrite Sections II and V first, then IV, VI, III, VII, I. Do the title and abstract last.
7. Update Figures 1–5 and create A1 and B1. Inspect each at print size.
8. Check every number against Section 8.
9. Run the jargon check. Text before `\appendix` should return nothing:

```bash
sed '/\\appendix/,$d' paper/main.tex | grep -nE \
 'E[1-5][bc]?\b|B2A|M7|CRN|epsF|detbias|Harminv|DRC|Holm|T_\{\\mathrm\{harm|Q_\{1/2\}|dU/dt|closure|Pareto|audit|m_\{?(5|10)\}?|a39fa233|0d390d86|mpb|texttt|397|ring\|'
```

**Acceptance test:** give Sections I–VII to a photonics colleague who has not seen the project. After one reading they should be able to answer:
- Why does SiN fail?
- What does topology improve, and what does it worsen?
- Which cavity would they build for their own process?
