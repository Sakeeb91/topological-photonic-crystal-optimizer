# Post-revision audit of `paper/main.tex`

**Verdict: B+. The story and structure are ready; the manuscript is not ready to push.** Fix five must-fix problems first (§0). None changes the thesis. All can be fixed in text, except the yield, which needs a quick rerun of its layout script.

**Scope:**
- I read only your five files and recomputed ratios, fits and means from the digest.
- I did not compile the LaTeX, open the figure PDFs or check the raw JSONs.
- "Not traceable" below means the number is in neither ground-truth file, not that it is wrong.
- Tables are numbered in compiled order: I–IV in the main text, V–X in the appendices.

---

## 0. Must fix before pushing

| # | Where | Problem |
|---|---|---|
| **M1** | L264, Table IV | **Wrong comparison basis.** The table compares topological with *conventional*, but "3.3× smaller axial shift" is relative to the *nontopological defect*. Against conventional it is **1.4×** (1.433). |
| **M2** | L160, L223 | **The explanation contradicts your own data.** The higher radius sensitivity relative to the conventional cavity is blamed on sublattice concentration. The numbers show the reverse (see below). |
| **M3** | L246, L266, Fig. 5(b) | **The 45% yield appears to belong to the wrong cavity.** It matches a 281-hole layout, not the 361-hole design in Table I or the 341-hole design in the 2 nm test. |
| **M4** | L303, App. A | **"Above" and "below" are swapped.** Harminv lies **11–13%** above the energy fit (topological) and **25%** above it (conventional), not 10–12% and 20%. L120 ("below") is correct. |
| **M5** | L182, L221–223 | **Unfavorable full-wave wavelength results appear only in the appendix.** The main text reports only the favorable axial spread. |

**M2 evidence.** The effective number of holes sharing the radius response is (uniform slope / rms)²:

| Cavity | Effective holes |
|---|---|
| Conventional | 16.4 |
| Graded topological | 30.5 |
| Abrupt topological | 43.7 |
| Nontopological defect | 67.2 |

- Against the nontopological defect, "half as many holes" holds (30.5 vs. 67.2).
- Against the conventional cavity, the topological mode averages over **more** holes. Its penalty comes from a 2.24× larger total response: 2.24 × √(16.4/30.5) = 1.64.

**M3 evidence.** I recomputed the pass rate at 2 nm from the Table X geometry, using web and diameter rules:

| Periods per side | Holes | Pass rate (analytic / 2,000-draw Monte Carlo) |
|---|---|---|
| 70 | 281 | 46% / 48% |
| 85 | 341 | **38% / 39%** |
| 90 | 361 | **36% / 35%** |

The same calculation gives 47% for the narrow-margin design at 1 nm, matching your 46%, so the method agrees with yours. Confirm the hole count in the yield script.

**M5 evidence, from Table VII:**
- **Lateral jitter:** the topological wavelength spread is **3.1× wider** (0.56 vs. 0.18 nm).
- **Radius jitter:** the topological spread is *smaller* (9.78 vs. 12.01 nm), opposite to the predicted 1.64×. With N = 4 this is probably sampling noise, but a referee will notice.
- **Axial jitter:** perturbation theory has essentially no correlation with full-wave shifts at 10 nm (r = 0.001 topological, 0.238 conventional). The abstract's "three times" is therefore a first-order result with no full-wave test.

---

## 1. Readability and narrative

**Grade: B+.** A referee can follow it in one sitting. The arc is clear: can it be made, what does topology change, which cavity wins. The closing paragraph is excellent. No `Harminv`, `DRC`, `CRN`, `QL` or `m_5` appears before `\appendix`.

**Where a referee will stumble**

| Line | Issue |
|---|---|
| L79 | "Its widest-gap web" should be its **narrowest** web; 140.5 nm is the minimum. |
| L123 | The heading credits "Adiabatic Grading", but L136 says its contribution was not isolated. |
| L136 | "We note explicitly that the stronger mirror accounts for the shorter tail" and "contributions were not isolated" contradict each other. |
| L143 | The heading promotes √2, but the abrupt wall gives 1.17. |
| L160 | "Silicon hole radius": the holes are air. |
| L245 | "Both orders of magnitude below" is overstated; the drop is about 20–40×. |
| L59 | Silica is 1.46 for one process and 1.444 for the other, with no explanation. |
| L160 vs. L225 | The uniform-bias slope is −6.41 in one place and −5.74 in the other. Say that one is first-order theory and the other full-wave. |

**Remaining internal phrasing:**
- L55: "consistent padded band-structure runs"
- L130: "short-window run", "settled long-window value"
- L221: "tighter ringdown-convergence cut"

**Overheated wording to tone down:** "Taming" (L123), "unmistakable" (L156), "erases that selectivity entirely" (L156), "depends squarely" (L196), "reverses cleanly" (L223).

**Density:** L120, L140, L221 and L225 each carry too many separate points. Split L140 at "The topological cavity holds…".

**Submission items:** there is no affiliation, no acknowledgments, and no Data Availability section (the link is buried in App. C). Ask Prof. Bianucci before naming him in the acknowledgments.

---

## 2. Prof. Bianucci scorecard

| # | Item | Result | Evidence |
|---|---|---|---|
| 1 | Citations | **Pass** | `mcgarvey2021phd` is absent from the text and `.bib`. Three published McGarvey-Lechable papers are cited. L41 describes the 2026 thesis as straight SSH waveguides plus flat-band arrays and cites the 2024 paper for the ring. |
| 2 | Clear story | **Pass** | Three questions at L45, answered in order, with a decisive ending at L279. |
| 3 | Readability | **Partial** | Acronyms are gone, but the issues in §1 remain. L79 and L160 would confuse a careful reader. |
| 4 | Abstract | **Pass** | About 187 words; headline numbers are 3×, 1.4× and 2 nm. It should say the 3× is first-order. |
| 5 | SiN spotlight | **Pass** | The abstract's third sentence, Eq. (1) and Fig. 1(b) explain it physically: 4F = 480 nm against a 469–486 nm period. |
| 6 | Ring split | **Pass, with a physics gap** | Paper 1 has no ring results, and the outline holds the data and bus simulations. The coupling target needs correcting (below). |

Confirm one sentence with Prof. Bianucci: L41 says the thesis "left radiative loss, finite devices, and fabrication disorder open." That is a negative claim about his own group's work.

**Outline gap: "critical coupling" is the wrong target.**
- A domain-wall mode is a *standing wave*, so it decays into both bus directions.
- At Q_bus = Q_i, on-resonance transmission is (Q_L/Q_i)² = **25%**, not zero. At most 50% of the power is dissipated in the cavity.
- Steps 3 and 7 and the decision gate should target this limit, or add a reflector or second port. Otherwise a normal result could be misread as a coupling failure.

The outline's ring and supercell wavelengths, Qs, contrasts and splittings match the digest. The bend-loss values and several drift figures are not traceable.

---

## 3. Numerical accuracy

### 3.1 Errors and mismatches

| Line | Manuscript | Ground truth | Action |
|---|---|---|---|
| L264 | 3.3× | 1.433× vs. conventional | Fix (M1) |
| L246, L266 | 45% | about 38% (341 holes) or 36% (361) | Rerun (M3) |
| L303 | 10–12% above; 20% above | 10.7–13.4%; 24.9–25.2% | Fix (M4) |
| L333 | m₅ res 40 drift **78.9%** | digest **26.0%** | Check raw JSON |
| L336 | m₁₀ N₇₀ drift **14.1%** | digest **621.8%** | Check raw JSON |
| L334 | staircased SSH drift **66.4%** | digest **257.9%** | Check raw JSON |
| L296 | 3.33 ps | 3.336 ps | Change to 3.34 |
| L366 | "32 initial" runs at 10 nm | 24 initial, 32 including added lateral runs | Clarify |
| L245 | "orders of magnitude" | about 21–42× | Reword |

The three drift mismatches may come from the re-matching rule at L296, with the digest using an older rule. The m₁₀ N₇₀ value matters most, because it is one of only two points behind the 11.1-cell decay length.

### 3.2 Checked and correct

- **Platform:** SiN period range, δ limits (−0.023 to 0.013), 531 nm light-line period, δ ≤ 0.10, both extreme cells, SOI δ ≈ 0.37, 141 nm headroom.
- **Geometry:** all webs and margins, 57.4 / 72.7 / 28.2 µm lengths, 2.0–2.6× length ratio.
- **Gaps:** 33.07, 39.66 and 54.68 nm; opposite-parity edges; −5.06 nm/nm slope. 33.07 is used consistently; 33.47 appears only as the 2 µm padding value.
- **Mirror scaling:** ξ = 9.60 cells, 8.03× per 10 cells, 11.13 cells, Q_ax/Q_rad ≈ 33 and 24, 0.47% N₆₀–N₇₀ agreement.
- **Table V:** all other digest-backed entries, including Q_tot vs. Q_rad and res 29 vs. res 40. The quoted energy-fit standard errors also reproduce.
- **Tables II and VI:** every digest-backed sensitivity, mode volume and share; Q/V ratio of 2.7×.
- **Tables III, VII and VIII:** harmonic and geometric means, ranges, wins, Wilcoxon and Holm values, 7.6× / 6.7× / 7.1× batch split, 8.25× strict subset.
- **Table IX:** all means, both Q bases, Q_ax ≥ 5.54×10⁶, model gaps of 19% and 11%.
- **Loss model:** coefficients, 1.25 [0.90, 1.96], 0.66 [0.41, 2.17], 0.94 [0.58, 3.10], and the 3.3× and 1.9× examples.
- **Bias runs:** −2.64 and −5.74 nm/nm, the SSH −5 nm secondary pole (+6.74×10⁵), the conventional +5 nm partner pole (1.14×10⁶).
- **Archive:** 215 + 8 + 6 + 115 = 344; 299 + 41 + 4 = 344; 344 + 51 + 2 = 397.

### 3.3 Not traceable to the two ground-truth files

- 1567 nm taper mode and its Q of 2.1×10⁵
- ξ_tail = 3.70 µm, abrupt-wall fits, and most abrupt-wall Qs
- Nontopological nominal Q of 2.00×10³
- All wavelength spreads, PT correlations and most disorder-run drift values, **including those I cite in M5**
- SOI survey counts, the 1 nm and 10 nm yields, and the unit-test and Lean counts

### 3.4 Table gaps

- **Table X** claims to list "all" designs but omits the abrupt wall (161 holes, 30.6 µm), the nontopological defect (161 holes, 30.7 µm) and the 85-period cavity used in the 2 nm test (341 holes, 68.9 µm simulated). The m₁₀ N₉₀ hole-array span (68.8 µm) is also missing.
- **Appendix labels** `m_5`, `m_{10}`, `B1`, `B2A`, `epsF`, `CRN`, `QL` and Step-A/B are never defined.

---

## 4. Physics framing and honesty

I don't have your P1–P10 list in the five files, so these follow the topics in your prompt.

| Topic | Status | Comment |
|---|---|---|
| Grading vs. mirror strength | **Partial** | The body is honest; the heading is not. Inverse-gap scaling is quoted where it works (9.56 vs. 9.60) but not where it misses (**13.2 predicted vs. 11.1** for the wide-margin mirror). |
| Matched lattice vs. mode volume | **Pass** | L154 and L158 separate them correctly. |
| √2 estimate | **Partial** | Properly hedged in the text, oversold in the heading. |
| Wavelength vs. Q | **Mostly pass** | L182 and L221 are good. The abstract's "Topology thus" follows Q results not shown to be topological. |
| 10 nm fit taken to 2 nm | **Partial** | L245 should say the fit used the *narrow*-margin cavity and the test used the *wide*-margin one. |
| Added lateral pairs | **Pass** | Disclosed with the batch split. Add the Holm-adjusted p = 0.031 beside 0.008. |
| SiN scope | **Pass** | L72 is exactly right. |
| Lean scope | **Pass** | L523 states what is not verified. |
| Ring gaps | **Pass** | Outline §1.3 forbids quoting the 4.6× penalty. |

**Other claims a referee would challenge**

1. **Grid dependence is understated (L140).**
   - "Rising consistently" hides the dip at 38 px/µm: topological Q falls 4.3× to 1.73×10⁵, and conventional falls to 5.27×10⁵.
   - The useful point is that the conventional cavity has the higher ideal Q at **all three** grids. Say that.

2. **"No band of the opposite symmetry" (L76) is stronger than the appendix.**
   - L496 reports only the nearest band *edge*. An opposite-symmetry band can still cross the gap at another wavevector.
   - Your lateral runs, which break the mirror symmetry, are suggestive: the conventional cavity loses up to **27%** of its power axially, against a negligible share when perfect.
   - That is consistent with leakage into an opposite-symmetry guided mode, but does not prove it.

3. **"Single resonance" (L140, L269) covers one symmetry only.** The nominal runs impose a Y-mirror (L294), so opposite-parity modes could not appear.

4. **The 11% coupling link (L156) is weak.** If radius sensitivity scales as field intensity, 6.6:1 means a weak-to-strong amplitude ratio near 0.39, not 0.11.

5. **"Stitching error" (L264) was not tested.** Stitching is a correlated block shift; you simulated independent jitter.

6. **"No sign of Q collapse in either cavity" (L225)** cannot cover the topological −5 nm case, whose Q was unresolved.

7. **Citation fit.**
   - L37 cites Asano for deterministic tapering of a beam, but that is a 2D-slab heterostructure cavity.
   - L39 credits laser and edge-state demonstrations with aiming to "blunt that loss".
   - `vakulenko2023adiabatic` is in the `.bib` but uncited, although it is the natural precedent for grading.

---

## 5. Micro-patches

### A. Required

**A1. L264 (M1, stitching)**
```latex
Independent hole-placement error & Topological & Higher $Q$ in all 12 position-error pairs (S)$^\dagger$; $1.4\times$ smaller axial shift (P) \\
```

**A2. L160, replace the last sentence (M2)**
```latex
The comparison with the conventional cavity has a different origin. There the topological mode averages over more holes, not fewer, but its response to a uniform radius change is $2.2\times$ larger ($-6.41$ vs.\ $-2.86\,\mathrm{nm/nm}$). The net result is $1.64\times$ greater sensitivity to absolute radius errors, although the topological cavity is slightly less sensitive per $1\%$ change in radius because its holes are only about half as wide (Appendix~\ref{app:stats}).
```

**A3. L223, replace from "consistent with" to the end of that sentence (M2)**
```latex
consistent with its larger holes, for which a fixed nanometer error is a smaller fractional change, and with its smaller first-order radius response (Table~\ref{tab:sens3d_short}).
```

**A4. L246, L266, Fig. 5(b) (M3).** Rerun the yield at 341 or 361 holes, then update all three places and state the hole count. If you keep 45%, label it "a 281-hole version of the wide-margin design".

**A5. L303 (M4)**
- `lies $10\text{--}12\%$ above` → `lies $11\text{--}13\%$ above`
- `lies $20\%$ above` → `lies $25\%$ above`

**A6. L182, replace the paragraph (M5)**
```latex
These are first-order results for the resonance wavelength alone. At \SI{10}{\nano\meter}, full-wave axial shifts are dominated by second-order terms and no longer follow the first-order prediction (Appendix~\ref{app:stats}); the threefold reduction is therefore a small-error estimate that we have not tested with a full-wave ensemble of the nontopological defect. Whether the same separation carries over to the quality factor requires the simulations below.
```

**A7. L221, after the sentence ending "$7.1\times$ overall)." (M5)**
```latex
The wavelength does not follow the same ordering: under lateral jitter the topological spread is wider (\SI{0.56}{\nano\meter} vs.\ \SI{0.18}{\nano\meter}), although both are small.
```

**A8. L223, before "Note an important" (M5)**
```latex
Four pairs are too few to test the predicted difference in wavelength spread; the sampled values are \SI{9.8}{\nano\meter} (topological) and \SI{12.0}{\nano\meter} (conventional).
```

**A9. L333, L334, L336.** Reconcile the three drift values with the raw JSONs.

### B. Strongly recommended

**B1. L79:** `Its widest-gap web is` → `Its narrowest silicon web is`

**B2. L123:** `\section{Shortening the Cavity with a Stronger, Graded Mirror}`

**B3. L136, replace the last sentence**
```latex
Inverse-gap scaling from the abrupt walls predicts $9.6$ cells for this mirror, matching the simulation, so the stronger mirror alone can account for the shorter tail. The same scaling overestimates the wide-margin decay length ($13.2$ vs.\ $11.1$ cells), and we did not simulate an abrupt wall at either larger dimerization, so the effect of grading is not isolated here.
```
Also cite `vakulenko2023adiabatic` where the ramp is introduced.

**B4. L140, replace the $Q_0$ parenthetical**
```latex
($Q_0\approx 1.3\text{--}1.5\times 10^6$ at \SI{34.5}{\nano\meter} spacing and $\gtrsim 5\times 10^6$ at \SI{25}{\nano\meter}). Convergence is not monotonic: both cavities dip at \SI{26.3}{\nano\meter} spacing, the topological one to $1.7\times 10^5$, but the conventional cavity has the higher ideal $Q$ on all three grids (Appendix~\ref{app:numerics})
```
Then start a new sentence for the Purcell ratio.

**B5. L76:** `no band of the opposite symmetry lies within` → `no band edge of the opposite symmetry lies within`

**B6. L143:** `\section{What Is Actually Topological? Position Protection versus Radius Sensitivity}`

**B7. L156, replace from "is consistent with" to the end of the sentence**
```latex
shows that the holey nanobeam departs from that ideal, as expected from the longer-range coupling reported for holey SSH waveguides~\cite{hottekilburn2026phd}, although we did not test that link quantitatively.
```

**B8. L225:** `in either cavity` → `in the cases we could resolve`

**B9. L245**
- `disorder clamps both orders of magnitude below their ideal $Q_0$` → `disorder holds both at least twenty times below their ideal $Q_0$`
- After "from \SI{10}{\nano\meter}", add `, which was fitted to the narrow-margin cavity`

**B10. L140 and L269:** after "secondary resonance" and "second mode", add `of the same lateral symmetry`

**B11. L221:** `$p=0.008$` → `$p=0.008$, or $0.031$ after Holm correction`

### C. Polish

- **C1. Abstract:** `do not fit within its minimum feature size` → `cannot be drawn at its minimum feature size`
- **C2. Abstract:** `it makes the resonance wavelength about` → `it makes the resonance wavelength, to first order, about`. With C1, the abstract stays under 190 words.
- **C3. L39:** `as a way to blunt that loss` → `as robust light traps and laser cavities`
- **C4. L37:** remove `asano2017photonic` from this group, or cite it separately for measured slab-cavity Q.
- **C5. L43:** `What has been missing is` → `To our knowledge, what has been missing is`
- **C6. L55:** delete `consistent padded band-structure runs; `
- **C7. L59:** add `(we use each process's nominal silica index)`, if that is the actual reason.
- **C8. L72:** cite `mccutcheon2008design` as a published single-hole nitride nanobeam cavity. It directly supports your scope caveat.
- **C9. L79:** check "shrinks linearly in radius" against the generator. The Quan–Lončar recipe tapers *filling fraction* quadratically.
- **C10. L296:** `\SI{3.33}{\pico\second}` → `\SI{3.34}{\pico\second}`
- **C11. L366:** `all 32 initial CRN realizations` → `all 32 stochastic runs`, if the figure includes the added lateral pairs.
- **C12. L294, new first sentence:**
```latex
In these appendices, SSH denotes the topological cavities, QL the conventional Quan--Lon\v{c}ar cavity, $m_5$ and $m_{10}$ the narrow- and wide-margin mirrors, Step-$A$ and Step-$B$ the abrupt wide-pair and close-pair walls, and CRN the common random numbers used to pair disorder draws.
```
- **C13. Table V:** remove the `B1`, `B2A`, `E3` and `E3c` labels.
- **C14. Table X:** add the three missing cavities and the m₁₀ span.
- **C15. Front and back matter:** add an affiliation, acknowledgments and a Data Availability statement.

### D. `ring_paper_outline.md`

- **D1. Step 3:** add "The wall mode is a standing wave, so at Q_bus = Q_i a single side-coupled bus gives T = 25%, not full extinction."
- **D2. Decision gate:** replace "achieves critical coupling" with "reaches Q_bus ≈ Q_i with the expected standing-wave transmission dip".

---

## Recommended order

1. Check the hole count in the yield script and the three drift values in the raw JSONs. These are the only items text edits cannot settle.
2. Apply A1–A8 and B1–B11, then recompile and check the Fig. 5(b) labels.
3. Commit and push. Section C can follow before you send it to Prof. Bianucci.

With A and B applied, I would rate this **A−** and recommend sending it out for review. The biggest scientific gap is already in your outlook: a disorder ensemble for the nontopological defect. Expect a referee to ask for it.
