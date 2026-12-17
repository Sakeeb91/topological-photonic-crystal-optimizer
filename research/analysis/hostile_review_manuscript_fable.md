# Reviewer #2 — Round 2 Report on `paper/main.tex`

**Files checked:** `paper/main.tex` (all 396 lines), `paper/references.bib` (all 43 cited keys resolved; 3 uncited entries), `research/analysis/paper_metrics.json`, `research/analysis/campaign_summary.json`, my Round 1 report, and raw JSONs where the two summaries disagreed or were silent (`a39fa233…`, `b45cd46a…`, `0d390d86…`, `bfe5c667…`, `31fac192…`, all 13 Table II source runs, all 32 E4 runs, E1 `si220|sub|w0.5` bend runs, `ssh_A/B/tanh` N20–N40). No LaTeX toolchain is present on this machine, so rendering defects below are identified from the source, not from `main.pdf`.

---

## 1. Updated Referee Decision

**Decision: Major Revision.** (Up from Reject-and-Resubmit.)

The reframing I demanded in Round 1 has largely happened: nominal $Q$ is no longer ranked, the Minkov map is labelled qualitative with CIs, the sublattice result is presented as a standing-wave fact, cd\_bias $Q$ is declared inconclusive, the ring $Q$ is a probe range, and Lean lives in Code Availability. That is the correct paper. It is not yet a *correct* paper: the manuscript contains one claim that the raw archive contradicts (core-cell parity clearance), one table column whose 13 entries match neither the raw JSONs nor `paper_metrics.json` (Table II `err`), a DRC statistic that is wrong by 9 nm, a Holm correction whose family was chosen after seeing which class was unresolvable, a half-window audit that is promised in the Table II caption and delivered nowhere, and several LaTeX constructs that will render as literal asterisks or garbage. Every item below is fixable from the existing 353-output archive without a single new FDTD run.

### Status of Round 1 objections

| # | Round 1 objection | Status | Residual |
|---|---|---|---|
| M1 | Resolution study failed; do not rank nominal $Q$ | **Partially resolved** | Ranking dropped (L176, L384). But Fig. 2(b) shades a $\pm2\times$ band while the text's own swing is $4.4\times$; Fig. 2(c) caption and L174 say "+4.4 nm" when the res-29→38 shift is +5.39 nm; "halves $\xi$" (L153, L384) overstates a 39 % reduction; Abstract/L384 still say "$Q_{\rm rad}\sim10^6$ scale" for $7.6\times10^5$ with a declared $\ge2\times$ systematic. |
| M2 | Harminv resolvability violated by every headline $Q$ | **Partially resolved** | $Q/(\pi fT)$ now in Table II and as a line in Fig. 4. Table IV reports only *max* $Q/(\pi fT)$ per class and **no** $\Delta Q_{1/2}$; the 11 runs with $\Delta Q_{1/2}\ge95\,\%$ or negative $Q_{\rm half}$ are invisible in the table that carries the paper's statistical claims. |
| M3 | E4: $N=4$, hard-coded picks, no multiplicity control, unconverged inputs | **Partially resolved** | Algorithmic tracker, per-seed ratios, sign tests: good. Holm uses $m=3$ chosen *after* cd\_bias proved unresolvable (L265, L274); with the pre-specified $m=4$ family, position\_x is no longer significant ($p_{\rm Holm}=0.056$). Minkov $C_i$ still mix $Q_0$ at $T_{\rm harm}=3000$ with $Q(\sigma)$ at $T_{\rm harm}=400$ without saying so in Sec. V. |
| M4 | Minkov crossover unsupported | **Mostly resolved** | Qualitative label, bootstrap CIs, "not verified below 10 nm": accepted. Residual: Fig. 5(a) below $\sigma\approx0.5$ nm is nothing but the nominal $Q_0$ ratio ($0.70\,[0.63,0.78]$ at $\sigma_{\rm iso}=0.25$ nm in `phase_grid`), i.e. the ranking Sec. IV refuses to make, re-entering through a figure. |
| M5 | Mode-selection failures; cd\_bias story | **Mostly resolved** | One cd\_bias story now. Residual: the "positive-bias resolved subset" (L302) is mislabelled and unmatched (see §2.6); the k1 $\Delta Q_{1/2}=6.8\,\%$ in L270 is not the value in `paper_metrics.json` (23.45 %). |
| M6 | Comparison not fair in four ways | **Partially resolved** | Design-effort asymmetry stated (L143); fractional normalization added (Table III). $V_{\rm eff}$ absent but honestly declared. Abstract still converts the normalization into a mechanism claim ("rather than intrinsic instability"). |
| M7 | 97 % "sublattice polarization" | **Resolved** | Linear 6.64:1 reported, standing-wave reading given, "topological" withheld. |
| M8 | Second-order blueshift over-interpreted | **Mostly resolved** | Demoted to candidate mechanisms. Residual: the hole-area term you list predicts $-6.0$ nm (SSH) vs $-1.4$ nm (QL), the *reverse* of the observed residuals ($-0.5$ vs $-5.7$ nm); the text presents it as "can contribute" without noting it fails. |
| M9 | E5 ring vs supercell at different res | **Resolved** | Range reported, curvature not attributed. Residual: Conclusion item 4 "concrete 3D foundry blueprint" for a res-23, $1.23\,$px/$r$ run. |
| M10 | Lean overclaim | **Resolved** | Residual phrasing "$0.000\times10^{-12}$" (L391). |
| M11 | Flux-bin contamination | **Resolved** | Disclosed at L73. |
| m3 | Mirror-cell parity never checked | **Regressed** | Mirror cell correctly flagged `null` (L141), but the *core-cell* parity claim in the same sentence is now factually wrong (§2.1). |

---

## 2. Remaining Numerical, Statistical, and Framing Flaws

### 2.1 Claims contradicted by the archive (must fix)

**(a) L141 — core-cell opposite-parity clearance is not in the data.**
Text: "verified clearance of opposite-parity (TE-odd/TM) bands (nearest opposite-parity band at 1321.2 nm) … (`other_parity_clear = true`)". Raw `E2/mpb_cell/a39fa2335d77508f5b1d.json` (the core cell) contains **no** `freqs_edge_other_parity`, `other_parity_in_gap`, or `other_parity_clear` field. The only parity check in the archive is `E3/mpb_cell/b45cd46a16ef58280515.json`, tag `parity_check`, geometry $a=207$, $b=153$, $r=43.2$ nm, $L=360$ nm, $\delta=0.15$ — **a different cell** (compare core $a=202.2$, $b=179.3$, $r=53.4$, $\delta=0.06$). Its nearest opposite-parity band is $1/0.76197\,\mu$m $=1312.4$ nm (`campaign_summary.E3.mpb_checks.parity_check.other_parity_band1_nm = 1312.395`), and its minimum is 1166.9 nm. The quoted 1321.2 nm matches neither. So: neither the core cell nor the mirror cell has been parity-checked; the statement must be rewritten as "parity clearance was checked on a nearby $\delta=0.15$, $r=43$ nm cell (nearest opposite-parity band 1312 nm) and not on either cell used in E3–E5."

**(b) Table II (L189–L202) — the entire `err` column is wrong.**
Every one of the 13 entries disagrees with `convergence.primary.err` in the raw JSON and with `paper_metrics.e3_diagnostics[*].err`:

| Row | Paper | Raw / `paper_metrics` |
|---|---|---|
| graded $N_{40}$ | 2.0e-8 | 3.33e-8 |
| graded $N_{50}$ | 2.3e-8 | 3.50e-8 |
| graded $N_{60}$ B1 | 1.4e-8 | 3.49e-8 |
| graded $N_{60}$ B2A | 1.0e-9 | 3.81e-9 |
| graded $N_{70}$ B2A | 8.8e-10 | 3.80e-9 |
| graded res 38 | 2.4e-8 | 3.89e-9 |
| graded res 40 | 2.5e-8 | 6.81e-10 |
| QL air $n_{20}$ | 2.3e-8 | 1.12e-9 |
| QL diel B1 | 4.1e-8 | 1.99e-8 |
| QL diel B2A $n_{20}$ | 1.2e-9 | 3.76e-10 |
| QL diel $n_{30}$ | 3.5e-9 | 2.35e-9 |
| QL res 38 | 2.2e-8 | 8.41e-9 |
| QL res 40 | 1.0e-8 | 1.72e-9 |

No consistent scale factor relates the two columns and `docs/EXPERIMENT_LOG.md` does not contain these values either. A column that is "accompanied by … fit error" for every $Q$ (caption, L182) and is wrong in 13/13 cells will be read as fabricated. Regenerate it from `paper_metrics.json`.

**(c) L267 — QL minimum web.** "All 16 QL perturbed geometries remained DRC-clean ($w_{\min}\ge114.7$ nm)". From `e4_algorithmic_audit.rows`: QL position\_x $w_{\min}=114.74, 113.70, 113.09, 122.29$; QL radius $117.98, 108.87, \mathbf{105.26}, 120.23$; min hole diameter 99.07 nm (radius k3). Correct bound: $w_{\min}\ge105.3$ nm, $d_{\min}\ge99.1$ nm.

**(d) L174 and Fig. 2(c) caption (L153) — SSH wavelength swing.** 1542.11 → 1547.50 is **+5.39 nm**, not +4.4 nm; +4.38 nm is res 29→40 only. "up to 4.4 nm (SSH)" is wrong; "up to 5.4 nm" is right. (QL "2.8 nm" is correct: 2.75 nm.)

**(e) L43 — inventory does not partition 353.** `inventory.breakdown`: `mpb_cell` 206 (200 E2 + 1 E0 + 4 E3 + 1 E5), `bend_q` 45 (44 E1 + 1 E0), `sens3d` 2, `supercell3d` 2, `ring3d` 1, `nanobeam3d` 87 (= 83 valid + 4 diverged), `ql_recipe` 7 (MPB, per L143), `ql_period` 1, `_failed` 2. The paper's "103 3D nanobeam FDTD runs" therefore counts 7 MPB recipe runs, 1 MPB period scan, 2 failed jobs, 4 E3 MPB cell checks, the E0 MPB cell and the E0 bend as "3D nanobeam FDTD"; "4 ring/supercell solves" includes 1 MPB cell; "63 completed on high-memory CPU nodes" contains only 51 `nanobeam3d` runs. Also `colab_unique_keys = 63` but `by_archive` sums to 64 (one duplicated key): state which.

### 2.2 Number mismatches against `paper_metrics.json` (rounding/sign level)

| Location | Paper | JSON | Note |
|---|---|---|---|
| Table III L242, L231, L385 | $r_{\rm eff}$(QL) = 104.5 nm | `r_eff_nm = 104.66` | rounds to 104.7; ratio 0.511 → 0.510 |
| Table III L248 | 0.7386 nm per 1 % $r$ | `0.7393` | derived from the wrong $r_{\rm eff}$ |
| Table III L247, L229 | 0.1594 / 0.159 | `0.1595` | |
| L301 | "9.5–12.7 % of QL's $r$" | $10/79.76=12.5\,\%$ | |
| Table II L194 | $Q/(\pi fT)=56.9$ | `56.66` → 56.7 | |
| Table II L197 | QL air $2.81\,$px/$r_{\min}$, $13.4\,$px/$L$ | `2.313`, `10.183` | here the JSON is wrong: `export_paper_metrics.py` L261 hard-codes `rmin_map`/`period_map` per design and applies the *dielectric* geometry to the air variant. Fix the exporter and state the air-mode $L$, $r_{\min}$ in the table. |
| L270 | SSH position\_x k1 $\Delta Q_{1/2}=6.8\,\%$ | `dQ_half_pct = 23.45` | paper uses `modes_half[0]` (amp 8.39, $Q=12{,}445$); exporter's nearest-frequency rule picks `modes_half[1]` (amp 0.92, $Q=14{,}392$). Pick one rule, state it, make the two agree. |
| L324 vs `minkov_crossover_bootstrap` | $Q_0$ "consistent" | `Q0_ssh = 742254`, `Q0_ql = 1330804` in `paper_metrics`; `742287`, `1331497` in `campaign_summary` | 0.05 % internal drift between the two JSONs; harmless but say which is canonical. |
| L328 | 46.4 % at 1.0 nm | `46.35` | borderline rounding; write 46.3 % or 46 %. |

### 2.3 Statistical slips

**(a) Holm family (L265, L281–L288, L300–L301).** You pre-specified four disorder classes (L263) and tested $Q$ in all four. Dropping cd\_bias *after* observing it was unresolvable and then correcting over $m=3$ is a data-dependent family. With $m=4$: offset\_y $p_{\rm Holm}=0.017$, **position\_x $=0.056$**, radius $=0.162$. With the eight tests implied by Round 1 (4 classes × {$Q$, $\sigma_\lambda$}), position\_x is 0.13. The headline "8/8" is unaffected, but "$p_{\rm Holm}=0.0375$" is not a defensible number. Report $m=4$ (and say cd\_bias contributes a null) or drop Holm and keep the exact sign test only.

**(b) Half-window failures are hidden in Table IV.** From `e4_algorithmic_audit.rows` (tracked mode): negative or null $Q_{\rm half}$ / $\Delta Q_{1/2}\ge95\,\%$ in **11 of 29 "resolved" runs** — QL offset\_y k0, k2, k3 (215 / 123 / 125 %); QL radius k0, k2, k3 (308 / 420 / null); QL cd\_bias k0, k1, k2 (103 / 107 / 95 %); SSH offset\_y k3 (337 %); SSH cd\_bias k3 (104 %). Only **17/32** runs have $\Delta Q_{1/2}<30\,\%$. Consequences the text does not state:
- offset\_y: three of the four QL members have *negative* $Q_{\rm half}$. The $p=0.0042$ $t$-test and the "8.02×" harmonic ratio rest on one clean pair (k1, ratio 15.7). L300 blames only "the elevated $Q/(\pi fT)$ on the SSH branch"; the QL branch is worse by this criterion.
- radius: one clean pair (k1, ratio 0.254).
- position\_x: all four pairs clean — this is the only class where the comparison is on equal footing, and it should be said so.
- Your own tracker rule (L83, step 2) flags negative $Q$ only on the *full* window; a run whose half-window pole is negative passes as "resolved". The "29/32 cleanly resolves" (L270) is therefore a full-window-only statement.

**(c) L302 — "positive-bias resolved subset" is neither.** CRN gives matched $\delta b$ per seed: k0 $\approx-5.4$ nm, k1 $\approx-8.1$ nm, k2 $\approx+6.2$ nm, k3 $\approx-0.3$ nm (from `pt_dlam_nm` / $\partial\lambda/\partial b$). The set "SSH 467k, 705k vs QL 62k–179k" pools SSH k2 (positive bias, $\Delta Q_{1/2}=38.5\,\%$) and k3 (negative bias, $\Delta Q_{1/2}=104\,\%$, $Q_{\rm half}=-2.76\times10^4$) against QL k0, k1 (negative bias, both $Q_{\rm half}<0$) and k2 (positive). The only pair resolved on both sides is **k2: SSH $4.67\times10^5$ vs QL $1.79\times10^5$**, with QL at $\Delta Q_{1/2}=95\,\%$. Say exactly that, or say nothing.

**(d) L303 — the hole-area mechanism contradicts the data it is offered for.** $\sigma_r^2/(2r_{\rm eff})\cdot\partial\lambda/\partial b$ predicts $-6.0$ nm (SSH) and $-1.4$ nm (QL); observed residuals are $-0.5$ nm (SSH) and $-5.7$ nm (QL). The mechanism's ordering is inverted. Either state that explicitly ("the area term cannot explain the QL residual and over-predicts the SSH one") or remove it.

**(e) L326 and Fig. 5(a) — sub-crossover region is the unranked $Q_0$ ratio.** `phase_grid[0]` ($\sigma_{\rm pos}=\sigma_r=0.25$ nm): $Q_{\rm SSH}/Q_{\rm QL}=0.70\,[0.63,0.78]$, $P(\text{SSH wins})=0$. That interval excludes unity purely because $Q_0^{\rm QL}/Q_0^{\rm SSH}=1.79$ at a single grid — the number L176 says you will not rank on. The caption must state that for $\sigma\lesssim0.5$ nm the map reduces to the nominal single-grid $Q_0$ ratio and carries the same $\ge2\times$ systematic. S4 "$\sim3.4\times$" and S6 "$\sim1.9\times$" (L326) quoted to two figures from a $\sigma=10$ nm fit are also too precise; give the bootstrap intervals ($[2.3,4.9]$ and $[1.26,3.26]$).

**(f) L324 — $T_{\rm harm}$ mixing not disclosed in Sec. V.** $Q_0$ from $T_{\rm harm}=3000$, $Q(\sigma)$ from $T_{\rm harm}=400$; Round 1 M3 bullet 5 stands. One sentence.

**(g) L263–L268 limitation 3 vs L324.** The SSH $C_x$ and $C_r$ are fitted on geometries with webs of 10–38 nm (below one Yee pixel) and hole diameters 46–51 nm. Sec. V never says that two of the three SSH Minkov coefficients come from sub-pixel, DRC-violating layouts.

### 2.4 Framing overreach still present

| Line | Wording | Problem |
|---|---|---|
| L27 (Abstract) | "radiation-limited at the $Q_{\rm rad}\sim10^6$ scale" | $7.64\times10^5$ with a declared $\ge2\times$ systematic is "$\sim10^{5.9}$"; write "$Q_{\rm rad}\approx8\times10^5$ at res 29 (single-grid; $\ge2\times$ discretization uncertainty)". Same at L384. |
| L27 | "maintaining strictly single-mode operation" | "Single-mode" here means no secondary Harminv pole with amp $>0.25$ within $\pm50$ nm (Round 1 m10); and the relevant gap for the $\delta=0$ core is 33.5 nm, not the "entire 55 nm mirror gap" (L178). Replace "strictly single-mode" with "no secondary Harminv resonance within the source bandwidth". |
| L27 | "reveals a sharp, disorder-class-dependent split" | With $p_{\rm Holm}(m=4)=0.056$, 0.162 and one clean offset\_y pair, "sharp" → "consistent". |
| L27 | "driven primarily by the smaller SSH hole radius rather than intrinsic instability" | The normalization is a *choice of units* applied to first-order $\delta\lambda$ only; the FDTD $Q$ penalty (2.08×) was never normalized. "rather than intrinsic instability" is a mechanism claim you have not tested; say "is consistent with the ≈2× larger fractional perturbation of the smaller SSH holes". |
| L27, L48, L386 | "two spectrally isolated domain-wall resonances" | The res-23 ring also returns poles at 1505.9 nm ($Q=5.9\times10^4$), 1508.4 nm ($6.2\times10^4$) and 1523.1/1523.2 nm (`e5_ring_modes.top_modes`). "Isolated" is true only inside the 33.5 nm core gap; say so. |
| L153, L384 | "halves $\xi$" | $9.60/15.4$–$16.0=0.60$–$0.62$. "reduces by $\approx40\,\%$". L166 "nearly in half" is also generous. |
| L178 | "pronounced higher-order taper mode … with additional modes at 1558.7 and 1571.1 nm in $n_{\rm taper}=30$" | The 1558.65 nm pole has $Q=-1.14\times10^6$ (`b2a_ql_diel_n30.secondary_modes`): it is an unresolved sign-flip, not a mode. Cite only 1571.1 nm. |
| L143 | "an unshifted offset landed at 1561.9 nm with $Q_{\rm rad}=3.52\times10^5$" | That is a $T_{\rm harm}=1000$ number set beside a $T_{\rm harm}=3000$ number; say "($T_{\rm harm}=1000$)". |
| L115 vs L27/L383 | "negligible … for $R\ge3\,\mu$m" vs "down to $R=2\,\mu$m" | Pick one; $Q_{\rm bend}=6.4\times10^6$ at 2 µm supports "down to 2 µm" for $w=0.5$ µm only ($9.6\times10^5$ at $w=0.45$). |
| L122 | "small holes ($r\approx36$ nm)" | Only the `sub|w0.5` best cell has $r=35.6$ nm; the other stack bests are 40.9, 41.7, 50.8 nm. Write "$r=36$–$51$ nm". |
| L328 | "reducing $\delta_{\rm mirror}$ slightly" | $w_{\min}=70$ nm at fixed $r=53.41$, $L=381.49$ gives $\delta_{\rm mirror}=0.073$, a 26 % reduction; with gap roughly $\propto\delta$ (33.5 nm at 0.060, 55.1 nm at 0.0992) the mirror gap falls to $\approx40$ nm and $\xi$ lengthens to $\approx13$ cells. Not "slightly"; and this cost *is* estimable from existing E2b/E3 data (see §3). |
| L386 | "a concrete 3D foundry blueprint" | For a res-23, $1.23$ px/$r$, unconverged, probe-dependent $Q$ run with a $5\times$ unexplained drop. "a first full-3D demonstration". |
| L62 | "exploit $Y$-odd mirror symmetry" then "position\_x and radius drop $X$-symmetry" | Nominal runs are described with $Y$ symmetry only; if an $X$ mirror was also used nominally, say so (it changes the nominal-vs-disordered numerical footing); if not, delete the $X$ clause. Also explain that "$Y$-odd with $E_y$ even" is MEEP's vector-phase convention or readers will flag it as a contradiction. |
| L371 | "res $\ge46$ on SSH" for $\ge2.5$ px/$r_{\min}$ | $46\times0.0534=2.46$; write res $\ge47$. |

### 2.5 LaTeX / typographic / citation defects

1. **Markdown bold inside LaTeX** at L174 (`**did not achieve formal grid convergence**`), L176 (`**we explicitly refrain …**`), L229 (twice), L324 (`**not verified below …**`), L362 (`**we do not attribute …**`). These render as literal `**…**`. Use `\emph{}`.
2. **L178 `\SI{1558.7} and \SI{1571.1}{\nano\meter}`** — first `\SI` is missing its unit argument; siunitx will swallow `a` of "and" as the unit (or error). Write `\SIlist{1558.7;1571.1}{\nano\meter}` (after deleting 1558.7 per §2.4).
3. **Undeclared unit `px`** in `\SI{48}{px/\micro\meter}` (L60), `\SI{60}{px/\micro\meter}` (L60), `\SI{1.55}{px}` (L176). siunitx v3 rejects mixed literal/macro units. Add `\DeclareSIUnit{\px}{px}` and use `\si{\px\per\micro\meter}`.
4. **Table II caption promises a `Q_{1/2}` column (L182) that the table does not contain.** Either add the column (values are in `e3_diagnostics[*].Q_half`) or fix the caption. Round 1 guardrail 1 asked for $Q_{\rm half}$, $Q_{\rm full}$, `dQ_half`, `Q/(πfT)`, `err`, `amp`, flux bin: `amp` and flux bin are also absent.
5. **Table IV has no $\Delta Q_{1/2}$ column** (Round 1 guardrail 5: "mark every run with $Q/(\pi fT)>10$ or $\Delta Q_{1/2}>30\,\%$"). The "Ratio" column is split across the QL/SSH rows ("5.90, 2.46," / "11.17, 3.23") and will read as two different quantities.
6. **Hyphen-minus for negative numbers** in Table III ("-2.8640", "-6.4101") and Table IV ("-6.67", "-0.21", "-10.02", "-0.72"): use `$-$` or `S` columns.
7. **`\texttt{}` identifiers in prose** throughout (`ssh\_graded`, `quan\_loncar`, `position\_x`, `offset\_y`, `e3\_go = false`, `eps\_averaging = True`, `w = 0.50 um`, `fab\_ok = True`, `sens3d`, `[1523.8, 1557.2] nm`, `1542.11 -> 1547.50 -> 1546.49 nm`). PRApplied/OE copy-editors will strike these. Define symbols once (graded SSH, QL, $\delta x$, $\delta y$, $\delta r$, $\delta b$) and keep code names only in the Code Availability section and in table row labels if unavoidable.
8. **L301 `Section~\ref{sec:e4}A`** — label the subsection and `\ref` it.
9. **Fig. 1(c) caption** uses `$60\,\text{nm}$` while everything else uses `\SI{}`; **L360** `\SI{3.20}{}--\SI{3.25}{\nano\meter}` should be `\SIrange{3.20}{3.25}{\nano\meter}`.
10. **L391** "$0.000\times10^{-12}$ maximum relative error" is meaningless notation; write "exactly zero (exact rational arithmetic)".
11. **Citations.** (i) L37 cites `asano2017photonic` (a 2D-slab heterostructure, $Q>11\times10^6$) as an example of *1D nanobeam* deterministic tapering: wrong scope; cite it for "ultrahigh-$Q$ photonic-crystal nanocavities" generally or drop. (ii) L46 `vakulenko2023adiabatic` is a 2D spin-Hall adiabatic interface paper; phrase as "by analogy with adiabatic interfaces in 2D topological photonic crystals". (iii) `scherrer2024singlemode`, `leykam2025limitations`, `granchi2026improved`, `pimbi2025full` lack volume/pages/article numbers; `hottekilburn2026phd` and `hottekilburn2021msc` rely on Spectrum eprint URLs — verify these resolve. (iv) `asano2006analysis`, `minkov2014automated`, `portalupi2011deliberate` are in the `.bib` but uncited (harmless; delete or cite).
12. **Author email** `shafkat.rahman@concordia.ca` and the Concordia affiliation must be current and institutionally valid at submission; a non-resolving corresponding-author address is a desk-reject trigger.

---

## 3. Exact Patch List for Final Revision

All patches use only the archived 353 outputs, `paper_metrics.json`, and `campaign_summary.json`.

**P1 — L141 (parity).** Replace from "and verified clearance of opposite-parity" to the end of the sentence with: "Opposite-parity (TE-odd/TM) band clearance was checked only on a nearby $\delta=0.15$, $r=43.2$ nm, $L=360$ nm cell (nearest opposite-parity band at \SI{1312.4}{\nano\meter}, `b45cd46a`), not on the $\delta=0.060$ core cell or the $\delta_{\rm mirror}=0.0992$ cell used in E3–E5." Delete "(\texttt{other\_parity\_clear = true})". Update Limitation 3 (L373) to "checking opposite-parity band clearance on both the core and mirror cells".

**P2 — Table II (L189–L202).** Regenerate the `err` column from `paper_metrics.e3_diagnostics[*].err` (values in §2.1b). Add a `$Q_{1/2}$` column from `e3_diagnostics[*].Q_half` (e.g. $N_{70}$: $6.88\times10^5$; QL B2A: $1.28\times10^6$; QL res 40: $-9.33\times10^5$) and an `amp` column, or delete those words from the caption. Fix L194 to 56.7. For the QL-air row, fix `export_paper_metrics.py` L261 to read $L$ and $r_{\min}$ from the run's own geometry (the air variant), rerun, and take `px/r_min`, `px/L` from the regenerated JSON.

**P3 — Table IV (L279–L295).** Add a per-seed $\Delta Q_{1/2}$ column (tracked mode): QL position\_x 6.7/4.0/6.2/9.4; SSH position\_x 23.6/6.8 or 23.4/1.6/5.9; QL offset\_y **215**/5.9/**123**/**125**; SSH offset\_y 5.4/4.4/15.3/**337**; QL radius **308**/14.4/**420**/—; SSH radius 29.5/0.5/22.4/1.2; QL cd\_bias **103**/**107**/**95**/—; SSH cd\_bias —/—/38.5/**104**. Mark bold cells with $\ddagger$ "negative or absent $Q_{\rm half}$". Put the ratio strings on one row. Change the `$p_t$ ($p_{\rm Holm}$)` column to the $m=4$ values: position\_x 0.0187 (0.056), offset\_y 0.0042 (0.017), radius 0.081 (0.162).

**P4 — L265, L274, L300–L301 (Holm).** Replace "Holm–Bonferroni adjusted across the three resolved $Q$ classes" with "Holm–Bonferroni adjusted across the four pre-specified $Q$ classes (cd\_bias contributing an untestable null)". Update L300: "$p_{\rm Holm}=0.056$" (position\_x), "$p_{\rm Holm}=0.017$" (offset\_y); L301: "$p_{\rm Holm}=0.16$". Add after the offset\_y sentence in L300: "Three of the four QL offset\_y realizations return negative half-window $Q$ (Table IV), so only seed $k=1$ (ratio 15.7) is a fully resolved pair; position\_x is the only class in which all four pairs satisfy $\Delta Q_{1/2}<30\,\%$."

**P5 — L302 (cd\_bias subset).** Replace "the positive-bias resolved subset (\texttt{SSH}: 467k, 705k vs.\ \texttt{QL}: 62k--179k) does not indicate a QL $Q$ advantage" with: "the single seed resolved on both sides ($k=2$, $\delta b\approx+6.2$ nm: SSH $4.7\times10^5$ at $\Delta Q_{1/2}=39\,\%$ vs QL $1.8\times10^5$ at $\Delta Q_{1/2}=95\,\%$) does not indicate a QL $Q$ advantage."

**P6 — L303 (area mechanism).** Append: "…predicts $-1.37$ nm for QL and $-6.00$ nm for SSH, i.e. the reverse ordering of the observed residuals, so the area term alone cannot account for either"; keep level repulsion as the surviving candidate.

**P7 — L267.** "$w_{\min}\ge\SI{114.7}{\nano\meter}$" → "$w_{\min}\ge\SI{105.3}{\nano\meter}$, hole diameter $\ge\SI{99.1}{\nano\meter}$".

**P8 — L174, L153.** "+\SI{4.4}{\nano\meter}" → "+\SI{5.4}{\nano\meter} (res 29→38) and +\SI{4.4}{\nano\meter} (res 29→40)"; caption: "wavelengths shift by up to \SI{5.4}{\nano\meter} (SSH)". In `make_figures.py` L254 and the Fig. 2(b) caption, change the shaded band from "$\pm2\times$" to "$\div4.4$ / $\times1$" (the observed asymmetric swing) or state "$\pm2\times$ (indicative; observed dip $4.4\times$)".

**P9 — L43.** Replace the parenthetical with the true partition: "(206 MPB unit-cell solves, 45 cylindrical bend solves, 7 MPB QL-recipe solves and 1 period scan, 2 3D perturbation-theory field captures, 2 periodic supercells and 1 curved ring, 87 3D nanobeam FDTD runs of which 83 completed and 4 diverged, and 2 failed jobs; 63 unique runs executed on high-memory CPU nodes)". Verify the duplicated Colab key and state 63 or 64 consistently with L391's "83 valid `nanobeam3d`".

**P10 — Table III, L231, L385.** $104.5\to104.7$; ratio $0.511\to0.510$; $0.7386\to0.7393$; $0.1594\to0.1595$; L229 "$0.159$" → "$0.160$". L301 "$12.7\,\%$" → "$12.5\,\%$".

**P11 — L270 / `export_paper_metrics.py`.** Decide the half-window matching rule (highest-amplitude pole within 1.5 nm is physically right here), implement it in `_select…` (currently nearest-frequency), regenerate `paper_metrics.json`, and make L270 and the audit agree (6.8 %). State the rule in Sec. II.B.

**P12 — L326 and Fig. 5(a) caption.** Add: "For $\sigma_{\rm pos},\sigma_r\lesssim\SI{0.5}{\nano\meter}$ the map reduces to the nominal single-grid ratio $Q_0^{\rm QL}/Q_0^{\rm SSH}=1.79$, which carries the $\ge2\times$ discretization uncertainty of Sec.~III and is not a ranking." Replace "$\sim3.4\times$" with "$3.4\times$ [2.3, 4.9]" and "$\sim1.9\times$" with "$1.9\times$ [1.3, 3.3]". Add one sentence at L324: "$Q_0$ is taken at $T_{\rm harm}=3000$ while $Q(\sigma)$ is at $T_{\rm harm}=400$; the $C_i$ for SSH position\_x and radius are fitted on DRC-violating, sub-pixel-web layouts (Sec.~IV.B)."

**P13 — L328 (10 nm margin).** Replace "reducing $\delta_{\rm mirror}$ slightly" with "$\delta_{\rm mirror}=0.073$; interpolating the E2b gap–$\delta$ relation (33.5 nm at 0.060, 55.1 nm at 0.099) predicts a $\approx\SI{40}{\nano\meter}$ mirror gap and, with $\xi\propto1/\Delta\lambda_{\rm gap}$, $\xi\approx13$ cells, i.e. $N_{\rm side}\approx95$ for the same $Q_{\rm ax}/Q_{\rm rad}$". Keep the "not simulated in 3D" caveat.

**P14 — Abstract L27 and Conclusion L383–L386.** (i) "$Q_{\rm rad}\sim10^6$ scale" → "$Q_{\rm rad}\approx8\times10^5$ at res 29 (single-grid, $\ge2\times$ discretization uncertainty)". (ii) "strictly single-mode operation" → "no secondary resonance within the source bandwidth". (iii) "a sharp, disorder-class-dependent split" → "a consistent, disorder-class-dependent split". (iv) "driven primarily by the smaller SSH hole radius rather than intrinsic instability" → "consistent with the $\approx2\times$ larger fractional perturbation of the smaller SSH holes". (v) "two spectrally isolated domain-wall resonances" → "two domain-wall resonances, isolated within the 33.5 nm core gap,". (vi) L384 "halves" → "reduces by $\approx40\,\%$"; L153 likewise; L166 "nearly in half" → "by 38–40 %". (vii) L386 "providing a concrete 3D foundry blueprint" → "providing a first full-3D, foundry-rule-compliant demonstration (single resolution, res 23)". (viii) L385: append "(exact sign test $p=0.125$ per class; $p_{\rm Holm}=0.056$ and $0.017$)".

**P15 — L178.** Delete "1558.7 and" (unresolved negative-$Q$ pole); change "strictly single-mode across its entire \SI{55}{\nano\meter} mirror gap" to "exhibits no secondary Harminv resonance (amplitude $>0.25$) within the $\pm\SI{50}{\nano\meter}$ source bandwidth". Fix the `\SI` syntax per §2.5(2).

**P16 — L143, L115, L122, L371, L62.** Add "($T_{\rm harm}=1000$)" after "$Q_{\rm rad}=3.52\times10^5$"; harmonize "down to 2 µm (for $w=\SI{0.5}{\micro\meter}$)" across L27/L115/L383; "$r\approx\SI{36}{\nano\meter}$" → "$r=36$–$\SI{51}{\nano\meter}$"; "res $\ge46$" → "res $\ge47$"; resolve the $X$-symmetry sentence and add "(MEEP vector-phase convention)".

**P17 — Global LaTeX.** Replace all six `**…**` with `\emph{…}`; `\DeclareSIUnit{\px}{px}` in the preamble and convert the three `px` uses; `\SIrange` at L360; `$-$` or `S` columns for negatives in Tables III–IV; one-row ratio strings in Table IV; subsection label for "Section IV A"; `\SI` in the Fig. 1(c) caption; "$0.000\times10^{-12}$" → "exactly zero"; purge `\texttt{}` from running prose (keep in table row labels and Code Availability only).

**P18 — `references.bib`.** Re-scope `asano2017photonic` and `vakulenko2023adiabatic` as in §2.5(11); complete volume/pages for the four incomplete entries; confirm both Spectrum URLs resolve; delete the three uncited entries or cite them.

**P19 — Table IV footnote $\dagger$ and L294.** "resolved subset does not favor QL" → "the one both-resolved pair ($k=2$) does not favor QL".

With P1–P19 applied the manuscript contains no claim I can falsify from the archive, every $Q$ in every table is traceable to a JSON field, and the statistics say exactly what $N=4$ at one $\sigma$ can say. I would then recommend acceptance at *Optics Express* / *ACS Photonics* and minor revision at *PR Applied*, with the standing understanding that converged-grid and small-$\sigma$ ensembles remain future work as Sec. VII already states.
