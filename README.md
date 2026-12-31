# Photonic crystal design under fabrication constraints

Does a graded Su–Schrieffer–Heeger (SSH) domain-wall cavity justify its extra complexity over a conventional Quan–Lončar nanobeam? In the longer 3D simulations at 29 pixels/µm, **the retuned conventional design had higher radiative Q**. Grid sensitivity prevents a definitive ranking. The preferred design also depends on which fabrication errors matter.

The electromagnetic evidence lives in [research/](research/). The older ring optimizer in [src/](src/) uses analytical mock responses and lacks an SSH domain wall. Its Pareto table, including Q = 55,700 and the quoted robustness ratios, illustrates the optimizer. Those numbers provide no evidence of electromagnetic performance, fabrication yield or commercial readiness.

## 1. Screen unit cells with MPB

The [initial design grid](research/modal/manifests/e2.yaml) varies width, cladding, dimerization and relative hole radius. MPB solves periodic modes at the zone edge. The [follow-up](research/modal/manifests/e2b.yaml) focuses on silicon cells with larger holes. A passing cell must meet the modeled minimum dimensions, contain 1547 nm in the selected gap and place the upper edge below the light line.

| Grid | Cells | Dimensional pass | Combined pass | Combined pass with ≥10 nm margin and ≥50 nm radius |
|---|---:|---:|---:|---:|
| Silicon, 220 nm, initial | 120 | 36 | 36 | 1 |
| Silicon nitride, 400 nm, initial | 40 | 0 | 0 | 0 |
| Silicon, 220 nm, follow-up | 40 | 37 | 37 | 8 |

The [modeled rules](research/modal/tpc_geometry.py) check hole diameter, side rails and the smallest web between holes. For equal radii the web is min(a,b) − 2r. Minimum dimensions are 60 nm for silicon and 120 nm for silicon nitride. These grid counts describe the sampled design spaces. The grids differ in coverage and resolution.

**Correction to the early log.** The widest-gap examples had narrow webs, but minimum margins across all 36 passing initial silicon cells range from 0.17 to 25.73 nm. The [selected follow-up core](research/results/modal_volume_2026-11-05/E2/mpb_cell/a39fa2335d77508f5b1d.json) has a 53.41 nm hole radius, 72.48 nm web and 33.47 nm gap. Grading the mirror reduces the minimum web to about 65 nm in the 70-per-side device. The full layout needs its own checks.

## 2. Compare cavities in 3D Meep

These five [archived runs](research/results/) used Meep 1.35.0 at 29 pixels/µm. T is the Harminv observation window in simulation units. SSH counts are per side. The conventional dielectric control uses a 20-period taper.

| Raw result | T | Wavelength (nm) | Total Q | Radiative Q |
|---|---:|---:|---:|---:|
| [Graded SSH 60](research/results/colab_2026-12-09/E3/nanobeam3d/c352c5f5e61b8e24a948.json) | 1000 | 1542.14 | 999,589 | 1,236,260 |
| [Initial control](research/results/colab_2026-12-09/E3/nanobeam3d/9a18cee9d60558dec1d4.json) | 1000 | 1561.92 | 351,513 | 351,551 |
| [Graded SSH 60](research/results/colab_2026-12-10/E3/nanobeam3d/55e0d44bc0cdd4b3544a.json) | 3000 | 1542.11 | 620,961 | 760,797 |
| [Graded SSH 70](research/results/colab_2026-12-10/E3/nanobeam3d/2738077ef3f4b8198fdf.json) | 3000 | 1542.11 | 742,287 | 764,374 |
| [Retuned control](research/results/colab_2026-12-10/E3/nanobeam3d/15b2f03fe054a7a15ff0.json) | 3000 | 1548.07 | 1,331,497 | 1,332,125 |

Extending the same SSH 60 window reduced its estimated Q. Retuning the control also moved its resonance closer to target. Both changed the comparison. These devices have different lengths, hole sizes and detunings. The table cannot isolate a causal topology advantage.

The [solver](research/modal/tpc_physics.py) partitions flux into axial and radiative loss. The SSH 70 case has axial Q about 33.6 times its radiative Q, so radiation dominates at this resolution. The [resolution study](paper/main.tex) reports radiative Q near 764k, 175k and 770k at 29, 38 and 40 pixels/µm respectively. The finer runs used shorter windows, with 78.9% half-window drift at 40. Other grids encountered instability. A stable wavelength alone does not establish a converged Q.

## 3. Separate disorder mechanisms

[First-order sensitivity estimates](research/analysis/paper_metrics.json) for equal absolute perturbations give lower RMS wavelength response to axial hole jitter for graded SSH than the conventional control (0.084 vs 0.120 nm/nm), but higher response to radius jitter (1.161 vs 0.706 nm/nm). Different perturbation normalizations can change the comparison. These slopes concern wavelength. They do not establish general Q robustness. Full-wave ensembles have limited seeds and mode-tracking uncertainty. No experimental fabrication, process yield or peer-review claim is made.

## Recheck the archive

From the repository root with an authenticated Colab CLI, run the standard-library [audit](research/analysis/check_archived_results.py) on CPU.

```sh
colab run --timeout 180 research/analysis/check_archived_results.py
```

The check reads the pinned public archive at `e2cc84a1e6b6cdc41aa1b8d2ad6c8412600cbc85`. It recalculates geometry checks and gap flags on 200 MPB records, then checks five Meep flux decompositions using Qrad = Qtotal × Ptotal / Prad and reciprocal loss addition. Compare [the recorded output](research/analysis/archive_check.txt) and `ARCHIVE_CHECK_COMPLETE`. This verifies archive consistency without re-solving Maxwell's equations.

For the underlying experiments, see the [chronological log](docs/EXPERIMENT_LOG.md), [input manifests](research/modal/manifests/), [analysis summary](research/analysis/campaign_summary.json) and [manuscript source](paper/main.tex). The [legacy optimization report](docs/OPTIMIZATION_REPORT.md) documents the earlier mock-model work. Historical claims should be read with the corrections above.

## Attribution

Shafkat Sakeebur Rahman. The project uses MPB and Meep and draws on the work of A. Hotte-Kilburn and the photonic-crystal design literature. See the [literature review](docs/LITERATURE_REVIEW.md) and [license](LICENSE).
