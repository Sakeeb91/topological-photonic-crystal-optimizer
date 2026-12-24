#!/usr/bin/env python3
"""Reproduce every derived metric cited in Paper 1 (nanobeams) from raw JSONs."""

from __future__ import annotations

import glob
import json
import math
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def harm_mean(xs: list[float]) -> float:
    return len(xs) / sum(1.0 / x for x in xs)


def geom_mean(xs: list[float]) -> float:
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def dq_half_uniform(path: Path, lam_min: float = 1535.0, lam_max: float = 1555.0) -> tuple[float, float | None, float | None]:
    d = json.loads(path.read_text())
    cands_full = [m for m in d["modes"] if lam_min < m["lam_um"] * 1000 < lam_max and m["Q"] > 1e2]
    mf = max(cands_full, key=lambda m: m["amp"])
    lam = mf["lam_um"] * 1000
    cands_half = [m for m in d["modes_half"] if abs(m["lam_um"] * 1000 - lam) <= 1.5]
    if not cands_half:
        return mf["Q"], None, None
    mh = max(cands_half, key=lambda m: m["amp"])
    dq = abs(mf["Q"] - mh["Q"]) / abs(mf["Q"]) * 100.0
    return mf["Q"], mh["Q"], dq


def main() -> None:
    pm = json.loads((ROOT / "research/analysis/paper_metrics.json").read_text())
    cs = json.loads((ROOT / "research/analysis/campaign_summary.json").read_text())

    # 1. Paper 1 vs Paper 2 archive accounting
    archives = ["modal_volume_2026-11-05", "colab_2026-12-09", "colab_2026-12-10", "colab_2026-12-17"]
    tot_p1 = tot_p2 = tot_fail = 0
    meep_ver = Counter()
    for arch in archives:
        files = sorted(glob.glob(str(ROOT / f"research/results/{arch}/**/*.json"), recursive=True))
        for f in files:
            v = json.loads(Path(f).read_text()).get("meep_version", "unknown")
            if "/_failed/" in f:
                tot_fail += 1
            elif any(s in f for s in ("/E1/", "/E0/bend_q/", "/E5/ring3d/", "/E5/supercell3d/", "/w3_e5_ring29/")):
                tot_p2 += 1
            else:
                tot_p1 += 1
                meep_ver[v] += 1
    print(f"Archive split: Paper 1={tot_p1} (MEEP versions {dict(meep_ver)}), Paper 2={tot_p2}, failed={tot_fail}, total={tot_p1+tot_p2+tot_fail}")

    # 2. SiN packing inequality & widest-web / widest-gap cells
    sin_cells = []
    for p in sorted(glob.glob(str(ROOT / "research/results/modal_volume_2026-11-05/E2/mpb_cell/*.json"))):
        d = json.loads(Path(p).read_text())
        if d.get("platform") == "sin400":
            sin_cells.append(d)
    Ls = [d["L"] * 1000 for d in sin_cells]
    print(f"SiN 400 nm (n={len(sin_cells)}): L={min(Ls):.2f}-{max(Ls):.2f} nm; delta_max = {1 - 480/min(Ls):.4f} to {1 - 480/max(Ls):.4f}")
    print(f"SiN silica light-line limit (L=1550/(2*1.46)=530.8 nm): delta_max = {1 - 480/(1550/(2*1.46)):.4f}")
    print(f"SOI 220 nm (F=60 nm, L=381.49 nm): delta_max = {1 - 240/381.49:.4f}")
    widest_web = max(sin_cells, key=lambda d: float(d["fab"]["min_web_nm"]))
    widest_gap = max(sin_cells, key=lambda d: float(d.get("dlambda_nm") or 0))
    for lbl, d in [("widest_web", widest_web), ("widest_gap", widest_gap)]:
        fab = d["fab"]
        min_all = min(fab["min_web_nm"], fab["min_hole_diameter_nm"], fab["min_rail_nm"])
        print(f"  SiN {lbl}: L={d['L']*1000:.2f} nm, d={fab['min_hole_diameter_nm']:.2f} nm, web={fab['min_web_nm']:.2f} nm, "
              f"rail={fab['min_rail_nm']:.2f} nm, gap={d['dlambda_nm']:.2f} nm, min_margin={min_all-120:.2f} nm")

    # 3. Grid spacings
    for res in (29, 36, 38, 40, 43, 48):
        print(f"  res {res} px/um -> {1000.0/res:.2f} nm/px")

    # 4. Perturbation-theory ratios & inverse-gap scaling
    s4 = pm["r2_closure"]["sens3d_veff_4cavities"]
    print(f"PT axial: trivial/graded={s4['trivial_defect']['rms_dlam_dx_nm_per_nm']/s4['ssh_graded']['rms_dlam_dx_nm_per_nm']:.3f}x, "
          f"trivial/abrupt={s4['trivial_defect']['rms_dlam_dx_nm_per_nm']/s4['ssh_B']['rms_dlam_dx_nm_per_nm']:.3f}x, "
          f"conv/graded={s4['quan_loncar']['rms_dlam_dx_nm_per_nm']/s4['ssh_graded']['rms_dlam_dx_nm_per_nm']:.3f}x")
    print(f"PT radius: graded/trivial={s4['ssh_graded']['rms_dlam_dr_nm_per_nm']/s4['trivial_defect']['rms_dlam_dr_nm_per_nm']:.3f}x, "
          f"abrupt/trivial={s4['ssh_B']['rms_dlam_dr_nm_per_nm']/s4['trivial_defect']['rms_dlam_dr_nm_per_nm']:.3f}x, "
          f"graded/conv={s4['ssh_graded']['rms_dlam_dr_nm_per_nm']/s4['quan_loncar']['rms_dlam_dr_nm_per_nm']:.3f}x")
    print(f"PT bias: graded/conv={abs(s4['ssh_graded']['dlam_dbias_nm_per_nm']/s4['quan_loncar']['dlam_dbias_nm_per_nm']):.3f}x")
    print(f"Inverse-gap scaling xi_pred (core->m5): 15.8*(33.07/54.68)={15.8*33.07/54.68:.2f} cells (observed graded m5: 9.60)")
    print(f"Inverse-gap scaling xi_pred (core->m10): 15.8*(33.07/39.66)={15.8*33.07/39.66:.2f} cells (observed graded m10: 11.13)")

    # 5. Hole-array spans (center-to-center and outer-edge)
    for name, rel in [
        ("graded_m5_N70", "research/results/colab_2026-12-17/w1_mpb_sens/sens3d_ssh_graded_N70_veff.json"),
        ("abrupt_B_N40", "research/results/colab_2026-12-17/w1_mpb_sens/sens3d_ssh_B_N40_veff.json"),
        ("trivial_N40", "research/results/colab_2026-12-17/w1_mpb_sens/sens3d_trivial_defect_N40_veff.json"),
        ("ql_n20", "research/results/colab_2026-12-17/w1_mpb_sens/sens3d_ql_diel_n20_veff.json"),
    ]:
        hs = json.loads((ROOT / rel).read_text())["holes"]
        edge = max(h["x"] + h["r"] for h in hs) - min(h["x"] - h["r"] for h in hs)
        print(f"  span {name}: {len(hs)} holes, outer-edge={edge:.2f} um")

    # 6. Disorder ensembles: harmonic and geometric means, initial 4 vs added 4 lateral pairs
    rows = pm["e4_algorithmic_audit"]["rows"]
    for cls in ("position_x", "radius"):
        qq = [r["algo"]["Q"] for r in rows if r["design"] == "quan_loncar" and r["kind"] == cls]
        qs = [r["algo"]["Q"] for r in rows if r["design"] == "ssh_graded" and r["kind"] == cls]
        print(f"  {cls}: QL hm={harm_mean(qq):.0f} gm={geom_mean(qq):.0f} | SSH hm={harm_mean(qs):.0f} gm={geom_mean(qs):.0f} "
              f"| hm_ratio={harm_mean(qs)/harm_mean(qq):.3f} gm_ratio={geom_mean(qs)/geom_mean(qq):.3f}")
    oy = pm["r2_closure"]["offset_y_n8"]
    print(f"  offset_y N=8: first-4 gm={geom_mean(oy['ratios_Q_tot'][:4]):.2f}x, added-4 gm={geom_mean(oy['ratios_Q_tot'][4:]):.2f}x, "
          f"all-8 gm={geom_mean(oy['ratios_Q_tot']):.2f}x, all-8 hm={harm_mean(oy['ssh_Q_tot'])/harm_mean(oy['ql_Q_tot']):.2f}x")

    # 7. Direct 2 nm isotropic Q_tot and Q_rad comparisons against Minkov prediction
    iso = pm["r2_closure"]["iso2nm_direct"]
    qt_ql = [r["ql_Q_tot"] for r in iso["pairs"]]
    qt_ss = [r["ssh_Q_tot"] for r in iso["pairs"]]
    pred_ql = pm["r2_closure"]["minkov_n8"]["pred_Q_iso2nm_ql"]
    pred_ss = pm["r2_closure"]["minkov_n8"]["pred_Q_iso2nm_ssh"]
    print(f"  2 nm Q_tot: QL hm={harm_mean(qt_ql):.0f} ({(harm_mean(qt_ql)/pred_ql-1)*100:+.1f}% vs {pred_ql:.0f}), "
          f"SSH hm={harm_mean(qt_ss):.0f} ({(harm_mean(qt_ss)/pred_ss-1)*100:+.1f}% vs {pred_ss:.0f}), "
          f"ratio={harm_mean(qt_ss)/harm_mean(qt_ql):.3f}, per-pair={[round(s/q,3) for s,q in zip(qt_ss,qt_ql)]}")
    print(f"  2 nm Q_rad: QL hm={iso['ql_harmmean_Q_rad']:.0f} ({(iso['ql_harmmean_Q_rad']/pred_ql-1)*100:+.1f}%), "
          f"SSH hm={iso['ssh_m10_harmmean_Q_rad']:.0f} ({(iso['ssh_m10_harmmean_Q_rad']/pred_ss-1)*100:+.1f}%), "
          f"ratio={iso['ssh_m10_harmmean_Q_rad']/iso['ql_harmmean_Q_rad']:.3f}")

    # 8. Web-width std for 2 nm independent errors: delta_web = (x2-x1) - (r1+r2) -> sigma_web = sqrt(4)*sigma = 2*sigma
    print(f"  Web-width sigma for 2 nm i.i.d. x and r errors: sqrt(4)*2.0 = {math.sqrt(4)*2.0:.1f} nm")

    # 9. Scenario N=8 Minkov ratios
    mn8 = pm["r2_closure"]["minkov_n8"]
    mb = pm["minkov_crossover_bootstrap"]
    Cs, Cq = mn8["C_ssh_n8_nm2"], mn8["C_ql_n8_nm2"]
    for name, sx, sy, sr in [("placement_limited", 2.5, 2.5, 0.8), ("hole_size_limited", 0.5, 0.5, 2.0)]:
        qs = 1 / (1 / mb["Q0_ssh"] + Cs["position_x"] * sx**2 + Cs["offset_y"] * sy**2 + Cs["radius"] * sr**2)
        qq = 1 / (1 / mb["Q0_ql"] + Cq["position_x"] * sx**2 + Cq["offset_y"] * sy**2 + Cq["radius"] * sr**2)
        print(f"  Minkov {name} ({sx},{sr}): SSH={qs:.0f}, QL={qq:.0f}, SSH/QL={qs/qq:.3f}")


if __name__ == "__main__":
    main()
