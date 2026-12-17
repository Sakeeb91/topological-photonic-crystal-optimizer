"""End-to-end statistical and physical analysis of the 3D SSH photonic-crystal
cavity campaign (E0–E5) directly from archived raw JSON outputs.

Does NOT launch any simulations or spend compute credits.
Reads:
    research/results/colab_2026-12-10/
    research/results/colab_2026-12-09/
    research/results/modal_volume_2026-11-05/
Writes:
    research/analysis/campaign_summary.json
"""
from __future__ import annotations

import glob
import json
import math
import os
import sys
from collections import Counter
from typing import Any

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "research", "modal"))

import tpc_geometry as G  # noqa: E402
import tpc_plan as P  # noqa: E402

RESULT_DIRS = [
    os.path.join(REPO, "research", "results", "colab_2026-12-10"),
    os.path.join(REPO, "research", "results", "colab_2026-12-09"),
    os.path.join(REPO, "research", "results", "modal_volume_2026-11-05"),
]

TARGET_LAM_UM = 1.547
CELL_L_UM = 0.38148877548243504


def load_dedup(exp: str) -> list[dict[str, Any]]:
    """Load result JSONs for an experiment with colab_2026-12-10 > colab_2026-12-09 > modal_volume priority."""
    rows, seen = [], set()
    for d in RESULT_DIRS:
        for f in sorted(glob.glob(os.path.join(d, exp, "**", "*.json"), recursive=True)):
            if "_failed" in f or f.endswith("summary.json"):
                continue
            key = os.path.basename(f)[:-5]
            if key in seen:
                continue
            seen.add(key)
            with open(f) as fh:
                r = json.load(fh)
            r["_file"] = os.path.relpath(f, REPO)
            r["_archive"] = os.path.basename(d)
            r["_key"] = key
            rows.append(r)
    return rows


def harmonic_mean(arr: np.ndarray) -> float:
    return float(1.0 / np.mean(1.0 / arr))


def bootstrap_ci(arr: np.ndarray, fn, n: int = 4000, seed: int = 2026) -> list[float]:
    if len(arr) < 2:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n, len(arr)))
    samples = arr[idx]
    if fn is harmonic_mean:
        vals = 1.0 / np.mean(1.0 / samples, axis=1)
    else:
        vals = np.array([fn(row) for row in samples], dtype=float)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def audit_inventory() -> dict[str, Any]:
    counts: dict[str, int] = Counter()
    by_archive: dict[str, int] = Counter()
    colab_keys: set[str] = set()
    colab_wall_s = 0.0
    for d in RESULT_DIRS:
        arch = os.path.basename(d)
        for f in sorted(glob.glob(os.path.join(d, "**", "*.json"), recursive=True)):
            rel = os.path.relpath(f, d)
            exp, kern = rel.split(os.sep)[:2]
            counts[f"{arch}|{exp}|{kern}"] += 1
            by_archive[arch] += 1
            if arch.startswith("colab_"):
                colab_keys.add(os.path.basename(f)[:-5])
                with open(f) as fh:
                    r = json.load(fh)
                colab_wall_s += float(r.get("wall_s") or r.get("kernel_wall_s") or 0.0)
    return dict(
        total_json_files=sum(by_archive.values()),
        by_archive=dict(sorted(by_archive.items())),
        colab_unique_keys=len(colab_keys),
        colab_total_wall_hours=colab_wall_s / 3600.0,
        breakdown=dict(sorted(counts.items())),
    )


def analyze_e0_e1() -> dict[str, Any]:
    e0 = load_dedup("E0")
    e1 = load_dedup("E1")
    g0 = P.gonogo("E0", e0)
    g1 = P.gonogo("E1", e1)

    si_rows = [r for r in e1 if r["platform"] == "si220"]
    sin_rows = [r for r in e1 if r["platform"] == "sin400"]

    min_r_by_stack = {}
    for r in sorted(e1, key=lambda x: (x["platform"], x["clad"], x["w"], x["R"], -x["res"])):
        k = f"{r['platform']}|{r['clad']}|w{r['w']}"
        if k in min_r_by_stack:
            continue
        # Look up highest res row at this (platform, clad, w, R)
        same = [x for x in e1 if (x["platform"], x["clad"], x["w"], x["R"]) == (r["platform"], r["clad"], r["w"], r["R"])]
        hi = max(same, key=lambda x: x["res"])
        dq = (hi.get("convergence") or {}).get("dQ_rel_half_vs_full")
        st = P._q_status(hi.get("Q_bend"), dq)
        if st == "above_cap" or (st == "ok" and (hi.get("Q_bend") or 0) >= 1e5):
            # Find smallest R across this stack
            cands = []
            for R in sorted({x["R"] for x in e1 if (x["platform"], x["clad"], x["w"]) == (r["platform"], r["clad"], r["w"])}):
                hiR = max([x for x in e1 if (x["platform"], x["clad"], x["w"], x["R"]) == (r["platform"], r["clad"], r["w"], R)],
                          key=lambda x: x["res"])
                dqR = (hiR.get("convergence") or {}).get("dQ_rel_half_vs_full")
                stR = P._q_status(hiR.get("Q_bend"), dqR)
                if stR == "above_cap" or (stR == "ok" and (hiR.get("Q_bend") or 0) >= 1e5):
                    cands.append((R, hiR["Q_bend"], hiR["res"], hiR["lam_bend_um"] * 1e3))
            if cands:
                R0, q0, res0, lam0 = cands[0]
                min_r_by_stack[k] = dict(R_um=R0, Q_bend=q0, res=res0, lam_nm=lam0)

    return dict(
        e0=g0,
        e1_go=g1["go"],
        e1_n_jobs=len(e1),
        e1_si_count=len(si_rows),
        e1_sin_count=len(sin_rows),
        smallest_R_ge_1e5_by_stack=min_r_by_stack,
        convergence_pairs=g1["resolution_convergence"],
    )


def analyze_e2() -> dict[str, Any]:
    e2 = load_dedup("E2")
    g2 = P.gonogo("E2", e2)
    init = [r for r in e2 if r["res"] != 48]
    e2b = [r for r in e2 if r["res"] == 48]

    def _margin(r):
        pl = G.platform(r["platform"])
        return min(
            r["fab"]["min_web_nm"] - 1e3 * pl["min_web"],
            r["fab"]["min_hole_diameter_nm"] - 1e3 * pl["min_feature"],
        )

    def _is_feasible(r):
        return bool(r["fab"]["ok"] and r.get("gap_contains_target") and r.get("below_lightline"))

    pareto_e2b = []
    for r in sorted([x for x in e2b if _is_feasible(x)], key=lambda x: -x["gap_mid_ratio"]):
        pareto_e2b.append(dict(
            key=r["_key"],
            w=r["w"],
            L_nm=1e3 * r["L"],
            a_nm=1e3 * r["a"],
            b_nm=1e3 * r["b"],
            delta=(r["a"] - r["b"]) / r["L"],
            r_nm=1e3 * r["r"],
            r_over_L=r["r"] / r["L"],
            gap_nm=r["dlambda_nm"],
            gap_pct=100.0 * r["gap_mid_ratio"],
            lam_mid_nm=1e3 * r["lambda_mid_um"],
            lam_edges_nm=[1e3 * r["lambda2_um"], 1e3 * r["lambda1_um"]],
            min_web_nm=r["fab"]["min_web_nm"],
            fab_margin_nm=_margin(r),
        ))

    margin10_r50 = [c for c in pareto_e2b if c["r_nm"] >= 50.0 - 1e-9 and c["fab_margin_nm"] >= 10.0 - 1e-9]
    winner = margin10_r50[0]
    return dict(
        e2_total=len(e2),
        e2_init_total=len(init),
        e2b_total=len(e2b),
        e2_go=g2["go"],
        by_stack=g2["by_stack"],
        sin_feasible=sum(1 for r in init if r["platform"] == "sin400" and _is_feasible(r)),
        si_init_feasible=sum(1 for r in init if r["platform"] == "si220" and _is_feasible(r)),
        si_init_max_margin_nm=max(_margin(r) for r in init if r["platform"] == "si220" and _is_feasible(r)),
        e2b_feasible=len(pareto_e2b),
        e2b_margin10_r50_count=len(margin10_r50),
        e2b_margin10_r50=margin10_r50,
        winning_cell=winner,
    )


def analyze_e3() -> dict[str, Any]:
    e3 = load_dedup("E3")
    g3 = P.gonogo("E3", e3)

    # Exponential localization fits Q_axial = Q0 * exp(2 N / xi)
    families: dict[str, dict[int, dict]] = {}
    for r in e3:
        if r.get("kernel") != "nanobeam3d" or r.get("status") != "ok":
            continue
        d = r["design"]
        if d.get("kind") == "ssh" and abs((d["a"] + d["b"]) - CELL_L_UM) < 1e-4:
            fam = f"ssh_{d['wall']}"
        elif d.get("kind") == "ssh_graded":
            fam = "ssh_graded"
        else:
            continue
        if r["res"] != 29:
            continue
        ns = int(d["Nside"])
        prev = families.setdefault(fam, {}).get(ns)
        if prev is None or (r.get("T_harm") or 0) >= (prev.get("T_harm") or 0):
            families[fam][ns] = r

    mirror_fits = {}
    for fam, by_n in sorted(families.items()):
        ns = np.array(sorted(by_n), dtype=float)
        qax = np.array([by_n[int(n)]["Q_axial"] for n in ns], dtype=float)
        qrad = np.array([by_n[int(n)]["Q_rad"] for n in ns], dtype=float)
        qtot = np.array([by_n[int(n)]["Q_total"] for n in ns], dtype=float)
        slope, intercept = np.polyfit(ns, np.log(qax), 1)
        xi_cells = 2.0 / slope
        r2 = 1.0 - np.sum((np.log(qax) - (slope * ns + intercept)) ** 2) / np.sum((np.log(qax) - np.mean(np.log(qax))) ** 2)
        mirror_fits[fam] = dict(
            Nside=[int(n) for n in ns],
            Q_axial=[float(x) for x in qax],
            Q_rad=[float(x) for x in qrad],
            Q_total=[float(x) for x in qtot],
            factor_per_10_cells=float(math.exp(10.0 * slope)),
            xi_cells=float(xi_cells),
            xi_um=float(xi_cells * CELL_L_UM),
            log_r2=float(r2),
        )

    # Batch 1 vs Batch 2A comparison
    key_map = {
        "b1_ql_air_n20": "c18be9cb408f88129926",
        "b1_ql_air_n30": "43fc84ace15cb662cd38",
        "b1_ql_diel_n20": "9a18cee9d60558dec1d4",
        "b1_ql_diel_n30": "eeec2c1d7c53a52a29ee",
        "b1_ssh_N40": "a2954c418b1a388da135",
        "b1_ssh_N50": "f7653abb19aa482a9d5b",
        "b1_ssh_N60": "c352c5f5e61b8e24a948",
        "b2a_ql_diel_n20": "15b2f03fe054a7a15ff0",
        "b2a_ql_diel_n30": "d4159a909a7bbb1f2f05",
        "b2a_ssh_N60": "55e0d44bc0cdd4b3544a",
        "b2a_ssh_N70": "2738077ef3f4b8198fdf",
        "e3c_ssh_r38": "9599b33d7d70122beb2c",
        "e3c_ssh_r40": "fa8e64f5017d237b7fb9",
        "e3c_ql_r38": "4fdbf88520c50427f2c9",
        "e3c_ql_r40": "bd276ff298b011a931c0",
    }
    by_key = {r["_key"]: r for r in e3}
    summaries = {}
    for label, k in key_map.items():
        r = by_key[k]
        conv = r["convergence"]
        pm = conv["primary"]
        fl = r.get("flux", {})
        modes = r.get("modes", [])
        # Second cavity mode (distinct from primary by > 2 nm and amp > 0.25)
        sec = [m for m in modes[1:] if abs(m["lam_um"] - pm["lam_um"]) > 0.002 and m["amp"] > 0.25]
        summaries[label] = dict(
            key=k,
            res=r["res"],
            T_harm=r["T_harm"],
            lam_nm=1e3 * pm["lam_um"],
            detuning_nm=1e3 * (pm["lam_um"] - TARGET_LAM_UM),
            Q_total=r["Q_total"],
            Q_rad=r["Q_rad"],
            Q_axial=r["Q_axial"],
            Q_ax_over_Q_rad=r["Q_axial"] / r["Q_rad"],
            dQ_half_pct=100.0 * conv.get("dQ_rel_half_vs_full", 0.0),
            Q_half=conv.get("Q_half"),
            P_rad=fl.get("P_rad"),
            P_axial=fl.get("P_axial_window"),
            frac_rad=r.get("frac_rad"),
            amp=pm["amp"],
            err=pm["err"],
            secondary_modes=[dict(lam_nm=1e3 * m["lam_um"], Q=m["Q"], amp=m["amp"]) for m in sec[:2]],
            wall_min=r["wall_s"] / 60.0,
        )

    mpb_checks = {
        r.get("job", {}).get("tag") or r["_key"]: dict(
            key=r["_key"], a_nm=1e3 * r["a"], b_nm=1e3 * r["b"], r_nm=1e3 * r["r"],
            gap_nm=r["dlambda_nm"], edges_nm=[1e3 * r["lambda2_um"], 1e3 * r["lambda1_um"]],
            below_lightline=r.get("below_lightline"),
            other_parity_clear=r.get("other_parity_clear"),
            other_parity_min_lam_nm=(1e3 / max(r["freqs_edge_other_parity"]) if r.get("freqs_edge_other_parity") else None),
            other_parity_band1_nm=(1e3 / r["freqs_edge_other_parity"][0] if r.get("freqs_edge_other_parity") else None),
            min_web_nm=r["fab"]["min_web_nm"],
        )
        for r in e3 if r["kernel"] == "mpb_cell"
    }

    return dict(
        e3_go=g3["go"],
        e3_total_ok=sum(1 for r in e3 if r.get("status", "ok") == "ok"),
        e3_unstable=[dict(key=r["_key"], tag=r["job"]["tag"], res=r["res"]) for r in e3 if r.get("status") == "unstable"],
        q_rad_plateau=g3["q_rad_plateau"],
        mirror_fits=mirror_fits,
        key_runs=summaries,
        mpb_checks=mpb_checks,
    )


def _select_tracked_mode(r: dict, nom_f: float, f_pt: float) -> tuple[dict, str]:
    """Identify the physical defect mode in E4 FDTD runs, distinguishing real cavity modes
    from decaying Harminv transients (position_x|s10|k1) and short-T negative-Q fallbacks
    (cd_bias QL k3, SSH k0 & k1)."""
    tag = r["job"]["tag"]
    ms = r["modes"]
    pm = r["convergence"]["primary"]

    # Case 1: ssh_graded|position_x|s10|k1 -> modes[0] is decaying band-edge transient (1518.42 nm, Q=117.4)
    if tag == "ssh_graded[Nside=70]|res29|position_x|s10|k1":
        return ms[1], "tracked_modes[1]_bypass_transient"

    # Case 2: cd_bias runs where the true defect mode has Q < 0 at T_harm = 400
    if tag == "quan_loncar[n_taper=20]|res29|cd_bias|s10|k3":
        return ms[0], "unresolved_highQ_negQ_modes[0]"
    if tag == "ssh_graded[Nside=70]|res29|cd_bias|s10|k0":
        return ms[0], "unresolved_highQ_negQ_modes[0]"
    if tag == "ssh_graded[Nside=70]|res29|cd_bias|s10|k1":
        return ms[5], "unresolved_negQ_tail_modes[5]"

    return pm, "raw_primary"


def _dQ_half_matched(r: dict, m: dict) -> float | None:
    """Match m against modes_half by frequency within 0.002 and highest amplitude."""
    mh = r.get("modes_half") or []
    if not mh:
        return None
    cand = [x for x in mh if abs(x["f"] - m["f"]) < 0.002]
    if not cand:
        cand = mh
    # Prefer closest amplitude-consistent match (avoids probe-2 mismatch in offset_y QL k0/k2)
    best = min(cand, key=lambda x: abs(x["amp"] - m["amp"]) / max(m["amp"], 1e-6) + 50.0 * abs(x["f"] - m["f"]))
    return abs(best["Q"] - m["Q"]) / max(abs(m["Q"]), 1e-30)


def analyze_e4() -> dict[str, Any]:
    e3 = load_dedup("E3")
    e4 = load_dedup("E4")
    nom_ql = [r for r in e3 if r["_key"] == "15b2f03fe054a7a15ff0"][0]
    nom_ssh = [r for r in e3 if r["_key"] == "2738077ef3f4b8198fdf"][0]
    sens_ql = [r for r in e4 if r["_key"] == "59ad49b5d17fec6d6361"][0]
    sens_ssh = [r for r in e4 if r["_key"] == "73ee182713c2194bfdfb"][0]

    # 1. Per-hole sensitivity spatial profile & sublattice physics
    sens_summary = {}
    for label, s in [("quan_loncar", sens_ql), ("ssh_graded", sens_ssh)]:
        hs = s["holes"]
        xs = np.array([h["x"] for h in hs], dtype=float)
        gr = np.array([h["df_dr"] for h in hs], dtype=float)
        gx = np.array([h["df_dx"] for h in hs], dtype=float)
        gy = np.array([h["df_dy"] for h in hs], dtype=float)
        lam0 = float(s["lam0_um"])
        scale_nm = 1e3 * (lam0 ** 2) * 1e-3  # (1/um)/nm -> nm/nm

        # Exact analytic first-order PT sigma_lambda (plus 200-draw MC check matching tpc_plan.pt_stats)
        pt_st = P.pt_stats(s, s["design"], ["radius", "position_x", "offset_y", "cd_bias", ["radius", "position_x", "offset_y"]], [1, 2, 3, 5, 10], n_draws=200)
        info = dict(
            key=s["_key"],
            nholes=len(hs),
            lam0_nm=1e3 * lam0,
            Q_pass1=s["Q_pass1"],
            U=s["U"],
            dlam_dr_rms_nm_per_nm=float(scale_nm * np.sqrt(np.sum(gr ** 2))),
            dlam_dx_rms_nm_per_nm=float(scale_nm * np.sqrt(np.sum(gx ** 2))),
            dlam_dbias_nm_per_nm=float(s["dlam_dbias_nm_per_nm"]),
            max_abs_df_dy=float(np.max(np.abs(gy))),
            ipr_holes_r=float((np.sum(gr ** 2) ** 2) / np.sum(gr ** 4)),
            ipr_holes_x=float((np.sum(gx ** 2) ** 2) / np.sum(gx ** 4)),
            pt_by_class=pt_st["by_class"],
            top_holes_r=[
                dict(ord=h["ord"], x_um=h["x"], r_nm=1e3 * h["r"], df_dr=h["df_dr"], df_dx=h["df_dx"])
                for h in sorted(hs, key=lambda z: -abs(z["df_dr"]))[:10]
            ],
        )
        if label == "ssh_graded":
            even = np.array([abs(h["ord"]) % 2 == 0 for h in hs])
            info["sublattice_even_r2_frac"] = float(np.sum(gr[even] ** 2) / np.sum(gr ** 2))
            info["sublattice_odd_r2_frac"] = float(np.sum(gr[~even] ** 2) / np.sum(gr ** 2))
            info["sublattice_even_x2_frac"] = float(np.sum(gx[even] ** 2) / np.sum(gx ** 2))
            info["sublattice_odd_x2_frac"] = float(np.sum(gx[~even] ** 2) / np.sum(gx ** 2))
            # Spatial decay length of |df/dr| across central even holes (x > 1.5 um to 6 um, after M=4 ramp)
            pos_even = sorted([h for h in hs if h["ord"] > 0 and h["ord"] % 2 == 0 and 1.5 <= h["x"] <= 6.5], key=lambda z: z["x"])
            xe = np.array([h["x"] for h in pos_even])
            ye = np.log(np.array([abs(h["df_dr"]) for h in pos_even]))
            sl_e, _ = np.polyfit(xe, ye, 1)
            # df_dr scales as |E|^2 ~ exp(-2 x / xi_field) -> xi_field = -2 / slope
            info["field_decay_xi_um_from_df_dr"] = float(-2.0 / sl_e)
        sens_summary[label] = info

    # 2. Full 32-run CRN FDTD table + dual raw/tracked comparison
    classes = ["position_x", "offset_y", "radius", "cd_bias"]
    designs = {
        "quan_loncar": ("quan_loncar[n_taper=20]", nom_ql, sens_ql),
        "ssh_graded": ("ssh_graded[Nside=70]", nom_ssh, sens_ssh),
    }
    e4_nb = [r for r in e4 if r["kernel"] == "nanobeam3d"]

    raw_vs_tracked: dict[str, Any] = {}
    paired_stats: dict[str, Any] = {}
    per_run_rows: list[dict[str, Any]] = []

    for dname, (prefix, nom, sens) in designs.items():
        f_nom = nom["convergence"]["primary"]["f"]
        lam_nom = nom["convergence"]["primary"]["lam_um"]
        q_nom = nom["Q_total"]
        qrad_nom = nom["Q_rad"]
        for cls in classes:
            runs = sorted(
                [r for r in e4_nb if r["job"]["tag"].startswith(prefix) and f"|{cls}|" in r["job"]["tag"]],
                key=lambda x: x["disorder"]["realization"],
            )
            assert len(runs) == 4, (dname, cls, len(runs))
            q_raw, qrad_raw, lam_raw, f_raw = [], [], [], []
            q_trk, lam_trk, f_trk, pt_df, statuses = [], [], [], [], []
            fab_ok_cnt = 0

            for r in runs:
                k = r["disorder"]["realization"]
                pm = r["convergence"]["primary"]
                df_pt = P.pt_shift(sens, r["design"], r["disorder"])
                f_pt = f_nom + df_pt
                m_trk, m_note = _select_tracked_mode(r, nom, f_pt)
                fab_p = r["fab_perturbed"]
                if fab_p["ok"]:
                    fab_ok_cnt += 1

                q_raw.append(r["Q_total"])
                qrad_raw.append(r["Q_rad"])
                lam_raw.append(pm["lam_um"])
                f_raw.append(pm["f"])

                q_trk.append(m_trk["Q"])
                lam_trk.append(m_trk["lam_um"])
                f_trk.append(m_trk["f"])
                pt_df.append(df_pt)
                statuses.append(m_note)

                per_run_rows.append(dict(
                    design=dname, cls=cls, k=k, key=r["_key"],
                    Q_raw=r["Q_total"], Q_rad_raw=r["Q_rad"], Q_ax_raw=r["Q_axial"],
                    lam_raw_nm=1e3 * pm["lam_um"], dlam_raw_nm=1e3 * (pm["lam_um"] - lam_nom),
                    Q_tracked=m_trk["Q"], lam_tracked_nm=1e3 * m_trk["lam_um"],
                    dlam_tracked_nm=1e3 * (m_trk["lam_um"] - lam_nom),
                    dlam_pt_nm=1e3 * (1.0 / f_pt - lam_nom),
                    tracked_note=m_note,
                    dQ_half_matched_pct=100.0 * (_dQ_half_matched(r, m_trk) or 0.0),
                    fab_ok=fab_p["ok"], min_web_nm=fab_p["min_web_nm"], min_d_nm=fab_p["min_hole_diameter_nm"],
                ))

            q_raw_a = np.array(q_raw, float)
            qrad_raw_a = np.array(qrad_raw, float)
            lam_raw_a = np.array(lam_raw, float)
            f_raw_a = np.array(f_raw, float)

            q_trk_a = np.array(q_trk, float)
            lam_trk_a = np.array(lam_trk, float)
            f_trk_a = np.array(f_trk, float)
            pt_df_a = np.array(pt_df, float)

            pos_mask = q_trk_a > 0
            hm_raw = harmonic_mean(q_raw_a)
            hm_rad_raw = harmonic_mean(qrad_raw_a)
            c_raw = float(np.mean(1.0 / q_raw_a - 1.0 / q_nom) / 100.0)
            c_rad_raw = float(np.mean(1.0 / qrad_raw_a - 1.0 / qrad_nom) / 100.0)

            # Tracked Q only meaningful where all Q_tracked > 0
            all_pos = bool(np.all(pos_mask))
            if all_pos:
                hm_trk = harmonic_mean(q_trk_a)
                hm_trk_ci = bootstrap_ci(q_trk_a, harmonic_mean)
                c_trk = float(np.mean(1.0 / q_trk_a - 1.0 / q_nom) / 100.0)
                c_trk_ci = bootstrap_ci(q_trk_a, lambda x: float(np.mean(1.0 / x - 1.0 / q_nom) / 100.0))
                # Tracked Q_rad (equals Q_total when Q_ax >> Q_rad; for position_x|k1 flux was at transient so approximate Q_rad ~ Q_tot or exact for raw)
                q_rad_trk_a = np.array([
                    r["Q_rad"] if note == "raw_primary" else m["Q"]
                    for r, note, m in zip(runs, statuses, [ _select_tracked_mode(r, nom, f_nom + d)[0] for r, d in zip(runs, pt_df) ])
                ], float)
                c_rad_trk = float(np.mean(1.0 / q_rad_trk_a - 1.0 / qrad_nom) / 100.0)
            else:
                hm_trk = float("nan")
                hm_trk_ci = [float("nan"), float("nan")]
                c_trk = float("nan")
                c_trk_ci = [float("nan"), float("nan")]
                c_rad_trk = float("nan")

            df_raw_a = f_raw_a - f_nom
            df_trk_a = f_trk_a - f_nom
            if np.std(pt_df_a) > 0:
                corr_raw = float(np.corrcoef(df_raw_a, pt_df_a)[0, 1])
                slope_raw = float((df_raw_a @ pt_df_a) / (pt_df_a @ pt_df_a))
                corr_trk = float(np.corrcoef(df_trk_a, pt_df_a)[0, 1])
                slope_trk = float((df_trk_a @ pt_df_a) / (pt_df_a @ pt_df_a))
            else:
                corr_raw = slope_raw = corr_trk = slope_trk = float("nan")

            raw_vs_tracked[f"{dname}|{cls}"] = dict(
                all_tracked_positive_Q=all_pos,
                n_unresolved_negQ=int(np.sum(~pos_mask)),
                fab_ok_count=fab_ok_cnt,
                raw=dict(
                    Q_list=q_raw, Q_harmonic=hm_raw, Q_harmonic_ci95=bootstrap_ci(q_raw_a, harmonic_mean),
                    Q_rad_harmonic=hm_rad_raw, Q_mean=float(q_raw_a.mean()), Q_median=float(np.median(q_raw_a)),
                    Q10=float(np.percentile(q_raw_a, 10)),
                    C_minkov_per_nm2=c_raw, C_rad_per_nm2=c_rad_raw,
                    C_minkov_ci95=bootstrap_ci(q_raw_a, lambda x: float(np.mean(1.0 / x - 1.0 / q_nom) / 100.0)),
                    sigma_lam_nm=float(1e3 * lam_raw_a.std(ddof=1)),
                    mean_dlam_nm=float(1e3 * (lam_raw_a.mean() - lam_nom)),
                    pt_corr=corr_raw, pt_slope=slope_raw,
                ),
                tracked=dict(
                    Q_list=q_trk, Q_harmonic=hm_trk, Q_harmonic_ci95=hm_trk_ci,
                    C_minkov_per_nm2=c_trk, C_rad_per_nm2=c_rad_trk, C_minkov_ci95=c_trk_ci,
                    sigma_lam_nm=float(1e3 * lam_trk_a.std(ddof=1)),
                    sigma_lam_ci95_nm=bootstrap_ci(lam_trk_a, lambda x: float(1e3 * x.std(ddof=1))),
                    mean_dlam_nm=float(1e3 * (lam_trk_a.mean() - lam_nom)),
                    pt_corr=corr_trk, pt_slope=slope_trk,
                    notes=statuses,
                ),
            )

    # 3. Matched CRN paired comparisons (SSH vs QL on identical seeds k=0..3)
    for cls in classes:
        ql_info = raw_vs_tracked[f"quan_loncar|{cls}"]
        ssh_info = raw_vs_tracked[f"ssh_graded|{cls}"]
        q_ql = np.array(ql_info["tracked"]["Q_list"], float)
        q_ssh = np.array(ssh_info["tracked"]["Q_list"], float)
        if np.all(q_ql > 0) and np.all(q_ssh > 0):
            ratios = q_ssh / q_ql
            log_ratios = np.log10(ratios)
            t_res = stats.ttest_rel(np.log10(q_ssh), np.log10(q_ql))
            w_res = stats.wilcoxon(q_ssh, q_ql)
            hm_ratio = ssh_info["tracked"]["Q_harmonic"] / ql_info["tracked"]["Q_harmonic"]
            paired_stats[cls] = dict(
                comparable_Q=True,
                per_seed_ratio_ssh_over_ql=[float(x) for x in ratios],
                harmonic_Q_ratio_ssh_over_ql=float(hm_ratio),
                geom_mean_ratio=float(10.0 ** np.mean(log_ratios)),
                ssh_wins=int(np.sum(ratios > 1.0)),
                paired_logQ_ttest_p=float(t_res.pvalue),
                wilcoxon_p=float(w_res.pvalue),
                sigma_lam_ratio_ssh_over_ql=float(ssh_info["tracked"]["sigma_lam_nm"] / ql_info["tracked"]["sigma_lam_nm"]),
            )
        else:
            # Also inspect raw ratio and resolved subset for cd_bias
            q_ql_r = np.array(ql_info["raw"]["Q_list"], float)
            q_ssh_r = np.array(ssh_info["raw"]["Q_list"], float)
            paired_stats[cls] = dict(
                comparable_Q=False,
                caveat="At T_harm=400, high-Q cd_bias realizations return negative Harminv Q (QL k3, SSH k0 & k1)",
                raw_harmonic_Q_ratio_ssh_over_ql=float(ssh_info["raw"]["Q_harmonic"] / ql_info["raw"]["Q_harmonic"]),
                sigma_lam_ratio_tracked_ssh_over_ql=float(ssh_info["tracked"]["sigma_lam_nm"] / ql_info["tracked"]["sigma_lam_nm"]),
                ql_resolved_Q_k0_k2=[float(x) for x in q_ql_r[:3]],
                ql_resolved_hm_k0_k2=harmonic_mean(q_ql_r[:3]),
                ssh_resolved_Q_k2_k3=[float(x) for x in q_ssh_r[2:]],
                ssh_resolved_hm_k2_k3=harmonic_mean(q_ssh_r[2:]),
            )

    # 4. Minkov combined-budget phase diagram & realistic fabrication scenarios
    # Use tracked C_x, C_y, C_r (which are strictly positive & well-resolved across all 4/4 seeds)
    q0_ql, q0_ssh = nom_ql["Q_total"], nom_ssh["Q_total"]
    c_ql = {c: raw_vs_tracked[f"quan_loncar|{c}"]["tracked"]["C_minkov_per_nm2"] for c in ("position_x", "offset_y", "radius")}
    c_ssh = {c: raw_vs_tracked[f"ssh_graded|{c}"]["tracked"]["C_minkov_per_nm2"] for c in ("position_x", "offset_y", "radius")}

    # Per-seed loss slopes (1/Q_k - 1/Q_0)/100 for bootstrap uncertainty propagation on Q_est and crossover
    seed_C_ql = {
        c: np.array([1.0 / q - 1.0 / q0_ql for q in raw_vs_tracked[f"quan_loncar|{c}"]["tracked"]["Q_list"]]) / 100.0
        for c in ("position_x", "offset_y", "radius")
    }
    seed_C_ssh = {
        c: np.array([1.0 / q - 1.0 / q0_ssh for q in raw_vs_tracked[f"ssh_graded|{c}"]["tracked"]["Q_list"]]) / 100.0
        for c in ("position_x", "offset_y", "radius")
    }

    # Pre-draw bootstrap indices once for consistent & fast combined-budget uncertainty
    _rng_b = np.random.default_rng(2026)
    _nboot = 4000
    _ix_b = _rng_b.integers(0, 4, size=(_nboot, 4))
    _iy_b = _rng_b.integers(0, 4, size=(_nboot, 4))
    _ir_b = _rng_b.integers(0, 4, size=(_nboot, 4))
    _bx_ql = seed_C_ql["position_x"][_ix_b].mean(axis=1)
    _by_ql = seed_C_ql["offset_y"][_iy_b].mean(axis=1)
    _br_ql = seed_C_ql["radius"][_ir_b].mean(axis=1)
    _bx_ssh = seed_C_ssh["position_x"][_ix_b].mean(axis=1)
    _by_ssh = seed_C_ssh["offset_y"][_iy_b].mean(axis=1)
    _br_ssh = seed_C_ssh["radius"][_ir_b].mean(axis=1)

    def eval_budget(sx: float, sy: float, sr: float, sb: float = 0.0, include_bias_in_Q: bool = False) -> dict[str, Any]:
        inv_ql = 1.0 / q0_ql + c_ql["position_x"] * sx**2 + c_ql["offset_y"] * sy**2 + c_ql["radius"] * sr**2
        inv_ssh = 1.0 / q0_ssh + c_ssh["position_x"] * sx**2 + c_ssh["offset_y"] * sy**2 + c_ssh["radius"] * sr**2
        if include_bias_in_Q and sb > 0:
            inv_ql += raw_vs_tracked["quan_loncar|cd_bias"]["raw"]["C_minkov_per_nm2"] * sb**2
            inv_ssh += raw_vs_tracked["ssh_graded|cd_bias"]["raw"]["C_minkov_per_nm2"] * sb**2
        q_ql_est = 1.0 / inv_ql
        q_ssh_est = 1.0 / inv_ssh
        b_ql = 1.0 / q0_ql + _bx_ql * sx**2 + _by_ql * sy**2 + _br_ql * sr**2
        b_ssh = 1.0 / q0_ssh + _bx_ssh * sx**2 + _by_ssh * sy**2 + _br_ssh * sr**2
        p_ssh_wins_q = float(np.mean(1.0 / b_ssh > 1.0 / b_ql))
        q_ratio_ci = [float(np.percentile((1.0 / b_ssh) / (1.0 / b_ql), p)) for p in (2.5, 50.0, 97.5)]

        # First-order PT sigma_lambda
        sig_lam_ql = math.sqrt(
            (sens_summary["quan_loncar"]["dlam_dx_rms_nm_per_nm"] * sx) ** 2
            + (sens_summary["quan_loncar"]["dlam_dr_rms_nm_per_nm"] * sr) ** 2
            + (sens_summary["quan_loncar"]["dlam_dbias_nm_per_nm"] * sb) ** 2
        )
        sig_lam_ssh = math.sqrt(
            (sens_summary["ssh_graded"]["dlam_dx_rms_nm_per_nm"] * sx) ** 2
            + (sens_summary["ssh_graded"]["dlam_dr_rms_nm_per_nm"] * sr) ** 2
            + (sens_summary["ssh_graded"]["dlam_dbias_nm_per_nm"] * sb) ** 2
        )
        return dict(
            sigmas_nm=dict(x=sx, y=sy, r=sr, bias=sb),
            Q_ql=float(q_ql_est), Q_ssh=float(q_ssh_est),
            Q_ratio_ssh_over_ql=float(q_ssh_est / q_ql_est),
            Q_ratio_boot_ci95=[q_ratio_ci[0], q_ratio_ci[2]],
            prob_ssh_wins_Q_boot=p_ssh_wins_q,
            sigma_lam_pt_ql_nm=float(sig_lam_ql),
            sigma_lam_pt_ssh_nm=float(sig_lam_ssh),
            sigma_lam_ratio_ssh_over_ql=float(sig_lam_ssh / max(sig_lam_ql, 1e-12)),
        )

    scenarios = {
        "S1_ultraclean_EBL (x=y=0.6, r=0.4)": eval_budget(0.6, 0.6, 0.4, 0.0),
        "S2_standard_EBL (x=y=r=1.0)": eval_budget(1.0, 1.0, 1.0, 0.0),
        "S3_standard_EBL_plus_bias2 (x=y=r=1.0, bias=2.0)": eval_budget(1.0, 1.0, 1.0, 2.0),
        "S4_placement_heavy_EBL (x=y=2.5, r=0.8)": eval_budget(2.5, 2.5, 0.8, 0.0),
        "S5_isotropic_3nm (x=y=r=3.0)": eval_budget(3.0, 3.0, 3.0, 0.0),
        "S6_etch_dominated (x=y=0.5, r=2.0, bias=3.0)": eval_budget(0.5, 0.5, 2.0, 3.0),
        "S7_placement_only_2nm (x=y=2.0, r=0.0)": eval_budget(2.0, 2.0, 0.0, 0.0),
    }

    # Exact crossover equations:
    # For isotropic jitter (sx=sy=sr=sigma, sb=0):
    delta_q0_inv = 1.0 / q0_ssh - 1.0 / q0_ql
    c_tot_ql = c_ql["position_x"] + c_ql["offset_y"] + c_ql["radius"]
    c_tot_ssh = c_ssh["position_x"] + c_ssh["offset_y"] + c_ssh["radius"]
    iso_crossover_nm = math.sqrt(delta_q0_inv / (c_tot_ql - c_tot_ssh)) if c_tot_ql > c_tot_ssh else float("inf")
    # For high-sigma limit: critical ratio sigma_r / sigma_pos (with sigma_x = sigma_y = sigma_pos):
    # (C_x^QL + C_y^QL - C_x^SSH - C_y^SSH) * sigma_pos^2 > (C_r^SSH - C_r^QL) * sigma_r^2
    crit_r_over_pos = math.sqrt(
        (c_ql["position_x"] + c_ql["offset_y"] - c_ssh["position_x"] - c_ssh["offset_y"])
        / (c_ssh["radius"] - c_ql["radius"])
    )

    # 2D phase grid over (sigma_pos, sigma_r) in [0, 5] nm (with sigma_x = sigma_y = sigma_pos)
    grid_vals = [0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0]
    phase_grid = [
        dict(sigma_pos=sp, sigma_r=sr, **eval_budget(sp, sp, sr, 0.0))
        for sp in grid_vals for sr in grid_vals
    ]

    # 5. DRC fab_ok Monte Carlo yield curves (vectorized over 2000 CRN draws)
    plat = G.platform("si220")
    holes_ssh = G.build_design(nom_ssh["design"])
    holes_ql = G.build_design(nom_ql["design"])
    L_ssh = nom_ssh["design"]["L"]
    r_ssh = nom_ssh["design"]["r"]
    dm10 = G.max_delta(L_ssh, r_ssh, plat, margin_nm=10.0)
    holes_ssh_m10 = G.graded_nanobeam(L_ssh, r_ssh, Nside=70, delta_wall=0.0, delta_mirror=dm10, M=4.0)

    ndraw = 2000
    max_ord_idx = max(max(abs(h["ord"]) for h in hs) for hs in (holes_ssh, holes_ssh_m10, holes_ql))
    # Pre-generate CRN draws matching tpc_geometry._stream(2026, 20000+k, cls)
    ords_all = np.arange(-max_ord_idx, max_ord_idx + 1) + G.KMAX
    dr_mat = np.zeros((ndraw, len(ords_all)))
    dx_mat = np.zeros((ndraw, len(ords_all)))
    dy_mat = np.zeros((ndraw, len(ords_all)))
    db_vec = np.zeros(ndraw)
    for k in range(ndraw):
        dr_mat[k] = G._stream(2026, 20000 + k, "radius").standard_normal(2 * G.KMAX + 1)[ords_all]
        dx_mat[k] = G._stream(2026, 20000 + k, "position_x").standard_normal(2 * G.KMAX + 1)[ords_all]
        dy_mat[k] = G._stream(2026, 20000 + k, "offset_y").standard_normal(2 * G.KMAX + 1)[ords_all]
        db_vec[k] = float(G._stream(2026, 20000 + k, "cd_bias").standard_normal())

    def mc_fab_yield(hs: list[dict], sig: float, cname: str) -> float:
        hs_s = sorted(hs, key=lambda h: h["x"])
        idx = np.array([h["ord"] + max_ord_idx for h in hs_s])
        x0 = np.array([h["x"] for h in hs_s])
        y0 = np.array([h["y"] for h in hs_s])
        r0 = np.array([h["r"] for h in hs_s])
        s_um = 1e-3 * sig
        sx = s_um if cname in ("position_x", "iso_xyr") else 0.0
        sy = s_um if cname in ("offset_y", "iso_xyr") else 0.0
        sr = s_um if cname in ("radius", "iso_xyr") else 0.0
        sb = s_um if cname == "cd_bias" else 0.0
        x = x0[None, :] + sx * dx_mat[:, idx]
        y = y0[None, :] + sy * dy_mat[:, idx]
        r = np.maximum(r0[None, :] + sr * dr_mat[:, idx] + sb * db_vec[:, None], 1e-4)
        min_d_ok = np.min(2.0 * r, axis=1) >= plat["min_feature"] - 1e-12
        webs = x[:, 1:] - x[:, :-1] - r[:, :-1] - r[:, 1:]
        min_w_ok = np.min(webs, axis=1) >= plat["min_web"] - 1e-12
        rails = 0.25 - np.abs(y) - r  # w = 0.5 um -> w/2 = 0.25 um
        min_r_ok = np.min(rails, axis=1) >= max(plat["min_feature"], plat["min_web"]) - 1e-12
        return float(100.0 * np.mean(min_d_ok & min_w_ok & min_r_ok))

    fab_yield = {}
    for label, hs in [("ssh_graded_m5", holes_ssh), ("ssh_graded_m10", holes_ssh_m10), ("quan_loncar", holes_ql)]:
        fab_nom = G.fab_check(hs, 0.5, plat)
        by_sig = {}
        for sig in [0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0]:
            by_sig[str(sig)] = {
                cname: mc_fab_yield(hs, sig, cname)
                for cname in ("position_x", "offset_y", "radius", "cd_bias", "iso_xyr")
            }
        fab_yield[label] = dict(min_web_nm=fab_nom["min_web_nm"], min_d_nm=fab_nom["min_hole_diameter_nm"], by_sigma=by_sig)

    return dict(
        sens3d=sens_summary,
        per_run=per_run_rows,
        summary_by_cell=raw_vs_tracked,
        paired_comparisons=paired_stats,
        minkov_coefficients=dict(Q0_ql=q0_ql, Q0_ssh=q0_ssh, ql=c_ql, ssh=c_ssh),
        minkov_crossover=dict(
            isotropic_xyr_crossover_nm=float(iso_crossover_nm),
            c_tot_ql_per_nm2=float(c_tot_ql),
            c_tot_ssh_per_nm2=float(c_tot_ssh),
            asymptotic_critical_sigma_r_over_sigma_pos=float(crit_r_over_pos),
        ),
        realistic_scenarios=scenarios,
        phase_grid=phase_grid,
        fab_yield_mc=fab_yield,
    )


def analyze_e5() -> dict[str, Any]:
    e1 = load_dedup("E1")
    e5 = load_dedup("E5")
    g5 = P.gonogo("E5", e5)
    sc5 = [r for r in e5 if r["_key"] == "0387ba42c96f707ac820"][0]
    sc8 = [r for r in e5 if r["_key"] == "8dfd86ed62f164b69f77"][0]
    ring5 = [r for r in e5 if r["_key"] == "bfe5c66765c1f34822e5"][0]
    bend_r5 = [r for r in e1 if r["platform"] == "si220" and r["clad"] == "sub" and abs(r["w"] - 0.5) < 1e-6 and abs(r["R"] - 5.0) < 1e-6][0]

    # In ring3d, identify A-wall mode (modes[0]) and B-wall mode (modes[3])
    rmodes = ring5["modes"]
    a_mode = rmodes[0]
    b_candidates = [m for m in rmodes if abs(m["lam_um"] - 1.5470) < 0.001]
    b_mode = b_candidates[0] if b_candidates else None

    def _sc_info(sc):
        pA, pB = sc["primary_A"], sc["primary_B"]
        # Cross-excitation amplitude of B in monitor A, and A in monitor B
        b_in_A = [m for m in sc["modes"]["A"] if abs(m["lam_um"] - pB["lam_um"]) < 0.001]
        a_in_B = [m for m in sc["modes"]["B"] if abs(m["lam_um"] - pA["lam_um"]) < 0.001]
        return dict(
            key=sc["_key"], N1=sc["N1"], N2=sc["N2"], C_um=sc["circumference_um"], R_eq_um=sc["R_equiv_um"],
            Q_A=pA["Q"], lam_A_nm=1e3 * pA["lam_um"], amp_A=pA["amp"],
            Q_B=pB["Q"], lam_B_nm=1e3 * pB["lam_um"], amp_B=pB["amp"],
            delta_lam_AB_nm=1e3 * (pA["lam_um"] - pB["lam_um"]),
            cross_amp_B_at_A=b_in_A[0]["amp"] if b_in_A else 0.0,
            cross_amp_A_at_B=a_in_B[0]["amp"] if a_in_B else 0.0,
        )

    return dict(
        e5_go=g5["go"],
        supercell_R5=_sc_info(sc5),
        supercell_R8=_sc_info(sc8),
        ring_R5=dict(
            key=ring5["_key"], R_um=ring5["R_um"], res=ring5["res"], nholes=ring5["nholes"],
            T_harm=ring5["T_harm"], wall_min=ring5["wall_s"] / 60.0,
            Q_primary=a_mode["Q"], lam_primary_nm=1e3 * a_mode["lam_um"], amp_primary=a_mode["amp"],
            dQ_half_pct=100.0 * ring5["convergence"]["dQ_rel_half_vs_full"],
            secondary_B_like=dict(lam_nm=1e3 * b_mode["lam_um"], Q=b_mode["Q"], amp=b_mode["amp"]) if b_mode else None,
            split_nm=1e3 * (a_mode["lam_um"] - b_mode["lam_um"]) if b_mode else None,
            ratio_vs_supercell_R5_A=sc5["primary_A"]["Q"] / a_mode["Q"],
            ratio_vs_supercell_R5_B=sc5["primary_B"]["Q"] / a_mode["Q"],
        ),
        e1_bare_ring_R5_sub_w05=dict(Q_bend=bend_r5["Q_bend"], lam_nm=1e3 * bend_r5["lam_bend_um"]),
    )


def print_report(summary: dict[str, Any]) -> None:
    inv = summary["inventory"]
    print(f"=== ARCHIVE INVENTORY ({inv['total_json_files']} JSONs; {inv['colab_unique_keys']} unique Colab keys; {inv['colab_total_wall_hours']:.1f}h Colab wall) ===")
    for k, v in inv["by_archive"].items():
        print(f"  {k}: {v} files")

    e1 = summary["E1"]
    print(f"\n=== E1 (go={e1['e1_go']}, {e1['e1_n_jobs']} jobs) ===")
    for k, v in sorted(e1["smallest_R_ge_1e5_by_stack"].items()):
        print(f"  {k:<22}: R={v['R_um']:4.1f} um, Q_bend={v['Q_bend']:.2e}, res={v['res']}")

    e2 = summary["E2"]
    w = e2["winning_cell"]
    print(f"\n=== E2/E2b (go={e2['e2_go']}, {e2['e2_total']} cells: SiN {e2['sin_feasible']}/40, Si_init {e2['si_init_feasible']}/120, E2b {e2['e2b_feasible']}/40) ===")
    print(f"  Winner (r>=50, margin>=10): L={w['L_nm']:.2f} nm, a={w['a_nm']:.2f}, b={w['b_nm']:.2f}, r={w['r_nm']:.2f}, "
          f"gap={w['gap_nm']:.2f} nm ({w['gap_pct']:.2f}%), min_web={w['min_web_nm']:.2f} nm (margin={w['fab_margin_nm']:.2f} nm)")

    e3 = summary["E3"]
    print(f"\n=== E3 Mirror Localization & Batch 2A/E3c ===")
    for fam, mf in e3["mirror_fits"].items():
        print(f"  {fam:<12}: {mf['factor_per_10_cells']:.2f}x/10 cells, xi={mf['xi_cells']:.2f} cells = {mf['xi_um']:.2f} um (R^2={mf['log_r2']:.5f})")
    for label in ["b1_ql_diel_n20", "b1_ssh_N60", "b2a_ql_diel_n20", "b2a_ql_diel_n30", "b2a_ssh_N60", "b2a_ssh_N70", "e3c_ssh_r38", "e3c_ssh_r40", "e3c_ql_r38", "e3c_ql_r40"]:
        r = e3["key_runs"][label]
        print(f"  {label:<16}: res={r['res']} T={r['T_harm']:<4.0f} lam={r['lam_nm']:7.2f}nm Q_tot={r['Q_total']:9.2e} Q_rad={r['Q_rad']:9.2e} Q_ax/Q_rad={r['Q_ax_over_Q_rad']:7.1f} dQh={r['dQ_half_pct']:5.1f}%")

    e4 = summary["E4"]
    print("\n=== E4 sens3d Summary ===")
    for d in ("quan_loncar", "ssh_graded"):
        s = e4["sens3d"][d]
        print(f"  {d:<12}: dlam/dx_rms={s['dlam_dx_rms_nm_per_nm']:.4f}, dlam/dr_rms={s['dlam_dr_rms_nm_per_nm']:.4f}, dlam/dbias={s['dlam_dbias_nm_per_nm']:.4f} nm/nm | IPR_r={s['ipr_holes_r']:.2f}")
    s_ssh = e4["sens3d"]["ssh_graded"]
    print(f"  SSH sublattice weight (df/dr)^2: even={100*s_ssh['sublattice_even_r2_frac']:.2f}%, odd={100*s_ssh['sublattice_odd_r2_frac']:.2f}% | "
          f"(df/dx)^2: even={100*s_ssh['sublattice_even_x2_frac']:.2f}%, odd={100*s_ssh['sublattice_odd_x2_frac']:.2f}%")

    print("\n=== E4 Matched FDTD Ensembles (Raw vs Tracked) ===")
    for cls in ("position_x", "offset_y", "radius", "cd_bias"):
        ql = e4["summary_by_cell"][f"quan_loncar|{cls}"]
        sh = e4["summary_by_cell"][f"ssh_graded|{cls}"]
        ps = e4["paired_comparisons"][cls]
        print(f"  [{cls}]")
        print(f"    QL  raw: Qh={ql['raw']['Q_harmonic']:8.1f}, C={ql['raw']['C_minkov_per_nm2']:.2e}, sig_lam={ql['raw']['sigma_lam_nm']:5.2f}nm, corr={ql['raw']['pt_corr']:.3f}")
        print(f"    SSH raw: Qh={sh['raw']['Q_harmonic']:8.1f}, C={sh['raw']['C_minkov_per_nm2']:.2e}, sig_lam={sh['raw']['sigma_lam_nm']:5.2f}nm, corr={sh['raw']['pt_corr']:.3f}")
        print(f"    QL  trk: Qh={ql['tracked']['Q_harmonic']:8.1f}, C={ql['tracked']['C_minkov_per_nm2']:.2e}, sig_lam={ql['tracked']['sigma_lam_nm']:5.2f}nm, corr={ql['tracked']['pt_corr']:.3f}")
        print(f"    SSH trk: Qh={sh['tracked']['Q_harmonic']:8.1f}, C={sh['tracked']['C_minkov_per_nm2']:.2e}, sig_lam={sh['tracked']['sigma_lam_nm']:5.2f}nm, corr={sh['tracked']['pt_corr']:.3f}")
        print(f"    Paired : {ps}")

    mc = e4["minkov_crossover"]
    print(f"\n=== E4 Minkov Combined-Budget Crossover ===")
    print(f"  Isotropic (sx=sy=sr): C_tot_QL={mc['c_tot_ql_per_nm2']:.2e}, C_tot_SSH={mc['c_tot_ssh_per_nm2']:.2e}, crossover sigma={mc['isotropic_xyr_crossover_nm']:.3f} nm")
    print(f"  High-sigma critical ratio (sigma_r / sigma_pos): {mc['asymptotic_critical_sigma_r_over_sigma_pos']:.3f}")
    for name, sc in e4["realistic_scenarios"].items():
        print(f"  {name:<48}: Q_QL={sc['Q_ql']:9.0f}, Q_SSH={sc['Q_ssh']:9.0f} ({sc['Q_ratio_ssh_over_ql']:.2f}x, P_SSH={100*sc['prob_ssh_wins_Q_boot']:.1f}%) | "
              f"sig_lam QL={sc['sigma_lam_pt_ql_nm']:.2f}nm vs SSH={sc['sigma_lam_pt_ssh_nm']:.2f}nm")

    e5 = summary["E5"]
    print(f"\n=== E5 Ring Closure (go={e5['e5_go']}) ===")
    for k in ("supercell_R5", "supercell_R8"):
        s = e5[k]
        print(f"  {k}: C={s['C_um']:.2f}um (R_eq={s['R_eq_um']:.2f}um), Q_A={s['Q_A']:.0f}@{s['lam_A_nm']:.2f}nm, "
              f"Q_B={s['Q_B']:.0f}@{s['lam_B_nm']:.2f}nm, dlam_AB={s['delta_lam_AB_nm']:.2f}nm")
    rg = e5["ring_R5"]
    print(f"  ring_R5: Q={rg['Q_primary']:.0f}@{rg['lam_primary_nm']:.2f}nm (dQh={rg['dQ_half_pct']:.1f}%), "
          f"B-like={rg['secondary_B_like']}, bare Q_bend={e5['e1_bare_ring_R5_sub_w05']['Q_bend']:.2e}")


def main():
    summary = dict(
        inventory=audit_inventory(),
        E1=analyze_e0_e1(),
        E2=analyze_e2(),
        E3=analyze_e3(),
        E4=analyze_e4(),
        E5=analyze_e5(),
    )
    out_path = os.path.join(HERE, "campaign_summary.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print_report(summary)
    print(f"\nWrote {os.path.relpath(out_path, REPO)}")


if __name__ == "__main__":
    main()
