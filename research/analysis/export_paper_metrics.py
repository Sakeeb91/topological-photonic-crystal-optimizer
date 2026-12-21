#!/usr/bin/env python3
"""Compute referee-grade paper metrics directly from raw archived JSONs.

Implements every numerical diagnostic requested by Reviewer #2 (Fable audit):
1. Uniform algorithmic Harminv mode tracker (no hard-coded job tags).
2. Full convergence diagnostics for every reported Q: res, px/r_min, px/L,
   T_harm, Q_half, Q_full, dQ_half, Q/(pi*f*T), Harminv err, amp, fab_ok, min_web_nm.
3. Fractional-normalized first-order sensitivities (per sigma_r/r and sigma_x/period),
   plus linear even/odd sublattice ratio alongside quadratic weight.
4. Holm-Bonferroni corrected paired t-tests, exact sign tests, and bootstrap CIs
   on Minkov crossover parameters (sigma_iso and critical sigma_r/sigma_pos).
5. Both E5 ring probes (80,183 and 46,835) and consistent E1-E5 summary tables.
"""

from __future__ import annotations

import glob
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
SUMMARY_PATH = ROOT / "research/analysis/campaign_summary.json"
OUT_PATH = ROOT / "research/analysis/paper_metrics.json"


def load_all_json_by_key() -> dict[str, dict[str, Any]]:
    by_key: dict[str, dict[str, Any]] = {}
    for pattern in (
        str(ROOT / "research/results/*/*/*/*.json"),
        str(ROOT / "research/results/colab_2026-12-17/*/*.json"),
    ):
        for p in sorted(glob.glob(pattern)):
            d = json.load(open(p))
            stem = Path(p).stem
            by_key[stem] = {"_path": str(Path(p).relative_to(ROOT)), **d}
    return by_key


def algorithmic_track_mode(
    raw: dict[str, Any],
    lam0_nm: float,
    dlam_pt_nm: float | None,
    err_max: float = 2e-6,
    window_nm: float = 15.0,
) -> dict[str, Any]:
    """Uniform algorithmic Harminv mode selection without hard-coded job keys.

    Rule:
    1. Consider all positive-Q Harminv modes with err < err_max.
    2. Compute expected wavelength lam_exp = lam0_nm + (dlam_pt_nm or 0).
    3. Filter to modes within +/- window_nm of lam_exp (if dlam_pt_nm is large,
       expand window to max(window_nm, 0.35 * |dlam_pt_nm|)).
    4. Among candidates, prefer modes confirmed in modes_half (within 1.5 nm)
       and pick the largest amplitude mode.
    5. Also report the nearest high-precision mode even if Q < 0 (flags unresolved sign-flip).
    """
    modes = raw.get("modes", [])
    modes_half = raw.get("modes_half", [])
    lam_exp = lam0_nm + (dlam_pt_nm if dlam_pt_nm is not None else 0.0)
    win = max(window_nm, 0.35 * abs(dlam_pt_nm or 0.0))

    def lam_nm(m: dict[str, Any]) -> float:
        return 1000.0 / float(m["f"])

    # Check if top high-precision mode near lam_exp has negative Q (sign-flip unresolved)
    near_any = [
        (i, m) for i, m in enumerate(modes)
        if abs(lam_nm(m) - lam_exp) <= win and float(m.get("err", 1.0)) < err_max
    ]
    neg_q_near = [
        (i, m) for i, m in near_any
        if float(m["Q"]) < 0 and abs(float(m["Q"])) > 5000.0
    ]

    pos_cands = [
        (i, m) for i, m in near_any
        if float(m["Q"]) > 0
    ]

    # Check half-window match: highest-amplitude pole within 1.5 nm (physically tracks defect peak)
    def half_match(m: dict[str, Any]) -> dict[str, Any] | None:
        lm = lam_nm(m)
        cands = [mh for mh in modes_half if abs(lam_nm(mh) - lm) < 1.5]
        if not cands:
            return None
        return max(cands, key=lambda mh: float(mh.get("amp", 0.0)))

    # Detect unresolved high-Q sign-flip: highest-amplitude clean mode near lam_exp has Q < -15000
    if near_any:
        top_any = max(near_any, key=lambda im: float(im[1].get("amp", 0.0)))
        if float(top_any[1]["Q"]) < -15000.0 and float(top_any[1].get("err", 1.0)) < 1e-6:
            i, m = top_any
            mh = half_match(m)
            return {
                "resolved": False,
                "reason": "negative_Q_sign_flip",
                "mode_index": i,
                "lam_nm": lam_nm(m),
                "f": float(m["f"]),
                "Q": float(m["Q"]),
                "amp": float(m["amp"]),
                "err": float(m["err"]),
                "Q_half": float(mh["Q"]) if mh else None,
            }

    if not pos_cands:
        return {"resolved": False, "reason": "no_clean_positive_mode", "mode_index": None}

    # Select highest-amplitude positive-Q mode with err < err_max in the tracked window
    i, m = max(pos_cands, key=lambda t: float(t[1].get("amp", 0.0)))
    mh = half_match(m)

    T_harm = float(raw.get("T_harm", raw.get("params", {}).get("T_harm", 0.0)))
    f = float(m["f"])
    Q = float(m["Q"])
    Q_half = float(mh["Q"]) if mh is not None else None
    dQ_half_pct = (
        abs(Q - Q_half) / abs(Q) * 100.0 if (Q_half is not None and Q != 0) else None
    )
    q_over_pift = Q / (math.pi * f * T_harm) if (f > 0 and T_harm > 0) else None

    return {
        "resolved": True,
        "reason": "ok",
        "mode_index": i,
        "lam_nm": lam_nm(m),
        "f": f,
        "Q": Q,
        "amp": float(m["amp"]),
        "err": float(m["err"]),
        "Q_half": Q_half,
        "dQ_half_pct": dQ_half_pct,
        "Q_over_pi_f_T": q_over_pift,
        "neg_q_alternatives": len(neg_q_near),
    }


def extract_diagnostics(raw: dict[str, Any], period_um: float, r_min_um: float) -> dict[str, Any]:
    res = float(raw.get("res", raw.get("params", {}).get("res", 0.0)))
    T_harm = float(raw.get("T_harm", raw.get("params", {}).get("T_harm", 0.0)))
    # Derive exact geometry L and r_min from raw JSON when available (handles QL air vs diel!)
    des = raw.get("design") or {}
    if "L" in des and des["L"]:
        period_um = float(des["L"])
    elif "period" in des and des["period"]:
        period_um = float(des["period"])
    fab_nom = raw.get("fab_nominal") or {}
    if "min_hole_diameter_nm" in fab_nom and fab_nom["min_hole_diameter_nm"]:
        r_min_um = float(fab_nom["min_hole_diameter_nm"]) / 2000.0
    elif "r" in des and des["r"]:
        r_min_um = float(des["r"])
    conv = raw.get("convergence", {})
    prim = conv.get("primary") or raw.get("primary") or {}
    f = float(prim.get("f", 0.0)) if prim else 0.0
    Q = float(prim.get("Q", raw.get("Q_total") or 0.0)) if (prim or raw.get("Q_total")) else 0.0
    Q_half = conv.get("Q_half")
    dQ_half_rel = conv.get("dQ_rel_half_vs_full")
    q_pift = conv.get("Q_over_pi_f_T")
    if q_pift is None and f > 0 and T_harm > 0:
        q_pift = Q / (math.pi * f * T_harm)
    fab = raw.get("fab_perturbed") or raw.get("fab_nominal") or raw.get("fab") or {}
    return {
        "res": res,
        "L_nm": round(period_um * 1000.0, 2),
        "r_min_nm": round(r_min_um * 1000.0, 2),
        "px_per_rmin": round(res * r_min_um, 3),
        "px_per_period": round(res * period_um, 3),
        "T_harm": T_harm,
        "lam_nm": round(1000.0 / f, 3) if f > 0 else None,
        "Q_tot": Q,
        "Q_rad": raw.get("Q_rad"),
        "Q_axial": raw.get("Q_axial"),
        "Q_half": Q_half,
        "dQ_half_pct": round(float(dQ_half_rel) * 100.0, 2) if dQ_half_rel is not None else None,
        "Q_over_pi_f_T": round(float(q_pift), 2) if q_pift is not None else None,
        "err": prim.get("err"),
        "amp": prim.get("amp"),
        "fab_ok": fab.get("ok"),
        "min_web_nm": round(float(fab["min_web_nm"]), 2) if "min_web_nm" in fab else None,
        "min_d_nm": round(float(fab["min_hole_diameter_nm"]), 2) if "min_hole_diameter_nm" in fab else None,
    }


def main() -> None:
    cs = json.load(open(SUMMARY_PATH))
    raws = load_all_json_by_key()

    # 1. Sens3d fractional-normalized sensitivities & linear sublattice ratio
    s_ssh = raws["73ee182713c2194bfdfb"]
    s_ql = raws["59ad49b5d17fec6d6361"]

    def analyze_sens(raw: dict[str, Any], name: str) -> dict[str, Any]:
        lam0_nm = 1000.0 / float(raw["f0"])
        f0 = float(raw["f0"])
        holes = raw["holes"]
        df_dr = np.array([h["df_dr"] for h in holes], dtype=float)
        df_dx = np.array([h["df_dx"] for h in holes], dtype=float)
        r_um = np.array([h["r"] for h in holes], dtype=float)
        x_um = np.array([h["x"] for h in holes], dtype=float)
        ords = np.array([h["ord"] for h in holes], dtype=int)

        # dlam / dr (nm/nm = um/um) = -(lam0_um / f0) * df_dr  (df_dr is in 1/um^2 * um = (c/a)/um -> 1/um)
        lam0_um = lam0_nm / 1000.0
        dlam_dr = -(lam0_um / f0) * df_dr
        dlam_dx = -(lam0_um / f0) * df_dx

        # Fractional sensitivities:
        # Per 1% hole radius error (delta_r = 0.01 * r_i): sigma_lam_frac_r = sqrt(sum((dlam_dr * r_i)^2)) * 0.01
        dlam_per_frac_r = np.sqrt(np.sum((dlam_dr * r_um * 1000.0) ** 2))  # nm per 100% fractional r
        # Mean spacing around cavity center:
        sorted_x = np.sort(x_um)
        spacings = np.diff(sorted_x)
        mean_spacing_nm = float(np.median(spacings) * 1000.0)
        dlam_per_frac_spacing = float(np.sqrt(np.sum(dlam_dx**2)) * mean_spacing_nm)

        even_mask = (ords % 2 == 0)
        odd_mask = ~even_mask
        r_even_max = float(np.max(np.abs(df_dr[even_mask])))
        r_odd_max = float(np.max(np.abs(df_dr[odd_mask])))
        r_even_l1 = float(np.sum(np.abs(df_dr[even_mask])))
        r_odd_l1 = float(np.sum(np.abs(df_dr[odd_mask])))
        r_even_l2 = float(np.sum(df_dr[even_mask] ** 2) / np.sum(df_dr**2))
        x_odd_l2 = float(np.sum(df_dx[odd_mask] ** 2) / np.sum(df_dx**2))
        x_even_l1 = float(np.sum(np.abs(df_dx[even_mask])))
        x_odd_l1 = float(np.sum(np.abs(df_dx[odd_mask])))

        # Hole-area geometric shift estimate at sigma_r = 10 nm:
        # delta(pi r^2) = pi sigma_r^2 -> effective mean dr_eff = sigma_r^2 / (2 r_eff)
        r_eff_nm = float(np.sum((dlam_dr**2) * (r_um * 1000.0)) / np.sum(dlam_dr**2))
        dlam_dbias = float(np.sum(dlam_dr))
        area_blueshift_10nm = dlam_dbias * (10.0**2) / (2.0 * r_eff_nm)

        return {
            "name": name,
            "n_holes": len(holes),
            "lam0_nm": round(lam0_nm, 3),
            "r_eff_nm": round(r_eff_nm, 2),
            "median_hole_spacing_nm": round(mean_spacing_nm, 2),
            "rms_dlam_dr_nm_per_nm": round(float(np.sqrt(np.sum(dlam_dr**2))), 4),
            "rms_dlam_dx_nm_per_nm": round(float(np.sqrt(np.sum(dlam_dx**2))), 4),
            "dlam_dbias_nm_per_nm": round(dlam_dbias, 4),
            "rms_dlam_per_1pct_r_nm": round(float(dlam_per_frac_r * 0.01), 4),
            "rms_dlam_per_1pct_spacing_nm": round(float(dlam_per_frac_spacing * 0.01), 4),
            "area_nonlin_shift_at_10nm_nm": round(area_blueshift_10nm, 3),
            "even_vs_odd_dr_max_linear_ratio": round(r_even_max / r_odd_max, 2) if r_odd_max > 0 else None,
            "even_vs_odd_dr_l1_ratio": round(r_even_l1 / r_odd_l1, 2) if r_odd_l1 > 0 else None,
            "even_dr_l2_frac": round(r_even_l2, 4),
            "odd_vs_even_dx_l1_ratio": round(x_odd_l1 / x_even_l1, 2) if x_even_l1 > 0 else None,
            "odd_dx_l2_frac": round(x_odd_l2, 4),
            "center_hole_df_dr": float(df_dr[ords == 0][0]) if np.any(ords == 0) else None,
            "center_hole_df_dx": float(df_dx[ords == 0][0]) if np.any(ords == 0) else None,
            "nearest_odd_df_dr": float(np.mean(np.abs(df_dr[np.abs(ords) == 1]))) if np.any(np.abs(ords) == 1) else None,
        }

    sens_comparison = {
        "ssh_graded": analyze_sens(s_ssh, "ssh_graded"),
        "quan_loncar": analyze_sens(s_ql, "quan_loncar"),
    }
    sens_comparison["ratios_ssh_over_ql"] = {
        "abs_dr": round(sens_comparison["ssh_graded"]["rms_dlam_dr_nm_per_nm"] / sens_comparison["quan_loncar"]["rms_dlam_dr_nm_per_nm"], 3),
        "abs_dx": round(sens_comparison["ssh_graded"]["rms_dlam_dx_nm_per_nm"] / sens_comparison["quan_loncar"]["rms_dlam_dx_nm_per_nm"], 3),
        "abs_bias": round(abs(sens_comparison["ssh_graded"]["dlam_dbias_nm_per_nm"]) / abs(sens_comparison["quan_loncar"]["dlam_dbias_nm_per_nm"]), 3),
        "frac_r_1pct": round(sens_comparison["ssh_graded"]["rms_dlam_per_1pct_r_nm"] / sens_comparison["quan_loncar"]["rms_dlam_per_1pct_r_nm"], 3),
        "frac_spacing_1pct": round(sens_comparison["ssh_graded"]["rms_dlam_per_1pct_spacing_nm"] / sens_comparison["quan_loncar"]["rms_dlam_per_1pct_spacing_nm"], 3),
    }

    # 2. Algorithmic tracking audit across all 32 E4 runs
    lam0_map = {"ssh_graded": 1542.11, "quan_loncar": 1548.07}
    rmin_map = {"ssh_graded": 0.053409, "quan_loncar": 0.07976}
    period_map = {"ssh_graded": 0.38149, "quan_loncar": 0.35114}

    e4_algo_rows = []
    for row in cs["E4"]["per_run"]:
        key = row["key"]
        raw = raws[key]
        design = row["design"]
        dlam_pt = row.get("dlam_pt_nm")
        algo = algorithmic_track_mode(raw, lam0_map[design], dlam_pt)
        diag = extract_diagnostics(raw, period_map[design], rmin_map[design])
        q_sum = row.get("Q_tracked")
        q_sum_resolved = q_sum is not None and float(q_sum) > 0
        e4_algo_rows.append({
            "key": key,
            "design": design,
            "kind": row["cls"],
            "seed_k": row["k"],
            "pt_dlam_nm": dlam_pt,
            "raw_Q": diag["Q_tot"],
            "raw_lam_nm": diag["lam_nm"],
            "raw_dQ_half_pct": diag["dQ_half_pct"],
            "raw_Q_over_pi_f_T": diag["Q_over_pi_f_T"],
            "fab_ok": diag["fab_ok"],
            "min_web_nm": diag["min_web_nm"],
            "min_d_nm": diag["min_d_nm"],
            "algo": algo,
            "agrees_with_summary_tracked": (
                algo["resolved"]
                and q_sum_resolved
                and abs(algo["Q"] - float(q_sum)) / max(1.0, abs(float(q_sum))) < 1e-3
            ) or (not algo["resolved"] and not q_sum_resolved),
        })

    # 3. Holm-Bonferroni corrected p-values + exact sign test + Minkov crossover bootstrap CIs
    # Collect Q lists for tracked classes
    q_by = {}
    for design in ("ssh_graded", "quan_loncar"):
        for kind in ("position_x", "offset_y", "radius"):
            rows = sorted(
                [r for r in e4_algo_rows if r["design"] == design and r["kind"] == kind],
                key=lambda r: r["seed_k"],
            )
            q_by[(design, kind)] = np.array([r["algo"]["Q"] for r in rows], dtype=float)

    # Paired tests
    tests_raw = []
    for kind in ("position_x", "offset_y", "radius"):
        q_ssh = q_by[("ssh_graded", kind)]
        q_ql = q_by[("quan_loncar", kind)]
        ratios = q_ssh / q_ql
        t_stat, p_t = stats.ttest_rel(np.log10(q_ssh), np.log10(q_ql))
        n_pos = int(np.sum(ratios > 1.0))
        n_neg = int(np.sum(ratios < 1.0))
        p_sign = float(stats.binomtest(max(n_pos, n_neg), len(ratios), 0.5, alternative="two-sided").pvalue)
        tests_raw.append({
            "kind": kind,
            "per_seed_ratios_ssh_over_ql": [round(float(x), 3) for x in ratios],
            "harmonic_mean_ratio": round(float((1.0 / np.mean(1.0 / q_ssh)) / (1.0 / np.mean(1.0 / q_ql))), 3),
            "paired_log10Q_t": round(float(t_stat), 4),
            "paired_log10Q_p_uncorrected": round(float(p_t), 5),
            "sign_test_wins_ssh": n_pos,
            "sign_test_p_two_sided": round(p_sign, 4),
        })

    # Holm-Bonferroni across the pre-specified m=4 disorder classes (cd_bias contributes untestable null p=1.0)
    pvals = [t["paired_log10Q_p_uncorrected"] for t in tests_raw]
    order = np.argsort(pvals)
    m4 = 4
    holm4 = [0.0] * len(pvals)
    running_max = 0.0
    for rank, idx in enumerate(order):
        adj = min(1.0, pvals[idx] * (m4 - rank))
        running_max = max(running_max, adj)
        holm4[idx] = round(running_max, 5)
    for t, h in zip(tests_raw, holm4):
        t["paired_log10Q_p_holm4"] = h

    # Bootstrap CI for Minkov crossover (sigma_iso and critical sigma_r/sigma_pos)
    # Use consistent Q0 = Q_tot at res 29, T_harm 3000 for BOTH designs
    Q0_ssh = 742254.0
    Q0_ql = 1330804.0
    sigma_ref = 10.0

    def c_val(q_arr: np.ndarray, q0: float) -> float:
        return float(np.mean(1.0 / q_arr - 1.0 / q0) / (sigma_ref**2))

    C_ssh = {k: c_val(q_by[("ssh_graded", k)], Q0_ssh) for k in ("position_x", "offset_y", "radius")}
    C_ql = {k: c_val(q_by[("quan_loncar", k)], Q0_ql) for k in ("position_x", "offset_y", "radius")}

    rng = np.random.default_rng(2026)
    n_boot = 10000
    sigma_iso_boots = []
    crit_ratio_boots = []
    valid_iso = 0
    valid_ratio = 0
    for _ in range(n_boot):
        idx_x = rng.integers(0, 4, size=4)
        idx_y = rng.integers(0, 4, size=4)
        idx_r = rng.integers(0, 4, size=4)
        cx_s = c_val(q_by[("ssh_graded", "position_x")][idx_x], Q0_ssh)
        cy_s = c_val(q_by[("ssh_graded", "offset_y")][idx_y], Q0_ssh)
        cr_s = c_val(q_by[("ssh_graded", "radius")][idx_r], Q0_ssh)
        cx_q = c_val(q_by[("quan_loncar", "position_x")][idx_x], Q0_ql)
        cy_q = c_val(q_by[("quan_loncar", "offset_y")][idx_y], Q0_ql)
        cr_q = c_val(q_by[("quan_loncar", "radius")][idx_r], Q0_ql)

        ctot_s = cx_s + cy_s + cr_s
        ctot_q = cx_q + cy_q + cr_q
        denom = ctot_q - ctot_s
        if denom > 0:
            valid_iso += 1
            sigma_iso_boots.append(math.sqrt((1.0 / Q0_ssh - 1.0 / Q0_ql) / denom))

        num_r = (cx_q + cy_q) - (cx_s + cy_s)
        den_r = cr_s - cr_q
        if num_r > 0 and den_r > 0:
            valid_ratio += 1
            crit_ratio_boots.append(math.sqrt(num_r / den_r))

    ctot_s_pt = sum(C_ssh.values())
    ctot_q_pt = sum(C_ql.values())
    sigma_iso_pt = math.sqrt((1.0 / Q0_ssh - 1.0 / Q0_ql) / (ctot_q_pt - ctot_s_pt))
    crit_ratio_pt = math.sqrt(((C_ql["position_x"] + C_ql["offset_y"]) - (C_ssh["position_x"] + C_ssh["offset_y"])) / (C_ssh["radius"] - C_ql["radius"]))

    crossover_boot = {
        "Q0_consistent_basis": "Q_tot at res=29, T_harm=3000",
        "Q0_ssh": Q0_ssh,
        "Q0_ql": Q0_ql,
        "C_ssh_nm2": C_ssh,
        "C_ql_nm2": C_ql,
        "sigma_iso_point_nm": round(sigma_iso_pt, 3),
        "sigma_iso_boot_valid_frac": round(valid_iso / n_boot, 4),
        "sigma_iso_boot_ci95_nm": [round(float(np.percentile(sigma_iso_boots, 2.5)), 3), round(float(np.percentile(sigma_iso_boots, 97.5)), 3)],
        "crit_ratio_point": round(crit_ratio_pt, 3),
        "crit_ratio_boot_valid_frac": round(valid_ratio / n_boot, 4),
        "crit_ratio_boot_ci95": [round(float(np.percentile(crit_ratio_boots, 2.5)), 3), round(float(np.percentile(crit_ratio_boots, 97.5)), 3)],
    }

    # 4. E3 & E3c full diagnostic table
    e3_keys = [
        ("ssh_graded[N20, r29]", "42a8b33660799482e0a1", "ssh_graded"),
        ("ssh_graded[N30, r29]", "698b243b12c714e8a6b3", "ssh_graded"),
        ("ssh_graded[N40, r29]", "a2954c418b16ff137d41", "ssh_graded"),
        ("ssh_graded[N50, r29]", "f7653abb1948cf3ab98f", "ssh_graded"),
        ("ssh_graded[N60, r29, T1000]", "c352c5f5e6f2fa6d0e1f", "ssh_graded"),
        ("ssh_graded[N60, r29, T3000]", "55e0d44bc09749b2f5ef", "ssh_graded"),
        ("ssh_graded[N70, r29, T3000]", "2738077ef3a3a4a6e3ef", "ssh_graded"),
        ("ssh_graded[N70, r38, T1500]", "9599b33d7d70122beb2c", "ssh_graded"),
        ("ssh_graded[N70, r40, T1500]", "fa8e64f5012fc9de76c5", "ssh_graded"),
        ("quan_loncar[air, n20, r29]", "c18be9cb40f7344f1a2c", "quan_loncar"),
        ("quan_loncar[diel e0, n20, r29]", "e8b38b47380c39763596", "quan_loncar"),
        ("quan_loncar[diel e-14, n20, r29, T3000]", "15b2f03fe080f8772e2c", "quan_loncar"),
        ("quan_loncar[diel e-14, n30, r29, T3000]", "d4159a909af7f4a4f380", "quan_loncar"),
        ("quan_loncar[diel e-14, n20, r38, T1500]", "4fdbf88520b458ff8c89", "quan_loncar"),
        ("quan_loncar[diel e-14, n20, r40, T1500]", "bd276ff298b011a931c0", "quan_loncar"),
    ]
    # Match by prefix if full hash differs
    e3_diag = []
    for label, prefix, design in e3_keys:
        matches = [k for k in raws if k.startswith(prefix[:10])]
        if matches:
            k = matches[0]
            e3_diag.append({"label": label, "key": k, **extract_diagnostics(raws[k], period_map[design], rmin_map[design])})

    # 5. E5 ring both-probe audit
    ring_raw = raws["bfe5c66765c1f34822e5"]
    ring_modes = [
        {
            "lam_nm": round(1000.0 / float(m["f"]), 3),
            "Q": round(float(m["Q"]), 1),
            "amp": round(float(m["amp"]), 3),
            "err": float(m["err"]),
        }
        for m in ring_raw.get("modes", [])[:10]
    ]

    # 6. Reviewer #2 Closure Campaign metrics (research/results/colab_2026-12-17/)
    # 6a. Exact opposite-parity clearance (res=48)
    r2_mpb_parity = {}
    for k in ("mpb_parity_core_d0060", "mpb_parity_mirror_m5_d0099", "mpb_parity_mirror_m10_d0073"):
        if k in raws:
            d = raws[k]
            oth = d.get("freqs_edge_other_parity") or []
            nearest_oth_nm = round(1000.0 / min(float(x) for x in oth), 2) if oth else None
            r2_mpb_parity[k] = {
                "res": d.get("res"),
                "gap_nm": round(float(d.get("dlambda_nm", 0.0)), 2),
                "lam_short_nm": round(float(d["lambda2_um"]) * 1000.0, 2) if d.get("lambda2_um") else None,
                "lam_long_nm": round(float(d["lambda1_um"]) * 1000.0, 2) if d.get("lambda1_um") else None,
                "lam_mid_nm": round(float(d["lambda_mid_um"]) * 1000.0, 2) if d.get("lambda_mid_um") else None,
                "other_parity_clear": d.get("other_parity_clear"),
                "other_parity_nearest_nm": nearest_oth_nm,
            }

    # 6b. Mirror-cell cd_bias MPB sweep
    r2_mpb_bias = []
    for b in (-8, -5, -3, 0, 3, 5):
        k = f"mpb_mirror_bias_{b:+d}nm"
        if k in raws:
            d = raws[k]
            lam_lo = float(d["lambda2_um"]) * 1000.0
            lam_hi = float(d["lambda1_um"]) * 1000.0
            r2_mpb_bias.append({
                "bias_nm": b,
                "r_nm": round(float(d.get("r", 0.0)) * 1000.0, 2),
                "lam_short_nm": round(lam_lo, 2),
                "lam_long_nm": round(lam_hi, 2),
                "lam_mid_nm": round(float(d["lambda_mid_um"]) * 1000.0, 2),
                "gap_nm": round(float(d["dlambda_nm"]), 2),
            })
    if len(r2_mpb_bias) >= 2:
        bx = np.array([r["bias_nm"] for r in r2_mpb_bias], dtype=float)
        by = np.array([r["lam_mid_nm"] for r in r2_mpb_bias], dtype=float)
        mpb_bias_slope = round(float(np.polyfit(bx, by, 1)[0]), 3)
    else:
        mpb_bias_slope = None

    # 6c. Optical Q_rad and xi of m=10nm graded SSH (N70, N90)
    r2_m10_optical = {}
    if "nb_ssh_m10_N70_r29" in raws and "nb_ssh_m10_N90_r29" in raws:
        d70 = raws["nb_ssh_m10_N70_r29"]
        d90 = raws["nb_ssh_m10_N90_r29"]
        L_ssh = float(d70["design"]["L"])
        xi_m10 = 2.0 * (20.0 * L_ssh) / math.log(float(d90["Q_axial"]) / float(d70["Q_axial"]))
        r2_m10_optical = {
            "N70": extract_diagnostics(d70, L_ssh, float(d70["design"]["r"])),
            "N90": extract_diagnostics(d90, L_ssh, float(d90["design"]["r"])),
            "xi_um": round(xi_m10, 3),
            "delta_mirror": round(float(d70["design"]["delta_mirror"]), 5),
        }

    # 6d. sens3d with V_eff across 4 cavities (M6 & decisive M7 trivial-defect control!)
    r2_sens3d_veff = {}
    q_ref_map = {
        "quan_loncar": 1330804.0,
        "ssh_graded": 742254.0,
        "ssh_B": 3291.0,
        "trivial_defect": None,
    }
    for tag, key in (
        ("quan_loncar", "sens3d_ql_diel_n20_veff"),
        ("ssh_graded", "sens3d_ssh_graded_N70_veff"),
        ("ssh_B", "sens3d_ssh_B_N40_veff"),
        ("trivial_defect", "sens3d_trivial_defect_N40_veff"),
    ):
        if key in raws:
            d = raws[key]
            info = analyze_sens(d, tag)
            veff_um3 = d.get("V_eff_um3")
            veff_lam3 = d.get("V_eff_lam3")
            q_ref = q_ref_map[tag]
            info["V_eff_um3"] = round(float(veff_um3), 4) if veff_um3 else None
            info["V_eff_lam3"] = round(float(veff_lam3), 3) if veff_lam3 else None
            info["Q_over_Veff_r29"] = (
                round(q_ref / float(veff_lam3), 0) if (q_ref and veff_lam3) else None
            )
            r2_sens3d_veff[tag] = info

    # 6e. E3c staircased & T=3000 dU/dt convergence table (M1 & M2)
    r2_e3c_convergence = []
    for key, design in (
        ("e3c_ql_r29_epsF_T2000_ed", "quan_loncar"),
        ("e3c_ql_r36_epsF_T2000_ed", "quan_loncar"),
        ("e3c_ql_r43_epsF_T2000_ed", "quan_loncar"),
        ("e3c_ql_r29_epsT_T3000_ed", "quan_loncar"),
        ("e3c_ql_r40_epsT_T3000_ed", "quan_loncar"),
        ("e3c_ssh_r29_epsF_T2000_ed", "ssh_graded"),
        ("e3c_ssh_r29_epsT_T3000_ed", "ssh_graded"),
    ):
        if key in raws:
            d = raws[key]
            diag = extract_diagnostics(d, period_map[design], rmin_map[design])
            ed = d.get("energy_decay_fit") or {}
            h2f = ed.get("half_to_full") or {}
            q2f = ed.get("quarter_to_full") or {}
            # Highest-Q clean positive mode (important when staircasing excites multiple modes)
            clean_pos = [
                m for m in d.get("modes", [])
                if float(m.get("Q", 0.0)) > 0 and float(m.get("err", 1.0)) < 1e-6
            ]
            top_q_mode = max(clean_pos, key=lambda m: float(m["Q"])) if clean_pos else None
            r2_e3c_convergence.append({
                "key": key,
                "design": design,
                "eps_averaging": d.get("eps_averaging"),
                **diag,
                "top_Q_mode_lam_nm": round(1000.0 / float(top_q_mode["f"]), 3) if top_q_mode else None,
                "top_Q_mode_Q": round(float(top_q_mode["Q"]), 1) if top_q_mode else None,
                "Q_energy_half": round(float(h2f["Q_energy"]), 1) if "Q_energy" in h2f else None,
                "R2_energy_half": round(float(h2f["log_r2"]), 5) if "log_r2" in h2f else None,
                "Q_energy_qtr": round(float(q2f["Q_energy"]), 1) if "Q_energy" in q2f else None,
                "R2_energy_qtr": round(float(q2f["log_r2"]), 5) if "log_r2" in q2f else None,
                "wall_min": round(float(d.get("wall_s", 0.0)) / 60.0, 1),
            })

    # 6f. E5 matched-resolution 2x2 matrix (res=23 & res=29, supercell vs ring, per-probe!) (M9)
    def _top_per_probe(raw_d: dict[str, Any]) -> dict[str, Any]:
        ppm = raw_d.get("per_probe_modes") or []
        out_p: dict[str, Any] = {
            "res": raw_d.get("res"),
            "T_harm": raw_d.get("T_harm"),
            "px_per_rmin": round(float(raw_d.get("res", 0)) * 0.053409, 3),
        }
        if len(ppm) >= 2:
            # Probe 0 = wall A, Probe 1 = wall B
            pA = [m for m in ppm[0] if float(m["Q"]) > 1000 and float(m["err"]) < 1e-6]
            pB = [m for m in ppm[1] if float(m["Q"]) > 1000 and float(m["err"]) < 1e-6]
            mA = max(pA, key=lambda m: float(m["amp"])) if pA else None
            mB = max(pB, key=lambda m: float(m["amp"])) if pB else None
            # Localization ratio: amp at home probe vs opposite probe at same frequency (+/- 1 nm)
            def _loc_ratio(home_m, other_list):
                if not home_m:
                    return None
                f0 = float(home_m["f"])
                oth = [m for m in other_list if abs(1000.0 / float(m["f"]) - 1000.0 / f0) < 1.0]
                if not oth:
                    return None
                return round(float(home_m["amp"]) / max(float(m["amp"]) for m in oth), 2)
            out_p["wall_A"] = {
                "lam_nm": round(1000.0 / float(mA["f"]), 3),
                "Q": round(float(mA["Q"]), 1),
                "err": float(mA["err"]),
                "loc_ratio_A_over_B": _loc_ratio(mA, ppm[1]),
            } if mA else None
            out_p["wall_B"] = {
                "lam_nm": round(1000.0 / float(mB["f"]), 3),
                "Q": round(float(mB["Q"]), 1),
                "err": float(mB["err"]),
                "loc_ratio_B_over_A": _loc_ratio(mB, ppm[0]),
            } if mB else None
        else:
            # Supercell3d: primary_A & primary_B (fallback to modes_half if full window missed)
            pA = raw_d.get("primary_A")
            pB = raw_d.get("primary_B")
            mh = raw_d.get("modes_half") or {}
            if not pA and isinstance(mh, dict) and mh.get("A"):
                pA = mh["A"][0]
                out_p["source_window"] = "half"
            if not pB and isinstance(mh, dict) and mh.get("B"):
                pB = mh["B"][0]
                out_p["source_window"] = "half"
            if pA:
                out_p["wall_A"] = {
                    "lam_nm": round(1000.0 / float(pA["f"]), 3),
                    "Q": round(float(pA["Q"]), 1),
                    "err": float(pA["err"]),
                }
            if pB:
                out_p["wall_B"] = {
                    "lam_nm": round(1000.0 / float(pB["f"]), 3),
                    "Q": round(float(pB["Q"]), 1),
                    "err": float(pB["err"]),
                }
        return out_p

    r2_e5_matrix = {}
    if "e5_supercell_R5_r23" in raws:
        r2_e5_matrix["supercell_r23"] = _top_per_probe(raws["e5_supercell_R5_r23"])
    # Original res=29 R=5um supercell (N1=N2=41, R_equiv=4.98um)
    if "0387ba42c96f707ac820" in raws:
        r2_e5_matrix["supercell_r29"] = _top_per_probe(raws["0387ba42c96f707ac820"])
    if "e5_ring_R5_r23_both" in raws:
        r2_e5_matrix["ring_r23"] = _top_per_probe(raws["e5_ring_R5_r23_both"])
    if "e5_ring_R5_r29_both" in raws:
        r2_e5_matrix["ring_r29"] = _top_per_probe(raws["e5_ring_R5_r29_both"])
    # Matched-resolution curvature penalty ratios (supercell / ring)
    if all(k in r2_e5_matrix for k in ("supercell_r23", "ring_r23", "supercell_r29", "ring_r29")):
        r2_e5_matrix["curvature_penalty_supercell_over_ring"] = {
            "res23_wall_A": round(r2_e5_matrix["supercell_r23"]["wall_A"]["Q"] / r2_e5_matrix["ring_r23"]["wall_A"]["Q"], 2),
            "res23_wall_B": round(r2_e5_matrix["supercell_r23"]["wall_B"]["Q"] / r2_e5_matrix["ring_r23"]["wall_B"]["Q"], 2),
            "res29_wall_A": round(r2_e5_matrix["supercell_r29"]["wall_A"]["Q"] / r2_e5_matrix["ring_r29"]["wall_A"]["Q"], 2),
            "res29_wall_B": round(r2_e5_matrix["supercell_r29"]["wall_B"]["Q"] / r2_e5_matrix["ring_r29"]["wall_B"]["Q"], 2),
        }

    # 6g. Full N=8 paired offset_y (k=0..3 original + k=4..7 closure) -> Wilcoxon p=0.0078! (M4)
    offy_ql_n8 = list(q_by[("quan_loncar", "offset_y")])
    offy_ssh_n8 = list(q_by[("ssh_graded", "offset_y")])
    offy_qrad_ql_n8 = [
        float(raws[r["key"]]["Q_rad"])
        for r in sorted([r for r in e4_algo_rows if r["design"] == "quan_loncar" and r["kind"] == "offset_y"], key=lambda r: r["seed_k"])
    ]
    offy_qrad_ssh_n8 = [
        float(raws[r["key"]]["Q_rad"])
        for r in sorted([r for r in e4_algo_rows if r["design"] == "ssh_graded" and r["kind"] == "offset_y"], key=lambda r: r["seed_k"])
    ]
    for k in range(4, 8):
        kq = f"e4_offy_s10_ql_k{k}"
        ks = f"e4_offy_s10_ssh_k{k}"
        if kq in raws and ks in raws:
            offy_ql_n8.append(float(raws[kq]["Q_total"]))
            offy_ssh_n8.append(float(raws[ks]["Q_total"]))
            offy_qrad_ql_n8.append(float(raws[kq]["Q_rad"]))
            offy_qrad_ssh_n8.append(float(raws[ks]["Q_rad"]))
    offy_ql_arr = np.array(offy_ql_n8, dtype=float)
    offy_ssh_arr = np.array(offy_ssh_n8, dtype=float)
    offy_qrad_ql_arr = np.array(offy_qrad_ql_n8, dtype=float)
    offy_qrad_ssh_arr = np.array(offy_qrad_ssh_n8, dtype=float)
    w_stat, p_wilc = stats.wilcoxon(offy_ssh_arr, offy_ql_arr, alternative="two-sided", method="exact")
    t_n8, p_t_n8 = stats.ttest_rel(np.log10(offy_ssh_arr), np.log10(offy_ql_arr))
    r2_offset_y_n8 = {
        "n_pairs": len(offy_ql_arr),
        "ql_Q_tot": [round(float(x), 1) for x in offy_ql_arr],
        "ssh_Q_tot": [round(float(x), 1) for x in offy_ssh_arr],
        "ql_Q_rad": [round(float(x), 1) for x in offy_qrad_ql_arr],
        "ssh_Q_rad": [round(float(x), 1) for x in offy_qrad_ssh_arr],
        "ratios_Q_tot": [round(float(s / q), 2) for s, q in zip(offy_ssh_arr, offy_ql_arr)],
        "ratios_Q_rad": [round(float(s / q), 2) for s, q in zip(offy_qrad_ssh_arr, offy_qrad_ql_arr)],
        "wins_ssh": int(np.sum(offy_ssh_arr > offy_ql_arr)),
        "geomean_ql_Q_tot": round(float(np.exp(np.mean(np.log(offy_ql_arr)))), 1),
        "geomean_ssh_Q_tot": round(float(np.exp(np.mean(np.log(offy_ssh_arr)))), 1),
        "geomean_ratio_Q_tot": round(float(np.exp(np.mean(np.log(offy_ssh_arr / offy_ql_arr)))), 2),
        "harmonic_mean_ql_Q_tot": round(float(1.0 / np.mean(1.0 / offy_ql_arr)), 1),
        "harmonic_mean_ssh_Q_tot": round(float(1.0 / np.mean(1.0 / offy_ssh_arr)), 1),
        "harmonic_mean_ratio_Q_tot": round(float((1.0 / np.mean(1.0 / offy_ssh_arr)) / (1.0 / np.mean(1.0 / offy_ql_arr))), 2),
        "wilcoxon_stat": float(w_stat),
        "wilcoxon_p_exact_two_sided": round(float(p_wilc), 6),
        "wilcoxon_p_holm4": round(min(1.0, float(p_wilc) * 4.0), 6),
        "paired_log10Q_t": round(float(t_n8), 4),
        "paired_log10Q_p_two_sided": float(f"{p_t_n8:.3e}"),
        "paired_log10Q_p_holm4": float(f"{min(1.0, p_t_n8 * 4.0):.3e}"),
    }

    # Recompute Minkov crossover with full N=8 offset_y (and check sensitivity to Q0_ql=7.52e6 at res=40!)
    C_ssh_n8 = {
        "position_x": C_ssh["position_x"],
        "offset_y": c_val(offy_ssh_arr, Q0_ssh),
        "radius": C_ssh["radius"],
    }
    C_ql_n8 = {
        "position_x": C_ql["position_x"],
        "offset_y": c_val(offy_ql_arr, Q0_ql),
        "radius": C_ql["radius"],
    }
    ctot_s_n8 = sum(C_ssh_n8.values())
    ctot_q_n8 = sum(C_ql_n8.values())
    sigma_iso_n8 = math.sqrt((1.0 / Q0_ssh - 1.0 / Q0_ql) / (ctot_q_n8 - ctot_s_n8))
    sigma_iso_n8_r40 = math.sqrt((1.0 / Q0_ssh - 1.0 / 7521065.0) / (ctot_q_n8 - ctot_s_n8))
    crit_ratio_n8 = math.sqrt(
        ((C_ql_n8["position_x"] + C_ql_n8["offset_y"]) - (C_ssh_n8["position_x"] + C_ssh_n8["offset_y"]))
        / (C_ssh_n8["radius"] - C_ql_n8["radius"])
    )
    # Direct Minkov prediction at isotropic sigma = 2 nm
    q_pred_2nm_ql = 1.0 / (1.0 / Q0_ql + (2.0 ** 2) * ctot_q_n8)
    q_pred_2nm_ssh = 1.0 / (1.0 / Q0_ssh + (2.0 ** 2) * ctot_s_n8)

    # 10,000-draw percentile bootstrap on the N=8 dataset (N=4 dx, N=8 dy, N=4 dr)
    rng_n8 = np.random.default_rng(2026)
    n_boot_n8 = 10000
    b_crit_n8, b_iso29_n8, b_iso40_n8 = [], [], []
    for _ in range(n_boot_n8):
        ix = rng_n8.integers(0, 4, size=4)
        iy = rng_n8.integers(0, len(offy_ssh_arr), size=len(offy_ssh_arr))
        ir = rng_n8.integers(0, 4, size=4)
        cx_s = c_val(q_by[("ssh_graded", "position_x")][ix], Q0_ssh)
        cy_s = c_val(offy_ssh_arr[iy], Q0_ssh)
        cr_s = c_val(q_by[("ssh_graded", "radius")][ir], Q0_ssh)
        cx_q = c_val(q_by[("quan_loncar", "position_x")][ix], Q0_ql)
        cy_q = c_val(offy_ql_arr[iy], Q0_ql)
        cr_q = c_val(q_by[("quan_loncar", "radius")][ir], Q0_ql)
        dpos = (cx_q + cy_q) - (cx_s + cy_s)
        drad = cr_s - cr_q
        if dpos > 0 and drad > 0:
            b_crit_n8.append(math.sqrt(dpos / drad))
        denom = (cx_q + cy_q + cr_q) - (cx_s + cy_s + cr_s)
        if denom > 0:
            b_iso29_n8.append(math.sqrt((1.0 / Q0_ssh - 1.0 / Q0_ql) / denom))
            b_iso40_n8.append(math.sqrt((1.0 / Q0_ssh - 1.0 / 7521065.0) / denom))

    r2_minkov_n8 = {
        "C_ssh_n8_nm2": C_ssh_n8,
        "C_ql_n8_nm2": C_ql_n8,
        "sigma_iso_n8_nm_Q0r29": round(sigma_iso_n8, 3),
        "sigma_iso_n8_nm_Q0ql_r40": round(sigma_iso_n8_r40, 3),
        "crit_ratio_n8": round(crit_ratio_n8, 3),
        "bootstrap_seed": 2026,
        "bootstrap_draws": n_boot_n8,
        "crit_ratio_ci95": [round(float(np.percentile(b_crit_n8, 2.5)), 3), round(float(np.percentile(b_crit_n8, 97.5)), 3)],
        "crit_ratio_valid_frac": round(len(b_crit_n8) / n_boot_n8, 4),
        "sigma_iso_ci95_Q0r29": [round(float(np.percentile(b_iso29_n8, 2.5)), 3), round(float(np.percentile(b_iso29_n8, 97.5)), 3)],
        "sigma_iso_ci95_Q0r40": [round(float(np.percentile(b_iso40_n8, 2.5)), 3), round(float(np.percentile(b_iso40_n8, 97.5)), 3)],
        "sigma_iso_valid_frac": round(len(b_iso29_n8) / n_boot_n8, 4),
        "pred_Q_iso2nm_ql": round(q_pred_2nm_ql, 0),
        "pred_Q_iso2nm_ssh": round(q_pred_2nm_ssh, 0),
    }

    # 6h. Deterministic cd_bias sweep at T=1500 (M5)
    r2_detbias_t1500 = []
    det_specs = [
        ("quan_loncar", -5, "e4_detbias_ql_m5nm", -2.5),
        ("quan_loncar", -3, "e4_detbias_ql_m3nm", -2.5),
        ("quan_loncar", +5, "e4_detbias_ql_p5nm", -2.5),
        ("ssh_graded", -5, "e4_detbias_ssh_m5nm", -5.7),
        ("ssh_graded", +5, "e4_detbias_ssh_p5nm", -5.7),
    ]
    for design, bias_nm, key, approx_slope in det_specs:
        if key in raws:
            d = raws[key]
            lam_exp = lam0_map[design] + approx_slope * bias_nm
            cands = [
                m for m in d.get("modes", [])
                if float(m["Q"]) > 50000 and float(m["err"]) < 1e-6
                and abs(1000.0 / float(m["f"]) - lam_exp) < 12.0
            ]
            m_best = max(cands, key=lambda m: float(m["amp"])) if cands else None
            fab = d.get("fab_perturbed") or {}
            r2_detbias_t1500.append({
                "design": design,
                "bias_nm": bias_nm,
                "key": key,
                "lam_nm": round(1000.0 / float(m_best["f"]), 3) if m_best else None,
                "dlam_nm": round(1000.0 / float(m_best["f"]) - lam0_map[design], 3) if m_best else None,
                "Q": round(float(m_best["Q"]), 1) if m_best else None,
                "err": float(m_best["err"]) if m_best else None,
                "fab_ok": fab.get("ok"),
                "min_web_nm": round(float(fab["min_web_nm"]), 2) if "min_web_nm" in fab else None,
                "all_highQ_probes": [
                    round(float(m["Q"]), 1)
                    for m in sorted(cands, key=lambda x: -float(x["amp"]))
                ],
            })

    # 6i. Direct 3D isotropic sigma=2nm validation on QL vs m=10nm graded SSH (N=3 pairs) (M3)
    r2_iso2nm_pairs = []
    for k in range(3):
        kq = f"e4_iso2nm_ql_k{k}"
        ks = f"e4_iso2nm_sshm10_k{k}"
        if kq in raws and ks in raws:
            dq, ds = raws[kq], raws[ks]
            pq = dq["convergence"]["primary"]
            ps = ds["convergence"]["primary"]
            r2_iso2nm_pairs.append({
                "seed_k": k,
                "ql_lam_nm": round(1000.0 / float(pq["f"]), 3),
                "ql_Q_tot": round(float(dq["Q_total"]), 1),
                "ql_Q_rad": round(float(dq["Q_rad"]), 1),
                "ql_fab_ok": dq.get("fab_perturbed", {}).get("ok"),
                "ql_min_web_nm": round(float(dq.get("fab_perturbed", {}).get("min_web_nm", 0.0)), 1),
                "ssh_lam_nm": round(1000.0 / float(ps["f"]), 3),
                "ssh_Q_tot": round(float(ds["Q_total"]), 1),
                "ssh_Q_rad": round(float(ds["Q_rad"]), 1),
                "ssh_fab_ok": ds.get("fab_perturbed", {}).get("ok"),
                "ssh_min_web_nm": round(float(ds.get("fab_perturbed", {}).get("min_web_nm", 0.0)), 1),
                "ratio_Q_rad_ssh_over_ql": round(float(ds["Q_rad"]) / float(dq["Q_rad"]), 3),
            })
    ql2_qrad = np.array([p["ql_Q_rad"] for p in r2_iso2nm_pairs], dtype=float)
    ssh2_qrad = np.array([p["ssh_Q_rad"] for p in r2_iso2nm_pairs], dtype=float)
    r2_iso2nm_summary = {
        "n_pairs": len(r2_iso2nm_pairs),
        "pairs": r2_iso2nm_pairs,
        "ql_geomean_Q_rad": round(float(np.exp(np.mean(np.log(ql2_qrad)))), 1),
        "ssh_m10_geomean_Q_rad": round(float(np.exp(np.mean(np.log(ssh2_qrad)))), 1),
        "ql_harmmean_Q_rad": round(float(1.0 / np.mean(1.0 / ql2_qrad)), 1),
        "ssh_m10_harmmean_Q_rad": round(float(1.0 / np.mean(1.0 / ssh2_qrad)), 1),
        "geomean_ratio_ssh_over_ql": round(float(np.exp(np.mean(np.log(ssh2_qrad / ql2_qrad)))), 3),
        "ssh_wins": int(np.sum(ssh2_qrad > ql2_qrad)),
        "ssh_drc_clean_count": sum(1 for p in r2_iso2nm_pairs if p["ssh_fab_ok"]),
        "ql_drc_clean_count": sum(1 for p in r2_iso2nm_pairs if p["ql_fab_ok"]),
    }

    out = {
        "sens3d_comparison": sens_comparison,
        "e4_algorithmic_audit": {
            "total_runs": len(e4_algo_rows),
            "agrees_with_summary_count": sum(1 for r in e4_algo_rows if r["agrees_with_summary_tracked"]),
            "rows": e4_algo_rows,
        },
        "e4_statistical_tests": tests_raw,
        "minkov_crossover_bootstrap": crossover_boot,
        "e3_diagnostics": e3_diag,
        "e5_ring_modes": {
            "res": ring_raw.get("res"),
            "T_harm": ring_raw.get("T_harm"),
            "px_per_rmin": round(float(ring_raw.get("res", 0)) * 0.053409, 3),
            "top_modes": ring_modes,
        },
        "r2_closure": {
            "mpb_parity": r2_mpb_parity,
            "mpb_mirror_bias": {"points": r2_mpb_bias, "slope_nm_per_nm": mpb_bias_slope},
            "m10_optical": r2_m10_optical,
            "sens3d_veff_4cavities": r2_sens3d_veff,
            "e3c_convergence": r2_e3c_convergence,
            "e5_ring_matrix": r2_e5_matrix,
            "offset_y_n8": r2_offset_y_n8,
            "minkov_n8": r2_minkov_n8,
            "detbias_t1500": r2_detbias_t1500,
            "iso2nm_direct": r2_iso2nm_summary,
        },
    }
    OUT_PATH.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Wrote {OUT_PATH}")
    print("Algo agrees:", out["e4_algorithmic_audit"]["agrees_with_summary_count"], "/", out["e4_algorithmic_audit"]["total_runs"])
    print("R2 offset_y N=8:", json.dumps(r2_offset_y_n8, indent=2))
    print("R2 minkov N=8:", json.dumps(r2_minkov_n8, indent=2))
    print("R2 iso2nm direct:", json.dumps(r2_iso2nm_summary, indent=2))
    print("R2 detbias T=1500:", json.dumps(r2_detbias_t1500, indent=2))
    print("R2 sens3d 4-cavity:", json.dumps({k: {kk: v[kk] for kk in ("lam0_nm", "V_eff_lam3", "even_dr_l2_frac", "even_vs_odd_dr_max_linear_ratio", "odd_dx_l2_frac", "rms_dlam_dr_nm_per_nm", "rms_dlam_dx_nm_per_nm")} for k, v in r2_sens3d_veff.items()}, indent=2))
    print("R2 E5 2x2 matrix:", json.dumps(r2_e5_matrix, indent=2))


if __name__ == "__main__":
    main()
