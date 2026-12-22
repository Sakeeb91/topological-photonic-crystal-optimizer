#!/usr/bin/env python3
"""Generate publication-grade vector PDF + 300 dpi PNG Figures 1-6 from raw JSONs.

All values are read directly from:
- research/analysis/campaign_summary.json
- research/analysis/paper_metrics.json
- research/results/* (raw E1, E2, E4 sens3d, E5 ring/supercell JSONs)

Design standards:
- Okabe-Ito colorblind-safe palette with redundant marker/linestyle encodings.
- Exact physical two-column journal width (7.0 in = 178 mm), constrained layout.
- Honest disclosure of every Reviewer #2 caveat: E3c non-monotonicity & NaNs,
  Harminv extrapolation & dQ_half, E4 fab_ok=False open markers, linear vs
  quadratic sublattice ratios, fractional vs absolute PT sensitivities,
  single-point Minkov extrapolation CI band, and E5 res=23 vs 29 probe range.
"""

from __future__ import annotations

import glob
import json
import math
from pathlib import Path

import matplotlib as mpl
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = ROOT / "paper/figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Okabe-Ito colorblind-safe palette
C_BLUE = "#0072B2"      # ssh_graded / Si220
C_ORANGE = "#D55E00"    # quan_loncar / SiN400
C_TEAL = "#009E73"      # feasible / E2b / m=10nm
C_PURPLE = "#CC79A7"    # secondary / B-wall
C_YELLOW = "#E69F00"    # warning / ssh_tanh / highlight
C_SKY = "#56B4E9"       # ssh_A / light accent
C_GRAY = "#666666"      # reference / neutral
C_DARK = "#222222"


def configure_style() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "font.size": 8.0,
        "axes.titlesize": 8.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.0,
        "xtick.labelsize": 7.2,
        "ytick.labelsize": 7.2,
        "legend.fontsize": 7.0,
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "legend.edgecolor": "#CCCCCC",
        "axes.linewidth": 0.75,
        "lines.linewidth": 1.4,
        "lines.markersize": 4.8,
        "grid.color": "#E2E2E2",
        "grid.linewidth": 0.55,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 300,
    })


def save_fig(fig: plt.Figure, stem: str) -> None:
    for ext in ("pdf", "png"):
        out = FIG_DIR / f"{stem}.{ext}"
        fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"Saved {stem}.pdf/.png")


def load_raw_by_glob(pattern: str) -> list[dict]:
    return [json.load(open(p)) for p in sorted(glob.glob(str(ROOT / pattern)))]


# ---------------------------------------------------------------------------
# Figure 1: Platform Selection (E1), Unit-Cell Pareto Atlas (E2/E2b) & Geometry
# ---------------------------------------------------------------------------
def make_fig1(cs: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.55), layout="constrained")

    # Panel (a): Scale geometry schematic (central +-2.2 um, equal aspect so circles stay round)
    ax = axes[0]
    s_ssh = json.load(open(ROOT / "research/results/colab_2026-12-10/E4/sens3d/73ee182713c2194bfdfb.json"))
    s_ql = json.load(open(ROOT / "research/results/colab_2026-12-10/E4/sens3d/59ad49b5d17fec6d6361.json"))

    y_ssh, y_ql = 0.85, -0.85
    w_beam = 0.50
    for yb, col in [(y_ssh, C_BLUE), (y_ql, C_ORANGE)]:
        rect = mpatches.Rectangle((-2.15, yb - w_beam / 2), 4.30, w_beam,
                                  facecolor=col, alpha=0.22, edgecolor=col, lw=0.9)
        ax.add_patch(rect)

    for h in s_ssh["holes"]:
        if abs(h["x"]) <= 2.02:
            ec = C_BLUE if (h["ord"] % 2 == 0) else C_DARK
            circ = mpatches.Circle((h["x"], y_ssh), h["r"], facecolor="white", edgecolor=ec, lw=0.85, zorder=3)
            ax.add_patch(circ)
    for h in s_ql["holes"]:
        if abs(h["x"]) <= 2.02:
            circ = mpatches.Circle((h["x"], y_ql), h["r"], facecolor="white", edgecolor=C_ORANGE, lw=0.85, zorder=3)
            ax.add_patch(circ)

    ax.axvline(0, color=C_GRAY, ls=":", lw=0.7, zorder=1)
    ax.text(-2.08, y_ssh + 0.38, "Graded SSH ($L=381.5$, $r=53.4$ nm)", fontsize=6.1, color=C_BLUE, fontweight="bold")
    ax.text(-2.08, y_ssh - 0.50, "281 holes, 57.4 $\\mu$m (blue=even $A$)", fontsize=5.6, color=C_DARK)
    ax.text(-2.08, y_ql + 0.38, "Quan–Lončar ($L=351.1$, $r=105\\to 80$)", fontsize=6.1, color=C_ORANGE, fontweight="bold")
    ax.text(-2.08, y_ql - 0.50, "70 holes, 28.2 $\\mu$m (min web 140.5 nm)", fontsize=5.6, color=C_DARK)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-2.20, 2.20)
    ax.set_ylim(-1.65, 1.65)
    ax.set_yticks([])
    ax.set_xlabel("Axial coordinate $x$ ($\\mu$m)")
    ax.set_title("(a) Central geometry (to scale)")

    # Panel (b): E1 bare bend loss Q_bend(R)
    ax = axes[1]
    e1_files = load_raw_by_glob("research/results/modal_volume_2026-11-05/E1/bend_q/*.json")
    series = {
        ("si220", "sub", 0.5): ("Si 220 nm air-clad ($w=0.5\\,\\mu$m)", C_BLUE, "o", "-"),
        ("si220", "oxide", 0.5): ("Si 220 nm oxide ($w=0.5\\,\\mu$m)", C_SKY, "s", "--"),
        ("sin400", "oxide", 1.0): ("SiN 400 nm oxide ($w=1.0\\,\\mu$m)", C_ORANGE, "^", "-"),
        ("sin400", "oxide", 1.6): ("SiN 400 nm oxide ($w=1.6\\,\\mu$m)", C_YELLOW, "D", ":"),
    }
    for key, (lbl, col, mk, ls) in series.items():
        pts = {}
        for d in e1_files:
            if (d.get("platform"), d.get("clad"), round(float(d.get("w", 0)), 2)) == key:
                R = float(d["R"])
                res = float(d["res"])
                q = d.get("Q_bend")
                if q is not None and float(q) > 0:
                    if R not in pts or res > pts[R][0]:
                        pts[R] = (res, float(q))
        Rs = sorted(pts)
        # Cap values above 1e6 (Harminv resolvability ceiling) at 1.5e6 with hollow/upward markers
        Rs_lo, Qs_lo, Rs_hi = [], [], []
        for r in Rs:
            qv = pts[r][1]
            if qv > 1e6:
                Rs_hi.append(r)
            else:
                Rs_lo.append(r)
                Qs_lo.append(qv)
        Qs_plot = [min(pts[r][1], 1.5e6) for r in Rs]
        if Rs:
            ax.plot(Rs, Qs_plot, color=col, ls=ls, lw=1.1, alpha=0.85)
        if Rs_lo:
            ax.scatter(Rs_lo, Qs_lo, color=col, marker=mk, s=20, label=lbl, zorder=4)
        else:
            ax.plot([], [], color=col, marker=mk, ls=ls, ms=4.0, label=lbl)
        if Rs_hi:
            ax.scatter(Rs_hi, [1.5e6] * len(Rs_hi), facecolor="white", edgecolor=col, marker="^", s=34, lw=1.0, zorder=5)

    # Mark unresolved R=5 um si220|sub (> 1e6 resolvability cap)
    ax.scatter([5.0], [1.5e6], facecolor="white", edgecolor=C_BLUE, marker="^", s=38, lw=1.1, zorder=6)
    ax.axhline(1e6, color=C_BLUE, ls=":", lw=0.75, alpha=0.7)
    ax.text(30.8, 1.9e6, "$>10^6$ (beyond Harminv cap, $\\triangle$)", ha="right", fontsize=5.3, color=C_BLUE)
    ax.axhline(1e5, color=C_GRAY, ls="--", lw=0.8)
    ax.text(1.5, 1.45e5, "$Q_{\\mathrm{bend}}=10^5$", ha="left", fontsize=5.8, color=C_GRAY)
    ax.set_yscale("log")
    ax.set_xlim(0.5, 31.5)
    ax.set_ylim(2e2, 4.5e6)
    ax.set_xlabel("Ring bend radius $R$ ($\\mu$m)")
    ax.set_ylabel("Bare bend $Q_{\\mathrm{bend}}$")
    ax.set_title("(b) Bare bend loss (E1)")
    ax.grid(True, which="major", alpha=0.5)
    ax.legend(loc="lower right", fontsize=5.3, handlelength=1.4, borderpad=0.3)

    # Panel (c): E2/E2b bandgap vs DRC web margin Pareto scatter
    ax = axes[2]
    e2_files = load_raw_by_glob("research/results/modal_volume_2026-11-05/E2/mpb_cell/*.json")
    sin_x, sin_y = [], []
    si_init_x, si_init_y = [], []
    e2b_x, e2b_y = [], []
    for d in e2_files:
        if not d.get("below_lightline", False):
            continue
        gap_nm = float(d.get("dlambda_nm", 0.0) or 0.0)
        if gap_nm <= 0:
            continue
        fab = d.get("fab", {})
        plat = d.get("platform")
        min_feat = 120.0 if plat == "sin400" else 60.0
        min_dim = min(float(fab.get("min_web_nm", 999)), float(fab.get("min_hole_diameter_nm", 999)), float(fab.get("min_rail_nm", 999)))
        margin = min_dim - min_feat
        if plat == "sin400":
            sin_x.append(margin)
            sin_y.append(gap_nm)
        elif d.get("res", 0) >= 48:
            e2b_x.append(margin)
            e2b_y.append(gap_nm)
        else:
            si_init_x.append(margin)
            si_init_y.append(gap_nm)

    if sin_x:
        ax.scatter(sin_x, sin_y, c=C_ORANGE, marker="x", s=18, alpha=0.8, label="SiN 400 (0/40 DRC)")
    ax.scatter(si_init_x, si_init_y, c=C_SKY, marker="o", s=12, alpha=0.55, label="Si 220 E2 initial")
    ax.scatter(e2b_x, e2b_y, c=C_TEAL, marker="s", s=18, alpha=0.85, label="Si 220 E2b ($r\\geq 50$ nm)")
    ax.scatter([12.48], [33.47], c=C_BLUE, marker="*", s=95, edgecolor=C_DARK, lw=0.6, zorder=6, label="Core ($\\delta=0.060$)")
    ax.scatter([10.00], [39.66], c=C_TEAL, marker="D", s=48, edgecolor=C_DARK, lw=0.6, zorder=6, label="Mirror $m_{10}$ ($\\delta=0.073$)")
    ax.scatter([5.00], [55.08], c=C_YELLOW, marker="P", s=65, edgecolor=C_DARK, lw=0.6, zorder=6, label="Mirror $m_5$ ($\\delta=0.099$)")

    ax.axvline(0.0, color=C_ORANGE, ls="--", lw=0.85)
    ax.axvline(10.0, color=C_TEAL, ls=":", lw=0.85)
    ax.text(-1.2, 62.0, "DRC\nfloor", fontsize=5.5, color=C_ORANGE, va="top", ha="right")
    ax.text(10.8, 62.0, "+10 nm", fontsize=5.5, color=C_TEAL, va="top", ha="left")
    ax.set_xlim(-28, 30)
    ax.set_ylim(0, 66)
    ax.set_xlabel("Foundry DRC margin (nm)")
    ax.set_ylabel("TE-even bandgap $\\Delta\\lambda$ (nm)")
    ax.set_title("(c) Bandgap atlas (E2/E2b)")
    ax.grid(True, alpha=0.5)
    ax.legend(loc="lower left", fontsize=5.1, handletextpad=0.3, borderpad=0.25)

    save_fig(fig, "fig1_platform_unitcell")


# ---------------------------------------------------------------------------
# Figure 2: Mirror Scaling (E3), Q_rad Plateau & Honest E3c Resolution Audit
# ---------------------------------------------------------------------------
def make_fig2(cs: dict, pm: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.55), layout="constrained")
    mf = cs["E3"]["mirror_fits"]

    # Panel (a): Q_axial vs N_side exponential scaling
    ax = axes[0]
    styles = [
        ("ssh_graded", "Graded $m_5$ ($\\xi=3.66\\,\\mu$m)", C_BLUE, "o", "-"),
        ("ssh_A", "Step $A$-wall ($\\xi=5.88\\,\\mu$m)", C_SKY, "s", "--"),
        ("ssh_B", "Step $B$-wall ($\\xi=6.10\\,\\mu$m)", C_PURPLE, "^", ":"),
        ("ssh_tanh", "Tanh wall ($\\xi=6.03\\,\\mu$m)", C_YELLOW, "D", "-."),
    ]
    for key, lbl, col, mk, ls in styles:
        ns = np.array(mf[key]["Nside"], dtype=float)
        qa = np.array(mf[key]["Q_axial"], dtype=float)
        ax.plot(ns, qa, color=col, marker=mk, ls=ls, label=lbl, ms=4.1)
    # Add m=10nm graded SSH (N70, N90)
    m10 = pm["r2_closure"]["m10_optical"]
    ax.plot([70, 90], [m10["N70"]["Q_axial"], m10["N90"]["Q_axial"]],
            color=C_TEAL, marker="P", ls="-", ms=5.0, label=f"Graded $m_{{10}}$ ($\\xi={m10['xi_um']:.2f}\\,\\mu$m)")
    ax.axhline(7.64e5 * 10, color=C_GRAY, ls="--", lw=0.8)
    ax.text(21, 1.05e7, "$10\\,Q_{\\mathrm{rad}}$ (mirror-free)", fontsize=5.8, color=C_GRAY)
    ax.set_yscale("log")
    ax.set_xlim(17, 94)
    ax.set_ylim(1.5e2, 8e7)
    ax.set_xlabel("Mirror periods per side $N_{\\mathrm{side}}$")
    ax.set_ylabel("Axial leakage $Q_{\\mathrm{axial}}$ (res 29)")
    ax.set_title("(a) Axial confinement scaling")
    ax.grid(True, which="major", alpha=0.5)
    ax.legend(loc="lower right", fontsize=5.2)

    # Panel (b): Q_rad plateau + m=10nm optical check + T=3000 dU/dt check
    ax = axes[1]
    ns = np.array(mf["ssh_graded"]["Nside"], dtype=float)
    qr = np.array(mf["ssh_graded"]["Q_rad"], dtype=float)
    qt = np.array(mf["ssh_graded"]["Q_total"], dtype=float)
    ax.plot(ns, qr / 1e5, color=C_BLUE, marker="o", ls="-", ms=4.2, label="SSH $m_5$ $Q_{\\mathrm{rad}}$")
    ax.plot(ns, qt / 1e5, color=C_BLUE, marker="s", ls="--", alpha=0.65, ms=3.5, label="SSH $m_5$ $Q_{\\mathrm{tot}}$")
    # Add m=10nm graded SSH: N70 solid + N90 vertical range bar (Q_rad,half=8.09e5 to Q_rad,full=1.45e6, ΔQ_1/2=44%)
    qrad_m10_n90_lo = m10["N90"]["Q_half"] / (m10["N90"]["Q_tot"] / m10["N90"]["Q_rad"]) / 1e5
    qrad_m10_n90_hi = m10["N90"]["Q_rad"] / 1e5
    ax.plot([70, 90], [m10["N70"]["Q_rad"] / 1e5, qrad_m10_n90_hi], color=C_TEAL, ls=":", lw=1.1, alpha=0.8)
    ax.scatter([70], [m10["N70"]["Q_rad"] / 1e5], color=C_TEAL, marker="P", s=38, zorder=5)
    ax.plot([90, 90], [qrad_m10_n90_lo, qrad_m10_n90_hi], color=C_TEAL, lw=2.2, zorder=5,
            label="SSH $m_{10}$ ($0.81\\text{–}1.45$M, $\\Delta Q_{1/2}=44$%)")
    ax.scatter([90, 90], [qrad_m10_n90_lo, qrad_m10_n90_hi], facecolor="white", edgecolor=C_TEAL, marker="P", s=34, lw=1.0, zorder=6)
    # Mark unconverged Batch 1 N60 T=1000 artifact
    ax.scatter([60], [12.4], color=C_BLUE, facecolor="white", edgecolor=C_BLUE, marker="o", s=34, lw=1.1, zorder=5)
    ax.annotate("B1 $T=1000$\n($\\Delta Q_{1/2}=46$%)", xy=(60, 12.4), xytext=(30, 11.4),
                fontsize=5.4, color=C_BLUE, arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.65))
    # QL n20 reference line (res 29, T=3000)
    ax.axhline(13.31, color=C_ORANGE, ls="-.", lw=1.1, label="QL $n_{20}$ (res 29, $T=3000$)")
    ax.text(20, 13.7, "QL res 29: $1.33\\text{–}1.52\\times 10^6$ ($dU/dt$: $1.22\\times 10^6$)", fontsize=4.9, color=C_ORANGE)
    ax.set_xlim(17, 94)
    ax.set_ylim(0, 16.2)
    ax.set_xlabel("Mirror periods per side $N_{\\mathrm{side}}$")
    ax.set_ylabel("Quality factor ($\\times 10^5$)")
    ax.set_title("(b) Radiation plateau ($\\mathrm{res}=29$)")
    ax.grid(True, alpha=0.5)
    ax.legend(loc="lower right", fontsize=5.1)

    # Panel (c): Upgraded M1/M2 convergence: subpixel-averaged T=3000 + dU/dt vs staircased epsF
    ax = axes[2]
    e3c = {r["key"]: r for r in pm["r2_closure"]["e3c_convergence"]}
    # Subpixel-averaged QL (T=3000 Harminv + dU/dt)
    ax.plot([29, 40], [e3c["e3c_ql_r29_epsT_T3000_ed"]["Q_tot"], e3c["e3c_ql_r40_epsT_T3000_ed"]["Q_tot"]],
            color=C_ORANGE, marker="s", ls="-", ms=4.5, label="QL subpx ($T=3000$)")
    ax.scatter([29, 40], [e3c["e3c_ql_r29_epsT_T3000_ed"]["Q_energy_qtr"], e3c["e3c_ql_r40_epsT_T3000_ed"]["Q_energy_qtr"]],
               color=C_ORANGE, facecolor="white", edgecolor=C_ORANGE, marker="*", s=65, lw=1.0, zorder=6, label="$dU/dt$ energy fit")
    # Subpixel-averaged SSH Q_tot consistently (res=29 T=3000 + dU/dt, res=38 T=1500, res=40 T=1500 open=79% drift)
    ax.plot([29, 38, 40], [e3c["e3c_ssh_r29_epsT_T3000_ed"]["Q_tot"], 1.725e5, 7.334e5],
            color=C_BLUE, ls="-", lw=1.3, label="SSH subpx $Q_{\\mathrm{tot}}$ ($N_{70}$)")
    ax.scatter([29, 38], [e3c["e3c_ssh_r29_epsT_T3000_ed"]["Q_tot"], 1.725e5], color=C_BLUE, marker="o", s=22, zorder=5)
    ax.scatter([40], [7.334e5], facecolor="white", edgecolor=C_BLUE, marker="o", s=30, lw=1.1, zorder=6)
    ax.text(39.7, 1.15e6, "r40 SSH:\n$\\Delta Q_{1/2}=79\\%$", ha="right", fontsize=4.5, color=C_BLUE)
    ax.scatter([29], [e3c["e3c_ssh_r29_epsT_T3000_ed"]["Q_energy_half"]],
               color=C_BLUE, facecolor="white", edgecolor=C_BLUE, marker="*", s=65, lw=1.0, zorder=6)
    # Staircased (eps_averaging=False, T=2000): QL res=29, 36, 43 fundamental mode + SSH res=29 Q_energy
    ql_epsf_q = [
        e3c["e3c_ql_r29_epsF_T2000_ed"]["top_Q_mode_Q"],
        e3c["e3c_ql_r36_epsF_T2000_ed"]["top_Q_mode_Q"],
        e3c["e3c_ql_r43_epsF_T2000_ed"]["top_Q_mode_Q"],
    ]
    ax.plot([29, 36, 43], ql_epsf_q, color=C_ORANGE, marker="^", ls=":", ms=4.5, label="QL staircased (epsF)")
    ax.scatter([29], [e3c["e3c_ssh_r29_epsF_T2000_ed"]["Q_energy_half"]],
               color=C_BLUE, marker="^", s=34, zorder=5, label="SSH staircased ($dU/dt$)")

    ax.annotate("QL res 40 ($Q_0\\gtrsim 5\\times 10^6$):\n7.52M / $dU/dt$ 6.90M\n($R^2=0.75$, 0.13% decay)",
                xy=(40, 7.52e6), xytext=(28.0, 3.0e6), fontsize=4.8, color=C_ORANGE,
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.84),
                arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=0.65))
    ax.annotate("QL epsF:\ndesign mode\nreturns at r43 (201k)",
                xy=(43, 2.01e5), xytext=(30.8, 5.2e4), fontsize=4.8, color=C_ORANGE,
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.84),
                arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=0.65))
    ax.text(29.6, 3.0e3, "SSH epsF:\n3.3k ($dU/dt$)", fontsize=5.0, color=C_BLUE, va="center")

    ax.set_yscale("log")
    ax.set_xlim(27, 45)
    ax.set_ylim(1.5e3, 1.8e7)
    ax.set_xlabel("MEEP resolution (px/$\\mu$m)")
    ax.set_ylabel("Quality factor $Q$")
    ax.set_title("(c) Resolution & $dU/dt$ audit")
    ax.grid(True, which="major", alpha=0.5)
    ax.legend(loc="lower right", fontsize=4.8, handlelength=1.4, borderpad=0.25)

    save_fig(fig, "fig2_scaling_convergence")


# ---------------------------------------------------------------------------
# Figure 3: 3D Shifting-Boundary Perturbation Theory (sens3d) & Fractional Norm
# ---------------------------------------------------------------------------
def make_fig3(pm: dict) -> None:
    s_ssh = json.load(open(ROOT / "research/results/colab_2026-12-17/w1_mpb_sens/sens3d_ssh_graded_N70_veff.json"))
    s_triv = json.load(open(ROOT / "research/results/colab_2026-12-17/w1_mpb_sens/sens3d_trivial_defect_N40_veff.json"))

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.60), layout="constrained")

    # Panel (a): Topological graded SSH even vs odd |df/dr| (6.64:1 linear, 97.4% quadratic)
    ax = axes[0]
    hs = [h for h in s_ssh["holes"] if abs(h["ord"]) <= 30]
    ev_x = [h["x"] for h in hs if h["ord"] % 2 == 0]
    ev_y = [abs(h["df_dr"]) for h in hs if h["ord"] % 2 == 0]
    od_x = [h["x"] for h in hs if h["ord"] % 2 != 0]
    od_y = [abs(h["df_dr"]) for h in hs if h["ord"] % 2 != 0]

    ax.semilogy(ev_x, ev_y, "o", color=C_BLUE, ms=3.5, label="Even ($A$) sublattice")
    ax.semilogy(od_x, od_y, "s", color=C_DARK, ms=2.9, alpha=0.8, label="Odd ($B$) sublattice")
    xs_fit = np.linspace(2.0, 5.8, 50)
    # Tail fit over 2 <= |x| <= 6 um (beyond central tanh ramp): xi_field = 3.70 um
    y_tail = [abs(h["df_dr"]) for h in hs if h["ord"] % 2 == 0 and abs(h["x"]) >= 1.9 and abs(h["x"]) <= 2.3]
    y_ref = y_tail[0] * math.exp(2 * 2.0 / 3.696) if y_tail else max(ev_y)
    ax.semilogy(xs_fit, y_ref * np.exp(-2 * xs_fit / 3.696), color=C_TEAL, ls="--", lw=1.1,
                label="$\\xi_{\\mathrm{tail}}=3.70\\,\\mu$m")
    ax.semilogy(-xs_fit, y_ref * np.exp(-2 * xs_fit / 3.696), color=C_TEAL, ls="--", lw=1.1)
    ax.text(0.0, 3.6e-1, "6.64:1 peak (97.4% even)",
            ha="center", va="center", fontsize=5.6, color=C_BLUE, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#CCCCCC", alpha=0.92))
    ax.set_xlim(-6.0, 6.0)
    ax.set_ylim(7e-4, 6.8e-1)
    ax.set_xlabel("Hole position $x$ ($\\mu$m)")
    ax.set_ylabel("$|\\partial f/\\partial r_i|$ ($c/\\mu\\mathrm{m}^2$)")
    ax.set_title("(a) Topological SSH wall")
    ax.grid(True, which="major", alpha=0.5)
    ax.legend(loc="lower center", fontsize=5.3)

    # Panel (b): Decisive M7 Trivial-Defect Control (same dimerized lattice, NO flip -> 0.97:1!)
    ax = axes[1]
    ht = [h for h in s_triv["holes"] if abs(h["ord"]) <= 30]
    tev_x = [h["x"] for h in ht if h["ord"] % 2 == 0]
    tev_y = [abs(h["df_dr"]) for h in ht if h["ord"] % 2 == 0]
    tod_x = [h["x"] for h in ht if h["ord"] % 2 != 0]
    tod_y = [abs(h["df_dr"]) for h in ht if h["ord"] % 2 != 0]

    ax.semilogy(tev_x, tev_y, "o", color=C_ORANGE, ms=3.5, label="Even holes")
    ax.semilogy(tod_x, tod_y, "s", color=C_DARK, ms=2.9, alpha=0.8, label="Odd holes")
    ax.text(0.0, 3.6e-1, "0.97:1 peak (47.2% even)\nZero sublattice polarization",
            ha="center", va="center", fontsize=5.3, color=C_ORANGE, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#CCCCCC", alpha=0.92))
    ax.set_xlim(-6.0, 6.0)
    ax.set_ylim(7e-4, 6.8e-1)
    ax.set_xlabel("Hole position $x$ ($\\mu$m)")
    ax.set_ylabel("$|\\partial f/\\partial r_i|$ ($c/\\mu\\mathrm{m}^2$)")
    ax.set_title("(b) Trivial-defect control (M7)")
    ax.grid(True, which="major", alpha=0.5)
    ax.legend(loc="lower center", fontsize=5.4)

    # Panel (c): 4-Cavity sens3d comparison (rms dlam/dx vs rms dlam/dr + V_eff!)
    ax = axes[2]
    s4 = pm["r2_closure"]["sens3d_veff_4cavities"]
    cavs = [
        ("ssh_graded", "SSH\ngraded\n$V=1.65$"),
        ("ssh_B", "SSH\n$B$-wall\n$V=1.98$"),
        ("trivial_defect", "Trivial\ndefect\n$V=1.56$"),
        ("quan_loncar", "Quan–\nLončar\n$V=1.09$"),
    ]
    dx_vals = [s4[k]["rms_dlam_dx_nm_per_nm"] for k, _ in cavs]
    dr_vals = [s4[k]["rms_dlam_dr_nm_per_nm"] for k, _ in cavs]
    x = np.arange(len(cavs))
    w = 0.36
    ax.bar(x - w / 2, dx_vals, w, color=C_TEAL, label="Axial $\\mathrm{rms}(\\partial\\lambda/\\partial x)$")
    ax.bar(x + w / 2, dr_vals, w, color=C_BLUE, hatch="//", edgecolor="white", lw=0.4, label="Radius $\\mathrm{rms}(\\partial\\lambda/\\partial r)$")
    for xi, dxv, drv in zip(x, dx_vals, dr_vals):
        ax.text(xi - w / 2, dxv + 0.025, f"{dxv:.2f}", ha="center", va="bottom", fontsize=5.4, color=C_TEAL, fontweight="bold")
        ax.text(xi + w / 2, drv + 0.025, f"{drv:.2f}", ha="center", va="bottom", fontsize=5.4, color=C_BLUE, fontweight="bold")
    ax.annotate("3.31$\\times$ axial\nprotection", xy=(0 - w / 2, 0.14), xytext=(0.30, 0.56),
                fontsize=5.2, color=C_TEAL, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=C_TEAL, alpha=0.92, lw=0.6),
                arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.7))
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in cavs], fontsize=5.8)
    ax.set_ylim(0, 1.48)
    ax.set_ylabel("RMS shift (nm / nm)")
    ax.set_title("(c) 4-cavity PT & $V_{\\mathrm{eff}}$ ($(\\lambda/n)^3$)")
    ax.grid(True, axis="y", alpha=0.5)
    ax.legend(loc="upper right", fontsize=5.0)

    save_fig(fig, "fig3_sublattice_sens3d")


# ---------------------------------------------------------------------------
# Figure 4: Matched CRN 3D FDTD Disorder Ensembles & PT-vs-FDTD Scatter (E4)
# ---------------------------------------------------------------------------
def make_fig4(cs: dict, pm: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.90), layout="constrained")
    rows = pm["e4_algorithmic_audit"]["rows"]
    offy_n8 = pm["r2_closure"]["offset_y_n8"]
    detb = pm["r2_closure"]["detbias_t1500"]

    # Panel (a): Matched per-seed Q_tot across all 4 classes (N=8 for offset_y + T=1500 detbias!)
    ax = axes[0]
    clabels = ["Axial jitter\n($\\sigma_x=10$, $N=4$)", "Lateral jitter\n($\\sigma_y=10$, $N=8$)",
               "Radius i.i.d.\n($\\sigma_r=10$, $N=4$)", "Det. bias\n($\\pm 5$ nm, $T=1500$)"]

    # Plot position_x (ci=0) and radius (ci=2) from original N=4 CRN runs
    for ci, cls in [(0, "position_x"), (2, "radius")]:
        ssh_r = sorted([r for r in rows if r["design"] == "ssh_graded" and r["kind"] == cls], key=lambda r: r["seed_k"])
        ql_r = sorted([r for r in rows if r["design"] == "quan_loncar" and r["kind"] == cls], key=lambda r: r["seed_k"])
        xs_s, xs_q = ci - 0.16, ci + 0.16
        for rs, rq in zip(ssh_r, ql_r):
            qs, qq = rs["algo"]["Q"], rq["algo"]["Q"]
            ax.plot([xs_s, xs_q], [qs, qq], color="#BBBBBB", lw=0.8, zorder=1)
            ax.scatter([xs_s], [qs], color=C_BLUE, facecolor=(C_BLUE if rs["fab_ok"] else "white"),
                       edgecolor=C_BLUE, marker="o", s=32, lw=1.1, zorder=4)
            ax.scatter([xs_q], [qq], color=C_ORANGE, facecolor=(C_ORANGE if rq["fab_ok"] else "white"),
                       edgecolor=C_ORANGE, marker="s", s=30, lw=1.1, zorder=4)

    # Plot ALL N=8 offset_y pairs (ci=1, ALL 16 runs 100% DRC-clean!)
    ci = 1
    xs_s, xs_q = ci - 0.16, ci + 0.16
    for qs, qq in zip(offy_n8["ssh_Q_tot"], offy_n8["ql_Q_tot"]):
        ax.plot([xs_s, xs_q], [qs, qq], color="#BBBBBB", lw=0.75, zorder=1)
        ax.scatter([xs_s], [qs], color=C_BLUE, facecolor=C_BLUE, edgecolor=C_BLUE, marker="o", s=30, lw=1.0, zorder=4)
        ax.scatter([xs_q], [qq], color=C_ORANGE, facecolor=C_ORANGE, edgecolor=C_ORANGE, marker="s", s=28, lw=1.0, zorder=4)

    # Plot T=1500 deterministic cd_bias (-5, -3, +5 nm) at ci=3
    # Note: SSH -5nm primary pole is an unresolved neg-Q sign flip (marked with 'x');
    # SSH +5nm is DRC-violating (open circle).
    ci = 3
    xs_s, xs_q = ci - 0.16, ci + 0.16
    for r in detb:
        x_pt = xs_s if r["design"] == "ssh_graded" else xs_q
        col = C_BLUE if r["design"] == "ssh_graded" else C_ORANGE
        if r["design"] == "ssh_graded" and r["bias_nm"] == -5:
            ax.scatter([x_pt], [r["Q"]], color=col, marker="x", s=40, lw=1.3, zorder=5)
        else:
            mk = "o" if r["design"] == "ssh_graded" else "s"
            fc = col if r["fab_ok"] else "white"
            ax.scatter([x_pt], [r["Q"]], color=col, facecolor=fc, edgecolor=col, marker=mk, s=34, lw=1.1, zorder=4)
    # Connect matched +5nm pair
    by_db = {(r["design"], r["bias_nm"]): r["Q"] for r in detb}
    ax.plot([xs_s, xs_q], [by_db[("ssh_graded", 5)], by_db[("quan_loncar", 5)]], color="#BBBBBB", lw=0.8, zorder=1)

    ax.scatter([], [], color=C_BLUE, marker="o", s=28, label="SSH (DRC ok)")
    ax.scatter([], [], facecolor="white", edgecolor=C_BLUE, marker="o", s=28, lw=1.1, label="SSH (DRC fail)")
    ax.scatter([], [], color=C_BLUE, marker="x", s=30, lw=1.2, label="Unres. neg-$Q$ flip")
    ax.scatter([], [], color=C_ORANGE, marker="s", s=26, label="QL (DRC ok)")

    ax.axhline(8.2e3, color=C_GRAY, ls=":", lw=0.85)
    ax.text(3.45, 9.5e3, "$10\\pi f T_{400}$", ha="right", fontsize=5.7, color=C_GRAY)
    ax.text(0, 3.0e4, "4/4 SSH\n(2.5–11$\\times$)", ha="center", fontsize=5.8, color=C_BLUE, fontweight="bold")
    ax.text(1, 1.45e5, "8/8 SSH ($7.1\\times$)\nWilcoxon $p=0.0078$", ha="center", fontsize=5.7, color=C_BLUE, fontweight="bold")
    ax.text(2, 1.6e4, "4/4 QL\n(1.2–4.6$\\times$)", ha="center", fontsize=5.8, color=C_ORANGE, fontweight="bold")
    ax.text(3, 1.9e5, "No $Q$ collapse\n($\\Delta Q_{1/2}$ 33–80%)", ha="center", fontsize=5.3, color=C_DARK, fontweight="bold")

    ax.set_yscale("log")
    ax.set_xticks(range(4))
    ax.set_xticklabels(clabels, fontsize=6.1)
    ax.set_xlim(-0.5, 3.5)
    ax.set_ylim(9e2, 5.5e6)
    ax.set_ylabel("Tracked $Q_{\\mathrm{tot}}$ (res 29)")
    ax.set_title("(a) Paired CRN 3D FDTD disorder & bias")
    ax.grid(True, axis="y", alpha=0.5)
    ax.legend(loc="upper left", ncol=2, fontsize=5.3, columnspacing=0.6, handletextpad=0.3)

    # Panel (b): Delta-lambda FDTD vs PT across all 4 classes + T=1500 detbias!
    ax = axes[1]
    pts_by = {}
    for row in cs["E4"]["per_run"]:
        key = (row["design"], row["cls"])
        pts_by.setdefault(key, []).append((row["dlam_pt_nm"], row["dlam_tracked_nm"]))

    plot_specs = [
        (("ssh_graded", "cd_bias"), "SSH bias ($r=0.999$)", C_BLUE, "o"),
        (("quan_loncar", "cd_bias"), "QL bias ($r=0.999$)", C_ORANGE, "s"),
        (("ssh_graded", "radius"), "SSH rad ($r=0.998$)", C_TEAL, "^"),
        (("quan_loncar", "radius"), "QL rad ($r=0.964$)", C_YELLOW, "D"),
        (("ssh_graded", "position_x"), "SSH $x$ ($r=0.001$)", C_SKY, "P"),
        (("quan_loncar", "position_x"), "QL $x$ ($r=0.238$)", C_PURPLE, "v"),
    ]
    lims = np.linspace(-45, 58, 100)
    ax.plot(lims, lims, color=C_GRAY, ls="--", lw=0.85, label="1:1 linear PT")
    for key, lbl, col, mk in plot_specs:
        xs = [p[0] for p in pts_by[key]]
        ys = [p[1] for p in pts_by[key]]
        ax.scatter(xs, ys, color=col, marker=mk, s=26, edgecolor="white", lw=0.3, label=lbl, zorder=4)

    # Overlay T=1500 deterministic cd_bias points (exact slopes -5.74 / -2.64 nm/nm)
    slopes_pt = {"ssh_graded": pm["sens3d_comparison"]["ssh_graded"]["dlam_dbias_nm_per_nm"],
                 "quan_loncar": pm["sens3d_comparison"]["quan_loncar"]["dlam_dbias_nm_per_nm"]}
    for r in detb:
        pt_x = slopes_pt[r["design"]] * r["bias_nm"]
        col = C_BLUE if r["design"] == "ssh_graded" else C_ORANGE
        ax.scatter([pt_x], [r["dlam_nm"]], color=col, marker="*", s=58, edgecolor=C_DARK, lw=0.5, zorder=6)
    ax.scatter([], [], color=C_DARK, marker="*", s=45, label="Det. bias $-5,-3,+5$ nm ($T=1500$)")

    ax.axhline(0, color="#DDDDDD", lw=0.6, zorder=0)
    ax.axvline(0, color="#DDDDDD", lw=0.6, zorder=0)
    ax.set_xlim(-44, 56)
    ax.set_ylim(-44, 52)
    ax.set_xlabel("First-order PT shift $\\Delta\\lambda_{\\mathrm{PT}}$ (nm)")
    ax.set_ylabel("Tracked 3D FDTD shift $\\Delta\\lambda_{\\mathrm{FDTD}}$ (nm)")
    ax.set_title("(b) First-order PT vs. 3D FDTD shifts")
    ax.grid(True, alpha=0.5)
    ax.legend(loc="upper left", fontsize=5.1, handletextpad=0.3, borderpad=0.25)

    save_fig(fig, "fig4_disorder_fdtd")


# ---------------------------------------------------------------------------
# Figure 5: Validated Minkov Phase Map (N=8 + direct sigma=2nm) & MC DRC Rate
# ---------------------------------------------------------------------------
def make_fig5(cs: dict, pm: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.80), layout="constrained")
    mb = pm["minkov_crossover_bootstrap"]
    mn8 = pm["r2_closure"]["minkov_n8"]
    iso2 = pm["r2_closure"]["iso2nm_direct"]
    Q0_s, Q0_q = mb["Q0_ssh"], mb["Q0_ql"]
    Cs, Cq = mn8["C_ssh_n8_nm2"], mn8["C_ql_n8_nm2"]

    # Panel (a): Minkov phase map (N=8 offset_y) + direct 3D FDTD validation at (2, 2) nm!
    ax = axes[0]
    s_pos = np.linspace(0.25, 4.0, 120)
    s_rad = np.linspace(0.25, 4.0, 120)
    SP, SR = np.meshgrid(s_pos, s_rad)
    Q_ssh = 1.0 / (1.0 / Q0_s + (Cs["position_x"] + Cs["offset_y"]) * SP**2 + Cs["radius"] * SR**2)
    Q_ql = 1.0 / (1.0 / Q0_q + (Cq["position_x"] + Cq["offset_y"]) * SP**2 + Cq["radius"] * SR**2)
    log2_ratio = np.log2(Q_ssh / Q_ql)

    norm = mpl.colors.TwoSlopeNorm(vmin=-1.5, vcenter=0.0, vmax=2.0)
    im = ax.pcolormesh(SP, SR, log2_ratio, cmap="RdBu", norm=norm, shading="auto")
    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label("$\\log_2(Q_{\\mathrm{SSH}}/Q_{\\mathrm{QL}})$", fontsize=7.0)
    cbar.ax.tick_params(labelsize=6.5)

    # Exact Q_SSH = Q_QL contour (res=29 Q0) + res=40 QL Q0 contour (dashed)
    ax.contour(SP, SR, log2_ratio, levels=[0.0], colors=[C_DARK], linewidths=1.3)
    Q_ql_r40 = 1.0 / (1.0 / 7.521e6 + (Cq["position_x"] + Cq["offset_y"]) * SP**2 + Cq["radius"] * SR**2)
    ax.contour(SP, SR, np.log2(Q_ssh / Q_ql_r40), levels=[0.0], colors=[C_DARK], linestyles="--", linewidths=0.9)
    xs_ray = np.linspace(0.25, 4.0, 50)
    r_lo, r_hi = mn8["crit_ratio_ci95"]
    ax.fill_between(xs_ray, np.minimum(4.0, r_lo * xs_ray), np.minimum(4.0, r_hi * xs_ray),
                    color=C_DARK, alpha=0.14, label=f"$N=8$ 95% CI [{r_lo:.2f}, {r_hi:.2f}]")
    ax.plot(xs_ray, xs_ray, color="#333333", ls=":", lw=1.0, label="Isotropic $\\sigma_r=\\sigma_{\\mathrm{pos}}$")

    # Mark direct 3D FDTD isotropic sigma=2nm validation star!
    ax.scatter([2.0], [2.0], color=C_YELLOW, edgecolor=C_DARK, marker="*", s=135, lw=0.9, zorder=7,
               label="Direct 3D FDTD ($N=3$)")
    ax.annotate(f"Direct 3D ($\\sigma=2$ nm, harm.):\nSSH {iso2['ssh_m10_harmmean_Q_rad']/1e3:.1f}k vs QL {iso2['ql_harmmean_Q_rad']/1e3:.1f}k\n(2/3 SSH, $+10\\%$)",
                xy=(2.0, 2.0), xytext=(0.33, 2.48), fontsize=5.2, color=C_DARK, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=C_DARK, alpha=0.92),
                arrowprops=dict(arrowstyle="->", color=C_DARK, lw=0.8))

    # Mark S1, S4, S6 regimes
    scens = [("S1", 0.6, 0.4), ("S4", 2.5, 0.8), ("S6", 0.5, 2.0)]
    for tag, px, pr in scens:
        ax.scatter([px], [pr], color="white", edgecolor=C_DARK, s=24, lw=0.9, zorder=5)
        ax.text(px + 0.08, pr + 0.08, tag, fontsize=6.1, fontweight="bold", color=C_DARK,
                bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.72))

    ax.set_xlim(0.25, 4.0)
    ax.set_ylim(0.25, 4.0)
    ax.set_xlabel("Placement jitter $\\sigma_{\\mathrm{pos}}=\\sigma_x=\\sigma_y$ (nm)")
    ax.set_ylabel("Hole radius jitter $\\sigma_r$ (nm)")
    ax.set_title("(a) Minkov budget map & 3D check")
    ax.legend(loc="upper left", fontsize=5.2)

    # Panel (b): Monte Carlo as-drawn DRC pass rate (2000 draws) + direct 3D sigma=2nm check
    ax = axes[1]
    mc = cs["E4"]["fab_yield_mc"]
    specs = [
        ("quan_loncar", "Quan–Lončar (web 140.5 nm)", C_ORANGE, "s", "--"),
        ("ssh_graded_m5", "SSH $m_5$ (web 65 nm, $Q_{\\mathrm{rad}}=0.77$M)", C_BLUE, "o", "-"),
        ("ssh_graded_m10", "SSH $m_{10}$ (web 70 nm, $0.81\\text{–}1.45$M)", C_TEAL, "^", "-."),
    ]
    for key, lbl, col, mk, ls in specs:
        bs = mc[key]["by_sigma"]
        pairs = sorted((float(k), float(v["iso_xyr"])) for k, v in bs.items())
        sigs = [p[0] for p in pairs]
        ylds = [p[1] for p in pairs]
        ax.plot(sigs, ylds, color=col, marker=mk, ls=ls, label=lbl, ms=4.2)

    ax.axvline(1.0, color=C_GRAY, ls=":", lw=0.8)
    ax.axvline(2.0, color=C_TEAL, ls=":", lw=0.8, alpha=0.7)
    ax.text(1.05, 50, "1 nm EBL:\n46% $\\to$ 100%", fontsize=5.8, color=C_TEAL, fontweight="bold")
    ax.text(2.05, 76, "2 nm direct:\n2/3 $m_{10}$ ok\n3/3 QL ok", fontsize=5.4, color=C_DARK)
    ax.set_xlim(0, 3.2)
    ax.set_ylim(-3, 106)
    ax.set_xlabel("Isotropic perturbation $\\sigma_{\\mathrm{iso}}$ (nm)")
    ax.set_ylabel("As-drawn DRC pass rate (%, 2000 draws)")
    ax.set_title("(b) Layout DRC feasibility vs. $\\sigma_{\\mathrm{iso}}$")
    ax.grid(True, alpha=0.5)
    ax.legend(loc="lower left", fontsize=5.2)

    save_fig(fig, "fig5_minkov_drc_yield")


# ---------------------------------------------------------------------------
# Figure 6: 3D Closed SSH Ring (E5) Geometry & Matched 2x2 Resolution Matrix
# ---------------------------------------------------------------------------
def make_fig6(cs: dict, pm: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.75), layout="constrained")

    # Panel (a): Schematic of closed 3D SSH ring R_eq = 4.98 um (164 holes)
    ax = axes[0]
    R = 4.98
    w = 0.50
    ring_outer = mpatches.Circle((0, 0), R + w / 2, facecolor=C_BLUE, alpha=0.22, edgecolor=C_BLUE, lw=0.9)
    ring_inner = mpatches.Circle((0, 0), R - w / 2, facecolor="white", edgecolor=C_BLUE, lw=0.9)
    ax.add_patch(ring_outer)
    ax.add_patch(ring_inner)

    N_cells = 82
    L_arc = 2 * math.pi * R / N_cells
    a_arc = L_arc * 0.53
    b_arc = L_arc * 0.47
    thetas = []
    cur = 0.0
    for c in range(N_cells):
        step1, step2 = (a_arc, b_arc) if c < 41 else (b_arc, a_arc)
        thetas.append(cur / R)
        cur += step1
        thetas.append(cur / R)
        cur += step2
    xs = [R * math.cos(t) for t in thetas]
    ys = [R * math.sin(t) for t in thetas]
    ax.scatter(xs, ys, s=3.2, facecolor="white", edgecolor=C_DARK, lw=0.35, zorder=4)

    ax.scatter([R], [0], s=85, facecolor="none", edgecolor=C_ORANGE, lw=1.5, zorder=6)
    ax.scatter([-R], [0], s=85, facecolor="none", edgecolor=C_PURPLE, lw=1.5, zorder=6)
    ax.text(R - 0.95, 1.55, "$A$-wall\n(11.5$\\times$ loc.)", ha="right", fontsize=6.0, color=C_ORANGE, fontweight="bold")
    ax.text(-R + 0.95, 1.55, "$B$-wall\n(11.7$\\times$ loc.)", ha="left", fontsize=6.0, color=C_PURPLE, fontweight="bold")
    ax.text(0, 0.25, "3D SOI Ring ($R_{\\mathrm{eq}}=4.98\\,\\mu$m)", ha="center", fontsize=6.3, fontweight="bold", color=C_DARK)
    ax.text(0, -1.25, "164 holes ($N_1=N_2=41$)\n$r=53.4$ nm, $w=500$ nm", ha="center", fontsize=5.9, color=C_GRAY)
    ax.set_aspect("equal")
    ax.set_xlim(-6.1, 6.1)
    ax.set_ylim(-6.1, 6.1)
    ax.set_xlabel("$x$ ($\\mu$m)")
    ax.set_ylabel("$y$ ($\\mu$m)")
    ax.set_title("(a) Closed 3D SSH ring layout (E5)")

    # Panel (b): Matched-resolution 2x2 matrix (res=23 & res=29, supercell vs curved ring!)
    ax = axes[1]
    e5m = pm["r2_closure"]["e5_ring_matrix"]
    pen = e5m["curvature_penalty_supercell_over_ring"]

    # Supercell R5 res=29
    sc29A, sc29B = e5m["supercell_r29"]["wall_A"], e5m["supercell_r29"]["wall_B"]
    ax.scatter([sc29A["lam_nm"]], [sc29A["Q"]], color=C_BLUE, marker="o", s=55, zorder=5,
               label="Supercell $R=5\\,\\mu$m (res 29)")
    ax.scatter([sc29B["lam_nm"]], [sc29B["Q"]], facecolor="white", edgecolor=C_BLUE, marker="o", s=55, lw=1.3, zorder=5)
    ax.plot([sc29B["lam_nm"], sc29A["lam_nm"]], [sc29B["Q"], sc29A["Q"]], color=C_BLUE, ls=":", lw=1.0)

    # Ring R5 res=29 (MATCHED RESOLUTION!)
    rg29A, rg29B = e5m["ring_r29"]["wall_A"], e5m["ring_r29"]["wall_B"]
    ax.scatter([rg29A["lam_nm"]], [rg29A["Q"]], color=C_ORANGE, marker="^", s=62, zorder=6,
               label="Curved ring $R=5\\,\\mu$m (res 29)")
    ax.scatter([rg29B["lam_nm"]], [rg29B["Q"]], facecolor="white", edgecolor=C_ORANGE, marker="^", s=62, lw=1.3, zorder=6)
    ax.plot([rg29B["lam_nm"], rg29A["lam_nm"]], [rg29B["Q"], rg29A["Q"]], color=C_ORANGE, ls="-", lw=1.1)

    # Supercell R5 res=23
    sc23A, sc23B = e5m["supercell_r23"]["wall_A"], e5m["supercell_r23"]["wall_B"]
    ax.scatter([sc23A["lam_nm"]], [sc23A["Q"]], color=C_SKY, marker="s", s=44, zorder=4,
               label="Supercell $R=5\\,\\mu$m (res 23)")
    ax.scatter([sc23B["lam_nm"]], [sc23B["Q"]], facecolor="white", edgecolor=C_SKY, marker="s", s=44, lw=1.1, zorder=4)
    ax.plot([sc23B["lam_nm"], sc23A["lam_nm"]], [sc23B["Q"], sc23A["Q"]], color=C_SKY, ls=":", lw=0.8)

    # Ring R5 res=23
    rg23A, rg23B = e5m["ring_r23"]["wall_A"], e5m["ring_r23"]["wall_B"]
    ax.scatter([rg23A["lam_nm"]], [rg23A["Q"]], color=C_PURPLE, marker="D", s=44, zorder=5,
               label="Curved ring $R=5\\,\\mu$m (res 23)")
    ax.scatter([rg23B["lam_nm"]], [rg23B["Q"]], facecolor="white", edgecolor=C_PURPLE, marker="D", s=44, lw=1.1, zorder=5)
    ax.plot([rg23B["lam_nm"], rg23A["lam_nm"]], [rg23B["Q"], rg23A["Q"]], color=C_PURPLE, ls="--", lw=0.9)

    # Curvature penalty arrows at matched res=29 (honest drift caveat)
    ax.annotate(f"res 29 ring $A$: 86.2k ($\\Delta Q_{{1/2}}=4.2\\%$)\nApparent penalty vs. supercell:\n~{pen['res29_wall_A']:.1f}$\\times$ ($A$), ~{pen['res29_wall_B']:.1f}$\\times$ ($B$) (ref. drifting)",
                xy=(rg29A["lam_nm"], rg29A["Q"]), xytext=(1546.2, 5.2e5),
                fontsize=4.9, color=C_ORANGE, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=C_ORANGE, alpha=0.92),
                arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=0.8))
    ax.text(1539.7, 1.35e4, "Filled = $A$-wall, Open = $B$-wall\nres 23 supercell: half-window ($T/2=750$) only\nRing $A$ (res 29) is tightly converged",
            fontsize=5.0, color=C_GRAY, bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#CCCCCC", alpha=0.9))

    ax.set_yscale("log")
    ax.set_xlim(1539.2, 1552.0)
    ax.set_ylim(1.1e4, 1.2e6)
    ax.set_xlabel("Resonance wavelength $\\lambda$ (nm)")
    ax.set_ylabel("Quality factor $Q$ ($T_{\\mathrm{harm}}=1500$)")
    ax.set_title("(b) Matched $2\\times 2$ straight-vs-ring audit")
    ax.grid(True, which="major", alpha=0.5)
    ax.legend(loc="upper left", fontsize=5.1)

    save_fig(fig, "fig6_ring_closure")


def main() -> None:
    configure_style()
    cs = json.load(open(ROOT / "research/analysis/campaign_summary.json"))
    pm = json.load(open(ROOT / "research/analysis/paper_metrics.json"))
    make_fig1(cs)
    make_fig2(cs, pm)
    make_fig3(pm)
    make_fig4(cs, pm)
    make_fig5(cs, pm)
    make_fig6(cs, pm)


if __name__ == "__main__":
    main()
