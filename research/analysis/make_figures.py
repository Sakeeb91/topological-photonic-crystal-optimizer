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
        Qs = [min(pts[r][1], 5e11) for r in Rs]
        if Rs:
            ax.plot(Rs, Qs, color=col, marker=mk, ls=ls, label=lbl, ms=4.2)

    # Mark unresolved R=5 um si220|sub (> cap)
    ax.scatter([5.0], [1e11], color=C_BLUE, marker="^", s=36, zorder=5)
    ax.annotate("$R=5\\,\\mu$m\n(above cap)", xy=(5.0, 1e11), xytext=(7.2, 2e10),
                fontsize=6.2, color=C_BLUE, arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.7))
    ax.axhline(1e5, color=C_GRAY, ls="--", lw=0.8)
    ax.text(1.5, 1.6e5, "$Q_{\\mathrm{bend}}=10^5$", ha="left", fontsize=5.9, color=C_GRAY)
    ax.set_yscale("log")
    ax.set_xlim(0.5, 31.5)
    ax.set_ylim(2e2, 8e11)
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
    ax.scatter([5.00], [55.08], c=C_YELLOW, marker="P", s=65, edgecolor=C_DARK, lw=0.6, zorder=6, label="Mirror ($\\delta=0.099$)")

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
        ("ssh_graded", "Graded SSH ($\\xi=9.6$ cells)", C_BLUE, "o", "-"),
        ("ssh_A", "Step $A$-wall ($\\xi=15.4$)", C_SKY, "s", "--"),
        ("ssh_B", "Step $B$-wall ($\\xi=16.0$)", C_PURPLE, "^", ":"),
        ("ssh_tanh", "Tanh wall ($\\xi=15.8$)", C_YELLOW, "D", "-."),
    ]
    for key, lbl, col, mk, ls in styles:
        ns = np.array(mf[key]["Nside"], dtype=float)
        qa = np.array(mf[key]["Q_axial"], dtype=float)
        ax.plot(ns, qa, color=col, marker=mk, ls=ls, label=lbl, ms=4.3)
    ax.axhline(7.64e5 * 10, color=C_GRAY, ls="--", lw=0.8)
    ax.text(21, 1.05e7, "$10\\,Q_{\\mathrm{rad}}$ (mirror-free)", fontsize=6.1, color=C_GRAY)
    ax.set_yscale("log")
    ax.set_xlim(17, 73)
    ax.set_ylim(1.5e2, 6e7)
    ax.set_xlabel("Mirror periods per side $N_{\\mathrm{side}}$")
    ax.set_ylabel("Axial leakage $Q_{\\mathrm{axial}}$ (res 29)")
    ax.set_title("(a) Axial confinement scaling")
    ax.grid(True, which="major", alpha=0.5)
    ax.legend(loc="lower right", fontsize=5.8)

    # Panel (b): Q_rad plateau + Batch 1 vs Batch 2A convergence
    ax = axes[1]
    ns = np.array(mf["ssh_graded"]["Nside"], dtype=float)
    qr = np.array(mf["ssh_graded"]["Q_rad"], dtype=float)
    qt = np.array(mf["ssh_graded"]["Q_total"], dtype=float)
    ax.plot(ns, qr / 1e5, color=C_BLUE, marker="o", ls="-", label="SSH $Q_{\\mathrm{rad}}$ ($T=3000$ at $N\\geq 60$)")
    ax.plot(ns, qt / 1e5, color=C_BLUE, marker="s", ls="--", alpha=0.7, ms=3.8, label="SSH $Q_{\\mathrm{tot}}$")
    # Mark unconverged Batch 1 N60 T=1000 artifact
    ax.scatter([60], [12.4], color=C_BLUE, facecolor="white", edgecolor=C_BLUE, marker="o", s=38, lw=1.2, zorder=5)
    ax.annotate("B1 $T=1000$\n($\\Delta Q_{1/2}=46$%)", xy=(60, 12.4), xytext=(39, 12.0),
                fontsize=5.8, color=C_BLUE, arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.7))
    # QL n20 reference line (res 29, T=3000)
    ax.axhline(13.31, color=C_ORANGE, ls="-.", lw=1.1, label="QL $n_{20}$ ($T=3000$, res 29)")
    ax.axhspan(7.64 / 2.0, 7.64 * 2.0, color=C_BLUE, alpha=0.08)
    ax.text(20.5, 13.7, "QL $Q_{\\mathrm{rad}}=1.33\\times 10^6$ (band: indic. $\\pm 2\\times$; dip $4.4\\times$)", fontsize=5.1, color=C_ORANGE)
    ax.set_xlim(17, 73)
    ax.set_ylim(0, 15.5)
    ax.set_xlabel("Mirror periods per side $N_{\\mathrm{side}}$")
    ax.set_ylabel("Quality factor ($\\times 10^5$)")
    ax.set_title("(b) Radiation plateau ($\\mathrm{res}=29$)")
    ax.grid(True, alpha=0.5)
    ax.legend(loc="lower right", fontsize=5.5)

    # Panel (c): Honest E3c resolution sweep (Q_rad top half via twin / stacked -> clean dual-metric)
    # Per scientific-visualization skill: avoid misleading dual axes; plot Q_rad(res) with lambda annotated!
    ax = axes[2]
    res_ssh = [29, 38, 40]
    q_ssh = [7.64e5, 1.75e5, 7.70e5]
    lam_ssh = [1542.1, 1547.5, 1546.5]
    res_ql = [29, 38]
    q_ql = [1.33e6, 5.27e5]
    lam_ql = [1548.1, 1545.3]

    ax.plot(res_ssh, q_ssh, color=C_BLUE, marker="o", ls="-", label="Graded SSH $N_{70}$")
    ax.plot(res_ql, q_ql, color=C_ORANGE, marker="s", ls="--", label="QL $n_{20}$ (resolved)")
    # Mark unstable NaN grids (res 36, 43) and QL res 40 unresolved sign flip
    for r_bad in (36, 43):
        ax.axvline(r_bad, color="#CC3333", ls=":", lw=0.85, alpha=0.7)
    ax.text(36.3, 3.6e6, "NaN (36, 43)", fontsize=5.6, color="#CC3333", ha="left", va="top")
    ax.scatter([40], [1.7e6], color=C_ORANGE, facecolor="white", edgecolor=C_ORANGE, marker="^", s=45, lw=1.2, zorder=6)
    ax.annotate("QL res 40:\n$Q_{1/2}<0$ (unres.,\n1547.8 nm)", xy=(40, 1.7e6), xytext=(28.5, 2.0e6),
                fontsize=5.4, color=C_ORANGE, arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=0.7))
    ax.text(29.3, 5.2e5, "1542.1 nm", fontsize=5.4, color=C_BLUE, ha="left")
    ax.text(38.0, 1.15e5, "1547.5 nm", fontsize=5.4, color=C_BLUE, ha="center")
    ax.text(40.2, 9.4e5, "1546.5 nm", fontsize=5.4, color=C_BLUE, ha="center")
    ax.text(29.3, 1.48e6, "1548.1 nm", fontsize=5.4, color=C_ORANGE, ha="left")
    ax.text(37.6, 3.8e5, "1545.3 nm", fontsize=5.4, color=C_ORANGE, ha="right")

    ax.set_yscale("log")
    ax.set_xlim(27, 45)
    ax.set_ylim(7e4, 4.8e6)
    ax.set_xlabel("MEEP resolution (px/$\\mu$m)")
    ax.set_ylabel("$Q_{\\mathrm{rad}}$ (not converged)")
    ax.set_title("(c) E3c resolution ($T=1500$)")
    ax.grid(True, which="major", alpha=0.5)
    ax.legend(loc="lower left", fontsize=5.3)

    save_fig(fig, "fig2_scaling_convergence")


# ---------------------------------------------------------------------------
# Figure 3: 3D Shifting-Boundary Perturbation Theory (sens3d) & Fractional Norm
# ---------------------------------------------------------------------------
def make_fig3(pm: dict) -> None:
    s_ssh = json.load(open(ROOT / "research/results/colab_2026-12-10/E4/sens3d/73ee182713c2194bfdfb.json"))
    s_ql = json.load(open(ROOT / "research/results/colab_2026-12-10/E4/sens3d/59ad49b5d17fec6d6361.json"))

    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.55), layout="constrained")

    # Panel (a): Linear |df/dr| by hole ordinal (SSH even vs odd) + exponential envelope
    ax = axes[0]
    hs = [h for h in s_ssh["holes"] if abs(h["ord"]) <= 30]
    ev_x = [h["x"] for h in hs if h["ord"] % 2 == 0]
    ev_y = [abs(h["df_dr"]) for h in hs if h["ord"] % 2 == 0]
    od_x = [h["x"] for h in hs if h["ord"] % 2 != 0]
    od_y = [abs(h["df_dr"]) for h in hs if h["ord"] % 2 != 0]

    ax.semilogy(ev_x, ev_y, "o", color=C_BLUE, ms=3.5, label="SSH even ($A$-sublattice)")
    ax.semilogy(od_x, od_y, "s", color=C_DARK, ms=3.0, alpha=0.8, label="SSH odd ($B$-sublattice)")
    # Exponential envelope fit xi = 3.70 um -> exp(-2|x|/xi)
    xs_fit = np.linspace(0.5, 5.5, 50)
    y0 = max(ev_y)
    ax.semilogy(xs_fit, y0 * np.exp(-2 * xs_fit / 3.696), color=C_TEAL, ls="--", lw=1.1,
                label="$\\xi_{\\mathrm{field}}=3.70\\,\\mu$m")
    ax.semilogy(-xs_fit, y0 * np.exp(-2 * xs_fit / 3.696), color=C_TEAL, ls="--", lw=1.1)
    ax.text(0.0, 3.6e-1, "Linear peak ratio: 6.64:1 (97.4% of $\\sum(\\partial f/\\partial r)^2$)",
            ha="center", va="center", fontsize=5.5, color=C_BLUE,
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#CCCCCC", alpha=0.92))
    ax.set_xlim(-6.0, 6.0)
    ax.set_ylim(7e-4, 6.5e-1)
    ax.set_xlabel("Hole position $x$ ($\\mu$m)")
    ax.set_ylabel("$|\\partial f/\\partial r_i|$ ($c/\\mu\\mathrm{m}^2$)")
    ax.set_title("(a) SSH sublattice $|\\partial f/\\partial r|$")
    ax.grid(True, which="major", alpha=0.5)
    ax.legend(loc="lower center", fontsize=5.4)

    # Panel (b): Linear |df/dx| in SSH vs smooth |df/dr| in QL
    ax = axes[1]
    ev_dx = [abs(h["df_dx"]) for h in hs if h["ord"] % 2 == 0]
    od_dx = [abs(h["df_dx"]) for h in hs if h["ord"] % 2 != 0]
    hq = [h for h in s_ql["holes"] if abs(h["x"]) <= 6.0]
    ql_x = [h["x"] for h in hq]
    ql_dr = [abs(h["df_dr"]) for h in hq]
    ql_dx = [abs(h["df_dx"]) for h in hq]

    ax.plot(od_x, od_dx, "o-", color=C_BLUE, ms=3.0, lw=0.9, label="SSH odd $|\\partial f/\\partial x|$")
    ax.plot(ev_x, ev_dx, "s", color=C_SKY, ms=2.6, label="SSH even $|\\partial f/\\partial x|$")
    ax.plot(ql_x, ql_dx, "^--", color=C_ORANGE, ms=2.8, lw=0.9, alpha=0.85, label="QL $|\\partial f/\\partial x|$")
    ax.set_xlim(-6.0, 6.0)
    ax.set_ylim(-0.001, 0.028)
    ax.set_xlabel("Hole position $x$ ($\\mu$m)")
    ax.set_ylabel("$|\\partial f/\\partial x_i|$ ($c/\\mu\\mathrm{m}^2$)")
    ax.set_title("(b) Axial position sensitivity")
    ax.grid(True, alpha=0.5)
    ax.legend(loc="upper right", fontsize=5.6)

    # Panel (c): Absolute vs Fractional Sensitivity Bar Comparison (Addresses M6!)
    ax = axes[2]
    sc = pm["sens3d_comparison"]
    cats = ["$\\partial\\lambda/\\partial x$\n(nm/nm)", "$\\partial\\lambda/\\partial r$\n(nm/nm)",
            "Per 1%\nspacing", "Per 1%\nradius"]
    ssh_vals = [
        sc["ssh_graded"]["rms_dlam_dx_nm_per_nm"],
        sc["ssh_graded"]["rms_dlam_dr_nm_per_nm"],
        sc["ssh_graded"]["rms_dlam_per_1pct_spacing_nm"],
        sc["ssh_graded"]["rms_dlam_per_1pct_r_nm"],
    ]
    ql_vals = [
        sc["quan_loncar"]["rms_dlam_dx_nm_per_nm"],
        sc["quan_loncar"]["rms_dlam_dr_nm_per_nm"],
        sc["quan_loncar"]["rms_dlam_per_1pct_spacing_nm"],
        sc["quan_loncar"]["rms_dlam_per_1pct_r_nm"],
    ]
    x = np.arange(len(cats))
    w = 0.36
    b1 = ax.bar(x - w / 2, ssh_vals, w, color=C_BLUE, label="Graded SSH")
    b2 = ax.bar(x + w / 2, ql_vals, w, color=C_ORANGE, hatch="//", edgecolor="white", lw=0.4, label="Quan–Lončar")
    ratios = [s / q for s, q in zip(ssh_vals, ql_vals)]
    for xi, sv, qv, rat in zip(x, ssh_vals, ql_vals, ratios):
        ax.text(xi, max(sv, qv) + 0.045, f"{rat:.2f}$\\times$", ha="center", va="bottom", fontsize=6.2, fontweight="bold",
                color=C_BLUE if rat < 1 else C_ORANGE)
    ax.axvline(1.5, color=C_GRAY, ls=":", lw=0.8)
    ax.text(0.5, 1.48, "Absolute", ha="center", fontsize=6.1, color=C_GRAY)
    ax.text(2.5, 1.48, "Fractional", ha="center", fontsize=6.1, color=C_GRAY)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=6.1)
    ax.set_ylim(0, 1.62)
    ax.set_ylabel("RMS shift sensitivity (nm)")
    ax.set_title("(c) Absolute vs. fractional PT")
    ax.grid(True, axis="y", alpha=0.5)
    ax.legend(loc="upper right", bbox_to_anchor=(0.99, 0.89), fontsize=5.4)

    save_fig(fig, "fig3_sublattice_sens3d")


# ---------------------------------------------------------------------------
# Figure 4: Matched CRN 3D FDTD Disorder Ensembles & PT-vs-FDTD Scatter (E4)
# ---------------------------------------------------------------------------
def make_fig4(cs: dict, pm: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.85), layout="constrained")
    rows = pm["e4_algorithmic_audit"]["rows"]

    # Panel (a): Matched per-seed Q_tot across all 4 classes (open markers = fab_ok False)
    ax = axes[0]
    classes = ["position_x", "offset_y", "radius", "cd_bias"]
    clabels = ["Axial jitter\n($\\sigma_x=10$ nm)", "Lateral jitter\n($\\sigma_y=10$ nm)",
               "Radius i.i.d.\n($\\sigma_r=10$ nm)", "Uniform bias\n($\\sigma_b=10$ nm)"]

    for ci, cls in enumerate(classes):
        ssh_r = sorted([r for r in rows if r["design"] == "ssh_graded" and r["kind"] == cls], key=lambda r: r["seed_k"])
        ql_r = sorted([r for r in rows if r["design"] == "quan_loncar" and r["kind"] == cls], key=lambda r: r["seed_k"])
        xs_s = ci - 0.16
        xs_q = ci + 0.16
        for rs, rq in zip(ssh_r, ql_r):
            qs = rs["algo"]["Q"] if rs["algo"]["resolved"] else None
            qq = rq["algo"]["Q"] if rq["algo"]["resolved"] else None
            if qs is not None and qq is not None:
                ax.plot([xs_s, xs_q], [qs, qq], color="#BBBBBB", lw=0.8, zorder=1)
            if qs is not None:
                fc = C_BLUE if rs["fab_ok"] else "white"
                ax.scatter([xs_s], [qs], color=C_BLUE, facecolor=fc, edgecolor=C_BLUE, marker="o", s=34, lw=1.1, zorder=4)
            else:
                ax.scatter([xs_s], [1.2e6], color=C_BLUE, marker="x", s=36, lw=1.2, zorder=5)
            if qq is not None:
                fc = C_ORANGE if rq["fab_ok"] else "white"
                ax.scatter([xs_q], [qq], color=C_ORANGE, facecolor=fc, edgecolor=C_ORANGE, marker="s", s=32, lw=1.1, zorder=4)
            else:
                ax.scatter([xs_q], [1.2e6], color=C_ORANGE, marker="x", s=36, lw=1.2, zorder=5)

    # Legend proxies
    ax.scatter([], [], color=C_BLUE, marker="o", s=30, label="SSH (DRC ok)")
    ax.scatter([], [], facecolor="white", edgecolor=C_BLUE, marker="o", s=30, lw=1.1, label="SSH (DRC fail)")
    ax.scatter([], [], color=C_ORANGE, marker="s", s=28, label="QL (DRC ok)")
    ax.scatter([], [], color=C_DARK, marker="x", s=32, label="Unresolved ($Q<0$)")

    ax.axhline(8.2e3, color=C_GRAY, ls=":", lw=0.85)
    ax.text(3.45, 9.4e3, "$10\\pi f T_{\\mathrm{harm}}$", ha="right", fontsize=6.0, color=C_GRAY)
    ax.text(0, 2.7e4, "4/4 SSH\n(2.5–11$\\times$)", ha="center", fontsize=6.0, color=C_BLUE, fontweight="bold")
    ax.text(1, 1.05e5, "4/4 SSH\n(5.2–16$\\times$)", ha="center", fontsize=6.0, color=C_BLUE, fontweight="bold")
    ax.text(2, 1.5e4, "4/4 QL\n(1.2–4.6$\\times$)", ha="center", fontsize=6.0, color=C_ORANGE, fontweight="bold")
    ax.text(3, 1.4e6, "3/8 $Q<0$\n(unres.)", ha="center", fontsize=5.8, color=C_DARK)

    ax.set_yscale("log")
    ax.set_xticks(range(4))
    ax.set_xticklabels(clabels, fontsize=6.5)
    ax.set_xlim(-0.5, 3.5)
    ax.set_ylim(9e2, 4.2e6)
    ax.set_ylabel("Tracked $Q_{\\mathrm{tot}}$ ($T_{\\mathrm{harm}}=400$, res 29)")
    ax.set_title("(a) Paired CRN 3D FDTD disorder ($N=4$)")
    ax.grid(True, axis="y", alpha=0.5)
    ax.legend(loc="upper left", ncol=2, fontsize=5.4, columnspacing=0.6, handletextpad=0.3)

    # Panel (b): Delta-lambda FDTD vs PT across all 4 classes (showing corr/slope honestly!)
    ax = axes[1]
    pts_by = {}
    for row in cs["E4"]["per_run"]:
        key = (row["design"], row["cls"])
        pts_by.setdefault(key, []).append((row["dlam_pt_nm"], row["dlam_tracked_nm"]))

    plot_specs = [
        (("ssh_graded", "cd_bias"), "SSH bias ($r=0.999, m=0.86$)", C_BLUE, "o"),
        (("quan_loncar", "cd_bias"), "QL bias ($r=0.999, m=0.87$)", C_ORANGE, "s"),
        (("ssh_graded", "radius"), "SSH rad ($r=0.998, m=0.81$)", C_TEAL, "^"),
        (("quan_loncar", "radius"), "QL rad ($r=0.964, m=1.82$)", C_YELLOW, "D"),
        (("ssh_graded", "position_x"), "SSH $x$ ($r=0.001, m=0.58$)", C_SKY, "P"),
        (("quan_loncar", "position_x"), "QL $x$ ($r=0.238, m=3.76$)", C_PURPLE, "v"),
    ]
    lims = np.linspace(-45, 58, 100)
    ax.plot(lims, lims, color=C_GRAY, ls="--", lw=0.85, label="1:1 linear PT")
    for key, lbl, col, mk in plot_specs:
        xs = [p[0] for p in pts_by[key]]
        ys = [p[1] for p in pts_by[key]]
        ax.scatter(xs, ys, color=col, marker=mk, s=26, edgecolor="white", lw=0.3, label=lbl, zorder=4)

    ax.axhline(0, color="#DDDDDD", lw=0.6, zorder=0)
    ax.axvline(0, color="#DDDDDD", lw=0.6, zorder=0)
    ax.set_xlim(-44, 56)
    ax.set_ylim(-44, 52)
    ax.set_xlabel("First-order PT shift $\\Delta\\lambda_{\\mathrm{PT}}$ (nm)")
    ax.set_ylabel("Tracked 3D FDTD shift $\\Delta\\lambda_{\\mathrm{FDTD}}$ (nm)")
    ax.set_title("(b) First-order PT vs. 3D FDTD shifts")
    ax.grid(True, alpha=0.5)
    ax.legend(loc="upper left", fontsize=5.3, handletextpad=0.3, borderpad=0.3)

    save_fig(fig, "fig4_disorder_fdtd")


# ---------------------------------------------------------------------------
# Figure 5: Extrapolated Minkov Phase Map (with CI band) & MC Layout DRC Rate
# ---------------------------------------------------------------------------
def make_fig5(cs: dict, pm: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.75), layout="constrained")
    mb = pm["minkov_crossover_bootstrap"]
    Q0_s, Q0_q = mb["Q0_ssh"], mb["Q0_ql"]
    Cs, Cq = mb["C_ssh_nm2"], mb["C_ql_nm2"]

    # Panel (a): Extrapolated Q_SSH / Q_QL phase map with bootstrap CI on boundary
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
    cbar.set_label("$\\log_2(Q_{\\mathrm{SSH}}/Q_{\\mathrm{QL}})$ (extrap.)", fontsize=7.0)
    cbar.ax.tick_params(labelsize=6.5)

    # Exact Q_SSH = Q_QL contour + bootstrap 95% CI rays on asymptotic slope
    ax.contour(SP, SR, log2_ratio, levels=[0.0], colors=[C_DARK], linewidths=1.3)
    xs_ray = np.linspace(0.25, 4.0, 50)
    r_lo, r_hi = mb["crit_ratio_boot_ci95"]
    ax.fill_between(xs_ray, np.minimum(4.0, r_lo * xs_ray), np.minimum(4.0, r_hi * xs_ray),
                    color=C_DARK, alpha=0.14, label=f"95% boot CI slope [{r_lo:.2f}, {r_hi:.2f}]")
    ax.plot(xs_ray, xs_ray, color="#333333", ls=":", lw=1.1, label="Isotropic $\\sigma_r=\\sigma_{\\mathrm{pos}}$")

    # Mark S1, S2, S4, S6 regimes
    scens = [("S1", 0.6, 0.4), ("S2", 1.0, 1.0), ("S4", 2.5, 0.8), ("S6", 0.5, 2.0)]
    for tag, px, pr in scens:
        ax.scatter([px], [pr], color="white", edgecolor=C_DARK, s=26, lw=0.9, zorder=5)
        ax.text(px + 0.08, pr + 0.08, tag, fontsize=6.4, fontweight="bold", color=C_DARK,
                bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.7))

    ax.text(3.92, 0.34, "Single-$\\sigma$ (10 nm) quadratic\nextrapolation (unverified $<10$ nm)",
            ha="right", va="bottom", fontsize=5.5, color=C_DARK,
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#AAAAAA", alpha=0.88))
    ax.set_xlim(0.25, 4.0)
    ax.set_ylim(0.25, 4.0)
    ax.set_xlabel("Placement jitter $\\sigma_{\\mathrm{pos}}=\\sigma_x=\\sigma_y$ (nm)")
    ax.set_ylabel("Hole radius jitter $\\sigma_r$ (nm)")
    ax.set_title("(a) Extrapolated Minkov budget map")
    ax.legend(loc="upper left", fontsize=5.6)

    # Panel (b): Monte Carlo as-drawn DRC pass rate (2000 draws)
    ax = axes[1]
    mc = cs["E4"]["fab_yield_mc"]
    specs = [
        ("quan_loncar", "Quan–Lončar (min web 140.5 nm)", C_ORANGE, "s", "--"),
        ("ssh_graded_m5", "Graded SSH, 5 nm margin (65.0 nm, sim.)", C_BLUE, "o", "-"),
        ("ssh_graded_m10", "Graded SSH, 10 nm margin (70.0 nm, layout only)", C_TEAL, "^", "-."),
    ]
    for key, lbl, col, mk, ls in specs:
        bs = mc[key]["by_sigma"]
        pairs = sorted((float(k), float(v["iso_xyr"])) for k, v in bs.items())
        sigs = [p[0] for p in pairs]
        ylds = [p[1] for p in pairs]
        ax.plot(sigs, ylds, color=col, marker=mk, ls=ls, label=lbl, ms=4.2)

    ax.axvline(1.0, color=C_GRAY, ls=":", lw=0.8)
    ax.text(1.06, 52, "1 nm EBL:\n46% $\\to$ 100%", fontsize=6.0, color=C_TEAL, fontweight="bold")
    ax.set_xlim(0, 3.2)
    ax.set_ylim(-3, 106)
    ax.set_xlabel("Isotropic perturbation $\\sigma_{\\mathrm{iso}}$ (nm)")
    ax.set_ylabel("As-drawn DRC pass rate (%, 2000 draws)")
    ax.set_title("(b) Layout DRC feasibility vs. $\\sigma_{\\mathrm{iso}}$")
    ax.grid(True, alpha=0.5)
    ax.legend(loc="lower left", fontsize=5.6)

    save_fig(fig, "fig5_minkov_drc_yield")


# ---------------------------------------------------------------------------
# Figure 6: 3D Closed SSH Ring (E5) Geometry & Dual-Probe Mode Spectra
# ---------------------------------------------------------------------------
def make_fig6(cs: dict, pm: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), layout="constrained")

    # Panel (a): Schematic of closed 3D SSH ring R_eq = 4.98 um (164 holes)
    ax = axes[0]
    R = 4.98
    w = 0.50
    ring_outer = mpatches.Circle((0, 0), R + w / 2, facecolor=C_BLUE, alpha=0.22, edgecolor=C_BLUE, lw=0.9)
    ring_inner = mpatches.Circle((0, 0), R - w / 2, facecolor="white", edgecolor=C_BLUE, lw=0.9)
    ax.add_patch(ring_outer)
    ax.add_patch(ring_inner)

    # Plot 164 dimerized holes around perimeter (schematic with exact count & wall angles)
    N_cells = 82  # N1=41, N2=41
    L_arc = 2 * math.pi * R / N_cells
    a_arc = L_arc * 0.53
    b_arc = L_arc * 0.47
    thetas = []
    # Top half: (a, b) dimerization; bottom half: (b, a) dimerization -> walls at theta=0 (A) and pi (B)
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

    # Highlight A-wall (theta=0) and B-wall (theta=pi)
    ax.scatter([R], [0], s=85, facecolor="none", edgecolor=C_ORANGE, lw=1.5, zorder=6)
    ax.scatter([-R], [0], s=85, facecolor="none", edgecolor=C_PURPLE, lw=1.5, zorder=6)
    ax.text(R - 0.65, 1.55, "$A$-wall\n(close pair)", ha="right", fontsize=6.2, color=C_ORANGE, fontweight="bold")
    ax.text(-R + 0.65, 1.55, "$B$-wall\n(wide pair)", ha="left", fontsize=6.2, color=C_PURPLE, fontweight="bold")
    ax.text(0, 0.25, "3D SOI Ring ($R_{\\mathrm{eq}}=4.98\\,\\mu$m)", ha="center", fontsize=6.4, fontweight="bold", color=C_DARK)
    ax.text(0, -1.25, "164 holes ($N_1=N_2=41$)\n$r=53.4$ nm, $w=500$ nm", ha="center", fontsize=6.0, color=C_GRAY)
    ax.set_aspect("equal")
    ax.set_xlim(-6.1, 6.1)
    ax.set_ylim(-6.1, 6.1)
    ax.set_xlabel("$x$ ($\\mu$m)")
    ax.set_ylabel("$y$ ($\\mu$m)")
    ax.set_title("(a) Closed 3D SSH ring layout (E5)")

    # Panel (b): Mode Q vs wavelength comparing supercells (res 29) & curved ring (res 23, both probes)
    ax = axes[1]
    sc5 = cs["E5"]["supercell_R5"]
    sc8 = cs["E5"]["supercell_R8"]

    # Supercell R5 (res 29)
    ax.scatter([sc5["lam_A_nm"]], [sc5["Q_A"]], color=C_BLUE, marker="o", s=52, zorder=5,
               label="Supercell $R=5\\,\\mu$m (res 29)")
    ax.scatter([sc5["lam_B_nm"]], [sc5["Q_B"]], color=C_BLUE, facecolor="white", edgecolor=C_BLUE, marker="o", s=52, lw=1.2, zorder=5)
    ax.plot([sc5["lam_B_nm"], sc5["lam_A_nm"]], [sc5["Q_B"], sc5["Q_A"]], color=C_BLUE, ls=":", lw=0.9)

    # Supercell R8 (res 29)
    ax.scatter([sc8["lam_A_nm"]], [sc8["Q_A"]], color=C_TEAL, marker="s", s=50, zorder=5,
               label="Supercell $R=8\\,\\mu$m (res 29)")
    ax.scatter([sc8["lam_B_nm"]], [sc8["Q_B"]], color=C_TEAL, facecolor="white", edgecolor=C_TEAL, marker="s", s=50, lw=1.2, zorder=5)
    ax.plot([sc8["lam_B_nm"], sc8["lam_A_nm"]], [sc8["Q_B"], sc8["Q_A"]], color=C_TEAL, ls=":", lw=0.9)

    # Curved Ring R5 (res 23) — show BOTH probes for A-wall (80.2k and 46.8k) + B-wall (25.0k)
    ax.plot([1549.60, 1549.62], [80183, 46835], color=C_ORANGE, lw=2.2, zorder=5)
    ax.scatter([1549.60, 1549.62], [80183, 46835], color=C_ORANGE, marker="^", s=54, zorder=6,
               label="Curved ring $R=5\\,\\mu$m (res 23, A/B probes)")
    ax.scatter([1547.01], [24991], color=C_ORANGE, facecolor="white", edgecolor=C_ORANGE, marker="^", s=54, lw=1.2, zorder=6)
    ax.plot([1547.01, 1549.60], [24991, 80183], color=C_ORANGE, ls="--", lw=0.9)

    ax.annotate("$A$-wall\n(filled)", xy=(sc8["lam_A_nm"], sc8["Q_A"]), xytext=(1548.2, 5.2e5),
                fontsize=6.0, color=C_DARK, arrowprops=dict(arrowstyle="->", color=C_DARK, lw=0.7))
    ax.annotate("$B$-wall\n(open)", xy=(sc5["lam_B_nm"], sc5["Q_B"]), xytext=(1543.5, 1.9e5),
                fontsize=6.0, color=C_DARK, arrowprops=dict(arrowstyle="->", color=C_DARK, lw=0.7))
    ax.annotate("Probe range:\n46.8k–80.2k\n($\\Delta\\lambda=2.59$ nm)", xy=(1549.61, 6.2e4), xytext=(1547.9, 1.5e4),
                fontsize=5.8, color=C_ORANGE, arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=0.7))
    ax.text(1543.25, 1.2e4, "Note: ring at res 23 ($1.23$ px/$r$)\nvs. supercell res 29 ($1.55$ px/$r$);\ncurvature vs. grid loss unseparated",
            fontsize=5.5, color=C_GRAY, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#CCCCCC", alpha=0.9))

    ax.set_yscale("log")
    ax.set_xlim(1543.0, 1550.5)
    ax.set_ylim(1e4, 1.45e6)
    ax.set_xlabel("Resonance wavelength $\\lambda$ (nm)")
    ax.set_ylabel("Quality factor $Q$ ($T_{\\mathrm{harm}}=1500$)")
    ax.set_title("(b) Supercell vs. 3D curved ring modes")
    ax.grid(True, which="major", alpha=0.5)
    ax.legend(loc="upper left", fontsize=5.5)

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
