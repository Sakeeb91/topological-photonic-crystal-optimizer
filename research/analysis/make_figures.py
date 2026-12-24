#!/usr/bin/env python3
"""Generate publication-grade Paper 1 figures (Figs. 1-5, A1, B1) from raw JSONs.

Paper 1 covers nanobeam cavities only (bare-waveguide bend loss and 3D closed
rings live in research/analysis/make_ring_figures.py for Paper 2).

Design rules:
- Zero internal campaign labels in figure titles, axes, legends, or annotations.
- Okabe-Ito colorblind-safe palette with redundant marker/linestyle encodings.
- Exact physical journal column widths, constrained layout, 300 dpi PNG + vector PDF.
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
C_BLUE = "#0072B2"      # topological cavity / narrow-margin / SOI
C_ORANGE = "#D55E00"    # conventional cavity / SiN / nontopological
C_TEAL = "#009E73"      # wide-margin / axial / refined survey
C_PURPLE = "#CC79A7"    # secondary accent
C_YELLOW = "#E69F00"    # highlight / narrow-margin mirror star
C_SKY = "#56B4E9"       # first survey / light accent
C_SLATE = "#777777"     # abrupt walls family
C_DARK = "#222222"


def configure_style() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "font.size": 8.0,
        "axes.titlesize": 8.4,
        "axes.titleweight": "bold",
        "axes.labelsize": 7.8,
        "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.0,
        "legend.fontsize": 6.0,
        "legend.frameon": True,
        "legend.framealpha": 0.94,
        "legend.edgecolor": "#CCCCCC",
        "axes.linewidth": 0.75,
        "lines.linewidth": 1.35,
        "lines.markersize": 4.6,
        "grid.color": "#E4E4E4",
        "grid.linewidth": 0.55,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 300,
    })


def save_fig(fig: plt.Figure, stem: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"{stem}.{ext}", dpi=300)
    plt.close(fig)
    print(f"Saved {stem}.pdf/.png")


def load_raw_by_glob(pattern: str) -> list[dict]:
    return [json.loads(Path(p).read_text()) for p in sorted(glob.glob(str(ROOT / pattern)))]


# ---------------------------------------------------------------------------
# Figure 1: Layouts, Nitride Packing Limit, and SOI Band-Gap Margin Atlas
# ---------------------------------------------------------------------------
def make_fig1(pm: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.65), layout="constrained")

    # Panel (a): To-scale central cavity layouts
    ax = axes[0]
    s_ssh = json.loads((ROOT / "research/results/colab_2026-12-10/E4/sens3d/73ee182713c2194bfdfb.json").read_text())
    s_ql = json.loads((ROOT / "research/results/colab_2026-12-10/E4/sens3d/59ad49b5d17fec6d6361.json").read_text())

    y_ssh, y_ql = 0.85, -0.85
    w_beam = 0.50
    for yb, col in ((y_ssh, C_BLUE), (y_ql, C_ORANGE)):
        ax.add_patch(mpatches.Rectangle((-2.15, yb - w_beam / 2), 4.30, w_beam,
                                        facecolor=col, alpha=0.20, edgecolor=col, lw=0.9))
    for h in s_ssh["holes"]:
        if abs(h["x"]) <= 2.02:
            ec = C_BLUE if (h["ord"] % 2 == 0) else C_DARK
            ax.add_patch(mpatches.Circle((h["x"], y_ssh), h["r"], facecolor="white", edgecolor=ec, lw=0.85, zorder=3))
    for h in s_ql["holes"]:
        if abs(h["x"]) <= 2.02:
            ax.add_patch(mpatches.Circle((h["x"], y_ql), h["r"], facecolor="white", edgecolor=C_ORANGE, lw=0.85, zorder=3))

    ax.axvline(0, color=C_SLATE, ls=":", lw=0.7, zorder=1)
    ax.text(-2.08, y_ssh + 0.36, "Topological cavity", fontsize=6.4, color=C_BLUE, fontweight="bold")
    ax.text(-2.08, y_ssh - 0.50, "281 holes; blue: strong-field", fontsize=5.5, color=C_DARK)
    ax.text(-2.08, y_ql + 0.36, "Conventional tapered cavity", fontsize=6.4, color=C_ORANGE, fontweight="bold")
    ax.text(-2.08, y_ql - 0.50, "70 holes; 140.5 nm min. web", fontsize=5.5, color=C_DARK)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-2.20, 2.20)
    ax.set_ylim(-1.68, 1.68)
    ax.set_yticks([])
    ax.set_xlabel("Position along beam ($\\mu$m)")
    ax.set_title("(a) Cavity layouts (to scale)")

    # Panel (b): Feature-budget packing argument — why 400 nm SiN fails
    ax = axes[1]
    e2_files = load_raw_by_glob("research/results/modal_volume_2026-11-05/E2/mpb_cell/*.json")
    sin_Ls = [float(d["L"]) * 1000.0 for d in e2_files if d.get("platform") == "sin400"]
    sin_L_min, sin_L_max = min(sin_Ls), max(sin_Ls)

    y_pos = np.array([1.0, 0.0])
    bh = 0.34
    # SiN 400 nm: 4F = 480 nm vs L = 469-486 nm
    ax.barh(y_pos[1], 480.0, height=bh, color=C_ORANGE, alpha=0.82, edgecolor=C_DARK, lw=0.6,
            label="Minimum two-hole budget ($4F$)")
    ax.barh(y_pos[1] - bh, sin_L_max, height=bh * 0.62, color="#BBBBBB", edgecolor=C_DARK, lw=0.5,
            label="Available period ($L$)")
    ax.plot([sin_L_min, sin_L_max], [y_pos[1] - bh, y_pos[1] - bh], color=C_DARK, lw=2.4, solid_capstyle="butt")
    ax.text(485, y_pos[1] + 0.01, "480 nm", va="center", ha="left", fontsize=5.6, color=C_ORANGE, fontweight="bold")
    ax.text(491, y_pos[1] - bh, f"{sin_L_min:.0f}–{sin_L_max:.0f} nm\n(no room)", va="center", ha="left", fontsize=5.1, color=C_DARK)

    # SOI 220 nm: 4F = 240 nm vs L = 381.5 nm (headroom = 141.5 nm)
    ax.barh(y_pos[0], 240.0, height=bh, color=C_BLUE, alpha=0.85, edgecolor=C_DARK, lw=0.6)
    ax.barh(y_pos[0], 381.49 - 240.0, left=240.0, height=bh, color=C_TEAL, alpha=0.45,
            hatch="///", edgecolor=C_TEAL, lw=0.6, label="Room to alternate spacing")
    ax.barh(y_pos[0] - bh, 381.49, height=bh * 0.62, color="#BBBBBB", edgecolor=C_DARK, lw=0.5)
    ax.text(245, y_pos[0] + 0.01, "240", va="center", ha="left", fontsize=5.2, color=C_DARK, fontweight="bold")
    ax.text(388, y_pos[0] + 0.01, "+141 nm", va="center", ha="left", fontsize=5.5, color=C_TEAL, fontweight="bold")
    ax.text(388, y_pos[0] - bh, "381.5 nm", va="center", ha="left", fontsize=5.3, color=C_DARK)

    ax.set_yticks([y_pos[1] - bh * 0.35, y_pos[0] - bh * 0.35])
    ax.set_yticklabels(["SiN, 400 nm\n($F=120$ nm)", "SOI, 220 nm\n($F=60$ nm)"], fontsize=6.4)
    ax.set_xlim(0, 635)
    ax.set_ylim(-0.72, 1.85)
    ax.set_xlabel("Length per unit cell (nm)")
    ax.set_title("(b) Why the nitride process fails")
    ax.grid(True, axis="x", alpha=0.5)
    handles, labels = ax.get_legend_handles_labels()
    handles[0] = mpatches.Patch(facecolor="#888888", edgecolor=C_DARK, lw=0.6)
    ax.legend(handles, ["Min. two-hole budget ($4F$)", "Available period ($L$)", "Room to alternate spacing"],
              loc="upper center", ncol=1, fontsize=4.9, borderpad=0.25, framealpha=0.95)

    # Panel (c): Band gap vs. margin above minimum feature (consistent res-48 padded gaps for selected cells)
    ax = axes[2]
    sin_x, sin_y = [], []
    si1_x, si1_y = [], []
    si2_x, si2_y = [], []
    for d in e2_files:
        if not d.get("below_lightline", False):
            continue
        gap_nm = float(d.get("dlambda_nm", 0.0) or 0.0)
        if gap_nm <= 0:
            continue
        fab = d.get("fab", {})
        plat = d.get("platform")
        min_feat = 120.0 if plat == "sin400" else 60.0
        min_dim = min(float(fab.get("min_web_nm", 999)),
                      float(fab.get("min_hole_diameter_nm", 999)),
                      float(fab.get("min_rail_nm", 999)))
        margin = min_dim - min_feat
        if plat == "sin400":
            sin_x.append(margin)
            sin_y.append(gap_nm)
        elif d.get("res", 0) >= 48:
            si2_x.append(margin)
            si2_y.append(gap_nm)
        else:
            si1_x.append(margin)
            si1_y.append(gap_nm)

    # Consistent res-48 padded gaps from parity checks
    mp = pm["r2_closure"]["mpb_parity"]
    gap_core = mp["mpb_parity_core_d0060"]["gap_nm"]         # 33.07
    gap_m10 = mp["mpb_parity_mirror_m10_d0073"]["gap_nm"]    # 39.66
    gap_m5 = mp["mpb_parity_mirror_m5_d0099"]["gap_nm"]      # 54.68

    ax.scatter(sin_x, sin_y, c=C_ORANGE, marker="x", s=19, alpha=0.85, label="SiN, 400 nm (0 of 40 fit)")
    ax.scatter(si1_x, si1_y, c=C_SKY, marker="o", s=12, alpha=0.55, label="SOI, first survey")
    ax.scatter(si2_x, si2_y, c=C_TEAL, marker="s", s=16, alpha=0.80, label="SOI, refined survey")
    ax.scatter([12.48], [gap_core], c=C_BLUE, marker="*", s=92, edgecolor=C_DARK, lw=0.6, zorder=6, label="Reference cell")
    ax.scatter([10.00], [gap_m10], c=C_TEAL, marker="D", s=46, edgecolor=C_DARK, lw=0.6, zorder=6, label="Wide-margin mirror")
    ax.scatter([5.00], [gap_m5], c=C_YELLOW, marker="P", s=62, edgecolor=C_DARK, lw=0.6, zorder=6, label="Narrow-margin mirror")

    ax.axvline(0.0, color=C_ORANGE, ls="--", lw=0.85)
    ax.text(-1.4, 62.5, "minimum\nfeature", fontsize=5.3, color=C_ORANGE, va="top", ha="right")
    ax.set_xlim(-30, 30)
    ax.set_ylim(0, 66)
    ax.set_xlabel("Margin above minimum feature (nm)")
    ax.set_ylabel("Band gap (nm)")
    ax.set_title("(c) Band gap vs. margin")
    ax.grid(True, alpha=0.5)
    ax.legend(loc="lower left", fontsize=4.85, handletextpad=0.3, borderpad=0.22)

    save_fig(fig, "fig1_platform_unitcell")


# ---------------------------------------------------------------------------
# Figure 2: Mirror Leakage and Radiation Limit (2 clean panels)
# ---------------------------------------------------------------------------
def make_fig2(cs: dict, pm: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.75), layout="constrained")
    mf = cs["E3"]["mirror_fits"]
    m10 = pm["r2_closure"]["m10_optical"]

    # Panel (a): Mirror leakage Q vs periods per side
    ax = axes[0]
    abrupt_specs = [
        ("ssh_A", C_SLATE, "s", "--"),
        ("ssh_B", "#999999", "^", ":"),
        ("ssh_tanh", "#555555", "D", "-."),
    ]
    for idx, (key, col, mk, ls) in enumerate(abrupt_specs):
        ns = np.array(mf[key]["Nside"], dtype=float)
        qa = np.array(mf[key]["Q_axial"], dtype=float)
        lbl = "Abrupt walls ($\\delta=0.060$)" if idx == 0 else None
        ax.plot(ns, qa, color=col, marker=mk, ls=ls, ms=4.0, lw=1.1, label=lbl)

    ns_g = np.array(mf["ssh_graded"]["Nside"], dtype=float)
    qa_g = np.array(mf["ssh_graded"]["Q_axial"], dtype=float)
    ax.plot(ns_g, qa_g, color=C_BLUE, marker="o", ls="-", ms=4.4, label="Narrow-margin (65 nm web)")
    ax.plot([70, 90], [m10["N70"]["Q_axial"], m10["N90"]["Q_axial"]],
            color=C_TEAL, marker="P", ls="-", ms=5.0, label="Wide-margin (two points)")

    ax.axhline(7.64e5 * 10, color=C_DARK, ls="--", lw=0.8, alpha=0.65)
    ax.text(20, 1.05e7, "radiation-limited above this line", fontsize=5.6, color=C_DARK)
    ax.set_yscale("log")
    ax.set_xlim(17, 94)
    ax.set_ylim(1.5e2, 8e7)
    ax.set_xlabel("Mirror periods per side")
    ax.set_ylabel("Mirror-leakage $Q$")
    ax.set_title("(a) Mirror leakage")
    ax.grid(True, which="major", alpha=0.5)
    ax.legend(loc="lower right", fontsize=5.5)

    # Panel (b): Radiation limit (short-window 60-period artifact moved to Fig. A1)
    ax = axes[1]
    ns = np.array(mf["ssh_graded"]["Nside"], dtype=float)
    qr = np.array(mf["ssh_graded"]["Q_rad"], dtype=float) / 1e5
    qt = np.array(mf["ssh_graded"]["Q_total"], dtype=float) / 1e5
    ax.plot(ns, qr, color=C_BLUE, ls="-", lw=1.35, label="Radiation $Q$ (narrow-margin)")
    # Filled circles except N=50 (drift 15.4% at shorter window)
    for nval, qval in zip(ns, qr):
        if int(nval) == 50:
            ax.scatter([nval], [qval], facecolor="white", edgecolor=C_BLUE, marker="o", s=26, lw=1.1, zorder=5)
        else:
            ax.scatter([nval], [qval], color=C_BLUE, marker="o", s=24, zorder=5)
    ax.plot(ns, qt, color=C_BLUE, marker="s", ls="--", alpha=0.65, ms=3.5, label="Total $Q$ (narrow-margin)")

    qrad_m10_lo = m10["N90"]["Q_half"] / (m10["N90"]["Q_tot"] / m10["N90"]["Q_rad"]) / 1e5
    qrad_m10_hi = m10["N90"]["Q_rad"] / 1e5
    ax.plot([70, 90], [m10["N70"]["Q_rad"] / 1e5, qrad_m10_hi], color=C_TEAL, ls=":", lw=1.0, alpha=0.75)
    ax.scatter([70], [m10["N70"]["Q_rad"] / 1e5], color=C_TEAL, marker="P", s=38, zorder=5)
    ax.plot([90, 90], [qrad_m10_lo, qrad_m10_hi], color=C_TEAL, lw=2.3, zorder=5,
            label="Wide-margin (range, not converged)")
    ax.scatter([90, 90], [qrad_m10_lo, qrad_m10_hi], facecolor="white", edgecolor=C_TEAL, marker="P", s=34, lw=1.0, zorder=6)

    ax.axhline(13.31, color=C_ORANGE, ls="-.", lw=1.15)
    ax.text(20, 13.75, "conventional cavity, same grid", fontsize=5.6, color=C_ORANGE, fontweight="bold")

    ax.set_xlim(17, 94)
    ax.set_ylim(0, 16.2)
    ax.set_xlabel("Mirror periods per side")
    ax.set_ylabel("Quality factor ($\\times 10^5$)")
    ax.set_title("(b) Radiation limit")
    ax.grid(True, alpha=0.5)
    ax.legend(loc="lower right", fontsize=5.4)

    save_fig(fig, "fig2_scaling_convergence")


# ---------------------------------------------------------------------------
# Figure 3: What Is Actually Topological? Sublattice Locking & 4-Cavity Tradeoff
# ---------------------------------------------------------------------------
def make_fig3(pm: dict) -> None:
    s_ssh = json.loads((ROOT / "research/results/colab_2026-12-17/w1_mpb_sens/sens3d_ssh_graded_N70_veff.json").read_text())
    s_triv = json.loads((ROOT / "research/results/colab_2026-12-17/w1_mpb_sens/sens3d_trivial_defect_N40_veff.json").read_text())

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.65), layout="constrained")

    # Panel (a): Topological wall
    ax = axes[0]
    hs = [h for h in s_ssh["holes"] if abs(h["ord"]) <= 30]
    ax.semilogy([h["x"] for h in hs if h["ord"] % 2 == 0], [abs(h["df_dr"]) for h in hs if h["ord"] % 2 == 0],
                "o", color=C_BLUE, ms=3.5, label="Strong-field holes")
    ax.semilogy([h["x"] for h in hs if h["ord"] % 2 != 0], [abs(h["df_dr"]) for h in hs if h["ord"] % 2 != 0],
                "s", color=C_DARK, ms=2.8, alpha=0.82, label="Weak-field holes")
    xs_fit = np.linspace(2.0, 5.8, 50)
    y_tail = [abs(h["df_dr"]) for h in hs if h["ord"] % 2 == 0 and 1.9 <= abs(h["x"]) <= 2.3]
    y_ref = y_tail[0] * math.exp(2 * 2.0 / 3.696)
    ax.semilogy(xs_fit, y_ref * np.exp(-2 * xs_fit / 3.696), color=C_TEAL, ls="--", lw=1.05, label="Tail decay fit")
    ax.semilogy(-xs_fit, y_ref * np.exp(-2 * xs_fit / 3.696), color=C_TEAL, ls="--", lw=1.05)
    ax.text(0.0, 3.6e-1, "6.6 : 1", ha="center", va="center", fontsize=6.8, color=C_BLUE, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.20", fc="white", ec="#CCCCCC", alpha=0.94))
    ax.set_xlim(-6.0, 6.0)
    ax.set_ylim(7e-4, 6.8e-1)
    ax.set_xlabel("Hole position ($\\mu$m)")
    ax.set_ylabel("Radius sensitivity $|\\partial f/\\partial r_i|$ ($c/\\mu\\mathrm{m}^2$)")
    ax.set_title("(a) Topological wall")
    ax.grid(True, which="major", alpha=0.5)
    ax.legend(loc="lower center", fontsize=5.3)

    # Panel (b): Nontopological defect (identical y-limits)
    ax = axes[1]
    ht = [h for h in s_triv["holes"] if abs(h["ord"]) <= 30]
    ax.semilogy([h["x"] for h in ht if h["ord"] % 2 == 0], [abs(h["df_dr"]) for h in ht if h["ord"] % 2 == 0],
                "o", color=C_ORANGE, ms=3.5, label="Even holes")
    ax.semilogy([h["x"] for h in ht if h["ord"] % 2 != 0], [abs(h["df_dr"]) for h in ht if h["ord"] % 2 != 0],
                "s", color=C_DARK, ms=2.8, alpha=0.82, label="Odd holes")
    ax.text(0.0, 3.6e-1, "0.97 : 1", ha="center", va="center", fontsize=6.8, color=C_ORANGE, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.20", fc="white", ec="#CCCCCC", alpha=0.94))
    ax.set_xlim(-6.0, 6.0)
    ax.set_ylim(7e-4, 6.8e-1)
    ax.set_xlabel("Hole position ($\\mu$m)")
    ax.set_ylabel("Radius sensitivity $|\\partial f/\\partial r_i|$ ($c/\\mu\\mathrm{m}^2$)")
    ax.set_title("(b) Nontopological defect")
    ax.grid(True, which="major", alpha=0.5)
    ax.legend(loc="lower center", fontsize=5.4)

    # Panel (c): Four-cavity tradeoff (no mode-volume clutter; lives in Table II)
    ax = axes[2]
    s4 = pm["r2_closure"]["sens3d_veff_4cavities"]
    cavs = [
        ("ssh_graded", "Graded\nwall"),
        ("ssh_B", "Abrupt\nwall"),
        ("trivial_defect", "Non-\ntopological"),
        ("quan_loncar", "Conven-\ntional"),
    ]
    dx_vals = [s4[k]["rms_dlam_dx_nm_per_nm"] for k, _ in cavs]
    dr_vals = [s4[k]["rms_dlam_dr_nm_per_nm"] for k, _ in cavs]
    x = np.arange(len(cavs))
    w = 0.36
    ax.bar(x - w / 2, dx_vals, w, color=C_TEAL, label="Position error (axial)")
    ax.bar(x + w / 2, dr_vals, w, color=C_BLUE, hatch="//", edgecolor="white", lw=0.4, label="Hole-size error")
    for xi, dxv, drv in zip(x, dx_vals, dr_vals):
        ax.text(xi - w / 2, dxv + 0.025, f"{dxv:.2f}", ha="center", va="bottom", fontsize=5.3, color=C_TEAL, fontweight="bold")
        ax.text(xi + w / 2, drv + 0.025, f"{drv:.2f}", ha="center", va="bottom", fontsize=5.3, color=C_BLUE, fontweight="bold")
    ax.annotate("3.3$\\times$ less", xy=(0 - w / 2, 0.23), xytext=(0.06, 0.65),
                fontsize=5.3, color=C_TEAL, fontweight="bold", ha="center",
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec=C_TEAL, alpha=0.94, lw=0.6),
                arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.7, shrinkA=2))
    ax.annotate("1.4$\\times$ more", xy=(0 + w / 2 + 0.04, 1.24), xytext=(1.22, 1.32),
                fontsize=5.3, color=C_BLUE, fontweight="bold", ha="center",
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec=C_BLUE, alpha=0.94, lw=0.6),
                arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.7, shrinkA=2))
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in cavs], fontsize=6.0)
    ax.set_ylim(0, 1.56)
    ax.set_ylabel("Wavelength shift per nm error (rms)")
    ax.set_title("(c) What topology trades")
    ax.grid(True, axis="y", alpha=0.5)
    ax.legend(loc="upper right", fontsize=5.0)

    save_fig(fig, "fig3_sublattice_sens3d")


# ---------------------------------------------------------------------------
# Figure 4: Paired 3D Disorder Ensembles & Uniform Hole-Size Bias
# ---------------------------------------------------------------------------
def make_fig4(pm: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.85), layout="constrained")
    rows = pm["e4_algorithmic_audit"]["rows"]
    offy_n8 = pm["r2_closure"]["offset_y_n8"]
    detb = pm["r2_closure"]["detbias_t1500"]

    # Panel (a): Stochastic paired 3D ensembles (3 classes)
    ax = axes[0]
    clabels = ["Axial\n(10 nm, 4 pairs)", "Lateral\n(10 nm, 8 pairs)", "Hole radius\n(10 nm, 4 pairs)"]

    for ci, cls in ((0, "position_x"), (2, "radius")):
        ssh_r = sorted([r for r in rows if r["design"] == "ssh_graded" and r["kind"] == cls], key=lambda r: r["seed_k"])
        ql_r = sorted([r for r in rows if r["design"] == "quan_loncar" and r["kind"] == cls], key=lambda r: r["seed_k"])
        xs_s, xs_q = ci - 0.16, ci + 0.16
        for rs, rq in zip(ssh_r, ql_r):
            qs, qq = rs["algo"]["Q"], rq["algo"]["Q"]
            ax.plot([xs_s, xs_q], [qs, qq], color="#BBBBBB", lw=0.85, zorder=1)
            ax.scatter([xs_s], [qs], facecolor=(C_BLUE if rs["fab_ok"] else "white"),
                       edgecolor=C_BLUE, marker="o", s=34, lw=1.15, zorder=4)
            ax.scatter([xs_q], [qq], facecolor=(C_ORANGE if rq["fab_ok"] else "white"),
                       edgecolor=C_ORANGE, marker="s", s=31, lw=1.1, zorder=4)

    ci = 1
    xs_s, xs_q = ci - 0.16, ci + 0.16
    for qs, qq in zip(offy_n8["ssh_Q_tot"], offy_n8["ql_Q_tot"]):
        ax.plot([xs_s, xs_q], [qs, qq], color="#BBBBBB", lw=0.8, zorder=1)
        ax.scatter([xs_s], [qs], facecolor=C_BLUE, edgecolor=C_BLUE, marker="o", s=32, lw=1.0, zorder=4)
        ax.scatter([xs_q], [qq], facecolor=C_ORANGE, edgecolor=C_ORANGE, marker="s", s=29, lw=1.0, zorder=4)

    ax.scatter([], [], color=C_BLUE, marker="o", s=28, label="Topological")
    ax.scatter([], [], facecolor="white", edgecolor=C_BLUE, marker="o", s=28, lw=1.15, label="Topological, breaks rules")
    ax.scatter([], [], color=C_ORANGE, marker="s", s=26, label="Conventional")

    ax.text(0, 3.0e4, "5.2$\\times$", ha="center", fontsize=6.6, color=C_BLUE, fontweight="bold")
    ax.text(1, 1.45e5, "7.5$\\times$", ha="center", fontsize=6.6, color=C_BLUE, fontweight="bold")
    ax.text(2, 1.55e4, "0.48$\\times$", ha="center", fontsize=6.6, color=C_ORANGE, fontweight="bold")

    ax.set_yscale("log")
    ax.set_xticks(range(3))
    ax.set_xticklabels(clabels, fontsize=6.5)
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(1.0e3, 3.5e5)
    ax.set_ylabel("Quality factor $Q$")
    ax.set_title("(a) Same random errors, both cavities")
    ax.grid(True, axis="y", alpha=0.5)
    ax.legend(loc="upper right", fontsize=5.4, handletextpad=0.35, borderpad=0.25)

    # Panel (b): Uniform hole-size bias (wavelength shift vs bias)
    ax = axes[1]
    ql_b = sorted([(r["bias_nm"], r["dlam_nm"]) for r in detb if r["design"] == "quan_loncar"])
    ss_b = sorted([(r["bias_nm"], r["dlam_nm"]) for r in detb if r["design"] == "ssh_graded"])
    ql_x = np.array([0.0] + [p[0] for p in ql_b])
    ql_y = np.array([0.0] + [p[1] for p in ql_b])
    ss_x = np.array([0.0] + [p[0] for p in ss_b])
    ss_y = np.array([0.0] + [p[1] for p in ss_b])

    xs_line = np.linspace(-5.6, 5.6, 50)
    ax.plot(xs_line, -2.64 * xs_line, color=C_ORANGE, ls="--", lw=1.1, label="Conventional ($-2.64$ nm/nm)")
    ax.plot(xs_line, -5.74 * xs_line, color=C_BLUE, ls="-", lw=1.15, label="Topological ($-5.74$ nm/nm)")
    ax.scatter(ql_x, ql_y, color=C_ORANGE, marker="s", s=38, edgecolor="white", lw=0.4, zorder=5)
    for xb, yb in zip(ss_x, ss_y):
        if xb == -5.0:
            # Wavelength reliable; Q unresolved (open marker)
            ax.scatter([xb], [yb], facecolor="white", edgecolor=C_BLUE, marker="o", s=42, lw=1.3, zorder=6)
        else:
            ax.scatter([xb], [yb], color=C_BLUE, marker="o", s=40, edgecolor="white", lw=0.4, zorder=5)
    ax.annotate("wavelength reliable;\n$Q$ not resolved", xy=(-5.0, 26.8), xytext=(-5.45, -10.5),
                fontsize=5.2, color=C_BLUE, ha="left",
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.96),
                arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.65))
    ax.axhline(0, color="#CCCCCC", lw=0.6, zorder=0)
    ax.axvline(0, color="#CCCCCC", lw=0.6, zorder=0)
    ax.set_xlim(-5.8, 5.8)
    ax.set_ylim(-34, 34)
    ax.set_xlabel("Uniform hole-size bias (nm)")
    ax.set_ylabel("Resonance shift $\\Delta\\lambda$ (nm)")
    ax.set_title("(b) Uniform hole-size bias")
    ax.grid(True, alpha=0.5)
    ax.legend(loc="lower left", fontsize=5.6)

    save_fig(fig, "fig4_disorder_fdtd")


# ---------------------------------------------------------------------------
# Figure 5: Which Cavity Has Higher Q? & Layout Yield
# ---------------------------------------------------------------------------
def make_fig5(cs: dict, pm: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.85), layout="constrained")
    mb = pm["minkov_crossover_bootstrap"]
    mn8 = pm["r2_closure"]["minkov_n8"]
    Q0_s, Q0_q = mb["Q0_ssh"], mb["Q0_ql"]
    Cs, Cq = mn8["C_ssh_n8_nm2"], mn8["C_ql_n8_nm2"]

    # Panel (a): Phase map
    ax = axes[0]
    s_pos = np.linspace(0.25, 4.0, 140)
    s_rad = np.linspace(0.25, 4.0, 140)
    SP, SR = np.meshgrid(s_pos, s_rad)
    Q_ssh = 1.0 / (1.0 / Q0_s + (Cs["position_x"] + Cs["offset_y"]) * SP**2 + Cs["radius"] * SR**2)
    Q_ql = 1.0 / (1.0 / Q0_q + (Cq["position_x"] + Cq["offset_y"]) * SP**2 + Cq["radius"] * SR**2)
    log2_ratio = np.log2(Q_ssh / Q_ql)

    norm = mpl.colors.TwoSlopeNorm(vmin=-1.5, vcenter=0.0, vmax=2.0)
    im = ax.pcolormesh(SP, SR, log2_ratio, cmap="RdBu", norm=norm, shading="auto")
    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label("$\\log_2(Q_{\\mathrm{topol.}}/Q_{\\mathrm{conv.}})$", fontsize=6.8)
    cbar.ax.tick_params(labelsize=6.4)

    ax.contour(SP, SR, log2_ratio, levels=[0.0], colors=[C_DARK], linewidths=1.3)
    Q_ql_r40 = 1.0 / (1.0 / 7.521e6 + (Cq["position_x"] + Cq["offset_y"]) * SP**2 + Cq["radius"] * SR**2)
    ax.contour(SP, SR, np.log2(Q_ssh / Q_ql_r40), levels=[0.0], colors=[C_DARK], linestyles="--", linewidths=0.9)
    xs_ray = np.linspace(0.25, 4.0, 50)
    r_lo, r_hi = mn8["crit_ratio_ci95"]
    ax.fill_between(xs_ray, np.minimum(4.0, r_lo * xs_ray), np.minimum(4.0, r_hi * xs_ray),
                    color=C_DARK, alpha=0.14, label="95% interval")
    ax.plot(xs_ray, xs_ray, color="#333333", ls=":", lw=1.0, label="equal errors")

    ax.scatter([2.0], [2.0], color=C_YELLOW, edgecolor=C_DARK, marker="*", s=140, lw=0.9, zorder=7,
               label="direct simulation")

    # Region labels
    ax.text(3.05, 0.42, "topological\nbetter", ha="center", va="bottom", fontsize=6.0,
            color="#053061", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.72))
    ax.text(0.95, 3.05, "conventional\nbetter", ha="center", va="top", fontsize=6.0,
            color="#67001F", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.72))

    # Example markers (no S-tags)
    ax.scatter([2.5], [0.8], color="white", edgecolor=C_DARK, s=26, lw=0.9, zorder=5)
    ax.text(2.5, 0.96, "placement-\nlimited", ha="center", va="bottom", fontsize=5.2, color=C_DARK,
            bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.78))
    ax.scatter([0.5], [2.0], color="white", edgecolor=C_DARK, s=26, lw=0.9, zorder=5)
    ax.text(0.62, 2.0, "hole-size-\nlimited", ha="left", va="center", fontsize=5.2, color=C_DARK,
            bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.78))

    ax.set_xlim(0.25, 4.0)
    ax.set_ylim(0.25, 4.0)
    ax.set_xlabel("Placement error (nm)")
    ax.set_ylabel("Hole-radius error (nm)")
    ax.set_title("(a) Which cavity has the higher $Q$?")
    ax.legend(loc="upper left", fontsize=5.1, borderpad=0.25)

    # Panel (b): Layout yield (recompute m10 at N_side=90 / 361 holes to match Table I)
    ax = axes[1]
    import sys
    sys.path.insert(0, str(ROOT / "research/modal"))
    import tpc_geometry as G
    plat = G.platform("si220")
    L_ssh, r_ssh = 0.38149, 0.05341
    dm10 = G.max_delta(L_ssh, r_ssh, plat, margin_nm=10.0)
    hs_m10_90 = sorted(G.graded_nanobeam(L_ssh, r_ssh, Nside=90, delta_wall=0.0, delta_mirror=dm10, M=4.0), key=lambda h: h["x"])
    ndraw = 2000
    max_ord = max(abs(h["ord"]) for h in hs_m10_90)
    ords_all = np.arange(-max_ord, max_ord + 1) + G.KMAX
    dr_m = np.array([G._stream(2026, 20000 + k, "radius").standard_normal(2 * G.KMAX + 1)[ords_all] for k in range(ndraw)])
    dx_m = np.array([G._stream(2026, 20000 + k, "position_x").standard_normal(2 * G.KMAX + 1)[ords_all] for k in range(ndraw)])
    dy_m = np.array([G._stream(2026, 20000 + k, "offset_y").standard_normal(2 * G.KMAX + 1)[ords_all] for k in range(ndraw)])
    idx = np.array([h["ord"] + max_ord for h in hs_m10_90])
    x0 = np.array([h["x"] for h in hs_m10_90]); y0 = np.array([h["y"] for h in hs_m10_90]); r0 = np.array([h["r"] for h in hs_m10_90])
    m10_90_pts = []
    for sig in (0.5, 1.0, 1.5, 2.0, 3.0):
        s = 1e-3 * sig
        x = x0[None, :] + s * dx_m[:, idx]; y = y0[None, :] + s * dy_m[:, idx]
        r = np.maximum(r0[None, :] + s * dr_m[:, idx], 1e-4)
        ok_d = np.min(2 * r, axis=1) >= plat["min_feature"] - 1e-12
        ok_w = np.min(x[:, 1:] - x[:, :-1] - r[:, :-1] - r[:, 1:], axis=1) >= plat["min_web"] - 1e-12
        ok_r = np.min(0.25 - np.abs(y) - r, axis=1) >= max(plat["min_feature"], plat["min_web"]) - 1e-12
        m10_90_pts.append((sig, float(100.0 * np.mean(ok_d & ok_w & ok_r))))

    mc = cs["E4"]["fab_yield_mc"]
    specs = [
        ("quan_loncar", "Conventional (70 holes)", C_ORANGE, "s", "--"),
        ("ssh_graded_m5", "Narrow-margin (281 holes)", C_BLUE, "o", "-"),
    ]
    for key, lbl, col, mk, ls in specs:
        pairs = sorted((float(k), float(v["iso_xyr"])) for k, v in mc[key]["by_sigma"].items())
        ax.plot([p[0] for p in pairs], [p[1] for p in pairs], color=col, marker=mk, ls=ls, label=lbl, ms=4.2)
    ax.plot([p[0] for p in m10_90_pts], [p[1] for p in m10_90_pts], color=C_TEAL, marker="^", ls="-.",
            label="Wide-margin (361 holes)", ms=4.2)

    ax.axvline(1.0, color=C_SLATE, ls=":", lw=0.8)
    ax.axvline(2.0, color=C_TEAL, ls=":", lw=0.8, alpha=0.7)
    ax.set_xlim(0, 3.2)
    ax.set_ylim(-3, 106)
    ax.set_xlabel("Error in position and radius (nm)")
    ax.set_ylabel("Layouts within design rules (%)")
    ax.set_title("(b) Layout yield")
    ax.grid(True, alpha=0.5)
    ax.legend(loc="lower left", fontsize=5.7)

    save_fig(fig, "fig5_minkov_drc_yield")


# ---------------------------------------------------------------------------
# Appendix Figure A1: Grid Dependence, Energy-Decay Fits, and Staircasing Audit
# ---------------------------------------------------------------------------
def make_figA1(pm: dict) -> None:
    fig, ax = plt.subplots(1, 1, figsize=(5.2, 3.25), layout="constrained")
    e3c = {r["key"]: r for r in pm["r2_closure"]["e3c_convergence"]}

    # Smoothed conventional (T=3000) + energy fit
    ax.plot([29, 40], [e3c["e3c_ql_r29_epsT_T3000_ed"]["Q_tot"], e3c["e3c_ql_r40_epsT_T3000_ed"]["Q_tot"]],
            color=C_ORANGE, marker="s", ls="-", ms=4.8, label="Conventional, smoothed")
    ax.scatter([29, 40], [e3c["e3c_ql_r29_epsT_T3000_ed"]["Q_energy_qtr"], e3c["e3c_ql_r40_epsT_T3000_ed"]["Q_energy_qtr"]],
               facecolor="white", edgecolor=C_ORANGE, marker="*", s=78, lw=1.0, zorder=6, label="Energy-decay fit")

    # Smoothed topological (N_side = 70) + res 38 dip + res 40 unconverged
    ax.plot([29, 38, 40], [e3c["e3c_ssh_r29_epsT_T3000_ed"]["Q_tot"], 1.725e5, 7.334e5],
            color=C_BLUE, marker="o", ls="-", ms=4.2, lw=1.35, label="Topological, smoothed")
    ax.scatter([40], [7.334e5], facecolor="white", edgecolor=C_BLUE, marker="o", s=34, lw=1.15, zorder=6)
    ax.scatter([29], [e3c["e3c_ssh_r29_epsT_T3000_ed"]["Q_energy_half"]],
               facecolor="white", edgecolor=C_BLUE, marker="*", s=78, lw=1.0, zorder=6)
    ax.text(40.45, 7.334e5, "not converged\n(79% drift)", fontsize=5.3, color=C_BLUE, va="center", ha="left")
    ax.text(39.65, 3.2e6, "lower bound only\n(0.13% decay)", fontsize=5.3, color=C_ORANGE, ha="right", va="top")

    # Short-window 60-period inflation vs long-window 60-period settled value (Table A1)
    ax.scatter([28.15], [1.236e6], facecolor="white", edgecolor=C_TEAL, marker="D", s=36, lw=1.15, zorder=5,
               label="60-period short window")
    ax.scatter([28.15], [7.608e5], color=C_TEAL, marker="D", s=30, zorder=5, label="60-period long window")
    ax.annotate("", xy=(28.15, 8.2e5), xytext=(28.15, 1.15e6),
                arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.85))

    # Staircased grids (without subpixel smoothing)
    ql_epsf_q = [
        e3c["e3c_ql_r29_epsF_T2000_ed"]["top_Q_mode_Q"],
        e3c["e3c_ql_r36_epsF_T2000_ed"]["top_Q_mode_Q"],
        e3c["e3c_ql_r43_epsF_T2000_ed"]["top_Q_mode_Q"],
    ]
    ax.plot([29, 36, 43], ql_epsf_q, color=C_ORANGE, marker="^", ls=":", ms=4.8, label="Conventional, staircased")
    ax.annotate("design mode returns\n(res 43, $2.0\\times 10^5$)",
                xy=(43, 2.01e5), xytext=(33.0, 5.0e4), fontsize=5.3, color=C_ORANGE,
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.85),
                arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=0.7))

    ax.scatter([29], [e3c["e3c_ssh_r29_epsF_T2000_ed"]["Q_energy_half"]],
               color=C_BLUE, marker="^", s=38, zorder=5, label="Topological, staircased (energy fit)")
    ax.text(29.55, 3.27e3, "3.3$\\times 10^3$", fontsize=5.3, color=C_BLUE, va="center")

    ax.set_yscale("log")
    ax.set_xlim(27.0, 45.2)
    ax.set_ylim(1.5e3, 1.8e7)
    ax.set_xlabel("Grid resolution (px/$\\mu$m)")
    ax.set_ylabel("Quality factor $Q$")
    ax.set_title("Grid dependence and energy-decay cross-check")
    ax.grid(True, which="major", alpha=0.5)
    ax.legend(loc="lower right", fontsize=5.2, borderpad=0.28)

    save_fig(fig, "figA1_convergence_audit")


# ---------------------------------------------------------------------------
# Appendix Figure B1: First-Order Perturbation Theory vs Full 3D FDTD Shifts
# ---------------------------------------------------------------------------
def make_figB1(cs: dict, pm: dict) -> None:
    fig, ax = plt.subplots(1, 1, figsize=(4.9, 3.35), layout="constrained")
    pts_by: dict[tuple[str, str], list[tuple[float, float]]] = {}
    for row in cs["E4"]["per_run"]:
        pts_by.setdefault((row["design"], row["cls"]), []).append((row["dlam_pt_nm"], row["dlam_tracked_nm"]))

    plot_specs = [
        (("ssh_graded", "cd_bias"), "Topological bias ($r=0.999$)", C_BLUE, "o"),
        (("quan_loncar", "cd_bias"), "Conventional bias ($r=0.999$)", C_ORANGE, "s"),
        (("ssh_graded", "radius"), "Topological radius ($r=0.998$)", C_TEAL, "^"),
        (("quan_loncar", "radius"), "Conventional radius ($r=0.964$)", C_YELLOW, "D"),
        (("ssh_graded", "position_x"), "Topological axial ($r=0.001$)", C_SKY, "P"),
        (("quan_loncar", "position_x"), "Conventional axial ($r=0.238$)", C_PURPLE, "v"),
    ]
    lims = np.linspace(-45, 58, 100)
    ax.plot(lims, lims, color=C_SLATE, ls="--", lw=0.85, label="1:1 first-order theory")
    for key, lbl, col, mk in plot_specs:
        xs = [p[0] for p in pts_by[key]]
        ys = [p[1] for p in pts_by[key]]
        ax.scatter(xs, ys, color=col, marker=mk, s=26, edgecolor="white", lw=0.3, label=lbl, zorder=4)

    slopes_pt = {
        "ssh_graded": pm["sens3d_comparison"]["ssh_graded"]["dlam_dbias_nm_per_nm"],
        "quan_loncar": pm["sens3d_comparison"]["quan_loncar"]["dlam_dbias_nm_per_nm"],
    }
    for r in pm["r2_closure"]["detbias_t1500"]:
        col = C_BLUE if r["design"] == "ssh_graded" else C_ORANGE
        ax.scatter([slopes_pt[r["design"]] * r["bias_nm"]], [r["dlam_nm"]],
                   color=col, marker="*", s=62, edgecolor=C_DARK, lw=0.5, zorder=6)
    ax.scatter([], [], color=C_DARK, marker="*", s=45, label="Uniform bias (extended window)")

    ax.axhline(0, color="#DDDDDD", lw=0.6, zorder=0)
    ax.axvline(0, color="#DDDDDD", lw=0.6, zorder=0)
    ax.set_xlim(-44, 56)
    ax.set_ylim(-44, 52)
    ax.set_xlabel("First-order theory shift $\\Delta\\lambda_{\\mathrm{PT}}$ (nm)")
    ax.set_ylabel("Full simulation shift $\\Delta\\lambda_{\\mathrm{FDTD}}$ (nm)")
    ax.set_title("First-order theory vs. full 3D wavelength shifts")
    ax.grid(True, alpha=0.5)
    ax.legend(loc="upper left", fontsize=5.2, handletextpad=0.3, borderpad=0.25)

    save_fig(fig, "figB1_pt_vs_fdtd")


def main() -> None:
    configure_style()
    cs = json.loads((ROOT / "research/analysis/campaign_summary.json").read_text())
    pm = json.loads((ROOT / "research/analysis/paper_metrics.json").read_text())
    make_fig1(pm)
    make_fig2(cs, pm)
    make_fig3(pm)
    make_fig4(pm)
    make_fig5(cs, pm)
    make_figA1(pm)
    make_figB1(cs, pm)


if __name__ == "__main__":
    main()
