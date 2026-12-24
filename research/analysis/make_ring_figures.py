#!/usr/bin/env python3
"""Paper 2 figures (bare-waveguide bend loss and 3D closed SSH microrings).

Split from Paper 1's make_figures.py on branch paper/bianucci-revision.
Outputs are written to paper/figures_ring/ so Paper 1's paper/figures/ stays clean.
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
OUT_DIR = ROOT / "paper/figures_ring"
OUT_DIR.mkdir(parents=True, exist_ok=True)

C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_PURPLE = "#CC79A7"
C_YELLOW = "#E69F00"
C_SKY = "#56B4E9"
C_GRAY = "#666666"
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
        "legend.fontsize": 6.5,
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "legend.edgecolor": "#CCCCCC",
        "axes.linewidth": 0.75,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 300,
    })


def save_fig(fig: plt.Figure, stem: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"{stem}.{ext}", dpi=300)
    plt.close(fig)
    print(f"Saved figures_ring/{stem}.pdf/.png")


def make_bend_and_ring(pm: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.65), layout="constrained")

    # (a) Bare-waveguide bend loss Q_bend(R)
    ax = axes[0]
    e1_files = [json.load(open(p)) for p in sorted(glob.glob(str(ROOT / "research/results/modal_volume_2026-11-05/E1/bend_q/*.json")))]
    series = {
        ("si220", "sub", 0.5): ("SOI 220 nm air-clad (0.5 $\\mu$m)", C_BLUE, "o", "-"),
        ("si220", "oxide", 0.5): ("SOI 220 nm oxide (0.5 $\\mu$m)", C_SKY, "s", "--"),
        ("sin400", "oxide", 1.0): ("SiN 400 nm oxide (1.0 $\\mu$m)", C_ORANGE, "^", "-"),
        ("sin400", "oxide", 1.6): ("SiN 400 nm oxide (1.6 $\\mu$m)", C_YELLOW, "D", ":"),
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
        Rs_lo = [r for r in Rs if pts[r][1] <= 1e6]
        Qs_lo = [pts[r][1] for r in Rs_lo]
        Rs_hi = [r for r in Rs if pts[r][1] > 1e6]
        if Rs:
            ax.plot(Rs, [min(pts[r][1], 1.5e6) for r in Rs], color=col, ls=ls, lw=1.1, alpha=0.85)
        if Rs_lo:
            ax.scatter(Rs_lo, Qs_lo, color=col, marker=mk, s=20, label=lbl, zorder=4)
        else:
            ax.plot([], [], color=col, marker=mk, ls=ls, ms=4.0, label=lbl)
        if Rs_hi:
            ax.scatter(Rs_hi, [1.5e6] * len(Rs_hi), facecolor="white", edgecolor=col, marker="^", s=34, lw=1.0, zorder=5)
    ax.scatter([5.0], [1.5e6], facecolor="white", edgecolor=C_BLUE, marker="^", s=38, lw=1.1, zorder=6)
    ax.axhline(1e6, color=C_BLUE, ls=":", lw=0.75, alpha=0.7)
    ax.axhline(1e5, color=C_GRAY, ls="--", lw=0.8)
    ax.set_yscale("log")
    ax.set_xlim(0.5, 31.5)
    ax.set_ylim(2e2, 4.5e6)
    ax.set_xlabel("Bend radius $R$ ($\\mu$m)")
    ax.set_ylabel("Bare bend $Q$")
    ax.set_title("(a) Bare-waveguide bend loss")
    ax.grid(True, which="major", alpha=0.5)
    ax.legend(loc="lower right", fontsize=5.1)

    # (b) Closed 3D SSH ring schematic
    ax = axes[1]
    R, w = 4.98, 0.50
    ax.add_patch(mpatches.Circle((0, 0), R + w / 2, facecolor=C_BLUE, alpha=0.22, edgecolor=C_BLUE, lw=0.9))
    ax.add_patch(mpatches.Circle((0, 0), R - w / 2, facecolor="white", edgecolor=C_BLUE, lw=0.9))
    N_cells = 82
    L_arc = 2 * math.pi * R / N_cells
    a_arc, b_arc = L_arc * 0.53, L_arc * 0.47
    thetas, cur = [], 0.0
    for c in range(N_cells):
        s1, s2 = (a_arc, b_arc) if c < 41 else (b_arc, a_arc)
        thetas.append(cur / R); cur += s1
        thetas.append(cur / R); cur += s2
    ax.scatter([R * math.cos(t) for t in thetas], [R * math.sin(t) for t in thetas],
               s=3.0, facecolor="white", edgecolor=C_DARK, lw=0.35, zorder=4)
    ax.scatter([R], [0], s=80, facecolor="none", edgecolor=C_ORANGE, lw=1.4, zorder=6)
    ax.scatter([-R], [0], s=80, facecolor="none", edgecolor=C_PURPLE, lw=1.4, zorder=6)
    ax.text(R - 0.9, 1.5, "Wide-pair\nwall", ha="right", fontsize=5.6, color=C_ORANGE, fontweight="bold")
    ax.text(-R + 0.9, 1.5, "Close-pair\nwall", ha="left", fontsize=5.6, color=C_PURPLE, fontweight="bold")
    ax.set_aspect("equal")
    ax.set_xlim(-6.1, 6.1)
    ax.set_ylim(-6.1, 6.1)
    ax.set_xlabel("$x$ ($\\mu$m)")
    ax.set_ylabel("$y$ ($\\mu$m)")
    ax.set_title("(b) Closed ring ($R=4.98\\,\\mu$m)")

    # (c) Matched straight-vs-ring matrix (res 23 and res 29)
    ax = axes[2]
    e5m = pm["r2_closure"]["e5_ring_matrix"]
    specs = [
        ("supercell_r29", "Straight ref. (29 px/$\\mu$m)", C_BLUE, "o", ":"),
        ("ring_r29", "Curved ring (29 px/$\\mu$m)", C_ORANGE, "^", "-"),
        ("supercell_r23", "Straight ref. (23 px/$\\mu$m)", C_SKY, "s", ":"),
        ("ring_r23", "Curved ring (23 px/$\\mu$m)", C_PURPLE, "D", "--"),
    ]
    for key, lbl, col, mk, ls in specs:
        wA, wB = e5m[key]["wall_A"], e5m[key]["wall_B"]
        ax.scatter([wA["lam_nm"]], [wA["Q"]], color=col, marker=mk, s=48, zorder=5, label=lbl)
        ax.scatter([wB["lam_nm"]], [wB["Q"]], facecolor="white", edgecolor=col, marker=mk, s=48, lw=1.2, zorder=5)
        ax.plot([wB["lam_nm"], wA["lam_nm"]], [wB["Q"], wA["Q"]], color=col, ls=ls, lw=1.0)
    ax.set_yscale("log")
    ax.set_xlim(1539.2, 1552.0)
    ax.set_ylim(1.1e4, 1.0e6)
    ax.set_xlabel("Resonance wavelength (nm)")
    ax.set_ylabel("Quality factor $Q$")
    ax.set_title("(c) Straight ref. vs. curved ring")
    ax.grid(True, which="major", alpha=0.5)
    ax.legend(loc="upper left", fontsize=4.8)

    save_fig(fig, "figR1_bend_and_ring")


def main() -> None:
    configure_style()
    pm = json.load(open(ROOT / "research/analysis/paper_metrics.json"))
    make_bend_and_ring(pm)


if __name__ == "__main__":
    main()
