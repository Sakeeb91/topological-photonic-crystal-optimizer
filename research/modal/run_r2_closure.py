#!/usr/bin/env python3
"""Reviewer #2 Closure Campaign runner (Colab High-RAM CPU, MPI -np 4, $0 Modal).

Closes every experimental objection from Claude Fable's Round 1 & Round 2 reviews:
  w1_mpb_sens : M1/m3/M5/m14 MPB parity & bias sweeps + m=10nm optical check +
                M6/M7 sens3d with V_eff on ssh_graded, quan_loncar, ssh_B, trivial_defect
  w2a_e3c_ql  : M1/M2 QL staircased (eps_averaging=False) res=[29,36,43,48] +
                eps_averaging=True res=[29,40] T=3000 with energy_decay dU/dt check
  w2b_e3c_ssh : M1/M2 SSH staircased (eps_averaging=False) res=[29,36,43,46] +
                eps_averaging=True res=29 T=3000 with energy_decay dU/dt check
  w3_e5_ring29: M9 matched-resolution 2x2 matrix: supercell|R5.0 (res=23) +
                ring|R5.0 (res=23, res=29) with excite_both=True & per_probe=True
  w4_bias_s2  : M5 deterministic cd_bias sweep [-5,-3,-1,+1,+3,+5] nm (T=1500) +
                M3/M4 DRC-clean isotropic sigma=2nm (N=6 pairs, m=10nm SSH vs QL)
  w5_multisi  : M3/M4 multi-sigma Minkov exponent check (sigma=2, 5 nm for x/r;
                sigma=3, 5 nm + seeds k=4..7 at 10 nm for offset_y -> N=8 Wilcoxon)
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

# Exact bit-for-bit geometries from E2b / E3 Batch 2A archives
L_SSH = 0.38148877548200645
R_SSH = 0.053408428567540904
DELTA_CORE = 0.060
DELTA_MIRROR_M5 = 0.09923097315686277
# 10 nm DRC margin -> min_web = 70 nm -> b = 0.070 + 2*r = 0.17681686 -> delta = 1 - 2*b/L
DELTA_MIRROR_M10 = 1.0 - 2.0 * (0.070 + 2.0 * R_SSH) / L_SSH

QL_PERIOD = 0.3511382294322179
QL_RADII = [
    0.10534146882966537, 0.10534146882966537, 0.10485744677243723, 0.10430943334290091,
    0.10376141991336457, 0.10321340648382825, 0.10266539305429193, 0.1021173796247556,
    0.10156936619521927, 0.10102135276568294, 0.10047333933614662, 0.0999253259066103,
    0.09937731247707396, 0.0985894544343487, 0.09692273152543038, 0.09525600861651205,
    0.09358928570759373, 0.09123592643471783, 0.08775133984380898, 0.07976275289160523,
]

FCEN = 0.64922
DF = 0.0423


def d_ssh_m5(nside: int = 70) -> dict:
    return dict(kind="ssh_graded", L=L_SSH, r=R_SSH, Nside=nside, M=4.0,
                delta_wall=0.0, delta_mirror=DELTA_MIRROR_M5)


def d_ssh_m10(nside: int = 85) -> dict:
    return dict(kind="ssh_graded", L=L_SSH, r=R_SSH, Nside=nside, M=4.0,
                delta_wall=0.0, delta_mirror=DELTA_MIRROR_M10)


def d_ql() -> dict:
    return dict(kind="quan_loncar", period=QL_PERIOD, radii=QL_RADII, n_mirror=15,
                mode_type="dielectric", n_taper=20)


def d_ssh_b(nside: int = 40) -> dict:
    a = 0.5 * L_SSH * (1.0 + DELTA_CORE)
    b = 0.5 * L_SSH * (1.0 - DELTA_CORE)
    return dict(kind="ssh", a=a, b=b, r=R_SSH, Nside=nside, wall="B", M=0.0)


def d_trivial(nside: int = 40) -> dict:
    return dict(kind="trivial_defect", L=L_SSH, r=R_SSH, delta=DELTA_CORE,
                Nside=nside, defect_frac=0.04, defect_sigma_cells=3.0)


def base_nb(design: dict, res: int, T_harm: float, **extra) -> dict:
    p = dict(platform="si220", clad="sub", w=0.5, res=res, design=design,
             fcen=FCEN, df=DF, T_harm=T_harm, flux=True)
    p.update(extra)
    return p


def build_workers() -> dict[str, list[tuple[str, str, dict]]]:
    """Return mapping worker_name -> list of (job_id, kernel, params)."""
    w1: list[tuple[str, str, dict]] = []
    # 1. Exact core, mirror (m=5nm), and mirror (m=10nm) opposite-parity checks
    for name, delta in [
        ("mpb_parity_core_d0060", DELTA_CORE),
        ("mpb_parity_mirror_m5_d0099", DELTA_MIRROR_M5),
        ("mpb_parity_mirror_m10_d0073", DELTA_MIRROR_M10),
    ]:
        a, b = 0.5 * L_SSH * (1.0 + delta), 0.5 * L_SSH * (1.0 - delta)
        w1.append((name, "mpb_cell", dict(
            platform="si220", clad="sub", w=0.5, res=48, a=a, b=b, r=R_SSH,
            target_lambda_um=1.547, check_other_parity=True,
        )))
    # 2. Mirror-cell d(band edges)/d(bias) sweep
    a_m5, b_m5 = 0.5 * L_SSH * (1.0 + DELTA_MIRROR_M5), 0.5 * L_SSH * (1.0 - DELTA_MIRROR_M5)
    for bias_nm in (-8, -5, -3, 0, 3, 5):
        w1.append((f"mpb_mirror_bias_{bias_nm:+d}nm", "mpb_cell", dict(
            platform="si220", clad="sub", w=0.5, res=40, a=a_m5, b=b_m5,
            r=R_SSH + 1e-3 * bias_nm, target_lambda_um=1.547,
        )))
    # 3. sens3d with V_eff on ssh_graded, quan_loncar, ssh_B, and trivial_defect FIRST (M6 & M7!)
    w1.append(("sens3d_ql_diel_n20_veff", "sens3d", dict(
        platform="si220", clad="sub", w=0.5, res=29, design=d_ql(),
        fcen=FCEN, df=DF, T_harm=400.0, f_mode=0.645966, Q_mode=1331497.0,
    )))
    w1.append(("sens3d_ssh_graded_N70_veff", "sens3d", dict(
        platform="si220", clad="sub", w=0.5, res=29, design=d_ssh_m5(70),
        fcen=FCEN, df=DF, T_harm=400.0, f_mode=0.6484633630203481, Q_mode=742287.2,
    )))
    w1.append(("sens3d_ssh_B_N40_veff", "sens3d", dict(
        platform="si220", clad="sub", w=0.5, res=29, design=d_ssh_b(40),
        fcen=FCEN, df=DF, T_harm=400.0, f_mode=0.64776, Q_mode=3291.0,
    )))
    w1.append(("sens3d_trivial_defect_N40_veff", "sens3d", dict(
        platform="si220", clad="sub", w=0.5, res=29, design=d_trivial(40),
        fcen=FCEN, df=DF, T_harm=400.0,
    )))
    # 4. Optical Q_rad and xi of 10nm-margin graded SSH (m14)
    for ns in (70, 90):
        w1.append((f"nb_ssh_m10_N{ns}_r29", "nanobeam3d", base_nb(d_ssh_m10(ns), 29, 1500.0)))

    # w2a: QL staircased convergence FIRST (fastest-first!) + eps_averaging=True with dU/dt (M1, M2)
    w2a = [
        ("e3c_ql_r29_epsF_T2000_ed", "nanobeam3d", base_nb(d_ql(), 29, 2000.0, eps_averaging=False, energy_decay=True)),
        ("e3c_ql_r36_epsF_T2000_ed", "nanobeam3d", base_nb(d_ql(), 36, 2000.0, eps_averaging=False, energy_decay=True)),
        ("e3c_ql_r43_epsF_T2000_ed", "nanobeam3d", base_nb(d_ql(), 43, 2000.0, eps_averaging=False, energy_decay=True)),
        ("e3c_ql_r48_epsF_T2000_ed", "nanobeam3d", base_nb(d_ql(), 48, 2000.0, eps_averaging=False, energy_decay=True)),
        ("e3c_ql_r29_epsT_T3000_ed", "nanobeam3d", base_nb(d_ql(), 29, 3000.0, eps_averaging=True, energy_decay=True)),
        ("e3c_ql_r40_epsT_T3000_ed", "nanobeam3d", base_nb(d_ql(), 40, 3000.0, eps_averaging=True, energy_decay=True)),
    ]

    # w2b: SSH staircased convergence FIRST + eps_averaging=True with dU/dt (M1, M2)
    w2b = [
        ("e3c_ssh_r29_epsF_T2000_ed", "nanobeam3d", base_nb(d_ssh_m5(70), 29, 2000.0, eps_averaging=False, energy_decay=True)),
        ("e3c_ssh_r36_epsF_T2000_ed", "nanobeam3d", base_nb(d_ssh_m5(70), 36, 2000.0, eps_averaging=False, energy_decay=True)),
        ("e3c_ssh_r43_epsF_T2000_ed", "nanobeam3d", base_nb(d_ssh_m5(70), 43, 2000.0, eps_averaging=False, energy_decay=True)),
        ("e3c_ssh_r46_epsF_T2000_ed", "nanobeam3d", base_nb(d_ssh_m5(70), 46, 2000.0, eps_averaging=False, energy_decay=True)),
        ("e3c_ssh_r29_epsT_T3000_ed", "nanobeam3d", base_nb(d_ssh_m5(70), 29, 3000.0, eps_averaging=True, energy_decay=True)),
    ]

    # w3: E5 matched-resolution 2x2 matrix (res=23 & res=29 for supercell & ring, per-probe!) (M9)
    a_c, b_c = 0.5 * L_SSH * (1.0 + DELTA_CORE), 0.5 * L_SSH * (1.0 - DELTA_CORE)
    w3 = [
        ("e5_supercell_R5_r23", "supercell3d", dict(
            platform="si220", clad="sub", w=0.5, res=23, a=a_c, b=b_c, r=R_SSH,
            N1=41, N2=41, fcen=FCEN, df=DF, T_harm=1500.0,
        )),
        ("e5_ring_R5_r23_both", "ring3d", dict(
            platform="si220", clad="sub", w=0.5, res=23, a=a_c, b=b_c, r=R_SSH,
            N1=41, N2=41, fcen=FCEN, df=DF, T_harm=1500.0, excite_both=True, per_probe=True,
        )),
        ("e5_ring_R5_r29_both", "ring3d", dict(
            platform="si220", clad="sub", w=0.5, res=29, a=a_c, b=b_c, r=R_SSH,
            N1=41, N2=41, fcen=FCEN, df=DF, T_harm=1500.0, excite_both=True, per_probe=True,
        )),
    ]

    # w4: Deterministic cd_bias sweep (T=1500, M5) + DRC-clean isotropic sigma=2nm (N=6 pairs, M3/M4)
    w4 = []
    for bias_nm in (-5, -3, -1, 1, 3, 5):
        tag_b = f"{bias_nm:+d}nm".replace("+", "p").replace("-", "m")
        w4.append((f"e4_detbias_ql_{tag_b}", "nanobeam3d",
                   base_nb(d_ql(), 29, 1500.0, disorder=dict(fixed_bias_nm=float(bias_nm)))))
        w4.append((f"e4_detbias_ssh_{tag_b}", "nanobeam3d",
                   base_nb(d_ssh_m5(70), 29, 1500.0, disorder=dict(fixed_bias_nm=float(bias_nm)))))
    for k in range(6):
        dis_iso = dict(seed=2026, realization=k, sigma_x_nm=2.0, sigma_y_nm=2.0, sigma_r_nm=2.0)
        w4.append((f"e4_iso2nm_ql_k{k}", "nanobeam3d", base_nb(d_ql(), 29, 1200.0, disorder=dis_iso)))
        w4.append((f"e4_iso2nm_sshm10_k{k}", "nanobeam3d", base_nb(d_ssh_m10(85), 29, 1200.0, disorder=dis_iso)))

    # w5a/w5b: Multi-sigma quadratic Minkov exponent test + N=8 offset_y (M3/M4), split by design
    w5a_ql = []
    w5b_ssh = []
    for k in range(4, 8):
        dis_y10 = dict(seed=2026, realization=k, sigma_y_nm=10.0)
        w5a_ql.append((f"e4_offy_s10_ql_k{k}", "nanobeam3d", base_nb(d_ql(), 29, 400.0, disorder=dis_y10)))
        w5b_ssh.append((f"e4_offy_s10_ssh_k{k}", "nanobeam3d", base_nb(d_ssh_m5(70), 29, 400.0, disorder=dis_y10)))
    for sigma in (3.0, 5.0):
        T_h = 1000.0 if sigma <= 3.0 else 600.0
        for cls, field in [("posx", "sigma_x_nm"), ("offy", "sigma_y_nm"), ("rad", "sigma_r_nm")]:
            for k in range(4):
                dis = {"seed": 2026, "realization": k, field: sigma}
                w5a_ql.append((f"e4_{cls}_s{int(sigma)}_ql_k{k}", "nanobeam3d", base_nb(d_ql(), 29, T_h, disorder=dis)))
                w5b_ssh.append((f"e4_{cls}_s{int(sigma)}_ssh_k{k}", "nanobeam3d", base_nb(d_ssh_m5(70), 29, T_h, disorder=dis)))

    return dict(
        w1_mpb_sens=w1,
        w2a_e3c_ql=w2a,
        w2b_e3c_ssh=w2b,
        w3_e5_ring29=w3,
        w4_bias_s2=w4,
        w5a_multisi_ql=w5a_ql,
        w5b_multisi_ssh=w5b_ssh,
    )


def run_job(job_id: str, kernel: str, params: dict, out_dir: Path, python_bin: str, mpirun_bin: str, np_ranks: int) -> None:
    out_path = out_dir / f"{job_id}.json"
    if out_path.exists():
        print(f"[SKIP] {job_id} already exists", flush=True)
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
        json.dump(params, tf)
        pin = tf.name
    tmp_out = str(out_path) + ".tmp"
    cmd = [mpirun_bin, "-np", str(np_ranks), python_bin, str(HERE / "tpc_physics.py"), kernel, pin, tmp_out]
    if kernel == "mpb_cell":
        cmd = [python_bin, str(HERE / "tpc_physics.py"), kernel, pin, tmp_out]
    print(f"[START] {time.strftime('%H:%M:%S')} {job_id} ({kernel})", flush=True)
    t0 = time.time()
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        last_hb = t0
        while proc.poll() is None:
            time.sleep(5)
            now = time.time()
            if now - last_hb >= 120:
                print(f"[HEARTBEAT] {time.strftime('%H:%M:%S')} {job_id} elapsed={(now-t0)/60:.1f}m", flush=True)
                last_hb = now
        rc = proc.wait()
        out_txt = proc.stdout.read() if proc.stdout else ""
        if rc != 0 or not os.path.exists(tmp_out):
            print(f"[FAIL] {job_id} rc={rc} elapsed={(time.time()-t0)/60:.1f}m\n{out_txt[-1200:]}", flush=True)
        else:
            os.replace(tmp_out, out_path)
            d = json.load(open(out_path))
            q = d.get("Q_total") or (d.get("convergence", {}).get("primary") or {}).get("Q") or d.get("dlambda_nm")
            veff = d.get("V_eff_lam3")
            extra = f" V_eff={veff:.2f}" if veff else ""
            print(f"[DONE] {time.strftime('%H:%M:%S')} {job_id} status={d.get('status')} val={q}{extra} wall={(time.time()-t0)/60:.1f}m", flush=True)
    finally:
        if os.path.exists(pin):
            os.unlink(pin)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", required=True, help="Worker name or 'list'")
    ap.add_argument("--out", default="r2_out", help="Output directory")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--mpirun", default="mpirun")
    ap.add_argument("--np", type=int, default=4)
    ap.add_argument("--filter", default="", help="Optional substring filter on job_id")
    args = ap.parse_args()

    workers = build_workers()
    if args.worker == "list":
        for wn, jobs in workers.items():
            print(f"{wn:15s}: {len(jobs):2d} jobs")
            for jid, k, _ in jobs:
                print(f"    {jid:32s} ({k})")
        return

    if args.worker not in workers:
        raise SystemExit(f"Unknown worker {args.worker!r}; choose from {list(workers)}")

    out_dir = Path(args.out) / args.worker
    jobs = workers[args.worker]
    if args.filter:
        jobs = [j for j in jobs if args.filter in j[0]]
    print(f"=== WORKER {args.worker}: {len(jobs)} jobs -> {out_dir} ===", flush=True)
    for jid, kernel, params in jobs:
        run_job(jid, kernel, params, out_dir, args.python, args.mpirun, args.np)
    print(f"=== WORKER {args.worker} COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
