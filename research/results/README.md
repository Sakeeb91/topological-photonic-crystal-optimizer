# Results snapshots

Raw outputs of the Modal experiments, committed so the results do not depend on access to the owner's Modal workspace.

- `modal_volume_2026-11-05/`: a copy of the Modal Volume `tpc-results`, taken with `modal volume get tpc-results / .` on 2026-11-05.
  - Layout: `<EXP>/<kernel>/<sha256(params)[:20]>.json`.
  - Each file holds the job parameters (`job.params`), the solver output, `meep_version`, and the Modal tier and wall time (`modal`).
  - Failed jobs, if any, are under `<EXP>/_failed/`.
- `colab_2026-12-09/`: E3 Batch 1 outputs run on Google Colab High-RAM CPU (`google-colab-cli`, `$0` Modal, `2.86 CU`), using the exact same `<EXP>/<kernel>/<sha256(params)[:20]>.json` layout and `tpc_plan.py` job keys (`colab` provenance metadata). Contains the 4 `ql_recipe` Pass-1 MPB solves, 4 `quan_loncar` Pass-2 3D beams (`res 29`), and 3 `ssh_graded` `Nside = 40, 50, 60` 3D beams (`res 29`).
- `manifests/`: manifests used for runs that are not in `research/modal/manifests/` (the E3 convergence probes).
- `budget_guard.sh <app-id> [cap_usd]`: polls `modal billing report` every 5 min, sums this program's apps (`tpc-experiments`, `ssh-ring-smoke`), and stops the given app when the cap (default $8) is reached. Run it in the background next to any detached run.
- `logs/`: client-side run logs.
  - Box-drawing characters and local scratch paths have been stripped.
  - The `modal.com/apps/...` links point to the owner's dashboard.

Interpretation, verdicts and code commits for each run are in [`docs/EXPERIMENT_LOG.md`](../../docs/EXPERIMENT_LOG.md).

To refresh a snapshot after new runs:

```bash
modal volume get tpc-results / research/results/modal_volume_<DATE> --force
```

Then add an entry to the experiment log.
