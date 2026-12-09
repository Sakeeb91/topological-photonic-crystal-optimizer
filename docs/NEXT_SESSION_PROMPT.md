# Kickoff Prompt for the Next Session

Paste everything inside the block below into the new agent. Last updated 2026-12-09.

```
You are picking up a research program on github.com/Sakeeb91/topological-photonic-crystal-optimizer.
Goal: find out, with converged 3D simulations, whether an SSH (Su-Schrieffer-Heeger) domain-wall
cavity in a silicon photonic-crystal nanobeam/ring beats a properly designed conventional
(Quan-Loncar) cavity on Q and on robustness to fabrication disorder. Nothing has settled that yet.

## Read first, in this order
1. docs/EXPERIMENT_LOG.md (branch claude/trusting-cerf-3qix4d): every run, cost, result and verdict.
   It is the source of truth. "Open issues" at the bottom is the to-do list.
2. CLAUDE.md, section "Running on Modal": the solved Modal setup and the budget rule.
3. docs/MODAL_RUNBOOK.md (branch claude/modal-experiments): how to launch, local-first runs,
   free-compute options, E3 two-stage design.
4. docs/LITERATURE_REVIEW.md: physics case, gap map, why each experiment exists.

## Branches and PRs
- claude/trusting-cerf-3qix4d, PR #4: review, pilot scripts, EXPERIMENT_LOG.md, result snapshots
  (research/results/), budget_guard.sh, CLAUDE.md recipe. Head 003e69b at handoff.
- claude/modal-experiments, PR #5 (based on #4): the experiment code. research/modal/app.py
  (entrypoints e0-e5, report, spend), tpc_physics.py (kernels mpb_cell, bend_q, nanobeam3d,
  sens3d, ql_period, ql_recipe), tpc_plan.py (cost model, go/no-go), manifests, 127 tests.
  Head 3e59567 at handoff. Work from this branch; it contains everything in #4.
Run the test suite before changing anything and report the real result.

## Where the science stands
- Platform: Si 220 nm, air top, w 0.5 um. SiN 400 cannot realize the SSH lattice under ANT
  foundry rules (E2). Bend loss is irrelevant on Si for R >= 3 um (E1).
- Working cell (E2b): a 0.2022, b 0.1793, r 0.0534 um, L 381.5 nm, gap 33.5 nm, 10+ nm fab margin.
- SSH walls A, B, tanh land within 0.2-4.5 nm of 1547 nm but are MIRROR-LIMITED up to Nside 40
  (Q_axial <= 3.6e3, Q_rad 1e5-4e5). Localization length xi ~ 5.9 um.
- Graded-mirror wall (weak delta at the wall, max fab-allowed delta in mirrors): xi ~ 3.6 um,
  Q_axial 6.5e3 at Nside 30, Q_rad 5.5e5. Projected Nside ~62 for Q_axial >= 10 Q_rad.
  Q_rad has not plateaued vs Nside yet (q_rad_plateau flag), so it is not yet a clean metric.
- Old QL control: tuned to 1538.5 nm but radiation-limited at Q 3.6e3 (bad taper). The report
  correctly marks SSH vs control as comparable = false.
- New control (ql_recipe, code only, not run in 3D): Quan-Loncar recipe, gamma rising linearly
  over n_taper segments. MPB at res 32, both centred at 1547.08 nm, fab ok:
  air mode period 461.6 nm, r 96.9 -> 141.9 nm; dielectric mode period 357.4 nm, r 107.2 -> 80.9 nm.
- E4 (perturbation-theory disorder sensitivities, kernel sens3d) is validated but not run; it
  waits for converged E3 and a fair control.

## Immediate next step
Run E3 with the new control: 4 3D beams = mode {air, dielectric} x n_taper {20, 30}, n_mirror 15,
at the same resolution as the SSH walls (res 29). E3 runs in two passes: pass 1 creates the
ql_recipe MPB jobs (local, ~1 min each), pass 2 builds the beams.
  modal run research/modal/app.py::e3 --dry-run
  modal run research/modal/app.py::e3
Cost: ~$1.4-2.0 on Modal, or free locally (~8 h on 4 cores, 1.8-2.6 h per job) via the
local-first path (runbook section 4; build the env with research/pilot_sims/setup_env.sh).
Prefer free compute. Then: graded walls at Nside 40-60 until Q_rad plateaus, then the res
convergence stage (manifests/e3c.yaml), then E4.

## Hard rules
- BUDGET: the whole program may spend at most $10 of Modal credit, and must never use up the
  workspace's credits. Spend at handoff: $7.62 (leaves ~$2.38). Before any Modal launch, check
  real spend (`modal run research/modal/app.py::spend`, or `modal billing report --for today
  --resolution h --json` summing descriptions tpc-experiments and ssh-ring-smoke), run --dry-run,
  and refuse if spent + 1.6 x estimate > $10. Watch long runs with
  research/results/budget_guard.sh <app-id> 10. Never touch the user's other Modal apps.
- Modal setup is solved on the user's side. Do not ask them to configure accounts, networks or
  tokens. If this machine has no ~/.modal.toml, run `modal token new` in the background and give
  the user the token-flow URL to click; never ask for the token itself. In a Claude Code cloud
  session, follow CLAUDE.md exactly (modal[api-proxy-support], SSL_CERT_FILE, environment hosts).
- Record everything on GitHub so another researcher can start cold: after every run, add an entry
  to docs/EXPERIMENT_LOG.md (commit, manifest, cost, results table, verdict), copy the manifest to
  research/results/manifests/, the log to research/results/logs/, refresh the Volume snapshot in
  research/results/, and push. Code changes go on claude/modal-experiments with tests.
- Report results honestly, including failures, unconverged numbers and no-go verdicts. Compare
  cavities only when they are limited by the same loss channel and run at the same resolution.

## How I want to work with you
Be direct, cite sources, give recommendations over option lists. Start by confirming branch
heads, test results and current Modal spend, then tell me what you plan to run and what it costs.
```
