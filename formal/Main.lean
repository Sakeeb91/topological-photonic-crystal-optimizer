/-
Copyright (c) 2026 Topological Photonic Crystal Optimizer. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Topological Photonic Crystal Optimizer Research Program
-/
module

public import Formal.Audit

/-!
# `tpc_audit` CLI Executable

Reads E3 `nanobeam3d` JSON result files, runs exact `ℚ` ANT foundry DRC and `10x` mirror-ratio
audits backed by `Formal.FoundryDRC` and `Formal.DisorderStats`, and prints the summary table.
-/

open Formal.Audit

private def collectJsonFiles (targets : List String) : IO (List System.FilePath) := do
  let mut paths : List System.FilePath := []
  for t in targets do
    let p : System.FilePath := ⟨t⟩
    if ← p.isDir then
      let entries ← p.readDir
      let jsons := entries.toList.map (·.path) |>.filter fun fp =>
        fp.extension == some "json"
      paths := paths ++ jsons
    else
      paths := paths ++ [p]
  let sorted := paths.toArray.qsort (fun a b => a.toString < b.toString)
  return sorted.toList

private def defaultTarget : IO String := do
  let localPath : System.FilePath := ⟨"research/results/modal_volume_2026-11-05/E3/nanobeam3d"⟩
  if ← localPath.isDir then
    return localPath.toString
  return "../research/results/modal_volume_2026-11-05/E3/nanobeam3d"

/-- CLI entry point for `tpc_audit`. -/
public def main (args : List String) : IO UInt32 := do
  let targets ← if args.isEmpty then do
      let d ← defaultTarget
      pure [d]
    else
      pure args
  let files ← collectJsonFiles targets
  if files.isEmpty then
    IO.eprintln "tpc_audit error: no .json files found"
    return 1
  let mut rows : List AuditRow := []
  let mut errors : List String := []
  for fp in files do
    let contents ← IO.FS.readFile fp
    let fname := fp.fileName.getD fp.toString
    match parseE3Json fname contents >>= auditRecord with
    | .ok row => rows := rows ++ [row]
    | .error msg => errors := errors ++ [s!"{fname}: {msg}"]
  if !errors.isEmpty then
    for err in errors do
      IO.eprintln s!"parse/audit error: {err}"
    return 1
  IO.println (formatAuditReport rows)
  return 0
