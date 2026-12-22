/-
Copyright (c) 2026 Topological Photonic Crystal Optimizer. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Topological Photonic Crystal Optimizer Research Program
-/
module

public import Formal.FoundryDRC
public import Formal.DisorderStats
public import Lean.Data.Json

/-!
# Verified E3 Snapshot Auditor (`tpc_audit`)

Parses E3 `nanobeam3d` JSON result files using `Lean.Data.Json` and exact `ℚ` arithmetic
(no floating-point conversion), applies the formally-proven-sound ANT foundry DRC checkers
(`Formal.FoundryDRC`) and E3 limiting-channel / `10x` mirror-ratio gate (`Formal.DisorderStats`),
and aggregates cross-design comparability matching `research/modal/tpc_plan.py` (`_gonogo_e3`).
-/

@[expose] public section

namespace Formal.Audit

open Formal.FoundryDRC
open Formal.DisorderStats
open Lean

/-- Exact conversion from a JSON decimal number `mantissa * 10^(-exponent)` to `ℚ`. -/
def jsonNumberToRat (jn : JsonNumber) : ℚ :=
  mkRat jn.mantissa (10 ^ jn.exponent)

def getRatField? (j : Json) (k : String) : Except String ℚ := do
  let v ← j.getObjVal? k
  let n ← v.getNum?
  return jsonNumberToRat n

def getOptRatField (j : Json) (k : String) : Except String (Option ℚ) := do
  match j.getObjVal? k with
  | .error _ => return none
  | .ok Json.null => return none
  | .ok v =>
    let n ← v.getNum?
    return some (jsonNumberToRat n)

def getStrField? (j : Json) (k : String) : Except String String := do
  let v ← j.getObjVal? k
  v.getStr?

def getNatField? (j : Json) (k : String) : Except String Nat := do
  let v ← j.getObjVal? k
  v.getNat?

/-- Supported nanobeam cavity design parameterizations from `tpc_geometry.py`. -/
inductive DesignSpec where
  /-- Uniform or `tanh`-tapered SSH chain (`a, b, r, Nside, wall`). -/
  | ssh (a b r : ℚ) (nside : Nat) (wall : String)
  /-- Graded-mirror SSH wall (`L, r, Nside, M, delta_wall, delta_mirror`). -/
  | sshGraded (L r : ℚ) (nside : Nat) (M deltaWall deltaMirror : ℚ)
  /-- Quadratic-area Quan-Loncar control (`period, r_center, r_end, n_taper, n_mirror`). -/
  | quanLoncar (period rCenter rEnd : ℚ) (nTaper nMirror : Nat)
  /-- Explicit-radii Quan-Loncar control (`period, radii, n_mirror`). -/
  | quanLoncarRadii (period : ℚ) (radii : List ℚ) (nMirror : Nat)
  deriving Repr

/-- Lookup ANT foundry rule by platform name (`"si220"` or `"sin400"`). -/
def platformRule? (name : String) : Option FoundryRuleRat :=
  if name == "si220" then some si220Rat
  else if name == "sin400" then some sin400Rat
  else none

/-- Check explicit-radii Quan-Loncar taper + mirror section against ANT rules in exact `ℚ`. -/
def checkQuanLoncarRadiiRat (rule : FoundryRuleRat) (period w : ℚ) (radii : List ℚ) : Bool :=
  match radii with
  | [] => false
  | r0 :: _ =>
    let rLast := radii.getLastD r0
    let adjPairs := radii.zip (radii.drop 1)
    let allRadiiOk := radii.all fun r =>
      0 < r &&
      rule.minFeature ≤ 2 * r &&
      max rule.minFeature rule.minWeb ≤ (w - 2 * r) / 2
    let centerWebOk := rule.minWeb ≤ period - 2 * r0
    let mirrorWebOk := rule.minWeb ≤ period - 2 * rLast
    let taperWebsOk := adjPairs.all fun (r1, r2) => rule.minWeb ≤ period - r1 - r2
    decide (0 < period) && allRadiiOk && centerWebOk && mirrorWebOk && taperWebsOk

/-- Exact `ℚ` ANT foundry DRC dispatcher matching `tpc_geometry.build_design` + `fab_check`. -/
def auditDesignFabRat (rule : FoundryRuleRat) (w : ℚ) : DesignSpec → Bool
  | .ssh a b r _ _ => checkSshRat rule a b r w
  | .sshGraded L r _ _ dw dm => checkSshGradedRat rule L r w dw dm
  | .quanLoncar period rc re _ _ => checkQuanLoncarRat rule period rc re w
  | .quanLoncarRadii period radii _ => checkQuanLoncarRadiiRat rule period w radii

/-- **Soundness of `auditDesignFabRat`:**
Passing the executable `ℚ` DRC audit certifies all `ℝ`-valued ANT diameter, web, and side-rail
rules across the entire hole array for `ssh`, `ssh_tanh`, `ssh_graded`, and `quan_loncar`. -/
theorem auditDesignFabRat_sound_ssh {rule : FoundryRuleRat} {a b r w : ℚ} {nside : Nat}
    {wall : String}
    (hok : auditDesignFabRat rule w (.ssh a b r nside wall) = true) :
    2 * (r : ℝ) ≥ rule.toReal.minFeature ∧
      holeWeb (a : ℝ) r r ≥ rule.toReal.minWeb ∧
      holeWeb (b : ℝ) r r ≥ rule.toReal.minWeb ∧
      sideRail (w : ℝ) 0 r ≥ max rule.toReal.minFeature rule.toReal.minWeb := by
  have hs := checkSshRat_sound hok
  exact ⟨hs.1, hs.2.1, hs.2.2.1, hs.2.2.2.1⟩

theorem auditDesignFabRat_sound_sshGraded {rule : FoundryRuleRat} {L r w M dw dm : ℚ}
    {nside : Nat}
    (hok : auditDesignFabRat rule w (.sshGraded L r nside M dw dm) = true) :
    2 * (r : ℝ) ≥ rule.toReal.minFeature ∧
      sideRail (w : ℝ) 0 r ≥ max rule.toReal.minFeature rule.toReal.minWeb ∧
      (dm : ℝ) ≤ maxDelta (L : ℝ) (r : ℝ) rule.toReal.minWeb 0 ∧
      (∀ (M' : ℝ), 0 < M' → ∀ i : ℕ,
        let δᵢ := gradedDimerization (dw : ℝ) (dm : ℝ) M' i
        holeWeb ((L : ℝ) * (1 + δᵢ) / 2) r r ≥ rule.toReal.minWeb ∧
          holeWeb ((L : ℝ) * (1 - δᵢ) / 2) r r ≥ rule.toReal.minWeb) :=
  checkSshGradedRat_sound hok

theorem auditDesignFabRat_sound_quanLoncar {rule : FoundryRuleRat} {period rc re w : ℚ}
    {nt nm : Nat}
    (hok : auditDesignFabRat rule w (.quanLoncar period rc re nt nm) = true) :
    ∀ {s₁ s₂ : ℝ}, 0 ≤ s₁ ∧ s₁ ≤ 1 → 0 ≤ s₂ ∧ s₂ ≤ 1 →
      let r₁ := qlTaperRadius (rc : ℝ) (re : ℝ) s₁
      let r₂ := qlTaperRadius (rc : ℝ) (re : ℝ) s₂
      2 * r₁ ≥ rule.toReal.minFeature ∧
        holeWeb (period : ℝ) r₁ r₂ ≥ rule.toReal.minWeb ∧
        sideRail (w : ℝ) 0 r₁ ≥ max rule.toReal.minFeature rule.toReal.minWeb :=
  checkQuanLoncarRat_sound hok

/-- Analytical lower bound on minimum web (in `um`) for each `DesignSpec`. -/
def minWebLowerUm : DesignSpec → ℚ
  | .ssh a b r _ _ => min a b - 2 * r
  | .sshGraded L r _ _ dw dm => L * (1 - max (abs dw) (abs dm)) / 2 - 2 * r
  | .quanLoncar period rc re _ _ => period - 2 * max rc re
  | .quanLoncarRadii period radii _ =>
    match radii with
    | [] => 0
    | r0 :: _ =>
      let adj := (radii.zip (radii.drop 1)).map fun (r1, r2) => period - r1 - r2
      let rLast := radii.getLastD r0
      ([period - 2 * r0, period - 2 * rLast] ++ adj).foldl min (period - 2 * r0)

/-- Minimum hole radius (in `um`) across a `DesignSpec`. -/
def minRadiusUm : DesignSpec → ℚ
  | .ssh _ _ r _ _ => r
  | .sshGraded _ r _ _ _ _ => r
  | .quanLoncar _ rc re _ _ => min rc re
  | .quanLoncarRadii _ radii _ =>
    match radii with
    | [] => 0
    | r0 :: rs => rs.foldl min r0

/-- Maximum hole radius (in `um`) across a `DesignSpec`. -/
def maxRadiusUm : DesignSpec → ℚ
  | .ssh _ _ r _ _ => r
  | .sshGraded _ r _ _ _ _ => r
  | .quanLoncar _ rc re _ _ => max rc re
  | .quanLoncarRadii _ radii _ =>
    match radii with
    | [] => 0
    | r0 :: rs => rs.foldl max r0

/-- Parsed E3 `nanobeam3d` JSON record with exact rational geometry and Q channels. -/
structure E3Record where
  /-- Snapshot filename (basename). -/
  file : String
  /-- Job tag from `job.tag`. -/
  tag : String
  /-- Base design family name (e.g. `ssh_A`, `ssh_graded`, `quan_loncar`). -/
  designFamily : String
  /-- Mirror length (`Nside` or `n_mirror`). -/
  mirrorLen : Nat
  /-- Platform (`"si220"` or `"sin400"`). -/
  platform : String
  /-- Waveguide width `w` in `um`. -/
  w : ℚ
  /-- MEEP grid resolution `res` (`px/um`). -/
  res : Nat
  /-- Simulation status string. -/
  status : String
  /-- Parsed design parameters. -/
  design : DesignSpec
  /-- Source center frequency `fcen` (`c/um`). -/
  fcen : ℚ
  /-- Source bandwidth `df` (`c/um`). -/
  df : ℚ
  /-- Primary mode wavelength `lam_um` if present. -/
  lamUm : Option ℚ
  /-- Total quality factor `Q_total`. -/
  qTotal : Option ℚ
  /-- Radiative quality factor `Q_rad`. -/
  qRad : Option ℚ
  /-- Axial mirror-leakage quality factor `Q_axial`. -/
  qAxial : Option ℚ
  /-- Recorded `fab_nominal.ok` from Python JSON (if present). -/
  fabNominalOk : Option Bool
  deriving Repr

/-- Audit verdict for one E3 snapshot record. -/
structure AuditRow where
  /-- Source record. -/
  record : E3Record
  /-- Verified ANT foundry DRC pass/fail (`auditDesignFabRat`). -/
  fabOk : Bool
  /-- Analytical lower bound on minimum web (`nm`). -/
  minWebLowerNm : ℚ
  /-- Minimum side rail (`nm`). -/
  minRailNm : ℚ
  /-- Minimum hole diameter (`nm`). -/
  minDiamNm : ℚ
  /-- Limiting loss channel (`"mirror"` if `Q_axial < Q_rad`, else `"radiation"`). -/
  limitedBy : Option String
  /-- E3 `10x` mirror-free gate (`Q_axial ≥ 10 * Q_rad`). -/
  mirrorFree : Bool
  /-- Ratio `Q_axial / Q_rad`. -/
  qAxialOverQRad : Option ℚ
  /-- Relative discrepancy `|Q_total - 1/(1/Q_rad + 1/Q_axial)| / Q_total`. -/
  qChannelRelErr : Option ℚ
  /-- Whether primary `lam_um` lies inside `[1/(fcen + df/2), 1/(fcen - df/2)]`. -/
  inWindow : Bool
  /-- Pixels across the smallest hole radius `res * r_min`. -/
  pxOnRmin : ℚ
  deriving Repr

def parseDesignSpec (j : Json) : Except String (DesignSpec × Nat) := do
  let kind ← getStrField? j "kind"
  if kind == "ssh" then
    let a ← getRatField? j "a"
    let b ← getRatField? j "b"
    let r ← getRatField? j "r"
    let nside ← getNatField? j "Nside"
    let wall := (getStrField? j "wall").toOption.getD "A"
    return (.ssh a b r nside wall, nside)
  else if kind == "ssh_graded" then
    let L ← getRatField? j "L"
    let r ← getRatField? j "r"
    let nside ← getNatField? j "Nside"
    let M ← getRatField? j "M"
    let dw ← getRatField? j "delta_wall"
    let dm ← getRatField? j "delta_mirror"
    return (.sshGraded L r nside M dw dm, nside)
  else if kind == "quan_loncar" then
    let period ← getRatField? j "period"
    let nm ← getNatField? j "n_mirror"
    match j.getObjVal? "radii" with
    | .ok arrJson =>
      let arr ← arrJson.getArr?
      let mut rs : List ℚ := []
      for item in arr do
        let num ← item.getNum?
        rs := rs ++ [jsonNumberToRat num]
      return (.quanLoncarRadii period rs nm, nm)
    | .error _ =>
      let rc ← getRatField? j "r_center"
      let re ← getRatField? j "r_end"
      let nt ← getNatField? j "n_taper"
      return (.quanLoncar period rc re nt nm, nm)
  else
    throw s!"unknown design kind: {kind}"

def baseDesignName (tag : String) : String :=
  let head := (tag.splitOn "|").headD tag
  (head.splitOn "[").headD head

/-- Parse one E3 `nanobeam3d` JSON file into an exact rational `E3Record`. -/
def parseE3Json (filename : String) (contents : String) : Except String E3Record := do
  let root ← Json.parse contents
  let platform ← getStrField? root "platform"
  let w ← getRatField? root "w"
  let res ← getNatField? root "res"
  let status ← getStrField? root "status"
  let fcen ← getRatField? root "fcen"
  let df ← getRatField? root "df"
  let tag := match root.getObjVal? "job" with
    | .ok job => (getStrField? job "tag").toOption.getD filename
    | .error _ => filename
  let designJson ← root.getObjVal? "design"
  let (design, mlen) ← parseDesignSpec designJson
  let lamUm := match root.getObjVal? "convergence" with
    | .ok conv =>
      match conv.getObjVal? "primary" with
      | .ok prim =>
        match (getOptRatField prim "lam_um").toOption with
        | some v => v
        | none => none
      | .error _ => none
    | .error _ => none
  let qTotal ← getOptRatField root "Q_total"
  let qRad ← getOptRatField root "Q_rad"
  let qAxial ← getOptRatField root "Q_axial"
  let fabNominalOk := match root.getObjVal? "fab_nominal" with
    | .ok fn =>
      match fn.getObjVal? "ok" with
      | .ok b => b.getBool?.toOption
      | .error _ => none
    | .error _ => none
  return {
    file := filename
    tag := tag
    designFamily := baseDesignName tag
    mirrorLen := mlen
    platform := platform
    w := w
    res := res
    status := status
    design := design
    fcen := fcen
    df := df
    lamUm := lamUm
    qTotal := qTotal
    qRad := qRad
    qAxial := qAxial
    fabNominalOk := fabNominalOk
  }

/-- Evaluate formal DRC and E3 Q-channel checks on one parsed `E3Record`. -/
def auditRecord (rec : E3Record) : Except String AuditRow := do
  let rule ← match platformRule? rec.platform with
    | some r => pure r
    | none => throw s!"unknown platform: {rec.platform}"
  let fabOk := auditDesignFabRat rule rec.w rec.design
  let minWebLowerNm := 1000 * minWebLowerUm rec.design
  let rMin := minRadiusUm rec.design
  let rMax := maxRadiusUm rec.design
  let minDiamNm := 1000 * (2 * rMin)
  let minRailNm := 1000 * ((rec.w - 2 * rMax) / 2)
  let (limitedBy, mirrorFree, ratio, relErr) :=
    match rec.qRad, rec.qAxial with
    | some qr, some qa =>
      if 0 < qr && 0 < qa then
        let lim := if qa < qr then "mirror" else "radiation"
        let mf := checkMirrorFreeRat qr qa 10
        let rat := qa / qr
        let qFromCh := 1 / (1 / qr + 1 / qa)
        let err := match rec.qTotal with
          | some qt =>
            if 0 < qt then some (abs (qt - qFromCh) / qt) else none
          | none => none
        (some lim, mf, some rat, err)
      else (none, false, none, none)
    | _, _ => (none, false, none, none)
  let inWindow :=
    match rec.lamUm with
    | some lam =>
      let fHi := rec.fcen + rec.df / 2
      let fLo := rec.fcen - rec.df / 2
      decide (0 < fLo ∧ 0 < fHi ∧ (1 / fHi) ≤ lam ∧ lam ≤ (1 / fLo))
    | none => false
  let pxOnRmin := (rec.res : ℚ) * rMin
  return {
    record := rec
    fabOk := fabOk
    minWebLowerNm := minWebLowerNm
    minRailNm := minRailNm
    minDiamNm := minDiamNm
    limitedBy := limitedBy
    mirrorFree := mirrorFree
    qAxialOverQRad := ratio
    qChannelRelErr := relErr
    inWindow := inWindow
    pxOnRmin := pxOnRmin
  }

/-- Format a rational number rounded to `decimals` fixed decimal places without floating point. -/
def ratToFixed (q : ℚ) (decimals : Nat := 2) : String :=
  let sign := if q < 0 then "-" else ""
  let qAbs := if q < 0 then -q else q
  let scale : Nat := 10 ^ decimals
  let rounded : Nat :=
    ((qAbs.num.natAbs * scale) + qAbs.den / 2) / qAbs.den
  let whole := rounded / scale
  let frac := rounded % scale
  if decimals == 0 then s!"{sign}{whole}"
  else
    let fracStr := toString frac
    let pad := String.ofList (List.replicate (decimals - fracStr.length) '0')
    s!"{sign}{whole}.{pad}{fracStr}"

def padRight (s : String) (width : Nat) : String :=
  if s.length >= width then s
  else s ++ String.ofList (List.replicate (width - s.length) ' ')

def padLeft (s : String) (width : Nat) : String :=
  if s.length >= width then s
  else String.ofList (List.replicate (width - s.length) ' ') ++ s

/-- Check E3 cross-design comparability: find the longest-mirror (ties broken by highest
resolution) variant per design family and verify whether all share one limiting channel. -/
def crossDesignComparability (rows : List AuditRow) :
    Bool × List (String × String × Nat × Nat) :=
  let families := (rows.map (·.record.designFamily)).eraseDups
  let picks := families.filterMap fun fam =>
    let matching := rows.filter (·.record.designFamily == fam)
    match matching with
    | [] => none
    | r0 :: rs =>
      let best := rs.foldl (fun acc r =>
        let accKey := (acc.record.mirrorLen, acc.record.res)
        let rKey := (r.record.mirrorLen, r.record.res)
        if rKey.1 > accKey.1 || (rKey.1 == accKey.1 && decide (rKey.2 > accKey.2)) then
          r
        else acc) r0
      some (fam, best.limitedBy.getD "unknown", best.record.mirrorLen, best.record.res)
  let channels := (picks.map (fun (_, ch, _, _) => ch)).filter (· != "unknown") |>.eraseDups
  (channels.length ≤ 1, picks)

/-- Render a clean plain-text audit summary table matching `tpc_plan._gonogo_e3`. -/
def formatAuditReport (rows : List AuditRow) : String := Id.run do
  let mut lines : List String := []
  lines := lines ++ [
    "tpc_audit (Lean 4 Exact Rational Auditor -- Formal.FoundryDRC + Formal.DisorderStats)",
    String.ofList (List.replicate 120 '='),
    padRight "file" 12 ++ " | " ++
      padRight "tag" 54 ++ " | " ++
      padRight "DRC" 4 ++ " | " ++
      padLeft "web_lb" 7 ++ " | " ++
      padLeft "px/r" 4 ++ " | " ++
      padRight "win" 3 ++ " | " ++
      padRight "limited" 9 ++ " | " ++
      padRight "10x" 4 ++ " | " ++
      padLeft "Qa/Qr" 9,
    String.ofList (List.replicate 120 '-')
  ]
  for r in rows do
    let fshort := String.ofList ((r.record.file.toList).take 10)
    let drcStr := if r.fabOk then "PASS" else "FAIL"
    let webStr := ratToFixed r.minWebLowerNm 2
    let pxStr := ratToFixed r.pxOnRmin 2
    let winStr := if r.inWindow then "yes" else "no"
    let limStr := r.limitedBy.getD "none"
    let mfStr := if r.mirrorFree then "PASS" else "FAIL"
    let ratioStr := match r.qAxialOverQRad with
      | some q => ratToFixed q 4
      | none => "-"
    lines := lines ++ [
      padRight fshort 12 ++ " | " ++
        padRight r.record.tag 54 ++ " | " ++
        padRight drcStr 4 ++ " | " ++
        padLeft webStr 7 ++ " | " ++
        padLeft pxStr 4 ++ " | " ++
        padRight winStr 3 ++ " | " ++
        padRight limStr 9 ++ " | " ++
        padRight mfStr 4 ++ " | " ++
        padLeft ratioStr 9
    ]
  let nTotal := rows.length
  let nDrcPass := (rows.filter (·.fabOk)).length
  let nMirrorFree := (rows.filter (·.mirrorFree)).length
  let nMirrorLim := (rows.filter (·.limitedBy == some "mirror")).length
  let nRadLim := (rows.filter (·.limitedBy == some "radiation")).length
  let nMatchPy := (rows.filter fun r =>
    match r.record.fabNominalOk with
    | some b => b == r.fabOk
    | none => true).length
  let nRes2px := (rows.filter fun r => r.pxOnRmin ≥ 2).length
  let maxChErr := rows.foldl (fun acc r =>
    match r.qChannelRelErr with
    | some e => max acc e
    | none => acc) (0 : ℚ)
  let (comparable, picks) := crossDesignComparability rows
  lines := lines ++ [
    String.ofList (List.replicate 120 '-'),
    s!"Summary: audited={nTotal}, ANT_DRC_pass={nDrcPass}/{nTotal} " ++
      s!"(agrees_with_python_fab_nominal={nMatchPy}/{nTotal}), " ++
      s!"10x_mirror_free={nMirrorFree}/{nTotal}, " ++
      s!"limited_by_mirror={nMirrorLim}, limited_by_radiation={nRadLim}, " ++
      s!"px_on_rmin>=2={nRes2px}/{nTotal}, " ++
      s!"max_Q_channel_rel_err={ratToFixed (1000000000000 * maxChErr) 3}e-12",
    s!"Cross-design channel comparability (longest-mirror picks): comparable={comparable}"
  ]
  for (fam, ch, mlen, res) in picks do
    lines := lines ++ [
      s!"  - {fam} (N={mlen}, res={res}): limited_by={ch}"
    ]
  if !comparable then
    lines := lines ++ [
      "  Verdict: E3 NO-GO for cross-design Q comparison (mixed mirror vs. radiation channels; " ++
        "lengthen mirror-limited SSH variants until Q_axial >= 10 * Q_rad)."
    ]
  return String.intercalate "\n" lines

end Formal.Audit
