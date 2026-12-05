/-
`lake exe check_certificate FILE.json`

Decides exact rational and graphical causal certificates exported by
`EcologicalCausalInference.jl/src/certificates.jl`:
* `"balke-pearl-bound/1"`
* `"tian-pearl-attribution/1"`
* `"adjustment-set-witness/1"`

Exit codes: 0 = accepted (proved soundness theorem applies), 1 = rejected, 2 = malformed JSON/schema.
-/
import EcologicalCausalInferenceProofs.Certificate.Checkers
import Lean.Data.Json.Parser

open Lean EcologicalCausalInferenceProofs EcologicalCausalInferenceProofs.Certificate

def parseRat (s : String) : Except String ℚ :=
  match s.splitOn "/" with
  | [n] =>
    match n.toInt? with
    | some i => pure (i : ℚ)
    | none => throw s!"not a rational: {s.quote}"
  | [n, d] =>
    match n.toInt?, d.toNat? with
    | some i, some k =>
      if k = 0 then throw s!"zero denominator: {s.quote}" else pure ((i : ℚ) / (k : ℚ))
    | _, _ => throw s!"not a rational: {s.quote}"
  | _ => throw s!"not a rational: {s.quote}"

def ratOfJson : Json → Except String ℚ
  | .str s => parseRat s
  | .num n => if n.exponent = 0 then pure (n.mantissa : ℚ) else throw "numbers must be exact"
  | _ => throw "expected a rational as a string or integer"

def natOfJson (j : Json) : Except String ℕ := j.getNat?
def boolOfJson (j : Json) : Except String Bool := j.getBool?

def natList (j : Json) : Except String (List ℕ) := do
  let arr ← j.getArr?
  arr.toList.mapM natOfJson

def edgePair (j : Json) : Except String (ℕ × ℕ) := do
  let arr ← j.getArr?
  match arr.toList with
  | [a, b] => pure (← natOfJson a, ← natOfJson b)
  | _ => throw "each edge must be a 2-element array [u, v]"

def edgeList (j : Json) : Except String (List (ℕ × ℕ)) := do
  let arr ← j.getArr?
  arr.toList.mapM edgePair

def field (j : Json) (k : String) : Except String Json :=
  match j.getObjVal? k with
  | .ok v => pure v
  | .error _ => throw s!"missing field {k.quote}"

def optBoolField (j : Json) (k : String) (default : Bool) : Except String Bool :=
  match j.getObjVal? k with
  | .ok v => boolOfJson v
  | .error _ => pure default

def runBalkePearl (j : Json) : IO UInt32 := do
  let parsed : Except String RawBalkePearl := do
    let p ← field j "p_xy_given_z"
    let c ← field j "claims"
    let tbl : IVTable := {
      p00_0 := ← ratOfJson (← field p "p00_0")
      p00_1 := ← ratOfJson (← field p "p00_1")
      p01_0 := ← ratOfJson (← field p "p01_0")
      p01_1 := ← ratOfJson (← field p "p01_1")
      p10_0 := ← ratOfJson (← field p "p10_0")
      p10_1 := ← ratOfJson (← field p "p10_1")
      p11_0 := ← ratOfJson (← field p "p11_0")
      p11_1 := ← ratOfJson (← field p "p11_1")
    }
    pure {
      table := tbl
      ateLower := ← ratOfJson (← field c "ate_lower")
      ateUpper := ← ratOfJson (← field c "ate_upper")
      naturalLower := ← ratOfJson (← field c "natural_lower")
      naturalUpper := ← ratOfJson (← field c "natural_upper")
      y1Lower := ← ratOfJson (← field c "p_y1_do_x1_lower")
      y1Upper := ← ratOfJson (← field c "p_y1_do_x1_upper")
      y0Lower := ← ratOfJson (← field c "p_y1_do_x0_lower")
      y0Upper := ← ratOfJson (← field c "p_y1_do_x0_upper")
      itt := ← ratOfJson (← field c "itt")
    }
  match parsed with
  | .error e => IO.eprintln s!"malformed balke-pearl-bound certificate: {e}"; return 2
  | .ok r =>
    let ok := checkBalkePearl r
    IO.println s!"schema: balke-pearl-bound/1, accepted: {if ok then "yes" else "no"}"
    return if ok then 0 else 1

def runTianPearl (j : Json) : IO UInt32 := do
  let parsed : Except String RawTianPearl := do
    let obs ← field j "observational"
    let exp ← field j "experimental"
    let c ← field j "claims"
    let mono ← optBoolField j "monotonic" false
    let tbl : TPTable := {
      p00 := ← ratOfJson (← field obs "p00")
      p01 := ← ratOfJson (← field obs "p01")
      p10 := ← ratOfJson (← field obs "p10")
      p11 := ← ratOfJson (← field obs "p11")
      pY1DoX1 := ← ratOfJson (← field exp "p_y1_do_x1")
      pY1DoX0 := ← ratOfJson (← field exp "p_y1_do_x0")
    }
    pure {
      table := tbl
      monotonic := mono
      pnsLower := ← ratOfJson (← field c "pns_lower")
      pnsUpper := ← ratOfJson (← field c "pns_upper")
      pnLower := ← ratOfJson (← field c "pn_lower")
      pnUpper := ← ratOfJson (← field c "pn_upper")
      psLower := ← ratOfJson (← field c "ps_lower")
      psUpper := ← ratOfJson (← field c "ps_upper")
    }
  match parsed with
  | .error e => IO.eprintln s!"malformed tian-pearl-attribution certificate: {e}"; return 2
  | .ok r =>
    let ok := checkTianPearl r
    IO.println s!"schema: tian-pearl-attribution/1, monotonic: {r.monotonic}, accepted: {if ok then "yes" else "no"}"
    return if ok then 0 else 1

def parseAdjKind (s : String) : Except String AdjKind :=
  match s with
  | "backdoor" => pure .backdoor
  | "frontdoor" => pure .frontdoor
  | _ => throw s!"unknown adjustment kind {s.quote} (expected \"backdoor\" or \"frontdoor\")"

def runAdjustmentSet (j : Json) : IO UInt32 := do
  let parsed : Except String RawAdjustmentSet := do
    let kindStr ← (← field j "kind").getStr?
    let kind ← parseAdjKind kindStr
    let nVertices ← natOfJson (← field j "n_vertices")
    match j.getObjVal? "vertices" with
    | .ok vjson =>
      let varr ← vjson.getArr?
      if varr.size ≠ nVertices then
        throw s!"vertices length ({varr.size}) does not match n_vertices ({nVertices})"
    | .error _ => pure ()
    pure {
      kind := kind
      nVertices := nVertices
      edges := ← edgeList (← field j "edges")
      topoRank := ← natList (← field j "topo_rank")
      treatment := ← natList (← field j "treatment")
      outcome := ← natList (← field j "outcome")
      adjustmentSet := ← natList (← field j "adjustment_set")
    }
  match parsed with
  | .error e => IO.eprintln s!"malformed adjustment-set-witness certificate: {e}"; return 2
  | .ok r =>
    let ok := checkAdjustmentSet r
    let kstr := match r.kind with | .backdoor => "backdoor" | .frontdoor => "frontdoor"
    IO.println s!"schema: adjustment-set-witness/1, kind: {kstr}, vertices: {r.nVertices}, accepted: {if ok then "yes" else "no"}"
    return if ok then 0 else 1

def main (args : List String) : IO UInt32 := do
  match args with
  | [path] =>
    match ← (IO.FS.readFile path).toBaseIO with
    | .error e => IO.eprintln s!"cannot read {path}: {e}"; return 2
    | .ok text =>
      match Json.parse text with
      | .error e => IO.eprintln s!"not JSON: {e}"; return 2
      | .ok j =>
        match (field j "schema").bind fun s => s.getStr? with
        | .ok "balke-pearl-bound/1" => runBalkePearl j
        | .ok "tian-pearl-attribution/1" => runTianPearl j
        | .ok "adjustment-set-witness/1" => runAdjustmentSet j
        | .ok s => IO.eprintln s!"unknown schema {s.quote}"; return 2
        | .error e => IO.eprintln s!"malformed document: {e}"; return 2
  | _ =>
    IO.eprintln "usage: check_certificate FILE.json"
    return 2
