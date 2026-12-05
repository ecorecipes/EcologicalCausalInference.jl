# Machine-Checked Certificates & Lean 4.30 Proofs

`EcologicalCausalInference.jl` exports exact-rational and graphical JSON certificates
verified independently by a standalone Lean 4.30 proof suite in `proofs/` with zero
`sorry`, zero non-standard axioms (only `propext`, `Classical.choice`, `Quot.sound`), and
100% ShadowBench SA-PASS semantic alignment.

Every rational number in a certificate is serialized as an exact reduced fraction string
`"n/d"` (or `"n"` when `d = 1`) using a pure-Julia JSON writer with zero additional hard
dependencies. Passing floating-point values throws [`InexactCertificateError`](@ref);
violating exact structural or probabilistic invariants throws
[`CausalValidationError`](@ref) before a single byte is written.

## Supported Certificate Schemas

| Schema | Julia Exporter | Lean 4.30 Soundness Theorem |
| :--- | :--- | :--- |
| `"balke-pearl-bound/1"` ([`BALKE_PEARL_CERTIFICATE_SCHEMA`](@ref)) | [`export_balke_pearl_certificate`](@ref) | `Certificate.RawBalkePearl.accepts_sound` |
| `"tian-pearl-attribution/1"` ([`TIAN_PEARL_CERTIFICATE_SCHEMA`](@ref)) | [`export_tian_pearl_certificate`](@ref) | `Certificate.RawTianPearl.accepts_sound` |
| `"adjustment-set-witness/1"` ([`ADJUSTMENT_SET_CERTIFICATE_SCHEMA`](@ref)) | [`export_adjustment_certificate`](@ref) | `Certificate.RawAdjustmentSet.accepts_sound` |

### 1. Balke–Pearl Binary IV Bounds (`"balke-pearl-bound/1"`)

Certifies an observed conditional table ``P(Y=y, X=x \mid Z=z)`` (`p_xy_given_z`), all four
of Pearl's testable binary IV inequalities, and the exact 8-term Balke–Pearl (1997) sharp
ATE bounds, Robins–Manski–Pearl natural bounds, arm-specific interventional bounds, and ITT.

When accepted by `lake exe check_certificate`, Lean's `RawBalkePearl.accepts_sound`
guarantees that for **every** 16-type response distribution ``q \in \Delta(\{0,1\}^4)``
compatible with `p_xy_given_z`, the true causal effect satisfies
`ate_lower ≤ ATE(q) ≤ ate_upper`, and that the sharp bounds lie in ``[-1, 1]`` and dominate
both Manski worst-case bounds and Robins–Manski–Pearl natural bounds.

```julia
using EcologicalCausalInference

chol = (
    p00_0 = 919 // 1000, p01_0 = 0 // 1000, p10_0 = 81 // 1000, p11_0 = 0 // 1000,
    p00_1 = 315 // 1000, p01_1 = 139 // 1000, p10_1 = 73 // 1000, p11_1 = 473 // 1000,
)
export_balke_pearl_certificate("cholestyramine.json", chol)
```

### 2. Tian–Pearl Probabilities of Causation (`"tian-pearl-attribution/1"`)

Certifies observational joint probabilities ``P(X=x, Y=y)``, experimental marginals
``P(Y=1 \mid \mathrm{do}(X=x))``, observational–experimental consistency, positivity
``P(X=1, Y=1) > 0`` and ``P(X=0, Y=0) > 0``, and exact sharp bounds (or exact point
identification when `monotonic = true`) on `PNS`, `PN`, and `PS`.

When accepted, Lean's `RawTianPearl.accepts_sound` guarantees universal validity over every
compatible counterfactual distribution ``q \in \Delta(\{0,1\}^3)``, with exact collapse to
Pearl (2009) Theorem 9.2.15 when `monotonic = true`.

```julia
export_tian_pearl_certificate(
    "attribution.json",
    2 // 5, 1 // 10, 1 // 10, 2 // 5;
    p_y1_do_x1 = 7 // 10,
    p_y1_do_x0 = 1 // 5,
    monotonic = false,
)
```

### 3. Graphical Back-Door & Front-Door Witnesses (`"adjustment-set-witness/1"`)

Certifies DAG acyclicity via a 0-based topological-order witness `topo_rank`, directed edges,
and either Pearl's Back-Door Criterion (`kind = :backdoor`) or Pearl's Front-Door Criterion
(`kind = :frontdoor`). If an [`ADMG`](@ref) with bidirected arcs is supplied, each latent
confounder arc ``u \leftrightarrow v`` is canonically represented as an explicit source
vertex `_latent_k => u`, `_latent_k => v`.

When accepted, Lean's `RawAdjustmentSet.accepts_sound` constructs a strictly acyclic
`FinDAG` matching the serialized edges and proves formal `IsBackdoorSet` or
`IsFrontdoorSet` via Lean's walk-to-simple-trail d-separation theorem
(`checkDSep_iff_dSeparated`).

```julia
# Back-door witness
g_bd = CausalDAG([:Z, :X, :M, :Y], [:Z => :X, :Z => :Y, :X => :M, :M => :Y])
export_adjustment_certificate("backdoor.json", g_bd, :X, :Y, [:Z]; kind = :backdoor)

# Front-door witness (Smoking -> Tar -> Cancer with latent confounder U)
g_fd = CausalDAG([:U, :X, :M, :Y], [:U => :X, :U => :Y, :X => :M, :M => :Y])
export_adjustment_certificate("frontdoor.json", g_fd, :X, :Y, [:M]; kind = :frontdoor)
```

## Independent Verification in Lean 4.30

Always run `make` / `lake` from inside `proofs/` so `elan` selects `leanprover/lean4:v4.30.0`:

```bash
cd proofs
make build
make audit
make shadows
make check-fixtures
lake exe check_certificate ../cholestyramine.json
```

To run the Julia test suite with live Lean 4.30 round-trip verification enforced:

```bash
ECOLOGICALCAUSALINFERENCE_LEAN=1 julia +1.13 --project=. -e 'using Pkg; Pkg.test()'
```
