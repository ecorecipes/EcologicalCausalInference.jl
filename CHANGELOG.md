# Changelog

All notable changes to `EcologicalCausalInference.jl` are documented in this file.
This project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.2] - 2026-12-08

### Added
- `fit_longitudinal_gformula` now accepts a non-breaking keyword argument
  `method::Symbol = :rao_blackwell` (with `:naive_mc` retained for legacy unstratified
  Monte Carlo benchmarking and parity checks).
- **Exact empirical baseline stratification** across all `1:N` baseline units (with
  `m = max(1, cld(n_mc, N))` inner replicates per baseline unit whenever stochastic
  simulation is still required), eliminating between-subject baseline resampling variance.
- **Exact analytical stage-`K` and linear-tower marginalisation** for `:gaussian` outcomes
  under static regimes (`:always_treat`, `:never_treat`, or static action vectors):
  trailing linear-Gaussian stages fold algebraically in closed form into an exact
  deterministic `O(N)` pass with zero Monte Carlo variance, while strictly avoiding
  Jensen bias whenever an intermediate covariate feeds a nonlinear logistic link.
- **Exact binary-tree enumeration** for small all-binary covariate suffixes (up to 6 bits,
  `<= 64` states), evaluating dynamic closures and logistic outcome links inside the exact
  probability sum with zero Jensen bias.
- **Common Random Numbers (CRN)** across `regime_treated` and `regime_control` via
  deterministic forked `Xoshiro` sub-streams derived from `rng`, both for point estimates
  and inside every bootstrap replicate `1:n_boot`.

## [0.1.1] - 2026-12-04

### Added
- Lean 4.30 machine-checked proofs (`proofs/`), axiom auditing, ShadowBench SA-PASS
  semantic alignment shadows, and exact JSON certificate exporters (`src/certificates.jl`):
  `export_balke_pearl_certificate`, `export_tian_pearl_certificate`, and
  `export_adjustment_certificate`.

## [0.1.0] - 2026-12-04

### Added
- Initial pure-MIT, Catlab-free Julia 1.13 release unifying Pearl (2009) *Causality*,
  Hernán & Robins (2026) *Causal Inference: What If* (Parts I–III), conservation
  econometrics, confounding sensitivity analysis, and five zero-overwrite ecosystem
  weak-dependency extensions.
