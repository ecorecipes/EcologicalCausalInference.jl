# EcologicalCausalInference.jl

Pure-MIT, Catlab-free Julia 1.13 causal inference package for the `ecorecipes`
ecosystem, assimilating Hernán & Robins (2026) *Causal Inference: What If* (Parts I–III),
Judea Pearl (2009) *Causality* (2nd ed.), and modern conservation econometrics.

## Invariants

- **Strictly Catlab-free (ADR 0009):** zero `Catlab`, `GATlab`, or `ACSets` anywhere.
  Never define or export `:compose`, `:otimes`, `:id`, `:mcopy`, `:delete`, `:braid`,
  `:dom`, `:codom`, `:regret`, `:regrets`, or `:ConvergenceError`.
- **Clean `[sources]`:** every `[sources]` entry uses a GitHub URL (except `{path = ".."}`
  in `docs/` and `vignettes/` for `EcologicalCausalInference` itself). Never commit
  `Manifest*.toml` or `docs/build/`.
- **Zero precompilation overwrites:** public extension stubs dispatch via
  `Base.get_extension` and throw `MissingCausalExtensionError` when unloaded.
- **Exact rational preservation:** `balke_pearl_bounds`, `manski_bounds`,
  `check_pearl_iv_inequalities`, and `probabilities_of_causation` preserve exact
  `Rational` types when given rational inputs.
- **Quality gates:** `Pkg.test()`, `Aqua.test_all`, `JET.test_package` (0 reports),
  zero `Core.Box` closures, `Runic.main(["--check", "--diff", "."])` exit 0, and strict
  `Documenter.jl` (`checkdocs = :exports, warnonly = false`, 0 warnings).
