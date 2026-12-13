# Conservation Econometrics, Confounding Sensitivity, and Value of Information for Causal Study Designs
Simon Frost

- [1. Staggered Protected-Area Adoption: Callaway–Sant’Anna
  DiD](#1-staggered-protected-area-adoption-callawaysantanna-did)
- [2. Abadie Synthetic Control and In-Space Placebo
  Inference](#2-abadie-synthetic-control-and-in-space-placebo-inference)
- [3. Confounding Sensitivity Triad: Rosenbaum, Cinelli–Hazlett OVB, and
  E-Value](#3-confounding-sensitivity-triad-rosenbaum-cinellihazlett-ovb-and-e-value)
- [4. Decision-Theoretic Value of Information (`DecisionAnalysis`) and
  Provenance
  Bridges](#4-decision-theoretic-value-of-information-decisionanalysis-and-provenance-bridges)
- [References](#references)

Field ecology rarely permits full randomisation of landscape-scale
conservation interventions. This vignette demonstrates the conservation
econometrics and confounding sensitivity toolkit in
`EcologicalCausalInference.jl`, together with its weak-dependency
bridges to `DecisionAnalysis.jl`, `AdaptiveManagement.jl`,
`ResilienceCore.jl`, and `ModelProvenance.jl`:

- Multiple-BACI (Underwood 1994) (`fit_mbaci`) with CR1/CR2
  cluster-robust SEs (Bell & McCaffrey 2002) and Rademacher wild cluster
  bootstrap (Cameron, Gelbach & Miller 2008);
- Event Study pre-trend Wald $F$-tests (`fit_event_study`) and
  Callaway–Sant’Anna (2021) staggered Difference-in-Differences
  (`fit_staggered_did`);
- Abadie et al. (2010) Synthetic Control (`fit_synthetic_control`) and
  in-space / in-time permutation `placebo_test`;
- Rosenbaum (2002) signed-rank bounds, Cinelli–Hazlett (2020) OVB
  robustness values (`ovb_sensitivity`), and VanderWeele–Ding (2017)
  E-values (`e_value`);
- Comparing the **Expected Value of Sample Information (`EVSI`)**,
  **Expected Net Benefit of Sampling (`ENBS`)**, and **Blackwell
  deficiency** of ecological study designs (`:rct`, `:mbaci`, `:did`,
  `:synthetic_control`, `:baci`, `:ci`, `:after_only`).

## 1. Staggered Protected-Area Adoption: Callaway–Sant’Anna DiD

Suppose 60 marine reef sectors are monitored over 6 years. Twenty
sectors become no-take Marine Protected Areas (MPAs) in year 3 (with
growing biomass effect $2.0 + 0.5(t - 3)$), twenty join in year 5
(stronger effect $4.0 + 0.5(t - 5)$), and twenty remain fished controls
($g = 0$). `fit_staggered_did` recovers exact cohort-time
$\operatorname{ATT}(g, t)$, dynamic event-time effects, and overall
group-weighted ATT without two-way fixed-effects heterogeneity bias
(Callaway and Sant’Anna 2021).

``` julia
rng = Xoshiro(202605)
N_u = 60
T_p = 6
u_id = Int[]; t_yr = Int[]; g_coh = Int[]; y_bio = Float64[]
for i in 1:N_u
    g = i <= 20 ? 3 : (i <= 40 ? 5 : 0)
    site_fe = 2.0 * randn(rng)
    for t in 1:T_p
        eff = (g > 0 && t >= g) ? ((g == 3 ? 2.0 : 4.0) + 0.5 * (t - g)) : 0.0
        push!(u_id, i); push!(t_yr, t); push!(g_coh, g)
        push!(y_bio, 10.0 + site_fe + 0.5 * t + eff + 0.45 * randn(rng))
    end
end

cs = fit_staggered_did(y_bio, u_id, t_yr, g_coh; control_group = :never_treated, est_method = :dr)

# Also run MBACI with CR2 and Rademacher wild cluster bootstrap on Cohort 3 vs Controls
mask_c3 = [g == 3 || g == 0 for g in g_coh]
mb = fit_mbaci(
    y_bio[mask_c3], u_id[mask_c3], t_yr[mask_c3],
    Float64[g == 3 ? 1.0 : 0.0 for g in g_coh[mask_c3]],
    Float64[t >= 3 ? 1.0 : 0.0 for t in t_yr[mask_c3]];
    vcov_type = :cr2, wild_boot = 499, rng = Xoshiro(501),
)
```

    BACIResult(design=:mbaci, est=2.8411 (SE=0.1315, vcov=:cr2), n=240)

| Estimator / Aggregation | Estimate | SE | 95% CI / p-value | True Value |
|:---|---:|---:|---:|---:|
| Callaway–Sant’Anna Overall ATT (group) | 3.499 | 0.146 | \[3.21, 3.79\] | 3.5 |
| Cohort g = 3 post-treatment ATT | 2.863 | 0.151 | 4 post periods | 2.75 |
| Cohort g = 5 post-treatment ATT | 4.135 | 0.175 | 2 post periods | 4.25 |
| Dynamic event time e = 0 (onset) | 3.128 | 0.113 | Immediate impact | 3.0 |
| MBACI (Cohort 3 vs Control, CR2) | 2.841 | 0.131 | Wild boot p = 0.002 | 2.75 |

## 2. Abadie Synthetic Control and In-Space Placebo Inference

For a single flagship reserve where no single control site provides a
credible counterfactual, `fit_synthetic_control` constructs the optimal
convex combination of donor reserves matching pre-intervention
trajectories, and `placebo_test` quantifies permutation significance
across all donor units (Abadie et al. 2010).

``` julia
rng_sc = Xoshiro(202606)
T_sc = 16
J_sc = 10
pre = collect(1:10)
F = hcat(collect(1.0:T_sc) .* 0.45, sin.(collect(1.0:T_sc) ./ 2.5) .* 2.8)
loadings = randn(rng_sc, J_sc, 2)
Y0 = F * loadings' .+ 0.08 .* randn(rng_sc, T_sc, J_sc)
w_true = vcat([0.45, 0.35, 0.20], zeros(J_sc - 3))
y1 = Y0 * w_true .+ vcat(zeros(10), [1.5, 2.5, 3.2, 3.6, 3.8, 4.0])

sc = fit_synthetic_control(y1, Y0, pre)
pt = placebo_test(hcat(y1, Y0), 1, pre; kind = :in_space)
```

    PlaceboTestResult(kind=:in_space, treated_ratio=4.6869178176246e10, p_value=0.0909)

![](03_quasi_experiments_confounding_and_trial_voi_files/figure-commonmark/cell-6-output-1.png)

## 3. Confounding Sensitivity Triad: Rosenbaum, Cinelli–Hazlett OVB, and E-Value

How strong would an unmeasured confounder need to be to overturn an
observational conservation finding? We evaluate all three modern
sensitivity frameworks:

``` julia
# (a) Rosenbaum Wilcoxon signed-rank bounds on 15 matched site pairs
diffs = [2.1, 3.4, 1.8, 4.0, 2.7, 3.1, 1.5, 2.9, 3.8, -0.4, 2.2, 3.0, 2.6, 1.9, 3.3]
rb = rosenbaum_bounds(diffs; gammas = [1.0, 1.5, 2.0, 3.0, 4.0, 5.0])

# (b) Cinelli & Hazlett (2020) OVB sensitivity on MBACI estimate (df = 38)
ovb = ovb_sensitivity(mb.estimate, mb.se, 38; q = 1.0, alpha = 0.05, r2dz_x = 0.10, r2yz_dx = 0.15)

# (c) VanderWeele & Ding (2017) E-value for Risk Ratio = 2.6 (95% CI [1.7, 4.0])
ev = e_value(2.6; lo = 1.7, hi = 4.0, measure = :rr)
```

    EValueResult(measure=:rr, point=4.6396, ci_bound=2.7909)

| Sensitivity Diagnostic | Key Metric | Interpretation |
|:---|---:|---:|
| Rosenbaum Wilcoxon Bounds | Γ\* = 4.19 | Unobserved confounding must multiply treatment odds by \> 4.19× to push p \> 0.05 |
| Cinelli–Hazlett OVB (RV_q) | RV_q = 0.93 | Confounder explaining ≥ 93% of both residual treatment & outcome variance nullifies point estimate |
| Cinelli–Hazlett OVB (RV\_{q,α}) | RV\_{q,α} = 0.917 | Minimum equal partial R² to render estimate insignificant at α = 0.05 |
| VanderWeele–Ding E-Value (RR) | E = 4.64 (CI: 2.79) | Minimum RR-scale confounder strength with both treatment and outcome |

## 4. Decision-Theoretic Value of Information (`DecisionAnalysis`) and Provenance Bridges

Which causal study design should a conservation agency fund before
committing to a costly restoration programme? Through our
`DecisionAnalysis` extension, `compare_causal_designs_voi` converts
`:rct`, `:mbaci`, `:did`, `:synthetic_control`, `:baci`, `:ci`, and
`:after_only` into calibrated finite `Experiment` kernels and prices
each design’s **EVSI**, **ENBS**, and **Blackwell deficiency** relative
to an RCT, while `AdaptiveManagement`, `ResilienceCore`, and
`ModelProvenance` close the loop from causal evidence to audited policy.

``` julia
payoffs = PayoffTable(
    [:status_quo, :large_scale_restore],
    [:harmful, :neutral, :beneficial],
    [0.0 0.0 0.0; -5.0 -0.8 7.5],
)
dp = DecisionProblem(payoffs, [0.25, 0.35, 0.40])
state_effects = [-1.0, 0.0, 1.5]
study_costs = Dict(
    :rct => 1.20, :mbaci => 0.45, :did => 0.40,
    :synthetic_control => 0.35, :baci => 0.25, :ci => 0.15, :after_only => 0.08,
)
voi_tbl = compare_causal_designs_voi(
    dp, [:rct, :mbaci, :did, :synthetic_control, :baci, :ci, :after_only], state_effects;
    costs = study_costs, confounding_bias = 0.35, confounding_sd = 0.75, bins = 20,
)

# Audit trail (ResilienceCore) and Evidence Record (ModelProvenance)
ledger = causal_derivation_ledger(cs; model_name = :mpa_staggered_did)
param  = causal_estimate_to_parameter(
    cs, :mpa_biomass_lift;
    label = "No-take MPA biomass gain", units = "t ha^-1",
    citation_keys = ["CallawaySantAnna2021"], source_system = "Coral reef network",
)
gap_ovb = confounding_knowledge_gap(:gap_ovb, :mpa_biomass_lift, ovb; estimated_study_cost = 0.45)
```

    KnowledgeGap(:gap_ovb, param=:mpa_biomass_lift, class=:parametric, priority=:medium, axis=:epistemic, cost=0.45)

| Design | Estimator SD | Study Cost | EVSI | ENBS | Blackwell Deficiency vs RCT |
|:---|---:|---:|---:|---:|---:|
| `:rct` | 0.447 | 1.2 | 1.439 | 0.239 | 0.0 |
| `:mbaci` | 0.478 | 0.45 | 1.427 | 0.977 | 0.023 |
| `:did` | 0.495 | 0.4 | 1.42 | 1.02 | 0.035 |
| `:synthetic_control` | 1.07 | 0.35 | 0.9 | 0.55 | 0.263 |
| `:baci` | 1.463 | 0.25 | 0.628 | 0.378 | 0.329 |
| `:ci` | 0.981 | 0.15 | 0.988 | 0.838 | 0.242 |
| `:after_only` | 1.151 | 0.08 | 0.824 | 0.744 | 0.28 |

![](03_quasi_experiments_confounding_and_trial_voi_files/figure-commonmark/cell-11-output-1.png)

Although an RCT achieves zero Blackwell deficiency and the highest gross
`EVSI`, a replicated `MBACI` or `DiD` design can deliver the highest
**Expected Net Benefit of Sampling (`ENBS`)** once field implementation
costs are accounted for—demonstrating directly how causal inference
rigor integrates with conservation decision analysis.

## References

```@raw html
<div id="refs" class="references csl-bib-body hanging-indent">
```

```@raw html
<div id="ref-Abadie2010" class="csl-entry">
```

Abadie, Alberto, Alexis Diamond, and Jens Hainmueller. 2010. “Synthetic
Control Methods for Comparative Case Studies: Estimating the Effect of
California’s Tobacco Control Program.” *Journal of the American
Statistical Association* 105 (490): 493–505.

```@raw html
</div>
```

```@raw html
<div id="ref-CallawaySantAnna2021" class="csl-entry">
```

Callaway, Brantly, and Pedro H. C. Sant’Anna. 2021.
“Difference-in-Differences with Multiple Time Periods.” *Journal of
Econometrics* 225 (2): 200–230.

```@raw html
</div>
```

```@raw html
<div id="ref-CinelliHazlett2020" class="csl-entry">
```

Cinelli, Carlos, and Chad Hazlett. 2020. “Making Sense of Sensitivity:
Extending Omitted Variable Bias.” *Journal of the Royal Statistical
Society: Series B* 82 (1): 39–67.

```@raw html
</div>
```

```@raw html
<div id="ref-Rosenbaum2002" class="csl-entry">
```

Rosenbaum, Paul R. 2002. *Observational Studies*. 2nd ed. Springer.

```@raw html
</div>
```

```@raw html
<div id="ref-Underwood1994" class="csl-entry">
```

Underwood, A. J. 1994. “On Beyond BACI: Sampling Designs That Might
Reliably Detect Environmental Disturbances.” *Ecological Applications* 4
(1): 3–15.

```@raw html
</div>
```

```@raw html
<div id="ref-VanderWeeleDing2017" class="csl-entry">
```

VanderWeele, Tyler J., and Peng Ding. 2017. “Sensitivity Analysis in
Observational Research: Introducing the e-Value.” *Annals of Internal
Medicine* 167 (4): 268–74.

```@raw html
</div>
```

```@raw html
</div>
```
