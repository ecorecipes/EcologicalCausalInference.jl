# Pearl’s Causality: DAGs, SWIGs, do-Calculus, Exact Bounds, Counterfactuals, and Mediation
Simon Frost

- [1. Causal DAGs, ADMGs, SWIGs, M-Bias, and Adjustment
  Sets](#1-causal-dags-admgs-swigs-m-bias-and-adjustment-sets)
- [2. do-Calculus, Shpitser–Pearl Complete `ID`, and Ecosystem
  Transportability](#2-do-calculus-shpitserpearl-complete-id-and-ecosystem-transportability)
- [3. Exact `Rational` Balke–Pearl Bounds, Pearl IV Inequalities, and
  Manski
  Bounds](#3-exact-rational-balkepearl-bounds-pearl-iv-inequalities-and-manski-bounds)
- [4. Counterfactuals, Probabilities of Causation (`PN`, `PS`, `PNS`),
  and
  Mediation](#4-counterfactuals-probabilities-of-causation-pn-ps-pns-and-mediation)
- [References](#references)

This vignette demonstrates Judea Pearl’s structural causal hierarchy
(Pearl 2009) as implemented in `EcologicalCausalInference.jl`:

1.  **Association & Intervention (Ladder Rungs 1–2):** `CausalDAG`,
    `ADMG`, Richardson–Robins Single-World Intervention Graphs (`SWIG`),
    exact Bayes-Ball d-/m-separation (`d_separated`), Perković et al.
    (Perković et al. 2018) minimal and canonical adjustment sets
    (`dagitty` exact parity), M-bias detection, front-door estimation,
    Pearl’s three rules of do-calculus, the sound-and-complete
    Shpitser–Pearl (Shpitser and Pearl 2006) `ID` algorithm
    (`identify_causal_effect`), and Bareinboim–Pearl (Bareinboim and
    Pearl 2013) causal transportability across ecosystems
    (`SelectionDiagram`).
2.  **Partial Identification:** exact `Rational`-preserving Balke–Pearl
    (Balke and Pearl 1997) and Manski bounds (cross-checked against
    `JuMP` + `HiGHS`) and Pearl’s testable IV inequalities.
3.  **Counterfactuals & Mediation (Ladder Rung 3):** exact three-step
    Abduction–Action–Prediction on discrete (`StructuralCausalModel`)
    and `LinearGaussianSCM` models, Tian–Pearl (Tian and Pearl 2000)
    sharp `Rational` bounds on Probabilities of Causation (`PNS`, `PN`,
    `PS`), and causal mediation analysis (Imai et al. 2010; Hernán and
    Robins 2026).

## 1. Causal DAGs, ADMGs, SWIGs, M-Bias, and Adjustment Sets

Consider an ecological causal graph relating habitat protection ($X$) to
species recovery ($Y$) with an observed pre-treatment confounder path
($Z_1 \to X$, $Z_1 \to Z_2 \to Y$), a pure precision predictor
($P \to Y$), a mediator ($M$) with a descendant ($C$), and a classic
Pearl M-bias graph where conditioning on pre-treatment collider $M$
opens a spurious path between $X$ and $Y$.

``` julia
g_eco = CausalDAG([
    :Z1 => :X, :Z1 => :Z2, :Z2 => :Y, :P => :Y,
    :X => :M, :M => :Y, :M => :C,
])
mins_eco = minimal_backdoor_sets(g_eco, :X, :Y)
can_eco  = canonical_adjustment_set(g_eco, :X, :Y)

# Single-World Intervention Graph (Richardson & Robins 2013 / What If Ch. 7.5)
sw = swig(g_eco, [:X]; fixed_names = Dict(:X => :x_do))
exch_marginal = d_separated(sw, :Y, :X)
exch_given_Z1 = d_separated(sw, :Y, :X, [:Z1])

# Pearl's M-bias graph
g_mbias = CausalDAG([:U1 => :X, :U1 => :M, :U2 => :M, :U2 => :Y, :X => :Y])
mb_rep = check_m_bias(g_mbias, :X, :Y)
```

    MBiasReport(has_m_bias=true, nodes=[:M], empty_set_valid=true)

| Graphical Query                           |               Result |
|:------------------------------------------|---------------------:|
| Minimal adjustment sets (`g_eco`)         | \[\[:Z1\], \[:Z2\]\] |
| Canonical adjustment set (`g_eco`)        |     \[:Z1, :P, :Z2\] |
| SWIG exchangeability `Y^x ⟂ X` (marginal) |                   no |
| SWIG exchangeability `Y^x ⟂ X \| Z1`      |                  yes |
| M-bias detected in `g_mbias`?             |                  yes |
| M-bias collider node(s)                   |               \[:M\] |
| Empty set valid in `g_mbias`?             |                  yes |

## 2. do-Calculus, Shpitser–Pearl Complete `ID`, and Ecosystem Transportability

When unmeasured confounding blocks all back-door sets, the complete
Shpitser–Pearl (Shpitser and Pearl 2006) `ID` algorithm
(`identify_causal_effect`) either derives an evaluable identifying
functional over $P(V)$ (such as Pearl’s front-door or Napkin formula) or
returns an explicit `HedgeWitness` certifying non-identifiability (as in
the bow-arc graph $X \to Y,\; X \leftrightarrow Y$).

``` julia
# (a) Bow-arc: non-identifiable with explicit HedgeWitness
bow = ADMG([:X, :Y], [:X => :Y], [(:X, :Y)])
id_bow = identify_causal_effect(bow, :X, :Y)

# (b) Front-door graph (Pearl Ch. 3.3.3 smoking-tar-cancer structure)
fd = ADMG([:X, :M, :Y], [:X => :M, :M => :Y], [(:X, :Y)])
id_fd = identify_causal_effect(fd, :X, :Y)

# Verify do-calculus Rules 2 and 3 on the front-door graph
rule2_mx = check_do_rule2(fd, :M, :X, Symbol[])
rule3_yx = check_do_rule3(fd, :Y, :X, :M)

# Evaluate exact Pearl Ch. 3.3.3 front-door distribution automatically from ID functional
px = Dict(0 => 0.5, 1 => 0.5)
pm_x = Dict((0, 0) => 0.95, (0, 1) => 0.05, (1, 0) => 0.05, (1, 1) => 0.95)
py_xm = Dict((0, 0) => 0.10, (0, 1) => 0.90, (1, 0) => 0.05, (1, 1) => 0.85)
joint_fd = Dict{Tuple{Int, Int, Int}, Float64}(
    (x, m, y) => px[x] * pm_x[(x, m)] * (y == 1 ? py_xm[(x, m)] : 1.0 - py_xm[(x, m)])
        for x in (0, 1), m in (0, 1), y in (0, 1)
)
p_do1 = evaluate_identified_effect(id_fd, [:X, :M, :Y], joint_fd, Dict(:X => 1))[(1,)]
p_do0 = evaluate_identified_effect(id_fd, [:X, :M, :Y], joint_fd, Dict(:X => 0))[(1,)]

# (c) Napkin graph (W -> Z -> X -> Y with W <-> X and W <-> Y)
napkin = ADMG([:W, :Z, :X, :Y], [:W => :Z, :Z => :X, :X => :Y], [(:W, :X), (:W, :Y)])
id_nap = identify_causal_effect(napkin, :X, :Y)

# (d) Ecosystem causal transportability (Bareinboim & Pearl 2013)
sd_reweight = SelectionDiagram(
    CausalDAG([:S_climate => :Temperature, :Temperature => :Restore, :Temperature => :Biomass, :Restore => :Biomass]),
    [:S_climate],
)
tr_rew = check_transportability(sd_reweight, :Restore, :Biomass)
```

    TransportabilityResult(transportable=true, mode=:reweighted, reweight_set=[:Temperature])

| Graph / Diagram | Identifiable / Transportable | Formula or Witness |
|:---|---:|---:|
| Bow-arc (`X -> Y, X <-> Y`) | no | HedgeWitness(F=\[:X, :Y\], F’=\[:Y\], root=\[:Y\]) |
| Front-door (`X -> M -> Y, X <-> Y`) | yes | P(Y=1\|do(1)) = 0.835, P(Y=1\|do(0)) = 0.115, ATE = 0.72 |
| Napkin (`W -> Z -> X -> Y`, `W <-> X,Y`) | yes | Q(Y \| X) \[from ∑\_{W} \[P(W) \* P(X \| W, Z) \* P(Y \| W, Z, X)\]\] |
| Climate selection diagram (`S -> Temp`) | yes | mode = `:reweighted`, reweight = \[:Temperature\] |

## 3. Exact `Rational` Balke–Pearl Bounds, Pearl IV Inequalities, and Manski Bounds

When compliance with a randomised encouragement instrument $Z$ is
imperfect, `balke_pearl_bounds` computes exact Balke & Pearl (1997)
sharp bounds preserving exact `Rational` arithmetic, and optionally
cross-verifies against the 16-variable canonical response-type linear
programme via `JuMP` and `HiGHS.Optimizer`. Below we reproduce Pearl’s
(2009) Cholestyramine (Ch. 8.2.6) and PeptAid (Ch. 8.3) benchmarks
verbatim.

``` julia
chol = (
    p00_0 = 919 // 1000, p01_0 = 0 // 1000, p10_0 = 81 // 1000, p11_0 = 0 // 1000,
    p00_1 = 315 // 1000, p01_1 = 139 // 1000, p10_1 = 73 // 1000, p11_1 = 473 // 1000,
)
pept = (
    p00_0 = 32 // 100, p01_0 = 32 // 100, p10_0 = 4 // 100, p11_0 = 32 // 100,
    p00_1 = 2 // 100, p01_1 = 17 // 100, p10_1 = 67 // 100, p11_1 = 14 // 100,
)
bp_chol    = balke_pearl_bounds(chol)
bp_chol_lp = balke_pearl_bounds(chol; optimizer = HiGHS.Optimizer)
bp_pept    = balke_pearl_bounds(pept)
mb_none    = manski_bounds(1 // 2, 4 // 5, 2 // 5; y_min = 0 // 1, y_max = 1 // 1, mtr = :none)
mb_mtr     = manski_bounds(1 // 2, 4 // 5, 2 // 5; y_min = 0 // 1, y_max = 1 // 1, mtr = :positive)
```

    ManskiBounds(mtr=:positive, ATE ∈ [0//1, 7//10])

| Benchmark | Natural Bounds | Sharp Balke–Pearl / Manski Bounds | JuMP HiGHS LP Check |
|:---|---:|---:|---:|
| Cholestyramine (Pearl Ch. 8.2.6) | \[49//125 (0.392), 39//50 (0.78)\] | \[49//125 (0.392), 39//50 (0.78)\] | \[0.392, 0.78\] |
| PeptAid (Pearl Ch. 8.3) | \[-27//50 (-0.54), 79//100 (0.79)\] | \[-23//100 (-0.23), -3//20 (-0.15)\] | Strict tightening |
| Manski No-Assumption | — | \[-3//10 (-0.3), 7//10 (0.7)\] | Width = 1 |
| Manski Monotone Response (MTR) | — | \[0//1 (0.0), 7//10 (0.7)\] | Lower bound = 0 |

Notice how in the PeptAid example, the sharp Balke–Pearl bounds \[-0.23,
-0.15\] (exact rational \[-23//100, -3//20\]) strictly tighten the
natural bounds \[-0.54, 0.79\] (exact rational \[-27//50, 79//100\]) and
prove that the population average treatment effect is strictly negative
even though the intent-to-treat effect
$P(Y = 1 \mid Z = 1) - P(Y = 1 \mid Z = 0) =$ 0.45 (exact 9//20) is
strongly positive!

## 4. Counterfactuals, Probabilities of Causation (`PN`, `PS`, `PNS`), and Mediation

We demonstrate exact linear-Gaussian Abduction–Action–Prediction
counterfactuals, exact `Rational` Tian–Pearl (2000) bounds fusing
observational and experimental distributions for ecological attribution
(`PNS`, `PN`, `PS`), and Imai–Keele–Yamamoto (2010) mediation
sensitivity analysis.

``` julia
# Linear-Gaussian SCM counterfactual: NutrientLoad (X) -> AlgalBloom (M) -> Hypoxia (Y)
B_scm = [0.0 0.0 0.0; 0.6 0.0 0.0; 1.5 2.5 0.0]
lscm = LinearGaussianSCM([:Nutrient, :Algae, :Hypoxia], B_scm, zeros(3), [1.0 0.0 0.0; 0.0 0.5 0.0; 0.0 0.0 0.5])
cf_est = evaluate_counterfactual(
    lscm, Dict(:Nutrient => 2.0, :Algae => 1.8, :Hypoxia => 8.5), Dict(:Nutrient => 0.0), :Hypoxia
)

# Tian-Pearl (2000) exact Rational bounds fusing observational + experimental studies
cp_gen = probabilities_of_causation(
    2 // 5, 1 // 10, 1 // 10, 2 // 5;
    p_y1_do_x1 = 7 // 10, p_y1_do_x0 = 2 // 10, monotonic = false,
)
cp_mon = probabilities_of_causation(
    2 // 5, 1 // 10, 1 // 10, 2 // 5;
    p_y1_do_x1 = 7 // 10, p_y1_do_x0 = 2 // 10, monotonic = true,
)

# Causal mediation analysis + Imai-Keele-Yamamoto sensitivity curve
rng_m = Xoshiro(202604)
n_m = 1500
L_m = randn(rng_m, n_m, 1)
A_m = Float64.(rand(rng_m, n_m) .< 0.5)
M_m = 0.4 .+ 1.1 .* A_m .+ 0.6 .* L_m[:, 1] .+ 0.8 .* randn(rng_m, n_m)
Y_m = 1.0 .+ 1.2 .* A_m .+ 1.8 .* M_m .+ 0.5 .* L_m[:, 1] .+ 0.9 .* randn(rng_m, n_m)
med = fit_causal_mediation(
    A_m, M_m, Y_m, L_m;
    interaction = false, rho_grid = collect(-0.85:0.05:0.85), n_boot = 100, rng = Xoshiro(44),
)
```

    CausalMediationResult(method=:linear, NDE=1.2689, NIE=1.9046, TE=3.1735, prop_med=0.6)

![](02_pearl_docalculus_counterfactuals_and_bounds_files/figure-commonmark/cell-10-output-1.png)

In our linear-Gaussian estuary SCM, observing
$(\text{Nutrient}=2.0, \text{Algae}=1.8, \text{Hypoxia}=8.5)$ abducts
the exact unobserved site anomalies and predicts that eliminating
nutrient loading ($\mathrm{do}(\text{Nutrient} = 0)$) would have reduced
hypoxia to 2.5 (exact posterior variance 0.0). For causal attribution,
Tian–Pearl bounds yield probability of necessity
$\text{PN} \in [0.75, 1.00]$ (exact rational \[3//4, 1//1\]) without
monotonicity, collapsing to exact point identification
$\text{PN} = 0.75$ (3//4) under monotonicity.

Continue to [Vignette
3](03_quasi_experiments_confounding_and_trial_voi.md)
for conservation econometrics (BACI/MBACI, Callaway–Sant’Anna staggered
DiD, synthetic control), confounding sensitivity analysis, and
Value-of-Information comparison of ecological study designs.

## References

```@raw html
<div id="refs" class="references csl-bib-body hanging-indent">
```

```@raw html
<div id="ref-BalkePearl1997" class="csl-entry">
```

Balke, Alexander, and Judea Pearl. 1997. “Bounds on Treatment Effects
from Studies with Imperfect Compliance.” *Journal of the American
Statistical Association* 92 (439): 1171–76.

```@raw html
</div>
```

```@raw html
<div id="ref-BareinboimPearl2013" class="csl-entry">
```

Bareinboim, Elias, and Judea Pearl. 2013. “A General Algorithm for
Deciding Transportability of Experimental Results.” *Journal of Causal
Inference* 1 (1): 107–34.

```@raw html
</div>
```

```@raw html
<div id="ref-HernanRobins2026" class="csl-entry">
```

Hernán, Miguel A., and James M. Robins. 2026. *Causal Inference: What
If*. Chapman & Hall/CRC.

```@raw html
</div>
```

```@raw html
<div id="ref-ImaiKeeleYamamoto2010" class="csl-entry">
```

Imai, Kosuke, Luke Keele, and Teppei Yamamoto. 2010. “Identification,
Inference and Sensitivity Analysis for Causal Mediation Effects.”
*Statistical Science* 25 (1): 51–71.

```@raw html
</div>
```

```@raw html
<div id="ref-Pearl2009" class="csl-entry">
```

Pearl, Judea. 2009. *Causality: Models, Reasoning, and Inference*. 2nd
ed. Cambridge University Press.

```@raw html
</div>
```

```@raw html
<div id="ref-Perkovic2018" class="csl-entry">
```

Perković, Emilija, Johannes Textor, Markus Kalisch, and Marloes H.
Maathuis. 2018. “Complete Graphical Characterization and Construction of
Adjustment Sets in Markov Equivalence Classes of Ancestral Graphs.”
*Journal of Machine Learning Research* 18 (220): 1–62.

```@raw html
</div>
```

```@raw html
<div id="ref-ShpitserPearl2006" class="csl-entry">
```

Shpitser, Ilya, and Judea Pearl. 2006. “Identification of Joint
Interventional Distributions in Recursive Semi-Markovian Causal Models.”
*Proceedings of the 21st National Conference on Artificial Intelligence
(AAAI)*, 1219–26.

```@raw html
</div>
```

```@raw html
<div id="ref-TianPearl2000" class="csl-entry">
```

Tian, Jin, and Judea Pearl. 2000. “Probabilities of Causation: Bounds
and Identification.” *Annals of Mathematics and Artificial Intelligence*
28: 287–313.

```@raw html
</div>
```

```@raw html
</div>
```
