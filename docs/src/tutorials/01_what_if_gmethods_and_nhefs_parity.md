# Causal Inference: What If — g-Methods, Survival, Target Trials, and Longitudinal Feedback
Simon Frost

- [1. Point-treatment g-methods on a confounded restoration
  cohort](#1-point-treatment-g-methods-on-a-confounded-restoration-cohort)
- [2. Covariate balance Love plot and estimator forest
  plot](#2-covariate-balance-love-plot-and-estimator-forest-plot)
- [3. Causal survival curves and target trial
  emulation](#3-causal-survival-curves-and-target-trial-emulation)
- [4. Time-varying treatments under treatment–confounder
  feedback](#4-time-varying-treatments-under-treatmentconfounder-feedback)
- [References](#references)

This vignette walks through Parts I–III of Hernán & Robins (2026)
*Causal Inference: What If* using `EcologicalCausalInference.jl`:
point-treatment g-methods (IPW marginal structural models, parametric
g-formula standardisation, structural nested mean model g-estimation,
propensity balance and matching, doubly robust AIPW with cross-fitting,
and TMLE), causal survival curves and target trial emulation with
clone–censor–weight, and time-varying treatments under
treatment–confounder feedback.

All estimators in this vignette are verified live against the official
*What If* NHEFS R and Python scripts
(`validation/parity_whatif_pearl_r_py.jl`), reproducing Programs
12.2–12.7, 13.3, 14.3, 15.2, 16.2, 16.5, 17.1, 17.3, and 17.4 to
`< 1e-5` against CRAN R `geepack`, `sandwich`, `AER`, `survival`, and
Python `statsmodels`.

## 1. Point-treatment g-methods on a confounded restoration cohort

Consider an observational study of $N = 2{,}500$ coastal wetland sites
receiving an active hydrological restoration treatment
($A \in \{0, 1\}$), confounded by baseline salinity stress ($L_1$),
tidal exposure ($L_2$), and initial sediment organic carbon ($L_3$). The
true marginal average treatment effect on five-year saltmarsh biomass
gain ($Y$, kg m$^{-2}$) is $\text{ATE} = 2.50$, including modest effect
modification across tidal exposure ($+0.60 \cdot (L_2 - \bar{L}_2)$).

``` julia
rng = Xoshiro(202601)
n = 2500
L1 = randn(rng, n)
L2 = Float64.(rand(rng, n) .< 0.45)
L3 = randn(rng, n)
L = hcat(L1, L2, L3)

p_true = 1.0 ./ (1.0 .+ exp.(-(0.15 .+ 0.85 .* L1 .- 0.70 .* L2 .+ 0.55 .* L3)))
A = Float64.(rand(rng, n) .< p_true)
Y = 1.2 .+ 2.5 .* A .+ 1.3 .* L1 .+ 0.8 .* L2 .- 0.9 .* L3 .+
    0.6 .* A .* (L2 .- mean(L2)) .+ 0.8 .* randn(rng, n)

naive_diff = mean(Y[A .== 1.0]) - mean(Y[A .== 0.0])

# g-Methods & Doubly Robust Estimators (What If Ch. 12-15, 18.4)
ipw_un = fit_ipw_msm(A, Y, L; stabilized = false)
ipw_st = fit_ipw_msm(A, Y, L; stabilized = true)
gf     = fit_gformula(A, Y, L; interaction_cols = [2], n_boot = 120, rng = Xoshiro(11))
gest   = fit_gestimation(A, Y, L)
m_ps   = match_units(A, L; method = :propensity, caliper = 0.05, replace = true)
att_m  = estimate_matched_effect(m_ps, Y)
aipw   = fit_aipw(A, Y, L; estimand = :ate, cross_fit_folds = 5, rng = Xoshiro(12))
tmle   = fit_tmle(A, Y, L; cross_fit_folds = 5, rng = Xoshiro(13))
```

    TMLEResult(family=:gaussian, folds=5, ate=2.4603, se=0.0408, |mean(EIC)|=4.6e-16)

| Estimator | Estimate | SE | 95% CI Lower | 95% CI Upper | Diagnostic |
|:---|---:|---:|---:|---:|---:|
| Naive unadjusted difference | 2.983 | NaN | NaN | NaN | Confounded |
| IPW MSM (unstabilised) | 2.463 | 0.09 | 2.287 | 2.638 | ESS = 1706 |
| IPW MSM (stabilised SW) | 2.463 | 0.09 | 2.287 | 2.638 | mean(SW) = 1.004 |
| Parametric g-formula | 2.459 | 0.036 | 2.388 | 2.53 | 120 bootstraps |
| SNMM g-estimation (1-param) | 2.462 | 0.037 | 2.391 | 2.534 | Score CI = \[2.25, 2.67\] |
| Propensity matching (ATT) | 2.489 | 0.071 | 2.35 | 2.629 | 1193 matched |
| AIPW (5-fold cross-fit) | 2.455 | 0.042 | 2.373 | 2.538 | Doubly robust |
| TMLE (5-fold cross-fit) | 2.46 | 0.041 | 2.38 | 2.54 | \|mean(EIC)\| = 4.6e-16 |

Notice how all seven causal estimators recover the true
$\text{ATE} = 2.50$ within tight 95% confidence intervals while the
naive unadjusted difference is severely upwardly biased by salinity and
sediment confounding. Moreover, `fit_tmle` solves the efficient
influence curve equation $|\frac{1}{n}\sum_i D^*_i| \approx 0$
automatically.

## 2. Covariate balance Love plot and estimator forest plot

Checking covariate balance before and after inverse probability
weighting via `balance_table` confirms that stabilised weights reduce
every standardised mean difference (SMD) well below the conventional
$0.10$ threshold.

``` julia
cov_names = [:salinity, :tidal_exposure, :sediment_carbon]
bal_raw = balance_table(A, L; covariate_names = cov_names)
bal_ipw = balance_table(A, L; weights = ipw_st.weights, covariate_names = cov_names)
```

    BalanceTable(3 covariates, weighted=true, max|SMD|=0.0371)

![](01_what_if_gmethods_and_nhefs_parity_files/figure-commonmark/cell-6-output-1.png)

## 3. Causal survival curves and target trial emulation

Following *What If* Chapters 17 and 22 (Hernán and Robins 2026), we
compare IP-weighted pooled-logistic survival curves
(`fit_causal_survival_ipw`) with the discrete-time parametric g-formula
(`fit_causal_survival_gformula`), and emulate a target trial with a
2-season initiation grace period using **clone–censor–weight**
(`emulate_target_trial`).

``` julia
rng_s = Xoshiro(202602)
N_s = 700
T_s = 12
Ls = randn(rng_s, N_s, 2)
As = Float64.(rand(rng_s, N_s) .< (1.0 ./ (1.0 .+ exp.(-(0.7 .* Ls[:, 1] .- 0.5 .* Ls[:, 2])))))
surv_time = fill(T_s, N_s)
event_ind = zeros(Float64, N_s)
for i in 1:N_s
    for t in 1:T_s
        haz = 1.0 / (1.0 + exp(-(-3.1 - 0.85 * As[i] + 0.75 * Ls[i, 1] + 0.05 * t)))
        if rand(rng_s) < haz
            surv_time[i] = t
            event_ind[i] = 1.0
            break
        end
    end
end

s_ipw = fit_causal_survival_ipw(surv_time, event_ind, As, Ls; max_time = T_s)
s_gf  = fit_causal_survival_gformula(surv_time, event_ind, As, Ls; max_time = T_s)

# Target trial panel with grace period = 2 seasons
A_pan = zeros(Float64, N_s, T_s)
Y_pan = zeros(Float64, N_s, T_s)
for i in 1:N_s
    init = false
    for t in 1:T_s
        if !init && rand(rng_s) < (1.0 / (1.0 + exp(-(-1.3 + 0.5 * Ls[i, 1]))))
            init = true
        end
        A_pan[i, t] = init ? 1.0 : 0.0
        if rand(rng_s) < (1.0 / (1.0 + exp(-(-2.6 - 0.9 * A_pan[i, t] + 0.6 * Ls[i, 1]))))
            Y_pan[i, t] = 1.0
            break
        end
    end
end
trial_spec = TargetTrialSpec(;
    name = :coral_nursery_trial, time_zero = 1, grace_period = 2,
    horizon = 10, estimand = :clone_censor_weight, sustained = true,
)
trial_res = emulate_target_trial(trial_spec, A_pan, Y_pan, Ls)
```

    TargetTrialResult(:coral_nursery_trial, estimand=:clone_censor_weight, eligible=700/700, clones=1400, risk_diff(T)=-0.062)

![](01_what_if_gmethods_and_nhefs_parity_files/figure-commonmark/cell-8-output-1.png)

## 4. Time-varying treatments under treatment–confounder feedback

In longitudinal conservation management
($L_1 \to A_1 \to L_2 \to A_2 \to Y$), earlier management ($A_1$)
improves intermediate habitat state ($L_2$), which in turn guides
subsequent intervention ($A_2$) and directly raises final biodiversity
($Y$). Standard regression conditioning on $L_2$ suffers from
overadjustment and collider stratification bias; g-methods (Part III of
*What If*, Ch. 19–21) recover the exact causal contrast for both static
(`always_treat` vs `never_treat`, true contrast $4.70$) and
state-dependent **dynamic regimes** (Bang and Robins 2005).

``` julia
rng_tv = Xoshiro(202603)
N_tv = 2500
L1_tv = randn(rng_tv, N_tv, 1)
A1_tv = Float64.(rand(rng_tv, N_tv) .< (1.0 ./ (1.0 .+ exp.(-(0.6 .* L1_tv[:, 1])))))
L2_tv = reshape(0.5 .* L1_tv[:, 1] .+ 1.0 .* A1_tv .+ 0.7 .* randn(rng_tv, N_tv), N_tv, 1)
A2_tv = Float64.(rand(rng_tv, N_tv) .< (1.0 ./ (1.0 .+ exp.(-(0.8 .* L2_tv[:, 1] .+ 0.4 .* A1_tv)))))
Y_tv  = 1.0 .+ 1.5 .* A1_tv .+ 2.0 .* A2_tv .+ 1.0 .* L1_tv[:, 1] .+ 1.2 .* L2_tv[:, 1] .+ 0.8 .* randn(rng_tv, N_tv)

ldata = LongitudinalData(hcat(A1_tv, A2_tv), [L1_tv, L2_tv], Y_tv)

lipw  = fit_longitudinal_ipw(ldata; msm_type = :additive)
lgf   = fit_longitudinal_gformula(ldata; n_mc = 4000, rng = Xoshiro(61))
ice   = fit_ice_gformula(ldata; doubly_robust = true)
lgest = fit_longitudinal_gestimation(ldata)

# Dynamic adaptive regime: intervene at stage k iff current habitat indicator L_k > 0
dyn_rule(k, lh, ah) = lh[k][1] > 0.0 ? 1.0 : 0.0
ice_dyn = fit_ice_gformula(ldata; regime_treated = dyn_rule, regime_control = :never_treat, doubly_robust = true)
```

    LongitudinalGFormulaResult(method=:ice_dr_gformula, E[g1]=3.6488, E[g0]=1.0659, contrast=2.583, se=0.0667)

| Longitudinal g-Method | Regime Contrast | Estimate | SE | True Value |
|:---|---:|---:|---:|---:|
| Longitudinal IPW MSM | Always vs Never | 4.7 | 0.122 | 4.7 |
| MC Parametric g-Formula | Always vs Never | 4.716 | NaN | 4.7 |
| Bang–Robins DR ICE g-Formula | Always vs Never | 4.679 | 0.057 | 4.7 |
| Sequential Blip g-Estimation | psi1 + psi2 | 4.716 | 0.054 | 4.7 |
| Bang–Robins DR ICE (Dynamic) | Treat iff L_k \> 0 vs Never | 2.583 | 0.067 | Dynamic |

Continue to [Vignette
2](02_pearl_docalculus_counterfactuals_and_bounds.md)
for Pearl’s graphical causal models, SWIGs, Shpitser–Pearl complete
identification, exact rational Balke–Pearl bounds, structural
counterfactuals, and mediation analysis.

## References

```@raw html
<div id="refs" class="references csl-bib-body hanging-indent">
```

```@raw html
<div id="ref-BangRobins2005" class="csl-entry">
```

Bang, Heejung, and James M. Robins. 2005. “Doubly Robust Estimation in
Missing Data and Causal Inference Models.” *Biometrics* 61 (4): 962–73.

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
</div>
```
