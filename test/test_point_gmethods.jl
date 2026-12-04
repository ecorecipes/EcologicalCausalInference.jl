using Test
using EcologicalCausalInference
using Random
using Statistics
using Tables

@testset "Module 2: Point-Treatment g-Methods, Matching & Doubly Robust Estimators" begin
    # Synthetic confounded ecological dataset with known true ATE = 2.5
    rng = Xoshiro(2026)
    n = 3000
    L1 = randn(rng, n)
    L2 = Float64.(rand(rng, n) .< 0.45)
    L = hcat(L1, L2)
    p_true = 1.0 ./ (1.0 .+ exp.(-(0.2 .+ 0.9 .* L1 .- 0.7 .* L2)))
    A = Float64.(rand(rng, n) .< p_true)
    # True ATE = 2.5 (with effect modification 0.6 * (L2 - mean(L2)) so marginal ATE = 2.5)
    Y = 1.0 .+ 2.5 .* A .+ 1.4 .* L1 .+ 0.8 .* L2 .+ 0.6 .* A .* (L2 .- mean(L2)) .+ 0.7 .* randn(rng, n)

    @testset "IPW MSMs (unstabilised, stabilised, modifiers, continuous, censoring)" begin
        ipw_un = fit_ipw_msm(A, Y, L; stabilized = false)
        ipw_st = fit_ipw_msm(A, Y, L; stabilized = true)
        @test isapprox(ipw_un.ate, ipw_st.ate; atol = 1.0e-10)
        @test isapprox(ipw_un.ate_se, ipw_st.ate_se; atol = 1.0e-10)
        @test abs(ipw_st.ate - 2.5) < 0.25
        @test ipw_st.ate_ci[1] < 2.5 < ipw_st.ate_ci[2]
        @test abs(ipw_st.diagnostics.mean_weight - 1.0) < 0.05
        @test ipw_st.diagnostics.ess > 500.0

        # Effect modification MSM (What If Program 12.6)
        ipw_em = fit_ipw_msm(A, Y, L; modifiers = L2, modifier_names = [:habitat])
        @test length(ipw_em.coefficients) == 4
        @test ipw_em.coef_names == [:intercept, :treatment, :habitat, :treatment_x_habitat]
        @test ipw_em.ci_lower[4] < 0.6 < ipw_em.ci_upper[4]

        # Truncation & bootstrap SE
        ipw_tr = fit_ipw_msm(A, Y, L; truncate = (0.02, 0.98), n_boot = 40, rng = Xoshiro(7))
        @test ipw_tr.diagnostics.n_truncated > 0
        @test ipw_tr.boot_se !== nothing
        @test ipw_tr.boot_se[2] > 0.0

        # Binary outcome logistic MSM (What If Program 12.5)
        Y_bin = Float64.(rand(rng, n) .< (1.0 ./ (1.0 .+ exp.(-(-0.5 .+ 1.0 .* A .+ 0.8 .* L1)))))
        ipw_bin = fit_ipw_msm(A, Y_bin, L; outcome_family = :binomial)
        @test ipw_bin.outcome_family === :binomial
        @test ipw_bin.ate > 0.4

        # Continuous dose-response MSM (What If Program 12.4)
        A_cont = 0.6 .* L1 .- 0.4 .* L2 .+ randn(rng, n)
        Y_cont = 2.0 .+ 1.5 .* A_cont .- 0.25 .* (A_cont .^ 2) .+ 1.2 .* L1 .+ 0.5 .* randn(rng, n)
        ipw_c = fit_ipw_msm(A_cont, Y_cont, L; treatment_type = :continuous, degree = 2)
        @test abs(ipw_c.coefficients[2] - 1.5) < 0.25
        @test abs(ipw_c.coefficients[3] - (-0.25)) < 0.15

        # Censoring / IPCW weights (What If Program 12.7)
        C = Float64.(rand(rng, n) .< (1.0 ./ (1.0 .+ exp.(-(-1.8 .+ 0.6 .* L1 .+ 0.4 .* A)))))
        Y_cens = Any[C[i] == 1.0 ? missing : Y[i] for i in 1:n]
        ipw_ipcw = fit_ipw_msm(A, Y_cens, L; censored = C)
        @test ipw_ipcw.censoring_weights !== nothing
        @test abs(ipw_ipcw.ate - 2.5) < 0.35
    end

    @testset "Parametric g-Formula (Standardization, What If Ch. 13)" begin
        gf = fit_gformula(A, Y, L; interaction_cols = [2], n_boot = 50, rng = Xoshiro(9))
        @test abs(gf.ate - 2.5) < 0.2
        @test gf.ci_lower < 2.5 < gf.ci_upper
        @test gf.se > 0.0

        # Binary outcome g-formula returns RR and OR
        Y_bin = Float64.(rand(rng, n) .< (1.0 ./ (1.0 .+ exp.(-(-0.8 .+ 1.1 .* A .+ 0.7 .* L1)))))
        gf_b = fit_gformula(A, Y_bin, L; outcome_family = :binomial, n_boot = 20, rng = Xoshiro(10))
        @test gf_b.risk_ratio !== nothing && gf_b.risk_ratio > 1.2
        @test gf_b.odds_ratio !== nothing && gf_b.odds_ratio > 1.4
    end

    @testset "G-Estimation of SNMMs (What If Ch. 14)" begin
        gest1 = fit_gestimation(A, Y, L)
        @test abs(gest1.psi[1] - 2.5) < 0.25
        @test gest1.score_ci !== nothing
        @test gest1.score_ci[1] < gest1.psi[1] < gest1.score_ci[2]
        @test gest1.ci_lower[1] < 2.5 < gest1.ci_upper[1]

        gest2 = fit_gestimation(A, Y, L; modifiers = L2, modifier_names = [:L2])
        @test length(gest2.psi) == 2
        @test abs(gest2.psi[2] - 0.6) < 0.4
    end

    @testset "Propensity Scores, Covariate Balance & Matching (What If Ch. 15)" begin
        pf = estimate_propensity(A, L)
        @test pf.converged
        @test pf.c_statistic > 0.65

        bal_pre = balance_table(A, L; covariate_names = [:elev, :habitat])
        @test Tables.istable(bal_pre)
        @test length(bal_pre) == 2
        @test bal_pre.max_abs_smd > 0.3

        ipw = fit_ipw_msm(A, Y, L)
        bal_ipw = balance_table(A, L; weights = ipw.weights, covariate_names = [:elev, :habitat])
        @test bal_ipw.max_abs_smd < 0.1

        m_ps = match_units(A, L; method = :propensity, caliper = 0.05, replace = true)
        @test length(m_ps.matched_treated) > 200
        eff_ps = estimate_matched_effect(m_ps, Y)
        @test abs(eff_ps.att - 2.5) < 0.4

        m_mah = match_units(A, L; method = :mahalanobis, replace = true, ratio = 2)
        @test length(m_mah.pairs) == 2 * length(m_mah.matched_treated)
        eff_mah = estimate_matched_effect(m_mah, Y)
        @test abs(eff_mah.att - 2.5) < 0.4
    end

    @testset "Doubly Robust AIPW (with Cross-Fitting) & TMLE (What If Ch. 18.4)" begin
        aipw = fit_aipw(A, Y, L; estimand = :ate, cross_fit_folds = 1)
        @test abs(aipw.estimate - 2.5) < 0.2
        @test aipw.ci_lower < 2.5 < aipw.ci_upper

        aipw_cf = fit_aipw(A, Y, L; estimand = :ate, cross_fit_folds = 5, rng = Xoshiro(11))
        @test abs(aipw_cf.estimate - 2.5) < 0.25

        aipw_att = fit_aipw(A, Y, L; estimand = :att)
        @test abs(aipw_att.estimate - 2.5) < 0.3

        tmle = fit_tmle(A, Y, L; cross_fit_folds = 1)
        @test abs(tmle.ate - 2.5) < 0.25
        @test abs(tmle.mean_eic) < 1.0e-6 # solves efficient influence curve equation!
        @test tmle.ci_lower < 2.5 < tmle.ci_upper

        tmle_cf = fit_tmle(A, Y, L; cross_fit_folds = 5, rng = Xoshiro(12))
        @test abs(tmle_cf.ate - 2.5) < 0.3
        @test abs(tmle_cf.mean_eic) < 1.0e-6

        # Double robustness check: nonlinear outcome with correct linear propensity
        Y_nl = 1.0 .+ 2.0 .* A .+ 1.2 .* (L1 .^ 2) .- 0.5 .* L2 .+ 0.5 .* randn(rng, n)
        aipw_dr = fit_aipw(A, Y_nl, L)
        tmle_dr = fit_tmle(A, Y_nl, L)
        @test aipw_dr.ci_lower < 2.0 < aipw_dr.ci_upper
        @test tmle_dr.ci_lower < 2.0 < tmle_dr.ci_upper
    end
end
