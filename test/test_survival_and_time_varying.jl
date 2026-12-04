using Test
using EcologicalCausalInference
using Random
using Statistics
using Tables

@testset "Modules 3 & 4: Causal Survival, Target Trials & Time-Varying g-Methods" begin
    @testset "Causal Survival IPW & g-Formula (What If Ch. 17)" begin
        rng = Xoshiro(303)
        n = 800
        L = randn(rng, n, 2)
        p_a = 1.0 ./ (1.0 .+ exp.(-(0.7 .* L[:, 1] .- 0.5 .* L[:, 2])))
        A = Float64.(rand(rng, n) .< p_a)

        # True protective treatment reduces discrete hazard at every period
        T_max = 15
        surv_t = fill(T_max, n)
        ev = zeros(Float64, n)
        for i in 1:n
            for t in 1:T_max
                h = 1.0 / (1.0 + exp(-(-3.2 - 0.8 * A[i] + 0.7 * L[i, 1] + 0.05 * t)))
                if rand(rng) < h
                    surv_t[i] = t
                    ev[i] = 1.0
                    break
                end
            end
        end

        s_ipw = fit_causal_survival_ipw(surv_t, ev, A, L; max_time = T_max, method = :pooled_logistic)
        @test Tables.istable(s_ipw)
        @test length(s_ipw) == T_max
        @test all(t -> 0.0 < s_ipw.surv_treated[t] <= 1.0, 1:T_max)
        @test issorted(s_ipw.surv_treated; rev = true)
        @test issorted(s_ipw.surv_control; rev = true)
        @test last(s_ipw.survival_diff) > 0.05 # treatment improves survival
        @test s_ipw.rmst_diff > 0.3

        s_km = fit_causal_survival_ipw(surv_t, ev, A, L; max_time = T_max, method = :kaplan_meier)
        @test abs(last(s_km.survival_diff) - last(s_ipw.survival_diff)) < 0.08

        # Exact unweighted KM analytical identity on tiny deterministic cohort
        t_tiny = [1, 2, 3, 4, 1, 2, 3, 4]
        e_tiny = [1, 0, 1, 0, 1, 1, 0, 0]
        a_tiny = [1, 1, 1, 1, 0, 0, 0, 0]
        km_exact = fit_causal_survival_ipw(t_tiny, e_tiny, a_tiny; method = :kaplan_meier)
        # Arm 1: t=1: 3/4; t=2: 3/4 (cens); t=3: (3/4)*(1/2)=3/8; t=4: 3/8
        @test isapprox(km_exact.surv_treated, [0.75, 0.75, 0.375, 0.375]; atol = 1.0e-12)
        # Arm 0: t=1: 3/4; t=2: (3/4)*(2/3)=1/2; t=3,4: 1/2
        @test isapprox(km_exact.surv_control, [0.75, 0.5, 0.5, 0.5]; atol = 1.0e-12)

        s_gf = fit_causal_survival_gformula(surv_t, ev, A, L; max_time = T_max, n_boot = 15, rng = Xoshiro(31))
        @test last(s_gf.survival_diff) > 0.05
        @test abs(last(s_gf.survival_diff) - last(s_ipw.survival_diff)) < 0.05
        @test s_gf.diff_se !== nothing
    end

    @testset "Target Trial Emulation & Clone-Censor-Weight (What If Ch. 22)" begin
        rng = Xoshiro(404)
        N = 400
        T = 10
        Lb = randn(rng, N, 2)
        A_panel = zeros(Float64, N, T)
        Y_panel = zeros(Float64, N, T)
        for i in 1:N
            initiated = false
            for t in 1:T
                if !initiated && rand(rng) < (1.0 / (1.0 + exp(-(-1.4 + 0.5 * Lb[i, 1]))))
                    initiated = true
                end
                A_panel[i, t] = initiated ? 1.0 : 0.0
                haz = 1.0 / (1.0 + exp(-(-2.6 - 0.9 * A_panel[i, t] + 0.6 * Lb[i, 1])))
                if rand(rng) < haz
                    Y_panel[i, t] = 1.0
                    break
                end
            end
        end

        spec_itt = TargetTrialSpec(; name = :reef_itt, time_zero = 1, grace_period = 0, horizon = 8, estimand = :itt)
        res_itt = emulate_target_trial(spec_itt, A_panel, Y_panel, Lb)
        @test res_itt.n_eligible == N
        @test res_itt.n_clones == N

        spec_ccw = TargetTrialSpec(;
            name = :reef_ccw, time_zero = 1, grace_period = 2, horizon = 8,
            estimand = :clone_censor_weight, sustained = true
        )
        res_ccw = emulate_target_trial(spec_ccw, A_panel, Y_panel, Lb)
        @test res_ccw.n_clones == 2 * res_ccw.n_eligible
        @test res_ccw.n_artificial_censorings > 0
        @test last(res_ccw.survival.survival_diff) > 0.0 # treatment reduces event risk

        spec_pp = TargetTrialSpec(;
            name = :reef_pp, time_zero = 1, grace_period = 0, horizon = 8,
            estimand = :per_protocol, sustained = true
        )
        res_pp = emulate_target_trial(spec_pp, A_panel, Y_panel, Lb)
        @test res_pp.n_eligible == N
    end

    @testset "Time-Varying Treatments with Treatment-Confounder Feedback (What If Ch. 19-21)" begin
        # Classic Robins feedback DGP: L1 -> A1 -> L2 -> A2 -> Y, L1 -> L2, L1 -> Y, L2 -> Y, A1 -> Y
        # True linear structural equations:
        #   L1 ~ N(0, 1)
        #   A1 ~ Bern(sigmoid(0.6 * L1))
        #   L2 = 0.5 * L1 + 1.0 * A1 + N(0, 0.7)    (treatment A1 shifts time-varying confounder L2!)
        #   A2 ~ Bern(sigmoid(0.8 * L2 + 0.4 * A1))
        #   Y  = 1.0 + 1.5 * A1 + 2.0 * A2 + 1.0 * L1 + 1.2 * L2 + N(0, 0.8)
        # True marginal counterfactual means:
        #   E[Y^{1,1}] = 1 + 1.5 + 2.0 + 1.2*(1.0) = 5.7
        #   E[Y^{0,0}] = 1.0
        #   True always_treat vs never_treat = 4.7!
        #   True SNMM blips: psi2 = 2.0, psi1 = 1.5 + 1.2 * 1.0 = 2.7 (total = 4.7!)
        #   (Naive regression conditioning on L2 misses the indirect 1.2*1.0 = 1.2 pathway through L2!)
        rng = Xoshiro(505)
        N = 3000
        L1 = randn(rng, N, 1)
        A1 = Float64.(rand(rng, N) .< (1.0 ./ (1.0 .+ exp.(-(0.6 .* L1[:, 1])))))
        L2 = reshape(0.5 .* L1[:, 1] .+ 1.0 .* A1 .+ 0.7 .* randn(rng, N), N, 1)
        A2 = Float64.(rand(rng, N) .< (1.0 ./ (1.0 .+ exp.(-(0.8 .* L2[:, 1] .+ 0.4 .* A1)))))
        Y = 1.0 .+ 1.5 .* A1 .+ 2.0 .* A2 .+ 1.0 .* L1[:, 1] .+ 1.2 .* L2[:, 1] .+ 0.8 .* randn(rng, N)
        data = LongitudinalData(hcat(A1, A2), [L1, L2], Y)

        # 1. Longitudinal IPW MSM
        lipw = fit_longitudinal_ipw(data; msm_type = :additive)
        @test abs(lipw.ate_always_vs_never - 4.7) < 0.35
        @test abs(lipw.coefficients[2] - 2.7) < 0.3
        @test abs(lipw.coefficients[3] - 2.0) < 0.25

        lipw_cum = fit_longitudinal_ipw(data; msm_type = :cumulative)
        @test abs(lipw_cum.ate_always_vs_never - 4.7) < 0.35

        # 2. Longitudinal MC parametric g-formula (static & dynamic!)
        lgf = fit_longitudinal_gformula(data; n_mc = 4000, rng = Xoshiro(51))
        @test abs(lgf.contrast - 4.7) < 0.25
        @test abs(lgf.e_treated - 5.7) < 0.2
        @test abs(lgf.e_control - 1.0) < 0.2

        # Dynamic state-dependent regime: treat at stage k iff current L_k > 0
        dyn_regime(k, lh, ah) = lh[k][1] > 0.0 ? 1.0 : 0.0
        lgf_dyn = fit_longitudinal_gformula(
            data; regime_treated = dyn_regime, regime_control = :never_treat,
            n_mc = 3000, rng = Xoshiro(52)
        )
        @test lgf_dyn.e_treated > lgf_dyn.e_control + 1.5
        @test lgf_dyn.e_treated < 5.7

        # 3. Bang-Robins Doubly Robust ICE g-formula (static & dynamic!)
        ice_dr = fit_ice_gformula(data; doubly_robust = true)
        @test abs(ice_dr.contrast - 4.7) < 0.3
        @test ice_dr.ci_lower < 4.7 < ice_dr.ci_upper
        @test ice_dr.eif_contrast !== nothing

        ice_dyn = fit_ice_gformula(
            data; regime_treated = dyn_regime, regime_control = :never_treat, doubly_robust = true
        )
        @test abs(ice_dyn.contrast - lgf_dyn.contrast) < 0.4

        # 4. Backward sequential blip g-estimation of time-varying SNMM
        lgest = fit_longitudinal_gestimation(data)
        @test abs(lgest.psi[1] - 2.7) < 0.2
        @test abs(lgest.psi[2] - 2.0) < 0.15
        @test abs(lgest.cumulative_effect - 4.7) < 0.25
        @test lgest.cumulative_ci[1] < 4.7 < lgest.cumulative_ci[2]
    end
end
