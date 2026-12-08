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

    @testset "Phase 3: Rao-Blackwellized Longitudinal g-Formula Exactness, Collapse & CRN" begin
        # Helper: independent brute-force full-tree enumeration over all binary L_2..L_K
        function brute_force_binary_tree(data::LongitudinalData, outcome_family::Symbol, regime)
            cov_models, y_beta = EcologicalCausalInference._fit_mc_gformula_models(data, outcome_family)
            N, K = data.n, data.stages
            sig(x) = x >= 0.0 ? inv(1.0 + exp(-x)) : (ex = exp(x); ex / (1.0 + ex))

            function rec(k::Int, l_hist::Vector{Vector{Float64}}, a_hist::Vector{Float64})::Float64
                if k > K
                    x_y = Float64[1.0]
                    for s in 1:K
                        append!(x_y, l_hist[s])
                    end
                    append!(x_y, a_hist)
                    lp = sum(x_y .* y_beta)
                    return outcome_family === :binomial ? sig(lp) : lp
                end
                x_prev = Float64[1.0]
                for s in 1:(k - 1)
                    append!(x_prev, l_hist[s])
                end
                append!(x_prev, a_hist)
                cm = cov_models[k - 1]
                pk = length(cm.is_binary)
                @assert all(cm.is_binary)
                ps = Float64[sig(sum(x_prev .* cm.betas[j])) for j in 1:pk]
                total = 0.0
                for mask in 0:((1 << pk) - 1)
                    lk = Float64[((mask >> (j - 1)) & 1) == 1 ? 1.0 : 0.0 for j in 1:pk]
                    prob = 1.0
                    for j in 1:pk
                        prob *= lk[j] == 1.0 ? ps[j] : (1.0 - ps[j])
                    end
                    prob == 0.0 && continue
                    lh_next = vcat(l_hist, [lk])
                    ak = EcologicalCausalInference._eval_regime(regime, k, lh_next, a_hist)
                    total += prob * rec(k + 1, lh_next, vcat(a_hist, Float64[ak]))
                end
                return total
            end

            acc = 0.0
            for i0 in 1:N
                l1 = collect(Float64, data.L[1][i0, :])
                a1 = EcologicalCausalInference._eval_regime(regime, 1, Vector{Float64}[l1], Float64[])
                acc += rec(2, Vector{Float64}[l1], Float64[a1])
            end
            return acc / N
        end

        # 1. Exact agreement (< 1e-12) between fit_longitudinal_gformula and fit_ice_gformula
        #    on K=2 linear-Gaussian static-regime fixture with treatment-confounder feedback
        #    and nonzero stage-2 noise sigma_2 > 0 (independent of n_mc and rng!)
        rows_k2 = NTuple{5, Float64}[]
        for l1 in (-1.5, -0.5, 0.5, 1.5)
            for a1 in (0.0, 1.0)
                n_a1 = (l1 > 0.0) == (a1 == 1.0) ? 2 : 1
                for _ in 1:n_a1
                    for e2 in (-0.8, 0.8)
                        l2 = 0.3 + 0.6 * l1 + 1.1 * a1 + e2
                        for a2 in (0.0, 1.0)
                            n_a2 = (e2 > 0.0) == (a2 == 1.0) ? 2 : 1
                            for _ in 1:n_a2
                                y = 1.2 + 0.9 * l1 + 1.4 * l2 + 1.5 * a1 + 2.1 * a2
                                push!(rows_k2, (l1, a1, l2, a2, y))
                            end
                        end
                    end
                end
            end
        end
        n2 = length(rows_k2)
        L1_2 = reshape(Float64[r[1] for r in rows_k2], n2, 1)
        A_2 = hcat(Float64[r[2] for r in rows_k2], Float64[r[4] for r in rows_k2])
        L2_2 = reshape(Float64[r[3] for r in rows_k2], n2, 1)
        Y_2 = Float64[r[5] for r in rows_k2]
        d_k2 = LongitudinalData(A_2, [L1_2, L2_2], Y_2)

        gf2_a = fit_longitudinal_gformula(d_k2; n_mc = 10, rng = Xoshiro(1))
        gf2_b = fit_longitudinal_gformula(d_k2; n_mc = 5000, rng = Xoshiro(999))
        ice2_nodr = fit_ice_gformula(d_k2; doubly_robust = false)
        ice2_dr = fit_ice_gformula(d_k2; doubly_robust = true)
        @test gf2_a.e_treated == gf2_b.e_treated
        @test gf2_a.e_control == gf2_b.e_control
        @test gf2_a.contrast == gf2_b.contrast
        @test isapprox(gf2_a.e_treated, ice2_nodr.e_treated; atol = 1.0e-12)
        @test isapprox(gf2_a.e_control, ice2_nodr.e_control; atol = 1.0e-12)
        @test isapprox(gf2_a.contrast, ice2_nodr.contrast; atol = 1.0e-12)
        @test isapprox(gf2_a.contrast, ice2_dr.contrast; atol = 1.0e-12)

        # Static vector regimes [1, 0] vs [0, 1] on K=2
        gf2_vec = fit_longitudinal_gformula(
            d_k2; regime_treated = [1, 0], regime_control = [0, 1], n_mc = 25, rng = Xoshiro(7)
        )
        ice2_vec = fit_ice_gformula(
            d_k2; regime_treated = [1, 0], regime_control = [0, 1], doubly_robust = false
        )
        @test isapprox(gf2_vec.e_treated, ice2_vec.e_treated; atol = 1.0e-12)
        @test isapprox(gf2_vec.e_control, ice2_vec.e_control; atol = 1.0e-12)
        @test isapprox(gf2_vec.contrast, ice2_vec.contrast; atol = 1.0e-12)

        # 2. Exact agreement (< 1e-12) between fit_longitudinal_gformula and fit_ice_gformula
        #    on K=3 linear-Gaussian static-regime fixture with nonzero sigma_2, sigma_3 > 0
        rows_k3 = NTuple{7, Float64}[]
        for l1 in (-1.0, 0.0, 1.0)
            for a1 in (0.0, 1.0)
                n_a1 = (l1 >= 0.0) == (a1 == 1.0) ? 2 : 1
                for _ in 1:n_a1
                    for e2 in (-0.6, 0.6)
                        l2 = 0.2 + 0.5 * l1 + 0.9 * a1 + e2
                        for a2 in (0.0, 1.0)
                            n_a2 = (e2 > 0.0) == (a2 == 1.0) ? 2 : 1
                            for _ in 1:n_a2
                                for e3 in (-0.5, 0.5)
                                    l3 = -0.1 + 0.4 * l1 + 0.7 * l2 + 0.6 * a1 + 1.2 * a2 + e3
                                    for a3 in (0.0, 1.0)
                                        n_a3 = (e3 > 0.0) == (a3 == 1.0) ? 2 : 1
                                        for _ in 1:n_a3
                                            y = 0.5 + 0.8 * l1 + 1.1 * l2 + 1.3 * l3 +
                                                0.7 * a1 + 1.0 * a2 + 1.6 * a3
                                            push!(rows_k3, (l1, a1, l2, a2, l3, a3, y))
                                        end
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        n3 = length(rows_k3)
        L1_3 = reshape(Float64[r[1] for r in rows_k3], n3, 1)
        L2_3 = reshape(Float64[r[3] for r in rows_k3], n3, 1)
        L3_3 = reshape(Float64[r[5] for r in rows_k3], n3, 1)
        A_3 = hcat(
            Float64[r[2] for r in rows_k3],
            Float64[r[4] for r in rows_k3],
            Float64[r[6] for r in rows_k3]
        )
        Y_3 = Float64[r[7] for r in rows_k3]
        d_k3 = LongitudinalData(A_3, [L1_3, L2_3, L3_3], Y_3)

        gf3_a = fit_longitudinal_gformula(d_k3; n_mc = 10, rng = Xoshiro(3))
        gf3_b = fit_longitudinal_gformula(d_k3; n_mc = 4000, rng = Xoshiro(888))
        ice3_nodr = fit_ice_gformula(d_k3; doubly_robust = false)
        ice3_dr = fit_ice_gformula(d_k3; doubly_robust = true)
        @test gf3_a.e_treated == gf3_b.e_treated
        @test gf3_a.e_control == gf3_b.e_control
        @test gf3_a.contrast == gf3_b.contrast
        @test isapprox(gf3_a.e_treated, ice3_nodr.e_treated; atol = 1.0e-12)
        @test isapprox(gf3_a.e_control, ice3_nodr.e_control; atol = 1.0e-12)
        @test isapprox(gf3_a.contrast, ice3_nodr.contrast; atol = 1.0e-12)
        @test isapprox(gf3_a.contrast, ice3_dr.contrast; atol = 1.0e-12)

        gf3_vec = fit_longitudinal_gformula(
            d_k3; regime_treated = [1, 0, 1], regime_control = [0, 1, 0], n_mc = 10, rng = Xoshiro(9)
        )
        ice3_vec = fit_ice_gformula(
            d_k3; regime_treated = [1, 0, 1], regime_control = [0, 1, 0], doubly_robust = false
        )
        @test isapprox(gf3_vec.e_treated, ice3_vec.e_treated; atol = 1.0e-12)
        @test isapprox(gf3_vec.e_control, ice3_vec.e_control; atol = 1.0e-12)
        @test isapprox(gf3_vec.contrast, ice3_vec.contrast; atol = 1.0e-12)

        # 3. Exact agreement (< 1e-12) against independent brute-force full-tree enumeration
        #    on K=3 all-binary fixture (static AND dynamic regimes, :gaussian AND :binomial!)
        rng_b = Xoshiro(2026)
        Nb = 450
        sig_t(x) = inv(1.0 + exp(-x))
        Lb1 = Float64.(rand(rng_b, Nb, 2) .< 0.5)
        Ab1 = Float64.(rand(rng_b, Nb) .< sig_t.(-0.3 .+ 0.9 .* Lb1[:, 1] .- 0.6 .* Lb1[:, 2]))
        Lb2 = hcat(
            Float64.(rand(rng_b, Nb) .< sig_t.(-0.4 .+ 1.1 .* Lb1[:, 1] .+ 1.3 .* Ab1)),
            Float64.(rand(rng_b, Nb) .< sig_t.(0.2 .- 0.8 .* Lb1[:, 2] .+ 0.9 .* Ab1))
        )
        Ab2 = Float64.(rand(rng_b, Nb) .< sig_t.(-0.2 .+ 1.0 .* Lb2[:, 1] .- 0.7 .* Lb2[:, 2] .+ 0.5 .* Ab1))
        Lb3 = hcat(
            Float64.(rand(rng_b, Nb) .< sig_t.(-0.5 .+ 0.8 .* Lb2[:, 1] .+ 1.2 .* Ab2 .- 0.4 .* Ab1)),
            Float64.(rand(rng_b, Nb) .< sig_t.(0.1 .+ 0.9 .* Lb2[:, 2] .- 1.0 .* Ab2))
        )
        Ab3 = Float64.(rand(rng_b, Nb) .< sig_t.(-0.1 .+ 0.8 .* Lb3[:, 1] .+ 0.7 .* Lb3[:, 2] .+ 0.4 .* Ab2))
        Yb_gauss = 1.0 .+ 0.6 .* Lb1[:, 1] .- 0.5 .* Lb1[:, 2] .+ 1.1 .* Lb2[:, 1] .+
            0.8 .* Lb2[:, 2] .+ 1.3 .* Lb3[:, 1] .- 0.9 .* Lb3[:, 2] .+
            0.7 .* Ab1 .+ 1.2 .* Ab2 .+ 1.5 .* Ab3 .+ 0.6 .* randn(rng_b, Nb)
        Yb_bin = Float64.(
            rand(rng_b, Nb) .< sig_t.(
                -1.2 .+ 0.7 .* Lb1[:, 1] .+ 1.3 .* Lb2[:, 1] .- 0.9 .* Lb2[:, 2] .+
                    1.5 .* Lb3[:, 1] .+ 0.9 .* Lb3[:, 2] .+ 0.6 .* Ab1 .+ 0.9 .* Ab2 .+ 1.1 .* Ab3
            )
        )
        d_bin_g = LongitudinalData(hcat(Ab1, Ab2, Ab3), [Lb1, Lb2, Lb3], Yb_gauss)
        d_bin_b = LongitudinalData(hcat(Ab1, Ab2, Ab3), [Lb1, Lb2, Lb3], Yb_bin)

        # Dynamic state- and action-history-dependent regime
        function dyn_bin(k, lh, ah)
            if k == 1
                return lh[1][1] == 1.0 ? 1.0 : 0.0
            elseif k == 2
                return (lh[2][1] == 1.0 && ah[1] == 0.0) ? 1.0 : 0.0
            else
                return (lh[3][1] + lh[3][2] >= 1.0 || ah[2] == 1.0) ? 1.0 : 0.0
            end
        end

        for (fam, dset) in ((:gaussian, d_bin_g), (:binomial, d_bin_b))
            for (r1, r0) in (
                    (:always_treat, :never_treat),
                    ([1, 0, 1], [0, 1, 0]),
                    (dyn_bin, :never_treat),
                    (:always_treat, dyn_bin),
                )
                bf1 = brute_force_binary_tree(dset, fam, r1)
                bf0 = brute_force_binary_tree(dset, fam, r0)
                res_a = fit_longitudinal_gformula(
                    dset; regime_treated = r1, regime_control = r0,
                    outcome_family = fam, n_mc = 10, rng = Xoshiro(11)
                )
                res_b = fit_longitudinal_gformula(
                    dset; regime_treated = r1, regime_control = r0,
                    outcome_family = fam, n_mc = 3000, rng = Xoshiro(222)
                )
                @test res_a.e_treated == res_b.e_treated
                @test res_a.e_control == res_b.e_control
                @test isapprox(res_a.e_treated, bf1; atol = 1.0e-12)
                @test isapprox(res_a.e_control, bf0; atol = 1.0e-12)
                @test isapprox(res_a.contrast, bf1 - bf0; atol = 1.0e-12)
            end
        end

        # 4. Zero Jensen bias on strongly nonlinear K=3 binary L2 -> logistic L3 -> logistic Y
        #    (and also K=3 continuous Gaussian L2 -> logistic L3 -> linear Y)
        rng_j = Xoshiro(3030)
        Nj = 800
        Lj1 = randn(rng_j, Nj, 1)
        Aj1 = Float64.(rand(rng_j, Nj) .< sig_t.(0.5 .* Lj1[:, 1]))
        Lj2 = reshape(Float64.(rand(rng_j, Nj) .< sig_t.(0.2 .+ 0.4 .* Lj1[:, 1] .+ 0.3 .* Aj1)), Nj, 1)
        Aj2 = Float64.(rand(rng_j, Nj) .< sig_t.(0.8 .* Lj2[:, 1] .+ 0.4 .* Aj1))
        # Large positive slope from binary L2 into logistic L3 creates strong nonlinearity
        Lj3 = reshape(
            Float64.(rand(rng_j, Nj) .< sig_t.(-3.2 .+ 0.3 .* Lj1[:, 1] .+ 5.2 .* Lj2[:, 1] .+ 0.6 .* Aj1 .+ 1.0 .* Aj2)),
            Nj, 1
        )
        Aj3 = Float64.(rand(rng_j, Nj) .< sig_t.(0.6 .* Lj3[:, 1] .+ 0.3 .* Aj2))
        Yj_bin = Float64.(
            rand(rng_j, Nj) .< sig_t.(
                -2.8 .+ 0.2 .* Lj1[:, 1] .+ 4.5 .* Lj2[:, 1] .+ 3.8 .* Lj3[:, 1] .+
                    0.5 .* Aj1 .+ 0.6 .* Aj2 .+ 0.8 .* Aj3
            )
        )
        d_jensen_bin = LongitudinalData(hcat(Aj1, Aj2, Aj3), [Lj1, Lj2, Lj3], Yj_bin)

        # Compute wrong plug-in (Jensen-biased) expectation that replaces binary L2 by E[L2|L1,A1]
        cm_j, yb_j = EcologicalCausalInference._fit_mc_gformula_models(d_jensen_bin, :binomial)
        jensen_wrong_e1 = 0.0
        for i0 in 1:Nj
            x1 = Float64[1.0, Lj1[i0, 1], 1.0]
            el2 = sig_t(sum(x1 .* cm_j[1].betas[1]))
            x2 = Float64[1.0, Lj1[i0, 1], el2, 1.0, 1.0]
            el3 = sig_t(sum(x2 .* cm_j[2].betas[1]))
            xy = Float64[1.0, Lj1[i0, 1], el2, el3, 1.0, 1.0, 1.0]
            jensen_wrong_e1 += sig_t(sum(xy .* yb_j))
        end
        jensen_wrong_e1 /= Nj
        bf_j_e1 = brute_force_binary_tree(d_jensen_bin, :binomial, :always_treat)
        bf_j_e0 = brute_force_binary_tree(d_jensen_bin, :binomial, :never_treat)
        @test abs(bf_j_e1 - jensen_wrong_e1) > 0.05 # genuinely large Jensen gap

        res_j_bin = fit_longitudinal_gformula(d_jensen_bin; outcome_family = :binomial, n_mc = 20, rng = Xoshiro(7))
        @test isapprox(res_j_bin.e_treated, bf_j_e1; atol = 1.0e-12)
        @test isapprox(res_j_bin.e_control, bf_j_e0; atol = 1.0e-12)
        @test abs(res_j_bin.e_treated - jensen_wrong_e1) > 0.05

        # Also verify K=3 continuous Gaussian L2 (large sigma_2) -> logistic L3 -> Gaussian Y
        # does NOT collapse L2 through nonlinear sigmoid(L2)!
        rng_jc = Xoshiro(4040)
        Njc = 600
        Ljc1 = randn(rng_jc, Njc, 1)
        Ajc1 = Float64.(rand(rng_jc, Njc) .< 0.5)
        Ljc2 = reshape(0.3 .* Ljc1[:, 1] .+ 0.5 .* Ajc1 .+ 2.2 .* randn(rng_jc, Njc), Njc, 1)
        Ajc2 = Float64.(rand(rng_jc, Njc) .< sig_t.(0.4 .* Ljc2[:, 1]))
        Ljc3 = reshape(
            Float64.(rand(rng_jc, Njc) .< sig_t.(-2.4 .+ 2.8 .* Ljc2[:, 1] .+ 0.5 .* Ajc2)),
            Njc, 1
        )
        Ajc3 = Float64.(rand(rng_jc, Njc) .< 0.5)
        Yjc = 1.0 .+ 0.4 .* Ljc1[:, 1] .+ 0.3 .* Ljc2[:, 1] .+ 4.0 .* Ljc3[:, 1] .+
            0.5 .* Ajc1 .+ 0.6 .* Ajc2 .+ 0.7 .* Ajc3 .+ 0.4 .* randn(rng_jc, Njc)
        d_jc = LongitudinalData(hcat(Ajc1, Ajc2, Ajc3), [Ljc1, Ljc2, Ljc3], Yjc)

        cm_jc, yb_jc = EcologicalCausalInference._fit_mc_gformula_models(d_jc, :gaussian)
        # Compute naive Jensen-biased plug-in E[L2] -> sigmoid(L3) -> Y
        jc_wrong = 0.0
        for i0 in 1:Njc
            x1 = Float64[1.0, Ljc1[i0, 1], 1.0]
            el2 = sum(x1 .* cm_jc[1].betas[1])
            x2 = Float64[1.0, Ljc1[i0, 1], el2, 1.0, 1.0]
            el3 = sig_t(sum(x2 .* cm_jc[2].betas[1]))
            xy = Float64[1.0, Ljc1[i0, 1], el2, el3, 1.0, 1.0, 1.0]
            jc_wrong += sum(xy .* yb_jc)
        end
        jc_wrong /= Njc
        # High-precision reference via Gauss-Hermite-like dense normal quantile grid (41 points)
        # Since L2 | L1, A1 ~ Normal(mu2, sigma2), integrate over L2 deterministically
        z_grid = Float64[
            -3.6 + 7.2 * (q - 0.5) / 80 for q in 1:80
        ]
        w_raw = Float64[exp(-0.5 * z^2) for z in z_grid]
        w_grid = w_raw ./ sum(w_raw)
        jc_exact = 0.0
        sigma2_hat = cm_jc[1].sigmas[1]
        for i0 in 1:Njc
            x1 = Float64[1.0, Ljc1[i0, 1], 1.0]
            mu2 = sum(x1 .* cm_jc[1].betas[1])
            inner = 0.0
            for q in eachindex(z_grid)
                l2v = mu2 + sigma2_hat * z_grid[q]
                x2 = Float64[1.0, Ljc1[i0, 1], l2v, 1.0, 1.0]
                el3 = sig_t(sum(x2 .* cm_jc[2].betas[1]))
                xy = Float64[1.0, Ljc1[i0, 1], l2v, el3, 1.0, 1.0, 1.0]
                inner += w_grid[q] * sum(xy .* yb_jc)
            end
            jc_exact += inner
        end
        jc_exact /= Njc
        @test abs(jc_exact - jc_wrong) > 0.25 # huge Jensen bias from sigma_2 = 2.2

        res_jc = fit_longitudinal_gformula(d_jc; outcome_family = :gaussian, n_mc = 12000, rng = Xoshiro(99))
        @test abs(res_jc.e_treated - jc_exact) < 0.03
        @test abs(res_jc.e_treated - jc_wrong) > 0.2

        # 5. Edge cases: K=1 deterministic, mixed binary+continuous L_2, binary L_2 -> Gaussian L_3,
        #    hybrid binary enumeration (p_2=4, p_3=4 -> p_2+p_3=8 > 6), empty L_k, censoring, CRN, validation
        # 5a. K=1 deterministic exactness (gaussian & binomial, static & dynamic)
        d_k1_g = LongitudinalData(reshape(Ab1, Nb, 1), [Lb1], Yb_gauss)
        d_k1_b = LongitudinalData(reshape(Ab1, Nb, 1), [Lb1], Yb_bin)
        dyn_k1(k, lh, ah) = lh[1][1] == 1.0 ? 1.0 : 0.0
        for (fam, d1) in ((:gaussian, d_k1_g), (:binomial, d_k1_b))
            r_a = fit_longitudinal_gformula(d1; regime_treated = dyn_k1, outcome_family = fam, n_mc = 10, rng = Xoshiro(1))
            r_b = fit_longitudinal_gformula(d1; regime_treated = dyn_k1, outcome_family = fam, n_mc = 2000, rng = Xoshiro(2))
            @test r_a.e_treated == r_b.e_treated
            @test r_a.e_control == r_b.e_control
        end

        # 5b. K=3 binary L2 -> continuous Gaussian L3 -> Gaussian Y collapses fully deterministically!
        d_b_to_g = LongitudinalData(
            hcat(Aj1, Aj2, Aj3),
            [Lj1, Lj2, reshape(0.5 .* Lj1[:, 1] .+ 1.2 .* Lj2[:, 1] .+ 0.7 .* Aj2 .+ 0.5 .* randn(rng_j, Nj), Nj, 1)],
            1.0 .+ 0.6 .* Lj1[:, 1] .+ 1.1 .* Lj2[:, 1] .+ 0.8 .* Aj1 .+ 1.0 .* Aj2 .+ 1.3 .* Aj3 .+ 0.4 .* randn(rng_j, Nj)
        )
        r_bg1 = fit_longitudinal_gformula(d_b_to_g; n_mc = 10, rng = Xoshiro(5))
        r_bg2 = fit_longitudinal_gformula(d_b_to_g; n_mc = 5000, rng = Xoshiro(6))
        @test r_bg1.e_treated == r_bg2.e_treated
        @test r_bg1.e_control == r_bg2.e_control

        # 5c. K=2 mixed (1 binary + 1 continuous) L2 -> Gaussian Y collapses fully deterministically!
        L2_mix = hcat(Lj2[:, 1], 0.4 .* Lj1[:, 1] .+ 0.8 .* Aj1 .+ 0.6 .* randn(rng_j, Nj))
        Y_mix = 1.0 .+ 0.5 .* Lj1[:, 1] .+ 1.2 .* L2_mix[:, 1] .+ 0.9 .* L2_mix[:, 2] .+ 0.7 .* Aj1 .+ 1.1 .* Aj2
        d_mix = LongitudinalData(hcat(Aj1, Aj2), [Lj1, L2_mix], Y_mix)
        r_mix1 = fit_longitudinal_gformula(d_mix; n_mc = 10, rng = Xoshiro(1))
        r_mix2 = fit_longitudinal_gformula(d_mix; n_mc = 4000, rng = Xoshiro(2))
        @test r_mix1.e_treated == r_mix2.e_treated
        @test r_mix1.e_control == r_mix2.e_control

        # 5d. Hybrid stage-2 MC + exact stage-3 binary enumeration (p2=4, p3=4 -> sum=8 > 6)
        rng_h = Xoshiro(5050)
        Nh = 250
        Lh1 = Float64.(rand(rng_h, Nh, 1) .< 0.5)
        Ah1 = Float64.(rand(rng_h, Nh) .< 0.5)
        Lh2 = Float64.(rand(rng_h, Nh, 4) .< sig_t.(-0.2 .+ 0.8 .* Lh1[:, 1] .+ 0.6 .* Ah1))
        Ah2 = Float64.(rand(rng_h, Nh) .< sig_t.(0.5 .* Lh2[:, 1] .- 0.4 .* Lh2[:, 2]))
        Lh3 = Float64.(rand(rng_h, Nh, 4) .< sig_t.(-0.3 .+ 0.9 .* Lh2[:, 1] .- 0.6 .* Lh2[:, 3] .+ 0.7 .* Ah2))
        Ah3 = Float64.(rand(rng_h, Nh) .< 0.5)
        Yh = Float64.(
            rand(rng_h, Nh) .< sig_t.(
                -0.8 .+ 0.7 .* Lh2[:, 1] .+ 0.9 .* Lh3[:, 1] .- 0.5 .* Lh3[:, 4] .+ 0.6 .* Ah1 .+ 0.8 .* Ah2 .+ 1.0 .* Ah3
            )
        )
        d_hyb = LongitudinalData(hcat(Ah1, Ah2, Ah3), [Lh1, Lh2, Lh3], Yh)
        bf_hyb_1 = brute_force_binary_tree(d_hyb, :binomial, :always_treat)
        bf_hyb_0 = brute_force_binary_tree(d_hyb, :binomial, :never_treat)
        res_hyb = fit_longitudinal_gformula(d_hyb; outcome_family = :binomial, n_mc = 4000, rng = Xoshiro(17))
        @test abs(res_hyb.e_treated - bf_hyb_1) < 0.01
        @test abs(res_hyb.e_control - bf_hyb_0) < 0.01

        # 5e. Empty intermediate stage L_2 (p_2 = 0) and censoring support
        d_empty = LongitudinalData(hcat(Aj1, Aj2), [Lj1, Matrix{Float64}(undef, Nj, 0)], Y_mix)
        r_emp = fit_longitudinal_gformula(d_empty; n_mc = 50, rng = Xoshiro(4))
        @test isfinite(r_emp.contrast)

        C_mat = zeros(Float64, n2, 2)
        C_mat[1:10, 2] .= 1.0
        d_cens = LongitudinalData(A_2, [L1_2, L2_2], Y_2; censored = C_mat)
        r_cens = fit_longitudinal_gformula(d_cens; n_mc = 50, n_boot = 6, rng = Xoshiro(8))
        @test isfinite(r_cens.contrast) && isfinite(r_cens.se) && r_cens.se >= 0.0

        # 5f. CRN variance reduction on stochastic K=3 binomial continuous-covariate fixture
        rng_crn = Xoshiro(6060)
        Nc = 500
        Lc1 = randn(rng_crn, Nc, 2)
        Ac1 = Float64.(rand(rng_crn, Nc) .< sig_t.(0.5 .* Lc1[:, 1]))
        Lc2 = hcat(
            0.5 .* Lc1[:, 1] .+ 0.7 .* Ac1 .+ 0.9 .* randn(rng_crn, Nc),
            -0.3 .* Lc1[:, 2] .+ 0.4 .* Ac1 .+ 0.9 .* randn(rng_crn, Nc)
        )
        Ac2 = Float64.(rand(rng_crn, Nc) .< sig_t.(0.6 .* Lc2[:, 1] .+ 0.3 .* Ac1))
        Lc3 = hcat(
            0.4 .* Lc2[:, 1] .+ 0.8 .* Ac2 .+ 0.9 .* randn(rng_crn, Nc),
            0.3 .* Lc2[:, 2] .- 0.5 .* Ac2 .+ 0.9 .* randn(rng_crn, Nc)
        )
        Ac3 = Float64.(rand(rng_crn, Nc) .< sig_t.(0.5 .* Lc3[:, 1] .+ 0.4 .* Ac2))
        Yc = Float64.(
            rand(rng_crn, Nc) .< sig_t.(
                -0.6 .+ 0.6 .* Lc1[:, 1] .+ 0.5 .* Lc2[:, 1] .+ 0.7 .* Lc3[:, 1] .+
                    0.4 .* Ac1 .+ 0.5 .* Ac2 .+ 0.6 .* Ac3
            )
        )
        d_crn = LongitudinalData(hcat(Ac1, Ac2, Ac3), [Lc1, Lc2, Lc3], Yc)

        # Deterministic reproducibility with identical seed (including bootstrap)
        r_rep1 = fit_longitudinal_gformula(d_crn; outcome_family = :binomial, n_mc = 500, n_boot = 5, rng = Xoshiro(123))
        r_rep2 = fit_longitudinal_gformula(d_crn; outcome_family = :binomial, n_mc = 500, n_boot = 5, rng = Xoshiro(123))
        @test r_rep1.e_treated == r_rep2.e_treated
        @test r_rep1.e_control == r_rep2.e_control
        @test r_rep1.se == r_rep2.se

        # Contrast Monte Carlo variance across 30 seeds: RB+CRN << naive_mc
        rb_contrasts = Float64[
            fit_longitudinal_gformula(d_crn; outcome_family = :binomial, n_mc = 500, rng = Xoshiro(1000 + s), method = :rao_blackwell).contrast
                for s in 1:30
        ]
        nv_contrasts = Float64[
            fit_longitudinal_gformula(d_crn; outcome_family = :binomial, n_mc = 500, rng = Xoshiro(1000 + s), method = :naive_mc).contrast
                for s in 1:30
        ]
        @test var(rb_contrasts) < 0.25 * var(nv_contrasts)

        # 5g. Argument validation
        @test_throws ArgumentError fit_longitudinal_gformula(d_k2; method = :unknown)
        @test_throws ArgumentError fit_longitudinal_gformula(d_k2; regime_treated = :invalid)
        @test_throws DimensionMismatch fit_longitudinal_gformula(d_k2; regime_treated = [1])
    end
end
