using Test
using EcologicalCausalInference
using HiGHS
using LinearAlgebra
using Random
using Statistics

@testset "Module 5: IV, Exact Bounds, Counterfactuals, PN/PS/PNS & Mediation" begin
    @testset "Wald IV, 2SLS, Weak-IV F & Anderson-Rubin CI" begin
        rng = Xoshiro(606)
        n = 4000
        U = randn(rng, n)
        X = randn(rng, n, 2)
        Z = Float64.(rand(rng, n) .< 0.5)
        # Strong instrument Z -> A, unobserved confounding U -> A and U -> Y
        A = Float64.(rand(rng, n) .< (1.0 ./ (1.0 .+ exp.(-(-1.0 .+ 2.2 .* Z .+ 1.0 .* U .+ 0.4 .* X[:, 1])))))
        # True causal effect of A on Y = 3.0
        Y = 1.0 .+ 3.0 .* A .+ 1.5 .* U .+ 0.8 .* X[:, 1] .- 0.6 .* X[:, 2] .+ 0.7 .* randn(rng, n)

        w = wald_iv(Z, A, Y)
        @test abs(w.estimate - 3.0) < 0.35
        @test w.first_stage_f > 100.0
        @test w.compliance !== nothing && w.compliance > 0.3
        @test !w.anderson_rubin_unbounded
        @test w.anderson_rubin_ci[1] < 3.0 < w.anderson_rubin_ci[2]

        iv2 = fit_iv_2sls(Z, A, Y; X = X, vcov_type = :hc1)
        @test abs(iv2.estimate - 3.0) < 0.3
        @test iv2.estimate_ci[1] < 3.0 < iv2.estimate_ci[2]

        # Weak instrument (F1 < 3.84) yields unbounded Anderson-Rubin confidence set
        rng_w = Xoshiro(999)
        Z_weak = randn(rng_w, 500)
        Z_c = Z_weak .- mean(Z_weak)
        A_raw = randn(rng_w, 500)
        A_weak = A_raw .- (dot(Z_c, A_raw) / dot(Z_c, Z_c)) .* Z_c .+ 0.01 .* Z_c
        Y_weak = 2.0 .* A_weak .+ randn(rng_w, 500)
        iv_weak = fit_iv_2sls(Z_weak, A_weak, Y_weak)
        @test iv_weak.first_stage_f < 3.84
        @test iv_weak.anderson_rubin_unbounded
    end

    @testset "Pearl IV Inequalities & Exact Rational Balke-Pearl / Manski Bounds" begin
        # 1. Pearl (2009) Ch. 8.2.6 Cholestyramine example in EXACT Rational arithmetic!
        chol = (
            p00_0 = 919 // 1000, p01_0 = 0 // 1000, p10_0 = 81 // 1000, p11_0 = 0 // 1000,
            p00_1 = 315 // 1000, p01_1 = 139 // 1000, p10_1 = 73 // 1000, p11_1 = 473 // 1000,
        )
        bp_chol = balke_pearl_bounds(chol)
        @test bp_chol.ate_lower isa Rational
        @test bp_chol.ate_lower == 392 // 1000
        @test bp_chol.ate_upper == 780 // 1000
        @test bp_chol.itt == 465 // 1000
        @test bp_chol.iv_inequalities.satisfied

        # Cross-check exact equality against JuMP 16-variable LP with HiGHS!
        bp_chol_lp = balke_pearl_bounds(chol; optimizer = HiGHS.Optimizer)
        @test bp_chol_lp.method === :jump_lp
        @test isapprox(bp_chol_lp.ate_lower, Float64(bp_chol.ate_lower); atol = 1.0e-10)
        @test isapprox(bp_chol_lp.ate_upper, Float64(bp_chol.ate_upper); atol = 1.0e-10)
        @test isapprox(bp_chol_lp.p_y1_do_x1[1], Float64(bp_chol.p_y1_do_x1[1]); atol = 1.0e-10)
        @test isapprox(bp_chol_lp.p_y1_do_x1[2], Float64(bp_chol.p_y1_do_x1[2]); atol = 1.0e-10)
        @test isapprox(bp_chol_lp.p_y1_do_x0[1], Float64(bp_chol.p_y1_do_x0[1]); atol = 1.0e-10)
        @test isapprox(bp_chol_lp.p_y1_do_x0[2], Float64(bp_chol.p_y1_do_x0[2]); atol = 1.0e-10)

        # 2. Pearl (2009) Ch. 8.3 PeptAid example in EXACT Rational arithmetic!
        # Sharp bounds [-0.23, -0.15] are STRICTLY narrower than natural bounds!
        pept = (
            p00_0 = 32 // 100, p01_0 = 32 // 100, p10_0 = 4 // 100, p11_0 = 32 // 100,
            p00_1 = 2 // 100, p01_1 = 17 // 100, p10_1 = 67 // 100, p11_1 = 14 // 100,
        )
        bp_pept = balke_pearl_bounds(pept)
        @test bp_pept.ate_lower == -23 // 100
        @test bp_pept.ate_upper == -15 // 100
        @test bp_pept.ate_lower > bp_pept.natural_lower
        @test bp_pept.ate_upper < bp_pept.natural_upper
        bp_pept_lp = balke_pearl_bounds(pept; optimizer = HiGHS.Optimizer)
        @test isapprox(bp_pept_lp.ate_lower, -0.23; atol = 1.0e-10)
        @test isapprox(bp_pept_lp.ate_upper, -0.15; atol = 1.0e-10)

        # 3. IV inequality violation detection (Pearl Ch. 8.4)
        bad_iv = (
            p00_0 = 7 // 10, p01_0 = 1 // 10, p10_0 = 1 // 10, p11_0 = 1 // 10,
            p00_1 = 1 // 10, p01_1 = 1 // 10, p10_1 = 6 // 10, p11_1 = 2 // 10,
        )
        rep_bad = check_pearl_iv_inequalities(bad_iv)
        @test !rep_bad.satisfied
        @test rep_bad.max_lhs == 13 // 10
        @test_throws EstimationError balke_pearl_bounds(bad_iv)

        # 4. Exact Rational Manski bounds (no-assumption & MTR)
        mb_none = manski_bounds(1 // 2, 4 // 5, 2 // 5; y_min = 0 // 1, y_max = 1 // 1, mtr = :none)
        @test mb_none.ate_lower == -3 // 10
        @test mb_none.ate_upper == 7 // 10
        @test mb_none.ate_upper - mb_none.ate_lower == 1 // 1
        mb_pos = manski_bounds(1 // 2, 4 // 5, 2 // 5; y_min = 0 // 1, y_max = 1 // 1, mtr = :positive)
        @test mb_pos.ate_lower == 0 // 1
        @test mb_pos.ate_upper == 7 // 10
    end

    @testset "Structural Causal Models & Exact Counterfactuals (Pearl Ch. 7)" begin
        # Discrete SCM: Pearl's firing squad (Court -> A, Court -> B, A -> D, B -> D)
        # U_court ~ Bern(0.5); A = U_court; B = U_court; D = max(A, B)
        dag = CausalDAG([:C => :A, :C => :B, :A => :D, :B => :D])
        eqs = Dict{Symbol, Function}(
            :C => (v, u) -> u[:uC],
            :A => (v, u) -> v[:C],
            :B => (v, u) -> v[:C],
            :D => (v, u) -> (v[:A] == 1 || v[:B] == 1) ? 1 : 0,
        )
        worlds = [(Dict(:uC => 0), 0.5), (Dict(:uC => 1), 0.5)]
        scm = StructuralCausalModel(dag, eqs, worlds)
        # Given prisoner died (D=1), would prisoner be dead had rifleman A NOT shot (do(A=0))?
        # Abduction infers uC = 1 => B still shoots => D_{A=0} = 1 with probability 1!
        cf = evaluate_counterfactual(scm, Dict(:D => 1), Dict(:A => 0), :D)
        @test cf.expectation == 1.0
        @test cf.distribution[1] == 1.0
        @test cf.evidence_probability == 0.5

        # Linear-Gaussian SCM: X -> M -> Y, X -> Y
        # X = eps_X, M = 0.5*X + eps_M, Y = 2.0*X + 3.0*M + eps_Y
        B = [0.0 0.0 0.0; 0.5 0.0 0.0; 2.0 3.0 0.0]
        mu = [0.0, 0.0, 0.0]
        Sig = [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 1.0]
        lscm = LinearGaussianSCM([:X, :M, :Y], B, mu, Sig)
        # Observe X = 1, M = 2, Y = 10 => eps_X=1, eps_M=1.5, eps_Y=2.0 exactly (zero posterior variance)!
        # Counterfactual do(X = 3): M_3 = 0.5*3 + 1.5 = 3.0, Y_3 = 2*3 + 3*3 + 2.0 = 17.0!
        cf_lin = evaluate_counterfactual(lscm, Dict(:X => 1.0, :M => 2.0, :Y => 10.0), Dict(:X => 3.0), :Y)
        @test isapprox(cf_lin.expectation, 17.0; atol = 1.0e-12)
        @test isapprox(cf_lin.variance, 0.0; atol = 1.0e-12)
    end

    @testset "Tian-Pearl Probabilities of Causation: PN, PS, PNS (Pearl Ch. 9)" begin
        # Exact Rational Tian-Pearl bounds fusing observational + experimental (Pearl Ch. 9)
        # Suppose observational P(0,0)=2/5, P(0,1)=1/10, P(1,0)=1/10, P(1,1)=2/5 (P(Y=1)=1/2)
        # Experimental P(Y=1|do(X=1)) = 7/10, P(Y=1|do(X=0)) = 2/10
        cp = probabilities_of_causation(
            2 // 5, 1 // 10, 1 // 10, 2 // 5;
            p_y1_do_x1 = 7 // 10, p_y1_do_x0 = 2 // 10, monotonic = false
        )
        @test cp.pns[1] isa Rational
        @test cp.pns == (1 // 2, 7 // 10)
        # PN lower = (1/2 - 2/10) / (2/5) = (3/10)/(4/10) = 3/4; upper = (8/10 - 4/10)/(4/10) = 1
        @test cp.pn == (3 // 4, 1 // 1)
        # PS lower = (7/10 - 1/2) / (2/5) = 1/2; upper = (7/10 - 4/10)/(4/10) = 3/4
        @test cp.ps == (1 // 2, 3 // 4)

        # Under monotonicity, point-identified exactly (Theorem 9.2.15)!
        cp_m = probabilities_of_causation(
            2 // 5, 1 // 10, 1 // 10, 2 // 5;
            p_y1_do_x1 = 7 // 10, p_y1_do_x0 = 2 // 10, monotonic = true
        )
        @test cp_m.point_identified
        @test cp_m.pns == (1 // 2, 1 // 2)
        @test cp_m.pn == (3 // 4, 3 // 4)
        @test cp_m.ps == (1 // 2, 1 // 2)

        # Under exogeneity + monotonicity: PN = 1 - 1/RR (attributable fraction!)
        cp_ex = probabilities_of_causation(
            3 // 8, 1 // 8, 1 // 8, 3 // 8;
            exogenous = true, monotonic = true
        )
        # P(y|x1) = 3/4, P(y|x0) = 1/4 => RR = 3 => PN = 1 - 1/3 = 2/3!
        @test cp_ex.pn == (2 // 3, 2 // 3)
        @test cp_ex.pns == (1 // 2, 1 // 2)
    end

    @testset "Causal Mediation Analysis (Pearl Ch. 4.5, IKT Sensitivity, What If Ch. 23)" begin
        rng = Xoshiro(707)
        n = 2000
        L = randn(rng, n, 1)
        A = Float64.(rand(rng, n) .< 0.5)
        # M = 0.5 + 1.2 * A + 0.6 * L + e_M  (alpha1 = 1.2)
        M = 0.5 .+ 1.2 .* A .+ 0.6 .* L[:, 1] .+ 0.8 .* randn(rng, n)
        # Y = 1.0 + 1.5 * A + 2.0 * M + 0.5 * L + e_Y  (NDE = 1.5, NIE = 1.2*2.0 = 2.4, TE = 3.9)
        Y = 1.0 .+ 1.5 .* A .+ 2.0 .* M .+ 0.5 .* L[:, 1] .+ 0.9 .* randn(rng, n)

        med = fit_causal_mediation(A, M, Y, L; interaction = false, n_boot = 80, rng = Xoshiro(71))
        @test abs(med.nde_average - 1.5) < 0.15
        @test abs(med.nie_average - 2.4) < 0.15
        @test isapprox(med.nde_control + med.nie_treated, med.total_effect; atol = 1.0e-12)
        @test abs(med.proportion_mediated - 2.4 / 3.9) < 0.05
        @test med.sensitivity !== nothing
        @test 0.5 < med.sensitivity.rho_zero < 1.0 # strong positive NIE requires large positive rho to nullify
        @test med.separable_direct == med.nde_control
        @test med.separable_indirect == med.nie_treated

        # Discrete Pearl Mediation Formula
        A_d = Float64.(rand(rng, 2000) .< 0.5)
        M_d = Float64.(rand(rng, 2000) .< (0.2 .+ 0.5 .* A_d))
        Y_d = Float64.(rand(rng, 2000) .< (0.1 .+ 0.3 .* A_d .+ 0.4 .* M_d))
        med_d = fit_causal_mediation(A_d, M_d, Y_d; method = :discrete)
        @test isapprox(med_d.nde_control + med_d.nie_treated, med_d.total_effect; atol = 1.0e-12)
        @test abs(med_d.nde_control - 0.3) < 0.08
        @test abs(med_d.nie_treated - 0.2) < 0.08
    end
end
