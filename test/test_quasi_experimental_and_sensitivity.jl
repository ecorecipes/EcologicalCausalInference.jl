using Test
using EcologicalCausalInference
using Random
using Statistics
using Tables

@testset "Module 6: Conservation Econometrics & Confounding Sensitivity" begin
    @testset "BACI, MBACI (CR1/CR2 & Wild Cluster Bootstrap) & DiD" begin
        rng = Xoshiro(808)
        n_sites = 16
        n_times = 6
        y = Float64[]
        site = Int[]
        time = Int[]
        treated = Float64[]
        after = Float64[]
        for s in 1:n_sites
            tr_s = s <= 8 ? 1.0 : 0.0
            site_fe = 1.5 * randn(rng)
            for t in 1:n_times
                af_t = t >= 4 ? 1.0 : 0.0
                time_fe = 0.4 * t
                # True impact effect = 2.2
                push!(y, 5.0 + site_fe + time_fe + 2.2 * tr_s * af_t + 0.6 * randn(rng))
                push!(site, s)
                push!(time, t)
                push!(treated, tr_s)
                push!(after, af_t)
            end
        end

        baci = fit_baci(y, treated, after; vcov_type = :hc1)
        @test abs(baci.estimate - 2.2) < 0.5
        cm = baci.cell_means
        @test isapprox(
            (cm.impact_after - cm.impact_before) - (cm.control_after - cm.control_before),
            baci.estimate;
            atol = 1.0e-12,
        )

        mb_cr1 = fit_mbaci(y, site, time, treated, after; vcov_type = :cr1, wild_boot = 199, rng = Xoshiro(81))
        mb_cr2 = fit_mbaci(y, site, time, treated, after; vcov_type = :cr2)
        @test isapprox(mb_cr1.estimate, baci.estimate; atol = 1.0e-10)
        @test mb_cr1.se > 0.0 && mb_cr2.se > 0.0
        @test mb_cr1.wild_boot_p !== nothing && mb_cr1.wild_boot_p < 0.05

        did_res = fit_did(y, site, time, treated, after; vcov_type = :cr1)
        @test isapprox(did_res.att, mb_cr1.estimate; atol = 1.0e-12)
        @test did_res.n_units == n_sites
        @test did_res.n_periods == n_times
    end

    @testset "Event Study (Pre-Trend Wald F) & Callaway-Sant'Anna Staggered DiD" begin
        rng = Xoshiro(909)
        N_units = 60
        T_periods = 6
        # 20 cohort g=3 (effect = 2.0 + 0.5*(t-g)), 20 cohort g=5 (effect = 4.0 + 0.5*(t-g)), 20 never-treated (g=0)
        y = Float64[]
        unit = Int[]
        time = Int[]
        cohort = Int[]
        X_cov = Float64[]
        for i in 1:N_units
            g = i <= 20 ? 3 : (i <= 40 ? 5 : 0)
            u_fe = 2.0 * randn(rng)
            xi = randn(rng)
            for t in 1:T_periods
                eff = (g > 0 && t >= g) ? ((g == 3 ? 2.0 : 4.0) + 0.5 * (t - g)) : 0.0
                push!(y, 10.0 + u_fe + 0.6 * t + eff + 0.4 * randn(rng))
                push!(unit, i)
                push!(time, t)
                push!(cohort, g)
                push!(X_cov, xi)
            end
        end

        # Single-cohort Event Study (no Sun-Abraham staggered heterogeneity contamination)
        es_u = Int[]; es_t = Int[]; es_g = Int[]; es_y = Float64[]
        for i in 1:40
            g_es = i <= 20 ? 4 : 0
            ufe = 1.5 * randn(rng)
            for t in 1:6
                eff = (g_es > 0 && t >= g_es) ? (2.5 + 0.4 * (t - g_es)) : 0.0
                push!(es_u, i); push!(es_t, t); push!(es_g, g_es)
                push!(es_y, 8.0 + ufe + 0.5 * t + eff + 0.4 * randn(rng))
            end
        end
        es = fit_event_study(es_y, es_u, es_t, es_g; ref_period = -1)
        @test Tables.istable(es)
        @test es.pretrend_p > 0.05 # parallel pre-trends hold!
        idx0 = findfirst(==(0), es.rel_times)
        @test es.estimates[idx0] > 2.0

        # Non-parallel pre-trends should be rejected by pretrend Wald F-test
        es_y_viol = Float64[es_y[k] + (es_g[k] > 0 ? 0.5 * es_t[k] : 0.0) for k in eachindex(es_y)]
        es_viol = fit_event_study(es_y_viol, es_u, es_t, es_g; ref_period = -1)
        @test es_viol.pretrend_p < 0.01

        # Callaway-Sant'Anna staggered DiD (unconditional & conditional DR)
        cs = fit_staggered_did(y, unit, time, cohort; control_group = :never_treated, est_method = :dr)
        @test Tables.istable(cs)
        # True cohort g=3 avg post (t=3,4,5,6): mean(2.0, 2.5, 3.0, 3.5) = 2.75
        # True cohort g=5 avg post (t=5,6): mean(4.0, 4.5) = 4.25
        # True overall group-weighted ATT = 0.5*(2.75 + 4.25) = 3.50
        @test abs(cs.group_att[3][1] - 2.75) < 0.35
        @test abs(cs.group_att[5][1] - 4.25) < 0.35
        @test abs(cs.overall_att - 3.5) < 0.3
        @test cs.overall_ci[1] < 3.5 < cs.overall_ci[2]
        @test abs(cs.dynamic_att[0][1] - 3.0) < 0.35

        cs_ny = fit_staggered_did(y, unit, time, cohort; control_group = :not_yet_treated)
        @test abs(cs_ny.overall_att - 3.5) < 0.3

        cs_cov = fit_staggered_did(
            y, unit, time, cohort; control_group = :never_treated,
            est_method = :dr, covariates = reshape(X_cov, :, 1)
        )
        @test abs(cs_cov.overall_att - 3.5) < 0.25
    end

    @testset "Abadie Synthetic Control & Placebo Tests" begin
        rng = Xoshiro(1010)
        T = 16
        J = 10
        pre = collect(1:10)
        # 2 latent factors driving donor outcomes
        F = hcat(collect(1.0:T) .* 0.5, sin.(collect(1.0:T) ./ 2.5) .* 3.0)
        loadings = randn(rng, J, 2)
        Y0 = F * loadings' .+ 0.08 .* randn(rng, T, J)
        w_true = zeros(Float64, J)
        w_true[1] = 0.45
        w_true[2] = 0.35
        w_true[3] = 0.2
        # Treated unit matches convex combination pre-treatment, then +3.5 conservation lift post-treatment
        y1 = Y0 * w_true .+ vcat(zeros(10), fill(3.5, 6))

        sc = fit_synthetic_control(y1, Y0, pre)
        @test isapprox(sum(sc.donor_weights), 1.0; atol = 1.0e-10)
        @test all(>=(-1.0e-10), sc.donor_weights)
        @test sc.pre_rmspe < 0.1
        @test abs(sc.post_att - 3.5) < 0.15
        @test sc.rmspe_ratio > 20.0

        # In-space placebo test should identify unit 1 with smallest possible p = 1 / (J + 1)
        Y_panel = hcat(y1, Y0)
        pt_space = placebo_test(Y_panel, 1, pre; kind = :in_space)
        @test isapprox(pt_space.p_value, 1.0 / (J + 1); atol = 1.0e-12)

        # In-time placebo test within pre-treatment window
        # EcologicalCausalInference-001: single in-time placebo has no rank distribution => p_value is NaN
        pt_time = placebo_test(Y_panel, 1, pre; kind = :in_time, placebo_time = 6)
        @test pt_time.placebo_ratios[1] < pt_time.treated_ratio
        @test isnan(pt_time.p_value)
    end

    @testset "Confounding Sensitivity: Rosenbaum Bounds, Cinelli-Hazlett OVB & E-Value" begin
        # 1. Rosenbaum bounds (exact DP for S <= 20, normal approx for S > 20)
        diffs_small = [2.1, 3.4, 1.8, 4.0, 2.7, 3.1, 1.5, 2.9, 3.8, -0.4, 2.2, 3.0]
        rb = rosenbaum_bounds(diffs_small; gammas = [1.0, 1.5, 2.0, 3.0, 5.0])
        @test Tables.istable(rb)
        @test rb.exact
        @test issorted(rb.p_upper) # p_upper monotonically increases with Gamma
        @test issorted(rb.p_lower; rev = true)
        @test rb.p_upper[1] < 0.01
        @test rb.gamma_critical > 2.0

        diffs_large = vcat(diffs_small, diffs_small, [2.5, 3.2, 1.9])
        rb_n = rosenbaum_bounds(diffs_large)
        @test !rb_n.exact
        @test rb_n.gamma_critical > 3.0

        # 2. Cinelli & Hazlett (2020) OVB sensitivity (exact match to sensemakr verified above!)
        ovb = ovb_sensitivity(2.1, 0.5, 100; q = 1.0, alpha = 0.05, r2dz_x = 0.05, r2yz_dx = 0.1)
        @test isapprox(ovb.r2yd_x, 0.149949; atol = 1.0e-6)
        @test isapprox(ovb.rv_q, 0.3409611; atol = 1.0e-6)
        @test isapprox(ovb.rv_qa, 0.1975887; atol = 1.0e-6)
        @test isapprox(ovb.adjusted_estimate, 1.7372619; atol = 1.0e-6)
        @test isapprox(ovb.adjusted_se, 0.489116; atol = 1.0e-6)

        # Benchmark bounds
        ovb_b = ovb_sensitivity(
            2.1, 0.5, 100; r2_benchmark_d = 0.03, r2_benchmark_y = 0.04, kd = 2.0, ky = 2.0
        )
        @test ovb_b.benchmark_r2dz_x !== nothing && ovb_b.benchmark_r2dz_x > 0.05
        @test ovb_b.adjusted_estimate < 2.1

        # 3. VanderWeele & Ding (2017) E-value (exact match to CRAN EValue!)
        ev_rr = e_value(2.5; lo = 1.5, hi = 4.0, measure = :rr)
        @test isapprox(ev_rr.point, 4.4364917; atol = 1.0e-6)
        @test isapprox(ev_rr.ci_bound, 2.3660254; atol = 1.0e-6)

        ev_or = e_value(2.5; lo = 1.5, hi = 4.0, measure = :or, rare = false)
        @test isapprox(ev_or.point, 2.539711; atol = 1.0e-6)
        @test isapprox(ev_or.ci_bound, 1.7493923; atol = 1.0e-6)

        ev_hr = e_value(2.5; lo = 1.5, hi = 4.0, measure = :hr, rare = false)
        @test isapprox(ev_hr.point, 3.157635; atol = 1.0e-6)
        @test isapprox(ev_hr.ci_bound, 1.978541; atol = 1.0e-6)

        ev_md = e_value(0.5; se = 0.1, measure = :md)
        @test isapprox(ev_md.point, 2.529142; atol = 1.0e-5)
        @test isapprox(ev_md.ci_bound, 1.968037; atol = 1.0e-5)

        # Protective effect RR < 1 and CI crossing null
        ev_prot = e_value(0.4; lo = 0.25, hi = 0.67, measure = :rr)
        @test isapprox(ev_prot.point, 4.4364917; atol = 1.0e-5)
        ev_null = e_value(1.5; lo = 0.9, hi = 2.5, measure = :rr)
        @test ev_null.ci_bound == 1.0
    end
end
