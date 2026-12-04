# Live Cross-Language Parity Validation Suite for EcologicalCausalInference.jl
#
# Executes LIVE numerical comparisons against:
#   1. Official Hernán & Robins (2026) *What If* NHEFS dataset (`nhefs.csv`) and R scripts
#      (Programs 12.2-12.7, 13.3, 14.3, 15.2, 16.2, 16.5, 17.1, 17.3, 17.4) via CRAN R
#      (`geepack`, `sandwich`, `AER`, `survival`) and Python (`statsmodels`, `dowhy`).
#   2. CRAN R `dagitty`, `WeightIt`, `MatchIt`, `cobalt`, `did`, `Synth`, `mediation`,
#      `sensemakr`, and `EValue`.
#   3. Exact Pearl (2009) *Causality* (2nd ed.) worked examples (Ch. 3, 7, 8, 9).
#
# Run via:
#   julia +1.13 validation/parity_whatif_pearl_r_py.jl

using EcologicalCausalInference
using HiGHS
using JSON
using Random
using Statistics
using Test

const REF_DIR = get(
    ENV, "WHATIF_REF_DIR",
    "/Users/lshsf3/.gemini/antigravity-cli/brain/f7e8ceaa-2d6a-458d-a534-5060581a6612/scratch/references",
)
const R_LIBS_DIR = get(
    ENV, "PARITY_R_LIBS",
    "/Users/lshsf3/.gemini/antigravity-cli/brain/f7e8ceaa-2d6a-458d-a534-5060581a6612/scratch/rlib",
)
const PY_BIN = get(
    ENV, "PARITY_PYTHON",
    "/Users/lshsf3/.gemini/antigravity-cli/brain/f7e8ceaa-2d6a-458d-a534-5060581a6612/scratch/pyvenv/bin/python",
)
const NHEFS_CSV = joinpath(REF_DIR, "nhefs.csv")

function run_r_json(r_code::AbstractString)
    env = copy(ENV)
    env["R_LIBS_USER"] = R_LIBS_DIR
    tmp = tempname() * ".R"
    write(tmp, r_code)
    out = try
        read(Cmd(`Rscript --vanilla $tmp`; env = env), String)
    finally
        rm(tmp; force = true)
    end
    # Parse the JSON block after the marker line
    marker = "__JSON_START__"
    idx = findfirst(marker, out)
    idx === nothing && error("R script did not emit JSON marker. Raw output:\n$out")
    json_str = strip(out[(last(idx) + 1):end])
    return JSON.parse(json_str)
end

function run_py_json(py_code::AbstractString)
    tmp = tempname() * ".py"
    write(tmp, py_code)
    out = try
        read(`$PY_BIN $tmp`, String)
    finally
        rm(tmp; force = true)
    end
    marker = "__JSON_START__"
    idx = findfirst(marker, out)
    idx === nothing && error("Python script did not emit JSON marker. Raw output:\n$out")
    json_str = strip(out[(last(idx) + 1):end])
    return JSON.parse(json_str)
end

# Lightweight CSV parser for NHEFS (no CSV.jl hard dependency needed)
function load_nhefs_csv(path::AbstractString)
    lines = readlines(path)
    header = Symbol.(strip.(split(lines[1], ',')))
    n = length(lines) - 1
    cols = Dict{Symbol, Vector{Union{Float64, Missing}}}()
    for h in header
        cols[h] = Vector{Union{Float64, Missing}}(undef, n)
    end
    for i in 1:n
        fields = split(lines[i + 1], ',')
        for (j, h) in enumerate(header)
            s = strip(fields[j])
            if isempty(s) || s == "NA" || s == "."
                cols[h][i] = missing
            else
                cols[h][i] = parse(Float64, s)
            end
        end
    end
    return cols, n
end

# Build exact What If NHEFS baseline covariate matrix (Ch. 12-17):
# sex, race, age, age^2, education(2,3,4,5), smokeintensity, smokeintensity^2,
# smokeyrs, smokeyrs^2, exercise(1,2), active(1,2), wt71, wt71^2
function nhefs_L_matrix(cols, idxs::Vector{Int})
    n = length(idxs)
    L = Matrix{Float64}(undef, n, 18)
    for (r, i) in enumerate(idxs)
        sex = Float64(cols[:sex][i])
        race = Float64(cols[:race][i])
        age = Float64(cols[:age][i])
        edu = Int(cols[:education][i])
        si = Float64(cols[:smokeintensity][i])
        sy = Float64(cols[:smokeyrs][i])
        ex = Int(cols[:exercise][i])
        ac = Int(cols[:active][i])
        wt71 = Float64(cols[:wt71][i])
        L[r, 1] = sex
        L[r, 2] = race
        L[r, 3] = age
        L[r, 4] = age^2
        L[r, 5] = edu == 2 ? 1.0 : 0.0
        L[r, 6] = edu == 3 ? 1.0 : 0.0
        L[r, 7] = edu == 4 ? 1.0 : 0.0
        L[r, 8] = edu == 5 ? 1.0 : 0.0
        L[r, 9] = si
        L[r, 10] = si^2
        L[r, 11] = sy
        L[r, 12] = sy^2
        L[r, 13] = ex == 1 ? 1.0 : 0.0
        L[r, 14] = ex == 2 ? 1.0 : 0.0
        L[r, 15] = ac == 1 ? 1.0 : 0.0
        L[r, 16] = ac == 2 ? 1.0 : 0.0
        L[r, 17] = wt71
        L[r, 18] = wt71^2
    end
    return L
end

@testset "LIVE Cross-Language Parity: What If (R/Python), Pearl (2009), CRAN R & DoWhy" begin
    cols, n_all = load_nhefs_csv(NHEFS_CSV)
    all_idx = collect(1:n_all)
    nmv_idx = Int[i for i in 1:n_all if !ismissing(cols[:wt82][i])]
    s25_idx = Int[i for i in nmv_idx if Float64(cols[:smokeintensity][i]) <= 25.0]
    iv_idx = Int[i for i in 1:n_all if !ismissing(cols[:wt82][i]) && !ismissing(cols[:price82][i])]

    # ==========================================================================
    # 1. Official Hernán & Robins *What If* NHEFS Parity (Ch. 12-17) vs LIVE R
    # ==========================================================================
    @testset "What If NHEFS Chapters 12-17 Live R Parity" begin
        r_whatif = run_r_json(
            """
            suppressMessages({
                library(geepack)
                library(sandwich)
                library(AER)
                library(survival)
                library(jsonlite)
            })
            nhefs <- read.csv("$NHEFS_CSV")
            nhefs\$cens <- ifelse(is.na(nhefs\$wt82), 1, 0)
            nmv <- nhefs[!is.na(nhefs\$wt82), ]

            # Program 12.2: Unstabilised IPW MSM
            f122 <- glm(qsmk ~ sex + race + age + I(age^2) + as.factor(education) +
                        smokeintensity + I(smokeintensity^2) + smokeyrs + I(smokeyrs^2) +
                        as.factor(exercise) + as.factor(active) + wt71 + I(wt71^2),
                        family = binomial(), data = nmv)
            p_obs <- ifelse(nmv\$qsmk == 0, 1 - predict(f122, type = "response"), predict(f122, type = "response"))
            nmv\$w <- 1 / p_obs
            m122 <- geeglm(wt82_71 ~ qsmk, data = nmv, weights = w, id = seqn, corstr = "independence")

            # Program 12.3: Stabilised IPW MSM
            pn <- predict(glm(qsmk ~ 1, family = binomial(), data = nmv), type = "response")
            pd <- predict(f122, type = "response")
            nmv\$sw <- ifelse(nmv\$qsmk == 0, (1 - pn) / (1 - pd), pn / pd)
            m123 <- geeglm(wt82_71 ~ qsmk, data = nmv, weights = sw, id = seqn, corstr = "independence")

            # Program 12.4: Continuous treatment quadratic dose-response MSM
            nmv_s <- subset(nmv, smokeintensity <= 25)
            fden_c <- lm(smkintensity82_71 ~ sex + race + age + I(age^2) + as.factor(education) +
                         smokeintensity + I(smokeintensity^2) + smokeyrs + I(smokeyrs^2) +
                         as.factor(exercise) + as.factor(active) + wt71 + I(wt71^2), data = nmv_s)
            fnum_c <- lm(smkintensity82_71 ~ 1, data = nmv_s)
            nmv_s\$sw_a <- dnorm(nmv_s\$smkintensity82_71, predict(fnum_c), summary(fnum_c)\$sigma) /
                          dnorm(nmv_s\$smkintensity82_71, predict(fden_c), summary(fden_c)\$sigma)
            m124 <- geeglm(wt82_71 ~ smkintensity82_71 + I(smkintensity82_71^2),
                           data = nmv_s, weights = sw_a, id = seqn, corstr = "independence")

            # Program 12.5: Stabilised IPW logistic MSM (death ~ qsmk)
            m125 <- geeglm(death ~ qsmk, data = nmv, weights = sw, id = seqn,
                           family = binomial(), corstr = "independence")

            # Program 12.6: Effect-modification MSM by sex
            pn_sex <- predict(glm(qsmk ~ sex, family = binomial(), data = nmv), type = "response")
            nmv\$sw_sex <- ifelse(nmv\$qsmk == 0, (1 - pn_sex) / (1 - pd), pn_sex / pd)
            m126 <- geeglm(wt82_71 ~ qsmk + sex + I(qsmk * sex), data = nmv,
                           weights = sw_sex, id = seqn, corstr = "independence")

            # Program 12.7: Combined treatment + censoring IPCW on full NHEFS
            fden_a_all <- glm(qsmk ~ sex + race + age + I(age^2) + as.factor(education) +
                              smokeintensity + I(smokeintensity^2) + smokeyrs + I(smokeyrs^2) +
                              as.factor(exercise) + as.factor(active) + wt71 + I(wt71^2),
                              family = binomial(), data = nhefs)
            pd_a_all <- predict(fden_a_all, type = "response")
            pn_a_all <- predict(glm(qsmk ~ 1, family = binomial(), data = nhefs), type = "response")
            fden_c_all <- glm(cens ~ qsmk + sex + race + age + I(age^2) + as.factor(education) +
                              smokeintensity + I(smokeintensity^2) + smokeyrs + I(smokeyrs^2) +
                              as.factor(exercise) + as.factor(active) + wt71 + I(wt71^2),
                              family = binomial(), data = nhefs)
            pd_c_all <- 1 - predict(fden_c_all, type = "response")
            pn_c_all <- 1 - predict(glm(cens ~ qsmk, family = binomial(), data = nhefs), type = "response")
            nhefs\$sw_a <- ifelse(nhefs\$qsmk == 0, (1 - pn_a_all)/(1 - pd_a_all), pn_a_all/pd_a_all)
            nhefs\$sw_c <- ifelse(nhefs\$cens == 0, pn_c_all / pd_c_all, 0)
            nhefs\$sw <- nhefs\$sw_a * nhefs\$sw_c
            m127 <- geeglm(wt82_71 ~ qsmk, data = nhefs[nhefs\$cens == 0, ],
                           weights = sw, id = seqn, corstr = "independence")

            # Program 13.3: Parametric g-formula standardization with qsmk*smokeintensity
            f133 <- glm(wt82_71 ~ qsmk + sex + race + age + I(age^2) + as.factor(education) +
                        smokeintensity + I(smokeintensity^2) + smokeyrs + I(smokeyrs^2) +
                        as.factor(exercise) + as.factor(active) + wt71 + I(wt71^2) +
                        I(qsmk * smokeintensity), data = nhefs)
            d0 <- nhefs; d0\$qsmk <- 0
            d1 <- nhefs; d1\$qsmk <- 1
            gf_e0 <- mean(predict(f133, d0))
            gf_e1 <- mean(predict(f133, d1))

            # Program 14.3: Closed-form 1-param and 2-param SNMM g-estimation with IPCW
            cw_den <- glm(cens == 0 ~ qsmk + sex + race + age + I(age^2) + as.factor(education) +
                          smokeintensity + I(smokeintensity^2) + smokeyrs + I(smokeyrs^2) +
                          as.factor(exercise) + as.factor(active) + wt71 + I(wt71^2),
                          family = binomial(), data = nhefs)
            nhefs\$wc <- ifelse(nhefs\$cens == 0, 1 / predict(cw_den, type = "response"), NA)
            nc <- nhefs[nhefs\$cens == 0, ]
            logit_w <- glm(qsmk ~ sex + race + age + I(age^2) + as.factor(education) +
                           smokeintensity + I(smokeintensity^2) + smokeyrs + I(smokeyrs^2) +
                           as.factor(exercise) + as.factor(active) + wt71 + I(wt71^2),
                           data = nc, weights = wc, family = binomial())
            nc\$pq <- predict(logit_w, nc, type = "response")
            psi1_143 <- sum(nc\$wc * nc\$wt82_71 * (nc\$qsmk - nc\$pq)) / sum(nc\$wc * nc\$qsmk * (nc\$qsmk - nc\$pq))
            d2 <- nc\$wc * (nc\$qsmk - nc\$pq)
            lhs2 <- matrix(c(sum(nc\$qsmk * d2), sum(nc\$qsmk * nc\$smokeintensity * d2),
                             sum(nc\$qsmk * nc\$smokeintensity * d2), sum(nc\$qsmk * nc\$smokeintensity^2 * d2)), 2, 2)
            rhs2 <- c(sum(nc\$wt82_71 * d2), sum(nc\$wt82_71 * nc\$smokeintensity * d2))
            psi2_143 <- as.numeric(solve(lhs2, rhs2))

            # Program 15.2: Propensity score summary
            ps152 <- predict(fden_a_all, type = "response")

            # Program 16.2 & 16.5: 2SLS IV (univariate and conditional) via AER::ivreg + sandwich HC1
            niv <- nhefs[!is.na(nhefs\$wt82) & !is.na(nhefs\$price82), ]
            niv\$highprice <- ifelse(niv\$price82 >= 1.5, 1, 0)
            iv162 <- ivreg(wt82_71 ~ qsmk | highprice, data = niv)
            iv162_hc1 <- sqrt(diag(vcovHC(iv162, type = "HC1")))
            iv165 <- ivreg(wt82_71 ~ qsmk + sex + race + age + smokeintensity + smokeyrs +
                           as.factor(exercise) + as.factor(active) + wt71 |
                           highprice + sex + race + age + smokeintensity + smokeyrs +
                           as.factor(exercise) + as.factor(active) + wt71, data = niv)

            # Program 17.1, 17.3, 17.4: Survival curves (KM, IPW pooled logistic, g-formula)
            nhefs\$survtime <- ifelse(nhefs\$death == 0, 120, (nhefs\$yrdth - 83) * 12 + nhefs\$modth)
            km <- survfit(Surv(survtime, death) ~ qsmk, data = nhefs)
            km_s <- summary(km, times = c(12, 60, 120))

            # Expand person-months for Program 17.3 and 17.4
            idx_rep <- rep(seq_len(nrow(nhefs)), times = nhefs\$survtime)
            pm <- nhefs[idx_rep, ]
            pm\$time <- sequence(nhefs\$survtime) - 1
            pm\$timesq <- pm\$time^2
            pm\$event <- ifelse(pm\$time == pm\$survtime - 1 & pm\$death == 1, 1, 0)

            m173 <- glm(event == 0 ~ qsmk + I(qsmk * time) + I(qsmk * timesq) + time + timesq,
                        family = binomial(), weights = sw_a, data = pm)
            df0 <- data.frame(qsmk = 0, time = 0:119, timesq = (0:119)^2)
            df1 <- data.frame(qsmk = 1, time = 0:119, timesq = (0:119)^2)
            s173_0 <- cumprod(predict(m173, df0, type = "response"))
            s173_1 <- cumprod(predict(m173, df1, type = "response"))

            m174 <- glm(event == 0 ~ qsmk + I(qsmk * time) + I(qsmk * timesq) + time + timesq +
                        sex + race + age + I(age^2) + as.factor(education) + smokeintensity +
                        I(smokeintensity^2) + smokeyrs + I(smokeyrs^2) + as.factor(exercise) +
                        as.factor(active) + wt71 + I(wt71^2), family = binomial(), data = pm)
            # Compute g-formula survival curves at all 120 months
            X_base <- model.matrix(~ sex + race + age + I(age^2) + as.factor(education) +
                                   smokeintensity + I(smokeintensity^2) + smokeyrs + I(smokeyrs^2) +
                                   as.factor(exercise) + as.factor(active) + wt71 + I(wt71^2), data = nhefs)[, -1]
            b174 <- coef(m174)
            lp_l <- as.numeric(X_base %*% b174[7:length(b174)])
            t_vec <- 0:119
            lp0_t <- b174[1] + b174[5] * t_vec + b174[6] * t_vec^2
            lp1_t <- b174[1] + b174[2] + (b174[5] + b174[3]) * t_vec + (b174[6] + b174[4]) * t_vec^2
            s174_0 <- numeric(120); s174_1 <- numeric(120)
            for (i in seq_len(nrow(nhefs))) {
                s174_0 <- s174_0 + cumprod(plogis(lp0_t + lp_l[i]))
                s174_1 <- s174_1 + cumprod(plogis(lp1_t + lp_l[i]))
            }
            s174_0 <- s174_0 / nrow(nhefs); s174_1 <- s174_1 / nrow(nhefs)

            res <- list(
                p122_beta = as.numeric(coef(m122)),
                p122_se = as.numeric(coef(summary(m122))[, 2]),
                p122_w_max = max(nmv\$w),
                p123_beta = as.numeric(coef(m123)),
                p123_se = as.numeric(coef(summary(m123))[, 2]),
                p123_sw_mean = mean(nmv\$sw),
                p124_beta = as.numeric(coef(m124)),
                p124_se = as.numeric(coef(summary(m124))[, 2]),
                p125_beta = as.numeric(coef(m125)),
                p125_se = as.numeric(coef(summary(m125))[, 2]),
                p126_beta = as.numeric(coef(m126)),
                p126_se = as.numeric(coef(summary(m126))[, 2]),
                p127_beta = as.numeric(coef(m127)),
                p127_se = as.numeric(coef(summary(m127))[, 2]),
                p133_e0 = gf_e0,
                p133_e1 = gf_e1,
                p143_psi1 = psi1_143,
                p143_psi2 = psi2_143,
                p152_ps_mean = mean(ps152),
                p152_ps_min = min(ps152),
                p152_ps_max = max(ps152),
                p162_beta = as.numeric(coef(iv162)),
                p162_se_cl = as.numeric(coef(summary(iv162))[, 2]),
                p162_se_hc1 = as.numeric(iv162_hc1),
                p162_f1 = as.numeric(summary(iv162, diagnostics = TRUE)\$diagnostics[1, "statistic"]),
                p165_beta = as.numeric(coef(iv165))[1:2],
                p165_se_cl = as.numeric(coef(summary(iv165))[, 2])[1:2],
                p171_km = as.numeric(km_s\$surv),
                p173_s0_120 = s173_0[120],
                p173_s1_120 = s173_1[120],
                p174_s0_120 = s174_0[120],
                p174_s1_120 = s174_1[120]
            )
            cat("__JSON_START__\\n")
            cat(toJSON(res, auto_unbox = TRUE, digits = 12))
            """
        )

        # Now run EcologicalCausalInference.jl on the EXACT same NHEFS arrays!
        A_nmv = Float64[cols[:qsmk][i] for i in nmv_idx]
        Y_nmv = Float64[cols[:wt82_71][i] for i in nmv_idx]
        D_nmv = Float64[cols[:death][i] for i in nmv_idx]
        L_nmv = nhefs_L_matrix(cols, nmv_idx)

        # Program 12.2: Unstabilised IPW MSM
        j122 = fit_ipw_msm(A_nmv, Y_nmv, L_nmv; stabilized = false)
        @test isapprox(j122.coefficients, Float64.(r_whatif["p122_beta"]); atol = 1.0e-6)
        @test isapprox(j122.se, Float64.(r_whatif["p122_se"]); atol = 1.0e-6)
        @test isapprox(j122.diagnostics.max_weight, Float64(r_whatif["p122_w_max"]); atol = 1.0e-6)

        # Program 12.3: Stabilised IPW MSM
        j123 = fit_ipw_msm(A_nmv, Y_nmv, L_nmv; stabilized = true)
        @test isapprox(j123.coefficients, Float64.(r_whatif["p123_beta"]); atol = 1.0e-6)
        @test isapprox(j123.se, Float64.(r_whatif["p123_se"]); atol = 1.0e-6)
        @test isapprox(j123.diagnostics.mean_weight, Float64(r_whatif["p123_sw_mean"]); atol = 1.0e-6)

        # Program 12.4: Continuous treatment quadratic dose-response MSM
        A_s25 = Float64[cols[:smkintensity82_71][i] for i in s25_idx]
        Y_s25 = Float64[cols[:wt82_71][i] for i in s25_idx]
        L_s25 = nhefs_L_matrix(cols, s25_idx)
        j124 = fit_ipw_msm(A_s25, Y_s25, L_s25; treatment_type = :continuous, degree = 2, stabilized = true)
        @test isapprox(j124.coefficients, Float64.(r_whatif["p124_beta"]); atol = 1.0e-6)
        @test isapprox(j124.se, Float64.(r_whatif["p124_se"]); atol = 1.0e-6)

        # Program 12.5: Stabilised IPW logistic MSM (death ~ qsmk)
        j125 = fit_ipw_msm(A_nmv, D_nmv, L_nmv; outcome_family = :binomial, stabilized = true)
        @test isapprox(j125.coefficients, Float64.(r_whatif["p125_beta"]); atol = 1.0e-6)
        @test isapprox(j125.se, Float64.(r_whatif["p125_se"]); atol = 1.0e-6)

        # Program 12.6: Effect-modification MSM by sex
        sex_nmv = Float64[cols[:sex][i] for i in nmv_idx]
        j126 = fit_ipw_msm(A_nmv, Y_nmv, L_nmv; modifiers = sex_nmv, modifier_names = [:sex], stabilized = true)
        @test isapprox(j126.coefficients, Float64.(r_whatif["p126_beta"]); atol = 1.0e-6)
        @test isapprox(j126.se, Float64.(r_whatif["p126_se"]); atol = 1.0e-6)

        # Program 12.7: Combined treatment + censoring IPCW on full NHEFS
        A_all = Float64[cols[:qsmk][i] for i in all_idx]
        C_all = Float64[ismissing(cols[:wt82][i]) ? 1.0 : 0.0 for i in all_idx]
        Y_all = Any[cols[:wt82_71][i] for i in all_idx]
        L_all = nhefs_L_matrix(cols, all_idx)
        j127 = fit_ipw_msm(A_all, Y_all, L_all; censored = C_all, stabilized = true)
        @test isapprox(j127.coefficients, Float64.(r_whatif["p127_beta"]); atol = 1.0e-6)
        @test isapprox(j127.se, Float64.(r_whatif["p127_se"]); atol = 1.0e-6)

        # Program 13.3: Parametric g-formula standardization (col 9 = smokeintensity)
        j133 = fit_gformula(A_all, Y_all, L_all; interaction_cols = [9], censored = C_all, n_boot = 0)
        @test isapprox(j133.e_y0, Float64(r_whatif["p133_e0"]); atol = 1.0e-6)
        @test isapprox(j133.e_y1, Float64(r_whatif["p133_e1"]); atol = 1.0e-6)

        # Program 14.3: 1-param and 2-param SNMM g-estimation with IPCW
        j143_1 = fit_gestimation(A_all, Y_all, L_all; censored = C_all)
        @test isapprox(j143_1.psi[1], Float64(r_whatif["p143_psi1"]); atol = 1.0e-5)
        si_all = Float64[cols[:smokeintensity][i] for i in all_idx]
        j143_2 = fit_gestimation(A_all, Y_all, L_all; modifiers = si_all, censored = C_all)
        @test isapprox(j143_2.psi, Float64.(r_whatif["p143_psi2"]); atol = 1.0e-5)

        # Program 15.2: Propensity score summary
        j152 = estimate_propensity(A_all, L_all)
        @test isapprox(mean(j152.scores), Float64(r_whatif["p152_ps_mean"]); atol = 1.0e-6)
        @test isapprox(minimum(j152.scores), Float64(r_whatif["p152_ps_min"]); atol = 1.0e-6)
        @test isapprox(maximum(j152.scores), Float64(r_whatif["p152_ps_max"]); atol = 1.0e-6)

        # Program 16.2 & 16.5: 2SLS IV vs AER::ivreg + sandwich HC1
        Z_iv = Float64[Float64(cols[:price82][i]) >= 1.5 ? 1.0 : 0.0 for i in iv_idx]
        A_iv = Float64[cols[:qsmk][i] for i in iv_idx]
        Y_iv = Float64[cols[:wt82_71][i] for i in iv_idx]
        j162_cl = fit_iv_2sls(Z_iv, A_iv, Y_iv; vcov_type = :classical)
        j162_hc = fit_iv_2sls(Z_iv, A_iv, Y_iv; vcov_type = :hc1)
        @test isapprox(j162_cl.coefficients, Float64.(r_whatif["p162_beta"]); atol = 1.0e-6)
        @test isapprox(j162_cl.se, Float64.(r_whatif["p162_se_cl"]); atol = 1.0e-6)
        @test isapprox(j162_hc.se, Float64.(r_whatif["p162_se_hc1"]); atol = 1.0e-6)
        @test isapprox(j162_cl.first_stage_f, Float64(r_whatif["p162_f1"]); atol = 1.0e-5)

        # Program 16.5 conditional IV covariates: sex, race, age, smokeintensity, smokeyrs, exercise(1,2), active(1,2), wt71
        X165 = Matrix{Float64}(undef, length(iv_idx), 10)
        for (r, i) in enumerate(iv_idx)
            X165[r, 1] = Float64(cols[:sex][i])
            X165[r, 2] = Float64(cols[:race][i])
            X165[r, 3] = Float64(cols[:age][i])
            X165[r, 4] = Float64(cols[:smokeintensity][i])
            X165[r, 5] = Float64(cols[:smokeyrs][i])
            X165[r, 6] = Int(cols[:exercise][i]) == 1 ? 1.0 : 0.0
            X165[r, 7] = Int(cols[:exercise][i]) == 2 ? 1.0 : 0.0
            X165[r, 8] = Int(cols[:active][i]) == 1 ? 1.0 : 0.0
            X165[r, 9] = Int(cols[:active][i]) == 2 ? 1.0 : 0.0
            X165[r, 10] = Float64(cols[:wt71][i])
        end
        j165 = fit_iv_2sls(Z_iv, A_iv, Y_iv; X = X165, vcov_type = :classical)
        @test isapprox(j165.coefficients[1:2], Float64.(r_whatif["p165_beta"]); atol = 1.0e-5)
        @test isapprox(j165.se[1:2], Float64.(r_whatif["p165_se_cl"]); atol = 1.0e-5)

        # Program 17.1, 17.3, 17.4: Survival curves
        death_all = Float64[cols[:death][i] for i in all_idx]
        surv_t = Int[
            death_all[i] == 0.0 ? 120 : Int((Float64(cols[:yrdth][i]) - 83.0) * 12.0 + Float64(cols[:modth][i]))
                for i in all_idx
        ]
        j171 = fit_causal_survival_ipw(surv_t, death_all, A_all; max_time = 120, method = :kaplan_meier)
        km_r = Float64.(r_whatif["p171_km"])
        # R survfit returns strata qsmk=0 (times 12, 60, 120) then qsmk=1 (times 12, 60, 120)
        @test isapprox([j171.surv_control[12], j171.surv_control[60], j171.surv_control[120]], km_r[1:3]; atol = 1.0e-10)
        @test isapprox([j171.surv_treated[12], j171.surv_treated[60], j171.surv_treated[120]], km_r[4:6]; atol = 1.0e-10)

        j173 = fit_causal_survival_ipw(surv_t, death_all, A_all, L_all; max_time = 120, method = :pooled_logistic, stabilized = true)
        @test isapprox(j173.surv_control[120], Float64(r_whatif["p173_s0_120"]); atol = 1.0e-5)
        @test isapprox(j173.surv_treated[120], Float64(r_whatif["p173_s1_120"]); atol = 1.0e-5)

        j174 = fit_causal_survival_gformula(surv_t, death_all, A_all, L_all; max_time = 120)
        @test isapprox(j174.surv_control[120], Float64(r_whatif["p174_s0_120"]); atol = 1.0e-5)
        @test isapprox(j174.surv_treated[120], Float64(r_whatif["p174_s1_120"]); atol = 1.0e-5)
    end

    # ==========================================================================
    # 2. CRAN R `dagitty` Exact Set-Equality Parity
    # ==========================================================================
    @testset "CRAN R dagitty Parity (d-separation, minimal/canonical backdoor, implications)" begin
        r_dag = run_r_json(
            """
            suppressMessages({ library(dagitty); library(jsonlite) })
            g1 <- dagitty('dag { Z1 -> X; Z1 -> Z2; Z2 -> Y; P -> Y; X -> M; M -> Y; M -> C }')
            g2 <- dagitty('dag { U1 -> X; U1 -> M; U2 -> M; U2 -> Y; X -> Y }')
            # Shrier (2008) / Pearl Fig. 3.8 classic graph
            g3 <- dagitty('dag { Z1 -> Z3; Z1 -> X; Z2 -> Z3; Z2 -> Y; Z3 -> X; Z3 -> Y; X -> W; W -> Y }')

            to_list <- function(sets) unname(lapply(sets, function(s) as.character(s)))
            res <- list(
                g1_min = to_list(adjustmentSets(g1, "X", "Y", type = "minimal")),
                g1_can = to_list(adjustmentSets(g1, "X", "Y", type = "canonical")),
                g2_min = to_list(adjustmentSets(g2, "X", "Y", type = "minimal")),
                g2_can = to_list(adjustmentSets(g2, "X", "Y", type = "canonical")),
                g3_min = to_list(adjustmentSets(g3, "X", "Y", type = "minimal")),
                g3_can = to_list(adjustmentSets(g3, "X", "Y", type = "canonical")),
                g3_dsep1 = dseparated(g3, "Z1", "Z2", character(0)),
                g3_dsep2 = dseparated(g3, "Z1", "Z2", "Z3"),
                g3_dsep3 = dseparated(g3, "Z1", "Y", c("Z3", "X"))
            )
            cat("__JSON_START__\\n")
            cat(toJSON(res, auto_unbox = FALSE))
            """
        )

        function parse_sets(raw)
            vals = raw isa AbstractDict ? collect(values(raw)) : collect(raw)
            return Set(Set(Symbol.(String.(collect(s)))) for s in vals)
        end

        g1 = CausalDAG([:Z1 => :X, :Z1 => :Z2, :Z2 => :Y, :P => :Y, :X => :M, :M => :Y, :M => :C])
        g2 = CausalDAG([:U1 => :X, :U1 => :M, :U2 => :M, :U2 => :Y, :X => :Y])
        g3 = CausalDAG([:Z1 => :Z3, :Z1 => :X, :Z2 => :Z3, :Z2 => :Y, :Z3 => :X, :Z3 => :Y, :X => :W, :W => :Y])

        @test Set(Set.(minimal_backdoor_sets(g1, :X, :Y))) == parse_sets(r_dag["g1_min"])
        @test Set(canonical_adjustment_set(g1, :X, :Y)) == first(parse_sets(r_dag["g1_can"]))

        @test Set(Set.(minimal_backdoor_sets(g2, :X, :Y))) == parse_sets(r_dag["g2_min"])
        @test Set(canonical_adjustment_set(g2, :X, :Y)) == first(parse_sets(r_dag["g2_can"]))

        @test Set(Set.(minimal_backdoor_sets(g3, :X, :Y))) == parse_sets(r_dag["g3_min"])
        @test Set(canonical_adjustment_set(g3, :X, :Y)) == first(parse_sets(r_dag["g3_can"]))

        @test d_separated(g3, :Z1, :Z2) == Bool(r_dag["g3_dsep1"][1])
        @test d_separated(g3, :Z1, :Z2, [:Z3]) == Bool(r_dag["g3_dsep2"][1])
        @test d_separated(g3, :Z1, :Y, [:Z3, :X]) == Bool(r_dag["g3_dsep3"][1])
    end

    # ==========================================================================
    # 3. CRAN R `WeightIt`, `cobalt`, `did`, `Synth`, `mediation`, `sensemakr`, `EValue`
    # ==========================================================================
    @testset "CRAN R WeightIt, cobalt, did, Synth, mediation, sensemakr & EValue Parity" begin
        # Generate shared deterministic datasets in Julia and send to R for exact parity!
        rng = Xoshiro(202612)

        # (A) WeightIt + cobalt balance on NHEFS subset (first 300 uncensored rows)
        sub_idx = nmv_idx[1:300]
        A_w = Float64[cols[:qsmk][i] for i in sub_idx]
        Y_w = Float64[cols[:wt82_71][i] for i in sub_idx]
        L_w = hcat(
            Float64[cols[:age][i] for i in sub_idx],
            Float64[cols[:wt71][i] for i in sub_idx],
            Float64[cols[:smokeintensity][i] for i in sub_idx],
        )

        # (B) Staggered DiD balanced panel: 60 units x 5 periods, cohorts g=3, g=4, never=0
        N_did = 60
        T_did = 5
        did_u = Int[]; did_t = Int[]; did_g = Int[]; did_y = Float64[]
        for i in 1:N_did
            g = i <= 20 ? 3 : (i <= 40 ? 4 : 0)
            ui = randn(rng)
            for t in 1:T_did
                eff = (g > 0 && t >= g) ? (2.0 + 0.5 * (t - g) + (g == 4 ? 1.0 : 0.0)) : 0.0
                push!(did_u, i); push!(did_t, t); push!(did_g, g)
                push!(did_y, 5.0 + ui + 0.3 * t + eff + 0.5 * randn(rng))
            end
        end

        # (C) Synthetic Control panel: 12 periods (8 pre, 4 post), 1 treated + 6 donors
        T_sc = 12; J_sc = 6
        F_sc = hcat(collect(1.0:T_sc) .* 0.4, cos.(collect(1.0:T_sc) ./ 2.0))
        load_sc = randn(rng, J_sc, 2)
        Y0_sc = F_sc * load_sc' .+ 0.1 .* randn(rng, T_sc, J_sc)
        w_sc_true = [0.4, 0.35, 0.25, 0.0, 0.0, 0.0]
        y1_sc = Y0_sc * w_sc_true .+ vcat(zeros(8), fill(2.5, 4))

        # (D) Linear mediation dataset (n = 400)
        n_m = 400
        Lm_c = randn(rng, n_m)
        Am_c = Float64.(rand(rng, n_m) .< 0.5)
        Mm_c = 0.5 .+ 1.2 .* Am_c .+ 0.7 .* Lm_c .+ 0.8 .* randn(rng, n_m)
        Ym_c = 1.0 .+ 1.4 .* Am_c .+ 1.8 .* Mm_c .+ 0.5 .* Lm_c .+ 0.9 .* randn(rng, n_m)

        payload_path = tempname() * ".json"
        write(
            payload_path,
            JSON.json(
                Dict(
                    "A_w" => A_w, "Y_w" => Y_w, "L1_w" => L_w[:, 1], "L2_w" => L_w[:, 2], "L3_w" => L_w[:, 3],
                    "did_u" => did_u, "did_t" => did_t, "did_g" => did_g, "did_y" => did_y,
                    "y1_sc" => y1_sc, "Y0_sc" => [Y0_sc[:, j] for j in 1:J_sc],
                    "Am" => Am_c, "Mm" => Mm_c, "Ym" => Ym_c, "Lm" => Lm_c,
                )
            ),
        )

        r_cran = try
            run_r_json(
                """
                suppressMessages({
                    library(jsonlite)
                    library(WeightIt)
                    library(MatchIt)
                    library(cobalt)
                    library(did)
                    library(Synth)
                    library(mediation)
                    library(sensemakr)
                    library(EValue)
                })
                d <- fromJSON("$payload_path")

                # 1. WeightIt + MatchIt + cobalt
                df_w <- data.frame(A = d\$A_w, Y = d\$Y_w, L1 = d\$L1_w, L2 = d\$L2_w, L3 = d\$L3_w)
                w_out <- weightit(A ~ L1 + L2 + L3, data = df_w, method = "glm", estimand = "ATE", stabilize = TRUE)
                bt <- bal.tab(w_out, un = TRUE, s.d.denom = "pooled", disp.v.ratio = TRUE, disp.bal.tab = FALSE)
                m_out <- matchit(A ~ L1 + L2 + L3, data = df_w, method = "nearest", distance = "glm", replace = TRUE)
                md <- match.data(m_out)
                m_att <- mean(md\$Y[md\$A == 1]) - weighted.mean(md\$Y[md\$A == 0], md\$weights[md\$A == 0])

                # 2. Callaway & Sant'Anna `did`
                df_did <- data.frame(id = d\$did_u, time = d\$did_t, g = d\$did_g, y = d\$did_y)
                cs_out <- att_gt(yname = "y", tname = "time", idname = "id", gname = "g",
                                 data = df_did, control_group = "nevertreated",
                                 bstrap = FALSE, cband = FALSE, est_method = "reg")
                agg_grp <- aggte(cs_out, type = "group", bstrap = FALSE)
                agg_sim <- aggte(cs_out, type = "simple", bstrap = FALSE)
                agg_dyn <- aggte(cs_out, type = "dynamic", bstrap = FALSE)

                # 3. Abadie `Synth` (equal V on pre-treatment outcomes, tight ipop tolerance)
                Y0 <- if (is.list(d\$Y0_sc)) do.call(cbind, d\$Y0_sc) else t(d\$Y0_sc)
                y1 <- as.numeric(d\$y1_sc)
                X1 <- matrix(y1[1:8], ncol = 1)
                X0 <- Y0[1:8, , drop = FALSE]
                sc_r <- synth(X1 = X1, X0 = X0, Z1 = X1, Z0 = X0, custom.v = rep(1/8, 8),
                              Margin.ipop = 1e-8, Sigf.ipop = 10)
                w_sc <- as.numeric(sc_r\$solution.w)
                synth_r <- as.numeric(Y0 %*% w_sc)

                # 4. Mediation (Imai-Keele-Tingley) with fine sensitivity grid
                df_m <- data.frame(A = d\$Am, M = d\$Mm, Y = d\$Ym, L = d\$Lm)
                fm <- lm(M ~ A + L, data = df_m)
                fy <- lm(Y ~ A + M + L, data = df_m)
                med_out <- mediate(fm, fy, treat = "A", mediator = "M", sims = 200)
                sens_out <- medsens(med_out, rho.by = 0.005)

                # 5. sensemakr & EValue
                sm_r2 <- partial_r2(3.5, 120)
                sm_rvq <- robustness_value(3.5, 120, q = 1, alpha = 1)
                sm_rvqa <- robustness_value(3.5, 120, q = 1, alpha = 0.05)
                ev_rr <- as.numeric(evalues.RR(3.2, lo = 1.8, hi = 5.6)[2, 1:2])

                bal_rows <- c("L1", "L2", "L3")
                res <- list(
                    wi_weights = as.numeric(w_out\$weights),
                    matchit_att = as.numeric(m_att),
                    cobalt_smd_un = as.numeric(bt\$Balance[bal_rows, "Diff.Un"]),
                    cobalt_smd_adj = as.numeric(bt\$Balance[bal_rows, "Diff.Adj"]),
                    did_att = as.numeric(cs_out\$att),
                    did_se = as.numeric(cs_out\$se),
                    did_group_overall = as.numeric(agg_grp\$overall.att),
                    did_group_overall_se = as.numeric(agg_grp\$overall.se),
                    did_simple_overall = as.numeric(agg_sim\$overall.att),
                    did_dyn_e = as.numeric(agg_dyn\$egt),
                    did_dyn_att = as.numeric(agg_dyn\$att.egt),
                    sc_w = w_sc,
                    sc_post_att = mean(y1[9:12] - synth_r[9:12]),
                    med_acme = as.numeric(med_out\$d0),
                    med_ade = as.numeric(med_out\$z0),
                    med_te = as.numeric(med_out\$tau.coef),
                    med_rho_zero = as.numeric(sens_out\$err.cr.d),
                    sm_r2 = sm_r2,
                    sm_rvq = sm_rvq,
                    sm_rvqa = sm_rvqa,
                    ev_rr = ev_rr
                )
                cat("__JSON_START__\\n")
                cat(toJSON(res, auto_unbox = TRUE, digits = 12))
                """
            )
        finally
            rm(payload_path; force = true)
        end

        # Compare WeightIt, MatchIt & cobalt
        j_ipw = fit_ipw_msm(A_w, Y_w, L_w; stabilized = true)
        @test isapprox(j_ipw.weights, Float64.(r_cran["wi_weights"]); atol = 1.0e-5)
        bt_un = balance_table(A_w, L_w; sd_denom = :pooled)
        bt_adj = balance_table(A_w, L_w; weights = j_ipw.weights, sd_denom = :pooled)
        @test isapprox([r.smd for r in bt_un.rows], Float64.(r_cran["cobalt_smd_un"]); atol = 1.0e-5)
        @test isapprox([r.smd for r in bt_adj.rows], Float64.(r_cran["cobalt_smd_adj"]); atol = 1.0e-4)
        j_match = match_units(A_w, L_w; method = :propensity, replace = true)
        j_matt = estimate_matched_effect(j_match, Y_w).att
        @test isapprox(j_matt, Float64(r_cran["matchit_att"]); atol = 1.0e-4)

        # Compare Callaway & Sant'Anna `did`
        j_did = fit_staggered_did(did_y, did_u, did_t, did_g; control_group = :never_treated, est_method = :reg, base_period = :varying)
        @test isapprox([x.att for x in j_did.group_time], Float64.(r_cran["did_att"]); atol = 1.0e-10)
        @test isapprox([x.se for x in j_did.group_time], Float64.(r_cran["did_se"]); atol = 1.0e-6)
        @test isapprox(j_did.overall_att, Float64(r_cran["did_group_overall"]); atol = 1.0e-10)
        @test isapprox(j_did.overall_se, Float64(r_cran["did_group_overall_se"]); atol = 1.0e-5)
        @test isapprox(j_did.simple_att, Float64(r_cran["did_simple_overall"]); atol = 1.0e-10)
        for (e_val, r_att) in zip(Int.(r_cran["did_dyn_e"]), Float64.(r_cran["did_dyn_att"]))
            @test isapprox(j_did.dynamic_att[e_val][1], r_att; atol = 1.0e-10)
        end

        # Compare Abadie `Synth` (identical standardised X1/X0 predictor weighting)
        j_sc = fit_synthetic_control(
            y1_sc, Y0_sc, collect(1:8);
            X1 = y1_sc[1:8], X0 = Y0_sc[1:8, :], v_weights = fill(1.0 / 8.0, 8)
        )
        @test isapprox(j_sc.post_att, Float64(r_cran["sc_post_att"]); atol = 1.0e-4)
        @test isapprox(j_sc.donor_weights, Float64.(r_cran["sc_w"]); atol = 1.0e-3)

        # Compare `mediation` & `medsens`
        j_med = fit_causal_mediation(Am_c, Mm_c, Ym_c, Lm_c; interaction = false, n_boot = 0)
        @test isapprox(j_med.nie_control, Float64(r_cran["med_acme"]); atol = 0.08)
        @test isapprox(j_med.nde_control, Float64(r_cran["med_ade"]); atol = 0.08)
        @test isapprox(j_med.total_effect, Float64(r_cran["med_te"]); atol = 0.1)
        @test isapprox(j_med.sensitivity.rho_zero, Float64(r_cran["med_rho_zero"]); atol = 0.006)

        # Compare `sensemakr` & `EValue`
        j_ovb = ovb_sensitivity(3.5 * 0.4, 0.4, 120)
        @test isapprox(j_ovb.r2yd_x, Float64(r_cran["sm_r2"]); atol = 1.0e-10)
        @test isapprox(j_ovb.rv_q, Float64(r_cran["sm_rvq"]); atol = 1.0e-10)
        @test isapprox(j_ovb.rv_qa, Float64(r_cran["sm_rvqa"]); atol = 1.0e-10)

        j_ev = e_value(3.2; lo = 1.8, hi = 5.6, measure = :rr)
        @test isapprox(j_ev.point, Float64(r_cran["ev_rr"][1]); atol = 1.0e-10)
        @test isapprox(j_ev.ci_bound, Float64(r_cran["ev_rr"][2]); atol = 1.0e-10)
    end

    # ==========================================================================
    # 4. Live Python `statsmodels` & `dowhy` Parity (NHEFS + Graphical ID)
    # ==========================================================================
    @testset "Python statsmodels & dowhy Live Parity" begin
        py_res = run_py_json(
            """
            import json
            import networkx as nx
            import numpy as np
            import pandas as pd
            import statsmodels.api as sm
            import statsmodels.formula.api as smf
            if not hasattr(nx.algorithms, "d_separated"):
                nx.algorithms.d_separated = nx.algorithms.d_separation.is_d_separator
            from dowhy import CausalModel

            nhefs = pd.read_csv("$NHEFS_CSV")
            nmv = nhefs.dropna(subset=["wt82"]).copy()
            # Python What If Ch. 12.3 stabilised IPW with statsmodels
            formula = ("qsmk ~ sex + race + age + I(age**2) + C(education) + "
                       "smokeintensity + I(smokeintensity**2) + smokeyrs + I(smokeyrs**2) + "
                       "C(exercise) + C(active) + wt71 + I(wt71**2)")
            den = smf.glm(formula, data=nmv, family=sm.families.Binomial()).fit()
            pd_p = den.predict(nmv)
            pn_p = nmv["qsmk"].mean()
            sw = np.where(nmv["qsmk"] == 1, pn_p / pd_p, (1 - pn_p) / (1 - pd_p))
            wls = smf.wls("wt82_71 ~ qsmk", data=nmv, weights=sw).fit(cov_type="HC0")

            # DoWhy backdoor & frontdoor identification check
            df_dummy = pd.DataFrame({"X": [0, 1, 0, 1], "M": [0, 1, 1, 0], "Y": [0, 1, 0, 1], "U": [0, 1, 0, 1]})
            gml_fd = 'graph [ directed 1 node [ id "X" label "X" ] node [ id "M" label "M" ] node [ id "Y" label "Y" ] node [ id "U" label "U" ] edge [ source "X" target "M" ] edge [ source "M" target "Y" ] edge [ source "U" target "X" ] edge [ source "U" target "Y" ] ]'
            cm = CausalModel(data=df_dummy[["X", "M", "Y"]], treatment="X", outcome="Y", graph=gml_fd)
            ident = cm.identify_effect(proceed_when_unidentifiable=False)
            fd_vars = list(ident.get_frontdoor_variables())

            out = {
                "py_p123_beta": [float(wls.params["Intercept"]), float(wls.params["qsmk"])],
                "py_p123_se_hc0": [float(wls.bse["Intercept"]), float(wls.bse["qsmk"])],
                "dowhy_frontdoor_vars": fd_vars,
            }
            print("__JSON_START__")
            print(json.dumps(out))
            """
        )

        A_nmv = Float64[cols[:qsmk][i] for i in nmv_idx]
        Y_nmv = Float64[cols[:wt82_71][i] for i in nmv_idx]
        L_nmv = nhefs_L_matrix(cols, nmv_idx)
        j123 = fit_ipw_msm(A_nmv, Y_nmv, L_nmv; stabilized = true, vcov_type = :hc0)
        @test isapprox(j123.coefficients, Float64.(py_res["py_p123_beta"]); atol = 1.0e-6)
        @test isapprox(j123.se, Float64.(py_res["py_p123_se_hc0"]); atol = 1.0e-6)

        fd_admg = ADMG([:X, :M, :Y], [:X => :M, :M => :Y], [(:X, :Y)])
        @test frontdoor_sets(fd_admg, :X, :Y) == [Symbol.(py_res["dowhy_frontdoor_vars"])]
    end

    # ==========================================================================
    # 5. Exact Pearl (2009) *Causality* Book Examples
    # ==========================================================================
    @testset "Exact Pearl (2009) Causality Book Benchmarks" begin
        # Ch. 8.2.6 Cholestyramine: [0.392, 0.780] exact rational & JuMP LP parity
        chol = (
            p00_0 = 919 // 1000, p01_0 = 0 // 1000, p10_0 = 81 // 1000, p11_0 = 0 // 1000,
            p00_1 = 315 // 1000, p01_1 = 139 // 1000, p10_1 = 73 // 1000, p11_1 = 473 // 1000,
        )
        bp_c = balke_pearl_bounds(chol)
        bp_c_lp = balke_pearl_bounds(chol; optimizer = HiGHS.Optimizer)
        @test bp_c.ate_lower == 392 // 1000 && bp_c.ate_upper == 780 // 1000
        @test isapprox(bp_c_lp.ate_lower, 0.392; atol = 1.0e-10)
        @test isapprox(bp_c_lp.ate_upper, 0.78; atol = 1.0e-10)

        # Ch. 8.3 PeptAid: [-0.23, -0.15]
        pept = (
            p00_0 = 32 // 100, p01_0 = 32 // 100, p10_0 = 4 // 100, p11_0 = 32 // 100,
            p00_1 = 2 // 100, p01_1 = 17 // 100, p10_1 = 67 // 100, p11_1 = 14 // 100,
        )
        bp_p = balke_pearl_bounds(pept)
        @test bp_p.ate_lower == -23 // 100 && bp_p.ate_upper == -15 // 100

        # Ch. 3.3.3 Smoking-Tar-Cancer front-door + Shpitser-Pearl ID + Bow-arc hedge
        bow = ADMG([:X, :Y], [:X => :Y], [(:X, :Y)])
        @test !identify_causal_effect(bow, :X, :Y).identifiable
        fd = ADMG([:X, :M, :Y], [:X => :M, :M => :Y], [(:X, :Y)])
        @test identify_causal_effect(fd, :X, :Y).identifiable
    end
end
println("ALL LIVE CROSS-LANGUAGE PARITY CHECKS PASSED!")
