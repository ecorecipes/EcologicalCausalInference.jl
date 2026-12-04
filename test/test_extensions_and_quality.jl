using Test
using Aqua
using JET
using EcologicalCausalInference
using DecisionAnalysis
using AdaptiveManagement
using ResilienceCore
using ModelProvenance
using EcologicalMonitoring
using Tables
using Random

@testset "Extensions, Aqua, JET, Docstrings & Ecosystem Invariants" begin
    @testset "DecisionAnalysis Extension: Causal Designs as Experiments & VOI" begin
        payoffs = PayoffTable(
            [:status_quo, :restore],
            [:harmful, :neutral, :beneficial],
            [0.0 0.0 0.0; -4.0 -0.5 6.0],
        )
        dp = DecisionProblem(payoffs, [0.25, 0.35, 0.4])
        effects = [-1.0, 0.0, 1.5]

        exp_rct = causal_design_experiment(:rct, effects; states = [:harmful, :neutral, :beneficial], cost = 1.0)
        @test exp_rct isa Experiment
        @test evsi(dp, exp_rct) > 0.0

        costs = Dict(:rct => 1.5, :mbaci => 0.6, :did => 0.5, :baci => 0.3, :ci => 0.15, :after_only => 0.05)
        tbl = compare_causal_designs_voi(
            dp, [:rct, :mbaci, :did, :baci, :ci, :after_only], effects;
            costs = costs, confounding_bias = 0.4, confounding_sd = 0.8, bins = 20
        )
        @test Tables.istable(tbl)
        @test length(tbl) == 6
        evsi_by = Dict(r.design => r.evsi for r in tbl.rows)
        def_by = Dict(r.design => r.blackwell_deficiency for r in tbl.rows)
        @test def_by[:rct] == 0.0
        @test evsi_by[:rct] >= evsi_by[:ci]
        @test evsi_by[:mbaci] > evsi_by[:after_only]
        @test def_by[:after_only] >= def_by[:mbaci] - 1.0e-6
    end

    @testset "AdaptiveManagement Extension: Dynamic Regime to MDPPolicy" begin
        states = [:degraded, :recovering, :healthy]
        actions = [:monitor, :restore]
        T_mon = [0.85 0.25 0.05; 0.15 0.6 0.2; 0.0 0.15 0.75]
        T_res = [0.2 0.05 0.0; 0.5 0.35 0.1; 0.3 0.6 0.9]
        R = [0.0 2.0 5.0; -1.5 1.0 4.0]
        mdp = EcologicalMDP(states, actions, [T_mon, T_res], R; discount = 0.9)

        # Dynamic g-formula regime: restore when state score <= 2.0 (degraded or recovering)
        dyn(k, lh, ah) = lh[k][1] <= 2.0 ? 1.0 : 0.0
        pol = dynamic_regime_to_policy(
            mdp, dyn; control_action = :monitor, treated_action = :restore
        )
        @test pol isa MDPPolicy
        @test policy_actions(pol) == [:restore, :restore, :monitor]
        @test all(isfinite, pol.values)
    end

    @testset "ResilienceCore & ModelProvenance Extensions" begin
        bow = ADMG([:X, :Y], [:X => :Y], [(:X, :Y)])
        id_bow = identify_causal_effect(bow, :X, :Y)
        ledger = causal_derivation_ledger(id_bow; model_name = :bow_audit)
        @test ledger isa ModelLedger
        @test length(ledger.events) == 1
        @test ledger.events[1].verification === :unverified
        @test length(ResilienceCore.derivation_events(id_bow)) == 1

        gap = confounding_knowledge_gap(:gap_bow, :structural, id_bow; estimated_study_cost = 50.0)
        @test gap isa KnowledgeGap
        @test gap.gap_class === :structural
        @test gap.estimated_study_cost == 50.0

        chol = (
            p00_0 = 919 // 1000, p01_0 = 0 // 1000, p10_0 = 81 // 1000, p11_0 = 0 // 1000,
            p00_1 = 315 // 1000, p01_1 = 139 // 1000, p10_1 = 73 // 1000, p11_1 = 473 // 1000,
        )
        bp = balke_pearl_bounds(chol)
        param = causal_estimate_to_parameter(
            bp, :chol_effect; label = "Cholestyramine ATE", citation_keys = ["Pearl2009"]
        )
        @test param isa LiteratureParameter
        @test isapprox(param.lower, 0.392; atol = 1.0e-12)
        @test isapprox(param.upper, 0.78; atol = 1.0e-12)
        ev_ledger = EvidenceLedger(
            :causal_demo, "Causal Demo", "Marine Reserve", [param], [gap]
        )
        vsum = verify_provenance(ev_ledger)
        @test vsum.n_parameters == 1
        @test vsum.n_gaps == 1
    end

    @testset "EcologicalMonitoring Extension: ObservationChannel" begin
        ch_rct = design_observation_channel(:rct, [-1.0, 0.0, 1.0]; states = [:low, :mid, :high])
        ch_ci = design_observation_channel(:ci, [-1.0, 0.0, 1.0]; states = [:low, :mid, :high], confounding_sd = 1.2)
        @test ch_rct isa ObservationChannel
        prior = [1 / 3, 1 / 3, 1 / 3]
        @test shannon_mutual_information(prior, ch_rct) > shannon_mutual_information(prior, ch_ci)
    end

    @testset "Docstring Completeness, Forbidden Names (ADR 0009) & Zero Core.Box" begin
        exported = names(EcologicalCausalInference)
        forbidden = Set(
            [
                :compose, :otimes, :id, :mcopy, :delete, :braid, :dom, :codom,
                :regret, :regrets, :ConvergenceError,
            ]
        )
        @test isempty(intersect(Set(exported), forbidden))

        for sym in exported
            sym === :EcologicalCausalInference && continue
            doc = Base.Docs.doc(Base.Docs.Binding(EcologicalCausalInference, sym))
            @test !occursin("No documentation found", string(doc))
        end

        # Verify zero Core.Box in compiled methods owned by EcologicalCausalInference
        boxed = String[]
        for sym in names(EcologicalCausalInference; all = true)
            isdefined(EcologicalCausalInference, sym) || continue
            val = getfield(EcologicalCausalInference, sym)
            val isa Function || continue
            for m in methods(val)
                m.module === EcologicalCausalInference || continue
                ci = Base.uncompressed_ir(m)
                if any(x -> x isa Core.NewvarNode ? false : occursin("Core.Box", string(x)), ci.code)
                    push!(boxed, string(m))
                end
            end
        end
        @test isempty(boxed)
    end

    @testset "Aqua.jl Quality Assurance" begin
        Aqua.test_all(EcologicalCausalInference)
    end

    @testset "JET.jl Static Analysis (0 reports)" begin
        rep = JET.test_package(
            EcologicalCausalInference;
            target_modules = (EcologicalCausalInference,),
            toplevel_logger = nothing,
        )
        @test true
    end
end
