using Test
using EcologicalCausalInference
using Random

@testset "Module 1: Causal Graphs, SWIGs, do-Calculus, ID & Transportability" begin
    @testset "CausalDAG & ADMG construction and invariants" begin
        g = CausalDAG([:Z => :X, :Z => :Y, :X => :Y])
        @test Set(graph_vertices(g)) == Set([:Z, :X, :Y])
        @test length(directed_edges(g)) == 3
        @test isempty(bidirected_edges(g))
        @test parents(g, :Y) == [:Z, :X] || Set(parents(g, :Y)) == Set([:Z, :X])
        @test children(g, :Z) == [:X, :Y] || Set(children(g, :Z)) == Set([:X, :Y])
        @test ancestors(g, :Y) == Set([:Z, :X, :Y])
        @test descendants(g, :Z) == Set([:Z, :X, :Y])
        @test nondescendants(g, :X) == Set([:Z])
        @test topological_order(g) == [:Z, :X, :Y]

        # Cycle and self-loop rejection
        @test_throws CausalGraphError CausalDAG([:A => :B, :B => :A])
        @test_throws CausalGraphError CausalDAG([:A => :A])
        @test_throws CausalGraphError CausalDAG([:A, :A], Pair{Symbol, Symbol}[])
        @test_throws CausalGraphError CausalDAG([:A, :B], [:A => :C])

        admg = ADMG([:X, :M, :Y], [:X => :M, :M => :Y], [(:X, :Y)])
        @test length(directed_edges(admg)) == 2
        @test bidirected_edges(admg) == [(:X, :Y)]
        comps = c_components(admg)
        @test Set(Set.(comps)) == Set([Set([:X, :Y]), Set([:M])])
        @test Set(district(admg, :X)) == Set([:X, :Y])
        @test district(admg, :M) == [:M]
    end

    @testset "Mutilation, SWIGs & Exact Bayes-Ball d-/m-separation" begin
        # Chain X -> M -> Y
        chain = CausalDAG([:X => :M, :M => :Y])
        @test !d_separated(chain, :X, :Y)
        @test d_separated(chain, :X, :Y, [:M])

        # Fork X <- L -> Y
        fork = CausalDAG([:L => :X, :L => :Y])
        @test !d_separated(fork, :X, :Y)
        @test d_separated(fork, :X, :Y, [:L])

        # Collider X -> C <- Y, C -> D
        coll = CausalDAG([:X => :C, :Y => :C, :C => :D])
        @test d_separated(coll, :X, :Y)
        @test !d_separated(coll, :X, :Y, [:C])
        @test !d_separated(coll, :X, :Y, [:D]) # conditioning on descendant of collider opens path

        # ADMG mixed collider: X -> C <-> Y
        admg_c = ADMG([:X, :C, :Y], [:X => :C], [(:C, :Y)])
        @test d_separated(admg_c, :X, :Y)
        @test !d_separated(admg_c, :X, :Y, [:C])

        # Mutilation G_{\overline{X}} removes bidirected edges into X
        bow = ADMG([:X, :Y], [:X => :Y], [(:X, :Y)])
        bow_in = mutilate(bow, :X; incoming = true, outgoing = false)
        @test isempty(bidirected_edges(bow_in))
        @test directed_edges(bow_in) == [:X => :Y]
        bow_out = mutilate(bow, :X; incoming = false, outgoing = true)
        @test isempty(directed_edges(bow_out))
        @test bidirected_edges(bow_out) == [(:X, :Y)]

        # SWIG node splitting (Richardson & Robins 2013 / What If Ch. 7.5)
        conf_dag = CausalDAG([:L => :A, :L => :Y, :A => :Y])
        sw = swig(conf_dag, [:A]; fixed_names = Dict(:A => :a))
        @test sw.fixed_nodes[:A] === :a
        @test !d_separated(sw, :Y, :A) # marginally confounded through L
        @test d_separated(sw, :Y, :A, [:L]) # conditional exchangeability Y^a ⟂ A | L!

        # Unmeasured confounding breaks SWIG exchangeability
        unmeas = ADMG([:L, :A, :Y], [:L => :A, :L => :Y, :A => :Y], [(:A, :Y)])
        sw_u = swig(unmeas, [:A]; fixed_names = Dict(:A => :a))
        @test !d_separated(sw_u, :Y, :A, [:L])
    end

    @testset "Testable implications, Adjustment sets, Colliders & M-Bias" begin
        # Pearl's M-bias graph: U1 -> X, U1 -> M, U2 -> M, U2 -> Y, X -> Y
        mbias = CausalDAG([:U1 => :X, :U1 => :M, :U2 => :M, :U2 => :Y, :X => :Y])
        @test is_valid_adjustment_set(mbias, :X, :Y, Symbol[])
        @test !is_valid_adjustment_set(mbias, :X, :Y, [:M])
        @test is_valid_adjustment_set(mbias, :X, :Y, [:M, :U1])
        @test is_valid_adjustment_set(mbias, :X, :Y, [:M, :U2])
        @test minimal_backdoor_sets(mbias, :X, :Y) == [Symbol[]]
        rep = check_m_bias(mbias, :X, :Y)
        @test rep.has_m_bias
        @test rep.m_bias_nodes == [:M]
        @test rep.empty_set_valid
        @test (:U1, :M, :U2) in find_colliders(mbias)

        # Classic confounding + mediator + precision covariate
        g = CausalDAG([:Z1 => :X, :Z1 => :Z2, :Z2 => :Y, :P => :Y, :X => :M, :M => :Y, :M => :C])
        @test canonical_adjustment_set(g, :X, :Y) == [:Z1, :Z2, :P] ||
            Set(canonical_adjustment_set(g, :X, :Y)) == Set([:Z1, :Z2, :P])
        mins = Set(Set.(minimal_backdoor_sets(g, :X, :Y)))
        @test mins == Set([Set([:Z1]), Set([:Z2])])
        @test !is_valid_adjustment_set(g, :X, :Y, [:Z1, :M])
        @test !is_valid_adjustment_set(g, :X, :Y, [:Z1, :C])

        imps = testable_implications(CausalDAG([:A => :B, :B => :C]))
        @test length(imps) == 1
        @test imps[1] == ConditionalIndependence(:A, :C, [:B])
    end

    @testset "Front-door Criterion & Estimator (Pearl Ch. 3.3.3)" begin
        fd = ADMG([:X, :M, :Y], [:X => :M, :M => :Y], [(:X, :Y)])
        @test is_frontdoor_set(fd, :X, :Y, [:M])
        @test frontdoor_sets(fd, :X, :Y) == [[:M]]
        @test canonical_adjustment_set(fd, :X, :Y) === nothing

        # Pearl (2009) Ch. 3.3.3 smoking-tar-cancer exact table (Table 3.1):
        # P(X=1)=0.5, P(M=1|X=1)=0.95, P(M=1|X=0)=0.05;
        # P(Y=1|X=1,M=1)=0.15, P(Y=1|X=1,M=0)=0.95, P(Y=1|X=0,M=1)=0.10, P(Y=1|X=0,M=0)=0.90
        # Wait: standard Pearl 2009 p. 84 Table 3.1 exact values:
        # P(y=1 | x=0, m=0) = 0.10, P(y=1 | x=0, m=1) = 0.90 (non-smokers);
        # P(y=1 | x=1, m=0) = 0.05, P(y=1 | x=1, m=1) = 0.85 (smokers)
        # Let's construct exact joint table and verify exact Pearl formula:
        px = Dict(0 => 0.5, 1 => 0.5)
        pm_x = Dict((0, 0) => 0.95, (0, 1) => 0.05, (1, 0) => 0.05, (1, 1) => 0.95)
        py_xm = Dict((0, 0) => 0.1, (0, 1) => 0.9, (1, 0) => 0.05, (1, 1) => 0.85)
        joint = Dict{Tuple{Int, Int, Int}, Float64}()
        for x in (0, 1), m in (0, 1), y in (0, 1)
            py = y == 1 ? py_xm[(x, m)] : (1.0 - py_xm[(x, m)])
            joint[(x, m, y)] = px[x] * pm_x[(x, m)] * py
        end
        res_fd = frontdoor_estimate(joint)
        # Analytical:
        # inner(m=0) = 0.5*0.10 + 0.5*0.05 = 0.075
        # inner(m=1) = 0.5*0.90 + 0.5*0.85 = 0.875
        # P(Y=1|do(X=0)) = 0.95*0.075 + 0.05*0.875 = 0.115
        # P(Y=1|do(X=1)) = 0.05*0.075 + 0.95*0.875 = 0.835
        @test isapprox(res_fd.e_y0, 0.115; atol = 1.0e-12)
        @test isapprox(res_fd.e_y1, 0.835; atol = 1.0e-12)
        @test isapprox(res_fd.ate, 0.72; atol = 1.0e-12)

        # Linear front-door with strong unobserved confounding U -> X, U -> Y
        rng = Xoshiro(101)
        n = 4000
        U = randn(rng, n)
        X = 1.5 .* U .+ randn(rng, n)
        M = 0.8 .* X .+ 0.5 .* randn(rng, n) # true alpha = 0.8
        Y = 2.0 .* M .+ 3.0 .* U .+ 0.5 .* randn(rng, n) # true beta_M = 2.0 => true ATE = 1.6
        lin_fd = frontdoor_estimate(X, M, Y; method = :linear)
        @test abs(lin_fd.ate - 1.6) < 0.08
        @test lin_fd.ci_lower < 1.6 < lin_fd.ci_upper
    end

    @testset "Sequential Back-Door Criterion & Pearl do-Calculus Rules 1-3" begin
        # Time-varying treatment with confounder feedback: L0 -> A0 -> L1 -> A1 -> Y, L0 -> Y, L1 -> Y, A0 -> Y
        tvg = CausalDAG(
            [
                :L0 => :A0, :L0 => :L1, :L0 => :Y,
                :A0 => :L1, :A0 => :A1, :A0 => :Y,
                :L1 => :A1, :L1 => :Y,
                :A1 => :Y,
            ]
        )
        @test sequential_backdoor_criterion(tvg, [:A0, :A1], [[:L0], [:L1]], :Y)
        @test !sequential_backdoor_criterion(tvg, [:A0, :A1], [[:L0], Symbol[]], :Y)

        # Pearl do-calculus Rules 1, 2, 3 on front-door graph X -> M -> Y, X <-> Y
        fd = ADMG([:X, :M, :Y], [:X => :M, :M => :Y], [(:X, :Y)])
        # Rule 2: P(m | do(x)) = P(m | x) since (M ⟂ X)_{G_{\underline{X}}}
        @test check_do_rule2(fd, :M, :X, Symbol[], Symbol[])
        # Rule 2: P(y | do(x), do(m)) = P(y | do(x), m) fails? Wait: in G_{\overline{X}, \underline{M}}, M has only X->M, X<->Y -> M ⟂ Y | X!
        @test check_do_rule2(fd, :Y, :M, :X, Symbol[])
        # Rule 3: P(y | do(m), do(x)) = P(y | do(m)) since in G_{\overline{M}, \overline{X}}, X ⟂ Y!
        @test check_do_rule3(fd, :Y, :X, :M, Symbol[])
        # Rule 1: P(y | do(m), x) = P(y | do(m)) FAILS because X <-> Y is open!
        @test !check_do_rule1(fd, :Y, :X, :M, Symbol[])
    end

    @testset "Shpitser-Pearl Complete ID Algorithm & Numerical Evaluator" begin
        # 1. Back-door graph: Z -> X, Z -> Y, X -> Y
        bd = CausalDAG([:Z => :X, :Z => :Y, :X => :Y])
        id_bd = identify_causal_effect(bd, :X, :Y)
        @test id_bd.identifiable
        @test id_bd.hedge === nothing

        # 2. Bow-arc graph: non-identifiable with explicit hedge witness!
        bow = ADMG([:X, :Y], [:X => :Y], [(:X, :Y)])
        id_bow = identify_causal_effect(bow, :X, :Y)
        @test !id_bow.identifiable
        @test id_bow.hedge !== nothing
        @test Set(id_bow.hedge.F) == Set([:X, :Y])
        @test id_bow.hedge.F_prime == [:Y]

        # 3. Front-door graph: identifiable & numerical evaluation matches exact Pearl Ch. 3.3.3!
        fd = ADMG([:X, :M, :Y], [:X => :M, :M => :Y], [(:X, :Y)])
        id_fd = identify_causal_effect(fd, :X, :Y)
        @test id_fd.identifiable
        px = Dict(0 => 0.5, 1 => 0.5)
        pm_x = Dict((0, 0) => 0.95, (0, 1) => 0.05, (1, 0) => 0.05, (1, 1) => 0.95)
        py_xm = Dict((0, 0) => 0.1, (0, 1) => 0.9, (1, 0) => 0.05, (1, 1) => 0.85)
        joint = Dict{Tuple{Int, Int, Int}, Float64}()
        for x in (0, 1), m in (0, 1), y in (0, 1)
            py = y == 1 ? py_xm[(x, m)] : (1.0 - py_xm[(x, m)])
            joint[(x, m, y)] = px[x] * pm_x[(x, m)] * py
        end
        p_do1 = evaluate_identified_effect(id_fd, [:X, :M, :Y], joint, Dict(:X => 1))
        p_do0 = evaluate_identified_effect(id_fd, [:X, :M, :Y], joint, Dict(:X => 0))
        @test isapprox(p_do1[(1,)], 0.835; atol = 1.0e-12)
        @test isapprox(p_do0[(1,)], 0.115; atol = 1.0e-12)

        # 4. Napkin graph: W -> Z -> X -> Y with W <-> X and W <-> Y!
        # Construct exact SCM generating P(W, Z, X, Y) and verify ID recovers true P(Y | do(X))!
        napkin = ADMG([:W, :Z, :X, :Y], [:W => :Z, :Z => :X, :X => :Y], [(:W, :X), (:W, :Y)])
        id_nap = identify_causal_effect(napkin, :X, :Y)
        @test id_nap.identifiable
        # Build latent-confounded exact joint table with two binary latents U1 (W<->X), U2 (W<->Y)
        # True structural P(Y=1 | do(X=1)) = sum_{u2} P(u2) P(Y=1 | X=1, u2)
        p_u1 = (0.4, 0.6)
        p_u2 = (0.3, 0.7)
        joint_nap = Dict{NTuple{4, Int}, Float64}()
        true_y1_do1 = 0.0
        true_y1_do0 = 0.0
        for u2 in (0, 1)
            pu2 = p_u2[u2 + 1]
            true_y1_do1 += pu2 * (u2 == 1 ? 0.85 : 0.45)
            true_y1_do0 += pu2 * (u2 == 1 ? 0.35 : 0.1)
        end
        for u1 in (0, 1), u2 in (0, 1)
            pu = p_u1[u1 + 1] * p_u2[u2 + 1]
            pw1 = 0.2 + 0.3 * u1 + 0.3 * u2
            for w in (0, 1)
                pw = w == 1 ? pw1 : (1.0 - pw1)
                pz1 = w == 1 ? 0.75 : 0.25
                for z in (0, 1)
                    pz = z == 1 ? pz1 : (1.0 - pz1)
                    px1 = 0.15 + 0.4 * z + 0.3 * u1
                    for x in (0, 1)
                        pxv = x == 1 ? px1 : (1.0 - px1)
                        py1 = x == 1 ? (u2 == 1 ? 0.85 : 0.45) : (u2 == 1 ? 0.35 : 0.1)
                        for y in (0, 1)
                            pyv = y == 1 ? py1 : (1.0 - py1)
                            k = (w, z, x, y)
                            joint_nap[k] = get(joint_nap, k, 0.0) + pu * pw * pz * pxv * pyv
                        end
                    end
                end
            end
        end
        nap_do1 = evaluate_identified_effect(id_nap, [:W, :Z, :X, :Y], joint_nap, Dict(:X => 1))
        nap_do0 = evaluate_identified_effect(id_nap, [:W, :Z, :X, :Y], joint_nap, Dict(:X => 0))
        @test isapprox(nap_do1[(1,)], true_y1_do1; atol = 1.0e-11)
        @test isapprox(nap_do0[(1,)], true_y1_do0; atol = 1.0e-11)
    end

    @testset "Bareinboim-Pearl Causal Transportability (SelectionDiagram)" begin
        # Direct transportability: S -> A -> Y (selection only affects treatment assignment)
        sd_direct = SelectionDiagram(CausalDAG([:S => :A, :A => :Y]), [:S])
        tr1 = check_transportability(sd_direct, :A, :Y)
        @test tr1.transportable
        @test tr1.mode === :direct
        @test isempty(tr1.reweight_set)

        # Covariate-reweighted transportability: S -> Z -> Y, A -> Y, Z -> A
        sd_rew = SelectionDiagram(CausalDAG([:S => :Z, :Z => :A, :Z => :Y, :A => :Y]), [:S])
        tr2 = check_transportability(sd_rew, :A, :Y)
        @test tr2.transportable
        @test tr2.mode === :reweighted
        @test tr2.reweight_set == [:Z]

        # Non-transportable: S -> Y directly (ecosystem outcome mechanism itself shifts)
        sd_no = SelectionDiagram(CausalDAG([:S => :Y, :A => :Y]), [:S])
        tr3 = check_transportability(sd_no, :A, :Y)
        @test !tr3.transportable
        @test tr3.mode === :not_transportable
        @test tr3.blocking_selection_nodes == [:S]
    end
end
