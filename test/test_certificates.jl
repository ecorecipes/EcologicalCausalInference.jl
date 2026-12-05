using Test
using JSON
using EcologicalCausalInference

@testset "Module 7: Exact Rational & Graphical Lean 4.30 Certificates" begin
    proofs_dir = normpath(joinpath(@__DIR__, "..", "proofs"))
    lean_bin = joinpath(proofs_dir, ".lake", "build", "bin", "check_certificate")
    require_lean = get(ENV, "ECOLOGICALCAUSALINFERENCE_LEAN", "") == "1"
    if require_lean
        @test isfile(lean_bin)
    end
    has_lean_bin = isfile(lean_bin)

    function _run_lean(path::AbstractString)::Bool
        if require_lean
            # Exercise the compiled `lake exe check_certificate` binary directly
            return success(ignorestatus(Cmd([lean_bin, String(path)])))
        end
        return success(ignorestatus(Cmd([lean_bin, String(path)])))
    end

    function _check_roundtrip(json_str::String, tamper_fn::Function)
        p_ok = tempname() * ".json"
        p_bad = tempname() * ".json"
        write(p_ok, json_str)
        obj = JSON.parse(json_str)
        tamper_fn(obj)
        write(p_bad, JSON.json(obj))
        try
            if has_lean_bin
                @test _run_lean(p_ok)
                @test !_run_lean(p_bad)
            end
        finally
            rm(p_ok; force = true)
            rm(p_bad; force = true)
        end
        return nothing
    end

    @testset "1. balke-pearl-bound/1" begin
        chol = (
            p00_0 = 919 // 1000, p01_0 = 0 // 1000, p10_0 = 81 // 1000, p11_0 = 0 // 1000,
            p00_1 = 315 // 1000, p01_1 = 139 // 1000, p10_1 = 73 // 1000, p11_1 = 473 // 1000,
        )
        txt = export_balke_pearl_certificate(nothing, chol)
        parsed = JSON.parse(txt)
        @test parsed["schema"] == BALKE_PEARL_CERTIFICATE_SCHEMA
        @test parsed["claims"]["ate_lower"] == "49/125"
        @test parsed["claims"]["ate_upper"] == "39/50"
        @test parsed["claims"]["itt"] == "93/200"
        _check_roundtrip(txt, d -> (d["claims"]["ate_lower"] = "2/5"))
        _check_roundtrip(txt, d -> (d["claims"]["ate_upper"] = "7/10"))
        _check_roundtrip(txt, d -> (d["claims"]["itt"] = "1/2"))

        # Path form and 2x2x2 Array form
        P = Array{Rational{Int}, 3}(undef, 2, 2, 2)
        P[1, 1, 1] = 32 // 100
        P[1, 2, 1] = 32 // 100
        P[2, 1, 1] = 4 // 100
        P[2, 2, 1] = 32 // 100
        P[1, 1, 2] = 2 // 100
        P[1, 2, 2] = 17 // 100
        P[2, 1, 2] = 67 // 100
        P[2, 2, 2] = 14 // 100
        tmp_path = tempname() * ".json"
        try
            ret = export_balke_pearl_certificate(tmp_path, P)
            @test ret == tmp_path
            txt_pept = read(tmp_path, String)
            p_pept = JSON.parse(txt_pept)
            @test p_pept["claims"]["ate_lower"] == "-23/100"
            @test p_pept["claims"]["ate_upper"] == "-3/20"
            @test p_pept["claims"]["natural_lower"] == "-27/50"
            @test p_pept["claims"]["natural_upper"] == "79/100"
            _check_roundtrip(txt_pept, d -> (d["claims"]["ate_upper"] = "-1/5"))
        finally
            rm(tmp_path; force = true)
        end

        # Error paths: floating-point rejection & IV / simplex violations
        chol_float = (
            p00_0 = 0.919, p01_0 = 0.0, p10_0 = 0.081, p11_0 = 0.0,
            p00_1 = 0.315, p01_1 = 0.139, p10_1 = 0.073, p11_1 = 0.473,
        )
        @test_throws InexactCertificateError export_balke_pearl_certificate(nothing, chol_float)

        bad_iv = (
            p00_0 = 7 // 10, p01_0 = 1 // 10, p10_0 = 1 // 10, p11_0 = 1 // 10,
            p00_1 = 1 // 10, p01_1 = 1 // 10, p10_1 = 6 // 10, p11_1 = 2 // 10,
        )
        @test_throws CausalValidationError export_balke_pearl_certificate(nothing, bad_iv)

        bad_sum = (
            p00_0 = 1 // 2, p01_0 = 1 // 2, p10_0 = 1 // 2, p11_0 = 0 // 1,
            p00_1 = 1 // 4, p01_1 = 1 // 4, p10_1 = 1 // 4, p11_1 = 1 // 4,
        )
        @test_throws CausalValidationError export_balke_pearl_certificate(nothing, bad_sum)

        bad_neg = (
            p00_0 = -1 // 10, p01_0 = 6 // 10, p10_0 = 3 // 10, p11_0 = 2 // 10,
            p00_1 = 1 // 4, p01_1 = 1 // 4, p10_1 = 1 // 4, p11_1 = 1 // 4,
        )
        @test_throws CausalValidationError export_balke_pearl_certificate(nothing, bad_neg)
    end

    @testset "2. tian-pearl-attribution/1" begin
        txt = export_tian_pearl_certificate(
            nothing, 2 // 5, 1 // 10, 1 // 10, 2 // 5;
            p_y1_do_x1 = 7 // 10, p_y1_do_x0 = 2 // 10, monotonic = false,
        )
        parsed = JSON.parse(txt)
        @test parsed["schema"] == TIAN_PEARL_CERTIFICATE_SCHEMA
        @test parsed["monotonic"] == false
        @test parsed["claims"]["pns_lower"] == "1/2"
        @test parsed["claims"]["pns_upper"] == "7/10"
        @test parsed["claims"]["pn_lower"] == "3/4"
        @test parsed["claims"]["pn_upper"] == "1"
        @test parsed["claims"]["ps_lower"] == "1/2"
        @test parsed["claims"]["ps_upper"] == "3/4"
        _check_roundtrip(txt, d -> (d["claims"]["pn_lower"] = "4/5"))
        _check_roundtrip(txt, d -> (d["claims"]["pns_upper"] = "3/5"))
        _check_roundtrip(txt, d -> (d["monotonic"] = true))

        # Monotonic point-identified certificate (path form)
        tmp_path = tempname() * ".json"
        try
            ret = export_tian_pearl_certificate(
                tmp_path, 2 // 5, 1 // 10, 1 // 10, 2 // 5;
                p_y1_do_x1 = 7 // 10, p_y1_do_x0 = 1 // 5, monotonic = true,
            )
            @test ret == tmp_path
            txt_m = read(tmp_path, String)
            pm = JSON.parse(txt_m)
            @test pm["monotonic"] == true
            @test pm["claims"]["pns_lower"] == "1/2"
            @test pm["claims"]["pns_upper"] == "1/2"
            @test pm["claims"]["pn_lower"] == "3/4"
            @test pm["claims"]["ps_lower"] == "1/2"
            _check_roundtrip(txt_m, d -> (d["claims"]["pns_upper"] = "7/10"))
        finally
            rm(tmp_path; force = true)
        end

        # Exogenous + monotonic derivation
        txt_ex = export_tian_pearl_certificate(
            nothing, 3 // 8, 1 // 8, 1 // 8, 3 // 8;
            exogenous = true, monotonic = true,
        )
        pex = JSON.parse(txt_ex)
        @test pex["experimental"]["p_y1_do_x1"] == "3/4"
        @test pex["experimental"]["p_y1_do_x0"] == "1/4"
        @test pex["claims"]["pn_lower"] == "2/3"
        @test pex["claims"]["pns_lower"] == "1/2"
        _check_roundtrip(txt_ex, d -> (d["claims"]["pn_lower"] = "1/2"))

        # Error paths
        @test_throws InexactCertificateError export_tian_pearl_certificate(
            nothing, 0.4, 0.1, 0.1, 0.4;
            p_y1_do_x1 = 7 // 10, p_y1_do_x0 = 1 // 5,
        )
        @test_throws InexactCertificateError export_tian_pearl_certificate(
            nothing, 2 // 5, 1 // 10, 1 // 10, 2 // 5;
            p_y1_do_x1 = 0.7, p_y1_do_x0 = 1 // 5,
        )
        @test_throws CausalValidationError export_tian_pearl_certificate(
            nothing, 2 // 5, 1 // 10, 1 // 10, 2 // 5
        )
        @test_throws CausalValidationError export_tian_pearl_certificate(
            nothing, 0 // 1, 1 // 2, 1 // 4, 1 // 4;
            exogenous = true,
        )
        @test_throws CausalValidationError export_tian_pearl_certificate(
            nothing, 2 // 5, 1 // 10, 1 // 10, 2 // 5;
            p_y1_do_x1 = 1 // 10, p_y1_do_x0 = 1 // 5,
        )
        @test_throws CausalValidationError export_tian_pearl_certificate(
            nothing, 2 // 5, 1 // 10, 1 // 10, 2 // 5;
            p_y1_do_x1 = 2 // 5, p_y1_do_x0 = 3 // 5, monotonic = true,
        )
    end

    @testset "3. adjustment-set-witness/1 (Back-Door & Front-Door)" begin
        # Back-door confounding diamond
        g_bd = CausalDAG([:Z, :X, :M, :Y], [:Z => :X, :Z => :Y, :X => :M, :M => :Y])
        txt_bd = export_adjustment_certificate(nothing, g_bd, :X, :Y, [:Z]; kind = :backdoor)
        p_bd = JSON.parse(txt_bd)
        @test p_bd["schema"] == ADJUSTMENT_SET_CERTIFICATE_SCHEMA
        @test p_bd["kind"] == "backdoor"
        @test p_bd["n_vertices"] == 4
        @test p_bd["adjustment_set"] == [0]
        _check_roundtrip(txt_bd, d -> push!(d["adjustment_set"], 2)) # adds descendant M
        _check_roundtrip(txt_bd, d -> (d["adjustment_set"] = Int[])) # unblocked confounding
        _check_roundtrip(txt_bd, d -> (d["topo_rank"] = [3, 2, 1, 0])) # broken topo rank

        # M-bias DAG: empty back-door set is valid; conditioning on collider C opens path
        g_mb = CausalDAG(
            [:U1, :U2, :X, :C, :Y],
            [:U1 => :X, :U1 => :C, :U2 => :C, :U2 => :Y, :X => :Y],
        )
        txt_mb = export_adjustment_certificate(nothing, g_mb, :X, :Y, Symbol[]; kind = :backdoor)
        _check_roundtrip(txt_mb, d -> (d["adjustment_set"] = [3])) # conditions on collider C

        # Front-door Smoking-Tar-Cancer (CausalDAG with explicit U)
        g_fd = CausalDAG([:U, :X, :M, :Y], [:U => :X, :U => :Y, :X => :M, :M => :Y])
        tmp_fd = tempname() * ".json"
        try
            ret = export_adjustment_certificate(tmp_fd, g_fd, :X, :Y, [:M]; kind = :frontdoor)
            @test ret == tmp_fd
            txt_fd = read(tmp_fd, String)
            p_fd = JSON.parse(txt_fd)
            @test p_fd["kind"] == "frontdoor"
            _check_roundtrip(txt_fd, d -> push!(d["edges"], [1, 3])) # adds unintercepted X -> Y
            _check_roundtrip(txt_fd, d -> (d["adjustment_set"] = Int[])) # empty front-door set
        finally
            rm(tmp_fd; force = true)
        end

        # Front-door from ADMG with bidirected arc (X <-> Y) automatically latentized
        admg_fd = ADMG([:X, :M, :Y], [:X => :M, :M => :Y], [(:X, :Y)])
        txt_admg = export_adjustment_certificate(nothing, admg_fd, :X, :Y, [:M]; kind = :frontdoor)
        p_admg = JSON.parse(txt_admg)
        @test p_admg["n_vertices"] == 4
        _check_roundtrip(txt_admg, d -> push!(d["edges"], [0, 2])) # X -> Y bypasses M

        # Error paths
        @test_throws CausalValidationError export_adjustment_certificate(
            nothing, g_bd, :X, :Y, [:Z]; kind = :invalid_kind
        )
        @test_throws CausalValidationError export_adjustment_certificate(
            nothing, g_bd, :X, :Y, [:M]; kind = :backdoor
        )
        @test_throws CausalValidationError export_adjustment_certificate(
            nothing, g_bd, :X, :Y, Symbol[]; kind = :backdoor
        )
        @test_throws CausalValidationError export_adjustment_certificate(
            nothing, g_mb, :X, :Y, [:C]; kind = :backdoor
        )
        @test_throws CausalValidationError export_adjustment_certificate(
            nothing, g_fd, :X, :Y, Symbol[]; kind = :frontdoor
        )
        g_fd_bad = CausalDAG(
            [:U, :X, :M, :Y],
            [:U => :X, :U => :Y, :X => :M, :M => :Y, :X => :Y],
        )
        @test_throws CausalValidationError export_adjustment_certificate(
            nothing, g_fd_bad, :X, :Y, [:M]; kind = :frontdoor
        )
    end

    @testset "4. Live Lean 4.30 Fixture Suite Round-Trip" begin
        if has_lean_bin
            fixtures_dir = joinpath(proofs_dir, "fixtures")
            valid_files = sort(filter(f -> endswith(f, "-valid.json"), readdir(fixtures_dir)))
            tampered_files = sort(filter(f -> endswith(f, "-tampered.json"), readdir(fixtures_dir)))
            @test length(valid_files) >= 3
            @test length(tampered_files) >= 6
            for f in valid_files
                @test _run_lean(joinpath(fixtures_dir, f))
            end
            for f in tampered_files
                @test !_run_lean(joinpath(fixtures_dir, f))
            end
            if require_lean && Sys.which("lake") !== nothing
                @test success(
                    ignorestatus(
                        Cmd(
                            Cmd(["lake", "exe", "check_certificate", "fixtures/balke-pearl-cholestyramine-valid.json"]);
                            dir = proofs_dir,
                        )
                    )
                )
                @test !success(
                    ignorestatus(
                        Cmd(
                            Cmd(["lake", "exe", "check_certificate", "fixtures/balke-pearl-iv-violation-tampered.json"]);
                            dir = proofs_dir,
                        )
                    )
                )
            end
        end
    end
end
