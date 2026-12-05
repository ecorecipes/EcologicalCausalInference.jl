using Test

@testset "EcologicalCausalInference.jl" begin
    include("test_graphs_and_id.jl")
    include("test_point_gmethods.jl")
    include("test_survival_and_time_varying.jl")
    include("test_iv_bounds_mediation.jl")
    include("test_quasi_experimental_and_sensitivity.jl")
    include("test_certificates.jl")
    include("test_extensions_and_quality.jl")
end
