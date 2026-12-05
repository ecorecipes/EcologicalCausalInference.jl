# Typed exception hierarchy (ADR 0013).

"""
    EcologicalCausalError <: Exception

Abstract base exception for all domain-specific errors raised by
`EcologicalCausalInference.jl`.
"""
abstract type EcologicalCausalError <: Exception end

"""
    CausalGraphError <: EcologicalCausalError

Raised when a causal graph specification violates structural invariants (for example,
directed cycles, unknown vertices, self-loops, or invalid intervention targets).
"""
struct CausalGraphError <: EcologicalCausalError
    msg::String
end

Base.showerror(io::IO, e::CausalGraphError) = print(io, "CausalGraphError: ", e.msg)

"""
    IdentificationError <: EcologicalCausalError

Raised when an identification query or counterfactual intervention is malformed or
cannot be evaluated on the supplied causal graph or structural causal model.
"""
struct IdentificationError <: EcologicalCausalError
    msg::String
end

Base.showerror(io::IO, e::IdentificationError) = print(io, "IdentificationError: ", e.msg)

"""
    EstimationError <: EcologicalCausalError

Raised when a causal estimator encounters degenerate design matrices, invalid weights,
positivity violations, empty strata, or infeasible constraints.
"""
struct EstimationError <: EcologicalCausalError
    msg::String
end

Base.showerror(io::IO, e::EstimationError) = print(io, "EstimationError: ", e.msg)

"""
    CausalConvergenceError <: EcologicalCausalError

Raised when an iterative numerical procedure (IRLS, g-estimation, TMLE targeting, or QP)
fails to converge within its iteration budget.
"""
struct CausalConvergenceError <: EcologicalCausalError
    msg::String
end

function Base.showerror(io::IO, e::CausalConvergenceError)
    return print(io, "CausalConvergenceError: ", e.msg)
end

"""
    MissingCausalExtensionError <: EcologicalCausalError

Raised when a weak-dependency extension entry point is called before the corresponding
optional package has been loaded with `using`.
"""
struct MissingCausalExtensionError <: EcologicalCausalError
    func::Symbol
    pkg::Symbol
end

function Base.showerror(io::IO, e::MissingCausalExtensionError)
    return print(
        io,
        "MissingCausalExtensionError: `", e.func, "` requires `using ", e.pkg,
        "` to load its EcologicalCausalInference.jl extension.",
    )
end

"""
    InexactCertificateError <: EcologicalCausalError

Raised when an exact Lean 4 certificate exporter receives floating-point or other non-exact
numeric inputs instead of exact `Integer` or `Rational` values.
"""
struct InexactCertificateError <: EcologicalCausalError
    what::String
    type_name::String
end

function Base.showerror(io::IO, e::InexactCertificateError)
    return print(
        io,
        "InexactCertificateError: ", e.what, " must have exact Integer or Rational values, got ",
        e.type_name, ".",
    )
end

"""
    CausalValidationError <: EcologicalCausalError

Raised when an input fails exact pre-export certificate validation (such as non-normalised
probabilities, Pearl IV inequality violations, observational–experimental inconsistency,
positivity violations, or an invalid graphical back-door or front-door witness).
"""
struct CausalValidationError <: EcologicalCausalError
    msg::String
end

function Base.showerror(io::IO, e::CausalValidationError)
    return print(io, "CausalValidationError: ", e.msg)
end
