import EcologicalCausalInferenceProofs.Finite.BalkePearl
import EcologicalCausalInferenceProofs.Finite.TianPearl
import EcologicalCausalInferenceProofs.Finite.AdjustmentSet
import EcologicalCausalInferenceProofs.Certificate.Checkers

/-!
# EcologicalCausalInferenceProofs

Lean 4.30 formal proofs and machine-checked JSON certificate verifiers for
`EcologicalCausalInference.jl` (Pearl's causal bounds, Tian–Pearl probabilities of
causation, and graphical back-door / front-door adjustment-set witnesses).
-/

set_option autoImplicit false

namespace EcologicalCausalInferenceProofs

/-- Smoke-test declaration audited alongside all library theorems. -/
theorem smoke : True := trivial

end EcologicalCausalInferenceProofs
