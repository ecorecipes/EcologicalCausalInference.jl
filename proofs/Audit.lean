/-
Axiom audit: `lake env lean Audit.lean` (or `make audit`). Every theorem of
`EcologicalCausalInferenceProofs` is listed; each must report at most `propext`,
`Classical.choice`, and `Quot.sound`.
-/
import EcologicalCausalInferenceProofs

#print axioms EcologicalCausalInferenceProofs.smoke

-- Binary IV canonical partition, Pearl IV inequalities & Balke–Pearl (1997) sharp bounds
#print axioms EcologicalCausalInferenceProofs.compatible_implies_valid
#print axioms EcologicalCausalInferenceProofs.compatible_implies_iv
#print axioms EcologicalCausalInferenceProofs.balkePearl_lower_le_ate
#print axioms EcologicalCausalInferenceProofs.ate_le_balkePearl_upper
#print axioms EcologicalCausalInferenceProofs.balkePearl_y1_bounds
#print axioms EcologicalCausalInferenceProofs.balkePearl_y0_bounds
#print axioms EcologicalCausalInferenceProofs.balkePearl_lower_le_upper
#print axioms EcologicalCausalInferenceProofs.balkePearl_tighter_than_manski

-- Tian–Pearl (2000) sharp bounds & monotonicity point identification for PNS, PN, PS
#print axioms EcologicalCausalInferenceProofs.tpCompatible_implies_consistent
#print axioms EcologicalCausalInferenceProofs.tianPearl_pns_lower_le_pns
#print axioms EcologicalCausalInferenceProofs.pns_le_tianPearl_pns_upper
#print axioms EcologicalCausalInferenceProofs.tianPearl_pn_bounds
#print axioms EcologicalCausalInferenceProofs.tianPearl_ps_bounds
#print axioms EcologicalCausalInferenceProofs.tianPearl_pns_exact_under_monotonicity
#print axioms EcologicalCausalInferenceProofs.tianPearl_pn_exact_under_monotonicity
#print axioms EcologicalCausalInferenceProofs.tianPearl_ps_exact_under_monotonicity
#print axioms EcologicalCausalInferenceProofs.tianPearl_bounds_consistent
#print axioms EcologicalCausalInferenceProofs.tianPearl_monotonic_in_unit_interval

-- Finite DAGs, active trails, d-separation, and Pearl Back-Door / Front-Door criteria
#print axioms EcologicalCausalInferenceProofs.dirReach_rank_le
#print axioms EcologicalCausalInferenceProofs.dirReachPos_rank_lt
#print axioms EcologicalCausalInferenceProofs.finDAG_acyclic
#print axioms EcologicalCausalInferenceProofs.finDAG_irrefl
#print axioms EcologicalCausalInferenceProofs.mutilateOut_edge_of_mem
#print axioms EcologicalCausalInferenceProofs.mutilateOut_edge_of_not_mem
#print axioms EcologicalCausalInferenceProofs.mem_reachFinset_iff
#print axioms EcologicalCausalInferenceProofs.mem_descFinset_iff
#print axioms EcologicalCausalInferenceProofs.mem_ancFinset_iff
#print axioms EcologicalCausalInferenceProofs.activeWalk_to_activeTrail
#print axioms EcologicalCausalInferenceProofs.checkDSep_iff_dSeparated
#print axioms EcologicalCausalInferenceProofs.checkBackdoor_iff
#print axioms EcologicalCausalInferenceProofs.backdoor_soundness_check
#print axioms EcologicalCausalInferenceProofs.checkFrontdoor_iff
#print axioms EcologicalCausalInferenceProofs.frontdoor_soundness_check

-- Proved JSON certificate checkers
#print axioms EcologicalCausalInferenceProofs.Certificate.RawBalkePearl.accepts_sound
#print axioms EcologicalCausalInferenceProofs.Certificate.RawTianPearl.accepts_sound
#print axioms EcologicalCausalInferenceProofs.Certificate.RawAdjustmentSet.accepts_sound
