import OcrBench

-- Workspace
#print axioms OcrBench.docDisjoint_implies_no_shared_doc
#print axioms OcrBench.unique_key_eq
#print axioms OcrBench.docDisjoint_implies_no_shared_page
#print axioms OcrBench.insert_cross_split_rejected
#print axioms OcrBench.swap_involutive
#print axioms OcrBench.canonicalize_swap_invariant
#print axioms OcrBench.mergeShards_detects_conflict
#print axioms OcrBench.lookup_iff_mem
#print axioms OcrBench.observe_merge_eq
#print axioms OcrBench.mergeShards_idempotent
#print axioms OcrBench.mergeShards_comm
#print axioms OcrBench.mergeShards_assoc
#print axioms OcrBench.output_lookup_deterministic
#print axioms OcrBench.unknown_page_rejected
#print axioms OcrBench.mismatched_snapshot_rejected
#print axioms OcrBench.output_digest_pinning_rejects_mutation

-- Scoring
#print axioms OcrBench.Q.equiv_trans
#print axioms OcrBench.Q.add_comm
#print axioms OcrBench.units_complement
#print axioms OcrBench.orderAvg_full
#print axioms OcrBench.meanScores_full
#print axioms OcrBench.FullWeight.conservation
#print axioms OcrBench.pair_weight_conservation
#print axioms OcrBench.hard_flip_is_exact_tie
#print axioms OcrBench.soft_flip_is_three_quarters
#print axioms OcrBench.orderAvg_flip
#print axioms OcrBench.swap_symmetry
#print axioms OcrBench.unrecorded_dropped_when_judged_present
#print axioms OcrBench.pair_weight_conservation_with_unrecorded
#print axioms OcrBench.swap_symmetry_with_unrecorded
#print axioms OcrBench.double_failure_zero_weight
#print axioms OcrBench.failing_never_improves_win_points
#print axioms OcrBench.coverage_monotone_in_failures
#print axioms OcrBench.failed_output_always_fails_rule
#print axioms OcrBench.rule_failure_monotone
#print axioms OcrBench.reaches_filtered
#print axioms OcrBench.reaches_original
#print axioms OcrBench.separated_filter_preserves_remaining_weights

-- Privacy
#print axioms OcrBench.allowlist_projection_noninterference
#print axioms OcrBench.scanBytes_iff
#print axioms OcrBench.verified_publish_no_leak
#print axioms OcrBench.verified_publish_no_rule_snippet_leak
#print axioms OcrBench.salted_board_meta_hides_manifest
