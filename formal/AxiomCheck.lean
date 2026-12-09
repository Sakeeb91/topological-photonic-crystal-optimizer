import Formal

#print axioms Formal.SSH.blochOp_isHermitian
#print axioms Formal.SSH.sshSqOp_eq_blochOp
#print axioms Formal.SSH.sshSqOp_isHermitian
#print axioms Formal.SSH.blochOp_charpoly
#print axioms Formal.SSH.lamPlus_has_eigenvector
#print axioms Formal.SSH.lamMinus_has_eigenvector
#print axioms Formal.SSH.eigenvalue_dichotomy
#print axioms Formal.SSH.chiral_anticommute
#print axioms Formal.SSH.chiral_eigenvalues_symmetric
#print axioms Formal.SSH.chiral_eigenvector_pairing
#print axioms Formal.SSH.chiral_anticommute_iff
#print axioms Formal.SSH.chiral_breaking_midpoint_shift
#print axioms Formal.SSH.chiral_breaking_halfSplit_gt
#print axioms Formal.SSH.chiral_breaking_splitting_gt
#print axioms Formal.SSH.chiral_breaking_splitting_at_zero_hopping
#print axioms Formal.SSH.sshHopping_norm_sq
#print axioms Formal.SSH.fourier_phase_retrieval_non_uniqueness
#print axioms Formal.SSH.sshHopping_swap_norm
#print axioms Formal.SSH.sshNN_charpoly
#print axioms Formal.SSH.sshNN_band_curves_swap_invariant
#print axioms Formal.SSH.sshNN_phase_ambiguity_witness

#print axioms Formal.FoundryDRC.sideRail_zero_y
#print axioms Formal.FoundryDRC.maxDeltaClamped_eq_tpc_geometry
#print axioms Formal.FoundryDRC.graded_mirror_drc_safe
#print axioms Formal.FoundryDRC.graded_mirror_drc_safe_clamped
#print axioms Formal.FoundryDRC.maxDelta_antitone_margin
#print axioms Formal.FoundryDRC.maxDeltaClamped_antitone_margin
#print axioms Formal.FoundryDRC.graded_nanobeam_all_webs_safe
#print axioms Formal.FoundryDRC.ssh_tanh_all_webs_safe
#print axioms Formal.FoundryDRC.qlTaperRadius_bounds
#print axioms Formal.FoundryDRC.quan_loncar_all_drc_safe
#print axioms Formal.FoundryDRC.checkSshRat_sound
#print axioms Formal.FoundryDRC.checkSshGradedRat_sound
#print axioms Formal.FoundryDRC.checkQuanLoncarRat_sound

#print axioms Formal.DisorderStats.q_channel_additivity_lt_min
#print axioms Formal.DisorderStats.q_channel_mirror_ratio_bound
#print axioms Formal.DisorderStats.q_channel_ten_x_mirror_free_bound
#print axioms Formal.DisorderStats.q_channel_mirror_limited_masks_rad
#print axioms Formal.DisorderStats.cdBiasCoeff_le_sum_abs
#print axioms Formal.DisorderStats.cdBiasCoeff_eq_sum_abs_of_nonneg
#print axioms Formal.DisorderStats.cdBiasCoeff_eq_sum_abs_of_nonpos
#print axioms Formal.DisorderStats.cdBiasCoeff_le_sqrt_n_mul_radiusCoeff
#print axioms Formal.DisorderStats.cdBiasCoeff_eq_sqrt_n_mul_radiusCoeff_iff
#print axioms Formal.DisorderStats.minkovQ_pos
#print axioms Formal.DisorderStats.minkov_disorder_ceiling
#print axioms Formal.DisorderStats.minkovQ_strictAnti_sigma
#print axioms Formal.DisorderStats.checkMirrorFreeRat_ten_sound

#print axioms Formal.Audit.auditDesignFabRat_sound_ssh
#print axioms Formal.Audit.auditDesignFabRat_sound_sshGraded
#print axioms Formal.Audit.auditDesignFabRat_sound_quanLoncar

-- Sanity checks on computable DRC & mirror-ratio gates (positive & negative cases)
example : Formal.FoundryDRC.checkSshRat Formal.FoundryDRC.si220Rat 0.160 0.160 0.055 0.5 = false := by
  norm_num [Formal.FoundryDRC.checkSshRat, Formal.FoundryDRC.si220Rat]

example : Formal.FoundryDRC.checkSshRat Formal.FoundryDRC.sin400Rat 0.220 0.200 0.055 0.5 = false := by
  norm_num [Formal.FoundryDRC.checkSshRat, Formal.FoundryDRC.sin400Rat]

example : Formal.FoundryDRC.checkSshGradedRat
    Formal.FoundryDRC.si220Rat 0.38148877548243504 0.053408428567540904 0.5 0.0 0.09923 = true := by
  norm_num [Formal.FoundryDRC.checkSshGradedRat, Formal.FoundryDRC.maxDeltaRat,
    Formal.FoundryDRC.si220Rat]

example : Formal.DisorderStats.checkMirrorFreeRat 1000 9999 10 = false := by
  norm_num [Formal.DisorderStats.checkMirrorFreeRat]

example : Formal.DisorderStats.checkMirrorFreeRat 1000 10000 10 = true := by
  norm_num [Formal.DisorderStats.checkMirrorFreeRat]
