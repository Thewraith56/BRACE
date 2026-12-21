"""The configuration frozen for the test sets.

Episode lists refer to it as config "FROZEN" (scripts/batch_common.resolve maps a bare name to
this module). Everything not listed here is a code default, pinned by tests/test_frozen.py:
L_h = 35 (filter), own-centre free label (labelling), R_safe = 0.375 m and R_share = 1.0 m
(multi-drone controller), kappa = 1.1, the map defaults (brace/map3d.py), F4 = 541 steps (families).
"""
M = 0.025           # label margin (selection rule 1)
HSG = 0.1           # h_sg (selection rule 3)
CONFIGS = {
    "FROZEN": dict(
        r_in=0.25, r_out=0.45, period=8, plan_reach=0.51, clip_margin=0.0,   # shells, re-plan, clip to [0, L]
        cruise=True, recovery=True,                                         # cruise to sub-goals, recovery mode
        w_rev=0.3, r_rev=0.15,                                              # revisit base
        stall=True, stall_window=67, stall_dist=0.1, w_dir=1.0,             # stall 2 s
        w_cov=0.3, cov_cell=0.25, cov_tau=20.0,                             # coverage 0.3
    ),
}
