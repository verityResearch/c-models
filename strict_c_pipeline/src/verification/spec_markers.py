"""SSOT for carrying admit-time diagnostics from an admit_c_quad result onto a persisted
verification record.

When the F6 tier-(b) spec_evidence judge ADMITS a sample, admit_c_quad attaches two markers to its result
top-level: `spec_evidence` (the forced-boundary findings + the narrowing the code is only correct within)
and `spec_judge_verdict` (the judge's task_justified + evidence + verdict = WHY it was admitted).

Per sp T04:27Z 26th-pass NEW HIGH: admit_c_quad ALSO produces `discrimination` (the
verify_testbench_discriminates probe result with conclusive/discriminates/errors fields) needed by
compute_difficulty.py's `discrimination_conclusiveness` deriver — but the pre-fix helper carried only
spec_evidence/spec_judge_verdict, leaving discrimination dropped at the save layer. The c-strict T00:14Z
MED rewrite (Phase 4 RUN-gate) cannot consume `sample['verification']['discrimination']` if it isn't
persisted there → upstream-fix prerequisite for the rewrite. Extending the helper here propagates to all
6 production call sites + the meta-test catches future drift.

Every verified-data WRITER that persists an admit result must route its verification dict through this
helper, or the diagnostics are silently DROPPED at the save layer -- the H6/R6 audit trail + the
discrimination probe result then never reach the SFT JSONL (the converter reads them at verification-level).
codex enumerated the multi-seam drop; this is the single source of truth so the seams cannot drift
(orchestrator e949dc0 fixed two sites inline and may adopt this later to consolidate to one pattern).
"""

# Keys carried from admit_c_quad result onto the persisted verification dict.
# Each is OPTIONAL (helper is no-op when absent) — back-compat for ordinary samples.
# Adding a new key here propagates to all 6 production carry_spec_markers callers
# (admit_output_candidates / repair_bugfix / star_loop x2 / run_induction /
# orchestrator x2) + is enforced by test_admit_writer_carry_markers_meta.
_CARRIED_ADM_KEYS = (
    "spec_evidence",
    "spec_judge_verdict",
    "discrimination",
    "discrimination_strength",
    "thought_verdict",
)


def carry_spec_markers(verification, adm):
    """Return `verification` with any spec_evidence / spec_judge_verdict / discrimination
    present on the admit result `adm` merged in. No-op (returns the input unchanged) when
    none are present -- back-compatible, so ordinary samples are byte-identical. Pure:
    never mutates either input.

    `discrimination` (added per sp T04:27Z 26th-pass NEW HIGH): the
    verify_testbench_discriminates probe result. Needed by compute_difficulty.py's
    discrimination_conclusiveness deriver (c-strict T00:14Z MED rewrite; Phase 4 RUN-gate).
    Pre-fix the data was computed at admission but dropped at the save layer.
    """
    if not isinstance(verification, dict):
        raise TypeError("verification must be a verification result dict")
    if "verification" in verification or "admitted" in verification:
        raise TypeError("verification argument looks like an admit_c_quad result; pass adm['verification']")
    if not isinstance(adm, dict):
        raise TypeError("adm must be an admit_c_quad result dict")

    out = verification
    for key in _CARRIED_ADM_KEYS:
        if isinstance(adm, dict) and adm.get(key) is not None:
            out = {**out, key: adm[key]}
    return out
