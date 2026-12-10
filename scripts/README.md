See [the scripts index](INDEX.md) for task-oriented navigation.

# Scripts index
> Status: current (verified 2026-09-28)

Use the [asset catalog](../docs/reference/catalog/SCRIPTS_ASSETS.md) for the
complete file-level inventory and hashes. This index provides the stable
execution order for common work; it does not replace track plans or admission
gates.

## Ordered workflow

The strict-C generation → dedupe → admission → F6 census flow, with exact commands, is in
[`docs/operations/STRICT_C_CANDIDATE_FLOW.md`](../docs/operations/STRICT_C_CANDIDATE_FLOW.md).

1. **Inspect and resume** — `codex_resume_status.py`, `check_git_operation_state.py`
2. **Build or import candidates** — `generate_candidates.py`, `generate_bounded_batch.py` (bounded, receipted, UNVERIFIED), `generate_english_candidates.py`, family/topic packages
3. **Measure and deduplicate** — `dedupe_candidates.py` (cross-corpus pre-judge dedupe), `dedupe_identity.py`, `dedupe_case_study.py`, `build_domain_dedupe_catalog.py`
4. **Validate and admit** — `admit_output_candidates.py`, `admit_english_candidates.py`, `admit_merge.py`, `check_*`
5. **Judge and audit** — `f6_census.py` (F6 reason census; `recheck --mode tightening|extension`), `cli_judge_receipt.py`, `teacher_judge_workflow.py`, `audits/`
6. **Package and report** — `build_*_manifest.py`, `consolidate_snapshot.py`, `verified_dataset_io.py`

### Analyzer closure order

For analyzer work, use the narrower sequence below and keep each workspace
source-pinned:

1. `prepare_gpt55_analyzer_handoff.py` — assemble a bounded handoff workspace.
2. `run_sonnet_analyzer_replay.py` — replay historic rows and emit a gap packet.
3. `run_fable_analyzer_row_review.py` — review rows and bind source/evidence receipts.
4. `run_fable_analyzer_repair.py` — investigate approved repairs in an isolated workspace.
5. `run_opus_analyzer_closure.py` — lead closure only after focused evidence and parity gates.

For targeted diagnostics, `audits/analyzer_replay/replay_rows.py` replays
selected hash-verified rows (`--trace join|refusal`, `--pin-sha`), and
`audits/analyzer_replay/baseline_fixtures.py` checks the nine ARC fixtures in
`audits/analyzer_replay/fixtures/` against `fixtures/baseline.json`.

The replay and review stages are evidence-producing; they do not by themselves
close rows. Repair and closure must preserve fail-closed behavior and use the
decision ledger and active track plan before changing analyzer guards.

## Validation tiers

- **Tier 0 (stdlib/static):** inventory, AST parsing, docs/ledger checks, and
  source-only audits. These run without ML packages.
- **Tier 1 (pipeline):** candidate generation, dedupe, admission, and strict-C
  fixtures using the component virtual environment.
- **Tier 2 (ML/runtime):** tokenizer, Torch, judge, training, and host-specific
  scripts. Run only with the pinned component requirements and their owning
  runbook.

Run lower tiers first; a missing Tier 2 dependency must not obscure a failure
in the ordering, catalog, or source-only checks.

The repeatable Tier-0 command is `scripts/run_scripts_tier0.sh`.

Operational, host-specific, recovery, crypto, vendor, and experimental tools
are intentionally outside this normal data path. Run them only from their
runbooks or owning track.

## Consolidation rules

- Prefer the shared `dedupe_identity.py` primitives for new dedupe tools.
- Keep CLI wrappers domain-specific when their schemas or admission contracts
  differ.
- Preserve source hashes, receipts, and representative mappings when moving
  logic.
- Do not delete a script because it is unused by the normal path until its
  owning track, tests, and historical references have been reviewed.

## Task-oriented sets

Use [`SCRIPTS_TASK_SETS.md`](../docs/reference/catalog/SCRIPTS_TASK_SETS.md) to
find scripts by work objective: training, corpus work, model design, generation,
judging/admission, analyzer closure, operations, audit/reporting, and development
tests. The machine-readable mapping is `SCRIPTS_TASK_SETS.json`; membership is
allowed to overlap when a script serves multiple tasks.
