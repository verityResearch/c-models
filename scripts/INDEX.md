# Scripts index
> Status: current (verified 2026-09-29)

This is the entry point for the repository's script inventory and task routing.
The file-level inventory and task mapping are generated from the current checkout;
refresh them after adding or removing scripts.

## Find scripts by task

- [Training](../docs/reference/catalog/SCRIPTS_TASK_SETS.md#training)
- [Corpus work](../docs/reference/catalog/SCRIPTS_TASK_SETS.md#corpus-work)
- [Model design](../docs/reference/catalog/SCRIPTS_TASK_SETS.md#model-design)
- [Generation](../docs/reference/catalog/SCRIPTS_TASK_SETS.md#generation)
- [Judging and admission](../docs/reference/catalog/SCRIPTS_TASK_SETS.md#judging-admission)
- [Analyzer closure](../docs/reference/catalog/SCRIPTS_TASK_SETS.md#analyzer-closure)
- [Operations](../docs/reference/catalog/SCRIPTS_TASK_SETS.md#operations)
- [Audit and reporting](../docs/reference/catalog/SCRIPTS_TASK_SETS.md#audit-reporting)
- [Development and tests](../docs/reference/catalog/SCRIPTS_TASK_SETS.md#development-tests)

The machine-readable mapping is
[`SCRIPTS_TASK_SETS.json`](../docs/reference/catalog/SCRIPTS_TASK_SETS.json).
The complete hashed asset inventory is
[`SCRIPTS_ASSETS.md`](../docs/reference/catalog/SCRIPTS_ASSETS.md).

## Normal execution order

1. Inspect and resume.
2. Build or import candidates.
3. Measure and deduplicate.
4. Validate and admit.
5. Judge and audit.
6. Package and report.

Analyzer closure uses the narrower sequence documented in
[`README.md`](README.md). Host-specific, crypto, vendor, and experimental tools
run only from their owning runbooks.

Strict-C candidate generation through admission follows
[`STRICT_C_CANDIDATE_FLOW.md`](../docs/operations/STRICT_C_CANDIDATE_FLOW.md).

## Refresh and verify

```bash
python3 scripts/inventory_scripts_assets.py \
  --durable-only \
  --json .logs/scripts-assets/inventory-durable.json \
  --markdown .logs/scripts-assets/catalog-durable.md
python3 scripts/catalog_script_task_sets.py \
  .logs/scripts-assets/inventory-durable.json \
  --json docs/reference/catalog/SCRIPTS_TASK_SETS.json \
  --markdown docs/reference/catalog/SCRIPTS_TASK_SETS.md
scripts/run_scripts_tier0.sh
```

The task-set generator preserves overlapping membership: a script can appear in
multiple sets when it supports multiple responsibilities.

## Workflow runtime catalog

Workflow assets are separately indexed by runtime in
[`SCRIPTS_WORKFLOW_RUNTIMES.md`](../docs/reference/catalog/SCRIPTS_WORKFLOW_RUNTIMES.md)
and [`SCRIPTS_WORKFLOW_RUNTIMES.json`](../docs/reference/catalog/SCRIPTS_WORKFLOW_RUNTIMES.json):
Codex, Claude, AGY, shared, and unknown. Runtime classification is a navigation
label, not authorization to launch a workflow.
