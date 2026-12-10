# Pipeline Domain Contracts

These version1 opt-in handoff schemas are owned by c-models. localAgent owns
integration into its generation task. They do not replace existing dataset
wrappers, mutate historical records or confer verification/training authority.

Export JSON Schema with Python/Pydantic2:

    python schemas/domain_contracts.py strict_c_catalog
    python schemas/domain_contracts.py english_catalog
    python schemas/domain_contracts.py strict_c_candidate
    python schemas/domain_contracts.py english_candidate
    python schemas/domain_contracts.py gem_handoff

Each object requires its exact schema_id and schema_version. Unknown fields,
coercion, missing required fields and invalid values fail Pydantic validation.
Each schema evolves independently; incompatible changes require a new version.
Missing versions are legacy/unversioned, never silently stamped version1.
Pydantic cross-field validators are additional to exported JSON Schema.

## Source Ownership

Strict-C families: scripts/all_families.py, preserving its canonical order,
phase1/phase2/composition entries. Topics:
strict_c_pipeline/src/generation/topic_tree.py.

English families: english_meaning_pipeline/scripts/english_families.py.
Topics: english_meaning_pipeline/src/generation/topic_tree.py.
Formal answer contract: english_meaning_pipeline/scripts/family_contract.py;
the existing logic oracle owns allowed formal_check kinds and full semantics.
An arbitrary dictionary is not proof of a valid formal record.

Catalogs must be built from one committed source snapshot with exact source
paths, callable names, stable IDs, registry indices, topic hierarchy and actual
family complexity bounds. No filenames guessed into invented taxonomy. This
change defines catalog structure; it does not publish a complete catalog or
claim every registry family is operational. Runtime-skipped families must be
reported during integration, not silently omitted from a completeness claim.

## Process Boundaries

Candidates carry domain/family/topic/complexity, explicit raw status and source,
catalog, run, producer/model and prompt provenance. Match them to the correct
catalog with validate_candidate_catalog. Independently verify the catalog
digest against held bytes and registry provenance; the schema cannot do that.
Strict-C requires instruction/thought/code/testbench and ISO C11. English
requires instruction/thought/response and an explicit formal-oracle or
independent-judge route. Existing diagnostics missing thought are not silently
upgraded; regenerate or explicitly adapt with authentic provenance.

GEM is the consumer contract, not a third generator taxonomy. Its combined
handoff binds both domain catalogs/corpora/admission receipts/converted JSONL,
plus tokenizer vocabulary, architecture, training config and reasoning format.
Every hash requires independent authentication. Existing conversion, holdout,
admission, reasoning, mask, checkpoint and training gates remain mandatory.
The handoff stays pending_independent_acceptance even when structurally valid.

Reject duplicate JSON keys and nonfinite values before model validation. A
caller must use the existing strict JSON reader, not permissive json.loads.
These schemas contain no execution, automatic migration or training launcher.
