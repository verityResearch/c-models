# Checkpoint Error Profiles

This directory holds reviewed, committed checkpoint-error histograms produced by
`gem_pipeline/harvest_checkpoint_errors.py`.

`strict_c_pipeline/run_mutation.py` consumes one of these JSON files only when
`STRICT_C_MUTATION_ERROR_PROFILE=/path/to/profile.json` is set. Leave that env
unset for the uniform baseline. If weighting is enabled, set
`STRICT_C_MUTATION_SEED` as well so operator ordering is reproducible.

Do not treat a weighted mutation run as trusted because the histogram exists.
The checkpoint-error mutation track requires the Phase 4 A/B harness to show a
real lift at fixed dataset size before using weighted data as a preferred
training source.
