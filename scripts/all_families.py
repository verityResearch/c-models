"""Unified family registry -- the single source of truth for the primary generator.

Combines the phase-1 families (``candidate_families.FAMILIES``: the ad-hoc
single-expression families + the per-topic forged families) with the phase-2
complex/tiered families (``phase2_families.PHASE2_FAMILIES``: multi-function
algorithms with a complexity knob) into ONE ordered list, ``ALL_FAMILIES``, that
covers EVERY topic.

The ordering is STABLE and load-bearing: phase-1 families occupy indices
``[0, len(FAMILIES))`` and phase-2 families follow at
``[len(FAMILIES), len(ALL_FAMILIES))``. The primary generator
(``generate_candidates.py``) and the per-topic driver (``gen_per_topic.py``) both
index into this list via ``--family-index``, so they MUST share this single
ordering -- import it from here rather than concatenating the two lists ad hoc.

Both registries already isolate a broken module (skip + warn) and clean up their
glob temporaries defensively, so this concatenation cannot raise on a bad family.
"""
from candidate_families import FAMILIES as PHASE1_FAMILIES
from phase2_families import PHASE2_FAMILIES
from composition.family import composition_family

# phase-1 first (stable indices), then phase-2, then the compositional generator last
# (appended so existing --family-index positions stay stable). The composition family is
# ONE callable whose complexity knob = composition DEPTH, reaching 10^3-10^6+ distinct
# skeletons -- the high-diversity engine (see scripts/composition/).
ALL_FAMILIES = list(PHASE1_FAMILIES) + list(PHASE2_FAMILIES) + [composition_family]

# Index boundaries, exposed for callers/tests that want to tell the phases apart.
PHASE1_COUNT = len(PHASE1_FAMILIES)
PHASE2_COUNT = len(PHASE2_FAMILIES)
COMPOSITION_COUNT = 1
