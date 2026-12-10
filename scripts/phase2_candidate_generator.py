#!/usr/bin/env python3
"""DEPRECATED alias -> the unified primary generator (generate_candidates.py).

The phase-2 complex/tiered families are now part of the single
``all_families.ALL_FAMILIES`` registry that ``generate_candidates.py`` covers by
default, so there is no longer a separate "phase-2 only" generator: the primary
generator emits ALL topics (phase-1 + phase-2) in one run, and ``--auto-complexity``
escalates the phase-2 tiers. This wrapper is kept only so existing commands /
automation keep working; it simply delegates to the unified generator.

Prefer calling ``generate_candidates.py`` directly. All of its flags
(``--out --per-file --max-files --sleep --max-mib --family-index --auto-complexity``
and the complexity knobs) work unchanged.

  python3 scripts/generate_candidates.py --out output --auto-complexity --max-mib 1024

Note: ``--family-index`` now indexes the UNIFIED ordering (phase-1 families first,
then phase-2), not the old phase-2-only list -- use the index reported by
``gen_per_topic.py`` / ``all_families.ALL_FAMILIES`` if you target a single topic.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import generate_candidates as gc  # noqa: E402 -- after sys.path setup

if __name__ == "__main__":
    print(
        "NOTE: phase2_candidate_generator.py is deprecated; generate_candidates.py "
        "now covers ALL topics (phase-1 + phase-2) by default. Delegating to it.",
        file=sys.stderr,
    )
    gc.main()
