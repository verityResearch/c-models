"""Registry adapter: expose the composition engine as a family callable.

``composition_family(idx, complexity=0)`` maps the generator's complexity knob to the
composition DEPTH K (= 2 + complexity), so ``--auto-complexity`` (raised via
``--max-complexity``) drives K unboundedly -- the "99+ tiers" knob. Accepts ``complexity``,
so ``generate_candidates._accepts_complexity`` dispatches it like a tiered family.
"""
from composition.engine import compose


def composition_family(idx, complexity=0):
    return compose(idx, k=2 + max(0, int(complexity)))
