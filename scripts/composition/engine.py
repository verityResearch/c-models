"""Composition engine: chain K primitives into one verified-by-construction quadruplet.

A depth-K program threads a bounded int carry through K primitive instances. The
composed Python oracle (left-fold of the primitive oracles) computes the final scalar,
so the discriminating testbench is built by construction. Deterministic in (idx, K).
"""
import random
from typing import Dict, List, Sequence, Tuple

from composition.primitives import DEFAULT_POOL, ENTRY_BOUND, Primitive, load_full_pool

MAX_SETTLE_SALTS = 2048


def _build_chain(idx: int, k: int, pool: Sequence[Primitive], salt: int = 0) -> List[Tuple[Primitive, Dict]]:
    rng = random.Random(idx * 1000003 + k * 7919 + salt * 104729)
    chain = []
    for stage in range(k):
        prim = rng.choice(list(pool))
        chain.append((prim, prim.params_for(idx, stage)))
    return chain


def _discriminates(ref, samples: int = 48) -> bool:
    """True iff the composed oracle yields >=2 distinct outputs over a seed sweep -- so a
    constant-return stub cannot satisfy the testbench (the gate's discrimination check)."""
    seen = set()
    for t in range(samples):
        seen.add(ref(1 + (7 * t + 13 * t * t) % 9973))
        if len(seen) >= 2:
            return True
    return False


def _composed_oracle(chain: List[Tuple[Primitive, Dict]]):
    def ref(seed: int) -> int:
        v = ((seed % ENTRY_BOUND) + ENTRY_BOUND) % ENTRY_BOUND
        for prim, params in chain:
            v = prim.oracle(v, params)
        return v
    return ref


def _final_bound(chain) -> int:
    bound = ENTRY_BOUND
    for prim, params in chain:
        bound = prim.out_bound(bound, params)
    return bound


def _pick_seeds(idx: int, ref, want: int = 5) -> List[int]:
    """Deterministically pick seeds whose outputs include >=2 distinct values, so a
    constant-return stub fails the testbench. Never raises (falls back to distinct seeds)."""
    pool, seen = [], set()
    for t in range(600):
        s = 1 + (idx + 7 * t + 13 * t * t) % 9973
        if s not in seen:
            seen.add(s)
            pool.append(s)
    base = pool[0]
    v0 = ref(base)
    chosen = [base]
    # add the first seed that yields a different output (guarantees discrimination)
    alt = next((s for s in pool[1:] if ref(s) != v0), None)
    if alt is not None:
        chosen.append(alt)
    for s in pool:
        if len(chosen) >= want:
            break
        if s not in chosen:
            chosen.append(s)
    return chosen[:want]


def _testbench(fn: str, seeds: List[int], exps: List[int]) -> str:
    asserts = "\n".join("    assert(%s(%d) == %d);" % (fn, s, e) for s, e in zip(seeds, exps))
    return ("#include <assert.h>\n"
            "int %s(int seed);\n"
            "int main(void) {\n"
            "%s\n"
            "    return 0;\n}\n" % (fn, asserts))


def _reasoning(fn: str, chain, final_bound: int) -> str:
    clauses, cites = [], set()
    for stage, (prim, params) in enumerate(chain):
        clauses.append("stage %d (%s) reduces its input modulo a small constant before "
                       "any arithmetic and yields a value in [0, %d]"
                       % (stage, prim.name.replace("_", " "), prim.out_bound(ENTRY_BOUND, params)))
        cites.update(prim.cites)
    cite_str = ", ".join(sorted(cites)) or "ISO C11 6.5"
    return ("%s is a depth-%d composition pipeline that threads a single bounded integer "
            "carry through %d stages: %s. Every stage reduces its input into a small range "
            "BEFORE any arithmetic, so per SEI CERT INT30-C/INT32-C and %s no value, "
            "intermediate, or accumulation overflows; the final result is bounded by %d. "
            "Distinct seeds drive distinct carries through the chain and therefore distinct "
            "outputs, so the testbench discriminates against any constant-return stub (ISO "
            "C11 6.8.6.4)." % (fn, len(chain), len(chain),
                               "; ".join(clauses), cite_str, final_bound))


def _instruction(fn: str, chain) -> str:
    steps = " -> ".join(prim.name.replace("_", " ") for prim, _ in chain)
    return ("Implement int %s(int seed): a depth-%d pipeline that threads a bounded "
            "integer through these stages in order: %s. Each stage reduces its input "
            "into a small range before computing, and the function returns the final "
            "bounded integer." % (fn, len(chain), steps))


def _settle(idx: int, k: int, pool):
    """Deterministically pick the chain + testbench seeds for (idx, k): re-roll until the
    ACTUAL emitted testbench has >=2 distinct expected values (so the gate never rejects it
    as testbench_inadequate). Tied to _pick_seeds' real output (not a separate seed pool)
    -- a deep composition can be a near-fixed-point that varies on a few stray seeds yet
    collapses on the testbench's. Single source of truth shared by compose + verification."""
    chain = _build_chain(idx, k, pool, 0)
    ref = _composed_oracle(chain)
    seeds = _pick_seeds(idx, ref)
    exps = [ref(s) for s in seeds]
    for salt in range(1, MAX_SETTLE_SALTS):
        if len(set(exps)) >= 2:
            break
        chain = _build_chain(idx, k, pool, salt)
        ref = _composed_oracle(chain)
        seeds = _pick_seeds(idx, ref)
        exps = [ref(s) for s in seeds]
    if len(set(exps)) < 2:
        raise RuntimeError(
            "composition chain did not produce a discriminating testbench "
            "after %d salts for idx=%d k=%d" % (MAX_SETTLE_SALTS, idx, k)
        )
    return chain, ref, seeds, exps


def compose_settled(
    idx: int,
    k: int,
    chain: List[Tuple[Primitive, Dict]],
    seeds: List[int],
    exps: List[int],
) -> Dict:
    """Build a composition quadruplet from an already settled primitive chain."""
    k = max(1, int(k))
    fn = "f_%d" % idx

    helpers, body = [], []
    body.append("    int carry_0 = ((seed %% %d) + %d) %% %d;\n" % (ENTRY_BOUND, ENTRY_BOUND, ENTRY_BOUND))
    for stage, (prim, params) in enumerate(chain):
        out = "carry_%d" % (stage + 1)
        body.append("    int %s = 0;\n" % out)
        h, b = prim.emit_c(stage, "carry_%d" % stage, out, params)
        if h:
            helpers.append(h)
        body.append(b)
    code = ("".join(helpers) +
            "int %s(int seed) {\n" % fn +
            "".join(body) +
            "    return carry_%d;\n}\n" % k)

    final_bound = _final_bound(chain)

    return {
        "instruction": _instruction(fn, chain),
        "reasoning": _reasoning(fn, chain, final_bound),
        "code": code,
        "testbench": _testbench(fn, seeds, exps),
        "topic": "Compositional Pipelines: depth-%d primitive composition" % k,
    }


def compose(idx: int, k: int = 3, pool: Sequence[Primitive] = None) -> Dict:
    """Build ONE verified-by-construction strict-C quadruplet of composition depth k.

    ``pool=None`` (default) draws from the FULL pool (base primitives + every
    parity-verified primitive under pool/), so diversity grows as primitives are added."""
    pool = pool if pool is not None else load_full_pool()
    k = max(1, int(k))
    chain, _ref, seeds, exps = _settle(idx, k, pool)
    return compose_settled(idx, k, chain, seeds, exps)
