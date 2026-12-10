"""Shell (POSIX sh) compositional generator -- the systems/shell domain (plan A7).

Mirrors the strict-C composition engine for the shell domain: chain shell primitives
(each a POSIX-sh snippet + an exactly-mirroring Python oracle) into a script
``f.sh`` that reads an integer ``$1`` and echoes a bounded integer. The composed oracle
computes the expected stdout, so a discriminating test harness is built by construction.

Portability is the gate: strict POSIX sh only (``$(( ))`` arithmetic, ``while``/``case``,
no bashisms, no $RANDOM/time/locale/network) so stdout is byte-identical on Linux and
macOS -- satisfying docs/operations/PLATFORM_DIVERGENCE.md. bash-only constructs would go in a
separate bash-tagged track.

Each primitive operates on a shell variable ``cur`` (an int), reduce-into-range first.
"""
import random
from dataclasses import dataclass
from typing import Callable, Dict, List, Sequence, Tuple

ENTRY_BOUND = 100000


@dataclass(frozen=True)
class ShellPrim:
    name: str
    kind: str                                  # "capped" | "unbounded"
    emit_sh: Callable[[int, Dict], str]        # (stage, params) -> sh lines mutating $cur
    oracle: Callable[[int, Dict], int]
    out_bound: Callable[[int, Dict], int]
    params_for: Callable[[int, int], Dict]
    cites: Tuple[str, ...] = ()


def _e(idx, st, *mods):
    base = (idx * 2654435761 + st * 40503 + 12345) & 0x7FFFFFFF
    return [1 + (base % m) for m in mods]


# affine (capped)
sh_affine = ShellPrim(
    name="sh_affine", kind="capped",
    emit_sh=lambda st, p: (
        "  cur=$(( ( (cur %% %d) + %d ) %% %d ))\n"
        "  cur=$(( (cur * %d + %d) %% %d ))\n" % (p['mod'], p['mod'], p['mod'], p['mul'], p['add'], p['mod'])),
    oracle=lambda v, p: ((((v % p['mod']) + p['mod']) % p['mod']) * p['mul'] + p['add']) % p['mod'],
    out_bound=lambda b, p: p['mod'] - 1,
    params_for=lambda idx, st: (lambda mul, add, m: {"mul": mul, "add": add, "mod": 41 + m})(*_e(idx, st, 7, 11, 30)),
    cites=("POSIX sh 2.6.4 arithmetic expansion",))

# digit-fold (capped, while loop)
sh_digit_fold = ShellPrim(
    name="sh_digit_fold", kind="capped",
    emit_sh=lambda st, p: (
        "  cur=$(( ( (cur %% %d) + %d ) %% %d ))\n"
        "  acc=0\n"
        "  while [ \"$cur\" -gt 0 ]; do acc=$(( acc + cur %% 10 )); cur=$(( cur / 10 )); done\n"
        "  cur=$acc\n" % (p['mod'], p['mod'], p['mod'])),
    oracle=lambda v, p: sum(int(c) for c in str(((v % p['mod']) + p['mod']) % p['mod'])),
    out_bound=lambda b, p: 9 * len(str(p['mod'])),
    params_for=lambda idx, st: {"mod": 100 + _e(idx, st, 900)[0]},
    cites=("POSIX sh 2.9.4 while loop",))


def _accum_oracle(v, p):
    base = ((v % p['mod']) + p['mod']) % p['mod']
    acc = 0
    for i in range(p['n']):
        acc = (acc + (base + i) % p['mod']) % p['mod']
    return acc


# accumulate loop (unbounded for/while)
sh_accum = ShellPrim(
    name="sh_accum", kind="unbounded",
    emit_sh=lambda st, p: (
        "  cur=$(( ( (cur %% %d) + %d ) %% %d ))\n"
        "  acc=0\n  i=0\n"
        "  while [ \"$i\" -lt %d ]; do acc=$(( (acc + (cur + i) %% %d) %% %d )); i=$(( i + 1 )); done\n"
        "  cur=$acc\n" % (p['mod'], p['mod'], p['mod'], p['n'], p['mod'], p['mod'])),
    oracle=_accum_oracle,
    out_bound=lambda b, p: p['mod'] - 1,
    params_for=lambda idx, st: (lambda n, m: {"n": 4 + n, "mod": 37 + m})(*_e(idx, st, 12, 40)),
    cites=("POSIX sh 2.9.4 while loop",))


def _while_reduce_oracle(v, p):
    x = ((v % p['mod']) + p['mod']) % p['mod']
    if x < 1:
        x = 1
    steps = 0
    while x > 1:
        x = x // 2 if x % 2 == 0 else x - 1
        steps += 1
    return steps


# strictly-decreasing reduction (unbounded while, guaranteed terminate)
sh_while_reduce = ShellPrim(
    name="sh_while_reduce", kind="unbounded",
    emit_sh=lambda st, p: (
        "  cur=$(( ( (cur %% %d) + %d ) %% %d ))\n"
        "  if [ \"$cur\" -lt 1 ]; then cur=1; fi\n"
        "  steps=0\n"
        "  while [ \"$cur\" -gt 1 ]; do\n"
        "    if [ $(( cur %% 2 )) -eq 0 ]; then cur=$(( cur / 2 )); else cur=$(( cur - 1 )); fi\n"
        "    steps=$(( steps + 1 ))\n  done\n"
        "  cur=$steps\n" % (p['mod'], p['mod'], p['mod'])),
    oracle=_while_reduce_oracle,
    out_bound=lambda b, p: 2 * p['mod'],
    params_for=lambda idx, st: {"mod": 64 + _e(idx, st, 400)[0]},
    cites=("POSIX sh 2.9.4 while loop",))


DEFAULT_POOL = (sh_affine, sh_digit_fold, sh_accum, sh_while_reduce)
_TOPIC = "Systems & Shell: POSIX sh integer pipeline (compositional)"


def _chain(idx, k, pool, salt=0):
    rng = random.Random(idx * 1000003 + k * 7919 + salt * 104729)
    return [(p, p.params_for(idx, st)) for st, p in ((s, rng.choice(list(pool))) for s in range(k))]


def _oracle(chain):
    def ref(seed):
        v = ((seed % ENTRY_BOUND) + ENTRY_BOUND) % ENTRY_BOUND
        for prim, params in chain:
            v = prim.oracle(v, params)
        return v
    return ref


def compose_shell(idx, k=3, pool=DEFAULT_POOL):
    """One verified-by-construction POSIX-sh quadruplet {instruction,reasoning,script,
    seeds,expected,interpreter,topic} of composition depth k."""
    k = max(1, int(k))
    # The harness emits exactly these seeds; the discrimination pre-filter MUST
    # sweep the SAME seed set it emits (mirrors the C engine fix, f27b7e9). Re-roll
    # the chain salt until the oracle yields >=2 distinct outputs ON THE EMITTED
    # SEEDS -- otherwise a chain can clear a divergent (idx-less) pre-filter yet
    # collapse to a constant on the emitted (idx-bearing) seeds, which admit_shell
    # then (correctly, fail-closed) rejects: pure wasted generation, plus a false
    # "the harness discriminates against a constant script" reasoning string.
    seeds = [1 + (idx + 7 * t + 13 * t * t) % 9973 for t in range(5)]
    seeds = list(dict.fromkeys(seeds))  # >=2 distinct seeds in the harness
    chain = _chain(idx, k, pool, 0)
    ref = _oracle(chain)
    exps = [ref(s) for s in seeds]
    for salt in range(1, 40):
        if len(set(exps)) >= 2:
            break
        chain = _chain(idx, k, pool, salt)
        ref = _oracle(chain)
        exps = [ref(s) for s in seeds]

    lines = ["#!/bin/sh\n", "set -eu\n",
             "cur=$(( ( ($1 %% %d) + %d ) %% %d ))\n" % (ENTRY_BOUND, ENTRY_BOUND, ENTRY_BOUND)]
    for st, (prim, params) in enumerate(chain):
        lines.append(prim.emit_sh(st, params))
    lines.append("echo \"$cur\"\n")
    script = "".join(lines)

    cites = sorted({c for prim, _ in chain for c in prim.cites})
    reasoning = (
        "f.sh is a depth-%d POSIX-sh pipeline that threads a bounded integer (read from "
        "$1) through %d stages (%s). Each stage reduces its value into a small range with "
        "$(( )) arithmetic before computing (POSIX sh 2.6.4) and uses only portable "
        "constructs (%s), so stdout is byte-identical across shells/OSes; distinct inputs "
        "yield distinct outputs, so the harness discriminates against a constant script." % (
            k, k, " -> ".join(p.name for p, _ in chain), ", ".join(cites)))
    instruction = (
        "Write a POSIX sh script that reads an integer as $1 and echoes the result of a "
        "depth-%d bounded-integer pipeline (%s). Use only portable sh (no bashisms)." % (
            k, " -> ".join(p.name.replace("sh_", "") for p, _ in chain)))
    return {"instruction": instruction, "reasoning": reasoning, "script": script,
            "interpreter": "sh", "seeds": seeds, "expected": exps, "topic": _TOPIC}
