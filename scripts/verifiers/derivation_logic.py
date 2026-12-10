"""Formula parser and bounded finite-model entailment checker for derivation-judge rows.

Used by scripts/think_transform.py to write per-step verification traces, and usable as an independent checker of derivation bundles
(each derived line must be entailed by exactly the lines it cites; a countermodel must satisfy the premises and falsify the conclusion).

Grammar (unicode connectives): atoms ``P`` (zero arity), ``P(t, ...)``, ``¬``, ``∧``, ``∨``, ``→`` (right associative), ``↔``,
``∀x``/``∃x`` binding tightly to the next unary formula; ``∀x. φ`` (a dot) extends to the end of the enclosing formula.

Semantics: "entailed" means no countermodel exists among all interpretations over domains of 1..3 elements in which every constant
(each unbound term) may denote any element, constants are not forced to differ, and every predicate extension is arbitrary. Quantifier-free
problems need only the 1-element domain. This is sound for refuting entailment (a found model is a real countermodel) and complete for the
generalisation / existential-merge faults these rows contain; a problem whose search space exceeds the cap raises ``TooBig`` and callers
must treat the row as unverifiable.
"""
import itertools
import re

TOK = re.compile(r"\s*(↔|→|∧|∨|¬|∀|∃|\(|\)|,|\.|[A-Za-z_]\w*)")
MAX_SEARCH = 1 << 22


class TooBig(ValueError):
    pass


def toks(s):
    out = []
    i = 0
    s = s.rstrip()
    while i < len(s):
        m = TOK.match(s, i)
        if not m:
            raise ValueError("tok " + s[i:])
        out.append(m.group(1))
        i = m.end()
    return out


def parse(s):
    t = toks(s)
    pos = [0]

    def peek():
        return t[pos[0]] if pos[0] < len(t) else None

    def eat(x=None):
        if pos[0] >= len(t):
            raise ValueError("unexpected end")
        v = t[pos[0]]
        if x and v != x:
            raise ValueError("expected " + x)
        pos[0] += 1
        return v

    def iff():
        a = imp()
        while peek() == "↔":
            eat()
            a = ("iff", a, imp())
        return a

    def imp():
        a = orr()
        if peek() == "→":
            eat()
            return ("imp", a, imp())
        return a

    def orr():
        a = andd()
        while peek() == "∨":
            eat()
            a = ("or", a, andd())
        return a

    def andd():
        a = un()
        while peek() == "∧":
            eat()
            a = ("and", a, un())
        return a

    def un():
        p = peek()
        if p == "¬":
            eat()
            return ("not", un())
        if p in ("∀", "∃"):
            eat()
            v = eat()
            if peek() == ".":
                eat()
                return ("all" if p == "∀" else "ex", v, iff())      # a dot extends to the end of the enclosing formula
            return ("all" if p == "∀" else "ex", v, un())
        if p == "(":
            eat()
            f = iff()
            eat(")")
            return f
        n = eat()
        if not re.fullmatch(r"[A-Za-z_]\w*", n) or n in ("→", "↔"):
            raise ValueError("atom " + n)
        if peek() == "(":
            eat("(")
            a = [eat()]
            while peek() == ",":
                eat()
                a.append(eat())
            eat(")")
            return ("atom", n, tuple(a))
        return ("atom", n, ())

    f = iff()
    if pos[0] != len(t):
        raise ValueError("trailing " + " ".join(t[pos[0]:]))
    return f


def terms(f, bound=()):
    k = f[0]
    if k == "atom":
        return {x for x in f[2] if x not in bound}
    if k == "not":
        return terms(f[1], bound)
    if k in ("all", "ex"):
        return terms(f[2], bound + (f[1],))
    return terms(f[1], bound) | terms(f[2], bound)


def preds(f):
    k = f[0]
    if k == "atom":
        return {(f[1], len(f[2]))}
    if k == "not":
        return preds(f[1])
    if k in ("all", "ex"):
        return preds(f[2])
    return preds(f[1]) | preds(f[2])


def has_quantifier(f):
    k = f[0]
    if k == "atom":
        return False
    if k in ("all", "ex"):
        return True
    if k == "not":
        return has_quantifier(f[1])
    return has_quantifier(f[1]) or has_quantifier(f[2])


def ev(f, interp, domain, env):
    k = f[0]
    if k == "atom":
        return (f[1], tuple(env.get(x, x) for x in f[2])) in interp
    if k == "not":
        return not ev(f[1], interp, domain, env)
    if k == "and":
        return ev(f[1], interp, domain, env) and ev(f[2], interp, domain, env)
    if k == "or":
        return ev(f[1], interp, domain, env) or ev(f[2], interp, domain, env)
    if k == "imp":
        return (not ev(f[1], interp, domain, env)) or ev(f[2], interp, domain, env)
    if k == "iff":
        return ev(f[1], interp, domain, env) == ev(f[2], interp, domain, env)
    q = all if k == "all" else any
    return q(ev(f[2], interp, domain, {**env, f[1]: d}) for d in domain)


def entails(prem, concl):
    """True when no countermodel exists over domains of 1..3 elements (see the module docstring); raises TooBig past the cap."""
    allf = list(prem) + [concl]
    names = sorted(set().union(*[terms(f) for f in allf]))
    plist = sorted(set().union(*[preds(f) for f in allf]))
    sizes = (1, 2, 3) if any(has_quantifier(f) for f in allf) else (1,)
    for n in sizes:
        domain = list(range(n))
        cells = [(p, t) for p, ar in plist for t in itertools.product(domain, repeat=ar)]
        if (n ** len(names)) * (1 << len(cells)) > MAX_SEARCH:
            raise TooBig(f"search space {(n ** len(names)) * (1 << len(cells))} exceeds {MAX_SEARCH}")
        for assign in itertools.product(domain, repeat=len(names)):
            env = dict(zip(names, assign))
            for bits in range(1 << len(cells)):
                interp = {cells[i] for i in range(len(cells)) if bits >> i & 1}
                if all(ev(f, interp, domain, env) for f in prem) and not ev(concl, interp, domain, env):
                    return False
    return True


def parse_countermodel(text, arities=None):
    """Parse a stated countermodel: 'domain {0, 1}, a=0, b=1; R = {(0, 1)}; P = {}' (elements may be names) or the older single-element
    form 'P = {z}' (``arities`` gives each predicate's arity). Returns (domain, constants, interpretation) or None when unparsable,
    inconsistent (elements outside the domain, wrong arity) or under-specified (more than one element but a constant not assigned)."""
    arities = arities or {}
    m = re.search(r"over an? (\d+)-element domain: (?:domain \{([^}]*)\},? ?([^;]*);)? ?(.*?)\. Premises hold", text, re.S)
    if not m:
        return None
    size = int(m.group(1))
    names = [x.strip() for x in (m.group(2) or "").split(",") if x.strip()] or [str(i) for i in range(size)]
    if len(names) != size:
        return None
    index = {nm: i for i, nm in enumerate(names)}
    consts = {}
    for k, v in re.findall(r"(\w+)=(\w+)", m.group(3) or ""):
        if v not in index:
            return None
        consts[k] = index[v]
    interp = set()
    for part in m.group(4).split("; "):
        if " = " not in part:
            continue
        name, ext = part.split(" = ", 1)
        name = name.strip()
        found = re.findall(r"\(([^()]*)\)", ext)
        if found:
            for tup in found:
                items = [x.strip() for x in tup.split(",") if x.strip() != ""]
                if any(x not in index for x in items) or (name in arities and len(items) != arities[name]):
                    return None
                interp.add((name, tuple(index[x] for x in items)))
        elif ext.strip("{} "):
            if size != 1:
                return None
            interp.add((name, tuple([0] * arities.get(name, 1))))
    return list(range(size)), consts, interp


def holds_in_countermodel(formula, model, all_terms):
    domain, consts, interp = model
    if len(domain) > 1 and any(t not in consts for t in all_terms):
        raise ValueError("countermodel does not assign every constant")
    env = {t: consts.get(t, 0) for t in all_terms}
    return ev(formula, interp, domain, env)


def formula_terms(formula):
    return terms(formula)
