"""Compositional finite-set identities with exhaustive oracle replay."""

import hashlib

from finite_set_relation import finite_set_relation_counterexample


_TOPIC = (
    "Natural-Language to Formal Logic: Finite Set Algebra Identities"
)
_SIGNATURES = (
    ("Amber", "Birch", "Cedar"),
    ("Delta", "Ember", "Frost"),
    ("Granite", "Harbor", "Indigo"),
    ("Juniper", "Keystone", "Lunar"),
)


def _var(name):
    return {"op": "var", "name": name}


def _unary(op, operand):
    return {"op": op, "operand": operand}


def _binary(op, left, right):
    return {"op": op, "left": left, "right": right}


def _base_identity(tier, names, *, valid):
    a, b, c = (_var(name) for name in names)
    if tier == 0:
        if not valid:
            return (
                _unary("complement", _unary("complement", a)),
                _unary("complement", a),
                (names[0],),
                "the false claim that double complement equals complement",
            )
        return (
            _unary("complement", _unary("complement", a)),
            a,
            (names[0],),
            "the double-complement law",
        )
    if tier == 1:
        if not valid:
            return (
                _unary("complement", _binary("union", a, b)),
                _binary(
                    "union",
                    _unary("complement", a),
                    _unary("complement", b),
                ),
                names[:2],
                "the invalid union-for-intersection version of De Morgan's law",
            )
        return (
            _unary("complement", _binary("union", a, b)),
            _binary(
                "intersection",
                _unary("complement", a),
                _unary("complement", b),
            ),
            names[:2],
            "De Morgan's law for set union",
        )
    if tier == 2:
        if not valid:
            return (
                _binary("intersection", a, _binary("union", b, c)),
                _binary(
                    "intersection",
                    _binary("intersection", a, b),
                    _binary("intersection", a, c),
                ),
                names,
                "the invalid conjunction of the two distributive branches",
            )
        return (
            _binary("intersection", a, _binary("union", b, c)),
            _binary(
                "union",
                _binary("intersection", a, b),
                _binary("intersection", a, c),
            ),
            names,
            "the distributive law of intersection over union",
        )
    if valid:
        return (
            _binary("difference", a, _binary("union", b, c)),
            _binary(
                "intersection",
                _binary("difference", a, b),
                _binary("difference", a, c),
            ),
            names,
            "the set-difference form of De Morgan's law",
        )
    return (
        _binary("difference", a, _binary("union", b, c)),
        _binary(
            "union",
            _binary("difference", a, b),
            _binary("difference", a, c),
        ),
        names,
        "the invalid union-for-intersection set-difference rewrite",
    )


def _claim_for(idx, tier):
    """Choose one claim per pair via a hidden, hash-randomized orientation."""
    pair, side = divmod(idx, 2)
    payload = f"finite-set-algebra-claim-v2\0{pair}\0{tier}".encode("ascii")
    orientation = hashlib.sha256(payload).digest()[0] & 1
    return side == orientation


def _context_pivot(variables, selector, layer, tier):
    """Build an index-varying set term used by a reversible xor context."""
    count = len(variables)
    first = _var(variables[(selector + layer) % count])
    second = _var(
        variables[(selector // count + layer + 1) % count]
    )
    choice = (selector * 3 + tier * 5 + layer) % 6
    if choice == 0:
        return first
    if choice == 1:
        return _unary("complement", first)
    return _binary(
        (
            "union",
            "intersection",
            "difference",
            "symmetric_difference",
        )[choice - 2],
        first,
        second,
    )


def _apply_contexts(left, right, variables, idx, tier):
    """Place a base identity in reversible deterministic contexts."""
    layers = idx % 4
    selector = idx // 4
    for layer in range(layers):
        pivot = _context_pivot(variables, selector, layer, tier)
        choice = (selector // (4 ** layer) + tier + layer) % 4
        if choice == 0:
            left = _unary("complement", left)
            right = _unary("complement", right)
        elif choice == 1:
            left = _binary("symmetric_difference", left, pivot)
            right = _binary("symmetric_difference", right, pivot)
        elif choice == 2:
            left = _unary(
                "complement",
                _binary("symmetric_difference", left, pivot),
            )
            right = _unary(
                "complement",
                _binary("symmetric_difference", right, pivot),
            )
        else:
            left = _binary(
                "symmetric_difference", _unary("complement", left), pivot
            )
            right = _binary(
                "symmetric_difference", _unary("complement", right), pivot
            )
    return left, right, layers


def _text(expression):
    op = expression["op"]
    if op == "var":
        return expression["name"]
    if op == "empty":
        return "empty-set"
    if op == "universe":
        return "universe"
    if op == "complement":
        return f"not({_text(expression['operand'])})"
    symbol = {
        "union": "union",
        "intersection": "intersection",
        "difference": "minus",
        "symmetric_difference": "xor",
    }[op]
    return (
        f"({_text(expression['left'])} {symbol} "
        f"{_text(expression['right'])})"
    )


def _extension_text(extension):
    if not extension:
        return "empty-set"
    return "{" + ",".join(str(item) for item in extension) + "}"


def _counterexample_text(counterexample):
    assignments = "; ".join(
        f"{name}={_extension_text(extension)}"
        for name, extension in counterexample["variables"].items()
    )
    return (
        f"{assignments}; left={_extension_text(counterexample['left'])}; "
        f"right={_extension_text(counterexample['right'])}"
    )


def family_set_algebra_composition(idx, complexity=0):
    """Build an index-composed, universally checked finite-set identity."""
    if type(idx) is not int or idx < 0:
        raise ValueError(
            "family_set_algebra_composition: idx must be a non-negative "
            "integer"
        )
    if type(complexity) is not int or complexity < 0:
        raise ValueError(
            "family_set_algebra_composition: complexity must be a "
            "non-negative integer"
        )
    tier = min(complexity, 3)
    valid = _claim_for(idx, tier)
    names = _SIGNATURES[idx % len(_SIGNATURES)]
    left, right, variables, law = _base_identity(
        tier, names, valid=valid
    )
    left, right, layers = _apply_contexts(
        left, right, variables, idx, tier
    )
    check = {
        "kind": "finite_set_relation_identity",
        "sort": "set",
        "domain_size": 3,
        "variables": list(variables),
        "left": left,
        "right": right,
        "claim": valid,
    }
    counterexample = (
        None if valid else finite_set_relation_counterexample(check)
    )
    if not valid and counterexample is None:
        raise AssertionError(
            "constructed invalid set identity has no counterinterpretation"
        )
    variable_text = ", ".join(variables)
    instruction = (
        f"Over a three-element universe, let {variable_text} be arbitrary "
        f"sets. Does {_text(left)} = {_text(right)} hold for every assignment? "
        "Here xor means symmetric difference. Answer VALID or INVALID."
    )
    if valid:
        thought = (
            f"Finite set algebra gives {law}. Applying the same reversible "
            f"complement or xor context preserves equality; this adds {layers} "
            "layer(s). Exhaustive enumeration finds equal extensions for every "
            "subset assignment."
        )
        response = (
            "VALID — both expressions denote the same set for every assignment."
        )
    else:
        witness = _counterexample_text(counterexample)
        thought = (
            f"Finite set algebra rejects {law}. After {layers} reversible "
            f"layer(s), exhaustive enumeration gives this counterinterpretation: "
            f"{witness}. The unequal "
            "extensions refute the universal identity."
        )
        response = f"INVALID — counterinterpretation: {witness}."
    return {
        "instruction": instruction,
        "thought": thought,
        "response": response,
        "topic": _TOPIC,
        "_check": check,
    }
