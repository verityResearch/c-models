"""Compositional finite-relation identities with exhaustive oracle replay."""

import hashlib

from finite_set_relation import finite_set_relation_counterexample


_TOPIC = (
    "Natural-Language to Formal Logic: Finite Relation Algebra Identities"
)
_SIGNATURES = (
    ("Routes", "Links", "Edges"),
    ("Before", "During", "After"),
    ("Parent", "Sibling", "Neighbor"),
    ("Reads", "Writes", "Checks"),
)


def _var(name):
    return {"op": "var", "name": name}


def _unary(op, operand):
    return {"op": op, "operand": operand}


def _binary(op, left, right):
    return {"op": op, "left": left, "right": right}


def _base_identity(tier, names, *, valid):
    r, s, t = (_var(name) for name in names)
    if tier == 0:
        if not valid:
            return (
                _unary("inverse", r),
                r,
                (names[0],),
                "the false claim that every relation equals its inverse",
            )
        return (
            _unary("inverse", _unary("inverse", r)),
            r,
            (names[0],),
            "the inverse-relation involution law",
        )
    if tier == 1:
        if not valid:
            return (
                _unary("inverse", _binary("compose", r, s)),
                _binary(
                    "compose", _unary("inverse", r), _unary("inverse", s)
                ),
                names[:2],
                "the invalid non-reversing converse-of-composition rule",
            )
        return (
            _unary("inverse", _binary("compose", r, s)),
            _binary(
                "compose", _unary("inverse", s), _unary("inverse", r)
            ),
            names[:2],
            "the converse-of-composition reversal law",
        )
    if tier == 2:
        if not valid:
            return (
                _binary("compose", _binary("compose", r, s), t),
                _binary("compose", r, _binary("compose", t, s)),
                names,
                "the invalid reordered associativity claim",
            )
        return (
            _binary("compose", _binary("compose", r, s), t),
            _binary("compose", r, _binary("compose", s, t)),
            names,
            "associativity of relational composition",
        )
    if valid:
        return (
            _binary("compose", r, _binary("union", s, t)),
            _binary(
                "union",
                _binary("compose", r, s),
                _binary("compose", r, t),
            ),
            names,
            "left distributivity of composition over relation union",
        )
    return (
        _binary("compose", r, _binary("intersection", s, t)),
        _binary(
            "intersection",
            _binary("compose", r, s),
            _binary("compose", r, t),
        ),
        names,
        "the invalid equality form of composition over relation intersection",
    )


def _claim_for(idx, tier):
    """Choose one claim per pair via a hidden, hash-randomized orientation."""
    pair, side = divmod(idx, 2)
    payload = f"finite-relation-algebra-claim-v2\0{pair}\0{tier}".encode("ascii")
    orientation = hashlib.sha256(payload).digest()[0] & 1
    return side == orientation


def _context_pivot(variables, selector, layer, tier):
    """Build an index-varying relation used by a reversible xor context."""
    count = len(variables)
    first = _var(variables[(selector + layer) % count])
    second = _var(
        variables[(selector // count + layer + 1) % count]
    )
    choice = (selector * 3 + tier * 5 + layer) % 6
    if choice == 0:
        return first
    if choice == 1:
        return _unary("inverse", first)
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
    """Place a relation law inside reversible deterministic contexts."""
    layers = idx % 4
    selector = idx // 4
    for layer in range(layers):
        pivot = _context_pivot(variables, selector, layer, tier)
        choice = (selector // (4 ** layer) + tier + layer) % 4
        if choice == 0:
            left = _unary("inverse", left)
            right = _unary("inverse", right)
        elif choice == 1:
            left = _binary("symmetric_difference", left, pivot)
            right = _binary("symmetric_difference", right, pivot)
        elif choice == 2:
            left = _unary(
                "inverse",
                _binary("symmetric_difference", left, pivot),
            )
            right = _unary(
                "inverse",
                _binary("symmetric_difference", right, pivot),
            )
        else:
            left = _binary(
                "symmetric_difference", _unary("inverse", left), pivot
            )
            right = _binary(
                "symmetric_difference", _unary("inverse", right), pivot
            )
    return left, right, layers


def _text(expression):
    op = expression["op"]
    if op == "var":
        return expression["name"]
    if op == "empty":
        return "empty-relation"
    if op == "identity":
        return "identity-relation"
    if op == "inverse":
        return f"inv({_text(expression['operand'])})"
    symbol = {
        "union": "union",
        "intersection": "intersection",
        "difference": "minus",
        "symmetric_difference": "xor",
        "compose": "then",
    }[op]
    return (
        f"({_text(expression['left'])} {symbol} "
        f"{_text(expression['right'])})"
    )


def _extension_text(extension):
    if not extension:
        return "empty-relation"
    return "{" + ",".join(
        f"({source},{target})" for source, target in extension
    ) + "}"


def _counterexample_text(counterexample):
    assignments = "; ".join(
        f"{name}={_extension_text(extension)}"
        for name, extension in counterexample["variables"].items()
    )
    return (
        f"{assignments}; left={_extension_text(counterexample['left'])}; "
        f"right={_extension_text(counterexample['right'])}"
    )


def family_relation_algebra_composition(idx, complexity=0):
    """Build an index-composed, universally checked relation identity."""
    if type(idx) is not int or idx < 0:
        raise ValueError(
            "family_relation_algebra_composition: idx must be a non-negative "
            "integer"
        )
    if type(complexity) is not int or complexity < 0:
        raise ValueError(
            "family_relation_algebra_composition: complexity must be a "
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
        "sort": "relation",
        "domain_size": 2,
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
            "constructed invalid relation identity has no counterinterpretation"
        )
    variable_text = ", ".join(variables)
    instruction = (
        f"On a two-object domain, let {variable_text} be arbitrary binary "
        f"relations. Does {_text(left)} = {_text(right)} hold for every "
        "assignment? Here 'then' is composition and xor is symmetric "
        "difference. Answer VALID or INVALID."
    )
    if valid:
        detail = (
            f" Inverse-pair normalization reduces {_text(left)} and "
            f"{_text(right)} to the same relation."
            if tier == 0 else ""
        )
        base_reason = (
            f"{law.capitalize()} establishes the base equality."
            if tier == 0
            else f"Finite relation algebra gives {law} as the base equality."
        )
        thought = (
            f"{base_reason} Identical inverse or xor contexts on both sides "
            f"preserve it.{detail} Hence "
            "the displayed expressions are equal for every assignment; "
            "enumeration confirms this."
        )
        response = (
            "VALID — both expressions denote the same ordered-pair set for "
            "every assignment."
        )
    else:
        witness = _counterexample_text(counterexample)
        thought = (
            f"Finite relation algebra rejects {law}. After {layers} reversible "
            f"layer(s), exhaustive enumeration gives this counterinterpretation: "
            f"{witness}. The unequal "
            "ordered-pair extensions refute the universal identity."
        )
        response = f"INVALID — counterinterpretation: {witness}."
    return {
        "instruction": instruction,
        "thought": thought,
        "response": response,
        "topic": _TOPIC,
        "_check": check,
    }
