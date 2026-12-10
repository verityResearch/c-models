"""Bounded unary/binary predicate entailments with finite countermodels."""

import hashlib
import json

from finite_relational_logic import (
    finite_relational_countermodel,
    finite_relational_entailment,
)


_TOPIC = (
    "Natural-Language to Formal Logic: "
    "Finite Binary-Predicate Entailment"
)
_SIGNATURES = (
    ("Marked", ("Routes", "Returns", "Confirms"), ("amber", "birch")),
    ("Cleared", ("Links", "Mirrors", "Carries"), ("cedar", "delta")),
    ("Ready", ("Sends", "Relays", "Records"), ("ember", "frost")),
    ("Stable", ("Points", "Echoes", "Tracks"), ("granite", "harbor")),
    ("Audited", ("Opens", "Closes", "Checks"), ("indigo", "juniper")),
    ("Valid", ("Leads", "Follows", "Signals"), ("keystone", "lunar")),
    ("Filed", ("Reads", "Writes", "Verifies"), ("meadow", "north")),
    ("Known", ("Calls", "Answers", "Tags"), ("opal", "prairie")),
)


def _var(name):
    return {"kind": "var", "name": name}


def _const(name):
    return {"kind": "const", "name": name}


def _pred(name, term):
    return {"op": "pred", "predicate": name, "term": term}


def _rel(name, left, right):
    return {"op": "rel", "relation": name, "left": left, "right": right}


def _and(left, right):
    return {"op": "and", "left": left, "right": right}


def _implies(left, right):
    return {"op": "implies", "left": left, "right": right}


def _forall(variable, body):
    return {"op": "forall", "variable": variable, "body": body}


def _exists(variable, body):
    return {"op": "exists", "variable": variable, "body": body}


def _claim_for(index, tier):
    pair, side = divmod(index, 2)
    payload = (
        f"finite-binary-predicate-claim-v1\0{pair}\0{tier}"
    ).encode("ascii")
    return side == (hashlib.sha256(payload).digest()[0] & 1)


def _check(predicates, relations, constants, premises, conclusion, expected):
    check = {
        "kind": "finite_relational_entailment",
        "domain_size": 2,
        "predicates": list(predicates),
        "relations": list(relations),
        "constants": list(constants),
        "premises": premises,
        "conclusion": conclusion,
        # Required by the strict schema, but ignored by the semantic oracle.
        "claim": False,
    }
    actual = finite_relational_entailment(check)
    if actual is not expected:
        raise AssertionError(
            "binary-predicate construction polarity disagrees with oracle"
        )
    check["claim"] = actual
    return check


def _countermodel_text(check):
    witness = finite_relational_countermodel(check)
    if witness is None:
        raise AssertionError("invalid binary-predicate case lacks countermodel")
    return json.dumps(
        witness, ensure_ascii=True, separators=(",", ":"), sort_keys=True
    )


def _term_text(term):
    return term["name"]


def _formula_text(formula):
    op = formula["op"]
    if op == "pred":
        return f"{formula['predicate']}({_term_text(formula['term'])})"
    if op == "rel":
        return (
            f"{formula['relation']}({_term_text(formula['left'])},"
            f"{_term_text(formula['right'])})"
        )
    if op == "not":
        return f"not {_formula_text(formula['operand'])}"
    if op in ("and", "or", "implies"):
        symbol = {"and": "and", "or": "or", "implies": "implies"}[op]
        return (
            f"({_formula_text(formula['left'])} {symbol} "
            f"{_formula_text(formula['right'])})"
        )
    quantifier = "for every" if op == "forall" else "for some"
    return (
        f"({quantifier} {formula['variable']}: "
        f"{_formula_text(formula['body'])})"
    )


def _tier_zero(relations, constants, valid):
    edge, converse = relations[:2]
    source, target = constants
    premises = [
        _rel(edge, _const(source), _const(target)),
        _forall(
            "x",
            _forall(
                "y",
                _implies(
                    _rel(edge, _var("x"), _var("y")),
                    _rel(converse, _var("y"), _var("x")),
                ),
            ),
        ),
    ]
    conclusion = (
        _rel(converse, _const(target), _const(source))
        if valid
        else _rel(converse, _const(source), _const(target))
    )
    return (), relations[:2], constants, premises, conclusion, (
        "the edge rule reverses argument order"
        if valid
        else "the rule does not license preserving the edge order"
    )


def _tier_one(predicate, relation, constant, valid):
    premises = [
        _exists("target", _rel(relation, _const(constant), _var("target"))),
        _forall(
            "source",
            _forall(
                "target",
                _implies(
                    _rel(relation, _var("source"), _var("target")),
                    _pred(predicate, _var("target")),
                ),
            ),
        ),
    ]
    conclusion = (
        _exists("witness", _pred(predicate, _var("witness")))
        if valid
        else _pred(predicate, _const(constant))
    )
    return (predicate,), (relation,), (constant,), premises, conclusion, (
        "an outgoing edge supplies a target witness with the property"
        if valid
        else "a target property cannot be moved back to the named source"
    )


def _tier_two(relations, valid):
    first, second, third = relations
    premises = [
        _exists(
            "source",
            _exists(
                "middle",
                _rel(first, _var("source"), _var("middle")),
            ),
        ),
        _forall(
            "source",
            _forall(
                "middle",
                _implies(
                    _rel(first, _var("source"), _var("middle")),
                    _exists(
                        "target",
                        _and(
                            _rel(second, _var("middle"), _var("target")),
                            _rel(third, _var("target"), _var("source")),
                        ),
                    ),
                ),
            ),
        ),
    ]
    conclusion = (
        _exists(
            "left",
            _exists("right", _rel(third, _var("left"), _var("right"))),
        )
        if valid
        else _forall(
            "left",
            _exists("right", _rel(third, _var("left"), _var("right"))),
        )
    )
    return (), relations, (), premises, conclusion, (
        "the witnessed two-hop rule forces at least one third-relation edge"
        if valid
        else "one witnessed chain does not give every source a third edge"
    )


def _tier_three(relations, valid):
    first, converse = relations[:2]
    premises = [
        _forall(
            "source",
            _exists(
                "target", _rel(first, _var("source"), _var("target"))
            ),
        ),
        _forall(
            "source",
            _forall(
                "target",
                _implies(
                    _rel(first, _var("source"), _var("target")),
                    _rel(converse, _var("target"), _var("source")),
                ),
            ),
        ),
    ]
    conclusion = (
        _forall(
            "source",
            _exists(
                "target",
                _rel(converse, _var("target"), _var("source")),
            ),
        )
        if valid
        else _exists(
            "target",
            _forall(
                "source",
                _rel(converse, _var("target"), _var("source")),
            ),
        )
    )
    return (), relations[:2], (), premises, conclusion, (
        "each source keeps its possibly dependent witness under the converse rule"
        if valid
        else "dependent witnesses need not collapse to one common witness"
    )


def family_binary_predicate_inference(idx, complexity=0):
    """Return one oracle-derived binary-predicate entailment case."""
    if type(idx) is not int or idx < 0:
        raise ValueError(
            "family_binary_predicate_inference: idx must be a non-negative "
            "integer"
        )
    if type(complexity) is not int or complexity < 0:
        raise ValueError(
            "family_binary_predicate_inference: complexity must be a "
            "non-negative integer"
        )
    tier = min(complexity, 3)
    valid = _claim_for(idx, tier)
    predicate, relations, constants = _SIGNATURES[idx % len(_SIGNATURES)]
    if tier == 0:
        parts = _tier_zero(relations, constants, valid)
    elif tier == 1:
        parts = _tier_one(predicate, relations[0], constants[0], valid)
    elif tier == 2:
        parts = _tier_two(relations, valid)
    else:
        parts = _tier_three(relations, valid)
    predicates, used_relations, used_constants, premises, conclusion, reason = parts
    check = _check(
        predicates,
        used_relations,
        used_constants,
        premises,
        conclusion,
        valid,
    )
    relation_text = ", ".join(used_relations)
    no_unique_name = (
        " Named constants may denote the same object."
        if used_constants
        else ""
    )
    instruction = (
        "Over exactly two objects, interpret "
        f"{relation_text} as binary relations"
        + (
            f" and {', '.join(predicates)} as unary predicates"
            if predicates
            else ""
        )
        + ". Premises: "
        + "; ".join(_formula_text(premise) for premise in premises)
        + ". Proposed conclusion: "
        + _formula_text(conclusion)
        + ". Decide whether the conclusion follows in every interpretation."
        + no_unique_name
        + " Answer VALID or INVALID."
    )
    if valid:
        thought = (
            "Relational first-order logic applies: "
            f"{reason}. Exhaustive enumeration of all unary extensions, "
            "ordered-pair extensions, and constant denotations finds no "
            "premise-satisfying countermodel on the declared two-object domain."
        )
        response = (
            "VALID — every interpretation of the declared two-object domain "
            "that satisfies the premises also satisfies the conclusion."
        )
    else:
        witness = _countermodel_text(check)
        thought = (
            "Relational first-order logic rejects the inference: "
            f"{reason}. Complete deterministic two-object countermodel: {witness}"
        )
        response = f"INVALID — complete two-object countermodel: {witness}"
    return {
        "instruction": instruction,
        "thought": thought,
        "response": response,
        "topic": _TOPIC,
        "_check": check,
    }
