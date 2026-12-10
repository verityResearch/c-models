"""Four finite-domain predicate-entailment proof shapes.

Every tier emits a strict ``finite_monadic_entailment`` record.  The oracle
enumerates all bounded interpretations rather than trusting the proof prose.
"""

from finite_monadic_logic import finite_monadic_entailment


_TOPIC = (
    "Natural-Language to Formal Logic: "
    "Finite Monadic Predicate Entailment"
)
_SIGNATURES = (
    (("Inspected", "Approved", "Archived"), "amber_packet"),
    (("Measured", "Calibrated", "Released"), "cedar_fixture"),
    (("Reviewed", "Certified", "Recorded"), "indigo_entry"),
    (("Tested", "Validated", "Published"), "river_sample"),
)


def _var(name):
    return {"kind": "var", "name": name}


def _const(name):
    return {"kind": "const", "name": name}


def _pred(predicate, term):
    return {"op": "pred", "predicate": predicate, "term": term}


def _implies(left, right):
    return {"op": "implies", "left": left, "right": right}


def _forall(variable, body):
    return {"op": "forall", "variable": variable, "body": body}


def _exists(variable, body):
    return {"op": "exists", "variable": variable, "body": body}


def _check(predicates, constants, premises, conclusion):
    check = {
        "kind": "finite_monadic_entailment",
        "domain_size": 2,
        "predicates": list(predicates),
        "constants": list(constants),
        "premises": premises,
        "conclusion": conclusion,
        "claim": True,
    }
    check["claim"] = finite_monadic_entailment(check)
    return check


def _claim_for(idx, tier):
    """Alternate polarity without coupling truth to surface signatures."""
    return ((idx // len(_SIGNATURES)) + tier) % 2 == 0


def _pack(instruction, thought, response, check):
    return {
        "instruction": instruction,
        "thought": thought,
        "response": response,
        "topic": _TOPIC,
        "_check": check,
    }


def family_predicate_inference(idx, complexity=0):
    """Return universal, existential, chained, or propagated inference."""
    if type(idx) is not int or idx < 0:
        raise ValueError(
            "family_predicate_inference: idx must be a non-negative integer"
        )
    if type(complexity) is not int or complexity < 0:
        raise ValueError(
            "family_predicate_inference: complexity must be a non-negative "
            "integer"
        )
    tier = max(0, min(complexity, 3))
    predicates, constant = _SIGNATURES[idx % len(_SIGNATURES)]
    valid = _claim_for(idx, tier)
    return (
        _universal_instantiation,
        _existential_generalization,
        _horn_chain,
        _existential_propagation,
    )[tier](predicates, constant, valid)


def _universal_instantiation(predicates, constant, valid):
    source, target, unrelated = predicates
    premise_rule = _forall(
        "x",
        _implies(_pred(source, _var("x")), _pred(target, _var("x"))),
    )
    premise_fact = _pred(source, _const(constant))
    conclusion = _pred(
        target if valid else unrelated, _const(constant)
    )
    check = _check(
        (source, target) if valid else predicates,
        (constant,),
        [premise_rule, premise_fact],
        conclusion,
    )
    instruction = (
        f"In a nonempty two-object domain, every {source.lower()} object is "
        f"{target.lower()}, and the named object {constant} is "
        f"{source.lower()}. Does it follow that {constant} is "
        f"{(target if valid else unrelated).lower()}? Answer VALID or INVALID."
    )
    if valid:
        thought = (
            "In first-order predicate logic, universal instantiation applies "
            "the rule ∀x(Source(x) → Target(x)) to the named constant. The "
            "fact Source(constant) then yields Target(constant) by modus "
            "ponens, so no premise-satisfying countermodel exists."
        )
        response = (
            "VALID — universal instantiation followed by modus ponens forces "
            f"the conclusion that {constant} is {target.lower()}."
        )
    else:
        thought = (
            "First-order predicate logic does not transfer the fact to an "
            "unrelated predicate. In a two-object countermodel, make Source "
            "and Target true of the named object's denotation but make the "
            "proposed unrelated predicate false there. Both premises hold "
            "and the conclusion fails."
        )
        response = (
            "INVALID — the premises constrain only the source and target "
            f"predicates, not {unrelated.lower()}."
        )
    return _pack(instruction, thought, response, check)


def _existential_generalization(predicates, constant, valid):
    predicate = predicates[0]
    premise = _pred(predicate, _const(constant))
    conclusion = (
        _exists("witness", _pred(predicate, _var("witness")))
        if valid
        else _forall("object", _pred(predicate, _var("object")))
    )
    check = _check((predicate,), (constant,), [premise], conclusion)
    proposed = (
        f"at least one object is {predicate.lower()}"
        if valid
        else f"every object is {predicate.lower()}"
    )
    instruction = (
        f"In a nonempty two-object domain, the named object {constant} is "
        f"{predicate.lower()}. Does it follow that {proposed}? Answer VALID "
        "or INVALID."
    )
    if valid:
        thought = (
            "Existential generalization in first-order logic uses the named "
            "constant itself as a witness. From Predicate(constant), infer "
            "∃x Predicate(x) in every finite interpretation."
        )
        response = (
            "VALID — the denotation of the named constant witnesses the "
            "existential quantifier."
        )
    else:
        thought = (
            "In first-order predicate logic, a fact about one named object "
            "does not support universal generalization. A two-object "
            "countermodel makes the predicate "
            "true only of the constant's denotation and false of the other "
            "object, satisfying the premise while falsifying the conclusion."
        )
        response = (
            "INVALID — one witnessed object does not make every object "
            "satisfy the predicate."
        )
    return _pack(instruction, thought, response, check)


def _horn_chain(predicates, constant, valid):
    source, middle, target = predicates
    first_rule = _forall(
        "item",
        _implies(_pred(source, _var("item")), _pred(middle, _var("item"))),
    )
    second_rule = _forall(
        "candidate",
        _implies(
            _pred(middle, _var("candidate")),
            _pred(target, _var("candidate")),
        ),
    )
    fact = _pred(source, _const(constant))
    peer = f"{constant}_peer"
    conclusion = _pred(target, _const(constant if valid else peer))
    check = _check(
        predicates,
        (constant,) if valid else (constant, peer),
        [second_rule, fact, first_rule],
        conclusion,
    )
    instruction = (
        f"Every {source.lower()} object is {middle.lower()}; every "
        f"{middle.lower()} object is {target.lower()}; and {constant} is "
        f"{source.lower()}. In the stated two-object domain, must "
        f"{constant if valid else peer} "
        f"be {target.lower()}? Answer VALID or INVALID."
    )
    if valid:
        thought = (
            "This is a two-link universally quantified Horn chain. "
            "Instantiate both implications at the named constant: the source "
            "fact yields the middle predicate, then the target predicate by "
            "a second modus ponens step."
        )
        response = (
            "VALID — two universal-instantiation and modus-ponens steps "
            f"propagate the fact to {target.lower()}({constant})."
        )
    else:
        thought = (
            "In first-order predicate logic, the universally quantified Horn "
            "chain propagates properties only from an object known to satisfy "
            "the source predicate. A two-object countermodel "
            f"assigns {constant} and {peer} to different objects, gives the "
            "source, middle, and target predicates only to the first, and "
            "therefore satisfies both rules while falsifying the proposal."
        )
        response = (
            "INVALID — the rules do not create a target fact for the "
            f"unconstrained named object {peer}."
        )
    return _pack(instruction, thought, response, check)


def _existential_propagation(predicates, constant, valid):
    del constant
    source, target = predicates[:2]
    existential_source = _exists(
        "source_witness", _pred(source, _var("source_witness"))
    )
    rule = _forall(
        "object",
        _implies(
            _pred(source, _var("object")),
            _pred(target, _var("object")),
        ),
    )
    conclusion = (
        _exists("target_witness", _pred(target, _var("target_witness")))
        if valid
        else _forall("object", _pred(target, _var("object")))
    )
    check = _check(
        (source, target),
        (),
        [existential_source, rule],
        conclusion,
    )
    proposed = (
        f"at least one {target.lower()} object exists"
        if valid
        else f"every object is {target.lower()}"
    )
    instruction = (
        f"In a nonempty two-object domain, at least one object is "
        f"{source.lower()}, and every {source.lower()} object is "
        f"{target.lower()}. Does it follow that {proposed}? Answer VALID or "
        "INVALID."
    )
    if valid:
        thought = (
            "Existential propagation in first-order predicate logic preserves "
            "the witness through the universal implication. The source "
            "witness becomes a target witness, yielding ∃x Target(x)."
        )
        response = (
            "VALID — the source witness is carried through the universal rule "
            "and also witnesses the target existential."
        )
    else:
        thought = (
            "In first-order predicate logic, existential propagation proves "
            "only that one target exists, not that every object is a target. "
            "A two-object countermodel makes "
            "source and target true of one object and false of the other; the "
            "existential premise and universal rule hold, but the universal "
            "conclusion fails."
        )
        response = (
            "INVALID — one propagated witness does not establish a "
            "universal target property."
        )
    return _pack(instruction, thought, response, check)
