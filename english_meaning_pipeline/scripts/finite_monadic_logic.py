"""Bounded finite-model oracle for monadic first-order entailment.

The accepted language has unary predicates, variables, constants, Boolean
connectives, and first-order quantifiers.  It deliberately has no equality,
functions, or relation symbols of arity other than one.  Entailment is decided
by enumerating every predicate extension and constant assignment over a small
finite domain and searching for a countermodel.

Formula JSON uses these exact shapes::

    {"op": "pred", "predicate": "P",
     "term": {"kind": "var", "name": "x"}}
    {"op": "not", "operand": FORMULA}
    {"op": "and" | "or" | "implies",
     "left": FORMULA, "right": FORMULA}
    {"op": "forall" | "exists", "variable": "x", "body": FORMULA}

Terms are exactly ``{"kind": "var" | "const", "name": NAME}``.  The
strict schema and resource bounds are part of the oracle contract, not merely
input conveniences.
"""

from dataclasses import dataclass
import itertools
import json
import re
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple


MAX_DOMAIN_SIZE = 3
MAX_PREDICATES = 3
MAX_CONSTANTS = 2
MAX_PREMISES = 4
MAX_NODES = 48
MAX_DEPTH = 8
MAX_QUANTIFIER_DEPTH = 2
MAX_MODEL_COUNT = 5_000
# Conservative evaluator ceiling: every allowed model, every allowed syntax
# node, and the full 3**2 nested-quantifier expansion.  Short-circuiting makes
# real work smaller, but the schema can never exceed this fixed estimate.
MAX_EVALUATION_NODE_VISITS = (
    MAX_MODEL_COUNT
    * MAX_NODES
    * (MAX_DOMAIN_SIZE ** MAX_QUANTIFIER_DEPTH)
)

_IDENTIFIER_RE = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,31}\Z")
_RECORD_FIELDS = frozenset({
    "kind",
    "domain_size",
    "predicates",
    "constants",
    "premises",
    "conclusion",
    "claim",
})
_BINDING_FIELDS = frozenset({
    "response_sha256",
    "sample_sha256",
    "sample_contract",
})


@dataclass(frozen=True)
class _ValidatedRecord:
    domain_size: int
    predicates: Tuple[str, ...]
    constants: Tuple[str, ...]
    premises: Tuple[Dict[str, Any], ...]
    conclusion: Dict[str, Any]
    claim: bool
    model_count: int


@dataclass
class _ValidationState:
    predicates: frozenset[str]
    constants: frozenset[str]
    declared_symbols: frozenset[str]
    node_count: int = 0

    def touch(self, *, depth: int, field: str) -> None:
        if depth > MAX_DEPTH:
            raise ValueError(
                "finite_monadic_entailment: formula/term depth exceeds "
                f"{MAX_DEPTH} at {field}"
            )
        self.node_count += 1
        if self.node_count > MAX_NODES:
            raise ValueError(
                "finite_monadic_entailment: total formula/term node count "
                f"exceeds {MAX_NODES}"
            )


def _object(value: Any, *, field: str) -> Dict[str, Any]:
    if type(value) is not dict:
        raise ValueError(
            f"finite_monadic_entailment: {field} must be a JSON object"
        )
    return value


def _exact_fields(
    value: Mapping[str, Any],
    expected: Iterable[str],
    *,
    field: str,
) -> None:
    expected_set = set(expected)
    actual = set(value)
    if actual != expected_set:
        raise ValueError(
            f"finite_monadic_entailment: {field} fields are malformed; "
            f"missing={sorted(expected_set - actual)}, "
            f"extra={sorted(actual - expected_set)}"
        )


def _identifier(value: Any, *, field: str) -> str:
    if type(value) is not str or not _IDENTIFIER_RE.fullmatch(value):
        raise ValueError(
            "finite_monadic_entailment: "
            f"{field} must match {_IDENTIFIER_RE.pattern!r}"
        )
    return value


def _symbol_list(
    value: Any,
    *,
    field: str,
    minimum: int,
    maximum: int,
) -> Tuple[str, ...]:
    if type(value) is not list:
        raise ValueError(
            f"finite_monadic_entailment: {field} must be a JSON list"
        )
    if not minimum <= len(value) <= maximum:
        raise ValueError(
            f"finite_monadic_entailment: {field} must contain between "
            f"{minimum} and {maximum} symbols"
        )
    symbols = tuple(
        _identifier(item, field=f"{field}[{index}]")
        for index, item in enumerate(value)
    )
    if len(set(symbols)) != len(symbols):
        raise ValueError(
            f"finite_monadic_entailment: {field} contains duplicate symbols"
        )
    return symbols


def _validate_term(
    value: Any,
    *,
    state: _ValidationState,
    bound_variables: Tuple[str, ...],
    depth: int,
    field: str,
) -> Tuple[set[str], set[str]]:
    state.touch(depth=depth, field=field)
    term = _object(value, field=field)
    _exact_fields(term, {"kind", "name"}, field=field)
    kind = term.get("kind")
    if kind not in ("var", "const"):
        raise ValueError(
            "finite_monadic_entailment: "
            f"{field}.kind must be 'var' or 'const'"
        )
    name = _identifier(term.get("name"), field=f"{field}.name")
    if kind == "var":
        if name not in bound_variables:
            raise ValueError(
                "finite_monadic_entailment: free variable "
                f"{name!r} at {field}"
            )
        return {name}, set()
    if name not in state.constants:
        raise ValueError(
            "finite_monadic_entailment: undeclared constant "
            f"{name!r} at {field}"
        )
    return set(), {name}


def _validate_formula(
    value: Any,
    *,
    state: _ValidationState,
    bound_variables: Tuple[str, ...] = (),
    depth: int = 1,
    quantifier_depth: int = 0,
    field: str,
) -> Tuple[set[str], set[str], set[str]]:
    state.touch(depth=depth, field=field)
    formula = _object(value, field=field)
    op = formula.get("op")
    if type(op) is not str:
        raise ValueError(
            f"finite_monadic_entailment: {field}.op must be text"
        )

    if op == "pred":
        _exact_fields(formula, {"op", "predicate", "term"}, field=field)
        predicate = _identifier(
            formula.get("predicate"), field=f"{field}.predicate"
        )
        if predicate not in state.predicates:
            raise ValueError(
                "finite_monadic_entailment: undeclared predicate "
                f"{predicate!r} at {field}"
            )
        used_variables, used_constants = _validate_term(
            formula.get("term"),
            state=state,
            bound_variables=bound_variables,
            depth=depth + 1,
            field=f"{field}.term",
        )
        return {predicate}, used_constants, used_variables

    if op == "not":
        _exact_fields(formula, {"op", "operand"}, field=field)
        return _validate_formula(
            formula.get("operand"),
            state=state,
            bound_variables=bound_variables,
            depth=depth + 1,
            quantifier_depth=quantifier_depth,
            field=f"{field}.operand",
        )

    if op in ("and", "or", "implies"):
        _exact_fields(formula, {"op", "left", "right"}, field=field)
        left = _validate_formula(
            formula.get("left"),
            state=state,
            bound_variables=bound_variables,
            depth=depth + 1,
            quantifier_depth=quantifier_depth,
            field=f"{field}.left",
        )
        right = _validate_formula(
            formula.get("right"),
            state=state,
            bound_variables=bound_variables,
            depth=depth + 1,
            quantifier_depth=quantifier_depth,
            field=f"{field}.right",
        )
        return tuple(a | b for a, b in zip(left, right))  # type: ignore[return-value]

    if op in ("forall", "exists"):
        _exact_fields(formula, {"op", "variable", "body"}, field=field)
        next_quantifier_depth = quantifier_depth + 1
        if next_quantifier_depth > MAX_QUANTIFIER_DEPTH:
            raise ValueError(
                "finite_monadic_entailment: quantifier depth exceeds "
                f"{MAX_QUANTIFIER_DEPTH} at {field}"
            )
        variable = _identifier(
            formula.get("variable"), field=f"{field}.variable"
        )
        if variable in state.declared_symbols:
            raise ValueError(
                "finite_monadic_entailment: bound variable duplicates a "
                f"declared symbol: {variable!r}"
            )
        if variable in bound_variables:
            raise ValueError(
                "finite_monadic_entailment: quantifier shadowing is "
                f"forbidden for variable {variable!r}"
            )
        used_predicates, used_constants, used_variables = _validate_formula(
            formula.get("body"),
            state=state,
            bound_variables=(*bound_variables, variable),
            depth=depth + 1,
            quantifier_depth=next_quantifier_depth,
            field=f"{field}.body",
        )
        if variable not in used_variables:
            raise ValueError(
                "finite_monadic_entailment: unused quantified variable "
                f"{variable!r} at {field}"
            )
        return used_predicates, used_constants, used_variables

    raise ValueError(
        f"finite_monadic_entailment: unsupported formula op {op!r} at {field}"
    )


def _validated_record(check: Mapping[str, Any]) -> _ValidatedRecord:
    record = _object(check, field="record")
    formal_fields = set(record).difference(_BINDING_FIELDS)
    if formal_fields != _RECORD_FIELDS:
        raise ValueError(
            "finite_monadic_entailment: record fields are malformed; "
            f"missing={sorted(_RECORD_FIELDS - formal_fields)}, "
            f"extra={sorted(formal_fields - _RECORD_FIELDS)}"
        )
    if record.get("kind") != "finite_monadic_entailment":
        raise ValueError(
            "finite_monadic_entailment: kind must be "
            "'finite_monadic_entailment'"
        )
    domain_size = record.get("domain_size")
    if (
        type(domain_size) is not int
        or not 1 <= domain_size <= MAX_DOMAIN_SIZE
    ):
        raise ValueError(
            "finite_monadic_entailment: domain_size must be an integer in "
            f"[1, {MAX_DOMAIN_SIZE}]"
        )
    predicates = _symbol_list(
        record.get("predicates"),
        field="predicates",
        minimum=1,
        maximum=MAX_PREDICATES,
    )
    constants = _symbol_list(
        record.get("constants"),
        field="constants",
        minimum=0,
        maximum=MAX_CONSTANTS,
    )
    overlap = set(predicates).intersection(constants)
    if overlap:
        raise ValueError(
            "finite_monadic_entailment: duplicate symbols across predicate "
            f"and constant declarations: {sorted(overlap)}"
        )
    premises_value = record.get("premises")
    if type(premises_value) is not list:
        raise ValueError(
            "finite_monadic_entailment: premises must be a JSON list"
        )
    if not 1 <= len(premises_value) <= MAX_PREMISES:
        raise ValueError(
            "finite_monadic_entailment: premises must contain between 1 and "
            f"{MAX_PREMISES} formulas"
        )
    claim = record.get("claim")
    if type(claim) is not bool:
        raise ValueError(
            "finite_monadic_entailment: claim must be a JSON boolean"
        )

    model_count = (
        (1 << (domain_size * len(predicates)))
        * (domain_size ** len(constants))
    )
    if model_count > MAX_MODEL_COUNT:
        raise ValueError(
            "finite_monadic_entailment: model count "
            f"{model_count} exceeds {MAX_MODEL_COUNT}"
        )

    state = _ValidationState(
        predicates=frozenset(predicates),
        constants=frozenset(constants),
        declared_symbols=frozenset((*predicates, *constants)),
    )
    used_predicates: set[str] = set()
    used_constants: set[str] = set()
    premises: List[Dict[str, Any]] = []
    for index, premise in enumerate(premises_value):
        formula = _object(premise, field=f"premises[{index}]")
        used_p, used_c, _ = _validate_formula(
            formula,
            state=state,
            field=f"premises[{index}]",
        )
        used_predicates.update(used_p)
        used_constants.update(used_c)
        premises.append(formula)
    conclusion = _object(record.get("conclusion"), field="conclusion")
    used_p, used_c, _ = _validate_formula(
        conclusion,
        state=state,
        field="conclusion",
    )
    used_predicates.update(used_p)
    used_constants.update(used_c)
    if used_predicates != set(predicates):
        raise ValueError(
            "finite_monadic_entailment: declared predicates must all be used; "
            f"unused={sorted(set(predicates) - used_predicates)}"
        )
    if used_constants != set(constants):
        raise ValueError(
            "finite_monadic_entailment: declared constants must all be used; "
            f"unused={sorted(set(constants) - used_constants)}"
        )
    validated = _ValidatedRecord(
        domain_size=domain_size,
        predicates=predicates,
        constants=constants,
        premises=tuple(premises),
        conclusion=conclusion,
        claim=claim,
        model_count=model_count,
    )
    _reject_duplicate_premises(validated)
    return validated


def _term_value(
    term: Mapping[str, Any],
    variables: Mapping[str, int],
    constants: Mapping[str, int],
) -> int:
    if term["kind"] == "var":
        return variables[term["name"]]
    return constants[term["name"]]


def _evaluate_formula(
    formula: Mapping[str, Any],
    *,
    domain: range,
    predicate_masks: Mapping[str, int],
    constants: Mapping[str, int],
    variables: Dict[str, int],
) -> bool:
    op = formula["op"]
    if op == "pred":
        value = _term_value(formula["term"], variables, constants)
        return bool(predicate_masks[formula["predicate"]] & (1 << value))
    if op == "not":
        return not _evaluate_formula(
            formula["operand"],
            domain=domain,
            predicate_masks=predicate_masks,
            constants=constants,
            variables=variables,
        )
    if op in ("and", "or", "implies"):
        left = _evaluate_formula(
            formula["left"],
            domain=domain,
            predicate_masks=predicate_masks,
            constants=constants,
            variables=variables,
        )
        if op == "and" and not left:
            return False
        if (op == "or" and left) or (op == "implies" and not left):
            return True
        return _evaluate_formula(
            formula["right"],
            domain=domain,
            predicate_masks=predicate_masks,
            constants=constants,
            variables=variables,
        )
    if op in ("forall", "exists"):
        variable = formula["variable"]
        previous = variables.get(variable)
        had_previous = variable in variables
        try:
            for value in domain:
                variables[variable] = value
                result = _evaluate_formula(
                    formula["body"],
                    domain=domain,
                    predicate_masks=predicate_masks,
                    constants=constants,
                    variables=variables,
                )
                if op == "exists" and result:
                    return True
                if op == "forall" and not result:
                    return False
            return op == "forall"
        finally:
            if had_previous:
                variables[variable] = previous  # pragma: no cover - shadowing rejected
            else:
                variables.pop(variable, None)
    raise AssertionError(f"validated formula has unknown op {op!r}")


def finite_monadic_entailment(check: Mapping[str, Any]) -> bool:
    """Return whether every finite model of the premises satisfies the claim.

    ``claim`` is schema-validated but is not used to compute the semantic
    result.  Callers compare this independently recomputed result with the
    claimed Boolean.
    """
    record = _validated_record(check)
    domain = range(record.domain_size)
    extension_values = range(1 << record.domain_size)
    constant_assignments = itertools.product(
        domain, repeat=len(record.constants)
    )
    # ``itertools.product`` is one-shot, so materialize at most 3**2 entries.
    assignments = tuple(constant_assignments)
    premise_model_found = False
    for masks in itertools.product(
        extension_values, repeat=len(record.predicates)
    ):
        predicate_masks = dict(zip(record.predicates, masks))
        for values in assignments:
            constants = dict(zip(record.constants, values))
            variables: Dict[str, int] = {}
            premises_hold = all(
                _evaluate_formula(
                    premise,
                    domain=domain,
                    predicate_masks=predicate_masks,
                    constants=constants,
                    variables=variables,
                )
                for premise in record.premises
            )
            if premises_hold:
                premise_model_found = True
                if not _evaluate_formula(
                    record.conclusion,
                    domain=domain,
                    predicate_masks=predicate_masks,
                    constants=constants,
                    variables=variables,
                ):
                    return False
    if not premise_model_found:
        raise ValueError(
            "finite_monadic_entailment: premise set has no satisfying "
            "finite model within the declared domain"
        )
    return True


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    )


def _canonical_term(
    term: Mapping[str, Any],
    *,
    constant_names: Mapping[str, str],
    bound_variables: Tuple[str, ...],
) -> List[Any]:
    if term["kind"] == "const":
        return ["const", constant_names[term["name"]]]
    name = term["name"]
    # Validation forbids shadowing and free variables.  Index zero denotes
    # the nearest binder, making this a de-Bruijn-style representation.
    index = tuple(reversed(bound_variables)).index(name)
    return ["var", index]


def _canonical_formula(
    formula: Mapping[str, Any],
    *,
    predicate_names: Mapping[str, str],
    constant_names: Mapping[str, str],
    bound_variables: Tuple[str, ...] = (),
) -> List[Any]:
    op = formula["op"]
    if op == "pred":
        return [
            "pred",
            predicate_names[formula["predicate"]],
            _canonical_term(
                formula["term"],
                constant_names=constant_names,
                bound_variables=bound_variables,
            ),
        ]
    if op == "not":
        return [
            "not",
            _canonical_formula(
                formula["operand"],
                predicate_names=predicate_names,
                constant_names=constant_names,
                bound_variables=bound_variables,
            ),
        ]
    if op in ("and", "or", "implies"):
        left = _canonical_formula(
            formula["left"],
            predicate_names=predicate_names,
            constant_names=constant_names,
            bound_variables=bound_variables,
        )
        right = _canonical_formula(
            formula["right"],
            predicate_names=predicate_names,
            constant_names=constant_names,
            bound_variables=bound_variables,
        )
        if op in ("and", "or"):
            operands: List[Any] = []
            for child in (left, right):
                if child[0] == op:
                    operands.extend(child[1])
                else:
                    operands.append(child)
            operands.sort(key=_canonical_json)
            return [op, operands]
        return [op, left, right]
    return [
        op,
        _canonical_formula(
            formula["body"],
            predicate_names=predicate_names,
            constant_names=constant_names,
            bound_variables=(*bound_variables, formula["variable"]),
        ),
    ]


def _reject_duplicate_premises(record: _ValidatedRecord) -> None:
    """Reject exact/alpha/commutative duplicate premises in one signature."""
    predicate_names = {name: name for name in record.predicates}
    constant_names = {name: name for name in record.constants}
    keys = [
        _canonical_json(_canonical_formula(
            premise,
            predicate_names=predicate_names,
            constant_names=constant_names,
        ))
        for premise in record.premises
    ]
    if len(set(keys)) != len(keys):
        raise ValueError(
            "finite_monadic_entailment: duplicate premises are forbidden "
            "after alpha and commutative normalization"
        )


def canonical_finite_monadic_structure(
    check: Mapping[str, Any],
) -> Dict[str, Any]:
    """Return a canonical structural payload for one validated record.

    Bound variables use de-Bruijn-style indices.  Every predicate and
    constant renaming bijection is considered, and the lexicographically
    smallest representation wins.  Premise order plus the child order of
    commutative ``and``/``or`` nodes is normalized; implication, quantifier
    order, symbol co-reference, domain size, conclusion, and claim remain
    load-bearing.
    """
    record = _validated_record(check)
    predicate_labels = tuple(
        f"p{index}" for index in range(len(record.predicates))
    )
    constant_labels = tuple(
        f"c{index}" for index in range(len(record.constants))
    )
    variants: List[Dict[str, Any]] = []
    for predicate_permutation in itertools.permutations(predicate_labels):
        predicate_names = dict(zip(record.predicates, predicate_permutation))
        for constant_permutation in itertools.permutations(constant_labels):
            constant_names = dict(zip(record.constants, constant_permutation))
            premises = [
                _canonical_formula(
                    premise,
                    predicate_names=predicate_names,
                    constant_names=constant_names,
                )
                for premise in record.premises
            ]
            premises.sort(key=_canonical_json)
            variants.append({
                "kind": "finite_monadic_entailment",
                "domain_size": record.domain_size,
                "predicate_count": len(record.predicates),
                "constant_count": len(record.constants),
                "premises": premises,
                "conclusion": _canonical_formula(
                    record.conclusion,
                    predicate_names=predicate_names,
                    constant_names=constant_names,
                ),
                "claim": record.claim,
            })
    return min(variants, key=_canonical_json)


def finite_monadic_structure_key(check: Mapping[str, Any]) -> str:
    """Return the stable JSON key for canonical structural accounting."""
    return _canonical_json(canonical_finite_monadic_structure(check))


def finite_monadic_model_count(check: Mapping[str, Any]) -> int:
    """Return the validated number of complete finite interpretations."""
    return _validated_record(check).model_count


def finite_monadic_work_bound(check: Mapping[str, Any]) -> int:
    """Return a conservative upper bound on evaluator syntax-node visits."""
    record = _validated_record(check)
    estimate = (
        record.model_count
        * MAX_NODES
        * (record.domain_size ** MAX_QUANTIFIER_DEPTH)
    )
    if estimate > MAX_EVALUATION_NODE_VISITS:  # pragma: no cover - invariant
        raise AssertionError("finite-monadic evaluator work bound exceeded")
    return estimate
