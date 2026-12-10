"""Bounded finite-model oracle for unary/binary predicate entailment.

The language has unary predicates, binary relations, variables, constants,
Boolean connectives, and first-order quantifiers.  Exact JSON shapes and the
resource limits below are admission boundaries.  Entailment is recomputed by
exhaustive finite-model enumeration; the proposed ``claim`` is never trusted.
"""

from dataclasses import dataclass
from functools import lru_cache
import itertools
import json
import re
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple


MAX_DOMAIN_SIZE = 3
MAX_PREDICATES = 2
MAX_RELATIONS = 3
MAX_CONSTANTS = 2
MAX_PREMISES = 4
MAX_NODES = 72
MAX_DEPTH = 10
MAX_QUANTIFIER_DEPTH = 3
MAX_MODEL_COUNT = 8_192
MAX_EVALUATION_NODE_VISITS = 2_000_000

_IDENTIFIER_RE = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,31}\Z")
_RECORD_FIELDS = frozenset({
    "kind",
    "domain_size",
    "predicates",
    "relations",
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
    relations: Tuple[str, ...]
    constants: Tuple[str, ...]
    premises: Tuple[Dict[str, Any], ...]
    conclusion: Dict[str, Any]
    claim: bool
    node_count: int
    quantifier_depth: int
    model_count: int
    work_units: int


@dataclass
class _ValidationState:
    predicates: frozenset[str]
    relations: frozenset[str]
    constants: frozenset[str]
    declared_symbols: frozenset[str]
    node_count: int = 0
    quantifier_depth: int = 0

    def touch(self, *, depth: int, field: str) -> None:
        if depth > MAX_DEPTH:
            raise ValueError(
                "finite_relational_entailment: formula/term depth exceeds "
                f"{MAX_DEPTH} at {field}"
            )
        self.node_count += 1
        if self.node_count > MAX_NODES:
            raise ValueError(
                "finite_relational_entailment: total formula/term node "
                f"count exceeds {MAX_NODES}"
            )


@dataclass(frozen=True)
class _Analysis:
    entails: bool
    satisfying_bits: int
    countermodel_bits: int
    first_countermodel: Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]] | None
    model_count: int


def _object(value: Any, *, field: str) -> Dict[str, Any]:
    if type(value) is not dict:
        raise ValueError(
            f"finite_relational_entailment: {field} must be a JSON object"
        )
    return value


def _exact_fields(
    value: Mapping[str, Any], expected: Iterable[str], *, field: str
) -> None:
    expected_set = set(expected)
    actual = set(value)
    if actual != expected_set:
        raise ValueError(
            f"finite_relational_entailment: {field} fields are malformed; "
            f"missing={sorted(expected_set - actual)}, "
            f"extra={sorted(actual - expected_set)}"
        )


def _identifier(value: Any, *, field: str) -> str:
    if type(value) is not str or not _IDENTIFIER_RE.fullmatch(value):
        raise ValueError(
            "finite_relational_entailment: "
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
            f"finite_relational_entailment: {field} must be a JSON list"
        )
    if not minimum <= len(value) <= maximum:
        raise ValueError(
            f"finite_relational_entailment: {field} must contain between "
            f"{minimum} and {maximum} symbols"
        )
    result = tuple(
        _identifier(item, field=f"{field}[{index}]")
        for index, item in enumerate(value)
    )
    if len(set(result)) != len(result):
        raise ValueError(
            f"finite_relational_entailment: {field} contains duplicate symbols"
        )
    return result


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
            "finite_relational_entailment: "
            f"{field}.kind must be 'var' or 'const'"
        )
    name = _identifier(term.get("name"), field=f"{field}.name")
    if kind == "var":
        if name not in bound_variables:
            raise ValueError(
                "finite_relational_entailment: free variable "
                f"{name!r} at {field}"
            )
        return {name}, set()
    if name not in state.constants:
        raise ValueError(
            "finite_relational_entailment: undeclared constant "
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
) -> Tuple[set[str], set[str], set[str], set[str]]:
    state.touch(depth=depth, field=field)
    formula = _object(value, field=field)
    op = formula.get("op")
    if type(op) is not str:
        raise ValueError(
            f"finite_relational_entailment: {field}.op must be text"
        )
    if op == "pred":
        _exact_fields(formula, {"op", "predicate", "term"}, field=field)
        predicate = _identifier(
            formula.get("predicate"), field=f"{field}.predicate"
        )
        if predicate not in state.predicates:
            raise ValueError(
                "finite_relational_entailment: undeclared predicate "
                f"{predicate!r} at {field}"
            )
        variables, constants = _validate_term(
            formula.get("term"),
            state=state,
            bound_variables=bound_variables,
            depth=depth + 1,
            field=f"{field}.term",
        )
        return {predicate}, set(), constants, variables
    if op == "rel":
        _exact_fields(
            formula, {"op", "relation", "left", "right"}, field=field
        )
        relation = _identifier(
            formula.get("relation"), field=f"{field}.relation"
        )
        if relation not in state.relations:
            raise ValueError(
                "finite_relational_entailment: undeclared relation "
                f"{relation!r} at {field}"
            )
        left_variables, left_constants = _validate_term(
            formula.get("left"),
            state=state,
            bound_variables=bound_variables,
            depth=depth + 1,
            field=f"{field}.left",
        )
        right_variables, right_constants = _validate_term(
            formula.get("right"),
            state=state,
            bound_variables=bound_variables,
            depth=depth + 1,
            field=f"{field}.right",
        )
        return (
            set(),
            {relation},
            left_constants | right_constants,
            left_variables | right_variables,
        )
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
                "finite_relational_entailment: quantifier depth exceeds "
                f"{MAX_QUANTIFIER_DEPTH} at {field}"
            )
        state.quantifier_depth = max(
            state.quantifier_depth, next_quantifier_depth
        )
        variable = _identifier(
            formula.get("variable"), field=f"{field}.variable"
        )
        if variable in state.declared_symbols:
            raise ValueError(
                "finite_relational_entailment: bound variable duplicates a "
                f"declared symbol: {variable!r}"
            )
        if variable in bound_variables:
            raise ValueError(
                "finite_relational_entailment: quantifier shadowing is "
                f"forbidden for variable {variable!r}"
            )
        used = _validate_formula(
            formula.get("body"),
            state=state,
            bound_variables=(*bound_variables, variable),
            depth=depth + 1,
            quantifier_depth=next_quantifier_depth,
            field=f"{field}.body",
        )
        if variable not in used[3]:
            raise ValueError(
                "finite_relational_entailment: unused quantified variable "
                f"{variable!r} at {field}"
            )
        return used
    raise ValueError(
        "finite_relational_entailment: unsupported formula op "
        f"{op!r} at {field}"
    )


def _validated_record(check: Mapping[str, Any]) -> _ValidatedRecord:
    record = _object(check, field="record")
    formal_fields = set(record).difference(_BINDING_FIELDS)
    if formal_fields != _RECORD_FIELDS:
        raise ValueError(
            "finite_relational_entailment: record fields are malformed; "
            f"missing={sorted(_RECORD_FIELDS - formal_fields)}, "
            f"extra={sorted(formal_fields - _RECORD_FIELDS)}"
        )
    if record.get("kind") != "finite_relational_entailment":
        raise ValueError(
            "finite_relational_entailment: kind must be "
            "'finite_relational_entailment'"
        )
    domain_size = record.get("domain_size")
    if (
        type(domain_size) is not int
        or not 1 <= domain_size <= MAX_DOMAIN_SIZE
    ):
        raise ValueError(
            "finite_relational_entailment: domain_size must be an integer "
            f"in [1, {MAX_DOMAIN_SIZE}]"
        )
    predicates = _symbol_list(
        record.get("predicates"),
        field="predicates",
        minimum=0,
        maximum=MAX_PREDICATES,
    )
    relations = _symbol_list(
        record.get("relations"),
        field="relations",
        minimum=1,
        maximum=MAX_RELATIONS,
    )
    constants = _symbol_list(
        record.get("constants"),
        field="constants",
        minimum=0,
        maximum=MAX_CONSTANTS,
    )
    all_symbols = (*predicates, *relations, *constants)
    if len(set(all_symbols)) != len(all_symbols):
        raise ValueError(
            "finite_relational_entailment: symbols collide across unary, "
            "binary, or constant declarations"
        )
    premises_value = record.get("premises")
    if type(premises_value) is not list:
        raise ValueError(
            "finite_relational_entailment: premises must be a JSON list"
        )
    if not 1 <= len(premises_value) <= MAX_PREMISES:
        raise ValueError(
            "finite_relational_entailment: premises must contain between 1 "
            f"and {MAX_PREMISES} formulas"
        )
    claim = record.get("claim")
    if type(claim) is not bool:
        raise ValueError(
            "finite_relational_entailment: claim must be a JSON boolean"
        )
    atom_count = (
        domain_size * len(predicates)
        + domain_size * domain_size * len(relations)
    )
    model_count = (1 << atom_count) * (
        domain_size ** len(constants)
    )
    if model_count > MAX_MODEL_COUNT:
        raise ValueError(
            "finite_relational_entailment: model count "
            f"{model_count} exceeds {MAX_MODEL_COUNT}"
        )
    state = _ValidationState(
        predicates=frozenset(predicates),
        relations=frozenset(relations),
        constants=frozenset(constants),
        declared_symbols=frozenset(all_symbols),
    )
    used_predicates: set[str] = set()
    used_relations: set[str] = set()
    used_constants: set[str] = set()
    premises: List[Dict[str, Any]] = []
    for index, premise_value in enumerate(premises_value):
        premise = _object(premise_value, field=f"premises[{index}]")
        used = _validate_formula(
            premise, state=state, field=f"premises[{index}]"
        )
        used_predicates.update(used[0])
        used_relations.update(used[1])
        used_constants.update(used[2])
        premises.append(premise)
    conclusion = _object(record.get("conclusion"), field="conclusion")
    used = _validate_formula(conclusion, state=state, field="conclusion")
    used_predicates.update(used[0])
    used_relations.update(used[1])
    used_constants.update(used[2])
    for label, declared, seen in (
        ("predicates", predicates, used_predicates),
        ("relations", relations, used_relations),
        ("constants", constants, used_constants),
    ):
        if seen != set(declared):
            raise ValueError(
                "finite_relational_entailment: declared "
                f"{label} must all be used; "
                f"unused={sorted(set(declared) - seen)}"
            )
    work_units = (
        model_count
        * state.node_count
        * (domain_size ** state.quantifier_depth)
    )
    if work_units > MAX_EVALUATION_NODE_VISITS:
        raise ValueError(
            "finite_relational_entailment: conservative evaluator visits "
            f"{work_units} exceed {MAX_EVALUATION_NODE_VISITS}"
        )
    result = _ValidatedRecord(
        domain_size=domain_size,
        predicates=predicates,
        relations=relations,
        constants=constants,
        premises=tuple(premises),
        conclusion=conclusion,
        claim=claim,
        node_count=state.node_count,
        quantifier_depth=state.quantifier_depth,
        model_count=model_count,
        work_units=work_units,
    )
    _reject_duplicate_premises(result)
    return result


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
    relation_masks: Mapping[str, int],
    constants: Mapping[str, int],
    variables: Dict[str, int],
) -> bool:
    op = formula["op"]
    if op == "pred":
        value = _term_value(formula["term"], variables, constants)
        return bool(predicate_masks[formula["predicate"]] & (1 << value))
    if op == "rel":
        left = _term_value(formula["left"], variables, constants)
        right = _term_value(formula["right"], variables, constants)
        bit = left * len(domain) + right
        return bool(relation_masks[formula["relation"]] & (1 << bit))
    if op == "not":
        return not _evaluate_formula(
            formula["operand"],
            domain=domain,
            predicate_masks=predicate_masks,
            relation_masks=relation_masks,
            constants=constants,
            variables=variables,
        )
    if op in ("and", "or", "implies"):
        left = _evaluate_formula(
            formula["left"],
            domain=domain,
            predicate_masks=predicate_masks,
            relation_masks=relation_masks,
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
            relation_masks=relation_masks,
            constants=constants,
            variables=variables,
        )
    if op in ("forall", "exists"):
        variable = formula["variable"]
        try:
            for value in domain:
                variables[variable] = value
                result = _evaluate_formula(
                    formula["body"],
                    domain=domain,
                    predicate_masks=predicate_masks,
                    relation_masks=relation_masks,
                    constants=constants,
                    variables=variables,
                )
                if op == "exists" and result:
                    return True
                if op == "forall" and not result:
                    return False
            return op == "forall"
        finally:
            variables.pop(variable, None)
    raise AssertionError(f"validated formula has unknown op {op!r}")


def _enumerate_record(
    record: _ValidatedRecord,
    *,
    predicate_order: Sequence[str] | None = None,
    relation_order: Sequence[str] | None = None,
    constant_order: Sequence[str] | None = None,
) -> _Analysis:
    predicate_names = tuple(predicate_order or record.predicates)
    relation_names = tuple(relation_order or record.relations)
    constant_names = tuple(constant_order or record.constants)
    domain = range(record.domain_size)
    predicate_values = range(1 << record.domain_size)
    relation_values = range(1 << (record.domain_size * record.domain_size))
    constant_values = tuple(
        itertools.product(domain, repeat=len(constant_names))
    )
    satisfying_bits = 0
    countermodel_bits = 0
    first_countermodel = None
    model_index = 0
    for predicate_masks_tuple in itertools.product(
        predicate_values, repeat=len(predicate_names)
    ):
        predicate_masks = dict(zip(predicate_names, predicate_masks_tuple))
        for relation_masks_tuple in itertools.product(
            relation_values, repeat=len(relation_names)
        ):
            relation_masks = dict(zip(relation_names, relation_masks_tuple))
            for constants_tuple in constant_values:
                constants = dict(zip(constant_names, constants_tuple))
                variables: Dict[str, int] = {}
                premises_hold = all(
                    _evaluate_formula(
                        premise,
                        domain=domain,
                        predicate_masks=predicate_masks,
                        relation_masks=relation_masks,
                        constants=constants,
                        variables=variables,
                    )
                    for premise in record.premises
                )
                if premises_hold:
                    satisfying_bits |= 1 << model_index
                    conclusion = _evaluate_formula(
                        record.conclusion,
                        domain=domain,
                        predicate_masks=predicate_masks,
                        relation_masks=relation_masks,
                        constants=constants,
                        variables=variables,
                    )
                    if not conclusion:
                        countermodel_bits |= 1 << model_index
                        if first_countermodel is None:
                            # Tuples are immutable and safe to retain in cache.
                            first_countermodel = (
                                tuple(predicate_masks_tuple),
                                tuple(relation_masks_tuple),
                                tuple(constants_tuple),
                            )
                model_index += 1
    if satisfying_bits == 0:
        raise ValueError(
            "finite_relational_entailment: premise set has no satisfying "
            "finite model within the declared domain"
        )
    return _Analysis(
        entails=countermodel_bits == 0,
        satisfying_bits=satisfying_bits,
        countermodel_bits=countermodel_bits,
        first_countermodel=first_countermodel,
        model_count=model_index,
    )


def _formal_record(record: _ValidatedRecord) -> Dict[str, Any]:
    return {
        "kind": "finite_relational_entailment",
        "domain_size": record.domain_size,
        "predicates": list(record.predicates),
        "relations": list(record.relations),
        "constants": list(record.constants),
        "premises": list(record.premises),
        "conclusion": record.conclusion,
        "claim": record.claim,
    }


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value, ensure_ascii=True, separators=(",", ":"), sort_keys=True
    )


@lru_cache(maxsize=4_096)
def _analyze_serialized(serialized: str) -> _Analysis:
    value = json.loads(serialized)
    return _enumerate_record(_validated_record(value))


def _analysis(check: Mapping[str, Any]) -> Tuple[_ValidatedRecord, _Analysis]:
    record = _validated_record(check)
    semantic_record = _formal_record(record)
    # The proposed label is not part of the interpreted theory.  Normalize it
    # so opposite claims share one bounded semantic cache entry.
    semantic_record["claim"] = False
    analysis = _analyze_serialized(_canonical_json(semantic_record))
    return record, analysis


def finite_relational_entailment(check: Mapping[str, Any]) -> bool:
    """Return the oracle-derived entailment label, independent of ``claim``."""
    return _analysis(check)[1].entails


def _mask_extension(mask: int, *, domain_size: int) -> List[int]:
    return [value for value in range(domain_size) if mask & (1 << value)]


def _relation_extension(mask: int, *, domain_size: int) -> List[List[int]]:
    return [
        [left, right]
        for left in range(domain_size)
        for right in range(domain_size)
        if mask & (1 << (left * domain_size + right))
    ]


def finite_relational_countermodel(
    check: Mapping[str, Any],
) -> Dict[str, Any] | None:
    """Return a fresh complete deterministic countermodel, if one exists."""
    record, analysis = _analysis(check)
    witness = analysis.first_countermodel
    if witness is None:
        return None
    predicate_values, relation_values, constant_values = witness
    # Rebuild every container so callers cannot mutate cached analysis state.
    return {
        "domain": list(range(record.domain_size)),
        "predicates": {
            name: _mask_extension(mask, domain_size=record.domain_size)
            for name, mask in zip(record.predicates, predicate_values)
        },
        "relations": {
            name: _relation_extension(mask, domain_size=record.domain_size)
            for name, mask in zip(record.relations, relation_values)
        },
        "constants": dict(zip(record.constants, constant_values)),
        "premises": [True] * len(record.premises),
        "conclusion": False,
    }


def _canonical_term(
    term: Mapping[str, Any],
    *,
    constant_names: Mapping[str, str],
    bound_variables: Tuple[str, ...],
) -> List[Any]:
    if term["kind"] == "const":
        return ["const", constant_names[term["name"]]]
    return ["var", tuple(reversed(bound_variables)).index(term["name"])]


def _canonical_formula(
    formula: Mapping[str, Any],
    *,
    predicate_names: Mapping[str, str],
    relation_names: Mapping[str, str],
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
    if op == "rel":
        return [
            "rel",
            relation_names[formula["relation"]],
            _canonical_term(
                formula["left"],
                constant_names=constant_names,
                bound_variables=bound_variables,
            ),
            _canonical_term(
                formula["right"],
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
                relation_names=relation_names,
                constant_names=constant_names,
                bound_variables=bound_variables,
            ),
        ]
    if op in ("and", "or", "implies"):
        left = _canonical_formula(
            formula["left"],
            predicate_names=predicate_names,
            relation_names=relation_names,
            constant_names=constant_names,
            bound_variables=bound_variables,
        )
        right = _canonical_formula(
            formula["right"],
            predicate_names=predicate_names,
            relation_names=relation_names,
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
            relation_names=relation_names,
            constant_names=constant_names,
            bound_variables=(*bound_variables, formula["variable"]),
        ),
    ]


def _canonical_variant(
    record: _ValidatedRecord,
    *,
    predicate_names: Mapping[str, str],
    relation_names: Mapping[str, str],
    constant_names: Mapping[str, str],
) -> Dict[str, Any]:
    premises = [
        _canonical_formula(
            premise,
            predicate_names=predicate_names,
            relation_names=relation_names,
            constant_names=constant_names,
        )
        for premise in record.premises
    ]
    premises.sort(key=_canonical_json)
    return {
        "kind": "finite_relational_entailment",
        "domain_size": record.domain_size,
        "predicate_count": len(record.predicates),
        "relation_count": len(record.relations),
        "constant_count": len(record.constants),
        "premises": premises,
        "conclusion": _canonical_formula(
            record.conclusion,
            predicate_names=predicate_names,
            relation_names=relation_names,
            constant_names=constant_names,
        ),
        "claim": record.claim,
    }


def _canonical_choice(
    record: _ValidatedRecord,
) -> Tuple[Dict[str, Any], Tuple[str, ...], Tuple[str, ...], Tuple[str, ...]]:
    predicate_labels = tuple(
        f"p{index}" for index in range(len(record.predicates))
    )
    relation_labels = tuple(
        f"r{index}" for index in range(len(record.relations))
    )
    constant_labels = tuple(
        f"c{index}" for index in range(len(record.constants))
    )
    choices = []
    for predicate_permutation in itertools.permutations(predicate_labels):
        predicate_names = dict(zip(record.predicates, predicate_permutation))
        for relation_permutation in itertools.permutations(relation_labels):
            relation_names = dict(zip(record.relations, relation_permutation))
            for constant_permutation in itertools.permutations(constant_labels):
                constant_names = dict(zip(record.constants, constant_permutation))
                variant = _canonical_variant(
                    record,
                    predicate_names=predicate_names,
                    relation_names=relation_names,
                    constant_names=constant_names,
                )
                predicate_order = tuple(
                    sorted(record.predicates, key=predicate_names.__getitem__)
                )
                relation_order = tuple(
                    sorted(record.relations, key=relation_names.__getitem__)
                )
                constant_order = tuple(
                    sorted(record.constants, key=constant_names.__getitem__)
                )
                choices.append((
                    _canonical_json(variant),
                    variant,
                    predicate_order,
                    relation_order,
                    constant_order,
                ))
    _, variant, predicate_order, relation_order, constant_order = min(
        choices, key=lambda item: (item[0], item[2], item[3], item[4])
    )
    return variant, predicate_order, relation_order, constant_order


def _reject_duplicate_premises(record: _ValidatedRecord) -> None:
    predicate_names = {name: name for name in record.predicates}
    relation_names = {name: name for name in record.relations}
    constant_names = {name: name for name in record.constants}
    keys = [
        _canonical_json(_canonical_formula(
            premise,
            predicate_names=predicate_names,
            relation_names=relation_names,
            constant_names=constant_names,
        ))
        for premise in record.premises
    ]
    if len(set(keys)) != len(keys):
        raise ValueError(
            "finite_relational_entailment: duplicate premises are forbidden "
            "after alpha and commutative normalization"
        )


def canonical_finite_relational_structure(
    check: Mapping[str, Any],
) -> Dict[str, Any]:
    """Return alpha/symbol/AC-normalized structural data."""
    record, _ = _analysis(check)
    return _canonical_choice(record)[0]


def finite_relational_structure_key(check: Mapping[str, Any]) -> str:
    return _canonical_json(canonical_finite_relational_structure(check))


@lru_cache(maxsize=4_096)
def _denotation_serialized(serialized: str) -> str:
    """Return one immutable semantic key for a validated serialized theory."""
    record = _validated_record(json.loads(serialized))
    _, predicate_order, relation_order, constant_order = _canonical_choice(record)
    analysis = _enumerate_record(
        record,
        predicate_order=predicate_order,
        relation_order=relation_order,
        constant_order=constant_order,
    )
    width = max(1, (analysis.model_count + 3) // 4)
    return _canonical_json({
        "kind": "finite_relational_entailment_denotation",
        "domain_size": record.domain_size,
        "predicate_count": len(record.predicates),
        "relation_count": len(record.relations),
        "constant_count": len(record.constants),
        "model_count": analysis.model_count,
        "premise_satisfying_bits": f"{analysis.satisfying_bits:0{width}x}",
        "countermodel_bits": f"{analysis.countermodel_bits:0{width}x}",
    })


def finite_relational_denotation_key(check: Mapping[str, Any]) -> str:
    """Return a canonical semantic profile of premise and countermodels."""
    record = _validated_record(check)
    semantic_record = _formal_record(record)
    semantic_record["claim"] = False
    return _denotation_serialized(_canonical_json(semantic_record))


def finite_relational_model_count(check: Mapping[str, Any]) -> int:
    return _validated_record(check).model_count


def finite_relational_work_bound(check: Mapping[str, Any]) -> int:
    return _validated_record(check).work_units
