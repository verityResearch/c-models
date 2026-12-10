"""Bounded finite oracle for compositional set and relation identities.

The schema proves or refutes an identity by enumerating every interpretation of
its declared variables over a small finite universe.  It supports two typed
expression languages:

Set expressions
    ``var``, ``empty``, ``universe``, ``complement``, ``union``,
    ``intersection``, ``difference``, and ``symmetric_difference``.

Relation expressions
    ``var``, ``empty``, ``identity``, ``inverse``, ``union``,
    ``intersection``, ``difference``, ``symmetric_difference``, and relational
    ``compose``.

There is no ``eval`` and no trusted proposed result.  ``claim`` is compared by
the caller with the independently enumerated truth.  Exact JSON shapes and the
resource ceilings below are part of the admission contract.
"""

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import itertools
import json
import re
from typing import Any, Dict, Iterable, List, Mapping, Tuple


MAX_DOMAIN_SIZE = 3
MAX_VARIABLES = 3
MAX_NODES = 64
MAX_DEPTH = 10
MAX_ASSIGNMENTS = 4_096
MAX_WORK_UNITS = 2_000_000

_IDENTIFIER_RE = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,31}\Z")
_RECORD_FIELDS = frozenset({
    "kind",
    "sort",
    "domain_size",
    "variables",
    "left",
    "right",
    "claim",
})
_BINDING_FIELDS = frozenset({
    "response_sha256",
    "sample_sha256",
    "sample_contract",
})
_BINARY_OPS = frozenset({
    "union", "intersection", "difference", "symmetric_difference"
})


@dataclass(frozen=True)
class _ValidatedRecord:
    sort: str
    domain_size: int
    variables: Tuple[str, ...]
    left: Dict[str, Any]
    right: Dict[str, Any]
    claim: bool
    node_count: int
    assignment_count: int
    work_units: int


@dataclass
class _ValidationState:
    sort: str
    variables: frozenset[str]
    node_count: int = 0

    def touch(self, *, depth: int, field: str) -> None:
        if depth > MAX_DEPTH:
            raise ValueError(
                "finite_set_relation: expression depth exceeds "
                f"{MAX_DEPTH} at {field}"
            )
        self.node_count += 1
        if self.node_count > MAX_NODES:
            raise ValueError(
                "finite_set_relation: total expression node count exceeds "
                f"{MAX_NODES}"
            )


def _object(value: Any, *, field: str) -> Dict[str, Any]:
    if type(value) is not dict:
        raise ValueError(f"finite_set_relation: {field} must be a JSON object")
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
            f"finite_set_relation: {field} fields are malformed; "
            f"missing={sorted(expected_set - actual)}, "
            f"extra={sorted(actual - expected_set)}"
        )


def _identifier(value: Any, *, field: str) -> str:
    if type(value) is not str or not _IDENTIFIER_RE.fullmatch(value):
        raise ValueError(
            f"finite_set_relation: {field} must match "
            f"{_IDENTIFIER_RE.pattern!r}"
        )
    return value


def _variables(value: Any) -> Tuple[str, ...]:
    if type(value) is not list:
        raise ValueError(
            "finite_set_relation: variables must be a JSON list"
        )
    if not 1 <= len(value) <= MAX_VARIABLES:
        raise ValueError(
            "finite_set_relation: variables must contain between 1 and "
            f"{MAX_VARIABLES} names"
        )
    names = tuple(
        _identifier(item, field=f"variables[{index}]")
        for index, item in enumerate(value)
    )
    if len(set(names)) != len(names):
        raise ValueError(
            "finite_set_relation: variables contains duplicate names"
        )
    return names


def _validate_expression(
    value: Any,
    *,
    state: _ValidationState,
    depth: int,
    field: str,
) -> set[str]:
    state.touch(depth=depth, field=field)
    expression = _object(value, field=field)
    op = expression.get("op")
    if type(op) is not str:
        raise ValueError(f"finite_set_relation: {field}.op must be text")

    if op == "var":
        _exact_fields(expression, {"op", "name"}, field=field)
        name = _identifier(expression.get("name"), field=f"{field}.name")
        if name not in state.variables:
            raise ValueError(
                "finite_set_relation: undeclared variable "
                f"{name!r} at {field}"
            )
        return {name}

    nullary_ops = (
        {"empty", "universe"}
        if state.sort == "set"
        else {"empty", "identity"}
    )
    if op in nullary_ops:
        _exact_fields(expression, {"op"}, field=field)
        return set()

    unary_ops = (
        {"complement"} if state.sort == "set" else {"inverse"}
    )
    if op in unary_ops:
        _exact_fields(expression, {"op", "operand"}, field=field)
        return _validate_expression(
            expression.get("operand"),
            state=state,
            depth=depth + 1,
            field=f"{field}.operand",
        )

    binary_ops = set(_BINARY_OPS)
    if state.sort == "relation":
        binary_ops.add("compose")
    if op in binary_ops:
        _exact_fields(expression, {"op", "left", "right"}, field=field)
        left = _validate_expression(
            expression.get("left"),
            state=state,
            depth=depth + 1,
            field=f"{field}.left",
        )
        right = _validate_expression(
            expression.get("right"),
            state=state,
            depth=depth + 1,
            field=f"{field}.right",
        )
        return left | right

    raise ValueError(
        f"finite_set_relation: unsupported {state.sort} expression op "
        f"{op!r} at {field}"
    )


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    )


def _validated_record(check: Mapping[str, Any]) -> _ValidatedRecord:
    record = _object(check, field="record")
    formal_fields = set(record).difference(_BINDING_FIELDS)
    if formal_fields != _RECORD_FIELDS:
        raise ValueError(
            "finite_set_relation: record fields are malformed; "
            f"missing={sorted(_RECORD_FIELDS - formal_fields)}, "
            f"extra={sorted(formal_fields - _RECORD_FIELDS)}"
        )
    if record.get("kind") != "finite_set_relation_identity":
        raise ValueError(
            "finite_set_relation: kind must be "
            "'finite_set_relation_identity'"
        )
    sort = record.get("sort")
    if sort not in ("set", "relation"):
        raise ValueError(
            "finite_set_relation: sort must be 'set' or 'relation'"
        )
    domain_size = record.get("domain_size")
    if (
        type(domain_size) is not int
        or not 1 <= domain_size <= MAX_DOMAIN_SIZE
    ):
        raise ValueError(
            "finite_set_relation: domain_size must be an integer in "
            f"[1, {MAX_DOMAIN_SIZE}]"
        )
    variables = _variables(record.get("variables"))
    claim = record.get("claim")
    if type(claim) is not bool:
        raise ValueError(
            "finite_set_relation: claim must be a JSON boolean"
        )

    state = _ValidationState(sort=sort, variables=frozenset(variables))
    left = _object(record.get("left"), field="left")
    used = _validate_expression(
        left, state=state, depth=1, field="left"
    )
    right = _object(record.get("right"), field="right")
    used.update(_validate_expression(
        right, state=state, depth=1, field="right"
    ))
    if used != set(variables):
        raise ValueError(
            "finite_set_relation: declared variables must all be used; "
            f"unused={sorted(set(variables) - used)}"
        )
    if _canonical_json(left) == _canonical_json(right):
        raise ValueError(
            "finite_set_relation: identity sides must not be syntactically "
            "identical"
        )

    atom_bits = domain_size if sort == "set" else domain_size * domain_size
    assignment_count = (1 << atom_bits) ** len(variables)
    if assignment_count > MAX_ASSIGNMENTS:
        raise ValueError(
            "finite_set_relation: interpretation count "
            f"{assignment_count} exceeds {MAX_ASSIGNMENTS}"
        )
    # A relation-composition node performs at most n**3 membership checks;
    # charge every node at that rate for a simple conservative ceiling.
    node_cost = 1 if sort == "set" else domain_size ** 3
    work_units = assignment_count * state.node_count * node_cost
    if work_units > MAX_WORK_UNITS:
        raise ValueError(
            "finite_set_relation: work estimate "
            f"{work_units} exceeds {MAX_WORK_UNITS}"
        )
    return _ValidatedRecord(
        sort=sort,
        domain_size=domain_size,
        variables=variables,
        left=left,
        right=right,
        claim=claim,
        node_count=state.node_count,
        assignment_count=assignment_count,
        work_units=work_units,
    )


@lru_cache(maxsize=4_096)
def _relation_inverse(mask: int, domain_size: int) -> int:
    result = 0
    for source in range(domain_size):
        for target in range(domain_size):
            bit = source * domain_size + target
            if mask & (1 << bit):
                result |= 1 << (target * domain_size + source)
    return result


@lru_cache(maxsize=65_536)
def _relation_compose(left: int, right: int, domain_size: int) -> int:
    """Return ``left ; right`` using the conventional left-to-right order."""
    result = 0
    for source in range(domain_size):
        for target in range(domain_size):
            if any(
                left & (1 << (source * domain_size + middle))
                and right & (1 << (middle * domain_size + target))
                for middle in range(domain_size)
            ):
                result |= 1 << (source * domain_size + target)
    return result


def _evaluate_expression(
    expression: Mapping[str, Any],
    *,
    sort: str,
    domain_size: int,
    environment: Mapping[str, int],
) -> int:
    op = expression["op"]
    if op == "var":
        return environment[expression["name"]]
    if op == "empty":
        return 0
    if op == "universe":
        return (1 << domain_size) - 1
    if op == "identity":
        return sum(
            1 << (element * domain_size + element)
            for element in range(domain_size)
        )
    if op in ("complement", "inverse"):
        operand = _evaluate_expression(
            expression["operand"],
            sort=sort,
            domain_size=domain_size,
            environment=environment,
        )
        if op == "complement":
            return ((1 << domain_size) - 1) ^ operand
        return _relation_inverse(operand, domain_size)

    left = _evaluate_expression(
        expression["left"],
        sort=sort,
        domain_size=domain_size,
        environment=environment,
    )
    right = _evaluate_expression(
        expression["right"],
        sort=sort,
        domain_size=domain_size,
        environment=environment,
    )
    if op == "union":
        return left | right
    if op == "intersection":
        return left & right
    if op == "difference":
        return left & ~right
    if op == "symmetric_difference":
        return left ^ right
    if op == "compose":
        return _relation_compose(left, right, domain_size)
    raise AssertionError(f"validated expression has unknown op {op!r}")


def _variable_vectors(record: _ValidatedRecord) -> Dict[str, Tuple[int, ...]]:
    """Return each variable's value over the Cartesian interpretation order."""
    atom_bits = (
        record.domain_size
        if record.sort == "set"
        else record.domain_size * record.domain_size
    )
    value_count = 1 << atom_bits
    vectors: Dict[str, Tuple[int, ...]] = {}
    variable_count = len(record.variables)
    for index, name in enumerate(record.variables):
        stride = value_count ** (variable_count - index - 1)
        vectors[name] = tuple(
            (assignment // stride) % value_count
            for assignment in range(record.assignment_count)
        )
    return vectors


def _evaluate_vector(
    expression: Mapping[str, Any],
    *,
    record: _ValidatedRecord,
    variables: Mapping[str, Tuple[int, ...]],
    memo: Dict[str, Tuple[int, ...]],
) -> Tuple[int, ...]:
    """Evaluate one AST once across all interpretations.

    A scalar recursive walk repeats dictionary dispatch for every assignment.
    The vector form walks each distinct subtree once and uses bounded integer
    tables for inverse/composition.  It preserves exhaustive semantics while
    making valid three-variable relation identities substantially cheaper.
    """
    key = _canonical_json(expression)
    cached = memo.get(key)
    if cached is not None:
        return cached

    op = expression["op"]
    if op == "var":
        result = variables[expression["name"]]
    elif op == "empty":
        result = (0,) * record.assignment_count
    elif op == "universe":
        result = ((1 << record.domain_size) - 1,) * record.assignment_count
    elif op == "identity":
        identity = sum(
            1 << (element * record.domain_size + element)
            for element in range(record.domain_size)
        )
        result = (identity,) * record.assignment_count
    elif op in ("complement", "inverse"):
        operand = _evaluate_vector(
            expression["operand"],
            record=record,
            variables=variables,
            memo=memo,
        )
        if op == "complement":
            universe = (1 << record.domain_size) - 1
            result = tuple(universe ^ value for value in operand)
        else:
            result = tuple(
                _relation_inverse(value, record.domain_size)
                for value in operand
            )
    else:
        left = _evaluate_vector(
            expression["left"],
            record=record,
            variables=variables,
            memo=memo,
        )
        right = _evaluate_vector(
            expression["right"],
            record=record,
            variables=variables,
            memo=memo,
        )
        if op == "union":
            result = tuple(a | b for a, b in zip(left, right))
        elif op == "intersection":
            result = tuple(a & b for a, b in zip(left, right))
        elif op == "difference":
            result = tuple(a & ~b for a, b in zip(left, right))
        elif op == "symmetric_difference":
            result = tuple(a ^ b for a, b in zip(left, right))
        elif op == "compose":
            result = tuple(
                _relation_compose(a, b, record.domain_size)
                for a, b in zip(left, right)
            )
        else:  # pragma: no cover - schema validation owns this invariant
            raise AssertionError(
                f"validated expression has unknown op {op!r}"
            )
    memo[key] = result
    return result


def _identity_vectors(
    record: _ValidatedRecord,
) -> tuple[
    Dict[str, Tuple[int, ...]], Tuple[int, ...], Tuple[int, ...]
]:
    variables = _variable_vectors(record)
    memo: Dict[str, Tuple[int, ...]] = {}
    left = _evaluate_vector(
        record.left, record=record, variables=variables, memo=memo
    )
    right = _evaluate_vector(
        record.right, record=record, variables=variables, memo=memo
    )
    return variables, left, right


def finite_set_relation_identity(check: Mapping[str, Any]) -> bool:
    """Return whether the two expressions agree under every interpretation."""
    record = _validated_record(check)
    _, left, right = _identity_vectors(record)
    return left == right


def _mask_extension(mask: int, *, sort: str, domain_size: int) -> List[Any]:
    if sort == "set":
        return [
            element for element in range(domain_size)
            if mask & (1 << element)
        ]
    return [
        [source, target]
        for source in range(domain_size)
        for target in range(domain_size)
        if mask & (1 << (source * domain_size + target))
    ]


def finite_set_relation_counterexample(
    check: Mapping[str, Any],
) -> Dict[str, Any] | None:
    """Return the first exact counterinterpretation, or ``None`` if valid.

    Interpretations follow the oracle's lexicographic Cartesian order.  The
    returned extensions are JSON arrays over bounded domain elements, making
    the witness safe to render directly into a deterministic family trace.
    """
    record = _validated_record(check)
    variables, left, right = _identity_vectors(record)
    for index, (left_mask, right_mask) in enumerate(zip(left, right)):
        if left_mask == right_mask:
            continue
        return {
            "sort": record.sort,
            "domain_size": record.domain_size,
            "variables": {
                name: _mask_extension(
                    vector[index],
                    sort=record.sort,
                    domain_size=record.domain_size,
                )
                for name, vector in variables.items()
            },
            "left": _mask_extension(
                left_mask,
                sort=record.sort,
                domain_size=record.domain_size,
            ),
            "right": _mask_extension(
                right_mask,
                sort=record.sort,
                domain_size=record.domain_size,
            ),
        }
    return None


def finite_set_relation_denotation_key(check: Mapping[str, Any]) -> str:
    """Hash the alpha-normalized pair of complete denotation tables.

    This complements the derivation-tree structural key.  It intentionally
    collapses different algebraic derivations that compute the same two
    extensional functions, while preserving equality-side symmetry, sort,
    domain size, variable arity, and claim polarity.
    """
    record = _validated_record(check)
    _, left, right = _identity_vectors(record)
    atom_bits = (
        record.domain_size
        if record.sort == "set"
        else record.domain_size * record.domain_size
    )
    value_count = 1 << atom_bits
    variants = []
    for indices in _denotation_reindex_variants(
        len(record.variables), value_count
    ):
        left_variant = tuple(left[index] for index in indices)
        right_variant = tuple(right[index] for index in indices)
        variants.append(min(
            (left_variant, right_variant),
            (right_variant, left_variant),
        ))
    best = min(variants)
    payload = json.dumps(
        {
            "schema": "finite-set-relation-denotation-v1",
            "sort": record.sort,
            "domain_size": record.domain_size,
            "variable_count": len(record.variables),
            "claim": record.claim,
            "sides": [list(best[0]), list(best[1])],
        },
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


@lru_cache(maxsize=16)
def _denotation_reindex_variants(
    variable_count: int, value_count: int
) -> tuple[tuple[int, ...], ...]:
    """Cache alpha-renaming truth-table permutations by bounded shape."""
    strides = tuple(
        value_count ** (variable_count - index - 1)
        for index in range(variable_count)
    )
    variants = []
    for permutation in itertools.permutations(range(variable_count)):
        assigned_position = {
            original: canonical
            for canonical, original in enumerate(permutation)
        }
        indices = []
        for assigned in itertools.product(
            range(value_count), repeat=variable_count
        ):
            indices.append(sum(
                assigned[assigned_position[original]] * strides[original]
                for original in range(variable_count)
            ))
        variants.append(tuple(indices))
    return tuple(variants)


def _canonical_expression(
    expression: Mapping[str, Any],
    *,
    variable_names: Mapping[str, str],
) -> List[Any]:
    op = expression["op"]
    if op == "var":
        return ["var", variable_names[expression["name"]]]
    if op in ("empty", "universe", "identity"):
        return [op]
    if op in ("complement", "inverse"):
        return [
            op,
            _canonical_expression(
                expression["operand"], variable_names=variable_names
            ),
        ]
    left = _canonical_expression(
        expression["left"], variable_names=variable_names
    )
    right = _canonical_expression(
        expression["right"], variable_names=variable_names
    )
    if op in ("union", "intersection", "symmetric_difference"):
        operands: List[Any] = []
        for child in (left, right):
            if child[0] == op:
                operands.extend(child[1])
            else:
                operands.append(child)
        operands.sort(key=_canonical_json)
        return [op, operands]
    return [op, left, right]


def canonical_finite_set_relation_structure(
    check: Mapping[str, Any],
) -> Dict[str, Any]:
    """Return an alpha/AC-normalized structural identity payload.

    Variable names and equality-side order are immaterial.  Union and
    intersection are flattened and sorted because they are associative and
    commutative.  Difference and relation composition remain ordered, so
    operand co-reference and derivation-tree shape stay load-bearing.
    """
    record = _validated_record(check)
    labels = tuple(f"v{index}" for index in range(len(record.variables)))
    variants: List[Dict[str, Any]] = []
    for permutation in itertools.permutations(labels):
        names = dict(zip(record.variables, permutation))
        sides = [
            _canonical_expression(record.left, variable_names=names),
            _canonical_expression(record.right, variable_names=names),
        ]
        sides.sort(key=_canonical_json)
        variants.append({
            "kind": "finite_set_relation_identity",
            "sort": record.sort,
            "domain_size": record.domain_size,
            "variable_count": len(record.variables),
            "sides": sides,
            "claim": record.claim,
        })
    return min(variants, key=_canonical_json)


def finite_set_relation_structure_key(check: Mapping[str, Any]) -> str:
    """Return stable JSON for canonical structural accounting."""
    return _canonical_json(canonical_finite_set_relation_structure(check))


def finite_set_relation_assignment_count(check: Mapping[str, Any]) -> int:
    """Return the exact number of interpretations searched by the oracle."""
    return _validated_record(check).assignment_count


def finite_set_relation_work_bound(check: Mapping[str, Any]) -> int:
    """Return the conservative, validated evaluator-work estimate."""
    return _validated_record(check).work_units
