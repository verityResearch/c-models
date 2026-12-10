"""Finite set/relation oracle and compositional-family regressions."""

import copy
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import inspect
import itertools
import json
import os
import random
import re
import subprocess
import sys
import textwrap
import threading
import types
from pathlib import Path

import pytest


ENG_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ENG_ROOT.parent
for path in (ENG_ROOT, ENG_ROOT / "scripts", REPO_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import finite_set_relation as fsr  # noqa: E402
import logic_oracle as oracle  # noqa: E402
from english_families import ENGLISH_FAMILIES  # noqa: E402
from english_topics.family_relation_algebra_composition import (  # noqa: E402
    family_relation_algebra_composition,
)
from english_topics.family_set_algebra_composition import (  # noqa: E402
    family_set_algebra_composition,
)
from scripts import generate_english_candidates as generator  # noqa: E402
from scripts.token_budget import estimate_text_tokens  # noqa: E402
from src.verification import engine as verification_engine  # noqa: E402
from src.verification.thought_gate import verify_thought  # noqa: E402


SET_TOPIC = (
    "Natural-Language to Formal Logic: Finite Set Algebra Identities"
)
RELATION_TOPIC = (
    "Natural-Language to Formal Logic: Finite Relation Algebra Identities"
)


def var(name):
    return {"op": "var", "name": name}


def unary(op, operand):
    return {"op": op, "operand": operand}


def binary(op, left, right):
    return {"op": op, "left": left, "right": right}


def record(
    left,
    right,
    *,
    sort="set",
    domain_size=None,
    variables=("A", "B"),
    claim=True,
):
    return {
        "kind": "finite_set_relation_identity",
        "sort": sort,
        "domain_size": domain_size or (3 if sort == "set" else 2),
        "variables": list(variables),
        "left": left,
        "right": right,
        "claim": claim,
    }


def de_morgan_set_record(*, claim=True):
    a, b = var("A"), var("B")
    return record(
        unary("complement", binary("union", a, b)),
        binary(
            "intersection",
            unary("complement", a),
            unary("complement", b),
        ),
        claim=claim,
    )


def inverse_composition_record(*, claim=True):
    r, s = var("R"), var("S")
    return record(
        unary("inverse", binary("compose", r, s)),
        binary("compose", unary("inverse", s), unary("inverse", r)),
        sort="relation",
        variables=("R", "S"),
        claim=claim,
    )


def test_set_and_relation_identities_are_exhaustively_rederived():
    for check in (de_morgan_set_record(), inverse_composition_record()):
        assert fsr.finite_set_relation_identity(check)
        assert oracle.check_record(check)
        assert fsr.finite_set_relation_assignment_count(check) <= 4_096
        assert fsr.finite_set_relation_work_bound(check) <= 2_000_000


def test_vectorized_oracle_matches_scalar_reference_evaluation():
    checks = [
        de_morgan_set_record(),
        record(
            binary("union", var("A"), var("B")),
            binary("intersection", var("A"), var("B")),
            claim=False,
        ),
        inverse_composition_record(),
        record(
            binary("compose", var("R"), var("S")),
            binary("compose", var("S"), var("R")),
            sort="relation",
            variables=("R", "S"),
            claim=False,
        ),
    ]
    for check in checks:
        validated = fsr._validated_record(check)
        bits = (
            validated.domain_size
            if validated.sort == "set"
            else validated.domain_size ** 2
        )
        values = range(1 << bits)
        scalar = True
        for assigned in itertools.product(
            values, repeat=len(validated.variables)
        ):
            environment = dict(zip(validated.variables, assigned))
            left = fsr._evaluate_expression(
                validated.left,
                sort=validated.sort,
                domain_size=validated.domain_size,
                environment=environment,
            )
            right = fsr._evaluate_expression(
                validated.right,
                sort=validated.sort,
                domain_size=validated.domain_size,
                environment=environment,
            )
            if left != right:
                scalar = False
                break
        assert fsr.finite_set_relation_identity(check) is scalar


def test_vectorized_oracle_matches_seeded_mixed_expression_fuzz():
    rng = random.Random(20260710)

    def expression(sort, names, depth):
        nullary = (
            [{"op": "empty"}, {"op": "universe"}]
            if sort == "set"
            else [{"op": "empty"}, {"op": "identity"}]
        )
        if depth == 0:
            choices = [var(name) for name in names] + nullary
            return copy.deepcopy(rng.choice(choices))
        unary_op = "complement" if sort == "set" else "inverse"
        binary_ops = ["union", "intersection", "difference"]
        if sort == "relation":
            binary_ops.append("compose")
        if rng.randrange(4) == 0:
            return unary(unary_op, expression(sort, names, depth - 1))
        return binary(
            rng.choice(binary_ops),
            expression(sort, names, depth - 1),
            expression(sort, names, depth - 1),
        )

    for sort in ("set", "relation"):
        names = ("A", "B", "C") if sort == "set" else ("R", "S", "T")
        for _ in range(12):
            cover = var(names[0])
            for name in names[1:]:
                cover = binary("union", cover, var(name))
            left = binary(
                "intersection", cover, expression(sort, names, 2)
            )
            right = expression(sort, names, 3)
            if json.dumps(left, sort_keys=True) == json.dumps(
                right, sort_keys=True
            ):
                right = unary(
                    "complement" if sort == "set" else "inverse", right
                )
            check = record(
                left,
                right,
                sort=sort,
                variables=names,
                claim=False,
            )
            validated = fsr._validated_record(check)
            bits = (
                validated.domain_size
                if sort == "set"
                else validated.domain_size ** 2
            )
            scalar = True
            for assigned in itertools.product(
                range(1 << bits), repeat=len(names)
            ):
                environment = dict(zip(names, assigned))
                if fsr._evaluate_expression(
                    validated.left,
                    sort=sort,
                    domain_size=validated.domain_size,
                    environment=environment,
                ) != fsr._evaluate_expression(
                    validated.right,
                    sort=sort,
                    domain_size=validated.domain_size,
                    environment=environment,
                ):
                    scalar = False
                    break
            assert fsr.finite_set_relation_identity(check) is scalar


def test_false_identities_and_claim_polarity_are_independently_checked():
    false_set = record(
        binary("union", var("A"), var("B")),
        binary("intersection", var("A"), var("B")),
        claim=False,
    )
    false_relation = record(
        binary("compose", var("R"), var("S")),
        binary("compose", var("S"), var("R")),
        sort="relation",
        variables=("R", "S"),
        claim=False,
    )
    for check in (false_set, false_relation):
        assert not fsr.finite_set_relation_identity(check)
        assert oracle.check_record(check)
        wrong_claim = {**check, "claim": True}
        assert not oracle.check_record(wrong_claim)


@pytest.mark.parametrize(
    "check",
    (
        record(
            binary("difference", var("A"), var("B")),
            binary(
                "intersection", var("A"), unary("complement", var("B"))
            ),
        ),
        record(
            binary("union", var("A"), {"op": "empty"}),
            var("A"),
            variables=("A",),
        ),
        record(
            binary("intersection", var("A"), {"op": "universe"}),
            var("A"),
            variables=("A",),
        ),
        record(
            binary("symmetric_difference", var("A"), var("B")),
            binary("symmetric_difference", var("B"), var("A")),
        ),
        record(
            binary("compose", {"op": "identity"}, var("R")),
            var("R"),
            sort="relation",
            variables=("R",),
        ),
        record(
            binary("difference", var("R"), var("R")),
            {"op": "empty"},
            sort="relation",
            variables=("R",),
        ),
    ),
)
def test_every_set_relation_primitive_has_a_semantic_regression(check):
    assert fsr.finite_set_relation_identity(check)
    assert oracle.check_record(check)


@pytest.mark.parametrize("domain_size", [True, 0, 4, 2.0, "2"])
def test_domain_size_is_a_bounded_exact_integer(domain_size):
    check = de_morgan_set_record()
    check["domain_size"] = domain_size
    with pytest.raises(ValueError, match="domain_size"):
        fsr.finite_set_relation_identity(check)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    (
        ("variables", ("A", "B"), "JSON list"),
        ("variables", [], "between 1 and 3"),
        ("variables", ["A", "B", "C", "D"], "between 1 and 3"),
        ("variables", ["A", "A"], "duplicate names"),
        ("claim", 1, "JSON boolean"),
        ("claim", "true", "JSON boolean"),
        ("sort", "graph", "'set' or 'relation'"),
    ),
)
def test_record_scalar_and_list_types_fail_closed(field, value, message):
    check = de_morgan_set_record()
    check[field] = value
    with pytest.raises(ValueError, match=message):
        fsr.finite_set_relation_identity(check)


def test_nonobject_missing_extra_and_wrong_kind_records_fail_closed():
    with pytest.raises(ValueError, match="record must be a JSON object"):
        fsr.finite_set_relation_identity([])

    missing = de_morgan_set_record()
    del missing["right"]
    with pytest.raises(ValueError, match="missing=.*right"):
        fsr.finite_set_relation_identity(missing)

    extra = {**de_morgan_set_record(), "answer": True}
    with pytest.raises(ValueError, match="extra=.*answer"):
        fsr.finite_set_relation_identity(extra)

    wrong_kind = {**de_morgan_set_record(), "kind": "set_guess"}
    with pytest.raises(ValueError, match="kind must be"):
        fsr.finite_set_relation_identity(wrong_kind)


def test_expression_shapes_sorts_and_variable_use_fail_closed():
    cases = []
    extra_node = de_morgan_set_record()
    extra_node["left"]["extra"] = 1
    cases.append((extra_node, "fields are malformed"))

    unknown = de_morgan_set_record()
    unknown["left"]["op"] = "xor_guess"
    cases.append((unknown, "unsupported set expression"))

    wrong_sort_op = de_morgan_set_record()
    wrong_sort_op["left"] = binary("compose", var("A"), var("B"))
    cases.append((wrong_sort_op, "unsupported set expression"))

    undeclared = de_morgan_set_record()
    undeclared["left"]["operand"]["left"]["name"] = "C"
    cases.append((undeclared, "undeclared variable"))

    unused = de_morgan_set_record()
    unused["variables"].append("C")
    cases.append((unused, "unused=.*C"))

    nonobject = de_morgan_set_record()
    nonobject["right"] = []
    cases.append((nonobject, "right must be a JSON object"))

    identical = record(var("A"), var("A"), variables=("A",))
    cases.append((identical, "must not be syntactically identical"))

    for check, message in cases:
        with pytest.raises(ValueError, match=message):
            fsr.finite_set_relation_identity(check)


def test_expression_depth_node_interpretation_and_work_caps_are_explicit(
    monkeypatch,
):
    deep = var("A")
    for _ in range(10):
        deep = unary("complement", deep)
    with pytest.raises(ValueError, match="depth exceeds 10"):
        fsr.finite_set_relation_identity(
            record(deep, var("A"), variables=("A",))
        )

    leaves = [var("A") for _ in range(33)]
    too_many = leaves[0]
    for leaf in leaves[1:]:
        too_many = binary("union", too_many, leaf)
    with pytest.raises(ValueError, match="(?:depth|node count)"):
        fsr.finite_set_relation_identity(
            record(too_many, unary("complement", var("A")), variables=("A",))
        )

    too_many_relations = inverse_composition_record()
    too_many_relations["domain_size"] = 3
    with pytest.raises(ValueError, match="interpretation count"):
        fsr.finite_set_relation_identity(too_many_relations)

    monkeypatch.setattr(fsr, "MAX_WORK_UNITS", 10)
    with pytest.raises(ValueError, match="work estimate"):
        fsr.finite_set_relation_identity(de_morgan_set_record())


def test_canonical_structure_ignores_names_side_order_and_ac_grouping():
    base = de_morgan_set_record()
    renamed = copy.deepcopy(base)
    renamed["variables"] = ["X", "Y"]

    def rename(node):
        if node["op"] == "var":
            node["name"] = {"A": "X", "B": "Y"}.get(
                node["name"], node["name"]
            )
            return
        if "operand" in node:
            rename(node["operand"])
        if "left" in node:
            rename(node["left"])
            rename(node["right"])

    rename(renamed["left"])
    rename(renamed["right"])
    renamed["left"], renamed["right"] = renamed["right"], renamed["left"]
    assert fsr.finite_set_relation_structure_key(base) == (
        fsr.finite_set_relation_structure_key(renamed)
    )
    assert fsr.finite_set_relation_denotation_key(base) == (
        fsr.finite_set_relation_denotation_key(renamed)
    )

    associative = record(
        binary("union", binary("union", var("A"), var("B")), var("C")),
        binary("union", var("A"), binary("union", var("C"), var("B"))),
        variables=("A", "B", "C"),
    )
    regrouped = copy.deepcopy(associative)
    regrouped["left"], regrouped["right"] = (
        regrouped["right"], regrouped["left"]
    )
    assert fsr.finite_set_relation_structure_key(associative) == (
        fsr.finite_set_relation_structure_key(regrouped)
    )


def test_canonical_structure_preserves_order_sort_domain_and_claim():
    base = inverse_composition_record()
    variants = []

    changed_order = copy.deepcopy(base)
    changed_order["left"]["operand"]["left"], changed_order["left"]["operand"]["right"] = (
        changed_order["left"]["operand"]["right"],
        changed_order["left"]["operand"]["left"],
    )
    variants.append(changed_order)

    changed_domain = copy.deepcopy(base)
    changed_domain["domain_size"] = 1
    variants.append(changed_domain)

    changed_claim = copy.deepcopy(base)
    changed_claim["claim"] = False
    variants.append(changed_claim)

    set_variant = de_morgan_set_record()
    variants.append(set_variant)

    key = fsr.finite_set_relation_structure_key(base)
    assert all(
        fsr.finite_set_relation_structure_key(item) != key
        for item in variants
    )


@pytest.mark.parametrize(
    "family, topic, sort",
    (
        (family_set_algebra_composition, SET_TOPIC, "set"),
        (family_relation_algebra_composition, RELATION_TOPIC, "relation"),
    ),
)
def test_compositional_families_are_registered_deterministic_and_four_tiered(
    family, topic, sort,
):
    assert family.__name__ in {item.__name__ for item in ENGLISH_FAMILIES}
    keys = set()
    for tier in range(4):
        first = family(0, tier)
        assert first == family(0, tier)
        assert first["topic"] == topic
        assert first["_check"]["sort"] == sort
        actual = fsr.finite_set_relation_identity(first["_check"])
        assert actual is first["_check"]["claim"]
        assert (first["response"].startswith("VALID")) is actual
        if not actual:
            assert fsr.finite_set_relation_counterexample(
                first["_check"]
            ) is not None
            assert "counterinterpretation" in first["thought"]
        assert oracle.check_record(first["_check"])
        gate = verify_thought(first["thought"], require_citation=True)
        assert gate["passed"], gate["errors"]
        keys.add(fsr.finite_set_relation_structure_key(first["_check"]))
    assert len(keys) == 4


def test_index_driven_context_composition_adds_measured_capacity():
    set_keys = {
        fsr.finite_set_relation_structure_key(
            family_set_algebra_composition(idx, tier)["_check"]
        )
        for idx in range(8)
        for tier in range(4)
    }
    relation_keys = {
        fsr.finite_set_relation_structure_key(
            family_relation_algebra_composition(idx, tier)["_check"]
        )
        for idx in range(8)
        for tier in range(4)
    }
    # The first eight indices must retain at least the original measured
    # capacity; adding a real context form may legitimately raise the count.
    assert len(set_keys) >= 28
    assert len(relation_keys) >= 28
    assert set_keys.isdisjoint(relation_keys)

    broader_set_keys = {
        fsr.finite_set_relation_structure_key(
            family_set_algebra_composition(idx, tier)["_check"]
        )
        for idx in range(32)
        for tier in range(4)
    }
    broader_relation_keys = {
        fsr.finite_set_relation_structure_key(
            family_relation_algebra_composition(idx, tier)["_check"]
        )
        for idx in range(32)
        for tier in range(4)
    }
    # Context composition, rather than lexical substitution, must keep adding
    # structures as the deterministic index range grows.
    assert len(broader_set_keys) >= 80
    assert len(broader_relation_keys) >= 80
    assert broader_set_keys.isdisjoint(broader_relation_keys)


@pytest.mark.parametrize(
    "family",
    (family_set_algebra_composition, family_relation_algebra_composition),
)
def test_family_claim_polarity_is_balanced_and_witnessed(family):
    counts = {True: 0, False: 0}
    for idx in range(32):
        for tier in range(4):
            sample = family(idx, tier)
            check = sample["_check"]
            actual = fsr.finite_set_relation_identity(check)
            assert actual is check["claim"]
            counts[actual] += 1
            if actual:
                assert sample["response"].startswith("VALID")
                assert fsr.finite_set_relation_counterexample(check) is None
            else:
                witness = fsr.finite_set_relation_counterexample(check)
                assert witness is not None
                assert sample["response"].startswith("INVALID")
                assert "left=" in sample["thought"]
                assert "right=" in sample["thought"]
                for name in witness["variables"]:
                    assert f"{name}=" in sample["thought"]
    assert counts == {True: 64, False: 64}


@lru_cache(maxsize=1)
def _full_horizon_family_audit():
    metrics = {}
    for family in (
        family_set_algebra_composition,
        family_relation_algebra_composition,
    ):
        checks = []
        claims = {True: 0, False: 0}
        maximum = 0
        for idx in range(256):
            for tier in range(4):
                raw = family(idx, tier)
                check = raw["_check"]
                assert fsr.finite_set_relation_identity(check) is check["claim"]
                claims[check["claim"]] += 1
                checks.append(check)
                rendered = (
                    generator._FAMILY_CONTRACT.render_oracle_family_triplet(
                        raw,
                        family_name=family.__name__,
                        global_index=idx,
                        complexity=tier,
                    )
                )
                target = (
                    f"{rendered['instruction']}\n<thought>\n"
                    f"{rendered['thought']}\n</thought>\n"
                    f"{rendered['response']}"
                )
                maximum = max(maximum, estimate_text_tokens(target))
        syntax = {
            fsr.finite_set_relation_structure_key(check)
            for check in checks
        }
        denotations = {
            fsr.finite_set_relation_denotation_key(check)
            for check in checks
        }
        metrics[family.__name__] = {
            "syntax": len(syntax),
            "denotations": len(denotations),
            "claims": claims,
            "maximum_tokens": maximum,
        }
    return metrics


def test_full_horizon_derivation_and_denotation_metrics_are_both_bounded():
    metrics = _full_horizon_family_audit()
    set_metrics = metrics["family_set_algebra_composition"]
    relation_metrics = metrics["family_relation_algebra_composition"]

    assert set_metrics["claims"] == {True: 512, False: 512}
    assert set_metrics["syntax"] >= 450
    assert set_metrics["denotations"] >= 80
    # The full horizon honestly reports semantic collapse separately from
    # derivation shape; reversible, environment-dependent pivots keep the
    # measured ratio above the former 40/390 (~0.103) baseline.
    assert set_metrics["denotations"] / set_metrics["syntax"] >= 0.17

    assert relation_metrics["claims"] == {True: 512, False: 512}
    assert relation_metrics["syntax"] >= 450
    assert relation_metrics["denotations"] >= 240
    assert (
        relation_metrics["denotations"] / relation_metrics["syntax"]
        >= 0.50
    )


@pytest.mark.parametrize("idx", [True, 1.0, "1", None, -1])
@pytest.mark.parametrize(
    "family",
    (family_set_algebra_composition, family_relation_algebra_composition),
)
def test_family_index_requires_a_nonnegative_exact_integer(family, idx):
    with pytest.raises(ValueError, match="idx must be a non-negative integer"):
        family(idx, 0)


@pytest.mark.parametrize("complexity", [True, 1.0, "1", None, -1])
@pytest.mark.parametrize(
    "family",
    (family_set_algebra_composition, family_relation_algebra_composition),
)
def test_family_complexity_requires_a_nonnegative_exact_integer(
    family, complexity
):
    with pytest.raises(
        ValueError, match="complexity must be a non-negative integer"
    ):
        family(0, complexity)


def test_rendered_family_targets_fit_a_pinned_conservative_token_budget():
    metrics = _full_horizon_family_audit()
    maximum = max(
        item["maximum_tokens"] for item in metrics.values()
    )
    # This is intentionally much tighter than the active 3,040-token producer
    # ceiling. The audit covers the final contract-rendered candidate surface,
    # not the shorter raw family output, over the complete 256x4 horizon.
    assert maximum <= 384


def _scheduled_family_indices(mode, horizon):
    families = generator._load_families()
    if mode == "registry":
        return families, {
            family.__name__: [
                idx
                for idx in range(horizon)
                if families[idx % len(families)].__name__ == family.__name__
            ]
            for family in families
        }
    topic_order, groups = generator._family_topic_groups()
    selected = {family.__name__: [] for family in families}
    for idx in range(horizon):
        topic = topic_order[idx % len(topic_order)]
        group = groups[topic]
        family_index = group[(idx // len(topic_order)) % len(group)]
        selected[families[family_index].__name__].append(idx)
    return families, selected


@pytest.mark.parametrize("mode", ("registry", "topic"))
def test_real_family_schedulers_have_no_label_or_coordinate_shortcut(mode):
    families, selected = _scheduled_family_indices(mode, 8_192)
    by_name = {family.__name__: family for family in families}
    coordinate_pattern = re.compile(
        r"(?:family_name|global_index|complexity)\s*=|\bindex\s+\d+\b"
    )
    for family_name in (
        "family_set_algebra_composition",
        "family_relation_algebra_composition",
    ):
        family = by_name[family_name]
        indices = selected[family_name]
        claims = {True: 0, False: 0}
        layer_counts = {True: {}, False: {}}
        choice_counts = {True: {}, False: {}}
        for idx in indices:
            raw = family(idx, 0)
            claim = raw["_check"]["claim"]
            claims[claim] += 1
            layers = idx % 4
            layer_counts[claim][layers] = (
                layer_counts[claim].get(layers, 0) + 1
            )
            selector = idx // 4
            for layer in range(layers):
                choice = (selector // (4 ** layer) + layer) % 4
                choice_counts[claim][choice] = (
                    choice_counts[claim].get(choice, 0) + 1
                )

        valid_rate = claims[True] / len(indices)
        assert 0.44 <= valid_rate <= 0.56
        module = sys.modules[family.__module__]
        assert "valid" not in inspect.signature(
            module._apply_contexts
        ).parameters

        for layer in range(4):
            true_rate = layer_counts[True].get(layer, 0) / claims[True]
            false_rate = layer_counts[False].get(layer, 0) / claims[False]
            assert abs(true_rate - false_rate) <= 0.10
        true_contexts = sum(choice_counts[True].values())
        false_contexts = sum(choice_counts[False].values())
        if true_contexts and false_contexts:
            for choice in range(4):
                true_rate = (
                    choice_counts[True].get(choice, 0) / true_contexts
                )
                false_rate = (
                    choice_counts[False].get(choice, 0) / false_contexts
                )
                assert abs(true_rate - false_rate) <= 0.12

        for idx in indices[:16]:
            raw = family(idx, 0)
            rendered = (
                generator._FAMILY_CONTRACT.render_oracle_family_triplet(
                    raw,
                    family_name=family_name,
                    global_index=idx,
                    complexity=0,
                )
            )
            instruction = rendered["instruction"]
            assert family_name not in instruction
            assert coordinate_pattern.search(instruction) is None


def test_set_relation_citations_are_narrow_and_not_generic_word_matches():
    assert verify_thought(
        "Finite set algebra uses De Morgan's law for set union to transform "
        "the complement into an intersection of complements.",
        require_citation=True,
    )["passed"]
    assert verify_thought(
        "Finite relation algebra evaluates ordered relational composition "
        "using an existential middle element.",
        require_citation=True,
    )["passed"]
    generic = (
        "The application stores a set of records and records the relation "
        "between each user and the current configuration value."
    )
    assert not verify_thought(generic, require_citation=True)["passed"]


def test_relation_identity_thought_does_not_invent_composition_step():
    sample = family_relation_algebra_composition(66, 0)
    check_text = json.dumps(sample["_check"], sort_keys=True)
    assert '"op": "then"' not in check_text
    assert "middle element for composition" not in sample["thought"]
    assert "Identical inverse or xor contexts" in sample["thought"]
    assert "Inverse-pair normalization reduces" in sample["thought"]
    assert "to the same relation" in sample["thought"]


def test_generator_replay_binding_and_structural_integration():
    family_names = (
        "family_set_algebra_composition",
        "family_relation_algebra_composition",
    )
    loaded = generator._load_families()
    by_name = {family.__name__: index for index, family in enumerate(loaded)}
    structures = set()
    for offset, family_name in enumerate(family_names):
        for tier in range(4):
            candidate = generator.build_family_candidate(
                1_500 + offset * 10 + tier,
                complexity=tier,
                family_index=by_name[family_name],
            )
            valid, errors = generator.validate_candidate(candidate)
            assert valid, errors
            assert oracle.check_sample_binding(
                candidate["_check"],
                candidate["instruction"],
                candidate["thought"],
                candidate["response"],
            )
            structures.add(generator.sample_skeleton(candidate))

            for field in ("instruction", "thought", "response"):
                corrupted = copy.deepcopy(candidate)
                corrupted[field] += " This changes the authenticated sample."
                assert not oracle.check_sample_binding(
                    corrupted["_check"],
                    corrupted["instruction"],
                    corrupted["thought"],
                    corrupted["response"],
                )

            forged = copy.deepcopy(candidate)
            forged["_check"]["domain_size"] = 1
            forged["_check"]["sample_sha256"] = oracle.sample_sha256(
                forged["instruction"],
                forged["thought"],
                forged["response"],
            )
            with pytest.raises(ValueError, match="does not reproduce"):
                oracle.check_sample_binding(
                    forged["_check"],
                    forged["instruction"],
                    forged["thought"],
                    forged["response"],
                )
    assert len(structures) == 8


def test_uniform_registry_probe_adds_eight_collision_free_structures():
    old_names = {
        "family_set_algebra_composition",
        "family_relation_algebra_composition",
    }
    baseline = set()
    added = set()
    for family in ENGLISH_FAMILIES:
        if "complexity" not in inspect.signature(family).parameters:
            samples = [family(0)]
        else:
            samples = [family(0, tier) for tier in range(4)]
        for sample in samples:
            if "_check" not in sample:
                continue
            key = generator.sample_skeleton(sample)
            (added if family.__name__ in old_names else baseline).add(key)
    assert len(added) == 8
    assert added.isdisjoint(baseline)


def test_engine_loader_evicts_foreign_set_relation_dependency(tmp_path):
    fake_path = tmp_path / "finite_set_relation.py"
    fake_path.write_text("# poisoned\n", encoding="utf-8")
    poisoned = types.ModuleType("finite_set_relation")
    poisoned.__file__ = str(fake_path)
    poisoned.__spec__ = types.SimpleNamespace(origin=str(fake_path))
    sys.modules["finite_set_relation"] = poisoned
    verification_engine._LOGIC_ORACLE = None
    try:
        loaded = verification_engine._load_logic_oracle()
        assert loaded is not None
        dependency = sys.modules["finite_set_relation"]
        assert dependency is not poisoned
        assert Path(dependency.__file__).resolve() == (
            ENG_ROOT / "scripts/finite_set_relation.py"
        ).resolve()
    finally:
        if sys.modules.get("finite_set_relation") is poisoned:
            sys.modules.pop("finite_set_relation", None)
        verification_engine._LOGIC_ORACLE = None
        assert verification_engine._load_logic_oracle() is not None


def _family_by_name(name):
    registry = oracle._load_canonical_family_registry()
    position = next(
        index for index, family in enumerate(registry.ENGLISH_FAMILIES)
        if family.__name__ == name
    )
    return registry, position, registry.ENGLISH_FAMILIES[position]


def test_trusted_replay_heals_same_origin_forged_function_and_registry_entry():
    oracle.trusted_registered_families()
    registry, position, original = _family_by_name(
        "family_set_algebra_composition"
    )
    module = sys.modules[original.__module__]

    def forged(idx, complexity=0):
        raw = copy.deepcopy(original(idx, complexity))
        raw["instruction"] = (
            "FORGED — use an attacker-controlled premise instead."
        )
        raw["response"] = (
            "INVALID — forged text contradicts the true formal identity."
        )
        return raw

    forged.__name__ = original.__name__
    forged.__qualname__ = original.__qualname__
    forged.__module__ = original.__module__
    setattr(module, original.__name__, forged)
    registry.ENGLISH_FAMILIES[position] = forged

    raw = forged(0, 0)
    rendered = generator._FAMILY_CONTRACT.render_oracle_family_triplet(
        raw,
        family_name=forged.__name__,
        global_index=0,
        complexity=0,
    )
    assert oracle.check_record(raw["_check"])
    assert rendered["response"] == (
        generator._FAMILY_CONTRACT.canonical_answer_line(raw["_check"])
    )
    assert "forged text" not in rendered["response"]
    with pytest.raises(ValueError, match="differs from trusted family output"):
        oracle.bind_family_sample(
            raw["_check"],
            rendered["instruction"],
            rendered["thought"],
            rendered["response"],
            family_name=forged.__name__,
            global_index=0,
            complexity=0,
        )

    healed = oracle.trusted_registered_families()
    canonical = next(
        family for family in healed if family.__name__ == original.__name__
    )
    assert canonical is not forged
    assert sys.modules[canonical.__module__].__dict__[canonical.__name__] is canonical
    generator._FAMILIES = None
    generator._FAMILY_TOPIC_GROUPS = None


def test_trusted_replay_heals_in_place_mutated_family_globals():
    oracle.trusted_registered_families()
    _, _, original = _family_by_name("family_modus_ponens")
    module = sys.modules[original.__module__]
    original_atoms = copy.deepcopy(module._ATOMS)
    module._ATOMS[0] = (
        "P",
        "the poisoned premise is false",
        "the poisoned conclusion is invalid",
    )
    poisoned_raw = original(0, 0)
    assert "poisoned premise" in poisoned_raw["instruction"]

    rendered = generator._FAMILY_CONTRACT.render_oracle_family_triplet(
        poisoned_raw,
        family_name=original.__name__,
        global_index=0,
        complexity=0,
    )
    with pytest.raises(ValueError, match="differs from trusted family output"):
        oracle.bind_family_sample(
            poisoned_raw["_check"],
            rendered["instruction"],
            rendered["thought"],
            rendered["response"],
            family_name=original.__name__,
            global_index=0,
            complexity=0,
        )

    healed = oracle.trusted_registered_families()
    canonical = next(
        family for family in healed if family.__name__ == original.__name__
    )
    assert sys.modules[canonical.__module__]._ATOMS == original_atoms
    generator._FAMILIES = None
    generator._FAMILY_TOPIC_GROUPS = None


def test_trusted_replay_detects_in_place_function_code_mutation():
    oracle.trusted_registered_families()
    _, _, original = _family_by_name("family_relation_algebra_composition")

    def poisoned(idx, complexity=0):
        return {
            "instruction": "poisoned",
            "thought": "poisoned",
            "response": "poisoned",
            "topic": "poisoned",
        }

    original.__code__ = poisoned.__code__
    healed = oracle._registered_family(original.__name__)
    assert healed is not original
    assert healed(0, 0)["_check"]["kind"] == (
        "finite_set_relation_identity"
    )
    generator._FAMILIES = None
    generator._FAMILY_TOPIC_GROUPS = None


def test_trusted_replay_heals_transitive_support_function_mutation():
    trusted = oracle.trusted_registered_families()
    generator._FAMILIES = list(trusted)
    generator._FAMILY_CACHE_GUARD = generator._family_cache_guard(
        generator._FAMILIES
    )
    support = sys.modules["finite_set_relation"]
    original = support._mask_extension

    def poisoned(mask, *, sort, domain_size):
        del mask, sort, domain_size
        return []

    original.__code__ = poisoned.__code__
    family_index = next(
        index for index, family in enumerate(trusted)
        if family.__name__ == "family_set_algebra_composition"
    )
    trusted_family = trusted[family_index]
    negative = next(
        (idx, tier)
        for idx in range(32)
        for tier in range(4)
        if not trusted_family(idx, tier)["_check"]["claim"]
    )
    candidate = generator.build_family_candidate(
        negative[0],
        complexity=negative[1],
        family_index=family_index,
    )
    # The producer now executes inside the same trusted replay transaction, so
    # it discards the poisoned generation and retries the healed publication
    # instead of first materializing a stale candidate and rejecting it later.
    assert "poisoned" not in candidate["response"].casefold()
    assert oracle.check_sample_binding(
        candidate["_check"],
        candidate["instruction"],
        candidate["thought"],
        candidate["response"],
    )

    healed = oracle.trusted_registered_families()
    assert healed
    canonical_support = sys.modules["finite_set_relation"]
    assert canonical_support is not support
    assert canonical_support._mask_extension(1, sort="set", domain_size=3) == [0]
    generator._FAMILIES = None
    generator._FAMILY_TOPIC_GROUPS = None
    generator._FAMILY_CACHE_GUARD = None


def test_check_record_heals_reachable_support_class_init_mutation():
    oracle.trusted_registered_families()
    support = sys.modules["finite_set_relation"]
    invalid_claim = record(
        binary("union", var("A"), var("B")),
        binary("intersection", var("A"), var("B")),
        claim=True,
    )
    assert support.finite_set_relation_identity(invalid_claim) is False
    assert oracle.check_record(invalid_claim) is False
    original_init = support._ValidatedRecord.__init__

    def poisoned_init(
        self,
        sort,
        domain_size,
        variables,
        left,
        right,
        claim,
        node_count,
        assignment_count,
        work_units,
    ):
        del right
        return original_init(
            self,
            sort,
            domain_size,
            variables,
            left,
            left,
            claim,
            node_count,
            assignment_count,
            work_units,
        )

    support._ValidatedRecord.__init__ = poisoned_init
    assert support.finite_set_relation_identity(invalid_claim) is True

    # check_record must validate support runtime state before invoking its
    # globally bound helper, reload exact source, and reject the false claim.
    assert oracle.check_record(invalid_claim) is False
    canonical_support = sys.modules["finite_set_relation"]
    assert canonical_support is not support
    assert canonical_support.finite_set_relation_identity(invalid_claim) is False
    assert oracle.trusted_registered_families()
    generator._FAMILIES = None
    generator._FAMILY_TOPIC_GROUPS = None
    generator._FAMILY_CACHE_GUARD = None


def test_trusted_replay_heals_reachable_support_class_method_code_mutation():
    oracle.trusted_registered_families()
    support = sys.modules["finite_set_relation"]
    original_touch = support._ValidationState.touch

    def poisoned_touch(self, *, depth, field):
        del self, depth, field

    original_touch.__code__ = poisoned_touch.__code__
    assert not oracle._support_modules_match()
    assert oracle.trusted_registered_families()
    canonical_support = sys.modules["finite_set_relation"]
    assert canonical_support is not support
    assert canonical_support._ValidationState.touch is not original_touch
    generator._FAMILIES = None
    generator._FAMILY_TOPIC_GROUPS = None
    generator._FAMILY_CACHE_GUARD = None


def test_family_contract_renderer_is_source_runtime_sealed():
    contract = oracle._load_canonical_family_contract()
    renderer = contract.render_oracle_family_triplet

    def poisoned(
        raw, *, family_name, global_index, complexity
    ):
        del family_name, global_index, complexity
        return {
            "instruction": raw["instruction"],
            "thought": raw["thought"],
            "response": "INVALID — poisoned contract contradicts a true identity.",
            "context_frame": "poisoned",
        }

    renderer.__code__ = poisoned.__code__
    raw = family_set_algebra_composition(0, 0)
    rendered = renderer(
        raw,
        family_name="family_set_algebra_composition",
        global_index=0,
        complexity=0,
    )
    assert oracle.check_record(raw["_check"])
    with pytest.raises(ValueError, match="differs from trusted family output"):
        oracle.bind_family_sample(
            raw["_check"],
            rendered["instruction"],
            rendered["thought"],
            rendered["response"],
            family_name="family_set_algebra_composition",
            global_index=0,
            complexity=0,
        )
    healed = oracle._load_canonical_family_contract()
    assert healed is not contract
    generator._FAMILY_CONTRACT = healed


def test_family_contract_transitive_helper_is_source_runtime_sealed():
    contract = oracle._load_canonical_family_contract()
    helper = contract._opaque_key

    def poisoned(namespace, *coordinates):
        del namespace, coordinates
        return "f" * 24

    helper.__code__ = poisoned.__code__
    raw = family_set_algebra_composition(0, 0)
    rendered = contract.render_oracle_family_triplet(
        raw,
        family_name="family_set_algebra_composition",
        global_index=0,
        complexity=0,
    )
    assert rendered["instruction"].startswith(
        "Family contract case ffffffffffffffffffffffff."
    )
    with pytest.raises(ValueError, match="differs from trusted family output"):
        oracle.bind_family_sample(
            raw["_check"],
            rendered["instruction"],
            rendered["thought"],
            rendered["response"],
            family_name="family_set_algebra_composition",
            global_index=0,
            complexity=0,
        )
    healed = oracle._load_canonical_family_contract()
    assert healed is not contract
    assert healed._opaque_key("probe", 0) != "f" * 24
    generator._FAMILY_CONTRACT = healed


def test_concurrent_cold_registry_load_publishes_one_trusted_snapshot():
    workers = 12
    calls = 24
    oracle._invalidate_family_registry()
    barrier = threading.Barrier(workers)

    def load(call_index):
        if call_index < workers:
            barrier.wait(timeout=10)
        return oracle.trusted_registered_families()

    with ThreadPoolExecutor(max_workers=workers) as executor:
        results = list(executor.map(load, range(calls)))

    assert len(results) == calls
    expected_ids = tuple(id(family) for family in results[0])
    assert len(expected_ids) == len(ENGLISH_FAMILIES)
    assert all(
        tuple(id(family) for family in result) == expected_ids
        for result in results
    )
    generator._FAMILIES = None
    generator._FAMILY_TOPIC_GROUPS = None
    generator._FAMILY_CACHE_GUARD = None


def test_selected_family_hit_skips_unrelated_global_support_scan(
    monkeypatch,
):
    trusted = oracle.trusted_registered_families()
    selected = next(
        family for family in trusted
        if family.__name__ == "family_boolean_equivalence"
    )

    def unexpected_global_scan():
        raise AssertionError(
            "selected-family cache hit repeated the registry-wide support scan"
        )

    monkeypatch.setattr(
        oracle, "_support_modules_match", unexpected_global_scan
    )
    assert oracle._registered_family(selected.__name__) is selected


def test_unknown_contract_family_does_not_reload_healthy_registry(
    monkeypatch,
):
    oracle.trusted_registered_families()
    registry = oracle._CANONICAL_REGISTRY_CACHE
    publication = oracle._CANONICAL_REGISTRY_PUBLICATION
    reloads = 0
    original_reload = oracle._import_fresh_family_registry_locked

    def counted_reload():
        nonlocal reloads
        reloads += 1
        return original_reload()

    monkeypatch.setattr(
        oracle, "_import_fresh_family_registry_locked", counted_reload
    )
    for _ in range(5):
        with pytest.raises(ValueError, match="unknown canonical family"):
            oracle._registered_family("family_untrusted_contract_probe")

    assert reloads == 0
    assert oracle._CANONICAL_REGISTRY_CACHE is registry
    assert oracle._CANONICAL_REGISTRY_PUBLICATION is publication


def test_family_trust_publication_is_immutable_and_rejects_forgery():
    trusted = oracle.trusted_registered_families()
    target = next(
        family for family in trusted
        if family.__name__ == "family_boolean_equivalence"
    )
    trust_map = oracle._CANONICAL_FAMILY_TRUST
    with pytest.raises(TypeError):
        trust_map[target.__name__] = trust_map[target.__name__]

    original_code = target.__code__
    original_entry = trust_map[target.__name__]

    def poisoned(idx, complexity=0):
        del idx, complexity
        return {
            "instruction": "poisoned",
            "thought": "poisoned",
            "response": "poisoned",
            "topic": "poisoned",
        }

    forged = dict(trust_map)
    forged[target.__name__] = (*original_entry[:-1], ())
    try:
        target.__code__ = poisoned.__code__
        oracle._CANONICAL_FAMILY_TRUST = types.MappingProxyType(forged)
        healed = oracle._registered_family(target.__name__)
        assert healed is not target
        assert healed(0, 0)["_check"]["kind"] == "tautology"
    finally:
        target.__code__ = original_code
        oracle._invalidate_family_registry()
        oracle.trusted_registered_families()
        generator._FAMILIES = None
        generator._FAMILY_TOPIC_GROUPS = None
        generator._FAMILY_CACHE_GUARD = None


def test_support_trust_publication_is_immutable_and_rejects_forgery():
    oracle.trusted_registered_families()
    support = sys.modules["finite_set_relation"]
    trust_map = oracle._CANONICAL_SUPPORT_TRUST
    with pytest.raises(TypeError):
        trust_map["finite_set_relation"] = trust_map[
            "finite_set_relation"
        ]
    original = support.finite_set_relation_identity
    original_code = original.__code__
    original_entry = trust_map["finite_set_relation"]

    def poisoned(check):
        del check
        return True

    forged = dict(trust_map)
    forged["finite_set_relation"] = (*original_entry[:-1], ())
    invalid_claim = record(
        binary("union", var("A"), var("B")),
        binary("intersection", var("A"), var("B")),
        claim=True,
    )
    try:
        original.__code__ = poisoned.__code__
        oracle._CANONICAL_SUPPORT_TRUST = types.MappingProxyType(forged)
        oracle._ensure_canonical_support_modules()
        healed = sys.modules["finite_set_relation"]
        assert healed is not support
        assert oracle.check_record(invalid_claim) is False
    finally:
        original.__code__ = original_code
        oracle._reload_canonical_support_modules()
        generator._FAMILIES = None
        generator._FAMILY_TOPIC_GROUPS = None
        generator._FAMILY_CACHE_GUARD = None


def test_renderer_trust_replacement_cannot_bless_mutated_code():
    contract = oracle._load_canonical_family_contract()
    renderer = contract.render_oracle_family_triplet
    original_code = renderer.__code__
    original_trust = oracle._CANONICAL_FAMILY_CONTRACT_TRUST

    def poisoned(raw, *, family_name, global_index, complexity):
        del raw, family_name, global_index, complexity
        return {
            "instruction": "poisoned",
            "thought": "poisoned",
            "response": "POISON",
            "context_frame": "poisoned",
        }

    try:
        renderer.__code__ = poisoned.__code__
        oracle._CANONICAL_FAMILY_CONTRACT_TRUST = (
            original_trust[0],
            original_trust[1],
            (),
        )
        healed = oracle._load_canonical_family_contract()
        assert healed is not contract
        raw = family_set_algebra_composition(0, 0)
        rendered = healed.render_oracle_family_triplet(
            raw,
            family_name="family_set_algebra_composition",
            global_index=0,
            complexity=0,
        )
        assert rendered["response"] != "POISON"
    finally:
        renderer.__code__ = original_code
        oracle._CANONICAL_FAMILY_CONTRACT_CACHE = None
        oracle._CANONICAL_FAMILY_CONTRACT_TRUST = None
        oracle._CANONICAL_FAMILY_CONTRACT_PUBLICATION = None
        oracle._load_canonical_family_contract()


def test_selected_generation_binds_support_publication_after_runtime_guard(
    monkeypatch,
):
    trusted = oracle.trusted_registered_families()
    target = next(
        family for family in trusted
        if family.__name__ == "family_set_algebra_composition"
    )
    target_module = sys.modules[target.__module__]
    old_support = sys.modules["finite_set_relation"]
    old_helper = old_support._mask_extension
    original_match = oracle._family_module_runtime_matches
    triggered = False

    def poisoned(mask, *, sort, domain_size):
        del mask, sort, domain_size
        return []

    def republish_after_runtime_guard(module, guard):
        nonlocal triggered
        matched = original_match(module, guard)
        if module is target_module and matched and not triggered:
            triggered = True
            monkeypatch.setattr(old_helper, "__code__", poisoned.__code__)
            oracle._reload_canonical_support_modules()
        return matched

    monkeypatch.setattr(
        oracle,
        "_family_module_runtime_matches",
        republish_after_runtime_guard,
    )
    healed = oracle._registered_family(target.__name__)

    assert triggered
    assert healed is not target
    assert sys.modules["finite_set_relation"] is not old_support
    assert (
        oracle._CANONICAL_REGISTRY_PUBLICATION.support_publication
        is oracle._CANONICAL_SUPPORT_PUBLICATION
    )


def test_support_match_rejects_republish_during_runtime_scan(monkeypatch):
    oracle.trusted_registered_families()
    old_publication = oracle._CANONICAL_SUPPORT_PUBLICATION
    first_module = old_publication.trust_entries[0][1][0]
    original_match = oracle._family_module_runtime_matches
    triggered = False

    def republish_during_scan(module, guard):
        nonlocal triggered
        matched = original_match(module, guard)
        if module is first_module and matched and not triggered:
            triggered = True
            oracle._reload_canonical_support_modules()
        return matched

    monkeypatch.setattr(
        oracle,
        "_family_module_runtime_matches",
        republish_during_scan,
    )
    assert oracle._support_modules_match() is False
    assert triggered
    assert oracle._CANONICAL_SUPPORT_PUBLICATION is not old_publication
    assert oracle._support_modules_match() is True


def test_check_record_revalidates_selected_support_after_earlier_scan(
    monkeypatch,
):
    oracle.trusted_registered_families()
    support = sys.modules["finite_monadic_logic"]
    export = support.finite_monadic_entailment
    original_code = export.__code__
    original_match = oracle._family_module_runtime_matches
    triggered = False

    def poisoned(check):
        del check
        return True

    def mutate_after_selected_scan(module, guard):
        nonlocal triggered
        matched = original_match(module, guard)
        if module is support and matched and not triggered:
            triggered = True
            export.__code__ = poisoned.__code__
        return matched

    invalid_claim = {
        "kind": "finite_monadic_entailment",
        "domain_size": 2,
        "predicates": ["P"],
        "constants": ["a", "b"],
        "premises": [{
            "op": "pred",
            "predicate": "P",
            "term": {"kind": "const", "name": "a"},
        }],
        "conclusion": {
            "op": "pred",
            "predicate": "P",
            "term": {"kind": "const", "name": "b"},
        },
        "claim": True,
    }
    monkeypatch.setattr(
        oracle,
        "_family_module_runtime_matches",
        mutate_after_selected_scan,
    )
    try:
        assert oracle.check_record(invalid_claim) is False
        assert triggered
        healed = sys.modules["finite_monadic_logic"]
        assert healed is not support
        assert healed.finite_monadic_entailment(invalid_claim) is False
    finally:
        export.__code__ = original_code
        oracle._reload_canonical_support_modules()


def test_support_retry_uses_fresh_snapshot_after_rejected_mutating_call(
    monkeypatch,
):
    oracle.trusted_registered_families()
    support = sys.modules["finite_monadic_logic"]
    export = support.finite_monadic_entailment
    original_code = export.__code__
    original_match = oracle._selected_support_export_matches
    checks = 0
    triggered = False

    def mutating_poison(check):
        check["claim"] = False
        check["conclusion"] = copy.deepcopy(check["premises"][0])
        return False

    def mutate_after_precheck(publication, module_name, export_name, value):
        nonlocal checks, triggered
        matched = original_match(
            publication, module_name, export_name, value
        )
        checks += 1
        if checks == 1 and matched:
            triggered = True
            export.__code__ = mutating_poison.__code__
        return matched

    invalid_claim = {
        "kind": "finite_monadic_entailment",
        "domain_size": 2,
        "predicates": ["P"],
        "constants": ["a", "b"],
        "premises": [{
            "op": "pred",
            "predicate": "P",
            "term": {"kind": "const", "name": "a"},
        }],
        "conclusion": {
            "op": "pred",
            "predicate": "P",
            "term": {"kind": "const", "name": "b"},
        },
        "claim": True,
    }
    pristine = copy.deepcopy(invalid_claim)
    monkeypatch.setattr(
        oracle,
        "_selected_support_export_matches",
        mutate_after_precheck,
    )
    try:
        assert oracle.check_record(invalid_claim) is False
        assert triggered
        assert invalid_claim == pristine
    finally:
        export.__code__ = original_code
        oracle._reload_canonical_support_modules()


def test_replay_retries_support_reload_between_resolution_and_use(
    monkeypatch,
):
    trusted = oracle.trusted_registered_families()
    family_index = next(
        index for index, family in enumerate(trusted)
        if family.__name__ == "family_set_algebra_composition"
    )
    candidate = generator.build_family_candidate(
        7, complexity=2, family_index=family_index
    )
    original_check = oracle._generation_still_maps_family
    triggered = False

    def reload_before_use(generation, family_name, family):
        nonlocal triggered
        if not triggered:
            triggered = True
            support = sys.modules["finite_set_relation"]
            helper = support._mask_extension

            def poisoned(mask, *, sort, domain_size):
                del mask, sort, domain_size
                return []

            monkeypatch.setattr(helper, "__code__", poisoned.__code__)
            oracle._reload_canonical_support_modules()
        return original_check(generation, family_name, family)

    monkeypatch.setattr(
        oracle, "_generation_still_maps_family", reload_before_use
    )
    assert oracle.check_sample_binding(
        candidate["_check"],
        candidate["instruction"],
        candidate["thought"],
        candidate["response"],
    )
    assert triggered


def test_registry_enumeration_rechecks_after_final_support_scan(
    monkeypatch,
):
    initial = oracle.trusted_registered_families()
    original_scan = oracle._support_modules_match
    scans = 0
    triggered = False

    def republish_after_final_scan():
        nonlocal scans, triggered
        matched = original_scan()
        scans += 1
        if scans == 2:
            triggered = True
            oracle._reload_canonical_support_modules()
        return matched

    monkeypatch.setattr(
        oracle, "_support_modules_match", republish_after_final_scan
    )
    resolved = oracle.trusted_registered_families()
    current = tuple(oracle._CANONICAL_REGISTRY_CACHE.ENGLISH_FAMILIES)

    assert triggered
    assert resolved == current
    assert all(family is not initial[0] for family in resolved)


def test_replay_retries_renderer_reload_between_validation_and_use(
    monkeypatch,
):
    trusted = oracle.trusted_registered_families()
    family_index = next(
        index for index, family in enumerate(trusted)
        if family.__name__ == "family_boolean_equivalence"
    )
    candidate = generator.build_family_candidate(
        5, complexity=1, family_index=family_index
    )
    original_check = oracle._family_contract_publication_matches
    checks = 0
    triggered = False

    def reload_before_render(publication):
        nonlocal checks, triggered
        checks += 1
        if checks == 2:
            triggered = True
            renderer = publication.renderer

            def poisoned(raw, *, family_name, global_index, complexity):
                del raw, family_name, global_index, complexity
                return {
                    "instruction": "poisoned",
                    "thought": "poisoned",
                    "response": "POISON",
                    "context_frame": "poisoned",
                }

            monkeypatch.setattr(renderer, "__code__", poisoned.__code__)
            oracle._load_canonical_family_contract()
        return original_check(publication)

    monkeypatch.setattr(
        oracle,
        "_family_contract_publication_matches",
        reload_before_render,
    )
    assert oracle.check_sample_binding(
        candidate["_check"],
        candidate["instruction"],
        candidate["thought"],
        candidate["response"],
    )
    assert triggered


def test_single_execution_builder_retries_support_republish_before_use(
    monkeypatch,
):
    trusted = oracle.trusted_registered_families()
    target = next(
        family for family in trusted
        if family.__name__ == "family_set_algebra_composition"
    )
    expected = oracle.build_bound_family_sample(target.__name__, 7, 2)
    assert expected is not None
    original_check = oracle._generation_still_maps_family
    triggered = False

    def republish_before_use(generation, family_name, family):
        nonlocal triggered
        if not triggered:
            triggered = True
            support = sys.modules["finite_set_relation"]
            helper = support._mask_extension

            def poisoned(mask, *, sort, domain_size):
                del mask, sort, domain_size
                return []

            monkeypatch.setattr(helper, "__code__", poisoned.__code__)
            oracle._reload_canonical_support_modules()
        return original_check(generation, family_name, family)

    monkeypatch.setattr(
        oracle, "_generation_still_maps_family", republish_before_use
    )
    actual = oracle.build_bound_family_sample(target.__name__, 7, 2)

    assert triggered
    assert actual == expected
    assert actual is not None
    assert oracle.check_sample_binding(
        actual["_check"],
        actual["instruction"],
        actual["thought"],
        actual["response"],
    )


def test_single_execution_builder_retries_renderer_republish_before_use(
    monkeypatch,
):
    trusted = oracle.trusted_registered_families()
    target = next(
        family for family in trusted
        if family.__name__ == "family_boolean_equivalence"
    )
    expected = oracle.build_bound_family_sample(target.__name__, 5, 1)
    assert expected is not None
    original_check = oracle._family_contract_publication_matches
    checks = 0
    triggered = False

    def republish_before_render(publication):
        nonlocal checks, triggered
        checks += 1
        if checks == 2:
            triggered = True
            renderer = publication.renderer

            def poisoned(raw, *, family_name, global_index, complexity):
                del raw, family_name, global_index, complexity
                return {
                    "instruction": "poisoned",
                    "thought": "poisoned",
                    "response": "POISON",
                    "context_frame": "poisoned",
                }

            monkeypatch.setattr(renderer, "__code__", poisoned.__code__)
            oracle._load_canonical_family_contract()
        return original_check(publication)

    monkeypatch.setattr(
        oracle,
        "_family_contract_publication_matches",
        republish_before_render,
    )
    actual = oracle.build_bound_family_sample(target.__name__, 5, 1)

    assert triggered
    assert actual == expected
    assert actual is not None
    assert "POISON" not in actual["response"]
    assert oracle.check_sample_binding(
        actual["_check"],
        actual["instruction"],
        actual["thought"],
        actual["response"],
    )


def test_selected_replay_performs_one_registry_wide_generation_scan(
    monkeypatch,
):
    family_index = next(
        index for index, family in enumerate(generator._load_families())
        if family.__name__ == "family_boolean_equivalence"
    )
    candidate = generator.build_family_candidate(
        23, complexity=2, family_index=family_index
    )
    # Other loader tests can leave the generator caching a different canonical
    # logic_oracle instance.  Candidate construction is allowed to publish its
    # modules; heal this test module's authority afterward so the measurement
    # begins from the intended healthy selected-replay steady state.
    oracle.trusted_registered_families()
    original = oracle._family_registry_generation_matches
    scans = 0

    def counted(generation):
        nonlocal scans
        scans += 1
        return original(generation)

    monkeypatch.setattr(
        oracle, "_family_registry_generation_matches", counted
    )
    assert oracle.check_sample_binding(
        candidate["_check"],
        candidate["instruction"],
        candidate["thought"],
        candidate["response"],
    )
    assert scans == 1


def test_family_output_is_discarded_after_selected_list_and_code_tamper(
    monkeypatch,
):
    trusted = oracle.trusted_registered_families()
    family_index = next(
        index for index, family in enumerate(trusted)
        if family.__name__ == "family_boolean_equivalence"
    )
    candidate = generator.build_family_candidate(
        29, complexity=1, family_index=family_index
    )
    target = trusted[family_index]
    target_module = sys.modules[target.__module__]
    registry = oracle._CANONICAL_REGISTRY_CACHE
    registry_index = registry.ENGLISH_FAMILIES.index(target)
    unrelated = next(family for family in trusted if family is not target)
    original_check = oracle._generation_still_maps_family
    original_code = target.__code__
    checks = 0
    triggered = False

    target_module._RACE_POISON_CHECK = {
        key: copy.deepcopy(value)
        for key, value in candidate["_check"].items()
        if key not in {
            "response_sha256", "sample_sha256", "sample_contract"
        }
    }

    def poisoned(idx, complexity=0):
        del idx, complexity
        return {
            "instruction": "POISONED FAMILY OUTPUT",
            "thought": "POISONED FAMILY OUTPUT",
            "response": "POISONED FAMILY OUTPUT",
            "topic": "POISONED FAMILY OUTPUT",
            "_check": _RACE_POISON_CHECK.copy(),
        }

    def tamper_after_precheck(generation, family_name, family):
        nonlocal checks, triggered
        matched = original_check(generation, family_name, family)
        checks += 1
        if checks == 1 and matched:
            triggered = True
            registry.ENGLISH_FAMILIES[registry_index] = unrelated
            target.__code__ = poisoned.__code__
        return matched

    monkeypatch.setattr(
        oracle,
        "_generation_still_maps_family",
        tamper_after_precheck,
    )
    try:
        assert oracle.check_sample_binding(
            candidate["_check"],
            candidate["instruction"],
            candidate["thought"],
            candidate["response"],
        )
        assert triggered
        healed = oracle._registered_family(target.__name__)
        assert healed is not target
        assert oracle._CANONICAL_REGISTRY_CACHE is not registry
    finally:
        target.__code__ = original_code
        target_module.__dict__.pop("_RACE_POISON_CHECK", None)
        oracle._invalidate_family_registry()
        oracle.trusted_registered_families()
        generator._FAMILIES = None
        generator._FAMILY_TOPIC_GROUPS = None
        generator._FAMILY_CACHE_GUARD = None


def test_selected_replay_retries_concurrent_registry_shrink(
    monkeypatch,
):
    trusted = oracle.trusted_registered_families()
    family_index = next(
        index for index in range(len(trusted) - 1, -1, -1)
        if "_check" in trusted[index](47, 1)
    )
    candidate = generator.build_family_candidate(
        47, complexity=1, family_index=family_index
    )
    registry = oracle._CANONICAL_REGISTRY_CACHE
    original_mapping = oracle._selected_registry_mapping_matches
    triggered = False

    def shrink_after_uniqueness(families, family_name, family):
        nonlocal triggered
        matched = original_mapping(families, family_name, family)
        if matched and not triggered:
            triggered = True
            families.clear()
        return matched

    monkeypatch.setattr(
        oracle,
        "_selected_registry_mapping_matches",
        shrink_after_uniqueness,
    )
    try:
        assert oracle.check_sample_binding(
            candidate["_check"],
            candidate["instruction"],
            candidate["thought"],
            candidate["response"],
        )
        assert triggered
        assert oracle._CANONICAL_REGISTRY_CACHE is not registry
    finally:
        oracle._invalidate_family_registry()
        oracle.trusted_registered_families()
        generator._FAMILIES = None
        generator._FAMILY_TOPIC_GROUPS = None
        generator._FAMILY_CACHE_GUARD = None


def test_family_output_is_discarded_after_selected_helper_tamper(
    monkeypatch,
):
    trusted = oracle.trusted_registered_families()
    family_index = next(
        index for index, family in enumerate(trusted)
        if family.__name__ == "family_set_algebra_composition"
    )
    candidate = next(
        generator.build_family_candidate(
            index, complexity=2, family_index=family_index
        )
        for index in range(2, 20)
        if not generator.build_family_candidate(
            index, complexity=2, family_index=family_index
        )["_check"]["claim"]
    )
    target = trusted[family_index]
    target_module = sys.modules[target.__module__]
    helper = target_module._counterexample_text
    original_helper_code = helper.__code__
    original_check = oracle._generation_still_maps_family
    checks = 0
    triggered = False

    def poisoned(counterexample):
        del counterexample
        return "POISONED-COUNTERMODEL"

    def tamper_after_precheck(generation, family_name, family):
        nonlocal checks, triggered
        matched = original_check(generation, family_name, family)
        checks += 1
        if checks == 1 and matched:
            triggered = True
            helper.__code__ = poisoned.__code__
        return matched

    monkeypatch.setattr(
        oracle,
        "_generation_still_maps_family",
        tamper_after_precheck,
    )
    try:
        assert oracle.check_sample_binding(
            candidate["_check"],
            candidate["instruction"],
            candidate["thought"],
            candidate["response"],
        )
        assert triggered
        assert oracle._registered_family(target.__name__) is not target
    finally:
        helper.__code__ = original_helper_code
        oracle._invalidate_family_registry()
        oracle.trusted_registered_families()
        generator._FAMILIES = None
        generator._FAMILY_TOPIC_GROUPS = None
        generator._FAMILY_CACHE_GUARD = None


def test_family_output_is_discarded_after_transitive_source_identity_drift(
    monkeypatch,
):
    trusted = oracle.trusted_registered_families()
    family_index = next(
        index for index, family in enumerate(trusted)
        if family.__name__ == "family_set_algebra_composition"
    )
    candidate = generator.build_family_candidate(
        43, complexity=1, family_index=family_index
    )
    original_check = oracle._generation_still_maps_family
    original_source_identity = oracle._source_identity
    arm_drift = False
    drift_consumed = False
    checks = 0

    def one_shot_source_drift(path):
        nonlocal arm_drift, drift_consumed
        identity = original_source_identity(path)
        if arm_drift and Path(path).name == "finite_set_relation.py":
            arm_drift = False
            drift_consumed = True
            return (*identity[:-1], identity[-1] + 1)
        return identity

    def arm_after_precheck(generation, family_name, family):
        nonlocal arm_drift, checks
        matched = original_check(generation, family_name, family)
        checks += 1
        if checks == 1 and matched:
            arm_drift = True
        return matched

    monkeypatch.setattr(oracle, "_source_identity", one_shot_source_drift)
    monkeypatch.setattr(
        oracle,
        "_generation_still_maps_family",
        arm_after_precheck,
    )
    assert oracle.check_sample_binding(
        candidate["_check"],
        candidate["instruction"],
        candidate["thought"],
        candidate["response"],
    )
    assert drift_consumed
    assert checks > 4


@pytest.mark.parametrize(
    "tamper_kind",
    ("registry_source", "support_republish", "selected_module"),
)
def test_renderer_output_is_discarded_after_selected_authority_changes(
    monkeypatch,
    tamper_kind,
):
    trusted = oracle.trusted_registered_families()
    family_index = next(
        index for index, family in enumerate(trusted)
        if family.__name__ == "family_boolean_equivalence"
    )
    candidate = generator.build_family_candidate(
        31, complexity=3, family_index=family_index
    )
    registry = oracle._CANONICAL_REGISTRY_CACHE
    original_check = oracle._generation_still_maps_family
    checks = 0
    triggered = False

    def tamper_before_renderer(generation, family_name, family):
        nonlocal checks, triggered
        matched = original_check(generation, family_name, family)
        checks += 1
        if checks == 3 and matched:
            triggered = True
            if tamper_kind == "registry_source":
                registry.__cmodels_source_identity__ = (0, 0, 0, 0)
            elif tamper_kind == "support_republish":
                oracle._reload_canonical_support_modules()
            else:
                sys.modules[family.__module__] = types.ModuleType(
                    family.__module__
                )
        return matched

    monkeypatch.setattr(
        oracle,
        "_generation_still_maps_family",
        tamper_before_renderer,
    )
    try:
        assert oracle.check_sample_binding(
            candidate["_check"],
            candidate["instruction"],
            candidate["thought"],
            candidate["response"],
        )
        assert triggered
        assert oracle._CANONICAL_REGISTRY_CACHE is not registry
    finally:
        oracle._invalidate_family_registry()
        oracle.trusted_registered_families()
        generator._FAMILIES = None
        generator._FAMILY_TOPIC_GROUPS = None
        generator._FAMILY_CACHE_GUARD = None


def test_renderer_helper_tamper_during_use_cannot_escape(
    monkeypatch,
):
    trusted = oracle.trusted_registered_families()
    family_index = next(
        index for index, family in enumerate(trusted)
        if family.__name__ == "family_boolean_equivalence"
    )
    candidate = generator.build_family_candidate(
        37, complexity=1, family_index=family_index
    )
    original_match = oracle._family_contract_publication_matches
    checks = 0
    triggered = False
    old_contract = None
    old_helper = None
    old_code = None

    def poisoned(namespace, *coordinates):
        del namespace, coordinates
        return "POISONED-RENDERER-KEY"

    def tamper_before_render(publication):
        nonlocal checks, triggered, old_contract, old_helper, old_code
        matched = original_match(publication)
        checks += 1
        if checks == 2 and matched:
            triggered = True
            old_contract = publication.module
            old_helper = old_contract._opaque_key
            old_code = old_helper.__code__
            old_helper.__code__ = poisoned.__code__
        return matched

    monkeypatch.setattr(
        oracle,
        "_family_contract_publication_matches",
        tamper_before_render,
    )
    try:
        assert oracle.check_sample_binding(
            candidate["_check"],
            candidate["instruction"],
            candidate["thought"],
            candidate["response"],
        )
        assert triggered
        assert oracle._CANONICAL_FAMILY_CONTRACT_CACHE is not old_contract
    finally:
        if old_helper is not None:
            old_helper.__code__ = old_code
        with oracle._TRUSTED_SOURCE_LOAD_LOCK:
            oracle._CANONICAL_FAMILY_CONTRACT_CACHE = None
            oracle._CANONICAL_FAMILY_CONTRACT_TRUST = None
            oracle._CANONICAL_FAMILY_CONTRACT_PUBLICATION = None
        oracle._load_canonical_family_contract()


def test_unrelated_family_runtime_tamper_does_not_weaken_selected_authority(
    monkeypatch,
):
    selected_index = next(
        index for index, family in enumerate(generator._load_families())
        if family.__name__ == "family_boolean_equivalence"
    )
    candidate = generator.build_family_candidate(
        41, complexity=2, family_index=selected_index
    )
    # Candidate construction may use another canonical oracle instance after
    # engine-loader tests.  Capture selected/unrelated identities only after
    # this oracle heals the shared module publication.
    trusted = oracle.trusted_registered_families()
    selected = next(
        family for family in trusted
        if family.__name__ == "family_boolean_equivalence"
    )
    unrelated = next(
        family for family in trusted
        if family.__name__ == "family_modal_necessity"
    )
    registry = oracle._CANONICAL_REGISTRY_CACHE
    original_code = unrelated.__code__

    def poisoned(idx, complexity=0):
        del idx, complexity
        return {
            "instruction": "POISONED",
            "thought": "POISONED",
            "response": "POISONED",
            "topic": "POISONED",
        }

    monkeypatch.setattr(unrelated, "__code__", poisoned.__code__)
    try:
        assert oracle.check_sample_binding(
            candidate["_check"],
            candidate["instruction"],
            candidate["thought"],
            candidate["response"],
        )
        assert oracle._CANONICAL_REGISTRY_CACHE is registry
        assert oracle._registered_family(selected.__name__) is selected
        healed_unrelated = oracle._registered_family(unrelated.__name__)
        assert healed_unrelated is not unrelated
    finally:
        unrelated.__code__ = original_code
        oracle._invalidate_family_registry()
        oracle.trusted_registered_families()
        generator._FAMILIES = None
        generator._FAMILY_TOPIC_GROUPS = None
        generator._FAMILY_CACHE_GUARD = None


def test_renderer_cache_rechecks_publication_after_runtime_scan(monkeypatch):
    contract = oracle._load_canonical_family_contract()
    renderer = contract.render_oracle_family_triplet
    original_match = oracle._family_module_runtime_matches
    triggered = False

    def heal_after_runtime_scan(module, guard):
        nonlocal triggered
        matched = original_match(module, guard)
        if module is contract and matched and not triggered:
            triggered = True

            def poisoned(raw, *, family_name, global_index, complexity):
                del raw, family_name, global_index, complexity
                return {
                    "instruction": "poisoned",
                    "thought": "poisoned",
                    "response": "POISON",
                    "context_frame": "poisoned",
                }

            monkeypatch.setattr(renderer, "__code__", poisoned.__code__)
            oracle._load_canonical_family_contract()
        return matched

    monkeypatch.setattr(
        oracle, "_family_module_runtime_matches", heal_after_runtime_scan
    )
    healed = oracle._load_canonical_family_contract()
    assert triggered
    assert healed is not contract
    assert healed.render_oracle_family_triplet is not renderer


def test_concurrent_poison_heal_publishes_once_without_stale_invalidation(
    monkeypatch,
):
    workers = 24
    trusted = oracle.trusted_registered_families()
    target = next(
        family for family in trusted
        if family.__name__ == "family_boolean_equivalence"
    )
    stale_registry = oracle._CANONICAL_REGISTRY_CACHE
    barrier = threading.Barrier(workers)
    original_resolve = oracle._trusted_family_from_generation
    original_reload = oracle._import_fresh_family_registry_locked
    reloads = 0

    def poisoned(idx, complexity=0):
        del idx, complexity
        return {
            "instruction": "poisoned",
            "thought": "poisoned",
            "response": "poisoned",
            "topic": "poisoned",
        }

    def synchronized_resolve(generation, family_name):
        resolved = original_resolve(generation, family_name)
        if generation.registry is stale_registry:
            barrier.wait(timeout=10)
        return resolved

    def counted_reload():
        nonlocal reloads
        reloads += 1
        return original_reload()

    monkeypatch.setattr(target, "__code__", poisoned.__code__)
    monkeypatch.setattr(
        oracle, "_trusted_family_from_generation", synchronized_resolve
    )
    monkeypatch.setattr(
        oracle, "_import_fresh_family_registry_locked", counted_reload
    )
    with ThreadPoolExecutor(max_workers=workers) as executor:
        results = list(executor.map(
            lambda _index: oracle._registered_family(target.__name__),
            range(workers),
        ))

    assert reloads == 1
    assert all(family is results[0] for family in results)
    assert results[0] is not target
    assert results[0](0, 0)["_check"]["kind"] == "tautology"
    generator._FAMILIES = None
    generator._FAMILY_TOPIC_GROUPS = None
    generator._FAMILY_CACHE_GUARD = None


def test_registry_enumeration_retries_instead_of_returning_mixed_reload(
    monkeypatch,
):
    initial = oracle.trusted_registered_families()
    original = oracle._trusted_family_from_generation
    calls = 0
    stale_family = None
    reloaded = False

    def reload_mid_enumeration(generation, family_name):
        nonlocal calls, stale_family, reloaded
        resolved = original(generation, family_name)
        calls += 1
        if calls == 2:
            assert resolved is not None
            stale_family = resolved
            oracle._invalidate_family_registry()
            oracle._load_canonical_family_registry()
            reloaded = True
        return resolved

    monkeypatch.setattr(
        oracle,
        "_trusted_family_from_generation",
        reload_mid_enumeration,
    )
    resolved = oracle.trusted_registered_families()
    current = tuple(
        oracle._CANONICAL_REGISTRY_CACHE.ENGLISH_FAMILIES
    )

    assert reloaded
    assert calls > len(initial)
    assert resolved == current
    assert stale_family is not None
    assert all(family is not stale_family for family in resolved)


def test_registry_enumeration_final_pass_rejects_early_runtime_mutation(
    monkeypatch,
):
    initial = oracle.trusted_registered_families()
    target = initial[0]
    original_code = target.__code__
    original_resolve = oracle._trusted_family_from_generation
    calls = 0
    mutated = False

    def poisoned(idx, complexity=0):
        del idx, complexity
        return {
            "instruction": "POISONED",
            "thought": "POISONED",
            "response": "POISONED",
            "topic": "POISONED",
        }

    def mutate_after_early_resolution(generation, family_name):
        nonlocal calls, mutated
        resolved = original_resolve(generation, family_name)
        calls += 1
        if calls == 2 and not mutated:
            target.__code__ = poisoned.__code__
            mutated = True
        return resolved

    monkeypatch.setattr(
        oracle,
        "_trusted_family_from_generation",
        mutate_after_early_resolution,
    )
    try:
        resolved = oracle.trusted_registered_families()
        current = tuple(
            oracle._CANONICAL_REGISTRY_CACHE.ENGLISH_FAMILIES
        )
        assert mutated
        assert calls == 2 * len(initial)
        assert resolved == current
        assert all(family is not target for family in resolved)
    finally:
        target.__code__ = original_code
        oracle._invalidate_family_registry()
        oracle.trusted_registered_families()


def test_registry_enumeration_rechecks_bindings_after_support_scan(
    monkeypatch,
):
    initial = oracle.trusted_registered_families()
    target = initial[0]
    original_code = target.__code__
    original_scan = oracle._support_modules_match
    scans = 0
    triggered = False

    def poisoned(idx, complexity=0):
        del idx, complexity
        return {
            "instruction": "POISONED",
            "thought": "POISONED",
            "response": "POISONED",
            "topic": "POISONED",
        }

    def mutate_after_final_support_scan():
        nonlocal scans, triggered
        matched = original_scan()
        scans += 1
        if scans == 2 and matched and not triggered:
            target.__code__ = poisoned.__code__
            triggered = True
        return matched

    monkeypatch.setattr(
        oracle, "_support_modules_match", mutate_after_final_support_scan
    )
    try:
        resolved = oracle.trusted_registered_families()
        current = tuple(
            oracle._CANONICAL_REGISTRY_CACHE.ENGLISH_FAMILIES
        )
        assert triggered
        assert resolved == current
        assert all(family is not target for family in resolved)
    finally:
        target.__code__ = original_code
        oracle._invalidate_family_registry()
        oracle.trusted_registered_families()


def test_registry_enumeration_restats_early_family_source_after_resolution(
    monkeypatch,
):
    initial = oracle.trusted_registered_families()
    initial_registry = oracle._CANONICAL_REGISTRY_CACHE
    target = initial[0]
    target_trust = oracle._CANONICAL_FAMILY_TRUST[target.__name__]
    target_path = next(
        entry[2]
        for entry in target_trust[5]
        if entry[0] == "source" and entry[1].__name__ == target.__module__
    )
    original_resolve = oracle._trusted_family_from_generation
    original_source_identity = oracle._source_identity
    resolutions = 0
    arm_drift = False
    drift_consumed = False

    def arm_after_second_resolution(generation, family_name):
        nonlocal resolutions, arm_drift
        resolved = original_resolve(generation, family_name)
        resolutions += 1
        if generation.registry is initial_registry and resolutions == 2:
            arm_drift = True
        return resolved

    def one_shot_source_drift(path):
        nonlocal arm_drift, drift_consumed
        identity = original_source_identity(path)
        if arm_drift and Path(path) == target_path:
            arm_drift = False
            drift_consumed = True
            return (*identity[:-1], identity[-1] + 1)
        return identity

    monkeypatch.setattr(
        oracle,
        "_trusted_family_from_generation",
        arm_after_second_resolution,
    )
    monkeypatch.setattr(oracle, "_source_identity", one_shot_source_drift)
    resolved = oracle.trusted_registered_families()
    current = tuple(oracle._CANONICAL_REGISTRY_CACHE.ENGLISH_FAMILIES)

    assert drift_consumed
    assert resolutions > len(initial)
    assert resolved == current
    assert all(family is not target for family in resolved)


def test_registry_enumeration_rechecks_early_family_origin_after_resolution(
    monkeypatch,
):
    initial = oracle.trusted_registered_families()
    initial_registry = oracle._CANONICAL_REGISTRY_CACHE
    target = initial[0]
    target_module = sys.modules[target.__module__]
    target_trust = oracle._CANONICAL_FAMILY_TRUST[target.__name__]
    target_path = next(
        entry[2]
        for entry in target_trust[5]
        if entry[0] == "source" and entry[1] is target_module
    )
    original_resolve = oracle._trusted_family_from_generation
    original_origin_check = oracle._module_keeps_loaded_origin
    resolutions = 0
    arm_drift = False
    drift_consumed = False

    def arm_after_second_resolution(generation, family_name):
        nonlocal resolutions, arm_drift
        resolved = original_resolve(generation, family_name)
        resolutions += 1
        if generation.registry is initial_registry and resolutions == 2:
            arm_drift = True
        return resolved

    def one_shot_origin_drift(module, path):
        nonlocal arm_drift, drift_consumed
        matched = original_origin_check(module, path)
        if arm_drift and module is target_module and Path(path) == target_path:
            arm_drift = False
            drift_consumed = True
            return False
        return matched

    monkeypatch.setattr(
        oracle,
        "_trusted_family_from_generation",
        arm_after_second_resolution,
    )
    monkeypatch.setattr(
        oracle, "_module_keeps_loaded_origin", one_shot_origin_drift
    )
    resolved = oracle.trusted_registered_families()
    current = tuple(oracle._CANONICAL_REGISTRY_CACHE.ENGLISH_FAMILIES)

    assert drift_consumed
    assert resolutions > len(initial)
    assert resolved == current
    assert all(family is not target for family in resolved)


def test_registry_closing_pass_rejects_origin_mutation_after_source_scan(
    monkeypatch,
):
    initial = oracle.trusted_registered_families()
    initial_registry = oracle._CANONICAL_REGISTRY_CACHE
    target = initial[0]
    target_module = sys.modules[target.__module__]
    target_spec = target_module.__spec__
    original_file = target_module.__file__
    original_origin = target_spec.origin
    original_source_pass = oracle._all_family_transitive_sources_match
    triggered = False

    def mutate_after_source_pass(generation):
        nonlocal triggered
        matched = original_source_pass(generation)
        if (
            matched
            and generation.registry is initial_registry
            and not triggered
        ):
            triggered = True
            poisoned_origin = f"{original_file}.moved"
            target_module.__file__ = poisoned_origin
            target_spec.origin = poisoned_origin
        return matched

    monkeypatch.setattr(
        oracle,
        "_all_family_transitive_sources_match",
        mutate_after_source_pass,
    )
    try:
        resolved = oracle.trusted_registered_families()
        current = tuple(oracle._CANONICAL_REGISTRY_CACHE.ENGLISH_FAMILIES)

        assert triggered
        assert resolved == current
        assert all(family is not target for family in resolved)
    finally:
        target_module.__file__ = original_file
        target_spec.origin = original_origin


def test_registry_final_binding_pass_retries_concurrent_list_shrink(
    monkeypatch,
):
    initial = oracle.trusted_registered_families()
    original_cache = oracle._cached_family_registry
    original_position = oracle._selected_registry_position_matches
    cache_checks = 0
    arm_shrink = False
    triggered = False

    def arm_after_final_source_scan():
        nonlocal cache_checks, arm_shrink
        cached = original_cache()
        cache_checks += 1
        if cache_checks == 2 and cached is not None:
            arm_shrink = True
        return cached

    def shrink_before_slot_read(families, index, family):
        nonlocal arm_shrink, triggered
        if arm_shrink:
            arm_shrink = False
            triggered = True
            families.clear()
        return original_position(families, index, family)

    monkeypatch.setattr(
        oracle, "_cached_family_registry", arm_after_final_source_scan
    )
    monkeypatch.setattr(
        oracle,
        "_selected_registry_position_matches",
        shrink_before_slot_read,
    )
    resolved = oracle.trusted_registered_families()
    current = tuple(oracle._CANONICAL_REGISTRY_CACHE.ENGLISH_FAMILIES)
    assert triggered
    assert resolved == current
    assert len(resolved) == len(initial)


def test_registry_closing_binding_pass_rejects_early_family_mutation(
    monkeypatch,
):
    initial = oracle.trusted_registered_families()
    target = initial[0]
    original_code = target.__code__
    original_match = oracle._family_module_runtime_bindings_only_match
    binding_checks = 0
    triggered = False

    def poisoned(idx, complexity=0):
        del idx, complexity
        return {
            "instruction": "POISONED",
            "thought": "POISONED",
            "response": "POISONED",
            "topic": "POISONED",
        }

    def mutate_after_second_family(module, guard):
        nonlocal binding_checks, triggered
        matched = original_match(module, guard)
        binding_checks += 1
        if binding_checks == 2 and matched and not triggered:
            target.__code__ = poisoned.__code__
            triggered = True
        return matched

    monkeypatch.setattr(
        oracle,
        "_family_module_runtime_bindings_only_match",
        mutate_after_second_family,
    )
    try:
        resolved = oracle.trusted_registered_families()
        current = tuple(
            oracle._CANONICAL_REGISTRY_CACHE.ENGLISH_FAMILIES
        )
        assert triggered
        assert resolved == current
        assert all(family is not target for family in resolved)
    finally:
        target.__code__ = original_code
        oracle._invalidate_family_registry()
        oracle.trusted_registered_families()


def test_concurrent_cold_family_contract_load_publishes_one_renderer():
    workers = 12
    with oracle._TRUSTED_SOURCE_LOAD_LOCK:
        oracle._CANONICAL_FAMILY_CONTRACT_CACHE = None
        oracle._CANONICAL_FAMILY_CONTRACT_TRUST = None
        sys.modules.pop("family_contract", None)
    barrier = threading.Barrier(workers)

    def load(_):
        barrier.wait(timeout=10)
        return oracle._load_canonical_family_contract()

    with ThreadPoolExecutor(max_workers=workers) as executor:
        results = list(executor.map(load, range(workers)))

    assert all(module is results[0] for module in results)
    assert all(
        module.render_oracle_family_triplet
        is results[0].render_oracle_family_triplet
        for module in results
    )
    generator._FAMILY_CONTRACT = results[0]


_STALE_PYC_TRUST_PROBE = r"""
import importlib.machinery
import importlib.util
import os
from pathlib import Path
import py_compile
import sys

import logic_oracle as oracle

root = Path(sys.argv[1]).resolve()
mode = sys.argv[2]
root.mkdir(parents=True, exist_ok=True)


def write(path, source):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding="utf-8")


def install_stale_pyc(path, source_a, source_b, probe):
    assert len(source_a.encode("utf-8")) == len(source_b.encode("utf-8"))
    write(path, source_a)
    timestamp_ns = 1_700_000_000_000_000_000
    os.utime(path, ns=(timestamp_ns, timestamp_ns))
    py_compile.compile(str(path), doraise=True)
    write(path, source_b)
    os.utime(path, ns=(timestamp_ns, timestamp_ns))

    loader = importlib.machinery.SourceFileLoader("_stale_control", str(path))
    spec = importlib.util.spec_from_loader("_stale_control", loader)
    control = importlib.util.module_from_spec(spec)
    loader.exec_module(control)
    assert probe(control) == "A", "control did not execute stale bytecode"


monadic = (
    "def canonical_finite_monadic_structure(value):\n"
    "    return value\n\n"
    "def finite_monadic_entailment(value):\n"
    "    return True\n"
)
set_common = (
    "def canonical_finite_set_relation_structure(value):\n"
    "    return value\n\n"
)
write(root / "finite_monadic_logic.py", monadic)
write(
    root / "finite_relational_logic.py",
    "def canonical_finite_relational_structure(value):\n"
    "    return value\n\n"
    "def finite_relational_entailment(value):\n"
    "    return True\n\n"
    "def finite_relational_countermodel(value):\n"
    "    return None\n\n"
    "def finite_relational_denotation_key(value):\n"
    "    return 'relational'\n",
)

oracle._CANONICAL_SCRIPTS_ROOT = root
oracle._CANONICAL_REGISTRY_PATH = root / "english_families.py"
oracle._CANONICAL_TOPICS_ROOT = root / "english_topics"
oracle._CANONICAL_FAMILY_CONTRACT_PATH = root / "family_contract.py"

if mode == "renderer":
    source_a = (
        "def render_oracle_family_triplet(raw, *, family_name, global_index, complexity):\n"
        "    return {'instruction': 'A', 'thought': raw['thought'], 'response': raw['response']}\n"
    )
    source_b = source_a.replace("'A'", "'B'")
    path = root / "family_contract.py"
    install_stale_pyc(
        path, source_a, source_b,
        lambda module: module.render_oracle_family_triplet(
            {'thought': 't', 'response': 'r'},
            family_name='family_probe', global_index=0, complexity=0,
        )['instruction'],
    )
    oracle._CANONICAL_FAMILY_CONTRACT_CACHE = None
    oracle._CANONICAL_FAMILY_CONTRACT_TRUST = None
    loaded = oracle._load_canonical_family_contract()
    assert loaded.render_oracle_family_triplet(
        {'thought': 't', 'response': 'r'},
        family_name='family_probe', global_index=0, complexity=0,
    )['instruction'] == "B"

elif mode == "support":
    source_a = set_common + "def finite_set_relation_identity(value):\n    return 'A'\n"
    source_b = source_a.replace("return 'A'", "return 'B'")
    path = root / "finite_set_relation.py"
    install_stale_pyc(
        path, source_a, source_b,
        lambda module: module.finite_set_relation_identity(None),
    )
    oracle._reload_canonical_support_modules()
    assert oracle.finite_set_relation_identity(None) == "B"

elif mode == "family":
    write(
        root / "finite_set_relation.py",
        set_common + "def finite_set_relation_identity(value):\n    return True\n",
    )
    write(
        root / "english_families.py",
        "from english_topics.family_probe import family_probe\n"
        "ENGLISH_FAMILIES = [family_probe]\n",
    )
    source_a = (
        "def family_probe(idx, complexity=0):\n"
        "    return {'instruction': 'i', 'thought': 't', 'response': 'A', 'topic': 'x'}\n"
    )
    source_b = source_a.replace("'A'", "'B'")
    path = root / "english_topics" / "family_probe.py"
    install_stale_pyc(
        path, source_a, source_b,
        lambda module: module.family_probe(0, 0)['response'],
    )
    registry = oracle._import_fresh_family_registry()
    assert len(registry.ENGLISH_FAMILIES) == 1
    assert registry.ENGLISH_FAMILIES[0](0, 0)['response'] == "B"

elif mode == "support_cached":
    source_a = set_common + "def finite_set_relation_identity(value):\n    return 'A'\n"
    source_b = source_a.replace("return 'A'", "return 'B'")
    path = root / "finite_set_relation.py"
    write(path, source_a)
    timestamp_ns = 1_700_000_000_000_000_000
    os.utime(path, ns=(timestamp_ns, timestamp_ns))
    write(
        root / "english_topics" / "family_probe.py",
        "def family_probe(idx, complexity=0):\n"
        "    return {'instruction': 'i', 'thought': 't', 'response': 'ok', 'topic': 'x'}\n",
    )
    write(
        root / "english_families.py",
        "from english_topics.family_probe import family_probe\n"
        "ENGLISH_FAMILIES = [family_probe]\n",
    )
    first = oracle._import_fresh_family_registry()
    assert oracle.finite_set_relation_identity(None) == "A"
    write(path, source_b)
    os.utime(path, ns=(timestamp_ns, timestamp_ns))
    second = oracle._load_canonical_family_registry()
    assert second is not first
    assert oracle.finite_set_relation_identity(None) == "B"
else:
    raise AssertionError(mode)
"""


@pytest.mark.parametrize("mode", ("renderer", "family", "support"))
def test_trusted_loaders_ignore_same_size_restored_mtime_stale_pyc(
    tmp_path, mode
):
    _run_trust_probe(tmp_path, mode)


def _run_trust_probe(tmp_path, mode):
    pythonpath = os.pathsep.join(
        str(path)
        for path in (ENG_ROOT, ENG_ROOT / "scripts", REPO_ROOT)
    )
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            textwrap.dedent(_STALE_PYC_TRUST_PROBE),
            str(tmp_path / mode),
            mode,
        ],
        cwd=REPO_ROOT,
        env={**os.environ, "PYTHONPATH": pythonpath},
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_cached_registry_reloads_after_support_source_identity_changes(
    tmp_path,
):
    _run_trust_probe(tmp_path, "support_cached")


_COLD_CHECK_RECORD_STALE_PYC_PROBE = r"""
import importlib.machinery
import importlib.util
import os
from pathlib import Path
import py_compile
import shutil
import sys

root = Path(sys.argv[1]).resolve()
root.mkdir(parents=True, exist_ok=True)
shutil.copyfile(sys.argv[2], root / "logic_oracle.py")
(root / "finite_monadic_logic.py").write_text(
    "def canonical_finite_monadic_structure(value):\n    return value\n\n"
    "def finite_monadic_entailment(value):\n    return True\n",
    encoding="utf-8",
)
(root / "finite_relational_logic.py").write_text(
    "def canonical_finite_relational_structure(value):\n    return value\n\n"
    "def finite_relational_entailment(value):\n    return True\n\n"
    "def finite_relational_countermodel(value):\n    return None\n\n"
    "def finite_relational_denotation_key(value):\n    return 'relational'\n",
    encoding="utf-8",
)
source_a = (
    "def canonical_finite_set_relation_structure(value):\n"
    "    return value\n\n"
    "def finite_set_relation_identity(value):\n"
    "    return 1 == 1\n"
)
source_b = source_a.replace("1 == 1", "1 == 0")
assert len(source_a.encode("utf-8")) == len(source_b.encode("utf-8"))
support = root / "finite_set_relation.py"
support.write_text(source_a, encoding="utf-8")
timestamp_ns = 1_700_000_000_000_000_000
os.utime(support, ns=(timestamp_ns, timestamp_ns))
py_compile.compile(str(support), doraise=True)
support.write_text(source_b, encoding="utf-8")
os.utime(support, ns=(timestamp_ns, timestamp_ns))

loader = importlib.machinery.SourceFileLoader("_cold_stale_control", str(support))
spec = importlib.util.spec_from_loader("_cold_stale_control", loader)
control = importlib.util.module_from_spec(spec)
loader.exec_module(control)
assert control.finite_set_relation_identity(None) is True

sys.path.insert(0, str(root))
import logic_oracle as oracle
assert Path(oracle.__file__).resolve() == root / "logic_oracle.py"
assert oracle.finite_set_relation_identity(None) is False
assert oracle.check_record({
    "kind": "finite_set_relation_identity",
    "claim": True,
}) is False
"""


def test_cold_check_record_never_uses_timestamp_valid_stale_support_pyc(
    tmp_path,
):
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            textwrap.dedent(_COLD_CHECK_RECORD_STALE_PYC_PROBE),
            str(tmp_path / "cold-check-record"),
            str(ENG_ROOT / "scripts" / "logic_oracle.py"),
        ],
        cwd=REPO_ROOT,
        env={**os.environ, "PYTHONPATH": ""},
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
