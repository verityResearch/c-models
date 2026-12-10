import copy
import importlib
import json
import re
import sys
import types
from pathlib import Path

import pytest


ENG_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ENG_ROOT.parent
for path in (ENG_ROOT, ENG_ROOT / "scripts", REPO_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import finite_monadic_logic as fm  # noqa: E402
import logic_oracle as oracle  # noqa: E402
from english_families import ENGLISH_FAMILIES  # noqa: E402
from english_topics.family_predicate_inference import (  # noqa: E402
    family_predicate_inference,
)
from scripts import generate_english_candidates as generator  # noqa: E402
from src.verification import engine as verification_engine  # noqa: E402
from src.verification.thought_gate import verify_thought  # noqa: E402


TOPIC = (
    "Natural-Language to Formal Logic: "
    "Finite Monadic Predicate Entailment"
)


def var(name):
    return {"kind": "var", "name": name}


def const(name):
    return {"kind": "const", "name": name}


def pred(name, term):
    return {"op": "pred", "predicate": name, "term": term}


def negate(operand):
    return {"op": "not", "operand": operand}


def binary(op, left, right):
    return {"op": op, "left": left, "right": right}


def quantify(op, variable, body):
    return {"op": op, "variable": variable, "body": body}


def record(
    premises,
    conclusion,
    *,
    domain_size=2,
    predicates=("P",),
    constants=("a",),
    claim=True,
):
    return {
        "kind": "finite_monadic_entailment",
        "domain_size": domain_size,
        "predicates": list(predicates),
        "constants": list(constants),
        "premises": premises,
        "conclusion": conclusion,
        "claim": claim,
    }


def simple_record():
    return record(
        [pred("P", const("a"))],
        quantify("exists", "x", pred("P", var("x"))),
    )


@pytest.mark.parametrize("tier", range(4))
def test_four_family_tiers_are_oracle_backed_and_well_formed(tier):
    sample = family_predicate_inference(7, tier)

    assert sample["topic"] == TOPIC
    assert sample["_check"]["kind"] == "finite_monadic_entailment"
    assert fm.finite_monadic_entailment(sample["_check"]) is (
        sample["_check"]["claim"]
    )
    assert oracle.check_record(sample["_check"])
    assert verify_thought(sample["thought"], require_citation=True)["passed"]
    assert fm.finite_monadic_model_count(sample["_check"]) <= 5_000


def test_family_emits_balanced_oracle_derived_polarities():
    claims = [
        family_predicate_inference(idx, tier)["_check"]["claim"]
        for idx in range(8)
        for tier in range(4)
    ]
    assert claims.count(True) == claims.count(False) == 16


def test_family_is_registered_deterministic_and_structurally_four_tiered():
    assert sum(
        family.__name__ == "family_predicate_inference"
        for family in ENGLISH_FAMILIES
    ) == 1
    assert family_predicate_inference(13, 2) == family_predicate_inference(13, 2)
    keys = {
        fm.finite_monadic_structure_key(
            family_predicate_inference(0, tier)["_check"]
        )
        for tier in range(4)
    }
    assert len(keys) == 4


@pytest.mark.parametrize("tier", range(4))
def test_family_surface_symbol_renaming_does_not_inflate_structure(tier):
    first = family_predicate_inference(0, tier)["_check"]
    renamed = family_predicate_inference(3, tier)["_check"]
    assert fm.canonical_finite_monadic_structure(first) == (
        fm.canonical_finite_monadic_structure(renamed)
    )


def test_negative_entailment_and_claim_behavior_are_independent():
    check = record(
        [quantify("exists", "x", pred("P", var("x")))],
        quantify("forall", "y", pred("P", var("y"))),
        constants=(),
        claim=False,
    )
    assert not fm.finite_monadic_entailment(check)
    assert oracle.check_record(check)

    contradicted = copy.deepcopy(check)
    contradicted["claim"] = True
    assert not oracle.check_record(contradicted)


def test_unsatisfiable_premises_fail_closed_instead_of_vacuous_admit():
    check = record(
        [pred("P", const("a")), negate(pred("P", const("a")))],
        pred("P", const("a")),
    )
    with pytest.raises(ValueError, match="no satisfying finite model"):
        fm.finite_monadic_entailment(check)
    with pytest.raises(ValueError, match="no satisfying finite model"):
        oracle.check_record(check)


@pytest.mark.parametrize("idx", [True, 1.0, "1", None, -1])
def test_family_index_requires_a_nonnegative_exact_integer(idx):
    with pytest.raises(ValueError, match="idx must be a non-negative integer"):
        family_predicate_inference(idx, 0)


@pytest.mark.parametrize("complexity", [True, 1.0, "1", None, -1])
def test_family_complexity_requires_a_nonnegative_exact_integer(complexity):
    with pytest.raises(
        ValueError, match="complexity must be a non-negative integer"
    ):
        family_predicate_inference(0, complexity)


def test_domain_size_and_constant_coreference_are_semantically_load_bearing():
    existential_to_universal = record(
        [quantify("exists", "x", pred("P", var("x")))],
        quantify("forall", "y", pred("P", var("y"))),
        constants=(),
    )
    singleton = copy.deepcopy(existential_to_universal)
    singleton["domain_size"] = 1
    assert not fm.finite_monadic_entailment(existential_to_universal)
    assert fm.finite_monadic_entailment(singleton)

    different_constants = record(
        [pred("P", const("a"))],
        pred("P", const("b")),
        constants=("a", "b"),
        claim=False,
    )
    assert not fm.finite_monadic_entailment(different_constants)
    assert oracle.check_record(different_constants)


def test_largest_signature_has_a_fixed_exhaustive_work_ceiling():
    check = record(
        [
            binary(
                "and",
                pred("P", const("a")),
                pred("Q", const("b")),
            )
        ],
        binary(
            "or",
            pred("R", const("a")),
            negate(pred("R", const("a"))),
        ),
        domain_size=3,
        predicates=("P", "Q", "R"),
        constants=("a", "b"),
    )
    assert fm.finite_monadic_model_count(check) == 4_608
    assert fm.finite_monadic_work_bound(check) == 1_990_656
    assert fm.finite_monadic_work_bound(check) <= (
        fm.MAX_EVALUATION_NODE_VISITS
    )
    assert fm.finite_monadic_entailment(check)


def test_model_count_guard_is_explicit_even_below_signature_caps(monkeypatch):
    check = record(
        [binary("and", pred("P", const("a")), pred("Q", const("b")))],
        pred("R", const("a")),
        domain_size=3,
        predicates=("P", "Q", "R"),
        constants=("a", "b"),
    )
    monkeypatch.setattr(fm, "MAX_MODEL_COUNT", 4_000)
    with pytest.raises(ValueError, match="model count 4608 exceeds 4000"):
        fm.finite_monadic_entailment(check)


@pytest.mark.parametrize("domain_size", [True, 0, 4, 2.0, "2"])
def test_domain_bound_and_type_fail_closed(domain_size):
    check = simple_record()
    check["domain_size"] = domain_size
    with pytest.raises(ValueError, match="domain_size"):
        fm.finite_monadic_entailment(check)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("predicates", [], "between 1 and 3"),
        ("predicates", ["P", "Q", "R", "S"], "between 1 and 3"),
        ("constants", ["a", "b", "c"], "between 0 and 2"),
        ("premises", [], "between 1 and 4"),
        ("premises", [pred("P", const("a"))] * 5, "between 1 and 4"),
    ],
)
def test_list_cardinality_bounds_fail_closed(field, value, message):
    check = simple_record()
    check[field] = value
    with pytest.raises(ValueError, match=message):
        fm.finite_monadic_entailment(check)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("predicates", ("P",)),
        ("constants", ("a",)),
        ("premises", (pred("P", const("a")),)),
    ],
)
def test_json_list_types_are_strict(field, value):
    check = simple_record()
    check[field] = value
    with pytest.raises(ValueError, match="JSON list"):
        fm.finite_monadic_entailment(check)


def test_total_node_depth_and_quantifier_depth_caps_fail_closed():
    def balanced(items):
        if len(items) == 1:
            return items[0]
        split = len(items) // 2
        return binary("and", balanced(items[:split]), balanced(items[split:]))

    too_many_nodes = record(
        [balanced([pred("P", const("a")) for _ in range(25)])],
        pred("P", const("a")),
    )
    with pytest.raises(ValueError, match="node count exceeds 48"):
        fm.finite_monadic_entailment(too_many_nodes)

    deep = pred("P", const("a"))
    for _ in range(7):
        deep = negate(deep)
    with pytest.raises(ValueError, match="depth exceeds 8"):
        fm.finite_monadic_entailment(
            record([deep], pred("P", const("a")))
        )

    quantifier_deep = quantify(
        "forall",
        "x",
        quantify(
            "exists",
            "y",
            quantify("forall", "z", pred("P", var("z"))),
        ),
    )
    with pytest.raises(ValueError, match="quantifier depth exceeds 2"):
        fm.finite_monadic_entailment(
            record([quantifier_deep], pred("P", const("a")))
        )


def test_free_shadowed_vacuous_and_symbol_collisions_fail_closed():
    malformed = [
        (
            record([pred("P", var("x"))], pred("P", const("a"))),
            "free variable",
        ),
        (
            record(
                [
                    quantify(
                        "forall",
                        "x",
                        quantify("exists", "x", pred("P", var("x"))),
                    )
                ],
                pred("P", const("a")),
            ),
            "shadowing",
        ),
        (
            record(
                [quantify("forall", "x", pred("P", const("a")))],
                pred("P", const("a")),
            ),
            "unused quantified variable",
        ),
        (
            record(
                [quantify("forall", "P", pred("P", var("P")))],
                pred("P", const("a")),
            ),
            "duplicates a declared symbol",
        ),
    ]
    for check, message in malformed:
        with pytest.raises(ValueError, match=message):
            fm.finite_monadic_entailment(check)


def test_undeclared_unused_and_duplicate_declarations_fail_closed():
    cases = []
    undeclared_predicate = simple_record()
    undeclared_predicate["premises"][0]["predicate"] = "Q"
    cases.append((undeclared_predicate, "undeclared predicate"))

    undeclared_constant = simple_record()
    undeclared_constant["premises"][0]["term"]["name"] = "b"
    cases.append((undeclared_constant, "undeclared constant"))

    unused_predicate = simple_record()
    unused_predicate["predicates"] = ["P", "Q"]
    cases.append((unused_predicate, "unused=\\['Q'\\]"))

    unused_constant = simple_record()
    unused_constant["constants"] = ["a", "b"]
    cases.append((unused_constant, "unused=\\['b'\\]"))

    duplicate_predicate = simple_record()
    duplicate_predicate["predicates"] = ["P", "P"]
    cases.append((duplicate_predicate, "duplicate symbols"))

    cross_sort_duplicate = simple_record()
    cross_sort_duplicate["constants"] = ["P"]
    cross_sort_duplicate["premises"][0]["term"]["name"] = "P"
    cases.append((cross_sort_duplicate, "duplicate symbols across"))

    for check, message in cases:
        with pytest.raises(ValueError, match=message):
            fm.finite_monadic_entailment(check)


def test_extra_keys_unknown_ops_bad_terms_and_claim_types_fail_closed():
    cases = []
    extra_record = simple_record()
    extra_record["untrusted"] = True
    cases.append((extra_record, "record fields"))

    extra_formula = simple_record()
    extra_formula["premises"][0]["extra"] = False
    cases.append((extra_formula, "fields are malformed"))

    extra_term = simple_record()
    extra_term["premises"][0]["term"]["extra"] = False
    cases.append((extra_term, "fields are malformed"))

    unknown_op = simple_record()
    unknown_op["premises"][0]["op"] = "iff"
    cases.append((unknown_op, "unsupported formula op"))

    bad_term = simple_record()
    bad_term["premises"][0]["term"]["kind"] = "function"
    cases.append((bad_term, "'var' or 'const'"))

    bad_claim = simple_record()
    bad_claim["claim"] = 1
    cases.append((bad_claim, "claim must be a JSON boolean"))

    for check, message in cases:
        with pytest.raises(ValueError, match=message):
            fm.finite_monadic_entailment(check)


def test_duplicate_premises_reject_after_canonical_normalization():
    exact = record(
        [pred("P", const("a")), pred("P", const("a"))],
        pred("P", const("a")),
    )
    alpha = record(
        [
            quantify("forall", "x", pred("P", var("x"))),
            quantify("forall", "renamed", pred("P", var("renamed"))),
        ],
        pred("P", const("a")),
    )
    commuted = record(
        [
            binary(
                "and", pred("P", const("a")), pred("Q", const("a"))
            ),
            binary(
                "and", pred("Q", const("a")), pred("P", const("a"))
            ),
        ],
        pred("P", const("a")),
        predicates=("P", "Q"),
    )
    for check in (exact, alpha, commuted):
        with pytest.raises(ValueError, match="duplicate premises"):
            fm.finite_monadic_entailment(check)


def test_canonicalization_flattens_associativity_and_commutative_order():
    first = record(
        [
            binary(
                "and",
                binary(
                    "and",
                    pred("P", const("a")),
                    pred("Q", const("a")),
                ),
                pred("R", const("a")),
            )
        ],
        pred("P", const("a")),
        predicates=("P", "Q", "R"),
    )
    regrouped = record(
        [
            binary(
                "and",
                pred("R", const("a")),
                binary(
                    "and",
                    pred("Q", const("a")),
                    pred("P", const("a")),
                ),
            )
        ],
        pred("P", const("a")),
        predicates=("R", "P", "Q"),
    )
    assert fm.finite_monadic_structure_key(first) == (
        fm.finite_monadic_structure_key(regrouped)
    )

    two_premises = record(
        [pred("P", const("a")), pred("Q", const("a"))],
        binary("and", pred("P", const("a")), pred("Q", const("a"))),
        predicates=("P", "Q"),
    )
    reversed_premises = copy.deepcopy(two_premises)
    reversed_premises["premises"].reverse()
    assert fm.finite_monadic_structure_key(two_premises) == (
        fm.finite_monadic_structure_key(reversed_premises)
    )


def test_canonicalization_preserves_operator_coreference_domain_and_claim():
    base = record(
        [
            binary(
                "and",
                pred("P", const("a")),
                binary(
                    "or",
                    pred("P", const("b")),
                    negate(pred("P", const("b"))),
                ),
            )
        ],
        pred("P", const("a")),
        constants=("a", "b"),
    )
    variants = []
    changed_coreference = copy.deepcopy(base)
    changed_coreference["conclusion"]["term"]["name"] = "b"
    variants.append(changed_coreference)
    changed_domain = copy.deepcopy(base)
    changed_domain["domain_size"] = 3
    variants.append(changed_domain)
    changed_claim = copy.deepcopy(base)
    changed_claim["claim"] = False
    variants.append(changed_claim)
    changed_operator = copy.deepcopy(base)
    changed_operator["premises"][0]["op"] = "or"
    variants.append(changed_operator)

    key = fm.finite_monadic_structure_key(base)
    assert all(fm.finite_monadic_structure_key(item) != key for item in variants)


def test_generator_v2_replay_and_finite_structure_integration():
    family_index = next(
        index
        for index, family in enumerate(generator._load_families())
        if family.__name__ == "family_predicate_inference"
    )
    structures = set()
    for tier in range(4):
        sample = generator.build_family_candidate(
            91 + tier,
            complexity=tier,
            family_index=family_index,
        )
        valid, errors = generator.validate_candidate(sample)
        assert valid, errors
        assert sample["generation"]["format"] == "english-candidates-v2"
        assert oracle.check_sample_binding(
            sample["_check"],
            sample["instruction"],
            sample["thought"],
            sample["response"],
        )
        structures.add(generator.sample_skeleton(sample))
    assert len(structures) == 4


def test_family_complexity_is_canonical_and_aliases_cannot_replay():
    family_index = next(
        index
        for index, family in enumerate(generator._load_families())
        if family.__name__ == "family_predicate_inference"
    )
    sample = generator.build_family_candidate(
        17, complexity=64, family_index=family_index
    )
    assert sample["generation"]["complexity"] == 3
    assert sample["_check"]["sample_contract"]["complexity"] == 3

    forged = copy.deepcopy(sample)
    forged["_check"]["sample_contract"]["complexity"] = 4
    with pytest.raises(ValueError, match="complexity"):
        oracle.check_sample_binding(
            forged["_check"],
            forged["instruction"],
            forged["thought"],
            forged["response"],
        )


def test_family_writer_clamps_tracker_schedule_to_canonical_tiers(tmp_path):
    tracker = generator.make_skeleton_tracker(
        complexity=64,
        max_complexity=64,
        enabled=False,
    )
    output, stats = generator.write_candidates_file(
        tmp_path,
        1,
        1,
        source="families",
        family_balance="registry",
        skeleton_tracker=tracker,
    )
    row = json.loads(output.read_text(encoding="utf-8"))
    assert row["generation"]["complexity"] == 3
    assert row["_check"]["sample_contract"]["complexity"] == 3
    assert tracker["complexity"] == tracker["max_complexity"] == 3
    assert stats["complexity_start"] == stats["complexity_end"] == 3


def test_family_contract_rendering_is_injective_in_every_coordinate():
    raw = family_predicate_inference(0, 0)
    render = generator._FAMILY_CONTRACT.render_oracle_family_triplet
    base = render(
        raw,
        family_name="family_predicate_inference",
        global_index=0,
        complexity=0,
    )
    variants = [
        render(
            raw,
            family_name="family_different",
            global_index=0,
            complexity=0,
        ),
        render(
            raw,
            family_name="family_predicate_inference",
            global_index=456_976,
            complexity=0,
        ),
        render(
            raw,
            family_name="family_predicate_inference",
            global_index=0,
            complexity=1,
        ),
    ]
    assert all(item["instruction"] != base["instruction"] for item in variants)
    assert re.search(
        r"\AFamily contract case [0-9a-f]{24}\. Scenario frame:",
        base["instruction"],
    )
    assert "family_predicate_inference" not in base["instruction"]
    assert not re.search(
        r"(?:family_name|global_index|complexity)\s*=|\bindex\s+\d+\b",
        base["instruction"],
    )


def test_cyclic_global_index_alias_cannot_replay():
    family_index = next(
        index
        for index, family in enumerate(generator._load_families())
        if family.__name__ == "family_predicate_inference"
    )
    sample = generator.build_family_candidate(
        7, complexity=0, family_index=family_index
    )
    forged = copy.deepcopy(sample)
    forged["_check"]["sample_contract"]["global_index"] += 456_976
    assert not oracle.check_sample_binding(
        forged["_check"],
        forged["instruction"],
        forged["thought"],
        forged["response"],
    )


@pytest.mark.parametrize("coordinate", ["family_name", "global_index", "complexity"])
def test_generation_coordinates_must_exactly_match_contract(coordinate):
    family_index = next(
        index
        for index, family in enumerate(generator._load_families())
        if family.__name__ == "family_predicate_inference"
    )
    sample = generator.build_family_candidate(
        19, complexity=2, family_index=family_index
    )
    mutated = copy.deepcopy(sample)
    value = mutated["generation"][coordinate]
    mutated["generation"][coordinate] = (
        value + 1 if type(value) is int else value + "_forged"
    )
    valid, errors = generator.validate_candidate(mutated)
    assert not valid
    assert any(
        f"coordinate {coordinate}" in error for error in errors
    ), errors


def test_registry_position_is_not_part_of_authoritative_replay_metadata():
    family_index = next(
        index
        for index, family in enumerate(generator._load_families())
        if family.__name__ == "family_predicate_inference"
    )
    sample = generator.build_family_candidate(
        23, complexity=1, family_index=family_index
    )
    sample["generation"]["family_index"] = 999_999
    valid, errors = generator.validate_candidate(sample)
    assert valid, errors


def test_replay_evicts_cached_foreign_family_registry(tmp_path):
    family_index = next(
        index
        for index, family in enumerate(generator._load_families())
        if family.__name__ == "family_predicate_inference"
    )
    sample = generator.build_family_candidate(
        29, complexity=2, family_index=family_index
    )
    fake_path = tmp_path / "english_families.py"
    fake_path.write_text("ENGLISH_FAMILIES = []\n", encoding="utf-8")
    foreign = types.ModuleType("english_families")
    foreign.__file__ = str(fake_path)
    foreign.ENGLISH_FAMILIES = []
    sys.modules["english_families"] = foreign
    try:
        assert oracle.check_sample_binding(
            sample["_check"],
            sample["instruction"],
            sample["thought"],
            sample["response"],
        )
        loaded = sys.modules["english_families"]
        assert Path(loaded.__file__).resolve() == (
            ENG_ROOT / "scripts/english_families.py"
        ).resolve()
        assert loaded is not foreign
    finally:
        sys.modules.pop("english_families", None)
        oracle._load_canonical_family_registry()


def test_engine_loader_evicts_foreign_oracle_and_dependency_modules(tmp_path):
    fake_oracle_path = tmp_path / "logic_oracle.py"
    fake_finite_path = tmp_path / "finite_monadic_logic.py"
    fake_contract_path = tmp_path / "family_contract.py"
    for path in (fake_oracle_path, fake_finite_path, fake_contract_path):
        path.write_text("# poisoned\n", encoding="utf-8")
    poisoned = {}
    for name, path in (
        ("logic_oracle", fake_oracle_path),
        ("finite_monadic_logic", fake_finite_path),
        ("family_contract", fake_contract_path),
    ):
        module = types.ModuleType(name)
        module.__file__ = str(path)
        poisoned[name] = module
        sys.modules[name] = module
    verification_engine._LOGIC_ORACLE = None
    try:
        loaded = verification_engine._load_logic_oracle()
        assert loaded is not None
        assert loaded is not poisoned["logic_oracle"]
        assert Path(loaded.__file__).resolve() == (
            ENG_ROOT / "scripts/logic_oracle.py"
        ).resolve()
        assert Path(sys.modules["finite_monadic_logic"].__file__).resolve() == (
            ENG_ROOT / "scripts/finite_monadic_logic.py"
        ).resolve()
    finally:
        for name in poisoned:
            module = sys.modules.get(name)
            if module is poisoned[name]:
                sys.modules.pop(name, None)
        verification_engine._LOGIC_ORACLE = None
        canonical = verification_engine._load_logic_oracle()
        assert canonical is not None
        # The direct oracle reference used by this test module remains valid;
        # restore the canonical import slot for later import-based tests.
        importlib.invalidate_caches()
