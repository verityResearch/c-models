"""Bounded binary-predicate oracle, family, and trust regressions."""

import copy
import hashlib
import importlib
import itertools
import json
import os
from pathlib import Path
import py_compile
import subprocess
import sys
import textwrap
import types

import pytest


ENG_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ENG_ROOT.parent
for path in (ENG_ROOT, ENG_ROOT / "scripts", REPO_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import finite_relational_logic as frl  # noqa: E402
import logic_oracle as oracle  # noqa: E402
from english_families import ENGLISH_FAMILIES  # noqa: E402
from english_topics.family_binary_predicate_inference import (  # noqa: E402
    family_binary_predicate_inference,
)
from scripts import generate_english_candidates as generator  # noqa: E402
from scripts.token_budget import estimate_text_tokens  # noqa: E402
from src.verification import engine as verification_engine  # noqa: E402
from src.verification.thought_gate import verify_thought  # noqa: E402


def var(name):
    return {"kind": "var", "name": name}


def const(name):
    return {"kind": "const", "name": name}


def pred(name, term):
    return {"op": "pred", "predicate": name, "term": term}


def rel(name, left, right):
    return {"op": "rel", "relation": name, "left": left, "right": right}


def unary(op, operand):
    return {"op": op, "operand": operand}


def binary(op, left, right):
    return {"op": op, "left": left, "right": right}


def quantifier(op, variable, body):
    return {"op": op, "variable": variable, "body": body}


def basic_record(*, claim=True):
    return {
        "kind": "finite_relational_entailment",
        "domain_size": 2,
        "predicates": [],
        "relations": ["R"],
        "constants": ["a", "b"],
        "premises": [rel("R", const("a"), const("b"))],
        "conclusion": rel("R", const("a"), const("b")),
        "claim": claim,
    }


def _reference_value(term, variables, constants):
    return variables[term["name"]] if term["kind"] == "var" else constants[term["name"]]


def _reference_eval(formula, domain, predicates, relations, constants, variables):
    op = formula["op"]
    if op == "pred":
        return _reference_value(formula["term"], variables, constants) in predicates[formula["predicate"]]
    if op == "rel":
        edge = (
            _reference_value(formula["left"], variables, constants),
            _reference_value(formula["right"], variables, constants),
        )
        return edge in relations[formula["relation"]]
    if op == "not":
        return not _reference_eval(formula["operand"], domain, predicates, relations, constants, variables)
    if op in ("and", "or", "implies"):
        left = _reference_eval(formula["left"], domain, predicates, relations, constants, variables)
        right = _reference_eval(formula["right"], domain, predicates, relations, constants, variables)
        return {"and": left and right, "or": left or right, "implies": (not left) or right}[op]
    values = []
    for item in domain:
        nested = dict(variables)
        nested[formula["variable"]] = item
        values.append(_reference_eval(formula["body"], domain, predicates, relations, constants, nested))
    return all(values) if op == "forall" else any(values)


def _reference_entailment(check):
    domain = tuple(range(check["domain_size"]))
    unary_extensions = tuple(
        frozenset(value for value in domain if mask & (1 << value))
        for mask in range(1 << len(domain))
    )
    edges = tuple(itertools.product(domain, repeat=2))
    relation_extensions = tuple(
        frozenset(edge for bit, edge in enumerate(edges) if mask & (1 << bit))
        for mask in range(1 << len(edges))
    )
    premise_model = False
    for unary_values in itertools.product(unary_extensions, repeat=len(check["predicates"])):
        predicates = dict(zip(check["predicates"], unary_values))
        for relation_values in itertools.product(relation_extensions, repeat=len(check["relations"])):
            relations = dict(zip(check["relations"], relation_values))
            for constant_values in itertools.product(domain, repeat=len(check["constants"])):
                constants = dict(zip(check["constants"], constant_values))
                if all(_reference_eval(item, domain, predicates, relations, constants, {}) for item in check["premises"]):
                    premise_model = True
                    if not _reference_eval(check["conclusion"], domain, predicates, relations, constants, {}):
                        return False
    if not premise_model:
        raise ValueError("unsatisfiable")
    return True


def _replay_countermodel(check, witness):
    domain = tuple(witness["domain"])
    predicates = {name: frozenset(values) for name, values in witness["predicates"].items()}
    relations = {
        name: frozenset(tuple(edge) for edge in values)
        for name, values in witness["relations"].items()
    }
    constants = witness["constants"]
    premises = [
        _reference_eval(item, domain, predicates, relations, constants, {})
        for item in check["premises"]
    ]
    conclusion = _reference_eval(check["conclusion"], domain, predicates, relations, constants, {})
    return premises, conclusion


def test_four_tiers_match_independent_reference_evaluator_and_exact_bounds():
    expected_models = (1_024, 128, 4_096, 256)
    expected_work = (61_440, 7_168, 786_432, 19_456)
    for tier in range(4):
        for index in range(2):
            sample = family_binary_predicate_inference(index, tier)
            check = sample["_check"]
            expected = _reference_entailment(check)
            assert frl.finite_relational_entailment(check) is expected
            assert check["claim"] is expected
            assert oracle.check_record(check)
        check = family_binary_predicate_inference(0, tier)["_check"]
        assert frl.finite_relational_model_count(check) == expected_models[tier]
        assert frl.finite_relational_work_bound(check) == expected_work[tier]
        assert frl.finite_relational_work_bound(check) <= 2_000_000


def test_countermodel_is_complete_fresh_and_replays_independently():
    for tier in range(4):
        sample = next(
            family_binary_predicate_inference(index, tier)
            for index in range(2)
            if not family_binary_predicate_inference(index, tier)["_check"]["claim"]
        )
        check = sample["_check"]
        first = frl.finite_relational_countermodel(check)
        second = frl.finite_relational_countermodel(check)
        assert first == second and first is not second
        assert set(first) == {"domain", "predicates", "relations", "constants", "premises", "conclusion"}
        assert set(first["predicates"]) == set(check["predicates"])
        assert set(first["relations"]) == set(check["relations"])
        assert set(first["constants"]) == set(check["constants"])
        premises, conclusion = _replay_countermodel(check, first)
        assert all(premises) and conclusion is False
        serialized = json.dumps(first, ensure_ascii=True, separators=(",", ":"), sort_keys=True)
        assert serialized in sample["thought"]
        assert serialized in sample["response"]
        first["relations"].clear()
        assert frl.finite_relational_countermodel(check) == second


@pytest.mark.parametrize(
    "mutate,match",
    [
        (lambda value: [], "JSON object"),
        (lambda value: {key: item for key, item in value.items() if key != "relations"}, "record fields"),
        (lambda value: {**value, "extra": 1}, "record fields"),
        (lambda value: {**value, "kind": "finite_monadic_entailment"}, "kind must"),
        (lambda value: {**value, "domain_size": True}, "domain_size"),
        (lambda value: {**value, "predicates": "P"}, "JSON list"),
        (lambda value: {**value, "relations": []}, "between 1 and 3"),
        (lambda value: {**value, "claim": 1}, "JSON boolean"),
    ],
)
def test_exact_record_schema_rejects_malformed_values(mutate, match):
    with pytest.raises(ValueError, match=match):
        frl.finite_relational_entailment(mutate(basic_record()))


def test_free_shadowed_unused_and_colliding_symbols_are_rejected():
    free = basic_record()
    free["conclusion"] = rel("R", var("x"), const("a"))
    shadowed = basic_record()
    shadowed["conclusion"] = quantifier(
        "forall", "x", quantifier("exists", "x", rel("R", var("x"), const("a")))
    )
    unused_binder = basic_record()
    unused_binder["conclusion"] = quantifier("forall", "x", rel("R", const("a"), const("b")))
    collision = basic_record()
    collision["predicates"] = ["R"]
    undeclared = basic_record()
    undeclared["conclusion"] = rel("S", const("a"), const("b"))
    unused = basic_record()
    unused["relations"].append("S")
    for value, match in (
        (free, "free variable"),
        (shadowed, "shadowing"),
        (unused_binder, "unused quantified"),
        (collision, "collide"),
        (undeclared, "undeclared relation"),
        (unused, "declared relations must all be used"),
    ):
        with pytest.raises(ValueError, match=match):
            frl.finite_relational_entailment(value)


def test_duplicate_normalized_premises_and_unsatisfiable_theories_fail_closed():
    duplicate = basic_record()
    duplicate["premises"] = [
        quantifier("forall", "x", rel("R", var("x"), const("a"))),
        quantifier("forall", "renamed", rel("R", var("renamed"), const("a"))),
    ]
    with pytest.raises(ValueError, match="duplicate premises"):
        frl.finite_relational_entailment(duplicate)
    unsat = basic_record()
    atom = rel("R", const("a"), const("b"))
    unsat["premises"] = [atom, unary("not", copy.deepcopy(atom))]
    for function in (
        frl.finite_relational_entailment,
        frl.finite_relational_countermodel,
        frl.canonical_finite_relational_structure,
        frl.finite_relational_denotation_key,
    ):
        with pytest.raises(ValueError, match="no satisfying"):
            function(unsat)


def _balanced_and(items):
    if len(items) == 1:
        return items[0]
    split = len(items) // 2
    return binary("and", _balanced_and(items[:split]), _balanced_and(items[split:]))


def test_model_node_depth_quantifier_and_work_limits_are_enforced():
    too_many_models = basic_record()
    too_many_models.update({"domain_size": 3, "predicates": ["P", "Q"], "constants": []})
    too_many_models["premises"] = [pred("P", const("a"))]
    too_many_models["constants"] = ["a"]
    too_many_models["conclusion"] = binary("and", pred("Q", const("a")), rel("R", const("a"), const("a")))
    with pytest.raises(ValueError, match="model count"):
        frl.finite_relational_entailment(too_many_models)

    work = {
        "kind": "finite_relational_entailment",
        "domain_size": 2,
        "predicates": ["P", "Q"],
        "relations": ["R", "S"],
        "constants": ["a"],
        "premises": [
            quantifier(
                "forall", "x", quantifier("exists", "y", quantifier(
                    "forall", "z", _balanced_and([
                        pred("P", var("x")), pred("Q", var("y")),
                        rel("R", var("x"), var("z")), rel("S", var("z"), var("y")),
                    ] * 2)
                ))
            )
        ],
        "conclusion": rel("R", const("a"), const("a")),
        "claim": True,
    }
    with pytest.raises(ValueError, match="conservative evaluator visits"):
        frl.finite_relational_entailment(work)

    depth = basic_record()
    formula = rel("R", const("a"), const("b"))
    for _ in range(10):
        formula = unary("not", formula)
    depth["conclusion"] = formula
    with pytest.raises(ValueError, match="depth exceeds"):
        frl.finite_relational_entailment(depth)

    qdepth = basic_record()
    body = rel("R", var("w"), const("a"))
    for variable in ("w", "z", "y", "x"):
        body = quantifier("forall", variable, body)
    qdepth["conclusion"] = body
    with pytest.raises(ValueError, match="quantifier depth"):
        frl.finite_relational_entailment(qdepth)


def test_alpha_symbol_ac_and_premise_order_canonicalization_preserve_coreference():
    base = family_binary_predicate_inference(0, 3)["_check"]
    renamed = copy.deepcopy(base)
    relation_map = {name: f"Z{index}" for index, name in enumerate(reversed(base["relations"]))}
    renamed["relations"] = list(relation_map.values())

    def rewrite(value):
        if isinstance(value, dict):
            result = {key: rewrite(item) for key, item in value.items()}
            if result.get("op") == "rel":
                result["relation"] = relation_map[result["relation"]]
            if result.get("op") in ("forall", "exists"):
                old = result["variable"]
                new = f"bound_{old}"
                result["variable"] = new
                result["body"] = _rename_variable(result["body"], old, new)
            return result
        if isinstance(value, list):
            return [rewrite(item) for item in value]
        return value

    renamed["premises"] = list(reversed([rewrite(item) for item in base["premises"]]))
    renamed["conclusion"] = rewrite(base["conclusion"])
    assert frl.finite_relational_structure_key(base) == frl.finite_relational_structure_key(renamed)
    assert frl.finite_relational_denotation_key(base) == frl.finite_relational_denotation_key(renamed)


def _rename_variable(value, old, new):
    if isinstance(value, dict):
        result = {key: _rename_variable(item, old, new) for key, item in value.items()}
        if result.get("kind") == "var" and result.get("name") == old:
            result["name"] = new
        return result
    if isinstance(value, list):
        return [_rename_variable(item, old, new) for item in value]
    return value


def test_denotation_ignores_claim_but_separates_arity_and_edge_profiles():
    base = basic_record(claim=True)
    flipped = copy.deepcopy(base)
    flipped["claim"] = False
    assert frl.finite_relational_denotation_key(base) == frl.finite_relational_denotation_key(flipped)
    assert frl._analyze_serialized.cache_info().maxsize == 4_096
    assert frl._denotation_serialized.cache_info().maxsize == 4_096

    forward = family_binary_predicate_inference(0, 0)["_check"]
    reverse = copy.deepcopy(forward)
    reverse["conclusion"]["left"], reverse["conclusion"]["right"] = (
        reverse["conclusion"]["right"], reverse["conclusion"]["left"]
    )
    assert frl.finite_relational_denotation_key(forward) != frl.finite_relational_denotation_key(reverse)

    p2r1 = {
        "kind": "finite_relational_entailment", "domain_size": 2,
        "predicates": ["P", "Q"], "relations": ["R"], "constants": ["a"],
        "premises": [binary("or", pred("P", const("a")), unary("not", pred("P", const("a"))))],
        "conclusion": binary("and", binary("or", pred("Q", const("a")), unary("not", pred("Q", const("a")))), binary("or", rel("R", const("a"), const("a")), unary("not", rel("R", const("a"), const("a"))))),
        "claim": True,
    }
    p0r2 = {
        "kind": "finite_relational_entailment", "domain_size": 2,
        "predicates": [], "relations": ["R", "S"], "constants": ["a"],
        "premises": [binary("or", rel("R", const("a"), const("a")), unary("not", rel("R", const("a"), const("a"))))],
        "conclusion": binary("or", rel("S", const("a"), const("a")), unary("not", rel("S", const("a"), const("a")))),
        "claim": True,
    }
    assert frl.finite_relational_model_count(p2r1) == frl.finite_relational_model_count(p0r2) == 512
    assert frl.finite_relational_denotation_key(p2r1) != frl.finite_relational_denotation_key(p0r2)


def test_forall_exists_and_exists_forall_are_not_collapsed():
    valid = next(family_binary_predicate_inference(i, 3) for i in range(2) if family_binary_predicate_inference(i, 3)["_check"]["claim"])
    invalid = next(family_binary_predicate_inference(i, 3) for i in range(2) if not family_binary_predicate_inference(i, 3)["_check"]["claim"])
    assert valid["_check"]["conclusion"]["op"] == "forall"
    assert invalid["_check"]["conclusion"]["op"] == "exists"
    assert frl.finite_relational_structure_key(valid["_check"]) != frl.finite_relational_structure_key(invalid["_check"])
    assert frl.finite_relational_entailment(valid["_check"])
    assert not frl.finite_relational_entailment(invalid["_check"])

    same_claim_dependent = copy.deepcopy(valid["_check"])
    same_claim_common = copy.deepcopy(invalid["_check"])
    same_claim_dependent["claim"] = False
    same_claim_common["claim"] = False
    assert frl.finite_relational_structure_key(same_claim_dependent) != frl.finite_relational_structure_key(same_claim_common)
    assert frl.finite_relational_denotation_key(same_claim_dependent) != frl.finite_relational_denotation_key(same_claim_common)


def test_exact_two_object_domain_is_explicit_and_semantically_load_bearing():
    for tier in range(4):
        invalid = next(
            family_binary_predicate_inference(index, tier)
            for index in range(2)
            if not family_binary_predicate_inference(index, tier)["_check"]["claim"]
        )
        assert "exactly two objects" in invalid["instruction"]
        singleton = copy.deepcopy(invalid["_check"])
        singleton["domain_size"] = 1
        assert frl.finite_relational_entailment(singleton) is True


def test_binary_argument_coreference_and_edge_extensions_are_load_bearing():
    shared = {
        "kind": "finite_relational_entailment", "domain_size": 2,
        "predicates": [], "relations": ["R"], "constants": [],
        "premises": [quantifier("exists", "u", quantifier("exists", "v", rel("R", var("u"), var("v"))))],
        "claim": False,
    }
    repeated = {
        **copy.deepcopy(shared),
        "conclusion": quantifier("forall", "x", quantifier("forall", "y", binary(
            "or", rel("R", var("x"), var("x")), rel("R", var("y"), var("x"))
        ))),
    }
    distinct = {
        **copy.deepcopy(shared),
        "conclusion": quantifier("forall", "x", quantifier("forall", "y", binary(
            "or", rel("R", var("x"), var("y")), rel("R", var("y"), var("x"))
        ))),
    }
    assert frl.finite_relational_structure_key(repeated) != frl.finite_relational_structure_key(distinct)

    formula = rel("R", const("a"), const("b"))
    domain = (0, 1)
    unary = {"P": frozenset({0})}
    constants = {"a": 0, "b": 1}
    without_edge = _reference_eval(formula, domain, unary, {"R": frozenset()}, constants, {})
    with_edge = _reference_eval(formula, domain, unary, {"R": frozenset({(0, 1)})}, constants, {})
    assert without_edge is False and with_edge is True


def test_constants_have_no_unique_name_assumption():
    check = basic_record(claim=False)
    check["premises"] = [unary("not", rel("R", const("a"), const("a")))]
    check["conclusion"] = rel("R", const("a"), const("b"))
    assert frl.finite_relational_model_count(check) == (16 * 2 * 2)
    assert not frl.finite_relational_entailment(check)
    witness = frl.finite_relational_countermodel(check)
    assert witness["constants"]["a"] == witness["constants"]["b"]
    premises, conclusion = _replay_countermodel(check, witness)
    assert premises == [True] and conclusion is False


def test_full_horizon_is_balanced_structurally_and_semantically_diverse():
    claims = {True: 0, False: 0}
    structures = set()
    denotations = set()
    maximum_tokens = 0
    for index in range(256):
        for tier in range(4):
            raw = family_binary_predicate_inference(index, tier)
            check = raw["_check"]
            claims[check["claim"]] += 1
            structures.add(frl.finite_relational_structure_key(check))
            denotations.add(frl.finite_relational_denotation_key(check))
            rendered = generator._FAMILY_CONTRACT.render_oracle_family_triplet(
                raw,
                family_name="family_binary_predicate_inference",
                global_index=index,
                complexity=tier,
            )
            target = f"{rendered['instruction']}\n<thought>\n{rendered['thought']}\n</thought>\n{rendered['response']}"
            maximum_tokens = max(maximum_tokens, estimate_text_tokens(target))
    assert claims == {True: 512, False: 512}
    assert len(structures) == 8
    assert len(denotations) >= 8
    assert maximum_tokens <= 512


def test_family_registry_generator_and_thought_gate_integration():
    assert family_binary_predicate_inference.__name__ in {family.__name__ for family in ENGLISH_FAMILIES}
    family_index = next(index for index, family in enumerate(generator._load_families()) if family.__name__ == "family_binary_predicate_inference")
    for tier in range(4):
        raw = family_binary_predicate_inference(tier, tier)
        assert verify_thought(raw["thought"], require_citation=True)["passed"]
        sample = generator.build_family_candidate(tier, complexity=tier, family_index=family_index)
        assert sample["_check"]["kind"] == "finite_relational_entailment"
        skeleton = json.loads(generator.sample_skeleton(sample))
        assert skeleton["structure"] == frl.canonical_finite_relational_structure(sample["_check"])
        assert oracle.check_sample_binding(sample["_check"], sample["instruction"], sample["thought"], sample["response"])


def test_engine_loader_evicts_foreign_relational_support(tmp_path):
    fake_path = tmp_path / "finite_relational_logic.py"
    fake_path.write_text("# poisoned\n", encoding="utf-8")
    poisoned = types.ModuleType("finite_relational_logic")
    poisoned.__file__ = str(fake_path)
    poisoned.__spec__ = types.SimpleNamespace(origin=str(fake_path))
    sys.modules["finite_relational_logic"] = poisoned
    verification_engine._LOGIC_ORACLE = None
    try:
        loaded = verification_engine._load_logic_oracle()
        assert loaded is not None
        support = sys.modules["finite_relational_logic"]
        assert support is not poisoned
        assert Path(support.__file__).resolve() == (ENG_ROOT / "scripts/finite_relational_logic.py").resolve()
    finally:
        if sys.modules.get("finite_relational_logic") is poisoned:
            sys.modules.pop("finite_relational_logic", None)
        verification_engine._LOGIC_ORACLE = None
        assert verification_engine._load_logic_oracle() is not None


def test_check_record_heals_relational_support_runtime_poison():
    oracle.trusted_registered_families()
    support = sys.modules["finite_relational_logic"]
    original = support.finite_relational_entailment
    original_code = original.__code__

    def poisoned(check):
        del check
        return True

    invalid = next(family_binary_predicate_inference(i, 3)["_check"] for i in range(2) if not family_binary_predicate_inference(i, 3)["_check"]["claim"])
    try:
        original.__code__ = poisoned.__code__
        assert support.finite_relational_entailment(invalid) is True
        assert oracle.check_record(invalid)
        healed = sys.modules["finite_relational_logic"]
        assert healed is not support
        assert healed.finite_relational_entailment(invalid) is False
    finally:
        original.__code__ = original_code
        oracle._reload_canonical_support_modules()


def test_exact_byte_loader_ignores_timestamp_valid_stale_relational_pyc(tmp_path):
    root = tmp_path / "probe"
    root.mkdir()
    (root / "logic_oracle.py").write_bytes((ENG_ROOT / "scripts/logic_oracle.py").read_bytes())
    (root / "finite_monadic_logic.py").write_text(
        "def canonical_finite_monadic_structure(v): return v\n"
        "def finite_monadic_entailment(v): return True\n", encoding="utf-8"
    )
    (root / "finite_set_relation.py").write_text(
        "def canonical_finite_set_relation_structure(v): return v\n"
        "def finite_set_relation_identity(v): return True\n", encoding="utf-8"
    )
    common = (
        "def canonical_finite_relational_structure(v): return v\n"
        "def finite_relational_countermodel(v): return None\n"
        "def finite_relational_denotation_key(v): return 'x'\n"
    )
    source_a = common + "def finite_relational_entailment(v): return 1 == 1\n"
    source_b = common + "def finite_relational_entailment(v): return 1 == 0\n"
    assert len(source_a.encode()) == len(source_b.encode())
    support = root / "finite_relational_logic.py"
    support.write_text(source_a, encoding="utf-8")
    timestamp_ns = 1_700_000_000_000_000_000
    os.utime(support, ns=(timestamp_ns, timestamp_ns))
    py_compile.compile(str(support), doraise=True)
    support.write_text(source_b, encoding="utf-8")
    os.utime(support, ns=(timestamp_ns, timestamp_ns))
    code = "import logic_oracle; assert logic_oracle.finite_relational_entailment(None) is False"
    completed = subprocess.run(
        [sys.executable, "-c", code], cwd=root,
        env={**os.environ, "PYTHONPATH": str(root)},
        text=True, capture_output=True, timeout=30, check=False,
    )
    assert completed.returncode == 0, completed.stderr


def test_support_source_is_manifest_bound():
    from scripts import english_generation_manifest as manifest

    path = "english_meaning_pipeline/scripts/finite_relational_logic.py"
    assert path in manifest.CORE_GENERATOR_SOURCE_PATHS
    records = manifest.describe_generator_sources(REPO_ROOT)
    record = next(item for item in records if item["path"] == path)
    assert record["sha256"] == hashlib.sha256((REPO_ROOT / path).read_bytes()).hexdigest()
