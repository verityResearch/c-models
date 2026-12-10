"""Independent finite-model checks and boundaries for legacy oracle records."""

import ast
import itertools
import os
import sys

import pytest


_ENG_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ENG_ROOT)
sys.path.insert(0, os.path.join(_ENG_ROOT, "scripts"))

import logic_oracle as oracle


@pytest.mark.parametrize("mode", ["boolean_eval", "tautology", "entailment"])
def test_boolean_oracle_matches_independent_sympy_reference(mode):
    sympy = pytest.importorskip("sympy", reason="independent symbolic audit reference")
    variables = ["P", "Q", "R"]
    symbols = sympy.symbols("P Q R")
    atoms = list(zip(variables, symbols)) + [("True", sympy.true), ("False", sympy.false)]
    terms = atoms + [(f"not ({text})", sympy.Not(value)) for text, value in atoms]
    formulas = terms + [
        (f"({left}) {word} ({right})", operation(a, b))
        for left, a in terms for right, b in terms
        for word, operation in [("and", sympy.And), ("or", sympy.Or)]
    ]
    assert len(formulas) == 210
    for index, (text, reference) in enumerate(formulas):
        if mode == "boolean_eval":
            for values in itertools.product([False, True], repeat=3):
                expected = bool(reference.xreplace(dict(zip(symbols, values))))
                record = {"kind": mode, "expr": text, "env": dict(zip(variables, values))}
                assert oracle.check_record({**record, "claim": expected}) is True, record
                assert oracle.check_record({**record, "claim": not expected}) is False, record
        elif mode == "tautology":
            expected = sympy.satisfiable(sympy.Not(reference)) is False
            record = {"kind": mode, "expr": text, "variables": variables}
            assert oracle.check_record({**record, "claim": expected}) is True, record
            assert oracle.check_record({**record, "claim": not expected}) is False, record
        else:
            second, second_reference = formulas[(index * 17 + 3) % len(formulas)]
            conclusion, conclusion_reference = formulas[(index * 37 + 11) % len(formulas)]
            expected = sympy.satisfiable(sympy.And(
                reference, second_reference, sympy.Not(conclusion_reference))) is False
            record = {"kind": mode, "premises": [text, second],
                      "conclusion": conclusion, "variables": variables}
            assert oracle.check_record({**record, "claim": expected}) is True, record
            assert oracle.check_record({**record, "claim": not expected}) is False, record


@pytest.mark.parametrize("figure", [1, 2, 3, 4])
def test_syllogism_claims_against_all_membership_models(figure):
    # Multiplicity is irrelevant to A/E/I/O. One representative per occupied
    # S/P/M membership region covers every interpretation, including empty terms.
    models = []
    for occupied in range(1, 256):
        universe = {region for region in range(8) if occupied & (1 << region)}
        models.append([{region for region in universe if region & (1 << bit)}
                       for bit in range(3)])

    def statement(kind, subject, predicate):
        if kind == "A":
            return subject <= predicate
        if kind == "E":
            return subject.isdisjoint(predicate)
        if kind == "I":
            return bool(subject & predicate)
        return bool(subject - predicate)

    for letters in itertools.product("AEIO", repeat=3):
        expected = True
        for subject, predicate, middle in models:
            major, minor = {
                1: ((middle, predicate), (subject, middle)),
                2: ((predicate, middle), (subject, middle)),
                3: ((middle, predicate), (middle, subject)),
                4: ((predicate, middle), (middle, subject)),
            }[figure]
            if (statement(letters[0], *major) and statement(letters[1], *minor)
                    and not statement(letters[2], subject, predicate)):
                expected = False
                break
        record = {"kind": "syllogism", "mood": "".join(letters), "figure": figure}
        assert oracle.check_record({**record, "claim": expected}) is True, record
        assert oracle.check_record({**record, "claim": not expected}) is False, record


@pytest.mark.parametrize("outer,inner", list(itertools.product(["forall", "exists"], repeat=2)))
def test_nested_quantifiers_against_all_three_variable_truth_tables(outer, inner):
    assignments = list(itertools.product([False, True], repeat=3))
    reduce_outer = all if outer == "forall" else any
    reduce_inner = all if inner == "forall" else any
    for mask in range(256):
        table = {values: bool(mask & (1 << index)) for index, values in enumerate(assignments)}
        clauses = ["(" + " and ".join(name if value else f"not {name}"
                   for name, value in zip(["P", "Q", "R"], values)) + ")"
                   for values in assignments if table[values]]
        body = " or ".join(clauses) if clauses else "False"
        # Matrix reduction is independent of expression parsing. R is universally
        # closed outside both quantifiers, not chosen afresh inside them.
        expected = all(reduce_outer(reduce_inner(table[p, q, r] for q in [False, True])
                                    for p in [False, True]) for r in [False, True])
        record = {"kind": "nested_quantifier", "outer_q": outer, "outer_var": "P",
                  "inner_q": inner, "inner_var": "Q", "other_vars": ["R"], "body": body}
        assert oracle.check_record({**record, "claim": expected}) is True, record
        assert oracle.check_record({**record, "claim": not expected}) is False, record


@pytest.mark.parametrize("system", ["K", "T", "S4", "S5"])
def test_modal_table_against_frames_up_to_three_worlds(system):
    # Independent set semantics; frame conditions and formulas:
    # https://plato.stanford.edu/entries/logic-modal/#ModAxiConFra
    # Bounded evidence only: no claim of completeness for arbitrary formulas.
    valid = dict.fromkeys(["K", "T", "4", "5", "B", "D"], True)
    frame_count = 0
    for size in [1, 2, 3]:
        worlds = set(range(size))
        edges = list(itertools.product(range(size), repeat=2))
        valuations = [{w for w in worlds if mask & (1 << w)} for mask in range(1 << size)]
        for mask in range(1 << len(edges)):
            relation = {edge for bit, edge in enumerate(edges) if mask & (1 << bit)}
            reflexive = all((w, w) in relation for w in worlds)
            transitive = all((a, c) in relation for a, b in relation
                             for b2, c in relation if b == b2)
            symmetric = all((b, a) in relation for a, b in relation)
            if system != "K" and not reflexive:
                continue
            if system in ["S4", "S5"] and not transitive:
                continue
            if system == "S5" and not symmetric:
                continue
            frame_count += 1
            successors = {w: {v for u, v in relation if u == w} for w in worlds}

            def box(proposition):
                return {w for w in worlds if successors[w] <= proposition}

            def diamond(proposition):
                return {w for w in worlds if successors[w] & proposition}

            for p in valuations:
                bp, dp = box(p), diamond(p)
                holds = {"T": bp <= p, "4": bp <= box(bp),
                         "5": dp <= box(dp), "B": p <= box(dp), "D": bp <= dp}
                for axiom, outcome in holds.items():
                    valid[axiom] &= outcome
                for q in valuations:
                    valid["K"] &= box((worlds - p) | q) <= ((worlds - bp) | box(q))
    assert frame_count > 0
    for axiom, expected in valid.items():
        record = {"kind": "modal_axiom", "axiom": axiom, "system": system}
        assert oracle.check_record({**record, "claim": expected}) is True, record
        assert oracle.check_record({**record, "claim": not expected}) is False, record


def _tautology(*, expr="P or not P", variables=None):
    return {
        "kind": "tautology",
        "expr": expr,
        "variables": ["P"] if variables is None else variables,
        "claim": True,
    }


def test_variable_cap_rejects_before_enumeration(monkeypatch):
    def forbidden(_variables):
        raise AssertionError("over-cap record reached model enumeration")

    monkeypatch.setattr(oracle, "_assignments", forbidden)
    limit = oracle.MAX_BOOLEAN_VARIABLES
    with pytest.raises(ValueError, match=fr"exceeds {limit} variables"):
        oracle.check_record(_tautology(
            expr="True",
            variables=[f"v{index}" for index in range(limit + 1)],
        ))


def test_expression_and_work_caps_reject_before_enumeration(monkeypatch):
    def forbidden(_variables):
        raise AssertionError("over-cap record reached model enumeration")

    monkeypatch.setattr(oracle, "_assignments", forbidden)
    cases = (
        (_tautology(expr="P" + " " * 512), "exceeds 512 characters"),
        (_tautology(expr=" or ".join(["P"] * 70)), "AST nodes exceed 128"),
        (_tautology(expr="not (" * 33 + "P" + ")" * 33),
         "AST depth exceeds 32"),
    )
    for record, message in cases:
        with pytest.raises(ValueError, match=message):
            oracle.check_record(record)

    monkeypatch.setattr(oracle, "MAX_BOOLEAN_WORK_UNITS", 100)
    with pytest.raises(ValueError, match="work .* exceeds 100"):
        oracle.check_record(_tautology(
            expr="P",
            variables=["P", "Q", "R", "S", "T", "U"],
        ))


def test_entailment_parses_each_formula_once(monkeypatch):
    calls = 0
    real_parse = ast.parse

    def counted_parse(*args, **kwargs):
        nonlocal calls
        calls += 1
        return real_parse(*args, **kwargs)

    monkeypatch.setattr(oracle.ast, "parse", counted_parse)
    assert oracle.entails(
        ["P", "(not P) or Q"], "Q", ["P", "Q"]
    ) is True
    assert calls == 3


def test_shape_validation_never_enumerates_truth_models(monkeypatch):
    def forbidden(_variables):
        raise AssertionError("shape validation enumerated truth assignments")

    monkeypatch.setattr(oracle, "_assignments", forbidden)
    records = (
        _tautology(),
        {
            "kind": "entailment",
            "premises": ["P", "(not P) or Q"],
            "conclusion": "Q",
            "variables": ["P", "Q"],
            "claim": True,
        },
        {
            "kind": "nested_quantifier",
            "outer_q": "forall",
            "outer_var": "x",
            "inner_q": "exists",
            "inner_var": "y",
            "body": "x or y",
            "other_vars": [],
            "claim": True,
        },
    )
    assert all(oracle.validate_record_shape(record) for record in records)


@pytest.mark.parametrize(
    "evaluate",
    (
        lambda: oracle.is_tautology("P or not P", ["P"]),
        lambda: oracle.nested_quantifier_eval(
            "forall", "x", "exists", "y", "x or y", ["z"]
        ),
    ),
)
def test_enumerating_oracles_parse_expression_once(monkeypatch, evaluate):
    calls = 0
    real_parse = ast.parse

    def counted_parse(*args, **kwargs):
        nonlocal calls
        calls += 1
        return real_parse(*args, **kwargs)

    monkeypatch.setattr(oracle.ast, "parse", counted_parse)
    assert isinstance(evaluate(), bool)
    assert calls == 1


@pytest.mark.parametrize(
    "record, message",
    (
        ({"kind": "boolean_eval", "expr": "P", "env": {"P": 1},
          "claim": True}, "JSON boolean"),
        ({"kind": "tautology", "expr": "P", "variables": ("P",),
          "claim": True}, "JSON list"),
        (_tautology(variables=["P", "P"]), "duplicate variable"),
        (_tautology(expr="Q"), "undeclared variables"),
        ({"kind": "entailment", "premises": ["P"] * 9,
          "conclusion": "P", "variables": ["P"], "claim": True},
         "exceeds 8 formulas"),
        ({"kind": "nested_quantifier", "outer_q": "forall",
          "outer_var": "x", "inner_q": "exists", "inner_var": "x",
          "body": "x", "claim": True}, "must be distinct"),
        ({"kind": "nested_quantifier", "outer_q": "forall",
          "outer_var": "x", "inner_q": "exists", "inner_var": "y",
          "body": "z", "claim": True}, "undeclared variables"),
        ({"kind": "syllogism", "mood": "AAA", "figure": "1",
          "claim": True}, "figure must be an integer"),
        ({"kind": "modal_axiom", "axiom": "T", "system": "S4",
          "claim": True, "extra": False}, "fields are malformed"),
    ),
)
def test_legacy_records_reject_malformed_schema(record, message):
    with pytest.raises(ValueError, match=message):
        oracle.check_record(record)


@pytest.mark.parametrize(
    "kind, record",
    (
        ("boolean_eval", {"kind": "boolean_eval", "expr": "P",
                          "env": {"P": True}, "claim": True}),
        ("tautology", _tautology()),
        ("entailment", {"kind": "entailment", "premises": ["P"],
                        "conclusion": "P", "variables": ["P"],
                        "claim": True}),
        ("syllogism", {"kind": "syllogism", "mood": "AAA",
                       "figure": 1, "claim": True}),
        ("nested_quantifier", {"kind": "nested_quantifier",
                               "outer_q": "forall", "outer_var": "x",
                               "inner_q": "exists", "inner_var": "y",
                               "body": "y", "claim": True}),
        ("modal_axiom", {"kind": "modal_axiom", "axiom": "T",
                         "system": "S4", "claim": True}),
    ),
)
def test_legacy_exact_schemas_accept_valid_records(kind, record):
    assert record["kind"] == kind
    assert oracle.check_record(record) is True
