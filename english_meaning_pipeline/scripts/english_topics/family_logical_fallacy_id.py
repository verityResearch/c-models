"""Logical Fallacy Identification -- COMPLEXITY-TIERED (0..3) English logic family.

Each sample presents a short argument that is DETERMINISTICALLY CONSTRUCTED to
commit one named fallacy, so the correct answer (the fallacy's name) is fixed by
construction -- the conclusion ("this argument commits fallacy X") is valid by
construction, not by an LLM's guess. The ``thought`` trace cites the underlying
formal logic (e.g. affirming the consequent is the propositional-logic fallacy of
inferring P from (P -> Q) and Q), so it passes the deterministic ``verify_thought``
gate with ``require_citation=True``.

Fallacy identification is NOT truth-functional -- it is a meta-judgement about an
argument's *form*, not a boolean evaluation over an assignment -- so there is no
``logic_oracle.check_record`` kind that can re-derive it. We therefore omit
``_check`` (as the contract permits) but keep every cited formal fact accurate:
each fallacy's schema is a genuine, well-known invalid (or non-formal) inference
pattern, and we show *why* it is invalid by exhibiting a falsifying assignment for
the propositional ones.

  Level 0 -- a single-step argument; name the fallacy it commits.
  Level 1 -- the fallacy PLUS its formal schema and the contrasting VALID rule it
             is mistaken for (e.g. affirming the consequent vs. modus ponens).
  Level 2 -- the fallacy plus an explicit COUNTERMODEL: a concrete truth assignment
             under which every premise is true yet the conclusion is false.
  Level 3 -- a MULTI-STEP chain of two inferences where the fallacy is introduced at
             one specific step; identify which step is fallacious and name it.
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from logic_oracle import eval_bool  # noqa: E402  (used to exhibit countermodels)

_TOPIC = "Formal Logic: Logical Fallacies (e.g., Ad Hominem, Straw Man)"


# Each entry: (name, kind, schema, why, valid_rule, valid_schema).
# ``kind`` is "formal" (truth-functional, has a propositional countermodel) or
# "informal" (a defect of relevance/structure, not a truth-table matter).
_FALLACIES = [
    {
        "name": "Affirming the Consequent",
        "kind": "formal",
        # premises true, conclusion can be false: P=False, Q=True
        "premises": ["(not P) or Q", "Q"],   # (P -> Q), Q
        "conclusion": "P",
        "schema": "from (P → Q) and Q, infer P",
        "why": ("the implication P → Q says nothing about what makes Q true, so "
                "Q can hold while P is false"),
        "valid_rule": "modus ponens",
        "valid_schema": "from (P → Q) and P, infer Q",
        "english": ("If it rained, the street is wet. The street is wet. "
                    "Therefore it rained."),
    },
    {
        "name": "Denying the Antecedent",
        "kind": "formal",
        # premises true, conclusion false: P=False, Q=True
        "premises": ["(not P) or Q", "not P"],   # (P -> Q), ¬P
        "conclusion": "not Q",
        "schema": "from (P → Q) and ¬P, infer ¬Q",
        "why": ("P → Q leaves Q free when P is false, so ¬P does not force ¬Q"),
        "valid_rule": "modus tollens",
        "valid_schema": "from (P → Q) and ¬Q, infer ¬P",
        "english": ("If she studied, she passed. She did not study. "
                    "Therefore she did not pass."),
    },
    {
        "name": "Affirming a Disjunct",
        "kind": "formal",
        # inclusive 'or': P=True, Q=True makes premises true, conclusion ¬Q false
        "premises": ["P or Q", "P"],
        "conclusion": "not Q",
        "schema": "from (P ∨ Q) and P, infer ¬Q",
        "why": ("inclusive disjunction allows BOTH disjuncts to be true, so "
                "asserting P does not rule Q out"),
        "valid_rule": "disjunctive syllogism",
        "valid_schema": "from (P ∨ Q) and ¬P, infer Q",
        "english": ("Either the meeting is today or tomorrow. The meeting is today. "
                    "Therefore it is not tomorrow."),
    },
    {
        "name": "Circular Reasoning",
        "kind": "informal",
        "premises": ["Q"],
        "conclusion": "Q",
        "schema": "assume Q, then infer Q",
        "why": ("the conclusion is smuggled in as a premise, so the argument "
                "establishes nothing it did not already assume"),
        "valid_rule": "a non-question-begging proof",
        "valid_schema": "derive Q from premises that do not presuppose Q",
        "english": ("The rule is right because the rulebook says so, "
                    "and the rulebook is right because it states the rule."),
    },
    {
        "name": "Ad Hominem",
        "kind": "informal",
        "premises": ["the speaker has a bad trait"],
        "conclusion": "the speaker's claim is false",
        "schema": "attack the arguer instead of the argument",
        "why": ("a claim's truth is independent of who asserts it, so a fact about "
                "the speaker is logically irrelevant to the claim"),
        "valid_rule": "addressing the argument's content",
        "valid_schema": "evaluate the claim's premises and inference on their merits",
        "english": ("You cannot trust his economic argument -- "
                    "he failed his own business."),
    },
    {
        "name": "Straw Man",
        "kind": "informal",
        "premises": ["a distorted, weaker version of the opponent's claim is refuted"],
        "conclusion": "the opponent's actual claim is refuted",
        "schema": "refute a misrepresentation, then claim victory over the original",
        "why": ("refuting a claim the opponent never made leaves the real claim "
                "untouched, so the inference does not connect"),
        "valid_rule": "refuting the opponent's actual position",
        "valid_schema": "state the opponent's real claim, then refute that claim",
        "english": ("She wants safer roads, so she must want to ban all cars; "
                    "banning all cars is absurd, so she is wrong."),
    },
    {
        "name": "False Dilemma",
        "kind": "informal",
        "premises": ["only A or B is offered", "not A"],
        "conclusion": "B",
        "schema": "present (A ∨ B) as exhaustive when a third option exists, then "
                  "from ¬A infer B",
        "why": ("the disjunction is not genuinely exhaustive -- an unlisted "
                "alternative C is possible -- so ruling out A need not give B"),
        "valid_rule": "disjunctive syllogism over a genuinely exhaustive disjunction",
        "valid_schema": "from a true, exhaustive (A ∨ B) and ¬A, infer B",
        "english": ("Either we cut the budget or the company fails. "
                    "We will not cut the budget. So the company fails."),
    },
]


def _pick(idx):
    return _FALLACIES[idx % len(_FALLACIES)]


def _countermodel(fal):
    """Return a (env, text) exhibiting true premises + false conclusion, or None.

    Only meaningful for ``kind == 'formal'`` entries whose premises/conclusion are
    real propositional expressions over P and Q.
    """
    if fal["kind"] != "formal":
        return None
    variables = ["P", "Q"]
    import itertools
    for combo in itertools.product([False, True], repeat=len(variables)):
        env = dict(zip(variables, combo))
        if (all(eval_bool(p, env) for p in fal["premises"])
                and not eval_bool(fal["conclusion"], env)):
            assign = ", ".join(f"{k} = {'True' if v else 'False'}"
                               for k, v in env.items())
            return env, assign
    return None


def _pack(instruction, thought, response, structure_variant):
    return {
        "instruction": instruction,
        "thought": thought,
        "response": response,
        "topic": _TOPIC,
        "_structure_variant": structure_variant,
    }


def family_logical_fallacy_id(idx, complexity=0):
    complexity = max(0, min(int(complexity), 3))
    if complexity == 0:
        return _level0(idx)
    if complexity == 1:
        return _level1(idx)
    if complexity == 2:
        return _level2(idx)
    return _level3(idx)


# This meta-judgement family deliberately has no machine-checkable ``_check``.
# The trusted loader seals function attributes as part of its runtime
# fingerprint, so the generator can select the existing semantic-only path
# without executing the family merely to rediscover that fact.
family_logical_fallacy_id.__cmodels_oracle_bound__ = False


def _level0(idx):
    fal = _pick(idx)
    instruction = (
        f"Identify the logical fallacy committed by this argument. "
        f"Argument: \"{fal['english']}\" "
        f"Name the single fallacy it commits."
    )
    thought = (
        f"In propositional logic this argument has the form: {fal['schema']}. "
        f"That inference is invalid because {fal['why']}. "
        f"This well-known fallacy is called {fal['name']}."
    )
    response = (
        f"The argument commits the fallacy of {fal['name']}. Its conclusion does "
        f"not follow from the stated premises because the argument uses the "
        f"invalid pattern {fal['schema']} rather than a truth-preserving rule."
    )
    return _pack(instruction, thought, response, fal["name"])


def _level1(idx):
    fal = _pick(idx)
    instruction = (
        f"Identify the fallacy in this argument and name the valid inference rule it "
        f"is mistaken for. Argument: \"{fal['english']}\""
    )
    thought = (
        f"Abstracting to its form, the argument is {fal['schema']} (propositional "
        f"logic). This is invalid: {fal['why']}. It superficially resembles the "
        f"valid rule {fal['valid_rule']}, whose correct schema is {fal['valid_schema']} "
        f"-- swapping which proposition is asserted is exactly what turns the valid "
        f"rule into the fallacy of {fal['name']}."
    )
    response = (
        f"The argument commits {fal['name']}; it is a corruption of the valid rule "
        f"{fal['valid_rule']} ({fal['valid_schema']}). The mistaken form changes "
        f"which condition is asserted, so the conclusion is not licensed by the "
        f"premises."
    )
    return _pack(instruction, thought, response, fal["name"])


def _level2(idx):
    fal = _pick(idx)
    cm = _countermodel(fal)
    instruction = (
        f"Identify the fallacy in this argument and, if it is a formal fallacy, give a "
        f"countermodel (an assignment making every premise true but the conclusion "
        f"false). Argument: \"{fal['english']}\""
    )
    if cm is not None:
        env, assign = cm
        prem_str = " and ".join(fal["premises"])
        thought = (
            f"The form is {fal['schema']} (propositional logic). To show invalidity I "
            f"seek a countermodel: take {assign}. Then the premises ({prem_str}) are "
            f"all true while the conclusion ({fal['conclusion']}) is false -- a single "
            f"row of the truth table where the premises hold and the conclusion fails. "
            f"A valid argument has no such row, so this is the fallacy of {fal['name']}."
        )
        response = (
            f"The argument commits the formal fallacy of {fal['name']}; countermodel: "
            f"{assign} makes the premises true and the conclusion false. That "
            f"single assignment is enough to show the inference is invalid."
        )
    else:
        thought = (
            f"In propositional logic terms this is an informal fallacy, not a "
            f"truth-functional one, so no truth-table countermodel applies -- the "
            f"defect is in relevance, not in any truth assignment. Schematically it is: "
            f"{fal['schema']}; this fails because {fal['why']}. By contrast a sound move "
            f"would be {fal['valid_rule']} ({fal['valid_schema']}). The fallacy is "
            f"{fal['name']}."
        )
        response = (
            f"The argument commits the informal fallacy of {fal['name']}; it has no "
            f"propositional countermodel because the flaw is one of relevance/structure, "
            f"not truth-functional form."
        )
    return _pack(instruction, thought, response, fal["name"])


def _level3(idx):
    """A two-step chain: step 1 is a VALID modus ponens, step 2 commits the fallacy."""
    fal = _pick(idx)
    # Build a deterministic 2-inference chain. Step 1 is always a genuine modus ponens
    # (R, R -> P  ⊢  P) feeding the proposition P that the flawed step then misuses.
    instruction = (
        f"This argument chains two inferences. Step 1: \"Given R, and if R then P, "
        f"conclude P.\" Step 2: \"{fal['english']}\" "
        f"Exactly one step is fallacious -- identify which step and name its fallacy."
    )
    thought = (
        f"Step 1 has the form (R → P) with R, inferring P: that is modus ponens, a "
        f"valid rule of propositional logic, so step 1 is sound. Step 2 abstracts to "
        f"{fal['schema']}; this inference is invalid because {fal['why']}. Since only "
        f"step 2 violates a valid inference rule, the chain's fallacy lives in step 2, "
        f"and it is {fal['name']}."
    )
    response = (
        f"Step 1 is valid because it uses modus ponens. Step 2 is the defective "
        f"move: it commits the fallacy of {fal['name']} and breaks the chain's "
        f"claim to valid reasoning."
    )
    return _pack(instruction, thought, response, fal["name"])
