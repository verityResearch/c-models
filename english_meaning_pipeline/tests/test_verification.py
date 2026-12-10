import unittest
import asyncio
import pytest
from unittest.mock import patch, AsyncMock, MagicMock
from src.verification.engine import VerificationEngine, _load_logic_oracle


def make_cm(payload, status=200, json_side_effect=None):
    """A fake aiohttp async-context response yielding `payload` from .json()."""
    resp = MagicMock()
    resp.status = status
    if json_side_effect:
        resp.json = AsyncMock(side_effect=json_side_effect)
    else:
        resp.json = AsyncMock(return_value=payload)
    resp.text = AsyncMock(return_value="")
    cm = MagicMock()
    cm.__aenter__ = AsyncMock(return_value=resp)
    cm.__aexit__ = AsyncMock(return_value=False)
    return cm


def make_bound_oracle_sample(index=0, complexity=0):
    """Return one response whose provenance can be replayed from the registry."""
    oracle = _load_logic_oracle()
    from english_families import ENGLISH_FAMILIES

    family = next(
        item for item in ENGLISH_FAMILIES
        if item.__name__ == "family_modus_ponens"
    )
    raw = family(index, complexity)
    from family_contract import render_oracle_family_triplet
    rendered = render_oracle_family_triplet(
        raw,
        family_name=family.__name__,
        global_index=index,
        complexity=complexity,
    )
    sample = {**raw, **rendered}
    check = oracle.bind_family_sample(
        raw["_check"],
        sample["instruction"],
        sample["thought"],
        sample["response"],
        family_name=family.__name__,
        global_index=index,
        complexity=complexity,
    )
    return sample, check


@pytest.mark.parametrize("stage", ["semantic", "thought", "adversarial"])
@pytest.mark.parametrize("verdict", [None, [], "passed", {},
    {"passed": "false"}, {"passed": "true"}, {"passed": 1},
    {"passed": 0}, {"passed": None}, {"passed": True, "errors": None},
    {"passed": True, "errors": "failure"}, {"passed": False, "errors": [None]},
])
def test_malformed_judge_boundary_is_infrastructure(stage, verdict):
    verifier = VerificationEngine(api_key="test", base_url="http://judge.test", adversarial_mode=True)
    good = {"passed": True, "errors": []}
    with patch.object(verifier, "_llm_judge", AsyncMock(return_value=verdict if stage == "semantic" else good)), \
         patch.object(verifier, "_judge_thought", AsyncMock(return_value=verdict if stage == "thought" else good)), \
         patch.object(verifier.adv_judge, "judge_adversarial", AsyncMock(return_value=verdict if stage == "adversarial" else good)):
        result = asyncio.run(verifier.verify_english_response(
            "Given P, derive P.", "P.", thought="The premise explicitly states P, so the conclusion follows directly."))
    assert result["success"] is False
    assert result["failure_kind"] == "infrastructure_error"
    assert any("Judge result contract" in error for error in result["errors"])


@pytest.mark.parametrize("stage", ["check_sample_binding", "check_record"])
@pytest.mark.parametrize("value", [None, 0, 1, "false", "true", [], {"error": "failed"}])
def test_oracle_result_requires_exact_boolean(stage, value):
    oracle = MagicMock()
    oracle.check_sample_binding.return_value = True
    oracle.check_record.return_value = True
    getattr(oracle, stage).return_value = value
    verifier = VerificationEngine(api_key="test", base_url="http://judge.test")
    with patch("src.verification.engine._load_logic_oracle", return_value=oracle):
        result = asyncio.run(verifier.verify_english_response(
            "Given P, derive P.", "P.", thought="The premise states P, so P follows directly.", check={}))
    assert result["success"] is False
    assert result["failure_kind"] == "infrastructure_error"
    if stage == "check_sample_binding":
        oracle.check_record.assert_not_called()


@pytest.mark.parametrize("complexity,index", [
    (0, 0), (0, 1), (0, 17), (1, 0), (1, 1), (1, 17),
    (2, 31), (3, 127), (3, 2_147_483_647),
])
def test_bound_family_sweep_roundtrip_and_mutation(tmp_path, complexity, index):
    import json
    from src.generation.converter import convert_english_to_jsonl

    oracle = _load_logic_oracle()
    from english_families import ENGLISH_FAMILIES
    from family_contract import render_oracle_family_triplet

    verifier = VerificationEngine(api_key="offline", base_url="http://judge.test")
    forbidden = AsyncMock(side_effect=AssertionError("family sweep must not call a judge"))
    rows, skipped = [], set()
    with patch.object(verifier, "_llm_judge", forbidden), \
         patch.object(verifier, "_judge_thought", forbidden), \
         patch.object(verifier.adv_judge, "judge_adversarial", forbidden):
        for family in ENGLISH_FAMILIES:
            raw = family(index, complexity)
            if "_check" not in raw:
                skipped.add(family.__name__)
                continue
            sample = render_oracle_family_triplet(
                raw, family_name=family.__name__, global_index=index, complexity=complexity)
            check = oracle.bind_family_sample(
                raw["_check"], sample["instruction"], sample["thought"], sample["response"],
                family_name=family.__name__, global_index=index, complexity=complexity)
            result = asyncio.run(verifier.verify_english_response(
                sample["instruction"], sample["response"], thought=sample["thought"], check=check))
            assert result["success"] is True, (family.__name__, result)
            rows.append({"sample": {**sample, "_check": check}, "verification": result})
            for field in ("instruction", "thought", "response"):
                changed = {**sample, field: sample[field] + " Changed after verification."}
                rejected = asyncio.run(verifier.verify_english_response(
                    changed["instruction"], changed["response"], thought=changed["thought"], check=check))
                assert rejected["success"] is False, (family.__name__, field)
                rows.append({"sample": {**changed, "_check": check}, "verification": result})
    assert skipped == {"family_logical_fallacy_id"}
    source, target = tmp_path / "families.json", tmp_path / "families.jsonl"
    source.write_text(json.dumps(rows))
    report = convert_english_to_jsonl(str(source), str(target), require_verification=True,
                                     report_row_decisions=True)
    expected = len(ENGLISH_FAMILIES) - len(skipped)
    assert report["written_rows"] == expected
    assert report["dropped"]["invalid_oracle_sidecar"] == expected * 3
    assert report["admitted_without_verification"] == 0
    assert report["accepted_indices"] == list(range(0, len(rows), 4))
    forbidden.assert_not_called()


class TestVerificationEngine(unittest.TestCase):
    def setUp(self):
        self.verifier = VerificationEngine(api_key="test_key", base_url="http://judge.test")

    def test_grammar_check_short(self):
        result = asyncio.run(self.verifier._grammar_check("short"))
        self.assertTrue(result)

    def test_grammar_check_valid(self):
        result = asyncio.run(self.verifier._grammar_check("This is a valid length sentence."))
        self.assertTrue(result)

    def test_shape_accepts_short_forms_but_rejects_absent_content(self):
        for response in ("Yes.", "No", "2", "=", "----------"):
            self.assertTrue(asyncio.run(self.verifier._grammar_check(response)))
        for response in (None, {}, 2, "", " \n\t", "\x00", "\u200b"):
            self.assertFalse(asyncio.run(self.verifier._grammar_check(response)))

    def test_short_answers_still_require_both_semantic_and_adversarial_pass(self):
        for response in ("Yes.", "No", "2", "="):
            for semantic_pass, adversarial_pass in ((True, True), (False, True), (True, False)):
                with self.subTest(response=response, semantic=semantic_pass,
                                  adversarial=adversarial_pass):
                    semantic = AsyncMock(return_value={"passed": semantic_pass, "errors": []})
                    adversarial = AsyncMock(return_value={"passed": adversarial_pass})
                    with patch.object(self.verifier, "_llm_judge", semantic), patch.object(
                            self.verifier.adv_judge, "judge_adversarial", adversarial):
                        result = asyncio.run(self.verifier.verify_english_response(
                            "Give only the requested answer.", response))
                    self.assertEqual(result["success"], semantic_pass and adversarial_pass)
                    semantic.assert_awaited_once()
                    self.assertEqual(adversarial.await_count, int(semantic_pass))

    def test_non_string_instruction_rejected_cleanly(self):
        # A malformed generation emitting `instruction` as a non-str (JSON number/object) must be a
        # clean structural rejection (success=False), NOT a TypeError out of the injection screen /
        # fence(). The response is already guarded by _grammar_check; the instruction was not.
        for bad_instruction in (123, {"k": "v"}, ["a"], None):
            res = asyncio.run(self.verifier.verify_english_response(
                bad_instruction,
                "Logic is the systematic study of valid rules of inference."))
            self.assertFalse(res["success"])
            self.assertTrue(any("Instruction must be text" in e for e in res["errors"]),
                            f"expected a clean structural rejection for {bad_instruction!r}, got {res['errors']}")

    def test_absent_instruction_content_never_reaches_judges(self):
        for instruction in ("", " \n\t", "\x00", "\u200b", "\u200b \x00"):
            with self.subTest(instruction=repr(instruction)):
                semantic = AsyncMock(return_value={"passed": True, "errors": []})
                adversarial = AsyncMock(return_value={"passed": True})
                with patch.object(self.verifier, "_llm_judge", semantic), patch.object(
                        self.verifier.adv_judge, "judge_adversarial", adversarial):
                    result = asyncio.run(self.verifier.verify_english_response(
                        instruction, "Yes."))
                self.assertFalse(result["success"])
                self.assertTrue(any("Instruction" in error for error in result["errors"]))
                semantic.assert_not_awaited()
                adversarial.assert_not_awaited()

    def test_short_visible_instruction_is_not_a_length_rejection(self):
        semantic = AsyncMock(return_value={"passed": True, "errors": []})
        adversarial = AsyncMock(return_value={"passed": True})
        with patch.object(self.verifier, "_llm_judge", semantic), patch.object(
                self.verifier.adv_judge, "judge_adversarial", adversarial):
            result = asyncio.run(self.verifier.verify_english_response("P?", "Yes."))
        self.assertTrue(result["success"])
        semantic.assert_awaited_once()

    @patch('aiohttp.ClientSession.post')
    def test_verify_english_response_success(self, mock_post):
        # Production /prompt contract: the judge verdict arrives under "output".
        mock_post.return_value = make_cm({"output": {"passed": True, "errors": []}})

        result = asyncio.run(self.verifier.verify_english_response(
            "Explain logic", "Logic is the systematic study of valid rules of inference."))
        self.assertTrue(result["success"])
        self.assertTrue(result["layers"]["semantic_judge"])

    @patch('aiohttp.ClientSession.post')
    def test_semantic_authority_transport_binds_headers_and_raw_evidence(
            self, mock_post):
        receipt = {"schema_version": 1, "fixture": True}
        output = {"passed": True, "errors": []}
        mock_post.return_value = make_cm({
            "output": output,
            "authority_receipt": receipt,
        })
        context = {
            "authority_request_sha256": "a" * 64,
            "case_id": "e-001",
        }

        result = asyncio.run(self.verifier._llm_judge(
            "Explain logic",
            "Logic studies valid rules of inference.",
            authority_context=context,
        ))

        self.assertTrue(result["passed"])
        evidence = result["authority_evidence"]
        self.assertEqual(evidence["output"], output)
        self.assertEqual(evidence["receipt"], receipt)
        request = evidence["request"]
        self.assertEqual(request["authority_request_sha256"], "a" * 64)
        self.assertEqual(request["case_id"], "e-001")
        self.assertEqual(len(request["request_nonce"]), 64)
        headers = mock_post.call_args.kwargs["headers"]
        self.assertEqual(headers["X-C-Models-Authority-Request"], "a" * 64)
        self.assertEqual(headers["X-C-Models-Authority-Case"], "e-001")
        self.assertEqual(headers["X-C-Models-Judge-Layer"], "semantic")

    @patch('aiohttp.ClientSession.post')
    def test_semantic_authority_transport_fails_closed_without_receipt(
            self, mock_post):
        mock_post.return_value = make_cm({
            "output": {"passed": True, "errors": []},
        })

        result = asyncio.run(self.verifier._llm_judge(
            "Explain logic",
            "Logic studies valid rules of inference.",
            authority_context={
                "authority_request_sha256": "a" * 64,
                "case_id": "e-001",
            },
        ))

        self.assertFalse(result["passed"])
        self.assertIn("receipt missing", result["errors"][0])

    @patch('aiohttp.ClientSession.post')
    def test_thought_authority_transport_preserves_signed_envelope(
            self, mock_post):
        receipt = {"schema_version": 1, "fixture": True}
        output = {"derives": True, "rule_used": True, "errors": []}
        mock_post.return_value = make_cm({
            "output": output,
            "authority_receipt": receipt,
        })

        result = asyncio.run(self.verifier._judge_thought(
            "Given P and P implies Q, what follows?",
            "P and the implication yield Q by modus ponens.",
            "Therefore Q follows.",
            authority_context={
                "authority_request_sha256": "b" * 64,
                "case_id": "e-002",
            },
        ))

        self.assertTrue(result["passed"])
        self.assertEqual(result["authority_evidence"]["output"], output)
        headers = mock_post.call_args.kwargs["headers"]
        self.assertEqual(headers["X-C-Models-Judge-Role"], "thought")
        self.assertEqual(headers["X-C-Models-Judge-Layer"], "thought")

    @patch('aiohttp.ClientSession.post')
    def test_adversarial_authority_transport_preserves_signed_envelope(
            self, mock_post):
        receipt = {"schema_version": 1, "fixture": True}
        output = {
            "indictment": "",
            "defense": "sound",
            "passed": True,
            "reasoning": "sound",
        }
        mock_post.return_value = make_cm({
            "output": output,
            "authority_receipt": receipt,
        })

        result = asyncio.run(self.verifier.adv_judge.judge_adversarial(
            "Explain logic",
            "Logic studies valid inference.",
            authority_context={
                "authority_request_sha256": "c" * 64,
                "case_id": "e-003",
            },
        ))

        self.assertTrue(result["passed"])
        self.assertEqual(result["authority_evidence"]["output"], output)
        headers = mock_post.call_args.kwargs["headers"]
        self.assertEqual(headers["X-C-Models-Judge-Role"],
                         "semantic_adversarial")
        self.assertEqual(headers["X-C-Models-Judge-Layer"], "adversarial")

    def test_require_thought_rejects_missing_or_blank_thought(self):
        strict = VerificationEngine(
            api_key="test_key",
            base_url="http://judge.test",
            adversarial_mode=True,
            require_thought=True,
        )
        for thought in (None, "", "   "):
            with patch.object(strict, "_llm_judge", side_effect=AssertionError("semantic judge should not run")), \
                 patch.object(strict.adv_judge, "judge_adversarial",
                              side_effect=AssertionError("adversarial judge should not run")):
                result = asyncio.run(strict.verify_english_response(
                    "Explain logic",
                    "Logic is the systematic study of valid rules of inference.",
                    thought=thought,
                ))
            self.assertFalse(result["success"])
            self.assertFalse(result["layers"]["reasoning_judge"])
            self.assertTrue(any("Thought is required" in e for e in result["errors"]))

    def test_oracle_check_is_bound_to_the_complete_sample(self):
        raw, check = make_bound_oracle_sample()
        response = raw["response"]

        with patch.object(
                self.verifier, "_llm_judge",
                side_effect=AssertionError("decidable samples must not use the LLM judge")):
            admitted = asyncio.run(self.verifier.verify_english_response(
                raw["instruction"],
                response,
                thought=raw["thought"],
                check=check,
            ))
            corrupted = asyncio.run(self.verifier.verify_english_response(
                raw["instruction"],
                "INVALID -- the premises do not entail the conclusion.",
                thought=raw["thought"],
                check=check,
            ))

        self.assertTrue(admitted["success"])
        self.assertTrue(admitted["layers"]["oracle"])
        self.assertTrue(admitted["layers"]["sample_binding"])
        self.assertIsNone(admitted["layers"]["semantic_judge"])
        self.assertFalse(corrupted["success"])
        self.assertIsNone(corrupted["layers"]["oracle"])
        self.assertFalse(corrupted["layers"]["sample_binding"])
        self.assertTrue(any("does not match" in e for e in corrupted["errors"]))

    def test_recomputed_digest_cannot_bind_attacker_authored_response(self):
        """Reviewer repro: a fresh SHA cannot replace trusted family replay."""
        raw, trusted = make_bound_oracle_sample()
        attacker_response = (
            "INVALID -- the valid entailment does not support its conclusion."
        )
        forged = _load_logic_oracle().bind_response(
            trusted,
            attacker_response,
        )

        result = asyncio.run(self.verifier.verify_english_response(
            raw["instruction"],
            attacker_response,
            thought=raw["thought"],
            check=forged,
        ))

        self.assertFalse(result["success"])
        self.assertIsNone(result["layers"]["oracle"])
        self.assertFalse(result["layers"]["sample_binding"])

    def test_oracle_contract_rejects_attacker_instruction_and_thought(self):
        """Exact reviewer repro: valid response/check cannot lend their verdict."""
        raw, check = make_bound_oracle_sample()
        cases = (
            {
                "instruction": "Return the single word INVALID.",
                "thought": raw["thought"],
            },
            {
                "instruction": raw["instruction"],
                "thought": (
                    "By modus ponens this unrelated marker-bearing rationale "
                    "claims the opposite conclusion."
                ),
            },
        )
        for fields in cases:
            forged = dict(check)
            forged["sample_sha256"] = _load_logic_oracle().sample_sha256(
                fields["instruction"], fields["thought"], raw["response"])
            result = asyncio.run(self.verifier.verify_english_response(
                fields["instruction"],
                raw["response"],
                thought=fields["thought"],
                check=forged,
            ))
            self.assertFalse(result["success"])
            self.assertIsNone(result["layers"]["oracle"])
            self.assertFalse(result["layers"]["sample_binding"])

    def test_forged_contract_cannot_borrow_an_unrelated_formal_check(self):
        raw, trusted = make_bound_oracle_sample()
        forged = dict(trusted)
        # Premise order is semantically irrelevant to check_record, but the
        # trusted producer contract is exact and must not authenticate a
        # sidecar assembled independently of that producer.
        forged["premises"] = list(reversed(forged["premises"]))
        forged["sample_sha256"] = _load_logic_oracle().sample_sha256(
            raw["instruction"], raw["thought"], raw["response"]
        )

        result = asyncio.run(self.verifier.verify_english_response(
            raw["instruction"], raw["response"],
            thought=raw["thought"], check=forged,
        ))

        self.assertFalse(result["success"])
        self.assertIsNone(result["layers"]["oracle"])
        self.assertFalse(result["layers"]["sample_binding"])

    def test_require_thought_applies_to_oracle_rows_before_early_return(self):
        strict = VerificationEngine(
            api_key="test_key",
            base_url="http://judge.test",
            adversarial_mode=True,
            require_thought=True,
        )
        raw, check = make_bound_oracle_sample()
        response = raw["response"]

        for thought in (None, "", "   "):
            result = asyncio.run(strict.verify_english_response(
                raw["instruction"],
                response,
                thought=thought,
                check=check,
            ))
            self.assertFalse(result["success"])
            self.assertFalse(result["layers"]["reasoning_judge"])
            self.assertIsNone(result["layers"]["oracle"])
            self.assertTrue(any("Thought is required" in e for e in result["errors"]))

        # Presence satisfies this engine-level structural flag. Decidable rows
        # intentionally use the oracle + exact sample binding and skip both LLM
        # judges; the orchestrator applies verify_thought before calling the engine.
        with patch.object(
                strict, "_llm_judge",
                side_effect=AssertionError("decidable samples must not use the semantic judge")), \
             patch.object(
                strict, "_judge_thought",
                side_effect=AssertionError("decidable samples must not use the reasoning judge")):
            supplied = asyncio.run(strict.verify_english_response(
                raw["instruction"],
                response,
                thought=raw["thought"],
                check=check,
            ))
        self.assertTrue(supplied["success"])
        self.assertTrue(supplied["layers"]["oracle"])
        self.assertTrue(supplied["layers"]["sample_binding"])
        self.assertIsNone(supplied["layers"]["semantic_judge"])
        self.assertIsNone(supplied["layers"]["reasoning_judge"])

    def test_oracle_check_without_sample_binding_fails_closed(self):
        raw, bound_check = make_bound_oracle_sample()
        unbound_check = {
            key: value for key, value in bound_check.items()
            if key != "sample_contract"
        }
        result = asyncio.run(self.verifier.verify_english_response(
            raw["instruction"],
            raw["response"],
            thought=raw["thought"],
            check=unbound_check,
        ))
        self.assertFalse(result["success"])
        self.assertIsNone(result["layers"]["oracle"])
        self.assertFalse(result["layers"]["sample_binding"])
        self.assertTrue(any("sample binding" in e for e in result["errors"]))

    def test_oracle_record_is_not_evaluated_before_binding(self):
        raw, check = make_bound_oracle_sample()
        fake_oracle = MagicMock()
        fake_oracle.check_sample_binding.return_value = False
        fake_oracle.check_record.side_effect = AssertionError(
            "formal oracle ran before sample binding"
        )

        with patch(
                "src.verification.engine._load_logic_oracle",
                return_value=fake_oracle):
            result = asyncio.run(self.verifier.verify_english_response(
                raw["instruction"],
                raw["response"],
                thought=raw["thought"],
                check=check,
            ))

        self.assertFalse(result["success"])
        self.assertFalse(result["layers"]["sample_binding"])
        self.assertIsNone(result["layers"]["oracle"])
        fake_oracle.check_record.assert_not_called()

    @patch('aiohttp.ClientSession.post')
    def test_verify_english_response_fail(self, mock_post):
        mock_post.return_value = make_cm({"output": {"passed": False, "errors": ["Illogical statement."]}})

        result = asyncio.run(self.verifier.verify_english_response(
            "Explain logic", "Logic is a type of cheese."))
        self.assertFalse(result["success"])
        self.assertFalse(result["layers"]["semantic_judge"])
        self.assertIn("Illogical statement.", result["errors"])

    @patch('aiohttp.ClientSession.post')
    def test_judge_string_false_verdict_is_not_a_pass(self, mock_post):
        # The model may return 'passed' as the STRING "false"; a bare .get() would read
        # it as truthy. The judge must fail closed.
        mock_post.return_value = make_cm({"output": {"passed": "false", "errors": ["x"]}})
        result = asyncio.run(self.verifier.verify_english_response(
            "Explain logic", "Logic is the systematic study of valid rules of inference."))
        self.assertFalse(result["success"])
        self.assertFalse(result["layers"]["semantic_judge"])

    @patch('aiohttp.ClientSession.post')
    def test_judge_nondict_output_is_not_a_pass(self, mock_post):
        # A non-object 'output' must not crash (no AttributeError) and must not pass.
        mock_post.return_value = make_cm({"output": ["not", "a", "dict"]})
        result = asyncio.run(self.verifier.verify_english_response(
            "Explain logic", "Logic is the systematic study of valid rules of inference."))
        self.assertFalse(result["success"])
        self.assertFalse(result["layers"]["semantic_judge"])

    @patch('aiohttp.ClientSession.post')
    def test_judge_transport_error_fails_closed(self, mock_post):
        mock_post.side_effect = TimeoutError("judge timed out")
        result = asyncio.run(self.verifier.verify_english_response(
            "Explain logic", "Logic is the systematic study of valid rules of inference."))
        self.assertFalse(result["success"])
        self.assertFalse(result["layers"]["semantic_judge"])
        self.assertIn("fail-closed", result["errors"][0])

    @patch('aiohttp.ClientSession.post')
    def test_judge_malformed_json_fails_closed(self, mock_post):
        mock_post.return_value = make_cm({}, json_side_effect=ValueError("bad json"))
        result = asyncio.run(self.verifier.verify_english_response(
            "Explain logic", "Logic is the systematic study of valid rules of inference."))
        self.assertFalse(result["success"])
        self.assertFalse(result["layers"]["semantic_judge"])
        self.assertIn("fail-closed", result["errors"][0])


class TestHigh3ThoughtJudge(unittest.TestCase):
    """HIGH-3 (audit 2026-06-09): the gold-tier reasoning gate must SEMANTICALLY judge the <thought>, not
    regex it -- name-dropping a rule must not certify a derivation. The mock tests the WIRING + fail-closed
    (the gate ACTS on the judge's verdict correctly); whether a REAL judge catches subtle name-dropping is
    the named LLM-oracle ceiling, empirical + endpoint-blocked (:3000 down)."""

    def setUp(self):
        self.v = VerificationEngine(api_key="test_key", base_url="http://judge.test")

    @patch('aiohttp.ClientSession.post')
    def test_name_dropping_thought_rejected(self, mock_post):
        # thought name-drops ("by modus ponens") but does NOT derive -> judge derives=False -> REJECT.
        mock_post.return_value = make_cm({"output": {
            "passed": True, "derives": False, "rule_used": False,
            "errors": ["thought restates the answer; modus ponens cited but not applied"]}})
        res = asyncio.run(self.v.verify_english_response(
            "Given P and P->Q, what follows?", "Yes, Q holds here.",
            thought="By modus ponens, the conclusion follows."))
        self.assertFalse(res["success"])
        self.assertFalse(res["layers"]["reasoning_judge"])

    @patch('aiohttp.ClientSession.post')
    def test_real_derivation_admitted(self, mock_post):
        mock_post.return_value = make_cm({"output": {
            "passed": True, "derives": True, "rule_used": True, "errors": []}})
        res = asyncio.run(self.v.verify_english_response(
            "Given P and P->Q, what follows?", "Therefore Q holds.",
            thought="P is given and P->Q is given; modus ponens applied to these yields Q."))
        self.assertTrue(res["success"])
        self.assertTrue(res["layers"]["reasoning_judge"])

    @patch('aiohttp.ClientSession.post')
    def test_thought_judge_fail_closed_on_non200(self, mock_post):
        mock_post.return_value = make_cm({"output": {"derives": True, "rule_used": True}}, status=500)
        self.assertFalse(asyncio.run(self.v._judge_thought("i", "t", "r"))["passed"])

    @patch('aiohttp.ClientSession.post')
    def test_thought_judge_fail_closed_on_nondict(self, mock_post):
        mock_post.return_value = make_cm({"output": ["not", "a", "dict"]})
        self.assertFalse(asyncio.run(self.v._judge_thought("i", "t", "r"))["passed"])

    @patch('aiohttp.ClientSession.post')
    def test_rule_used_is_tier_selector_not_admit_veto(self, mock_post):
        # sp's 5c guard: a SOUND derivation (derives=True) is NEVER rejected on rule_used -- the refute is a
        # TIER-SELECTOR, not an admit-veto. rule named-not-used -> ADMIT as BASIC (demoted, not rejected);
        # rule clearly used -> gold. An over-prosecuting refuter can only demote, never reject (the floor
        # admits independently). Rejecting a floor-passing derivation would be the refute breaching the floor.
        mock_post.return_value = make_cm({"output": {
            "derives": True, "rule_used": False, "errors": ["rule cited but not applied"]}})
        demoted = asyncio.run(self.v._judge_thought("i", "t", "r"))
        self.assertTrue(demoted["passed"])           # floor admits -- never rejected on rule_used
        self.assertEqual(demoted["tier"], "basic")   # demoted, not rejected
        mock_post.return_value = make_cm({"output": {"derives": True, "rule_used": True, "errors": []}})
        gold = asyncio.run(self.v._judge_thought("i", "t", "r"))
        self.assertTrue(gold["passed"])
        self.assertEqual(gold["tier"], "gold")

    def test_independence_is_a_pinned_config_invariant(self):
        # judge-independence is a pinned config (a different endpoint = a different judge model than the
        # author), not a runtime-overridable default; recorded explicitly.
        indep = VerificationEngine(api_key="k", base_url="http://author:3000", thought_judge_url="http://judge:3001")
        self.assertTrue(indep.thought_judge_independent)
        self.assertEqual(indep.thought_judge_url, "http://judge:3001")
        same = VerificationEngine(api_key="k", base_url="http://author:3000")   # same endpoint
        self.assertFalse(same.thought_judge_independent)   # -> adversarial-refute framing is the mitigation

    def test_independence_compares_against_the_generator_too(self):
        # Audit H3 (fable5 full-audit 2026-07-02): the thought is AUTHORED by the GENERATOR endpoint,
        # so judge == generator is the actual self-grading case. It must read as NOT independent even
        # when judge != validator (the pair the old check compared).
        judge_is_generator = VerificationEngine(
            api_key="k", base_url="http://validator:3000",
            thought_judge_url="http://generator:3002",
            generator_url="http://generator:3002")
        self.assertFalse(judge_is_generator.thought_judge_independent)
        # alias-normalized: scheme/case/trailing-slash variants of the generator still collapse
        judge_is_generator_alias = VerificationEngine(
            api_key="k", base_url="http://validator:3000",
            thought_judge_url="http://GENERATOR:3002/",
            generator_url="http://generator:3002")
        self.assertFalse(judge_is_generator_alias.thought_judge_independent)
        # a true third instance stays independent
        third = VerificationEngine(
            api_key="k", base_url="http://validator:3000",
            thought_judge_url="http://judge:3001",
            generator_url="http://generator:3002")
        self.assertTrue(third.thought_judge_independent)

    def test_independence_rejects_network_aliases_and_ambiguous_urls(self):
        generator = "http://localhost:3002/api"
        aliases = (
            "http://localhost4:3002/api",
            "http://localhost4.localdomain4:3002/api",
            "http://127.0.0.2:3002/api",
            "http://[0:0:0:0:0:0:0:1]:3002/api",
            "http://ip6-loopback:3002/api",
            "http://0.0.0.0:3002/api",
            "http://0:3002/api",
            "http://[::]:3002/api",
            "http://[::ffff:0.0.0.0]:3002/api",
            "https://user:secret@localhost:3002/api/",
        )
        for judge in aliases:
            verifier = VerificationEngine(
                api_key="k",
                base_url="http://validator:3000",
                thought_judge_url=judge,
                generator_url=generator,
            )
            self.assertFalse(
                verifier.thought_judge_independent, (generator, judge)
            )
        for judge in (
            "http://judge:invalid",
            "http://bad host.test:3001",
            "http://bad%00host.test:3001",
            "http://bad%2fhost.test:3001",
            "http://bad\\host.test:3001",
        ):
            malformed = VerificationEngine(
                api_key="k",
                base_url="http://validator:3000",
                thought_judge_url=judge,
                generator_url="http://generator:3002",
            )
            self.assertFalse(
                malformed.thought_judge_independent, judge
            )


if __name__ == '__main__':
    unittest.main()
