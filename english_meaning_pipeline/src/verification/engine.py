import aiohttp
import importlib
import json
import os
import sys
from typing import Dict, Any, Optional
from src.config import prompt_endpoints_are_distinct, resolve_prompt_base_url
from src.verification.adversarial import AdversarialJudge, coerce_bool, parse_bool_verdict
from src.verification.authority_transport import (
    capture_authority_evidence,
    decode_judge_json,
    prepare_authority_request,
)
from src.verification.judge_prompts import (
    THOUGHT_JUDGE_SYSTEM_PROMPT,
    THOUGHT_JUDGE_USER_SUFFIX,
    semantic_judge_prompts,
    thought_judge_prompts,
)
from src.verification.prompt_safety import new_marker
from src.verification.judge_local_checks import (
    grammar_check,
    injection_attempt_channel,
)
# SINGLE SOURCE OF TRUTH for the deterministic CoT gate. thought_gate.py owns
# verify_thought / thought_to_text / thought_body_text / _LOGIC_CITATION /
# MIN_THOUGHT_* (stdlib-only); they are
# re-exported here so `from src.verification.engine import verify_thought, thought_to_text`
# keeps working for production callers (orchestrator.py, converter.py) AND production and the
# reasoning-gate tests/scripts (which import from thought_gate) validate the SAME definitions.
# Do NOT re-introduce a second copy here -- the silent-drift hazard this dedup closes is the
# same single-source invariant the repo enforces for overflow_taxonomy.py.
from src.verification.thought_gate import (  # noqa: F401  (re-exported public surface)
    verify_thought,
    thought_to_text,
    thought_body_text,
    resolve_reasoning_field,
    _LOGIC_CITATION,
    MIN_THOUGHT_CHARS,
    MIN_THOUGHT_WORDS,
)


_LOGIC_ORACLE = None


def _canonical_script_module(module, expected_path):
    """Return whether both loader origin and module path are authoritative."""
    if module is None:
        return False
    try:
        expected = os.path.realpath(expected_path)
        module_path = os.path.realpath(module.__file__)
        spec_path = os.path.realpath(module.__spec__.origin)
    except (AttributeError, OSError, TypeError):
        return False
    return module_path == expected and spec_path == expected


def _load_logic_oracle():
    """Best-effort cached import of the deterministic ``logic_oracle`` (in scripts/).

    Returns the module, or ``None`` if unavailable (the call site treats ``None`` as
    fail-closed for a ``_check``-carrying sample). logic_oracle lives in
    ``english_meaning_pipeline/scripts`` -- a sibling of this ``src`` root -- so add it to
    sys.path lazily, once.
    """
    global _LOGIC_ORACLE
    scripts_dir = os.path.realpath(os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "scripts"))
    while scripts_dir in sys.path:
        sys.path.remove(scripts_dir)
    sys.path.insert(0, scripts_dir)
    expected = {
        "logic_oracle": os.path.join(scripts_dir, "logic_oracle.py"),
        "finite_monadic_logic": os.path.join(
            scripts_dir, "finite_monadic_logic.py"
        ),
        "finite_set_relation": os.path.join(
            scripts_dir, "finite_set_relation.py"
        ),
        "finite_relational_logic": os.path.join(
            scripts_dir, "finite_relational_logic.py"
        ),
        "family_contract": os.path.join(scripts_dir, "family_contract.py"),
        "english_families": os.path.join(scripts_dir, "english_families.py"),
    }
    reload_oracle = False
    for name, expected_path in expected.items():
        module = sys.modules.get(name)
        if module is not None and not _canonical_script_module(
            module, expected_path
        ):
            sys.modules.pop(name, None)
            reload_oracle = True
    cached_module = sys.modules.get("logic_oracle")
    if _LOGIC_ORACLE is not None and (
        reload_oracle
        or not _canonical_script_module(
            _LOGIC_ORACLE, expected["logic_oracle"]
        )
        or (
            cached_module is not None
            and cached_module is not _LOGIC_ORACLE
        )
    ):
        _LOGIC_ORACLE = None
        sys.modules.pop("logic_oracle", None)
    elif _LOGIC_ORACLE is not None:
        sys.modules["logic_oracle"] = _LOGIC_ORACLE
        return _LOGIC_ORACLE
    if reload_oracle:
        sys.modules.pop("logic_oracle", None)
    try:
        module = importlib.import_module("logic_oracle")
        if not _canonical_script_module(module, expected["logic_oracle"]):
            raise ImportError(
                "logic_oracle resolved outside the canonical English scripts "
                f"directory: {getattr(module, '__file__', None)!r}"
            )
        finite_module = sys.modules.get("finite_monadic_logic")
        if not _canonical_script_module(
            finite_module, expected["finite_monadic_logic"]
        ):
            raise ImportError(
                "logic_oracle loaded a noncanonical finite_monadic_logic"
            )
        finite_set_relation_module = sys.modules.get("finite_set_relation")
        if not _canonical_script_module(
            finite_set_relation_module, expected["finite_set_relation"]
        ):
            raise ImportError(
                "logic_oracle loaded a noncanonical finite_set_relation"
            )
        finite_relational_module = sys.modules.get("finite_relational_logic")
        if not _canonical_script_module(
            finite_relational_module, expected["finite_relational_logic"]
        ):
            raise ImportError(
                "logic_oracle loaded a noncanonical finite_relational_logic"
            )
        _LOGIC_ORACLE = module
    except Exception:  # noqa: BLE001 - an unavailable oracle is fail-closed at the call site
        _LOGIC_ORACLE = None
    return _LOGIC_ORACLE


def _judge_result_contract_error(value: Any) -> Optional[str]:
    if not isinstance(value, dict) or type(value.get("passed")) is not bool:
        return "passed must be boolean"
    errors = value.get("errors", [])
    if not isinstance(errors, list) or any(not isinstance(error, str) for error in errors):
        return "errors must be a list of strings"
    return None


class VerificationEngine:
    """
    Semantic Oracle for verifying English meaning and reasoning using the Production LAN API.
    """
    def __init__(self, api_key: str, model_name: str = "gpt-4o", base_url: Optional[str] = None,
                 adversarial_mode: bool = True, thought_judge_url: Optional[str] = None,
                 generator_url: Optional[str] = None,
                 require_thought: bool = False,
                 judge_temperature: float = 0.2):
        self.api_key = api_key
        # Telemetry label for the validator tier; NOT transmitted (the prompt API selects the
        # responder server-side and rejects unknown fields). Choose the tier via base_url.
        self.model_name = model_name
        self.base_url = resolve_prompt_base_url(
            base_url, role="VerificationEngine prompt API")
        self.adversarial_mode = adversarial_mode
        self.require_thought = require_thought
        if isinstance(judge_temperature, bool) or not isinstance(
                judge_temperature, (int, float)):
            raise ValueError("judge temperature must be numeric")
        if not 0 <= judge_temperature <= 2:
            raise ValueError("judge temperature must be in [0, 2]")
        self.judge_temperature = float(judge_temperature)
        self.adv_judge = AdversarialJudge(
            api_key, model_name, self.base_url, temperature=self.judge_temperature)
        # HIGH-3 independence (audit 2026-06-09): the <thought> reasoning judge MUST NOT be the thought's own
        # AUTHOR -- a model grading its own name-dropping rationalizes it (self-grading; the thought can't be
        # its own reasoning-oracle). Pin an INDEPENDENT judge endpoint as a CONFIG INVARIANT (the responder
        # is selected by base_url server-side, so a different endpoint = a different judge model), NOT a
        # runtime-overridable default a caller can silently drop. When no independent endpoint is configured,
        # the adversarial-REFUTE framing in _judge_thought is the same-endpoint fallback -- BOTH mitigations,
        # distinct failure modes (self-grading vs the LLM-oracle ceiling), per sp+agent.
        self.thought_judge_url = (
            resolve_prompt_base_url(thought_judge_url, role="thought judge prompt API")
            if thought_judge_url
            else self.base_url
        )
        # Audit H3 (fable5 full-audit 2026-07-02): the <thought> is AUTHORED by the generator/teacher
        # endpoint, not the validator — the old check compared judge vs validator only, so the exact
        # self-grading config (judge == generator) read as independent=True. Independence now means the
        # judge endpoint differs from EVERY endpoint that could have authored the thought: the validator
        # (base_url, the historical comparison kept for back-compat) AND the generator when the caller
        # supplies it.
        _author_endpoints = [self.base_url] + ([generator_url] if generator_url else [])
        self.thought_judge_independent = bool(
            thought_judge_url and all(
                prompt_endpoints_are_distinct(thought_judge_url, author)
                for author in _author_endpoints
            )
        )

    async def _grammar_check(self, text: str) -> bool:
        # Text presence is structural; short/numeric/symbolic answer correctness
        # belongs to the task-aware semantic judge or bound deterministic oracle.
        return grammar_check(text)

    async def _llm_judge(
        self,
        instruction: str,
        response: str,
        authority_context: Any = None,
    ) -> Dict[str, Any]:
        """
        Layer 2: LLM-as-a-Judge using the LAN API.
        """
        marker = new_marker()
        system_prompt, user_prompt = semantic_judge_prompts(
            instruction, response, marker=marker)

        payload = {
            "prompt": user_prompt,
            "system": system_prompt,
            "json": True,
            "temperature": self.judge_temperature,
            "timeoutMs": 600000
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        authority_request = None
        if authority_context is not None:
            authority_headers, authority_request = prepare_authority_request(
                authority_context,
                role="semantic_adversarial",
                layer="semantic",
                endpoint=self.base_url,
                payload=payload,
            )
            headers.update(authority_headers)

        try:
            async with aiohttp.ClientSession(
                    timeout=aiohttp.ClientTimeout(
                        total=payload["timeoutMs"] / 1000 + 60,
                        sock_connect=30)) as session:
                async with session.post(
                        f"{self.base_url}/prompt",
                        headers=headers,
                        json=payload) as api_resp:
                    if api_resp.status != 200:
                        text = await api_resp.text()
                        return {
                            "passed": False,
                            "errors": [f"Judge API failed (fail-closed): {text}"],
                        }

                    data = await api_resp.json(loads=decode_judge_json)
                    result = data.get("output")
                    authority_evidence = (
                        capture_authority_evidence(authority_request, data)
                        if authority_request is not None else None)
                    if not isinstance(result, dict):
                        failed = {
                            "passed": False,
                            "errors": ["No valid JSON object from Judge (fail-closed)"],
                        }
                        if authority_evidence is not None:
                            failed["authority_evidence"] = authority_evidence
                        return failed
                    if authority_request is not None and not isinstance(
                            data.get("authority_receipt"), dict):
                        return {
                            "passed": False,
                            "errors": [
                                "Authenticated semantic-judge receipt missing "
                                "(fail-closed)"],
                            "authority_evidence": authority_evidence,
                        }

                    errors = result.get("errors", [])
                    error_contract = _judge_result_contract_error({"passed": True, "errors": errors})
                    passed = parse_bool_verdict(result.get("passed"))
                    if passed is None:
                        errors = ["Judge result contract (semantic): missing or malformed passed verdict."]
                    elif error_contract is not None:
                        passed = False
                        errors = [f"Judge result contract (semantic): {error_contract}"]
                    judged = {
                        "passed": passed is True,
                        "errors": errors,
                    }
                    if authority_evidence is not None:
                        judged["authority_evidence"] = authority_evidence
                    return judged
        except Exception as e:
            return {
                "passed": False,
                "errors": [
                    "Judge unreachable or invalid response "
                    f"(fail-closed): {type(e).__name__}"
                ],
            }

    async def _judge_thought(
        self,
        instruction: str,
        thought: str,
        response: str,
        authority_context: Any = None,
    ) -> Dict[str, Any]:
        """HIGH-3 (audit 2026-06-09): the SEMANTIC reasoning oracle for the <thought>. The gold-tier
        reasoning gate (verify_thought) was purely SYNTACTIC -- length + a citation regex -- so a canned
        "by modus ponens, ..." certified a derivation it never made (name-dropping trains as verified
        reasoning). This judges the thought against instruction+response.

        Independence + framing (sp+agent, BOTH): the judge runs at the PINNED thought_judge_url (a config
        invariant; a different endpoint = a different model than the thought's author -> not self-grading),
        AND uses an ADVERSARIAL-REFUTE (prosecution) framing -- look for where the reasoning FAILS, which
        resists self-rationalization even when the same model is forced.

        Tier split: FLOOR = does the thought actually DERIVE the response from the instruction (a real
        inference chain, not a restatement)? -- the HIGH-3-closing check, tier-invariant. GOLD = is every
        cited inference rule ACTUALLY USED, not merely named? -- depth/rigor. Fails CLOSED on non-200 /
        non-dict / missing verdict / any error. CEILING (named, like F2): 'rule actually used' is an LLM
        semantic judgment bounded by the judge's reliability -- a subtle enough near-miss citation fools it;
        necessary-not-sufficient at the limit, NOT a claim to catch ALL name-dropping."""
        marker = new_marker()
        # Two judgments, DIFFERENT standards (sp's floor/depth + agent's gold-yield residual): the FLOOR
        # ('derives', the admit gate) is judged FAIRLY -- prosecuting it would false-reject sound
        # derivations at the floor (the 5c bug via the prompt). Only the GOLD bar ('rule_used', a
        # tier-selector that never rejects) is prosecuted -- that's where the adversarial-refute closes the
        # name-dropping ceiling, and scoping the prosecution to it keeps over-prosecution from eroding the
        # FLOOR's yield (it can only demote gold->basic; the gold-demotion RATE is agent's calibration).
        system_prompt, user_prompt = thought_judge_prompts(
            instruction, thought, response, marker=marker)
        payload = {"prompt": user_prompt, "system": system_prompt, "json": True,
                   "temperature": self.judge_temperature, "timeoutMs": 600000}
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        authority_request = None
        if authority_context is not None:
            authority_headers, authority_request = prepare_authority_request(
                authority_context,
                role="thought",
                layer="thought",
                endpoint=self.thought_judge_url,
                payload=payload,
            )
            headers.update(authority_headers)
        try:
            async with aiohttp.ClientSession(
                    timeout=aiohttp.ClientTimeout(total=payload["timeoutMs"] / 1000 + 60, sock_connect=30)) as session:
                async with session.post(f"{self.thought_judge_url}/prompt", headers=headers, json=payload) as api_resp:
                    if api_resp.status != 200:
                        text = await api_resp.text()
                        return {"passed": False, "errors": [f"Thought-judge API failed (fail-closed): {text}"]}
                    data = await api_resp.json(loads=decode_judge_json)
                    result = data.get("output")
                    authority_evidence = (
                        capture_authority_evidence(authority_request, data)
                        if authority_request is not None else None)
                    if not isinstance(result, dict):
                        failed = {
                            "passed": False,
                            "errors": [
                                "No valid JSON object from thought-judge "
                                "(fail-closed)"],
                        }
                        if authority_evidence is not None:
                            failed["authority_evidence"] = authority_evidence
                        return failed
                    if authority_request is not None and not isinstance(
                            data.get("authority_receipt"), dict):
                        return {
                            "passed": False,
                            "errors": [
                                "Authenticated thought-judge receipt missing "
                                "(fail-closed)"],
                            "authority_evidence": authority_evidence,
                        }
                    derives = parse_bool_verdict(result.get("derives"))
                    rule_used = coerce_bool(result.get("rule_used"))
                    errors = result.get("errors", [])
                    error_contract = _judge_result_contract_error({"passed": True, "errors": errors})
                    # FLOOR ('derives') is the ADMIT gate -- checked INDEPENDENTLY of rule_used. The refute's
                    # rule_used verdict is a TIER-SELECTOR (gold vs basic), NOT an admit-veto (sp): an
                    # over-prosecuting refuter on a SOUND derivation must DEMOTE (gold->basic, still admit),
                    # never reject. A floor-passing derivation is NEVER rejected on rule_used -- only its tier
                    # varies. (Rejecting a floor-passing derivation = the refute breaching the floor = a bug.)
                    if derives is None:
                        errors = ["Judge result contract (thought): missing or malformed derives verdict."]
                    elif error_contract is not None:
                        derives = False
                        errors = [f"Judge result contract (thought): {error_contract}"]
                    judged = {
                        "passed": derives is True,
                        "tier": ("gold" if (derives and rule_used) else "basic"),
                        "derives": derives is True,
                        "rule_used": rule_used,
                        "errors": errors,
                    }
                    if authority_evidence is not None:
                        judged["authority_evidence"] = authority_evidence
                    return judged
        except Exception as e:   # connection/timeout/parse -> fail closed (never admit on an unreachable judge)
            return {"passed": False, "errors": [f"Thought-judge unreachable (fail-closed): {type(e).__name__}"]}

    async def verify_english_response(
        self,
        instruction: str,
        response: str,
        thought: Any = None,
        check: Any = None,
        authority_context: Any = None,
    ) -> Dict[str, Any]:
        result = {
            "success": False,
            "layers": {"grammar": False, "injection_check": None, "oracle": None,
                       "sample_binding": None, "semantic_judge": False,
                       "reasoning_judge": None, "adversarial_judge": None},
            "errors": []
        }
        if authority_context is not None:
            result["authority_evidence"] = {}

        # Layer 1
        grammar_passed = await self._grammar_check(response)
        result["layers"]["grammar"] = grammar_passed
        if not grammar_passed:
            result["errors"].append("Grammar/Structure check failed.")
            return result

        # Structural guard on the INSTRUCTION (the response is already guarded by _grammar_check,
        # which returns False for a non-str). A malformed generation emitting `instruction` as a
        # JSON number/object would otherwise reach contains_injection_attempt / fence() below and
        # raise TypeError for a direct caller; treat a non-string instruction as a clean structural
        # rejection (fail-closed), the same way the response is guarded.
        if not isinstance(instruction, str):
            result["errors"].append(
                f"Instruction must be text, got {type(instruction).__name__} (fail-closed).")
            return result
        if not grammar_check(instruction):
            result["errors"].append("Instruction must contain visible text (fail-closed).")
            return result

        # F2 deterministic injection pre-filter (before the LLM judges): a response carrying a
        # judge-manipulation payload is rejected outright -- the random-marker fence is the primary
        # defense, this is the deterministic backstop, and the LLM-judge-injectability CEILING is named
        # (an LLM oracle over untrusted text is injectable to some degree; the english gate's soundness
        # is bounded by the judge's injection-resistance, the analog of the C teacher-test ceiling).
        # F2 (audit 2026-06-09 MEDIUM): screen BOTH untrusted channels. The INSTRUCTION is fed to the judge
        # alongside the response (and fenced the same way), so an injected verdict-override in EITHER can
        # manipulate the judgment -- screening only the response left the instruction channel open.
        injected = injection_attempt_channel(
            instruction,
            response,
            thought_to_text(thought) if thought is not None else "",
        )
        if injected:
            result["layers"]["injection_check"] = False
            result["errors"].append(
                f"Rejected: {injected} contains a judge-manipulation (prompt-injection) pattern.")
            return result
        # Explicitly record the PASS (init is None = "did not run", fail-closed): a future refactor that
        # skipped this block would leave None, not a masking True (sample-validator review item 6).
        result["layers"]["injection_check"] = True

        # ``require_thought`` is a structural presence invariant for EVERY path,
        # including decidable ``_check`` rows that return early below. It must run
        # before branch selection or an oracle-backed response could bypass the
        # caller's required-reasoning contract. For a supplied thought on a
        # decidable row, the deterministic oracle remains authoritative and the
        # LLM reasoning judge intentionally does not run; production admission
        # applies the shared ``verify_thought`` syntactic gate upstream.
        if self.require_thought and not thought_to_text(thought).strip():
            result["layers"]["reasoning_judge"] = False
            result["errors"].append(
                "Thought is required for this verifier but was missing or blank.")
            return result

        # Decidable-oracle authority (family NL-faithfulness audit, 2026-07-10): a machine-checkable
        # ``_check`` makes the deterministic ``logic_oracle`` AUTHORITATIVE for the verdict, and the
        # LLM judge does NOT run for these samples. The sidecar carries a bounded deterministic-family
        # replay contract plus a complete-triplet checksum: re-deriving only the formal claim would let
        # self-authored or later-corrupted instructions, thoughts, or responses borrow the verdict. The
        # judge is provably unreliable on
        # syllogism/entailment validity -- it disagreed with the sound oracle on 8/17 decidable
        # families -- while ``check_record`` re-derives the answer exactly. NL faithfulness for these
        # families is a deterministic GENERATOR property (prose rendered from the same ``_check``),
        # not something to re-check per-sample with a fallible LLM.
        if check is not None:
            oracle = _load_logic_oracle()
            if oracle is None:
                result["errors"].append("logic oracle unavailable for a _check sample (fail-closed).")
                return result
            # Authenticate the bounded trusted-family locator and exact triplet
            # before interpreting any caller-controlled formal record. Legacy
            # Boolean kinds enumerate models; running them first let an unbound
            # sidecar spend exponential work before its missing contract was
            # rejected. Binding replay is linear in the supplied record and
            # proves the formal payload is one emitted by the selected family.
            try:
                sample_bound = oracle.check_sample_binding(
                    check,
                    instruction,
                    thought,
                    response,
                )
            except Exception as exc:  # missing/malformed binding -> reject; never infer from prose
                result["layers"]["sample_binding"] = False
                result["errors"].append(
                    f"missing or malformed _check sample binding/contract: "
                    f"{type(exc).__name__}: {exc}")
                return result
            if type(sample_bound) is not bool:
                result["failure_kind"] = "infrastructure_error"
                result["errors"].append("Oracle result contract: sample binding must be boolean.")
                return result
            result["layers"]["sample_binding"] = sample_bound
            if not sample_bound:
                result["errors"].append(
                    "instruction, thought, or response does not match the trusted "
                    "family sample bound to _check (fail-closed).")
                return result
            try:
                oracle_ok = oracle.check_record(check)
            except Exception as exc:  # malformed _check -> reject; never silently pass
                result["layers"]["oracle"] = False
                result["errors"].append(
                    f"malformed _check or oracle error: {type(exc).__name__}: {exc}")
                return result
            if type(oracle_ok) is not bool:
                result["failure_kind"] = "infrastructure_error"
                result["errors"].append("Oracle result contract: record verdict must be boolean.")
                return result
            result["layers"]["oracle"] = oracle_ok
            if not oracle_ok:
                result["errors"].append("logic oracle disagrees with the stated answer (fail-closed).")
                return result
            # Oracle authoritative: the LLM semantic judge is intentionally not run for decidable
            # samples (None = did-not-run, excluded from the success conjunction below).
            result["layers"]["semantic_judge"] = None
            result["success"] = all(v for v in result["layers"].values() if v is not None)
            return result

        # Layer 2
        if authority_context is None:
            judge_res = await self._llm_judge(instruction, response)
        else:
            judge_res = await self._llm_judge(
                instruction, response, authority_context=authority_context)
        contract_error = _judge_result_contract_error(judge_res)
        if contract_error is not None:
            result["failure_kind"] = "infrastructure_error"
            result["errors"].append(f"Judge result contract (semantic): {contract_error}")
            return result
        if authority_context is not None and "authority_evidence" in judge_res:
            result["authority_evidence"]["semantic"] = judge_res[
                "authority_evidence"]
        result["layers"]["semantic_judge"] = judge_res["passed"]
        if not judge_res["passed"]:
            result["errors"].extend(judge_res.get("errors", ["Semantic check failed."]))
            return result

        # Layer 2b (HIGH-3): SEMANTIC reasoning judge on the <thought> -- the gold-tier reasoning oracle
        # (the syntactic verify_thought is only the cheap pre-filter; this is the sufficient check, with an
        # INDEPENDENT pinned judge + adversarial-refute framing, fail-closed). Runs only when a thought is
        # supplied; absent/short thoughts are still gated by verify_thought upstream.
        if thought is not None and thought_to_text(thought).strip():
            if authority_context is None:
                thought_res = await self._judge_thought(
                    instruction, thought_to_text(thought), response)
            else:
                thought_res = await self._judge_thought(
                    instruction,
                    thought_to_text(thought),
                    response,
                    authority_context=authority_context,
                )
            contract_error = _judge_result_contract_error(thought_res)
            if contract_error is not None:
                result["failure_kind"] = "infrastructure_error"
                result["errors"].append(f"Judge result contract (thought): {contract_error}")
                return result
            if authority_context is not None and "authority_evidence" in thought_res:
                result["authority_evidence"]["thought"] = thought_res[
                    "authority_evidence"]
            result["layers"]["reasoning_judge"] = thought_res["passed"]    # FLOOR (derives): the admit gate
            result["reasoning_tier"] = thought_res.get("tier")             # gold/basic SELECTOR -- never rejects
            if not thought_res["passed"]:   # ONLY the floor rejects; rule_used demotes the tier, never vetoes
                result["errors"].extend(thought_res.get("errors", ["Thought reasoning check failed (HIGH-3)."]))
                return result

        # Layer 3: Gold Tier (Adversarial)
        if self.adversarial_mode:
            if authority_context is None:
                adv_res = await self.adv_judge.judge_adversarial(
                    instruction, response)
            else:
                adv_res = await self.adv_judge.judge_adversarial(
                    instruction, response, authority_context=authority_context)
            contract_error = _judge_result_contract_error(adv_res)
            if contract_error is not None:
                result["failure_kind"] = "infrastructure_error"
                result["errors"].append(f"Judge result contract (adversarial): {contract_error}")
                return result
            if authority_context is not None and "authority_evidence" in adv_res:
                result["authority_evidence"]["adversarial"] = adv_res[
                    "authority_evidence"]
            result["layers"]["adversarial_judge"] = adv_res["passed"]
            if not adv_res["passed"]:
                result["errors"].append(f"Adversarial Rejection: {adv_res.get('high_judge_reasoning', 'No reason provided')}")

        result["success"] = all(v for v in result["layers"].values() if v is not None)
        return result
