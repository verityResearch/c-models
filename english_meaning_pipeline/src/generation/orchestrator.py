import asyncio
import copy
import inspect
import json
import os
import sys
import uuid
from typing import List, Dict, Any, Optional, Tuple
from src.generation.teacher import TeacherModel
from src.verification.engine import (
    VerificationEngine,
    resolve_reasoning_field,
    thought_to_text,
    thought_body_text,
    verify_thought,
)
from src.generation.retrieval import RetrievalEngine


def _machine_check_sidecar(
        sample: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Distinguish an absent oracle sidecar from a malformed present one."""
    if not isinstance(sample, dict):
        return None, "generated sample must be a JSON object"
    if "_check" not in sample:
        return None, None
    check = sample.get("_check")
    if not isinstance(check, dict):
        return None, (
            "present _check must be a JSON object; refusing semantic fallback "
            f"for {type(check).__name__}"
        )
    return check, None


class PipelineOrchestrator:
    """
    Orchestrates the generation and verification of synthetic English reasoning data.
    Supports RAG-grounding and Failure Harvesting for self-correction datasets.
    """
    def __init__(self, generator: Any, verifier: VerificationEngine, 
                 concurrency_limit: int = 5, max_retries: int = 2,
                 retrieval_engine: Optional[RetrievalEngine] = None,
                 enforce_citations: bool = True,
                 judge_descriptor: Optional[Dict[str, Any]] = None):
        self.generator = generator
        self.verifier = verifier
        self.judge_descriptor = (
            json.loads(json.dumps(judge_descriptor, allow_nan=False))
            if judge_descriptor is not None else None)
        self._authority_nonces: set[str] = set()
        if self.judge_descriptor is not None:
            temperature = getattr(verifier, "judge_temperature", None)
            if type(temperature) not in (int, float) or temperature != 0:
                raise ValueError("English signed training judge temperature must be zero")
            from src.generation.converter import _load_training_authority
            authority = _load_training_authority()
            with authority.hold_judge_source_authority() as held:
                authority.validate_judge_descriptor(
                    self.judge_descriptor, source_authority=held,
                    semantic_endpoint=verifier.base_url,
                    thought_endpoint=verifier.thought_judge_url)
        self.concurrency_limit = concurrency_limit
        self.semaphore = None
        self.max_retries = max_retries
        self.retrieval_engine = retrieval_engine
        # Gold-tier gate: a semantically-verified sample is only ACCEPTED if its <thought>
        # trace is a substantive, formal-logic-citing derivation (verify_thought). Off =>
        # substantive check only. The SFT converter applies its own gate downstream.
        self.enforce_citations = enforce_citations
        self.preference_log = "english_meaning_pipeline/data/verified/preference_pairs.jsonl"
        # Count of evolution results that were actually admitted via the base generate_sample retry
        # (attempt>0), NOT scale_complexity -- stamped provenance='base_fallback' so the evolved
        # corpus is honestly labeled (batch item 7).
        self._base_fallback_count = 0
        # Per-instance cache of which kwargs a generator method accepts. A broad
        # ``except TypeError`` around the generator ``await`` swallows a genuine in-body
        # TypeError into a silent (and expensive) duplicate LLM call; inspecting the
        # signature up front lets real bugs propagate instead (sp Pass-23 MED-1, ported
        # from strict_c_pipeline's _accepts_kwarg/_kwarg_support_cache).
        self._kwarg_support_cache: Dict[str, Any] = {}
        self._tier_telemetry = {
            "generator_calls": 0,
            "correction_calls": 0,
            "validator_calls": 0,
            "thought_gate_skips": 0,
        }

    async def _verify_candidate(
            self, sample: Dict[str, Any], machine_check: Optional[Dict[str, Any]]
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Carry authenticated semantic evidence without replacing oracle checks."""
        if machine_check is not None or self.judge_descriptor is None:
            verification = await self.verifier.verify_english_response(
                sample["instruction"], sample["response"],
                thought=sample.get("thought", ""), check=machine_check)
            return verification, {}
        from src.generation.converter import _load_training_authority
        authority = _load_training_authority()
        raw_thought, _ = resolve_reasoning_field(sample)
        # Bind the same flattened original text the converter authenticates,
        # not the cleaned body used for structural gating and rendering.
        thought = thought_to_text(raw_thought)
        prior_nonces = set(self._authority_nonces)
        pending_nonces = set(prior_nonces)
        with authority.hold_judge_source_authority() as held:
            row = await authority.judge_training_sample(
                self.verifier, instruction=sample["instruction"],
                thought=thought, response=sample["response"],
                case_id=f"english-generation-{uuid.uuid4().hex}",
                judge_descriptor=self.judge_descriptor, source_authority=held,
                used_nonces=pending_nonces)
        # Context exit is part of validation. Concurrent candidates may have
        # committed nonces while this one awaited transport; merge atomically.
        added_nonces = pending_nonces - prior_nonces
        if added_nonces & self._authority_nonces:
            raise ValueError("English generation judge nonce replayed concurrently")
        self._authority_nonces.update(added_nonces)
        return row["verification"], {"semantic_authority": row["semantic_authority"]}

    def _record_generator_call(self, correction: bool = False) -> None:
        self._tier_telemetry["generator_calls"] += 1
        if correction:
            self._tier_telemetry["correction_calls"] += 1

    def _record_validator_call(self) -> None:
        self._tier_telemetry["validator_calls"] += 1

    def _record_thought_gate_skip(self) -> None:
        self._tier_telemetry["thought_gate_skips"] += 1

    def tier_telemetry(self) -> Dict[str, Any]:
        """Return cumulative tri-phase call counters for this orchestrator."""
        return dict(self._tier_telemetry)

    def format_tier_telemetry(self) -> str:
        """Format cumulative generator-vs-validator counters for operator logs."""
        counters = self.tier_telemetry()
        generator_calls = counters["generator_calls"]
        ratio = (counters["validator_calls"] / generator_calls
                 if generator_calls else 0.0)
        return (
            "Tri-phase telemetry: "
            f"generator_calls={generator_calls} "
            f"validator_calls={counters['validator_calls']} "
            f"correction_calls={counters['correction_calls']} "
            f"thought_gate_skips={counters['thought_gate_skips']} "
            f"validator/generator={ratio:.2f}"
        )

    def _accepts_kwarg(self, method: Any, name: str) -> bool:
        """Whether ``method`` accepts the keyword argument ``name`` (by signature, cached).

        Replaces a broad ``except TypeError`` around the generator ``await`` so a genuine in-body
        TypeError propagates to the outer handler instead of silently triggering a duplicate LLM
        call with reduced kwargs. A method that accepts ``**kwargs`` is treated as accepting any
        name; a method whose signature can't be introspected is also treated permissively.
        """
        # Key by __qualname__ (Class.method), not the bare __name__: two same-named methods of
        # DIFFERENT classes otherwise collide in the cache, so the second is answered from the
        # first's cached signature. __qualname__ disambiguates; fall back to id() when absent.
        cache_key = getattr(method, "__qualname__", None) or id(method)
        params = self._kwarg_support_cache.get(cache_key)
        if params is None:
            try:
                signature = inspect.signature(method)
            except (TypeError, ValueError):
                params = "ANY"
            else:
                if any(p.kind == inspect.Parameter.VAR_KEYWORD
                       for p in signature.parameters.values()):
                    params = "ANY"
                else:
                    params = set(signature.parameters)
            self._kwarg_support_cache[cache_key] = params
        return params == "ANY" or name in params

    # Transport/infra rejection markers (audit MEDIUM, fable5 full-audit 2026-07-02): a
    # fail-closed TRANSPORT error ("judge unreachable") is correct for admission but is NOT
    # a quality verdict on the response — logging it as a DPO "rejected" teaches a false
    # preference and bakes infra error strings into training prompts. These substrings come
    # from engine.py's transport fail-closed branches (judge + thought-judge).
    _INFRA_ERROR_MARKERS = (
        "unreachable",
        "API failed (fail-closed)",
        "No valid JSON object",
        # codex sample-gen audit (HIGH, high-effort rerun): the ADVERSARIAL judge transport failure
        # (adversarial.py -> "Adversarial judge unavailable: ...", folded by engine.py into
        # "Adversarial Rejection: ...") was not classified as infra, so a first attempt rejected only
        # because the adversarial judge was DOWN, then a passing retry, logged a false DPO pair with
        # infra text in the prompt. Match the folded substring so it's skipped from preference harvest.
        "Adversarial judge unavailable",
        # Missing execution/receipt authority says nothing about answer quality.
        "logic oracle unavailable for a _check sample",
        "Authenticated semantic-judge receipt missing",
        "Authenticated thought-judge receipt missing",
        "Authenticated adversarial-judge receipt missing",
        "Judge result contract (",
        "Oracle result contract:",
        # A sidecar/authority exception does not establish answer quality.
        "malformed _check or oracle error:",
        "malformed _check (fail-closed):",
        "missing or malformed _check sample binding/contract:",
    )

    @classmethod
    def _is_transport_error(cls, error_text: str) -> bool:
        return any(m in (error_text or "") for m in cls._INFRA_ERROR_MARKERS)

    def _log_preference_pair(self, prompt: str, chosen: str, rejected: str, error: str):
        """Logs a self-correction preference pair for DPO/ORPO training."""
        try:
            os.makedirs(os.path.dirname(self.preference_log) or ".", exist_ok=True)
            pair = {
                "prompt": f"Instruction: {prompt}\n\nPrevious Attempt Failed with Error:\n{error}\n\nFix the error and provide the corrected response.",
                "chosen": chosen,
                "rejected": rejected
            }
            with open(self.preference_log, "a") as f:
                f.write(json.dumps(pair) + "\n")
        except OSError as exc:
            print(
                f"WARNING: failed to write English preference pair to "
                f"{self.preference_log}: {exc}",
                file=sys.stderr,
            )

    async def _process_topic(self, topic: str) -> Dict[str, Any]:
        """
        Generates and verifies a sample for a single topic with self-correction logic.
        """
        if self.semaphore is None:
            self.semaphore = asyncio.Semaphore(self.concurrency_limit)
        async with self.semaphore:
            current_error = None
            current_response = None
            attempts = 0
            last_failure: Dict[str, Any] = {}
            first_attempt_response = None
            first_attempt_thought = None
            first_attempt_error = None
            first_attempt_failure_kind = None
            first_attempt_instruction = None   # gen-audit MED: pin the DPO pair to attempt-0's task

            # Fetch RAG context. retrieve() can run a blocking SentenceTransformer.encode
            # (semantic path); offload it so the event loop can interleave the other concurrent
            # topics instead of stalling them while one task encodes.
            rag_context = (await asyncio.to_thread(self.retrieval_engine.retrieve, topic)
                           if self.retrieval_engine else "")
            
            for attempt in range(self.max_retries + 1):
                attempts = attempt + 1
                try:
                    # Generation Phase
                    if asyncio.iscoroutinefunction(self.generator.generate_sample):
                        # Decide return_all support by signature (cached) instead of catching
                        # TypeError, so a genuine in-body TypeError propagates (sp Pass-23 MED-1).
                        # gen-audit MED: thread attempt-0's instruction so a FIX retry stays on the SAME
                        # task (prevents the DPO chosen/rejected pair from spanning two different tasks).
                        # Optional kwarg -> guard by signature for back-compat with student generators.
                        extra = {}
                        if (first_attempt_instruction
                                and self._accepts_kwarg(self.generator.generate_sample, "previous_instruction")):
                            extra["previous_instruction"] = first_attempt_instruction
                        # codex sample-gen audit (HIGH, high-effort rerun): with return_all=True, attempt-0
                        # emits several candidates and current_error/current_response are overwritten by the
                        # LAST failed one — but the DPO pair logs first_attempt_* (the FIRST). Correcting a
                        # different candidate than the one logged as `rejected` bakes a false pair. Use the
                        # SINGLE captured first-attempt source for BOTH the retry prompt and preference log.
                        _corr_error = (first_attempt_error if attempt > 0 and first_attempt_response
                                       else current_error)
                        _corr_response = (first_attempt_response if attempt > 0 and first_attempt_response
                                          else current_response)
                        if self._accepts_kwarg(self.generator.generate_sample, "return_all"):
                            self._record_generator_call(correction=attempt > 0)
                            samples = await self.generator.generate_sample(
                                topic, error_log=_corr_error, previous_response=_corr_response,
                                agent_context=rag_context, return_all=True, **extra
                            )
                        else:
                            self._record_generator_call(correction=attempt > 0)
                            sample = await self.generator.generate_sample(
                                topic, error_log=_corr_error, previous_response=_corr_response,
                                agent_context=rag_context, **extra
                            )
                            samples = [sample]
                    else:
                        # Synchronous student generator: model.generate is blocking torch work --
                        # offload it so it does not pin the event loop and serialize the other
                        # concurrent topics' verification I/O.
                        self._record_generator_call(correction=attempt > 0)
                        samples = [await asyncio.to_thread(self.generator.generate_sample, topic)]

                    # Verification Phase
                    for sample in samples:
                        sample = copy.deepcopy(sample)
                        machine_check, check_error = _machine_check_sidecar(sample)
                        # THOUGHTORDER (orchestrator/Sentinel audit, efficiency MED): admission is a hard
                        # AND of the CHEAP syntactic gate (verify_thought: length + FOL/NIST/inference-rule
                        # citation regex) and the EXPENSIVE multi-call semantic judge
                        # (verify_english_response). Run the cheap gate FIRST and short-circuit -- a thought
                        # that fails the syntactic gate is a guaranteed reject regardless of the judge, so
                        # skipping the judge wastes no LLM tokens. Accept/reject is identical to judging
                        # first: a judge success carries errors==[], so the gate-fail error message here
                        # matches the prior judge-pass-then-gate-fail merge ([] + gate["errors"]).
                        gate = verify_thought(sample.get("thought", ""),
                                              require_citation=self.enforce_citations)
                        if check_error is not None:
                            # A present malformed sidecar is an unprovable oracle
                            # claim, not permission to use the semantic fallback.
                            # Reject locally before the verifier can run.
                            v_res = {
                                "success": False,
                                "failure_kind": "infrastructure_error",
                                "layers": {
                                    "oracle": False,
                                    "sample_binding": False,
                                },
                                "errors": [
                                    f"malformed _check (fail-closed): {check_error}"
                                ],
                            }
                        elif not gate["passed"]:
                            # Cheap syntactic gate rejected -> never call the semantic judge.
                            self._record_thought_gate_skip()
                            v_res = {"success": False, "errors": list(gate["errors"])}
                        else:
                            # HIGH-3: pass the <thought> so the SEMANTIC reasoning judge runs (the syntactic
                            # verify_thought above is only the cheap pre-filter, not the reasoning oracle).
                            self._record_validator_call()
                            v_res, authority_fields = await self._verify_candidate(sample, machine_check)
                            if v_res["success"] is True:
                                # Gold-tier reasoning gate satisfied (cheap syntactic + semantic judge).
                                # Harvest the failure if this is a successful retry (carry the
                                # <thought> trace, not just the response, for DPO/ORPO).
                                if (attempt > 0 and first_attempt_response
                                        and sample["instruction"] == first_attempt_instruction
                                        and first_attempt_failure_kind not in (
                                            "infrastructure_error", "infrastructure_timeout")
                                        and not self._is_transport_error(first_attempt_error)):
                                    # (transport-class first failures are skipped: the first
                                    # response was never actually judged — see _is_transport_error)
                                    # Flatten the thought the same way converter.py does -- the teacher's
                                    # thought may be a list/dict, and an f-string would bake a Python repr
                                    # (e.g. "{'step1': ...}") into the DPO/ORPO preference target. Strip any
                                    # <thought>/</thought> tags the teacher already emitted inside the value
                                    # (rule 3) before re-wrapping, so we don't bake malformed nesting
                                    # (<thought><thought>...) into the preference target.
                                    chosen_t = thought_body_text(
                                        sample.get("thought", ""))
                                    rejected_t = thought_body_text(
                                        first_attempt_thought or "")
                                    chosen = f"<think>{chosen_t}</think>\n{sample['response']}"
                                    rejected = f"<think>{rejected_t}</think>\n{first_attempt_response}"
                                    # Both answers must address the same exact task. A
                                    # requested verbatim pin is not evidence of compliance.
                                    if chosen != rejected:
                                        self._log_preference_pair(
                                            first_attempt_instruction,
                                            chosen, rejected, first_attempt_error)

                                return {
                                    "sample": sample,
                                    "verification": v_res,
                                    **authority_fields,
                                    "attempts": attempt + 1
                                }

                        # Prepare for self-correction and capture first failure
                        last_failure = {
                            "failure_kind": v_res.get("failure_kind"),
                            "errors": list(v_res.get("errors", [])),
                        }
                        if attempt == 0 and not first_attempt_response:
                            first_attempt_response = sample["response"]
                            first_attempt_thought = sample.get("thought", "")
                            first_attempt_instruction = sample.get("instruction")
                            first_attempt_error = "\n".join(v_res.get("errors", ["Unknown verification error"]))
                            first_attempt_failure_kind = v_res.get("failure_kind")

                        current_error = "\n".join(v_res.get("errors", ["Unknown verification error"]))
                        current_response = sample["response"]
                    
                    if not asyncio.iscoroutinefunction(self.generator.generate_sample):
                        break
                    print(f"  - Attempt {attempt + 1} failed for {topic}. Verification did not pass.")

                except Exception as e:
                    return {
                        "sample": {"topic": topic},
                        "verification": {"success": False, "errors": [f"Pipeline error: {str(e)}"]},
                        "attempts": attempt + 1
                    }

            return {
                "sample": {"topic": topic, "response": current_response},
                "verification": {
                    **last_failure, "success": False,
                    "errors": [*last_failure.get("errors", []),
                               f"Failed after {attempts} attempts."],
                },
                "attempts": attempts
            }

    async def evolve_and_verify(self, sample_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Evolves an existing English sample and verifies it with retries.
        """
        if self.semaphore is None:
            self.semaphore = asyncio.Semaphore(self.concurrency_limit)
        async with self.semaphore:
            current_error = None
            attempts = 0
            last_failure: Dict[str, Any] = {}
            # Pre-validate before subscripting: evolve_dataset.py feeds these from an arbitrary
            # stored/hand-edited dataset.json and gathers with return_exceptions=False, so a single
            # record missing 'response'/'topic' (older format / foreign JSON / a non-success record)
            # would raise KeyError out of the coroutine and abort the whole in-flight batch. Return a
            # clean failure result instead (mirrors the scale_complexity guard below). NOTE: the
            # per-attempt except handler and the final return both reference `topic`, so binding it
            # here (not inside the try) is required to avoid an UnboundLocalError on failure.
            if (not isinstance(sample_data, dict) or "response" not in sample_data
                    or "topic" not in sample_data):
                return {
                    "sample": sample_data if isinstance(sample_data, dict) else {},
                    "verification": {"success": False,
                                     "errors": ["Malformed sample (missing 'response'/'topic') for evolution."]},
                    "attempts": 0,
                }
            current_response = sample_data["response"]
            topic = sample_data["topic"]

            # Evolution requires a generator that can scale complexity (TeacherModel).
            # StudentGenerator has no scale_complexity -> fail clearly, not with an opaque
            # AttributeError swallowed by the retry loop's bare except.
            if not hasattr(self.generator, "scale_complexity"):
                return {
                    "sample": sample_data,
                    "verification": {"success": False,
                                     "errors": ["Generator does not support evolution (no scale_complexity); use a TeacherModel."]},
                    "attempts": 0,
                }

            for attempt in range(self.max_retries + 1):
                attempts = attempt + 1
                try:
                    if attempt == 0:
                        if asyncio.iscoroutinefunction(self.generator.scale_complexity):
                            # Decide return_all support by signature (cached) instead of catching
                            # TypeError, so a genuine in-body TypeError propagates (sp Pass-23 MED-1).
                            if self._accepts_kwarg(self.generator.scale_complexity, "return_all"):
                                self._record_generator_call()
                                evolved_samples = await self.generator.scale_complexity(
                                    sample_data, return_all=True)
                            else:
                                self._record_generator_call()
                                evolved_samples = [await self.generator.scale_complexity(sample_data)]
                        else:
                            self._record_generator_call()
                            evolved_samples = [self.generator.scale_complexity(sample_data)]
                    else:
                        if asyncio.iscoroutinefunction(self.generator.generate_sample):
                            # Decide return_all support by signature (cached) instead of catching
                            # TypeError, so a genuine in-body TypeError propagates (sp Pass-23 MED-1).
                            if self._accepts_kwarg(self.generator.generate_sample, "return_all"):
                                self._record_generator_call(correction=True)
                                evolved_samples = await self.generator.generate_sample(
                                    f"{topic} (Evolved)", error_log=current_error,
                                    previous_response=current_response, return_all=True
                                )
                            else:
                                self._record_generator_call(correction=True)
                                evolved_samples = [await self.generator.generate_sample(
                                    f"{topic} (Evolved)", error_log=current_error,
                                    previous_response=current_response
                                )]
                        else:
                            self._record_generator_call(correction=True)
                            evolved_samples = [self.generator.generate_sample(f"{topic} (Evolved)")]

                    for evolved_sample in evolved_samples:
                        evolved_sample = copy.deepcopy(evolved_sample)
                        machine_check, check_error = _machine_check_sidecar(
                            evolved_sample)
                        # THOUGHTORDER (orchestrator/Sentinel audit, efficiency MED): same hard-AND
                        # admission as the base path -- run the CHEAP syntactic gate FIRST and
                        # short-circuit, so an evolved sample whose <thought> fails the syntactic gate
                        # skips the EXPENSIVE semantic judge entirely (no LLM tokens wasted). Accept/reject
                        # is identical to judging first (judge success carries errors==[], so the gate-fail
                        # error message matches the prior judge-pass-then-gate-fail merge).
                        gate = verify_thought(evolved_sample.get("thought", ""),
                                              require_citation=self.enforce_citations)
                        if check_error is not None:
                            v_res = {
                                "success": False,
                                "failure_kind": "infrastructure_error",
                                "layers": {
                                    "oracle": False,
                                    "sample_binding": False,
                                },
                                "errors": [
                                    f"malformed _check (fail-closed): {check_error}"
                                ],
                            }
                        elif not gate["passed"]:
                            # Cheap syntactic gate rejected -> never call the semantic judge.
                            self._record_thought_gate_skip()
                            v_res = {"success": False, "errors": list(gate["errors"])}
                        else:
                            # HIGH-3: pass the <thought> so the semantic reasoning judge runs on evolved samples too.
                            self._record_validator_call()
                            v_res, authority_fields = await self._verify_candidate(evolved_sample, machine_check)
                            if v_res["success"] is True:
                                # Gold-tier reasoning gate satisfied (cheap syntactic + semantic judge).
                                # The evolution path previously skipped the syntactic gate, so evolved
                                # samples could enter verified data without it.
                                if attempt > 0:
                                    # attempt>0 used generate_sample (base generation), NOT
                                    # scale_complexity -- this is a base_fallback, not a true
                                    # evolution. Stamp provenance + count so the evolved corpus is
                                    # honestly labeled and never silently holds un-evolved samples
                                    # (batch item 7). Copy before stamping to avoid aliasing surprises.
                                    evolved_sample = {**evolved_sample, "provenance": "base_fallback"}
                                    self._base_fallback_count += 1
                                    print(f"  - [evolve] base_fallback: '{topic}' admitted via base "
                                          f"generate_sample (attempt {attempt + 1}), NOT scale_complexity; "
                                          f"stamped provenance=base_fallback (cumulative "
                                          f"base_fallback={self._base_fallback_count}).")
                                return {
                                    "sample": evolved_sample,
                                    "verification": v_res,
                                    **authority_fields,
                                    "attempts": attempt + 1
                                }

                        # Prepare for self-correction
                        last_failure = {
                            "failure_kind": v_res.get("failure_kind"),
                            "errors": list(v_res.get("errors", [])),
                        }
                        current_error = "\n".join(v_res.get("errors", ["Unknown verification error"]))
                        current_response = evolved_sample["response"]
                        
                    if not asyncio.iscoroutinefunction(self.generator.generate_sample):
                        break
                    print(f"  - Evolution attempt {attempt + 1} failed for {topic}. Verification did not pass.")

                except Exception as e:
                    return {
                        "sample": {"topic": topic},
                        "verification": {"success": False, "errors": [str(e)]},
                        "attempts": attempt + 1
                    }

            return {
                "sample": {"topic": topic, "response": current_response},
                "verification": {
                    **last_failure,
                    "success": False,
                    "errors": [*last_failure.get("errors", []),
                               f"Evolution failed after {attempts} attempts."]
                },
                "attempts": attempts
            }

    def log_yield(self, results: List[Dict[str, Any]], context: str = ""):
        """
        Calculates and logs the Effective Yield from a list of results.
        """
        total_attempts = sum(r.get("attempts", 1) for r in results)
        successful_samples = sum(1 for r in results if r.get("verification", {}).get("success") is True)
        yield_rate = (successful_samples / total_attempts) * 100 if total_attempts > 0 else 0
        
        ctx_str = f" ({context})" if context else ""
        print(f"\n--- Pipeline Analytics (English){ctx_str} ---")
        print(f"Successful Samples: {successful_samples}")
        print(f"Total Attempts (incl. retries): {total_attempts}")
        print(f"Effective Yield: {yield_rate:.2f}%")
        print(f"------------------------------------\n", flush=True)

    async def run_pipeline(self, topics: List[str]) -> List[Dict[str, Any]]:
        """
        Runs the full pipeline for a list of topics concurrently.
        """
        tasks = [self._process_topic(topic) for topic in topics]
        results = await asyncio.gather(*tasks)
        self.log_yield(results)
        return results
