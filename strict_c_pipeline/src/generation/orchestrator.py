import asyncio
import inspect
import json
import os
import secrets
import sys
from typing import List, Dict, Any, Optional
from src.generation.teacher import TeacherModel
from src.verification.engine import VerificationEngine, admit_c_quad, carry_spec_markers, reasoning_body_text
from src.generation.retrieval import RetrievalEngine

# Per sp 8th 10-pass T01:29Z twin-gap: _log_preference_pair writes self-correction
# harvested preference rows to preference_pairs.jsonl, which gem_pipeline/main.py +
# train_evolved_weights.py consume as DPO training input. With Phase 2b active
# (lead's 701fdd4 per-pair difficulty weighting), rows lacking the difficulty
# sidecar default to 0.0 (easiest bucket) → orchestrator-harvested pairs would
# carry NO curriculum signal even when alpha_diff>0. Twin gap to lead's converter
# emission at converter.py:convert_negatives_to_preference_jsonl difficulty-sidecar block (which DOES emit
# the difficulty sidecar). Fix: stamp at harvesting moment via the SSOT helper.
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(_THIS_DIR))), "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)
try:
    from compute_difficulty import compute_difficulty_from_structure  # noqa: E402
except ImportError:
    # Defensive: if scripts/ is unreachable in some deployment, the preference
    # row simply omits the difficulty sidecar (same back-compat shape as a
    # sample without a difficulty stamp). Logging path stays functional.
    compute_difficulty_from_structure = None

# codex sample-gen audit (HIGH): failure categories (FailureClassifier.classify) that mean the first
# attempt was NEVER semantically judged — its "rejected" content is empty/placeholder + an infra string,
# so it must not seed a DPO/ORPO preference pair. Keep in sync with triage.py's explicit map.
_INFRA_FAILURE_CATEGORIES = frozenset({"generation_no_candidate", "timeout", "infrastructure_error"})

class PipelineOrchestrator:
    """
    Orchestrates the generation and verification of synthetic C code.
    Supports RAG-grounding and Failure Harvesting for preference optimization.
    """
    def __init__(self, generator: Any, verifier: VerificationEngine,
                 concurrency_limit: int = 5, max_retries: int = 2,
                 grounding_lookup: Any = None,
                 retrieval_engine: Optional[RetrievalEngine] = None,
                 enforce_citations: bool = True,
                 avoid_examples_by_topic: Optional[Dict[str, List[str]]] = None):
        self.generator = generator
        self.verifier = verifier
        self.semaphore = asyncio.Semaphore(concurrency_limit)
        self.max_retries = max_retries
        self.grounding_lookup = grounding_lookup
        self.retrieval_engine = retrieval_engine
        self.enforce_citations = enforce_citations
        self.avoid_examples_by_topic = avoid_examples_by_topic or {}
        self.preference_log = "strict_c_pipeline/data/verified/preference_pairs.jsonl"
        self.failure_queue = None
        self._variant_counter = 0
        # Cache of which keyword params each generator method accepts (keyed by method name), so the
        # call kwargs are built by SIGNATURE INSPECTION rather than by catching TypeError around the
        # await. A broad ``except TypeError`` there also swallows a genuine in-body TypeError into a
        # silent (and expensive) second LLM call; inspecting up front lets real bugs propagate.
        self._kwarg_support_cache: Dict[str, Any] = {}
        # Cumulative run stats so the fail-rate + its failure-kind breakdown are observable MID-RUN, not only
        # at completion (Owner's flag). Accrues across every run_pipeline/log_yield call on this orchestrator.
        self._cumulative_yield = {"admitted": 0, "attempts": 0, "by_kind": {}}
        self._tier_telemetry = {
            "generator_calls": 0,
            "correction_calls": 0,
            "validator_calls": 0,
            "validator_tier": "deterministic",
        }

    def _record_generator_call(self, correction: bool = False) -> None:
        self._tier_telemetry["generator_calls"] += 1
        if correction:
            self._tier_telemetry["correction_calls"] += 1

    def _record_validator_call(self) -> None:
        self._tier_telemetry["validator_calls"] += 1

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
            f"deterministic_validator_checks={counters['validator_calls']} "
            f"correction_calls={counters['correction_calls']} "
            f"validator/generator={ratio:.2f} "
            "(validator: deterministic/free)"
        )

    def _accepts_kwarg(self, method: Any, name: str) -> bool:
        """Whether ``method`` accepts the keyword argument ``name`` (by signature, cached).

        Replaces a broad ``except TypeError`` around the generator ``await`` so a genuine in-body
        TypeError propagates to the outer handler instead of silently triggering a duplicate LLM
        call with reduced kwargs. A method that accepts ``**kwargs`` is treated as accepting any
        name; a method whose signature can't be introspected is also treated permissively.
        """
        # Key by __qualname__ (Class.method), not the bare __name__: two same-named methods of
        # DIFFERENT classes (e.g. a StudentGenerator vs TeacherModel both named generate_quadruplet)
        # otherwise collide in the cache, so the second one is answered from the first's cached
        # signature. __qualname__ disambiguates them; fall back to id() when it is absent.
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

    def _log_preference_pair(self, prompt: str, chosen: str, rejected: str, error: str,
                             quad: Optional[Dict[str, Any]] = None):
        """Logs a self-correction preference pair for DPO/ORPO training.

        Per sp 8th 10-pass T01:29Z twin-gap fix: when `quad` is provided,
        emit a `difficulty` sidecar field on the row (parallel-structure to
        lead's convert_negatives_to_preference_jsonl emission at
        converter.py:236). The DPO loader at gem_pipeline/main.py:190 reads
        `row["difficulty"]` → PreferenceBatch.difficulty → per-pair weighting
        (Phase 2b 701fdd4) when alpha_diff>0. Absent quad or stamping
        failure → no difficulty field (back-compat: row treated as 0.0
        easiest bucket, same as pre-Phase-2b).
        """
        os.makedirs(os.path.dirname(self.preference_log) or ".", exist_ok=True)
        pair = {
            "prompt": f"Instruction: {prompt}\n\nPrevious Attempt Failed with Error:\n{error}\n\nFix the error and provide the corrected response.",
            "chosen": chosen,
            "rejected": rejected
        }
        # Twin-fix: stamp difficulty at harvest time so preference_pairs.jsonl
        # rows from self-correction carry the curriculum signal end-to-end.
        if quad is not None and compute_difficulty_from_structure is not None:
            try:
                stamp = compute_difficulty_from_structure(quad)
                pair["difficulty"] = float(stamp.scalar)
            except (ValueError, KeyError, TypeError):
                # POC heuristic derivers can raise on malformed quads; absent
                # field is the back-compat fallback shape (0.0 easiest bucket).
                pass
        # Per sp T06:20Z 37th-pass NEW HIGH #1 (Pass B): the file write was
        # unguarded — OSError/IOError/PermissionError/disk-full would bubble
        # up to caller, where the outer try/except retroactively marked
        # ADMITTED samples as FAILED (HIGH #2 cascade). Asymmetric defense:
        # compute_difficulty above HAS try/except; file write didn't.
        # Symmetrize: LOUD-stderr fallback so a logging failure surfaces
        # diagnostically + the call returns cleanly (caller-side admit
        # status preserved per HIGH #2 distinction at _process_topic).
        # Encoding UTF-8 explicit per sp Pass 2 MED #3 (was relying on
        # system default).
        try:
            with open(self.preference_log, "a", encoding="utf-8") as f:
                f.write(json.dumps(pair) + "\n")
        except OSError as exc:
            sys.stderr.write(
                f"[PREFERENCE_LOG_FAILED] path={self.preference_log!r} "
                f"exc={type(exc).__name__}: {exc}; preference-pair lost for "
                f"this sample (verification outcome unaffected).\n"
            )

    def _diversity_context(self, topic: str) -> str:
        """Per-attempt nonce to keep deterministic local teachers from repeating exact samples."""
        self._variant_counter += 1
        variant_hint = self._topic_variant_hint(topic, self._variant_counter)
        avoid = self.avoid_examples_by_topic.get(topic, [])[-8:]
        avoid_hint = (
            " Avoid already-saved function names/shapes: " + ", ".join(avoid) + "."
            if avoid else ""
        )
        return (
            f"Variant seed: {self._variant_counter}-{secrets.token_hex(3)} for topic {topic}. "
            "Produce a distinct training sample: vary the function name, constants, input "
            "values, edge cases, and operation shape where the topic allows. Do not repeat "
            "the common/default example for this topic. "
            f"{variant_hint}{avoid_hint}"
        )

    @staticmethod
    def _topic_variant_hint(topic: str, variant_counter: int) -> str:
        text = (topic or "").lower()
        variants = []
        if "computing the return value" in text or "recursive function" in text:
            variants = [
                "Use an iterative unsigned Fibonacci variant named fib_iter_alt; test only small n with exact rows 0 -> 0 and 7 -> 13.",
                "Use unsigned triangular_iter returning n*(n+1u)/2u; test small n exact rows 0 -> 0 and 10 -> 55.",
                "Use an iterative unsigned factorial-with-wrap variant named fact_wrap; test only small n with exact rows 0 -> 1 and 5 -> 120.",
                "Use an iterative unsigned sum-of-squares recurrence named sumsq_iter over i=0..n-1; test only small n with exact rows 0 -> 0 and 6 -> 55.",
                "Use an iterative unsigned countdown-sum recurrence named sum_down_iter; test only small n such as 0 and 8.",
                "Use an iterative unsigned double-step recurrence named two_step_iter that returns 2*n; test only small n with exact rows 0 -> 0 and 6 -> 12.",
                "Use an iterative unsigned parity recurrence named parity_iter returning n & 1u; test exact rows 0 -> 0 and 7 -> 1.",
                "Use unsigned add_three(unsigned n) returning n + 3u; test small n exact rows 0 -> 3 and 6 -> 9.",
            ]
        elif "evaluating bitwise expressions" in text:
            variants = [
                "Use (a & b) | (a ^ b), explaining it equals a | b; test 5,3 -> 7 and 12,10 -> 14.",
                "Use (a ^ b) & mask with a fixed mask parameter; test 12,10,15 -> 6 and 8,3,15 -> 11.",
                "Use (a | b) ^ (a & b), explaining it equals a ^ b; test 5,3 -> 6 and 8,1 -> 9.",
                "Use (~a) & b with uint32_t inputs; test 0x0Fu,0xFFu -> 0xF0u and 0xF0u,0xFFu -> 0x0Fu.",
                "Use (x & 0xAAu) ^ (x & 0x55u); test 0x00u -> 0x00u and 0xFFu -> 0xFFu.",
                "Use (x << 1) ^ x for uint32_t inputs; test 3u -> 5u and 10u -> 30u.",
                "Use a one-argument uint32_t helper low6_with_tag(x) returning (x | 0x30u) & 0x3Fu; test 0x01u -> 0x31u and 0xC0u -> 0x30u.",
                "Use ((x >> 4) & 0x0Fu) ^ (x & 0x0Fu); test 0xABu -> 1u and 0xF0u -> 15u.",
            ]
        elif "masking and flags" in text:
            variants = [
                "Extract the low nibble with x & 15u.",
                "Extract the most-significant high byte of a uint32_t with (x >> 24) & 0xFFu; test 0x12345678u -> 0x12u and 0x000000FFu -> 0x00u.",
                "Return whether any requested flag bits are set.",
                "Set a single flag bit with guarded uint32_t set_bit(uint32_t mask, uint32_t pos): if pos >= 32u return mask; test set_bit(0u,2u) -> 4u and set_bit(8u,1u) -> 10u. Never test set_bit(0u,8u) -> 10u.",
                "Return whether all requested flag bits are set.",
                "Toggle a single flag bit in an unsigned mask.",
                "Replace only the low byte of a uint32_t value.",
                "Clear the low nibble while preserving the other bits.",
            ]
        elif "bit manipulation" in text:
            variants = [
                "Implement uint32_t bitwise AND named and32; test 0x0Fu,0x33u -> 0x03u and 0xF0u,0xCCu -> 0xC0u.",
                "Implement uint32_t bitwise OR named or32; test 0x0Fu,0x30u -> 0x3Fu and 0x80u,0x01u -> 0x81u.",
                "Implement uint32_t bitwise XOR named xor32; test 0x0Fu,0x33u -> 0x3Cu and 0xAAu,0x55u -> 0xFFu.",
                "Implement uint32_t bitwise NOT named invert32; test 0x00000000u -> 0xFFFFFFFFu and 0x000000F0u -> 0xFFFFFF0Fu.",
                "Implement uint32_t clear_bits32(x, mask) as x & ~mask; test 0xFFu,0x0Fu -> 0xF0u and 0xAAu,0x88u -> 0x22u.",
                "Implement uint32_t toggle_bits32(x, mask) as x ^ mask; test 0x0Fu,0x33u -> 0x3Cu and 0xF0u,0x0Fu -> 0xFFu.",
                "Implement uint32_t set_bits32(x, mask) as x | mask; test 0x10u,0x03u -> 0x13u and 0x80u,0x01u -> 0x81u.",
                "Implement uint32_t keep_low_byte32(x) as x & 0xFFu; test 0x1234u -> 0x34u and 0xABCDu -> 0xCDu.",
            ]
        elif "fast math" in text or "bitshifts" in text:
            variants = [
                "Multiply an unsigned value by 8 with x << 3.",
                "Multiply an unsigned value by 4 with x << 2.",
                "Divide an unsigned value by 2 with x >> 1.",
                "Compute x*3 as (x << 1) + x for small unsigned test values.",
                "Compute x*5 as (x << 2) + x for small unsigned test values.",
                "Compute x*9 as (x << 3) + x for small unsigned test values.",
                "Extract floor(x/4) with x >> 2 for unsigned test values.",
                "Compute x*10 as (x << 3) + (x << 1) for small unsigned test values.",
            ]
        elif "compact structs" in text or "bitfields" in text:
            variants = [
                "Pack two bytes into uint16_t as pack16.",
                "Pack two nibbles into one byte as pack_nibbles; test 0x0A,0x05 -> 0xA5 and 0x0F,0x00 -> 0xF0. Never expect 0xAB for 0x0A,0x05.",
                "Extract the high byte from a uint16_t as high_byte16.",
                "Extract the low byte from a uint16_t as low_byte16.",
                "Pack a 3-bit field and a 5-bit field into one byte as pack_3_5; test 0,0 -> 0x00 and 7,31 -> 0xFF.",
                "Extract the high nibble from a uint8_t as high_nibble8.",
                "Extract the low nibble from a uint8_t as low_nibble8.",
                "Replace the high byte of a uint16_t as replace_high_byte16.",
            ]
        if not variants:
            return ""
        return "Variant family: " + variants[(variant_counter - 1) % len(variants)]

    async def _process_topic(self, topic: str, is_batch_correction: bool = False, original_quad: Optional[Dict] = None) -> Dict[str, Any]:
        """
        Generates and verifies code with RAG and failure harvesting.
        """
        async with self.semaphore:
            last_quad = None
            last_v_res = None
            failure_stage = "retrieval"
            try:
                # Retrieval is optional producer infrastructure.  Keep it
                # inside this topic's failure boundary so one corrupt catalog
                # lookup becomes one failed record instead of cancelling every
                # sibling in asyncio.gather().
                rag_context = (
                    self.retrieval_engine.retrieve(topic)
                    if self.retrieval_engine else ""
                )
                failure_stage = "generation"
                # Generation Phase
                if asyncio.iscoroutinefunction(self.generator.generate_quadruplet):
                    grounding = self.grounding_lookup(topic) if self.grounding_lookup else None
                    correction_errors = (
                        "\n".join(original_quad.get("errors", []))
                        if is_batch_correction and original_quad and original_quad.get("errors")
                        else None
                    )
                    correction_code = (
                        original_quad.get("code")
                        if is_batch_correction and original_quad
                        else None
                    )
                    diversity_context = (
                        None if is_batch_correction
                        else self._diversity_context(topic)
                    )
                    # If batch correction, grounding could be the correction brief.
                    # Build kwargs from the generator signature (cached) instead of catching a
                    # TypeError around the await -- older generators that lack agent_context/return_all
                    # simply don't receive them, while a real in-body TypeError now propagates to the
                    # outer handler instead of silently double-spending tokens on a second LLM call.
                    gq = self.generator.generate_quadruplet
                    gq_kwargs = {
                        "error_log": correction_errors,
                        "previous_code": correction_code,
                        "grounding": (grounding or rag_context),
                    }
                    if self._accepts_kwarg(gq, "agent_context"):
                        gq_kwargs["agent_context"] = diversity_context
                    want_all = self._accepts_kwarg(gq, "return_all")
                    if want_all:
                        gq_kwargs["return_all"] = True
                    self._record_generator_call(correction=is_batch_correction)
                    result = await gq(topic, **gq_kwargs)
                    quads = result if want_all else [result]
                else:
                    self._record_generator_call(correction=is_batch_correction)
                    quads = [self.generator.generate_quadruplet(topic)]
                
                # Verification Phase
                collect_all_admitted = (
                    not is_batch_correction
                    and int(getattr(self.generator, "samples_per_call", 1)) > 1
                )
                # Multi-sample mode returns a LIST of per-quad records -- admitted AND rejected --
                # so run_pipeline/log_yield count every attempt (item 8). Single-sample mode leaves
                # this empty and returns one record via the admit early-return / fallback below.
                collected_results = []
                for quad in quads:
                    if not quad.get("testbench") or not quad["testbench"].strip():
                        v_res = {"success": False, "errors": ["Contract violation: 'testbench' is empty; execution verification bypassed."], "failure_kind": "contract_violation"}
                        admitted = False
                    else:
                        loop = asyncio.get_event_loop()
                        # Single admission chokepoint: compiler oracle + testbench adequacy +
                        # reasoning/citation gate (admit_c_quad). Keeping the gate in ONE function
                        # means induction/STaR/this orchestrator/evolution can't drift apart.
                        self._record_validator_call()
                        adm = await loop.run_in_executor(
                            None, admit_c_quad, self.verifier, quad, self.enforce_citations
                        )
                        v_res = adm["verification"]   # labelled (testbench_inadequate / reasoning_rejected) on rejection
                        admitted = adm["admitted"]
                        # Persist F6 forced-edge evidence + judge verdict into the record (sp's dangle
                        # finding, half 2; codex H6-seam extension thread 409c5148): the H6/R6 audit
                        # trail must carry forward both spec_evidence (WHAT domain) and spec_judge_verdict
                        # (WHY admit) so converter.py (c58aced + d09f4fe + 2bce8ba) can serialize them to
                        # the SFT JSONL line. SSOT helper carry_spec_markers (engine.py) ensures all 6
                        # writer sites (base/evolve here + admit_output_candidates + run_induction +
                        # star_loop + repair_bugfix) propagate identically -- prevents the seam-miss
                        # codex caught (4 of 6 sites originally dropped BOTH markers).
                        v_res = carry_spec_markers(v_res, adm)

                    if admitted:
                        # codex sample-gen audit (HIGH): only log a DPO pair when the REJECTED side is a
                        # real, semantically-JUDGED failure. A no-candidate/transport/timeout first attempt
                        # (or the outer-except empty-sample enqueue) carries empty/placeholder code plus an
                        # infra error string — logging it bakes a wrong-label preference row (chosen vs an
                        # answer that was never actually judged). Require non-empty rejected code AND a
                        # non-infra failure category before harvesting.
                        _orig_code = original_quad.get("code") if original_quad else None
                        _has_real_rejected = isinstance(_orig_code, str) and _orig_code.strip() != ""
                        _is_infra_reject = (original_quad or {}).get("category") in _INFRA_FAILURE_CATEGORIES
                        # codex sample-gen audit (HIGH, high-effort rerun): the DPO prompt must be the
                        # ORIGINAL failed task's instruction (what the REJECTED answer addressed), not the
                        # corrected sample's — a correction that changed the instruction would otherwise
                        # train chosen vs rejected over DIFFERENT tasks. Pin to original_quad's instruction
                        # and SKIP logging entirely when the correction materially drifted the task.
                        _orig_instr = (original_quad or {}).get("instruction")
                        _corr_instr = quad.get("instruction")
                        _instr_preserved = (
                            isinstance(_orig_instr, str) and _orig_instr.strip() != ""
                            and (not isinstance(_corr_instr, str)
                                 or _corr_instr.strip() == _orig_instr.strip())
                        )
                        if (is_batch_correction and original_quad and _has_real_rejected
                                and not _is_infra_reject and _instr_preserved):
                            # codex sample-gen audit (MED, high-effort rerun): normalize reasoning through
                            # the SSOT renderer (a list/dict trace would otherwise bake a Python repr into
                            # the DPO row) and strip any reserved <thought> delimiters the trace already
                            # carries, so the single wrapper below can't nest/break — same discipline as
                            # converter.py and the english preference path.
                            _chosen_r = reasoning_body_text(
                                quad.get("reasoning", ""))
                            _rejected_r = reasoning_body_text(
                                original_quad.get("reasoning", ""))
                            chosen = f"<think>{_chosen_r}</think>\n{quad['code']}"
                            rejected = f"<think>{_rejected_r}</think>\n{original_quad.get('code', '')}"
                            # Pass quad through so _log_preference_pair can stamp difficulty
                            # via the SSOT (sp 8th-pass twin-gap fix; closes the parallel-
                            # structure analog of lead's converter.py:236 sidecar emission).
                            # Per sp T06:20Z 37th-pass NEW HIGH #2 (Pass D): wrap the
                            # _log_preference_pair call so ANY exception inside it
                            # (file write OSError post HIGH #1; future-introduced new
                            # exception classes) doesn't bubble to outer except + cause
                            # admitted samples to be retroactively marked FAILED.
                            # Defense-in-depth: HIGH #1 catches file-write OSError
                            # internally; HIGH #2 caller-side catches any RESIDUAL
                            # exception so verification success is not conflated with
                            # logging success at the inflection point. Observability
                            # metrics (admitted vs pipeline_error) stay accurate.
                            try:
                                # Prompt keyed on the ORIGINAL instruction (the task both sides address).
                                self._log_preference_pair(_orig_instr, chosen, rejected,
                                                           "\n".join(original_quad.get("errors", [])),
                                                           quad=quad)
                            except Exception as _log_exc:
                                sys.stderr.write(
                                    f"[PREFERENCE_LOG_RESIDUAL_EXC] topic={topic!r} "
                                    f"exc={type(_log_exc).__name__}: {_log_exc}; "
                                    f"logging-failure is SECONDARY — sample verification "
                                    f"still SUCCEEDED; admitted_result returned cleanly.\n"
                                )
                        admitted_result = {
                            "quadruplet": quad,
                            "verification": v_res,
                            "attempts": 1
                        }
                        if collect_all_admitted:
                            collected_results.append(admitted_result)
                            continue
                        return admitted_result

                    # Immediate triage — no retry
                    if not is_batch_correction and getattr(self, "failure_queue", None):
                        from src.verification.triage import FailureClassifier
                        category = FailureClassifier.classify(v_res)
                        self.failure_queue.enqueue(
                            category=category,
                            topic=topic,
                            instruction=quad.get("instruction", ""),
                            code=quad["code"],
                            testbench=quad.get("testbench", ""),
                            errors=v_res.get("errors", []),
                            reasoning=quad.get("reasoning", "")
                        )

                    # Multi-sample honesty (item 8): a rejected sibling must still count toward the
                    # yield denominator -- single-sample accounting counts every attempt, so collect
                    # this rejected record too. Otherwise samples_per_call>1 yield is inflated
                    # (rejected siblings vanish from log_yield's total_attempts).
                    if collect_all_admitted:
                        collected_results.append({
                            "quadruplet": quad,
                            "verification": v_res,
                            "attempts": 1,
                        })

                    last_quad = quad
                    last_v_res = v_res
                    continue

                if collected_results:
                    return collected_results

                # Per sp T06:40Z 39th-pass Pass C LOW: include failure_kind in the
                # fallback dict so histogram bucketing at line ~503 has an
                # explicit kind instead of falling back to the "unknown" default.
                # Schema-contract consistency with admit_c_quad + outer-except
                # paths which DO emit failure_kind. Triggering: all quads in
                # batch rejected AND last_v_res is None (loop never ran).
                return {
                    "quadruplet": last_quad if last_quad else {"topic": topic},
                    "verification": last_v_res if last_v_res else {
                        "success": False,
                        "errors": ["No valid candidates generated"],
                        "failure_kind": "no_generation",
                    },
                    "attempts": 1
                }

            except Exception as e:
                # Disjoint failure buckets (S7 histogram honesty -- flagged by pylon/agent/sp on gen-20):
                # a generation-PARSE failure (the teacher emitted output that didn't yield a valid quad ->
                # "No valid candidate") is NOT an exec timeout. Conflating them masks real timeouts inside
                # the no-candidate bucket AND inflates "infrastructure_timeout" with generation failures, so
                # the histogram can't be trusted. Classify by cause.
                msg = str(e)
                if failure_stage == "retrieval":
                    kind = "infrastructure_error"
                else:
                    kind = ("no_candidate"
                            if "no valid candidate" in msg.lower()
                            else "infrastructure_timeout")
                v_res = {"success": False, "errors": [f"Pipeline error: {msg}"], "failure_kind": kind}
                if hasattr(self, 'failure_queue') and self.failure_queue:
                    from src.verification.triage import FailureClassifier
                    cat = FailureClassifier.classify(v_res)
                    self.failure_queue.enqueue(
                        category=cat,
                        topic=topic,
                        instruction="",
                        code="",
                        testbench="",
                        errors=v_res["errors"],
                        reasoning=""
                    )
                return {
                    "quadruplet": {"topic": topic},
                    "verification": v_res,
                    "attempts": 1
                }

    async def evolve_and_verify(self, quadruplet: Dict[str, Any]) -> Dict[str, Any]:
        """
        Evolves an existing quadruplet and verifies it with retries.
        """
        async with self.semaphore:
            current_error = None
            # Start with the original code as a reference for the first evolution
            current_code = quadruplet["code"]
            topic = quadruplet["topic"]

            # Evolution requires a generator that can scale complexity (TeacherModel).
            # StudentGenerator has no scale_complexity -> fail clearly, not with an opaque
            # AttributeError swallowed by the retry loop's bare except.
            if not hasattr(self.generator, "scale_complexity"):
                return {
                    "quadruplet": quadruplet,
                    "verification": {"success": False,
                                     "errors": ["Generator does not support evolution (no scale_complexity); use a TeacherModel."]},
                    "attempts": 0,
                }

            try:
                # First attempt is a pure evolution. Decide return_all support by signature (cached)
                # rather than catching TypeError around the await, so a genuine in-body TypeError
                # surfaces instead of masquerading as a missing-kwarg fallback + duplicate LLM call.
                if asyncio.iscoroutinefunction(self.generator.scale_complexity):
                    sc = self.generator.scale_complexity
                    if self._accepts_kwarg(sc, "return_all"):
                        evolved_quads = await sc(quadruplet, return_all=True)
                    else:
                        evolved_quads = [await sc(quadruplet)]
                else:
                    evolved_quads = [self.generator.scale_complexity(quadruplet)]

                # Verification
                last_quad = None
                last_v_res = None
                for evolved_quad in evolved_quads:
                    if not evolved_quad.get("testbench") or not evolved_quad["testbench"].strip():
                        v_res = {"success": False, "errors": ["Contract violation: 'testbench' is empty; execution verification bypassed."], "failure_kind": "contract_violation"}
                        admitted = False
                    else:
                        loop = asyncio.get_event_loop()
                        # Same single admission chokepoint as the base path (admit_c_quad adds the
                        # testbench-adequacy gate the evolution path previously lacked).
                        adm = await loop.run_in_executor(
                            None, admit_c_quad, self.verifier, evolved_quad, self.enforce_citations
                        )
                        v_res = adm["verification"]
                        admitted = adm["admitted"]
                        v_res = carry_spec_markers(v_res, adm)   # SSOT (same as base path)

                    if admitted:
                        return {
                            "quadruplet": evolved_quad,
                            "verification": v_res,
                            "attempts": 1
                        }

                    if getattr(self, "failure_queue", None):
                        from src.verification.triage import FailureClassifier
                        category = FailureClassifier.classify(v_res)
                        self.failure_queue.enqueue(
                            category=category,
                            topic=f"{topic} (Evolved)",
                            instruction=evolved_quad.get("instruction", ""),
                            code=evolved_quad["code"],
                            testbench=evolved_quad.get("testbench", ""),
                            errors=v_res.get("errors", []),
                            reasoning=evolved_quad.get("reasoning", "")
                        )

                    last_quad = evolved_quad
                    last_v_res = v_res
                    continue
                
                # Per sp T06:40Z 39th-pass Pass C LOW: include failure_kind in
                # the evolve_and_verify fallback (parallel-structure to the
                # _process_topic fallback above).
                return {
                    "quadruplet": last_quad if last_quad else quadruplet,
                    "verification": last_v_res if last_v_res else {
                        "success": False,
                        "errors": ["No valid candidates generated"],
                        "failure_kind": "no_generation",
                    },
                    "attempts": 1
                }

            except Exception as e:
                msg = str(e)
                kind = "no_candidate" if "no valid candidate" in msg.lower() else "infrastructure_timeout"
                return {
                    "quadruplet": {"topic": topic},
                    "verification": {"success": False, "errors": [msg], "failure_kind": kind},
                    "attempts": 1
                }

    def log_yield(self, results: List[Dict[str, Any]], context: str = ""):
        """
        Calculates and logs the Effective Yield from a list of results.
        """
        total_attempts = sum(r.get("attempts", 1) for r in results)
        successful_samples = sum(1 for r in results if r.get("verification", {}).get("success"))
        yield_rate = (successful_samples / total_attempts) * 100 if total_attempts > 0 else 0

        # Per-batch failure-kind breakdown (incl spec_overclaim_overflow, the F6 reject) -> accrue cumulatively
        # so the running fail-rate + histogram print every batch, not just at completion.
        cum = self._cumulative_yield
        cum["admitted"] += successful_samples
        cum["attempts"] += total_attempts
        for r in results:
            v = r.get("verification", {})
            if v.get("success"):
                continue
            kind = v.get("failure_kind") or "unknown"
            cum["by_kind"][kind] = cum["by_kind"].get(kind, 0) + 1

        ctx_str = f" ({context})" if context else ""
        cum_rate = (cum["admitted"] / cum["attempts"] * 100) if cum["attempts"] else 0
        kind_str = ", ".join(f"{k}={n}" for k, n in sorted(cum["by_kind"].items())) or "none"
        print(f"\n--- Pipeline Analytics{ctx_str} ---")
        print(f"Successful Samples: {successful_samples}")
        print(f"Total Attempts (incl. retries): {total_attempts}")
        print(f"Effective Yield: {yield_rate:.2f}%")
        print(f"[CUMULATIVE] admitted {cum['admitted']}/{cum['attempts']} ({cum_rate:.1f}%) | "
              f"rejects by kind: {kind_str}")
        print(f"--------------------------\n", flush=True)

    async def run_pipeline(self, topics: List[str]) -> List[Dict[str, Any]]:
        """
        Runs the full pipeline for a list of topics.
        """
        tasks = [self._process_topic(topic) for topic in topics]
        nested_results = await asyncio.gather(*tasks)
        results = []
        for item in nested_results:
            if isinstance(item, list):
                results.extend(item)
            else:
                results.append(item)
        self.log_yield(results)
        return results
