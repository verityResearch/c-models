import re
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable, Dict, List, Optional
from src.verification.engine import (
    VerificationEngine, extract_signatures, _oracle_result_contract_error,
)


class ModelAuditor:
    # The model emits reasoning inside canonical <think> tags; legacy
    # <thought> checkpoints remain readable.
    # (converter.py's encapsulation), optionally with a ```c fence. Extract code
    # only from a structurally valid leading envelope; malformed wrappers are an
    # interface failure and never reach GCC.
    _LEADING_REASONING_OPEN = re.compile(
        r"^\s*<(think|thought)>", re.I)
    _RESERVED_REASONING_TAG = re.compile(
        r"</?(think|thought)>", re.I)
    _LEADING_RESERVED_REASONING_TAG = re.compile(
        r"^\s*</?(think|thought)>", re.I)
    # IGNORECASE so an uppercase ```C fence is recognized too -- otherwise the prose is fed to gcc
    # and the answer mis-reads as a compile failure (sample-validator review, 2026-06-27).
    _CODE_FENCE = re.compile(r"```c\s*(.*?)```", re.S | re.I)

    def __init__(
            self,
            model: Any,
            verifier: VerificationEngine,
            verification_workers: Optional[int] = None,
            *,
            extract_later_code: bool = True,
            enforce_declared_interface: bool = False):
        self.model = model
        self.verifier = verifier
        if not isinstance(extract_later_code, bool):
            raise TypeError("extract_later_code must be a boolean")
        if not isinstance(enforce_declared_interface, bool):
            raise TypeError("enforce_declared_interface must be a boolean")
        self.extract_later_code = extract_later_code
        self.enforce_declared_interface = enforce_declared_interface
        if verification_workers is None:
            raw_workers = os.getenv("STRICT_C_AUDIT_WORKERS", "4")
            try:
                verification_workers = int(raw_workers)
            except ValueError as exc:
                raise ValueError(
                    "STRICT_C_AUDIT_WORKERS must be a positive integer"
                ) from exc
        if (isinstance(verification_workers, bool)
                or not isinstance(verification_workers, int)
                or verification_workers <= 0):
            raise ValueError("verification_workers must be a positive integer")
        self.verification_workers = verification_workers

    @staticmethod
    def _canonical_prototype(value: str) -> str:
        """Normalize insignificant layout while retaining the declared ABI."""
        normalized = " ".join(value.strip().removesuffix(";").split())
        normalized = re.sub(r"\s*([(),*\[\]])\s*", r"\1", normalized)
        return normalized

    @staticmethod
    def _signature_function_name(signature: str) -> str | None:
        pointer = re.search(r"\(\s*\*+\s*([A-Za-z_]\w*)\s*\(", signature)
        if pointer is not None:
            return pointer.group(1)
        ordinary = re.search(r"\b([A-Za-z_]\w*)\s*\(", signature)
        return ordinary.group(1) if ordinary is not None else None

    @classmethod
    def _extract_answer_code_with_policy(
            cls,
            body: str,
            *,
            extract_later_code: bool,
    ) -> tuple[str | None, Dict[str, Any]]:
        """Extract raw code or one complete leading C fence.

        Historical audits accept the first C fence anywhere in an answer.  A
        governed experiment can disable that compatibility behavior so prose,
        an earlier malformed fragment, or a second fence cannot be skipped in
        favor of later compilable code.
        """
        fences = list(cls._CODE_FENCE.finditer(body))
        if not fences:
            return body.strip(), {
                "status": "raw_answer",
                "c_fence_count": 0,
                "later_code_extraction": False,
            }
        if extract_later_code:
            return fences[0].group(1).strip(), {
                "status": "first_c_fence",
                "c_fence_count": len(fences),
                "later_code_extraction": bool(body[:fences[0].start()].strip()),
            }
        full = re.fullmatch(r"\s*```c\s*(.*?)```\s*", body, re.S | re.I)
        if full is None or len(fences) != 1:
            return None, {
                "status": "later_or_ambiguous_code_fence",
                "c_fence_count": len(fences),
                "later_code_extraction": True,
            }
        return full.group(1).strip(), {
            "status": "single_leading_c_fence",
            "c_fence_count": 1,
            "later_code_extraction": False,
        }

    def _extract_answer_code(
            self, body: str) -> tuple[str | None, Dict[str, Any]]:
        return self._extract_answer_code_with_policy(
            body, extract_later_code=self.extract_later_code)

    @classmethod
    def _declared_interface(
            cls,
            code: str,
            sample: Dict[str, Any],
    ) -> Dict[str, Any]:
        expected_symbol = sample.get("function")
        expected_prototype = sample.get("prototype")
        if (
            not isinstance(expected_symbol, str)
            or not expected_symbol.strip()
            or not isinstance(expected_prototype, str)
            or not expected_prototype.strip()
        ):
            return {
                "status": "missing_expected_interface",
                "expected_symbol": expected_symbol,
                "expected_prototype": expected_prototype,
                "defined_signatures": [],
                "declared_symbol_adheres": False,
                "prototype_adheres": False,
            }
        signatures = extract_signatures(code)
        matching = [
            signature
            for signature in signatures
            if cls._signature_function_name(signature) == expected_symbol
        ]
        symbol_adheres = len(matching) == 1
        prototype_adheres = (
            symbol_adheres
            and cls._canonical_prototype(matching[0])
            == cls._canonical_prototype(expected_prototype)
        )
        return {
            "status": (
                "valid"
                if symbol_adheres and prototype_adheres
                else "prototype_mismatch"
                if symbol_adheres
                else "declared_symbol_mismatch"
            ),
            "expected_symbol": expected_symbol,
            "expected_prototype": expected_prototype,
            "defined_signatures": signatures,
            "declared_symbol_adheres": symbol_adheres,
            "prototype_adheres": prototype_adheres,
        }

    @classmethod
    def _split_response_envelope(cls, response: str) -> tuple[str, Dict[str, Any]]:
        """Extract code only from an absent or structurally valid envelope."""
        raw_tags = list(cls._RESERVED_REASONING_TAG.finditer(response))
        opening = cls._LEADING_REASONING_OPEN.match(response)
        base = {
            "present": opening is not None,
            "valid": True,
            "closed": False,
            "format": None,
            "status": "absent",
            "raw_open_count": sum(
                not match.group(0).lstrip().startswith("</")
                for match in raw_tags
            ),
            "raw_close_count": sum(
                match.group(0).lstrip().startswith("</")
                for match in raw_tags
            ),
        }
        if opening is None:
            return response, base

        tag = opening.group(1).lower()
        base["format"] = tag
        closing = re.compile(rf"</{re.escape(tag)}>", re.I).search(
            response, opening.end())
        if closing is None:
            base.update({"valid": False, "status": "unclosed"})
            return "", base

        base["closed"] = True
        reasoning_body = response[opening.end():closing.start()]
        if cls._RESERVED_REASONING_TAG.search(reasoning_body):
            base.update({
                "valid": False,
                "status": "nested_or_mixed_reserved_tag",
            })
            return "", base

        answer = response[closing.end():]
        if cls._LEADING_RESERVED_REASONING_TAG.match(answer):
            base.update({
                "valid": False,
                "status": "extra_leading_reserved_tag",
            })
            return "", base

        base["status"] = "valid"
        return answer, base

    def _prepare_sample(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        """Takes a holdout sample, prompts the model, and verifies the response against the sample's
        testbench. A sample with NO testbench is UNAUDITABLE (behavior can't be checked) -- it is
        flagged ``auditable=False`` rather than counted as a vacuous compile-only pass.

        Per sp T06:10Z 36th-pass 10th-baseline-candidate Pass D LOW defensive observations:
          D6: missing 'instruction' key on quadruplet would raise KeyError without defensive
              check — mark as unauditable with diagnostic rather than crash the audit run.
          D8: model.generate() returning None would crash regex.sub() — fall back to empty
              string so verification path proceeds with explicit empty-response semantics.
        Both close defensive-coding gaps on the evaluation backbone; behavior on sound input
        is byte-unchanged.
        """
        data = sample.get("quadruplet", sample)
        # D6 defensive: missing 'instruction' is unauditable + diagnostic, not crash
        if "instruction" not in data:
            return {"success": False, "auditable": False, "generated": False, "model_response": "",
                    "verification": {"success": False,
                                     "errors": ["holdout sample quadruplet missing 'instruction' key"]}}
        # Per sp T07:40Z 45th-pass Pass E E3 HIGH (Tier-1 type-completeness): the
        # quadruplet schema documents 'instruction' as str, but no isinstance check
        # enforces it. Non-str (dict / int / None) reaches model.generate() which
        # may accept it depending on backend, then regex.sub crashes downstream.
        # Enforce str at the boundary so contract violations fail loud + early.
        prompt = data["instruction"]
        if not isinstance(prompt, str):
            return {"success": False, "auditable": False, "generated": False, "model_response": "",
                    "verification": {"success": False,
                                     "errors": [f"holdout sample 'instruction' must be str, "
                                                f"got {type(prompt).__name__} (Pass E type-completeness)"]}}
        model_response = self.model.generate(prompt) if hasattr(self.model, "generate") else ""
        # D8 defensive: model.generate() may return None on backend failure / sentinel-no-response;
        # regex.sub crashes on None. Coerce to empty so verification path proceeds with explicit
        # empty-response semantics (fails verification rather than crashes the audit run).
        if model_response is None:
            model_response = ""
        # Per sp T07:40Z 45th-pass Pass E E4 CRITICAL (Tier-1 type-completeness): D8
        # coerced None, but model.generate() can also return non-str types (dict /
        # int / list) on misbehaving backends. regex.sub(pattern, "", non_str)
        # crashes TypeError — the audit run dies on a single misbehaving backend
        # response. Coerce to str at the boundary so flow continues + the bad
        # response is recorded in the verification.errors diagnostic.
        if not isinstance(model_response, str):
            model_response = str(model_response)

        body, envelope = self._split_response_envelope(model_response)

        testbench = data.get("testbench")
        # Per sp T07:40Z 45th-pass Pass E E5 HIGH (Tier-1 type-completeness): the
        # quadruplet schema documents 'testbench' as str-or-absent, but no isinstance
        # check enforces it. Non-str-non-None (dict / int) would reach verify_c_code
        # which expects str. Enforce str-or-None at the boundary (None falls through
        # to the falsy-check below; non-str-non-None is contract violation).
        if testbench is not None and not isinstance(testbench, str):
            return {"success": False, "auditable": False, "generated": True,
                    "model_response": model_response, "reasoning_envelope": envelope,
                    "verification": {"success": False,
                                     "errors": [f"holdout sample 'testbench' must be str-or-None, "
                                                f"got {type(testbench).__name__} (Pass E type-completeness)"]}}
        if not testbench:
            # No testbench -> correctness cannot be verified. Counting a bare compile as success is a
            # vacuous pass that inflates accuracy (2nd-audit). Mark unauditable instead of lying.
            return {"success": False, "auditable": False, "generated": True,
                    "model_response": model_response, "reasoning_envelope": envelope,
                    "verification": {"success": False, "errors": ["holdout sample has no testbench to verify against"]}}

        if not envelope["valid"]:
            return {
                "success": False,
                "auditable": True,
                "generated": True,
                "model_response": model_response,
                "reasoning_envelope": envelope,
                "verification": {
                    "success": False,
                    "failure_kind": "malformed_reasoning_envelope",
                    "errors": [
                        "model response has malformed leading reasoning "
                        f"envelope: {envelope['status']}"
                    ],
                },
            }

        code, answer_extraction = self._extract_answer_code(body)
        if code is None:
            return {
                "success": False,
                "auditable": True,
                "generated": True,
                "model_response": model_response,
                "reasoning_envelope": envelope,
                "answer_extraction": answer_extraction,
                "verification": {
                    "success": False,
                    "failure_kind": "interface_mismatch",
                    "errors": [
                        "model answer requires forbidden later or ambiguous "
                        "C-fence extraction"
                    ],
                },
            }

        declared_interface = None
        if self.enforce_declared_interface:
            declared_interface = self._declared_interface(code, sample)
            if declared_interface["status"] == "missing_expected_interface":
                return {
                    "success": False,
                    "auditable": False,
                    "generated": True,
                    "model_response": model_response,
                    "reasoning_envelope": envelope,
                    "answer_extraction": answer_extraction,
                    "declared_interface": declared_interface,
                    "verification": {
                        "success": False,
                        "failure_kind": "evaluation_contract_error",
                        "errors": [
                            "bound evaluation row lacks its declared function "
                            "or prototype"
                        ],
                    },
                }
            if (
                declared_interface["declared_symbol_adheres"] is not True
                or declared_interface["prototype_adheres"] is not True
            ):
                return {
                    "success": False,
                    "auditable": True,
                    "generated": True,
                    "model_response": model_response,
                    "reasoning_envelope": envelope,
                    "answer_extraction": answer_extraction,
                    "declared_interface": declared_interface,
                    "verification": {
                        "success": False,
                        "failure_kind": "interface_mismatch",
                        "errors": [
                            "model answer does not define the exact declared "
                            "function prototype"
                        ],
                    },
                }

        return {
            "_verification_pending": True,
            "code": code,
            "testbench": testbench,
            "model_response": model_response,
            "reasoning_envelope": envelope,
            "answer_extraction": answer_extraction,
            "declared_interface": declared_interface,
        }

    def _verify_prepared(self, prepared: Dict[str, Any]) -> Dict[str, Any]:
        if not prepared.get("_verification_pending"):
            return prepared
        v_res = self.verifier.verify_c_code(
            prepared["code"], prepared["testbench"]
        )
        contract_error = _oracle_result_contract_error(v_res)
        if contract_error is not None:
            v_res = {
                "success": False,
                "failure_kind": "infrastructure_error",
                "errors": [f"Oracle result contract: {contract_error}."],
            }
        result = {
            "success": v_res["success"],
            "auditable": True,
            "generated": True,
            "model_response": prepared["model_response"],
            "reasoning_envelope": prepared["reasoning_envelope"],
            "answer_extraction": prepared["answer_extraction"],
            "verification": v_res,
        }
        if prepared.get("declared_interface") is not None:
            result["declared_interface"] = prepared["declared_interface"]
        return result

    @staticmethod
    def _envelope_summary(results: List[Dict[str, Any]]) -> Dict[str, Any]:
        statuses: Dict[str, int] = {}
        for result in results:
            envelope = result.get("reasoning_envelope")
            status = (
                str(envelope.get("status"))
                if isinstance(envelope, dict)
                else "not_generated"
            )
            statuses[status] = statuses.get(status, 0) + 1
        return {
            "present": sum(
                1 for result in results
                if isinstance(result.get("reasoning_envelope"), dict)
                and result["reasoning_envelope"].get("present") is True
            ),
            "malformed": sum(
                1 for result in results
                if isinstance(result.get("reasoning_envelope"), dict)
                and result["reasoning_envelope"].get("valid") is False
            ),
            "status_counts": dict(sorted(statuses.items())),
        }

    def evaluate_sample(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        """Generate and verify one sample synchronously."""
        return self._verify_prepared(self._prepare_sample(sample))

    def run_audit(
            self,
            holdout_dataset: List[Dict[str, str]],
            *,
            max_workers: Optional[int] = None,
            progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> Dict[str, Any]:
        """Generate serially, then run independent verifier jobs concurrently.

        Model generation remains ordered because accelerator-backed model objects
        are not assumed thread-safe. The expensive GCC/container verifier stage is
        parallelized with a small bounded pool, and result ordering remains identical
        to the holdout ordering.
        """
        workers = self.verification_workers if max_workers is None else max_workers
        if (isinstance(workers, bool) or not isinstance(workers, int)
                or workers <= 0):
            raise ValueError("max_workers must be a positive integer")
        prepared = [self._prepare_sample(sample) for sample in holdout_dataset]
        total = len(prepared)
        results: List[Optional[Dict[str, Any]]] = [None] * total
        pending = []
        completed = 0
        for index, row in enumerate(prepared):
            if row.get("_verification_pending"):
                pending.append((index, row))
            else:
                results[index] = row
                completed += 1
                if progress_callback is not None:
                    progress_callback(completed, total)
        if pending:
            with ThreadPoolExecutor(max_workers=min(workers, len(pending))) as pool:
                futures = {
                    pool.submit(self._verify_prepared, row): index
                    for index, row in pending
                }
                for future in as_completed(futures):
                    results[futures[future]] = future.result()
                    completed += 1
                    if progress_callback is not None:
                        progress_callback(completed, total)

        final_results = [row for row in results if row is not None]
        if len(final_results) != total:
            raise RuntimeError("audit result assembly lost a sample")
        results = final_results
        auditable = [r for r in results if r.get("auditable", True)]
        success_count = sum(1 for r in auditable if r["success"] is True)
        return {
            "total": len(holdout_dataset),
            "auditable": len(auditable),
            "skipped_no_testbench": len(results) - len(auditable),
            "success_count": success_count,
            # Accuracy is over AUDITABLE samples only -- a testbench-less sample is neither a pass nor a
            # fail of the model, and including it (as either) would make the number untrustworthy.
            "accuracy": success_count / max(len(auditable), 1),
            "details": results,
            "reasoning_envelope_summary": self._envelope_summary(results),
        }
