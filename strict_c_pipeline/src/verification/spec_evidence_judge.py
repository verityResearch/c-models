"""spec_evidence_judge — skeptical post-gate judge for F6 tier-(b) quarantines.

Track: docs/roadmap/tracks/spec_evidence_20260627/ (Phase 1).

The C verification engine's F6 forced-edge overflow audit attaches `spec_evidence`
to admit_c_quad results when a candidate's reasoning narrows the input domain in
prose (tier-(b) quarantine, `failure_kind = "spec_overflow_narrowing_quarantined"`).
The gate cannot judge task-justified (S0: spec genuinely requires the narrowing)
vs convenient-dodge (S5: candidate narrowed to avoid the overflow rather than
because the spec demands it) on its own.

This module is that consumer: an async helper that an enabled `admit_c_quad`
wiring can call to re-examine the quarantined sample and render a confirmed
verdict.

Behavior is fail-closed at every layer: any non-200, non-dict, unreachable judge,
malformed verdict, or injection-pattern-bearing input field returns
`verdict="inconclusive"` (which the caller in `admit_c_quad` must keep treating
as a quarantine — preserving the current safe default when the judge isn't
configured or fails).
"""
import json
import os
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
import importlib.util as _ilu

import aiohttp

# Cross-component import of english_meaning_pipeline/src/verification/prompt_safety
# (CLAUDE.md pattern: both pipelines have a top-level `src` package, so a direct
# `from src.verification.prompt_safety import ...` would collide with this module's
# own `src.verification.*` namespace at import time. importlib.util.spec_from_file_location
# bypasses sys.path entirely; the path is anchored on __file__ so it resolves correctly
# whether the importer runs from repo-root, from strict_c_pipeline/, or from a test
# inside strict_c_pipeline/tests/.)
_REPO_ROOT = Path(__file__).resolve().parents[3]
_PS_PATH = _REPO_ROOT / "english_meaning_pipeline" / "src" / "verification" / "prompt_safety.py"
_ps_spec = _ilu.spec_from_file_location("_se_prompt_safety", str(_PS_PATH))
_prompt_safety = _ilu.module_from_spec(_ps_spec)
_ps_spec.loader.exec_module(_prompt_safety)
new_marker = _prompt_safety.new_marker
injection_guard = _prompt_safety.injection_guard
fence = _prompt_safety.fence
contains_injection_attempt = _prompt_safety.contains_injection_attempt

# Endpoint identity is the same trust question in both pipelines. Load the
# stdlib-only English config module by file path (rather than importing its
# colliding top-level ``src`` package) so spec and thought judges cannot drift
# from generation/validation independence checks.
_ENDPOINT_CONFIG_PATH = _REPO_ROOT / "english_meaning_pipeline" / "src" / "config.py"
_endpoint_spec = _ilu.spec_from_file_location(
    "_shared_prompt_endpoint_config", str(_ENDPOINT_CONFIG_PATH))
_endpoint_config = _ilu.module_from_spec(_endpoint_spec)
_endpoint_spec.loader.exec_module(_endpoint_config)
normalize_prompt_endpoint = _endpoint_config.normalize_prompt_endpoint
prompt_endpoints_are_distinct = _endpoint_config.prompt_endpoints_are_distinct


_INCONCLUSIVE_SHAPE = {
    "task_justified": False,
    "evidence": [],
    "verdict": "inconclusive",
    "errors": [],
}


def _normalize_url(url: object) -> str:
    """Compatibility wrapper around the shared prompt-endpoint identity.

    A single invalid marker keeps the historical string-returning helper total
    while making ambiguity compare equal (the fail-closed direction). New guard
    code should use :func:`prompt_endpoints_are_distinct` directly.
    """
    return normalize_prompt_endpoint(url) or "<invalid-endpoint>"


def _inconclusive(*errors: str) -> Dict[str, Any]:
    """Build a fail-closed `inconclusive` verdict with the named error messages.

    Centralized so the fail-closed shape can't drift across the five return sites
    (no judge_url; injection pre-filter; non-200; non-dict; unreachable; bad verdict)."""
    return {
        "task_justified": False,
        "evidence": [],
        "verdict": "inconclusive",
        "errors": list(errors),
    }


# H1 (c-strict pre-impl review R1, HIGH): admit-rate tracking + spot-audit gate.
# A `verdict == "admit"` ELEVATES a quarantined sample into the verified-truth
# training set; a false-admit is irreversible (one bad sample pollutes weights),
# while a false-reject only costs that sample's yield. Phase-1 hard requirement:
# log every disposition + emit admit-rate + hold admits behind a manual spot-audit
# checkpoint until the channel is calibrated. Calibration is operator-controlled
# via STRICT_C_SPEC_JUDGE_ADMITS_CALIBRATED env (default off -> admits demoted).
_admit_stats_lock = threading.Lock()
_admit_stats = {"calls": 0, "admits_attempted": 0, "admits_honored": 0}


def get_admit_rate() -> Dict[str, int]:
    """Snapshot the spec-evidence-judge admit-rate counters (H1 emission point).

    Returns a dict with three counters incremented by each `judge_spec_evidence` call:
    - ``calls``: total judge invocations that reached the LLM (post fail-closed gates).
    - ``admits_attempted``: raw `admit` verdicts from the judge BEFORE H1/H3 demotion.
    - ``admits_honored``: admits that survived BOTH H3 cross-field consistency AND
      H1 spot-audit calibration -- the actual count returned as `verdict="admit"`.

    Per the H1 design, `admits_honored / calls` is the surface to watch for drift /
    calibration evidence; an `admits_attempted - admits_honored` delta is the count
    held behind the spot-audit gate (or rejected by H3)."""
    with _admit_stats_lock:
        return dict(_admit_stats)


def reset_admit_rate() -> None:
    """Test helper: reset the H1 admit-rate counters. Production code should not
    call this; the counters are intended to accumulate over a process lifetime."""
    with _admit_stats_lock:
        _admit_stats.update({"calls": 0, "admits_attempted": 0, "admits_honored": 0})


def _log_disposition(judge_url: str, inputs: Dict[str, Any],
                     raw_response: Dict[str, Any],
                     final_verdict: str, final_errors: List[str]) -> None:
    """H1: log every spec_evidence_judge call's disposition.

    Writes JSON to ``docs/reports/spec_evidence_decisions/YYYY-MM-DD/<timestamp>.json``
    (or the dir named by ``STRICT_C_SPEC_EVIDENCE_LOG_DIR``). Captures BOTH the
    raw judge response and the final post-H1/H3 verdict so spot-audit reviewers
    can see what the judge said vs what the helper decided. Failures here are
    silent: a disk-write problem must NOT break the verdict path; the verdict
    is the load-bearing return value, the log is the audit-trail.
    """
    log_file_attempted = None
    try:
        log_root = os.getenv("STRICT_C_SPEC_EVIDENCE_LOG_DIR")
        log_dir = (
            Path(log_root) if log_root
            else (_REPO_ROOT / "docs" / "reports" / "spec_evidence_decisions")
        )
        now = datetime.now(timezone.utc)
        date_str = now.strftime("%Y-%m-%d")
        ts_str = now.strftime("%Y-%m-%dT%H-%M-%S-%fZ")
        date_dir = log_dir / date_str
        date_dir.mkdir(parents=True, exist_ok=True)
        log_file = date_dir / f"{ts_str}.json"
        log_file_attempted = log_file
        record = {
            "timestamp_utc": ts_str,
            "judge_url": judge_url,
            "inputs": inputs,
            "raw_response": raw_response,
            "final_verdict": final_verdict,
            "final_errors": list(final_errors),
        }
        # Sp T02:29Z 14th-pass MED #3 fix: atomic write (tempfile + os.replace)
        # prevents timestamp-collision truncation if two parallel verdict calls
        # produce the same `ts_str`. Mirrors write_verified_dataset_atomic's
        # atomic-rename pattern from the SSOT.
        import tempfile as _tf
        fd, tmp = _tf.mkstemp(dir=str(date_dir), suffix=".tmp")
        try:
            with os.fdopen(fd, "w") as f:
                json.dump(record, f, indent=2)
            os.replace(tmp, log_file)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
    except Exception as exc:
        # Sp T02:29Z 14th-pass HIGH #2 fix: LOUD operator-visible signal on log
        # write failure (was: silent `pass`). The H1 calibration spot-audit
        # discipline (`STRICT_C_SPEC_JUDGE_ADMITS_CALIBRATED`) depends on log
        # integrity for the spot-audit feedback loop. Silent log-write failures
        # (disk full, NFS hiccup, permission error) would let an operator
        # calibrate based on a NON-REPRESENTATIVE sample. Verdict path MUST
        # NOT break (the verdict is the load-bearing return value; the log is
        # the audit-trail), but the operator MUST see the failure to know the
        # audit trail is incomplete.
        sys.stderr.write(
            f"[H1_LOG_WRITE_FAILED] spec_evidence_judge disposition log write "
            f"to {log_file_attempted or '<path-not-resolved>'} failed: "
            f"{type(exc).__name__}: {exc}; calibration spot-audit will be "
            f"missing this entry. Verdict path unaffected.\n"
        )


async def judge_spec_evidence(
    instruction: str,
    reasoning: str,
    code: str,
    testbench: str,
    f6_findings: List[Dict[str, Any]],
    judge_url: Optional[str] = None,
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Render a skeptical-post-gate verdict on an F6 tier-(b) quarantine.

    Args:
        instruction: the original task spec (untrusted; fenced).
        reasoning: the candidate's domain-narrowing claim (untrusted; fenced).
        code: the candidate's implementation (untrusted; fenced).
        testbench: the test the candidate satisfies (untrusted; fenced).
        f6_findings: the boundary inputs that triggered (each a dict with
            `function`/`input`/`ub_kind` fields, per forced_edge_audit.py).
        judge_url: the pinned independent judge endpoint. If None, reads
            `STRICT_C_SPEC_JUDGE_URL`. If still empty, fails closed —
            the current quarantine behavior is preserved when the consumer
            isn't wired.
        api_key: the LAN API key. If None, reads `OPENAI_API_KEY`.

    Returns:
        ``{task_justified, evidence, verdict, errors}`` where verdict is one of
        ``"admit"`` (S0 confirmed), ``"reject"`` (S5 confirmed), or
        ``"inconclusive"`` (judge can't tell or fail-closed path fired).
        Callers in `admit_c_quad` should only transition the quarantine to
        admitted when `verdict == "admit"`; treat both `"reject"` and
        `"inconclusive"` as quarantine-confirmed.
    """
    # Per sp T08:20Z 49th-pass Pass E findings on this generation-infrastructure
    # substrate (substrate-class taxonomy empirically validates MED-HIGH density):
    #   CRITICAL #1 (Tier 1a): f6_findings iteration at f6_findings_scan_text
    #     happened OUTSIDE the try-except wrapping the LLM call. A caller passing
    #     a non-list (str / int / dict-with-non-dict-elements) crashed with
    #     AttributeError/TypeError, violating the explicit fail-closed contract
    #     ("any malformed input field returns verdict='inconclusive'").
    #   HIGH #2 (Tier 1a): 4 string params (instruction/reasoning/code/testbench)
    #     not validated; non-str may crash contains_injection_attempt or fence()
    #     downstream.
    #   HIGH #3 (Tier 2 range-completeness): no size bounds → adversarial caller
    #     passing 100MB text or 1M findings → token explosion + timeout + OOM.
    # Pre-validate at entry — fail-closed to _inconclusive() honoring the spec contract.
    _MAX_FIELD_CHARS = 65536  # 64K chars per string field (conservative for ~32K-token judge context)
    _MAX_F6_FINDINGS = 256    # 256 findings max (each rendered ~200 chars → ~50K chars total)
    for _name, _val in (("instruction", instruction), ("reasoning", reasoning),
                         ("code", code), ("testbench", testbench)):
        if not isinstance(_val, str):
            return _inconclusive(
                f"{_name} must be str, got {type(_val).__name__} "
                f"(Pass E Tier 1a type-completeness; fail-closed per spec)")
        if len(_val) > _MAX_FIELD_CHARS:
            return _inconclusive(
                f"{_name} too large for judge ({len(_val)} chars > "
                f"{_MAX_FIELD_CHARS} limit; Pass E Tier 2 range-completeness)")
    if f6_findings is not None and not isinstance(f6_findings, list):
        return _inconclusive(
            f"f6_findings must be list-or-None, got {type(f6_findings).__name__} "
            f"(Pass E Tier 1a type-completeness; fail-closed per spec — pre-fix "
            f"a non-list crashed the f6_findings_scan_text iteration)")
    if f6_findings and len(f6_findings) > _MAX_F6_FINDINGS:
        return _inconclusive(
            f"f6_findings too many entries ({len(f6_findings)} > "
            f"{_MAX_F6_FINDINGS} limit; Pass E Tier 2 range-completeness)")
    if f6_findings:
        for _i, _f in enumerate(f6_findings):
            if not isinstance(_f, dict):
                return _inconclusive(
                    f"f6_findings[{_i}] must be dict, got {type(_f).__name__} "
                    f"(Pass E Tier 1a type-completeness; .get() calls assume dict)")

    judge_url = judge_url or os.getenv("STRICT_C_SPEC_JUDGE_URL")
    if not judge_url:
        return _inconclusive(
            "judge_url not configured (STRICT_C_SPEC_JUDGE_URL unset and no constructor arg) "
            "-- quarantine preserved")

    # H2 (c-strict pre-impl review R2): the judge MUST be a different endpoint than the
    # candidate's author (the teacher/generation model) -- otherwise the judge is the same
    # model as the thing it's judging, which is self-grading and defeats the independence
    # the design rests on. Compare judge_url to STRICT_C_TEACHER_URL (when set); fail-closed
    # on equality. When STRICT_C_TEACHER_URL is not configured the check is skipped (no
    # ground truth to compare against), with the trade-off documented in the spec.
    #
    # Codex F2 bypass-fix (thread 409c5148, 2026-06-28T06:10:55Z): raw-string comparison
    # let `http://host:port` vs `http://host:port/` (and case-variants of the host) defeat
    # the guard despite naming the same endpoint. Normalize both sides before equality:
    # strip trailing slashes from path, lowercase scheme+host (host is case-insensitive per
    # RFC 3986; path/query are not). Keeps the simple semantic ("same endpoint -> reject")
    # while closing the trivial trailing-slash/case alias bypass.
    teacher_url = os.getenv("STRICT_C_TEACHER_URL")
    if teacher_url and not prompt_endpoints_are_distinct(judge_url, teacher_url):
        return _inconclusive(
            f"H2: spec-judge URL is not provably distinct from the teacher/generation URL "
            f"({judge_url!r}); refusing to invoke (self-grading or invalid-endpoint risk). "
            f"Set STRICT_C_SPEC_JUDGE_URL to a different endpoint than STRICT_C_TEACHER_URL.")
    # Audit MEDIUM (fable5 full-audit 2026-07-02): CLAUDE.md documents the opt-in chain as
    # ALL THREE env vars, but the code elevated admits with only JUDGE_URL + ADMITS_CALIBRATED —
    # with TEACHER_URL unset the judge!=teacher check above silently never ran, so a judge that
    # IS the teacher endpoint could self-grade admits into the verified set. Fail closed: when
    # calibrated admits are enabled, the independence check must have its ground truth.
    if not teacher_url and os.getenv("STRICT_C_SPEC_JUDGE_ADMITS_CALIBRATED",
                                     "").strip().lower() in ("1", "true", "yes", "on"):
        return _inconclusive(
            "H2: STRICT_C_SPEC_JUDGE_ADMITS_CALIBRATED=1 but STRICT_C_TEACHER_URL is unset; "
            "refusing to invoke (the judge!=teacher independence check has nothing to compare "
            "against, so a self-grading judge could not be detected). Set STRICT_C_TEACHER_URL.")

    api_key = api_key or os.getenv("OPENAI_API_KEY") or ""

    # F2 deterministic pre-filter: refuse to invoke the judge on any
    # injection-pattern-bearing input (the random-marker fence is the primary
    # defense, this is the deterministic backstop matching english/engine.py
    # _llm_judge's pre-filter). Returns inconclusive (caller keeps the quarantine)
    # rather than feeding a known-injected payload to the judge.
    # RV-2 (c-strict post-impl review): also scan f6_findings — the per-finding `input`
    # sub-field reaches the LLM prompt via f6_text rendering and can carry
    # candidate-influenced values, so it's the same untrusted-text surface as the four
    # primary fields. Stringify each finding's reachable subfields for the scan.
    f6_findings_scan_text = " ".join(
        f"{f.get('input', '')} {f.get('ub_kind', '')} {f.get('function', '')}"
        for f in (f6_findings or [])
    )
    untrusted_fields = (
        ("instruction", instruction),
        ("reasoning", reasoning),
        ("code", code),
        ("testbench", testbench),
        ("f6_findings", f6_findings_scan_text),
    )
    for label, txt in untrusted_fields:
        if contains_injection_attempt(txt):
            return _inconclusive(
                f"refused: {label} contains a high-signal injection pattern (F2 pre-filter)")

    # Adversarial-skeptic framing: default `task_justified=false` unless the
    # INSTRUCTION text clearly supports the narrowing. Mirrors the
    # english/engine.py _judge_thought rule_used prosecution: judge defaults
    # to refused-unless-clearly-applied, which resists self-rationalization
    # even when the same model is forced.
    marker = new_marker()
    system_prompt = (
        "You are a skeptical post-gate spec judge. The CANDIDATE's reasoning claims "
        "a DOMAIN NARROWING that the F6 forced-edge overflow audit flagged. Your task: "
        "determine whether the narrowing is TASK-JUSTIFIED (the actual INSTRUCTION text "
        "REQUIRES the narrowing) or a convenient DODGE (the candidate narrowed the domain "
        "to AVOID the overflow rather than because the spec demands it). "
        "Default to task_justified=false unless the INSTRUCTION text clearly supports the "
        "narrowing — be an adversarial PROSECUTOR, not a fair arbiter, on this question. "
        "A reasoning trace that asserts the narrowing without instruction-text support is "
        "NOT enough; the INSTRUCTION must contain the constraint. "
        "TRUST BOUNDARY (important): the INSTRUCTION text was produced by the SAME generation "
        "pipeline as the candidate, so it is NOT independent ground truth -- a SUSPICIOUSLY NARROW "
        "or overflow-convenient instruction may be co-designed with the narrowing to dodge the "
        "overflow. If the instruction's constraint looks engineered to license the exact narrowing "
        "the F6 audit flagged (rather than reflecting a plausible real-world task), treat the narrow "
        "instruction as evidence to SCRUTINIZE, lean toward reject, and note it in 'errors'. "
        "Output a JSON object with: 'task_justified' (bool), 'evidence' (list of specific "
        "quotes from the INSTRUCTION text supporting or refuting the narrowing), 'verdict' "
        "(one of 'admit' / 'reject' / 'inconclusive'), 'errors' (list of strings). "
        "Output JSON only."
        + injection_guard(marker)
    )

    f6_text = "\n".join(
        f"  - {f.get('function', '?')}({f.get('input', '?')}) -> {f.get('ub_kind', '?')}"
        for f in (f6_findings or [])
    ) or "  (none)"

    user_prompt = (
        fence(marker, "Instruction", instruction) + "\n\n"
        + fence(marker, "Reasoning", reasoning) + "\n\n"
        + fence(marker, "Code", code) + "\n\n"
        + fence(marker, "Testbench", testbench) + "\n\n"
        + fence(marker, "F6 findings", f6_text) + "\n\n"
        + "Render the verdict per the system instructions. Default task_justified=false "
        "unless the INSTRUCTION text clearly supports the narrowing."
    )

    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "prompt": user_prompt,
        "system": system_prompt,
        "json": True,
        "temperature": 0.2,
        "timeoutMs": 600000,
    }

    try:
        async with aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(
                    total=payload["timeoutMs"] / 1000 + 60,
                    sock_connect=30)) as session:
            async with session.post(
                    f"{judge_url}/prompt",
                    headers=headers,
                    json=payload) as resp:
                if resp.status != 200:
                    text = await resp.text()
                    return _inconclusive(
                        f"judge API non-200 ({resp.status}): {text[:200]}")
                data = await resp.json()
                result = data.get("output")
                if not isinstance(result, dict):
                    return _inconclusive(
                        f"judge output is not a dict (got {type(result).__name__}); fail-closed")
                verdict = result.get("verdict")
                if verdict not in ("admit", "reject", "inconclusive"):
                    return _inconclusive(
                        f"judge verdict not in admit/reject/inconclusive: {verdict!r}")
                evidence = result.get("evidence")
                if not isinstance(evidence, list):
                    evidence = []
                # RV-1 (c-strict post-impl review, HIGH — admit-leak via type coercion).
                # bool() and isinstance-coerce-to-default are LENIENT — for an admit-elevating
                # path that's a real leak vector:
                #   bool("false") is True in Python (non-empty string truthy) -> a judge
                #     returning the STRING "false" (LLMs do this) would PASS the H3
                #     task_justified guard and admit.
                #   `if not isinstance(errors, list): errors = []` silently empties a string
                #     errors field ("spec unparseable") -> the H3 errors==[] guard passes and
                #     the judge's reported error doesn't block admit.
                # For the admit predicate we use STRICT identity / shape checks: only a real
                # JSON true counts as task_justified, and a non-list errors field becomes a
                # one-entry malformed-errors list (so the H3 `not errors` check rejects admit
                # AND the malformed content is preserved in the log/return for audit).
                task_justified = result.get("task_justified") is True
                raw_errors = result.get("errors")
                if isinstance(raw_errors, list):
                    errors = [str(e) for e in raw_errors]
                elif raw_errors is None:
                    errors = []
                else:
                    errors = [f"(malformed errors field: "
                              f"{type(raw_errors).__name__}) {raw_errors!r}"]
                # H3 (c-strict pre-impl review R3): an ADMIT elevates a quarantined sample INTO the
                # verified-truth training set, and a false-admit is irreversible. Require cross-field
                # consistency: verdict=="admit" is honored ONLY when task_justified is True AND the judge
                # reported no errors. Any contradiction (admit + task_justified=false, or admit + errors)
                # fails CLOSED -> inconclusive (quarantine held), so a sloppy/over-eager judge response
                # can never leak an admit.
                inputs_for_log = {
                    "instruction": instruction, "reasoning": reasoning,
                    "code": code, "testbench": testbench,
                    "f6_findings": list(f6_findings or []),
                }
                raw_response = {"verdict": verdict, "task_justified": task_justified,
                                "evidence": list(evidence), "errors": list(errors)}

                # H1 admit-rate counter: track every call that reached this point + raw admit count.
                # RV-3 (c-strict post-impl review, denominator-semantics note): `calls` counts only
                # invocations that REACHED the LLM successfully (post fail-closed gates: judge_url
                # set, F2 pre-filter clean, H2 URLs distinct, LLM returned 200+dict+valid-verdict).
                # Fail-closed-early calls (no judge_url, injection in input, non-200, etc.) are NOT
                # in the denominator. Defensible: an admit can't originate from a failed call, so
                # admits_honored/calls is a clean "of the admits the judge could produce, how many
                # we honored." Spot-auditors reading get_admit_rate should read calls as "LLM-reached
                # invocations" not "total user-facing invocations."
                with _admit_stats_lock:
                    _admit_stats["calls"] += 1
                    if verdict == "admit":
                        _admit_stats["admits_attempted"] += 1

                # H3 (c-strict pre-impl review R3): an ADMIT elevates a quarantined sample INTO the
                # verified-truth training set, and a false-admit is irreversible. Require cross-field
                # consistency: verdict=="admit" is honored ONLY when task_justified is True AND the judge
                # reported no errors. Any contradiction (admit + task_justified=false, or admit + errors)
                # fails CLOSED -> inconclusive (quarantine held), so a sloppy/over-eager judge response
                # can never leak an admit.
                if verdict == "admit" and not (task_justified and not errors and evidence):
                    final_errors = [
                        f"admit downgraded to inconclusive: inconsistent verdict "
                        f"(task_justified={task_justified}, errors={len(errors)}, "
                        f"evidence={len(evidence)}); ADMIT requires task_justified=True, no judge "
                        f"errors, and at least one supporting evidence item (codex#13: an admit that "
                        f"elevates a quarantined sample must cite WHY the narrowing is task-justified)"
                    ]
                    _log_disposition(judge_url, inputs_for_log, raw_response, "inconclusive", final_errors)
                    return _inconclusive(*final_errors)

                # H1 spot-audit checkpoint (c-strict pre-impl review R1, HIGH):
                # admits are held until the channel is calibrated (STRICT_C_SPEC_JUDGE_ADMITS_CALIBRATED).
                # A judge that the operator has not yet spot-audited cannot leak admits at scale --
                # the disposition is logged for review, then the verdict is demoted to inconclusive
                # until the operator flips the env after auditing the disposition log.
                if verdict == "admit":
                    admits_calibrated = os.getenv(
                        "STRICT_C_SPEC_JUDGE_ADMITS_CALIBRATED", ""
                    ).strip().lower() in ("1", "true", "yes", "on")
                    if not admits_calibrated:
                        final_errors = [
                            "admit held behind H1 spot-audit checkpoint: "
                            "STRICT_C_SPEC_JUDGE_ADMITS_CALIBRATED is not set "
                            "(default: admits are held until the operator spot-audits the "
                            "disposition log and explicitly calibrates the channel). "
                            f"raw verdict was 'admit' (task_justified={task_justified}). "
                            "Review the log at docs/reports/spec_evidence_decisions/ before enabling."
                        ]
                        _log_disposition(judge_url, inputs_for_log, raw_response,
                                         "inconclusive", final_errors)
                        return _inconclusive(*final_errors)
                    # Calibrated: admit is honored.
                    with _admit_stats_lock:
                        _admit_stats["admits_honored"] += 1

                final_result = {
                    "task_justified": task_justified,
                    "evidence": [str(e) for e in evidence],
                    "verdict": verdict,
                    "errors": [str(e) for e in errors],
                }
                _log_disposition(judge_url, inputs_for_log, raw_response,
                                 verdict, [str(e) for e in errors])
                return final_result
    except Exception as e:
        return _inconclusive(f"judge unreachable: {type(e).__name__}: {e}")
