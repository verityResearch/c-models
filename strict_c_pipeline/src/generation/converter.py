import json
import math
import os
import sys

from src.verification.engine import (
    _oracle_result_evidence_error,
    reasoning_body_text,
    resolve_reasoning_field,
    verify_reasoning,
)

# gen-PR iter-1 CONSUMER WIRING: render the <thought> from the VERIFIED spec_evidence + per-test fields via the
# SSOT formatter (scripts/trace_renderer -- the I-2 trace-from-field binding), and budget-check the rendered
# row at convert time (scripts/token_budget). Both live in the producer/scripts layer; import DEFENSIVELY so the
# converter still works when scripts/ isn't importable (legacy callers / minimal envs). A structured sample met
# with the renderer ABSENT is surfaced loudly + counted -- never silently downgraded to raw reasoning (which
# would let the trace drift from the field). Pure modules, no heavy deps, so the import is cheap when present.
_SCRIPTS_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..", "scripts")
)
try:
    if os.path.isdir(_SCRIPTS_DIR) and _SCRIPTS_DIR not in sys.path:
        sys.path.insert(0, _SCRIPTS_DIR)
    from trace_renderer import render_thought as _render_thought
    from token_budget import estimate_text_tokens as _estimate_tokens, DEFAULT_BUDGET_TOKENS as _BUDGET_TOKENS
except Exception:  # scripts/ not on path, or modules absent -> legacy path stays fully functional
    _render_thought = None
    _estimate_tokens = None
    _BUDGET_TOKENS = 3040  # fallback when scripts/token_budget isn't importable; tracks DEFAULT_BUDGET_TOKENS

# D-20260818-03: conversion is the last bridge into weights.  Unlike optional
# rendering helpers, the protected holdout catalog is load-bearing and cannot
# silently fall back when scripts/ is unavailable.
try:
    from strict_c_holdout_guard import (
        assert_strict_c_holdout_disjoint as _assert_holdout_disjoint,
        load_canonical_strict_c_holdout_catalog as _load_holdout_catalog,
    )
except ImportError as exc:  # pragma: no cover - production runs from repo root.
    raise ImportError(
        "Strict-C conversion requires scripts/strict_c_holdout_guard.py"
    ) from exc


def _render_thought_block(item, quad, verification, reasoning):
    """Render the <thought> block for a sample's response. Uses the SSOT trace_renderer when the sample carries
    the iter-1 structured fields -- a DICT-shaped spec_evidence (verdict/task_justified/... from
    spec_evidence.build) and/or a list-of-dict `tests` -- so the trace is field-derived (I-2). Otherwise falls
    back to the raw-reasoning block. Returns (thought_block, rendered_structured, renderer_unavailable) where
    the latter two are 0/1 the caller folds into its counters.

    SSOT on purpose: the SFT chosen-target (convert_to_jsonl) and the axis-B DPO chosen-response
    (convert_negatives_to_preference_jsonl) render through THIS one function, so the model's preferred
    response is byte-identical to what it was trained on -- a drift there would teach a contradiction.

    Shape note: the OLDER H6 spec_evidence is a LIST of F6 forced-boundary findings -- a different shape under
    the same key, persisted (not trace-rendered) elsewhere -- so only the iter-1 dict shape + list-of-dict
    tests drive the renderer; an H6 findings-list sample stays on the legacy path (back-compat)."""
    tests = quad.get("tests") if isinstance(quad, dict) else None
    se_raw = None
    for _src in (item, quad, verification):
        if isinstance(_src, dict) and _src.get("spec_evidence"):
            se_raw = _src["spec_evidence"]
            break
    se_dict = se_raw if (isinstance(se_raw, dict) and ("verdict" in se_raw or "task_justified" in se_raw)) else None
    tests_list = tests if (isinstance(tests, list) and tests and all(isinstance(t, dict) for t in tests)) else None
    if (se_dict or tests_list) and _render_thought is not None:
        return _render_thought(se_dict, tests_list), 1, 0
    renderer_unavailable = 1 if (se_dict or tests_list) else 0
    return f"<think>\n{reasoning_body_text(reasoning)}\n</think>", 0, renderer_unavailable


# Axis-C I-8: one repository-owned parser must cover small and streamed
# verified corpora. Import failure is an authority failure, not permission to
# activate a second inline parser with different JSON semantics.
from verified_dataset_io import (  # noqa: E402
    iter_verified_dataset as _iter_verified_samples,
    load_verified_dataset as _load_verified_samples,
)


def convert_to_jsonl(input_path: str, output_path: str, require_citation: bool = False,
                     require_verification: bool = True, min_cot_depth: int = 0):
    """
    Converts a JSON list of verified quadruplets to JSONL for SFT.
    Format: {"instruction": "...", "response": "<think>...</think>..."}

    gen-PR iter-1 consumer wiring: when a sample carries the structured producer fields -- a per-test
    `tests` list (axis-A TestEntry) and/or `spec_evidence` (axis-D) -- the `<thought>` is RENDERED from
    those VERIFIED fields via the SSOT `trace_renderer` (deterministic, field-derived: the I-2 binding),
    instead of the raw reasoning string. Legacy samples (no structured fields) keep the raw-reasoning
    `<thought>` unchanged. `min_cot_depth` (default 0 = off, non-breaking) is the consumer-side CoT-depth
    FLOOR knob: trace-enriched runs set it so samples whose rendered `<thought>` body is shallower than the
    bar are counted + warned. Rendered rows are also budget-checked (token_budget) at convert time -- the
    convert-time sibling of the train-time seq_len guard -- so over-budget samples are visible BEFORE
    training would truncate them.

    Applies the chain-of-thought gate (`verify_reasoning`): a sample is admitted only
    when its reasoning trace is a substantive derivation. Standard-citation is an
    optional gold-tier filter (`require_citation=True`) -- off by default because most
    real Teacher reasoning explains the algorithm without naming a rule id. This stops
    empty/hallucinated <thought> traces from being baked into the SFT target while
    keeping genuine reasoning. Dropped counts are reported, never silent.

    Admission (F1): a row carrying a persisted `verification` object is dropped unless
    `verification.success is True` -- the verifier's REJECTION is honored, not overridden by a
    passing reasoning gate. `require_verification=True` additionally fail-closes rows that carry NO
    verification marker (default on; pass require_verification=False only for an explicit
    legacy/operator-trusted conversion).
    """
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input file {input_path} not found")

    data = _iter_verified_samples(input_path)  # accepts legacy array + axis-C v2 {schema_version, samples}
    holdout_catalog = _load_holdout_catalog()

    dropped_reasoning = 0
    dropped_malformed = 0
    dropped_rejected = 0
    dropped_no_marker = 0  # CONVDEFAULT: rows dropped under require_verification for carrying NO marker
    no_verification_marker = 0
    rendered_structured = 0   # gen-PR: rows whose <thought> was rendered from spec_evidence/tests via the SSOT
    renderer_unavailable = 0  # structured rows the SSOT renderer could not render (scripts/ not importable)
    shallow_cot = 0           # rows under the min_cot_depth floor (when the knob is on)
    over_budget = 0           # rows whose rendered <thought>+target overruns the per-sample token budget
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    # Atomic write (sp CONVATOMIC): stream rows to a sibling .tmp, then os.replace onto
    # output_path only after the loop completes. A crash mid-write must NOT leave a
    # corrupt-but-complete-looking JSONL for the next training stage to consume -- the
    # rename is atomic on POSIX, so the consumer sees either the old file or the full new one.
    tmp_path = output_path + ".tmp"
    try:
        with open(tmp_path, "w") as f:
            for item in data:
                _assert_holdout_disjoint(
                    [item],
                    source=f"Strict-C converter input {input_path}",
                    catalog=holdout_catalog,
                )
                quad = item.get("quadruplet", item) if isinstance(item, dict) else None
                if not isinstance(quad, dict):
                    dropped_malformed += 1
                    continue
                instruction = quad.get("instruction")
                try:
                    reasoning, normalized_reasoning = (
                        resolve_reasoning_field(quad))
                except (TypeError, ValueError):
                    dropped_malformed += 1
                    continue
                code = quad.get("code")
                # Per codex T01:00Z via lead T01:00Z relay: truthiness-only check
                # accepts non-string (dict/list) fields that then render Python repr
                # text ("{'body': 'int f...'}") into model TARGET. Require str + non-
                # empty before rendering. Producer-side mirror of lead's JSONL loader
                # dict+str/str contract at 82c1209.
                if (not isinstance(instruction, str) or not instruction
                        or not isinstance(code, str) or not code):
                    dropped_malformed += 1
                    continue  # skip malformed records rather than crash

                # F1 (codex audit): the converter's contract is "VERIFIED quadruplets". If a row carries a
                # persisted verification result, REQUIRE success is True -- a row the verifier REJECTED
                # (success != True: oracle/analyzer failure, testbench inadequacy, adversarial veto, ...) must
                # never become an SFT target just because its reasoning prose clears the CoT gate. The converter
                # is the last bridge into training, so a false positive here becomes model behavior.
                verification = item.get("verification") if isinstance(item, dict) else None
                if isinstance(verification, dict):
                    if verification.get("success") is not True:
                        dropped_rejected += 1
                        continue
                    if _oracle_result_evidence_error(verification) is not None:
                        dropped_malformed += 1
                        continue
                elif require_verification:
                    # Fail-closed policy: a row with NO verification marker is not provably verified.
                    # Counted SEPARATELY (CONVDEFAULT) so a fail-closed run prints a loud, actionable
                    # message naming the count instead of yielding a silently-empty JSONL.
                    dropped_no_marker += 1
                    continue
                else:
                    # Legacy/upstream-verified row with no persisted marker -- admitted, but counted (never
                    # silent) so an operator can see the unverified residual and opt into require_verification.
                    no_verification_marker += 1

                # Gate the delimiter-free body so reserved markup cannot inflate
                # the minimum substance threshold. P1 still emits <thought>.
                if not verify_reasoning(
                        normalized_reasoning,
                        require_citation=require_citation)["passed"]:
                    dropped_reasoning += 1
                    continue

                if quad.get("is_buggy"):
                    # A bug->fix (debugging) pair: the model is shown the BUGGY code and must
                    # produce the FIX. The SFT target is original_code (the verified fix), never
                    # the buggy code. Skip if no verified fix exists (an incomplete pair).
                    fix = quad.get("original_code")
                    # codex sample-gen audit (MED net-new, high-effort rerun): require a non-empty STRING
                    # fix. `if not fix` accepted a truthy list/dict, which then interpolated as Python repr
                    # text into the SFT response instead of verified C — mirror the instruction/code type
                    # checks above.
                    if not isinstance(fix, str) or not fix.strip():
                        dropped_malformed += 1
                        continue
                    instruction = f"{instruction}\n\n```c\n{code}\n```"
                    target = fix
                else:
                    target = code

                # gen-PR iter-1: render the <thought> from the VERIFIED structured fields via the SSOT helper
                # (trace_renderer when structured, else raw reasoning). Same helper feeds the axis-B DPO chosen-side.
                thought_block, _rs, _ru = _render_thought_block(
                    item, quad, verification, normalized_reasoning)
                rendered_structured += _rs
                renderer_unavailable += _ru

                # CoT-depth FLOOR (consumer knob): count rows whose rendered <thought> body has fewer than
                # min_cot_depth non-empty content lines (markers excluded). Default 0 = off (non-breaking); raise it
                # for trace-enriched corpora so shallow derivations are visible.
                if min_cot_depth > 0:
                    body_lines = [ln for ln in thought_block.splitlines()
                                  if ln.strip() and ln.strip() not in (
                                      "<think>", "</think>",
                                      "<thought>", "</thought>",
                                  )]
                    if len(body_lines) < min_cot_depth:
                        shallow_cot += 1

                response = f"{thought_block}\n{target}"
                row = {"instruction": instruction, "response": response}

                # Budget check (convert-time sibling of the train-time seq_len guard): estimate the same
                # instruction+response text the SFT loader encodes, so diagnostics match the train-time
                # truncation boundary. Estimation is tokenizer-free (token_budget's chars/3 heuristic).
                if _estimate_tokens is not None:
                    if _estimate_tokens(instruction) + _estimate_tokens(response) > _BUDGET_TOKENS:
                        over_budget += 1
                # H6 (#17/#27 split): an F6 tier-(b) sample the spec_evidence judge ADMITS carries
                # `spec_evidence` (the forced-boundary findings + the narrowing the code is only correct WITHIN)
                # and `spec_judge_verdict` (task_justified + evidence + verdict = WHY the judge admitted it).
                # Persist BOTH onto the JSONL so an admitted-with-evidence sample is post-hoc auditable from the
                # training data ALONE, and the narrowing is never silently dropped downstream.
                #
                # Read from ALL THREE levels the marker can land at: top-level `item`, inside the `quadruplet`,
                # OR inside the `verification` sub-dict. The orchestrator save path stores spec_evidence under
                # item["verification"] (orchestrator.py:237-238) -- NOT at item/quad level -- so reading only
                # item/quad silently dropped the WHOLE chain at the orchestrator seam (caught in end-to-end
                # tracing of agent's Phase-2 wiring f39492d; the unit tests used synthetic item-level samples and
                # missed it). Emit verbatim only when present (back-compatible: ordinary samples are unchanged).
                verification = item.get("verification") if isinstance(item, dict) else None
                for _key in ("spec_evidence", "spec_judge_verdict", "thought_verdict"):
                    for _src in (item, quad, verification):
                        if isinstance(_src, dict) and _src.get(_key):
                            row[_key] = _src[_key]
                            break
                # axis-C (iter-3, I-4): difficulty is a training-CONTROL channel, NEVER content. The per-sample
                # scalar rides as a structured SIDECAR field (sibling to instruction/response, like spec_evidence)
                # -- it must NOT enter the rendered <thought>/response. The gem loader reads row["difficulty"] into
                # SFTBatch.difficulty -> SFTGOLoss(group_importance=...) only when alpha_diff>0. Back-compatible:
                # samples without a difficulty stamp emit no field, so alpha_diff=0 training is byte-unchanged.
                for _src in (item, quad, verification):
                    if isinstance(_src, dict) and isinstance(_src.get("difficulty"), dict):
                        _scalar = _src["difficulty"].get("scalar")
                        # Per codex T22:40Z MED (b) via lead T22:40Z relay: producer-
                        # side finiteness + range guard. Pre-fix accepted inf/nan and
                        # out-of-range scalars (gem-side _coerce_difficulty clamps
                        # consumer-side per d942e17; producer should emit clean
                        # finite [0,1] — same finiteness contract as stratifier +
                        # reward producer/consumer split pairs). 6th producer/consumer
                        # Pass E split pattern instance arc-wide.
                        if (isinstance(_scalar, (int, float))
                                and not isinstance(_scalar, bool)
                                and 0 <= _scalar <= 1
                                and math.isfinite(_scalar)):
                            row["difficulty"] = float(_scalar)
                        break
                f.write(json.dumps(row) + "\n")
        os.replace(tmp_path, output_path)
    except BaseException:
        # Orphan-cleanup (batch item 2): a mid-loop crash (or the os.replace itself) must not
        # leave the partial .tmp sibling behind. On any failure unlink it and re-raise so the
        # next stage never finds a corrupt-but-complete-looking file (os.replace already
        # consumed the .tmp on the success path).
        if os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise

    if dropped_rejected:
        print(f"[converter] dropped {dropped_rejected} sample(s) the verifier REJECTED "
              f"(verification.success != True) "
              f"-- rejected rows must not become SFT targets (F1)")
    if dropped_no_marker:
        # CONVDEFAULT (c-strict MED-1): fail-closed run -- name the count LOUDLY and tell the operator
        # exactly how to override, so an intentionally legacy/unmarked corpus fails closed VISIBLY rather
        # than producing a silently-empty JSONL the next training stage would consume as "all rejected".
        print(f"[converter] FAIL-CLOSED: dropped {dropped_no_marker} row(s) carrying NO verification "
              f"marker (require_verification=True). If this corpus is intentionally legacy/unmarked, "
              f"re-run the training entrypoint with --allow-unverified to admit them on trust.")
    if no_verification_marker:
        print(f"[converter] WARNING: {no_verification_marker} row(s) carried NO verification marker and were "
              f"admitted on trust (legacy/upstream-verified, via --allow-unverified). The training "
              f"entrypoints now default to fail-closed; drop --allow-unverified to reject these.")
    if dropped_reasoning:
        print(f"[converter] dropped {dropped_reasoning} sample(s) failing the CoT reasoning gate "
              f"(require_citation={require_citation})")
    if dropped_malformed:
        print(f"[converter] dropped {dropped_malformed} malformed/incomplete record(s) "
              f"(missing quadruplet/instruction/code, or a bug-pair with no verified fix)")
    if rendered_structured:
        print(f"[converter] rendered {rendered_structured} <thought> block(s) from structured "
              f"spec_evidence/tests via the SSOT trace_renderer (field-derived, I-2)")
    if renderer_unavailable:
        # LOUD: a structured sample whose trace could not be field-rendered fell back to raw reasoning.
        print(f"[converter] WARNING: {renderer_unavailable} structured sample(s) carried spec_evidence/tests "
              f"but the SSOT trace_renderer was NOT importable -- fell back to raw reasoning (trace may DRIFT "
              f"from the verified field). Ensure scripts/ is on the path so field-derived traces are rendered.")
    if shallow_cot:
        print(f"[converter] CoT-depth: {shallow_cot} sample(s) rendered a <thought> shallower than the "
              f"min_cot_depth={min_cot_depth} floor (counted, not dropped) -- trace-enriched runs should "
              f"investigate why these samples lack derivation depth.")
    if over_budget:
        # LOUD: convert-time sibling of the train-time seq_len guard -- catch over-budget BEFORE training.
        print(f"[converter] BUDGET: {over_budget} sample(s) estimate OVER the per-sample token budget "
              f"({_BUDGET_TOKENS}); at train time these would TRUNCATE (the seq_len guard fires). Shorten the "
              f"trace/target or raise seq_len + the producer token_budget in lockstep.")


def convert_negatives_to_preference_jsonl(
    input_path: str,
    output_path: str,
    require_verification: bool = True,
    require_citation: bool = False,
    tokenizer=None,
    token_budget: int = _BUDGET_TOKENS,
):
    """gen-PR iter-2 axis-B CONSUMER WIRING (lead's lane): expand contrastive negatives into DPO/ORPO
    preference pairs. For each VERIFIED sample carrying a `negatives` list (axis-B TestEntry dicts with
    polarity=='negative', a buggy `code`, and verified_admitted is False), emit one {prompt, chosen, rejected}
    row per negative into `output_path` -- the existing preference_pairs.jsonl shape load_preference_pairs
    consumes (-> DPO/ORPO), so B rides the existing path with NO trainer change:

      prompt   = the positive sample's instruction (IDENTICAL for chosen + rejected -- DPO learns "for THIS
                 prompt prefer chosen over rejected")
      chosen   = the positive's full response (<thought> + correct code) rendered through the SAME SSOT helper
                 as the SFT target, so the preferred response is byte-identical to what the model is trained on
      rejected = a MINIMAL failure-mode-tagged <thought> + the negative's buggy code (a thin thought on purpose;
                 a fabricated correct-looking derivation would risk teaching the bad reasoning)

    SOUNDNESS (the cardinal axis-B rule): ONLY negatives with `verified_admitted is False` are emitted -- the
    producer's check-(3) admit_c_quad=False gate. A negative missing the flag, with it not exactly False, or
    with no `code`, is DROPPED + counted: an un-gated negative must NEVER become a mislabeled DPO pair (a
    secretly-correct `rejected` would train the WRONG preference and degrade the model). Over-budget responses
    are counted + warned. When supplied, `tokenizer` provides exact token counts; otherwise the generic
    converter retains its heuristic estimate. Atomic write."""
    if (not isinstance(token_budget, int) or isinstance(token_budget, bool)
            or token_budget < 1):
        raise ValueError("token_budget must be a positive integer")
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input file {input_path} not found")
    data = _iter_verified_samples(input_path)  # accepts legacy array + axis-C v2 {schema_version, samples}
    holdout_catalog = _load_holdout_catalog()

    pairs = 0
    samples_with_negatives = 0
    dropped_not_admit_false = 0   # negative missing/!=False verified_admitted -> NOT emitted (cardinal rule)
    dropped_no_code = 0           # negative with no buggy code -> nothing to reject on
    dropped_no_marker = 0         # fail-closed positive with no verifier admission marker
    dropped_reasoning = 0         # chosen fails the same substantive gate as SFT
    unverified_positive = 0       # explicit legacy override; always surfaced
    over_budget = 0
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    tmp_path = output_path + ".tmp"
    try:
        with open(tmp_path, "w") as f:
            for item in data:
                _assert_holdout_disjoint(
                    [item],
                    source=f"Strict-C preference converter input {input_path}",
                    catalog=holdout_catalog,
                )
                quad = item.get("quadruplet", item) if isinstance(item, dict) else None
                if not isinstance(quad, dict):
                    continue
                negatives = quad.get("negatives")
                if not isinstance(negatives, list) or not negatives:
                    continue
                # Honor the verifier: only build pairs from an ADMITTED positive (a rejected positive must never
                # become a "chosen" target).
                verification = item.get("verification") if isinstance(item, dict) else None
                if isinstance(verification, dict):
                    if (verification.get("success") is not True
                            or _oracle_result_evidence_error(verification) is not None):
                        continue
                elif require_verification:
                    dropped_no_marker += 1
                    continue
                else:
                    unverified_positive += 1
                instruction = quad.get("instruction")
                code = quad.get("code")
                try:
                    reasoning, normalized_reasoning = (
                        resolve_reasoning_field(quad))
                except (TypeError, ValueError):
                    dropped_reasoning += 1
                    continue
                # Per codex T01:00Z via lead T01:00Z relay: str+non-empty check
                # (symmetric with SFT converter at line 143). Producer-side mirror
                # of JSONL loader dict+str/str contract.
                if (not isinstance(instruction, str) or not instruction
                        or not isinstance(code, str) or not code):
                    continue
                if not verify_reasoning(
                        normalized_reasoning,
                        require_citation=require_citation)["passed"]:
                    dropped_reasoning += 1
                    continue
                samples_with_negatives += 1
                # CHOSEN: positive's response via the SAME SSOT helper as the SFT target (byte-identical).
                thought_block, _rs, _ru = _render_thought_block(
                    item, quad, verification, normalized_reasoning)
                chosen = f"{thought_block}\n{code}"
                # axis-C (iter-3 2b, I-4): the SAMPLE's difficulty.scalar rides as a SIDECAR on each preference row
                # (sibling to prompt/chosen/rejected, never in the rendered thought). Same for all of a sample's
                # negatives. The DPO loader reads row["difficulty"] -> PreferenceBatch.difficulty -> DPOLoss
                # worst-difficulty-group term when alpha_diff>0. Absent stamp -> no field (back-compatible).
                sample_difficulty = None
                # Per codex T22:40Z MED (a) via lead T22:40Z relay: preference
                # converter DROPS verification.difficulty (asymmetry vs SFT
                # converter which iterates (item, quad, verification)). The
                # orchestrator save path stores difficulty under item["verification"]
                # so excluding verification from the iter loses the curriculum
                # signal silently for DPO training. Mirror SFT converter's iter
                # tuple symmetrically.
                for _src in (item, quad, verification):
                    if isinstance(_src, dict) and isinstance(_src.get("difficulty"), dict):
                        _scalar = _src["difficulty"].get("scalar")
                        # Per codex T22:40Z MED (b): finiteness + range guard at
                        # producer (same as SFT converter above). Producer emits
                        # clean finite [0,1] — gem-side _coerce_difficulty is backstop.
                        if (isinstance(_scalar, (int, float))
                                and not isinstance(_scalar, bool)
                                and 0 <= _scalar <= 1
                                and math.isfinite(_scalar)):
                            sample_difficulty = float(_scalar)
                        break
                for neg in negatives:
                    if not isinstance(neg, dict):
                        continue
                    # CARDINAL RULE: emit ONLY producer-gated negatives (admit_c_quad returned False).
                    if neg.get("verified_admitted") is not False:
                        dropped_not_admit_false += 1
                        continue
                    buggy = neg.get("code")
                    if not isinstance(buggy, str) or not buggy.strip():
                        dropped_no_code += 1
                        continue
                    # rejected SHARES the chosen <thought> (same reasoning), differing ONLY in the code (correct
                    # vs buggy), so DPO learns the code-CORRECTNESS contrast -- not a trivial cue. The earlier
                    # "(contrastive negative: <mode>)" label-thought was a dead giveaway + a length/structure gap
                    # that let DPO "win" the preference WITHOUT learning the code (caught by the iter-2 measurement:
                    # with a label-thought a from-scratch model separated chosen/rejected on the label alone). The
                    # rejected is intentionally internally-inconsistent (correct reasoning, buggy code): the lesson
                    # is "make the code MATCH the reasoning". spec_failure_mode stays as metadata on the negative.
                    rejected = f"{thought_block}\n{buggy}"
                    if _estimate_tokens is not None and (
                            _estimate_tokens(instruction, tokenizer)
                            + _estimate_tokens(chosen, tokenizer) > token_budget
                            or _estimate_tokens(instruction, tokenizer)
                            + _estimate_tokens(rejected, tokenizer) > token_budget):
                        # DROP over-budget pairs (agent's exercise + lead's call): at train time the seq_len guard
                        # truncates the TAIL -- which is the CODE, the discriminator. A truncated pair flips the DPO
                        # lesson from "correct>buggy CODE" to "verbose>terse THOUGHT" (or collapses chosen/rejected
                        # to a non-discriminating common prefix). Better NO pair than one that teaches the wrong
                        # contrast: soundness > yield. (The producer token_budget should keep negatives in-budget;
                        # an over-budget pair is a producer budget-violation surfaced here, not silently truncated.)
                        over_budget += 1
                        continue
                    pref_row = {"prompt": instruction, "chosen": chosen, "rejected": rejected}
                    if sample_difficulty is not None:
                        pref_row["difficulty"] = sample_difficulty  # axis-C 2b sidecar (I-4 control channel)
                    f.write(json.dumps(pref_row) + "\n")
                    pairs += 1
        os.replace(tmp_path, output_path)
    except BaseException:
        # Orphan-cleanup (batch item 2): a mid-loop crash (or the os.replace itself) must not
        # leave the partial .tmp sibling behind. On any failure unlink it and re-raise so the
        # next stage never finds a corrupt-but-complete-looking file (os.replace already
        # consumed the .tmp on the success path).
        if os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise

    print(f"[preference] wrote {pairs} contrastive preference pair(s) from {samples_with_negatives} "
          f"sample(s) with negatives -> {output_path}")
    if dropped_not_admit_false:
        print(f"[preference] SOUNDNESS: dropped {dropped_not_admit_false} negative(s) NOT stamped "
              f"verified_admitted=False -- an un-gated negative must never become a DPO pair (a secretly-"
              f"correct 'rejected' would train the WRONG preference). Producer must run the admit_c_quad gate.")
    if dropped_no_code:
        print(f"[preference] dropped {dropped_no_code} negative(s) with no buggy code (nothing to reject on)")
    if dropped_no_marker:
        print(
            f"[preference] FAIL-CLOSED: dropped {dropped_no_marker} positive "
            "sample(s) carrying NO verification marker; an unverified chosen "
            "response must not affect DPO/ORPO weights. Use the explicit "
            "allow-unverified training posture only for trusted legacy data.")
    if dropped_reasoning:
        print(
            f"[preference] dropped {dropped_reasoning} positive sample(s) whose "
            "delimiter-free reasoning failed the substantive gate")
    if unverified_positive:
        print(
            f"[preference] WARNING: admitted {unverified_positive} positive "
            "sample(s) carrying NO verification marker because the explicit "
            "allow-unverified posture was active.")
    if over_budget:
        print(f"[preference] BUDGET: DROPPED {over_budget} pair(s) whose prompt+chosen or prompt+rejected text "
              f"exceeds the per-sample token budget ({token_budget}) -- a truncated DPO pair cuts the "
              f"discriminating code and flips the contrast. Keep negatives within the producer token_budget, "
              f"or raise seq_len.")
    return pairs
