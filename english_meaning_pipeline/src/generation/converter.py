import json
import importlib.util
from contextlib import ExitStack
import math
import os
import sys
import tempfile

from src.verification.engine import (
    _load_logic_oracle,
    resolve_reasoning_field,
    thought_to_text,
    verify_thought,
)


# Axis-C I-8: the converter is a verified-data-to-training bridge, so failure
# to import the repository SSOT must fail loudly rather than activate a second,
# drift-prone parser. Production entry points are rooted in this checkout.
_SCRIPTS_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..", "scripts")
)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)
from verified_dataset_io import (  # noqa: E402
    load_verified_dataset as _load_verified_samples,
)


def _load_training_authority():
    """Load the repository authority consumer without another pipeline's src."""
    path = os.path.join(os.path.dirname(_SCRIPTS_DIR), "gem_pipeline", "judge_authority.py")
    spec = importlib.util.spec_from_file_location("_english_training_authority", path)
    if spec is None or spec.loader is None:
        raise ImportError("English training authority consumer unavailable")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_reasoning_codec():
    """Load the staged codec without importing a competing src package."""
    path = os.path.join(os.path.dirname(_SCRIPTS_DIR), "gem_pipeline", "reasoning_envelope.py")
    spec = importlib.util.spec_from_file_location("_english_reasoning_codec", path)
    if spec is None or spec.loader is None:
        raise ImportError("English reasoning codec unavailable")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def convert_english_to_jsonl(
    input_path: str,
    output_path: str,
    require_citation: bool = False,
    require_verification: bool = False,
    report_row_decisions: bool = False,
    *,
    reasoning_format: str = "think-v1",
) -> dict[str, object]:
    """
    Converts English reasoning triplets to JSONL.
    Format: {"instruction": "...", "response": "<think>...</think>..."}
    Explicit ``reasoning_format="think-json-v1"`` preserves the original flattened
    reasoning and answer with the staged lossless codec and marks every output row.
    Existing training consumers reject that format pending consumer migration.

    Malformed records are skipped rather than crashing, and every sample is gated on
    `verify_thought`: the <thought> trace must be a substantive derivation (and, when
    `require_citation`, carry a formal-logic marker). Drops are reported, not silent.

    Admission (F1): a row carrying a persisted `verification` object is dropped unless
    `verification.success is True` -- a row the judge REJECTED must not become an SFT target just
    because its thought clears the CoT gate. `require_verification=True` also fail-closes rows with NO
    verification marker (default off so legacy corpora still convert, with a count).

    Returns stable conversion telemetry.  ``report_row_decisions=True`` also
    includes zero-based accepted and rejected source-row indices so provenance-
    sensitive consumers can prove which exact subset reached training.
    Admission counters describe written rows only. Legacy semantic receipts are
    not authenticated in permissive mode and count as unverified; oracle sidecars
    are replayed in both modes. Strict semantic conversion requires signed,
    content-bound authority, not persisted pass flags alone.
    """
    if not isinstance(reasoning_format, str) or reasoning_format not in (
            "think-v1", "think-json-v1"):
        raise ValueError("Unsupported English conversion reasoning_format")
    # Explicit staging only: existing training consumers reject this declaration.
    codec = _load_reasoning_codec() if reasoning_format == "think-json-v1" else None
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input file {input_path} not found")

    data = _load_verified_samples(input_path)  # accepts legacy array + axis-C v2 {schema_version, samples}

    dropped_thought = 0
    dropped_malformed = 0
    dropped_rejected = 0
    dropped_no_marker = 0  # CONVDEFAULT: rows dropped under require_verification for carrying NO marker
    no_verification_marker = 0
    dropped_oracle_sidecar = 0
    unverified_oracle_sidecar = 0
    dropped_semantic_authority = 0
    authority_module = None
    held_authority = None
    used_nonces = set()
    written_rows = 0
    accepted_indices: list[int] = []
    rejected_indices: dict[str, list[int]] = {
        "malformed": [],
        "verification_rejected": [],
        "missing_authoritative_verification": [],
        "invalid_oracle_sidecar": [],
        "invalid_semantic_authority": [],
        "thought_gate": [],
    }

    def record_decision(index: int, reason: str) -> None:
        if report_row_decisions:
            rejected_indices[reason].append(index)

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    # Atomic write (sp CONVATOMIC): stream rows to a sibling .tmp, then os.replace onto
    # output_path only after the loop completes. A crash mid-write must NOT leave a
    # corrupt-but-complete-looking JSONL for the next training stage to consume -- the
    # rename is atomic on POSIX, so the consumer sees either the old file or the full new one.
    temporary = tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", delete=False,
        dir=os.path.dirname(output_path) or ".",
        prefix="." + os.path.basename(output_path) + ".", suffix=".tmp",
    )
    tmp_path = temporary.name
    try:
        with ExitStack() as authority_stack, temporary as f:
            for row_index, item in enumerate(data):
                evidence_checked = False
                invalid_oracle_sidecar = False
                # Handle if data was wrapped under 'sample' or 'quadruplet'
                sample = item.get("sample", item) if isinstance(item, dict) else None
                if not isinstance(sample, dict):
                    dropped_malformed += 1
                    record_decision(row_index, "malformed")
                    continue

                instruction = sample.get("instruction")
                try:
                    thought, inner = resolve_reasoning_field(sample)
                except (TypeError, ValueError):
                    dropped_malformed += 1
                    record_decision(row_index, "malformed")
                    continue
                response = sample.get("response")
                # Per codex T01:00Z via lead T01:00Z relay: truthiness-only check
                # accepts non-string fields that render Python repr text into model
                # TARGET. Require str + non-empty. Producer-side mirror of lead's
                # JSONL loader dict+str/str contract at 82c1209.
                if (not isinstance(instruction, str) or not instruction
                        or not isinstance(response, str) or not response):
                    dropped_malformed += 1
                    record_decision(row_index, "malformed")
                    continue  # skip malformed records rather than crash

                # F1 (codex audit): honor the judge's REJECTION. A row with a persisted verification result
                # must have success is True before it can become an SFT target -- a passing thought gate must
                # not override a judge/adversarial veto. The converter is the last bridge into training.
                verification = item.get("verification") if isinstance(item, dict) else None
                _layers = {}
                if isinstance(verification, dict):
                    if verification.get("success") is not True:
                        dropped_rejected += 1
                        record_decision(row_index, "verification_rejected")
                        continue
                    # VACUOUS-PASS GUARD (2026-07-10): success=True must be backed by an authoritative
                    # correctness layer that actually ran and PASSED -- the deterministic `oracle`, the
                    # `semantic_judge`, or an adversarial/reasoning judge. An empty or all-None/false
                    # `layers` dict is a RECORDING GAP, not evidence (this is exactly the
                    # {success:true, layers:{}} state that let unchecked rows read as verified). Such a
                    # row is treated as UNMARKED: fail-closed under require_verification, else admitted on
                    # trust with a count -- never silently promoted to an SFT target on a bare flag.
                    _authoritative = ("oracle", "semantic_judge",
                                      "adversarial_judge", "reasoning_judge")
                    _layers = verification.get("layers")
                    # A persisted aggregate cannot override a recorded veto.
                    # Null means not run; numeric/string truthiness is not a verdict.
                    if isinstance(_layers, dict) and any(
                            value is not None and value is not True
                            for value in _layers.values()):
                        dropped_rejected += 1
                        record_decision(row_index, "verification_rejected")
                        continue
                    _has_evidence = isinstance(_layers, dict) and any(
                        _layers.get(k) is True for k in _authoritative)
                    if not _has_evidence:
                        if require_verification:
                            dropped_no_marker += 1
                            record_decision(
                                row_index,
                                "missing_authoritative_verification",
                            )
                            continue
                elif require_verification:
                    # Fail-closed: a row with NO verification marker is not provably verified. Counted
                    # SEPARATELY (CONVDEFAULT) so a fail-closed run prints a loud, actionable message.
                    dropped_no_marker += 1
                    record_decision(
                        row_index, "missing_authoritative_verification"
                    )
                    continue

                # Persisted layer flags are claims, not proof. If a row claims an
                # oracle pass, require its dict _check sidecar and freshly re-run
                # BOTH the formal oracle and exact full-sample binding. Likewise, any
                # present _check key (including string/list/null corruption) must
                # validate rather than bypass this branch on type. A semantic-judge
                # row with no _check requires signed authority in strict mode. Legacy/malformed oracle rows fail
                # closed under the normal training flag and are admitted only through
                # the explicit allow-unverified path.
                oracle_claimed = (
                    isinstance(_layers, dict) and _layers.get("oracle") is True)
                check_present = "_check" in sample
                if oracle_claimed or check_present:
                    oracle_sidecar_valid = False
                    check = sample.get("_check")
                    try:
                        if isinstance(check, dict):
                            oracle = _load_logic_oracle()
                            oracle_sidecar_valid = (
                                oracle.check_sample_binding(
                                    check, instruction, thought, response) is True
                                and oracle.check_record(check) is True
                            )
                    except Exception:  # malformed/formula/binding failure -> clean rejection
                        oracle_sidecar_valid = False
                    if not oracle_sidecar_valid:
                        if require_verification:
                            dropped_oracle_sidecar += 1
                            record_decision(
                                row_index, "invalid_oracle_sidecar"
                            )
                            continue
                        invalid_oracle_sidecar = True
                    evidence_checked = oracle_sidecar_valid
                elif require_verification:
                    # Semantic flags alone cannot authenticate the judged text.
                    try:
                        if authority_module is None:
                            authority_module = _load_training_authority()
                        if held_authority is None:
                            held_authority = authority_stack.enter_context(
                                authority_module.hold_judge_source_authority())
                        authority_module.validate_training_sample_authority(
                            item.get("semantic_authority"), verification,
                            instruction=instruction, thought=thought_to_text(thought),
                            response=response, source_authority=held_authority,
                            used_nonces=used_nonces,
                        )
                        evidence_checked = True
                    except (ValueError, TypeError, OSError, ImportError):
                        dropped_semantic_authority += 1
                        record_decision(row_index, "invalid_semantic_authority")
                        continue

                # Strip reserved markup BEFORE the substantive gate. Otherwise a
                # tiny body such as ``<think>a b c d e f</think>`` can clear the
                # character floor on delimiter bytes alone. Keep ``thought`` raw
                # above for exact oracle-sidecar binding; only gate/render the body.
                if not verify_thought(
                        inner, require_citation=require_citation)["passed"]:
                    dropped_thought += 1
                    record_decision(row_index, "thought_gate")
                    continue

                # The teacher is instructed (teacher.py rule 3) to wrap logic in <thought> tags, so the
                # trace value often already contains a literal <thought>...</thought>; strip those before
                # re-wrapping so we do not bake malformed nesting (<thought><thought>...) into the SFT
                # target -- which would also split the student_interface parser (it partitions on the
                # FIRST </thought>). <citation>/<invariant> tags are left intact.
                # P2 accepts either read spelling and emits the canonical
                # Hugging Face-style <think> envelope.
                # Only the leading envelope is structural. Preserve authenticated
                # answer text, including literal tags, as the training parser does.
                final_text = f"<think>\n{inner}\n</think>\n{response}"
                row = {"instruction": instruction, "response": final_text}
                if codec is not None:
                    row["response"] = codec.encode_lossless_reasoning_response(
                        thought_to_text(thought), response)
                    row["reasoning_format"] = reasoning_format
                # axis-C (iter-3, I-4): difficulty is a training-CONTROL channel, NEVER content -- the per-sample
                # scalar rides as a structured SIDECAR (sibling to instruction/response), NEVER in the rendered
                # <thought>/response. The gem loader reads row["difficulty"] -> SFTBatch.difficulty ->
                # SFTGOLoss(group_importance=...) only when alpha_diff>0. Back-compatible: no stamp -> no field, so
                # alpha_diff=0 training stays byte-unchanged. Mirrors the strict_c converter (371ec86) -- this is the
                # English CONSUMER seam for axis-C 2b: a no-op until the English producer stamps difficulty, then live.
                for _src in (item, sample, verification):
                    if isinstance(_src, dict) and isinstance(_src.get("difficulty"), dict):
                        _scalar = _src["difficulty"].get("scalar")
                        # Per codex T23:15Z via lead T23:15Z relay: producer-side
                        # finiteness + range guard mirroring strict-C converter MED(b)
                        # at 7460844. Pre-fix accepted inf/nan and out-of-range
                        # scalars. Gem-side _coerce_difficulty backstops at consumer;
                        # producer should emit clean finite [0,1] — same finiteness
                        # contract as strict-C converter + stratifier + reward
                        # producer/consumer split pairs.
                        if (isinstance(_scalar, (int, float))
                                and not isinstance(_scalar, bool)
                                and 0 <= _scalar <= 1
                                and math.isfinite(_scalar)):
                            row["difficulty"] = float(_scalar)
                        break
                f.write(json.dumps(row) + "\n")
                written_rows += 1
                if not evidence_checked:
                    no_verification_marker += 1
                if invalid_oracle_sidecar:
                    unverified_oracle_sidecar += 1
                if report_row_decisions:
                    accepted_indices.append(row_index)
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
        print(f"[english-converter] dropped {dropped_rejected} sample(s) the judge REJECTED "
              f"(verification.success != True) -- rejected rows must not become SFT targets (F1)")
    if dropped_no_marker:
        # CONVDEFAULT (c-strict MED-1): fail-closed run -- name the count LOUDLY and tell the operator
        # how to override, so an intentionally legacy/unmarked corpus fails closed VISIBLY.
        print(f"[english-converter] FAIL-CLOSED: dropped {dropped_no_marker} row(s) carrying NO "
              f"verification marker (require_verification=True). If this corpus is intentionally "
              f"legacy/unmarked, re-run the training entrypoint with --allow-unverified.")
    if no_verification_marker:
        print(f"[english-converter] WARNING: {no_verification_marker} row(s) had NO authenticated verification checked "
              f"and were admitted on trust (via --allow-unverified). The training entrypoints now default "
              f"to fail-closed; drop --allow-unverified to reject these.")
    if dropped_oracle_sidecar:
        print(f"[english-converter] FAIL-CLOSED: dropped {dropped_oracle_sidecar} "
              "oracle row(s) with a missing/malformed _check, failed formal "
              "re-derivation, or failed family-sample contract/binding.")
    if unverified_oracle_sidecar:
        print(f"[english-converter] WARNING: {unverified_oracle_sidecar} oracle row(s) "
              "had a missing/malformed _check, failed formal re-derivation, or "
              "failed family-sample contract/binding and were admitted only because "
              "--allow-unverified was active.")
    if dropped_semantic_authority:
        print(f"[english-converter] dropped {dropped_semantic_authority} sample(s) "
              "without valid content-bound semantic authority.")
    if dropped_thought:
        print(f"[english-converter] dropped {dropped_thought} sample(s) failing the CoT thought gate "
              f"(require_citation={require_citation})")
    if dropped_malformed:
        print(f"[english-converter] dropped {dropped_malformed} malformed/incomplete record(s) "
              f"(missing sample/instruction/response)")

    telemetry: dict[str, object] = {
        "schema": "english-conversion-telemetry-v1",
        "source_rows": len(data),
        "written_rows": written_rows,
        "dropped": {
            "thought_gate": dropped_thought,
            "malformed": dropped_malformed,
            "verification_rejected": dropped_rejected,
            "missing_authoritative_verification": dropped_no_marker,
            "invalid_oracle_sidecar": dropped_oracle_sidecar,
            "invalid_semantic_authority": dropped_semantic_authority,
        },
        "admitted_without_verification": no_verification_marker,
        "admitted_with_invalid_oracle_sidecar": unverified_oracle_sidecar,
    }
    if report_row_decisions:
        telemetry["accepted_indices"] = accepted_indices
        telemetry["rejected_indices"] = rejected_indices
    return telemetry

if __name__ == "__main__":
    import sys
    # codex sample-gen audit (MED, high-effort rerun): a direct `python converter.py in out` CLI call used
    # require_verification=False, so unverified legacy/hand-authored rows could become SFT JSONL if their
    # thought cleared the cheap gate — violating the "must pass the oracle before affecting weights"
    # invariant. Default the CLI to FAIL-CLOSED (require_verification=True); keep an explicit
    # --allow-unverified escape hatch for intentional legacy conversion.
    argv = [a for a in sys.argv[1:] if a != "--allow-unverified"]
    allow_unverified = "--allow-unverified" in sys.argv[1:]
    if len(argv) == 2:
        convert_english_to_jsonl(argv[0], argv[1], require_verification=not allow_unverified)
    else:
        print("Usage: python converter.py <input.json> <output.jsonl> [--allow-unverified]")
