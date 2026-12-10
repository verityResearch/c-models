import asyncio
import json
import os
import random
import sys
from dotenv import load_dotenv
from src.generation.teacher import TeacherModel
from src.verification.engine import VerificationEngine
from src.generation.orchestrator import PipelineOrchestrator
from src.config import EnglishEndpointConfigError, resolve_prompt_base_url
from src.verification.engine import resolve_reasoning_field
from main import independence_warning, load_existing_dataset, _normalize_url, load_judge_descriptor

# M7 SSOT writer migration (sp T00:39Z): english_meaning_pipeline/evolve_dataset.py
# was the twin gap to strict_c_pipeline/evolve_dataset.py — wrote bare-array
# while strict_c's evolve already wrote via SSOT (cad125f). Migrating to the
# SSOT writer so all 3 evolve paths produce consistent v2-wrapped output.
_ENGLISH_DIR = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS_DIR = os.path.join(os.path.dirname(_ENGLISH_DIR), "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)
from verified_dataset_io import write_verified_dataset_atomic  # noqa: E402
from generate_english_candidates import candidate_fingerprint  # noqa: E402

load_dotenv()


def _english_fingerprint(item):
    """Stable exact-match key for an English verified sample (codex#6).

    Mirrors the synthesis path: fingerprint the training-relevant English
    instruction/thought/response payload, after normalizing structured thought
    traces to text. Returns None when any training field is missing so a
    malformed row is never collapsed with another.
    """
    inner = item.get("sample", item) if isinstance(item, dict) else {}
    if not isinstance(inner, dict):
        return None
    for key in ("instruction", "response"):
        value = inner.get(key)
        if not isinstance(value, str) or not value.strip():
            return None
    try:
        _thought, thought_text = resolve_reasoning_field(inner)
    except (TypeError, ValueError):
        return None
    if not thought_text:
        return None
    normalized = dict(inner)
    normalized["thought"] = thought_text
    return candidate_fingerprint(normalized)


def _dedupe_english(samples, seen_fingerprints):
    """Return exact-unique samples + the count discarded (mirrors filter_unique_samples)."""
    unique, dupes = [], 0
    for sample in samples:
        fp = _english_fingerprint(sample)
        if fp is not None and fp in seen_fingerprints:
            dupes += 1
            continue
        if fp is not None:
            seen_fingerprints.add(fp)
        unique.append(sample)
    return unique, dupes

async def main():
    print("Starting English Semantic Evolution...")
    judge_descriptor = load_judge_descriptor(os.getenv("ENGLISH_JUDGE_DESCRIPTOR"))

    api_key = (os.getenv("OPENAI_API_KEY") or "").strip()
    if not api_key:
        print("ERROR: OPENAI_API_KEY is required for English evolution.")
        sys.exit(1)
    # F3 (codex audit): the evolution path also produces "verified" evolved data, so it needs the same
    # generator/validator decoupling + self-grading warning as main.py (#03). Defaults to a shared
    # endpoint (self-grading) unless decoupled via env; warn loudly when generation == validation.
    try:
        base_url = resolve_prompt_base_url(role="ENGLISH_BASE_URL")
    except EnglishEndpointConfigError as exc:
        print(f"ERROR: {exc}")
        sys.exit(1)
    generator_url = os.getenv("ENGLISH_GENERATOR_BASE_URL") or base_url
    validator_url = os.getenv("ENGLISH_VALIDATOR_BASE_URL") or base_url
    # Per codex T10:15Z (lead-relay): evolve path was missing thought_judge_url
    # passthrough — c824d0a fix in main.py only covered the synthesis path. The
    # evolution path ALSO produces "verified" evolved data + the HIGH-3 design
    # requires the <thought>-judge to NOT be the thought's own author (validator
    # runs the semantic judge that produced the thought). Pass thought_judge_url
    # through here too for symmetry; defaults to validator_url (back-compat).
    thought_judge_url = os.getenv("ENGLISH_THOUGHT_JUDGE_BASE_URL") or validator_url
    indep = independence_warning(generator_url, validator_url)
    if indep:
        print("  WARNING: " + indep)
    # HIGH-3 warning (same shape as main.py post-c824d0a fix): warn loudly if
    # the thought-judge endpoint collapses to the validator endpoint, since
    # same-instance reasoning judge → self-grading risk.
    # Audit LOW#5 + H3 (fable5 full-audit 2026-07-02): use the same _normalize_url alias-proof
    # comparison main.py uses (raw == was alias-bypassable), and ALSO flag judge == generator —
    # the generator authors the thought, so that pair is the actual self-grading case.
    if _normalize_url(thought_judge_url) == _normalize_url(validator_url):
        print("  WARNING: thought_judge_url ~= validator_url (normalized) — HIGH-3 INDEPENDENCE VIOLATED "
              "in this evolve run. Set ENGLISH_THOUGHT_JUDGE_BASE_URL to a distinct instance for HIGH-3 "
              "protection.")
    # codex sample-gen audit (HIGH, 2026-07-02): FAIL CLOSED on judge == generator (the thought's author
    # grading itself) — twin of the main.py fix. Evolve also emits "verified" evolved data, so a
    # self-authored judge must not certify it. ENGLISH_ALLOW_SELF_GRADING=1 opts into it for dev/smoke.
    if _normalize_url(thought_judge_url) == _normalize_url(generator_url):
        allow_self_grade = os.getenv("ENGLISH_ALLOW_SELF_GRADING", "").strip().lower() in {"1", "true", "yes", "on"}
        msg = ("thought_judge_url ~= generator_url (normalized) — HIGH-3 INDEPENDENCE VIOLATED in this evolve "
               "run (the <thought>-judge is the thought's AUTHOR endpoint → self-grading). Set "
               "ENGLISH_THOUGHT_JUDGE_BASE_URL to an instance distinct from the generator.")
        if not allow_self_grade:
            sys.exit("ERROR: " + msg + " Set ENGLISH_ALLOW_SELF_GRADING=1 to override for dev/smoke only.")
        print("  WARNING (ENGLISH_ALLOW_SELF_GRADING override active): " + msg)
    teacher = TeacherModel(api_key=api_key, base_url=generator_url)
    # Enable adversarial mode for gold-tier evolution verification
    verifier = VerificationEngine(api_key=api_key, adversarial_mode=True, base_url=validator_url,
                                  thought_judge_url=thought_judge_url,
                                  generator_url=generator_url,
                                  require_thought=True,
                                  judge_temperature=0.0 if judge_descriptor is not None else 0.2)
    
    input_path = "english_meaning_pipeline/data/verified/dataset.json"
    output_path = "english_meaning_pipeline/data/verified/evolved_dataset.json"
    
    # Fail-closed load (agent/orchestrator follow-up): reuse main.py's load_existing_dataset so a corrupt
    # base corpus raises the operator-friendly named error instead of a raw JSONDecodeError traceback,
    # mirroring the codex F4 discipline. NOTE this is a consistency/UX fix, NOT a data-loss fix: evolve
    # READS dataset.json and WRITES a DIFFERENT file (evolved_dataset.json), so the raw load already failed
    # SAFE (crash before any write -> base never overwritten). missing/empty -> nothing to evolve.
    base_data = load_existing_dataset(input_path)
    if not base_data:
        # sp F1 twin T01:55Z: english/evolve_dataset was the twin gap of the
        # strict_c/evolve_dataset sys.exit(1) fix at 66ad33f. CI/cron $?-checks
        # treat plain `return` as success even when nothing-to-evolve is a
        # genuine "nothing happened" signal worth surfacing as failure.
        # 6th instance of "silent-misread surface enumeration" pattern this arc
        # (closing one side of a twin without closing the parallel-structure).
        print(f"Error: base dataset {input_path} is missing or empty -- nothing to evolve.")
        sys.exit(1)
    
    target_count = 50
    # Use random sample
    samples_to_evolve = random.sample(base_data, min(target_count * 2, len(base_data)))
    
    # Audit MEDIUM (fable5 full-audit 2026-07-02): seeding evolved_results=[] made every run
    # atomically OVERWRITE evolved_dataset.json with only this run's output — re-running
    # silently destroyed previously-evolved verified samples (train_evolved_weights input).
    # Seed from the existing evolved corpus like the strict_c twin (load-and-append);
    # load_existing_dataset fails safe on missing/empty (returns []) and this path writes a
    # DIFFERENT file than it reads, so a corrupt existing evolved file surfaces at load.
    evolved_results = load_existing_dataset(output_path)
    if evolved_results:
        print(f"Loaded {len(evolved_results)} previously-evolved samples (appending).")

    # codex#6: dedup like the strict_c twin (which uses filter_unique_samples). English samples cannot
    # import strict_c's quadruplet fingerprint, so key on the English (instruction, response) payload.
    # Seed the seen-set from the loaded corpus so re-runs neither destroy (load-and-append, above) nor
    # ACCUMULATE duplicates of previously-evolved rows.
    seen_fingerprints = set()
    evolved_results, seeded_dupes = _dedupe_english(evolved_results, seen_fingerprints)
    if seeded_dupes:
        print(f"Compacted {seeded_dupes} duplicate(s) already present in the evolved corpus.")

    # codex sample-gen audit (MED, net-new): ALSO seed the fingerprint set from the BASE corpus being
    # evolved (twin of the strict_c fix). A no-op evolution that returns the source (or another base
    # sample's instruction/response) otherwise passes verification and is appended as new "evolved" data.
    # Seed base fingerprints WITHOUT adding base rows to the output so the batch dedup drops base-equal rows.
    _base_seeded = 0
    for _b in base_data:
        _fp = _english_fingerprint(_b)
        if _fp is not None and _fp not in seen_fingerprints:
            seen_fingerprints.add(_fp)
            _base_seeded += 1
    print(f"Seeded {_base_seeded} base-corpus fingerprint(s) to reject no-op evolutions.")

    print(f"Evolving {len(samples_to_evolve)} English samples with self-correction...")

    orchestrator = PipelineOrchestrator(
        teacher, verifier, concurrency_limit=5, judge_descriptor=judge_descriptor)

    batch_size = 10
    admitted_this_run = 0
    for i in range(0, len(samples_to_evolve), batch_size):
        batch = samples_to_evolve[i:i+batch_size]
        print(f"Processing batch {i//batch_size + 1}/{(len(samples_to_evolve)-1)//batch_size + 1}...", flush=True)

        tasks = [orchestrator.evolve_and_verify(s.get("sample", s)) for s in batch]
        results = await asyncio.gather(*tasks)
        orchestrator.log_yield(results, context=f"Batch {i//batch_size + 1}")

        verified = [r for r in results if r["verification"]["success"] is True]
        new_evolved, batch_dupes = _dedupe_english(verified, seen_fingerprints)
        evolved_results.extend(new_evolved)
        admitted_this_run += len(new_evolved)
        print(f"  - Batch complete. Evolved {len(new_evolved)} new samples "
              f"({batch_dupes} duplicate(s) dropped). Total: {len(evolved_results)}", flush=True)
        
        # Incremental save via SSOT (atomic tmp + os.replace; produces v2 wrapper).
        # Per M7 SSOT writer migration (sp T00:39Z): closes the strict_c twin
        # asymmetry so both evolve paths produce the consistent v2-wrapped shape.
        if new_evolved:
            write_verified_dataset_atomic(output_path, evolved_results)

    if admitted_this_run == 0:
        print("ERROR: English evolution admitted 0 new samples; refusing to "
              "publish a zero-yield success artifact.")
        sys.exit(1)
    print(f"Successfully evolved {len(evolved_results)} samples total.")

if __name__ == "__main__":
    asyncio.run(main())
