import asyncio
import json
import os
import random
import sys
from dotenv import load_dotenv
from src.generation.teacher import TeacherModel
from src.verification.engine import VerificationEngine
from src.generation.orchestrator import PipelineOrchestrator
from main import filter_unique_samples, sample_fingerprint

# F2 SSOT migration (codex T02:20Z triage; lead's proactive substrate-walk):
# this script READS the verified dataset.json (post-Phase-1d that's a v2
# wrapper) AND WRITES evolved_dataset.json. Both must route through the SSOT
# or the script silently mis-reads v2 → random.sample on a dict, AttributeError.
_STRICT_C_DIR = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS_DIR = os.path.join(os.path.dirname(_STRICT_C_DIR), "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)
from verified_dataset_io import (  # noqa: E402
    load_verified_dataset, write_verified_dataset_atomic,
)

load_dotenv()

async def main():
    print("Starting C Complexity Evolution...")
    
    api_key = os.getenv("OPENAI_API_KEY")
    teacher = TeacherModel(api_key=api_key, max_tokens=int(os.getenv("TEACHER_MAX_TOKENS", "4096")))
    # Self-gen loop (selection pressure: survivors re-seed): gate on require_distinct_outputs so a
    # drifted return-K impl can't satisfy a single-point bench. Coupled with the multi-point rule now
    # in TeacherModel.scale_complexity so legit evolved (teacher-written) benches survive the bar.
    verifier = VerificationEngine(container_mode=True, require_distinct_outputs=True)  # sandbox untrusted LLM-generated C (RCE-safe)
    # High concurrency for evolution
    orchestrator = PipelineOrchestrator(teacher, verifier, concurrency_limit=10)
    
    input_path = "strict_c_pipeline/data/verified/dataset.json"
    output_path = "strict_c_pipeline/data/verified/evolved_dataset.json"
    
    if not os.path.exists(input_path):
        print(f"Error: Base dataset not found at {input_path}")
        sys.exit(1)  # sp F1 T01:45Z: signal failure via nonzero exit for CI/cron $?-checks

    base_data = load_verified_dataset(input_path)

    # We will pick a random subset to evolve if it's too large, but here we want 250
    target_count = 50
    samples_to_evolve = random.sample(base_data, min(target_count * 2, len(base_data)))

    # Append to (not overwrite) prior evolution so re-running never destroys earlier work.
    # FAIL-CLOSED on malformed/unknown-newer per codex F1 DATA-LOSS catch (T02:50Z):
    # the prior `except (ValueError, JSONDecodeError): pass` swallowed schema-rejection
    # into [] which then atomic-overwrote the existing evolution corpus on the NEXT
    # save — silent data loss for a v3 corpus or corrupt JSON. The contract is
    # "append, not overwrite"; only missing/empty file → fresh start; corruption or
    # schema-rejection must REFUSE so the file stays intact for inspection/repair.
    # Mirrors strict_c_pipeline/main.py's load_existing_dataset fail-closed posture.
    evolved_results = []
    if os.path.exists(output_path):
        # Distinguish "empty file → fresh start" from "non-empty malformed → REFUSE"
        try:
            with open(output_path, "r") as _existing:
                _existing_content = _existing.read()
        except OSError as _exc:
            print(f"Error: failed to read existing evolution file {output_path}: {_exc}")
            sys.exit(1)  # sp F1 T01:45Z: nonzero on refusal for CI/cron $?-checks
        if _existing_content.strip():
            try:
                evolved_results = load_verified_dataset(output_path)
                print(f"Loaded {len(evolved_results)} previously-evolved samples (appending).")
            except (json.JSONDecodeError, ValueError) as _exc:
                # FAIL-CLOSED: an existing non-empty file that doesn't parse or is
                # schema-rejected must NOT be silently overwritten by this run's
                # output. Refuse so it can be inspected/repaired/moved aside.
                # sp F1 T01:45Z: sys.exit(1) instead of bare return so operator
                # running under cron / CI with $?-based success-checks sees the
                # REFUSAL signal — bare return would have read as success at the
                # process-exit layer despite the print message.
                print(
                    f"ERROR: existing evolved file {output_path!r} is non-empty but "
                    f"failed to load via SSOT ({_exc}). Refusing to continue: a silent "
                    f"overwrite would destroy the recoverable evolution corpus. "
                    f"Inspect/repair (or move aside) and re-run."
                )
                sys.exit(1)

    # Dedup discipline shared with main.py / batch_correct.py: seed the fingerprint set from the prior
    # evolved output (compacting any pre-existing exact duplicates) so re-runs -- and low-temperature
    # collisions WITHIN a run that evolve two base samples to byte-identical quadruplets -- can't append
    # exact duplicates that dilute the training mix and bias loss weighting.
    seen_fingerprints = set()
    evolved_results, seeded_duplicates = filter_unique_samples(evolved_results, seen_fingerprints)
    if seeded_duplicates:
        print(f"Compacted prior evolved output: discarded {seeded_duplicates} exact duplicate(s).")

    # codex sample-gen audit (MED, 2026-07-02): ALSO seed the fingerprint set from the BASE corpus being
    # evolved. A no-op / near-no-op evolution (scale_complexity returns the source unchanged, or converges
    # on another base sample's {instruction, code, testbench}) otherwise passes the gate and is appended as
    # "evolved" — duplicating a base training target under a false evolved label. Seeding base fingerprints
    # (WITHOUT adding base rows to the output) makes the batch dedup below drop any base-equal candidate.
    _base_seeded = 0
    for _b in base_data:
        _fp = sample_fingerprint(_b)
        if _fp is not None and _fp not in seen_fingerprints:
            seen_fingerprints.add(_fp)
            _base_seeded += 1
    print(f"Seeded {_base_seeded} base-corpus fingerprint(s) to reject no-op evolutions.")

    print(f"Evolving {len(samples_to_evolve)} samples with self-correction...")
    batch_size = 10
    admitted_this_run = 0
    for i in range(0, len(samples_to_evolve), batch_size):
        batch = samples_to_evolve[i:i+batch_size]
        print(f"Processing batch {i//batch_size + 1}/{(len(samples_to_evolve)-1)//batch_size + 1}...", flush=True)
        
        tasks = [orchestrator.evolve_and_verify(s["quadruplet"]) for s in batch]
        results = await asyncio.gather(*tasks)
        orchestrator.log_yield(results, context=f"Batch {i//batch_size + 1}")
        
        new_evolved = [r for r in results if r["verification"]["success"]]
        new_evolved, batch_duplicates = filter_unique_samples(new_evolved, seen_fingerprints)
        evolved_results.extend(new_evolved)
        admitted_this_run += len(new_evolved)
        dup_note = f" (dropped {batch_duplicates} duplicate(s))" if batch_duplicates else ""
        print(f"  - Batch complete. Evolved {len(new_evolved)} samples.{dup_note} "
              f"Total: {len(evolved_results)}", flush=True)
        
        # Incremental save via SSOT (atomic tmp + replace; produces v2 wrapper).
        # Per F2 SSOT migration: schema_version stamped + drift-proof across consumers.
        if new_evolved:
            write_verified_dataset_atomic(output_path, evolved_results)

    if admitted_this_run == 0:
        print("ERROR: evolution admitted 0 new samples; refusing to publish a "
              "zero-yield success artifact.")
        sys.exit(1)
    print(f"Successfully evolved {len(evolved_results)} samples total.")

if __name__ == "__main__":
    asyncio.run(main())
