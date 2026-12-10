import asyncio
import os
import json
import argparse
from typing import List, Dict, Any
from dotenv import load_dotenv

from src.verification.triage import FailureQueue
from src.generation.teacher import TeacherModel
from src.verification.engine import VerificationEngine
from src.generation.orchestrator import PipelineOrchestrator
from main import (
    filter_unique_samples,
    load_existing_dataset,
    verified_dataset_transaction_lock,
    write_verified_samples,
)


async def generate_correction_brief(teacher: TeacherModel, category: str, errors: List[str]) -> str:
    """Generates a targeted research brief for a batch of errors."""
    system = (
        "You are a C standards expert. You are analyzing a batch of code generation failures "
        "that all fall under the same category. Your job is to produce a concise GROUNDING BRIEF "
        "that explains the root cause and provides the precise SEI CERT C rule, ISO C11 clause, or "
        "compiler fix required to correct this class of errors. Be specific and actionable."
    )
    
    # Sample a few unique errors to avoid blowing up the context window
    unique_errors = list(set(errors))[:5]
    error_summary = "\n".join([f"- {e}" for e in unique_errors])
    
    user = (
        f"Failure Category: {category}\n"
        f"Common Error Patterns Observed:\n{error_summary}\n\n"
        "Generate the correction brief to guide the code generator in fixing these."
    )
    
    try:
        result = await teacher._call_llm(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            required_keys=[], temperature=0.2
        )
        return result.get("content", "") or result.get("brief", "")
    except Exception as e:
        print(f"Failed to generate correction brief for {category}: {e}")
        return ""

def _parse_args(argv=None):
    load_dotenv()
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-batch", type=int, default=10)
    parser.add_argument("--generator-model", type=str, default="gpt-4o")
    parser.add_argument("--base-url", type=str, default="http://192.0.2.4:3000")
    parser.add_argument("--reasoning-effort", type=str, default=None, choices=["low", "medium", "high"],
                        help="Match the main gen run's reasoning-effort so the correction pass doesn't drift.")
    parser.add_argument("--max-tokens", type=int, default=16384,
                        help="Match the main gen run's per-teacher cap (pylon review #2: batch-correct lost it).")
    parser.add_argument("--teacher-profile", type=str, default="auto",
                        choices=["auto", "compact", "standard"],
                        help="Match the main gen run's teacher prompt profile.")
    parser.add_argument("--max-correction-attempts", type=int, default=3,
                        help="FeedbackEval-style bounded iteration: retry a failing sample up to N times, "
                             "folding the latest gate error + failed code back each round. Repair gains "
                             "diminish after 2-3 iterations (arxiv 2504.06939), so this is capped; after "
                             "the cap the sample is permanently rejected. Default: 3.")
    parser.add_argument("--output", type=str, default="strict_c_pipeline/data/verified/dataset.json")
    return parser.parse_args(argv)


async def _main_locked(args, api_key):
    """Correct failures while caller owns destination transaction lock."""

    max_correction_attempts = max(1, args.max_correction_attempts)

    queue = FailureQueue()
    entries = queue.drain()
    if not entries:
        print("No failed samples in the queue.")
        return

    # Group by category
    batches = {}
    for entry in entries:
        batches.setdefault(entry["category"], []).append(entry)

    teacher = TeacherModel(api_key=api_key, model_name=args.generator_model, base_url=args.base_url,
                           max_tokens=args.max_tokens, reasoning_effort=args.reasoning_effort,
                           teacher_profile=args.teacher_profile)
    # Batch correction is an iterating feedback loop: failed samples are rewritten using their prior
    # gate errors, then admitted/discarded by the gate. Use the adversarial distinct-output bar here,
    # matching repair_bugfix.py and admit_c_quad's load-bearing contract for iterative sources.
    verifier = VerificationEngine(container_mode=True, require_distinct_outputs=True)
    orchestrator = PipelineOrchestrator(teacher, verifier)

    seen_fingerprints = set()
    # Fail closed on a corrupt non-empty dataset: batch_correct is purely additive, so silently
    # starting from [] here would overwrite the whole corpus with only the corrected handful.
    verified_samples = load_existing_dataset(args.output)
    verified_samples, duplicate_count = filter_unique_samples(
        verified_samples, seen_fingerprints)
    if duplicate_count:
        print(f"Compacted existing dataset: discarded {duplicate_count} exact duplicate(s).")
        write_verified_samples(args.output, verified_samples)

    still_failing = []
    processed_categories = set()

    # queue.drain() already removed EVERY queued failure from the persistent file, so any entry not
    # written back here is lost forever. Wrap the category loop in try/finally and re-enqueue, on ANY
    # exit (exception, KeyboardInterrupt, or normal completion): the deferred small-batch failures AND
    # any categories not yet reached when the loop was interrupted. Categories fully processed are
    # intentionally not re-queued (their residual failures are permanently rejected, see below).
    try:
        for category, batch in batches.items():
            if len(batch) < args.min_batch:
                print(f"Skipping {category} (batch size {len(batch)} < {args.min_batch})")
                still_failing.extend(batch)
                processed_categories.add(category)
                continue

            print(f"\nProcessing batch: {category} ({len(batch)} samples)")

            # 1. Research Phase: Generate correction brief
            all_errors = []
            for b in batch:
                all_errors.extend(b["errors"])

            brief = await generate_correction_brief(teacher, category, all_errors)

            # 2. Correction Phase
            orchestrator.grounding_lookup = lambda topic: brief

            for sample in batch:
                print(f"  Correcting: {sample['topic']}")

                # FeedbackEval-style bounded iteration (arxiv 2504.06939): retry a failing sample up
                # to max_correction_attempts, folding the LATEST gate error + failed code back each
                # round so the teacher conditions on its most recent failure -- not the stale original.
                # Repair gains diminish after 2-3 iterations, so the loop is capped; after the cap the
                # sample is permanently rejected (NOT re-queued), preserving the prior terminal behavior.
                attempt_quad = sample
                fixed = False
                for attempt in range(1, max_correction_attempts + 1):
                    result = await orchestrator._process_topic(
                        topic=sample["topic"],
                        is_batch_correction=True,
                        original_quad=attempt_quad,
                    )

                    if result.get("verification", {}).get("success"):
                        new_verified, duplicate_count = filter_unique_samples(
                            [result["quadruplet"]], seen_fingerprints)
                        if new_verified:
                            print(f"  [SUCCESS] Fixed {sample['topic']} (attempt {attempt})")
                            verified_samples.extend(new_verified)
                        else:
                            print(f"  [DUPLICATE] Fixed {sample['topic']} matched an existing sample")
                        fixed = True
                        break

                    # Fold the latest failure back for the next attempt. Replace (not accumulate) so
                    # the correction prompt stays bounded and conditions on the most recent behavior.
                    if attempt < max_correction_attempts:
                        latest = result.get("quadruplet")
                        latest_errors = (result.get("verification") or {}).get("errors")
                        attempt_quad = dict(attempt_quad)
                        if isinstance(latest, dict) and latest.get("code"):
                            attempt_quad["code"] = latest["code"]
                        if latest_errors:
                            attempt_quad["errors"] = list(latest_errors)

                if not fixed:
                    print(f"  [FAILED] Still failing {sample['topic']} after "
                          f"{max_correction_attempts} attempt(s)")
                    # We do not re-queue. It is permanently rejected.

            # Save incremental progress
            write_verified_samples(args.output, verified_samples)
            # Mark processed only after the corrected samples are durably written, so an interrupt
            # before this point re-queues the whole batch rather than silently dropping it.
            processed_categories.add(category)
    finally:
        # Re-queue deferred small batches AND any categories the loop never reached (crash/Ctrl-C),
        # so draining the queue up front can never permanently lose claimed failures.
        unreached = [
            entry
            for cat, batch in batches.items()
            if cat not in processed_categories
            for entry in batch
        ]
        for entry in still_failing + unreached:
            queue.enqueue(**entry)

    print("\nBatch correction pass complete.")


async def main(argv=None):
    args = _parse_args(argv)
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("OPENAI_API_KEY is required.")
        return 1

    with verified_dataset_transaction_lock(args.output):
        await _main_locked(args, api_key)
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
