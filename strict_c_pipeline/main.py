import asyncio
import hashlib
import json
import os
import sys
import argparse
import collections
import random
import re
from src.generation.topic_tree import get_all_topics
from src.generation.teacher import TeacherModel
from src.verification.engine import VerificationEngine
from src.generation.orchestrator import PipelineOrchestrator
from dotenv import load_dotenv

# Phase-1d centralization (codex F2 HIGH): migrate verified-dataset IO to the
# shared SSOT at scripts/verified_dataset_io.py so the schema contract can't
# drift across tools. Path setup adds scripts/ to sys.path so the SSOT is
# importable from this file regardless of CWD.
_STRICT_C_DIR = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS_DIR = os.path.join(os.path.dirname(_STRICT_C_DIR), "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)
from verified_dataset_io import (  # noqa: E402
    load_verified_dataset,
    verified_dataset_transaction_lock,
    write_verified_dataset_atomic,
)

# Load .env file at startup
load_dotenv()


def sample_fingerprint(sample):
    """Stable exact-match key for a verified training sample."""
    quad = sample.get("quadruplet", sample) if isinstance(sample, dict) else {}
    if not isinstance(quad, dict):
        return None
    parts = []
    for key in ("instruction", "code", "testbench"):
        value = quad.get(key)
        if not isinstance(value, str) or not value.strip():
            return None
        parts.append(value.strip())
    payload = "\n\x1f\n".join(parts).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def filter_unique_samples(samples, seen_fingerprints):
    """Return new exact-unique samples and the number discarded as duplicates."""
    unique = []
    duplicate_count = 0
    for sample in samples:
        fingerprint = sample_fingerprint(sample)
        if fingerprint is not None and fingerprint in seen_fingerprints:
            duplicate_count += 1
            continue
        if fingerprint is not None:
            seen_fingerprints.add(fingerprint)
        unique.append(sample)
    return unique, duplicate_count


def write_verified_samples(path, samples):
    """Atomically write the verified dataset JSON via the shared SSOT
    (lead's scripts/verified_dataset_io.py per codex F2). Writes the v2
    {schema_version, samples} wrapper — no longer the bare-array shape that
    broke downstream consumers post-Phase-1d."""
    write_verified_dataset_atomic(path, samples)


def load_existing_dataset(path):
    """Load an existing verified dataset via the shared SSOT, failing CLOSED
    on corruption. load_verified_dataset accepts BOTH legacy bare-array
    (iter-1/iter-2 corpora) AND v2 {schema_version, samples} wrappers while
    rejecting unknown-newer, duplicate-key, and non-finite JSON before resume.

    The write path is atomic (write_verified_samples: tmp + os.replace), but the read path used
    to swallow json.JSONDecodeError and continue with an empty list -- which the very next
    incremental write_verified_samples() then os.replace'd over the file, DESTROYING a possibly
    recoverable corpus with only this run's handful of fresh samples. That contradicts the
    project's "never clobber the dataset every other script reads" invariant.

    - Missing file or empty/whitespace file -> fresh start ([]).
    - Non-empty file that does not parse -> corruption: refuse to continue (sys.exit), leaving the
      file untouched so it can be inspected/repaired rather than overwritten.
    - Unknown-newer schema_version -> sys.exit (same fail-closed posture; LOUD-REJECT via
      the SSOT raises ValueError; surfaced to operator instead of silent mis-read).
    """
    try:
        return load_verified_dataset(path, missing_ok=True, empty_ok=True)
    except (UnicodeError, ValueError) as exc:
        sys.exit(
            f"ERROR: existing dataset {path!r} was rejected by the verified-"
            f"dataset SSOT ({exc}). Refusing to start: continuing would "
            "atomically overwrite a potentially recoverable verified corpus. "
            "Inspect/repair the file (or move it aside) and re-run."
        )


def sample_function_names(sample):
    """Best-effort function names from a verified sample's code block."""
    quad = sample.get("quadruplet", sample) if isinstance(sample, dict) else {}
    code = quad.get("code", "") if isinstance(quad, dict) else ""
    if not isinstance(code, str):
        return []
    control_words = {"if", "for", "while", "switch"}
    names = []
    for match in re.finditer(r"\b([A-Za-z_]\w*)\s*\([^;{}]*\)\s*\{", code):
        name = match.group(1)
        if name not in control_words:
            names.append(name)
    return names


def build_avoid_examples_by_topic(samples, limit=8):
    """Recent function names per topic for generator diversity hints."""
    by_topic = collections.defaultdict(list)
    seen = collections.defaultdict(set)
    for sample in samples:
        quad = sample.get("quadruplet", sample) if isinstance(sample, dict) else {}
        topic = quad.get("topic") if isinstance(quad, dict) else None
        if not isinstance(topic, str):
            continue
        for name in sample_function_names(sample):
            if name in seen[topic]:
                continue
            seen[topic].add(name)
            by_topic[topic].append(name)
    return {
        topic: names[-limit:]
        for topic, names in by_topic.items()
        if names
    }


def sample_topic(item):
    quad = item.get("quadruplet", item) if isinstance(item, dict) else {}
    if isinstance(quad, dict) and isinstance(quad.get("topic"), str):
        return quad["topic"]
    return None


def cap_and_filter_unique_samples(
    samples,
    seen_fingerprints,
    topic_counts=None,
    target_per_topic=0,
):
    """Apply the topic cap before mutating the global duplicate set."""
    capped = []
    over_quota = 0
    if topic_counts is not None and target_per_topic:
        counts = collections.Counter(topic_counts)
        for sample in samples:
            topic = sample_topic(sample)
            if topic is None or counts[topic] < target_per_topic:
                capped.append(sample)
                if topic is not None:
                    counts[topic] += 1
            else:
                over_quota += 1
    else:
        capped = list(samples)

    unique, duplicate_count = filter_unique_samples(capped, seen_fingerprints)
    return unique, duplicate_count, over_quota


def format_orchestrator_telemetry(orchestrator):
    """Return telemetry text when the orchestrator exposes tri-phase counters."""
    formatter = getattr(orchestrator, "format_tier_telemetry", None)
    if not callable(formatter):
        return None
    return formatter()


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Strict C Synthetic Weights Pipeline")
    parser.add_argument("--target", type=int, default=10, help="Target number of verified samples")
    parser.add_argument("--concurrency", type=int, default=5, help="Concurrency limit")
    parser.add_argument("--api-key", type=str, help="API Key (or set OPENAI_API_KEY env)")
    # Tri-phase decoupling: the strict-C validator is the FREE deterministic oracle (GCC +
    # the regex citation gate) -- there is no LLM validator to route, so only the generator
    # tier is configurable here. The generator (TeacherModel) handles synthesis AND
    # self-correction; point --generator-base-url at the heavy prompt-API instance.
    parser.add_argument("--generator-base-url", type=str, default=None,
                        help="Prompt-API instance for the heavy generator (synthesis + correction). Defaults to --base-url.")
    parser.add_argument("--generator-model", type=str, default="gpt-4o",
                        help="Label for the generator tier (telemetry only; actual model = the targeted instance's responder)")
    parser.add_argument("--output", type=str, default="strict_c_pipeline/data/verified/dataset.json", help="Output file path")
    parser.add_argument("--target-per-topic", type=int, default=0,
                        help="If >0, fill coverage gaps: weight selection toward topics with fewer "
                             "than N verified samples instead of uniform random.")
    parser.add_argument("--topic-filter", type=str, default=None,
                        help="Case-insensitive regex; only matching topics are eligible for this run.")
    parser.add_argument("--no-retrieval", action="store_true",
                        help="Disable catalog retrieval/RAG context injection for compact local-teacher prompts.")
    parser.add_argument("--max-empty-batches", type=int, default=5,
                        help="Abort after this many consecutive batches that verify zero samples "
                             "(guards against an API outage or impossible target spinning forever).")
    parser.add_argument("--grounded", action="store_true",
                        help="Inject cached per-category grounding briefs into generation "
                             "(run run_research.py first to build the cache).")
    parser.add_argument("--batch-correct", action="store_true",
                        help="Run batch correction at the end of generation.")
    parser.add_argument("--min-batch-size", type=int, default=10,
                        help="Minimum number of failures in a category to trigger a batch correction pass.")
    parser.add_argument("--base-url", type=str, default="http://192.0.2.4:3000", help="API base URL")
    parser.add_argument("--reasoning-effort", type=str, default=None, choices=["low", "medium", "high"],
                        help="Reasoning-model effort cap (e.g. gpt-oss): 'low' stops the .reasoning channel "
                             "from exhausting the token budget before .content (gen-20: 10/20 empty-content).")
    parser.add_argument("--max-tokens", type=int, default=16384,
                        help="Per-teacher output cap. 16384 for gpt-oss (verbose reasoning); pass <=4096 for "
                             "a 12B on a memory-tight box (Mellum MLX OOM-crashes at 16k).")
    parser.add_argument("--samples-per-call", type=int, default=1,
                        help="For local /v1 generation, ask one completion to emit this many delimited "
                             "JSON samples and admit all verified candidates. Default 1 preserves the "
                             "single-sample path.")
    parser.add_argument("--teacher-profile", type=str, default="auto",
                        choices=["auto", "compact", "standard"],
                        help="Strict-C teacher prompt profile. auto uses the compact Mellum prompt only "
                             "for low-budget /v1 teachers; standard forces the full strict-C prompt over "
                             "the selected transport; compact forces the local /v1 completions prompt.")
    return parser.parse_args(argv)


async def _main_locked(args, api_key, generator_url):
    """Run the complete destination read/generate/write transaction.

    Caller must hold ``verified_dataset_transaction_lock(args.output)``.  Keeping
    the lock boundary outside this coroutine makes the post-generation batch
    correction handoff explicit: the parent releases its lock before the child
    correction process acquires the same destination lock for its own
    read/modify/write transaction.
    """

    print(f"Starting Strict C Synthetic Weights Pipeline (Target: {args.target}, Concurrency: {args.concurrency})...")
    print(f"Generator tier: {args.generator_model} @ {generator_url}  (validator: free GCC oracle + citation gate)")

    teacher = TeacherModel(api_key=api_key, model_name=args.generator_model, base_url=generator_url,
                           max_tokens=args.max_tokens, reasoning_effort=args.reasoning_effort,
                           samples_per_call=args.samples_per_call,
                           teacher_profile=args.teacher_profile)
    verifier = VerificationEngine(container_mode=True)  # sandbox untrusted LLM-generated C (RCE-safe)
    grounding_lookup = None
    if args.grounded:
        from src.generation.research import grounding_for_topic
        grounding_lookup = grounding_for_topic
        print("Grounded generation: injecting cached per-category briefs.")
    retrieval_engine = None
    if not args.no_retrieval:
        from src.generation.retrieval import RetrievalEngine

        # Initialize Retrieval Engine with Savant reference catalogs.
        retrieval_engine = RetrievalEngine(catalog_paths=[
            "docs/reference/catalog/C_REFS.md",
            "docs/reference/catalog/ENGLISH_REFS.md"
        ])

    from src.verification.triage import FailureQueue
    failure_queue = FailureQueue()

    orchestrator = PipelineOrchestrator(
        teacher, verifier, concurrency_limit=args.concurrency,
        grounding_lookup=grounding_lookup,
        retrieval_engine=retrieval_engine
    )
    orchestrator.failure_queue = failure_queue
    
    all_topics = get_all_topics()
    if args.topic_filter:
        topic_re = re.compile(args.topic_filter, re.IGNORECASE)
        all_topics = [topic for topic in all_topics if topic_re.search(topic)]
        if not all_topics:
            print(f"No topics matched --topic-filter={args.topic_filter!r}; exiting.")
            return False
        print(f"Topic filter: {len(all_topics)} eligible topic(s) matched {args.topic_filter!r}.")
    # Coverage-aware selection: target topics that still lack samples rather than
    # re-rolling already-covered ones uniformly at random.
    coverage_tools = None
    if args.target_per_topic > 0:
        from src.generation.coverage import topic_counts, topics_needing_samples, verified_dataset_paths
        coverage_tools = (topic_counts, topics_needing_samples, verified_dataset_paths)
        eligible_count = len(set(all_topics))
        # base_only (audit LOW#4): coverage counts fresh BASE samples only, not derived worker corpora.
        counts = topic_counts(verified_dataset_paths(os.path.dirname(args.output) or ".", base_only=True))
        pool = topics_needing_samples(counts, all_topics, args.target_per_topic)
        if pool:
            print(f"Coverage-targeted: {len(set(pool))} topic(s) below {args.target_per_topic} "
                  f"sample(s) (of {eligible_count} eligible).")
        else:
            print(f"All topics already have >= {args.target_per_topic} sample(s); using full tree.")

    verified_samples = []

    # Load existing if exists (fails closed on a corrupt non-empty file rather than overwriting it).
    seen_fingerprints = set()
    verified_samples = load_existing_dataset(args.output)
    if verified_samples:
        print(f"Loaded {len(verified_samples)} existing samples.")
    verified_samples, existing_duplicate_count = filter_unique_samples(
        verified_samples, seen_fingerprints)
    if existing_duplicate_count:
        print(f"Compacted existing dataset: discarded {existing_duplicate_count} exact duplicate(s).")
        write_verified_samples(args.output, verified_samples)
    orchestrator.avoid_examples_by_topic = build_avoid_examples_by_topic(
        verified_samples)

    topic_count_state = collections.Counter()
    if coverage_tools:
        topic_counts, _, verified_dataset_paths = coverage_tools
        output_path = os.path.abspath(args.output)
        verified_dir = os.path.dirname(args.output) or "."
        # base_only (audit LOW#4): count only fresh BASE datasets, not derived worker corpora
        # (evolved/mutated/induced/STaR/gold) -- else a topic with 0 base samples but present in a
        # worker dataset reads as covered and its real base gap is never filled. This disk scan is
        # intentionally one-shot; the batch loop updates topic_count_state incrementally.
        other_paths = [
            path for path in verified_dataset_paths(verified_dir, base_only=True)
            if os.path.abspath(path) != output_path
        ]
        topic_count_state.update(topic_counts(other_paths))
    for item in verified_samples:
        topic = sample_topic(item)
        if topic is not None:
            topic_count_state[topic] += 1

    def current_topic_counts():
        return collections.Counter(topic_count_state)

    def record_topic_counts(samples):
        for item in samples:
            quad = item.get("quadruplet", item) if isinstance(item, dict) else {}
            topic = quad.get("topic") if isinstance(quad, dict) else None
            if isinstance(topic, str):
                topic_count_state[topic] += 1

    consecutive_empty = 0
    while len(verified_samples) < args.target:
        needed = args.target - len(verified_samples)
        print(f"Attempting to generate {needed} more samples (Total: {len(verified_samples)}/{args.target})...")
        
        # Process in batches to avoid overwhelming memory/API if 'needed' is huge
        batch_size = min(max(needed, 1), args.concurrency)
        selection_pool = all_topics
        using_deficit_pool = False
        if coverage_tools:
            _, topics_needing_samples, _ = coverage_tools
            pool = topics_needing_samples(current_topic_counts(), all_topics, args.target_per_topic)
            if pool:
                selection_pool = pool
                using_deficit_pool = True
            else:
                print(f"All eligible topics now have >= {args.target_per_topic} sample(s); using full tree.")
        if len(selection_pool) >= batch_size:
            batch = random.sample(selection_pool, k=batch_size)
        elif using_deficit_pool:
            # LOW#8: the deficit pool already repeats each topic by its remaining deficit; sample it
            # WITHOUT replacement so a topic is never picked beyond its deficit within one batch
            # (random.choices would overshoot --target-per-topic). The rest fills across later batches.
            batch = random.sample(selection_pool, k=len(selection_pool))
        else:
            batch = random.choices(selection_pool, k=batch_size)
        
        results = await orchestrator.run_pipeline(batch)
        
        raw_new_verified = [r for r in results if r.get("verification", {}).get("success")]
        failed_count = len(results) - len(raw_new_verified)

        # codex sample-gen audit (MED): with samples_per_call>1, one selected deficit topic can return
        # SEVERAL admitted samples; without a per-topic cap they'd all be kept, overshooting
        # --target-per-topic for that topic while consuming the global target and starving other deficit
        # topics. Cap each topic's contribution to its remaining deficit; over-quota admits are dropped and
        # re-harvested for their own topic on a later batch.
        new_verified, duplicate_count, over_quota_count = cap_and_filter_unique_samples(
            raw_new_verified,
            seen_fingerprints,
            current_topic_counts() if coverage_tools and args.target_per_topic else None,
            args.target_per_topic if coverage_tools else 0,
        )
        if over_quota_count:
            print(f"  per-topic cap: deferred {over_quota_count} over-quota admit(s) "
                  f"(topic already at --target-per-topic={args.target_per_topic}).")

        # ``target`` is the minimum requested corpus size, not permission to
        # throw away already-admitted work.  A multi-sample teacher can return
        # several unique verified siblings in the terminal batch; retain all
        # of them (a bounded samples_per_call overshoot) after paying the full
        # oracle cost instead of consuming their fingerprints then slicing
        # them out of the persisted corpus.
        accepted_new = new_verified
        verified_samples.extend(accepted_new)
        record_topic_counts(accepted_new)
        if accepted_new:
            orchestrator.avoid_examples_by_topic = build_avoid_examples_by_topic(
                verified_samples)

        print(f"Batch complete. Verified {len(accepted_new)} samples, {failed_count} failures, "
              f"{duplicate_count} duplicate(s) discarded.")
        telemetry = format_orchestrator_telemetry(orchestrator)
        if telemetry:
            print(telemetry)

        if failed_count > 0:
            for r in results:
                if not r.get("verification", {}).get("success"):
                    errors = r.get("verification", {}).get("errors", [])
                    err_msg = errors[0][:100] if errors else "Unknown error"
                    topic = r.get("quadruplet", {}).get("topic", "Unknown") if r.get("quadruplet") else "Unknown"
                    print(f"  - Failure for {topic}: {err_msg}...")

        # Outage / impossible-target guard: stop if we keep verifying nothing.
        consecutive_empty = 0 if new_verified else consecutive_empty + 1
        if consecutive_empty >= args.max_empty_batches:
            print(f"Aborting: {consecutive_empty} consecutive batches verified 0 samples "
                  f"(likely API outage or unreachable target). Saved {len(verified_samples)}.")
            sys.exit(1)

        # Incremental save -- atomic so a crash mid-write can't corrupt the dataset every
        # other script reads.
        write_verified_samples(args.output, verified_samples)

    print(f"Pipeline complete. {len(verified_samples)} samples verified and saved to {args.output}.")
    telemetry = format_orchestrator_telemetry(orchestrator)
    if telemetry:
        print("Final " + telemetry)

    return True


def _run_batch_correction(args, generator_url, api_key):
    """Run correction after the generation transaction lock has been released."""
    print("\nStarting batch correction pass...")
    import subprocess
    # Forward the generation run's teacher config so the correction pass runs under the SAME regime
    # (pylon review #2, sp's relay-gap catch: 4e08796 made batch_correct ACCEPT these, but this
    # invocation dropped them -> --batch-correct silently ran on batch_correct's defaults).
    cmd = [
        sys.executable, "strict_c_pipeline/batch_correct.py",
        "--min-batch", str(args.min_batch_size),
        "--generator-model", args.generator_model,
        "--base-url", generator_url,
        "--max-tokens", str(args.max_tokens),
        "--teacher-profile", args.teacher_profile,
        "--output", args.output,
    ]
    if args.reasoning_effort is not None:   # argparse choices reject "None"; omit to use the default
        cmd += ["--reasoning-effort", args.reasoning_effort]
    # Surface a batch-correction failure instead of letting the main run report success while the
    # correction pass silently errored (sys.executable, not bare "python", which isn't always on PATH).
    child_env = os.environ.copy()
    child_env["OPENAI_API_KEY"] = api_key
    cp = subprocess.run(cmd, env=child_env)
    if cp.returncode != 0:
        print(f"WARNING: batch correction pass exited with status {cp.returncode}; the dataset at "
              f"{args.output} reflects the main generation run only.", file=sys.stderr)
    return cp.returncode


async def main(argv=None):
    args = _parse_args(argv)
    api_key = args.api_key or os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("Error: API Key is required via --api-key or OPENAI_API_KEY environment variable.")
        sys.exit(1)

    generator_url = args.generator_base_url or args.base_url
    with verified_dataset_transaction_lock(args.output):
        generation_completed = await _main_locked(args, api_key, generator_url)

    # Never launch the correction subprocess while holding the destination
    # lock: batch_correct owns an independent transaction on this same file.
    if args.batch_correct and generation_completed:
        correction_status = _run_batch_correction(args, generator_url, api_key)
        if correction_status != 0:
            raise SystemExit(correction_status)


if __name__ == "__main__":
    asyncio.run(main())
