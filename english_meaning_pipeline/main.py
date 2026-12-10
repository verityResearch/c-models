import asyncio
import collections
import json
import os
import argparse
import random
import sys
from dotenv import load_dotenv
from src.generation.topic_tree import get_all_topics
from src.generation.teacher import TeacherModel
from src.verification.engine import (
    VerificationEngine,
    resolve_reasoning_field,
    thought_to_text,
)
from src.generation.orchestrator import PipelineOrchestrator
from src.config import (
    EnglishEndpointConfigError,
    normalize_prompt_endpoint,
    resolve_prompt_base_url,
)

# Phase-1d centralization (codex F2 HIGH): migrate verified-dataset IO to the
# shared SSOT at scripts/verified_dataset_io.py so the schema contract can't
# drift across tools.
_ENGLISH_DIR = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS_DIR = os.path.join(os.path.dirname(_ENGLISH_DIR), "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)
from verified_dataset_io import (  # noqa: E402
    load_verified_dataset, write_verified_dataset_atomic,
    _strict_json_loads,
)
from generate_english_candidates import candidate_fingerprint  # noqa: E402

# Load .env file
load_dotenv()


def load_judge_descriptor(path: str | os.PathLike[str] | None) -> dict | None:
    """Load explicit authority configuration; never synthesize trust roots."""
    if path is None:
        return None
    with open(path, encoding="utf-8") as source:
        descriptor = _strict_json_loads(source.read(), str(path))
    if not isinstance(descriptor, dict):
        raise ValueError("English judge descriptor must be a JSON object")
    return descriptor


def _normalize_url(url):
    """Compatibility wrapper around the shared endpoint-identity guard."""
    return normalize_prompt_endpoint(url)


def independence_warning(generator_url, validator_url):
    """Return a self-grading SOUNDNESS warning when the English judge shares the generator's endpoint,
    else None. The model TIER is chosen by endpoint (the `*-model` flags are telemetry only, see the
    arg help), so a shared URL means the SAME underlying model both drafts AND judges -- self-grading.
    The English "verified" gate's HIGH-3 independence invariant only holds when the judge is a DIFFERENT
    model from the author. We WARN rather than fail-closed: a single-instance local-teacher run is an
    intentional dev configuration, but the operator must know "verified" is weaker then. (Pass-1 #03;
    parallels the spec_evidence H2 judge-URL-independence guard.) Production hardening option: a
    deployment that wants the invariant ENFORCED rather than advised can promote this to fail-closed
    (sys.exit on a shared normalized endpoint) behind an env opt-in. Endpoints are compared after
    normalization (codex F4) so trailing-slash/host-case aliases of the same instance are caught."""
    generator_key = _normalize_url(generator_url)
    validator_key = _normalize_url(validator_url)
    if generator_key is None or validator_key is None:
        return (
            "self-grading independence is unproven: generation or validation "
            "endpoint identity is malformed or ambiguous -- HIGH-3 requires "
            "two provably distinct model endpoints."
        )
    if generator_key == validator_key:
        return ("self-grading: generation and validation share endpoint "
                f"{generator_url} -- the judge is the SAME model that drafted the sample, which weakens "
                "the independence the English 'verified' gate relies on (HIGH-3). Point "
                "--validator-base-url at a DIFFERENT instance to decouple.")
    return None


def format_orchestrator_telemetry(orchestrator):
    """Return telemetry text when the orchestrator exposes tri-phase counters."""
    formatter = getattr(orchestrator, "format_tier_telemetry", None)
    if not callable(formatter):
        return None
    return formatter()


def load_existing_dataset(path):
    """Load an existing verified dataset, failing CLOSED on corruption.

    Migrated to the shared verified_dataset_io SSOT per codex F1 HIGH (T00:08Z):
    English main was reading raw json.loads(content) directly — a v2 wrapper
    written by this file's write_verified_dataset_atomic would be read back
    as a dict on the next run + verified_samples.extend(dict) would crash.
    load_verified_dataset accepts BOTH the legacy bare array and v2
    {schema_version, samples} wrapper, while rejecting unknown-newer,
    duplicate-key, and non-finite JSON before any resume state is exposed.

    Preserved behaviors (mirrors the migrated strict_c_pipeline load):
    - missing or empty file → fresh start ([]); write path is atomic (the SSOT's
      tmp + os.replace), but a fresh-start corpus must initialize to []
    - non-empty unparseable JSON → refuse (sys.exit); inspectable, not overwritten
    - schema rejection (unknown-newer / malformed) → refuse (sys.exit); same
      fail-closed posture as JSONDecodeError handling (surfaced to operator,
      not silently mis-read)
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


def _english_fingerprint(item):
    """Stable exact-match key for a verified English sample (codex sample-gen audit).

    Keys through the shared candidate fingerprint over instruction, thought,
    and response. The payload may live under an outer ``sample`` wrapper (the
    orchestrator result shape) or at the top level. Returns None when any
    training-relevant field is missing, so malformed rows never collapse
    together.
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
    """Return exact-unique samples + the count discarded (mirrors strict_c's filter_unique_samples)."""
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
    parser = argparse.ArgumentParser(description="English Meaning Synthetic Weights Pipeline")
    parser.add_argument("--target", type=int, default=10, help="Target number of verified samples")
    parser.add_argument("--concurrency", type=int, default=5, help="Concurrency limit")
    parser.add_argument("--api-key", type=str, help="API Key (or set OPENAI_API_KEY env)")
    parser.add_argument("--output", type=str, default="english_meaning_pipeline/data/verified/dataset.json", help="Output file path")
    parser.add_argument("--base-url", type=str, default=None,
                        help="Default prompt-API base URL (or ENGLISH_BASE_URL; used when a per-tier URL is not set)")
    # Tri-phase decoupling: the model TIER is chosen by WHICH prompt-API instance a client
    # targets -- each instance runs a fixed responder. The API owns responder selection and
    # rejects unknown request fields, so there is no per-request model field. Point the
    # validator (semantic + adversarial judge) at a lighter/cheaper instance; the generator
    # (synthesis AND self-correction) at the heavy one. The *-model flags are telemetry labels.
    parser.add_argument("--generator-base-url", type=str, default=None,
                        help="Prompt-API instance for the heavy generator (synthesis + correction). Defaults to --base-url.")
    parser.add_argument("--validator-base-url", type=str, default=None,
                        help="Prompt-API instance for the light validator (LLM judge + adversarial). Defaults to --base-url.")
    # Per sp T02:58Z 17th-pass HIGH #2: HIGH-3 design requires the <thought>-judge
    # NOT be the thought's own author (the validator instance also runs the
    # semantic judge → same-instance reasoning judge = self-grading risk). The
    # CLI flag + pass-through close the deployment-time gap where the
    # architectural protection in VerificationEngine.thought_judge_url EXISTED
    # but main.py wasn't passing it (defaulted to validator_url → same instance
    # → HIGH-3 violated in production). See independence warning below.
    parser.add_argument("--thought-judge-url", type=str, default=None,
                        help="Prompt-API instance for the <thought>-reasoning judge (HIGH-3 design: "
                             "MUST be distinct from --validator-base-url, since validator runs the "
                             "semantic judge that authored the thought; same instance = self-grading). "
                             "Defaults to --validator-base-url; SET to a third distinct instance for "
                             "HIGH-3 independence protection in production.")
    parser.add_argument("--generator-model", type=str, default="gpt-4o",
                        help="Label for the generator tier (telemetry only; actual model = the targeted instance's responder)")
    parser.add_argument("--validator-model", type=str, default="gpt-4o-mini",
                        help="Label for the validator tier (telemetry only)")
    parser.add_argument("--target-per-topic", type=int, default=0,
                        help="If >0, fill coverage gaps: weight selection toward topics with fewer "
                             "than N verified samples instead of uniform random.")
    parser.add_argument("--judge-descriptor", default=os.getenv("ENGLISH_JUDGE_DESCRIPTOR"),
                        help="Reviewed signed judge descriptor JSON for training-authority rows.")
    args = parser.parse_args()
    judge_descriptor = load_judge_descriptor(args.judge_descriptor)

    api_key = args.api_key or os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("Error: API Key is required via --api-key or OPENAI_API_KEY environment variable.")
        sys.exit(1)

    try:
        base_url = resolve_prompt_base_url(
            args.base_url, role="--base-url / ENGLISH_BASE_URL")
    except EnglishEndpointConfigError as exc:
        print(f"Error: {exc}")
        sys.exit(1)
    generator_url = (
        args.generator_base_url
        or os.getenv("ENGLISH_GENERATOR_BASE_URL")
        or base_url
    )
    validator_url = (
        args.validator_base_url
        or os.getenv("ENGLISH_VALIDATOR_BASE_URL")
        or base_url
    )
    # Per sp T02:58Z 17th-pass HIGH #2: thought_judge_url defaults to
    # validator_url if unset; warn loud at startup if they collapse (HIGH-3
    # independence VIOLATED). Operators must set --thought-judge-url to a
    # distinct instance for the reasoning-judge to not be self-grading.
    thought_judge_url = (
        args.thought_judge_url
        or os.getenv("ENGLISH_THOUGHT_JUDGE_BASE_URL")
        or validator_url
    )

    print(f"Starting English Meaning Pipeline (Target: {args.target}, Concurrency: {args.concurrency})...")
    print(f"Generator tier: {args.generator_model} @ {generator_url}")
    print(f"Validator tier: {args.validator_model} @ {validator_url}")
    print(f"Thought-judge tier: {thought_judge_url}")
    indep = independence_warning(generator_url, validator_url)
    if indep:
        print("  WARNING: " + indep)
    # Sp T02:58Z 17th-pass HIGH #2: surface HIGH-3 violation if thought-judge
    # endpoint collapses to validator endpoint (same instance grades + authors
    # the thought → self-grading risk). The architectural support in
    # VerificationEngine.thought_judge_url existed; the CLI now exposes it +
    # loudly flags the default-equality case.
    # Per codex T10:15Z (lead-relay): the c824d0a closure was PARTIAL — raw
    # string equality is bypassed by URL aliases ('http://LOCALHOST:3000/' vs
    # 'localhost:3000' compare unequal but resolve to the same endpoint).
    # Use _normalize_url for the same endpoint-equality semantics as
    # independence_warning at line 57. Closes the alias-bypass surface.
    if _normalize_url(thought_judge_url) == _normalize_url(validator_url):
        print("  WARNING: thought_judge_url ~= validator_url (normalized) — HIGH-3 INDEPENDENCE VIOLATED "
              "in this run (the <thought>-judge is running on the SAME instance as the semantic judge). "
              "Set --thought-judge-url to a third "
              "distinct instance (separate from --base-url + --validator-base-url) for HIGH-3 protection.")
    # Audit H3 (fable5 full-audit 2026-07-02): the thought's AUTHOR is the GENERATOR endpoint
    # (generator.generate_sample writes sample['thought']), so judge == generator is the exact
    # self-grading case — yet only judge == validator was flagged. Compare against the author too.
    # codex sample-gen audit (HIGH, 2026-07-02): judge == generator is not a warning, it is the ACTUAL
    # self-grading case — the generator AUTHORS sample['thought'] and would then certify its own reasoning,
    # so self-rationalized samples enter the verified corpus. FAIL CLOSED here (was warn-only). The default
    # collapses all three URLs to --base-url, so a real generation run must either point --thought-judge-url
    # at a distinct instance or explicitly opt into self-grading via ENGLISH_ALLOW_SELF_GRADING=1 (dev/smoke
    # only). judge == validator stays a warning above (the judge is not the thought's author there).
    if _normalize_url(thought_judge_url) == _normalize_url(generator_url):
        allow_self_grade = os.getenv("ENGLISH_ALLOW_SELF_GRADING", "").strip().lower() in {"1", "true", "yes", "on"}
        msg = ("thought_judge_url ~= generator_url (normalized) — HIGH-3 INDEPENDENCE VIOLATED: the "
               "<thought>-judge runs on the SAME instance as the GENERATOR that authors the thought "
               "(self-grading). Set --thought-judge-url to an instance distinct from --generator-base-url.")
        if not allow_self_grade:
            sys.exit(
                "ERROR: " + msg + " Refusing to produce 'verified' English data that a self-authored judge "
                "certified. Set ENGLISH_ALLOW_SELF_GRADING=1 to override for dev/smoke runs only.")
        print("  WARNING (ENGLISH_ALLOW_SELF_GRADING override active): " + msg)

    # Generator (heavy): drafting + self-correction retries. Validator (light): the LLM
    # semantic judge and adversarial critique inside VerificationEngine.
    teacher = TeacherModel(api_key=api_key, model_name=args.generator_model, base_url=generator_url)
    # adversarial_mode=True so base "verified" English actually matches the advertised
    # gold-tier gate (semantic judge AND adversarial critique). It defaulted False, so the
    # adversarial layer the comments promise was silently skipped on the base pipeline.
    # thought_judge_url passes through per sp T02:58Z 17th-pass HIGH #2 (HIGH-3 protection).
    verifier = VerificationEngine(api_key=api_key, model_name=args.validator_model,
                                  base_url=validator_url, adversarial_mode=True,
                                  thought_judge_url=thought_judge_url,
                                  generator_url=generator_url,
                                  require_thought=True,
                                  judge_temperature=0.0 if judge_descriptor is not None else 0.2)
    from src.generation.retrieval import RetrievalEngine

    # Initialize Retrieval Engine with Savant reference catalogs
    retrieval_engine = RetrievalEngine(catalog_paths=[
        "docs/reference/catalog/C_REFS.md",
        "docs/reference/catalog/ENGLISH_REFS.md"
    ])

    orchestrator = PipelineOrchestrator(
        teacher, verifier, 
        concurrency_limit=args.concurrency,
        retrieval_engine=retrieval_engine,
        judge_descriptor=judge_descriptor,
    )
    
    all_topics = get_all_topics()
    coverage_tools = None
    if args.target_per_topic > 0:
        from src.generation.coverage import (
            topic_counts, topics_needing_samples, verified_dataset_paths)
        coverage_tools = (topic_counts, topics_needing_samples, verified_dataset_paths)
        eligible_count = len(set(all_topics))
        counts = topic_counts(verified_dataset_paths(os.path.dirname(args.output) or "."))
        pool = topics_needing_samples(counts, all_topics, args.target_per_topic)
        if pool:
            print(f"Coverage-targeted: {len(set(pool))} topic(s) below {args.target_per_topic} "
                  f"sample(s) (of {eligible_count} eligible).")
        else:
            print(f"All topics already have >= {args.target_per_topic} sample(s); using full tree.")
    # Fail closed on a corrupt non-empty corpus rather than swallowing + overwriting it (F4).
    verified_samples = load_existing_dataset(args.output)
    if verified_samples:
        print(f"Loaded {len(verified_samples)} existing samples.")
    # codex sample-gen audit (MED, high-effort rerun): base English generation had NO duplicate filtering,
    # so a repeated instruction/response could be admitted repeatedly — inflating coverage counts and
    # overweighting duplicate SFT targets. Seed a fingerprint set from the existing corpus (compacting any
    # dupes already present) and filter each batch before extending, mirroring the strict_c / evolve paths.
    seen_fingerprints = set()
    verified_samples, _seeded_dupes = _dedupe_english(verified_samples, seen_fingerprints)
    if _seeded_dupes:
        print(f"Compacted {_seeded_dupes} duplicate(s) already present in the corpus.")

    def current_topic_counts():
        counts = collections.Counter()
        if coverage_tools:
            topic_counts, _, verified_dataset_paths = coverage_tools
            output_path = os.path.abspath(args.output)
            verified_dir = os.path.dirname(args.output) or "."
            other_paths = [
                path for path in verified_dataset_paths(verified_dir)
                if os.path.abspath(path) != output_path
            ]
            counts.update(topic_counts(other_paths))
        for item in verified_samples:
            sample = item.get("sample", item) if isinstance(item, dict) else {}
            if isinstance(sample, dict) and isinstance(sample.get("topic"), str):
                counts[sample["topic"]] += 1
        return counts

    # Bound quota burn on a persistently-rejecting validator or a degraded prompt API: without a
    # guard the loop spins forever (every batch yields 0 and re-issues its own backoff retries),
    # never terminating and giving the operator no signal beyond repeated progress prints. Abort
    # with a non-zero exit after a run of fully-zero-yield batches.
    max_zero_yield_batches = 5
    consecutive_zero = 0
    batches_attempted = 0

    while len(verified_samples) < args.target:
        needed = args.target - len(verified_samples)

        print(f"Attempting to generate {needed} more samples (Total: {len(verified_samples)}/{args.target})...")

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
        # codex sample-gen audit (MED, net-new): the deficit pool already repeats each topic by its
        # remaining deficit; sample it WITHOUT replacement so a topic is never picked beyond its deficit
        # within one batch (random.choices with replacement overshot --target-per-topic). Twin of the
        # strict_c LOW#8 selection fix.
        if len(selection_pool) >= batch_size:
            batch = random.sample(selection_pool, k=batch_size)
        elif using_deficit_pool:
            batch = random.sample(selection_pool, k=len(selection_pool))
        else:
            batch = random.choices(selection_pool, k=batch_size)

        results = await orchestrator.run_pipeline(batch)

        new_verified = [r for r in results if r["verification"]["success"] is True]

        # codex sample-gen audit (MED, net-new): cap each topic's accepted samples at its remaining deficit
        # so a multi-sample batch can't overfill one topic while others stay under target (twin of the
        # strict_c per-topic cap). Topic lives under the result's `sample` wrapper (or top-level fallback).
        if coverage_tools and args.target_per_topic:
            def _topic_of(_r):
                _s = _r.get("sample") if isinstance(_r, dict) else None
                if isinstance(_s, dict) and isinstance(_s.get("topic"), str):
                    return _s["topic"]
                return _r.get("topic") if isinstance(_r, dict) else None
            _counts = current_topic_counts()
            _capped, _over_quota = [], 0
            for _r in new_verified:
                _t = _topic_of(_r)
                if _t is None or _counts[_t] < args.target_per_topic:
                    _capped.append(_r)
                    if _t is not None:
                        _counts[_t] += 1
                else:
                    _over_quota += 1
            if _over_quota:
                print(f"  per-topic cap: deferred {_over_quota} over-quota admit(s) "
                      f"(topic already at --target-per-topic={args.target_per_topic}).")
            new_verified = _capped

        # codex sample-gen audit (MED): exact-dedup this batch against the corpus + prior batches before
        # extending, so a repeated instruction/response can't be counted toward --target multiple times.
        new_verified, _batch_dupes = _dedupe_english(new_verified, seen_fingerprints)

        verified_samples.extend(new_verified[:needed])
        batches_attempted += 1
        consecutive_zero = consecutive_zero + 1 if len(new_verified) == 0 else 0

        _dup_note = f", {_batch_dupes} duplicate(s) dropped" if _batch_dupes else ""
        print(f"Batch complete. Verified {len(new_verified)} samples, "
              f"{len(results) - len([r for r in results if r['verification']['success'] is True])} failures{_dup_note}.")
        telemetry = format_orchestrator_telemetry(orchestrator)
        if telemetry:
            print(telemetry)

        # Phase-1d centralization (codex F2 HIGH): write via shared SSOT —
        # produces v2 {schema_version, samples} wrapper; no longer the
        # bare-array shape that broke downstream consumers post Phase-1d.
        write_verified_dataset_atomic(args.output, verified_samples)

        if consecutive_zero >= max_zero_yield_batches:
            print(f"Aborting: {consecutive_zero} consecutive batches yielded 0 verified samples "
                  f"({batches_attempted} batches attempted, {len(verified_samples)}/{args.target} "
                  f"verified). The validator/adversarial tier or the prompt API may be degraded.",
                  flush=True)
            sys.exit(1)

    print(f"Pipeline complete. {len(verified_samples)} samples verified and saved to {args.output}.")
    telemetry = format_orchestrator_telemetry(orchestrator)
    if telemetry:
        print("Final " + telemetry)

if __name__ == "__main__":
    asyncio.run(main())
