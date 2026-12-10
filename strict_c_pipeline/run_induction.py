import asyncio
import json
import os
import random
import sys
from dotenv import load_dotenv
from src.generation.teacher import TeacherModel
from src.generation.induction import Case2CodeGenerator
from src.generation.topic_tree import get_all_topics
from src.verification.engine import VerificationEngine, admit_c_quad
from src.verification.spec_markers import carry_spec_markers
from main import load_existing_dataset, filter_unique_samples   # corpus-loss guard (codex): load-and-merge

# M7 SSOT writer migration (sp T00:39Z): pre-migration the comment FALSELY
# claimed atomic-match with main.write_verified_samples / run_mutation /
# evolve_dataset, but used raw json.dump producing a bare array. The
# atomicity claim was right; the SHAPE was wrong (those writers emit v2
# wrapper post-Phase-1d). Migrating to SSOT writer + removing the misleading
# comment so future maintainer can't trust the false comment-vs-code drift.
_STRICT_C_DIR = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS_DIR = os.path.join(os.path.dirname(_STRICT_C_DIR), "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)
from verified_dataset_io import write_verified_dataset_atomic  # noqa: E402

load_dotenv()

async def main():
    print("Starting C Inductive Generation (Case2Code)...")
    
    api_key = os.getenv("OPENAI_API_KEY")
    teacher = TeacherModel(api_key=api_key, max_tokens=int(os.getenv("TEACHER_MAX_TOKENS", "4096")))
    induction_gen = Case2CodeGenerator(teacher)
    # Self-gen loop (objective point-fit pressure): the teacher's I/O testbench asserts 3-5 distinct
    # cases (multi-point by construction), so require_distinct_outputs is cheap here AND blocks a
    # return-K impl that fits a single point. See admit_c_quad's non-iterating-source assumption.
    verifier = VerificationEngine(container_mode=True, require_distinct_outputs=True)  # sandbox untrusted LLM-generated C (RCE-safe)
    
    topics = get_all_topics()
    target_count = min(50, len(topics)) # Cap to available topics
    
    verified_results = []
    
    # Process a few topics
    selected_topics = random.sample(topics, target_count)
    
    async def process_topic(topic):
        try:
            print(f"  - Inducing for topic: {topic}")
            quad = await induction_gen.generate_inductive_sample(topic)
            # Full admission gate (oracle AND reasoning) -- induction previously wrote to
            # data/verified/ on compiler success alone, skipping the reasoning/citation gate
            # every other path applies. admit_c_quad makes the gate impossible to bypass.
            # codex sample-gen audit (LOW): the induction prompt (induction.py) MANDATES standard
            # citations in every reasoning trace, but admission defaulted require_citation=False, so a
            # long-but-uncited reasoning was admitted in violation of the generator's own contract.
            # Enforce it here like the orchestrator path.
            res = await asyncio.get_event_loop().run_in_executor(
                None, admit_c_quad, verifier, quad, True   # require_citation=True
            )
            if res["admitted"]:
                # H6 seam-fix: carry spec_evidence + spec_judge_verdict so the audit trail reaches the JSONL.
                return {"quadruplet": quad,
                        "verification": carry_spec_markers(res["verification"], res)}
            return None
        except Exception as e:
            print(f"    ! Induction error for {topic}: {e}")
            return None

    # Limit concurrency for expensive induction
    semaphore = asyncio.Semaphore(5)
    async def limited_process(t):
        async with semaphore:
            return await process_topic(t)

    tasks = [limited_process(t) for t in selected_topics]
    results = await asyncio.gather(*tasks)
    
    verified_results = [r for r in results if r is not None]
    
    print(f"Successfully induced {len(verified_results)} samples.")
    
    output_path = "strict_c_pipeline/data/verified/inductive_dataset.json"
    # Corpus-loss guard (codex audit HIGH #5, 2026-07-02): per-topic induction swallows its
    # own exceptions, so a fully-failed run yields an EMPTY verified_results — an unconditional
    # atomic write would then replace a good inductive_dataset.json with []. Refuse to overwrite
    # existing data with nothing (non-zero exit for CI/cron), mirroring star_loop's guard.
    # codex sample-gen audit (MED, high-effort rerun): reject an empty run BEFORE any write regardless of
    # whether the output already exists — a fresh 0-sample run must not create a "successful" empty
    # inductive_dataset.json that downstream automation mistakes for a valid artifact.
    if not verified_results:
        _preserved = " Prior data preserved." if os.path.exists(output_path) else ""
        print(f"REFUSING to write {output_path}: this run induced 0 samples (all topics "
              f"failed/errored).{_preserved}")
        sys.exit(1)
    # codex sample-gen audit (MED, 2026-07-02): the empty-guard above only covered 0-sample runs. A run
    # that induced 1 (or a few) samples still atomically REPLACED an existing inductive_dataset.json with
    # just this run's handful -> silent loss of a larger prior corpus. Load-and-append with exact-dedup
    # (the evolve/star twin discipline) so the write is the UNION and never shrinks below existing.
    existing = load_existing_dataset(output_path)
    seen_fingerprints = set()
    merged, _ = filter_unique_samples(existing, seen_fingerprints)
    new_unique, dropped_dupes = filter_unique_samples(verified_results, seen_fingerprints)
    combined = merged + new_unique
    if existing:
        print(f"  merged {len(new_unique)} new sample(s) onto {len(existing)} existing "
              f"({dropped_dupes} duplicate(s) dropped); total {len(combined)}.")
    # Per M7 SSOT writer migration: write via SSOT (v2 wrapper); GENUINELY
    # matches main.write_verified_samples / run_mutation / evolve_dataset's
    # post-cad125f atomic-AND-v2-wrapper shape.
    write_verified_dataset_atomic(output_path, combined)

if __name__ == "__main__":
    asyncio.run(main())
