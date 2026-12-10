import asyncio
import importlib.util
import json
import os
import random
import sys
from typing import Any, Mapping
from dotenv import load_dotenv

# This module can be imported after GEM evaluation/student code in one process.
# Both pipelines use ambiguous top-level names (``src`` and ``main``), so bind
# the strict-C roots before importing either. Loading the shared activator by
# file path keeps ``python strict_c_pipeline/star_loop.py`` working when only
# the script directory is initially on sys.path.
_STRICT_C_DIR = os.path.dirname(os.path.abspath(__file__))
_SRC_ROOT_LOADER_PATH = os.path.join(
    os.path.dirname(_STRICT_C_DIR), "gem_pipeline", "src_root_loader.py")
_SRC_ROOT_LOADER_SPEC = importlib.util.spec_from_file_location(
    "star_loop_src_root_loader", _SRC_ROOT_LOADER_PATH)
if (_SRC_ROOT_LOADER_SPEC is None
        or _SRC_ROOT_LOADER_SPEC.loader is None):  # pragma: no cover - import machinery
    raise ImportError(f"could not load src-root activator at {_SRC_ROOT_LOADER_PATH}")
_SRC_ROOT_LOADER = importlib.util.module_from_spec(_SRC_ROOT_LOADER_SPEC)
_SRC_ROOT_LOADER_SPEC.loader.exec_module(_SRC_ROOT_LOADER)
_SRC_ROOT_LOADER.activate_src_root(
    "strict_c_pipeline", extra_module_prefixes=("main",))

from src.generation.student_interface import (
    CheckpointMetadataError,
    StudentGenerator,
    training_state_path,
)
from src.generation.teacher import TeacherModel
from src.verification.engine import VerificationEngine, admit_c_quad, extract_signatures
from src.verification.spec_markers import carry_spec_markers
from src.generation.topic_tree import get_all_topics
from main import load_existing_dataset, filter_unique_samples   # corpus-loss guard (codex HIGH): load-and-merge

# M7 SSOT writer migration (sp T00:39Z): pre-migration the comment FALSELY
# claimed atomic-match with main.write_verified_samples / run_mutation /
# evolve_dataset, but used raw json.dump producing a bare array. SHAPE drift
# from the cited siblings. Migrating to SSOT writer + removing the misleading
# comment so future maintainer can't trust the false comment-vs-code drift.
_SCRIPTS_DIR = os.path.join(os.path.dirname(_STRICT_C_DIR), "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)
from verified_dataset_io import write_verified_dataset_atomic  # noqa: E402

load_dotenv()

def _student_loader_kwargs(
    checkpoint: str,
    *,
    auto_selected_checkpoint: bool,
    student_architecture: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Resolve metadata policy without trusting a checkpoint filename."""
    if student_architecture is not None:
        return dict(student_architecture)
    if auto_selected_checkpoint and not os.path.isfile(
        training_state_path(checkpoint)
    ):
        raise CheckpointMetadataError(
            f"auto-selected STaR checkpoint {checkpoint!r} has no bound "
            "training-state sidecar. Historical combined_english_c_weights "
            "artifacts use an obsolete model/vocabulary format and cannot be "
            "interpreted by filename defaults. Train or migrate a current "
            "checkpoint with bound metadata, or pass checkpoint= plus a "
            "complete verified student_architecture for a current raw model."
        )
    # Explicit checkpoint paths should resolve their bound sidecar. A raw
    # custom checkpoint fails closed unless its caller supplies architecture.
    return {}


async def run_star_iteration(
    iteration: int,
    target_samples: int = 100,
    checkpoint: str | None = None,
    student_architecture: Mapping[str, Any] | None = None,
    tokenizer_path: str = "gem_pipeline/artifacts/tokenizer.think-v1.json",
):
    print(f"\n=== STaR Iteration {iteration} ===")

    api_key = os.getenv("OPENAI_API_KEY")
    # codex sample-gen audit (MED, high-effort rerun): the student checkpoint must track the ITERATION,
    # else `run_star_iteration(2)` rolls out the SAME pre-STaR student as iteration 1 — not recursive
    # self-improvement, and it can keep emitting stale samples while reporting a new-iteration dataset.
    # iteration<=1 seeds from the combined base; iteration>1 requires the PRIOR iteration's weights and
    # FAILS CLOSED if absent (better a loud stop than silently mislabelling a stale-student corpus).
    # A caller may override `checkpoint` explicitly.
    auto_selected_checkpoint = checkpoint is None
    if auto_selected_checkpoint:
        checkpoint = (
            "gem_pipeline/checkpoints/think_v1/combined_english_c_weights.pt"
            if iteration <= 1
            else (
                "gem_pipeline/checkpoints/think_v1/"
                f"star_iter{iteration - 1}_weights.pt"))
    if not os.path.exists(checkpoint):
        print(f"STaR iteration {iteration}: student checkpoint {checkpoint!r} is missing. Refusing to run "
              f"-- generating this iteration from a stale/base student would mislabel the iter-{iteration} "
              f"corpus as self-improvement. Provide the prior-iteration weights (or pass checkpoint=).")
        sys.exit(1)
    student = StudentGenerator(
        checkpoint,
        tokenizer_path=tokenizer_path,
        **_student_loader_kwargs(
            checkpoint,
            auto_selected_checkpoint=auto_selected_checkpoint,
            student_architecture=student_architecture,
        ),
    )
    # TEACHER_MAX_TOKENS honored like every sibling entrypoint (audit MEDIUM): the 4096
    # default starves verbose-reasoning teachers (budget spent in .reasoning, empty .content).
    # Construct only after checkpoint validation so stale local artifacts fail
    # before initializing any external teacher client.
    teacher = TeacherModel(api_key=api_key,
                           max_tokens=int(os.getenv("TEACHER_MAX_TOKENS", "4096")))
    # require_distinct_outputs is LOAD-BEARING here: Phase 1 keeps the student's OWN verified code
    # (real self-improvement -> the admitted distribution has selection pressure), so a student that
    # drifts toward a constant/point-fit impl must be caught. The teacher writes the grading testbench
    # (nudged, multi-point via generate_testbench) and the bar enforces that no constant impl satisfies
    # it -- together they harden the student's admitted samples against point-fit drift.
    verifier = VerificationEngine(container_mode=True, require_distinct_outputs=True)  # sandbox untrusted LLM-generated C (RCE-safe)

    all_topics = get_all_topics()
    selected_topics = random.sample(all_topics, min(target_samples, len(all_topics)))
    loop = asyncio.get_event_loop()
    explore_sem = asyncio.Semaphore(5)   # bound concurrent teacher (testbench) calls

    # 1. Student Exploration, graded by an INDEPENDENT teacher testbench (real STaR self-improvement):
    #    the student implements each topic; the teacher writes a spec-based multi-point testbench for
    #    the student's function signature WITHOUT seeing its body (so it can't crib a buggy impl);
    #    the student's code is verified against it. Verified student rationales are KEPT (a genuine
    #    self-improvement signal); the rest become failed_topics for Phase-2 teacher distillation. This
    #    makes the student rollout actually contribute samples AND filter the topic set.
    async def explore(topic):
        async with explore_sem:
            try:
                student_quad = await loop.run_in_executor(None, student.generate_quadruplet, topic)
                sigs = extract_signatures(student_quad.get("code", ""))
                if not sigs:
                    return (topic, None)                       # no callable function -> Phase 2
                testbench = await teacher.generate_testbench(topic, student_quad["instruction"], sigs[-1])
                if not testbench.strip():
                    return (topic, None)
                student_quad["testbench"] = testbench
                # codex sample-gen audit (MED): admit_c_quad defaults require_citation=False, so STaR wrote
                # verified samples WITHOUT the standard-citation gate every base/evolution path enforces.
                # Require it here too — a student rollout that cannot cite standards is not yet at the bar
                # (consistent with STaR being LATENT until the student crosses the capability threshold).
                res = await loop.run_in_executor(None, admit_c_quad, verifier, student_quad, True)
                if not res["admitted"]:
                    return (topic, None)
                # Corroborate (defense-in-depth): a single teacher test is now the ORACLE for KEPT
                # student code, so a weak/wrong test would admit a wrong impl. Require an INDEPENDENT
                # second teacher test (variant=1: DECORRELATED derivation + temperature, so it catches a
                # SYSTEMATIC teacher spec-misread, not just nondeterminism -- sp/agent H-1 point A) to
                # also pass before admitting. Cheap -- runs only on would-be-admits (cold-start
                # failures never reach here). Tests disagree -> not trusted -> Phase 2. If the
                # corroborating test can't be produced, fall back to the first (still oracle+bar gated).
                tb2 = await teacher.generate_testbench(topic, student_quad["instruction"], sigs[-1], variant=1)
                if tb2.strip():
                    res2 = await loop.run_in_executor(
                        None, admit_c_quad, verifier, {**student_quad, "testbench": tb2}, True)  # require_citation
                    if not res2["admitted"]:
                        return (topic, None)   # the two independent teacher tests disagree -> distrust
                return (topic, {"quadruplet": student_quad,
                                "verification": carry_spec_markers(res["verification"], res),  # H6 seam-fix
                                "source": "student"})
            except Exception as e:
                print(f"    ! Student exploration error for {topic}: {e}")
                return (topic, None)

    print(f"Phase 1: Student Exploration w/ teacher-graded tests ({len(selected_topics)} topics)...")
    explore_results = await asyncio.gather(*[explore(t) for t in selected_topics])
    successful_rationales = [sample for (_, sample) in explore_results if sample is not None]
    failed_topics = [topic for (topic, sample) in explore_results if sample is None]

    print(f"Student succeeded on {len(successful_rationales)}/{len(selected_topics)} topics.")
    
    # 2. Teacher Rationalization (Learning from failures)
    print(f"Phase 2: Teacher Rationalization ({len(failed_topics)} failures)...")
    rationalized_results = []
    
    # Limit concurrency for expensive Teacher calls
    semaphore = asyncio.Semaphore(5)
    
    async def rationalize(topic):
        async with semaphore:
            try:
                # Step A: Teacher generates Ground Truth
                print(f"  - Teacher generating truth for: {topic}")
                truth = await teacher.generate_quadruplet(topic)
                
                # Step B: Teacher rationalizes it (already done by generate_quadruplet in our case)
                # In STaR, we would provide the code and ask for the thought. 
                # Our generate_quadruplet provides both, which is even better.
                
                # Full admission gate (oracle AND reasoning) -- STaR previously wrote to
                # data/verified/ on compiler success alone, skipping the reasoning/citation
                # gate. admit_c_quad makes the gate impossible to bypass.
                res = await asyncio.get_event_loop().run_in_executor(
                    None, admit_c_quad, verifier, truth, True   # codex MED: require_citation on rationalization
                )
                if res["admitted"]:
                    return {"quadruplet": truth,
                            "verification": carry_spec_markers(res["verification"], res),  # H6 seam-fix
                            "source": "rationalization"}
                return None
            except Exception as e:
                print(f"    ! Rationalization error for {topic}: {e}")
                return None

    tasks = [rationalize(t) for t in failed_topics]
    rational_results = await asyncio.gather(*tasks)
    rationalized_results = [r for r in rational_results if r is not None]
    
    print(f"Successfully rationalized {len(rationalized_results)} samples.")
    
    # 3. Aggregate Dataset
    final_dataset = successful_rationales + rationalized_results
    output_path = f"strict_c_pipeline/data/verified/star_dataset_iter{iteration}.json"
    # Corpus-loss guard (codex audit HIGH #4, 2026-07-02): the per-topic explore/rationalize
    # steps swallow their own exceptions, so a fully-failed or errored-out run yields an EMPTY
    # final_dataset — and an unconditional atomic write would then replace a good prior
    # iteration file with []. Refuse to overwrite existing data with nothing; surface it as a
    # non-zero exit for CI/cron $?-checks rather than a silent success.
    # codex sample-gen audit (MED, high-effort rerun): reject an empty run BEFORE any write regardless of
    # whether output_path already exists. explore/rationalize swallow per-topic exceptions into None, so an
    # API outage can yield final_dataset==[]; on a FRESH run that previously wrote a "successful" empty
    # star_dataset_iterN.json which downstream automation mistakes for a valid artifact. No corpus is worth
    # writing from 0 samples — fail closed (non-zero exit) whether or not a prior file exists.
    if not final_dataset:
        _preserved = " Prior iteration data preserved." if os.path.exists(output_path) else ""
        print(f"REFUSING to write {output_path}: this run produced 0 samples (all topics "
              f"failed/errored).{_preserved}")
        sys.exit(1)
    # codex sample-gen audit (HIGH, 2026-07-02): the empty-guard above only covered final_dataset==[].
    # A rerun that admits 1 (or a few) samples still atomically REPLACED an existing iteration corpus
    # with just this run's handful -> silent loss of prior verified STaR data (default entrypoint always
    # uses iteration=1, so trivially triggered on rerun). Fix with the same LOAD-AND-APPEND + exact-dedup
    # discipline the evolve/mutation twins use: load the existing iteration file fail-closed, merge new
    # unique samples on top, and write the UNION (never shrinks below the existing corpus). The prior
    # empty-run guard is kept as an early exit before the (now non-destructive) merge.
    existing = load_existing_dataset(output_path)
    seen_fingerprints = set()
    merged, _ = filter_unique_samples(existing, seen_fingerprints)          # retains ALL existing rows
    new_unique, dropped_dupes = filter_unique_samples(final_dataset, seen_fingerprints)
    combined = merged + new_unique
    if dropped_dupes:
        print(f"  compaction: dropped {dropped_dupes} sample(s) already present in {output_path}.")
    if existing:
        print(f"  merged {len(new_unique)} new sample(s) onto {len(existing)} existing "
              f"(total {len(combined)}); prior corpus preserved.")
    # Per M7 SSOT writer migration: write via SSOT (v2 wrapper); GENUINELY
    # matches main.write_verified_samples / run_mutation / evolve_dataset's
    # post-cad125f atomic-AND-v2-wrapper shape.
    write_verified_dataset_atomic(output_path, combined)

    # STaR self-improvement is LATENT until the student crosses a capability threshold; until then
    # the loop is just teacher distillation. Surface the source:student admission rate so a run shows
    # WHEN self-improvement actually kicks in, rather than assuming it from iteration count.
    n_student = sum(1 for r in combined if r.get("source") == "student")
    n_total = len(combined)
    rate = (n_student / n_total * 100) if n_total else 0.0
    print(f"Iteration complete. Saved {n_total} samples to {output_path}")
    print(f"  self-improvement rate: {n_student}/{n_total} ({rate:.1f}%) source=student, "
          f"{n_total - n_student} teacher-distilled.")

if __name__ == "__main__":
    asyncio.run(run_star_iteration(iteration=1))
