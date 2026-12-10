"""Repair path: complete the bug->fix pairs staged in data/bugfix_candidates.json.

For each candidate (a real, analyzer-flagged buggy C sample surfaced by the
gold-dataset re-judge), ask the Teacher to FIX it, then RE-VERIFY the fix through
the hardened oracle (sandboxed: compile -Werror/-fanalyzer + ASan/UBSan + execution
inside an ephemeral container). Only fixes that pass become genuine, verified
bug->fix training pairs (code=buggy input, original_code=verified fix), appended to
the mutation dataset. Unfixed candidates stay pending so the script is resumable.

Run from the repo root:  python strict_c_pipeline/repair_bugfix.py [--limit N] [--concurrency K]
Requires the Teacher endpoint to be reachable; executes fixes in a Docker sandbox
(container_mode=True), so Docker + the sandbox image must be available.
"""
import asyncio
import json
import os
import sys
import argparse
from dotenv import load_dotenv
from src.generation.teacher import TeacherModel
from src.verification.engine import VerificationEngine, admit_c_quad, extract_signatures
from src.verification.spec_markers import carry_spec_markers

# F2 SSOT migration (codex T02:20Z triage): OUT is a verified dataset
# (mutated_dataset.json) — must route through SSOT. CANDIDATES is a staging
# file (data/bugfix_candidates.json), NOT verified; stays as raw json.
_STRICT_C_DIR = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS_DIR = os.path.join(os.path.dirname(_STRICT_C_DIR), "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)
from verified_dataset_io import (  # noqa: E402
    load_verified_dataset, write_verified_dataset_atomic,
)

CANDIDATES = "strict_c_pipeline/data/bugfix_candidates.json"
OUT = "strict_c_pipeline/data/verified/mutated_dataset.json"


async def repair_one(teacher, verifier, sem, rec, max_attempts=1):
    q = rec["quadruplet"]
    buggy = q.get("code") or ""
    defect = q.get("defect", {})
    # Iterative self-correction: start from the buggy code + the analyzer defect (or, if a
    # prior pass already tried and failed, resume from THAT failed fix + its gate error), and
    # each round feed the Teacher its own previous fix + the new error from the hardened gate.
    prev_code = q.get("last_attempt_code") or buggy
    prev_err = q.get("last_attempt_error") or f"{defect.get('diagnostic', '')} [{','.join(defect.get('tags', []))}]".strip()
    loop = asyncio.get_event_loop()
    fix_code = fix_tb = None
    adm = {"admitted": False, "verification": {"success": False}}
    for _ in range(max_attempts):
        async with sem:
            try:
                fix = await teacher.generate_quadruplet(q.get("topic", "?"), error_log=prev_err, previous_code=prev_code)
            except Exception as e:
                return ("ERROR", rec, f"{type(e).__name__}: {e}")
        fix_code = fix.get("code")
        fix_tb = fix.get("testbench") or q.get("testbench") or ""
        # Route the fix through the SINGLE admission chokepoint (oracle + testbench adequacy +
        # discrimination + reasoning), NOT a bare verify_c_code -- the latter skipped every gate but
        # the oracle and let a vacuous/non-discriminating testbench admit a wrong fix into the SFT
        # target (2nd-audit finding 3). admit_c_quad is what every verified-writing path must call.
        fix_quad = {"code": fix_code, "testbench": fix_tb, "reasoning": fix.get("reasoning", "")}
        adm = await loop.run_in_executor(None, admit_c_quad, verifier, fix_quad)
        if adm["admitted"]:
            break
        # iterate: feed this failed fix + the gate's error back into the next round
        q["repair_attempts"] = q.get("repair_attempts", 0) + 1
        prev_code = fix_code
        prev_err = "; ".join(str(e) for e in (adm["verification"].get("errors") or []))[:600] or "fix still failed the gate"
    if not adm["admitted"]:
        q["last_attempt_code"] = prev_code      # persist for a future pass to resume from
        q["last_attempt_error"] = prev_err
        return ("FIX_FAILED", rec, prev_err[:120])
    # codex sample-gen audit (HIGH, 2026-07-02): INTERFACE-PRESERVATION guard. The teacher is asked to
    # FIX the buggy code, but nothing forced the fix to keep the same signature. A fix that DRIFTS the API
    # (renames the function / changes params) passes its OWN testbench, and the original buggy code then
    # fails to *compile/link* against that drifted testbench — which the F4 proof below would misread as
    # "the buggy code fails the testbench => real defect". That bakes a bug->fix pair whose "fix" solved a
    # different task. Require every signature of the buggy code to survive in the fix; a drifted fix is not
    # a repair of THIS task -> keep it pending for a later, interface-preserving attempt.
    buggy_sigs = set(extract_signatures(buggy))
    fix_sigs = set(extract_signatures(fix_code or ""))
    if buggy_sigs and not buggy_sigs <= fix_sigs:
        q["last_attempt_code"] = fix_code
        q["last_attempt_error"] = "fix drifted the interface (signature not preserved)"
        return ("INTERFACE_DRIFT", rec,
                f"fix changed the signature (buggy {sorted(buggy_sigs)} not subset of fix {sorted(fix_sigs)})")
    # F4 (codex audit): admitting the FIX does not, by itself, prove the pair is a real bug->fix
    # example -- a weak/shifted testbench could pass BOTH the original buggy code and the fix,
    # yielding a "buggy" sample whose own testbench never demonstrates the bug. Mirror
    # run_mutation.verify_buggy_pair's two-sided proof IN REVERSE: the fix PASSES (admit_c_quad
    # above) AND the original buggy code must FAIL the SAME fix testbench for a real DEFECT (not an
    # inconclusive infra flake, which would manufacture a false "buggy" finding). If the original
    # also passes (or only flakes), the testbench cannot discriminate -> reject, do not write it.
    v_buggy = await loop.run_in_executor(None, verifier.verify_c_code, buggy, fix_tb)
    # codex HIGH (same finding): the staged candidates are analyzer-flagged, COMPILING C samples by
    # construction, so a genuine defect surfaces as static_analysis (analyzer) or testbench_rejection
    # (assertion / ASan / UBSan) — NOT as a bare `compilation` failure. With the interface now preserved
    # (guard above), a `compilation` failure of the original against the fix testbench would be a residual
    # drift/link artifact, never the real bug, so it is no longer accepted as defect proof.
    DEFECT_KINDS = {"static_analysis", "testbench_rejection"}
    if v_buggy.get("success") or v_buggy.get("failure_kind") not in DEFECT_KINDS:
        return ("NOT_DISCRIMINATED", rec,
                "original buggy code is not proven to fail the fix testbench")
    pair = {
        "quadruplet": {
            "topic": q.get("topic", "?"),
            "instruction": q.get("instruction"),     # "...has a <defect>. Find the root cause and fix it."
            "reasoning": fix.get("reasoning", ""),
            "code": buggy,                            # the bug (model's task input)
            "original_code": fix_code,                # the verified fix (target)
            "testbench": fix_tb,
            "is_buggy": True,
            "defect": defect,
        },
        # H6 seam-fix: carry spec_evidence + spec_judge_verdict onto the persisted verification.
        "verification": carry_spec_markers(adm["verification"], adm),   # the REAL admit_c_quad result
                                                # (was a hardcoded success + a FALSE "re-verified" comment)
        # F4: the proof that the buggy half actually fails the SAME testbench the fix passed.
        "buggy_verification": {
            "buggy_fails": True,
            "failure_kind": v_buggy.get("failure_kind"),
            "buggy_error": (v_buggy.get("errors") or ["?"])[0][:200],
        },
        "source": "rejudge-gold-defect-repaired",
        "provenance": rec.get("provenance"),
    }
    return ("REPAIRED", pair, None)


async def main():
    ap = argparse.ArgumentParser(description="Complete + verify staged bug->fix pairs")
    ap.add_argument("--limit", type=int, default=0, help="process at most N candidates (0 = all)")
    ap.add_argument("--concurrency", type=int, default=3)
    ap.add_argument("--max-attempts", type=int, default=1,
                    help="iterative self-correction rounds per candidate (each feeds back the prior failed fix + gate error)")
    ap.add_argument("--candidates", default=CANDIDATES)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()

    load_dotenv()
    if not os.path.exists(args.candidates):
        print(f"no candidates file at {args.candidates}"); return
    cands = json.load(open(args.candidates))
    if args.limit:
        cands = cands[:args.limit]
    if not cands:
        print("no pending bug-fix candidates."); return

    teacher = TeacherModel(api_key=os.getenv("OPENAI_API_KEY"),
                           max_tokens=int(os.getenv("TEACHER_MAX_TOKENS", "4096")))
    # require_distinct_outputs=True: this is an ITERATING/self-correction loop (max_attempts rounds), so
    # per admit_c_quad's load-bearing assumption the loop's keep/discard is a selection pressure -> it must
    # enforce the >=2-distinct bar, not the single-shot default (audit 2026-06-09 LOW: contract violation).
    verifier = VerificationEngine(container_mode=True, require_distinct_outputs=True)   # sandbox + iterating bar
    sem = asyncio.Semaphore(args.concurrency)

    print(f"repairing {len(cands)} candidate(s) via {teacher.base_url} "
          f"(sandboxed; up to {args.max_attempts} self-correction round(s) each)...")
    results = await asyncio.gather(*[repair_one(teacher, verifier, sem, r, args.max_attempts) for r in cands])

    repaired = [r for s, r, _ in results if s == "REPAIRED"]
    errors = [(r, info) for s, r, info in results if s == "ERROR"]
    if errors and len(errors) == len(results):
        print(f"ALL {len(errors)} teacher calls errored — endpoint likely unreachable.")
        print(f"  first error: {errors[0][1]}")
        print(f"  The repair path is wired; re-run when the Teacher endpoint ({teacher.base_url}) is up.")
        print("  (candidates left untouched.)")
        return

    # append verified pairs to the mutation dataset (F2 SSOT-migrated:
    # accepts both legacy bare-array and v2 wrapper; writes v2 wrapper).
    if repaired:
        existing = load_verified_dataset(args.out) if os.path.exists(args.out) else []
        existing.extend(repaired)
        write_verified_dataset_atomic(args.out, existing)

    # rewrite candidates with the still-pending ones (fix-failed + errored + F4 non-discriminated),
    # so this is resumable -- a NOT_DISCRIMINATED candidate may get a discriminating testbench on a
    # later pass, so keep it pending rather than silently dropping it.
    pending = [r for s, r, _ in results if s in ("FIX_FAILED", "ERROR", "NOT_DISCRIMINATED", "INTERFACE_DRIFT")]
    # carry over any candidates we did not process this run (when --limit was used)
    if args.limit and args.limit < len(json.load(open(args.candidates))):
        full = json.load(open(args.candidates))
        pending = pending + full[args.limit:]
    tmp = args.candidates + ".tmp"; json.dump(pending, open(tmp, "w"), indent=2); os.replace(tmp, args.candidates)

    print(f"repaired + verified: {len(repaired)} -> appended to {args.out}")
    print(f"fix-failed (kept pending): {sum(1 for s,_,_ in results if s=='FIX_FAILED')} | "
          f"non-discriminated (F4, kept pending): {sum(1 for s,_,_ in results if s=='NOT_DISCRIMINATED')} | "
          f"interface-drift (kept pending): {sum(1 for s,_,_ in results if s=='INTERFACE_DRIFT')} | "
          f"endpoint-errors: {len(errors)} | candidates remaining: {len(pending)}")


if __name__ == "__main__":
    asyncio.run(main())
