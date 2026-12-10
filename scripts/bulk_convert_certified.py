#!/usr/bin/env python3
"""Convert the BULK output/ of generator-certified families into training JSONL.

The generator-certified path trusts the bulk candidates of any family that
``certify_families.py`` proved admits across its whole idx range -- so instead of
compiling every instance, this just streams those families' output/ JSONL through the
cheap (regex) CoT gate ``verify_reasoning`` and emits ``{instruction, response}`` with
the reasoning wrapped in ``<think>...</think>``. No gcc, so millions of rows/min.

Run from the repo root:
  python3 scripts/bulk_convert_certified.py --cert-dir /tmp/cert --out data/bulk_train.jsonl \
      [--require-citation] [--max-rows N]

Only v4 exhaustive certificates whose deterministic domain and independently
recomputed admission-policy/toolchain binding still match this checkout are
included. Every source row must also match a regenerated candidate inside that
exact certified index/complexity domain.
"""
import argparse
import glob
import json
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
GEM_DIR = os.path.join(REPO_ROOT, "gem_pipeline")
for import_root in (SCRIPT_DIR, GEM_DIR):
    if import_root not in sys.path:
        sys.path.insert(0, import_root)
from src_root_loader import activate_src_root  # noqa: E402

activate_src_root("strict_c_pipeline")
from all_families import ALL_FAMILIES  # noqa: E402
import family_certificate_policy as cert_policy  # noqa: E402
import generate_candidates as gc  # noqa: E402
from src.verification.engine import (  # noqa: E402
    resolve_reasoning_field,
    verify_reasoning,
)
from strict_c_holdout_guard import (  # noqa: E402
    assert_strict_c_holdout_disjoint,
    load_canonical_strict_c_holdout_catalog,
)

gc.FAMILIES = ALL_FAMILIES


def _expected_complexities(family_index):
    if (not isinstance(family_index, int) or isinstance(family_index, bool)
            or not 0 <= family_index < len(ALL_FAMILIES)):
        return None
    return [0, 1, 2, 3] if gc._accepts_complexity(ALL_FAMILIES[family_index]) else [0]


def _trusted_certificate_record(rec, current_policy_sha256=None):
    """Validate exhaustive domain/policy metadata before generator replay."""
    if not isinstance(rec, dict):
        return False
    family_index = rec.get("family_index")
    expected_complexities = _expected_complexities(family_index)
    idx_range = rec.get("idx_range")
    complexities = rec.get("complexities")
    checked = rec.get("checked")
    admitted = rec.get("admitted")
    domain_sha256 = rec.get("domain_sha256")
    if expected_complexities is None:
        return False
    if current_policy_sha256 is None:
        current_policy_sha256 = cert_policy.current_policy_sha256()
    expected_checked = (
        (idx_range + 1) * len(expected_complexities)
        if isinstance(idx_range, int)
        and not isinstance(idx_range, bool)
        and idx_range >= 0
        and expected_complexities is not None
        and complexities == expected_complexities
        else None
    )
    return (
        rec.get("cert_schema") == cert_policy.CERT_SCHEMA
        and rec.get("policy_schema") == cert_policy.POLICY_SCHEMA
        and cert_policy.valid_sha256(rec.get("policy_sha256"))
        and rec.get("policy_sha256") == current_policy_sha256
        and rec.get("cert_type") == "exhaustive_pass"
        and rec.get("exhaustive") is True
        and rec.get("certified") is True
        and rec.get("name") == ALL_FAMILIES[family_index].__name__
        and isinstance(checked, int)
        and not isinstance(checked, bool)
        and isinstance(admitted, int)
        and not isinstance(admitted, bool)
        and checked == expected_checked
        and admitted == checked
        and isinstance(rec.get("samples"), int)
        and not isinstance(rec.get("samples"), bool)
        and rec["samples"] > 0
        and cert_policy.valid_sha256(domain_sha256)
        and rec.get("failures") == []
    )


def _certificate_matches_current_generator(rec):
    actual = gc.candidate_domain_sha256(
        rec["family_index"], rec["idx_range"], rec["complexities"]
    )
    return actual == rec["domain_sha256"]


def _candidate_matches_certificate(item, rec):
    """Bind one persisted row to the exact candidate the certificate covered."""
    if not isinstance(item, dict):
        return False
    provenance = item.get("generation_provenance")
    if not isinstance(provenance, dict):
        return False
    local_index = provenance.get("local_index")
    complexity = provenance.get("complexity")
    if (
        provenance.get("schema") != "strict-c-candidate-provenance-v1"
        or provenance.get("mode") != "per_family"
        or provenance.get("family_index") != rec["family_index"]
        or not isinstance(local_index, int)
        or isinstance(local_index, bool)
        or not 0 <= local_index <= rec["idx_range"]
        or not isinstance(complexity, int)
        or isinstance(complexity, bool)
        or complexity not in rec["complexities"]
    ):
        return False
    expected = gc.build_candidate(
        local_index,
        family_index=rec["family_index"],
        complexity=complexity,
    )
    return gc.canonical_candidate_bytes(item) == gc.canonical_candidate_bytes(expected)


def _load_certificates(cert_dir, current_policy_sha256=None):
    certified, flagged = [], []
    if current_policy_sha256 is None:
        current_policy_sha256 = cert_policy.current_policy_sha256()
    for path in sorted(glob.glob(os.path.join(cert_dir, "cert_*.json"))):
        with open(path, encoding="utf-8") as cert_file:
            rec = json.load(cert_file)
        summary = (
            rec.get("family_index") if isinstance(rec, dict) else None,
            rec.get("name", os.path.basename(path)) if isinstance(rec, dict)
            else os.path.basename(path),
        )
        trusted = _trusted_certificate_record(rec, current_policy_sha256)
        (certified if trusted else flagged).append(rec if trusted else summary)
    return certified, flagged


def _require_current_policy(expected_sha256, context):
    if cert_policy.current_policy_sha256() != expected_sha256:
        raise RuntimeError(
            "admission policy/toolchain changed " + context
            + "; refusing to publish from mixed-policy certificates"
        )


def certified_indices(cert_dir):
    """Compatibility/reporting view of trusted and rejected certificates."""
    certified, flagged = _load_certificates(cert_dir)
    return ([(rec["family_index"], rec["name"]) for rec in certified], flagged)


def _row_iter(jsonl_files):
    """Yield candidate objects; malformed certified artifacts fail closed."""
    for jf in jsonl_files:
        with open(jf, encoding="utf-8") as fh:
            for line_number, line in enumerate(fh, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                except ValueError as exc:
                    raise ValueError(f"invalid JSON at {jf}:{line_number}") from exc
                if not isinstance(item, dict):
                    raise ValueError(f"non-object JSON at {jf}:{line_number}")
                yield item


def main():
    # Keep lazy verifier imports on the strict-C package even when a combined
    # process activated english_meaning_pipeline/src after module import.
    cert_policy.activate_strict_engine()
    ap = argparse.ArgumentParser()
    ap.add_argument("--cert-dir", default="/tmp/cert")
    ap.add_argument("--output-dir", default="output")
    ap.add_argument("--out", default="strict_c_pipeline/data/verified/bulk_train.jsonl")
    ap.add_argument("--require-citation", action="store_true")
    ap.add_argument("--max-rows", type=int, default=0, help="0 = all")
    ap.add_argument("--trust-all", action="store_true",
                    help="PILOT ONLY: include ALL output/ topics (skip certification gate). "
                         "Use only for stack-validation pilots, NOT the real run.")
    ap.add_argument("--i-understand-unverified", action="store_true",
                    help="Required acknowledgment to use --trust-all: the emitted rows are UNCERTIFIED "
                         "(neither family-certified nor per-row admit_c_quad-verified) and must NOT feed a "
                         "real training run.")
    args = ap.parse_args()
    policy_sha256 = None

    if args.trust_all:
        # codex sample-gen audit (HIGH net-new, high-effort rerun): --trust-all bypasses BOTH family
        # certification AND per-row admit_c_quad, yet writes model-consumable {instruction,response} rows —
        # a raw candidate whose code/testbench would fail the oracle could affect weights. Require an
        # explicit acknowledgment and stamp the output path `.uncertified.jsonl` so it can never be silently
        # mistaken for verified training data.
        if not args.i_understand_unverified:
            sys.exit(
                "ERROR: --trust-all bypasses certification AND per-row oracle admission; the output is "
                "UNCERTIFIED and must not feed training. Re-run with --i-understand-unverified to proceed "
                "(for a stack-validation pilot only).")
        if not args.out.endswith(".uncertified.jsonl"):
            base = args.out[:-6] if args.out.endswith(".jsonl") else args.out
            args.out = base + ".uncertified.jsonl"
        print(f"--trust-all: WRITING UNCERTIFIED ROWS (certification + oracle bypassed) -> {args.out}",
              flush=True)
        topic_dirs = sorted(glob.glob(os.path.join(args.output_dir, "topic_*")))
        print(f"--trust-all: {len(topic_dirs)} topic dirs (PILOT -- certification bypassed)", flush=True)
    else:
        policy_sha256 = cert_policy.current_policy_sha256()
        certificates, flagged = _load_certificates(
            args.cert_dir, current_policy_sha256=policy_sha256
        )
        try:
            _require_current_policy(policy_sha256, "while loading certificates")
        except RuntimeError as exc:
            sys.exit(f"ERROR: {exc}")
        print(f"certified families: {len(certificates)} | flagged (skipped): {len(flagged)}", flush=True)
        if flagged:
            print("  FLAGGED:", ", ".join(n for _, n in flagged), flush=True)
        topic_dirs = []
        certificates_by_family = {}
        for rec in certificates:
            if not _certificate_matches_current_generator(rec):
                sys.exit(
                    f"ERROR: certificate for {rec['name']} does not match the current "
                    "generator domain; rerun exhaustive certification"
                )
            fidx = rec["family_index"]
            certificates_by_family[fidx] = rec
            topic_dirs += glob.glob(os.path.join(args.output_dir, f"topic_{fidx:03d}_*"))

    if not topic_dirs:
        sys.exit(
            "ERROR: no trusted family output directories were found; refusing to replace "
            f"{args.out} with an empty artifact"
        )

    # Round-robin across topics so a --max-rows cap stays topic-balanced.
    iter_specs = []
    for directory in topic_dirs:
        iterator = _row_iter(sorted(glob.glob(os.path.join(directory, "candidates_*.jsonl"))))
        if args.trust_all:
            certificate = None
        else:
            try:
                family_index = int(os.path.basename(directory).split("_", 2)[1])
            except (IndexError, ValueError):
                sys.exit(f"ERROR: cannot resolve family index from {directory}")
            certificate = certificates_by_family.get(family_index)
            if certificate is None:
                sys.exit(f"ERROR: no certificate is bound to {directory}")
        iter_specs.append((iterator, certificate))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    written = dropped = scanned = 0
    tmp = args.out + ".tmp"
    reached_limit = False
    try:
        holdout_catalog = load_canonical_strict_c_holdout_catalog()
        with open(tmp, "w", encoding="utf-8") as out:
            active = list(iter_specs)
            while active and not reached_limit:
                nxt = []
                for iterator, certificate in active:
                    try:
                        item = next(iterator)
                    except StopIteration:
                        continue
                    nxt.append((iterator, certificate))
                    scanned += 1
                    if (certificate is not None
                            and not _candidate_matches_certificate(item, certificate)):
                        raise ValueError(
                            "candidate row is outside or differs from its certified "
                            f"family domain at scanned row {scanned}"
                        )
                    instr = item.get("instruction")
                    try:
                        reasoning, reasoning_body = resolve_reasoning_field(item)
                    except (TypeError, ValueError):
                        dropped += 1
                        continue
                    code = item.get("code")
                    if (not isinstance(instr, str) or not instr
                            or not isinstance(code, str) or not code):
                        dropped += 1
                        continue
                    training_row = {
                        "instruction": instr,
                        "code": code,
                    }
                    testbench = item.get("testbench")
                    if isinstance(testbench, str) and testbench.strip():
                        training_row["testbench"] = testbench
                    assert_strict_c_holdout_disjoint(
                        [training_row],
                        source=f"certified bulk row {scanned}",
                        catalog=holdout_catalog,
                    )
                    if not verify_reasoning(
                            reasoning_body,
                            require_citation=args.require_citation)["passed"]:
                        dropped += 1
                        continue
                    resp = (
                        f"<think>\n{reasoning_body}\n"
                        f"</think>\n{code}"
                    )
                    out.write(json.dumps({"instruction": instr, "response": resp}) + "\n")
                    written += 1
                    if args.max_rows and written >= args.max_rows:
                        reached_limit = True
                        break
                active = nxt
    except (OSError, TypeError, ValueError) as exc:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        sys.exit(
            f"ERROR: certified bulk artifact validation failed: {exc}; "
            f"refusing to replace {args.out}"
        )
    if written == 0:
        os.unlink(tmp)
        sys.exit(
            "ERROR: no admissible rows were produced; refusing to replace "
            f"{args.out} with an empty artifact"
        )
    try:
        if policy_sha256 is not None:
            _require_current_policy(
                policy_sha256, "immediately before atomic bulk publication"
            )
        os.replace(tmp, args.out)
    except (OSError, RuntimeError) as exc:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        sys.exit(
            f"ERROR: certified bulk artifact validation failed: {exc}; "
            f"refusing to replace {args.out}"
        )
    prefix = f"reached --max-rows {args.max_rows} | " if reached_limit else ""
    print(f"{prefix}scanned={scanned} written={written} dropped={dropped} -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
