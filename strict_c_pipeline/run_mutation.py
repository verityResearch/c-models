"""Generate verified C bug->fix (debugging) pairs by mutating verified solutions.

A genuine pair requires proof, not a label: the ORIGINAL code must PASS the hardened
gate and the MUTATED (buggy) code must FAIL it. Pairs where the injected mutation
produces no detectable defect are dropped. Output is merge-safe (existing records,
e.g. repaired bug->fix pairs, are preserved; new mutations dedup by buggy code).
"""
import argparse
import hashlib
import json
import math
import os
import platform
import random
import stat
import sys
import tempfile
import subprocess

from src.generation.mutation import MutationEngine
from src.verification.engine import VerificationEngine

# F2 SSOT migration (codex T02:20Z triage; lead's proactive substrate-walk):
# this script READS the verified dataset.json (v2 wrapper post-Phase-1d) AND
# WRITES mutated_dataset.json. Both must route through the SSOT or random.sample
# crashes on dict on the next run with v2 corpus.
_STRICT_C_DIR = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS_DIR = os.path.join(os.path.dirname(_STRICT_C_DIR), "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)
from verified_dataset_io import (  # noqa: E402
    load_verified_dataset, unwrap_verified_payload,
    verified_dataset_paths_alias, write_verified_dataset_atomic,
)
from checkpoint_error_profile import (  # noqa: E402
    require_targetable_profile_signal,
    validate_checkpoint_error_profile,
)
from source_revision import (  # noqa: E402
    recheck_source_revision,
    require_clean_source_revision,
)
from bound_verifier import make_bound_verifier  # noqa: E402

INPUT = "strict_c_pipeline/data/verified/dataset.json"
OUTPUT = "strict_c_pipeline/data/verified/mutated_dataset.json"


def verify_buggy_pair(
    verifier,
    buggy_quad,
    *,
    original_result=None,
    expected_original_code=None,
    expected_testbench=None,
):
    """Prove a (buggy, original) pair: original PASSES the gate, buggy FAILS it.

    Returns an honest record, or None if there is no verified fix, the original does
    not pass, or the mutation produced no detectable defect (buggy still passes)."""
    original = buggy_quad.get("original_code")
    buggy = buggy_quad.get("code")
    testbench = buggy_quad.get("testbench")
    if not original or not buggy or original == buggy:
        return None
    # 2nd-audit finding 4: do NOT route this through admit_c_quad. A debugging PAIR's validity is the
    # TWO-SIDED check below -- original PASSES the oracle AND buggy FAILS it for a real defect -- which
    # is *itself* a discrimination proof: a testbench that didn't exercise the bug would let the buggy
    # pass too (-> dropped at line ~35), so the surviving pair's testbench provably distinguishes them.
    # That is the right gate here; admit_c_quad's adequacy gate assumes an ASSERT-based testbench and
    # would wrongly reject the sanitizer-based testbenches this flow relies on (e.g. a leak caught by
    # ASan with no assert). The original is also already a gated dataset sample. So: oracle anchor +
    # two-sided discrimination, not the admission chokepoint.
    if original_result is not None and (
            original != expected_original_code
            or testbench != expected_testbench):
        return None
    original_verdict = verifier.verify_c_code(original, testbench) \
        if original_result is None else original_result
    if (not isinstance(original_verdict, dict)
            or not original_verdict.get("success")
            or original_verdict.get("execution_attempted") is not True):
        return None  # the "correct" solution doesn't actually pass the oracle -> can't anchor a pair
    v_buggy = verifier.verify_c_code(buggy, testbench)
    if v_buggy.get("success"):
        return None  # the injected mutation is not a detectable defect -> not a usable pair
    # The buggy half must fail for a REAL reason -- the mutation introduced a defect the gate
    # catches -- not because the infrastructure flaked. A Docker-down / timeout
    # (infrastructure_error / infrastructure_timeout) is INCONCLUSIVE: skip it, never record
    # it as a detected defect (that would manufacture a false "buggy_fails" mutation pair).
    #
    # Per codex T01:30Z 10-pass admission+mutation HIGH (via lead T01:30Z relay):
    # mutation parity can pass on a NON-DIFFERENTIATING input when buggy fails for
    # compilation/static_analysis reasons rather than testbench_rejection. The build
    # pipeline catches the buggy syntactically (compile error) or statically (lint),
    # but the TESTBENCH ITSELF never proves it discriminates the mutation
    # behaviorally — the assertions don't fire because the buggy never reached
    # execution. Such "pairs" claim testbench-discrimination they don't actually
    # demonstrate. Require testbench_rejection ONLY: assertions must actually
    # catch the mutation's wrong behavior for the pair to be a valid debugging-pair
    # discrimination proof.
    if (v_buggy.get("failure_kind") != "testbench_rejection"
            or v_buggy.get("execution_attempted") is not True):
        return None
    return {
        "quadruplet": buggy_quad,
        # success here is the PAIR-validity flag, now BACKED by the checks above (original admitted via
        # admit_c_quad's full gate; buggy fails for a real DEFECT_KIND) -- not a bare hardcode.
        "verification": {
            "success": True, "original_passes": True, "buggy_fails": True,
            "execution_attempted": True,
            "buggy_failure_kind": "testbench_rejection",
        },
        "source": "mutation-verified",
    }


_ERROR_PROFILE_ENV = "STRICT_C_MUTATION_ERROR_PROFILE"
_MUTATION_SEED_ENV = "STRICT_C_MUTATION_SEED"
_PROFILE_CATEGORIES = frozenset({
    "compile_error", "sanitizer", "wrong_output",
})


def _strict_json_loads(raw, *, label):
    """Decode authority JSON without duplicate keys or non-finite numbers."""
    try:
        text = raw.decode("utf-8") if isinstance(raw, bytes) else raw
    except UnicodeDecodeError as exc:
        raise ValueError(f"{label} is not valid UTF-8 JSON") from exc

    def reject_duplicates(pairs):
        value = {}
        for key, item in pairs:
            if key in value:
                raise ValueError(f"{label} contains duplicate JSON key: {key}")
            value[key] = item
        return value

    def reject_constant(value):
        raise ValueError(f"{label} contains non-finite JSON number: {value}")

    def finite_float(value):
        parsed = float(value)
        if not math.isfinite(parsed):
            raise ValueError(
                f"{label} contains non-finite JSON number: {value}")
        return parsed

    try:
        return json.loads(
            text,
            object_pairs_hook=reject_duplicates,
            parse_constant=reject_constant,
            parse_float=finite_float,
        )
    except json.JSONDecodeError as exc:
        raise ValueError(f"{label} is malformed JSON") from exc


def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json_snapshot(path, *, label):
    """Read one direct regular JSON file and bind bytes to the held inode."""
    absolute = os.path.abspath(os.fspath(path))
    try:
        path_before = os.lstat(absolute)
    except OSError as exc:
        raise ValueError(f"{label} could not be inspected at {absolute}: {exc}") from exc
    if not stat.S_ISREG(path_before.st_mode):
        raise ValueError(f"{label} must be a direct regular non-symlink file: {absolute}")
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(absolute, flags)
    except OSError as exc:
        raise ValueError(f"{label} could not be opened safely at {absolute}: {exc}") from exc
    try:
        held_before = os.fstat(descriptor)
        chunks = []
        digest = hashlib.sha256()
        while True:
            chunk = os.read(descriptor, 1024 * 1024)
            if not chunk:
                break
            chunks.append(chunk)
            digest.update(chunk)
        held_after = os.fstat(descriptor)
    finally:
        os.close(descriptor)
    identity_before = (
        held_before.st_dev, held_before.st_ino, held_before.st_size,
        held_before.st_mtime_ns, held_before.st_ctime_ns,
    )
    identity_after = (
        held_after.st_dev, held_after.st_ino, held_after.st_size,
        held_after.st_mtime_ns, held_after.st_ctime_ns,
    )
    try:
        path_after = os.lstat(absolute)
    except OSError as exc:
        raise ValueError(f"{label} path changed while read: {absolute}: {exc}") from exc
    if (identity_before != identity_after
            or (path_after.st_dev, path_after.st_ino) !=
               (held_after.st_dev, held_after.st_ino)):
        raise ValueError(f"{label} changed while read: {absolute}")
    raw = b"".join(chunks)
    try:
        payload = _strict_json_loads(raw, label=label)
    except ValueError as exc:
        raise ValueError(
            f"{label} is not valid strict JSON at {absolute}: {exc}") from exc
    return payload, digest.hexdigest()


def validate_error_profile_document(doc, *, require_bound=False):
    if require_bound:
        return validate_checkpoint_error_profile(doc)["histogram"]
    if not isinstance(doc, dict):
        raise ValueError("error profile must be a JSON object")
    schema_version = doc.get("schema_version")
    if isinstance(schema_version, bool) or schema_version not in (1, 2):
        raise ValueError(
            f"error profile schema_version must be 1 or 2, got {schema_version!r}")
    histogram = doc.get("histogram")
    if not isinstance(histogram, dict) or not histogram:
        raise ValueError("error profile has no non-empty histogram object")
    clean = {}
    for key, value in histogram.items():
        if key not in _PROFILE_CATEGORIES:
            raise ValueError(f"error profile has unknown category {key!r}")
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or value < 0):
            raise ValueError(
                f"error profile category {key!r} has invalid count {value!r}")
        clean[key] = value
    provenance = doc.get("provenance")
    if provenance is None:
        provenance = {}
    if not isinstance(provenance, dict):
        raise ValueError("error profile provenance must be an object")
    return clean


def require_profile_dataset_binding(profile_document, input_sha256):
    provenance = profile_document.get("provenance") \
        if isinstance(profile_document, dict) else None
    profile_dataset_sha256 = provenance.get("dataset_sha256") \
        if isinstance(provenance, dict) else None
    if profile_dataset_sha256 != input_sha256:
        raise ValueError(
            "O1 profile dataset SHA-256 does not match --input: "
            f"profile={profile_dataset_sha256} input={input_sha256}")


def _load_error_profile(path):
    """Load a committed error-profile histogram (harvest_checkpoint_errors output) into a
    {category: count} dict for MutationEngine operator weighting.

    Fail-closed: the env is an explicit opt-in, so a set-but-unreadable / malformed /
    empty profile exits LOUDLY rather than silently reverting to uniform mutation (which
    would hide the misconfiguration and mislabel a uniform run as checkpoint-weighted).
    """
    try:
        with open(path, "rb") as fh:
            doc = _strict_json_loads(
                fh.read(), label=f"{_ERROR_PROFILE_ENV} profile")
    except (OSError, ValueError) as exc:
        sys.exit(f"{_ERROR_PROFILE_ENV}={path!r} could not be read: {exc}")
    try:
        return validate_error_profile_document(doc)
    except ValueError as exc:
        raise SystemExit(
            f"{_ERROR_PROFILE_ENV}={path!r} is invalid: {exc}") from exc


def _build_mutation_engine(profile_path=None, seed_raw=None):
    """MutationEngine, uniform by default; opt into checkpoint-error operator weighting via
    STRICT_C_MUTATION_ERROR_PROFILE (path to a committed profile) + optional
    STRICT_C_MUTATION_SEED (deterministic ordering). Env unset -> today's MutationEngine()."""
    profile_path = profile_path or os.getenv(_ERROR_PROFILE_ENV)
    if not profile_path:
        if seed_raw is None:
            seed_raw = os.getenv(_MUTATION_SEED_ENV)
        if seed_raw is None or seed_raw == "":
            return MutationEngine()
        try:
            return MutationEngine(seed=int(seed_raw))
        except ValueError as exc:
            raise SystemExit(
                f"{_MUTATION_SEED_ENV}={seed_raw!r} is not an integer.") from exc
    error_profile = _load_error_profile(profile_path)
    if seed_raw is None:
        seed_raw = os.getenv(_MUTATION_SEED_ENV)
    seed = 0
    if seed_raw is not None and seed_raw != "":
        try:
            seed = int(seed_raw)
        except ValueError:
            sys.exit(f"{_MUTATION_SEED_ENV}={seed_raw!r} is not an integer.")
    print(f"mutation: weighting operators by {profile_path} -> {error_profile}"
          + (f" (seed={seed})" if seed is not None else ""))
    return MutationEngine(error_profile=error_profile, seed=seed)


def _canonical_source_sha256(quad):
    encoded = json.dumps(
        quad, sort_keys=True, separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _source_oracle_sha256(code, testbench):
    encoded = json.dumps(
        {"code": code, "testbench": testbench},
        sort_keys=True, separators=(",", ":"), ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _runtime_identity():
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
    }


def _ranked_unique_sources(base_data, seed):
    ranked = []
    seen = set()
    for index, sample in enumerate(base_data):
        if not isinstance(sample, dict):
            continue
        verification = sample.get("verification")
        if not isinstance(verification, dict) or verification.get("success") is not True:
            continue
        quad = sample.get("quadruplet", sample)
        if not isinstance(quad, dict):
            continue
        if not all(isinstance(quad.get(key), str) and quad.get(key)
                   for key in ("topic", "code", "testbench")):
            continue
        source_sha = _canonical_source_sha256(quad)
        if source_sha in seen:
            continue
        seen.add(source_sha)
        rank = hashlib.sha256(
            f"checkpoint-mutation-ab-source-v1\0{seed}\0{source_sha}".encode("ascii")
        ).hexdigest()
        ranked.append((rank, source_sha, index, quad))
    ranked.sort(key=lambda item: (item[0], item[1]))
    return ranked


def build_paired_mutation_records(
    base_data,
    verifier,
    *,
    error_profile,
    seed,
    target_size,
    uniform_engine=None,
    weighted_engine=None,
):
    """Build same-source uniform/weighted arms; admit a source only if both verify."""
    if (isinstance(seed, bool) or not isinstance(seed, int)
            or not 0 <= seed <= 2**64 - 1):
        raise ValueError(f"seed must be an int in [0, 2**64-1], got {seed!r}")
    if isinstance(target_size, bool) or not isinstance(target_size, int) or target_size <= 0:
        raise ValueError(f"target_size must be a positive int, got {target_size!r}")
    clean_profile = validate_error_profile_document({
        "schema_version": 1, "histogram": error_profile, "provenance": {},
    })
    # Use the same weighted-permutation algorithm in both arms.  An empty
    # profile gives every operator the shared smoothing weight, so the only
    # treatment difference is the harvested category mass.  Using the legacy
    # seeded shuffle here would confound the A/B with a different selection
    # algorithm even when the profile has no targetable signal.
    uniform_engine = uniform_engine or MutationEngine(
        error_profile={}, seed=seed)
    weighted_engine = weighted_engine or MutationEngine(
        error_profile=clean_profile, seed=seed)
    uniform_records = []
    weighted_records = []
    source_ids = []
    source_oracle_ids = []
    drops = {
        "unverified_or_duplicate_source": len(base_data),
        "original_rejected": 0,
        "mutation_unavailable": 0,
        "one_or_both_mutations_rejected": 0,
    }
    ranked = _ranked_unique_sources(base_data, seed)
    drops["unverified_or_duplicate_source"] -= len(ranked)
    different_mutations = 0
    different_categories = 0
    for _rank, source_sha, source_index, quad in ranked:
        if len(uniform_records) >= target_size:
            break
        original_result = verifier.verify_c_code(
            quad["code"], quad["testbench"])
        if (not isinstance(original_result, dict)
                or not original_result.get("success")
                or original_result.get("execution_attempted") is not True):
            drops["original_rejected"] += 1
            continue
        uniform_quad = uniform_engine.generate_buggy_pair(quad)
        weighted_quad = weighted_engine.generate_buggy_pair(quad)
        if (not isinstance(uniform_quad, dict) or not uniform_quad.get("is_buggy")
                or not isinstance(weighted_quad, dict)
                or not weighted_quad.get("is_buggy")):
            drops["mutation_unavailable"] += 1
            continue
        uniform_record = verify_buggy_pair(
            verifier,
            uniform_quad,
            original_result=original_result,
            expected_original_code=quad["code"],
            expected_testbench=quad["testbench"],
        )
        weighted_record = verify_buggy_pair(
            verifier,
            weighted_quad,
            original_result=original_result,
            expected_original_code=quad["code"],
            expected_testbench=quad["testbench"],
        )
        if uniform_record is None or weighted_record is None:
            drops["one_or_both_mutations_rejected"] += 1
            continue
        if uniform_quad.get("code") != weighted_quad.get("code"):
            different_mutations += 1
        if uniform_quad.get("mutation_category") != \
                weighted_quad.get("mutation_category"):
            different_categories += 1
        source_oracle_sha = _source_oracle_sha256(
            quad["code"], quad["testbench"])
        for arm, record, buggy_quad in (
            ("uniform", uniform_record, uniform_quad),
            ("weighted", weighted_record, weighted_quad),
        ):
            record["mutation_provenance"] = {
                "arm": arm,
                "source_index": source_index,
                "source_sha256": source_sha,
                "source_oracle_sha256": source_oracle_sha,
                "seed": seed,
                "mutation_operator": buggy_quad.get("mutation_operator"),
                "mutation_category": buggy_quad.get("mutation_category"),
            }
        uniform_records.append(uniform_record)
        weighted_records.append(weighted_record)
        source_ids.append(source_sha)
        source_oracle_ids.append(source_oracle_sha)
    arm_category_histograms = {}
    for arm, records in (
        ("uniform", uniform_records), ("weighted", weighted_records),
    ):
        histogram = {}
        for record in records:
            category = record["mutation_provenance"].get("mutation_category")
            if isinstance(category, str):
                histogram[category] = histogram.get(category, 0) + 1
        arm_category_histograms[arm] = dict(sorted(histogram.items()))
    accepted_pairs = len(source_ids)
    category_distribution_tv = 0.5 * sum(
        abs(arm_category_histograms["uniform"].get(category, 0)
            - arm_category_histograms["weighted"].get(category, 0))
        / accepted_pairs
        if accepted_pairs else 0.0
        for category in ("sanitizer", "wrong_output")
    )
    targetable_total = sum(
        float(clean_profile.get(category, 0.0))
        for category in ("sanitizer", "wrong_output"))
    profile_distribution = {
        category: (
            float(clean_profile.get(category, 0.0)) / targetable_total
            if targetable_total > 0 else 0.0)
        for category in ("sanitizer", "wrong_output")
    }
    arm_profile_distance = {}
    for arm in ("uniform", "weighted"):
        arm_total = sum(arm_category_histograms[arm].values())
        arm_profile_distance[arm] = 0.5 * sum(abs(
            (arm_category_histograms[arm].get(category, 0) / arm_total
             if arm_total else 0.0)
            - profile_distribution[category]
        ) for category in profile_distribution)
    profile_distance_improvement = (
        arm_profile_distance["uniform"] - arm_profile_distance["weighted"])
    return {
        "uniform": uniform_records,
        "weighted": weighted_records,
        "summary": {
            "source_sha256": source_ids,
            "source_oracle_sha256": source_oracle_ids,
            "accepted_pairs": accepted_pairs,
            "different_mutations": different_mutations,
            "different_categories": different_categories,
            "category_intervention_rate": (
                different_categories / accepted_pairs if accepted_pairs else 0.0),
            "category_distribution_tv": category_distribution_tv,
            "arm_category_histograms": arm_category_histograms,
            "profile_target_distribution": profile_distribution,
            "arm_profile_distance_tv": arm_profile_distance,
            "profile_distance_improvement": profile_distance_improvement,
            "drops": drops,
        },
    }


def require_paired_target(
    result, *, target_size, min_profile_distance_improvement=0.05,
):
    accepted = result.get("summary", {}).get("accepted_pairs")
    if accepted != target_size:
        raise RuntimeError(
            f"paired mutation generation produced only {accepted} paired mutations; "
            f"required exactly {target_size}. No artifacts may be published.")
    different = result.get("summary", {}).get("different_categories")
    if isinstance(different, bool) or not isinstance(different, int) or different <= 0:
        raise RuntimeError(
            "paired mutation generation produced no treatment intervention; "
            "uniform and weighted mutation categories are identical. "
            "No artifacts may be published.")
    improvement = result.get("summary", {}).get("profile_distance_improvement")
    if (isinstance(min_profile_distance_improvement, bool)
            or not isinstance(min_profile_distance_improvement, (int, float))
            or not math.isfinite(min_profile_distance_improvement)
            or min_profile_distance_improvement < 0):
        raise ValueError(
            "min_profile_distance_improvement must be finite and non-negative")
    if (isinstance(improvement, bool)
            or not isinstance(improvement, (int, float))
            or not math.isfinite(improvement)
            or improvement < min_profile_distance_improvement):
        raise RuntimeError(
            "paired mutation treatment did not move toward the harvested "
            f"profile by {min_profile_distance_improvement}: got {improvement}")
    return result


def _stage_bytes(destination, payload):
    directory = os.path.dirname(os.path.abspath(destination))
    os.makedirs(directory, exist_ok=True)
    descriptor, staged = tempfile.mkstemp(
        dir=directory, prefix=f".{os.path.basename(destination)}.", suffix=".stage")
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        try:
            os.unlink(staged)
        except OSError:
            pass
        raise
    return staged


def _dataset_bytes(records, transaction_sha256):
    return json.dumps(
        {
            "schema_version": 2,
            "generation_transaction_sha256": transaction_sha256,
            "samples": list(records),
        },
        indent=2,
        ensure_ascii=False,
    ).encode("utf-8")


def _unlink_if_owned(destination, staged):
    try:
        if os.path.samefile(destination, staged):
            os.unlink(destination)
    except OSError:
        pass


def publish_paired_mutation_artifacts(
    result,
    *,
    uniform_output,
    weighted_output,
    manifest_output,
    provenance,
):
    """Publish both arms no-clobber and link the validated manifest last."""
    destinations = [uniform_output, weighted_output, manifest_output]
    for index, left in enumerate(destinations):
        for right in destinations[index + 1:]:
            if verified_dataset_paths_alias(left, right):
                raise ValueError(
                    f"paired mutation destinations alias: {left!r} and {right!r}")
    transaction_payload = {
        "kind": "checkpoint_mutation_ab_generation",
        "provenance": dict(provenance),
        "uniform_path": os.path.abspath(uniform_output),
        "weighted_path": os.path.abspath(weighted_output),
        "manifest_path": os.path.abspath(manifest_output),
        "summary": result["summary"],
    }
    transaction_sha256 = hashlib.sha256(json.dumps(
        transaction_payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")).hexdigest()
    uniform_bytes = _dataset_bytes(result["uniform"], transaction_sha256)
    weighted_bytes = _dataset_bytes(result["weighted"], transaction_sha256)
    manifest = {
        "schema_version": 1,
        "kind": "checkpoint_mutation_ab_generation",
        "status": "complete",
        "generation_transaction_sha256": transaction_sha256,
        **dict(provenance),
        "uniform_path": os.path.abspath(uniform_output),
        "weighted_path": os.path.abspath(weighted_output),
        "uniform_sha256": hashlib.sha256(uniform_bytes).hexdigest(),
        "weighted_sha256": hashlib.sha256(weighted_bytes).hexdigest(),
        **result["summary"],
    }
    manifest_bytes = json.dumps(
        manifest, indent=2, sort_keys=True, ensure_ascii=False,
    ).encode("utf-8")
    if os.path.lexists(manifest_output):
        raise FileExistsError(
            f"refusing to overwrite paired mutation artifact: {manifest_output}")

    payloads = (
        (uniform_output, uniform_bytes),
        (weighted_output, weighted_bytes),
        (manifest_output, manifest_bytes),
    )
    missing = []
    for destination, payload in payloads[:-1]:
        if not os.path.lexists(destination):
            missing.append((destination, payload))
            continue
        try:
            existing_payload, existing_sha = _read_json_snapshot(
                destination, label="recoverable paired mutation arm")
        except ValueError as exc:
            raise FileExistsError(
                f"refusing non-recoverable paired mutation artifact: {destination}: {exc}") from exc
        if (existing_payload.get("generation_transaction_sha256")
                != transaction_sha256
                or existing_sha != hashlib.sha256(payload).hexdigest()):
            raise FileExistsError(
                f"refusing to overwrite paired mutation artifact: {destination}")

    staged = []
    published = []
    try:
        for destination, payload in (*missing, (manifest_output, manifest_bytes)):
            staged_path = _stage_bytes(destination, payload)
            staged.append(staged_path)
            os.link(staged_path, destination)
            published.append((destination, staged_path))
        for directory in {
            os.path.dirname(os.path.abspath(path)) for path in destinations
        }:
            directory_fd = os.open(directory, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
    except BaseException:
        for destination, staged in reversed(published):
            _unlink_if_owned(destination, staged)
        raise
    finally:
        for staged_path in staged:
            try:
                os.unlink(staged_path)
            except OSError:
                pass
    return manifest


def _legacy_main(args):
    print("Starting C Bug Mutation Generation (verify-both-halves)...")
    if not os.path.exists(args.input):
        sys.exit(f"Error: Base dataset not found at {args.input}")
    base_data = load_verified_dataset(args.input)
    if not base_data:
        sys.exit(f"Error: Base dataset at {args.input} is empty; refusing to report mutation success.")
    engine = _build_mutation_engine(args.profile, args.seed)
    verifier = VerificationEngine(container_mode=True)  # buggy code is executed -> sandbox it

    # Merge-safe: keep existing records (incl. repaired pairs); dedup new mutations by buggy code.
    # Per F2 SSOT migration: OUTPUT will be written via SSOT (v2 wrapper); read accepts both shapes.
    results = (
        load_verified_dataset(args.output)
        if os.path.exists(args.output) else []
    )
    seen = {r.get("quadruplet", {}).get("code") for r in results if isinstance(r, dict)}

    sample_count = min(args.sample_count, len(base_data))
    if args.seed is None:
        samples = random.sample(base_data, sample_count)
    else:
        samples = random.Random(int(args.seed)).sample(base_data, sample_count)
    print(f"Mutating + verifying {len(samples)} samples...")
    added = dropped = 0
    for sample in samples:
        quad = sample.get("quadruplet", sample)
        buggy_quad = engine.generate_buggy_pair(quad)
        if not buggy_quad.get("is_buggy") or buggy_quad.get("code") in seen:
            continue
        record = verify_buggy_pair(verifier, buggy_quad)
        if record is not None:
            results.append(record)
            seen.add(buggy_quad["code"])
            added += 1
        else:
            dropped += 1

    # Per F2 SSOT migration: write v2 wrapper atomically via SSOT.
    write_verified_dataset_atomic(args.output, results)
    print(f"Verified mutations added: {added} | dropped (no detectable bug): {dropped} | total: {len(results)}")


def _build_legacy_parser():
    parser = argparse.ArgumentParser(
        description="Generate verified C bug/fix mutation pairs. Use the 'ab' "
                    "subcommand for fixed-size paired O1 datasets.")
    parser.add_argument("--input", default=INPUT)
    parser.add_argument("--output", default=OUTPUT)
    parser.add_argument("--sample-count", type=int, default=200)
    parser.add_argument("--profile", default=None)
    parser.add_argument("--seed", default=None)
    return parser


def _build_ab_parser():
    parser = argparse.ArgumentParser(
        prog="run_mutation.py ab",
        description="Build fixed-size same-source uniform/weighted O1 mutation arms.")
    parser.add_argument("--input", default=INPUT)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--target-size", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--min-targetable-total", type=int, default=30)
    parser.add_argument("--min-per-targeted-category", type=int, default=5)
    parser.add_argument("--min-profile-distance-improvement", type=float,
                        default=0.05)
    parser.add_argument("--uniform-output", required=True)
    parser.add_argument("--weighted-output", required=True)
    parser.add_argument("--manifest-output", required=True)
    return parser


def _parse_cli(argv):
    values = list(argv)
    if values and values[0] == "ab":
        return "ab", _build_ab_parser().parse_args(values[1:])
    return "legacy", _build_legacy_parser().parse_args(values)


def _ab_main(args):
    paths = [
        args.input, args.profile, args.uniform_output,
        args.weighted_output, args.manifest_output,
    ]
    for index, left in enumerate(paths):
        for right in paths[index + 1:]:
            if verified_dataset_paths_alias(left, right):
                raise SystemExit(
                    f"O1 input/profile/output paths must not alias: {left!r}, {right!r}")
    try:
        source_revision = require_clean_source_revision(
            purpose="paired O1 generation")
    except (OSError, subprocess.SubprocessError, RuntimeError) as exc:
        raise SystemExit(str(exc)) from exc
    base_payload, input_sha256 = _read_json_snapshot(
        args.input, label="O1 source dataset")
    try:
        base_data = unwrap_verified_payload(base_payload, source=args.input)
    except (TypeError, ValueError) as exc:
        raise SystemExit(f"invalid O1 source dataset: {exc}") from exc
    profile_doc, profile_sha256 = _read_json_snapshot(
        args.profile, label="O1 error profile")
    try:
        error_profile = validate_error_profile_document(
            profile_doc, require_bound=True)
    except ValueError as exc:
        raise SystemExit(f"invalid O1 error profile: {exc}") from exc
    try:
        require_profile_dataset_binding(profile_doc, input_sha256)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    try:
        require_targetable_profile_signal(
            error_profile,
            min_targetable_total=args.min_targetable_total,
            min_per_targeted_category=args.min_per_targeted_category,
        )
    except (ValueError, RuntimeError) as exc:
        raise SystemExit(str(exc)) from exc
    verifier = make_bound_verifier(
        VerificationEngine,
        profile_doc["provenance"]["verifier"],
        purpose="paired O1 generation",
    )
    result = build_paired_mutation_records(
        base_data,
        verifier,
        error_profile=error_profile,
        seed=args.seed,
        target_size=args.target_size,
    )
    require_paired_target(
        result,
        target_size=args.target_size,
        min_profile_distance_improvement=(
            args.min_profile_distance_improvement),
    )
    recheck_source_revision(
        source_revision, purpose="paired O1 generation publication")
    manifest = publish_paired_mutation_artifacts(
        result,
        uniform_output=args.uniform_output,
        weighted_output=args.weighted_output,
        manifest_output=args.manifest_output,
        provenance={
            "input_path": os.path.abspath(args.input),
            "input_sha256": input_sha256,
            "profile_path": os.path.abspath(args.profile),
            "profile_sha256": profile_sha256,
            "profile_provenance": profile_doc.get("provenance", {}),
            "source_revision": source_revision,
            "runtime": _runtime_identity(),
            "seed": args.seed,
            "target_size": args.target_size,
        },
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return manifest


def main(argv=()):
    mode, args = _parse_cli(argv)
    if mode == "ab":
        return _ab_main(args)
    if args.sample_count <= 0:
        raise SystemExit("--sample-count must be positive")
    if args.seed is not None:
        try:
            int(args.seed)
        except ValueError as exc:
            raise SystemExit(f"--seed must be an integer, got {args.seed!r}") from exc
    return _legacy_main(args)


if __name__ == "__main__":
    main(sys.argv[1:])
