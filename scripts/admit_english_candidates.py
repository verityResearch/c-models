#!/usr/bin/env python3
"""Promote oracle-checked English candidate JSONL into a verified worker dataset.

This is the English analog of the strict-C candidate admission boundary, but it
does not use an LLM judge. By default a row must carry a machine-checkable
``_check`` record and pass ``generate_english_candidates.validate_candidate``,
which re-derives that record through ``logic_oracle``. Template-only candidates
remain raw candidates unless an operator explicitly chooses a different path.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import unicodedata
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Tuple

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import english_generation_manifest as generation_manifest
import generate_english_candidates as candidate_generator
from english_diagnostic_exclusions import (
    DiagnosticExclusionSet,
    load_diagnostic_exclusion_set,
    source_coordinate,
)
from generate_english_candidates import (
    candidate_fingerprint,
    novelty_key,
    sample_skeleton,
)
from verified_dataset_io import (
    load_verified_dataset,
    open_disjoint_append_log,
    verified_dataset_paths_alias,
    verified_dataset_transaction_lock,
    write_verified_dataset_atomic,
)


def expand_sources(patterns: Iterable[str]) -> List[Path]:
    """Expand source file/glob arguments into a stable unique file list."""
    paths: List[Path] = []
    for pattern in patterns:
        matches = [Path(path) for path in glob.glob(pattern)]
        if not matches and Path(pattern).is_file():
            matches = [Path(pattern)]
        paths.extend(matches)
    unique = sorted({path.resolve() for path in paths})
    if not unique:
        raise ValueError("no English candidate JSONL sources matched")
    return unique


def iter_jsonl(paths: Iterable[Path]) -> Iterator[Tuple[Path, int, Dict[str, Any]]]:
    """Yield dict rows from JSONL files, skipping blank/non-dict/malformed rows."""
    for path in paths:
        with path.open("r", encoding="utf-8") as handle:
            for lineno, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(row, dict):
                    yield path, lineno, row


def _sample_payload(item: Dict[str, Any]) -> Dict[str, Any]:
    sample = item.get("sample", item)
    return sample if isinstance(sample, dict) else item


def sample_key(item: Dict[str, Any]) -> str:
    """Fingerprint the training-relevant English fields for dedupe."""
    return candidate_fingerprint(_sample_payload(item))


def verified_sample_from_candidate(
    candidate: Dict[str, Any],
    *,
    source: str | Mapping[str, Any],
    line: int,
) -> Dict[str, Any]:
    """Return the verified-dataset row for an already-validated candidate."""
    has_machine_check = isinstance(candidate.get("_check"), dict)
    if not has_machine_check:
        raise ValueError(
            "current verified English admission requires an oracle _check"
        )
    sample = {
        key: value
        for key, value in candidate.items()
        if key not in ("candidate", "verified")
    }
    sample["verified"] = True
    sample["verification"] = {
        "success": True,
        "method": (
            "logic_oracle" if has_machine_check
            else "local_candidate_validation"
        ),
        "source": (
            {**dict(source), "line": line}
            if isinstance(source, Mapping)
            else {"path": source, "line": line}
        ),
        "layers": {
            "oracle": has_machine_check,
            "sample_binding": has_machine_check,
        },
        "checks": {
            "thought_gate": True,
            "logic_oracle": has_machine_check,
            "sample_binding": has_machine_check,
        },
    }
    return sample


def _group_canonical_sources(paths: Iterable[Path]) -> Dict[Path, List[Path]]:
    """Group canonical candidate shard paths by their manifest root."""
    grouped: Dict[Path, List[Path]] = {}
    for path in paths:
        name = path.name
        if not (
            name.startswith(candidate_generator.FILE_PREFIX)
            and name.endswith(candidate_generator.FILE_SUFFIX)
        ):
            raise ValueError(
                "English admission sources must be canonical manifest-bound "
                f"candidate shards, got {path}"
            )
        middle = name[
            len(candidate_generator.FILE_PREFIX):
            -len(candidate_generator.FILE_SUFFIX)
        ]
        if (
            not middle.isdigit()
            or int(middle) <= 0
            or name != (
                f"{candidate_generator.FILE_PREFIX}{int(middle):04d}"
                f"{candidate_generator.FILE_SUFFIX}"
            )
        ):
            raise ValueError(f"non-canonical English candidate shard name: {path}")
        root = path.parent.resolve()
        grouped.setdefault(root, []).append(path.resolve())
    return grouped


def _validated_sources(
    stack: ExitStack,
    paths: Iterable[Path],
    *,
    external_dupe_roots: Iterable[Path],
) -> List[Dict[str, Any]]:
    """Lock and validate complete generation roots before yielding any row."""
    grouped = _group_canonical_sources(paths)
    validated: List[Dict[str, Any]] = []
    requested_dupes = list(external_dupe_roots)
    for root in sorted(grouped):
        lease = stack.enter_context(
            generation_manifest.generation_run_lock(root, blocking=False)
        )
        dupe_roots = candidate_generator.validate_explicit_dupe_roots(
            requested_dupes,
            active_output_dir=root,
        )
        validated_root = (
            candidate_generator.validate_generation_root_for_admission_snapshot(
                root,
                external_dupe_roots=dupe_roots,
                _run_lease=lease,
            )
        )
        manifest = candidate_generator._validated_generation_manifest(
            validated_root,
            _run_lease=lease,
        )
        canonical = {
            shard.path.resolve(): shard
            for shard in validated_root.shards
        }
        for requested in sorted(set(grouped[root])):
            if requested not in canonical:
                raise ValueError(
                    f"requested shard is not part of the validated root: {requested}"
                )
            shard = canonical[requested]
            validated.append({
                "path": shard.path,
                "lease": lease,
                "manifest": manifest,
                "validated_root": validated_root,
                "shard": shard,
            })
    return validated


def _write_audit(handle, event: Dict[str, Any]) -> None:
    if handle is None:
        return
    handle.write(json.dumps(event, sort_keys=True) + "\n")
    handle.flush()


def _tree_path_key(path: os.PathLike[str] | str) -> str:
    """Canonical key for containment checks, including final symlinks."""
    resolved = os.path.realpath(os.path.abspath(os.fspath(path)))
    return unicodedata.normalize("NFC", os.path.normcase(resolved)).casefold()


def _path_is_within(path: os.PathLike[str] | str, root: Path) -> bool:
    path_key = _tree_path_key(path)
    root_key = _tree_path_key(root)
    try:
        return os.path.commonpath((path_key, root_key)) == root_key
    except ValueError:
        return False


def _validate_transaction_paths(
    seed_path: Path,
    out_path: Path,
    sources: Iterable[Path],
    dupe_roots: Iterable[Path],
    audit_log: Optional[str],
    diagnostic_inputs: Iterable[Path] = (),
) -> None:
    """Reject paths that could mutate manifest-bound inputs or output JSON."""
    source_paths = list(sources)
    protected_roots = {
        path.parent.resolve() for path in source_paths
    }
    protected_roots.update(root.resolve() for root in dupe_roots)

    protected_files: List[Tuple[os.PathLike[str] | str, str]] = [
        (out_path, "--out"),
        (seed_path, "--seed"),
    ]
    protected_files.extend(
        (path, f"candidate source {path}") for path in source_paths
    )
    diagnostic_paths = list(diagnostic_inputs)
    protected_files.extend(
        (path, f"diagnostic input {path}") for path in diagnostic_paths
    )
    if verified_dataset_paths_alias(out_path, seed_path):
        raise ValueError(
            "--out aliases --seed; verified admission requires disjoint "
            "input and publication paths"
        )
    # Containment catches lexical and symlink spellings inside a generation
    # root, but a hard link outside that tree has a different resolved path.
    # Reject it explicitly so inputs and destinations remain disjoint under
    # every supported alias class, matching strict-C admission.
    for source in source_paths:
        if verified_dataset_paths_alias(out_path, source):
            raise ValueError(f"--out aliases candidate source {source}")
        if verified_dataset_paths_alias(seed_path, source):
            raise ValueError(f"--seed aliases candidate source {source}")
    for diagnostic in diagnostic_paths:
        if verified_dataset_paths_alias(out_path, diagnostic):
            raise ValueError(f"--out aliases diagnostic input {diagnostic}")
        if verified_dataset_paths_alias(seed_path, diagnostic):
            raise ValueError(f"--seed aliases diagnostic input {diagnostic}")
    if audit_log is not None:
        for path, label in protected_files:
            if verified_dataset_paths_alias(audit_log, path):
                raise ValueError(
                    f"--audit-log aliases {label}; refusing to append JSONL "
                    "into a verified dataset or candidate input"
                )

    guarded = [(seed_path, "--seed"), (out_path, "--out")]
    if audit_log is not None:
        guarded.append((audit_log, "--audit-log"))
    for path, label in guarded:
        for root in protected_roots:
            if _path_is_within(path, root):
                raise ValueError(
                    f"{label} must be outside manifest-bound generation root "
                    f"{root}"
                )


def _iter_protected_tree_entries(roots: Iterable[Path]) -> Iterator[Path]:
    """Yield every entry whose inode an append log must not share."""
    for root in sorted({path.resolve() for path in roots}):
        if root.is_dir():
            for directory, dirnames, filenames in os.walk(
                root, followlinks=False
            ):
                for name in (*dirnames, *filenames):
                    yield Path(directory) / name
        else:
            yield root


def _diagnostic_exclusions_from_args(args) -> Optional[DiagnosticExclusionSet]:
    """Load the optional complete diagnostic exclusion surface."""
    pilot_paths = list(getattr(args, "exclude_pilot", []) or [])
    source_paths = list(
        getattr(args, "diagnostic_source_corpus", []) or []
    )
    if bool(pilot_paths) != bool(source_paths):
        raise ValueError(
            "--exclude-pilot and --diagnostic-source-corpus must be supplied together"
        )
    if not pilot_paths:
        return None
    return load_diagnostic_exclusion_set(
        pilot_paths,
        source_paths,
        candidate_fingerprint,
    )


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Promote oracle-checked English candidates into a verified worker dataset.")
    parser.add_argument("--seed", required=True,
                        help="Existing verified English dataset used as the starting corpus.")
    parser.add_argument("--out", required=True,
                        help="Worker verified English dataset to write.")
    parser.add_argument("--source", action="append", required=True,
                        help="English candidate JSONL file or glob. Repeatable.")
    parser.add_argument(
        "--dupe-root",
        action="append",
        default=[],
        help="External novelty-dedupe root used by the generation run. "
             "Repeat exactly as needed to reproduce its manifest-bound state.",
    )
    parser.add_argument(
        "--exclude-pilot",
        action="append",
        default=[],
        help=(
            "Versioned diagnostic pilot whose exact source fingerprints must "
            "not enter the training corpus. Repeatable."
        ),
    )
    parser.add_argument(
        "--diagnostic-source-corpus",
        action="append",
        default=[],
        help=(
            "Source corpus used to resolve every excluded diagnostic "
            "fingerprint to its stable generator coordinate. Repeatable."
        ),
    )
    parser.add_argument("--target", type=int, default=0,
                        help="Stop once output reaches this count. 0 = no target.")
    parser.add_argument("--max-new", type=int, default=100,
                        help="Maximum newly promoted samples this run. 0 = no cap.")
    parser.add_argument(
        "--max-per-structure",
        type=int,
        default=0,
        help=(
            "Maximum final rows for any canonical structure. Existing seed "
            "rows are preserved; forms already at or above the limit admit "
            "no new rows. 0 = no cap."
        ),
    )
    parser.add_argument("--save-every", type=int, default=50,
                        help="Atomically save after this many new promotions.")
    parser.add_argument("--audit-log",
                        help="Append JSONL promotion/rejection events here.")
    parser.add_argument("--allow-no-check", action="store_true",
                        help="Allow locally-valid template candidates without a machine-checkable _check.")
    parser.add_argument("--allow-no-citation", action="store_true",
                        help="Do not require formal citation language in the thought gate.")
    args = parser.parse_args(argv)
    if args.max_per_structure < 0:
        parser.error("--max-per-structure must be nonnegative")
    if args.allow_no_check:
        parser.error(
            "--allow-no-check cannot mint current verified v2 data; use a "
            "separate explicitly unverified conversion path"
        )

    seed_path = Path(args.seed)
    out_path = Path(args.out)
    sources = expand_sources(args.source)
    dupe_roots = [Path(value) for value in args.dupe_root]
    diagnostic_exclusions = _diagnostic_exclusions_from_args(args)
    diagnostic_inputs = (
        diagnostic_exclusions.input_paths
        if diagnostic_exclusions is not None
        else ()
    )
    _group_canonical_sources(sources)
    _validate_transaction_paths(
        seed_path,
        out_path,
        sources,
        dupe_roots,
        args.audit_log,
        diagnostic_inputs,
    )
    with verified_dataset_transaction_lock(out_path):
        return _main_locked(
            args,
            seed_path,
            out_path,
            sources=sources,
            dupe_roots=dupe_roots,
            diagnostic_exclusions=diagnostic_exclusions,
        )


def _main_locked(
    args,
    seed_path: Path,
    out_path: Path,
    *,
    sources: Optional[List[Path]] = None,
    dupe_roots: Optional[List[Path]] = None,
    diagnostic_exclusions: Optional[DiagnosticExclusionSet] = None,
) -> int:
    """Run one complete admission transaction while the destination is locked."""
    if sources is None:
        sources = expand_sources(args.source)
    if dupe_roots is None:
        dupe_roots = [Path(value) for value in args.dupe_root]
    if diagnostic_exclusions is None:
        diagnostic_exclusions = _diagnostic_exclusions_from_args(args)
    diagnostic_inputs = (
        diagnostic_exclusions.input_paths
        if diagnostic_exclusions is not None
        else ()
    )
    # Preserve source-contract failure ordering: malformed standalone files are
    # rejected as such before directory-containment policy is evaluated.
    _group_canonical_sources(sources)
    _validate_transaction_paths(
        seed_path,
        out_path,
        sources,
        dupe_roots,
        args.audit_log,
        diagnostic_inputs,
    )
    data = (
        load_verified_dataset(str(out_path))
        if out_path.exists()
        else load_verified_dataset(str(seed_path))
    )
    if diagnostic_exclusions is not None:
        for index, item in enumerate(data):
            sample = _sample_payload(item)
            if sample_key(sample) in diagnostic_exclusions.source_fingerprints:
                raise ValueError(
                    f"existing row {index} overlaps a diagnostic fingerprint"
                )
            if source_coordinate(sample) in \
                    diagnostic_exclusions.source_coordinates:
                raise ValueError(
                    f"existing row {index} overlaps a diagnostic source coordinate"
                )
            verification = sample.get("verification")
            source = (
                verification.get("source")
                if isinstance(verification, Mapping)
                else None
            )
            if (
                not isinstance(source, Mapping)
                or source.get("diagnostic_exclusions_sha256")
                != diagnostic_exclusions.binding_sha256
            ):
                raise ValueError(
                    f"existing row {index} does not bind the active "
                    "diagnostic exclusion set"
                )
    seen = {sample_key(item) for item in data}
    seen_novelty: Dict[str, set[str]] = {
        "structural": set(),
        "semantic": set(),
    }
    structure_counts: Counter[str] = Counter()
    unclassified_seed_structures = 0
    for item in data:
        sample = _sample_payload(item)
        try:
            structure = sample_skeleton(sample)
            structure_counts[structure] += 1
            seen_novelty["structural"].add(structure)
            seen_novelty["semantic"].add(
                novelty_key(
                    sample,
                    dedup_mode="semantic",
                    structural_key=structure,
                )
            )
        except (KeyError, TypeError, ValueError):
            # Historical semantic-only rows predate stable structural metadata.
            # They remain fingerprint-deduped but cannot manufacture a key.
            unclassified_seed_structures += 1
    target = args.target if args.target > 0 else None
    max_new = args.max_new if args.max_new > 0 else None
    max_per_structure = (
        args.max_per_structure if args.max_per_structure > 0 else None
    )
    initial_structure_counts = structure_counts.copy()
    promoted_structure_counts: Counter[str] = Counter()

    audit_handle = None
    promoted = 0
    checked = 0
    skipped_existing = 0
    rejected: Dict[str, int] = {}

    try:
        with ExitStack() as source_stack:
            bound_sources = _validated_sources(
                source_stack,
                sources,
                external_dupe_roots=dupe_roots,
            )
            _validate_transaction_paths(
                seed_path,
                out_path,
                sources,
                dupe_roots,
                args.audit_log,
                diagnostic_inputs,
            )
            if args.audit_log:
                roots = {path.parent.resolve() for path in sources}
                roots.update(root.resolve() for root in dupe_roots)
                roots.update(diagnostic_inputs)
                audit_handle = open_disjoint_append_log(
                    args.audit_log,
                    protected_paths=_iter_protected_tree_entries(roots),
                )
            for bound_source in bound_sources:
                path = bound_source["path"]
                manifest = bound_source["manifest"]
                shard = bound_source["shard"]
                validated_root = bound_source["validated_root"]
                source_provenance = {
                    "path": str(path),
                    "generation_manifest_sha256": manifest["manifest_sha256"],
                    "shard_sha256": shard.sha256,
                    "shard_size": shard.size,
                }
                if diagnostic_exclusions is not None:
                    source_provenance["diagnostic_exclusions_sha256"] = (
                        diagnostic_exclusions.binding_sha256
                    )
                dedup_mode = str(manifest["dedup_mode"])
                for validated_row in shard.rows:
                    lineno = validated_row.line_number
                    row = (
                        candidate_generator._materialize_validated_candidate_row(
                            validated_root,
                            validated_row,
                            _run_lease=bound_source["lease"],
                        )
                    )
                    if target is not None and len(data) >= target:
                        break
                    if max_new is not None and promoted >= max_new:
                        break

                    key = validated_row.fingerprint
                    event = {
                        "path": str(path),
                        "line": lineno,
                        "sample_key": key,
                        "topic": row.get("topic"),
                        "admitted": False,
                        "failure_kind": None,
                    }
                    if key in seen:
                        skipped_existing += 1
                        event["failure_kind"] = "duplicate"
                        _write_audit(audit_handle, event)
                        continue
                    if diagnostic_exclusions is not None:
                        if key in diagnostic_exclusions.source_fingerprints:
                            kind = "diagnostic_source_fingerprint"
                            rejected[kind] = rejected.get(kind, 0) + 1
                            event["failure_kind"] = kind
                            _write_audit(audit_handle, event)
                            continue
                        if source_coordinate(row) in \
                                diagnostic_exclusions.source_coordinates:
                            kind = "diagnostic_source_coordinate"
                            rejected[kind] = rejected.get(kind, 0) + 1
                            event["failure_kind"] = kind
                            _write_audit(audit_handle, event)
                            continue

                    structure = validated_row.structural_key
                    novelty = novelty_key(
                        row,
                        dedup_mode=dedup_mode,
                        structural_key=structure,
                    )
                    event["structural_key"] = structure
                    event["dedup_mode"] = dedup_mode
                    event["novelty_key"] = novelty
                    if novelty in seen_novelty[dedup_mode]:
                        kind = (
                            "duplicate_structure"
                            if dedup_mode == "structural"
                            else "duplicate_semantic_instantiation"
                        )
                        rejected[kind] = rejected.get(kind, 0) + 1
                        event["failure_kind"] = kind
                        _write_audit(audit_handle, event)
                        continue

                    if (
                        max_per_structure is not None
                        and structure_counts[structure] >= max_per_structure
                    ):
                        kind = "structure_quota_reached"
                        rejected[kind] = rejected.get(kind, 0) + 1
                        event["failure_kind"] = kind
                        event["structure_count"] = structure_counts[structure]
                        event["max_per_structure"] = max_per_structure
                        _write_audit(audit_handle, event)
                        continue

                    checked += 1
                    if not isinstance(row.get("_check"), dict):
                        kind = "missing_machine_check"
                        rejected[kind] = rejected.get(kind, 0) + 1
                        event["failure_kind"] = kind
                        _write_audit(audit_handle, event)
                        continue

                    errors = list(validated_row.validation_errors)
                    thought_gate = candidate_generator.verify_thought(
                        row.get("thought", ""),
                        require_citation=not args.allow_no_citation,
                    )
                    if not thought_gate["passed"]:
                        for error in thought_gate["errors"]:
                            if error not in errors:
                                errors.append(error)
                    if not validated_row.validation_valid or errors:
                        kind = "validation_failed"
                        rejected[kind] = rejected.get(kind, 0) + 1
                        event["failure_kind"] = kind
                        event["errors"] = errors
                        _write_audit(audit_handle, event)
                        continue

                    sample = verified_sample_from_candidate(
                        row,
                        source=source_provenance,
                        line=lineno,
                    )
                    data.append(sample)
                    seen.add(key)
                    seen_novelty["structural"].add(structure)
                    seen_novelty["semantic"].add(
                        novelty
                        if dedup_mode == "semantic"
                        else novelty_key(
                            row,
                            dedup_mode="semantic",
                            structural_key=structure,
                        )
                    )
                    structure_counts[structure] += 1
                    promoted_structure_counts[structure] += 1
                    promoted += 1
                    event["admitted"] = True
                    _write_audit(audit_handle, event)

                    if args.save_every > 0 and promoted % args.save_every == 0:
                        write_verified_dataset_atomic(str(out_path), data)
                if target is not None and len(data) >= target:
                    break
                if max_new is not None and promoted >= max_new:
                    break
    finally:
        if audit_handle is not None:
            audit_handle.close()

    write_verified_dataset_atomic(str(out_path), data)
    print(json.dumps({
        "out": str(out_path),
        "sources": len(sources),
        "final_count": len(data),
        "new_promoted": promoted,
        "checked": checked,
        "skipped_existing": skipped_existing,
        "diagnostic_exclusions_sha256": (
            diagnostic_exclusions.binding_sha256
            if diagnostic_exclusions is not None
            else None
        ),
        "diagnostic_source_fingerprints": (
            len(diagnostic_exclusions.source_fingerprints)
            if diagnostic_exclusions is not None
            else 0
        ),
        "diagnostic_source_coordinates": (
            len(diagnostic_exclusions.source_coordinates)
            if diagnostic_exclusions is not None
            else 0
        ),
        "unclassified_seed_structures": unclassified_seed_structures,
        "max_per_structure": max_per_structure or 0,
        "initial_classified_samples": sum(initial_structure_counts.values()),
        "initial_unique_structures": len(initial_structure_counts),
        "initial_structures_at_or_over_limit": (
            sum(
                count >= max_per_structure
                for count in initial_structure_counts.values()
            )
            if max_per_structure is not None
            else 0
        ),
        "new_unique_structures": len(promoted_structure_counts),
        "new_structural_n_eff": candidate_generator.inverse_simpson(
            promoted_structure_counts
        ),
        "new_max_structure_count": max(
            promoted_structure_counts.values(), default=0
        ),
        "final_classified_samples": sum(structure_counts.values()),
        "final_unique_structures": len(structure_counts),
        "final_structural_n_eff": candidate_generator.inverse_simpson(
            structure_counts
        ),
        "final_max_structure_count": max(structure_counts.values(), default=0),
        "rejected": rejected,
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
