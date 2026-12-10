import argparse
import json
import os
import shutil
import sys
import time

# Defensive hardening per sp T01:45Z 6th 10-pass F5: this tool reads AND
# rewrites verified-dataset files; pre-migration it bypassed both
# load_verified_dataset (silent-misread on v2) AND write_verified_dataset_
# atomic (perpetuating bare-array format on rewrite). Worst of the F5 trio
# because of the WRITE-side regression too. Both read + write now SSOT-routed.
_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_HERE)
_SCRIPTS_DIR = _HERE
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)
from verified_dataset_io import (  # noqa: E402
    load_verified_dataset, write_verified_dataset_atomic,
)

# PURGE (agent audit): default in-place targets. Kept as a constant so the
# entry point can be invoked with no args and overridden via --paths.
DEFAULT_TARGETS = [
    "english_meaning_pipeline/data/verified/high_fidelity_eng_gold.json",
    "strict_c_pipeline/data/verified/dataset.json",
    "english_meaning_pipeline/data/verified/dataset.json",
]


def _is_python_sample(item):
    """Return True if the sample looks Python-related."""
    # C gold shape: dict with 'quadruplet' (or bare quadruplet keys).
    # English shape (audit LOW#14): dict with 'sample' — the old heuristic only knew the C
    # shape, so the English DEFAULT_TARGETS were silently no-op'd (yet still rewritten).
    inner = item.get("quadruplet") or item.get("sample") or {}
    topic = inner.get("topic", item.get("topic", ""))
    instruction = inner.get("instruction", item.get("instruction", ""))
    return "python" in str(topic).lower() or "python" in str(instruction).lower()


def purge_python(file_path, confirm=False):
    """Purge Python-related samples from ``file_path``.

    Returns the number of samples that would be (or were) purged, or ``None``
    if the file is missing/unreadable. Writes only when ``confirm`` is True,
    and does so atomically (.tmp + os.replace) per repair_bugfix/run_mutation
    convention so a crash mid-write cannot truncate a production dataset
    (PURGE, agent audit).
    """
    if not os.path.exists(file_path):
        print(f"File not found: {file_path}")
        return None

    try:
        data = load_verified_dataset(file_path)  # v2-tolerant per defensive hardening
    except json.JSONDecodeError:
        print(f"Error decoding JSON in {file_path}")
        return None
    except ValueError as exc:
        # Schema-rejection: surface the SSOT's error message + refuse rather than
        # silently rewriting (mirrors evolve_dataset.py's fail-closed shape).
        print(f"Error: schema rejected in {file_path}: {exc}")
        return None

    original_count = len(data)
    # Purge criteria:
    # 1. Topic contains "Python"
    # 2. Instruction contains "Python" or "python"
    # 3. Response/Code contains obvious Python syntax (though mostly these are C files)
    purged_data = [item for item in data if not _is_python_sample(item)]

    purged_count = original_count - len(purged_data)

    if confirm:
        # Audit H4 (fable5 full-audit 2026-07-02): these targets are gitignored, irreplaceable
        # gold/working datasets with no git recovery — atomic replace protects against truncation
        # but not wrong-content loss. Always leave a timestamped sibling backup of the pre-purge
        # bytes before overwriting.
        backup_path = f"{file_path}.bak-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
        shutil.copy2(file_path, backup_path)
        print(f"Backup written: {backup_path}")
        print(f"Purged {purged_count} Python-related samples from {file_path}")
        # PURGE: atomic SSOT write — preserves the input's schema_version-2
        # wrapper shape instead of regressing v2 to bare-array (sp F5 catch).
        write_verified_dataset_atomic(file_path, purged_data)
    else:
        print(f"[dry-run] Would purge {purged_count} Python-related samples "
              f"from {file_path}")

    return purged_count


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Purge Python-related samples from verified datasets "
                    "(in place).")
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Preview purge counts per file; write nothing.")
    parser.add_argument(
        "--confirm", action="store_true",
        help="Required to actually modify files (ignored with --dry-run).")
    parser.add_argument(
        "--paths", nargs="+", default=None,
        help="Override the default target dataset list.")
    args = parser.parse_args(argv)

    # PURGE (agent audit): refuse to run destructively by accident. Without
    # --dry-run and without --confirm, print usage and exit non-zero.
    if not args.dry_run and not args.confirm:
        parser.print_usage()
        print("error: pass --dry-run to preview or --confirm to modify files",
              file=sys.stderr)
        return 1

    targets = args.paths if args.paths is not None else DEFAULT_TARGETS
    # --dry-run wins over --confirm: never write during a preview.
    confirm = args.confirm and not args.dry_run
    for file_path in targets:
        purge_python(file_path, confirm=confirm)
    return 0


if __name__ == "__main__":
    sys.exit(main())
