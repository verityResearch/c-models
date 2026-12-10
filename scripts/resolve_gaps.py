import asyncio
import os
import sys
import argparse
import subprocess

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_BASE_URL = "http://localhost:3000"


def default_base_url() -> str:
    return (
        os.getenv("RESOLVE_GAPS_BASE_URL")
        or os.getenv("PROMPT_BASE_URL")
        or DEFAULT_BASE_URL
    )


# SECURITY (sp MATERIAL finding): build an argv LIST and run via subprocess.run WITHOUT a shell, so
# shell metacharacters in --api-key/--base-url cannot inject commands. The previous a shell f"... {api_key}
# ... {base_url}") was a shell-injection vector (e.g. --api-key 'x; rm -rf $HOME') AND leaked the api_key to
# stdout via the "Executing: {cmd}" print. The key is now passed as a single argv element and never printed.
# The API key is passed to the child via OPENAI_API_KEY in the ENV, never on argv (codex audit /
# fable5 LOW #16, 2026-07-02): a `--api-key <secret>` child argv is visible to any local user via
# `ps` / `/proc/<pid>/cmdline` for the whole (long) generation run. main.py falls back to
# OPENAI_API_KEY when --api-key is absent, so the env hand-off is transparent.
async def resolve_c_gaps(api_key, base_url):
    print("--- Resolving C Gaps ---")
    target = 1000  # High target to ensure all coverage gaps are filled
    strict_root = os.path.join(_REPO_ROOT, "strict_c_pipeline")
    env = {**os.environ, "PYTHONPATH": strict_root, "OPENAI_API_KEY": api_key}
    args = [sys.executable, os.path.join(strict_root, "main.py"),
            "--target", str(target), "--concurrency", "1",
            "--output", os.path.join(strict_root, "data", "verified", "dataset.json"),
            "--target-per-topic", "1",
            "--base-url", base_url]
    print(f"Executing: {sys.executable} strict_c_pipeline/main.py --target {target} "
          f"--base-url {base_url} (api-key via env, redacted)")
    subprocess.run(args, env=env, check=True)


async def resolve_eng_gaps(api_key, base_url):
    print("\n--- Resolving English Gaps ---")
    target = 1000  # High target to ensure all coverage gaps are filled
    english_root = os.path.join(_REPO_ROOT, "english_meaning_pipeline")
    env = {**os.environ, "PYTHONPATH": english_root, "OPENAI_API_KEY": api_key}
    args = [sys.executable, os.path.join(english_root, "main.py"),
            "--target", str(target), "--concurrency", "1",
            "--output", os.path.join(english_root, "data", "verified", "high_fidelity_eng_gold.json"),
            "--target-per-topic", "1",
            "--base-url", base_url]
    print(f"Executing: {sys.executable} english_meaning_pipeline/main.py --target {target} "
          f"--base-url {base_url} (api-key via env, redacted)")
    subprocess.run(args, env=env, check=True)


_GOLD_TARGETS = [
    os.path.join(_REPO_ROOT, "strict_c_pipeline", "data", "verified", "dataset.json"),
    os.path.join(_REPO_ROOT, "english_meaning_pipeline", "data", "verified", "high_fidelity_eng_gold.json"),
]


def _backup_existing_gold():
    """Timestamped .bak of each existing gold file before a regenerating run (codex#10).

    The gold datasets are gitignored + irreplaceable; this run drives generation straight at them
    with no git recovery, so leave a recoverable copy first (mirrors purge_python_data's H4 guard).
    """
    import shutil
    import time
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    for path in _GOLD_TARGETS:
        if os.path.exists(path):
            backup = f"{path}.bak-{stamp}"
            shutil.copy2(path, backup)
            print(f"Backup written: {backup}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Regenerate the high-fidelity C + English gold datasets to fill coverage gaps. "
                    "This DRIVES GENERATION at the irreplaceable gold files -- guarded behind --confirm.")
    parser.add_argument("--api-key", required=True)
    parser.add_argument("--base-url", default=default_base_url())
    parser.add_argument("--dry-run", action="store_true",
                        help="Print what would run (targets + base-url) and exit without generating.")
    parser.add_argument("--confirm", action="store_true",
                        help="Required to actually regenerate gold; writes a timestamped .bak of each "
                             "existing gold file first.")
    args = parser.parse_args()

    # codex#10: refuse to mutate irreplaceable gold by accident. Require an explicit --confirm; back up
    # first. --dry-run always wins (never generates).
    if args.dry_run or not args.confirm:
        print("resolve_gaps targets (would regenerate at base-url "
              f"{args.base_url}):")
        for path in _GOLD_TARGETS:
            print(f"  {path}{'  (exists)' if os.path.exists(path) else '  (new)'}")
        if args.dry_run:
            print("[dry-run] nothing generated.")
            sys.exit(0)
        print("error: pass --confirm to regenerate gold (a .bak of each existing gold is written first), "
              "or --dry-run to preview.", file=sys.stderr)
        sys.exit(1)

    _backup_existing_gold()
    asyncio.run(resolve_c_gaps(args.api_key, args.base_url))
    asyncio.run(resolve_eng_gaps(args.api_key, args.base_url))
