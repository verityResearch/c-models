#!/usr/bin/env python3
"""Run the repo-owned Pyright configuration.

This wrapper pins the Pyright version used by local audits so editor snapshots
can be compared to a known repo baseline instead of a user's global Pylance
settings.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


PYRIGHT_VERSION = "1.1.411"


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def build_command(*, output_json: bool) -> list[str]:
    cmd = [
        "npx",
        "--yes",
        f"pyright@{PYRIGHT_VERSION}",
        "--pythonpath",
        sys.executable,
        "-p",
        "pyrightconfig.json",
    ]
    if output_json:
        cmd.append("--outputjson")
    return cmd


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-json",
        type=Path,
        help="Write Pyright JSON output to this path instead of stdout.",
    )
    args = parser.parse_args(argv)

    root = _repo_root()
    config = root / "pyrightconfig.json"
    if not config.exists():
        print(f"ERROR missing {config}", file=sys.stderr)
        return 2

    cmd = build_command(output_json=args.output_json is not None)
    try:
        result = subprocess.run(
            cmd,
            cwd=root,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
        )
    except FileNotFoundError:
        print("ERROR npx not found; install Node/npm or run pyright directly.", file=sys.stderr)
        return 127

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(result.stdout, encoding="utf-8")
    else:
        print(result.stdout, end="")
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
