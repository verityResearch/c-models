#!/usr/bin/env python3
"""Denial-only publisher boundary for D-20260829-04.

The V1 governance and reviewer roots are intentionally empty.  Consequently
this command has no production write, signing, key-loading, input-loading, or
network path. Sealed publication mechanics remain unreachable until a later
policy authorizes roots and the complete governed validator boundary.
"""

from __future__ import annotations

import argparse
import sys
from typing import Final, Sequence


GOVERNED_OPERATIONS: Final = (
    "publish",
    "sign",
    "request",
    "accept",
    "revoke",
    "result",
)
DENIAL_MESSAGE: Final = (
    "conversion-review publication is disabled by the V1 policy and empty "
    "governance/reviewer roots"
)


class ProductionPublicationDenied(RuntimeError):
    """The exact V1 policy denies every governed publication operation."""


def refuse_governed_operation(operation: str) -> None:
    """Reject a governed operation without inspecting any of its operands."""
    if operation not in GOVERNED_OPERATIONS:
        raise ValueError(f"unknown governed operation: {operation!r}")
    raise ProductionPublicationDenied(DENIAL_MESSAGE)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Reject conversion-review publication under the disabled V1 "
            "governance policy. Operands are intentionally never inspected."
        ),
        allow_abbrev=False,
    )
    parser.add_argument("operation", choices=GOVERNED_OPERATIONS)
    parser.add_argument(
        "operands",
        nargs=argparse.REMAINDER,
        help="opaque operands rejected without reads",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    try:
        refuse_governed_operation(arguments.operation)
    except ProductionPublicationDenied as exc:
        sys.stderr.write(f"conversion-review publisher denied: {exc}\n")
        return 2
    raise AssertionError("disabled V1 publisher returned unexpectedly")


if __name__ == "__main__":
    raise SystemExit(main())
