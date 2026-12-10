#!/usr/bin/env python3
"""Read bounded Strict-C candidates on stdin and emit analyzer-backed keys."""
import json
import sys

from src.verification.structural_dedup import candidate_structural_key


def main():
    rows = json.load(sys.stdin)
    if (not isinstance(rows, list) or len(rows) > 1000
            or any(not isinstance(row, dict) or set(row) != {"id", "candidate"}
                   or not isinstance(row["id"], str) for row in rows)
            or len({row["id"] for row in rows}) != len(rows)):
        raise ValueError("Expected up to 1000 uniquely identified Strict-C candidates")
    print(json.dumps({row["id"]: candidate_structural_key(row["candidate"])
                      for row in rows}, sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    main()
