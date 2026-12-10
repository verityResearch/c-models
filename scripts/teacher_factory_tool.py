"""Bounded access to trusted generation factories, without oracle execution."""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def registry(domain: str) -> dict:
    """Reuse the same pure factories as the diagnostic task builder."""
    if domain == "strict_c":
        from all_families import ALL_FAMILIES
        factories = ALL_FAMILIES
    elif domain == "english":
        path = str(ROOT / "english_meaning_pipeline/scripts")
        if path not in sys.path:
            sys.path.insert(0, path)
        from english_families import ENGLISH_FAMILIES
        factories = ENGLISH_FAMILIES
    else:
        raise ValueError("Unknown domain")
    result = {factory.__name__: factory for factory in factories}
    if len(result) != len(factories):
        raise ValueError("Ambiguous family names")
    return result


def generate(domain: str, family: str, index: int, complexity: int = 3) -> dict:
    """Produce one inspectable example, never a verified training record."""
    if type(index) is not int or not 917000 <= index < 927000:
        raise ValueError("Index outside diagnostic range")
    if type(complexity) is not int or not 1 <= complexity <= 3:
        raise ValueError("Complexity outside 1..3")
    factory = registry(domain).get(family)
    if factory is None:
        raise ValueError("Unregistered family")
    source = Path(inspect.getsourcefile(factory)).resolve(strict=True)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    kwargs = {"complexity": complexity} if "complexity" in inspect.signature(factory).parameters else {}
    row = factory(index, **kwargs)
    fields = ("instruction", "code", "testbench") if domain == "strict_c" else ("instruction", "response")
    example = {key: row[key] for key in fields if key in row}
    if not example.get("instruction") or any(not isinstance(value, str) for value in example.values()):
        raise ValueError("Malformed factory text")
    if len(json.dumps(example).encode()) > 128 * 1024:
        raise ValueError("Factory output exceeds tool limit")
    if hashlib.sha256(source.read_bytes()).hexdigest() != digest:
        raise ValueError("Factory source changed during generation")
    return {"domain": domain, "family": family, "index": index,
            "complexity_requested": complexity, "complexity_supported": bool(kwargs),
            "source": str(source.relative_to(ROOT)), "source_sha256": digest,
            "example": example, "verified": False, "training_eligible": False,
            "scope": "factory_reference_only_no_oracle_execution"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain", choices=("english", "strict_c"))
    parser.add_argument("--family")
    parser.add_argument("--index", type=int, default=917000)
    parser.add_argument("--complexity", type=int, default=3)
    args = parser.parse_args()
    value = (generate(args.domain, args.family, args.index, args.complexity) if args.family
             else {"domain": args.domain, "families": sorted(registry(args.domain))})
    print(json.dumps(value, ensure_ascii=True, allow_nan=False))


if __name__ == "__main__":
    main()
