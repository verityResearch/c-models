#!/usr/bin/env python3
"""Repair topic-41 samples whose prompt hides descriptor constants."""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Iterable, MutableMapping


TOPIC = (
    "Undefined Behavior Cartography: Distinguishing implementation-defined "
    "from undefined behavior"
)
WIDTH_RE = re.compile(r"const int width = (\d+);")
AMOUNT_RE = re.compile(
    r"int amount = \(s \+ \(int\)i \* (\d+) \+ (\d+)\) % (\d+);"
)


def _records_from_payload(payload: Any) -> Iterable[MutableMapping[str, Any]]:
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict) and isinstance(payload.get("samples"), list):
        return payload["samples"]
    return []


def _quad(record: MutableMapping[str, Any]) -> Dict[str, Any]:
    q = record.get("quadruplet", record)
    return q if isinstance(q, dict) else {}


def _append_sentence(text: str, sentence: str) -> str:
    text = text.rstrip()
    if not text:
        return sentence
    if text.endswith("."):
        return f"{text} {sentence}"
    return f"{text}. {sentence}"


def _repair_quad(q: Dict[str, Any]) -> bool:
    if q.get("topic") != TOPIC:
        return False

    code = str(q.get("code", ""))
    changed = False

    instruction = str(q.get("instruction", ""))
    normalized = instruction.replace("a 8-bit shift-count bound",
                                     "an 8-bit shift-count bound")
    if normalized != instruction:
        instruction = normalized
        q["instruction"] = instruction
        changed = True

    reasoning = str(q.get("reasoning", ""))
    normalized = reasoning.replace("a 8-bit shift-count bound",
                                   "an 8-bit shift-count bound")
    if normalized != reasoning:
        reasoning = normalized
        q["reasoning"] = reasoning
        changed = True

    width_match = WIDTH_RE.search(code)
    if width_match is not None:
        width = width_match.group(1)
        phrase = f"{width}-bit shift-count bound"
        if phrase not in instruction:
            instruction = _append_sentence(
                instruction,
                f"Use {_article(width)} {phrase} for left-shift and right-shift descriptors.",
            )
            q["instruction"] = instruction
            changed = True
        if phrase not in reasoning:
            reasoning = _append_sentence(
                reasoning,
                f"The classifier compares shift counts against the explicit {phrase}.",
            )
            q["reasoning"] = reasoning
            changed = True

    amount_match = AMOUNT_RE.search(code)
    if amount_match is not None:
        formula = _amount_phrase(*amount_match.groups())
        if formula not in instruction:
            instruction = _append_sentence(
                instruction,
                f"Use descriptor formula {formula}.",
            )
            q["instruction"] = instruction
            changed = True
        if formula not in reasoning:
            q["reasoning"] = _append_sentence(
                reasoning,
                f"Descriptor amounts use {formula}.",
            )
            changed = True

    return changed


def _article(width: str) -> str:
    return "an" if width == "8" else "a"


def _amount_phrase(mul: str, add: str, amod: str) -> str:
    return f"amount=(s+i*{mul}+{add}) mod {amod}"


def repair_records(records: Iterable[MutableMapping[str, Any]]) -> int:
    changed = 0
    for record in records:
        if isinstance(record, MutableMapping) and _repair_quad(_quad(record)):
            changed += 1
    return changed


def repair_json_file(input_path: os.PathLike[str] | str,
                     output_path: os.PathLike[str] | str) -> int:
    src = Path(input_path)
    dst = Path(output_path)
    payload = json.loads(src.read_text(encoding="utf-8"))
    changed = repair_records(_records_from_payload(payload))
    if src.resolve() == dst.resolve():
        _backup_in_place_target(src)
    _atomic_write(dst, json.dumps(payload, indent=2) + "\n")
    return changed


def _backup_in_place_target(path: Path) -> Path:
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    backup = path.with_name(f"{path.name}.bak-{stamp}")
    if backup.exists():
        backup = path.with_name(f"{path.name}.bak-{stamp}.{os.getpid()}")
    shutil.copy2(path, backup)
    return backup


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=str(path.parent),
        text=True,
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except FileNotFoundError:
            pass
        raise


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("input")
    parser.add_argument("output", nargs="?")
    parser.add_argument("--in-place", action="store_true")
    args = parser.parse_args()

    if args.in_place:
        output = args.input
    elif args.output:
        output = args.output
    else:
        parser.error("provide output or --in-place")

    changed = repair_json_file(args.input, output)
    print(f"repaired {changed} topic-41 descriptor prompt rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
