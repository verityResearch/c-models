"""Conservative analyzer-backed structural keys for Strict-C candidates."""
import hashlib
import json
import re


def _blank_comments(source):
    """Blank C comments while preserving literals, newlines and source length."""
    out = list(source)
    state = "code"
    index = 0
    while index < len(source):
        char = source[index]
        following = source[index + 1] if index + 1 < len(source) else ""
        if state == "code":
            if char == '"':
                state = "string"
            elif char == "'":
                state = "char"
            elif char == "/" and following == "/":
                out[index] = out[index + 1] = " "
                state = "line_comment"
                index += 1
            elif char == "/" and following == "*":
                out[index] = out[index + 1] = " "
                state = "block_comment"
                index += 1
        elif state in ("string", "char"):
            if char == "\\":
                index += 1
            elif (state == "string" and char == '"') or (state == "char" and char == "'"):
                state = "code"
        elif state == "line_comment":
            if char in "\r\n":
                state = "code"
            else:
                out[index] = " "
        else:
            if char == "*" and following == "/":
                out[index] = out[index + 1] = " "
                state = "code"
                index += 1
            elif char not in "\r\n":
                out[index] = " "
        index += 1
    return "".join(out) if state != "block_comment" else None


def _has_only_simple_includes(source, *, blank_noncode, physical_lines):
    """Allow ordinary includes; retain exact identity for all other directives."""
    for line in physical_lines(blank_noncode(source)):
        stripped = line.lstrip(" \t")
        if not stripped.startswith(("#", "%:")):
            continue
        if (not re.match(r"^(?:#|%:)[ \t]*include[ \t]*[<\"]", stripped)
                or line.rstrip("\r\n").endswith("\\")):
            return False
    return True


def _digest(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"),
                     ensure_ascii=True, allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def _canonical_translation_unit(source):
    try:
        import pycparser
        from pycparser import CParser, c_ast, c_generator
        from .forced_edge_state import AID_NAMES, PARSE_AIDS
        from .engine import _blank_preprocessor_directives, _c_physical_lines, blank_noncode
        if pycparser.__version__ != "2.23" or not isinstance(source, str) or len(source) > 65536:
            return None
        if not _has_only_simple_includes(
                source, blank_noncode=blank_noncode, physical_lines=_c_physical_lines):
            return None
        prepared = _blank_comments(_blank_preprocessor_directives(source))
        if prepared is None:
            return None
        tree = CParser().parse(PARSE_AIDS + prepared)
        active = c_ast.FileAST(tree.ext[len(AID_NAMES):])
        generated = c_generator.CGenerator().visit(active)
        # Canonical output must itself remain parseable under the same analyzer.
        CParser().parse(PARSE_AIDS + generated)
        return generated
    except (ImportError, ValueError, TypeError, AttributeError, RecursionError):
        return None
    except Exception as error:
        if type(error).__name__ == "ParseError":
            return None
        raise


def candidate_structural_key(candidate):
    """Canonicalize parsed C; unsupported candidates retain exact identity."""
    if not isinstance(candidate, dict):
        raise ValueError("Strict-C candidate must be an object")
    code = _canonical_translation_unit(candidate.get("code"))
    testbench = _canonical_translation_unit(candidate.get("testbench"))
    if code is None or testbench is None:
        normalized = candidate
    else:
        normalized = dict(candidate)
        normalized["code"] = code
        normalized["testbench"] = testbench
        for field in ("instruction", "evidence"):
            if isinstance(normalized.get(field), str):
                normalized[field] = " ".join(normalized[field].split()).casefold()
    return _digest({"domain": "strict_c", "candidate": normalized})
