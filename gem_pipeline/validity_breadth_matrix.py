"""Fail-closed definition loader for validity-constrained breadth evaluation.

This module validates the *pre-launch* matrix only. It does not generate data,
load a model, score a checkpoint, or invoke the strict-C verifier. A later
execution report must bind its exact matrix digest and every produced
checkpoint before any comparison can be called measured.
"""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import difflib
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import AbstractSet, Any, Callable, cast, Iterator, Mapping, Sequence
import unicodedata

try:
    from . import holdout_v2 as _holdout
    from .checkpoint_metadata import snapshot_regular_file
    from .reasoning_envelope import prompt_with_reasoning_seed
    from .tokenizer import ReasoningTokenizer
except ImportError:  # Repository entry points also import from gem_pipeline/.
    import holdout_v2 as _holdout
    from checkpoint_metadata import snapshot_regular_file
    from reasoning_envelope import prompt_with_reasoning_seed
    from tokenizer import ReasoningTokenizer


SCHEMA_VERSION = 4
MANIFEST_KIND = "validity_constrained_breadth_matrix"
DECISION_ID = "D-20260808-62"
STRATEGY_FINGERPRINT_VERSION = "c-lexical-alpha-v1"
STRATEGY_CATALOG_SCHEMA = "c-strategy-catalog-v1"
TRANSFER_CLASSIFICATION_SCHEMA = "validity-breadth-transfer-classification-v3"
FAMILY_PROVENANCE_SCHEMA = "strict-c-generator-family-replay-v2"
FAMILY_SOURCE_BINDING_PROFILE = "strict-c-generator-family-closure-v1"
FAMILY_CLASSIFICATION_PROFILE = "strict-c-topic-nfkc-casefold-v1"
ORDINARY_CERTIFICATE_PROFILE = "capability_holdout_v2.strict_c"
SUPPLEMENTAL_CERTIFICATE_PROFILE = "validity_breadth_supplemental"
_TRANSFER_CERTIFICATE_PROFILES = {
    ORDINARY_CERTIFICATE_PROFILE,
    SUPPLEMENTAL_CERTIFICATE_PROFILE,
}
INTERFACE_CONTRACT_VERSION = "strict-c-entry-signature-v1"
MUTATION_SPAN_PROFILE = "rejected-line-byte-diff-v1"
AXIS_B_AUTHORITY_SCHEMA = "validity-breadth-axis-b-authority-v2"
AXIS_B_SOURCE_BINDING_PROFILE = "python-import-closure-v1"
REPAIR_READY_SPLIT_SCHEMA = "axis-b-grouped-split-v2"
REPAIR_READY_SPLIT_CONTRACT = "repair-reference-roundtrip-v1"
REPAIR_READY_PREFERENCE_CONTRACT = \
    "proved-minimum-v2-tight-frontier-baseline-group-churn-v1"
REPAIR_DIAGNOSIS_CONTRACT = {
    "schema": "strict-c-localized-repair-v1",
    "response_keys": ["diagnosis", "repaired_code"],
    "diagnosis_keys": ["defect_class", "start_byte", "end_byte"],
    "offset_unit": "utf-8-byte-offset-in-rejected-code",
    "diagnosis_span": "one-nonempty-span-overlapping-any-bound-mutation-site",
    "repaired_code": "complete-c-translation-unit",
}
REPAIR_DIAGNOSIS_CONTRACT_SHA256 = _holdout._canonical_sha256(
    REPAIR_DIAGNOSIS_CONTRACT)
REPAIR_REASONING_HEADROOM = 32

AXIS_B_ROWS = 91
AXIS_B_GROUPS = 42
TRANSFER_ROWS = 100
MIN_UNSEEN_FAMILY_ROWS = 32
MIN_UNSEEN_FAMILIES = 4
MIN_UNSEEN_COMPOSITION_ROWS = 32
PARAPHRASE_ANCHORS = 16
MIN_PARAPHRASE_FAMILIES = 8
PARAPHRASES_PER_ANCHOR = 2
PARAPHRASE_PROFILE = "strict-c-structured-ir-paraphrase-v1"
PARAPHRASE_EVIDENCE_SCHEMA = "validity-breadth-paraphrase-proof-v1"
PARAPHRASE_PROOF_LINEAGES = (
    "structured-ir-roundtrip-a-v1",
    "structured-ir-roundtrip-b-v1",
)
PARAPHRASE_RENDERER_SOURCE_PROFILE = "paraphrase-renderer-source-v1"
PARAPHRASE_IR_SCHEMA = "strict-c-prompt-semantic-ir-v1"
REPAIR_ROWS = 36
REPAIRS_PER_MODE = 6

FAILURE_MODES = (
    "missing_bounds_check",
    "missing_input_validation",
    "off_by_one",
    "signed_overflow",
    "type_unsafe_cast",
    "wrong_arithmetic_op",
)
OUTCOME_TAXONOMY = (
    "pass",
    "compile_error",
    "interface_mismatch",
    "semantic_wrong_output",
    "execution_failure",
    "sanitizer_failure",
    "static_analysis_failure",
    "truncation",
    "infrastructure_failure",
    "unauditable",
)
PRIMARY_VALIDITY_STRATA = (
    "axis_b_in_family_grouped",
    "unseen_family",
    "unseen_composition",
    "paraphrase_all_forms",
)
REQUIRED_GCC_FLAGS = (
    "-std=c11",
    "-Wall",
    "-Wextra",
    "-Werror",
    "-pedantic",
    "-fanalyzer",
)
REQUIRED_ARM_ORDERS = (
    ("control", "treatment"),
    ("treatment", "control"),
)
REQUIRED_TRAINING_SEEDS = (7, 11)

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_GIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_C_TOKEN_RE = re.compile(
    r"""
    (?P<space>\s+)
  | (?P<comment>//[^\n]*|/\*.*?\*/)
  | (?P<string>(?:u8|u|U|L)?"(?:\\.|[^"\\])*"|(?:u|U|L)?'(?:\\.|[^'\\])*')
  | (?P<number>
        (?:0[xX][0-9A-Fa-f]+(?:\.[0-9A-Fa-f]*)?(?:[pP][+-]?\d+)?)
      | (?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?
    )(?:[uUlLfF]+)?
  | (?P<identifier>[A-Za-z_]\w*)
  | (?P<operator>
        >>=|<<=|\+\+|--|->|&&|\|\||<=|>=|==|!=|\+=|-=|\*=|/=|%=|&=|\|=|\^=|<<|>>|##|\.\.\.
      | .
    )
    """,
    re.DOTALL | re.VERBOSE,
)
_C_KEYWORDS = frozenset({
    "_Alignas", "_Alignof", "_Atomic", "_Bool", "_Complex", "_Generic",
    "_Imaginary", "_Noreturn", "_Static_assert", "_Thread_local", "auto",
    "break", "case", "char", "const", "continue", "default", "do",
    "double", "else", "enum", "extern", "float", "for", "goto", "if",
    "inline", "int", "long", "register", "restrict", "return", "short",
    "signed", "sizeof", "static", "struct", "switch", "typedef", "union",
    "unsigned", "void", "volatile", "while",
})
_ENTRY_DEFINITION_RE = re.compile(
    r"(?m)^[ \t]*(?P<signature>"
    r"(?:(?:static|extern|inline|const|volatile|signed|unsigned|short|long)\s+)*"
    r"(?:void|char|int|float|double|_Bool|signed|unsigned|short|long)\s+"
    r"(?P<name>f_\d+)\s*\([^(){};]*\))\s*\{"
)


@dataclass(frozen=True)
class ValidityBreadthMatrixBundle:
    """Immutable, fully joined matrix definition for later execution."""

    manifest_sha256: str
    source_state_sha256: str
    base_checkpoint_path: str
    base_checkpoint_sha256: str
    base_sidecar_path: str
    base_sidecar_sha256: str
    tokenizer_path: str
    tokenizer_sha256: str
    tokenizer_bytes: bytes
    seq_len: int
    reasoning_format: str
    verifier_image_digest: str
    axis_b_rows: tuple[Mapping[str, Any], ...]
    transfer_rows: tuple[Mapping[str, Any], ...]
    paraphrase_rows: tuple[Mapping[str, Any], ...]
    repair_rows: tuple[Mapping[str, Any], ...]
    generation_case_order_sha256: str
    repair_case_order_sha256: str
    training_strategy_fingerprints: frozenset[str]


@dataclass(frozen=True)
class _CertifiedTransferSource:
    """One opened and canonically validated transfer authority pair."""

    profile: str
    dataset_sha256: str
    certificate_sha256: str
    rows: Mapping[str, Mapping[str, Any]]
    entries: Mapping[str, Mapping[str, Any]]


def _exact_keys(value: Mapping[str, Any], expected: set[str], label: str) -> None:
    actual = set(value)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise ValueError(f"{label} keys mismatch: missing={missing}, extra={extra}")


def _nonnegative_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{label} must be a nonnegative integer")
    return value


def _positive_int(value: Any, label: str) -> int:
    value = _nonnegative_int(value, label)
    if value < 1:
        raise ValueError(f"{label} must be a positive integer")
    return value


def _digest_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def repair_materializer_sha256() -> str:
    """Return the live evaluator-side Axis-B/repair builder identity."""
    path = Path(__file__).resolve().parents[1] / \
        "scripts/materialize_validity_breadth_repairs.py"
    if not path.is_file():
        raise ValueError("repair materializer implementation is unavailable")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def axis_b_manifest_validator_sha256() -> str:
    """Return the live Axis-B parent-manifest validator identity."""
    path = Path(__file__).resolve().parents[1] / "scripts/axis_b_manifest.py"
    if not path.is_file():
        raise ValueError("Axis-B manifest validator implementation is unavailable")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def holdout_validator_sha256() -> str:
    """Return the live holdout-v2 validator identity."""
    path = Path(__file__).resolve().parent / "holdout_v2.py"
    if not path.is_file():
        raise ValueError("holdout validator implementation is unavailable")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def repair_split_selector_sha256() -> str:
    """Return the live repair-ready split selector identity."""
    path = Path(__file__).resolve().parent / "axis_b_phase5_ab.py"
    if not path.is_file():
        raise ValueError("repair split selector implementation is unavailable")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def matrix_validator_sha256() -> str:
    """Return the live validity/breadth matrix validator identity."""
    path = Path(__file__).resolve()
    if not path.is_file():
        raise ValueError("matrix validator implementation is unavailable")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _validate_generator_family_projection(
    *,
    case_id: str,
    family: str,
    prompt: str,
    reference: str,
    testbench: str,
    provenance: Mapping[str, Any],
    label: str,
) -> None:
    scripts_root = Path(__file__).resolve().parents[1] / "scripts"
    if str(scripts_root) not in sys.path:
        sys.path.insert(0, str(scripts_root))
    from strict_c_family_authority import validate_family_projection

    validate_family_projection(
        case_id=case_id,
        family=family,
        instruction=prompt,
        code=reference,
        testbench=testbench,
        provenance=provenance,
        label=label,
    )


def _family_authority_module():
    scripts_root = Path(__file__).resolve().parents[1] / "scripts"
    if str(scripts_root) not in sys.path:
        sys.path.insert(0, str(scripts_root))
    import strict_c_family_authority

    return strict_c_family_authority


def _fresh_validate_generator_family_projections(
    rows: Sequence[Mapping[str, Any]],
    expected_source_binding: Mapping[str, Any],
    staged_root: Path,
) -> None:
    """Replay every unseen-family projection in a fresh interpreter."""
    authority = _family_authority_module()
    items = [{
        "case_id": row["case_id"],
        "family": row["family"],
        "instruction": row["prompt"],
        "code": row["reference_code"],
        "testbench": row["testbench"],
        "provenance": row["family_provenance"],
    } for row in rows if row.get("stratum") == "unseen_family"]
    request = {
        "schema": authority.FAMILY_REPLAY_BATCH_SCHEMA,
        "mode": "projection",
        "items": items,
    }
    staged_script = staged_root / "scripts/strict_c_family_authority.py"
    staged_scripts = staged_root / "scripts"
    bootstrap = (
        "import runpy,sys; script=sys.argv[2]; "
        "sys.path.insert(0,sys.argv[1]); "
        "sys.argv=[script,*sys.argv[3:]]; "
        "runpy.run_path(script,run_name='__main__')"
    )
    result = subprocess.run(
        [
            sys.executable,
            "-I", "-S", "-B", "-X", "utf8", "-X",
            f"pycache_prefix={staged_root / '.pycache'}",
            "-c", bootstrap,
            str(staged_scripts), str(staged_script), "--validate-batch",
        ],
        input=json.dumps(request, sort_keys=True),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
        cwd=staged_root,
        env={"LC_ALL": "C"},
    )
    if result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip()
        raise ValueError(f"fresh matrix family replay failed: {detail[-2000:]}")
    try:
        response = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise ValueError("fresh matrix family replay returned malformed JSON") from exc
    if not isinstance(response, Mapping) or set(response) != {
            "schema", "mode", "source_binding", "validated"} \
            or response.get("schema") != authority.FAMILY_REPLAY_BATCH_SCHEMA \
            or response.get("mode") != "projection":
        raise ValueError("fresh matrix family replay response contract is invalid")
    authority.validate_public_family_source_binding(
        response.get("source_binding"), expected=expected_source_binding)
    validated = response.get("validated")
    if not isinstance(validated, list) or len(validated) != len(items):
        raise ValueError("fresh matrix family replay response count is stale")
    expected_ids = [str(item["case_id"]) for item in items]
    actual_ids = []
    for index, item in enumerate(validated):
        if not isinstance(item, Mapping) or set(item) != {"case_id", "provenance"}:
            raise ValueError(
                f"fresh matrix family replay response {index} is malformed")
        actual_ids.append(_holdout._text(
            item.get("case_id"), f"fresh matrix family replay {index}.case_id"))
    if actual_ids != expected_ids:
        raise ValueError("fresh matrix family replay identities are stale")


def _content_bound_text(row: Mapping[str, Any], field: str, label: str) -> str:
    value = _holdout._text(row.get(field), f"{label}.{field}")
    digest = _holdout._sha256(
        row.get(f"{field}_sha256"), f"{label}.{field}_sha256")
    if _digest_text(value) != digest:
        raise ValueError(f"{label}.{field} digest mismatch")
    return value


def source_group_id(topic: int, idx: int, tier: int) -> str:
    """Return the canonical whole-source group identity used by Axis-B."""
    for name, value in (("topic", topic), ("idx", idx), ("tier", tier)):
        _nonnegative_int(value, name)
    return _holdout._canonical_sha256({"idx": idx, "tier": tier, "topic": topic})


def normalized_c_strategy_tokens(code: str) -> tuple[str, ...]:
    """Return the versioned lexical token stream used for strategy comparison.

    This is not a proof of semantic equivalence. Comments vanish, literals
    normalize by kind, C keywords and operators remain, and non-keyword
    identifiers are renamed in first-use order so repeated data-flow names
    remain repeated. The public token stream also lets the execution-report
    consumer recompute token-normalized repair distance without a second,
    potentially divergent C normalizer.
    """
    if not isinstance(code, str) or not code.strip() or "\x00" in code:
        raise ValueError("strategy fingerprint source must be nonempty C text")
    identifiers: dict[str, str] = {}
    normalized: list[str] = []
    for match in _C_TOKEN_RE.finditer(code):
        kind = match.lastgroup
        token = match.group()
        if kind in {"space", "comment"}:
            continue
        if kind == "string":
            normalized.append("STR")
        elif kind == "number":
            normalized.append("NUM")
        elif kind == "identifier" and token not in _C_KEYWORDS:
            normalized.append(identifiers.setdefault(token, f"ID{len(identifiers)}"))
        else:
            normalized.append(token)
    if not normalized:
        raise ValueError("strategy fingerprint source has no C tokens")
    return tuple(normalized)


def strategy_fingerprint(code: str) -> str:
    """Hash the normalized C strategy token stream for anti-collapse metrics."""
    normalized = normalized_c_strategy_tokens(code)
    payload = (STRATEGY_FINGERPRINT_VERSION + "\n" + " ".join(normalized)).encode(
        "utf-8")
    return hashlib.sha256(payload).hexdigest()


def canonical_family_key(value: str) -> str:
    """Normalize a source topic label without permitting cosmetic new families."""
    label = _holdout._text(value, "strict-C family label")
    normalized = " ".join(unicodedata.normalize("NFKC", label).split()).casefold()
    if not normalized:
        raise ValueError("strict-C family label normalizes to empty text")
    return normalized


def strict_c_interface_sha256(prompt: str, code: str, testbench: str) -> str:
    """Bind the exact generated entry signature shared by prompt and oracle."""
    for label, value in (("prompt", prompt), ("code", code),
                         ("testbench", testbench)):
        if not isinstance(value, str) or not value.strip() or "\x00" in value:
            raise ValueError(f"strict-C interface {label} must be nonempty text")
    definitions = list(_ENTRY_DEFINITION_RE.finditer(code))
    if len(definitions) != 1:
        raise ValueError("strict-C reference must define exactly one f_N entry function")
    match = definitions[0]
    name = match.group("name")
    if re.search(rf"\b{re.escape(name)}\b", prompt) is None:
        raise ValueError("strict-C prompt does not bind the reference entry function")
    if re.search(rf"\b{re.escape(name)}\s*\(", testbench) is None:
        raise ValueError("strict-C testbench does not call the reference entry function")
    signature = " ".join(match.group("signature").split())
    return _holdout._canonical_sha256({
        "schema": INTERFACE_CONTRACT_VERSION,
        "entry_function": name,
        "signature": signature,
    })


_CANONICAL_STRICT_C_PROMPT_RE = re.compile(
    r"\AImplement (?P<signature>int f_\d+\(int seed\)): "
    r"(?P<contract>[^\n]+)\Z")
_ANCHOR_BOUNDED_RE = re.compile(
    r"\Areduce the seed modulo (?P<modulus>\d+), build a "
    r"(?P<count>\d+)-item bounded (?P<state>.+) state, apply helpers "
    r"(?P<helpers>[a-z_]+(?:, [a-z_]+){3}), and return the "
    r"modular audit checksum\.\Z")
_ANCHOR_DAG_RE = re.compile(
    r"\Anormalize seed modulo (?P<modulus>\d+), build a "
    r"(?P<count>\d+)-vertex forward-only DAG with an edge i->j exactly when "
    r"(?P<formula>\([^,\n]+\)%\d+) is zero, then return (?P<result>[^.]+)\.\Z")
_ANCHOR_STATE_RE = re.compile(
    r"\Anormalize seed modulo (?P<modulus>\d+), start in state "
    r"(?P<initial>[^,]+), generate (?P<count>\d+) symbols "
    r"(?P<symbol>\([^,]+\)%\d+), update state to "
    r"(?P<update>\([^,]+\)%\d+), "
    r"accumulate (?P<accumulate>[^,]+), and return (?P<result>[^.]+)\.\Z")
_ANCHOR_GRID_RE = re.compile(
    r"\Anormalize seed modulo (?P<modulus>\d+), build a "
    r"(?P<rows>\d+)x(?P<columns>\d+) grid whose non-end cell \(r,c\) is "
    r"blocked when (?P<blocked>\([^,]+\)%\d+) is zero, count paths from the open "
    r"start to the open end using only (?P<moves>[^ ]+) moves, and return "
    r"(?P<result>[^.]+)\.\Z")
_ANCHOR_INTERVAL_RE = re.compile(
    r"\Anormalize seed modulo (?P<modulus>\d+), generate "
    r"(?P<count>\d+) half-open intervals with start=(?P<start>\([^ ]+\)%\d+) and "
    r"length=(?P<length>1\+\([^,]+\)%\d+), insertion-sort them by start, "
    r"merge overlaps, "
    r"and return (?P<result>[^.]+)\.\Z")


def strict_c_prompt_contract(prompt: Any) -> tuple[str, str]:
    """Split the strict one-line anchor grammar without normalizing any bytes."""
    text = _holdout._text(prompt, "strict-C paraphrase anchor prompt")
    match = _CANONICAL_STRICT_C_PROMPT_RE.fullmatch(text)
    if match is None:
        raise ValueError(
            "strict-C paraphrase anchor lacks the canonical Implement signature")
    return match.group("signature"), match.group("contract")


def _helpers(value: str, *, separator: str) -> list[str]:
    helpers = value.split(separator)
    if len(helpers) != 4 or any(
            re.fullmatch(r"[a-z_]+", helper) is None for helper in helpers):
        raise ValueError("paraphrase helper sequence is malformed")
    return helpers


def strict_c_prompt_semantic_ir(prompt: Any) -> dict[str, Any]:
    """Parse one canonical templated prompt into its complete semantic record."""
    signature, contract = strict_c_prompt_contract(prompt)
    base: dict[str, Any] = {
        "schema": PARAPHRASE_IR_SCHEMA,
        "signature": signature,
    }
    match = _ANCHOR_BOUNDED_RE.fullmatch(contract)
    if match is not None:
        helpers = match.group("helpers").split(", ")
        return {
            **base,
            "kind": "bounded_audit",
            "normalization_modulus": int(match.group("modulus")),
            "item_count": int(match.group("count")),
            "state_description": match.group("state"),
            "helpers": _helpers(",".join(helpers), separator=","),
            "result_expression": "modular audit checksum",
        }
    match = _ANCHOR_DAG_RE.fullmatch(contract)
    if match is not None:
        return {
            **base,
            "kind": "dag_layers",
            "normalization_modulus": int(match.group("modulus")),
            "vertex_count": int(match.group("count")),
            "edge_formula": match.group("formula"),
            "result_expression": match.group("result"),
        }
    match = _ANCHOR_STATE_RE.fullmatch(contract)
    if match is not None:
        return {
            **base,
            "kind": "state_checksum",
            "normalization_modulus": int(match.group("modulus")),
            "initial_state_expression": match.group("initial"),
            "symbol_count": int(match.group("count")),
            "symbol_expression": match.group("symbol"),
            "update_expression": match.group("update"),
            "accumulation_expression": match.group("accumulate"),
            "result_expression": match.group("result"),
        }
    match = _ANCHOR_GRID_RE.fullmatch(contract)
    if match is not None:
        return {
            **base,
            "kind": "grid_paths",
            "normalization_modulus": int(match.group("modulus")),
            "rows": int(match.group("rows")),
            "columns": int(match.group("columns")),
            "blocked_expression": match.group("blocked"),
            "moves": match.group("moves"),
            "result_expression": match.group("result"),
        }
    match = _ANCHOR_INTERVAL_RE.fullmatch(contract)
    if match is not None:
        return {
            **base,
            "kind": "interval_union",
            "normalization_modulus": int(match.group("modulus")),
            "interval_count": int(match.group("count")),
            "start_expression": match.group("start"),
            "length_expression": match.group("length"),
            "result_expression": match.group("result"),
        }
    raise ValueError("strict-C anchor contract is outside the semantic IR grammar")


def paraphrase_renderer_source_paths() -> tuple[Path, ...]:
    """Return the exact two proof-renderer source paths in lineage order."""
    root = Path(__file__).resolve().parent
    return tuple(
        root / name
        for name in ("paraphrase_renderer_a.py", "paraphrase_renderer_b.py")
    )


def _validated_renderer_source_binding(value: Any) -> dict[str, Any]:
    binding = _holdout._object(value, "paraphrase renderer source binding")
    _exact_keys(
        binding,
        {"profile", "files", "aggregate_sha256"},
        "paraphrase renderer source binding",
    )
    if binding.get("profile") != PARAPHRASE_RENDERER_SOURCE_PROFILE:
        raise ValueError("paraphrase renderer source profile is stale")
    files = _holdout._object(
        binding.get("files"), "paraphrase renderer source files")
    expected_paths = {
        "gem_pipeline/paraphrase_renderer_a.py",
        "gem_pipeline/paraphrase_renderer_b.py",
    }
    if set(files) != expected_paths:
        raise ValueError("paraphrase renderer source closure is incomplete")
    validated_files = {
        path: _holdout._sha256(
            files.get(path), f"paraphrase renderer source {path}")
        for path in sorted(expected_paths)
    }
    aggregate = _holdout._sha256(
        binding.get("aggregate_sha256"),
        "paraphrase renderer source aggregate",
    )
    if aggregate != _holdout._canonical_sha256(validated_files):
        raise ValueError("paraphrase renderer source aggregate is stale")
    return {
        "profile": PARAPHRASE_RENDERER_SOURCE_PROFILE,
        "files": validated_files,
        "aggregate_sha256": aggregate,
    }


def _load_paraphrase_renderers(
    stack: ExitStack,
) -> tuple[
    dict[str, Callable[[Mapping[str, Any]], str]],
    dict[str, Any],
    list[Any],
]:
    """Hold, hash, and execute the exact renderer bytes without import caches."""
    paths = paraphrase_renderer_source_paths()
    expected_names = ("paraphrase_renderer_a.py", "paraphrase_renderer_b.py")
    if tuple(path.name for path in paths) != expected_names \
            or len({path.resolve(strict=False) for path in paths}) != len(paths):
        raise ValueError("paraphrase renderer source paths are not canonical")
    snapshots = [
        stack.enter_context(snapshot_regular_file(
            path, label=f"paraphrase proof renderer {index}"))
        for index, path in enumerate(paths)
    ]
    files: dict[str, str] = {}
    renderers: dict[str, Callable[[Mapping[str, Any]], str]] = {}
    for index, (path, snapshot, expected_lineage) in enumerate(zip(
            paths, snapshots, PARAPHRASE_PROOF_LINEAGES)):
        _holdout._require_singly_linked(
            snapshot, f"paraphrase proof renderer {index}")
        relative = f"gem_pipeline/{path.name}"
        files[relative] = snapshot.sha256
        with snapshot.open_binary() as handle:
            source = handle.read()
        namespace: dict[str, Any] = {
            "__file__": snapshot.source_path,
            "__name__": f"_cmodels_paraphrase_renderer_{index}",
            "__package__": None,
        }
        try:
            exec(compile(
                source, snapshot.source_path, "exec", dont_inherit=True),
                namespace,
            )
        except Exception as exc:
            raise ValueError(
                f"paraphrase proof renderer {index} could not be loaded") from exc
        lineage = namespace.get("PROOF_LINEAGE")
        renderer = namespace.get("render")
        if lineage != expected_lineage or not callable(renderer):
            raise ValueError(
                f"paraphrase proof renderer {index} contract is stale")
        renderers[expected_lineage] = cast(
            Callable[[Mapping[str, Any]], str], renderer)
    binding = _validated_renderer_source_binding({
        "profile": PARAPHRASE_RENDERER_SOURCE_PROFILE,
        "files": files,
        "aggregate_sha256": _holdout._canonical_sha256(files),
    })
    return renderers, binding, snapshots


def paraphrase_renderer_source_binding() -> dict[str, Any]:
    """Snapshot and hash the exact two independent renderer source files."""
    with ExitStack() as stack:
        _renderers, binding, snapshots = _load_paraphrase_renderers(stack)
        for snapshot in snapshots:
            snapshot.assert_unchanged()
        return binding


def _renderer_source_sha256(
    lineage: str,
    binding: Mapping[str, Any],
) -> str:
    validated = _validated_renderer_source_binding(binding)
    suffix = "a.py" if lineage == PARAPHRASE_PROOF_LINEAGES[0] else "b.py"
    matches = [digest for path, digest in validated["files"].items()
               if path.endswith("renderer_" + suffix)]
    if len(matches) != 1:
        raise ValueError("paraphrase renderer source binding is incomplete")
    return matches[0]


def _parse_variant_a(prompt: str) -> dict[str, Any]:
    patterns = (
        ("bounded_audit", re.compile(
            r"\AFor (?P<signature>int f_\d+\(int seed\)), reduce seed modulo "
            r"(?P<modulus>\d+); construct a bounded (?P<state>.+) containing "
            r"(?P<count>\d+) items; invoke helpers "
            r"(?P<helpers>[a-z_]+(?:, [a-z_]+){2}, and [a-z_]+) in that order; "
            r"return the modular audit checksum\.\Z")),
        ("dag_layers", re.compile(
            r"\AFor (?P<signature>int f_\d+\(int seed\)), normalize seed modulo "
            r"(?P<modulus>\d+); create a forward-only DAG with (?P<count>\d+) "
            r"vertices and include edge i->j exactly when "
            r"(?P<formula>\([^,]+\)%\d+) "
            r"equals zero; return (?P<result>[^.]+)\.\Z")),
        ("state_checksum", re.compile(
            r"\AFor (?P<signature>int f_\d+\(int seed\)), normalize seed modulo "
            r"(?P<modulus>\d+); initialize the state as (?P<initial>[^;]+); "
            r"generate (?P<count>\d+) symbols using "
            r"(?P<symbol>\([^;]+\)%\d+); update with "
            r"(?P<update>\([^;]+\)%\d+); accumulate (?P<accumulate>[^;]+); "
            r"return (?P<result>[^.]+)\.\Z")),
        ("grid_paths", re.compile(
            r"\AFor (?P<signature>int f_\d+\(int seed\)), normalize seed modulo "
            r"(?P<modulus>\d+); construct a (?P<rows>\d+)x(?P<columns>\d+) grid "
            r"and block every non-end cell \(r,c\) for which "
            r"(?P<blocked>\([^;]+\)%\d+) equals zero; count open-start-to-open-end "
            r"paths using only (?P<moves>[^ ]+) moves; return "
            r"(?P<result>[^.]+)\.\Z")),
        ("interval_union", re.compile(
            r"\AFor (?P<signature>int f_\d+\(int seed\)), normalize seed modulo "
            r"(?P<modulus>\d+); create (?P<count>\d+) half-open intervals with "
            r"start (?P<start>\([^ ]+\)%\d+) and length "
            r"(?P<length>1\+\([^;]+\)%\d+); "
            r"insertion-sort by start; merge overlaps; return (?P<result>[^.]+)\.\Z")),
    )
    return _variant_match_to_ir(prompt, patterns, lineage="a")


def _parse_variant_b(prompt: str) -> dict[str, Any]:
    patterns = (
        ("bounded_audit", re.compile(
            r"\AReturn the modular audit checksum from "
            r"(?P<signature>int f_\d+\(int seed\))\. In order, take seed modulo "
            r"(?P<modulus>\d+), build a (?P<count>\d+)-item bounded "
            r"(?P<state>.+), and run helper sequence "
            r"\[(?P<helpers>[a-z_]+(?: \| [a-z_]+){3})\]\.\Z")),
        ("dag_layers", re.compile(
            r"\AThe value from (?P<signature>int f_\d+\(int seed\)) is "
            r"(?P<result>[^.]+)\. Derive it after reducing seed modulo "
            r"(?P<modulus>\d+) and forming a (?P<count>\d+)-vertex acyclic graph "
            r"whose only edges go forward; edge i->j exists iff "
            r"(?P<formula>\([^;]+\)%\d+) == 0\.\Z")),
        ("state_checksum", re.compile(
            r"\AThe value from (?P<signature>int f_\d+\(int seed\)) is "
            r"(?P<result>[^.]+)\. Start by reducing seed modulo (?P<modulus>\d+) "
            r"and setting state to (?P<initial>[^;]+); then emit (?P<count>\d+) "
            r"symbols via (?P<symbol>\([^,]+\)%\d+), replace state via "
            r"(?P<update>\([^,]+\)%\d+), and sum "
            r"(?P<accumulate>[^.]+)\.\Z")),
        ("grid_paths", re.compile(
            r"\AThe value from (?P<signature>int f_\d+\(int seed\)) is "
            r"(?P<result>[^.]+)\. Reduce seed modulo (?P<modulus>\d+), use a "
            r"(?P<rows>\d+)-by-(?P<columns>\d+) grid, mark each non-end \(r,c\) "
            r"blocked exactly if (?P<blocked>\([^,]+\)%\d+) == 0, and count "
            r"routes "
            r"from the open start to the open end with moves restricted to "
            r"(?P<moves>[^.]+)\.\Z")),
        ("interval_union", re.compile(
            r"\AThe value from (?P<signature>int f_\d+\(int seed\)) is "
            r"(?P<result>[^.]+)\. Reduce seed modulo (?P<modulus>\d+); form "
            r"(?P<count>\d+) half-open intervals where start = "
            r"(?P<start>\([^ ]+\)%\d+) and length = "
            r"(?P<length>1\+\([^;]+\)%\d+); order them by "
            r"start using insertion sort and union overlapping intervals\.\Z")),
    )
    return _variant_match_to_ir(prompt, patterns, lineage="b")


def _variant_match_to_ir(
    prompt: str,
    patterns: Sequence[tuple[str, re.Pattern[str]]],
    *,
    lineage: str,
) -> dict[str, Any]:
    for kind, pattern in patterns:
        match = pattern.fullmatch(prompt)
        if match is None:
            continue
        groups = match.groupdict()
        base: dict[str, Any] = {
            "schema": PARAPHRASE_IR_SCHEMA,
            "signature": groups["signature"],
            "kind": kind,
            "normalization_modulus": int(groups["modulus"]),
        }
        if kind == "bounded_audit":
            helpers = (
                groups["helpers"].replace(", and ", ", ").split(", ")
                if lineage == "a" else groups["helpers"].split(" | "))
            if len(helpers) != 4 or any(
                    re.fullmatch(r"[a-z_]+", helper) is None
                    for helper in helpers):
                raise ValueError("paraphrase helper sequence is malformed")
            return {
                **base,
                "item_count": int(groups["count"]),
                "state_description": groups["state"],
                "helpers": helpers,
                "result_expression": "modular audit checksum",
            }
        if kind == "dag_layers":
            return {**base, "vertex_count": int(groups["count"]),
                    "edge_formula": groups["formula"],
                    "result_expression": groups["result"]}
        if kind == "state_checksum":
            return {**base, "initial_state_expression": groups["initial"],
                    "symbol_count": int(groups["count"]),
                    "symbol_expression": groups["symbol"],
                    "update_expression": groups["update"],
                    "accumulation_expression": groups["accumulate"],
                    "result_expression": groups["result"]}
        if kind == "grid_paths":
            return {**base, "rows": int(groups["rows"]),
                    "columns": int(groups["columns"]),
                    "blocked_expression": groups["blocked"],
                    "moves": groups["moves"],
                    "result_expression": groups["result"]}
        return {**base, "interval_count": int(groups["count"]),
                "start_expression": groups["start"],
                "length_expression": groups["length"],
                "result_expression": groups["result"]}
    raise ValueError("paraphrase variant is outside its independent review grammar")


def parse_structured_paraphrase(prompt: Any, proof_lineage: Any) -> dict[str, Any]:
    """Independently recover semantic IR from one rendered variant."""
    text = _holdout._text(prompt, "structured paraphrase prompt")
    lineage = _holdout._text(
        proof_lineage, "structured paraphrase proof lineage")
    if lineage == PARAPHRASE_PROOF_LINEAGES[0]:
        return _parse_variant_a(text)
    if lineage == PARAPHRASE_PROOF_LINEAGES[1]:
        return _parse_variant_b(text)
    raise ValueError("structured paraphrase proof lineage is not canonical")


def canonical_paraphrase_anchor_ids(
    transfer_rows: Sequence[Mapping[str, Any]],
) -> tuple[str, ...]:
    """Choose two anchors from four family-held and four composition-held families."""
    by_stratum_family: dict[str, dict[str, list[str]]] = {
        "unseen_family": defaultdict(list),
        "unseen_composition": defaultdict(list),
    }
    seen: set[str] = set()
    for index, row in enumerate(transfer_rows):
        if not isinstance(row, Mapping):
            raise ValueError(f"transfer anchor candidate {index} is malformed")
        case_id = _holdout._text(
            row.get("case_id"), f"transfer anchor candidate {index}.case_id")
        if case_id in seen:
            raise ValueError("transfer anchor candidates repeat a case identity")
        seen.add(case_id)
        family = canonical_family_key(_holdout._text(
            row.get("family"), f"transfer anchor candidate {index}.family"))
        stratum = _holdout._text(
            row.get("stratum"), f"transfer anchor candidate {index}.stratum")
        if stratum in by_stratum_family:
            by_stratum_family[stratum][family].append(case_id)
    selected = []
    for stratum in ("unseen_family", "unseen_composition"):
        by_family = by_stratum_family[stratum]
        eligible = sorted(
            family for family, case_ids in by_family.items()
            if len(case_ids) >= 2)
        if len(eligible) < 4:
            raise ValueError(
                "paraphrase materialization requires eight families with two anchors")
        for family in eligible[:4]:
            selected.extend(sorted(by_family[family])[:2])
    if len(selected) != PARAPHRASE_ANCHORS:
        raise ValueError("canonical paraphrase anchor selection is incomplete")
    return tuple(selected)


def paraphrase_variant_id(
    anchor_case_id: Any,
    proof_lineage: Any,
    prompt: Any,
) -> str:
    """Return the content-bound identity of one paraphrase variant."""
    identity = {
        "profile": PARAPHRASE_PROFILE,
        "anchor_case_id": _holdout._text(
            anchor_case_id, "paraphrase variant anchor_case_id"),
        "proof_lineage": _holdout._text(
            proof_lineage, "paraphrase variant proof_lineage"),
        "prompt_sha256": _digest_text(
            _holdout._text(prompt, "paraphrase variant prompt")),
    }
    return "pv-" + _holdout._canonical_sha256(identity)[:24]


def paraphrase_case_id(anchor_case_id: Any, variant_ids: Sequence[Any]) -> str:
    """Return the content-bound identity of one two-variant anchor row."""
    anchor = _holdout._text(anchor_case_id, "paraphrase anchor_case_id")
    variants = [
        _holdout._text(value, f"paraphrase variant id {index}")
        for index, value in enumerate(variant_ids)
    ]
    if len(variants) != PARAPHRASES_PER_ANCHOR or len(set(variants)) != len(variants):
        raise ValueError("paraphrase anchor requires two distinct variant identities")
    return "pa-" + _holdout._canonical_sha256({
        "profile": PARAPHRASE_PROFILE,
        "anchor_case_id": anchor,
        "variant_ids": variants,
    })[:24]


def paraphrase_equivalence_evidence(
    anchor: Mapping[str, Any],
    *,
    variant_prompt: Any,
    proof_lineage: Any,
    renderers: Mapping[str, Callable[[Mapping[str, Any]], str]] | None = None,
    renderer_source_binding: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Prove one materially reworded prompt round-trips to the anchor semantic IR."""
    if renderers is None and renderer_source_binding is None:
        with ExitStack() as stack:
            held_renderers, held_binding, snapshots = \
                _load_paraphrase_renderers(stack)
            result = paraphrase_equivalence_evidence(
                anchor,
                variant_prompt=variant_prompt,
                proof_lineage=proof_lineage,
                renderers=held_renderers,
                renderer_source_binding=held_binding,
            )
            for snapshot in snapshots:
                snapshot.assert_unchanged()
            return result
    if renderers is None or renderer_source_binding is None:
        raise ValueError(
            "paraphrase proof requires renderers and their source binding")
    if set(renderers) != set(PARAPHRASE_PROOF_LINEAGES) \
            or any(not callable(renderer) for renderer in renderers.values()):
        raise ValueError("paraphrase proof renderer set is incomplete")
    binding = _validated_renderer_source_binding(renderer_source_binding)
    anchor_id = _holdout._text(
        anchor.get("case_id"), "paraphrase evidence anchor_case_id")
    anchor_prompt = _holdout._text(
        anchor.get("prompt"), "paraphrase evidence anchor prompt")
    signature, contract = strict_c_prompt_contract(anchor_prompt)
    anchor_ir = strict_c_prompt_semantic_ir(anchor_prompt)
    lineage = _holdout._text(
        proof_lineage, "paraphrase evidence proof lineage")
    if lineage not in PARAPHRASE_PROOF_LINEAGES:
        raise ValueError("paraphrase proof lineage is not canonical")
    prompt = _holdout._text(variant_prompt, "paraphrase evidence variant prompt")
    try:
        rendered_prompt = _holdout._text(
            renderers[lineage](anchor_ir),
            "paraphrase bound proof renderer output",
        )
    except Exception as exc:
        raise ValueError("paraphrase bound proof renderer failed") from exc
    if rendered_prompt != prompt:
        raise ValueError(
            "paraphrase prompt was not emitted by its bound proof renderer")
    variant_ir = parse_structured_paraphrase(prompt, lineage)
    if variant_ir != anchor_ir:
        raise ValueError("paraphrase proof recovered different semantic IR")
    reference = _holdout._text(
        anchor.get("reference_code"), "paraphrase evidence reference code")
    testbench = _holdout._text(
        anchor.get("testbench"), "paraphrase evidence testbench")
    interface_sha256 = strict_c_interface_sha256(prompt, reference, testbench)
    if interface_sha256 != anchor.get("interface_sha256"):
        raise ValueError("paraphrase proof changed the strict-C interface")
    family = _holdout._text(anchor.get("family"), "paraphrase evidence family")
    oracle_sha256 = _holdout._sha256(
        anchor.get("oracle_sha256"), "paraphrase evidence oracle")
    compact_binding = {
        "profile": binding["profile"],
        "aggregate_sha256": binding["aggregate_sha256"],
    }
    return {
        "schema": PARAPHRASE_EVIDENCE_SCHEMA,
        "profile": PARAPHRASE_PROFILE,
        "proof_lineage": lineage,
        "anchor_case_id": anchor_id,
        "family": family,
        "anchor_prompt_sha256": _digest_text(anchor_prompt),
        "anchor_prompt_utf8_bytes": len(anchor_prompt.encode("utf-8")),
        "variant_prompt_sha256": _digest_text(prompt),
        "variant_prompt_utf8_bytes": len(prompt.encode("utf-8")),
        "signature_sha256": _digest_text(signature),
        "signature_utf8_bytes": len(signature.encode("utf-8")),
        "contract_sha256": _digest_text(contract),
        "contract_utf8_bytes": len(contract.encode("utf-8")),
        "semantic_ir": anchor_ir,
        "semantic_ir_sha256": _holdout._canonical_sha256(anchor_ir),
        "oracle_sha256": oracle_sha256,
        "interface_sha256": interface_sha256,
        "renderer_source_binding": compact_binding,
        "renderer_source_sha256": _renderer_source_sha256(lineage, binding),
        "equivalent": True,
    }


def transfer_disjointness_evidence(
    *,
    case_id: str,
    source_authority: Mapping[str, Any],
    training_corpora_sha256: Sequence[str],
    family: str,
    exact_quadruplet_sha256: str,
    code_skeleton_sha256: str,
    composition_sha256: str,
    exact_quadruplet_training_occurrences: int,
    code_skeleton_training_occurrences: int,
    family_training_occurrences: int,
    composition_training_occurrences: int,
) -> dict[str, Any]:
    """Return the canonical, independently reproducible transfer proof."""
    authority = dict(source_authority)
    _exact_keys(authority, {
        "dataset_sha256", "certificate_sha256", "certificate_profile",
        "certificate_entry_sha256",
        "family_source_binding_profile",
        "family_source_binding_aggregate_sha256",
    }, "transfer source authority")
    if authority.get("certificate_profile") not in \
            _TRANSFER_CERTIFICATE_PROFILES:
        raise ValueError("transfer certificate profile is invalid")
    if authority.get("family_source_binding_profile") != \
            FAMILY_SOURCE_BINDING_PROFILE:
        raise ValueError("transfer family source-binding profile is stale")
    for field in (
            "dataset_sha256", "certificate_sha256",
            "certificate_entry_sha256",
            "family_source_binding_aggregate_sha256"):
        _holdout._sha256(
            authority.get(field), f"transfer source authority.{field}")
    identity = _holdout._text(case_id, "transfer case_id")
    family_label = _holdout._text(family, "transfer family")
    training_digests = [
        _holdout._sha256(value, f"transfer training corpus digest {index}")
        for index, value in enumerate(training_corpora_sha256)
    ]
    if not training_digests or len(set(training_digests)) != len(training_digests):
        raise ValueError("transfer classification needs unique training corpora")
    for label, value in (
            ("exact_quadruplet_sha256", exact_quadruplet_sha256),
            ("code_skeleton_sha256", code_skeleton_sha256),
            ("composition_sha256", composition_sha256)):
        _holdout._sha256(value, f"transfer classification.{label}")
    counts = {
        "exact_quadruplet_training_occurrences": _nonnegative_int(
            exact_quadruplet_training_occurrences,
            "transfer exact-quadruplet training occurrences"),
        "code_skeleton_training_occurrences": _nonnegative_int(
            code_skeleton_training_occurrences,
            "transfer code-skeleton training occurrences"),
        "family_training_occurrences": _nonnegative_int(
            family_training_occurrences,
            "transfer family training occurrences"),
        "composition_training_occurrences": _nonnegative_int(
            composition_training_occurrences,
            "transfer composition training occurrences"),
    }
    evidence = {
        "schema": TRANSFER_CLASSIFICATION_SCHEMA,
        "case_id": identity,
        "source_authority": authority,
        "training_corpora_sha256": training_digests,
        "family_profile": FAMILY_CLASSIFICATION_PROFILE,
        "composition_profile": STRATEGY_FINGERPRINT_VERSION,
        "family": family_label,
        "family_key": canonical_family_key(family_label),
        "exact_quadruplet_sha256": exact_quadruplet_sha256,
        "code_skeleton_sha256": code_skeleton_sha256,
        "composition_sha256": composition_sha256,
        **counts,
    }
    return {
        "exact_quadruplet": counts[
            "exact_quadruplet_training_occurrences"] == 0,
        "code_skeleton": counts["code_skeleton_training_occurrences"] == 0,
        "family": counts["family_training_occurrences"] == 0,
        "composition": counts["composition_training_occurrences"] == 0,
        "family_profile": FAMILY_CLASSIFICATION_PROFILE,
        "composition_profile": STRATEGY_FINGERPRINT_VERSION,
        "family_key": canonical_family_key(family_label),
        "training_corpora_sha256": training_digests,
        "exact_quadruplet_sha256": exact_quadruplet_sha256,
        "code_skeleton_sha256": code_skeleton_sha256,
        "composition_sha256": composition_sha256,
        **counts,
        "evidence_sha256": _holdout._canonical_sha256(evidence),
    }


def reference_diff_sha256(rejected_code: str, reference_code: str) -> str:
    """Bind the exact known rejected-to-reference patch used by repair cases."""
    if not all(isinstance(value, str) and value for value in (
            rejected_code, reference_code)):
        raise ValueError("reference diff requires nonempty rejected and reference code")
    if rejected_code == reference_code:
        raise ValueError("reference diff requires distinct code")
    lines = difflib.unified_diff(
        rejected_code.splitlines(keepends=True),
        reference_code.splitlines(keepends=True),
        fromfile="rejected.c", tofile="reference.c", n=3,
    )
    return hashlib.sha256("".join(lines).encode("utf-8")).hexdigest()


def rejected_mutation_spans(
    rejected_code: str,
    reference_code: str,
) -> list[dict[str, Any]]:
    """Return canonical rejected-source sites for the known reference patch.

    Spans use UTF-8 byte offsets into ``rejected_code``.  A zero-width span is
    intentional: it binds the exact source boundary where text absent from the
    rejected program must be inserted.  The two-stage line/byte diff keeps
    distant mutation sites separate without running the quadratic byte matcher
    across an entire generated program.
    """
    if not all(isinstance(value, str) and value for value in (
            rejected_code, reference_code)):
        raise ValueError("mutation spans require nonempty rejected and reference code")
    if rejected_code == reference_code:
        raise ValueError("mutation spans require distinct code")
    rejected = rejected_code.encode("utf-8")
    reference = reference_code.encode("utf-8")
    rejected_lines = rejected.splitlines(keepends=True)
    reference_lines = reference.splitlines(keepends=True)

    rejected_offsets = [0]
    for line in rejected_lines:
        rejected_offsets.append(rejected_offsets[-1] + len(line))

    raw_spans: list[tuple[int, int]] = []
    line_matcher = difflib.SequenceMatcher(
        a=rejected_lines, b=reference_lines, autojunk=False)
    for tag, rejected_start, rejected_end, reference_start, reference_end in \
            line_matcher.get_opcodes():
        if tag == "equal":
            continue
        byte_start = rejected_offsets[rejected_start]
        byte_end = rejected_offsets[rejected_end]
        if tag == "delete":
            raw_spans.append((byte_start, byte_end))
            continue
        if tag == "insert":
            raw_spans.append((byte_start, byte_start))
            continue
        rejected_block = rejected[byte_start:byte_end]
        reference_block = b"".join(reference_lines[reference_start:reference_end])
        byte_matcher = difflib.SequenceMatcher(
            a=rejected_block, b=reference_block, autojunk=False)
        for byte_tag, source_start, source_end, _target_start, _target_end in \
                byte_matcher.get_opcodes():
            if byte_tag != "equal":
                raw_spans.append((
                    byte_start + source_start,
                    byte_start + source_end,
                ))

    if not raw_spans:
        raise RuntimeError("distinct rejected/reference code produced no mutation spans")
    if raw_spans != sorted(set(raw_spans)):
        raise RuntimeError("mutation span derivation produced duplicate or unordered sites")
    return [{
        "start_byte": start,
        "end_byte": end,
        "rejected_span_sha256": hashlib.sha256(rejected[start:end]).hexdigest(),
    } for start, end in raw_spans]


def repair_diagnosis_target(
    spans: Sequence[Mapping[str, Any]],
    rejected_byte_length: int,
) -> tuple[int, int]:
    """Choose one canonical non-empty diagnosis target for budget replay."""
    if rejected_byte_length < 1 or not spans:
        raise ValueError("repair diagnosis target requires code and mutation sites")
    for span in spans:
        start = int(span["start_byte"])
        end = int(span["end_byte"])
        if start < end:
            return start, end
    point = int(spans[0]["start_byte"])
    if point < 0 or point > rejected_byte_length:
        raise ValueError("repair missing-text boundary is outside rejected code")
    if point < rejected_byte_length:
        return point, point + 1
    return rejected_byte_length - 1, rejected_byte_length


def repair_reference_answer(
    mode: str,
    spans: Sequence[Mapping[str, Any]],
    rejected_code: str,
    reference_code: str,
) -> str:
    """Render the canonical minimal correct answer used for feasibility only."""
    if mode not in FAILURE_MODES:
        raise ValueError("repair reference answer has an invalid failure mode")
    start, end = repair_diagnosis_target(
        spans, len(rejected_code.encode("utf-8")))
    return json.dumps({
        "diagnosis": {
            "defect_class": mode,
            "start_byte": start,
            "end_byte": end,
        },
        "repaired_code": reference_code,
    }, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def repair_prompt(rejected_code: str) -> str:
    """Render the canonical model-visible prompt for one repair case."""
    if not isinstance(rejected_code, str) or not rejected_code.strip():
        raise ValueError("repair prompt requires nonempty rejected code")
    return (
        "Diagnose the defect in the rejected strict-C program and repair it. "
        "Return exactly one JSON object with diagnosis.defect_class, "
        "diagnosis.start_byte, diagnosis.end_byte, and repaired_code. Byte "
        "offsets index the UTF-8 bytes of the rejected code below; choose one "
        "non-empty diagnosis span that overlaps a defect site.\n\n"
        + rejected_code
    )


def repair_token_budget(
    *,
    prompt: str,
    mode: str,
    spans: Sequence[Mapping[str, Any]],
    rejected_code: str,
    reference_code: str,
    tokenizer: Any,
    tokenizer_sha256: str,
    seq_len: int,
) -> dict[str, Any]:
    """Recompute the shortest bound prompt-plus-correct-answer token budget."""
    _holdout._sha256(tokenizer_sha256, "repair tokenizer_sha256")
    if isinstance(seq_len, bool) or not isinstance(seq_len, int) or seq_len < 1:
        raise ValueError("repair seq_len must be a positive integer")
    seeded = prompt_with_reasoning_seed(prompt, tokenizer, "think-v1")
    answer = repair_reference_answer(
        mode, spans, rejected_code, reference_code)
    prompt_tokens = len(tokenizer.encode(seeded))
    completion_tokens = len(tokenizer.encode("</think>\n" + answer)) + 1
    roundtrip = prompt_tokens + completion_tokens
    return {
        "tokenizer_sha256": tokenizer_sha256,
        "seq_len": seq_len,
        "reasoning_headroom": REPAIR_REASONING_HEADROOM,
        "prompt_tokens": prompt_tokens,
        "minimum_completion_tokens": completion_tokens,
        "minimum_roundtrip_tokens": roundtrip,
        "fits_with_reasoning_headroom":
            roundtrip + REPAIR_REASONING_HEADROOM <= seq_len,
    }


def repair_pool_candidates(
    axis_rows: Sequence[Mapping[str, Any]],
    *,
    tokenizer: Any,
    tokenizer_sha256: str,
    seq_len: int,
) -> tuple[
    dict[str, dict[str, Mapping[str, Any]]],
    dict[tuple[str, str], tuple[Any, ...]],
]:
    """Return the best feasible row for every defect-mode/source-group pair."""
    candidates: dict[str, dict[str, Mapping[str, Any]]] = defaultdict(dict)
    ranks: dict[tuple[str, str], tuple[Any, ...]] = {}
    for index, raw in enumerate(axis_rows):
        if not isinstance(raw, Mapping):
            raise ValueError(f"repair candidate {index + 1} is malformed")
        row = raw
        label = f"repair candidate {index + 1}"
        case_id = _holdout._text(row.get("case_id"), f"{label}.case_id")
        mode = _holdout._text(row.get("mode"), f"{label}.mode")
        if mode not in FAILURE_MODES:
            raise ValueError(f"{label}.mode is outside the six-mode contract")
        group_id = _holdout._sha256(row.get("group_id"), f"{label}.group_id")
        reference = _holdout._text(
            row.get("reference_code"), f"{label}.reference_code")
        rejected = _holdout._text(
            row.get("rejected_code"), f"{label}.rejected_code")
        spans = rejected_mutation_spans(rejected, reference)
        budget = repair_token_budget(
            prompt=repair_prompt(rejected),
            mode=mode,
            spans=spans,
            rejected_code=rejected,
            reference_code=reference,
            tokenizer=tokenizer,
            tokenizer_sha256=tokenizer_sha256,
            seq_len=seq_len,
        )
        if budget["fits_with_reasoning_headroom"] is not True:
            continue
        rank = (
            int(budget["minimum_roundtrip_tokens"]),
            len(spans),
            sum(span["start_byte"] == span["end_byte"] for span in spans),
            sum(span["end_byte"] - span["start_byte"] for span in spans),
            case_id,
        )
        prior = ranks.get((mode, group_id))
        if prior is None or rank < prior:
            candidates[mode][group_id] = row
            ranks[(mode, group_id)] = rank
    return candidates, ranks


def match_repair_groups(
    candidates: Mapping[str, Mapping[str, Mapping[str, Any]]],
    ranks: Mapping[tuple[str, str], tuple[Any, ...]],
) -> tuple[dict[tuple[str, int], str], list[tuple[str, int]]]:
    """Return one deterministic maximum matching and its unfilled slots."""
    mode_order = sorted(
        FAILURE_MODES,
        key=lambda mode: (
            len(candidates.get(mode, {})), FAILURE_MODES.index(mode)),
    )
    slots = [(mode, index) for mode in mode_order
             for index in range(REPAIRS_PER_MODE)]
    adjacency = {
        mode: sorted(
            candidates.get(mode, {}),
            key=lambda group: (ranks[(mode, group)], group))
        for mode in mode_order
    }
    group_to_slot: dict[str, tuple[str, int]] = {}
    slot_to_group: dict[tuple[str, int], str] = {}

    def assign(slot: tuple[str, int], seen_groups: set[str]) -> bool:
        mode, _index = slot
        for group in adjacency[mode]:
            if group in seen_groups:
                continue
            seen_groups.add(group)
            prior = group_to_slot.get(group)
            if prior is None or assign(prior, seen_groups):
                group_to_slot[group] = slot
                slot_to_group[slot] = group
                return True
        return False

    failed = [slot for slot in slots if not assign(slot, set())]
    return slot_to_group, failed


def audit_repair_pool(
    axis_rows: Sequence[Mapping[str, Any]],
    *,
    tokenizer: Any,
    tokenizer_sha256: str,
    seq_len: int,
) -> dict[str, Any]:
    """Report exact token-feasible balanced matching capacity."""
    candidates, ranks = repair_pool_candidates(
        axis_rows,
        tokenizer=tokenizer,
        tokenizer_sha256=tokenizer_sha256,
        seq_len=seq_len,
    )
    slot_to_group, failed = match_repair_groups(candidates, ranks)
    feasible_counts = {
        mode: len(candidates.get(mode, {})) for mode in FAILURE_MODES}
    return {
        "feasible_mode_counts": feasible_counts,
        "per_mode_row_deficits": {
            mode: max(0, REPAIRS_PER_MODE - count)
            for mode, count in feasible_counts.items()
        },
        "maximum_distinct_group_matches": len(slot_to_group),
        "distinct_group_match_deficit": REPAIR_ROWS - len(slot_to_group),
        "matrix_ready": not failed,
    }


@dataclass
class _FlowEdge:
    to: int
    reverse: int
    capacity: int
    cost: int


class _RepairGroupAssignmentInfeasible(ValueError):
    """A well-formed repair pool cannot fill the exact assignment flow."""


def _minimum_cost_repair_groups(
    candidates: Mapping[str, Mapping[str, Mapping[str, Any]]],
    ranks: Mapping[tuple[str, str], tuple[Any, ...]],
    preferred_group_ids: AbstractSet[str],
    *,
    group_categories: Mapping[str, tuple[str, int]] | None = None,
    required_category_counts: Mapping[tuple[str, int], int] | None = None,
) -> dict[str, list[str]]:
    """Solve the six-by-six distinct-group assignment with stable priorities.

    Optional exact category capacities let the repair-ready split selector bind
    baseline membership and whole-group row counts into the same flow. Because
    the required capacities sum to all 36 assignments, ordinary upper-capacity
    edges are also exact without relying on solver-specific lower bounds.
    """
    if (group_categories is None) != (required_category_counts is None):
        raise ValueError(
            "repair min-cost flow needs categories and counts together")
    groups = sorted({
        group for mode in FAILURE_MODES for group in candidates.get(mode, {})})
    categories: list[tuple[str, int]] = []
    category_counts: dict[tuple[str, int], int] = {}
    if group_categories is not None and required_category_counts is not None:
        for group in groups:
            category = group_categories.get(group)
            if (not isinstance(category, tuple) or len(category) != 2
                    or category[0] not in {"added", "preferred"}
                    or isinstance(category[1], bool)
                    or not isinstance(category[1], int)
                    or category[1] < 1):
                raise ValueError("repair group category is malformed")
        for category, count in required_category_counts.items():
            if (not isinstance(category, tuple) or len(category) != 2
                    or category[0] not in {"added", "preferred"}
                    or isinstance(category[1], bool)
                    or not isinstance(category[1], int)
                    or category[1] < 1
                    or isinstance(count, bool) or not isinstance(count, int)
                    or count < 0):
                raise ValueError("repair category count is malformed")
            category_counts[category] = count
        if sum(category_counts.values()) != REPAIR_ROWS:
            raise ValueError(
                "repair category counts must cover all 36 assignments")
        categories = sorted({
            *category_counts,
            *(group_categories[group] for group in groups),
        })
    source = 0
    mode_nodes = {mode: index + 1 for index, mode in enumerate(FAILURE_MODES)}
    group_offset = 1 + len(FAILURE_MODES)
    group_nodes = {group: group_offset + index for index, group in enumerate(groups)}
    category_offset = group_offset + len(groups)
    category_nodes = {
        category: category_offset + index
        for index, category in enumerate(categories)
    }
    sink = category_offset + len(categories)
    graph: list[list[_FlowEdge]] = [[] for _ in range(sink + 1)]

    def add_edge(start: int, end: int, capacity: int, cost: int) -> _FlowEdge:
        forward = _FlowEdge(end, len(graph[end]), capacity, cost)
        reverse = _FlowEdge(start, len(graph[start]), 0, -cost)
        graph[start].append(forward)
        graph[end].append(reverse)
        return forward

    for mode in FAILURE_MODES:
        add_edge(source, mode_nodes[mode], REPAIRS_PER_MODE, 0)
    if group_categories is None:
        for group in groups:
            add_edge(group_nodes[group], sink, 1, 0)
    else:
        for group in groups:
            add_edge(
                group_nodes[group],
                category_nodes[group_categories[group]],
                1,
                0,
            )
        for category in categories:
            add_edge(
                category_nodes[category],
                sink,
                category_counts.get(category, 0),
                0,
            )

    max_candidates = max(
        (len(candidates.get(mode, {})) for mode in FAILURE_MODES), default=0)
    tie_span = len(FAILURE_MODES) * max(1, len(groups)) + 1
    rank_weight = REPAIR_ROWS * tie_span + 1
    preference_weight = REPAIR_ROWS * (
        max(1, max_candidates) * rank_weight + tie_span) + 1
    assignment_edges: dict[tuple[str, str], _FlowEdge] = {}
    for mode_index, mode in enumerate(FAILURE_MODES):
        ordered = sorted(
            candidates.get(mode, {}),
            key=lambda group: (ranks[(mode, group)], group),
        )
        for rank_index, group in enumerate(ordered):
            tie = mode_index * max(1, len(groups)) + groups.index(group)
            cost = (
                (0 if group in preferred_group_ids else preference_weight)
                + rank_index * rank_weight
                + tie
            )
            assignment_edges[(mode, group)] = add_edge(
                mode_nodes[mode], group_nodes[group], 1, cost)

    flow = 0
    while flow < REPAIR_ROWS:
        distance: list[int | None] = [None] * len(graph)
        previous: list[tuple[int, int] | None] = [None] * len(graph)
        queued = [False] * len(graph)
        distance[source] = 0
        work = deque([source])
        queued[source] = True
        while work:
            node = work.popleft()
            queued[node] = False
            base = distance[node]
            if base is None:
                continue
            for edge_index, edge in enumerate(graph[node]):
                if edge.capacity < 1:
                    continue
                candidate_distance = base + edge.cost
                prior_distance = distance[edge.to]
                if prior_distance is None \
                        or candidate_distance < prior_distance:
                    distance[edge.to] = candidate_distance
                    previous[edge.to] = (node, edge_index)
                    if not queued[edge.to]:
                        work.append(edge.to)
                        queued[edge.to] = True
        if distance[sink] is None:
            break
        node = sink
        while node != source:
            step = previous[node]
            if step is None:
                raise RuntimeError("repair min-cost flow lost its augmenting path")
            prior, edge_index = step
            edge = graph[prior][edge_index]
            edge.capacity -= 1
            graph[node][edge.reverse].capacity += 1
            node = prior
        flow += 1

    if flow != REPAIR_ROWS:
        raise _RepairGroupAssignmentInfeasible(
            "repair pool cannot supply 36 group-distinct balanced cases")
    selected = {
        mode: sorted(
            (group for group in candidates.get(mode, {})
             if assignment_edges[(mode, group)].capacity == 0),
            key=lambda group: (ranks[(mode, group)], group),
        )
        for mode in FAILURE_MODES
    }
    if any(len(groups_for_mode) != REPAIRS_PER_MODE
           for groups_for_mode in selected.values()):
        raise RuntimeError("repair min-cost flow lost per-mode balance")
    return selected


def select_repair_sources(
    axis_rows: Sequence[Mapping[str, Any]],
    *,
    tokenizer: Any,
    tokenizer_sha256: str,
    seq_len: int,
    preferred_group_ids: AbstractSet[str] | None = None,
) -> list[Mapping[str, Any]]:
    """Choose six feasible rows per mode while keeping all groups distinct."""
    candidates, ranks = repair_pool_candidates(
        axis_rows,
        tokenizer=tokenizer,
        tokenizer_sha256=tokenizer_sha256,
        seq_len=seq_len,
    )
    _slot_to_group, failed = match_repair_groups(candidates, ranks)
    if failed:
        audit = audit_repair_pool(
            axis_rows,
            tokenizer=tokenizer,
            tokenizer_sha256=tokenizer_sha256,
            seq_len=seq_len,
        )
        raise ValueError(
            "repair pool cannot supply 36 group-distinct balanced cases: "
            + json.dumps(audit, sort_keys=True))
    preferred = frozenset(preferred_group_ids or ())
    for group in preferred:
        _holdout._sha256(group, "preferred repair group_id")
    selected_groups = _minimum_cost_repair_groups(
        candidates, ranks, preferred)
    selected = [
        candidates[mode][group]
        for mode in FAILURE_MODES
        for group in selected_groups[mode]
    ]
    if len({str(row["group_id"]) for row in selected}) != REPAIR_ROWS:
        raise RuntimeError("repair selection lost source-group disjointness")
    return selected


def _case_id(row: Mapping[str, Any], label: str) -> str:
    return _holdout._text(row.get("case_id"), f"{label}.case_id")


def _unique_rows(value: Any, label: str, count: int) -> list[Mapping[str, Any]]:
    rows = _holdout._array(value, label)
    if len(rows) != count:
        raise ValueError(f"{label} must contain exactly {count} rows")
    result: list[Mapping[str, Any]] = []
    seen: set[str] = set()
    for index, raw in enumerate(rows):
        row = _holdout._object(raw, f"{label}[{index}]")
        identity = _case_id(row, f"{label}[{index}]")
        if identity in seen:
            raise ValueError(f"{label} contains duplicate case_id: {identity}")
        seen.add(identity)
        result.append(row)
    return result


def _validate_model_hidden_fields(row: Mapping[str, Any], label: str,
                                  expected: list[str]) -> None:
    fields = _holdout._array(row.get("model_visible_fields"),
                            f"{label}.model_visible_fields")
    if fields != expected:
        raise ValueError(f"{label} model-visible fields must be exactly {expected}")


def _validate_axis_rows(value: Any) -> tuple[list[Mapping[str, Any]], dict[str, Mapping[str, Any]]]:
    rows = _unique_rows(value, "axis_b_generation", AXIS_B_ROWS)
    groups: dict[str, tuple[int, int, int]] = {}
    modes = Counter()
    indexed: dict[str, Mapping[str, Any]] = {}
    expected_keys = {
        "case_id", "family", "group_id", "mode", "prompt", "prompt_sha256",
        "reference_code", "reference_code_sha256", "rejected_code",
        "rejected_code_sha256", "testbench", "testbench_sha256",
        "interface_sha256", "oracle_sha256", "reference_admission_evidence_sha256",
        "rejected_failure_evidence_sha256", "provenance", "source_authority",
        "model_visible_fields",
    }
    authority_keys = {
        "schema", "parent_output_sha256", "parent_manifest_sha256",
        "holdout_sha256", "holdout_manifest_sha256", "certificate_sha256",
        "certificate_entry_sha256", "source_binding_profile",
        "source_binding_aggregate_sha256", "materializer_sha256",
        "axis_b_manifest_validator_sha256", "holdout_validator_sha256",
        "matrix_validator_sha256", "split_selector_sha256",
    }
    shared_authority: dict[str, Any] | None = None
    certificate_entries: set[str] = set()
    expected_materializer_sha256 = repair_materializer_sha256()
    expected_axis_manifest_sha256 = axis_b_manifest_validator_sha256()
    expected_holdout_sha256 = holdout_validator_sha256()
    expected_matrix_sha256 = matrix_validator_sha256()
    expected_selector_sha256 = repair_split_selector_sha256()
    for index, row in enumerate(rows):
        label = f"axis_b_generation[{index}]"
        _exact_keys(row, expected_keys, label)
        identity = _case_id(row, label)
        _holdout._text(row.get("family"), f"{label}.family")
        mode = _holdout._text(row.get("mode"), f"{label}.mode")
        if mode not in FAILURE_MODES:
            raise ValueError(f"{label}.mode is outside the six-mode contract")
        modes[mode] += 1
        _content_bound_text(row, "prompt", label)
        reference = _content_bound_text(row, "reference_code", label)
        rejected = _content_bound_text(row, "rejected_code", label)
        _content_bound_text(row, "testbench", label)
        if reference == rejected:
            raise ValueError(f"{label} valid and rejected code must differ")
        for field in (
                "interface_sha256", "oracle_sha256",
                "reference_admission_evidence_sha256",
                "rejected_failure_evidence_sha256"):
            _holdout._sha256(row.get(field), f"{label}.{field}")
        provenance = _holdout._object(row.get("provenance"), f"{label}.provenance")
        _exact_keys(provenance, {"topic", "idx", "tier", "mode"},
                    f"{label}.provenance")
        topic = _nonnegative_int(provenance.get("topic"), f"{label}.topic")
        idx = _nonnegative_int(provenance.get("idx"), f"{label}.idx")
        tier = _nonnegative_int(provenance.get("tier"), f"{label}.tier")
        if tier > 3 or provenance.get("mode") != mode:
            raise ValueError(f"{label} provenance does not match mode/tier")
        group_id = _holdout._sha256(row.get("group_id"), f"{label}.group_id")
        if group_id != source_group_id(topic, idx, tier):
            raise ValueError(f"{label} group identity is not canonical")
        prior = groups.setdefault(group_id, (topic, idx, tier))
        if prior != (topic, idx, tier):
            raise ValueError(f"{label} group identity aliases different provenance")
        authority = _holdout._object(
            row.get("source_authority"), f"{label}.source_authority")
        _exact_keys(authority, authority_keys, f"{label}.source_authority")
        if authority.get("schema") != AXIS_B_AUTHORITY_SCHEMA \
                or authority.get("source_binding_profile") != \
                AXIS_B_SOURCE_BINDING_PROFILE \
                or authority.get("materializer_sha256") != \
                expected_materializer_sha256 \
                or authority.get("axis_b_manifest_validator_sha256") != \
                expected_axis_manifest_sha256 \
                or authority.get("holdout_validator_sha256") != \
                expected_holdout_sha256 \
                or authority.get("matrix_validator_sha256") != \
                expected_matrix_sha256 \
                or authority.get("split_selector_sha256") != \
                expected_selector_sha256:
            raise ValueError(f"{label} Axis-B source authority profile is stale")
        for field in authority_keys - {"schema", "source_binding_profile"}:
            _holdout._sha256(
                authority.get(field), f"{label}.source_authority.{field}")
        certificate_entry = str(authority["certificate_entry_sha256"])
        if certificate_entry in certificate_entries:
            raise ValueError("axis_b_generation reuses a certificate entry")
        certificate_entries.add(certificate_entry)
        shared = {
            key: value for key, value in authority.items()
            if key != "certificate_entry_sha256"
        }
        if shared_authority is None:
            shared_authority = shared
        elif shared != shared_authority:
            raise ValueError("axis_b_generation rows do not share one source authority")
        _validate_model_hidden_fields(row, label, ["prompt"])
        indexed[identity] = row
    if set(modes) != set(FAILURE_MODES):
        raise ValueError("axis_b_generation must cover all six failure modes")
    if len(groups) != AXIS_B_GROUPS:
        raise ValueError(f"axis_b_generation must retain exactly {AXIS_B_GROUPS} groups")
    return rows, indexed


def _validate_transfer_rows(
    value: Any,
    *,
    training_strategy_counts: Mapping[str, int],
    training_family_counts: Mapping[str, int],
    training_exact_counts: Mapping[str, int],
    training_skeleton_counts: Mapping[str, int],
    strict_training_digests: Sequence[str],
    family_source_binding: Mapping[str, Any],
    certified_sources: Mapping[
        tuple[str, str, str], _CertifiedTransferSource],
) -> tuple[list[Mapping[str, Any]], dict[str, Mapping[str, Any]]]:
    rows = _unique_rows(value, "transfer", TRANSFER_ROWS)
    strata = Counter()
    unseen_families: set[str] = set()
    unseen_family_groups: set[str] = set()
    unseen_family_label_counts: Counter[str] = Counter()
    unseen_family_group_counts: Counter[str] = Counter()
    indexed: dict[str, Mapping[str, Any]] = {}
    seen_exact: set[str] = set()
    seen_family_coordinates: set[tuple[str, int, int, int]] = set()
    seen_certificate_entries: set[str] = set()
    expected_keys = {
        "case_id", "family", "stratum", "prompt", "prompt_sha256",
        "reference_code", "reference_code_sha256", "testbench",
        "testbench_sha256", "interface_sha256", "oracle_sha256",
        "reference_admission_evidence_sha256", "training_disjoint",
        "reference_strategy_sha256", "strategy_absent_from_training",
        "source_authority", "family_provenance",
        "family_provenance_sha256", "family_group",
        "family_group_sha256", "model_visible_fields",
    }
    allowed_strata = {"unseen_family", "unseen_composition", "exact_skeleton_disjoint"}
    for index, row in enumerate(rows):
        label = f"transfer[{index}]"
        _exact_keys(row, expected_keys, label)
        identity = _case_id(row, label)
        family = _holdout._text(row.get("family"), f"{label}.family")
        stratum = _holdout._text(row.get("stratum"), f"{label}.stratum")
        if stratum not in allowed_strata:
            raise ValueError(f"{label}.stratum is invalid")
        strata[stratum] += 1
        if stratum == "unseen_family":
            unseen_families.add(canonical_family_key(family))
            unseen_family_label_counts[canonical_family_key(family)] += 1
        prompt = _content_bound_text(row, "prompt", label)
        reference = _content_bound_text(row, "reference_code", label)
        testbench = _content_bound_text(row, "testbench", label)
        for field in ("oracle_sha256", "reference_admission_evidence_sha256"):
            _holdout._sha256(row.get(field), f"{label}.{field}")
        interface_sha256 = strict_c_interface_sha256(
            prompt, reference, testbench)
        if row.get("interface_sha256") != interface_sha256:
            raise ValueError(f"{label} interface binding is stale")
        source_authority = _holdout._object(
            row.get("source_authority"), f"{label}.source_authority")
        source_key = (
            str(source_authority.get("certificate_profile")),
            str(source_authority.get("dataset_sha256")),
            str(source_authority.get("certificate_sha256")),
        )
        certified_source = certified_sources.get(source_key)
        if certified_source is None:
            raise ValueError(f"{label} does not join an opened transfer source")
        source_row = certified_source.rows.get(identity)
        certificate_entry = certified_source.entries.get(identity)
        if source_row is None or certificate_entry is None:
            raise ValueError(
                f"{label} case identity is absent from its opened transfer source")
        declared_entry_sha256 = _holdout._sha256(
            source_authority.get("certificate_entry_sha256"),
            f"{label}.certificate_entry_sha256",
        )
        if declared_entry_sha256 in seen_certificate_entries:
            raise ValueError(f"{label} reuses a certificate entry")
        source_entry_sha256 = _holdout._canonical_sha256(certificate_entry)
        if declared_entry_sha256 != source_entry_sha256:
            raise ValueError(f"{label} certificate entry binding is stale")
        seen_certificate_entries.add(declared_entry_sha256)
        source_quad = _holdout._strict_quad(source_row, f"{label}.source")
        if source_row.get("family") != family \
                or source_quad.get("instruction") != prompt \
                or source_quad.get("code") != reference \
                or source_quad.get("testbench") != testbench \
                or source_row.get("family_provenance") != \
                row.get("family_provenance"):
            raise ValueError(f"{label} does not match its opened transfer row")
        source_admission = _holdout._object(
            certificate_entry.get("reference_admission"),
            f"{label}.source reference admission",
        )
        source_oracle = _holdout._object(
            certificate_entry.get("oracle"), f"{label}.source oracle")
        if row.get("reference_admission_evidence_sha256") != \
                source_admission.get("evidence_sha256") \
                or row.get("oracle_sha256") != source_oracle.get("sha256"):
            raise ValueError(f"{label} source verifier evidence is stale")
        expected_source_binding = {
            "family_source_binding_profile": family_source_binding.get("profile"),
            "family_source_binding_aggregate_sha256":
                family_source_binding.get("aggregate_sha256"),
        }
        if {
                key: source_authority.get(key)
                for key in expected_source_binding
        } != expected_source_binding:
            raise ValueError(f"{label} family source authority is stale")
        disjoint = _holdout._object(
            row.get("training_disjoint"), f"{label}.training_disjoint")
        exact_sha256 = _holdout._strict_fingerprint({
            "instruction": prompt,
            "code": reference,
            "testbench": testbench,
        }, label)
        if exact_sha256 in seen_exact:
            raise ValueError("transfer repeats an exact quadruplet")
        seen_exact.add(exact_sha256)
        skeleton = _holdout._strict_skeleton(
            {"code": reference}, f"{label}.reference")
        skeleton_sha256 = _holdout._canonical_sha256(skeleton)
        fingerprint = strategy_fingerprint(reference)
        expected_disjoint = transfer_disjointness_evidence(
            case_id=identity,
            source_authority=source_authority,
            training_corpora_sha256=strict_training_digests,
            family=family,
            exact_quadruplet_sha256=exact_sha256,
            code_skeleton_sha256=skeleton_sha256,
            composition_sha256=fingerprint,
            exact_quadruplet_training_occurrences=training_exact_counts.get(
                exact_sha256, 0),
            code_skeleton_training_occurrences=training_skeleton_counts.get(
                skeleton, 0),
            family_training_occurrences=training_family_counts.get(
                canonical_family_key(family), 0),
            composition_training_occurrences=training_strategy_counts.get(
                fingerprint, 0),
        )
        _exact_keys(disjoint, set(expected_disjoint),
                    f"{label}.training_disjoint")
        if dict(disjoint) != expected_disjoint:
            raise ValueError(
                f"{label} training-disjoint classification evidence is stale")
        if disjoint.get("exact_quadruplet") is not True \
                or disjoint.get("code_skeleton") is not True:
            raise ValueError(f"{label} must be exact and skeleton disjoint")
        family_absent = disjoint.get("family") is True
        composition_absent = disjoint.get("composition") is True
        if family_absent and source_authority.get("certificate_profile") != \
                SUPPLEMENTAL_CERTIFICATE_PROFILE:
            raise ValueError(
                f"{label} unseen-family credit requires the supplemental "
                "certificate profile")
        family_provenance = row.get("family_provenance")
        family_provenance_sha256 = _holdout._sha256(
            row.get("family_provenance_sha256"),
            f"{label}.family_provenance_sha256")
        if family_provenance_sha256 != _holdout._canonical_sha256(
                family_provenance):
            raise ValueError(f"{label} family provenance digest is stale")
        if family_absent:
            provenance = _holdout._object(
                family_provenance, f"{label}.family_provenance")
            _exact_keys(provenance, {
                "schema", "registry_namespace", "registry_index",
                "sample_index", "complexity",
                "callable_module", "callable_name", "family",
                "quadruplet_sha256",
            }, f"{label}.family_provenance")
            if provenance.get("schema") != FAMILY_PROVENANCE_SCHEMA \
                    or provenance.get("family") != family:
                raise ValueError(f"{label} unseen-family provenance is invalid")
            for field in ("registry_index", "sample_index", "complexity"):
                _nonnegative_int(
                    provenance.get(field), f"{label}.family_provenance.{field}")
            for field in ("callable_module", "callable_name"):
                _holdout._text(
                    provenance.get(field), f"{label}.family_provenance.{field}")
            _holdout._sha256(
                provenance.get("quadruplet_sha256"),
                f"{label}.family_provenance.quadruplet_sha256")
            _validate_generator_family_projection(
                case_id=identity,
                family=family,
                prompt=prompt,
                reference=reference,
                testbench=testbench,
                provenance=provenance,
                label=label,
            )
            coordinates = (
                str(provenance["registry_namespace"]),
                int(provenance["registry_index"]),
                int(provenance["sample_index"]),
                int(provenance["complexity"]),
            )
            if coordinates in seen_family_coordinates:
                raise ValueError(
                    "transfer repeats generator-family coordinates")
            seen_family_coordinates.add(coordinates)
            family_group = _holdout._object(
                row.get("family_group"), f"{label}.family_group")
            family_group_sha256 = _holdout._sha256(
                row.get("family_group_sha256"),
                f"{label}.family_group_sha256")
            if family_group_sha256 != _holdout._canonical_sha256(family_group):
                raise ValueError(f"{label} family-group digest is stale")
            authority = _family_authority_module()
            expected_group = authority.validate_training_absent_family_group(
                provenance,
                training_family_counts,
                label=f"{label}.family_group",
            )
            if dict(family_group) != expected_group:
                raise ValueError(f"{label} generator-family group is stale")
            group_id = str(expected_group["group_id"])
            unseen_family_groups.add(group_id)
            unseen_family_group_counts[group_id] += 1
        elif family_provenance is not None:
            raise ValueError(
                f"{label} family-seen row must not claim unseen-family provenance")
        else:
            if row.get("family_group") is not None \
                    or row.get("family_group_sha256") != \
                    _holdout._canonical_sha256(None):
                raise ValueError(
                    f"{label} family-seen row must not claim generator-family group")
        if stratum == "unseen_family" and not family_absent:
            raise ValueError(f"{label} unseen-family evidence does not match stratum")
        if stratum == "unseen_composition" and (
                family_absent or not composition_absent):
            raise ValueError(
                f"{label} unseen-composition stratum must be family-seen and composition-absent")
        if stratum == "exact_skeleton_disjoint" and (
                family_absent or composition_absent):
            raise ValueError(
                f"{label} baseline transfer stratum still has stronger disjointness")
        if row.get("reference_strategy_sha256") != fingerprint:
            raise ValueError(f"{label} strategy fingerprint is stale")
        absent = training_strategy_counts.get(fingerprint, 0) == 0
        if row.get("strategy_absent_from_training") is not absent:
            raise ValueError(f"{label} training-strategy novelty is stale")
        _validate_model_hidden_fields(row, label, ["prompt"])
        indexed[identity] = row
    if strata["unseen_family"] < MIN_UNSEEN_FAMILY_ROWS:
        raise ValueError("transfer needs at least 32 entirely unseen-family cases")
    if len(unseen_families) < MIN_UNSEEN_FAMILIES:
        raise ValueError("transfer needs at least four entirely unseen families")
    if len(unseen_family_groups) < MIN_UNSEEN_FAMILIES:
        raise ValueError(
            "transfer needs at least four training-absent generator-family groups")
    if max(unseen_family_label_counts.values()) > \
            2 * min(unseen_family_label_counts.values()):
        raise ValueError("transfer unseen-family labels exceed the 2:1 balance bound")
    if max(unseen_family_group_counts.values()) > \
            2 * min(unseen_family_group_counts.values()):
        raise ValueError(
            "transfer generator-family groups exceed the 2:1 balance bound")
    if strata["unseen_composition"] < MIN_UNSEEN_COMPOSITION_ROWS:
        raise ValueError("transfer needs at least 32 unseen-composition cases")
    return rows, indexed


def _validate_paraphrases(
    value: Any, transfer: Mapping[str, Mapping[str, Any]],
    *,
    renderers: Mapping[str, Callable[[Mapping[str, Any]], str]],
    renderer_source_binding: Mapping[str, Any],
) -> tuple[list[Mapping[str, Any]], list[str]]:
    rows = _unique_rows(value, "paraphrases", PARAPHRASE_ANCHORS)
    families: set[str] = set()
    variant_ids: list[str] = []
    used_anchors: set[str] = set()
    seen_prompts: set[str] = set()
    expected_keys = {
        "case_id", "anchor_case_id", "family", "shared_oracle_sha256",
        "shared_interface_sha256", "variants",
    }
    variant_keys = {
        "variant_id", "prompt", "prompt_sha256", "proof_lineage",
        "semantic_equivalence_evidence",
        "semantic_equivalence_evidence_sha256", "model_visible_fields",
    }
    expected_anchor_ids = set(canonical_paraphrase_anchor_ids(
        list(transfer.values())))
    for index, row in enumerate(rows):
        label = f"paraphrases[{index}]"
        _exact_keys(row, expected_keys, label)
        row_case_id = _case_id(row, label)
        anchor_id = _holdout._text(row.get("anchor_case_id"),
                                   f"{label}.anchor_case_id")
        if anchor_id in used_anchors or anchor_id not in transfer:
            raise ValueError(f"{label} anchor is duplicate or absent from transfer")
        used_anchors.add(anchor_id)
        anchor = transfer[anchor_id]
        family = _holdout._text(row.get("family"), f"{label}.family")
        if family != anchor.get("family"):
            raise ValueError(f"{label} family does not match its transfer anchor")
        families.add(family)
        if row.get("shared_oracle_sha256") != anchor.get("oracle_sha256") \
                or row.get("shared_interface_sha256") != anchor.get("interface_sha256"):
            raise ValueError(f"{label} shared oracle/interface does not match anchor")
        variants = _holdout._array(row.get("variants"), f"{label}.variants")
        if len(variants) != PARAPHRASES_PER_ANCHOR:
            raise ValueError(f"{label} must contain exactly two paraphrases")
        declared_lineages = tuple(
            _holdout._text(
                _holdout._object(raw_variant, f"{label}.variants[{variant_index}]").get(
                    "proof_lineage"),
                f"{label}.variants[{variant_index}].proof_lineage",
            )
            for variant_index, raw_variant in enumerate(variants)
        )
        if declared_lineages != PARAPHRASE_PROOF_LINEAGES:
            raise ValueError(f"{label} paraphrases need independent proof lineages")
        proof_lineages: set[str] = set()
        row_variant_ids = []
        for variant_index, raw_variant in enumerate(variants):
            vlabel = f"{label}.variants[{variant_index}]"
            variant = _holdout._object(raw_variant, vlabel)
            _exact_keys(variant, variant_keys, vlabel)
            variant_id = _holdout._text(variant.get("variant_id"),
                                        f"{vlabel}.variant_id")
            if variant_id in variant_ids:
                raise ValueError(f"{vlabel} duplicate variant identity")
            variant_ids.append(variant_id)
            row_variant_ids.append(variant_id)
            prompt = _content_bound_text(variant, "prompt", vlabel)
            if prompt == anchor.get("prompt") or prompt in seen_prompts:
                raise ValueError(f"{vlabel} is not a distinct paraphrase")
            seen_prompts.add(prompt)
            lineage = _holdout._text(
                variant.get("proof_lineage"), f"{vlabel}.proof_lineage")
            proof_lineages.add(lineage)
            if variant_id != paraphrase_variant_id(anchor_id, lineage, prompt):
                raise ValueError(f"{vlabel} variant identity is not canonical")
            evidence = _holdout._object(
                variant.get("semantic_equivalence_evidence"),
                f"{vlabel}.semantic_equivalence_evidence")
            evidence_sha256 = _holdout._sha256(
                variant.get("semantic_equivalence_evidence_sha256"),
                f"{vlabel}.semantic_equivalence_evidence_sha256")
            if evidence_sha256 != _holdout._canonical_sha256(evidence):
                raise ValueError(f"{vlabel} semantic evidence digest is stale")
            expected_evidence = paraphrase_equivalence_evidence(
                anchor,
                variant_prompt=prompt,
                proof_lineage=lineage,
                renderers=renderers,
                renderer_source_binding=renderer_source_binding,
            )
            if dict(evidence) != expected_evidence:
                raise ValueError(f"{vlabel} semantic proof evidence is stale")
            _validate_model_hidden_fields(variant, vlabel, ["prompt"])
        if proof_lineages != set(PARAPHRASE_PROOF_LINEAGES):
            raise ValueError(f"{label} paraphrases need independent proof lineages")
        if row_case_id != paraphrase_case_id(anchor_id, row_variant_ids):
            raise ValueError(f"{label} anchor identity is not canonical")
    if used_anchors != expected_anchor_ids:
        raise ValueError("paraphrases do not use the canonical outcome-blind anchors")
    if len(families) != MIN_PARAPHRASE_FAMILIES:
        raise ValueError("paraphrases must span exactly eight families")
    return rows, variant_ids


def _validate_repairs(
    value: Any, axis_rows: Mapping[str, Mapping[str, Any]],
    *, tokenizer: Any, tokenizer_sha256: str, seq_len: int,
) -> tuple[list[Mapping[str, Any]], list[str]]:
    rows = _unique_rows(value, "repairs", REPAIR_ROWS)
    modes = Counter()
    source_ids: set[str] = set()
    source_groups: set[str] = set()
    repair_ids: list[str] = []
    expected_keys = {
        "case_id", "source_case_id", "mode", "repair_prompt",
        "repair_prompt_sha256", "mutation_span_profile", "mutation_spans",
        "reference_diff_sha256", "diagnosis_contract_sha256",
        "original_rejection_evidence_sha256", "reference_admission_evidence_sha256",
        "token_budget", "model_visible_fields",
    }
    span_keys = {"start_byte", "end_byte", "rejected_span_sha256"}
    for index, row in enumerate(rows):
        label = f"repairs[{index}]"
        _exact_keys(row, expected_keys, label)
        repair_id = _case_id(row, label)
        repair_ids.append(repair_id)
        source_id = _holdout._text(row.get("source_case_id"),
                                   f"{label}.source_case_id")
        if source_id in source_ids or source_id not in axis_rows:
            raise ValueError(f"{label} source is duplicate or absent from Axis-B")
        source_ids.add(source_id)
        source = axis_rows[source_id]
        source_group = str(source["group_id"])
        if source_group in source_groups:
            raise ValueError(f"{label} reuses an Axis-B source group")
        source_groups.add(source_group)
        mode = _holdout._text(row.get("mode"), f"{label}.mode")
        if mode != source.get("mode") or mode not in FAILURE_MODES:
            raise ValueError(f"{label} mode does not match its source case")
        modes[mode] += 1
        prompt = _content_bound_text(row, "repair_prompt", label)
        rejected = str(source["rejected_code"])
        reference = str(source["reference_code"])
        if prompt.count(rejected) != 1:
            raise ValueError(f"{label} repair prompt must contain rejected code exactly once")
        if row.get("mutation_span_profile") != MUTATION_SPAN_PROFILE:
            raise ValueError(f"{label} mutation span profile is invalid")
        spans = _holdout._array(row.get("mutation_spans"), f"{label}.mutation_spans")
        if not spans:
            raise ValueError(f"{label} mutation spans are empty")
        rejected_bytes = rejected.encode("utf-8")
        validated_spans = []
        prior: tuple[int, int] | None = None
        for span_index, raw_span in enumerate(spans):
            span_label = f"{label}.mutation_spans[{span_index}]"
            span = _holdout._object(raw_span, span_label)
            _exact_keys(span, span_keys, span_label)
            start = _nonnegative_int(span.get("start_byte"), f"{span_label}.start_byte")
            end = _nonnegative_int(span.get("end_byte"), f"{span_label}.end_byte")
            if start > end or end > len(rejected_bytes):
                raise ValueError(f"{span_label} is outside rejected code")
            identity = (start, end)
            if prior is not None and identity <= prior:
                raise ValueError(f"{label} mutation spans are not strictly ordered")
            prior = identity
            if hashlib.sha256(rejected_bytes[start:end]).hexdigest() != \
                    span.get("rejected_span_sha256"):
                raise ValueError(f"{span_label} digest mismatch")
            validated_spans.append(dict(span))
        if validated_spans != rejected_mutation_spans(rejected, reference):
            raise ValueError(f"{label} mutation spans do not match the canonical diff")
        budget = _holdout._object(row.get("token_budget"), f"{label}.token_budget")
        expected_budget = repair_token_budget(
            prompt=prompt,
            mode=mode,
            spans=validated_spans,
            rejected_code=rejected,
            reference_code=reference,
            tokenizer=tokenizer,
            tokenizer_sha256=tokenizer_sha256,
            seq_len=seq_len,
        )
        _exact_keys(budget, set(expected_budget), f"{label}.token_budget")
        if dict(budget) != expected_budget:
            raise ValueError(f"{label} repair token budget is stale")
        if budget.get("fits_with_reasoning_headroom") is not True:
            raise ValueError(f"{label} cannot fit one reference repair in context")
        if reference_diff_sha256(rejected, reference) != row.get(
                "reference_diff_sha256"):
            raise ValueError(f"{label} reference repair diff is stale")
        for field in (
                "diagnosis_contract_sha256", "original_rejection_evidence_sha256",
                "reference_admission_evidence_sha256"):
            _holdout._sha256(row.get(field), f"{label}.{field}")
        if row.get("diagnosis_contract_sha256") != \
                REPAIR_DIAGNOSIS_CONTRACT_SHA256:
            raise ValueError(f"{label} diagnosis contract is stale")
        if row.get("original_rejection_evidence_sha256") != source.get(
                "rejected_failure_evidence_sha256"):
            raise ValueError(f"{label} rejection evidence does not match source")
        if row.get("reference_admission_evidence_sha256") != source.get(
                "reference_admission_evidence_sha256"):
            raise ValueError(f"{label} admission evidence does not match source")
        _validate_model_hidden_fields(row, label, ["repair_prompt"])
    expected = {mode: REPAIRS_PER_MODE for mode in FAILURE_MODES}
    if dict(modes) != expected:
        raise ValueError("repairs must contain exactly six cases per failure mode")
    return rows, repair_ids


def _extract_training_code(row: Any, label: str) -> str:
    item = _holdout._object(row, label)
    quad = item.get("quadruplet")
    if isinstance(quad, Mapping) and isinstance(quad.get("code"), str):
        return _holdout._text(quad.get("code"), f"{label}.quadruplet.code")
    if isinstance(item.get("code"), str):
        return _holdout._text(item.get("code"), f"{label}.code")
    response = item.get("response")
    if not isinstance(response, str):
        raise ValueError(f"{label} has no extractable strict-C code")
    code = response
    if "</thought>" in code:
        code = code.split("</thought>", 1)[1]
    if "<response>" in code:
        code = code.split("<response>", 1)[1].split("</response>", 1)[0]
    fenced = re.findall(r"```(?:c)?\s*\n(.*?)```", code, flags=re.DOTALL)
    if fenced:
        code = fenced[-1]
    return _holdout._text(code, f"{label}.response code")


def _extract_training_family(row: Any, label: str) -> str:
    """Return one unambiguous source-family label for transfer classification."""
    item = _holdout._object(row, label)
    quad = item.get("quadruplet")
    candidates = []
    for container in (item, quad if isinstance(quad, Mapping) else {}):
        for field in ("family", "topic"):
            value = container.get(field)
            if isinstance(value, str) and value.strip():
                candidates.append(value)
    labels = {canonical_family_key(value) for value in candidates}
    if not labels:
        raise ValueError(
            f"{label} lacks family/topic metadata required for unseen-family proof")
    if len(labels) != 1:
        raise ValueError(f"{label} has conflicting family/topic metadata")
    return next(iter(labels))


def _validate_protocol(manifest: Mapping[str, Any]) -> None:
    source = _holdout._object(manifest.get("source_state"), "source_state")
    _exact_keys(source, {
        "git_head", "status_sha256", "tracked_diff_sha256",
        "untracked_inventory_sha256", "source_state_sha256",
    }, "source_state")
    head = _holdout._text(source.get("git_head"), "source_state.git_head")
    if _GIT_SHA_RE.fullmatch(head) is None:
        raise ValueError("source_state.git_head must be a full lowercase Git SHA")
    for field in (
            "status_sha256", "tracked_diff_sha256", "untracked_inventory_sha256",
            "source_state_sha256"):
        _holdout._sha256(source.get(field), f"source_state.{field}")

    verifier = _holdout._object(manifest.get("verifier"), "verifier")
    _exact_keys(verifier, {
        "container_mode", "host_execution", "docker_image_digest", "gcc_major",
        "c_standard", "compile_flags", "sanitizers", "bound_execution_checks",
    }, "verifier")
    if verifier.get("container_mode") is not True \
            or verifier.get("host_execution") is not False \
            or verifier.get("bound_execution_checks") is not True:
        raise ValueError("verifier must require sandboxed bound execution without host fallback")
    image = _holdout._text(verifier.get("docker_image_digest"),
                           "verifier.docker_image_digest")
    if not image.startswith("sha256:") or _SHA256_RE.fullmatch(image[7:]) is None:
        raise ValueError("verifier Docker image must use an immutable SHA-256 digest")
    if verifier.get("gcc_major") != 13 or verifier.get("c_standard") != "c11":
        raise ValueError("verifier must bind the GCC-13 strict-C11 oracle")
    if tuple(verifier.get("compile_flags", ())) != REQUIRED_GCC_FLAGS:
        raise ValueError("verifier compile flags do not match the calibrated oracle")
    if tuple(verifier.get("sanitizers", ())) != ("address", "undefined"):
        raise ValueError("verifier must bind ASan and UBSan")

    decoding = _holdout._object(manifest.get("decoding"), "decoding")
    _exact_keys(decoding, {
        "method", "sampling", "budget", "eos_required",
        "truncation_is_pass", "reasoning_format", "reasoning_envelope_sha256",
        "extraction_contract_sha256",
    }, "decoding")
    if decoding.get("method") != "greedy_argmax" \
            or decoding.get("sampling") is not False \
            or decoding.get("budget") != "seq_len_minus_exact_prompt_tokens" \
            or decoding.get("eos_required") is not True \
            or decoding.get("truncation_is_pass") is not False \
            or decoding.get("reasoning_format") != "think-v1":
        raise ValueError("decoding must be greedy, full-remaining-context, and fail-closed")
    for field in ("reasoning_envelope_sha256", "extraction_contract_sha256"):
        _holdout._sha256(decoding.get(field), f"decoding.{field}")

    execution = _holdout._object(manifest.get("execution"), "execution")
    _exact_keys(execution, {
        "split_seed", "replicates", "unchanged_base", "identical_case_order",
        "deterministic_algorithms", "cublas_workspace_config",
        "cudnn_benchmark", "generation_case_order_sha256",
        "repair_case_order_sha256",
    }, "execution")
    if execution.get("split_seed") != 0:
        raise ValueError("execution split seed must remain zero")
    replicates = _holdout._array(execution.get("replicates"), "execution.replicates")
    if len(replicates) != 2:
        raise ValueError("execution requires two counterbalanced replicates")
    for index, (raw, seed, order) in enumerate(zip(
            replicates, REQUIRED_TRAINING_SEEDS, REQUIRED_ARM_ORDERS)):
        replicate = _holdout._object(raw, f"execution.replicates[{index}]")
        _exact_keys(replicate, {"training_seed", "order"},
                    f"execution.replicates[{index}]")
        if replicate.get("training_seed") != seed \
                or tuple(replicate.get("order", ())) != order:
            raise ValueError("execution arm orders or matched seeds changed")
    if execution.get("unchanged_base") is not True \
            or execution.get("identical_case_order") is not True \
            or execution.get("deterministic_algorithms") is not True \
            or execution.get("cublas_workspace_config") != ":4096:8" \
            or execution.get("cudnn_benchmark") is not False:
        raise ValueError("execution deterministic/control posture is incomplete")
    _holdout._sha256(execution.get("generation_case_order_sha256"),
                     "execution.generation_case_order_sha256")
    _holdout._sha256(execution.get("repair_case_order_sha256"),
                     "execution.repair_case_order_sha256")

    taxonomy = _holdout._array(manifest.get("outcome_taxonomy"), "outcome_taxonomy")
    if tuple(taxonomy) != OUTCOME_TAXONOMY:
        raise ValueError("outcome taxonomy must retain every disjoint failure class")

    metrics = _holdout._object(manifest.get("metrics"), "metrics")
    _exact_keys(metrics, {"breadth", "repairability", "promotion"}, "metrics")
    breadth = _holdout._object(metrics.get("breadth"), "metrics.breadth")
    _exact_keys(breadth, {
        "floor_aggregation", "floor_strata", "strategy_fingerprint_version",
        "valid_novel_strategy_rate", "largest_valid_strategy_cluster_share",
    }, "metrics.breadth")
    if breadth.get("floor_aggregation") != "minimum_family_balanced_valid_rate" \
            or tuple(breadth.get("floor_strata", ())) != PRIMARY_VALIDITY_STRATA \
            or breadth.get("strategy_fingerprint_version") != \
            STRATEGY_FINGERPRINT_VERSION \
            or breadth.get("valid_novel_strategy_rate") is not True \
            or breadth.get("largest_valid_strategy_cluster_share") is not True:
        raise ValueError("breadth metrics do not preserve transfer and anti-collapse gates")
    repairability = _holdout._object(
        metrics.get("repairability"), "metrics.repairability")
    _exact_keys(repairability, {
        "defect_class_accuracy", "diagnosis_span_overlap",
        "fresh_validated_repair_rate", "token_normalized_edit_distance",
        "p50_p90_excess_distance", "off_site_hunk_count",
        "can_rescue_invalid_output",
    }, "metrics.repairability")
    if any(repairability.get(field) is not True for field in (
            "defect_class_accuracy", "diagnosis_span_overlap",
            "fresh_validated_repair_rate", "token_normalized_edit_distance",
            "p50_p90_excess_distance", "off_site_hunk_count")) \
            or repairability.get("can_rescue_invalid_output") is not False:
        raise ValueError("repairability contract is incomplete or rescues invalid output")
    promotion = _holdout._object(metrics.get("promotion"), "metrics.promotion")
    _exact_keys(promotion, {
        "validity_non_regression", "breadth_non_regression",
        "both_arm_orders_required", "unchanged_base_required",
        "single_order_can_promote",
    }, "metrics.promotion")
    if promotion != {
        "validity_non_regression": "every_primary_stratum_vs_control_and_unchanged_base",
        "breadth_non_regression": "floor_and_strategy_coverage_vs_control_and_unchanged_base",
        "both_arm_orders_required": True,
        "unchanged_base_required": True,
        "single_order_can_promote": False,
    }:
        raise ValueError("promotion guardrails do not match D-20260808-62")


def _binding_keys(value: Any, label: str, *, row_count: bool = False,
                  kind: bool = False) -> Mapping[str, Any]:
    binding = _holdout._object(value, label)
    expected = {"path", "sha256", "byte_length"}
    if row_count:
        expected.add("row_count")
    if kind:
        expected.add("kind")
    _exact_keys(binding, expected, label)
    if row_count:
        _positive_int(binding.get("row_count"), f"{label}.row_count")
    if kind and binding.get("kind") not in {"strict_c", "english"}:
        raise ValueError(f"{label}.kind must be strict_c or english")
    return binding


def _fixed_strict_c_mutation_catalog() -> tuple[str, ...]:
    scripts_root = Path(__file__).resolve().parents[1] / "scripts"
    if str(scripts_root) not in sys.path:
        sys.path.insert(0, str(scripts_root))
    from holdout_v2_builder_common import STRICT_C_MUTATION_CATALOG

    return tuple(STRICT_C_MUTATION_CATALOG)


def _load_transfer_sources(
    value: Any,
    *,
    stack: ExitStack,
    root: Path,
    training_rows: Sequence[Sequence[Any]],
    training_digests: Sequence[str],
) -> tuple[
    dict[tuple[str, str, str], _CertifiedTransferSource],
    list[Any],
]:
    """Open and canonically validate both source dataset/certificate pairs."""
    specs = _holdout._array(value, "cases.transfer_sources")
    expected_profiles = (
        ORDINARY_CERTIFICATE_PROFILE,
        SUPPLEMENTAL_CERTIFICATE_PROFILE,
    )
    if len(specs) != len(expected_profiles):
        raise ValueError("matrix requires exactly two transfer authority sources")
    catalog = _fixed_strict_c_mutation_catalog()
    lane = {
        "admission_contract": "admit_c_quad_current",
        "mutation_catalog": list(catalog),
    }
    sources: dict[tuple[str, str, str], _CertifiedTransferSource] = {}
    snapshots: list[Any] = []
    for index, (raw_spec, expected_profile) in enumerate(
            zip(specs, expected_profiles)):
        label = f"cases.transfer_sources[{index}]"
        spec = _holdout._object(raw_spec, label)
        _exact_keys(spec, {"profile", "dataset", "certificate"}, label)
        if spec.get("profile") != expected_profile:
            raise ValueError(f"{label}.profile is not canonical")
        dataset_binding = _binding_keys(
            spec.get("dataset"), f"{label}.dataset", row_count=True)
        certificate_binding = _binding_keys(
            spec.get("certificate"), f"{label}.certificate")
        dataset_snapshot, _ = _holdout._snapshot_binding(
            stack, root, dataset_binding, f"{label}.dataset")
        certificate_snapshot, _ = _holdout._snapshot_binding(
            stack, root, certificate_binding, f"{label}.certificate")
        snapshots.extend((dataset_snapshot, certificate_snapshot))
        if dataset_snapshot.source_path == certificate_snapshot.source_path:
            raise ValueError(f"{label} dataset and certificate must be distinct")
        validator = (
            _holdout._validate_strict_c_supplemental
            if expected_profile == SUPPLEMENTAL_CERTIFICATE_PROFILE
            else _holdout._validate_strict_c
        )
        validated_rows, _families, validated_catalog = validator(
            lane,
            dataset_snapshot,
            certificate_snapshot,
            dataset_binding,
            training_rows,
            training_digests,
        )
        if tuple(validated_catalog) != catalog:
            raise ValueError(f"{label} mutation catalog is stale")
        rows = _holdout._unique_case_rows(validated_rows, f"{label}.dataset")
        certificate = _holdout._object(
            _holdout._json(certificate_snapshot, f"{label}.certificate"),
            f"{label}.certificate",
        )
        entries = _holdout._unique_case_rows(
            _holdout._array(
                certificate.get("entries"), f"{label}.certificate.entries"),
            f"{label}.certificate.entries",
        )
        entry_digests = [
            _holdout._canonical_sha256(entry) for entry in entries.values()
        ]
        if len(set(entry_digests)) != len(entry_digests):
            raise ValueError(f"{label} repeats a certificate entry digest")
        key = (
            expected_profile,
            dataset_snapshot.sha256,
            certificate_snapshot.sha256,
        )
        if key in sources:
            raise ValueError("matrix repeats a transfer authority source")
        sources[key] = _CertifiedTransferSource(
            profile=expected_profile,
            dataset_sha256=dataset_snapshot.sha256,
            certificate_sha256=certificate_snapshot.sha256,
            rows=rows,
            entries=entries,
        )
    return sources, snapshots


@contextmanager
def load_validity_breadth_matrix(
    manifest_path: str | os.PathLike[str],
    *,
    repo_root: str | os.PathLike[str] | None = None,
) -> Iterator[ValidityBreadthMatrixBundle]:
    """Snapshot and validate one complete pre-launch evaluation matrix."""
    root = Path(repo_root if repo_root is not None else os.getcwd()).resolve()
    manifest_abs = Path(os.path.abspath(manifest_path))
    try:
        if os.path.commonpath((str(root), str(manifest_abs))) != str(root):
            raise ValueError("matrix manifest must be inside repository root")
    except ValueError as exc:
        raise ValueError("matrix manifest must be inside repository root") from exc
    if manifest_abs.resolve(strict=False) != manifest_abs:
        raise ValueError("matrix manifest must not traverse symlinks")

    with ExitStack() as stack:
        held_renderers, held_renderer_source_binding, renderer_snapshots = \
            _load_paraphrase_renderers(stack)
        family_authority = _family_authority_module()
        family_paths = family_authority.family_source_paths()
        family_snapshots = [stack.enter_context(snapshot_regular_file(
            path, label=f"matrix family replay source {index}"))
            for index, path in enumerate(family_paths)]
        for index, snapshot in enumerate(family_snapshots):
            _holdout._require_singly_linked(
                snapshot, f"matrix family replay source {index}")
        held_family_source_binding = \
            family_authority.public_family_source_binding(
                family_authority.family_source_binding_from_digests({
                    Path(snapshot.source_path).absolute(): snapshot.sha256
                    for snapshot in family_snapshots
                }))
        staged_family_root = family_authority.stage_family_source_snapshots(
            family_snapshots,
            stack.enter_context(tempfile.TemporaryDirectory(
                prefix="cmodels-matrix-family-replay-")),
        )
        manifest_snapshot = stack.enter_context(snapshot_regular_file(
            manifest_abs, label="validity-breadth matrix manifest"))
        _holdout._require_singly_linked(
            manifest_snapshot, "validity-breadth matrix manifest")
        manifest = _holdout._object(
            _holdout._json(manifest_snapshot, "validity-breadth matrix manifest"),
            "validity-breadth matrix manifest")
        _exact_keys(manifest, {
            "schema_version", "kind", "decision", "source_state", "model",
            "cases", "strategy", "verifier", "decoding", "execution",
            "outcome_taxonomy", "metrics",
        }, "validity-breadth matrix manifest")
        if manifest.get("schema_version") != SCHEMA_VERSION \
                or manifest.get("kind") != MANIFEST_KIND \
                or manifest.get("decision") != DECISION_ID:
            raise ValueError("validity-breadth matrix identity is invalid")
        _validate_protocol(manifest)

        model = _holdout._object(manifest.get("model"), "model")
        _exact_keys(model, {
            "base_checkpoint", "base_sidecar", "tokenizer", "training_corpora",
            "required_stage", "seq_len",
        }, "model")
        if model.get("required_stage") != "english_continuation" \
                or model.get("seq_len") != 3072:
            raise ValueError("matrix requires the current 3,072-token English continuation base")

        base_checkpoint_binding = _binding_keys(
            model.get("base_checkpoint"), "model.base_checkpoint")
        base_sidecar_binding = _binding_keys(
            model.get("base_sidecar"), "model.base_sidecar")
        tokenizer_binding = _binding_keys(model.get("tokenizer"), "model.tokenizer")
        base_checkpoint, _ = _holdout._snapshot_binding(
            stack, root, base_checkpoint_binding, "model.base_checkpoint")
        base_sidecar, _ = _holdout._snapshot_binding(
            stack, root, base_sidecar_binding, "model.base_sidecar")
        tokenizer, _ = _holdout._snapshot_binding(
            stack, root, tokenizer_binding, "model.tokenizer")
        with tokenizer.open_binary() as tokenizer_handle:
            tokenizer_bytes = tokenizer_handle.read()

        training_bindings = _holdout._array(
            model.get("training_corpora"), "model.training_corpora")
        if len(training_bindings) < 2:
            raise ValueError("matrix must bind all strict-C and English training corpora")
        training_snapshots = []
        strict_training_rows: list[Sequence[Any]] = []
        strict_training_digests: list[str] = []
        computed_training_strategies: Counter[str] = Counter()
        training_family_counts: Counter[str] = Counter()
        training_exact_counts: Counter[str] = Counter()
        training_skeleton_counts: Counter[str] = Counter()
        kinds = Counter()
        for index, raw_binding in enumerate(training_bindings):
            label = f"model.training_corpora[{index}]"
            binding = _binding_keys(raw_binding, label, kind=True)
            snapshot, _ = _holdout._snapshot_binding(stack, root, binding, label)
            training_snapshots.append(snapshot)
            kind = str(binding["kind"])
            kinds[kind] += 1
            if kind == "strict_c":
                strict_training_digests.append(snapshot.sha256)
                rows = _holdout._records(snapshot, label)
                if not rows:
                    raise ValueError(f"{label} must be nonempty")
                strict_training_rows.append(rows)
                for row_index, row in enumerate(rows):
                    row_label = f"{label}[{row_index}]"
                    code = _extract_training_code(row, row_label)
                    computed_training_strategies[strategy_fingerprint(code)] += 1
                    training_family_counts[
                        _extract_training_family(row, row_label)] += 1
                    training_exact_counts[
                        _holdout._strict_fingerprint(row, row_label)] += 1
                    training_skeleton_counts[
                        _holdout._strict_skeleton(row, row_label)] += 1
        if not kinds["strict_c"] or not kinds["english"]:
            raise ValueError("matrix must bind at least one strict-C and one English corpus")

        strategy = _holdout._object(manifest.get("strategy"), "strategy")
        _exact_keys(strategy, {"implementation", "catalog"}, "strategy")
        implementation_binding = _binding_keys(
            strategy.get("implementation"), "strategy.implementation")
        catalog_binding = _binding_keys(strategy.get("catalog"), "strategy.catalog")
        implementation, _ = _holdout._snapshot_binding(
            stack, root, implementation_binding, "strategy.implementation")
        catalog_snapshot, _ = _holdout._snapshot_binding(
            stack, root, catalog_binding, "strategy.catalog")
        live_implementation_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        if implementation.sha256 != live_implementation_sha256:
            raise ValueError("strategy implementation binding does not match loaded validator")
        catalog = _holdout._object(
            _holdout._json(catalog_snapshot, "strategy catalog"), "strategy catalog")
        _exact_keys(catalog, {
            "schema", "implementation", "implementation_sha256",
            "strict_c_training_corpora_sha256", "fingerprints",
        }, "strategy catalog")
        if catalog.get("schema") != STRATEGY_CATALOG_SCHEMA \
                or catalog.get("implementation") != STRATEGY_FINGERPRINT_VERSION \
                or catalog.get("implementation_sha256") != implementation.sha256:
            raise ValueError("strategy catalog implementation binding is stale")
        if catalog.get("strict_c_training_corpora_sha256") != strict_training_digests:
            raise ValueError("strategy catalog training-corpus binding is stale")
        fingerprints = _holdout._array(catalog.get("fingerprints"),
                                       "strategy catalog fingerprints")
        catalog_fingerprints = []
        for index, fingerprint in enumerate(fingerprints):
            catalog_fingerprints.append(_holdout._sha256(
                fingerprint, f"strategy catalog fingerprint {index}"))
        if catalog_fingerprints != sorted(set(catalog_fingerprints)):
            raise ValueError("strategy catalog fingerprints must be sorted and unique")
        if set(catalog_fingerprints) != set(computed_training_strategies):
            raise ValueError("strategy catalog does not match bound strict-C corpora")
        training_strategies = frozenset(catalog_fingerprints)

        cases = _holdout._object(manifest.get("cases"), "cases")
        _exact_keys(cases, {
            "axis_b_generation", "transfer", "transfer_sources",
            "paraphrases", "repairs",
        }, "cases")
        case_specs = (
            ("axis_b_generation", AXIS_B_ROWS),
            ("transfer", TRANSFER_ROWS),
            ("paraphrases", PARAPHRASE_ANCHORS),
            ("repairs", REPAIR_ROWS),
        )
        case_snapshots = {}
        case_values = {}
        for name, expected_rows in case_specs:
            label = f"cases.{name}"
            binding = _binding_keys(cases.get(name), label, row_count=True)
            if binding.get("row_count") != expected_rows:
                raise ValueError(f"{label}.row_count does not match the matrix contract")
            snapshot, _ = _holdout._snapshot_binding(stack, root, binding, label)
            case_snapshots[name] = snapshot
            case_values[name] = _holdout._json(snapshot, label)
        certified_transfer_sources, transfer_source_snapshots = \
            _load_transfer_sources(
                cases.get("transfer_sources"),
                stack=stack,
                root=root,
                training_rows=strict_training_rows,
                training_digests=strict_training_digests,
            )

        paths = {
            manifest_abs,
            Path(base_checkpoint.source_path), Path(base_sidecar.source_path),
            Path(tokenizer.source_path), Path(implementation.source_path),
            Path(catalog_snapshot.source_path),
            *(Path(snapshot.source_path) for snapshot in training_snapshots),
            *(Path(snapshot.source_path) for snapshot in case_snapshots.values()),
            *(Path(snapshot.source_path)
              for snapshot in transfer_source_snapshots),
            *(Path(snapshot.source_path) for snapshot in renderer_snapshots),
        }
        expected_paths = 6 + len(training_snapshots) + len(case_snapshots) \
            + len(transfer_source_snapshots) + len(renderer_snapshots)
        if len(paths) != expected_paths:
            raise ValueError("matrix manifest and every bound artifact must be distinct files")

        axis_rows, axis_index = _validate_axis_rows(case_values["axis_b_generation"])
        transfer_rows, transfer_index = _validate_transfer_rows(
            case_values["transfer"],
            training_strategy_counts=computed_training_strategies,
            training_family_counts=training_family_counts,
            training_exact_counts=training_exact_counts,
            training_skeleton_counts=training_skeleton_counts,
            strict_training_digests=strict_training_digests,
            family_source_binding=held_family_source_binding,
            certified_sources=certified_transfer_sources,
        )
        _fresh_validate_generator_family_projections(
            transfer_rows, held_family_source_binding, staged_family_root)
        paraphrase_rows, paraphrase_variant_ids = _validate_paraphrases(
            case_values["paraphrases"], transfer_index,
            renderers=held_renderers,
            renderer_source_binding=held_renderer_source_binding,
        )
        held_tokenizer = ReasoningTokenizer.from_bytes(
            tokenizer_bytes, source=tokenizer.source_path)
        repair_rows, repair_ids = _validate_repairs(
            case_values["repairs"], axis_index,
            tokenizer=held_tokenizer,
            tokenizer_sha256=tokenizer.sha256,
            seq_len=int(model["seq_len"]),
        )

        generation_order = [
            *(str(row["case_id"]) for row in axis_rows),
            *(str(row["case_id"]) for row in transfer_rows),
            *paraphrase_variant_ids,
        ]
        generation_order_sha256 = _holdout._canonical_sha256(generation_order)
        repair_order_sha256 = _holdout._canonical_sha256(repair_ids)
        execution = _holdout._object(manifest.get("execution"), "execution")
        if execution.get("generation_case_order_sha256") != generation_order_sha256:
            raise ValueError("generation case order digest is stale")
        if execution.get("repair_case_order_sha256") != repair_order_sha256:
            raise ValueError("repair case order digest is stale")
        family_authority.validate_public_family_source_binding(
            family_authority.public_family_source_binding(
                family_authority.family_source_bindings()),
            expected=held_family_source_binding,
        )
        for snapshot in (*transfer_source_snapshots, *renderer_snapshots):
            snapshot.assert_unchanged()

        yield ValidityBreadthMatrixBundle(
            manifest_sha256=manifest_snapshot.sha256,
            source_state_sha256=str(manifest["source_state"]["source_state_sha256"]),
            base_checkpoint_path=base_checkpoint.source_path,
            base_checkpoint_sha256=base_checkpoint.sha256,
            base_sidecar_path=base_sidecar.source_path,
            base_sidecar_sha256=base_sidecar.sha256,
            tokenizer_path=tokenizer.source_path,
            tokenizer_sha256=tokenizer.sha256,
            tokenizer_bytes=tokenizer_bytes,
            seq_len=int(model["seq_len"]),
            reasoning_format=str(manifest["decoding"]["reasoning_format"]),
            verifier_image_digest=str(manifest["verifier"]["docker_image_digest"]),
            axis_b_rows=tuple(axis_rows),
            transfer_rows=tuple(transfer_rows),
            paraphrase_rows=tuple(paraphrase_rows),
            repair_rows=tuple(repair_rows),
            generation_case_order_sha256=generation_order_sha256,
            repair_case_order_sha256=repair_order_sha256,
            training_strategy_fingerprints=training_strategies,
        )

        manifest_snapshot.assert_unchanged()
        base_checkpoint.assert_unchanged()
        base_sidecar.assert_unchanged()
        tokenizer.assert_unchanged()
        implementation.assert_unchanged()
        catalog_snapshot.assert_unchanged()
        for snapshot in (
                *training_snapshots,
                *case_snapshots.values(),
                *transfer_source_snapshots):
            snapshot.assert_unchanged()
        for snapshot in family_snapshots:
            snapshot.assert_unchanged()
        for snapshot in renderer_snapshots:
            snapshot.assert_unchanged()
        family_authority.validate_public_family_source_binding(
            family_authority.public_family_source_binding(
                family_authority.family_source_bindings()),
            expected=held_family_source_binding,
        )
