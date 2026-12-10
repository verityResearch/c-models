"""Deterministic logic oracles for English formal-logic candidate families.

These make an English reasoning triplet *verifiable*, not merely judged: a family
embeds a machine-checkable ``_check`` record and ``verify_english_family.py``
re-derives the stated conclusion here. This is the English analog of the strict-C
compiler oracle -- the conclusion is a *provable truth*, computed independently of
the natural-language text, so a family whose prose disagrees with its own logic is
rejected before any LLM judge is consulted.

Supported truth-functional connectives in expressions: ``and``, ``or``, ``not``,
variable names, and ``True``/``False``. Implication ``P -> Q`` is written
``(not P) or Q``; biconditional ``P <-> Q`` as ``(P and Q) or (not P and not Q)``.
Evaluation is a recursive AST walk (NO ``eval``), so it is safe and deterministic.
"""
import ast
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import hmac
import importlib
import importlib.machinery
import inspect
import itertools
import json
import marshal
import os
from pathlib import Path
import re
import stat
import sys
import threading
import types
from typing import Any, Dict, Iterable, List, Mapping


# Populated only by the exact-byte support loader below.  In particular, do
# not import these modules normally: timestamp-valid stale bytecode must never
# become authoritative before the trusted loader gets a chance to run.
canonical_finite_monadic_structure: Any = None
finite_monadic_entailment: Any = None
canonical_finite_set_relation_structure: Any = None
finite_set_relation_identity: Any = None
canonical_finite_relational_structure: Any = None
finite_relational_entailment: Any = None
finite_relational_countermodel: Any = None
finite_relational_denotation_key: Any = None


_RESPONSE_SHA256_KEY = "response_sha256"
_SAMPLE_SHA256_KEY = "sample_sha256"
_SAMPLE_CONTRACT_KEY = "sample_contract"
_SAMPLE_CONTRACT_SCHEMA = "english-family-sample-v1"
_MAX_CONTRACT_GLOBAL_INDEX = 2_147_483_647
_MAX_CONTRACT_COMPLEXITY = 3
_FAMILY_NAME_RE = re.compile(r"family_[a-z0-9_]{1,120}\Z")
_MAX_PROBABILITY_INTEGER = 1_000_000
_MAX_PROBABILITY_TERMS = 8
_ORACLE_BINDING_KEYS = frozenset({
    _RESPONSE_SHA256_KEY,
    _SAMPLE_SHA256_KEY,
    _SAMPLE_CONTRACT_KEY,
})
_PROBABILITY_BINDING_KEYS = _ORACLE_BINDING_KEYS
MAX_BOOLEAN_VARIABLES = 6
MAX_BOOLEAN_PREMISES = 8
MAX_BOOLEAN_EXPRESSION_CHARS = 512
MAX_BOOLEAN_AST_NODES = 128
MAX_BOOLEAN_AST_DEPTH = 32
MAX_BOOLEAN_WORK_UNITS = 262_144
_BOOLEAN_IDENTIFIER_RE = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,31}\Z")
_CANONICAL_SCRIPTS_ROOT = Path(__file__).resolve().parent
_CANONICAL_REGISTRY_PATH = _CANONICAL_SCRIPTS_ROOT / "english_families.py"
_CANONICAL_TOPICS_ROOT = _CANONICAL_SCRIPTS_ROOT / "english_topics"
_CANONICAL_FAMILY_CONTRACT_PATH = (
    _CANONICAL_SCRIPTS_ROOT / "family_contract.py"
)
_CANONICAL_REGISTRY_CACHE = None
_CANONICAL_REGISTRY_LAYOUT = None
_CANONICAL_REGISTRY_SOURCE_SHA256 = None
_CANONICAL_REGISTRY_SOURCE_IDENTITY = None
_CANONICAL_FAMILY_TRUST = types.MappingProxyType({})
_CANONICAL_FAMILY_TRUST_ENTRIES: tuple[tuple[str, Any], ...] = ()
_CANONICAL_REGISTRY_PUBLICATION = None
_CANONICAL_FAMILY_CONTRACT_CACHE = None
_CANONICAL_FAMILY_CONTRACT_TRUST = None
_CANONICAL_FAMILY_CONTRACT_PUBLICATION = None
_CANONICAL_SUPPORT_TRUST = types.MappingProxyType({})
_CANONICAL_SUPPORT_TRUST_ENTRIES: tuple[tuple[str, Any], ...] = ()
_CANONICAL_SUPPORT_PUBLICATION = None
_TRUSTED_SOURCE_LOAD_LOCK = threading.RLock()
_MAX_FAMILY_SOURCE_BYTES = 2 * 1024 * 1024
_MAX_RUNTIME_FINGERPRINT_ITEMS = 50_000
_MAX_RUNTIME_FINGERPRINT_DEPTH = 32
_MAX_TRUSTED_REGISTRY_ATTEMPTS = 4


@dataclass(frozen=True)
class _FamilyRegistryPublication:
    """Immutable authority published immediately before the registry cache."""

    registry: Any
    layout: tuple[Any, ...]
    trust_map: Mapping[str, Any]
    trust_entries: tuple[tuple[str, Any], ...]
    registry_source_sha256: str
    registry_source_identity: tuple[int, ...]
    support_publication: "_SupportTrustPublication"


@dataclass(frozen=True)
class _SupportTrustPublication:
    """Immutable authority for the exact-byte finite support modules."""

    trust_map: Mapping[str, Any]
    trust_entries: tuple[tuple[str, Any], ...]


@dataclass(frozen=True)
class _FamilyRegistryGeneration:
    """One completely published registry generation captured by identity.

    The cache is intentionally lock-free on healthy replay.  Capturing every
    mutable publication surface lets a selected-family reader prove that a
    concurrent invalidation/reload did not splice objects from two generations
    into one trust decision.
    """

    publication: _FamilyRegistryPublication
    registry: Any
    layout: tuple[Any, ...]
    trust_map: Mapping[str, Any]
    families: tuple[Any, ...]
    trust_entries: tuple[tuple[str, Any], ...]
    module_entries: tuple[tuple[str, Any], ...]
    registry_source_sha256: str
    registry_source_identity: tuple[int, ...]
    support_publication: _SupportTrustPublication


@dataclass(frozen=True)
class _FamilyContractPublication:
    """Identity anchor for one immutable renderer trust publication."""

    module: Any
    trust: tuple[Any, ...]
    renderer: Any


def response_sha256(response: str) -> str:
    """Return the exact UTF-8 digest used to bind a response to ``_check``.

    This is an integrity checksum, not an authentication mechanism. Trusted
    provenance comes from deterministic family replay; the digest only detects
    response corruption after that contract was produced.
    """
    if not isinstance(response, str):
        raise ValueError(
            "logic_oracle: response binding requires text, "
            f"got {type(response).__name__}"
        )
    return hashlib.sha256(response.encode("utf-8")).hexdigest()


def bind_response(check: Dict[str, Any], response: str) -> Dict[str, Any]:
    """Return a copy of ``check`` carrying an unauthenticated response digest.

    The digest is useful for corruption detection, but is not sufficient for
    admission: anyone who can alter a row can recompute it for contradictory
    prose. Oracle admission therefore also requires the trusted deterministic
    family contract installed by :func:`bind_family_sample`.
    """
    if not isinstance(check, dict):
        raise ValueError(
            "logic_oracle: response binding requires an object _check, "
            f"got {type(check).__name__}"
        )
    bound = dict(check)
    bound[_RESPONSE_SHA256_KEY] = response_sha256(response)
    return bound


def _bounded_int(value: Any, *, field: str, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            f"logic_oracle: sample contract {field} must be an integer"
        )
    if value < 0 or value > maximum:
        raise ValueError(
            f"logic_oracle: sample contract {field} must be in "
            f"[0, {maximum}], got {value}"
        )
    return value


def make_family_sample_contract(
    family_name: str,
    global_index: int,
    complexity: int,
) -> Dict[str, Any]:
    """Build the bounded locator used to replay a trusted registered family."""
    if not isinstance(family_name, str) or not _FAMILY_NAME_RE.fullmatch(
            family_name):
        raise ValueError(
            "logic_oracle: sample contract family_name must match "
            "family_[a-z0-9_]+"
        )
    return {
        "schema": _SAMPLE_CONTRACT_SCHEMA,
        "family_name": family_name,
        "global_index": _bounded_int(
            global_index,
            field="global_index",
            maximum=_MAX_CONTRACT_GLOBAL_INDEX,
        ),
        "complexity": _bounded_int(
            complexity,
            field="complexity",
            maximum=_MAX_CONTRACT_COMPLEXITY,
        ),
    }


def _parse_family_sample_contract(check: Dict[str, Any]) -> Dict[str, Any]:
    contract = check.get(_SAMPLE_CONTRACT_KEY)
    if not isinstance(contract, dict):
        raise ValueError(
            "logic_oracle: _check is missing a sample_contract object"
        )
    expected_keys = {"schema", "family_name", "global_index", "complexity"}
    if set(contract) != expected_keys:
        raise ValueError(
            "logic_oracle: sample_contract must contain exactly "
            "schema, family_name, global_index, and complexity"
        )
    if contract.get("schema") != _SAMPLE_CONTRACT_SCHEMA:
        raise ValueError(
            "logic_oracle: unsupported sample_contract schema "
            f"{contract.get('schema')!r}"
        )
    return make_family_sample_contract(
        contract.get("family_name"),
        contract.get("global_index"),
        contract.get("complexity"),
    )


def _resolved_path(value: Any) -> Path | None:
    if not isinstance(value, str):
        return None
    try:
        return Path(value).resolve()
    except OSError:
        return None


def _module_has_exact_origin(module: Any, expected: Path) -> bool:
    spec = getattr(module, "__spec__", None)
    return (
        _resolved_path(getattr(module, "__file__", None)) == expected
        and _resolved_path(getattr(spec, "origin", None)) == expected
    )


def _module_keeps_loaded_origin(module: Any, expected: Path) -> bool:
    """Cheap post-load check; object identity is verified by the caller."""
    spec = getattr(module, "__spec__", None)
    expected_text = str(expected)
    return (
        getattr(module, "__file__", None) == expected_text
        and getattr(spec, "origin", None) == expected_text
    )


def _source_snapshot(
    path: Path,
) -> tuple[bytes, str, tuple[int, ...]]:
    """Read bounded source bytes and return their hash and stable identity."""
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
    flags |= getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError as exc:
        raise ValueError(
            f"logic_oracle: cannot open trusted family source {path}: {exc}"
        ) from exc
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError(
                f"logic_oracle: trusted family source is not regular: {path}"
            )
        if before.st_size > _MAX_FAMILY_SOURCE_BYTES:
            raise ValueError(
                "logic_oracle: trusted family source exceeds "
                f"{_MAX_FAMILY_SOURCE_BYTES} bytes: {path}"
            )
        chunks = []
        total = 0
        while True:
            chunk = os.read(descriptor, 64 * 1024)
            if not chunk:
                break
            total += len(chunk)
            if total > _MAX_FAMILY_SOURCE_BYTES:
                raise ValueError(
                    "logic_oracle: trusted family source grew beyond "
                    f"{_MAX_FAMILY_SOURCE_BYTES} bytes: {path}"
                )
            chunks.append(chunk)
        after = os.fstat(descriptor)
        identity_fields = (
            "st_dev",
            "st_ino",
            "st_size",
            "st_mtime_ns",
            "st_ctime_ns",
        )
        if any(
            getattr(before, field) != getattr(after, field)
            for field in identity_fields
        ):
            raise ValueError(
                "logic_oracle: trusted family source changed while hashing: "
                f"{path}"
            )
        if total != after.st_size:
            raise ValueError(
                "logic_oracle: trusted family source size changed while "
                f"hashing: {path}"
            )
        source = b"".join(chunks)
        identity = tuple(
            int(getattr(after, field)) for field in identity_fields
        )
        return source, hashlib.sha256(source).hexdigest(), identity
    finally:
        os.close(descriptor)


def _source_state(path: Path) -> tuple[str, tuple[int, ...]]:
    """Hash a source file and return the exact stable file identity."""
    _, source_sha256, identity = _source_snapshot(path)
    return source_sha256, identity


def _source_identity(path: Path) -> tuple[int, ...]:
    try:
        source_stat = os.stat(path, follow_symlinks=False)
    except OSError as exc:
        raise ValueError(
            f"logic_oracle: cannot stat trusted family source {path}: {exc}"
        ) from exc
    if not stat.S_ISREG(source_stat.st_mode):
        raise ValueError(
            f"logic_oracle: trusted family source is not regular: {path}"
        )
    return tuple(int(getattr(source_stat, field)) for field in (
        "st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns"
    ))


def _load_exact_source_module(
    module_name: str,
    path: Path,
) -> tuple[Any, str, tuple[int, ...]]:
    """Compile and execute the exact descriptor-read bytes for one module.

    Importlib's timestamp-based bytecode cache is deliberately bypassed.  The
    source snapshot that is hashed is therefore the same byte string that
    becomes executable code, even after same-size edits with a restored mtime.
    """
    source, source_sha256, source_identity = _source_snapshot(path)
    try:
        code = compile(
            source,
            str(path),
            "exec",
            dont_inherit=True,
        )
    except (SyntaxError, ValueError) as exc:
        raise ImportError(
            f"logic_oracle: cannot compile trusted source {path}: {exc}"
        ) from exc

    spec = importlib.machinery.ModuleSpec(
        module_name,
        loader=None,
        origin=str(path),
        is_package=False,
    )
    module = types.ModuleType(module_name)
    module.__file__ = str(path)
    module.__loader__ = None
    module.__package__ = module_name.rpartition(".")[0]
    module.__spec__ = spec
    module.__cmodels_source_sha256__ = source_sha256
    module.__cmodels_source_identity__ = source_identity
    sys.modules[module_name] = module
    try:
        exec(code, module.__dict__)
    except BaseException:
        if sys.modules.get(module_name) is module:
            sys.modules.pop(module_name, None)
        raise
    if (
        sys.modules.get(module_name) is not module
        or not _module_has_exact_origin(module, path)
        or _source_identity(path) != source_identity
    ):
        if sys.modules.get(module_name) is module:
            sys.modules.pop(module_name, None)
        raise ImportError(
            "logic_oracle: trusted source changed or replaced its module "
            f"while loading: {path}"
        )
    parent_name, separator, child_name = module_name.rpartition(".")
    if separator:
        parent = sys.modules.get(parent_name)
        if parent is None or not hasattr(parent, "__path__"):
            sys.modules.pop(module_name, None)
            raise ImportError(
                "logic_oracle: trusted submodule has no loaded package: "
                f"{module_name!r}"
            )
        setattr(parent, child_name, module)
    return module, source_sha256, source_identity


def _install_english_topics_namespace() -> Any:
    """Install a clean canonical namespace package for exact family loads."""
    package_name = "english_topics"
    package = types.ModuleType(package_name)
    locations = [str(_CANONICAL_TOPICS_ROOT)]
    spec = importlib.machinery.ModuleSpec(
        package_name,
        loader=None,
        is_package=True,
    )
    spec.submodule_search_locations = locations
    package.__loader__ = None
    package.__package__ = package_name
    package.__path__ = locations
    package.__spec__ = spec
    sys.modules[package_name] = package
    return package


class _UnexpectedFamilyImportBlocker:
    """Prevent registry execution from reaching an unsealed family source."""

    def find_spec(self, fullname, path=None, target=None):
        del path, target
        if fullname.startswith("english_topics.family_"):
            raise ImportError(
                "logic_oracle: registry requested an unsealed family module "
                f"{fullname!r}"
            )
        return None


def _load_exact_family_modules() -> tuple[tuple[Any, ...], tuple[Path, ...]]:
    """Load every canonical family from exact bytes before registry execution."""
    _install_english_topics_namespace()
    paths = tuple(sorted(_CANONICAL_TOPICS_ROOT.glob("family_*.py")))
    loaded = []
    for path in paths:
        family_name = path.stem
        module_name = f"english_topics.{family_name}"
        module, source_sha256, source_identity = _load_exact_source_module(
            module_name, path
        )
        loaded.append((
            family_name,
            module_name,
            path,
            module,
            source_sha256,
            source_identity,
        ))
    return tuple(loaded), paths


def _runtime_fingerprint_value(
    value: Any,
    *,
    seen: set[int],
    budget: List[int],
    depth: int = 0,
) -> Any:
    """Return a bounded JSON value describing executable/module state."""
    if depth > _MAX_RUNTIME_FINGERPRINT_DEPTH:
        raise ValueError(
            "logic_oracle: family runtime fingerprint exceeds maximum depth"
        )
    budget[0] += 1
    if budget[0] > _MAX_RUNTIME_FINGERPRINT_ITEMS:
        raise ValueError(
            "logic_oracle: family runtime fingerprint exceeds item budget"
        )
    if value is None or type(value) in (bool, int, str):
        return [type(value).__name__, value]
    if type(value) is float:
        return ["float", value.hex()]
    if type(value) is bytes:
        return ["bytes", len(value), hashlib.sha256(value).hexdigest()]
    if type(value).__module__ in {"typing", "types"}:
        return [
            "typing",
            type(value).__module__,
            type(value).__qualname__,
            repr(value),
        ]
    if isinstance(value, re.Pattern):
        return ["regex", value.pattern, value.flags]

    tracked = isinstance(value, (tuple, list, dict, set, frozenset))
    tracked = tracked or inspect.isfunction(value)
    value_id = id(value)
    if tracked:
        if value_id in seen:
            return ["cycle", type(value).__module__, type(value).__qualname__]
        seen.add(value_id)
    try:
        if isinstance(value, (tuple, list)):
            return [
                type(value).__name__,
                [
                    _runtime_fingerprint_value(
                        item,
                        seen=seen,
                        budget=budget,
                        depth=depth + 1,
                    )
                    for item in value
                ],
            ]
        if isinstance(value, dict):
            items = []
            for key, item in value.items():
                encoded_key = _runtime_fingerprint_value(
                    key, seen=seen, budget=budget, depth=depth + 1
                )
                encoded_item = _runtime_fingerprint_value(
                    item, seen=seen, budget=budget, depth=depth + 1
                )
                items.append([encoded_key, encoded_item])
            items.sort(key=lambda item: json.dumps(
                item[0], ensure_ascii=True, sort_keys=True,
                separators=(",", ":")))
            return ["dict", items]
        if isinstance(value, (set, frozenset)):
            items = [
                _runtime_fingerprint_value(
                    item, seen=seen, budget=budget, depth=depth + 1
                )
                for item in value
            ]
            items.sort(key=lambda item: json.dumps(
                item, ensure_ascii=True, sort_keys=True,
                separators=(",", ":")))
            return [type(value).__name__, items]
        if inspect.isfunction(value):
            closure = []
            for cell in value.__closure__ or ():
                try:
                    cell_value = cell.cell_contents
                except ValueError:
                    cell_value = ["empty_cell"]
                closure.append(_runtime_fingerprint_value(
                    cell_value,
                    seen=seen,
                    budget=budget,
                    depth=depth + 1,
                ))
            return [
                "function",
                value.__module__,
                value.__qualname__,
                hashlib.sha256(marshal.dumps(value.__code__)).hexdigest(),
                _runtime_fingerprint_value(
                    value.__defaults__,
                    seen=seen,
                    budget=budget,
                    depth=depth + 1,
                ),
                _runtime_fingerprint_value(
                    value.__kwdefaults__,
                    seen=seen,
                    budget=budget,
                    depth=depth + 1,
                ),
                _runtime_fingerprint_value(
                    value.__annotations__,
                    seen=seen,
                    budget=budget,
                    depth=depth + 1,
                ),
                _runtime_fingerprint_value(
                    value.__dict__,
                    seen=seen,
                    budget=budget,
                    depth=depth + 1,
                ),
                closure,
            ]
        if inspect.ismodule(value):
            spec = getattr(value, "__spec__", None)
            return [
                "module",
                getattr(value, "__name__", None),
                getattr(value, "__file__", None),
                getattr(spec, "origin", None),
            ]
        if isinstance(value, type):
            return ["type", value.__module__, value.__qualname__]
        if inspect.isbuiltin(value):
            return [
                "builtin",
                getattr(value, "__module__", None),
                getattr(value, "__qualname__", getattr(value, "__name__", None)),
            ]
    finally:
        if tracked:
            seen.remove(value_id)
    raise ValueError(
        "logic_oracle: unsupported family module global in runtime "
        f"fingerprint: {type(value).__module__}.{type(value).__qualname__}"
    )


def _family_module_runtime_sha256(module: Any) -> str:
    """Fingerprint all executable and mutable state visible to a family."""
    entries = []
    budget = [0]
    for name, value in sorted(module.__dict__.items()):
        if name.startswith("__"):
            continue
        entries.append([
            name,
            _runtime_fingerprint_value(
                value, seen=set(), budget=budget
            ),
        ])
    payload = json.dumps(
        {
            "module": module.__name__,
            "entries": entries,
        },
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _runtime_value_sha256(value: Any) -> str:
    def marshal_safe(item: Any, *, depth: int = 0) -> bool:
        if depth > _MAX_RUNTIME_FINGERPRINT_DEPTH:
            return False
        if item is None or type(item) in (bool, int, float, str, bytes):
            return True
        if isinstance(item, (tuple, list)):
            return all(marshal_safe(child, depth=depth + 1)
                       for child in item)
        if isinstance(item, dict):
            return all(
                marshal_safe(key, depth=depth + 1)
                and marshal_safe(child, depth=depth + 1)
                for key, child in item.items()
            )
        return False

    if marshal_safe(value):
        return hashlib.sha256(marshal.dumps(value)).hexdigest()
    payload = _runtime_fingerprint_value(
        value, seen=set(), budget=[0]
    )
    return hashlib.sha256(json.dumps(
        payload,
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")).hexdigest()


def _function_closure_values(function: Any) -> tuple[Any, ...]:
    closure = []
    for cell in function.__closure__ or ():
        try:
            closure.append(cell.cell_contents)
        except ValueError:
            closure.append(["empty_cell"])
    return tuple(closure)


def _deeply_immutable(value: Any, *, depth: int = 0) -> bool:
    if depth > _MAX_RUNTIME_FINGERPRINT_DEPTH:
        return False
    if value is None or type(value) in (bool, int, float, str, bytes):
        return True
    if isinstance(value, tuple):
        return all(_deeply_immutable(item, depth=depth + 1)
                   for item in value)
    if isinstance(value, frozenset):
        return all(_deeply_immutable(item, depth=depth + 1)
                   for item in value)
    return False


def _seal_runtime_value(value: Any) -> tuple[Any, ...]:
    if _deeply_immutable(value):
        return ("value", value)
    if inspect.ismodule(value) or isinstance(value, type) \
            or inspect.isbuiltin(value):
        return ("identity", value)
    if inspect.isfunction(value):
        return (
            "function",
            value,
            value.__code__,
            _seal_runtime_value(value.__defaults__),
            _seal_runtime_value(value.__kwdefaults__),
            _seal_runtime_value(_function_closure_values(value)),
        )
    return ("digest", _runtime_value_sha256(value))


def _sealed_runtime_value_matches(
    value: Any, sealed: tuple[Any, ...]
) -> bool:
    kind = sealed[0]
    if kind == "value":
        return value == sealed[1]
    if kind == "identity":
        return value is sealed[1]
    if kind == "function":
        return (
            value is sealed[1]
            and inspect.isfunction(value)
            and value.__code__ is sealed[2]
            and _sealed_runtime_value_matches(value.__defaults__, sealed[3])
            and _sealed_runtime_value_matches(value.__kwdefaults__, sealed[4])
            and _sealed_runtime_value_matches(
                _function_closure_values(value), sealed[5]
            )
        )
    return _runtime_value_sha256(value) == sealed[1]


def _code_global_names(code: Any) -> set[str]:
    names = set(code.co_names)
    for constant in code.co_consts:
        if inspect.iscode(constant):
            names.update(_code_global_names(constant))
    return names


def _canonical_runtime_module_path(module: Any) -> Path | None:
    name = getattr(module, "__name__", None)
    if name == "logic_oracle":
        return Path(__file__).resolve()
    if name in {
        "finite_monadic_logic",
        "finite_set_relation",
        "finite_relational_logic",
        "family_contract",
    }:
        return _CANONICAL_SCRIPTS_ROOT / f"{name}.py"
    if isinstance(name, str) and name.startswith("english_topics.family_"):
        return _CANONICAL_SCRIPTS_ROOT / (name.replace(".", "/") + ".py")
    return None


def _defining_runtime_module(function: Any) -> Any | None:
    module = sys.modules.get(getattr(function, "__module__", None))
    if module is None or getattr(module, "__dict__", None) is not function.__globals__:
        return None
    path = _canonical_runtime_module_path(module)
    if path is None or not _module_has_exact_origin(module, path):
        return None
    return module


def _project_runtime_class(value: Any) -> bool:
    """Return whether ``value`` is defined by canonical project source."""
    if not isinstance(value, type):
        return False
    module = sys.modules.get(getattr(value, "__module__", None))
    if module is None:
        return False
    path = _canonical_runtime_module_path(module)
    return path is not None and _module_has_exact_origin(module, path)


def _project_class_functions(value: type) -> tuple[Any, ...]:
    """Return every function/accessor owned directly by one project class."""
    functions = []
    for member in vars(value).values():
        if inspect.isfunction(member):
            functions.append(member)
        elif isinstance(member, (staticmethod, classmethod)):
            functions.append(member.__func__)
        elif isinstance(member, property):
            functions.extend(
                function
                for function in (member.fget, member.fset, member.fdel)
                if function is not None
            )
    return tuple(functions)


def _seal_project_class_member(value: Any) -> tuple[Any, ...]:
    if inspect.isfunction(value):
        return ("function", _seal_runtime_value(value))
    if isinstance(value, staticmethod):
        return (
            "staticmethod", value, _seal_runtime_value(value.__func__)
        )
    if isinstance(value, classmethod):
        return (
            "classmethod", value, _seal_runtime_value(value.__func__)
        )
    if isinstance(value, property):
        return (
            "property",
            value,
            _seal_runtime_value(value.fget),
            _seal_runtime_value(value.fset),
            _seal_runtime_value(value.fdel),
        )
    if _deeply_immutable(value):
        return ("value", value)
    # Dataclass Field/params objects and interpreter descriptors are opaque,
    # but replacing their class-dict binding is still detected by identity.
    return ("identity", value)


def _project_class_member_matches(
    value: Any, sealed: tuple[Any, ...]
) -> bool:
    kind = sealed[0]
    if kind == "function":
        return _sealed_runtime_value_matches(value, sealed[1])
    if kind == "staticmethod":
        return (
            value is sealed[1]
            and isinstance(value, staticmethod)
            and _sealed_runtime_value_matches(value.__func__, sealed[2])
        )
    if kind == "classmethod":
        return (
            value is sealed[1]
            and isinstance(value, classmethod)
            and _sealed_runtime_value_matches(value.__func__, sealed[2])
        )
    if kind == "property":
        return (
            value is sealed[1]
            and isinstance(value, property)
            and _sealed_runtime_value_matches(value.fget, sealed[2])
            and _sealed_runtime_value_matches(value.fset, sealed[3])
            and _sealed_runtime_value_matches(value.fdel, sealed[4])
        )
    if kind == "value":
        return value == sealed[1]
    return value is sealed[1]


def _seal_project_runtime_class(value: type) -> tuple[Any, ...]:
    namespace = vars(value)
    members = tuple(
        (name, _seal_project_class_member(namespace[name]))
        for name in sorted(namespace)
    )
    return (
        value,
        type(value),
        tuple(value.__bases__),
        frozenset(namespace),
        members,
    )


def _project_runtime_class_matches(
    value: Any, sealed: tuple[Any, ...]
) -> bool:
    if (
        value is not sealed[0]
        or not isinstance(value, type)
        or type(value) is not sealed[1]
        or len(value.__bases__) != len(sealed[2])
        or any(
            actual is not expected
            for actual, expected in zip(value.__bases__, sealed[2])
        )
    ):
        return False
    namespace = vars(value)
    if frozenset(namespace) != sealed[3]:
        return False
    return all(
        name in namespace
        and _project_class_member_matches(namespace[name], member_guard)
        for name, member_guard in sealed[4]
    )


def _family_module_runtime_guard(
    module: Any, family: Any
) -> tuple[Any, ...]:
    """Seal the transitive project-code graph executable from one family."""
    bindings: Dict[tuple[int, str], tuple[Any, str]] = {
        (id(module), family.__name__): (module, family.__name__)
    }
    modules: Dict[int, Any] = {id(module): module}
    pending = [family]
    visited: set[int] = set()
    dynamic_names = {"eval", "exec", "globals", "locals", "vars"}
    while pending:
        function = pending.pop()
        if id(function) in visited:
            continue
        visited.add(id(function))
        defining_module = _defining_runtime_module(function)
        if defining_module is None:
            continue
        modules[id(defining_module)] = defining_module
        function_name = function.__name__
        if defining_module.__dict__.get(function_name) is function:
            bindings[(id(defining_module), function_name)] = (
                defining_module, function_name
            )
        names = _code_global_names(function.__code__)
        if names.intersection(dynamic_names):
            names = {
                name for name in defining_module.__dict__
                if not name.startswith("__")
            }
        for name in names:
            if name not in defining_module.__dict__:
                continue
            bindings[(id(defining_module), name)] = (
                defining_module, name
            )
            value = defining_module.__dict__[name]
            if inspect.isfunction(value) and _defining_runtime_module(value):
                pending.append(value)
            elif _project_runtime_class(value):
                pending.extend(_project_class_functions(value))
            else:
                wrapped = getattr(value, "__wrapped__", None)
                if inspect.isfunction(wrapped) and _defining_runtime_module(
                    wrapped
                ):
                    pending.append(wrapped)

    guards = []
    for guarded_module in sorted(
        modules.values(), key=lambda item: item.__name__
    ):
        path = _canonical_runtime_module_path(guarded_module)
        if path is None:  # pragma: no cover - modules are admitted above
            raise ValueError("logic_oracle: untrusted runtime dependency")
        source_identity = _source_identity(path)
        executed_identity = getattr(
            guarded_module, "__cmodels_source_identity__", None
        )
        if guarded_module.__name__ != "logic_oracle" and (
            getattr(guarded_module, "__cmodels_source_sha256__", None) is None
            or executed_identity != source_identity
        ):
            raise ValueError(
                "logic_oracle: runtime dependency was not executed from the "
                f"current exact source bytes: {path}"
            )
        guards.append((
            "source",
            guarded_module,
            path,
            source_identity,
        ))
    ordered_bindings = sorted(
        bindings.values(), key=lambda item: (item[0].__name__, item[1])
    )
    for guarded_module, name in ordered_bindings:
        value = guarded_module.__dict__[name]
        wrapped = getattr(value, "__wrapped__", None)
        if inspect.isfunction(value):
            guards.append((
                "function",
                guarded_module,
                name,
                value,
                value.__code__,
                _seal_runtime_value(value.__defaults__),
                _seal_runtime_value(value.__kwdefaults__),
                _seal_runtime_value(_function_closure_values(value)),
            ))
        elif inspect.isfunction(wrapped):
            guards.append((
                "wrapped_function",
                guarded_module,
                name,
                value,
                wrapped,
                wrapped.__code__,
                _seal_runtime_value(wrapped.__defaults__),
                _seal_runtime_value(wrapped.__kwdefaults__),
                _seal_runtime_value(_function_closure_values(wrapped)),
            ))
        elif _project_runtime_class(value):
            guards.append((
                "project_class",
                guarded_module,
                name,
                _seal_project_runtime_class(value),
            ))
        elif inspect.ismodule(value) or isinstance(value, type) \
                or inspect.isbuiltin(value):
            guards.append(("identity", guarded_module, name, value))
        else:
            guards.append((
                "value",
                guarded_module,
                name,
                value,
                _runtime_value_sha256(value),
                _deeply_immutable(value) or isinstance(value, re.Pattern),
            ))
    return tuple(guards)


def _family_module_runtime_matches(
    module: Any, guard: tuple[Any, ...]
) -> bool:
    del module
    for entry in guard:
        kind = entry[0]
        if kind == "source":
            guarded_module, path, source_identity = entry[1:]
            if (
                sys.modules.get(guarded_module.__name__) is not guarded_module
                or not _module_keeps_loaded_origin(guarded_module, path)
                or _source_identity(path) != source_identity
            ):
                return False
            continue
        guarded_module, name = entry[1:3]
        if name not in guarded_module.__dict__:
            return False
        value = guarded_module.__dict__.get(name)
        if kind == "function":
            if (
                value is not entry[3]
                or not inspect.isfunction(value)
                or value.__code__ is not entry[4]
                or not _sealed_runtime_value_matches(
                    value.__defaults__, entry[5]
                )
                or not _sealed_runtime_value_matches(
                    value.__kwdefaults__, entry[6]
                )
                or not _sealed_runtime_value_matches(
                    _function_closure_values(value), entry[7]
                )
            ):
                return False
        elif kind == "wrapped_function":
            wrapped = getattr(value, "__wrapped__", None)
            if (
                value is not entry[3]
                or wrapped is not entry[4]
                or not inspect.isfunction(wrapped)
                or wrapped.__code__ is not entry[5]
                or not _sealed_runtime_value_matches(
                    wrapped.__defaults__, entry[6]
                )
                or not _sealed_runtime_value_matches(
                    wrapped.__kwdefaults__, entry[7]
                )
                or not _sealed_runtime_value_matches(
                    _function_closure_values(wrapped), entry[8]
                )
            ):
                return False
        elif kind == "identity":
            if value is not entry[3]:
                return False
        elif kind == "project_class":
            if not _project_runtime_class_matches(value, entry[3]):
                return False
        elif _runtime_value_sha256(value) != entry[4]:
            return False
    return True


def _family_module_runtime_bindings_only_match(
    module: Any, guard: tuple[Any, ...]
) -> bool:
    """Validate sealed modules/bindings without filesystem source walks.

    Replay resolution performs the complete transitive source/runtime scan.
    This GIL-held pass catches module, function, helper, class, closure, and
    value mutation after the last potentially interleaving source scan.
    """
    for entry in guard:
        if entry[0] != "source":
            continue
        guarded_module, path, source_identity = entry[1:]
        if (
            sys.modules.get(guarded_module.__name__) is not guarded_module
            or not _module_keeps_loaded_origin(guarded_module, path)
        ):
            return False
        executed_identity = getattr(
            guarded_module, "__cmodels_source_identity__", None
        )
        if guarded_module.__name__ != "logic_oracle" and (
            executed_identity != source_identity
        ):
            return False
    for entry in guard:
        kind = entry[0]
        if kind == "source":
            continue
        guarded_module, name = entry[1:3]
        if name not in guarded_module.__dict__:
            return False
        value = guarded_module.__dict__.get(name)
        if kind == "function":
            if (
                value is not entry[3]
                or not inspect.isfunction(value)
                or value.__code__ is not entry[4]
                or not _sealed_runtime_value_matches(
                    value.__defaults__, entry[5]
                )
                or not _sealed_runtime_value_matches(
                    value.__kwdefaults__, entry[6]
                )
                or not _sealed_runtime_value_matches(
                    _function_closure_values(value), entry[7]
                )
            ):
                return False
        elif kind == "wrapped_function":
            wrapped = getattr(value, "__wrapped__", None)
            if (
                value is not entry[3]
                or wrapped is not entry[4]
                or not inspect.isfunction(wrapped)
                or wrapped.__code__ is not entry[5]
                or not _sealed_runtime_value_matches(
                    wrapped.__defaults__, entry[6]
                )
                or not _sealed_runtime_value_matches(
                    wrapped.__kwdefaults__, entry[7]
                )
                or not _sealed_runtime_value_matches(
                    _function_closure_values(wrapped), entry[8]
                )
            ):
                return False
        elif kind == "identity":
            if value is not entry[3]:
                return False
        elif kind == "project_class":
            if not _project_runtime_class_matches(value, entry[3]):
                return False
        elif (
            value is not entry[3]
            or (
                not entry[5]
                and _runtime_value_sha256(value) != entry[4]
            )
        ):
            return False
    return True


def _family_module_runtime_hot_matches(
    module: Any, guard: tuple[Any, ...]
) -> bool:
    """Validate every selected transitive source, then sealed bindings."""
    for entry in guard:
        if entry[0] != "source":
            continue
        _guarded_module, path, source_identity = entry[1:]
        if _source_identity(path) != source_identity:
            return False
    return _family_module_runtime_bindings_only_match(module, guard)


def _merge_runtime_guards(
    guards: Iterable[tuple[Any, ...]],
) -> tuple[Any, ...]:
    """Return the union of transitive guards without duplicate bindings."""
    merged = {}
    for guard in guards:
        for entry in guard:
            if entry[0] == "source":
                key = ("source", id(entry[1]))
            else:
                key = ("binding", id(entry[1]), entry[2])
            merged.setdefault(key, entry)
    return tuple(merged.values())


def _invalidate_family_registry_locked() -> None:
    """Clear registry state after an origin/identity mismatch is detected."""
    global _CANONICAL_REGISTRY_CACHE, _CANONICAL_REGISTRY_LAYOUT
    global _CANONICAL_REGISTRY_SOURCE_SHA256
    global _CANONICAL_REGISTRY_SOURCE_IDENTITY
    global _CANONICAL_FAMILY_TRUST, _CANONICAL_FAMILY_TRUST_ENTRIES
    global _CANONICAL_REGISTRY_PUBLICATION
    global _CANONICAL_SUPPORT_TRUST, _CANONICAL_SUPPORT_TRUST_ENTRIES
    global _CANONICAL_SUPPORT_PUBLICATION
    _CANONICAL_REGISTRY_CACHE = None
    _CANONICAL_REGISTRY_LAYOUT = None
    _CANONICAL_REGISTRY_SOURCE_SHA256 = None
    _CANONICAL_REGISTRY_SOURCE_IDENTITY = None
    _CANONICAL_FAMILY_TRUST = types.MappingProxyType({})
    _CANONICAL_FAMILY_TRUST_ENTRIES = ()
    _CANONICAL_REGISTRY_PUBLICATION = None
    _CANONICAL_SUPPORT_TRUST = types.MappingProxyType({})
    _CANONICAL_SUPPORT_TRUST_ENTRIES = ()
    _CANONICAL_SUPPORT_PUBLICATION = None
    sys.modules.pop("english_families", None)
    # This scan is deliberately confined to the exceptional reload path.  A
    # normal admission replay must not be O(all imported modules).
    for name in tuple(sys.modules):
        if name == "english_topics" or name.startswith("english_topics."):
            sys.modules.pop(name, None)


def _invalidate_family_registry() -> None:
    """Clear registry state while excluding concurrent trusted reloads."""
    with _TRUSTED_SOURCE_LOAD_LOCK:
        _invalidate_family_registry_locked()


def _invalidate_family_registry_generation(
    generation: _FamilyRegistryGeneration,
) -> bool:
    """Invalidate only if ``generation`` is still the published authority.

    Runtime validation happens before this function and may release the GIL.
    Another reader can heal and publish a new generation in that interval.
    Comparing publication identities under the load lock prevents a stale
    reader from erasing that newer healthy registry.
    """
    with _TRUSTED_SOURCE_LOAD_LOCK:
        if (
            _CANONICAL_REGISTRY_PUBLICATION
            is not generation.publication
            or _CANONICAL_REGISTRY_CACHE is not generation.registry
            or _CANONICAL_REGISTRY_LAYOUT is not generation.layout
            or _CANONICAL_FAMILY_TRUST is not generation.trust_map
            or _CANONICAL_FAMILY_TRUST_ENTRIES
            is not generation.trust_entries
        ):
            return False
        _invalidate_family_registry_locked()
        return True


def _reload_canonical_support_modules_locked() -> None:
    """Reload family-executable oracle helpers and rebind local references."""
    global canonical_finite_monadic_structure, finite_monadic_entailment
    global canonical_finite_set_relation_structure
    global finite_set_relation_identity
    global canonical_finite_relational_structure
    global finite_relational_entailment, finite_relational_countermodel
    global finite_relational_denotation_key
    global _CANONICAL_SUPPORT_TRUST, _CANONICAL_SUPPORT_TRUST_ENTRIES
    global _CANONICAL_SUPPORT_PUBLICATION
    exports = {
        "finite_monadic_logic": (
            _CANONICAL_SCRIPTS_ROOT / "finite_monadic_logic.py",
            ("canonical_finite_monadic_structure", "finite_monadic_entailment"),
        ),
        "finite_set_relation": (
            _CANONICAL_SCRIPTS_ROOT / "finite_set_relation.py",
            ("canonical_finite_set_relation_structure", "finite_set_relation_identity"),
        ),
        "finite_relational_logic": (
            _CANONICAL_SCRIPTS_ROOT / "finite_relational_logic.py",
            (
                "canonical_finite_relational_structure",
                "finite_relational_entailment",
                "finite_relational_countermodel",
                "finite_relational_denotation_key",
            ),
        ),
    }
    loaded = {}
    trust = {}
    for name, (path, names) in exports.items():
        sys.modules.pop(name, None)
        module, source_sha256, source_identity = _load_exact_source_module(
            name, path
        )
        trusted_exports = []
        runtime_guards = []
        for export in names:
            value = getattr(module, export, None)
            if not inspect.isfunction(value):
                raise ImportError(
                    f"logic_oracle: support module {name!r} is missing "
                    f"function {export!r}"
                )
            loaded[export] = value
            trusted_exports.append((export, value))
            runtime_guards.append(
                _family_module_runtime_guard(module, value)
            )
        trust[name] = (
            module,
            path,
            source_sha256,
            source_identity,
            tuple(trusted_exports),
            _merge_runtime_guards(runtime_guards),
        )
    canonical_finite_monadic_structure = loaded[
        "canonical_finite_monadic_structure"
    ]
    finite_monadic_entailment = loaded["finite_monadic_entailment"]
    canonical_finite_set_relation_structure = loaded[
        "canonical_finite_set_relation_structure"
    ]
    finite_set_relation_identity = loaded["finite_set_relation_identity"]
    canonical_finite_relational_structure = loaded[
        "canonical_finite_relational_structure"
    ]
    finite_relational_entailment = loaded["finite_relational_entailment"]
    finite_relational_countermodel = loaded["finite_relational_countermodel"]
    finite_relational_denotation_key = loaded[
        "finite_relational_denotation_key"
    ]
    trust_entries = tuple(
        (name, trust[name]) for name in exports
    )
    trust_map = types.MappingProxyType(dict(trust_entries))
    publication = _SupportTrustPublication(
        trust_map=trust_map,
        trust_entries=trust_entries,
    )
    _CANONICAL_SUPPORT_TRUST_ENTRIES = trust_entries
    _CANONICAL_SUPPORT_TRUST = trust_map
    _CANONICAL_SUPPORT_PUBLICATION = publication


def _reload_canonical_support_modules() -> None:
    """Reload support helpers while excluding other trusted source loads."""
    with _TRUSTED_SOURCE_LOAD_LOCK:
        _reload_canonical_support_modules_locked()


def _support_trust_publication_matches() -> bool:
    publication = _CANONICAL_SUPPORT_PUBLICATION
    trust_map = _CANONICAL_SUPPORT_TRUST
    entries = _CANONICAL_SUPPORT_TRUST_ENTRIES
    expected_names = (
        "finite_monadic_logic",
        "finite_set_relation",
        "finite_relational_logic",
    )
    return (
        isinstance(publication, _SupportTrustPublication)
        and publication.trust_map is trust_map
        and publication.trust_entries is entries
        and type(trust_map) is types.MappingProxyType
        and type(entries) is tuple
        and tuple(name for name, _entry in entries) == expected_names
        and set(trust_map) == set(expected_names)
        and all(
            trust_map.get(name) is entry
            for name, entry in entries
        )
        and _CANONICAL_SUPPORT_PUBLICATION is publication
        and _CANONICAL_SUPPORT_TRUST is trust_map
        and _CANONICAL_SUPPORT_TRUST_ENTRIES is entries
    )


def _support_modules_match() -> bool:
    """Cheaply validate cached helper modules against exact disk identities."""
    if not _support_trust_publication_matches():
        return False
    publication = _CANONICAL_SUPPORT_PUBLICATION
    assert isinstance(publication, _SupportTrustPublication)
    trust_map = publication.trust_map
    namespace = globals()
    for name, trust in trust_map.items():
        (
            module,
            path,
            source_sha256,
            source_identity,
            exports,
            runtime_guard,
        ) = trust
        if (
            sys.modules.get(name) is not module
            or not _module_keeps_loaded_origin(module, path)
            or getattr(module, "__cmodels_source_sha256__", None)
            != source_sha256
            or getattr(module, "__cmodels_source_identity__", None)
            != source_identity
            or _source_identity(path) != source_identity
        ):
            return False
        for export, value in exports:
            if (
                getattr(module, export, None) is not value
                or namespace.get(export) is not value
            ):
                return False
        if not _family_module_runtime_matches(module, runtime_guard):
            return False
    # Runtime/source checks can release the GIL.  A concurrent exact reload
    # must make this old snapshot stale even when both snapshots are healthy.
    return (
        _CANONICAL_SUPPORT_PUBLICATION is publication
        and _support_trust_publication_matches()
    )


def _ensure_canonical_support_modules() -> None:
    """Exact-initialize finite helpers, double-checking under the reload lock."""
    if _support_modules_match():
        return
    with _TRUSTED_SOURCE_LOAD_LOCK:
        if _support_modules_match():
            return
        _reload_canonical_support_modules_locked()


def _selected_support_export_matches(
    publication: _SupportTrustPublication,
    module_name: str,
    export_name: str,
    export: Any,
) -> bool:
    """Validate one finite-oracle export and its complete runtime graph."""
    if not (
        isinstance(publication, _SupportTrustPublication)
        and publication.trust_map is _CANONICAL_SUPPORT_TRUST
        and publication.trust_entries is _CANONICAL_SUPPORT_TRUST_ENTRIES
        and _CANONICAL_SUPPORT_PUBLICATION is publication
    ):
        return False
    trust = publication.trust_map.get(module_name)
    if not isinstance(trust, tuple) or len(trust) != 6:
        return False
    (
        module,
        path,
        source_sha256,
        source_identity,
        exports,
        runtime_guard,
    ) = trust
    selected_exports = tuple(
        value for name, value in exports if name == export_name
    )
    if (
        selected_exports != (export,)
        or sys.modules.get(module_name) is not module
        or getattr(module, export_name, None) is not export
        or globals().get(export_name) is not export
        or getattr(module, "__cmodels_source_sha256__", None)
        != source_sha256
        or getattr(module, "__cmodels_source_identity__", None)
        != source_identity
        or not _module_keeps_loaded_origin(module, path)
        or _source_identity(path) != source_identity
        or not _family_module_runtime_matches(module, runtime_guard)
    ):
        return False
    # Source/runtime validation can release the GIL.  Repeat every object that
    # authorizes the imminent call before this selected export escapes.
    return (
        _CANONICAL_SUPPORT_PUBLICATION is publication
        and publication.trust_map is _CANONICAL_SUPPORT_TRUST
        and publication.trust_entries is _CANONICAL_SUPPORT_TRUST_ENTRIES
        and publication.trust_map.get(module_name) is trust
        and sys.modules.get(module_name) is module
        and getattr(module, export_name, None) is export
        and globals().get(export_name) is export
        and getattr(module, "__cmodels_source_sha256__", None)
        == source_sha256
        and getattr(module, "__cmodels_source_identity__", None)
        == source_identity
    )


def _call_trusted_support_export(
    module_name: str,
    export_name: str,
    check: Mapping[str, Any],
) -> tuple[Any, Dict[str, Any]]:
    """Call one support export on fresh copies of one immutable snapshot."""
    try:
        serialized = json.dumps(
            check,
            ensure_ascii=True,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        snapshot = json.loads(serialized)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"logic_oracle: finite support record is not canonical JSON: {exc}"
        ) from exc
    if type(snapshot) is not dict:
        raise ValueError(
            "logic_oracle: finite support record snapshot must be an object"
        )
    for _attempt in range(_MAX_TRUSTED_REGISTRY_ATTEMPTS):
        _ensure_canonical_support_modules()
        publication = _CANONICAL_SUPPORT_PUBLICATION
        export = globals().get(export_name)
        if not (
            isinstance(publication, _SupportTrustPublication)
            and inspect.isfunction(export)
            and _selected_support_export_matches(
                publication, module_name, export_name, export
            )
        ):
            _reload_canonical_support_modules()
            continue
        attempt_check = json.loads(serialized)
        try:
            result = export(attempt_check)
        except Exception:
            if not _selected_support_export_matches(
                publication, module_name, export_name, export
            ):
                _reload_canonical_support_modules()
                continue
            raise
        if _selected_support_export_matches(
            publication, module_name, export_name, export
        ):
            return result, snapshot
        _reload_canonical_support_modules()
    raise ValueError(
        "logic_oracle: finite support export changed repeatedly during use: "
        f"{module_name}.{export_name}"
    )


def _registry_layout_matches(registry: Any) -> bool:
    layout = _CANONICAL_REGISTRY_LAYOUT
    if layout is None or type(getattr(registry, "ENGLISH_FAMILIES", None)) is not list:
        return False
    families = registry.ENGLISH_FAMILIES
    if len(families) != len(layout):
        return False
    for family, expected in zip(families, layout):
        (
            name,
            module_name,
            _expected_path,
            expected_function,
            expected_module,
        ) = expected
        module = sys.modules.get(module_name)
        if (
            family is not expected_function
            or getattr(family, "__name__", None) != name
            or getattr(family, "__module__", None) != module_name
            or module is not expected_module
            or getattr(module, name, None) is not expected_function
        ):
            return False
    return True


def _import_fresh_family_registry_locked():
    """Discard mutable registry state and establish trust from disk source."""
    global _CANONICAL_REGISTRY_CACHE, _CANONICAL_REGISTRY_LAYOUT
    global _CANONICAL_REGISTRY_SOURCE_SHA256
    global _CANONICAL_REGISTRY_SOURCE_IDENTITY, _CANONICAL_FAMILY_TRUST
    global _CANONICAL_FAMILY_TRUST_ENTRIES
    global _CANONICAL_REGISTRY_PUBLICATION
    _invalidate_family_registry_locked()
    importlib.invalidate_caches()
    scripts_dir = str(_CANONICAL_SCRIPTS_ROOT)
    while scripts_dir in sys.path:
        sys.path.remove(scripts_dir)
    sys.path.insert(0, scripts_dir)
    _reload_canonical_support_modules_locked()
    family_loads, family_paths = _load_exact_family_modules()
    blocker = _UnexpectedFamilyImportBlocker()
    sys.meta_path.insert(0, blocker)
    try:
        (
            registry,
            registry_source_sha256,
            registry_source_identity,
        ) = _load_exact_source_module(
            "english_families", _CANONICAL_REGISTRY_PATH
        )
    finally:
        try:
            sys.meta_path.remove(blocker)
        except ValueError:  # pragma: no cover - hostile registry mutation
            pass
    if tuple(sorted(_CANONICAL_TOPICS_ROOT.glob("family_*.py"))) != family_paths:
        raise ImportError(
            "logic_oracle: canonical English family directory changed while "
            "loading"
        )
    families = getattr(registry, "ENGLISH_FAMILIES", None)
    if type(families) is not list:
        raise ImportError(
            "logic_oracle: canonical English registry must expose a list"
        )
    family_sources = {item[0]: item for item in family_loads}
    if tuple(getattr(family, "__name__", None) for family in families) != tuple(
        item[0] for item in family_loads
    ):
        raise ImportError(
            "logic_oracle: canonical English registry did not load every "
            "exact-source family in canonical order"
        )

    layout = []
    trust = {}
    seen_names = set()
    for family in families:
        name = getattr(family, "__name__", None)
        module_name = getattr(family, "__module__", None)
        if (
            not inspect.isfunction(family)
            or not isinstance(name, str)
            or _FAMILY_NAME_RE.fullmatch(name) is None
            or module_name != f"english_topics.{name}"
            or name in seen_names
        ):
            raise ImportError(
                "logic_oracle: canonical English registry contains an "
                f"invalid family entry: {family!r}"
            )
        seen_names.add(name)
        expected_path = _CANONICAL_TOPICS_ROOT / f"{name}.py"
        module = sys.modules.get(module_name)
        if (
            module is None
            or not _module_has_exact_origin(module, expected_path)
            or getattr(module, name, None) is not family
        ):
            raise ImportError(
                "logic_oracle: registered family implementation is not the "
                f"canonical checkout function {expected_path}"
            )
        source_entry = family_sources.get(name)
        if source_entry is None or source_entry[3] is not module:
            raise ImportError(
                "logic_oracle: registered family was not loaded from its "
                f"exact source snapshot: {expected_path}"
            )
        source_sha256, source_identity = source_entry[4:6]
        runtime_sha256 = _family_module_runtime_sha256(module)
        layout.append((name, module_name, expected_path, family, module))
        trust[name] = (
            family,
            module,
            source_sha256,
            source_identity,
            runtime_sha256,
            _family_module_runtime_guard(module, family),
        )

    layout_tuple = tuple(layout)
    trust_entries = tuple(
        (name, trust[name])
        for name, _module_name, _path, _family, _module in layout_tuple
    )
    trust_map = types.MappingProxyType(dict(trust_entries))
    support_publication = _CANONICAL_SUPPORT_PUBLICATION
    if (
        not isinstance(support_publication, _SupportTrustPublication)
        or not _support_trust_publication_matches()
    ):
        raise ImportError(
            "logic_oracle: support trust changed while publishing registry"
        )
    publication = _FamilyRegistryPublication(
        registry=registry,
        layout=layout_tuple,
        trust_map=trust_map,
        trust_entries=trust_entries,
        registry_source_sha256=registry_source_sha256,
        registry_source_identity=registry_source_identity,
        support_publication=support_publication,
    )
    _CANONICAL_REGISTRY_LAYOUT = layout_tuple
    _CANONICAL_REGISTRY_SOURCE_SHA256 = registry_source_sha256
    _CANONICAL_REGISTRY_SOURCE_IDENTITY = registry_source_identity
    _CANONICAL_FAMILY_TRUST_ENTRIES = trust_entries
    _CANONICAL_FAMILY_TRUST = trust_map
    _CANONICAL_REGISTRY_PUBLICATION = publication
    # Publish the cache last. Lock-free readers can only observe a non-None
    # registry after every object needed to validate and replay it is ready.
    _CANONICAL_REGISTRY_CACHE = registry
    return registry


def _import_fresh_family_registry():
    """Serialize a complete exact-source family registry reload."""
    with _TRUSTED_SOURCE_LOAD_LOCK:
        return _import_fresh_family_registry_locked()


def _family_registry_publication_matches() -> bool:
    publication = _CANONICAL_REGISTRY_PUBLICATION
    if not isinstance(publication, _FamilyRegistryPublication):
        return False
    layout = publication.layout
    trust_map = publication.trust_map
    entries = publication.trust_entries
    names = tuple(item[0] for item in layout)
    return (
        _CANONICAL_REGISTRY_CACHE is publication.registry
        and _CANONICAL_REGISTRY_LAYOUT is layout
        and _CANONICAL_FAMILY_TRUST is trust_map
        and _CANONICAL_FAMILY_TRUST_ENTRIES is entries
        and _CANONICAL_REGISTRY_SOURCE_SHA256
        == publication.registry_source_sha256
        and _CANONICAL_REGISTRY_SOURCE_IDENTITY
        == publication.registry_source_identity
        and _CANONICAL_SUPPORT_PUBLICATION
        is publication.support_publication
        and _support_trust_publication_matches()
        and type(trust_map) is types.MappingProxyType
        and type(entries) is tuple
        and tuple(name for name, _entry in entries) == names
        and set(trust_map) == set(names)
        and all(
            trust_map.get(name) is entry
            for name, entry in entries
        )
        # All checks above may interleave.  Repeat only publication identities
        # at the tail so an old registry cannot borrow a newly healthy support
        # validation result.
        and _CANONICAL_REGISTRY_PUBLICATION is publication
        and _CANONICAL_REGISTRY_CACHE is publication.registry
        and _CANONICAL_REGISTRY_LAYOUT is layout
        and _CANONICAL_FAMILY_TRUST is trust_map
        and _CANONICAL_FAMILY_TRUST_ENTRIES is entries
        and _CANONICAL_SUPPORT_PUBLICATION
        is publication.support_publication
    )


def _cached_family_registry():
    """Return the healthy published registry without taking the reload lock."""
    cached = _CANONICAL_REGISTRY_CACHE
    publication = _CANONICAL_REGISTRY_PUBLICATION
    if not (
        cached is not None
        and isinstance(publication, _FamilyRegistryPublication)
        and _family_registry_publication_matches()
        and sys.modules.get("english_families") is cached
        and _module_keeps_loaded_origin(cached, _CANONICAL_REGISTRY_PATH)
        and _CANONICAL_REGISTRY_SOURCE_IDENTITY == _source_identity(
            _CANONICAL_REGISTRY_PATH)
        and _support_modules_match()
        and _registry_layout_matches(cached)
    ):
        return None
    # Support/layout checks can release the GIL.  The publication identity is
    # deliberately rechecked after them so a direct loader never returns an
    # old registry after a concurrent support or registry republish.
    return cached if (
        _source_identity(_CANONICAL_REGISTRY_PATH)
        == _CANONICAL_REGISTRY_SOURCE_IDENTITY
        and _module_keeps_loaded_origin(cached, _CANONICAL_REGISTRY_PATH)
        and _CANONICAL_REGISTRY_CACHE is cached
        and _CANONICAL_REGISTRY_PUBLICATION is publication
        and _family_registry_publication_matches()
        and _CANONICAL_SUPPORT_PUBLICATION
        is publication.support_publication
        and sys.modules.get("english_families") is cached
    ) else None


def _load_canonical_family_registry():
    """Return a trusted registry with lock-free hit and locked cold paths."""
    cached = _cached_family_registry()
    if cached is not None:
        return cached
    with _TRUSTED_SOURCE_LOAD_LOCK:
        cached = _cached_family_registry()
        if cached is not None:
            return cached
        return _import_fresh_family_registry_locked()


def _family_registry_generation_matches(
    generation: _FamilyRegistryGeneration,
) -> bool:
    """Return whether every captured publication identity is still current."""
    if (
        _CANONICAL_REGISTRY_PUBLICATION is not generation.publication
        or not _family_registry_publication_matches()
        or _CANONICAL_REGISTRY_CACHE is not generation.registry
        or _CANONICAL_REGISTRY_LAYOUT is not generation.layout
        or _CANONICAL_FAMILY_TRUST is not generation.trust_map
        or _CANONICAL_FAMILY_TRUST_ENTRIES is not generation.trust_entries
        or _CANONICAL_SUPPORT_PUBLICATION
        is not generation.support_publication
        or _CANONICAL_REGISTRY_SOURCE_SHA256
        != generation.registry_source_sha256
        or _CANONICAL_REGISTRY_SOURCE_IDENTITY
        != generation.registry_source_identity
        or type(getattr(
            generation.registry, "ENGLISH_FAMILIES", None
        )) is not list
    ):
        return False
    current_families = generation.registry.ENGLISH_FAMILIES
    if (
        len(current_families) != len(generation.families)
        or any(
            current is not expected
            for current, expected in zip(
                current_families, generation.families
            )
        )
        or set(generation.trust_map) != {
            name for name, _entry in generation.trust_entries
        }
        or any(
            generation.trust_map.get(name) is not entry
            for name, entry in generation.trust_entries
        )
        or any(
            sys.modules.get(name) is not module
            for name, module in generation.module_entries
        )
        or getattr(
            generation.registry, "__cmodels_source_sha256__", None
        ) != generation.registry_source_sha256
        or getattr(
            generation.registry, "__cmodels_source_identity__", None
        ) != generation.registry_source_identity
        or _source_identity(_CANONICAL_REGISTRY_PATH)
        != generation.registry_source_identity
        or not _module_keeps_loaded_origin(
            generation.registry, _CANONICAL_REGISTRY_PATH
        )
        or not _registry_layout_matches(generation.registry)
    ):
        return False
    # Every scan above may interleave with a reload.  Only the still-current
    # publication is allowed to validate this captured generation.
    return (
        _CANONICAL_REGISTRY_PUBLICATION is generation.publication
        and _CANONICAL_REGISTRY_CACHE is generation.registry
        and _CANONICAL_SUPPORT_PUBLICATION
        is generation.support_publication
        and _family_registry_publication_matches()
        and sys.modules.get("english_families") is generation.registry
    )


def _family_registry_generation_identity_anchors(
    generation: _FamilyRegistryGeneration,
) -> bool:
    """Check publication identities only, without source/runtime walks."""
    publication = generation.publication
    return (
        _CANONICAL_REGISTRY_PUBLICATION is publication
        and _CANONICAL_REGISTRY_CACHE is generation.registry
        and _CANONICAL_REGISTRY_LAYOUT is generation.layout
        and _CANONICAL_FAMILY_TRUST is generation.trust_map
        and _CANONICAL_FAMILY_TRUST_ENTRIES is generation.trust_entries
        and _CANONICAL_SUPPORT_PUBLICATION
        is generation.support_publication
        and _CANONICAL_REGISTRY_SOURCE_SHA256
        == generation.registry_source_sha256
        and _CANONICAL_REGISTRY_SOURCE_IDENTITY
        == generation.registry_source_identity
        and publication.registry is generation.registry
        and publication.layout is generation.layout
        and publication.trust_map is generation.trust_map
        and publication.trust_entries is generation.trust_entries
        and publication.support_publication
        is generation.support_publication
        and sys.modules.get("english_families") is generation.registry
    )


def _all_family_transitive_sources_match(
    generation: _FamilyRegistryGeneration,
) -> bool:
    """Restat each unique source reachable from every family guard once."""
    sources: Dict[str, tuple[Any, Path, tuple[int, ...]]] = {}
    for _family_name, trust in generation.trust_entries:
        if not isinstance(trust, tuple) or len(trust) != 6:
            return False
        guard = trust[5]
        if not isinstance(guard, tuple):
            return False
        for entry in guard:
            if not isinstance(entry, tuple) or not entry:
                return False
            if entry[0] != "source":
                continue
            if len(entry) != 4:
                return False
            guarded_module, path, source_identity = entry[1:]
            if not isinstance(path, Path) or type(source_identity) is not tuple:
                return False
            key = os.fspath(path)
            existing = sources.get(key)
            if existing is not None:
                if (
                    existing[0] is not guarded_module
                    or existing[1] != path
                    or existing[2] != source_identity
                ):
                    return False
                continue
            sources[key] = (guarded_module, path, source_identity)
    if not sources:
        return False
    return all(
        sys.modules.get(module.__name__) is module
        and _module_keeps_loaded_origin(module, path)
        and (
            module.__name__ == "logic_oracle"
            or getattr(module, "__cmodels_source_identity__", None)
            == source_identity
        )
        and _source_identity(path) == source_identity
        for module, path, source_identity in sources.values()
    )


def _all_family_executable_sentinel(
    generation: _FamilyRegistryGeneration,
) -> tuple[Any, ...] | None:
    """Snapshot live executable identities/values without source walks."""
    anchors = []
    try:
        for family, layout_entry in zip(
            generation.families, generation.layout
        ):
            family_name, module_name, _path, _expected, module = layout_entry
            trust = generation.trust_map.get(family_name)
            if not isinstance(trust, tuple) or len(trust) != 6:
                return None
            anchors.append((
                "family",
                family_name,
                id(sys.modules.get(module_name)),
                id(getattr(module, family_name, None)),
                id(family),
            ))
            for entry in trust[5]:
                kind = entry[0]
                if kind == "source":
                    guarded_module = entry[1]
                    anchors.append((
                        "source",
                        guarded_module.__name__,
                        id(sys.modules.get(guarded_module.__name__)),
                        getattr(
                            guarded_module,
                            "__cmodels_source_identity__",
                            None,
                        ),
                    ))
                    continue
                guarded_module, name = entry[1:3]
                if name not in guarded_module.__dict__:
                    return None
                value = guarded_module.__dict__.get(name)
                if kind == "function":
                    anchor = (
                        kind,
                        guarded_module.__name__,
                        name,
                        _seal_runtime_value(value),
                    )
                elif kind == "wrapped_function":
                    anchor = (
                        kind,
                        guarded_module.__name__,
                        name,
                        id(value),
                        _seal_runtime_value(
                            getattr(value, "__wrapped__", None)
                        ),
                    )
                elif kind == "project_class":
                    anchor = (
                        kind,
                        guarded_module.__name__,
                        name,
                        _seal_project_runtime_class(value),
                    )
                elif kind == "identity":
                    anchor = (
                        kind, guarded_module.__name__, name, id(value)
                    )
                else:
                    anchor = (
                        kind,
                        guarded_module.__name__,
                        name,
                        id(value),
                        _runtime_value_sha256(value),
                    )
                anchors.append(anchor)
    except (AttributeError, KeyError, RuntimeError, TypeError, ValueError):
        return None
    return tuple(anchors)


def _all_family_runtime_bindings_match(
    generation: _FamilyRegistryGeneration,
) -> bool:
    """Revalidate every family binding after all interleaving scans."""
    if not _family_registry_generation_identity_anchors(generation):
        return False
    families = getattr(generation.registry, "ENGLISH_FAMILIES", None)
    if (
        type(families) is not list
        or len(families) != len(generation.families)
        or len(generation.layout) != len(generation.families)
    ):
        return False
    before = _all_family_executable_sentinel(generation)
    if before is None:
        return False
    for index, (family, layout_entry) in enumerate(
        zip(generation.families, generation.layout)
    ):
        (
            family_name,
            module_name,
            _path,
            expected_family,
            expected_module,
        ) = layout_entry
        trust = generation.trust_map.get(family_name)
        if (
            not _selected_registry_position_matches(
                families, index, family
            )
            or expected_family is not family
            or not isinstance(trust, tuple)
            or len(trust) != 6
            or trust[0] is not family
            or trust[1] is not expected_module
            or sys.modules.get(module_name) is not expected_module
            or getattr(expected_module, family_name, None) is not family
            or not _family_module_runtime_bindings_only_match(
                expected_module, trust[5]
            )
        ):
            return False

    current = getattr(generation.registry, "ENGLISH_FAMILIES", None)
    if not (
        current is families
        and len(current) == len(generation.families)
        and all(
            _selected_registry_position_matches(current, index, expected)
            for index, expected in enumerate(generation.families)
        )
        and _family_registry_generation_identity_anchors(generation)
    ):
        return False
    # This executable comparison is the final authorization operation.  Any
    # later work is limited to constructing/returning the already captured
    # immutable tuple.
    after = _all_family_executable_sentinel(generation)
    return after is not None and after == before


def _selected_registry_mapping_matches(
    families: Any,
    family_name: str,
    family: Any,
) -> bool:
    """Check one registry-list mapping without validating unrelated entries."""
    if type(families) is not list:
        return False
    named = 0
    identical = 0
    for candidate in families:
        if candidate is family:
            identical += 1
        if (
            inspect.isfunction(candidate)
            and candidate.__name__ == family_name
        ):
            named += 1
            if candidate is not family:
                return False
    return named == 1 and identical == 1


def _selected_registry_position_matches(
    families: Any,
    index: int,
    family: Any,
) -> bool:
    """Safely check one live list slot across concurrent shrinkage."""
    if type(families) is not list or type(index) is not int or index < 0:
        return False
    try:
        return families[index] is family
    except IndexError:
        return False


def _selected_family_authority_matches(
    generation: _FamilyRegistryGeneration,
    family_name: str,
    family: Any,
    *,
    full_runtime: bool = False,
) -> bool:
    """Validate the complete authority reachable by one selected replay.

    The captured generation received one registry-wide validation before it
    escaped :func:`_capture_family_registry_generation`.  Replay boundaries do
    not rescan every unrelated family.  They revalidate the selected registry
    mapping, immutable trust/layout entries, exact registry and family source,
    the selected transitive runtime graph, and publication identities.  The
    final checks are GIL-held anchors after filesystem/runtime scans that can
    interleave with a concurrent reload.
    """
    publication = generation.publication
    registry = generation.registry
    layout = generation.layout
    trust_map = generation.trust_map
    trust_entries = generation.trust_entries
    support_publication = generation.support_publication
    families = getattr(registry, "ENGLISH_FAMILIES", None)
    trust = trust_map.get(family_name)
    if not (
        isinstance(publication, _FamilyRegistryPublication)
        and type(layout) is tuple
        and type(trust_map) is types.MappingProxyType
        and type(trust_entries) is tuple
        and isinstance(support_publication, _SupportTrustPublication)
        and isinstance(trust, tuple)
        and len(trust) == 6
        and trust[0] is family
        and _selected_registry_mapping_matches(
            families, family_name, family
        )
    ):
        return False
    (
        trusted_family,
        trusted_module,
        source_sha256,
        source_identity,
        _runtime_sha256,
        runtime_guard,
    ) = trust
    if trusted_family is not family:
        return False
    selected_trust_entries = tuple(
        entry
        for name, entry in trust_entries
        if name == family_name
    )
    selected_layout = tuple(
        (index, entry)
        for index, entry in enumerate(layout)
        if entry[0] == family_name
    )
    expected_path = _CANONICAL_TOPICS_ROOT / f"{family_name}.py"
    module_name = f"english_topics.{family_name}"
    if (
        selected_trust_entries != (trust,)
        or len(selected_layout) != 1
        or selected_layout[0][1] != (
            family_name,
            module_name,
            expected_path,
            family,
            trusted_module,
        )
        or not _selected_registry_position_matches(
            families, selected_layout[0][0], family
        )
        or getattr(family, "__name__", None) != family_name
        or getattr(family, "__module__", None) != module_name
        or publication.registry is not registry
        or publication.layout is not layout
        or publication.trust_map is not trust_map
        or publication.trust_entries is not trust_entries
        or publication.registry_source_sha256
        != generation.registry_source_sha256
        or publication.registry_source_identity
        != generation.registry_source_identity
        or publication.support_publication is not support_publication
        or support_publication.trust_map is not _CANONICAL_SUPPORT_TRUST
        or support_publication.trust_entries
        is not _CANONICAL_SUPPORT_TRUST_ENTRIES
        or _CANONICAL_REGISTRY_PUBLICATION is not publication
        or _CANONICAL_REGISTRY_CACHE is not registry
        or _CANONICAL_REGISTRY_LAYOUT is not layout
        or _CANONICAL_FAMILY_TRUST is not trust_map
        or _CANONICAL_FAMILY_TRUST_ENTRIES is not trust_entries
        or _CANONICAL_SUPPORT_PUBLICATION is not support_publication
        or _CANONICAL_REGISTRY_SOURCE_SHA256
        != generation.registry_source_sha256
        or _CANONICAL_REGISTRY_SOURCE_IDENTITY
        != generation.registry_source_identity
        or sys.modules.get("english_families") is not registry
        or sys.modules.get(module_name) is not trusted_module
        or getattr(trusted_module, family_name, None) is not family
        or getattr(registry, "__cmodels_source_sha256__", None)
        != generation.registry_source_sha256
        or getattr(registry, "__cmodels_source_identity__", None)
        != generation.registry_source_identity
        or getattr(trusted_module, "__cmodels_source_sha256__", None)
        != source_sha256
        or getattr(trusted_module, "__cmodels_source_identity__", None)
        != source_identity
    ):
        return False

    # These checks may perform filesystem work or walk a transitive function
    # graph, so every mutable identity they authorize is repeated afterward.
    if (
        not _module_keeps_loaded_origin(
            registry, _CANONICAL_REGISTRY_PATH
        )
        or not _module_keeps_loaded_origin(
            trusted_module, expected_path
        )
        or _source_identity(_CANONICAL_REGISTRY_PATH)
        != generation.registry_source_identity
        or _source_identity(expected_path) != source_identity
        or not (
            _family_module_runtime_matches(
                trusted_module, runtime_guard
            )
            if full_runtime
            else _family_module_runtime_hot_matches(
                trusted_module, runtime_guard
            )
        )
    ):
        return False

    current_families = getattr(registry, "ENGLISH_FAMILIES", None)
    return (
        current_families is families
        and _selected_registry_position_matches(
            current_families, selected_layout[0][0], family
        )
        and _selected_registry_mapping_matches(
            current_families, family_name, family
        )
        and _CANONICAL_REGISTRY_PUBLICATION is publication
        and _CANONICAL_REGISTRY_CACHE is registry
        and _CANONICAL_REGISTRY_LAYOUT is layout
        and _CANONICAL_FAMILY_TRUST is trust_map
        and _CANONICAL_FAMILY_TRUST_ENTRIES is trust_entries
        and _CANONICAL_SUPPORT_PUBLICATION is support_publication
        and support_publication.trust_map is _CANONICAL_SUPPORT_TRUST
        and support_publication.trust_entries
        is _CANONICAL_SUPPORT_TRUST_ENTRIES
        and _CANONICAL_REGISTRY_SOURCE_SHA256
        == generation.registry_source_sha256
        and _CANONICAL_REGISTRY_SOURCE_IDENTITY
        == generation.registry_source_identity
        and publication.registry is registry
        and publication.layout is layout
        and publication.trust_map is trust_map
        and publication.trust_entries is trust_entries
        and publication.support_publication is support_publication
        and trust_map.get(family_name) is trust
        and sys.modules.get("english_families") is registry
        and sys.modules.get(module_name) is trusted_module
        and getattr(trusted_module, family_name, None) is family
        and getattr(registry, "__cmodels_source_sha256__", None)
        == generation.registry_source_sha256
        and getattr(registry, "__cmodels_source_identity__", None)
        == generation.registry_source_identity
        and getattr(trusted_module, "__cmodels_source_sha256__", None)
        == source_sha256
        and getattr(trusted_module, "__cmodels_source_identity__", None)
        == source_identity
    )


def _capture_family_registry_generation(
) -> _FamilyRegistryGeneration | None:
    """Capture a healthy registry generation without scanning all helpers.

    This is the selected-family replay fast path.  Registry enumeration still
    uses :func:`_load_canonical_family_registry`, whose cache check performs the
    full support-module validation.  Here, the chosen family's transitive guard
    validates every dependency that the one replay can execute.
    """
    registry = _CANONICAL_REGISTRY_CACHE
    layout = _CANONICAL_REGISTRY_LAYOUT
    trust_map = _CANONICAL_FAMILY_TRUST
    trust_entries = _CANONICAL_FAMILY_TRUST_ENTRIES
    publication = _CANONICAL_REGISTRY_PUBLICATION
    source_sha256 = _CANONICAL_REGISTRY_SOURCE_SHA256
    source_identity = _CANONICAL_REGISTRY_SOURCE_IDENTITY
    families = getattr(registry, "ENGLISH_FAMILIES", None)
    if (
        registry is None
        or not isinstance(publication, _FamilyRegistryPublication)
        or not _family_registry_publication_matches()
        or type(layout) is not tuple
        or type(trust_map) is not types.MappingProxyType
        or type(trust_entries) is not tuple
        or type(source_sha256) is not str
        or type(source_identity) is not tuple
        or type(families) is not list
    ):
        return None
    family_tuple = tuple(families)
    names = tuple(item[0] for item in layout)
    if len(names) != len(family_tuple) or set(trust_map) != set(names):
        return None
    topics_package = sys.modules.get("english_topics")
    if topics_package is None:
        return None
    generation = _FamilyRegistryGeneration(
        publication=publication,
        registry=registry,
        layout=layout,
        trust_map=trust_map,
        families=family_tuple,
        trust_entries=trust_entries,
        module_entries=(
            ("english_families", registry),
            ("english_topics", topics_package),
            *tuple(
                (module_name, expected_module)
                for (
                    _name,
                    module_name,
                    _path,
                    _function,
                    expected_module,
                ) in layout
            ),
        ),
        registry_source_sha256=source_sha256,
        registry_source_identity=source_identity,
        support_publication=publication.support_publication,
    )
    return (
        generation
        if _family_registry_generation_matches(generation)
        else None
    )


def _trusted_family_from_generation(
    generation: _FamilyRegistryGeneration,
    family_name: str,
):
    """Resolve one family from exactly one captured registry generation."""
    trust = generation.trust_map.get(family_name)
    matches = [
        family
        for family in generation.families
        if getattr(family, "__name__", None) == family_name
    ]
    if len(matches) != 1 or trust is None:
        return None
    family = matches[0]
    (
        trusted_family,
        trusted_module,
        source_sha256,
        source_identity,
        _runtime_sha256,
        runtime_guard,
    ) = trust
    del trusted_module, source_sha256, source_identity, runtime_guard
    if (
        family is not trusted_family
        or not _selected_family_authority_matches(
            generation, family_name, family, full_runtime=True
        )
    ):
        return None
    return family


def _generation_still_maps_family(
    generation: _FamilyRegistryGeneration,
    family_name: str,
    family: Any,
) -> bool:
    """Confirm a resolved family still belongs to the same healthy publish."""
    return _selected_family_authority_matches(
        generation, family_name, family
    )


def _cached_family_contract():
    """Return the healthy published renderer without taking the reload lock."""
    cached = _CANONICAL_FAMILY_CONTRACT_CACHE
    trust = _CANONICAL_FAMILY_CONTRACT_TRUST
    publication = _CANONICAL_FAMILY_CONTRACT_PUBLICATION
    if not (
        cached is not None
        and trust is not None
        and isinstance(publication, _FamilyContractPublication)
        and publication.module is cached
        and publication.trust is trust
        and getattr(cached, "render_oracle_family_triplet", None)
        is publication.renderer
        and sys.modules.get("family_contract") is cached
        and _module_keeps_loaded_origin(
            cached, _CANONICAL_FAMILY_CONTRACT_PATH
        )
        and _source_identity(_CANONICAL_FAMILY_CONTRACT_PATH) == trust[1]
        and _family_module_runtime_matches(cached, trust[2])
    ):
        return None
    # Runtime/source validation can release the GIL.  Recheck the publication
    # identities last so a concurrently healed renderer cannot be replaced by
    # this stale local on return.
    if _source_identity(_CANONICAL_FAMILY_CONTRACT_PATH) != trust[1]:
        return None
    return cached if (
        _module_keeps_loaded_origin(
            cached, _CANONICAL_FAMILY_CONTRACT_PATH
        )
        and getattr(cached, "render_oracle_family_triplet", None)
        is publication.renderer
        and publication.module is cached
        and publication.trust is trust
        and _CANONICAL_FAMILY_CONTRACT_CACHE is cached
        and _CANONICAL_FAMILY_CONTRACT_TRUST is trust
        and _CANONICAL_FAMILY_CONTRACT_PUBLICATION is publication
        and sys.modules.get("family_contract") is cached
    ) else None


def _load_canonical_family_contract():
    """Return a sealed renderer with lock-free hit and locked cold paths."""
    global _CANONICAL_FAMILY_CONTRACT_CACHE
    global _CANONICAL_FAMILY_CONTRACT_TRUST
    global _CANONICAL_FAMILY_CONTRACT_PUBLICATION
    cached = _cached_family_contract()
    if cached is not None:
        return cached
    with _TRUSTED_SOURCE_LOAD_LOCK:
        cached = _cached_family_contract()
        if cached is not None:
            return cached
        _CANONICAL_FAMILY_CONTRACT_CACHE = None
        _CANONICAL_FAMILY_CONTRACT_TRUST = None
        _CANONICAL_FAMILY_CONTRACT_PUBLICATION = None
        scripts_dir = str(_CANONICAL_SCRIPTS_ROOT)
        while scripts_dir in sys.path:
            sys.path.remove(scripts_dir)
        sys.path.insert(0, scripts_dir)
        sys.modules.pop("family_contract", None)
        importlib.invalidate_caches()
        module, source_sha, source_identity = _load_exact_source_module(
            "family_contract", _CANONICAL_FAMILY_CONTRACT_PATH
        )
        renderer = getattr(module, "render_oracle_family_triplet", None)
        if not inspect.isfunction(renderer):
            raise ImportError(
                "logic_oracle: family contract module is missing its renderer"
            )
        trust = (
            source_sha,
            source_identity,
            _family_module_runtime_guard(module, renderer),
        )
        _CANONICAL_FAMILY_CONTRACT_TRUST = trust
        _CANONICAL_FAMILY_CONTRACT_PUBLICATION = (
            _FamilyContractPublication(
                module=module,
                trust=trust,
                renderer=renderer,
            )
        )
        # Publish last for the same reason as the family registry cache.
        _CANONICAL_FAMILY_CONTRACT_CACHE = module
        return module


def _family_contract_publication_matches(
    publication: _FamilyContractPublication,
) -> bool:
    """Confirm exact renderer source/runtime plus final publication anchors."""
    module = publication.module
    trust = publication.trust
    renderer = publication.renderer
    if not (
        isinstance(publication, _FamilyContractPublication)
        and isinstance(trust, tuple)
        and len(trust) == 3
        and getattr(module, "render_oracle_family_triplet", None)
        is renderer
        and getattr(module, "__cmodels_source_sha256__", None) == trust[0]
        and getattr(module, "__cmodels_source_identity__", None) == trust[1]
        and _CANONICAL_FAMILY_CONTRACT_PUBLICATION is publication
        and _CANONICAL_FAMILY_CONTRACT_CACHE is module
        and _CANONICAL_FAMILY_CONTRACT_TRUST is trust
        and sys.modules.get("family_contract") is module
    ):
        return False
    if (
        not _module_keeps_loaded_origin(
            module, _CANONICAL_FAMILY_CONTRACT_PATH
        )
        or _source_identity(_CANONICAL_FAMILY_CONTRACT_PATH) != trust[1]
        or not _family_module_runtime_hot_matches(module, trust[2])
    ):
        return False
    return (
        getattr(module, "render_oracle_family_triplet", None) is renderer
        and getattr(module, "__cmodels_source_sha256__", None) == trust[0]
        and getattr(module, "__cmodels_source_identity__", None) == trust[1]
        and publication.module is module
        and publication.trust is trust
        and publication.renderer is renderer
        and _CANONICAL_FAMILY_CONTRACT_PUBLICATION is publication
        and _CANONICAL_FAMILY_CONTRACT_CACHE is module
        and _CANONICAL_FAMILY_CONTRACT_TRUST is trust
        and sys.modules.get("family_contract") is module
    )


def _load_canonical_family_contract_publication(
) -> _FamilyContractPublication:
    """Return a healthy renderer publication, retrying bounded reload churn."""
    for _attempt in range(_MAX_TRUSTED_REGISTRY_ATTEMPTS):
        module = _load_canonical_family_contract()
        publication = _CANONICAL_FAMILY_CONTRACT_PUBLICATION
        if (
            isinstance(publication, _FamilyContractPublication)
            and publication.module is module
            and _family_contract_publication_matches(publication)
        ):
            return publication
    raise ValueError(
        "logic_oracle: family renderer publication changed repeatedly"
    )


def _registered_family_with_generation(
    family_name: str,
) -> tuple[Any, _FamilyRegistryGeneration]:
    """Resolve one family after selected transitive runtime verification.

    Healthy hits avoid the registry-wide support scan.  The chosen family's
    sealed dependency graph remains the authority for everything that replay
    can execute; a miss takes the existing full, locked reload path.
    """
    for _attempt in range(_MAX_TRUSTED_REGISTRY_ATTEMPTS):
        generation = _capture_family_registry_generation()
        if generation is None:
            _load_canonical_family_registry()
            generation = _capture_family_registry_generation()
        if generation is not None:
            if family_name not in generation.trust_map:
                raise ValueError(
                    "logic_oracle: sample contract names an unknown "
                    f"canonical family: {family_name!r}"
                )
            family = _trusted_family_from_generation(
                generation, family_name
            )
            if family is not None:
                return family, generation
            _invalidate_family_registry_generation(generation)
    raise ValueError(
        "logic_oracle: sample contract family is not a source/runtime-trusted "
        f"canonical implementation: {family_name!r}"
    )


def _registered_family(family_name: str):
    """Compatibility wrapper returning only the trusted family function."""
    family, _generation = _registered_family_with_generation(family_name)
    return family


def _trusted_registered_families_locked() -> tuple[Any, ...]:
    """Return one fully verified registry snapshot while holding load lock."""
    for _attempt in range(_MAX_TRUSTED_REGISTRY_ATTEMPTS):
        registry = _load_canonical_family_registry()
        generation = _capture_family_registry_generation()
        trusted = []
        if generation is not None and generation.registry is registry:
            for family in generation.families:
                resolved = _trusted_family_from_generation(
                    generation, family.__name__
                )
                if resolved is None:
                    trusted = []
                    break
                trusted.append(resolved)
        if (
            trusted
            and generation is not None
            and len(trusted) == len(generation.families)
            # Preserve registry-enumeration semantics: the complete support
            # and source graph is scanned before the final non-filesystem
            # family-binding pass.  A mutation during this scan is therefore
            # caught before the tuple can escape.
            and _cached_family_registry() is registry
            # A previously resolved family's source may drift while a later
            # family is being scanned.  Restat the unique transitive paths
            # once more before the filesystem-free closing checks.
            and _all_family_transitive_sources_match(generation)
            and _family_registry_generation_identity_anchors(generation)
            and _all_family_runtime_bindings_match(generation)
        ):
            return tuple(trusted)
        if generation is not None:
            _invalidate_family_registry_generation(generation)
    raise ValueError(
        "logic_oracle: canonical English family registry failed complete "
        "source/runtime verification"
    )


def trusted_registered_families() -> tuple[Any, ...]:
    """Return an immutable, fully source/runtime-verified registry snapshot.

    Complete enumeration is intentionally serialized: its all-family source
    walks and closing executable sentinel must observe one publication.  The
    selected-family replay path remains lock-free after cache publication.
    Candidate generators may synchronize their scheduling cache from this
    new immutable tuple; the registry's mutable list is never itself evidence
    of trust.
    """
    with _TRUSTED_SOURCE_LOAD_LOCK:
        return _trusted_registered_families_locked()


def _family_accepts_complexity(family: Any) -> bool:
    try:
        return "complexity" in inspect.signature(family).parameters
    except (TypeError, ValueError):
        return False


def _formal_check_json(check: Mapping[str, Any]) -> str:
    """Serialize only the formal claim, excluding sample-binding metadata."""
    formal = {
        key: value
        for key, value in check.items()
        if key not in (
            _RESPONSE_SHA256_KEY,
            _SAMPLE_SHA256_KEY,
            _SAMPLE_CONTRACT_KEY,
        )
    }
    try:
        return json.dumps(
            formal,
            ensure_ascii=True,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"logic_oracle: _check is not canonical JSON: {exc}"
        ) from exc


def _detached_json_object(value: Any, *, field: str) -> Dict[str, Any]:
    """Return a plain, reference-detached JSON object.

    Trusted family and renderer callables may return containers that remain
    reachable through module globals.  Snapshotting before the closing
    publication checks prevents a later mutation of those containers from
    changing an already-authorized result.
    """
    if not isinstance(value, dict):
        raise ValueError(f"logic_oracle: trusted {field} did not return an object")
    try:
        encoded = json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        )
        detached = json.loads(encoded)
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"logic_oracle: trusted {field} is not finite JSON: {exc}"
        ) from exc
    if not isinstance(detached, dict):  # pragma: no cover - checked above
        raise ValueError(f"logic_oracle: trusted {field} did not encode an object")
    return detached


def _execute_trusted_family_sample(
    family_name: str,
    index: int,
    complexity: int,
    *,
    expected_check: Mapping[str, Any] | None,
) -> tuple[Dict[str, Any], Dict[str, Any]] | None:
    """Execute and render one source/runtime-trusted family generation.

    ``expected_check`` is supplied by the verifier replay path and binds an
    untrusted record to the trusted family's formal record.  The producer path
    passes ``None`` because the formal record is obtained directly from the
    same trusted execution.  Both paths share every authority, retry, and
    renderer-publication check.

    ``None`` means the selected trusted family is semantic-only and has no
    machine-checkable record.
    """
    for _attempt in range(_MAX_TRUSTED_REGISTRY_ATTEMPTS):
        family, generation = _registered_family_with_generation(family_name)
        accepts_complexity = _family_accepts_complexity(family)
        if not _generation_still_maps_family(
            generation, family_name, family
        ):
            _invalidate_family_registry_generation(generation)
            continue
        try:
            raw = (
                family(index, complexity)
                if accepts_complexity
                else family(index)
            )
        except Exception:
            if not _generation_still_maps_family(
                generation, family_name, family
            ):
                _invalidate_family_registry_generation(generation)
                continue
            raise
        # A support/registry reload during execution makes even a plausible
        # output unauthoritative. Discard it and replay the newly published
        # exact family instead of validating stale helper results.
        if not _generation_still_maps_family(
            generation, family_name, family
        ):
            _invalidate_family_registry_generation(generation)
            continue
        raw_snapshot = _detached_json_object(raw, field="family")
        trusted_check = raw_snapshot.get("_check")
        if not isinstance(trusted_check, dict):
            if expected_check is None:
                return None
            raise ValueError(
                "logic_oracle: sample contract names a family without a _check"
            )
        if (_RESPONSE_SHA256_KEY in trusted_check
                or _SAMPLE_SHA256_KEY in trusted_check
                or _SAMPLE_CONTRACT_KEY in trusted_check):
            raise ValueError(
                "logic_oracle: trusted family emitted reserved binding metadata"
            )
        if (
            expected_check is not None
            and _formal_check_json(expected_check)
            != _formal_check_json(trusted_check)
        ):
            raise ValueError(
                "logic_oracle: sample contract does not reproduce the formal _check"
            )

        renderer_publication = (
            _load_canonical_family_contract_publication()
        )
        if (
            not _generation_still_maps_family(
                generation, family_name, family
            )
            or not _family_contract_publication_matches(
                renderer_publication
            )
        ):
            _invalidate_family_registry_generation(generation)
            continue
        try:
            rendered = renderer_publication.renderer(
                raw_snapshot,
                family_name=family_name,
                global_index=index,
                complexity=complexity,
            )
        except Exception:
            if (
                not _generation_still_maps_family(
                    generation, family_name, family
                )
                or not _family_contract_publication_matches(
                    renderer_publication
                )
            ):
                _invalidate_family_registry_generation(generation)
                continue
            raise
        rendered_snapshot = _detached_json_object(
            rendered, field="family renderer"
        )
        if (
            _generation_still_maps_family(
                generation, family_name, family
            )
            and _family_contract_publication_matches(
                renderer_publication
            )
        ):
            return raw_snapshot, rendered_snapshot
        _invalidate_family_registry_generation(generation)
    raise ValueError(
        "logic_oracle: trusted family or renderer publication changed "
        "repeatedly during replay"
    )


def _replay_family_sample(check: Dict[str, Any]) -> Dict[str, str]:
    """Re-run the trusted family and render the exact admitted triplet."""
    contract = _parse_family_sample_contract(check)
    executed = _execute_trusted_family_sample(
        contract["family_name"],
        contract["global_index"],
        contract["complexity"],
        expected_check=check,
    )
    if executed is None:  # The expected-check path rejects this above.
        raise ValueError(
            "logic_oracle: sample contract names a family without a _check"
        )
    _raw, rendered = executed
    return rendered


def build_bound_family_sample(
    family_name: str,
    global_index: int,
    complexity: int,
) -> Dict[str, Any] | None:
    """Build one oracle family sample with a single trusted execution.

    The returned object contains the canonical rendered semantic fields and a
    formal record bound to their complete checksum.  A semantic-only family
    returns ``None`` so callers can retain their separate unverified path.
    """
    contract = make_family_sample_contract(
        family_name, global_index, complexity
    )
    executed = _execute_trusted_family_sample(
        family_name,
        global_index,
        complexity,
        expected_check=None,
    )
    if executed is None:
        return None
    raw, rendered = executed
    check = raw["_check"]
    bound = dict(check)
    bound[_SAMPLE_CONTRACT_KEY] = contract
    bound[_SAMPLE_SHA256_KEY] = sample_sha256(
        rendered.get("instruction"),
        rendered.get("thought"),
        rendered.get("response"),
    )
    return {
        "topic": raw.get("topic", ""),
        "instruction": rendered.get("instruction", ""),
        "thought": rendered.get("thought", ""),
        "response": rendered.get("response", ""),
        "context_frame": rendered.get("context_frame", ""),
        "_check": bound,
    }


def sample_sha256(instruction: str, thought: str, response: str) -> str:
    """Return a length-safe checksum over the complete semantic triplet."""
    fields = (instruction, thought, response)
    if not all(isinstance(value, str) for value in fields):
        raise ValueError("logic_oracle: sample binding requires text fields")
    payload = json.dumps(
        fields,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def bind_family_sample(
    check: Dict[str, Any],
    instruction: str,
    thought: str,
    response: str,
    *,
    family_name: str,
    global_index: int,
    complexity: int,
) -> Dict[str, Any]:
    """Bind only an exact triplet rendered by a trusted registered family."""
    if not isinstance(check, dict):
        raise ValueError(
            "logic_oracle: family sample binding requires an object _check"
        )
    bound = dict(check)
    bound[_SAMPLE_CONTRACT_KEY] = make_family_sample_contract(
        family_name, global_index, complexity)
    bound[_SAMPLE_SHA256_KEY] = sample_sha256(
        instruction, thought, response)
    if not check_sample_binding(
            bound, instruction, thought, response):
        raise ValueError(
            "logic_oracle: triplet differs from trusted family output"
        )
    return bound


def check_sample_binding(
    check: Dict[str, Any],
    instruction: str,
    thought: str,
    response: str,
) -> bool:
    """Replay and exact-match instruction, thought, formal check, and response.

    A response-only checksum or contract is deliberately insufficient: every
    semantic field must be the trusted renderer's output before the complete
    sample checksum is accepted as a final corruption check.
    """
    if not isinstance(check, dict):
        raise ValueError(
            "logic_oracle: sample binding requires an object _check, "
            f"got {type(check).__name__}"
        )
    expected = check.get(_SAMPLE_SHA256_KEY)
    if not isinstance(expected, str) or len(expected) != 64:
        raise ValueError(
            "logic_oracle: _check is missing a valid sample_sha256 binding"
        )
    try:
        int(expected, 16)
    except ValueError as exc:
        raise ValueError(
            "logic_oracle: _check sample_sha256 must be hexadecimal"
        ) from exc
    actual = {
        "instruction": instruction,
        "thought": thought,
        "response": response,
    }
    if not all(isinstance(value, str) for value in actual.values()):
        return False
    trusted = _replay_family_sample(check)
    fields_match = all(
        hmac.compare_digest(
            trusted[field].encode("utf-8"),
            actual[field].encode("utf-8"),
        )
        for field in ("instruction", "thought", "response")
    )
    return fields_match and hmac.compare_digest(
        expected,
        sample_sha256(instruction, thought, response),
    )


@dataclass(frozen=True)
class _ParsedBooleanExpression:
    tree: ast.Expression
    names: frozenset[str]
    node_count: int


def _boolean_identifier(value: Any, *, field: str) -> str:
    if type(value) is not str or not _BOOLEAN_IDENTIFIER_RE.fullmatch(value):
        raise ValueError(
            "logic_oracle: "
            f"{field} must match {_BOOLEAN_IDENTIFIER_RE.pattern!r}"
        )
    return value


def _bounded_boolean_variables(
    variables: Iterable[str],
    *,
    field: str,
    maximum: int = MAX_BOOLEAN_VARIABLES,
) -> tuple[str, ...]:
    if isinstance(variables, (str, bytes)):
        raise ValueError(f"logic_oracle: {field} must be a variable sequence")
    try:
        iterator = iter(variables)
    except TypeError as exc:
        raise ValueError(
            f"logic_oracle: {field} must be a variable sequence"
        ) from exc
    result = []
    seen = set()
    for index, value in enumerate(iterator):
        if index >= maximum:
            raise ValueError(
                f"logic_oracle: {field} exceeds {maximum} variables"
            )
        name = _boolean_identifier(value, field=f"{field}[{index}]")
        if name in seen:
            raise ValueError(
                f"logic_oracle: {field} contains duplicate variable {name!r}"
            )
        result.append(name)
        seen.add(name)
    return tuple(result)


def _parse_boolean_expression(
    expr: Any,
    *,
    field: str,
) -> _ParsedBooleanExpression:
    if type(expr) is not str:
        raise ValueError(f"logic_oracle: {field} must be text")
    if not expr.strip():
        raise ValueError(f"logic_oracle: {field} must not be empty")
    if len(expr) > MAX_BOOLEAN_EXPRESSION_CHARS:
        raise ValueError(
            f"logic_oracle: {field} exceeds "
            f"{MAX_BOOLEAN_EXPRESSION_CHARS} characters"
        )
    try:
        tree = ast.parse(expr, mode="eval")
    except (SyntaxError, ValueError) as exc:
        raise ValueError(
            f"logic_oracle: {field} is not a valid Boolean expression"
        ) from exc
    if not isinstance(tree, ast.Expression):  # pragma: no cover - mode='eval'
        raise ValueError(f"logic_oracle: {field} must be an expression")

    names = set()
    node_count = 0
    stack = [(tree, 1)]
    while stack:
        node, depth = stack.pop()
        if depth > MAX_BOOLEAN_AST_DEPTH:
            raise ValueError(
                f"logic_oracle: {field} AST depth exceeds "
                f"{MAX_BOOLEAN_AST_DEPTH}"
            )
        node_count += 1
        if node_count > MAX_BOOLEAN_AST_NODES:
            raise ValueError(
                f"logic_oracle: {field} AST nodes exceed "
                f"{MAX_BOOLEAN_AST_NODES}"
            )

        if isinstance(node, ast.Expression):
            pass
        elif isinstance(node, ast.BoolOp):
            if not isinstance(node.op, (ast.And, ast.Or)):
                raise ValueError(
                    f"logic_oracle: unsupported Boolean operator in {field}"
                )
        elif isinstance(node, ast.UnaryOp):
            if not isinstance(node.op, ast.Not):
                raise ValueError(
                    f"logic_oracle: unsupported unary operator in {field}"
                )
        elif isinstance(node, ast.Name):
            names.add(_boolean_identifier(node.id, field=f"{field} variable"))
        elif isinstance(node, ast.Constant):
            if type(node.value) is not bool:
                raise ValueError(
                    f"logic_oracle: {field} constants must be True or False"
                )
        elif isinstance(node, (ast.And, ast.Or, ast.Not, ast.Load)):
            pass
        else:
            raise ValueError(
                "logic_oracle: unsupported expression node "
                f"{type(node).__name__} in {field}"
            )
        stack.extend(
            (child, depth + 1) for child in ast.iter_child_nodes(node)
        )
    return _ParsedBooleanExpression(
        tree=tree,
        names=frozenset(names),
        node_count=node_count,
    )


def _require_declared_boolean_names(
    parsed: _ParsedBooleanExpression,
    declared: Iterable[str],
    *,
    field: str,
) -> None:
    undeclared = parsed.names.difference(declared)
    if undeclared:
        raise ValueError(
            f"logic_oracle: {field} contains undeclared variables: "
            f"{sorted(undeclared)}"
        )


def _require_boolean_work(units: int, *, field: str) -> None:
    if units > MAX_BOOLEAN_WORK_UNITS:
        raise ValueError(
            f"logic_oracle: {field} work {units} exceeds "
            f"{MAX_BOOLEAN_WORK_UNITS}"
        )


def _boolean_environment(env: Mapping[str, bool]) -> Dict[str, bool]:
    if not isinstance(env, Mapping):
        raise ValueError("logic_oracle: env must be a Boolean mapping")
    result: Dict[str, bool] = {}
    for index, (raw_name, value) in enumerate(env.items()):
        if index >= MAX_BOOLEAN_VARIABLES:
            raise ValueError(
                f"logic_oracle: env exceeds {MAX_BOOLEAN_VARIABLES} variables"
            )
        name = _boolean_identifier(raw_name, field=f"env key {index}")
        if type(value) is not bool:
            raise ValueError(
                f"logic_oracle: env[{name!r}] must be a JSON boolean"
            )
        result[name] = value
    return result


def _ev(node: ast.AST, env: Mapping[str, bool]) -> bool:
    if isinstance(node, ast.Expression):
        return _ev(node.body, env)
    if isinstance(node, ast.BoolOp):
        vals = [_ev(v, env) for v in node.values]
        if isinstance(node.op, ast.And):
            return all(vals)
        if isinstance(node.op, ast.Or):
            return any(vals)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return not _ev(node.operand, env)
    if isinstance(node, ast.Name):
        if node.id not in env:
            raise ValueError(f"unbound variable {node.id!r}")
        return env[node.id]
    if isinstance(node, ast.Constant) and type(node.value) is bool:
        return node.value
    raise ValueError(
        f"unsupported expression node: {type(node).__name__}"
    )


def eval_bool(expr: str, env: Mapping[str, bool]) -> bool:
    """Evaluate a propositional expression over and/or/not/vars/True/False."""
    bounded_env = _boolean_environment(env)
    parsed = _parse_boolean_expression(expr, field="expr")
    _require_declared_boolean_names(
        parsed, bounded_env, field="expr"
    )
    _require_boolean_work(parsed.node_count, field="boolean_eval")
    return _ev(parsed.tree, bounded_env)


def _assignments(variables: Iterable[str]) -> Iterable[Dict[str, bool]]:
    bounded = _bounded_boolean_variables(variables, field="variables")
    for combo in itertools.product([False, True], repeat=len(bounded)):
        yield dict(zip(bounded, combo))


def is_tautology(expr: str, variables: Iterable[str]) -> bool:
    """True iff ``expr`` is true under every assignment of ``variables``."""
    bounded = _bounded_boolean_variables(variables, field="variables")
    parsed = _parse_boolean_expression(expr, field="expr")
    _require_declared_boolean_names(parsed, bounded, field="expr")
    _require_boolean_work(
        (1 << len(bounded)) * parsed.node_count,
        field="tautology",
    )
    return all(_ev(parsed.tree, env) for env in _assignments(bounded))


def entails(premises: List[str], conclusion: str, variables: Iterable[str]) -> bool:
    """Semantic entailment: every model of ALL premises is a model of conclusion."""
    bounded = _bounded_boolean_variables(variables, field="variables")
    if isinstance(premises, (str, bytes)):
        raise ValueError("logic_oracle: premises must be a formula sequence")
    try:
        premise_iterator = iter(premises)
    except TypeError as exc:
        raise ValueError(
            "logic_oracle: premises must be a formula sequence"
        ) from exc
    parsed_premises = []
    for index, premise in enumerate(premise_iterator):
        if index >= MAX_BOOLEAN_PREMISES:
            raise ValueError(
                f"logic_oracle: premises exceeds {MAX_BOOLEAN_PREMISES} formulas"
            )
        parsed = _parse_boolean_expression(
            premise, field=f"premises[{index}]"
        )
        _require_declared_boolean_names(
            parsed, bounded, field=f"premises[{index}]"
        )
        parsed_premises.append(parsed)
    parsed_conclusion = _parse_boolean_expression(
        conclusion, field="conclusion"
    )
    _require_declared_boolean_names(
        parsed_conclusion, bounded, field="conclusion"
    )
    total_nodes = parsed_conclusion.node_count + sum(
        parsed.node_count for parsed in parsed_premises
    )
    _require_boolean_work(
        (1 << len(bounded)) * total_nodes,
        field="entailment",
    )
    for env in _assignments(bounded):
        if all(_ev(p.tree, env) for p in parsed_premises) and not _ev(
            parsed_conclusion.tree, env
        ):
            return False
    return True


# The 15 unconditionally-valid categorical syllogism forms (mood, figure), i.e. valid
# without any existential-import assumption. Mood is the (major, minor, conclusion)
# quantities; figure 1..4 is the middle-term arrangement.
VALID_SYLLOGISMS = frozenset({
    ("AAA", 1), ("EAE", 1), ("AII", 1), ("EIO", 1),
    ("EAE", 2), ("AEE", 2), ("EIO", 2), ("AOO", 2),
    ("IAI", 3), ("AII", 3), ("OAO", 3), ("EIO", 3),
    ("AEE", 4), ("IAI", 4), ("EIO", 4),
})


def syllogism_valid(mood: str, figure: int) -> bool:
    if type(mood) is not str or re.fullmatch(r"[AEIO]{3}", mood) is None:
        raise ValueError(
            "logic_oracle: syllogism mood must contain exactly three "
            "A/E/I/O symbols"
        )
    if type(figure) is not int or figure not in (1, 2, 3, 4):
        raise ValueError(
            "logic_oracle: syllogism figure must be an integer from 1 to 4"
        )
    return (mood, figure) in VALID_SYLLOGISMS


# Modal-logic axiom lookup table (gen-PR axis F 3c; axiomatic-lookup path):
#
# Each entry is (axiom_name, modal_system) → True if the axiom holds in that
# normal modal system. Same lookup-table pattern as VALID_SYLLOGISMS — the
# axioms are canonical (Hughes & Cresswell, A New Introduction to Modal
# Logic, 1996; Chellas, Modal Logic: An Introduction, 1980). Systems form
# the standard nested hierarchy K ⊂ T ⊂ S4 ⊂ S5.
#
# Third-path-equivalent of α for modal-axiom recognition (sp's β remains the
# right framework for full modal-formula semantics over Kripke frames —
# axiomatic-lookup only handles "is this NAMED axiom valid in this system?"
# not arbitrary modal-formula truth-value derivation. Pedagogically sufficient
# for teaching modal-axiom-by-name without Kripke enumeration; the modal-
# semantics evaluation lands per sp's β recommendation in iter-2 if needed).
MODAL_AXIOMS = frozenset({
    # K axiom: □(P → Q) → (□P → □Q). Holds in EVERY normal modal logic
    # (it's the defining axiom for "normal"), so available in K and beyond.
    ("K", "K"), ("K", "T"), ("K", "S4"), ("K", "S5"),
    # T axiom: □P → P (necessitation → actuality). Holds in T and beyond
    # (T is the system K + axiom T). The reflexivity axiom.
    ("T", "T"), ("T", "S4"), ("T", "S5"),
    # 4 axiom: □P → □□P. Holds in S4 and beyond (S4 is T + axiom 4).
    # The transitivity axiom.
    ("4", "S4"), ("4", "S5"),
    # 5 axiom: ◇P → □◇P. Holds in S5 (S5 is S4 + axiom 5 / equivalently
    # T + axiom 5 since 4 follows from T + B + 5). The Euclidean axiom.
    ("5", "S5"),
    # B axiom: P → □◇P. Holds in S5 (and in KTB).
    ("B", "S5"),
    # D axiom: □P → ◇P. Holds in any serial frame; not in plain K, but
    # holds in T (reflexive frames are serial). Available T and beyond.
    ("D", "T"), ("D", "S4"), ("D", "S5"),
})

MODAL_AXIOM_NAMES = frozenset({"K", "T", "4", "5", "B", "D"})
MODAL_SYSTEM_NAMES = frozenset({"K", "T", "S4", "S5"})


def modal_axiom_valid(axiom: str, system: str) -> bool:
    """True iff the named modal axiom is valid in the given normal modal
    system. Axiomatic-lookup path for gen-PR axis F 3c — see MODAL_AXIOMS
    docstring above for the full table + per-axiom semantics.

    Pedagogically: covers "is K valid in S4?" / "is T valid in K?" / etc.
    Does NOT evaluate arbitrary modal-formula truth (which needs Kripke
    semantics + β LLM-judge or actual model enumeration).

    Unknown names are malformed records, not ordinary negative examples. If
    they were treated as table misses, an attacker could pair any invented
    label with ``claim=False`` and receive an oracle admit without posing a
    meaningful modal question.
    """
    if not isinstance(axiom, str) or axiom not in MODAL_AXIOM_NAMES:
        raise ValueError(
            "logic_oracle: modal axiom must be one of "
            f"{sorted(MODAL_AXIOM_NAMES)}, got {axiom!r}"
        )
    if not isinstance(system, str) or system not in MODAL_SYSTEM_NAMES:
        raise ValueError(
            "logic_oracle: modal system must be one of "
            f"{sorted(MODAL_SYSTEM_NAMES)}, got {system!r}"
        )
    return (axiom, system) in MODAL_AXIOMS


def nested_quantifier_eval(
    outer_q: str,
    outer_var: str,
    inner_q: str,
    inner_var: str,
    body: str,
    other_vars: Iterable[str] = (),
) -> bool:
    """Evaluate a nested-quantifier formula over the Boolean domain {False, True}.

    Decidable via brute-force enumeration over all assignments of the quantified
    variables + any free `other_vars`. Captures the ∀∃ alternation distinction
    that the thought_gate syntactic check can't catch:

      ∀x ∃y P(x, y)   means: for every x, SOME y makes P(x, y) true (y may
                       depend on x)
      ∃y ∀x P(x, y)   means: SOME y makes P(x, y) true for ALL x (one y works
                       for every x — strictly stronger than ∀x∃y)

    This is the gen-PR axis F third path beyond sp's α/β framing
    (gen-PR Phase 1b sp vantage 2026-06-28T12:51Z): the LLM-judge β option
    addresses the case where the formula domain is unbounded or includes
    FOL-relational atoms; THIS function handles finite-Boolean-domain
    propositional alternation deterministically + soundly, suitable for
    teaching ∀∃ alternation pedagogically. Modal-logic (□/◇) and FOL-with-
    relations still need β.

    Args:
      outer_q: 'forall' or 'exists' — the outermost quantifier
      outer_var: name of the variable bound by the outer quantifier
      inner_q: 'forall' or 'exists' — the inner (second) quantifier
      inner_var: name of the variable bound by the inner quantifier
      body: propositional expression involving outer_var, inner_var, and any
            `other_vars`. Same expression language as eval_bool.
      other_vars: any free variables in ``body`` other than outer_var /
            inner_var. SEMANTICS (sp's clarity-note 2026-06-28T13:10Z):
            **universal closure** — the function returns True iff the formula
            ∀(other_vars). [Q1 outer_var Q2 inner_var. body] holds (i.e. EVERY
            assignment of other_vars satisfies the inner alternation). For the
            "fixed-parameter" semantics (evaluate body under a given other_vars
            assignment), the caller should pre-substitute or use eval_bool
            directly. Pinned by test_other_vars_universal_closure_semantics.

    Returns True iff the formula holds. Raises ValueError on unrecognized
    quantifier symbol."""
    for q, name in ((outer_q, "outer_q"), (inner_q, "inner_q")):
        if type(q) is not str or q not in ("forall", "exists"):
            raise ValueError(
                f"nested_quantifier_eval: {name}={q!r} must be 'forall' or 'exists'"
            )

    outer_var = _boolean_identifier(outer_var, field="outer_var")
    inner_var = _boolean_identifier(inner_var, field="inner_var")
    if outer_var == inner_var:
        raise ValueError(
            "nested_quantifier_eval: outer_var and inner_var must be distinct"
        )
    bounded_other_vars = _bounded_boolean_variables(
        other_vars,
        field="other_vars",
        maximum=MAX_BOOLEAN_VARIABLES - 2,
    )
    if outer_var in bounded_other_vars or inner_var in bounded_other_vars:
        raise ValueError(
            "nested_quantifier_eval: bound variables and other_vars must be "
            "distinct"
        )
    parsed_body = _parse_boolean_expression(body, field="body")
    declared = {outer_var, inner_var, *bounded_other_vars}
    _require_declared_boolean_names(
        parsed_body, declared, field="body"
    )
    _require_boolean_work(
        (1 << len(bounded_other_vars)) * 4 * parsed_body.node_count,
        field="nested_quantifier",
    )

    def _inner_holds(outer_val: bool, other_env: Dict[str, bool]) -> bool:
        # Evaluate the inner quantification given the outer var's value.
        for inner_val in (False, True):
            env = {outer_var: outer_val, inner_var: inner_val, **other_env}
            v = _ev(parsed_body.tree, env)
            if inner_q == "exists" and v:
                return True
            if inner_q == "forall" and not v:
                return False
        return inner_q == "forall"  # exists with no True; forall with no False

    # For each `other_vars` assignment (universal closure), the outer quantifier
    # must hold:
    for other_env in (
        _assignments(bounded_other_vars) if bounded_other_vars else [{}]
    ):
        outer_holds = None
        for outer_val in (False, True):
            inner_v = _inner_holds(outer_val, other_env)
            if outer_q == "exists" and inner_v:
                outer_holds = True
                break
            if outer_q == "forall" and not inner_v:
                outer_holds = False
                break
        if outer_holds is None:
            outer_holds = outer_q == "forall"  # exists none; forall all
        # If we're closing over other_vars, every other_env must satisfy:
        if not outer_holds:
            return False
    return True


def _probability_int(
    value: Any,
    *,
    field: str,
    minimum: int = -_MAX_PROBABILITY_INTEGER,
    maximum: int = _MAX_PROBABILITY_INTEGER,
) -> int:
    """Return one bounded JSON integer, excluding Python's bool-as-int trap."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            f"logic_oracle: probability {field} must be an integer, "
            f"got {type(value).__name__}"
        )
    if value < minimum or value > maximum:
        raise ValueError(
            f"logic_oracle: probability {field} must be in "
            f"[{minimum}, {maximum}], got {value}"
        )
    return value


def _probability_fraction(
    value: Any,
    *,
    field: str,
    unit_interval: bool = False,
) -> Fraction:
    """Decode the only accepted exact-rational JSON representation.

    Floats and numeric strings are deliberately unsupported. ``Fraction`` is
    constructed only after both components have passed explicit size and type
    bounds, preventing malformed input from triggering unbounded arithmetic.
    """
    if not isinstance(value, dict) or set(value) != {"numerator", "denominator"}:
        raise ValueError(
            f"logic_oracle: probability {field} must be exactly an object "
            "with numerator and denominator"
        )
    numerator = _probability_int(
        value["numerator"], field=f"{field}.numerator")
    denominator = _probability_int(
        value["denominator"],
        field=f"{field}.denominator",
        minimum=1,
    )
    result = Fraction(numerator, denominator)
    if unit_interval and not Fraction(0) <= result <= Fraction(1):
        raise ValueError(
            f"logic_oracle: probability {field} must be between 0 and 1"
        )
    return result


def _probability_list(
    value: Any,
    *,
    field: str,
    fraction_items: bool,
) -> List[Any]:
    if not isinstance(value, list):
        raise ValueError(
            f"logic_oracle: probability {field} must be a JSON list"
        )
    if not 2 <= len(value) <= _MAX_PROBABILITY_TERMS:
        raise ValueError(
            f"logic_oracle: probability {field} must contain between 2 and "
            f"{_MAX_PROBABILITY_TERMS} items, got {len(value)}"
        )
    if fraction_items:
        return [
            _probability_fraction(
                item,
                field=f"{field}[{index}]",
                unit_interval=True,
            )
            for index, item in enumerate(value)
        ]
    return [
        _probability_int(item, field=f"{field}[{index}]")
        for index, item in enumerate(value)
    ]


def _probability_fields(
    check: Mapping[str, Any],
    operation: str,
    required: Iterable[str],
) -> None:
    expected = {"kind", "operation", "result", "claim", *required}
    actual = set(check).difference(_PROBABILITY_BINDING_KEYS)
    if actual != expected:
        missing = sorted(expected.difference(actual))
        extra = sorted(actual.difference(expected))
        raise ValueError(
            f"logic_oracle: probability {operation} fields are malformed; "
            f"missing={missing}, extra={extra}"
        )


def probability_record_values(
    check: Mapping[str, Any],
) -> tuple[Fraction, Fraction]:
    """Return ``(recomputed, proposed)`` for one bounded probability record.

    Besides evaluation, this function is the single schema validator used by
    canonical structural fingerprinting. It intentionally returns Fractions,
    never JSON numbers or floats.
    """
    operation = check.get("operation")
    if not isinstance(operation, str):
        raise ValueError("logic_oracle: probability operation must be text")

    if operation == "conditional_counts":
        _probability_fields(
            check, operation, ("joint_count", "condition_count"))
        joint_count = _probability_int(
            check["joint_count"],
            field="joint_count",
            minimum=0,
        )
        condition_count = _probability_int(
            check["condition_count"],
            field="condition_count",
            minimum=1,
        )
        if joint_count > condition_count:
            raise ValueError(
                "logic_oracle: probability joint_count cannot exceed "
                "condition_count"
            )
        recomputed = Fraction(joint_count, condition_count)

    elif operation == "bayes_posterior":
        _probability_fields(
            check,
            operation,
            (
                "prior",
                "likelihood_given_hypothesis",
                "likelihood_given_not_hypothesis",
            ),
        )
        prior = _probability_fraction(
            check["prior"], field="prior", unit_interval=True)
        likelihood_h = _probability_fraction(
            check["likelihood_given_hypothesis"],
            field="likelihood_given_hypothesis",
            unit_interval=True,
        )
        likelihood_not_h = _probability_fraction(
            check["likelihood_given_not_hypothesis"],
            field="likelihood_given_not_hypothesis",
            unit_interval=True,
        )
        evidence = (
            likelihood_h * prior
            + likelihood_not_h * (Fraction(1) - prior)
        )
        if evidence == 0:
            raise ValueError(
                "logic_oracle: Bayes posterior is undefined when evidence "
                "probability is zero"
            )
        recomputed = likelihood_h * prior / evidence

    elif operation == "total_probability":
        _probability_fields(
            check,
            operation,
            ("partition_probabilities", "event_given_partition"),
        )
        partition = _probability_list(
            check["partition_probabilities"],
            field="partition_probabilities",
            fraction_items=True,
        )
        conditionals = _probability_list(
            check["event_given_partition"],
            field="event_given_partition",
            fraction_items=True,
        )
        if len(partition) != len(conditionals):
            raise ValueError(
                "logic_oracle: total_probability lists must have equal length"
            )
        if sum(partition, Fraction(0)) != Fraction(1):
            raise ValueError(
                "logic_oracle: partition_probabilities must sum exactly to 1"
            )
        recomputed = sum(
            (weight * conditional
             for weight, conditional in zip(partition, conditionals)),
            Fraction(0),
        )

    elif operation == "finite_expected_value":
        _probability_fields(
            check, operation, ("outcomes", "probabilities"))
        outcomes = _probability_list(
            check["outcomes"], field="outcomes", fraction_items=False)
        probabilities = _probability_list(
            check["probabilities"],
            field="probabilities",
            fraction_items=True,
        )
        if len(outcomes) != len(probabilities):
            raise ValueError(
                "logic_oracle: finite_expected_value lists must have equal length"
            )
        if sum(probabilities, Fraction(0)) != Fraction(1):
            raise ValueError(
                "logic_oracle: expected-value probabilities must sum exactly to 1"
            )
        recomputed = sum(
            (outcome * probability
             for outcome, probability in zip(outcomes, probabilities)),
            Fraction(0),
        )

    else:
        raise ValueError(
            f"logic_oracle: unknown probability operation: {operation!r}"
        )

    proposed = _probability_fraction(
        check["result"],
        field="result",
        unit_interval=operation != "finite_expected_value",
    )
    return recomputed, proposed


def _claim_bool(check: Dict[str, Any]) -> bool:
    """Return the record's ``claim`` field, requiring a genuine JSON bool.

    Audit LOW#6: the old ``bool(check["claim"])`` coerced silently — ``bool("False")`` is
    ``True``, so a stringified claim validated the OPPOSITE of what it stated. The contract
    says a malformed record must RAISE (callers treat that as a failure), so reject a non-bool
    claim instead of coercing it.
    """
    claim = check["claim"]
    if not isinstance(claim, bool):
        raise ValueError(f"logic_oracle: 'claim' must be a bool, got {type(claim).__name__}: {claim!r}")
    return claim


def _require_oracle_record_fields(
    check: Mapping[str, Any],
    expected: Iterable[str],
    *,
    label: str,
) -> None:
    expected_set = set(expected)
    actual = set(check).difference(_ORACLE_BINDING_KEYS)
    if actual != expected_set:
        missing = sorted(expected_set.difference(actual))
        extra = sorted(
            (repr(value) for value in actual.difference(expected_set))
        )
        raise ValueError(
            f"logic_oracle: {label} fields are malformed; "
            f"missing={missing}, extra={extra}"
        )


def _require_json_list(value: Any, *, field: str) -> List[Any]:
    if type(value) is not list:
        raise ValueError(f"logic_oracle: {field} must be a JSON list")
    return value


def validate_record_shape(check: Dict[str, Any]) -> bool:
    """Validate one inline oracle schema without enumerating truth models.

    Structural fingerprinting uses this entry point before alpha-normalizing a
    raw family record.  It intentionally shares the admission oracle's exact
    field, JSON-container, identifier, syntax, and work bounds while stopping
    before tautology, entailment, or nested-quantifier model enumeration.
    Complex finite-domain records retain their dedicated canonical validators.
    """
    if not isinstance(check, dict):
        raise ValueError(
            "logic_oracle: _check must be a JSON object, got "
            f"{type(check).__name__}"
        )
    kind = check.get("kind")
    if kind == "boolean_eval":
        _require_oracle_record_fields(
            check,
            {"kind", "expr", "env", "claim"},
            label="boolean_eval",
        )
        if type(check["env"]) is not dict:
            raise ValueError(
                "logic_oracle: boolean_eval env must be a JSON object"
            )
        bounded_env = _boolean_environment(check["env"])
        parsed = _parse_boolean_expression(check["expr"], field="expr")
        _require_declared_boolean_names(parsed, bounded_env, field="expr")
        _require_boolean_work(parsed.node_count, field="boolean_eval")
        _claim_bool(check)
        return True
    if kind == "tautology":
        _require_oracle_record_fields(
            check,
            {"kind", "expr", "variables", "claim"},
            label="tautology",
        )
        variables = _bounded_boolean_variables(
            _require_json_list(
                check["variables"], field="tautology variables"
            ),
            field="variables",
        )
        parsed = _parse_boolean_expression(check["expr"], field="expr")
        _require_declared_boolean_names(parsed, variables, field="expr")
        _require_boolean_work(
            (1 << len(variables)) * parsed.node_count,
            field="tautology",
        )
        _claim_bool(check)
        return True
    if kind == "entailment":
        _require_oracle_record_fields(
            check,
            {"kind", "premises", "conclusion", "variables", "claim"},
            label="entailment",
        )
        premises = _require_json_list(
            check["premises"], field="entailment premises"
        )
        variables = _bounded_boolean_variables(
            _require_json_list(
                check["variables"], field="entailment variables"
            ),
            field="variables",
        )
        if len(premises) > MAX_BOOLEAN_PREMISES:
            raise ValueError(
                f"logic_oracle: premises exceeds "
                f"{MAX_BOOLEAN_PREMISES} formulas"
            )
        parsed_premises = []
        for index, premise in enumerate(premises):
            parsed = _parse_boolean_expression(
                premise, field=f"premises[{index}]"
            )
            _require_declared_boolean_names(
                parsed, variables, field=f"premises[{index}]"
            )
            parsed_premises.append(parsed)
        conclusion = _parse_boolean_expression(
            check["conclusion"], field="conclusion"
        )
        _require_declared_boolean_names(
            conclusion, variables, field="conclusion"
        )
        total_nodes = conclusion.node_count + sum(
            parsed.node_count for parsed in parsed_premises
        )
        _require_boolean_work(
            (1 << len(variables)) * total_nodes,
            field="entailment",
        )
        _claim_bool(check)
        return True
    if kind == "syllogism":
        _require_oracle_record_fields(
            check,
            {"kind", "mood", "figure", "claim"},
            label="syllogism",
        )
        syllogism_valid(check["mood"], check["figure"])
        _claim_bool(check)
        return True
    if kind == "nested_quantifier":
        formal_fields = set(check).difference(_ORACLE_BINDING_KEYS)
        required = {
            "kind", "outer_q", "outer_var", "inner_q", "inner_var",
            "body", "claim",
        }
        if formal_fields not in (required, required | {"other_vars"}):
            _require_oracle_record_fields(
                check,
                required | {"other_vars"},
                label="nested_quantifier",
            )
        for q, name in (
            (check["outer_q"], "outer_q"),
            (check["inner_q"], "inner_q"),
        ):
            if type(q) is not str or q not in ("forall", "exists"):
                raise ValueError(
                    f"nested_quantifier_eval: {name}={q!r} must be "
                    "'forall' or 'exists'"
                )
        outer_var = _boolean_identifier(
            check["outer_var"], field="outer_var"
        )
        inner_var = _boolean_identifier(
            check["inner_var"], field="inner_var"
        )
        if outer_var == inner_var:
            raise ValueError(
                "nested_quantifier_eval: outer_var and inner_var must be "
                "distinct"
            )
        other_vars = _bounded_boolean_variables(
            _require_json_list(
                check.get("other_vars", []),
                field="nested_quantifier other_vars",
            ),
            field="other_vars",
            maximum=MAX_BOOLEAN_VARIABLES - 2,
        )
        if outer_var in other_vars or inner_var in other_vars:
            raise ValueError(
                "nested_quantifier_eval: bound variables and other_vars "
                "must be distinct"
            )
        body = _parse_boolean_expression(check["body"], field="body")
        _require_declared_boolean_names(
            body, {outer_var, inner_var, *other_vars}, field="body"
        )
        _require_boolean_work(
            (1 << len(other_vars)) * 4 * body.node_count,
            field="nested_quantifier",
        )
        _claim_bool(check)
        return True
    if kind == "modal_axiom":
        _require_oracle_record_fields(
            check,
            {"kind", "axiom", "system", "claim"},
            label="modal_axiom",
        )
        modal_axiom_valid(check["axiom"], check["system"])
        _claim_bool(check)
        return True
    raise ValueError(
        f"logic_oracle: shape-only validation does not handle kind {kind!r}"
    )


def check_record(check: Dict[str, Any]) -> bool:
    """Deterministically confirm a family's embedded ``_check`` record.

    Returns True iff the family's stated conclusion matches the independently
    re-derived truth. Raises on a malformed record (treated as a failure by callers).
    """
    if not isinstance(check, dict):
        raise ValueError(
            "logic_oracle: _check must be a JSON object, got "
            f"{type(check).__name__}"
        )
    kind = check.get("kind")
    if kind == "boolean_eval":
        _require_oracle_record_fields(
            check,
            {"kind", "expr", "env", "claim"},
            label="boolean_eval",
        )
        if type(check["env"]) is not dict:
            raise ValueError(
                "logic_oracle: boolean_eval env must be a JSON object"
            )
        return eval_bool(check["expr"], check["env"]) is _claim_bool(check)
    if kind == "tautology":
        _require_oracle_record_fields(
            check,
            {"kind", "expr", "variables", "claim"},
            label="tautology",
        )
        variables = _require_json_list(
            check["variables"], field="tautology variables"
        )
        return is_tautology(check["expr"], variables) is _claim_bool(check)
    if kind == "entailment":
        _require_oracle_record_fields(
            check,
            {"kind", "premises", "conclusion", "variables", "claim"},
            label="entailment",
        )
        premises = _require_json_list(
            check["premises"], field="entailment premises"
        )
        variables = _require_json_list(
            check["variables"], field="entailment variables"
        )
        return entails(
            premises, check["conclusion"], variables
        ) is _claim_bool(check)
    if kind == "syllogism":
        _require_oracle_record_fields(
            check,
            {"kind", "mood", "figure", "claim"},
            label="syllogism",
        )
        return syllogism_valid(check["mood"], check["figure"]) is _claim_bool(check)
    if kind == "nested_quantifier":
        formal_fields = set(check).difference(_ORACLE_BINDING_KEYS)
        required = {
            "kind", "outer_q", "outer_var", "inner_q", "inner_var",
            "body", "claim",
        }
        if formal_fields not in (required, required | {"other_vars"}):
            _require_oracle_record_fields(
                check,
                required | {"other_vars"},
                label="nested_quantifier",
            )
        other_vars = check.get("other_vars", [])
        _require_json_list(other_vars, field="nested_quantifier other_vars")
        actual = nested_quantifier_eval(
            outer_q=check["outer_q"],
            outer_var=check["outer_var"],
            inner_q=check["inner_q"],
            inner_var=check["inner_var"],
            body=check["body"],
            other_vars=other_vars,
        )
        return actual is _claim_bool(check)
    if kind == "modal_axiom":
        _require_oracle_record_fields(
            check,
            {"kind", "axiom", "system", "claim"},
            label="modal_axiom",
        )
        return modal_axiom_valid(check["axiom"], check["system"]) is _claim_bool(check)
    if kind == "probability":
        recomputed, proposed = probability_record_values(check)
        return (recomputed == proposed) is _claim_bool(check)
    if kind == "finite_monadic_entailment":
        actual, support_check = _call_trusted_support_export(
            "finite_monadic_logic", "finite_monadic_entailment", check
        )
        return actual is _claim_bool(support_check)
    if kind == "finite_set_relation_identity":
        actual, support_check = _call_trusted_support_export(
            "finite_set_relation", "finite_set_relation_identity", check
        )
        return actual is _claim_bool(support_check)
    if kind == "finite_relational_entailment":
        actual, support_check = _call_trusted_support_export(
            "finite_relational_logic", "finite_relational_entailment", check
        )
        return actual is _claim_bool(support_check)
    raise ValueError(f"unknown _check kind: {kind!r}")


# Establish exact helper exports for callers that import them from this module,
# while keeping the check_record branches defensive against later disk edits.
_ensure_canonical_support_modules()
