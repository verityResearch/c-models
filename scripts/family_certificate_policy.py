"""Current-policy binding for strict-C family certificates.

The candidate-domain digest proves *what* was swept.  This module separately
binds *which admission policy* performed that sweep.  Callers must recompute
the binding from the checkout and effective verifier configuration; certificate
metadata is never used as input to the recomputation.

Trusted exhaustive sweeps always use the content-addressed verifier container;
the host-GCC descriptor exists only for sampled diagnostics and can never mint
a bulk-trusted record.

The source manifest is deliberately conservative.  Any Python source change in
``src/verification`` invalidates old certificates, even when the edit is only a
comment or affects a diagnostic helper.  That can cause unnecessary
recertification, but it prevents a newly introduced verifier dependency from
falling outside a hand-maintained allowlist.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, Optional


CERT_SCHEMA = "strict-c-family-cert-v4"
POLICY_SCHEMA = "strict-c-family-policy-v1"

REPO_ROOT = Path(__file__).resolve().parents[1]
STRICT_C_ROOT = REPO_ROOT / "strict_c_pipeline"
GEM_ROOT = REPO_ROOT / "gem_pipeline"
if str(GEM_ROOT) not in sys.path:
    sys.path.insert(0, str(GEM_ROOT))
from src_root_loader import activate_src_root  # noqa: E402


def _module_is_strict(module: Any) -> bool:
    path = getattr(module, "__file__", None)
    if not path:
        return False
    try:
        Path(path).resolve().relative_to(STRICT_C_ROOT.resolve())
    except ValueError:
        return False
    return True


def activate_strict_engine():
    """Return the active strict engine, evicting a cached English ``src``."""
    engine_module = sys.modules.get("src.verification.engine")
    src_module = sys.modules.get("src")
    if _module_is_strict(engine_module) and _module_is_strict(src_module):
        return engine_module
    activate_src_root("strict_c_pipeline")
    return importlib.import_module("src.verification.engine")


# This helper is strict-C-specific.  Activate before importing the shared
# top-level ``src`` package so a cached English ``src`` cannot satisfy it.
strict_engine = activate_strict_engine()

# These switches can dispatch admission to mutable remote services.  A URL is
# not a content-addressed judge identity, so an exhaustive certificate may not
# be minted while either service is active.  Sampled diagnostics remain safe
# because their records never carry a bulk-trust bit.
REMOTE_JUDGE_ENV_KEYS = (
    "STRICT_C_SPEC_JUDGE_URL",
    "STRICT_C_THOUGHT_JUDGE_URL",
)


def _canonical_json(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


def _framed_digest(parts: Iterable[tuple[str, bytes]]) -> str:
    hasher = hashlib.sha256()
    for label, payload in parts:
        label_bytes = label.encode("utf-8")
        hasher.update(len(label_bytes).to_bytes(8, "big"))
        hasher.update(label_bytes)
        hasher.update(len(payload).to_bytes(8, "big"))
        hasher.update(payload)
    return hasher.hexdigest()


def _policy_source_paths() -> list[Path]:
    """Return every local source file that can affect certification admission."""
    verification_sources = sorted(
        (STRICT_C_ROOT / "src" / "verification").rglob("*.py")
    )
    return verification_sources + [
        STRICT_C_ROOT / "src" / "generation" / "overflow_taxonomy.py",
        REPO_ROOT / "english_meaning_pipeline" / "src" / "verification" / "prompt_safety.py",
        GEM_ROOT / "src_root_loader.py",
        REPO_ROOT / "scripts" / "token_budget.py",
        REPO_ROOT / "scripts" / "certify_families.py",
        Path(__file__).resolve(),
    ]


def policy_source_sha256() -> str:
    parts = []
    for path in sorted(set(_policy_source_paths())):
        relative = path.relative_to(REPO_ROOT).as_posix()
        parts.append((relative, path.read_bytes()))
    return _framed_digest(parts)


def _enabled(name: str) -> bool:
    return bool(os.getenv(name))


def _truthy(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}


def _effective_f6_fifo() -> bool:
    configured = os.getenv("STRICT_C_F6_FIFO", "").strip().lower()
    if configured in {"0", "false", "no", "off"}:
        return False
    if configured in {"1", "true", "yes", "on"}:
        return True
    return sys.platform.startswith("linux")


def _effective_rounds() -> int:
    try:
        rounds = int(os.getenv("STRICT_C_TEST_EVOLUTION_ROUNDS", "2"))
    except ValueError:
        rounds = 2
    return max(1, rounds)


def _run_text(command: list[str]) -> Optional[str]:
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    return result.stdout.strip()


def _toolchain_descriptor(verifier: Any) -> Dict[str, Any]:
    """Describe the actual verdict toolchain without trusting a mutable tag."""
    mode, compiler = verifier._verdict_toolchain()
    if mode == "host" and compiler:
        version = _run_text([compiler, "-dumpfullversion", "-dumpversion"])
        target = _run_text([compiler, "-dumpmachine"])
        banner = _run_text([compiler, "--version"])
        return {
            "mode": "host",
            "version": version,
            "target": target,
            "banner": banner.splitlines()[0] if banner else None,
        }
    if mode == "container":
        image = verifier.container_image
        image_id = _run_text([
            "docker", "image", "inspect", "--format", "{{.Id}}", image,
        ])
        version = _run_text([
            "docker", "run", "--rm", "--pull=never", image,
            "gcc", "-dumpfullversion", "-dumpversion",
        ])
        target = _run_text([
            "docker", "run", "--rm", "--pull=never", image,
            "gcc", "-dumpmachine",
        ])
        return {
            "mode": "container",
            "image": image,
            "image_id": image_id,
            "version": version,
            "target": target,
        }
    return {"mode": "none"}


def build_certification_verifier():
    """Construct the single verifier configuration used by family certification."""
    global strict_engine
    strict_engine = activate_strict_engine()
    configured_image = os.getenv(
        "STRICT_C_SANDBOX_IMAGE", strict_engine.DEFAULT_CONTAINER_IMAGE
    )
    image_id = _run_text([
        "docker", "image", "inspect", "--format", "{{.Id}}", configured_image,
    ])

    verifier = strict_engine.VerificationEngine(
        container_mode=True,
        # Execute the exact immutable object inspected above, never the mutable
        # tag.  If resolution failed, validation rejects before a trusted sweep.
        container_image=image_id or configured_image,
        exec_timeout=5,
        docker_timeout=60,
        require_distinct_outputs=True,
        exec_cpus="1",
        exec_memory="512m",
    )
    verifier.certification_image_ref = configured_image
    return verifier


def policy_payload(verifier: Any | None = None) -> Dict[str, Any]:
    """Build the local policy record; no certificate fields are accepted."""
    global strict_engine
    strict_engine = activate_strict_engine()
    from token_budget import DEFAULT_BUDGET_TOKENS

    verifier = verifier or build_certification_verifier()
    return {
        "schema": POLICY_SCHEMA,
        "source_sha256": policy_source_sha256(),
        "admission": {
            "require_citation": True,
            "budget_tokens": DEFAULT_BUDGET_TOKENS,
            "require_distinct_outputs": True,
        },
        "engine": {
            "container_mode": verifier.container_mode,
            "container_image": verifier.container_image,
            "configured_container_image": getattr(
                verifier, "certification_image_ref", verifier.container_image
            ),
            "exec_timeout": verifier.exec_timeout,
            "docker_timeout": verifier.docker_timeout,
            "exec_cpus": str(verifier.exec_cpus),
            "exec_memory": str(verifier.exec_memory),
            "compile_flags": list(strict_engine.VerificationEngine._STD_COMPILE_FLAGS),
            "calibrated_gcc_major": strict_engine.CALIBRATED_GCC_MAJOR,
            "effective_gcc_major": (
                os.getenv("STRICT_C_GCC_MAJOR") or strict_engine.CALIBRATED_GCC_MAJOR
            ),
            "default_container_image": strict_engine.DEFAULT_CONTAINER_IMAGE,
            "docker_authority": getattr(
                verifier, "certification_docker_authority", None
            ),
            "toolchain": _toolchain_descriptor(verifier),
        },
        "optional_gates": {
            "forced_edge_fifo": _effective_f6_fifo(),
            "forced_edge_external_tracer": _truthy(
                "STRICT_C_F6_EXTERNAL_TRACER"
            ),
            "thought_trace": _enabled("STRICT_C_THOUGHT_TRACE"),
            "thought_judge": _enabled("STRICT_C_THOUGHT_JUDGE_URL"),
            "spec_judge": _enabled("STRICT_C_SPEC_JUDGE_URL"),
            "spec_judge_admits_calibrated": _truthy(
                "STRICT_C_SPEC_JUDGE_ADMITS_CALIBRATED"
            ),
            "test_evolution": _enabled("STRICT_C_TEST_EVOLUTION"),
            "test_evolution_rounds": _effective_rounds(),
        },
        "runtime": {
            "python": platform.python_version(),
            "python_implementation": platform.python_implementation(),
            "system": platform.system(),
            "machine": platform.machine(),
        },
    }


def current_policy_sha256(verifier: Any | None = None) -> str:
    return hashlib.sha256(_canonical_json(policy_payload(verifier))).hexdigest()


def validate_exhaustive_environment(verifier: Any) -> None:
    """Reject configurations that cannot produce a deterministic trust record."""
    remote = [name for name in REMOTE_JUDGE_ENV_KEYS if os.getenv(name)]
    if remote:
        raise RuntimeError(
            "exhaustive family certification cannot bind mutable remote judges; "
            "unset " + ", ".join(remote)
        )
    payload = policy_payload(verifier)
    engine = payload["engine"]
    if payload["runtime"]["system"] != "Linux":
        raise RuntimeError(
            "exhaustive family certification is restricted to the authoritative Linux oracle lane"
        )
    if engine["effective_gcc_major"] != engine["calibrated_gcc_major"]:
        raise RuntimeError(
            "exhaustive family certification requires calibrated GCC major "
            f"{engine['calibrated_gcc_major']}, got {engine['effective_gcc_major']}"
        )
    toolchain = engine["toolchain"]
    if toolchain["mode"] != "container":
        raise RuntimeError(
            "exhaustive family certification requires the content-addressed verifier container"
        )
    image_id = toolchain.get("image_id")
    if not (
        isinstance(image_id, str)
        and image_id.startswith("sha256:")
        and valid_sha256(image_id.removeprefix("sha256:"))
    ):
        raise RuntimeError(
            "the verifier container image is unavailable or not content-addressable"
        )
    version = toolchain.get("version")
    if not isinstance(version, str) or version.split(".", 1)[0] != engine["calibrated_gcc_major"]:
        raise RuntimeError(
            "the content-addressed verifier image does not expose the calibrated GCC major"
        )


def valid_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )
