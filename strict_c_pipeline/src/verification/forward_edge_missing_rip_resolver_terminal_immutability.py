"""Terminal post-root immutability evidence for monitored resolver slots."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import hmac
import json
import re
from typing import NoReturn

from .forward_edge_missing_rip_resolver_terminal import (
    EXPECTED_SLOT_COUNT,
    MissingRipResolverTerminalMonitorPlan,
)
from .forward_edge_ordinary_plt_slot_immutability import (
    OrdinaryPltSlotImmutabilityEvidence,
)


SCHEMA_VERSION = 1
BACKEND = "missing-rip-resolver-terminal-slot-immutability-x86_64-v1"
_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_DOMAIN = b"c-models-missing-rip-resolver-terminal-immutability-v1\0"
_TOKEN = object()


class MissingRipResolverTerminalImmutabilityError(RuntimeError):
    """The resolver terminal transcript failed closed."""


def _fail(message: str) -> NoReturn:
    raise MissingRipResolverTerminalImmutabilityError(message)


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _digest(value: object, label: str) -> str:
    if type(value) is not str or _SHA256_RE.fullmatch(value) is None:
        _fail(f"{label} is malformed")
    return value


def _canonical(value: object) -> bytes:
    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("ascii")
    except (TypeError, ValueError, UnicodeError, RecursionError) as exc:
        raise MissingRipResolverTerminalImmutabilityError(
            "resolver terminal immutability evidence is not canonical JSON"
        ) from exc


_TRUE_FLAGS = (
    "every_selected_slot_pre_revalidated",
    "every_selected_slot_post_revalidated",
    "every_selected_slot_post_map_read_only",
    "writable_slots_protected_by_ordinary_span",
    "no_extra_mprotect_executed",
    "root_state_restored",
    "kill_all_filter_installed_last",
    "post_root_slot_immutability_bound",
)
_FALSE_FLAGS = (
    "resolver_causality_bound",
    "independent_rules_emitted",
    "target_inference_performed",
    "natural_history_bound",
    "global_history_bound",
    "gap_free_history",
    "complete_decoder_graph",
    "confinement_complete",
    "verifier_authority",
    "rollout_authority",
    "test_evolution_authority",
)


@dataclass(frozen=True, slots=True, init=False)
class MissingRipResolverTerminalImmutabilityEvidence:
    monitor_plan_sha256: str
    ordinary_immutability_sha256: str
    session_sha256: str
    monitored_slot_count: int
    result_sha256: str
    schema_version: int
    backend: str
    every_selected_slot_pre_revalidated: bool
    every_selected_slot_post_revalidated: bool
    every_selected_slot_post_map_read_only: bool
    writable_slots_protected_by_ordinary_span: bool
    no_extra_mprotect_executed: bool
    root_state_restored: bool
    kill_all_filter_installed_last: bool
    post_root_slot_immutability_bound: bool
    resolver_causality_bound: bool
    independent_rules_emitted: bool
    target_inference_performed: bool
    natural_history_bound: bool
    global_history_bound: bool
    gap_free_history: bool
    complete_decoder_graph: bool
    confinement_complete: bool
    verifier_authority: bool
    rollout_authority: bool
    test_evolution_authority: bool
    non_authoritative: bool
    _plan: MissingRipResolverTerminalMonitorPlan = field(
        repr=False, compare=False
    )
    _ordinary: OrdinaryPltSlotImmutabilityEvidence = field(
        repr=False, compare=False
    )
    _source_states: tuple[bytes, bytes] = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        plan: MissingRipResolverTerminalMonitorPlan,
        ordinary: OrdinaryPltSlotImmutabilityEvidence,
        monitored_slot_count: int,
        source_states: tuple[bytes, bytes],
    ) -> None:
        if token is not _TOKEN:
            raise TypeError("resolver terminal immutability is factory-minted")
        values: dict[str, object] = {
            "monitor_plan_sha256": plan.plan_sha256,
            "ordinary_immutability_sha256": ordinary.result_sha256,
            "session_sha256": ordinary.session_sha256,
            "monitored_slot_count": monitored_slot_count,
            "result_sha256": "",
            "schema_version": SCHEMA_VERSION,
            "backend": BACKEND,
            **{name: True for name in _TRUE_FLAGS},
            **{name: False for name in _FALSE_FLAGS},
            "non_authoritative": True,
            "_plan": plan,
            "_ordinary": ordinary,
            "_source_states": source_states,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        object.__setattr__(self, "result_sha256", _sha(_DOMAIN + self._unsigned_bytes()))

    def _payload(self, *, include_digest: bool) -> dict[str, object]:
        payload: dict[str, object] = {
            "backend": self.backend,
            "flags": {
                name: getattr(self, name)
                for name in (*_TRUE_FLAGS, *_FALSE_FLAGS, "non_authoritative")
            },
            "monitor_plan_sha256": self.monitor_plan_sha256,
            "monitored_slot_count": self.monitored_slot_count,
            "ordinary_immutability_sha256": self.ordinary_immutability_sha256,
            "schema_version": self.schema_version,
            "session_sha256": self.session_sha256,
        }
        if include_digest:
            payload["result_sha256"] = self.result_sha256
        return payload

    def _unsigned_bytes(self) -> bytes:
        return _canonical(self._payload(include_digest=False))

    def _state_bytes(self) -> bytes:
        return _canonical(self._payload(include_digest=True))

    def canonical_bytes(self) -> bytes:
        plan_state = self._plan.canonical_bytes()
        ordinary_state = self._ordinary.canonical_bytes()
        if (
            type(self) is not MissingRipResolverTerminalImmutabilityEvidence
            or not hmac.compare_digest(plan_state, self._source_states[0])
            or not hmac.compare_digest(ordinary_state, self._source_states[1])
            or self._plan._ordinary_plan is not self._ordinary._plan
            or self.monitor_plan_sha256 != self._plan.plan_sha256
            or self.ordinary_immutability_sha256 != self._ordinary.result_sha256
            or self.session_sha256 != self._ordinary.session_sha256
            or self.monitored_slot_count != self._plan.slot_count
            or self.monitored_slot_count != EXPECTED_SLOT_COUNT
            or self._plan.extra_mprotect_call_count != 0
            or self.schema_version != SCHEMA_VERSION
            or self.backend != BACKEND
            or self.result_sha256 != _sha(_DOMAIN + self._unsigned_bytes())
            or any(getattr(self, name) is not True for name in _TRUE_FLAGS)
            or any(getattr(self, name) is not False for name in _FALSE_FLAGS)
            or self.non_authoritative is not True
        ):
            _fail("resolver terminal immutability evidence is stale or forged")
        return self._state_bytes()

    def _fast_validate(self) -> bool:
        """Validate the local mint after callers validated both sources."""

        return bool(
            type(self) is MissingRipResolverTerminalImmutabilityEvidence
            and self._plan._fast_validate()
            and hmac.compare_digest(
                self._plan._state_bytes(), self._source_states[0]
            )
            and type(self._source_states[1]) is bytes
            and bool(self._source_states[1])
            and self._plan._ordinary_plan is self._ordinary._plan
            and self.monitor_plan_sha256 == self._plan.plan_sha256
            and self.ordinary_immutability_sha256
            == self._ordinary.result_sha256
            and self.session_sha256 == self._ordinary.session_sha256
            and self.monitored_slot_count == EXPECTED_SLOT_COUNT
            and self.result_sha256 == _sha(_DOMAIN + self._unsigned_bytes())
            and any(getattr(self, name) is not True for name in _TRUE_FLAGS)
            is False
            and any(getattr(self, name) is not False for name in _FALSE_FLAGS)
            is False
            and self.non_authoritative is True
        )

    def digest(self) -> str:
        return _sha(self.canonical_bytes())

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError(
            "MissingRipResolverTerminalImmutabilityEvidence cannot be serialized"
        )


def bind_missing_rip_resolver_terminal_immutability(
    plan: MissingRipResolverTerminalMonitorPlan,
    ordinary: OrdinaryPltSlotImmutabilityEvidence,
    *,
    monitored_slot_count: int,
) -> MissingRipResolverTerminalImmutabilityEvidence:
    """Bind successful pre/post monitoring to the same terminal session."""

    if type(plan) is not MissingRipResolverTerminalMonitorPlan:
        raise TypeError("plan must be one exact resolver terminal monitor plan")
    if type(ordinary) is not OrdinaryPltSlotImmutabilityEvidence:
        raise TypeError("ordinary must be one exact terminal immutability result")
    if type(monitored_slot_count) is not int:
        raise TypeError("monitored_slot_count must be exact int")
    source_states = (plan.canonical_bytes(), ordinary.canonical_bytes())
    if monitored_slot_count != plan.slot_count:
        _fail("resolver terminal monitored count differs")
    result = MissingRipResolverTerminalImmutabilityEvidence(
        _TOKEN,
        plan,
        ordinary,
        monitored_slot_count,
        source_states,
    )
    if not result._fast_validate():
        _fail("resolver terminal immutability failed local mint validation")
    return result


def _bind_from_validated_sources(
    plan: MissingRipResolverTerminalMonitorPlan,
    ordinary: OrdinaryPltSlotImmutabilityEvidence,
    *,
    monitored_slot_count: int,
    plan_state: bytes,
    ordinary_state: bytes,
) -> MissingRipResolverTerminalImmutabilityEvidence:
    """Transport-only binder after exact source validation in this call."""

    if (
        type(plan) is not MissingRipResolverTerminalMonitorPlan
        or type(ordinary) is not OrdinaryPltSlotImmutabilityEvidence
        or type(monitored_slot_count) is not int
        or monitored_slot_count != EXPECTED_SLOT_COUNT
        or type(plan_state) is not bytes
        or not hmac.compare_digest(plan_state, plan._state_bytes())
        or type(ordinary_state) is not bytes
        or not hmac.compare_digest(
            ordinary_state,
            _canonical(ordinary._payload(include_digest=True)),
        )
        or not plan._fast_validate()
    ):
        _fail("resolver terminal validated-source binding differs")
    result = MissingRipResolverTerminalImmutabilityEvidence(
        _TOKEN,
        plan,
        ordinary,
        monitored_slot_count,
        (plan_state, ordinary_state),
    )
    if not result._fast_validate():
        _fail("resolver terminal validated-source mint failed")
    return result


__all__ = [
    "BACKEND",
    "MissingRipResolverTerminalImmutabilityError",
    "MissingRipResolverTerminalImmutabilityEvidence",
    "SCHEMA_VERSION",
    "bind_missing_rip_resolver_terminal_immutability",
]
