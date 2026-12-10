"""
Self-contained reasoning model training math reference.

This file implements readable PyTorch versions of the math that the earlier
pipeline only named: SFT-GO, DPO, ORPO, GRPO, Dual-Clip PPO, tiled online
attention, Muon, SOAP, deterministic judge/verifier hooks, rejection sampling,
and a Llama-style decoder (RMSNorm + RoPE + SwiGLU + MHA/GQA).

Two training modes are first-class:
1. train-from-scratch: initialize every parameter and train the full model.
2. adapter retrain: freeze the base model and train LoRA-style adapters.
"""

from __future__ import annotations

import copy
import importlib.util
import logging
import math
import os
import random
import re
import sys
import json
from dataclasses import dataclass
from functools import lru_cache
from itertools import islice
from typing import Any, Dict, Iterable, List, Optional, Sequence, TextIO, Tuple, TYPE_CHECKING, cast

try:
    from .authority_json import strict_json_loads
except ImportError:
    if __package__:
        # A package import must keep its package identity. Do not hide a
        # missing or broken package-local authority parser behind another
        # top-level module with the same name.
        raise
    try:
        from authority_json import strict_json_loads
    except ModuleNotFoundError as exc:
        if exc.name != "authority_json":
            raise
        # Some factory adapters load this file by absolute path under an
        # arbitrary module name and without adding gem_pipeline to sys.path.
        # Resolve only the descriptor-held sibling; never search another
        # checkout or accept a same-named ambient module.
        _authority_json_spec = importlib.util.spec_from_file_location(
            "_cmodels_gem_authority_json",
            os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                "authority_json.py",
            ),
        )
        if _authority_json_spec is None or _authority_json_spec.loader is None:
            raise ImportError(
                "could not load the GEM authority JSON parser"
            ) from exc
        _authority_json = importlib.util.module_from_spec(
            _authority_json_spec)
        _authority_json_spec.loader.exec_module(_authority_json)
        strict_json_loads = cast(Any, _authority_json.strict_json_loads)

_SCRIPTS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "scripts",
)
if _SCRIPTS_DIR not in sys.path:
    # Append so gem_pipeline remains ahead of strict_c_pipeline when both
    # top-level packages named ``src`` are present.
    sys.path.append(_SCRIPTS_DIR)
from strict_c_holdout_guard import (  # noqa: E402
    assert_strict_c_holdout_disjoint,
)

try:
    from .active_prefix_contract import (
        ACTIVE_PREFIX_TRAINING_MODE,
        ACTIVE_PREFIX_TRAINING_QUANTUM,
    )
except ImportError:  # Direct script execution from the repository root.
    try:
        from active_prefix_contract import (
            ACTIVE_PREFIX_TRAINING_MODE,
            ACTIVE_PREFIX_TRAINING_QUANTUM,
        )
    except ModuleNotFoundError as exc:
        if exc.name != "active_prefix_contract":
            raise
        # Some factory adapters intentionally load this file under an
        # arbitrary module name without placing gem_pipeline on sys.path.
        _active_prefix_contract_spec = importlib.util.spec_from_file_location(
            "_cmodels_active_prefix_contract",
            os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                "active_prefix_contract.py",
            ),
        )
        if (
            _active_prefix_contract_spec is None
            or _active_prefix_contract_spec.loader is None
        ):
            raise ImportError(
                "could not load the active-prefix training contract"
            ) from exc
        _active_prefix_contract = importlib.util.module_from_spec(
            _active_prefix_contract_spec)
        _active_prefix_contract_spec.loader.exec_module(
            _active_prefix_contract)
        ACTIVE_PREFIX_TRAINING_MODE = cast(
            str, _active_prefix_contract.ACTIVE_PREFIX_TRAINING_MODE)
        ACTIVE_PREFIX_TRAINING_QUANTUM = cast(
            int, _active_prefix_contract.ACTIVE_PREFIX_TRAINING_QUANTUM)

if TYPE_CHECKING:
    import torch
    import torch.nn as torch_nn
    import torch.nn.functional as F

    _TORCH_IMPORT_ERROR: Optional[BaseException] = None
else:
    try:
        import torch
        import torch.nn as torch_nn
        import torch.nn.functional as F

        _TORCH_IMPORT_ERROR = None
    except ModuleNotFoundError as exc:
        _TORCH_IMPORT_ERROR = exc

        class _MissingOptimizer:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                raise RuntimeError("PyTorch is required to instantiate training components.")

        class _MissingOptim:
            Optimizer = _MissingOptimizer

        class _MissingNN:
            Module = object

        class _MissingTorch:
            Tensor = object
            optim = _MissingOptim()

        torch = _MissingTorch()  # type: ignore[assignment]
        torch_nn = _MissingNN()  # type: ignore[assignment]
        F = None  # type: ignore[assignment]


IGNORE_INDEX = -100


def _validate_active_prefix_training_config(
    enabled: bool,
    mode: str,
    quantum: int,
) -> tuple[bool, str, int]:
    """Validate the versioned active-prefix training contract."""
    if not isinstance(enabled, bool):
        raise ValueError("active_prefix_training must be a boolean")
    if mode != ACTIVE_PREFIX_TRAINING_MODE:
        raise ValueError(
            "unsupported active-prefix training mode "
            f"{mode!r}; expected {ACTIVE_PREFIX_TRAINING_MODE!r}"
        )
    if isinstance(quantum, bool) or not isinstance(quantum, int) or quantum < 1:
        raise ValueError(
            "active_prefix_quantum must be a positive integer, got "
            f"{quantum!r}"
        )
    return enabled, mode, quantum


def _inference_only(fn):
    """Use inference mode when available, retaining lightweight import stubs."""
    inference_mode = getattr(torch, "inference_mode", None)
    if inference_mode is not None:
        return inference_mode()(fn)
    no_grad = getattr(torch, "no_grad", None)
    return fn if no_grad is None else no_grad()(fn)


# Module logger for fail-soft operator visibility (Pass-31/32): paths that
# intentionally degrade rather than abort (eigh-fail fallback, doxastele decode
# failure) must announce the degradation so it is not a silent no-op.
_LOG = logging.getLogger(__name__)


_DOXASTELE_AUTHORITY_PATTERNS = (
    r"<citation>.*?</citation>",
    r"<invariant>.*?</invariant>",
    r"<acsl>.*?</acsl>",
    r"\b[A-Z]{3}\d{2}-C\b",
    r"\bISO\s+C(?:99|11|17|23)?\b",
    r"\bSEI\s+CERT\b",
    r"\bMISRA\b",
    r"\bPOSIX\b",
    r"\bNIST\s+AI\s+RMF\b",
    r"Predicate:\s*.*?\.",
    r"Invariant:\s*.*?\.",
    r"Proof:\s*Step\s*\d+",
    r"\bDeterministic\b",
    r"\bSoundness\b",
    r"\bACSL\b",
    r"\bState\s+Machine\b",
)
_DOXASTELE_AUTHORITY_REGEX = re.compile(
    "|".join(_DOXASTELE_AUTHORITY_PATTERNS),
    re.IGNORECASE | re.DOTALL,
)
_DOXASTELE_REASONING_REGEX = re.compile(
    r"<thought>.*?</thought>|<think>.*?</think>",
    re.IGNORECASE | re.DOTALL,
)


def _merge_spans(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Merge sorted or unsorted overlapping character spans."""
    if not spans:
        return []
    spans.sort()
    merged = [spans[0]]
    for start, end in spans[1:]:
        previous_start, previous_end = merged[-1]
        if start <= previous_end:
            merged[-1] = (previous_start, max(previous_end, end))
        else:
            merged.append((start, end))
    return merged


def _doxastele_spans(
    text: str,
    reasoning_span: Optional[tuple[int, int]],
) -> list[tuple[int, int]]:
    """Return the union of one bound reasoning envelope and authority spans.

    Authority markers can be nested inside a reasoning envelope. Running one
    alternation with ``finditer`` would consume the outer match and hide inner
    starts (or consume an inner match and lose the outer tail). Find each class
    independently, then merge overlaps so the token walker remains linear.
    """
    spans = [
        match.span()
        for match in _DOXASTELE_AUTHORITY_REGEX.finditer(text)
    ]
    if reasoning_span is not None:
        spans.append(reasoning_span)
    return _merge_spans(spans)


@dataclass
class SFTBatch:
    input_ids: torch.Tensor
    labels: torch.Tensor
    attention_mask: Optional[torch.Tensor] = None
    token_importance: Optional[torch.Tensor] = None
    group_ids: Optional[torch.Tensor] = None
    doxastele_mask: Optional[torch.Tensor] = None
    difficulty: Optional[torch.Tensor] = None  # axis-C: per-SAMPLE [batch] difficulty scalar -> SFTGOLoss group_importance


def _sft_batch_has_shifted_targets(batch: SFTBatch) -> bool:
    """Return whether a causal SFT batch has at least one response target."""
    return bool(batch.labels[:, 1:].ne(IGNORE_INDEX).any())


def create_doxastele_mask(
    input_ids: torch.Tensor,
    tokenizer: Any,
    attention_mask: Optional[torch.Tensor] = None,
    supervision_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Generate a token-granular mask for reasoning and authority spans.

    ``attention_mask`` is optional for legacy callers.  SFT callers provide it
    so right-padding is never decoded or walked; active token positions retain
    exactly the same isolated-token decode semantics as the legacy full-width
    scan.
    """
    mask = torch.zeros_like(input_ids, dtype=torch.bool)
    if tokenizer is None:
        return mask
    if attention_mask is not None:
        if attention_mask.shape != input_ids.shape:
            raise ValueError(
                "create_doxastele_mask: attention_mask shape "
                f"{tuple(attention_mask.shape)} must match input_ids shape "
                f"{tuple(input_ids.shape)}"
            )
        if attention_mask.device != input_ids.device:
            raise ValueError(
                "create_doxastele_mask: attention_mask and input_ids must be "
                "on the same device"
            )
    if supervision_mask is not None:
        if supervision_mask.shape != input_ids.shape:
            raise ValueError(
                "create_doxastele_mask: supervision_mask shape "
                f"{tuple(supervision_mask.shape)} must match input_ids shape "
                f"{tuple(input_ids.shape)}"
            )
        if supervision_mask.device != input_ids.device:
            raise ValueError(
                "create_doxastele_mask: supervision_mask and input_ids must be "
                "on the same device"
            )
        if supervision_mask.dtype != torch.bool:
            raise ValueError(
                "create_doxastele_mask: supervision_mask must have dtype "
                f"torch.bool, got {supervision_mask.dtype}"
            )

    # Per-token-id decode memo (audit LOW#9): decode() is a pure function of the token id, so cache
    # it on the tokenizer to collapse ~seq_len*batch decode() calls to ~unique-ids across the run.
    # Identical output (same decode), just deduplicated. Attached to the tokenizer so it persists
    # across batches; falls back to a local dict if the tokenizer forbids attribute assignment.
    try:
        decode_cache = tokenizer._dox_decode_cache
    except AttributeError:
        decode_cache = {}
        try:
            tokenizer._dox_decode_cache = decode_cache
        except (AttributeError, TypeError):
            pass

    def _decode_tok(tok):
        piece = decode_cache.get(tok)
        if piece is None:
            piece = tokenizer.decode([tok])
            decode_cache[tok] = piece
        return piece

    for i in range(input_ids.shape[0]):
        try:
            if attention_mask is None:
                active_index = None
                active_positions = list(range(input_ids.shape[1]))
                ids = input_ids[i].tolist()
            else:
                active_index = torch.nonzero(
                    attention_mask[i].bool(), as_tuple=False
                ).flatten()
                active_positions = active_index.tolist()
                ids = input_ids[i].index_select(0, active_index).tolist()
            supervised = None
            if supervision_mask is not None:
                supervised = (
                    supervision_mask[i].tolist()
                    if active_index is None
                    else supervision_mask[i].index_select(
                        0, active_index).tolist()
                )
            # Token-granular reasoning/authority flagging. Decode each token in isolation and
            # concatenate; the regex search text is then byte-consistent with the
            # per-token character spans (no prefix-drift), so we can flag ONLY the
            # tokens whose decoded span overlaps an authority/citation match rather
            # than the whole row. Flagging the whole sequence (`mask[i, :] = True`)
            # made the Doxastele up-weighting a strict no-op in a ~100%-cited corpus:
            # every row was all-True, so `dox_active == effective_mask` and therefore
            # `dox_loss == standard_ce` (blending standard_ce with itself).
            #
            # Perf note (Pass-32): this is one decode() call per token (~seq_len per row).
            # ReasoningTokenizer exposes no faster per-id->piece accessor; the underlying
            # tokenizers `id_to_token` returns byte-level pieces (e.g. "Ġx") that would
            # change the regex search text, so we keep decode() to preserve match semantics.
            pieces = [_decode_tok(tok) for tok in ids]
            text = "".join(pieces)
            token_spans = []
            cursor = 0
            for piece in pieces:
                token_spans.append((cursor, cursor + len(piece)))
                cursor += len(piece)

            reasoning_matches = [
                match.span()
                for match in _DOXASTELE_REASONING_REGEX.finditer(text)
            ]
            reasoning_span = (
                reasoning_matches[0] if reasoning_matches else None)
            if supervised is not None:
                reasoning_span = None
                first_supervised = next(
                    (index for index, enabled in enumerate(supervised) if enabled),
                    None,
                )
                if first_supervised is not None:
                    response_start = token_spans[first_supervised][0]
                    for candidate in reasoning_matches:
                        if candidate[1] <= response_start:
                            continue
                        # The canonical reasoning envelope is the first
                        # non-whitespace supervised response content. A later
                        # tag-shaped C string/comment is ordinary answer code.
                        if candidate[0] < response_start:
                            continue
                        if text[response_start:candidate[0]].strip():
                            break
                        if any(
                            enabled
                            and token_start < candidate[1]
                            and candidate[0] < token_end
                            for enabled, (token_start, token_end)
                            in zip(supervised, token_spans)
                        ):
                            reasoning_span = candidate
                        break
            match_spans = _doxastele_spans(text, reasoning_span)
            if not match_spans:
                continue

            # ``re.finditer`` yields non-overlapping spans in start order.  A
            # single forward cursor is therefore equivalent to the legacy
            # token-by-every-match nested loop without its O(tokens * matches)
            # Python work.
            match_index = 0
            for j, (tok_start, tok_end) in enumerate(token_spans):
                if tok_end <= tok_start:
                    continue  # zero-width piece (e.g. an empty rendered token)
                if supervised is not None and not supervised[j]:
                    continue
                while (
                    match_index < len(match_spans)
                    and match_spans[match_index][1] <= tok_start
                ):
                    match_index += 1
                if match_index >= len(match_spans):
                    break
                match_start, match_end = match_spans[match_index]
                if tok_start < match_end and match_start < tok_end:
                    mask[i, active_positions[j]] = True
        except Exception as exc:
            # Per-row fail-soft is preserved (a single bad row must not abort the batch),
            # but a failure on the FIRST row almost always means decode is broken for the
            # whole tensor -> doxastele masking is silently a no-op. Smoke-warn once (Pass-32)
            # so the operator knows the up-weighting is disabled rather than discovering it
            # only via flat training dynamics.
            if i == 0:
                _LOG.warning(
                    "create_doxastele_mask: decode failed on row 0 (%s); doxastele "
                    "up-weighting is disabled (mask is a no-op) -- check tokenizer.decode.",
                    exc,
                )
            continue
    return mask


@dataclass
class PreferenceBatch:
    prompt_ids: Optional[torch.Tensor]
    chosen_input_ids: torch.Tensor
    chosen_labels: torch.Tensor
    chosen_attention_mask: Optional[torch.Tensor]
    rejected_input_ids: torch.Tensor
    rejected_labels: torch.Tensor
    rejected_attention_mask: Optional[torch.Tensor]
    difficulty: Optional[torch.Tensor] = None


def _validate_alpha_diff(alpha_diff):
    """axis-C (codex MED-2): alpha_diff must be a FINITE, non-negative curriculum weight. inf would corrupt the
    loss weighting (loss*(1+alpha_diff*difficulty) -> inf); NaN silently SKIPS the alpha_diff>0 gate (NaN>0 is
    False) so a malformed weight would quietly disable the curriculum the operator asked for. Raise on entry."""
    if (isinstance(alpha_diff, bool) or not isinstance(alpha_diff, (int, float))
            or not math.isfinite(alpha_diff) or alpha_diff < 0.0):
        # bool first (True==1.0 would silently become a treatment); short-circuits before math.isfinite so a
        # non-number can't raise TypeError there (codex LOW-MED-2).
        raise ValueError(f"alpha_diff must be a finite non-negative number, got {alpha_diff!r}")


def _validate_positive_finite(name, value):
    """Require one non-bool positive finite training scalar."""
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0.0
    ):
        raise ValueError(
            f"{name} must be a finite positive number, got {value!r}")


def _validate_nonnegative_finite(name, value):
    """Require one non-bool nonnegative finite training scalar."""
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0.0
    ):
        raise ValueError(
            f"{name} must be a finite nonnegative number, got {value!r}")


def _validate_unit_interval(name, value):
    """axis-C: validate a [0,1] blend weight (SFTGOLoss `alpha` / `doxastele_alpha`). Companion to
    _validate_alpha_diff (the additive weight): finite, in [0,1], non-bool, numeric. A NaN/inf/out-of-range
    blend weight silently corrupts the loss mix ((1-w)*a + w*b -> NaN or wrong semantics); bool/non-numeric
    are rejected with a clean ValueError, not a silent 1.0 / raw TypeError (sp Pass E #3 + codex residual)."""
    if (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
            or not (0.0 <= value <= 1.0)):
        raise ValueError(f"{name} must be a finite number in [0, 1], got {value!r}")


def _coerce_difficulty(value):
    """axis-C: validate a difficulty sidecar value to the documented finite [0, 1] domain (codex MED-1).

    The Gem consumers must not feed NaN/inf/out-of-range difficulty into the worst-difficulty-group DRO, the DPO
    per-pair weighting, or the stratification bucketing. Returns the clamped float in [0, 1], or None if the
    value is absent / non-numeric / non-finite (treated as no stamp -- malformed == missing, matching the
    converter + stratifier guards). A finite out-of-range value (float noise like 1.0001, or a producer bug) is
    CLAMPED to [0, 1] rather than dropped.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    f = float(value)
    if not math.isfinite(f):     # NaN / inf -> corrupt -> treat as missing
        return None
    return min(1.0, max(0.0, f))


def _validate_pair_difficulty(diff):
    """axis-C: a per-pair DPO difficulty must be a 1-element FLOAT tensor in [0, 1] (codex). Shared by the device
    move + the loss weighting so a malformed direct-PreferenceBatch difficulty fails CLEAN at the FIRST touch (a
    non-tensor would otherwise raw-AttributeError in .to()/.item()). Returns the validated float."""
    if not isinstance(diff, torch.Tensor) or not diff.is_floating_point() or diff.numel() != 1:
        raise ValueError(f"PreferenceBatch.difficulty must be a 1-element float tensor, got {type(diff).__name__}")
    d = float(diff.item())
    if not math.isfinite(d) or not (0.0 <= d <= 1.0):
        raise ValueError(f"PreferenceBatch.difficulty must be finite in [0,1], got {d!r}")
    return d


def _validate_batch_difficulty(diff):
    """axis-C: a per-SAMPLE SFT difficulty must be a 1-D floating-point tensor in [0, 1] (codex). Validated at the
    device move (the FIRST touch) so a malformed difficulty fails CLEAN -- a non-tensor would otherwise raw-
    AttributeError in .to(), and a malformed tensor would only be caught by SFTGOLoss when alpha_diff>0."""
    if not isinstance(diff, torch.Tensor) or not diff.is_floating_point() or diff.dim() != 1:
        raise ValueError(f"SFTBatch.difficulty must be a 1-D float tensor, got {type(diff).__name__}")
    if not torch.isfinite(diff).all() or bool((diff < 0).any()) or bool((diff > 1).any()):
        raise ValueError("SFTBatch.difficulty must be finite in [0,1]")


def load_preference_pairs(
    *sources: str | bytes | os.PathLike[str] | TextIO,
    reject_invalid: bool = False,
) -> List[Dict[str, Any]]:
    """Load self-correction preference pairs harvested by the data factories.

    Reads one or more `preference_pairs.jsonl` paths or caller-owned text
    streams (written by the pipeline orchestrators' failure-harvesting AND the
    strict-C converter). Caller-owned streams are never closed. Each line is a
    {"prompt", "chosen", "rejected"} object; blank/malformed lines and rows missing a
    string field are skipped unless ``reject_invalid=True`` requests a strict
    explicit-input boundary. Rows MAY carry an optional numeric ``difficulty`` sidecar
    (axis-C, float scalar) which is preserved when present -- hence the ``Dict[str, Any]``
    return. Explicit ``reasoning_format`` metadata is retained for checkpoint
    compatibility validation, not authenticated by this loader. Returns dicts ready to
    feed `ReasoningModelTrainer.synthetic_sft_refinement_phase` (DPO/ORPO).
    """
    if not isinstance(reject_invalid, bool):
        raise TypeError(
            "load_preference_pairs.reject_invalid must be bool, got "
            f"{type(reject_invalid).__name__}")
    pairs: List[Dict[str, Any]] = []
    for source in sources:
        if not source:
            continue
        close_handle = False
        if isinstance(source, (str, bytes, os.PathLike)):
            source_label = os.fsdecode(source)
            try:
                handle = open(source, "r", encoding="utf-8")
            except OSError as exc:
                if reject_invalid:
                    raise ValueError(
                        f"{source_label}: could not open preference input: {exc}") from exc
                continue
            close_handle = True
        else:
            handle = source
            source_label = str(getattr(source, "name", "<preference stream>"))
        try:
            for line_number, line in enumerate(handle, start=1):
                line = line.strip()
                if not line:
                    continue
                if reject_invalid:
                    row = strict_json_loads(
                        line, label=f"{source_label}:{line_number}")
                else:
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                fields_are_strings = isinstance(row, dict) and all(
                    isinstance(row.get(k), str)
                    for k in ("prompt", "chosen", "rejected"))
                fields_are_nonempty = fields_are_strings and all(
                    row[k].strip() for k in ("prompt", "chosen", "rejected"))
                if not fields_are_strings or (
                        reject_invalid and not fields_are_nonempty):
                    if reject_invalid:
                        raise ValueError(
                            f"{source_label}:{line_number}: preference row must "
                            "contain string prompt/chosen/rejected fields")
                    continue
                if row["chosen"] == row["rejected"]:
                    if reject_invalid:
                        raise ValueError(
                            f"{source_label}:{line_number}: chosen and rejected "
                            "must differ")
                    continue
                pair = {k: row[k] for k in ("prompt", "chosen", "rejected")}
                if "reasoning_format" in row:
                    pair["reasoning_format"] = row["reasoning_format"]
                raw_diff = row.get("difficulty")
                if reject_invalid and "difficulty" in row:
                    if (isinstance(raw_diff, bool)
                            or not isinstance(raw_diff, (int, float))
                            or not math.isfinite(float(raw_diff))
                            or not 0.0 <= float(raw_diff) <= 1.0):
                        raise ValueError(
                            f"{source_label}:{line_number}: difficulty must be "
                            "a finite numeric scalar in [0,1]")
                diff = _coerce_difficulty(raw_diff)
                if diff is not None:
                    pair["difficulty"] = diff
                pairs.append(pair)
        finally:
            if close_handle:
                handle.close()
    assert_strict_c_holdout_disjoint(
        pairs,
        source="GEM preference input",
    )
    return pairs


@dataclass
class RLBatchedRollouts:
    logprobs: torch.Tensor
    old_logprobs: torch.Tensor
    rewards: torch.Tensor
    action_mask: Optional[torch.Tensor] = None
    ref_logprobs: Optional[torch.Tensor] = None


@dataclass
class JudgeResult:
    chosen_index: int
    rejected_index: int
    scores: List[float]
    reason: str


@dataclass
class TrainingRunConfig:
    mode: str = "scratch"
    vocab_size: int = 128
    d_model: int = 64
    num_heads: int = 4
    n_layers: int = 2
    n_kv_heads: int = 0          # 0 => equals num_heads (MHA); else GQA
    seq_len: int = 1152          # Owner iter-2 (2026-06-28): raised 256->1152 so trace-enriched CoT-depth
                                 # samples (rich <thought>+code, 408-1031 tokens) fit -- else axis-B DPO pairs
                                 # truncate and INVERT the contrast. Production scale7000 uses seq_len=3072;
                                 # token_budget DEFAULT tracks that lane, not this smaller generic default.
    rope_theta: float = 10000.0
    d_ff: int = 0                # 0 => 4*d_model rounded; SwiGLU hidden
    use_mla: bool = False
    # Mixture-of-Experts (off by default; arch=llama MoE export when enabled).
    use_moe: bool = False
    num_experts: int = 0         # >=2 to enable routed experts
    moe_top_k: int = 2           # experts activated per token
    moe_aux_coef: float = 0.01   # load-balance aux-loss weight
    adapter_rank: int = 4
    adapter_alpha: float = 8.0
    adapter_dropout: float = 0.0
    train_base_with_adapters: bool = False


def _require_torch() -> None:
    if _TORCH_IMPORT_ERROR is not None:
        print("PyTorch is required to run gem-pipeline. Install torch in the target environment.")
        raise SystemExit(1)


def _expand_mask(mask: Optional[torch.Tensor], values: torch.Tensor) -> Optional[torch.Tensor]:
    if mask is None:
        return None
    expanded = mask.to(device=values.device)
    while expanded.dim() < values.dim():
        expanded = expanded.unsqueeze(-1)
    return torch.broadcast_to(expanded.to(dtype=values.dtype), values.shape)


def masked_sum(
    values: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    dim: Optional[int | Tuple[int, ...]] = None,
    keepdim: bool = False,
) -> torch.Tensor:
    expanded = _expand_mask(mask, values)
    if expanded is not None:
        values = values * expanded
    if dim is None:
        return values.sum()
    return values.sum(dim=dim, keepdim=keepdim)


def masked_mean(
    values: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    dim: Optional[int | Tuple[int, ...]] = None,
    keepdim: bool = False,
    eps: float = 1e-8,
) -> torch.Tensor:
    expanded = _expand_mask(mask, values)
    if expanded is None:
        if dim is None:
            return values.mean()
        return values.mean(dim=dim, keepdim=keepdim)
    numerator = (values * expanded).sum(dim=dim, keepdim=keepdim)
    denominator = expanded.sum(dim=dim, keepdim=keepdim).clamp_min(eps)
    return numerator / denominator


def safe_std(
    values: torch.Tensor,
    dim: int,
    mask: Optional[torch.Tensor] = None,
    keepdim: bool = False,
    eps: float = 1e-8,
) -> torch.Tensor:
    mean = masked_mean(values, mask=mask, dim=dim, keepdim=True, eps=eps)
    variance = masked_mean((values - mean).pow(2), mask=mask, dim=dim, keepdim=keepdim, eps=eps)
    return torch.sqrt(variance.clamp_min(eps))


def cross_entropy_per_token(
    logits: torch.Tensor,
    labels: torch.Tensor,
    ignore_index: int = IGNORE_INDEX,
) -> torch.Tensor:
    if logits.shape[:-1] != labels.shape:
        raise ValueError(f"logits leading shape {logits.shape[:-1]} must match labels shape {labels.shape}")
    vocab_size = logits.size(-1)
    losses = F.cross_entropy(
        logits.reshape(-1, vocab_size),
        labels.reshape(-1),
        reduction="none",
        ignore_index=ignore_index,
    )
    return losses.reshape(labels.shape)


def gather_token_logprobs(
    logits: torch.Tensor,
    labels: torch.Tensor,
    ignore_index: int = IGNORE_INDEX,
) -> torch.Tensor:
    if logits.shape[:-1] != labels.shape:
        raise ValueError(f"logits leading shape {logits.shape[:-1]} must match labels shape {labels.shape}")
    log_probs = F.log_softmax(logits, dim=-1)
    safe_labels = labels.masked_fill(labels == ignore_index, 0)
    gathered = log_probs.gather(dim=-1, index=safe_labels.unsqueeze(-1)).squeeze(-1)
    return gathered.masked_fill(labels == ignore_index, 0.0)


def sequence_logprobs(
    logits: torch.Tensor,
    labels: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    average: bool = False,
    ignore_index: int = IGNORE_INDEX,
) -> torch.Tensor:
    token_logps = gather_token_logprobs(logits, labels, ignore_index=ignore_index)
    effective_mask = labels.ne(ignore_index)
    if mask is not None:
        effective_mask = effective_mask & mask.bool()
    summed = masked_sum(token_logps, effective_mask, dim=-1)
    if not average:
        return summed
    counts = effective_mask.to(dtype=token_logps.dtype).sum(dim=-1).clamp_min(1.0)
    return summed / counts


def make_token_groups(
    token_importance: Optional[torch.Tensor],
    num_groups: int = 4,
    mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if num_groups <= 0:
        raise ValueError("num_groups must be positive")
    if token_importance is None:
        if mask is None:
            raise ValueError("mask is required when token_importance is not supplied")
        group_ids = torch.zeros_like(mask, dtype=torch.long)
        return group_ids.masked_fill(~mask.bool(), -1)

    importance = token_importance.float()
    if mask is None:
        mask = torch.ones_like(importance, dtype=torch.bool)
    mask_bool = mask.bool()
    has_valid = mask_bool.any()
    min_candidate = torch.where(
        mask_bool, importance, torch.full_like(importance, float("inf")))
    max_candidate = torch.where(
        mask_bool, importance, torch.full_like(importance, -float("inf")))
    zero = torch.zeros((), dtype=importance.dtype, device=importance.device)
    min_value = torch.where(has_valid, min_candidate.amin(), zero)
    max_value = torch.where(has_valid, max_candidate.amax(), zero)
    scaled = (importance - min_value) / (max_value - min_value + 1e-8)
    group_ids = torch.floor(scaled * num_groups).long().clamp(0, num_groups - 1)
    return group_ids.masked_fill(~mask_bool, -1)


def make_difficulty_groups(difficulty: torch.Tensor, num_groups: int = 4,
                           robust: bool = True) -> torch.Tensor:
    """Bin per-SAMPLE difficulty scalars into ``num_groups`` by value (axis-C, iter-3).

    Sample-level analog of :func:`make_token_groups`: where token grouping bins per-POSITION importance
    for worst-token-group DRO, this bins per-SAMPLE difficulty ``[batch]`` for worst-DIFFICULTY-group DRO,
    so ``SFTGOLoss`` can focus on the hardest SAMPLES (not just the hardest positions). Min-max scaled over
    the batch; returns group ids ``[batch]`` in ``[0, num_groups - 1]``. All-equal difficulty -> group 0.

    sp (track iter_3_c_corpus_diversity P3): raw min-max is OUTLIER-SENSITIVE -- a concentrated-with-tails
    distribution (thin tails at the extremes) stretches the scale so the bulk compresses into one bin, and the
    effective bucket count collapses even when the signal has real spread (discrimination_strength measured
    N_eff 1.75 raw -> 3.294 robust+eps-stabilized at the real grouping on the current 6000-row corpus; the
    pre-eps float32 down-floor read 2.42 -- an artifact, see the +eps boundary-determinism note below).
    ``robust=True`` clips to the [p2, p98] percentile range
    before scaling, removing tail sensitivity WITHOUT guaranteeing balance -- a genuinely concentrated bulk still
    collapses (NOT a quantile-bucket false-pass; the gate keeps its discriminating power). On a clean/uniform
    distribution or a tiny batch it is ~no-op (p2/p98 ~ min/max). Fixes a latent DRO-quality bug: pre-fix,
    composition_depth passed the gate ONLY because it was perfectly uniform; any concentrated-with-tails axis
    would mis-bucket.
    """
    if num_groups <= 0:
        raise ValueError("num_groups must be positive")
    difficulty = difficulty.float()
    if difficulty.numel() == 0:
        return torch.zeros_like(difficulty, dtype=torch.long)
    if difficulty.device.type == "meta":
        return torch.zeros_like(difficulty, dtype=torch.long)
    if robust:
        lo = torch.quantile(difficulty, 0.02)
        hi = torch.quantile(difficulty, 0.98)
        full_min, full_max = difficulty.min(), difficulty.max()
        use_robust = hi > lo
        difficulty = torch.where(use_robust, difficulty.clamp(lo, hi), difficulty)
        min_value = torch.where(use_robust, lo, full_min)
        max_value = torch.where(use_robust, hi, full_max)
    else:
        min_value, max_value = difficulty.min(), difficulty.max()
    scaled = (difficulty - min_value) / (max_value - min_value + 1e-8)
    # Boundary-determinism +eps (Owner call 2026-07-03; hash-out: sp[owner]/agent/c-models concur). At an exact
    # k-th bucket boundary the value-scaling design puts the value in the UPPER bucket k (scaled*num_groups == k
    # -> floor == k). But float32 quantile ULPs make an exact boundary compute as k-epsilon -> floor k-1 -> the
    # value lands in the LOWER bucket -- an ARTIFACT of float rounding no one designed, and (worse) one that can
    # differ CPU-vs-GPU since the gate buckets on CPU while the trainer buckets group_importance.to(device) on
    # GPU (a gate-vs-consumer split). Adding 1e-6 before floor (>> the ~1e-7 float32 accumulated error, <<< the
    # 1/num_groups granularity) nudges ONLY exact-boundary values past the edge to their intended bucket; nothing
    # else moves. Makes the boundary assignment device-invariant AND count-aligned (the intended semantics).
    # Ledger: docs/operations/PLATFORM_DIVERGENCE.md (RESOLVED). disc_strength grouping: N_eff 2.42 (pre) -> 3.294 (post).
    return torch.floor(scaled * num_groups + 1e-6).long().clamp(0, num_groups - 1)


def assert_difficulty_corpus_gradient(
        difficulty_scalars, min_bucket_count, num_groups=4,
        n_eff_floor=2.0, min_bucket_fraction=0.10):
    """Refuse difficulty-DRO training on a corpus with no usable gradient."""
    import collections
    scalars = [
        (coerced if (coerced := _coerce_difficulty(d)) is not None else 0.0)
        for d in difficulty_scalars
    ]
    n = len(scalars)
    groups = make_difficulty_groups(
        torch.tensor(scalars, dtype=torch.float), num_groups=num_groups)
    pops = collections.Counter(int(g) for g in groups.tolist())
    n_eff = (1.0 / sum((c / n) ** 2 for c in pops.values())) if n else 0.0
    pop_floor = max(min_bucket_fraction * n, float(min_bucket_count))
    if n < min_bucket_count * num_groups:
        pop_floor = 1.0
    populated = sum(1 for c in pops.values() if c >= pop_floor)
    rep = {
        "n_eff": n_eff,
        "populations": dict(sorted(pops.items())),
        "populated_buckets": populated,
        "passed": n_eff >= n_eff_floor and populated >= 2,
    }
    if not rep["passed"]:
        raise RuntimeError(
            f"production gradient gate REFUSED: N_eff={n_eff:.3f} "
            f"(floor {n_eff_floor}), populated_buckets={populated} "
            f"(need >=2 >= {pop_floor:.0f}); pops={rep['populations']}")
    return rep


def assert_no_sft_truncation(trainer, *, allow_truncation=False, context="SFT"):
    count = int(getattr(trainer, "sft_truncation_count", 0) or 0)
    if count and not allow_truncation:
        raise RuntimeError(
            f"SFT truncation REFUSED in {context}: {count} sample(s) exceeded "
            "seq_len and would train on sliced reasoning/answer targets. "
            "Raise seq_len, shorten samples, or pass the explicit truncation "
            "override for smoke-only probes.")
    return count


def _deterministically_shuffled(items: Iterable[Any],
                                shuffle_seed: Optional[int],
                                label: str = "shuffle_seed") -> List[Any]:
    ordered = list(items)
    if shuffle_seed is None:
        return ordered
    if isinstance(shuffle_seed, bool) or not isinstance(shuffle_seed, int):
        raise ValueError(
            f"{label} must be an int or None, got {shuffle_seed!r}")
    random.Random(shuffle_seed).shuffle(ordered)
    return ordered


def _env_truthy(name: str) -> bool:
    """Per codex 03:31Z secondary MED (sp 22nd-pass T03:47Z carry): bool(os.environ.get(...))
    evaluates the non-empty string '0' (or 'false', 'no') as TRUE — i.e. setting
    PHASE4_DIFFICULTY_HARDENED=0 OPENED the gate that '0' should CLOSE. Standard fix:
    parse env truthiness explicitly. Recognizes the common operator-intent
    vocabulary ('1', 'true', 'yes', 'on' — case-insensitive); everything else
    is FALSE (incl. unset, empty string, '0', 'false', 'no', 'off').
    """
    raw = os.environ.get(name)
    if raw is None:
        return False
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _alpha_diff_curriculum_unlocked() -> bool:
    """Is alpha_diff>0 difficulty-curriculum TRAINING unlocked? (axis-C gate; c-strict coherence MED @54d950a.)

    Unlocked by EITHER env flag, because HARDENED SUBSUMES EXPERIMENTAL:
      - ALPHA_DIFF_EXPERIMENTAL=1    -> POC-acknowledged: experiment with un-hardened signals.
      - PHASE4_DIFFICULTY_HARDENED=1 -> signals are hardened (compute_difficulty MED closed), so alpha_diff>0
        training is legitimate -- no "experimental" acknowledgement needed.
    The two difficulty gates were FRAGMENTED: a post-hardening A/B run sets PHASE4_DIFFICULTY_HARDENED to pass
    the harness run-gate, but the training arms hit this gate which checked ONLY ALPHA_DIFF_EXPERIMENTAL -> they
    stayed LOCKED. Accepting either here is the coherent unification. (The A/B RUN-gate -- phase4_ab_harness.
    check_run_gate -- intentionally accepts ONLY HARDENED: an A/B is interpretable only on hardened signals.)

    Per sp 22nd-pass T03:47Z carry-over (codex 03:31Z secondary): use _env_truthy
    to parse the env values so PHASE4_DIFFICULTY_HARDENED=0 (or =false) CLOSES
    the gate rather than opening it via raw-string truthiness.
    """
    return _env_truthy("ALPHA_DIFF_EXPERIMENTAL") or _env_truthy("PHASE4_DIFFICULTY_HARDENED")


class HardBucketEarlyStop:
    """axis-C Phase 4 PR 3 (lead lane): early-stop on HARD-bucket metric plateau, independent of any global stop.

    A difficulty-curriculum run (alpha_diff>0) can keep improving GLOBAL loss/accuracy while STALLING on the
    hardest samples -- a global early-stop wouldn't catch that, so the curriculum's whole point (lift the hard
    tail) goes unmeasured. This watches a per-epoch HARD-bucket metric where HIGHER = BETTER (e.g. hard-bucket
    accuracy; feed NEGATED loss if your signal is lower-is-better) and signals stop after `patience` epochs with
    no improvement beyond `min_delta`. Pure + injectable (the metric source is the caller's) so it is unit-
    testable without training, mirroring the PR 2 harness pattern.
    """

    def __init__(self, patience: int = 3, min_delta: float = 0.0):
        if patience < 1:
            raise ValueError("patience must be >= 1")
        self.patience = patience
        self.min_delta = min_delta
        self.best = None
        self.epochs_without_improvement = 0

    def update(self, hard_metric: float) -> bool:
        """Feed this epoch's hard-bucket metric (HIGHER = BETTER). Returns True if training should STOP now."""
        if self.best is None or hard_metric > self.best + self.min_delta:
            self.best = hard_metric
            self.epochs_without_improvement = 0
        else:
            self.epochs_without_improvement += 1
        return self.epochs_without_improvement >= self.patience


class SFTGOLoss(torch_nn.Module):
    """Supervised fine-tuning with group optimization and Doxastele (belief) weighting."""

    def __init__(
        self,
        alpha: float = 0.5,
        num_groups: int = 4,
        ignore_index: int = IGNORE_INDEX,
        doxastele_alpha: float = 0.3,
        alpha_diff: float = 0.0,
        sync_metrics: bool = True,
    ):
        super().__init__()
        # sp Pass E #3 + codex residual: both are [0,1] belief/group blend weights ((1-w)*a + w*b); a
        # NaN/inf/out-of-range/bool/non-numeric value silently corrupts the loss mix. Shared validator rejects
        # all of those with a clean ValueError (also closes alpha's pre-existing bool/non-numeric looseness).
        _validate_unit_interval("alpha", alpha)
        _validate_unit_interval("doxastele_alpha", doxastele_alpha)
        # axis-C (iter-3): weight on the worst-DIFFICULTY-group DRO term. 0.0 (default) = no-op, loss
        # byte-identical to pre-axis-C. Non-negative (a separate additive emphasis, not a [0,1] blend).
        _validate_alpha_diff(alpha_diff)  # codex MED-1: finite + non-negative + non-bool (was only `< 0.0`,
        #                                   which NaN/inf silently pass) -- defense-in-depth at the loss layer.
        self.alpha = alpha
        self.alpha_diff = alpha_diff
        self.doxastele_alpha = doxastele_alpha
        self.sync_metrics = sync_metrics
        if isinstance(num_groups, bool) or not isinstance(num_groups, int) or num_groups < 1:
            # codex: num_groups drives range(num_groups) + make_token_groups. <1 silently disables the group-
            # optimization term; bool/float -> raw TypeError in range(). Validate a positive int at construction.
            raise ValueError(f"num_groups must be a positive int, got {num_groups!r}")
        self.num_groups = num_groups
        self.ignore_index = ignore_index

    def forward(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        token_importance: Optional[torch.Tensor] = None,
        group_ids: Optional[torch.Tensor] = None,
        doxastele_mask: Optional[torch.Tensor] = None,
        group_importance: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        token_losses = cross_entropy_per_token(logits, labels, ignore_index=self.ignore_index)
        return self.from_token_losses(
            token_losses, labels, attention_mask=attention_mask,
            token_importance=token_importance, group_ids=group_ids,
            doxastele_mask=doxastele_mask, group_importance=group_importance)

    def from_token_losses(
        self,
        token_losses: torch.Tensor,
        labels: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        token_importance: Optional[torch.Tensor] = None,
        group_ids: Optional[torch.Tensor] = None,
        doxastele_mask: Optional[torch.Tensor] = None,
        group_importance: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Reduce unreduced CE for one complete objective window, preserving autograd.

        Callers supply causally aligned losses from ``cross_entropy_per_token``
        with this criterion's ignore index. Group assignment and worst-group
        selection span this entire input, not individual microbatches. This
        permits detached token-loss replay without retaining full logits; it
        does not manage accumulation, model RNG or optimizer updates.
        """
        if not token_losses.is_floating_point() or token_losses.shape != labels.shape:
            raise ValueError("token_losses must be floating point and match labels shape")
        effective_mask = labels.ne(self.ignore_index)
        if attention_mask is not None:
            effective_mask = effective_mask & attention_mask.bool()
        standard_ce = masked_mean(token_losses, effective_mask)

        # Doxastele (Belief) Weighting: Force higher loss on core architectural truths
        if doxastele_mask is not None:
            dox_active = effective_mask & doxastele_mask.bool()
            dox_loss = masked_mean(token_losses, dox_active)
            dox_blend = (1.0 - self.doxastele_alpha) * standard_ce + self.doxastele_alpha * dox_loss
            dox_count = dox_active.to(token_losses.dtype).sum()
            standard_ce = torch.where(dox_count > 0, dox_blend, standard_ce)
        if group_ids is None:
            group_ids = make_token_groups(token_importance, self.num_groups, effective_mask)
        if group_ids.shape != labels.shape:
            raise ValueError("group_ids must match labels shape")

        valid_group_ids = group_ids.clamp(0, self.num_groups - 1)
        group_selector = F.one_hot(valid_group_ids, num_classes=self.num_groups).to(token_losses.dtype)
        group_selector = group_selector * effective_mask.unsqueeze(-1).to(token_losses.dtype)
        reduce_dims = tuple(range(token_losses.dim()))
        group_counts = group_selector.sum(dim=reduce_dims)
        group_sums = (token_losses.unsqueeze(-1) * group_selector).sum(dim=reduce_dims)
        group_losses = group_sums / group_counts.clamp_min(1e-8)
        active_groups = group_counts > 0
        selectable_losses = torch.where(
            active_groups, group_losses, torch.full_like(group_losses, -float("inf")))
        worst_pos = torch.argmax(selectable_losses)
        worst_selector = F.one_hot(worst_pos, num_classes=self.num_groups).to(group_losses.dtype)
        worst_group_loss = (group_losses * worst_selector).sum()
        if self.sync_metrics:
            active_group_count = int(active_groups.sum().item())
            worst_group_id = int(worst_pos.item()) if active_group_count else -1
            num_active_groups: Optional[int] = active_group_count
        else:
            worst_group_id = None
            num_active_groups = None

        loss = (1.0 - self.alpha) * standard_ce + self.alpha * worst_group_loss

        # Axis-C (iter-3): worst-DIFFICULTY-group DRO -- a SECOND, orthogonal DRO axis over SAMPLES
        # (per-sample difficulty) rather than positions. SEPARATE additive term per the I-7-revised spec
        # (a joint difficulty x position product would optimize worst-of-worst = outlier-chasing).
        # alpha_diff=0 (default) skips this entirely -> loss byte-identical to pre-axis-C.
        worst_difficulty_group_loss = None
        worst_difficulty_group_id = -1
        if self.alpha_diff > 0.0 and group_importance is not None:
            # sp Pass E #4 + codex domain/shape residual: enforce the full per-sample difficulty contract at the
            # loss boundary (the _coerce_difficulty load coercion guarantees finite [0,1] on the normal path,
            # but a direct/raw-value caller could bypass it). NON-FINITE -> NaN through make_difficulty_groups +
            # the DRO mean (corruption). OUT-OF-RANGE [0,1] -> silently re-buckets the batch (min-max scaling
            # distorts, not corrupts). WRONG SHAPE -> raw IndexError downstream. Fail LOUD with a boundary error.
            if group_importance.dim() != 1 or group_importance.shape[0] != token_losses.shape[0]:
                raise ValueError(f"SFTGOLoss: group_importance must be a 1-D per-sample difficulty tensor of "
                                 f"shape [batch={token_losses.shape[0]}], got {tuple(group_importance.shape)}.")
            if not group_importance.is_floating_point():
                # codex residual: a torch.bool tensor passes finite + [0,1] (True/False compare as 1/0), and an
                # int tensor likewise -- both violate the float [0,1] scalar contract that _coerce_difficulty
                # enforces on the load path. Require a floating dtype so the non-bool discipline holds here too.
                raise ValueError(f"SFTGOLoss: group_importance must be a floating-point difficulty tensor, got "
                                 f"dtype {group_importance.dtype} (bool/int violate the [0,1] scalar contract).")
            if group_importance.device.type == "cpu":
                if (not torch.isfinite(group_importance).all()
                        or bool((group_importance < 0.0).any()) or bool((group_importance > 1.0).any())):
                    raise ValueError("SFTGOLoss: group_importance (per-sample difficulty) must be finite in [0,1] "
                                     "(coerced at load via _coerce_difficulty); got non-finite/out-of-range values.")
            mask_f = effective_mask.to(token_losses.dtype)
            counts = mask_f.sum(dim=1).clamp_min(1.0)
            per_sample_loss = (token_losses * mask_f).sum(dim=1) / counts  # [batch] mean over valid tokens
            diff_groups = make_difficulty_groups(group_importance, self.num_groups)
            diff_selector = F.one_hot(
                diff_groups.clamp(0, self.num_groups - 1),
                num_classes=self.num_groups).to(per_sample_loss.dtype)
            diff_counts = diff_selector.sum(dim=0)
            diff_sums = (per_sample_loss.unsqueeze(-1) * diff_selector).sum(dim=0)
            diff_losses = diff_sums / diff_counts.clamp_min(1e-8)
            diff_active = diff_counts > 0
            diff_selectable = torch.where(
                diff_active, diff_losses, torch.full_like(diff_losses, -float("inf")))
            d_worst_pos = torch.argmax(diff_selectable)
            d_worst_selector = F.one_hot(
                d_worst_pos, num_classes=self.num_groups).to(diff_losses.dtype)
            worst_difficulty_group_loss = (diff_losses * d_worst_selector).sum()
            loss = loss + self.alpha_diff * worst_difficulty_group_loss
            if self.sync_metrics:
                active_diff_count = int(diff_active.sum().item())
                worst_difficulty_group_id = int(d_worst_pos.item()) if active_diff_count else -1
            else:
                worst_difficulty_group_id = None

        metrics = {
            "standard_ce": standard_ce.detach(),
            "worst_group_loss": worst_group_loss.detach(),
            "worst_group_id": worst_group_id,
            "num_active_groups": num_active_groups,
            # Device-resident telemetry lets long accelerator runs aggregate
            # group occupancy, raw CE, and worst-group wins until the existing
            # epoch-end synchronization.  Keep the legacy scalar fields above
            # disabled under sync_metrics=False so this adds no per-batch
            # device/host sync.
            "group_counts": group_counts.detach(),
            "group_loss_sums": group_sums.detach(),
            "worst_group_selector": worst_selector.detach(),
            "worst_difficulty_group_loss": (
                worst_difficulty_group_loss.detach() if worst_difficulty_group_loss is not None else None),
            "worst_difficulty_group_id": worst_difficulty_group_id,
        }
        return loss, metrics


class DPOLoss(torch_nn.Module):
    """Direct Preference Optimization over chosen/rejected sequence log-probs."""

    def __init__(self, beta: float = 0.1, label_smoothing: float = 0.0):
        super().__init__()
        # codex 10-pass: reject non-finite/bool hyperparameters (NaN/inf beta corrupts the DPO sigmoid), like
        # the GRPOLoss matrix. (label_smoothing's range check already rejects NaN/inf.)
        if isinstance(beta, bool) or not isinstance(beta, (int, float)) or not math.isfinite(beta) or beta <= 0:
            raise ValueError(f"DPOLoss: beta must be a finite positive number, got {beta!r}")
        # codex: reject bool/non-numeric explicitly (the range check alone let False through as 0.0); the
        # `0.0 <= x < 0.5` comparison already rejects NaN/inf.
        if isinstance(label_smoothing, bool) or not isinstance(label_smoothing, (int, float)) \
                or not 0.0 <= label_smoothing < 0.5:
            raise ValueError(f"DPOLoss: label_smoothing must be a non-bool number in [0, 0.5), got {label_smoothing!r}")
        self.beta = beta
        self.label_smoothing = label_smoothing

    def forward(
        self,
        policy_chosen_logps: torch.Tensor,
        policy_rejected_logps: torch.Tensor,
        reference_chosen_logps: torch.Tensor,
        reference_rejected_logps: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        pi_logratios = policy_chosen_logps - policy_rejected_logps
        ref_logratios = reference_chosen_logps - reference_rejected_logps
        logits = pi_logratios - ref_logratios
        positive_loss = -F.logsigmoid(self.beta * logits)
        negative_loss = -F.logsigmoid(-self.beta * logits)
        loss = ((1.0 - self.label_smoothing) * positive_loss + self.label_smoothing * negative_loss).mean()
        chosen_reward = self.beta * (policy_chosen_logps - reference_chosen_logps).detach()
        rejected_reward = self.beta * (policy_rejected_logps - reference_rejected_logps).detach()
        metrics = {
            "reward_margin": (chosen_reward - rejected_reward).mean(),
            "chosen_reward": chosen_reward.mean(),
            "rejected_reward": rejected_reward.mean(),
            "preference_accuracy": logits.gt(0).float().mean(),
            "dpo_logits": logits.detach().mean(),
        }
        return loss, metrics


class ORPOLoss(torch_nn.Module):
    """Odds Ratio Preference Optimization without a frozen reference model.

    Inputs MUST be causally pre-shifted by the caller: pass `logits[:, :-1, :]` with
    `labels[:, 1:]` (see `synthetic_sft_refinement_phase`). The pre-shift contract is now
    enforced (Pass-30): a logits/labels pair whose time dimensions disagree -- the common
    "forgot to trim one side" mistake -- is rejected up front instead of silently training
    on misaligned (predict-self) targets."""

    def __init__(self, lambda_or: float = 0.1, eps: float = 1e-6, ignore_index: int = IGNORE_INDEX):
        super().__init__()
        # codex 10-pass: reject non-finite/bool hyperparameters (like the GRPOLoss matrix). lambda_or weights the
        # odds-ratio term; eps is the log-odds floor (eps<=0 -> div/log blowup).
        if isinstance(lambda_or, bool) or not isinstance(lambda_or, (int, float)) or not math.isfinite(lambda_or) or lambda_or < 0:
            raise ValueError(f"ORPOLoss: lambda_or must be a finite non-negative number, got {lambda_or!r}")
        # codex MED-LOW: eps is the probability clamp floor -- _log_odds does clamp(eps, 1.0 - eps), so eps >= 0.5
        # makes min >= max (degenerate clamp) -> NaN loss. Bound to the open (0, 0.5) clamp-domain invariant.
        if isinstance(eps, bool) or not isinstance(eps, (int, float)) or not math.isfinite(eps) or not (0.0 < eps < 0.5):
            raise ValueError(f"ORPOLoss: eps must be a finite number in (0, 0.5), got {eps!r}")
        self.lambda_or = lambda_or
        self.eps = eps
        self.ignore_index = ignore_index

    def _log_odds(self, avg_logps: torch.Tensor) -> torch.Tensor:
        probs = avg_logps.exp().clamp(self.eps, 1.0 - self.eps)
        return torch.log(probs) - torch.log1p(-probs)

    def forward(
        self,
        chosen_logits: torch.Tensor,
        chosen_labels: torch.Tensor,
        rejected_logits: torch.Tensor,
        rejected_labels: torch.Tensor,
        chosen_mask: Optional[torch.Tensor] = None,
        rejected_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        # Pass-30 MED-1: enforce the documented PRE-SHIFTED contract before any math.
        # cross_entropy_per_token would eventually raise on a mismatch, but only with a
        # generic message; surfacing the contract here turns a silent predict-self
        # training bug into an explicit, actionable error.
        if chosen_logits.shape[1] != chosen_labels.shape[1]:
            raise ValueError(
                "ORPOLoss requires PRE-SHIFTED inputs: logits[:, :-1, :] with labels[:, 1:]"
            )
        chosen_token_losses = cross_entropy_per_token(chosen_logits, chosen_labels, self.ignore_index)
        chosen_effective_mask = chosen_labels.ne(self.ignore_index)
        if chosen_mask is not None:
            chosen_effective_mask = chosen_effective_mask & chosen_mask.bool()
        sft_loss = masked_mean(chosen_token_losses, chosen_effective_mask)

        chosen_avg_logps = sequence_logprobs(
            chosen_logits,
            chosen_labels,
            chosen_mask,
            average=True,
            ignore_index=self.ignore_index,
        )
        rejected_avg_logps = sequence_logprobs(
            rejected_logits,
            rejected_labels,
            rejected_mask,
            average=True,
            ignore_index=self.ignore_index,
        )
        log_odds_ratio = self._log_odds(chosen_avg_logps) - self._log_odds(rejected_avg_logps)
        or_loss = -F.logsigmoid(log_odds_ratio).mean()
        loss = sft_loss + self.lambda_or * or_loss
        metrics = {
            "sft_loss": sft_loss.detach(),
            "or_loss": or_loss.detach(),
            "odds_ratio_margin": log_odds_ratio.detach().mean(),
            "orpo_accuracy": log_odds_ratio.gt(0).float().mean(),
        }
        return loss, metrics


class GRPOLoss(torch_nn.Module):
    """Group Relative Policy Optimization with optional reference KL penalty."""

    def __init__(self, epsilon: float = 0.2, beta: float = 0.0, eps: float = 1e-8):
        super().__init__()
        # codex MED: epsilon (clip range) + beta (KL coef) were under-validated -- `epsilon <= 0` let NaN/inf/bool
        # through, and beta had no check. NaN/inf here corrupts the clipped surrogate / KL term.
        if isinstance(epsilon, bool) or not isinstance(epsilon, (int, float)) or not math.isfinite(epsilon) or epsilon <= 0:
            raise ValueError(f"GRPOLoss: epsilon must be a finite positive number, got {epsilon!r}")
        if isinstance(beta, bool) or not isinstance(beta, (int, float)) or not math.isfinite(beta) or beta < 0:
            raise ValueError(f"GRPOLoss: beta must be a finite non-negative number, got {beta!r}")
        if isinstance(eps, bool) or not isinstance(eps, (int, float)) or not math.isfinite(eps) or eps <= 0:
            # codex MED: eps is the group_std FLOOR (clamp_min) preventing div-by-zero in advantage
            # normalization. eps<=0 lets a degenerate group_std=0 -> NaN/inf advantages; NaN eps -> NaN. Require
            # finite positive.
            raise ValueError(f"GRPOLoss: eps must be a finite positive number, got {eps!r}")
        self.epsilon = epsilon
        self.beta = beta
        self.eps = eps

    def forward(
        self,
        logprobs: torch.Tensor,
        old_logprobs: torch.Tensor,
        rewards: torch.Tensor,
        action_mask: Optional[torch.Tensor] = None,
        ref_logprobs: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if logprobs.shape != old_logprobs.shape:
            raise ValueError("logprobs and old_logprobs must have identical shapes")
        logprobs_work = logprobs
        # old/ref policy logprobs are a frozen baseline: detach so the PPO ratio and the
        # KL penalty never leak gradient back into them even if a caller forgets no_grad.
        old_logprobs_work = old_logprobs.detach()
        ref_logprobs_work = ref_logprobs.detach() if ref_logprobs is not None else None
        mask_work = action_mask

        if logprobs_work.dim() == 1:
            logprobs_work = logprobs_work.unsqueeze(0)
            old_logprobs_work = old_logprobs_work.unsqueeze(0)
            if ref_logprobs_work is not None:
                ref_logprobs_work = ref_logprobs_work.unsqueeze(0)
        elif logprobs_work.dim() == 2 and rewards.dim() == 1 and rewards.numel() == logprobs_work.size(0):
            logprobs_work = logprobs_work.unsqueeze(0)
            old_logprobs_work = old_logprobs_work.unsqueeze(0)
            if ref_logprobs_work is not None:
                ref_logprobs_work = ref_logprobs_work.unsqueeze(0)
            if mask_work is not None:
                mask_work = mask_work.unsqueeze(0)

        if rewards.dim() == 1:
            rewards_work = rewards.unsqueeze(0)
        else:
            rewards_work = rewards
        if rewards_work.dim() != 2:
            raise ValueError("rewards must have shape [group], [batch, group], or compatible")

        if not torch.isfinite(rewards_work).all():
            # codex MED-HIGH: a non-finite reward (NaN/inf from a misbehaving reward fn) -> NaN group_mean/std ->
            # NaN advantages -> a corrupt/NaN gradient through the whole policy. Reject before normalization.
            raise ValueError("GRPOLoss: rewards contain non-finite values (NaN/inf); cannot normalize advantages")
        group_mean = rewards_work.mean(dim=1, keepdim=True)
        group_std = rewards_work.std(dim=1, keepdim=True, unbiased=False).clamp_min(self.eps)
        advantages = (rewards_work - group_mean) / group_std
        if logprobs_work.dim() == 3:
            advantages = advantages.unsqueeze(-1)
        if advantages.shape[:2] != logprobs_work.shape[:2]:
            raise ValueError("reward groups must match the first two logprob dimensions")

        # Clamp the log-ratio before exp: an early-training logprob gap can be large, and
        # exp() of it overflows to +inf -> inf*advantage -> NaN loss. exp(+-20) stays finite
        # and well outside the [1-eps, 1+eps] clip window, so clamping changes nothing in the
        # normal regime while making the catastrophic case impossible.
        ratio = torch.exp((logprobs_work - old_logprobs_work).clamp(-20.0, 20.0))
        unclipped = ratio * advantages
        clipped = torch.clamp(ratio, 1.0 - self.epsilon, 1.0 + self.epsilon) * advantages
        objective = torch.minimum(unclipped, clipped)
        clip_fraction = (unclipped.ne(clipped)).float()

        if ref_logprobs_work is not None:
            if ref_logprobs_work.shape != logprobs_work.shape:
                raise ValueError("ref_logprobs must match logprobs shape")
            # Same overflow guard on the KL penalty's exp(delta).
            delta = (ref_logprobs_work - logprobs_work).clamp(-20.0, 20.0)
            kl = torch.exp(delta) - delta - 1.0
            objective = objective - self.beta * kl
        else:
            kl = old_logprobs_work - logprobs_work

        loss = -masked_mean(objective, mask_work)
        metrics = {
            "advantage_mean": advantages.detach().mean(),
            "advantage_std": advantages.detach().std(unbiased=False),
            "clip_fraction": masked_mean(clip_fraction, mask_work).detach(),
            "approx_kl": masked_mean(kl, mask_work).detach(),
            "reward_mean": rewards_work.detach().mean(),
        }
        return loss, metrics


class DualClipPPOLoss(torch_nn.Module):
    """Dual-Clip PPO where the extra floor applies only to negative advantages."""

    def __init__(self, epsilon: float = 0.2, c: float = 3.0):
        super().__init__()
        # codex 10-pass: reject non-finite/bool hyperparameters (like the GRPOLoss matrix). epsilon is the clip
        # range; c is the dual-clip ceiling (must be strictly > 1).
        if isinstance(epsilon, bool) or not isinstance(epsilon, (int, float)) or not math.isfinite(epsilon) or epsilon <= 0:
            raise ValueError(f"DualClipPPOLoss: epsilon must be a finite positive number, got {epsilon!r}")
        if isinstance(c, bool) or not isinstance(c, (int, float)) or not math.isfinite(c) or c <= 1.0:
            raise ValueError(f"DualClipPPOLoss: c must be a finite number strictly greater than 1, got {c!r}")
        self.epsilon = epsilon
        self.c = c

    def forward(
        self,
        logprobs: torch.Tensor,
        old_logprobs: torch.Tensor,
        advantages: torch.Tensor,
        action_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if logprobs.shape != old_logprobs.shape:
            raise ValueError("logprobs and old_logprobs must have identical shapes")
        while advantages.dim() < logprobs.dim():
            advantages = advantages.unsqueeze(-1)
        # Clamp the log-ratio before exp (see GRPOLoss): avoids inf/NaN from a large gap.
        ratio = torch.exp((logprobs - old_logprobs).clamp(-20.0, 20.0))
        unclipped = ratio * advantages
        clipped = torch.clamp(ratio, 1.0 - self.epsilon, 1.0 + self.epsilon) * advantages
        standard = torch.minimum(unclipped, clipped)
        dual = torch.maximum(standard, self.c * advantages)
        surrogate = torch.where(advantages < 0, dual, standard)
        loss = -masked_mean(surrogate, action_mask)
        metrics = {
            "clip_fraction": masked_mean(unclipped.ne(clipped).float(), action_mask).detach(),
            "dual_clip_fraction": masked_mean(((advantages < 0) & dual.ne(standard)).float(), action_mask).detach(),
            "ratio_mean": masked_mean(ratio, action_mask).detach(),
        }
        return loss, metrics


def tiled_scaled_dot_product_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_size: int = 128,
    causal: bool = False,
    mask: Optional[torch.Tensor] = None,
    use_torch_sdp: bool = False,
) -> torch.Tensor:
    """Exact FlashAttention-style tiled online softmax reference in PyTorch."""

    if q.dim() != 4 or k.dim() != 4 or v.dim() != 4:
        raise ValueError("q, k, and v must have shape [batch, heads, tokens, dim]")
    if k.shape[:-1] != v.shape[:-1]:
        raise ValueError("k and v must share [batch, heads, tokens]")
    if q.size(0) != k.size(0) or q.size(1) != k.size(1) or q.size(-1) != k.size(-1):
        raise ValueError("q and k must share batch, heads, and head_dim")
    if use_torch_sdp:
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal)
    if block_size <= 0:
        raise ValueError("block_size must be positive")

    batch, heads, query_len, head_dim = q.shape
    key_len = k.size(-2)
    value_dim = v.size(-1)
    scale = 1.0 / math.sqrt(head_dim)
    output = torch.empty(batch, heads, query_len, value_dim, device=q.device, dtype=q.dtype)

    for query_start in range(0, query_len, block_size):
        query_end = min(query_start + block_size, query_len)
        q_block = q[:, :, query_start:query_end, :]
        q_block_len = query_end - query_start
        row_max = torch.full(
            (batch, heads, q_block_len, 1),
            -float("inf"),
            device=q.device,
            dtype=q.dtype,
        )
        row_sum = torch.zeros(batch, heads, q_block_len, 1, device=q.device, dtype=q.dtype)
        accumulator = torch.zeros(batch, heads, q_block_len, value_dim, device=q.device, dtype=q.dtype)

        for key_start in range(0, key_len, block_size):
            key_end = min(key_start + block_size, key_len)
            k_block = k[:, :, key_start:key_end, :]
            v_block = v[:, :, key_start:key_end, :]
            scores = torch.matmul(q_block, k_block.transpose(-2, -1)) * scale

            if causal:
                query_positions = torch.arange(query_start, query_end, device=q.device).unsqueeze(-1)
                key_positions = torch.arange(key_start, key_end, device=q.device).unsqueeze(0)
                causal_mask = key_positions <= query_positions
                scores = scores.masked_fill(~causal_mask.view(1, 1, q_block_len, key_end - key_start), -float("inf"))

            if mask is not None:
                mask_work = mask.to(device=q.device)
                while mask_work.dim() < scores.dim():
                    mask_work = mask_work.unsqueeze(1)
                if mask_work.size(-2) == 1:
                    block_mask = mask_work[..., :, key_start:key_end]
                else:
                    block_mask = mask_work[..., query_start:query_end, key_start:key_end]
                if block_mask.dtype == torch.bool:
                    scores = scores.masked_fill(~block_mask, -float("inf"))
                else:
                    scores = scores + block_mask

            block_max = scores.max(dim=-1, keepdim=True).values
            new_row_max = torch.maximum(row_max, block_max)
            safe_new_row_max = torch.where(torch.isfinite(new_row_max), new_row_max, torch.zeros_like(new_row_max))
            safe_row_max = torch.where(torch.isfinite(row_max), row_max, safe_new_row_max)
            old_scale = torch.exp(safe_row_max - safe_new_row_max)
            old_scale = torch.where(torch.isfinite(row_max), old_scale, torch.zeros_like(old_scale))
            exp_scores = torch.exp(scores - safe_new_row_max)
            exp_scores = torch.where(torch.isfinite(scores), exp_scores, torch.zeros_like(exp_scores))

            accumulator = accumulator * old_scale + torch.matmul(exp_scores, v_block)
            row_sum = row_sum * old_scale + exp_scores.sum(dim=-1, keepdim=True)
            row_max = new_row_max

        output[:, :, query_start:query_end, :] = accumulator / row_sum.clamp_min(1e-20)

    return output


class MuonOptimizer(torch.optim.Optimizer):
    """Momentum optimizer with Newton-Schulz orthogonalized 2D updates."""

    def __init__(
        self,
        params: Iterable[torch.Tensor],
        lr: float = 0.02,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        weight_decay: float = 0.0,
    ):
        defaults = dict(
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            weight_decay=weight_decay,
        )
        super().__init__(params, defaults)

    @staticmethod
    def _newton_schulz_orthogonalize(update: torch.Tensor, steps: int = 5, eps: float = 1e-8) -> torch.Tensor:
        if update.dim() != 2:
            raise ValueError("Muon orthogonalization only supports 2D tensors")
        if update.norm() <= eps:
            return torch.zeros_like(update)
        transposed = update.size(0) > update.size(1)
        x = update.T if transposed else update
        x = x / (x.norm(p="fro") + eps)
        a, b, c = 3.4445, -4.7750, 2.0315
        for _ in range(steps):
            xx_t = x @ x.T
            x = a * x + (b * xx_t + c * (xx_t @ xx_t)) @ x
        return x.T if transposed else x

    def step(self, closure: Optional[Any] = None) -> Optional[torch.Tensor]:
        loss = closure() if closure is not None else None
        with torch.no_grad():
            for group in self.param_groups:
                lr = group["lr"]
                momentum = group["momentum"]
                for param in group["params"]:
                    if param.grad is None or param.dim() != 2:
                        continue
                    grad = param.grad
                    if group["weight_decay"]:
                        param.mul_(1.0 - lr * group["weight_decay"])
                    state = self.state[param]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(param)
                    buffer = state["momentum_buffer"]
                    buffer.mul_(momentum).add_(grad)
                    update = grad.add(buffer, alpha=momentum) if group["nesterov"] else buffer
                    update = self._newton_schulz_orthogonalize(update, steps=group["ns_steps"])
                    param.add_(update, alpha=-lr)
        return loss


class SOAPOptimizer(torch.optim.Optimizer):
    """Shampoo-style preconditioners with Adam moments in the rotated basis."""

    def __init__(
        self,
        params: Iterable[torch.Tensor],
        lr: float = 1e-4,
        betas: Tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        precondition_freq: int = 10,
        max_precondition_dim: int = 4096,
    ):
        if precondition_freq <= 0:
            raise ValueError("precondition_freq must be positive")
        defaults = dict(
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            precondition_freq=precondition_freq,
            max_precondition_dim=max_precondition_dim,
        )
        super().__init__(params, defaults)

    def _adamw_fallback(self, param: torch.Tensor, grad: torch.Tensor, state: Dict[str, Any], group: Dict[str, Any]) -> None:
        beta1, beta2 = group["betas"]
        if "adam_step" not in state:
            state["adam_step"] = 0
            state["adam_exp_avg"] = torch.zeros_like(param)
            state["adam_exp_avg_sq"] = torch.zeros_like(param)
        state["adam_step"] += 1
        exp_avg = state["adam_exp_avg"]
        exp_avg_sq = state["adam_exp_avg_sq"]
        exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
        exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
        bias_correction1 = 1.0 - beta1 ** state["adam_step"]
        bias_correction2 = 1.0 - beta2 ** state["adam_step"]
        update = (exp_avg / bias_correction1) / ((exp_avg_sq / bias_correction2).sqrt().add(group["eps"]))
        if group["weight_decay"]:
            param.mul_(1.0 - group["lr"] * group["weight_decay"])
        param.add_(update, alpha=-group["lr"])

    def _refresh_eigenbasis(self, state: Dict[str, Any], group: Dict[str, Any], device: torch.device, dtype: torch.dtype) -> None:
        left = state["left_preconditioner"].float()
        right = state["right_preconditioner"].float()
        left = left + group["eps"] * torch.eye(left.size(0), device=device)
        right = right + group["eps"] * torch.eye(right.size(0), device=device)
        # eigh can fail to converge on a degenerate preconditioner; fall back to the
        # identity basis (no rotation -> the step degrades to Adam) rather than aborting
        # the whole training step. Keep any previously-computed basis if one exists.
        try:
            _, q_left = torch.linalg.eigh(left)
            _, q_right = torch.linalg.eigh(right)
        except RuntimeError as exc:
            # Pass-31 MED-1: keep the fail-soft fallback, but make it observable. A silent
            # fallback hides a preconditioner that has stopped rotating (SOAP -> Adam) for
            # the whole run. Count every failure per param; warn once on the FIRST so the
            # operator is alerted without log spam.
            state["eigh_fail_count"] = state.get("eigh_fail_count", 0) + 1
            if not state.get("eigh_fail_warned", False):
                _LOG.warning(
                    "SOAPOptimizer._refresh_eigenbasis: eigh failed to converge (%s); "
                    "falling back to previous/identity basis (step degrades to Adam). "
                    "Further failures for this parameter are suppressed.",
                    exc,
                )
                state["eigh_fail_warned"] = True
            q_left = state.get("q_left", torch.eye(left.size(0), device=device, dtype=dtype))
            q_right = state.get("q_right", torch.eye(right.size(0), device=device, dtype=dtype))

        if "q_left" in state and "q_right" in state:
            q_left_old = state["q_left"].float()
            q_right_old = state["q_right"].float()
            q_left_new = q_left.float()
            q_right_new = q_right.float()
            # soap_exp_avg is the FIRST moment -- a matrix in rotated-gradient coordinates, so a change of
            # eigenbasis IS a valid similarity transform. Apply it.
            state["soap_exp_avg"] = (q_left_new.T @ (q_left_old @ state["soap_exp_avg"].float() @ q_right_old.T) @ q_right_new).to(dtype)
            # soap_exp_avg_sq is the ELEMENT-WISE second moment (per-coordinate variance accumulated via
            # addcmul_(rotated_grad, rotated_grad) below) -- NOT a matrix in rotated coords. A similarity
            # transform of an element-wise non-negative variance produces NEGATIVE entries (orthogonal @ nonneg
            # @ orthogonal is not element-wise non-negative), corrupting the second moment; the old clamp(min=0)
            # masked that into an eps-denominator -> OUTSIZED step right after each refresh (c-strict optimizer
            # audit MED-1). Keep it element-wise ACROSS the basis change (reference SOAP behavior): the transient
            # old-basis staleness re-adapts through the beta2 EMA and stays VALID (>= 0). Do NOT rotate it.

        state["q_left"] = q_left.to(dtype)
        state["q_right"] = q_right.to(dtype)

    def step(self, closure: Optional[Any] = None) -> Optional[torch.Tensor]:
        loss = closure() if closure is not None else None
        with torch.no_grad():
            for group in self.param_groups:
                beta1, beta2 = group["betas"]
                for param in group["params"]:
                    if param.grad is None:
                        continue
                    grad = param.grad
                    state = self.state[param]
                    is_preconditionable = (
                        param.dim() == 2
                        and max(param.shape) <= group["max_precondition_dim"]
                        and min(param.shape) > 0
                    )
                    if not is_preconditionable:
                        self._adamw_fallback(param, grad, state, group)
                        continue

                    if "soap_step" not in state:
                        rows, cols = param.shape
                        state["soap_step"] = 0
                        state["left_preconditioner"] = group["eps"] * torch.eye(rows, device=param.device, dtype=param.dtype)
                        state["right_preconditioner"] = group["eps"] * torch.eye(cols, device=param.device, dtype=param.dtype)
                        state["soap_exp_avg"] = torch.zeros_like(param)
                        state["soap_exp_avg_sq"] = torch.zeros_like(param)
                    state["soap_step"] += 1

                    left = state["left_preconditioner"]
                    right = state["right_preconditioner"]
                    left.mul_(beta2).add_(grad @ grad.T, alpha=1.0 - beta2)
                    right.mul_(beta2).add_(grad.T @ grad, alpha=1.0 - beta2)
                    if state["soap_step"] == 1 or state["soap_step"] % group["precondition_freq"] == 0:
                        self._refresh_eigenbasis(state, group, param.device, param.dtype)

                    q_left = state["q_left"]
                    q_right = state["q_right"]
                    rotated_grad = q_left.T @ grad @ q_right
                    exp_avg = state["soap_exp_avg"]
                    exp_avg_sq = state["soap_exp_avg_sq"]
                    exp_avg.mul_(beta1).add_(rotated_grad, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(rotated_grad, rotated_grad, value=1.0 - beta2)
                    bias_correction1 = 1.0 - beta1 ** state["soap_step"]
                    bias_correction2 = 1.0 - beta2 ** state["soap_step"]
                    # exp_avg_sq is now provably element-wise non-negative (squares accumulated in-basis, no
                    # similarity rotation), so the prior .clamp(min=0.0) -- which existed ONLY to mask the
                    # invalid-rotation negatives (MED-1) -- is removed; a re-introduced negative now surfaces.
                    rotated_update = (exp_avg / bias_correction1) / ((exp_avg_sq / bias_correction2).sqrt().add(group["eps"]))
                    update = q_left @ rotated_update @ q_right.T
                    if group["weight_decay"]:
                        param.mul_(1.0 - group["lr"] * group["weight_decay"])
                    param.add_(update, alpha=-group["lr"])
        return loss


def _extract_number(text: str) -> Optional[float]:
    matches = re.findall(r"[-+]?(?:\d*\.\d+|\d+)", text)
    if not matches:
        return None
    return float(matches[-1])


def _extract_expected_answer(prompt: str) -> Optional[str]:
    match = re.search(r"(?:expected|answer)\s*[:=]\s*([-+]?(?:\d*\.\d+|\d+))", prompt, flags=re.IGNORECASE)
    if match:
        return match.group(1)
    arithmetic = re.search(r"([-+]?\d+(?:\.\d+)?)\s*([+\-*/])\s*([-+]?\d+(?:\.\d+)?)", prompt)
    if arithmetic:
        left = float(arithmetic.group(1))
        op = arithmetic.group(2)
        right = float(arithmetic.group(3))
        if op == "+":
            return str(left + right)
        if op == "-":
            return str(left - right)
        if op == "*":
            return str(left * right)
        if op == "/" and right != 0:
            return str(left / right)
    return None


def verifiable_math_reward(prompt: str, response: str, expected: Optional[str] = None) -> float:
    expected_value = _extract_number(expected) if expected is not None else _extract_number(_extract_expected_answer(prompt) or "")
    response_value = _extract_number(response)
    if expected_value is None:
        return 0.25 if response_value is not None else 0.0
    if response_value is None:
        return 0.0
    if abs(response_value - expected_value) <= 1e-6:
        return 1.0
    return 0.2 if math.isfinite(response_value) else 0.0


class PairwiseJudge:
    def score(self, prompt: str, candidates: List[str]) -> JudgeResult:
        raise NotImplementedError


class LengthBiasGuard:
    def penalty(self, candidate: str, median_length: float) -> float:
        length = len(candidate.split())
        if length <= median_length * 1.5 + 3:
            return 0.0
        return min(0.2, 0.01 * (length - median_length))


class HeuristicMathJudge(PairwiseJudge):
    def __init__(self) -> None:
        self.length_guard = LengthBiasGuard()

    def score(self, prompt: str, candidates: List[str]) -> JudgeResult:
        if len(candidates) < 2:
            raise ValueError("at least two candidates are required for pairwise judging")
        lengths = sorted(len(candidate.split()) for candidate in candidates)
        median_length = float(lengths[len(lengths) // 2])
        scores = []
        for candidate in candidates:
            score = verifiable_math_reward(prompt, candidate)
            score -= self.length_guard.penalty(candidate, median_length)
            if "therefore" in candidate.lower() or "answer" in candidate.lower():
                score += 0.05
            scores.append(float(max(0.0, min(1.0, score))))
        chosen_index = int(max(range(len(scores)), key=scores.__getitem__))
        rejected_index = int(min(range(len(scores)), key=scores.__getitem__))
        reason = "heuristic verifier selected highest and lowest scoring candidates"
        return JudgeResult(chosen_index, rejected_index, scores, reason)


def rejection_sample_pair(
    prompt: str,
    candidates: List[str],
    judge: PairwiseJudge,
    allow_ties: bool = False,
    min_gap: float = 0.1,
    min_chosen_score: float = 0.8,
) -> Optional[Dict[str, Any]]:
    """Return a preference pair only when the judge signal is strong enough.

    The heuristic math judge can assign small surface-form bonuses to otherwise
    wrong answers. DPO/ORPO pairs need a correctness-grade winner, not just a
    tiny wording margin, so low-confidence groups are skipped.
    """
    result = judge.score(prompt, candidates)
    chosen_score = result.scores[result.chosen_index]
    rejected_score = result.scores[result.rejected_index]
    score_gap = chosen_score - rejected_score
    if chosen_score < min_chosen_score:
        return None
    if not allow_ties and score_gap + 1e-12 < min_gap:
        return None
    return {
        "prompt": prompt,
        "chosen": candidates[result.chosen_index],
        "rejected": candidates[result.rejected_index],
        "scores": result.scores,
        "score_gap": score_gap,
        "reason": result.reason,
    }


class _RMSNorm(torch_nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = torch_nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return norm * self.weight


@lru_cache(maxsize=64)
def _cached_rope_cache(
    seq_len: int,
    head_dim: int,
    theta: float,
    device_type: str,
    device_index: Optional[int],
    dtype,
):
    # Values outlive the caller through the LRU and are reused by both training
    # and inference.  Normalize only on a cache miss so inference cannot poison
    # later autograd forwards, without adding mode-context overhead to hits.
    with torch.inference_mode(False), torch.no_grad():
        device = torch.device(
            device_type if device_index is None else f"{device_type}:{device_index}"
        )
        inv_freq = 1.0 / (
            theta ** (
                torch.arange(0, head_dim, 2, device=device).float() / head_dim
            )
        )
        pos = torch.arange(seq_len, device=device).float()
        freqs = torch.outer(pos, inv_freq)                   # (T, head_dim/2)
        return torch.cos(freqs).to(dtype), torch.sin(freqs).to(dtype)


def _rope_cache(seq_len: int, head_dim: int, theta: float, device, dtype):
    device = torch.device(device)
    device_index = device.index
    if device.type == "cuda" and device_index is None:
        cuda = getattr(torch, "cuda", None)
        if cuda is not None and cuda.is_available():
            device_index = cuda.current_device()
    return _cached_rope_cache(
        int(seq_len),
        int(head_dim),
        float(theta),
        device.type,
        device_index,
        dtype,
    )


_rope_cache.cache_clear = _cached_rope_cache.cache_clear  # type: ignore[attr-defined]


def _apply_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    offset: int = 0,
) -> torch.Tensor:
    # x: (B, H, T, D). Rotate-half RoPE using absolute positions offset..offset+T-1.
    T, D = x.shape[-2], x.shape[-1]
    cos = cos[offset:offset + T].view(1, 1, T, D // 2)
    sin = sin[offset:offset + T].view(1, 1, T, D // 2)
    x1, x2 = x[..., : D // 2], x[..., D // 2:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


class _LlamaAttention(torch_nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int):
        super().__init__()
        assert d_model % n_heads == 0
        assert n_heads % n_kv_heads == 0, "n_heads must be divisible by n_kv_heads"
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads
        self.q_proj = torch_nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.k_proj = torch_nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.v_proj = torch_nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.o_proj = torch_nn.Linear(n_heads * self.head_dim, d_model, bias=False)

    def forward(self, x, cos, sin, attention_mask=None):
        B, T, _ = x.shape

        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)
        if self.n_kv_heads != self.n_heads:                  # GQA: repeat KV heads
            rep = self.n_heads // self.n_kv_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        if attention_mask is not None:
            mask = attention_mask.view(B, 1, 1, T).bool()
            causal_mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device)).view(1, 1, T, T)
            full_mask = mask & causal_mask
            out = torch_nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=full_mask)
        else:
            out = torch_nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(B, T, -1)
        return self.o_proj(out)

    def forward_with_cache(
        self, x, cos, sin, past=None, cache_length: Optional[int] = None,
    ):
        B, T, _ = x.shape
        past_len = (
            0 if past is None
            else past[0].shape[-2] if cache_length is None
            else cache_length
        )
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q = _apply_rope(q, cos, sin, offset=past_len)
        k = _apply_rope(k, cos, sin, offset=past_len)
        if self.n_kv_heads != self.n_heads:
            rep = self.n_heads // self.n_kv_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)

        if past is None:
            out = torch_nn.functional.scaled_dot_product_attention(
                q, k, v, is_causal=True)
        else:
            if cache_length is None:
                k = torch.cat([past[0], k], dim=2)
                v = torch.cat([past[1], v], dim=2)
            else:
                # Generation reserves the full cache span once, then writes only
                # the newly decoded token.  This avoids copying the entire K/V
                # prefix in every layer on every token while keeping the public
                # append-style cache path unchanged for direct callers.
                end = past_len + T
                if end > past[0].shape[-2] or end > past[1].shape[-2]:
                    raise ValueError(
                        f"preallocated KV cache overflow: {past_len} + {T} "
                        f"> {min(past[0].shape[-2], past[1].shape[-2])}")
                past[0][:, :, past_len:end, :].copy_(k)
                past[1][:, :, past_len:end, :].copy_(v)
                k = past[0][:, :, :end, :]
                v = past[1][:, :, :end, :]
            # Cached multi-token continuations still need causality within the
            # new chunk.  The prior implementation omitted this mask and let an
            # earlier continuation token attend to later tokens in the chunk.
            if T == 1:
                out = torch_nn.functional.scaled_dot_product_attention(q, k, v)
            else:
                causal = torch.ones(
                    (T, past_len + T), dtype=torch.bool, device=x.device
                ).tril(diagonal=past_len)
                out = torch_nn.functional.scaled_dot_product_attention(
                    q, k, v, attn_mask=causal)
        out = out.transpose(1, 2).contiguous().view(B, T, -1)
        new_past = past if cache_length is not None else (k, v)
        return self.o_proj(out), new_past


class _SwiGLU(torch_nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.gate_proj = torch_nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = torch_nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = torch_nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x):
        return self.down_proj(torch_nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


class _MoEFFN(torch_nn.Module):
    """Top-k routed Mixture-of-Experts SwiGLU feed-forward (Mixtral/Switch-style).

    A linear router scores each token over ``num_experts``; the top ``top_k`` experts
    process the token and their outputs are combined, weighted by the router softmax
    re-normalized over the selected experts. A Switch-Transformer load-balancing
    auxiliary loss (``num_experts * sum_i f_i * P_i``) is stashed on ``self.aux_loss``
    each forward so the trainer can add it to the task loss; without it the router
    collapses onto a few experts.

    Each expert is a plain ``_SwiGLU``, so the per-expert tensors export 1:1 to the
    GGUF ``ffn_*_exps`` layout that arch=llama MoE (and the c-strict ``lc_ffn_moe``
    kernel) reads -- the portability guarantee is preserved.
    """

    def __init__(self, d_model: int, d_ff: int, num_experts: int, top_k: int = 2):
        super().__init__()
        if num_experts < 2:
            raise ValueError("MoE needs num_experts >= 2")
        self.d_model = d_model
        self.d_ff = d_ff
        self.num_experts = num_experts
        self.top_k = max(1, min(top_k, num_experts))
        self.gate = torch_nn.Linear(d_model, num_experts, bias=False)  # router (ffn_gate_inp)
        self.experts = torch_nn.ModuleList(
            [_SwiGLU(d_model, d_ff) for _ in range(num_experts)]
        )
        self.aux_loss = None  # (re)set every forward

    def forward(self, x, token_mask: Optional[torch.Tensor] = None):
        b, t, d = x.shape
        # A no-grad/reference forward must not leave an aux value that a later
        # policy step could accidentally consume. Reset before validation/work
        # so inference and failed calls clear the per-block scratch slot.
        self.aux_loss = None
        if token_mask is not None:
            if not isinstance(token_mask, torch.Tensor):
                raise TypeError(
                    "MoE token_mask must be a torch.Tensor or None, got "
                    f"{type(token_mask).__name__}")
            if token_mask.shape != x.shape[:2]:
                raise ValueError(
                    "MoE token_mask shape "
                    f"{tuple(token_mask.shape)} must match token shape "
                    f"{tuple(x.shape[:2])}")
            if token_mask.device != x.device:
                raise ValueError(
                    "MoE token_mask and hidden states must be on the same "
                    f"device, got {token_mask.device} and {x.device}")
        flat = x.reshape(-1, d)                                   # (N, d)
        router_logits = self.gate(flat)                          # (N, E)
        router_probs = torch_nn.functional.softmax(router_logits, dim=-1)
        topk_probs, topk_idx = torch.topk(router_probs, self.top_k, dim=-1)  # (N, k)
        topk_probs = topk_probs / (topk_probs.sum(dim=-1, keepdim=True) + 1e-9)

        expert_weights = torch.zeros_like(router_probs)           # (N, E)
        expert_weights.scatter_add_(dim=1, index=topk_idx, src=topk_probs)
        expert_outputs = torch.stack([expert(flat) for expert in self.experts], dim=1)  # (N, E, d)
        out = (expert_outputs * expert_weights.unsqueeze(-1)).sum(dim=1)

        if torch.is_grad_enabled():
            # Switch load-balance aux: E * sum_i f_i * P_i. f_i (token fraction
            # per expert) is discrete -> no grad; P_i (mean router prob) carries
            # the gradient that spreads mass toward balance. Padding tokens are
            # excluded from both means. The reduction avoids boolean indexing,
            # which would force an accelerator scalar synchronization.
            assign = torch_nn.functional.one_hot(
                topk_idx, self.num_experts).sum(dim=1).float()   # (N, E)
            if token_mask is None:
                f_i = assign.mean(dim=0)                         # (E,)
                p_i = router_probs.mean(dim=0)                   # (E,)
            else:
                active = token_mask.reshape(-1).bool()
                assign_weight = active.to(dtype=assign.dtype).unsqueeze(-1)
                prob_weight = active.to(dtype=router_probs.dtype).unsqueeze(-1)
                assign_count = assign_weight.sum().clamp_min(1.0)
                prob_count = prob_weight.sum().clamp_min(1.0)
                f_i = (assign * assign_weight).sum(dim=0) / assign_count
                p_i = (router_probs * prob_weight).sum(dim=0) / prob_count
            self.aux_loss = self.num_experts * torch.sum(
                f_i.detach() * p_i)
        return out.reshape(b, t, d)


class _MLAAttention(torch_nn.Module):
    """Multi-head Latent Attention (MLA) for High-Capacity context.
    
    Reduces KV cache footprint via latent compression, as used in DeepSeek-V3.
    """
    def __init__(self, d_model: int, n_heads: int, latent_dim: int = 32):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.latent_dim = latent_dim
        
        # Latent projection for KV
        self.kv_latent_proj = torch_nn.Linear(d_model, latent_dim, bias=False)
        self.kv_up_proj = torch_nn.Linear(latent_dim, n_heads * self.head_dim * 2, bias=False)
        
        # Standard Q projection
        self.q_proj = torch_nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.o_proj = torch_nn.Linear(n_heads * self.head_dim, d_model, bias=False)

    def forward(self, x, cos, sin, attention_mask=None):
        B, T, _ = x.shape
        
        # 1. Compress KV into latent space
        latent_kv = self.kv_latent_proj(x) # (B, T, latent_dim)
        
        # 2. Up-project to full KV heads
        full_kv = self.kv_up_proj(latent_kv) # (B, T, n_heads * head_dim * 2)
        k, v = full_kv.chunk(2, dim=-1)
        
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        
        # 3. Project Q
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        
        # 4. Apply RoPE to Q and K
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)
        
        # 5. Scaled Dot-Product Attention
        if attention_mask is not None:
            mask = attention_mask.view(B, 1, 1, T).bool()
            causal_mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device)).view(1, 1, T, T)
            full_mask = mask & causal_mask
            out = torch_nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=full_mask)
        else:
            out = torch_nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(B, T, -1)
        
        return self.o_proj(out)


class _LlamaBlock(torch_nn.Module):
    def __init__(self, d_model, n_heads, n_kv_heads, d_ff, use_mla: bool = False,
                 use_moe: bool = False, num_experts: int = 0, moe_top_k: int = 2):
        super().__init__()
        self.attn_norm = _RMSNorm(d_model)
        if use_mla:
            self.attn = _MLAAttention(d_model, n_heads)
        else:
            self.attn = _LlamaAttention(d_model, n_heads, n_kv_heads)
        self.ffn_norm = _RMSNorm(d_model)
        self.is_moe = bool(use_moe and num_experts >= 2)
        if self.is_moe:
            self.ffn = _MoEFFN(d_model, d_ff, num_experts, top_k=moe_top_k)
        else:
            self.ffn = _SwiGLU(d_model, d_ff)

    def forward(self, x, cos, sin, attention_mask=None, router_mask=None):
        x = x + self.attn(self.attn_norm(x), cos, sin, attention_mask=attention_mask)
        normalized = self.ffn_norm(x)
        if self.is_moe:
            x = x + self.ffn(
                normalized,
                token_mask=(attention_mask if router_mask is None else router_mask),
            )
        else:
            x = x + self.ffn(normalized)
        return x

    def forward_with_cache(
        self, x, cos, sin, past=None, cache_length: Optional[int] = None,
    ):
        attn = cast(Any, self.attn)
        attn_out, new_past = attn.forward_with_cache(
            self.attn_norm(x), cos, sin, past=past,
            cache_length=cache_length)
        x = x + attn_out
        x = x + self.ffn(self.ffn_norm(x))
        return x, new_past


class TinyLanguageModel(torch_nn.Module):
    """Savant-Tier Decoder (MLA + RMSNorm + positional RoPE + SwiGLU).

    Utilizes Multi-head Latent Attention (MLA) for high-capacity reasoning."""

    def __init__(self, vocab_size: int = 128, d_model: int = 64, num_heads: int = 4,
                 n_layers: int = 2, n_kv_heads: int = 0, seq_len: int = 1152,
                 rope_theta: float = 10000.0, d_ff: int = 0, use_mla: bool = False,
                 use_moe: bool = False, num_experts: int = 0, moe_top_k: int = 2,
                 moe_aux_coef: float = 0.01, activation_checkpointing: bool = False):
        super().__init__()
        if not isinstance(activation_checkpointing, bool):
            raise ValueError("activation_checkpointing must be a boolean")
        if activation_checkpointing and (use_mla or use_moe):
            raise ValueError("activation_checkpointing supports dense Llama blocks only")
        if (isinstance(d_model, bool) or not isinstance(d_model, int)
                or d_model < 1 or isinstance(num_heads, bool)
                or not isinstance(num_heads, int) or num_heads < 1
                or d_model % num_heads != 0):
            raise ValueError(
                f"d_model={d_model!r} must be positive and divisible by "
                f"positive num_heads={num_heads!r}")
        if (d_model // num_heads) % 2 != 0:
            raise ValueError(
                f"attention head_dim={d_model // num_heads} must be even for RoPE")
        if (isinstance(rope_theta, bool)
                or not isinstance(rope_theta, (int, float))
                or not math.isfinite(float(rope_theta))
                or float(rope_theta) <= 0):
            raise ValueError("rope_theta must be a finite positive number")
        if (isinstance(moe_aux_coef, bool)
                or not isinstance(moe_aux_coef, (int, float))
                or not math.isfinite(float(moe_aux_coef))
                or float(moe_aux_coef) < 0):
            raise ValueError("moe_aux_coef must be a finite nonnegative number")
        if isinstance(n_kv_heads, bool):
            raise ValueError("n_kv_heads must be an integer, not boolean")
        if n_kv_heads in (None, 0):
            n_kv_heads = num_heads
        if isinstance(d_ff, bool):
            raise ValueError("d_ff must be an integer, not boolean")
        if d_ff in (None, 0):
            d_ff = 4 * d_model
        if (isinstance(n_kv_heads, bool) or not isinstance(n_kv_heads, int)
                or n_kv_heads < 1 or num_heads % n_kv_heads != 0):
            raise ValueError(
                f"num_heads={num_heads} must be divisible by positive "
                f"n_kv_heads={n_kv_heads!r}")
        if use_mla and n_kv_heads != num_heads:
            raise ValueError(
                "use_mla=True requires canonical n_kv_heads == num_heads")
        if isinstance(d_ff, bool) or not isinstance(d_ff, int) or d_ff < 1:
            raise ValueError(f"d_ff must be a positive integer, got {d_ff!r}")
        if use_moe:
            if (isinstance(num_experts, bool) or not isinstance(num_experts, int)
                    or num_experts < 2):
                raise ValueError("use_moe=True requires num_experts >= 2")
            if (isinstance(moe_top_k, bool) or not isinstance(moe_top_k, int)
                    or not 1 <= moe_top_k <= num_experts):
                raise ValueError(
                    "use_moe=True requires 1 <= moe_top_k <= num_experts")
        elif num_experts != 0:
            raise ValueError("use_moe=False requires num_experts == 0")
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.num_heads = num_heads
        self.n_kv_heads = n_kv_heads
        self.n_layers = n_layers
        self.seq_len = seq_len
        self.rope_theta = rope_theta
        self.d_ff = d_ff
        self.head_dim = d_model // num_heads
        # MoE config (off by default; like use_mla, must stay off for the default
        # arch=llama dense export unless deliberately enabled).
        self.use_moe = bool(use_moe)
        self.num_experts = num_experts if self.use_moe else 0
        self.moe_top_k = moe_top_k if self.use_moe else 0
        self.moe_aux_coef = moe_aux_coef
        self.activation_checkpointing = activation_checkpointing
        self.embed = torch_nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.blocks = torch_nn.ModuleList(
            [_LlamaBlock(d_model, num_heads, n_kv_heads, d_ff, use_mla=use_mla,
                         use_moe=use_moe, num_experts=num_experts, moe_top_k=moe_top_k)
             for _ in range(n_layers)]
        )
        self.norm = _RMSNorm(d_model)
        self.lm_head = torch_nn.Linear(d_model, vocab_size, bias=False)
        self._moe_aux_accum = None  # accumulates MoE aux across forwards until consumed

    def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # attention_mask IS load-bearing: it is forwarded into every block, where
        # _LlamaAttention combines it with the causal tril to suppress attention to
        # padding *key* positions (right-padded EOS/pad tokens). is_causal=True is
        # used only on the mask-less path (attention_mask is None); when a mask is
        # passed, SDPA takes the explicit-mask branch instead. Do not drop the
        # pass-through, or padding keys silently become attendable context and the
        # trained behavior changes. (Padding query positions are separately excluded
        # from the loss via IGNORE_INDEX labels.)
        if attention_mask is not None:
            if not isinstance(attention_mask, torch.Tensor):
                raise TypeError(
                    "attention_mask must be a torch.Tensor or None, got "
                    f"{type(attention_mask).__name__}")
            if attention_mask.shape != input_ids.shape:
                raise ValueError(
                    "attention_mask shape "
                    f"{tuple(attention_mask.shape)} must match input_ids shape "
                    f"{tuple(input_ids.shape)}")
            if attention_mask.device != input_ids.device:
                raise ValueError(
                    "attention_mask and input_ids must be on the same device, "
                    f"got {attention_mask.device} and {input_ids.device}")
        T = input_ids.shape[1]
        hidden = self.embed(input_ids)
        cos, sin = _rope_cache(T, self.head_dim, self.rope_theta, input_ids.device, hidden.dtype)
        # attention_mask is authoritative when supplied. Fast causal SFT paths
        # deliberately omit it to avoid materializing a full SDPA mask; their
        # canonical pad token is still unambiguous because this model fixes
        # embedding.padding_idx=0. Use that equivalent token mask for router
        # statistics without changing attention or logits.
        router_mask = attention_mask
        if self.use_moe and router_mask is None:
            router_mask = input_ids.ne(0)
        checkpoint = None
        if self.activation_checkpointing and self.training and torch.is_grad_enabled():
            from torch.utils.checkpoint import checkpoint
        for block in self.blocks:
            if checkpoint is not None:
                hidden = checkpoint(
                    block, hidden, cos, sin,
                    attention_mask=attention_mask, router_mask=router_mask,
                    use_reentrant=False, preserve_rng_state=True,
                )
            else:
                hidden = block(
                    hidden,
                    cos,
                    sin,
                    attention_mask=attention_mask,
                    router_mask=router_mask,
                )
        # Accumulate the MoE load-balance aux from this forward (training only -- it
        # needs grad and would otherwise leak from eval/generate into the next step).
        if self.use_moe and self.training and torch.is_grad_enabled():
            step_aux = torch.zeros((), device=hidden.device, dtype=hidden.dtype)
            for block_module in self.blocks:
                block = cast(Any, block_module)
                if block.is_moe and block.ffn.aux_loss is not None:
                    step_aux = step_aux + block.ffn.aux_loss
            self._moe_aux_accum = step_aux if self._moe_aux_accum is None \
                else self._moe_aux_accum + step_aux
        return self.lm_head(self.norm(hidden))

    def consume_moe_aux(self) -> "torch.Tensor":
        """Return ``moe_aux_coef * (accumulated MoE aux since last call)`` and reset.

        Returns a 0.0 scalar when MoE is off or nothing accumulated, so callers can
        unconditionally add it to the loss (the dense path is a no-op)."""
        if self._moe_aux_accum is None:
            # Derive the device from any parameter, not lm_head.weight: on the adapter-retrain
            # path lm_head is wrapped in a LoRALinear (which exposes .base.weight, not .weight),
            # so .lm_head.weight.device would AttributeError and crash synthetic_sft_refinement_phase.
            return torch.zeros((), device=next(self.parameters()).device)
        aux = self.moe_aux_coef * self._moe_aux_accum
        self._moe_aux_accum = None
        return aux

    def _supports_kv_cache(self) -> bool:
        return all(isinstance(block.attn, _LlamaAttention) for block in self.blocks)

    def _forward_with_kv_cache(
        self,
        input_ids: torch.Tensor,
        past_key_values=None,
        *,
        cache_length: Optional[int] = None,
    ):
        if torch.is_grad_enabled():
            raise RuntimeError("KV-cache forward is inference-only")
        T = input_ids.shape[1]
        if T <= 0:
            raise ValueError("KV-cache forward requires at least one token")
        if cache_length is not None:
            if (isinstance(cache_length, bool)
                    or not isinstance(cache_length, int)
                    or cache_length < 0):
                raise ValueError(
                    "cache_length must be a nonnegative integer, got "
                    f"{cache_length!r}")
            if past_key_values is None:
                raise ValueError("cache_length requires a preallocated KV cache")
            if len(past_key_values) != len(self.blocks):
                raise ValueError(
                    "preallocated KV cache layer count does not match model: "
                    f"{len(past_key_values)} != {len(self.blocks)}")
            for layer_index, (past_k, past_v) in enumerate(past_key_values):
                capacity = min(past_k.shape[-2], past_v.shape[-2])
                if cache_length > capacity:
                    raise ValueError(
                        f"cache_length {cache_length} exceeds layer "
                        f"{layer_index} capacity {capacity}")
        past_len = (
            0 if past_key_values is None
            else past_key_values[0][0].shape[-2]
            if cache_length is None
            else cache_length
        )
        if past_len + T > self.seq_len:
            raise ValueError(
                f"KV cache overflow: {past_len} + {T} > seq_len {self.seq_len}")
        hidden = self.embed(input_ids)
        # Cached decode advances one position at a time.  Keying the RoPE LRU
        # by every exact prefix length rebuilt a larger table on each token and
        # churned through the 64-entry cache.  Power-of-two spans reduce this to
        # logarithmically many tables without front-loading a potentially huge
        # full-context allocation for a prompt that emits EOS immediately.
        required_rope = past_len + T
        rope_span = min(
            self.seq_len,
            1 << (required_rope - 1).bit_length(),
        )
        cos, sin = _rope_cache(
            rope_span, self.head_dim, self.rope_theta,
            input_ids.device, hidden.dtype)
        new_past = []
        for idx, block in enumerate(self.blocks):
            past = None if past_key_values is None else past_key_values[idx]
            hidden, layer_past = cast(Any, block).forward_with_cache(
                hidden, cos, sin, past=past,
                cache_length=cache_length)
            new_past.append(layer_past)
        return self.lm_head(self.norm(hidden)), new_past

    def _preallocate_kv_cache(self, past_key_values, capacity: int):
        """Copy an append-style cache into fixed-capacity generation storage."""
        if (isinstance(capacity, bool) or not isinstance(capacity, int)
                or not 1 <= capacity <= self.seq_len):
            raise ValueError(
                f"KV cache capacity must be an integer in [1, {self.seq_len}], "
                f"got {capacity!r}")
        if not past_key_values:
            raise ValueError("cannot preallocate an empty KV cache")
        valid_length = past_key_values[0][0].shape[-2]
        if capacity < valid_length:
            raise ValueError(
                f"KV cache capacity {capacity} is below valid length "
                f"{valid_length}")
        preallocated = []
        for layer_index, (past_k, past_v) in enumerate(past_key_values):
            if (past_k.shape[-2] != valid_length
                    or past_v.shape[-2] != valid_length):
                raise ValueError(
                    f"KV cache layer {layer_index} valid lengths do not match")
            k_cache = past_k.new_empty(
                (*past_k.shape[:-2], capacity, past_k.shape[-1]))
            v_cache = past_v.new_empty(
                (*past_v.shape[:-2], capacity, past_v.shape[-1]))
            k_cache[:, :, :valid_length, :].copy_(past_k)
            v_cache[:, :, :valid_length, :].copy_(past_v)
            preallocated.append((k_cache, v_cache))
        return preallocated

    def _generate_full_context(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 64,
        eos_id: Optional[int] = None,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        greedy: bool = True,
    ) -> torch.Tensor:
        ids = input_ids
        input_length = ids.shape[1]
        finished = None
        eos_fill = None
        first_eos_step = None
        batched_greedy_eos_poll = False
        if eos_id is not None:
            finished = torch.zeros(
                (ids.shape[0], 1), dtype=torch.bool, device=ids.device)
            eos_fill = torch.full_like(ids[:, :1], int(eos_id))
            batched_greedy_eos_poll = self._use_batched_greedy_eos_poll(
                finished, greedy)
        for step in range(max_new_tokens):
            ctx = ids[:, -self.seq_len:]
            logits = self(ctx)[:, -1, :]
            nxt = self._sample_next_token(logits, greedy=greedy, temperature=temperature, top_k=top_k)
            if finished is not None:
                assert eos_fill is not None
                assert eos_id is not None
                nxt = torch.where(finished, eos_fill, nxt)
            ids = torch.cat([ids, nxt], dim=1)
            if finished is not None:
                assert eos_id is not None
                if not batched_greedy_eos_poll:
                    finished = finished | nxt.eq(eos_id)
                    if bool(finished.all().item()):
                        return ids
                    continue
                emitted_eos = nxt.eq(eos_id)
                previous_finished = finished
                finished = finished | emitted_eos
                eager_poll = (
                    step + 1 <= self._GREEDY_EOS_EAGER_STEPS
                )
                if eager_poll:
                    if bool(finished.all().item()):
                        return ids
                    if first_eos_step is None and (
                        finished.shape[0] > 1
                        or step + 1 == self._GREEDY_EOS_EAGER_STEPS
                    ):
                        first_eos_step = torch.full_like(
                            finished, max_new_tokens, dtype=torch.long)
                if first_eos_step is not None:
                    first_eos_step = torch.where(
                        ~previous_finished & emitted_eos,
                        torch.full_like(first_eos_step, step),
                        first_eos_step,
                    )
                if not eager_poll:
                    completed = self._completed_generation_prefix(
                        ids,
                        input_length=input_length,
                        finished=finished,
                        first_eos_step=first_eos_step,
                        step=step,
                        max_new_tokens=max_new_tokens,
                    )
                    if completed is not None:
                        return completed
        return ids

    _GREEDY_EOS_EAGER_STEPS = 8
    _GREEDY_EOS_POLL_INTERVAL = 8
    # Pinned CPU A/B measurements found material wins for long (128+ token)
    # single-row decodes and 4+ row batches, provided at least a 256 KiB prefix
    # and 16 writes remain before context rollover.  Smaller regimes were
    # neutral or slower.  EOS-enabled calls stay append-only because early-exit
    # measurements did not show a repeatable win.
    _KV_PREALLOC_MIN_CACHE_BYTES = 256 * 1024
    _KV_PREALLOC_MIN_NEW_TOKENS = 64
    _KV_PREALLOC_LONG_DECODE_TOKENS = 128
    _KV_PREALLOC_MIN_BATCH_ROWS = 4
    _KV_PREALLOC_MIN_APPEND_TOKENS = 16

    @staticmethod
    def _use_batched_greedy_eos_poll(
        finished: torch.Tensor, greedy: bool,
    ) -> bool:
        # A CPU ``item()`` is already local and cheaper than maintaining the
        # first-EOS tensor.  Batch only where it removes a device/host sync.
        return bool(greedy and finished.device.type != "cpu")

    @classmethod
    def _completed_generation_prefix(
        cls,
        ids: torch.Tensor,
        *,
        input_length: int,
        finished: torch.Tensor,
        first_eos_step: Optional[torch.Tensor],
        step: int,
        max_new_tokens: int,
    ) -> Optional[torch.Tensor]:
        """Return the exact completed prefix, or ``None`` while decoding.

        ``Tensor.item()`` synchronizes an accelerator with the host.  Accelerator
        greedy decoding polls eagerly for the first eight tokens, then in bounded
        groups of eight and discards at most seven speculative EOS-only steps.
        CPU and stochastic decoding keep the historical per-token poll: CPU has
        no device-sync cost, while extra multinomial calls would advance the
        caller-visible RNG state.
        """
        poll_due = (
            step + 1 > cls._GREEDY_EOS_EAGER_STEPS
            and (
                (step + 1 - cls._GREEDY_EOS_EAGER_STEPS)
                % cls._GREEDY_EOS_POLL_INTERVAL == 0
                or step + 1 == max_new_tokens
            )
        )
        if not poll_due or not bool(finished.all().item()):
            return None
        assert first_eos_step is not None
        exact_stop_step = int(first_eos_step.max().item())
        return ids[:, : input_length + exact_stop_step + 1]

    @staticmethod
    def _sample_next_token(
        logits: torch.Tensor,
        greedy: bool = True,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
    ) -> torch.Tensor:
        if greedy:
            return torch.argmax(logits, dim=-1, keepdim=True)
        logits = logits / max(temperature, 1e-6)
        if top_k is not None:
            kth = torch.topk(logits, top_k, dim=-1).values[:, -1, None]
            logits = logits.masked_fill(logits < kth, float("-inf"))
        probs = torch.softmax(logits, dim=-1)
        return torch.multinomial(probs, num_samples=1)

    def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 64,
                 eos_id: Optional[int] = None, temperature: float = 1.0,
                 top_k: Optional[int] = None, greedy: bool = True) -> torch.Tensor:
        self.eval()
        if max_new_tokens <= 0:
            return input_ids
        generated = self._generate_inference(
            input_ids,
            max_new_tokens=max_new_tokens,
            eos_id=eos_id,
            temperature=temperature,
            top_k=top_k,
            greedy=greedy,
        )
        # Inference tensors reject in-place updates outside inference mode.
        # Materialize a regular tensor while retaining generate()'s historical
        # no-grad boundary.  Explicitly disabling an enclosing inference mode
        # is a stronger, stable public-output guarantee; the zero-token identity
        # fast path above intentionally preserves the caller's input as-is.
        with torch.inference_mode(False), torch.no_grad():
            return generated.clone()

    @_inference_only
    def _generate_inference(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 64,
        eos_id: Optional[int] = None,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        greedy: bool = True,
    ) -> torch.Tensor:
        if not self._supports_kv_cache():
            return self._generate_full_context(
                input_ids, max_new_tokens=max_new_tokens, eos_id=eos_id,
                temperature=temperature, top_k=top_k, greedy=greedy)
        ids = input_ids
        input_length = ids.shape[1]
        finished = None
        eos_fill = None
        first_eos_step = None
        batched_greedy_eos_poll = False
        if eos_id is not None:
            finished = torch.zeros(
                (ids.shape[0], 1), dtype=torch.bool, device=ids.device)
            eos_fill = torch.full_like(ids[:, :1], int(eos_id))
            batched_greedy_eos_poll = self._use_batched_greedy_eos_poll(
                finished, greedy)
        ctx = ids[:, -self.seq_len:]
        logits, past_key_values = self._forward_with_kv_cache(ctx)
        cache_length = past_key_values[0][0].shape[-2]
        preallocated_cache = False
        # The strided views into reserved storage are bit-exact and faster on
        # the calibrated CPU lane.  Keep accelerator cache layout unchanged
        # until each backend has its own parity and speed measurement.
        preallocation_eligible = False
        if (ids.device.type == "cpu" and eos_id is None
                and max_new_tokens >= self._KV_PREALLOC_MIN_NEW_TOKENS
                and (max_new_tokens >= self._KV_PREALLOC_LONG_DECODE_TOKENS
                     or ids.shape[0] >= self._KV_PREALLOC_MIN_BATCH_ROWS)
                and min(
                    max_new_tokens - 1,
                    self.seq_len - cache_length,
                ) >= self._KV_PREALLOC_MIN_APPEND_TOKENS):
            cache_bytes = sum(
                cache_tensor.numel() * cache_tensor.element_size()
                for layer_cache in past_key_values
                for cache_tensor in layer_cache
            )
            preallocation_eligible = (
                cache_bytes >= self._KV_PREALLOC_MIN_CACHE_BYTES)
        if preallocation_eligible:
            cache_capacity = min(
                self.seq_len,
                cache_length + max_new_tokens - 1,
            )
            past_key_values = self._preallocate_kv_cache(
                past_key_values, cache_capacity)
            preallocated_cache = True
        for step in range(max_new_tokens):
            nxt = self._sample_next_token(
                logits[:, -1, :], greedy=greedy, temperature=temperature, top_k=top_k)
            if finished is not None:
                assert eos_fill is not None
                assert eos_id is not None
                nxt = torch.where(finished, eos_fill, nxt)
            ids = torch.cat([ids, nxt], dim=1)
            if finished is not None:
                assert eos_id is not None
                if not batched_greedy_eos_poll:
                    finished = finished | nxt.eq(eos_id)
                    if bool(finished.all().item()):
                        return ids
                    if step + 1 == max_new_tokens:
                        break
                    if cache_length >= self.seq_len:
                        ctx = ids[:, -self.seq_len:]
                        logits, past_key_values = self._forward_with_kv_cache(ctx)
                        cache_length = past_key_values[0][0].shape[-2]
                        preallocated_cache = False
                    elif preallocated_cache:
                        logits, past_key_values = self._forward_with_kv_cache(
                            nxt, past_key_values,
                            cache_length=cache_length)
                        cache_length += nxt.shape[1]
                    else:
                        logits, past_key_values = self._forward_with_kv_cache(
                            nxt, past_key_values)
                        cache_length = past_key_values[0][0].shape[-2]
                    continue
                emitted_eos = nxt.eq(eos_id)
                previous_finished = finished
                finished = finished | emitted_eos
                eager_poll = (
                    step + 1 <= self._GREEDY_EOS_EAGER_STEPS
                )
                if eager_poll:
                    if bool(finished.all().item()):
                        return ids
                    if first_eos_step is None and (
                        finished.shape[0] > 1
                        or step + 1 == self._GREEDY_EOS_EAGER_STEPS
                    ):
                        first_eos_step = torch.full_like(
                            finished, max_new_tokens, dtype=torch.long)
                if first_eos_step is not None:
                    first_eos_step = torch.where(
                        ~previous_finished & emitted_eos,
                        torch.full_like(first_eos_step, step),
                        first_eos_step,
                    )
                if not eager_poll:
                    completed = self._completed_generation_prefix(
                        ids,
                        input_length=input_length,
                        finished=finished,
                        first_eos_step=first_eos_step,
                        step=step,
                        max_new_tokens=max_new_tokens,
                    )
                    if completed is not None:
                        return completed
            if step + 1 == max_new_tokens:
                break
            if cache_length >= self.seq_len:
                ctx = ids[:, -self.seq_len:]
                logits, past_key_values = self._forward_with_kv_cache(ctx)
                cache_length = past_key_values[0][0].shape[-2]
                preallocated_cache = False
            elif preallocated_cache:
                logits, past_key_values = self._forward_with_kv_cache(
                    nxt, past_key_values, cache_length=cache_length)
                cache_length += nxt.shape[1]
            else:
                logits, past_key_values = self._forward_with_kv_cache(
                    nxt, past_key_values)
                cache_length = past_key_values[0][0].shape[-2]
        return ids


class LoRALinear(torch_nn.Module):
    """Low-rank adapter wrapper for fine-tune/adapter-style retraining."""

    def __init__(
        self,
        base: torch_nn.Linear,
        rank: int = 4,
        alpha: float = 8.0,
        dropout: float = 0.0,
        freeze_base: bool = True,
    ):
        super().__init__()
        if rank <= 0:
            raise ValueError("rank must be positive")
        self.base = base
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        self.dropout = torch_nn.Dropout(dropout)
        self.lora_a = torch_nn.Linear(base.in_features, rank, bias=False)
        self.lora_b = torch_nn.Linear(rank, base.out_features, bias=False)
        torch_nn.init.kaiming_uniform_(self.lora_a.weight, a=math.sqrt(5))
        torch_nn.init.zeros_(self.lora_b.weight)
        if freeze_base:
            for param in self.base.parameters():
                param.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.lora_b(self.lora_a(self.dropout(x))) * self.scaling


def count_trainable_parameters(model: torch_nn.Module) -> Tuple[int, int]:
    total = sum(param.numel() for param in model.parameters())
    trainable = sum(param.numel() for param in model.parameters() if param.requires_grad)
    return trainable, total


def inject_lora_adapters(
    model: torch_nn.Module,
    rank: int = 4,
    alpha: float = 8.0,
    dropout: float = 0.0,
    train_base: bool = False,
    target_names: Sequence[str] = ("q_proj", "v_proj", "kv_latent_proj", "kv_up_proj", "lm_head"),
) -> int:
    if not train_base:
        for param in model.parameters():
            param.requires_grad_(False)

    replaced = 0
    for module_name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            full_name = f"{module_name}.{child_name}" if module_name else child_name
            is_target = any(full_name == target or full_name.endswith(f".{target}") for target in target_names)
            if is_target and isinstance(child, torch_nn.Linear):
                setattr(
                    module,
                    child_name,
                    LoRALinear(
                        child,
                        rank=rank,
                        alpha=alpha,
                        dropout=dropout,
                        freeze_base=not train_base,
                    ),
                )
                replaced += 1
    if replaced == 0:
        raise ValueError(f"no Linear modules matched adapter targets: {target_names}")
    return replaced


def create_train_from_scratch_trainer(
    config: Optional[TrainingRunConfig] = None,
    with_reference: bool = True,
    tokenizer: Optional[Any] = None,
    use_mla: Optional[bool] = None,
    device: Optional[torch.device] = None,
    active_prefix_training: bool = False,
    active_prefix_mode: str = ACTIVE_PREFIX_TRAINING_MODE,
    active_prefix_quantum: int = ACTIVE_PREFIX_TRAINING_QUANTUM,
) -> "ReasoningModelTrainer":
    config = config or TrainingRunConfig(mode="scratch")
    model = TinyLanguageModel(
        vocab_size=config.vocab_size,
        d_model=config.d_model,
        num_heads=config.num_heads,
        n_layers=config.n_layers,
        n_kv_heads=config.n_kv_heads,
        seq_len=config.seq_len,
        rope_theta=config.rope_theta,
        d_ff=config.d_ff,
        use_mla=config.use_mla if use_mla is None else use_mla,
        use_moe=config.use_moe,
        num_experts=config.num_experts,
        moe_top_k=config.moe_top_k,
        moe_aux_coef=config.moe_aux_coef,
    )
    ref_model = copy.deepcopy(model) if with_reference else None
    return ReasoningModelTrainer(
        model, ref_model=ref_model, training_mode="scratch",
        tokenizer=tokenizer, device=device,
        active_prefix_training=active_prefix_training,
        active_prefix_mode=active_prefix_mode,
        active_prefix_quantum=active_prefix_quantum,
    )


def create_adapter_retrain_trainer(
    base_model: torch_nn.Module,
    config: Optional[TrainingRunConfig] = None,
    with_reference: bool = True,
) -> "ReasoningModelTrainer":
    config = config or TrainingRunConfig(mode="adapter")
    ref_model = copy.deepcopy(base_model) if with_reference else None
    adapter_count = inject_lora_adapters(
        base_model,
        rank=config.adapter_rank,
        alpha=config.adapter_alpha,
        dropout=config.adapter_dropout,
        train_base=config.train_base_with_adapters,
    )
    trainable, total = count_trainable_parameters(base_model)
    return ReasoningModelTrainer(
        base_model,
        ref_model=ref_model,
        training_mode="adapter",
        adapter_summary={
            "adapter_count": adapter_count,
            "trainable_parameters": trainable,
            "total_parameters": total,
            "trainable_fraction": trainable / max(total, 1),
        },
    )


def _torch_mps_available() -> bool:
    mps = getattr(torch.backends, "mps", None)
    if mps is None:
        return False
    is_built = getattr(mps, "is_built", None)
    if callable(is_built) and not is_built():
        return False
    is_available = getattr(mps, "is_available", None)
    return bool(callable(is_available) and is_available())


def _default_training_device() -> torch.device:
    requested = os.environ.get("C_MODELS_DEVICE")
    if requested:
        device = torch.device(requested)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "C_MODELS_DEVICE=cuda requested, but CUDA is not available."
            )
        if device.type == "mps" and not _torch_mps_available():
            raise RuntimeError(
                "C_MODELS_DEVICE=mps requested, but Apple MPS is not available."
            )
        return device
    if torch.cuda.is_available():
        return torch.device("cuda")
    if _torch_mps_available():
        return torch.device("mps")
    return torch.device("cpu")


class ReasoningModelTrainer:
    def __init__(
        self,
        model: torch_nn.Module,
        ref_model: Optional[torch_nn.Module] = None,
        judge: Optional[PairwiseJudge] = None,
        device: Optional[torch.device] = None,
        training_mode: str = "scratch",
        adapter_summary: Optional[Dict[str, Any]] = None,
        tokenizer: Optional[Any] = None,
        active_prefix_training: bool = False,
        active_prefix_mode: str = ACTIVE_PREFIX_TRAINING_MODE,
        active_prefix_quantum: int = ACTIVE_PREFIX_TRAINING_QUANTUM,
    ):
        (
            self.active_prefix_training,
            self.active_prefix_mode,
            self.active_prefix_quantum,
        ) = _validate_active_prefix_training_config(
            active_prefix_training,
            active_prefix_mode,
            active_prefix_quantum,
        )
        self.model = model
        self.tokenizer = tokenizer
        self.ref_model = ref_model
        self.judge = judge or HeuristicMathJudge()
        self.training_mode = training_mode
        self.adapter_summary = adapter_summary or {}
        self.device = device or _default_training_device()
        self.model.to(self.device)
        if self.ref_model is not None:
            self.ref_model.to(self.device)
            self.ref_model.eval()
            for param in self.ref_model.parameters():
                param.requires_grad_(False)

    @staticmethod
    def _is_canonical_dense_tiny_model(model: torch_nn.Module) -> bool:
        """Return whether cropping has a closed, dropout-free causal proof."""
        if (
            type(model) is not TinyLanguageModel
            or bool(getattr(model, "use_moe", False))
            or getattr(getattr(model, "embed", None), "padding_idx", None) != 0
        ):
            return False
        allowed_module_types = {
            TinyLanguageModel,
            _LlamaBlock,
            _LlamaAttention,
            _SwiGLU,
            _RMSNorm,
            torch_nn.Embedding,
            torch_nn.Linear,
            torch_nn.ModuleList,
        }
        global_hook_owner = getattr(
            getattr(torch_nn, "modules", None), "module", None
        )
        if global_hook_owner is not None and any(
            bool(getattr(global_hook_owner, hook_store, None))
            for hook_store in (
                "_global_forward_hooks",
                "_global_forward_pre_hooks",
                "_global_backward_hooks",
                "_global_backward_pre_hooks",
            )
        ):
            return False
        for module in model.modules():
            if type(module) not in allowed_module_types:
                return False
            # Hooks and instance-level forward replacement can make outputs or
            # gradients depend on full padded width even when module classes are
            # canonical.  Keep those unmeasured surfaces on the exact fallback.
            if (
                "forward" in vars(module)
                or getattr(module, "_compiled_call_impl", None) is not None
            ):
                return False
            if any(
                bool(getattr(module, hook_store, None))
                for hook_store in (
                    "_forward_hooks",
                    "_forward_pre_hooks",
                    "_backward_hooks",
                    "_backward_pre_hooks",
                )
            ):
                return False
        return True

    def _active_prefix_training_eligible(self) -> bool:
        """Gate the optimization to its measured CPU/dense/scratch surface."""
        if (
            not self.active_prefix_training
            or self.active_prefix_mode != ACTIVE_PREFIX_TRAINING_MODE
            or self.device.type != "cpu"
            or self.training_mode != "scratch"
            or not self._is_canonical_dense_tiny_model(self.model)
        ):
            return False
        return self.ref_model is None or self._is_canonical_dense_tiny_model(
            self.ref_model
        )

    def _active_prefix_width(
        self,
        input_ids: Any,
        labels: Any,
        attention_mask: Any,
    ) -> Optional[int]:
        """Return safe rounded crop width, or ``None`` for exact fallback."""
        if not self._active_prefix_training_eligible():
            return None
        if not all(
            isinstance(value, torch.Tensor)
            for value in (input_ids, labels, attention_mask)
        ):
            return None
        if (
            input_ids.ndim != 2
            or input_ids.shape[0] == 0
            or labels.shape != input_ids.shape
            or attention_mask.shape != input_ids.shape
            or input_ids.dtype != torch.long
            or labels.dtype != torch.long
            or attention_mask.dtype != torch.bool
            or input_ids.device.type != "cpu"
            or labels.device != input_ids.device
            or attention_mask.device != input_ids.device
        ):
            return None
        mask = attention_mask
        if mask.shape[1] == 0:
            return None
        # Canonical right padding has no false->true transition.  Pad ID 0 is
        # fixed by TinyLanguageModel.embedding.padding_idx and cannot occur in
        # the active prefix; inactive labels must already be ignored.
        if mask.shape[1] > 1 and bool((mask[:, 1:] & ~mask[:, :-1]).any()):
            return None
        if bool(input_ids[mask].eq(0).any()):
            return None
        if bool(input_ids[~mask].ne(0).any()):
            return None
        if bool(labels[~mask].ne(IGNORE_INDEX).any()):
            return None
        active_width = int(mask.sum(dim=1).max().item())
        if active_width < 1:
            return None
        rounded = (
            (active_width + self.active_prefix_quantum - 1)
            // self.active_prefix_quantum
            * self.active_prefix_quantum
        )
        return min(int(input_ids.shape[1]), rounded)

    @staticmethod
    def _crop_token_tensor(value: torch.Tensor, width: int) -> torch.Tensor:
        return value[:, :width].contiguous()

    @staticmethod
    def _crop_optional_token_tensor(
        value: Optional[torch.Tensor], width: int
    ) -> Optional[torch.Tensor]:
        if value is None:
            return None
        return value[:, :width].contiguous()

    def _maybe_crop_sft_batch(self, batch: SFTBatch) -> SFTBatch:
        """Crop one canonical SFT batch before transfer; otherwise return it."""
        width = self._active_prefix_width(
            batch.input_ids, batch.labels, batch.attention_mask
        )
        if width is None or width >= batch.input_ids.shape[1]:
            return batch
        token_fields = (
            batch.token_importance,
            batch.group_ids,
            batch.doxastele_mask,
        )
        if any(
            value is not None
            and (
                not isinstance(value, torch.Tensor)
                or value.shape != batch.input_ids.shape
                or value.device != batch.input_ids.device
            )
            for value in token_fields
        ):
            return batch
        return SFTBatch(
            input_ids=self._crop_token_tensor(batch.input_ids, width),
            labels=self._crop_token_tensor(batch.labels, width),
            attention_mask=self._crop_optional_token_tensor(
                batch.attention_mask, width
            ),
            token_importance=self._crop_optional_token_tensor(
                batch.token_importance, width
            ),
            group_ids=self._crop_optional_token_tensor(batch.group_ids, width),
            doxastele_mask=self._crop_optional_token_tensor(
                batch.doxastele_mask, width
            ),
            difficulty=batch.difficulty,
        )

    def _maybe_crop_preference_batch(
        self, batch: PreferenceBatch
    ) -> PreferenceBatch:
        """Independently crop canonical chosen/rejected prefixes."""
        chosen_width = self._active_prefix_width(
            batch.chosen_input_ids,
            batch.chosen_labels,
            batch.chosen_attention_mask,
        )
        rejected_width = self._active_prefix_width(
            batch.rejected_input_ids,
            batch.rejected_labels,
            batch.rejected_attention_mask,
        )
        # One malformed side disables the whole pair so existing validation and
        # failure behavior remain untouched.
        if (
            chosen_width is None
            or rejected_width is None
            or batch.chosen_input_ids.shape[0]
            != batch.rejected_input_ids.shape[0]
        ):
            return batch
        if (
            chosen_width >= batch.chosen_input_ids.shape[1]
            and rejected_width >= batch.rejected_input_ids.shape[1]
        ):
            return batch
        return PreferenceBatch(
            prompt_ids=batch.prompt_ids,
            chosen_input_ids=self._crop_token_tensor(
                batch.chosen_input_ids, chosen_width
            ),
            chosen_labels=self._crop_token_tensor(
                batch.chosen_labels, chosen_width
            ),
            chosen_attention_mask=self._crop_optional_token_tensor(
                batch.chosen_attention_mask, chosen_width
            ),
            rejected_input_ids=self._crop_token_tensor(
                batch.rejected_input_ids, rejected_width
            ),
            rejected_labels=self._crop_token_tensor(
                batch.rejected_labels, rejected_width
            ),
            rejected_attention_mask=self._crop_optional_token_tensor(
                batch.rejected_attention_mask, rejected_width
            ),
            difficulty=batch.difficulty,
        )

    def sync_reference_model(self) -> bool:
        """Copy the current policy weights into the frozen DPO reference model.

        DPO's implicit reward is ``beta * (policy_logp - reference_logp)``, so the
        reference MUST be the SFT policy. The trainer constructs ``ref_model`` as a
        deep copy of the *fresh, random-init* model, so callers that subsequently
        load checkpoint weights into ``self.model`` (or run an SFT phase) must call
        this before any preference-optimization phase, or DPO trains against noise.
        Returns False when there is no reference (ORPO / ``with_reference=False``).
        """
        if self.ref_model is None:
            return False
        self.ref_model.load_state_dict(self.model.state_dict())
        self.ref_model.to(self.device)
        self.ref_model.eval()
        for param in self.ref_model.parameters():
            param.requires_grad_(False)
        return True

    @property
    def vocab_size(self) -> int:
        return int(getattr(self.model, "vocab_size", 128))

    def trainable_parameters(self) -> List[Any]:
        params = [param for param in self.model.parameters() if param.requires_grad]
        if not params:
            raise ValueError("model has no trainable parameters")
        return params

    def parameter_report(self) -> Dict[str, Any]:
        trainable, total = count_trainable_parameters(self.model)
        return {
            "training_mode": self.training_mode,
            "trainable_parameters": trainable,
            "total_parameters": total,
            "trainable_fraction": trainable / max(total, 1),
            **self.adapter_summary,
        }

    def load_jsonl_data(
        self,
        file_path: str | os.PathLike[str] | TextIO,
    ) -> List[str]:
        """Loads dataset from JSONL format: {"instruction": "...", "response": "..."}"""
        return [
            text
            for text, _instruction, _difficulty
            in self._load_jsonl_sft_rows(file_path)
        ]

    def load_jsonl_pairs(
        self,
        file_path: str | os.PathLike[str] | TextIO,
    ) -> List[Tuple[str, str]]:
        """Like ``load_jsonl_data`` but returns (full_text, instruction) pairs so the
        SFT loss can mask the prompt span out of the training labels."""
        return [(text, prompt) for text, prompt, _ in self._load_jsonl_sft_rows(file_path)]

    def load_jsonl_pairs_with_difficulty(
        self,
        file_path: str | os.PathLike[str] | TextIO,
    ) -> List[Tuple[str, str, Optional[float]]]:
        """Like ``load_jsonl_pairs`` but also returns the per-row axis-C ``difficulty`` scalar sidecar
        (``None`` when the row carries no stamp). ALIGNED with ``load_jsonl_pairs`` -- same rows, same
        skips -- so a difficulty list built from this stays index-matched to the (text, prompt) batch."""
        return self._load_jsonl_sft_rows(file_path)

    @classmethod
    def _load_jsonl_sft_rows(
        cls,
        file_path: str | os.PathLike[str] | TextIO,
        *,
        source_label: Optional[str] = None,
    ) -> List[Tuple[str, str, Optional[float]]]:
        """Single JSONL parse shared by both loaders: (full_text, instruction, difficulty|None)."""
        if __package__:
            from .reasoning_envelope import validate_reasoning_response_for_format
        else:
            try:
                from reasoning_envelope import validate_reasoning_response_for_format
            except ModuleNotFoundError as exc:
                if exc.name != "reasoning_envelope":
                    raise
                # File-path adapters intentionally omit gem_pipeline from sys.path.
                spec = importlib.util.spec_from_file_location(
                    "_cmodels_sft_reasoning_envelope",
                    os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 "reasoning_envelope.py"))
                if spec is None or spec.loader is None:
                    raise ImportError("could not load the SFT reasoning contract") from exc
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                validate_reasoning_response_for_format = cast(
                    Any, module.validate_reasoning_response_for_format)
        effective_source = source_label or cls._jsonl_source_label(file_path)
        accepted: List[Dict[str, Any]] = []
        skipped = 0  # P2-F6 (codex audit): count silently-dropped malformed/missing-key rows
        for row_number, line in enumerate(cls._iter_nonempty_lines(file_path), start=1):
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                skipped += 1
                continue
            # codex MED: a non-dict row (JSON list/scalar) would TypeError on item['instruction']; a non-string
            # instruction/response would be silently formatted into the text. Require dict + str/str.
            if (not isinstance(item, dict) or not isinstance(item.get("instruction"), str)
                    or not isinstance(item.get("response"), str)):
                skipped += 1
                continue
            if "reasoning_format" in item:
                declared = item["reasoning_format"]
                try:
                    if not isinstance(declared, str):
                        raise ValueError("explicit format must be text")
                    validate_reasoning_response_for_format(item["response"], declared)
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"{effective_source}: row {row_number} reasoning_format "
                        f"{declared!r}: {exc}") from exc
            accepted.append(item)
        assert_strict_c_holdout_disjoint(
            (
                {
                    "instruction": item["instruction"],
                    "response": item["response"],
                }
                for item in accepted
            ),
            source=effective_source,
        )
        rows = [
            (
                f"{item['instruction']}\n{item['response']}",
                item["instruction"],
                _coerce_difficulty(item.get("difficulty")),
            )
            for item in accepted
        ]
        cls._report_jsonl_skips(
            effective_source,
            kept=len(rows),
            skipped=skipped,
        )
        return rows

    @staticmethod
    def _jsonl_source_label(
        file_path: str | os.PathLike[str] | TextIO,
    ) -> str:
        if isinstance(file_path, (str, bytes, os.PathLike)):
            return os.fsdecode(file_path)
        return str(getattr(file_path, "name", "<JSONL stream>"))

    @staticmethod
    def _iter_nonempty_lines(
        file_path: str | os.PathLike[str] | TextIO,
    ):
        """Yield non-empty lines from a path or caller-owned text stream."""
        if not isinstance(file_path, (str, bytes, os.PathLike)):
            for line in file_path:
                line = line.strip()
                if line:
                    yield line
            return
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    yield line

    @staticmethod
    def _report_jsonl_skips(file_path: str, kept: int, skipped: int) -> None:
        """P2-F6 (codex audit): surface silently-dropped rows instead of swallowing them.

        Fails closed when a NON-EMPTY input yields zero usable rows (raises), and
        otherwise prints a one-line WARNING with the skip count. The all-valid case
        (skipped == 0) stays silent for backward compatibility.
        """
        if skipped and kept == 0:
            raise ValueError(
                f"{file_path}: all {skipped} non-empty row(s) were invalid JSON or "
                "missing required keys ('instruction'/'response') — refusing to "
                "train on an empty dataset."
            )
        if skipped:
            print(
                f"WARNING: {file_path}: skipped {skipped} malformed/missing-key "
                f"row(s); kept {kept}."
            )

    def run_synthetic_sft(
        self,
        jsonl_path: str | os.PathLike[str] | TextIO,
        seq_len: int = 128,
        alpha_diff: float = 0.0,
        batch_size: int = 4,
        allow_truncation: bool = False,
        shuffle_seed: Optional[int] = 0,
        learning_rate: float = 2e-4,
        group_alpha: float = 0.5,
        num_groups: int = 4,
        doxastele_alpha: float = 0.3,
        sync_metrics: bool = False,
        gradient_clip_norm: float = 1.0,
    ) -> List[Dict[str, Any]]:
        """High-level helper to run SFT on a synthetic JSONL file.

        ``alpha_diff>0`` activates axis-C worst-difficulty-group DRO: the per-row ``difficulty`` scalar
        sidecar is read + fed into ``SFTBatch.difficulty``. Default ``0.0`` -> difficulty is neither loaded
        nor passed.

        ``batch_size`` was a hardcoded 4 (sp troubleshoot: that's 4x the steps -> the multi-hour spark A/B);
        now a param. Default 4 keeps legacy batch size; measurement runs pass a larger batch.

        ``shuffle_seed`` deterministically shuffles rows before batching so
        domain-blocked JSONL order cannot dominate early batches. Pass ``None``
        only for legacy order-reproduction probes.

        The optimizer, SFT-GO, telemetry, and clipping arguments make producer
        settings load-bearing instead of forcing callers to describe hidden
        implementation defaults after a run.
        """
        rows = _deterministically_shuffled(
            self.load_jsonl_pairs_with_difficulty(jsonl_path),
            shuffle_seed,
        )
        # Create batches; pass the prompts so the loss is response-only (see make_sft_batch).
        batches = []
        for i in range(0, len(rows), batch_size):
            chunk = rows[i : i + batch_size]
            batch_texts = [text for text, _, _ in chunk]
            batch_prompts = [prompt for _, prompt, _ in chunk]
            batch_diff = [d for _, _, d in chunk] if alpha_diff > 0.0 else None
            batches.append(self.make_sft_batch(batch_texts, seq_len=seq_len, prompts=batch_prompts,
                                               difficulties=batch_diff))
        assert_no_sft_truncation(
            self,
            allow_truncation=allow_truncation,
            context=self._jsonl_source_label(jsonl_path),
        )
        if alpha_diff > 0.0:
            assert_difficulty_corpus_gradient(
                [d for _, _, d in rows], min_bucket_count=batch_size)

        return self.cold_start_sft_phase(
            batches,
            alpha_diff=alpha_diff,
            learning_rate=learning_rate,
            group_alpha=group_alpha,
            num_groups=num_groups,
            doxastele_alpha=doxastele_alpha,
            sync_metrics=sync_metrics,
            gradient_clip_norm=gradient_clip_norm,
        )

    @staticmethod
    def _materialize_string_batch(name: str, values: Sequence[str]) -> List[str]:
        """Validate a public string-batch boundary without iterating bare text."""
        if isinstance(values, (str, bytes)):
            raise TypeError(
                f"{name} must be a sequence of strings, not a bare "
                f"{type(values).__name__}"
            )
        try:
            batch = list(values)
        except TypeError as exc:
            raise TypeError(f"{name} must be an iterable of strings") from exc
        for index, value in enumerate(batch):
            if not isinstance(value, str):
                raise TypeError(
                    f"{name}[{index}] must be str, got {type(value).__name__}"
                )
        return batch

    def _encode_token_id_batch(self, texts: Sequence[str]) -> List[List[int]]:
        """Use native batch tokenization with an exact legacy fallback."""
        tokenizer = self.tokenizer
        if tokenizer is None:
            raise ValueError("batch tokenization requires a tokenizer")
        encode_batch = getattr(tokenizer, "encode_batch", None)
        if callable(encode_batch):
            encoded = encode_batch(texts)
        else:
            encoded = [tokenizer.encode(text) for text in texts]
        encoded_rows = iter(cast(Iterable[Iterable[int]], encoded))
        # A custom tokenizer may return a generator.  Bound cardinality
        # inspection to one excess row so malformed/unbounded output cannot
        # hang or exhaust memory before the mismatch is reported.
        encoded = [
            list(ids) for ids in islice(encoded_rows, len(texts) + 1)
        ]
        if len(encoded) != len(texts):
            raise ValueError(
                "tokenizer batch cardinality mismatch: "
                f"encoded {len(encoded)} rows for {len(texts)} texts"
            )
        return encoded

    def _append_eos_or_truncate(
        self,
        full_ids: Sequence[int],
        seq_len: int,
        eos_id: int,
    ) -> List[int]:
        """Apply the existing SFT truncation/EOS policy to one encoded row."""
        full_ids = list(full_ids)
        if len(full_ids) > seq_len - 1:
            # gen-PR iter-0 guard (c-strict MATERIAL, consumer-side lane): NEVER silently slice the SFT
            # training text. The tail cut here is the END of the <thought> derivation and/or the code/answer
            # TARGET, so the model trains on a TRUNCATED sequence -- the train-time analog of the EVAL
            # truncation but worse (it bakes incomplete reasoning into WEIGHTS, not a reported metric).
            self.sft_truncation_count = getattr(self, "sft_truncation_count", 0) + 1
            if self.sft_truncation_count == 1 or self.sft_truncation_count % 100 == 0:
                _LOG.warning(
                    "SFT TRUNCATION: a sample tokenizes to %d tokens but seq_len=%d -- the tail "
                    "(reasoning/answer TARGET) is sliced off, so the model trains on a TRUNCATED "
                    "derivation. Raise seq_len or shorten the trace/target; do NOT train trace-enriched "
                    "samples blind. [%d truncated so far this run]",
                    len(full_ids), seq_len, self.sft_truncation_count)
            return full_ids[: seq_len - 1] + [eos_id]
        return full_ids + [eos_id]

    def _encode_text_batch(
        self,
        texts: Sequence[str],
        seq_len: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode and right-pad an SFT batch without materializing pad lists."""
        if self.tokenizer is not None:
            pad = self.tokenizer.pad_id
            eos_id = self.tokenizer.eos_id
            encoded_rows = self._encode_token_id_batch(texts)
            token_rows = [
                self._append_eos_or_truncate(full_ids, seq_len, eos_id)
                for full_ids in encoded_rows
            ]
        else:
            pad = 0
            token_rows = [
                [((ord(char) % (self.vocab_size - 1)) + 1)
                 for char in text[:seq_len]]
                for text in texts
            ]

        # The scale7000 lane is about 74% right-padding at seq_len=3072.  Building
        # two full nested Python lists made ``torch.tensor`` walk every pad value
        # before each training step.  Allocate the final tensors once and copy
        # only each real-token prefix; IDs, EOS/truncation, and mask values remain
        # identical to the scalar/list contract above.
        input_ids = torch.full(
            (len(token_rows), seq_len), pad, dtype=torch.long)
        attention_mask = torch.zeros(
            (len(token_rows), seq_len), dtype=torch.bool)
        for row, token_ids in enumerate(token_rows):
            token_count = len(token_ids)
            if token_count:
                input_ids[row, :token_count] = torch.tensor(
                    token_ids, dtype=torch.long)
                attention_mask[row, :token_count] = True
        return input_ids, attention_mask

    def encode_text(self, text: str, seq_len: int = 32) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.tokenizer is not None:
            pad = self.tokenizer.pad_id
            # Append EOS so the model learns to STOP after the answer; without it,
            # greedy generation runs on past the code into garbage (and never halts).
            full_ids = self.tokenizer.encode(text)
            token_ids = self._append_eos_or_truncate(
                full_ids, seq_len, self.tokenizer.eos_id)
        else:  # fallback for legacy callers/tests without a tokenizer
            pad = 0
            token_ids = [((ord(c) % (self.vocab_size - 1)) + 1) for c in text[:seq_len]]
        attention = [1] * len(token_ids)
        remaining = seq_len - len(token_ids)
        if remaining > 0:
            token_ids.extend([pad] * remaining)
            attention.extend([0] * remaining)
        return (torch.tensor(token_ids, dtype=torch.long),
                torch.tensor(attention, dtype=torch.bool))

    def _prompt_token_len(self, prompt: str, text: Optional[str] = None) -> int:
        """Number of leading tokens occupied by the prompt prefix (`f"{prompt}\\n"`).

        Used to mask the prompt span out of training labels so SFT/ORPO NLL terms
        score the response only. With full text and an offset-capable tokenizer,
        mask every token touching the prefix. Legacy adapters retain the older
        standalone-prefix approximation and are not boundary-qualified."""
        prefix = f"{prompt}\n"
        if text is not None:
            if not text.startswith(prefix):
                raise ValueError("prompt plus newline must be an exact text prefix")
            if self.tokenizer is not None and callable(getattr(type(self.tokenizer), "encode_offsets", None)):
                offsets = self.tokenizer.encode_offsets(text)
                # A token spanning the boundary contains prompt text too.
                return max((i + 1 for i, (start, end) in enumerate(offsets)
                            if start < len(prefix) and end > start), default=0)
        if self.tokenizer is not None:
            return len(self.tokenizer.encode(prefix))
        return len(prefix)

    def _response_only_labels(
        self, prompt: str, input_ids: torch.Tensor, attention_mask: torch.Tensor,
        texts: Optional[Sequence[str]] = None,
    ) -> torch.Tensor:
        """Labels with padding AND the prompt span set to IGNORE_INDEX (response-only)."""
        labels = input_ids.clone().masked_fill(~attention_mask, IGNORE_INDEX)
        if texts is not None:
            rows = labels.unsqueeze(0) if labels.ndim == 1 else labels
            if len(texts) != rows.shape[0]:
                raise ValueError("response text cardinality must match label rows")
            for row, text in zip(rows, texts):
                row[:min(self._prompt_token_len(prompt, text), row.shape[-1])] = IGNORE_INDEX
            return labels
        prompt_len = min(self._prompt_token_len(prompt), labels.shape[-1])
        labels[..., :prompt_len] = IGNORE_INDEX
        return labels

    def forward_logits(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        output = self.model(input_ids.to(self.device), None if attention_mask is None else attention_mask.to(self.device))
        if hasattr(output, "logits"):
            return output.logits
        return output

    def _move_sft_batch(self, batch: SFTBatch) -> SFTBatch:
        if batch.difficulty is not None:
            _validate_batch_difficulty(batch.difficulty)   # codex: first touch -- fail clean before .to() raw-
            #   AttributeErrors on a caller-provided non-tensor difficulty (SFT analog of _move_preference_batch).
            if batch.difficulty.shape[0] != batch.input_ids.shape[0]:
                # codex: the helper is shape-agnostic -- a wrong-LENGTH 1-D tensor (direct caller) passes it but
                # mismatches the batch, caught by SFTGOLoss only when alpha_diff>0. Check against the batch here.
                raise ValueError(f"SFTBatch.difficulty length {batch.difficulty.shape[0]} != batch size "
                                 f"{batch.input_ids.shape[0]}")
        batch = self._maybe_crop_sft_batch(batch)
        return SFTBatch(
            input_ids=batch.input_ids.to(self.device),
            labels=batch.labels.to(self.device),
            attention_mask=None if batch.attention_mask is None else batch.attention_mask.to(self.device),
            token_importance=None if batch.token_importance is None else batch.token_importance.to(self.device),
            group_ids=None if batch.group_ids is None else batch.group_ids.to(self.device),
            # Carry the Doxastele (belief) mask to device; dropping it here silently
            # disabled the standards-citation up-weighting on every production SFT run.
            doxastele_mask=None if batch.doxastele_mask is None else batch.doxastele_mask.to(self.device),
            difficulty=None if batch.difficulty is None else batch.difficulty.to(self.device),
        )

    def _move_preference_batch(self, batch: PreferenceBatch) -> PreferenceBatch:
        if batch.difficulty is not None:
            _validate_pair_difficulty(batch.difficulty)   # codex: the device move is the FIRST touch -- fail
            #   clean here, before batch.difficulty.to() raw-AttributeErrors on a non-tensor (the loss-boundary
            #   guard in _apply_difficulty_weight runs too late for a direct PreferenceBatch refinement input).
        batch = self._maybe_crop_preference_batch(batch)
        return PreferenceBatch(
            prompt_ids=None if batch.prompt_ids is None else batch.prompt_ids.to(self.device),
            chosen_input_ids=batch.chosen_input_ids.to(self.device),
            chosen_labels=batch.chosen_labels.to(self.device),
            chosen_attention_mask=None if batch.chosen_attention_mask is None else batch.chosen_attention_mask.to(self.device),
            rejected_input_ids=batch.rejected_input_ids.to(self.device),
            rejected_labels=batch.rejected_labels.to(self.device),
            rejected_attention_mask=None if batch.rejected_attention_mask is None else batch.rejected_attention_mask.to(self.device),
            difficulty=None if batch.difficulty is None else batch.difficulty.to(self.device),
        )

    def make_sft_batch(
        self,
        texts: Sequence[str],
        seq_len: int = 32,
        prompts: Optional[Sequence[str]] = None,
        difficulties: Optional[Sequence[float]] = None,
        *,
        _precomputed_doxastele_mask: Optional[torch.Tensor] = None,
    ) -> SFTBatch:
        text_batch = self._materialize_string_batch("texts", texts)
        if not text_batch:
            raise ValueError("texts must contain at least one string")
        prompt_batch = None
        if prompts is not None:
            prompt_batch = self._materialize_string_batch("prompts", prompts)
            if len(prompt_batch) != len(text_batch):
                raise ValueError(
                    "prompts length "
                    f"{len(prompt_batch)} != texts length {len(text_batch)}"
                )
            for row, (text, prompt) in enumerate(zip(text_batch, prompt_batch)):
                if not text.startswith(f"{prompt}\n"):
                    raise ValueError(
                        f"row {row}: prompt plus newline must be an exact text prefix")

        input_ids, attention_mask = self._encode_text_batch(
            text_batch, seq_len=seq_len)
        labels = input_ids.clone().masked_fill(~attention_mask, IGNORE_INDEX)
        # Response-only SFT: when the per-sample prompts are known, mask each prompt
        # span out of the labels so the NLL/SFT-GO loss scores the response/<thought>,
        # not prompt reconstruction -- matching the ORPO/preference path and the
        # documented intent (docs/reference/REPO_IMPROVEMENTS.md). Legacy callers that
        # pass no prompts keep the full-sequence behavior.
        if prompt_batch is not None:
            if callable(getattr(type(self.tokenizer), "encode_offsets", None)):
                prompt_lengths = [self._prompt_token_len(prompt, text)
                                  for prompt, text in zip(prompt_batch, text_batch)]
            elif self.tokenizer is not None:
                prompt_ids = self._encode_token_id_batch(
                    [f"{prompt}\n" for prompt in prompt_batch]
                )
                prompt_lengths = [len(ids) for ids in prompt_ids]
            else:
                prompt_lengths = [len(f"{prompt}\n") for prompt in prompt_batch]
            for row, prompt_len in enumerate(prompt_lengths):
                prompt_len = min(prompt_len, labels.shape[-1])
                labels[row, :prompt_len] = IGNORE_INDEX

        # Savant High-Fidelity: Generate the Doxastele (Belief) mask. The
        # private precomputed path is used only by train_scaled's exact-type
        # compact row cache. Keep validation here at the tensor-consumer
        # boundary so a stale or malformed cache cannot silently change loss
        # weighting.
        if _precomputed_doxastele_mask is None:
            dox_mask = create_doxastele_mask(
                input_ids,
                self.tokenizer,
                attention_mask=attention_mask,
                supervision_mask=labels.ne(IGNORE_INDEX),
            )
        else:
            dox_mask = _precomputed_doxastele_mask
            if not torch.is_tensor(dox_mask):
                raise TypeError(
                    "_precomputed_doxastele_mask must be a torch.Tensor, got "
                    f"{type(dox_mask).__name__}"
                )
            if dox_mask.dtype != torch.bool:
                raise ValueError(
                    "_precomputed_doxastele_mask must have dtype torch.bool, "
                    f"got {dox_mask.dtype}"
                )
            if dox_mask.layout != torch.strided:
                raise ValueError(
                    "_precomputed_doxastele_mask must use strided layout, got "
                    f"{dox_mask.layout}"
                )
            if dox_mask.shape != input_ids.shape:
                raise ValueError(
                    "_precomputed_doxastele_mask shape/cardinality "
                    f"{tuple(dox_mask.shape)} must match encoded input shape "
                    f"{tuple(input_ids.shape)}"
                )
            if dox_mask.device != input_ids.device:
                raise ValueError(
                    "_precomputed_doxastele_mask and encoded inputs must be on "
                    f"the same device, got {dox_mask.device} and "
                    f"{input_ids.device}"
                )
            if bool((dox_mask & ~attention_mask).any()):
                raise ValueError(
                    "_precomputed_doxastele_mask marks right-padding positions"
                )
            if bool((dox_mask & labels.eq(IGNORE_INDEX)).any()):
                raise ValueError(
                    "_precomputed_doxastele_mask marks unsupervised prompt or "
                    "padding positions"
                )

        # SFT-GO group signal (fable5 M9): token_importance drives the worst-group DRO term (alpha=0.5).
        # It was `torch.linspace(0,1,seq_len)` -- IDENTICAL for every sample, so make_token_groups binned
        # into POSITION quartiles and half the SFT loss weight up-weighted a contiguous position band, not
        # any semantic group. Use the doxastele (reasoning/belief-token) mask instead: a REAL per-token
        # signal, so the worst-group term up-weights the reasoning tokens vs the rest -- the model's
        # think-before-answer objective. Degrades gracefully: an all-zero mask (no reasoning tokens
        # detected) makes importance constant -> a single group -> worst-group == plain CE (no DRO artifact).
        token_importance = dox_mask.float()

        # axis-C (iter-3 F5): carry the per-SAMPLE difficulty scalar as a [batch] tensor so SFTGOLoss can do
        # worst-difficulty-group DRO (group_importance) when alpha_diff>0. None entries (unstamped samples)
        # default to 0.0 = lowest-difficulty bucket. Back-compatible: callers that pass no difficulties keep
        # difficulty=None, so alpha_diff=0 training is byte-unchanged.
        difficulty = None
        if difficulties is not None:
            if len(difficulties) != len(text_batch):
                raise ValueError(
                    f"difficulties length {len(difficulties)} != texts length "
                    f"{len(text_batch)}")
            # codex: coerce each per-SAMPLE difficulty through _coerce_difficulty (the documented sidecar
            # policy) like the JSONL loaders + make_preference_batch -- raw float(d) let True->1.0, "0.5"->0.5,
            # and NaN/inf/out-of-range through. Invalid/missing -> None -> 0.0 (the unstamped lowest-diff bucket).
            difficulty = torch.tensor(
                [(cd if (cd := _coerce_difficulty(d)) is not None else 0.0) for d in difficulties],
                dtype=torch.float)

        return SFTBatch(input_ids, labels, attention_mask, token_importance, doxastele_mask=dox_mask,
                        difficulty=difficulty)

    def make_preference_batch(self, prompt: str, chosen: str, rejected: str, seq_len: int = 32,
                              difficulty: Optional[float] = None) -> PreferenceBatch:
        chosen_ids, chosen_mask = self.encode_text(f"{prompt}\n{chosen}", seq_len=seq_len)
        rejected_ids, rejected_mask = self.encode_text(f"{prompt}\n{rejected}", seq_len=seq_len)
        # Response-only labels: mask the shared prompt span so the ORPO NLL/SFT term
        # trains on the response, not prompt reconstruction.
        chosen_labels = self._response_only_labels(
            prompt, chosen_ids, chosen_mask, [f"{prompt}\n{chosen}"])
        rejected_labels = self._response_only_labels(
            prompt, rejected_ids, rejected_mask, [f"{prompt}\n{rejected}"])
        # codex HIGH: make_preference_batch is a PUBLIC direct DPO entry -- validate its difficulty to the finite
        # [0,1] domain like the loaders/SFT path (clamp out-of-range, drop non-finite/non-numeric). Without this
        # a direct caller's NaN/inf/out-of-range difficulty flows into the per-pair DPO weighting unchecked.
        cd = _coerce_difficulty(difficulty)
        return PreferenceBatch(
            prompt_ids=None,
            chosen_input_ids=chosen_ids.unsqueeze(0),
            chosen_labels=chosen_labels.unsqueeze(0),
            chosen_attention_mask=chosen_mask.unsqueeze(0),
            rejected_input_ids=rejected_ids.unsqueeze(0),
            rejected_labels=rejected_labels.unsqueeze(0),
            rejected_attention_mask=rejected_mask.unsqueeze(0),
            # axis-C 2b: per-PAIR difficulty scalar -> per-pair DPO loss weighting when alpha_diff>0.
            difficulty=None if cd is None else torch.tensor([cd], dtype=torch.float),
        )

    @staticmethod
    def _apply_difficulty_weight(loss, batch, alpha_diff):
        """axis-C 2b: scale a per-pair DPO/ORPO loss by (1 + alpha_diff * difficulty) so harder pairs get
        more gradient. The difficulty scalar is a constant weight (not a parameter); .item() is fine. Returns
        the loss UNCHANGED when alpha_diff<=0 or the pair carries no difficulty (back-compat no-op)."""
        if alpha_diff > 0.0 and getattr(batch, "difficulty", None) is not None:
            # _validate_pair_difficulty fails closed on a malformed difficulty (non-tensor / wrong dtype / wrong
            # shape / out-of-range) -- shared with _move_preference_batch so it's caught at the FIRST touch.
            return loss * (1.0 + alpha_diff * _validate_pair_difficulty(batch.difficulty))
        return loss

    def generate_rollouts(self, prompt: str, group_size: int = 4,
                          max_new_tokens: int = 64, temperature: float = 1.0,
                          top_k: int = 50) -> List[str]:
        """Sample `group_size` candidate completions from the current policy.

        With a tokenizer this is genuine autoregressive generation (sampled for
        diversity, no grad). Without one -- legacy/tokenizer-less callers such as the
        reference-math smoke test -- it falls back to a deterministic numeric-answer
        heuristic so those paths keep working unchanged."""
        if self.tokenizer is None:
            expected = _extract_expected_answer(prompt)
            if expected is None:
                expected = "4"
            return [
                f"The answer is {expected}.",
                "The answer is 0.",
                f"Therefore, the answer is {expected}.",
                "I cannot determine a numeric answer.",
            ][:group_size]

        model = cast(Any, self.model)
        self.model.eval()
        full_prompt = self.tokenizer.encode(prompt)
        if len(full_prompt) > model.seq_len:
            # Same never-silent guard on the GRPO rollout prompt (c-strict gen-PR iter-0): a truncated prompt
            # makes the policy roll out from an INCOMPLETE instruction, degrading the reward signal silently.
            self.rollout_truncation_count = getattr(self, "rollout_truncation_count", 0) + 1
            if self.rollout_truncation_count == 1 or self.rollout_truncation_count % 100 == 0:
                _LOG.warning(
                    "ROLLOUT TRUNCATION: prompt tokenizes to %d tokens but seq_len=%d -- the policy rolls out "
                    "from a truncated instruction. Raise seq_len. [%d so far this run]",
                    len(full_prompt), model.seq_len, self.rollout_truncation_count)
        prompt_ids = full_prompt[: model.seq_len]
        base = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
        rollouts: List[str] = []
        with torch.no_grad():
            for _ in range(group_size):
                gen = model.generate(base, max_new_tokens=max_new_tokens,
                                     eos_id=self.tokenizer.eos_id,
                                     temperature=temperature, top_k=top_k, greedy=False)
                rollouts.append(self.tokenizer.decode(gen[0, len(prompt_ids):].tolist()))
        return rollouts

    def cold_start_sft_phase(
        self,
        data_loader: Iterable[Any],
        alpha_diff: float = 0.0,
        *,
        learning_rate: float = 2e-4,
        group_alpha: float = 0.5,
        num_groups: int = 4,
        doxastele_alpha: float = 0.3,
        sync_metrics: bool = False,
        gradient_clip_norm: float = 1.0,
    ) -> List[Dict[str, Any]]:
        # axis-C (iter-3 F5 step 4): alpha_diff>0 turns on the worst-DIFFICULTY-group DRO term. It is a STRICT
        # no-op unless the batches also carry per-sample difficulty (SFTBatch.difficulty); group_importance=None
        # -> SFTGOLoss skips the term. Default 0.0 keeps every existing SFT run byte-identical.
        _validate_alpha_diff(alpha_diff)  # codex MED-2: reject NaN/inf/negative before the gate
        _validate_positive_finite("learning_rate", learning_rate)
        _validate_positive_finite("gradient_clip_norm", gradient_clip_norm)
        if not isinstance(sync_metrics, bool):
            raise ValueError(
                f"sync_metrics must be bool, got {sync_metrics!r}")
        if alpha_diff > 0.0:
            # c-strict gate (T00:54Z): turn the human-discipline gate into a CODE-visible one. The difficulty
            # signals (scripts/compute_difficulty) are still POC string-heuristics and may be gameable; harden
            # them to consume sample['verification'] before broad production use. Warns on activation so the
            # switch can't be flipped silently before the signal-hardening lands.
            _LOG.warning(
                "axis-C curriculum ACTIVE (alpha_diff=%.3f): worst-difficulty-group DRO is weighting the SFT "
                "loss, but the difficulty signals are still POC heuristics (potentially gameable). Harden "
                "compute_difficulty (consume verifier artifacts) before broad production use.", alpha_diff)
            # sp gate (T01:45Z): the warn is VISIBILITY; the doctrine "don't enable alpha_diff>0 until
            # compute_difficulty is hardened" is a GATE CONDITION -> STRUCTURAL enforcement. Fail-CLOSE unless
            # explicitly unlocked for a measurement run, so the gate can't be flipped silently or slip past a
            # filtered log line.
            if not _alpha_diff_curriculum_unlocked():
                raise RuntimeError(
                    "axis-C curriculum (alpha_diff>0) is LOCKED pending compute_difficulty hardening "
                    "(verifier-artifact consumption); the difficulty signals are still POC heuristics and "
                    "potentially gameable. Set ALPHA_DIFF_EXPERIMENTAL=1 to unlock for measurement runs, or "
                    "PHASE4_DIFFICULTY_HARDENED=1 once the signals are hardened (HARDENED subsumes EXPERIMENTAL).")
        criterion = SFTGOLoss(
            alpha=group_alpha,
            num_groups=num_groups,
            doxastele_alpha=doxastele_alpha,
            alpha_diff=alpha_diff,
            sync_metrics=sync_metrics,
        )
        optimizer = torch.optim.AdamW(
            self.trainable_parameters(), lr=float(learning_rate))
        history = []
        self.model.train()
        skipped_empty = 0
        for item in data_loader:
            batch = item if isinstance(item, SFTBatch) else self.make_sft_batch([str(item)])
            # All-masked-batch guard (codex audit HIGH #8, 2026-07-02): if the shifted response
            # labels are ALL IGNORE_INDEX (prompt masking left zero active tokens), masked_mean's
            # eps-clamped denominator yields loss==0.0 -> a no-op backward/step that is still
            # appended to history. Callers treat non-empty history as save-worthy, so a fully
            # degenerate corpus would "train successfully" while learning nothing. Skip the batch
            # (no step, no history record) so an empty-label corpus produces empty history. Keep
            # this before the device move so the normal CPU-batch path avoids a GPU/MPS scalar sync.
            if not _sft_batch_has_shifted_targets(batch):
                skipped_empty += 1
                continue
            batch = self._move_sft_batch(batch)
            optimizer.zero_grad()
            # Batches are right-padded and causal: real tokens cannot attend to
            # future pads, and pad positions are still masked out below at the
            # shifted loss boundary. Passing the pad mask into the model forces
            # an explicit [B,T,T] SDPA mask on MPS.
            logits = self.forward_logits(batch.input_ids, None)
            # Causal next-token objective: the logits at position t must predict
            # the token at position t+1. Without this shift the model is trained
            # to predict the current (already-visible) token from itself -- a
            # degenerate copy task that yields near-zero loss but learns nothing.
            # See docs/reference/training-objective.md.
            shift_logits = logits[:, :-1, :]
            shift_labels = batch.labels[:, 1:]
            shift_attention = None if batch.attention_mask is None else batch.attention_mask[:, 1:]
            shift_importance = None if batch.token_importance is None else batch.token_importance[:, 1:]
            shift_groups = None if batch.group_ids is None else batch.group_ids[:, 1:]
            loss, metrics = criterion(
                shift_logits,
                shift_labels,
                attention_mask=shift_attention,
                token_importance=shift_importance,
                group_ids=shift_groups,
                doxastele_mask=None if batch.doxastele_mask is None else batch.doxastele_mask[:, 1:],
                group_importance=batch.difficulty,  # axis-C: per-SAMPLE difficulty [batch], NOT shifted
            )
            loss = loss + cast(Any, self.model).consume_moe_aux()  # MoE load-balance (no-op when dense)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), float(gradient_clip_norm))
            optimizer.step()
            metrics = {**metrics, "loss": loss.detach()}
            history.append(metrics)
        if skipped_empty:
            print(f"SFT: skipped {skipped_empty} all-masked batch(es) (zero active response "
                  f"labels — no training signal).")
        return history

    def reasoning_rl_exploration_phase(self, prompts: Iterable[str], group_size: int = 4,
                                       num_inner_epochs: int = 2) -> List[Dict[str, Any]]:
        criterion = GRPOLoss(epsilon=0.2, beta=0.02)
        optimizer = torch.optim.AdamW(self.trainable_parameters(), lr=1e-5)
        history = []
        self.model.train()
        for prompt in prompts:
            candidates = self.generate_rollouts(prompt, group_size=group_size)
            # generate_rollouts leaves the model in eval() (generate() flips it); restore
            # train mode BEFORE the update or the MoE router-balance aux (gated on
            # self.training) is silently dropped from every RL step (audit MEDIUM).
            self.model.train()
            judge_result = self.judge.score(prompt, candidates)
            encoded = [self.encode_text(f"{prompt}\n{candidate}", seq_len=40) for candidate in candidates]
            input_ids = torch.stack([item[0] for item in encoded]).to(self.device)
            attention_mask = torch.stack([item[1] for item in encoded]).to(self.device)
            # Response-only labels: mask the shared prompt prefix (and padding) so the
            # GRPO objective averages over response tokens ONLY. The prompt is identical
            # across the group, so including it merely dilutes the per-token policy
            # gradient by response_len / total_len (mirrors mixed_rl_generalization_phase).
            labels = self._response_only_labels(
                prompt, input_ids, attention_mask,
                [f"{prompt}\n{candidate}" for candidate in candidates])
            action_mask_shifted = labels[:, 1:].ne(IGNORE_INDEX).unsqueeze(0)

            # Frozen reference/old policy snapshot taken BEFORE any update. Passing it as
            # both old_logprobs and ref_logprobs and then taking >1 inner epoch over the
            # same rollouts makes the clip(epsilon) window and the beta*KL penalty
            # genuinely active: on inner epochs > 0 the policy has moved, so the PPO ratio
            # != 1 (the clamp to [1-eps, 1+eps] can engage) and KL(ref || policy) != 0 (beta
            # penalizes drift). A single on-policy step would leave ratio == 1 and KL == 0,
            # making both knobs structurally inert (plain advantage-weighted REINFORCE).
            with torch.no_grad():
                ref_logits = self.forward_logits(input_ids, attention_mask)
                ref_logps = gather_token_logprobs(ref_logits[:, :-1, :], labels[:, 1:]).unsqueeze(0)
            rewards = torch.tensor([judge_result.scores], dtype=ref_logps.dtype, device=self.device)

            last_record: Optional[Dict[str, Any]] = None
            for _ in range(max(1, num_inner_epochs)):
                optimizer.zero_grad()
                logits = self.forward_logits(input_ids, attention_mask)
                # Causal alignment: logits[t] predict token t+1, so shift before scoring.
                token_logps = gather_token_logprobs(logits[:, :-1, :], labels[:, 1:])
                logps = token_logps.unsqueeze(0)
                loss, metrics = criterion(logps, ref_logps, rewards,
                                          action_mask=action_mask_shifted, ref_logprobs=ref_logps)
                loss = loss + cast(Any, self.model).consume_moe_aux()  # MoE load-balance (no-op when dense)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)  # M2: bound the step (stability)
                optimizer.step()
                last_record = {**metrics, "loss": loss.detach(), "prompt": prompt}
            history.append(last_record)
        return history

    def _build_refinement_optimizers(
        self,
        *,
        muon_learning_rate: float = 0.003,
        muon_momentum: float = 0.9,
        muon_nesterov: bool = True,
        muon_ns_steps: int = 3,
        muon_weight_decay: float = 0.0,
        soap_learning_rate: float = 1e-4,
        soap_betas: Tuple[float, float] = (0.9, 0.95),
        soap_eps: float = 1e-8,
        soap_weight_decay: float = 0.0,
        soap_precondition_freq: int = 2,
        soap_max_precondition_dim: int = 512,
    ) -> List[torch.optim.Optimizer]:
        """Partition parameters into explicitly configured Muon/SOAP lanes."""
        _validate_positive_finite("muon_learning_rate", muon_learning_rate)
        if (
            isinstance(muon_momentum, bool)
            or not isinstance(muon_momentum, (int, float))
            or not math.isfinite(muon_momentum)
            or not 0.0 <= muon_momentum < 1.0
        ):
            raise ValueError(
                "muon_momentum must be a finite number in [0, 1), got "
                f"{muon_momentum!r}")
        if not isinstance(muon_nesterov, bool):
            raise ValueError("muon_nesterov must be bool")
        if (
            isinstance(muon_ns_steps, bool)
            or not isinstance(muon_ns_steps, int)
            or muon_ns_steps < 1
        ):
            raise ValueError("muon_ns_steps must be a positive integer")
        _validate_nonnegative_finite(
            "muon_weight_decay", muon_weight_decay)
        _validate_positive_finite("soap_learning_rate", soap_learning_rate)
        if (
            not isinstance(soap_betas, tuple)
            or len(soap_betas) != 2
            or any(
                isinstance(beta, bool)
                or not isinstance(beta, (int, float))
                or not math.isfinite(beta)
                or not 0.0 <= beta < 1.0
                for beta in soap_betas
            )
        ):
            raise ValueError(
                "soap_betas must be two finite numbers in [0, 1)")
        _validate_positive_finite("soap_eps", soap_eps)
        _validate_nonnegative_finite(
            "soap_weight_decay", soap_weight_decay)
        if (
            isinstance(soap_precondition_freq, bool)
            or not isinstance(soap_precondition_freq, int)
            or soap_precondition_freq < 1
        ):
            raise ValueError(
                "soap_precondition_freq must be a positive integer")
        if (
            isinstance(soap_max_precondition_dim, bool)
            or not isinstance(soap_max_precondition_dim, int)
            or soap_max_precondition_dim < 1
        ):
            raise ValueError(
                "soap_max_precondition_dim must be a positive integer")
        muon_params = []
        soap_params = []
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if param.dim() == 2 and "embed" not in name and "lm_head" not in name:
                muon_params.append(param)
            else:
                soap_params.append(param)
        optimizers: List[torch.optim.Optimizer] = []
        if muon_params:
            optimizers.append(MuonOptimizer(
                muon_params,
                lr=muon_learning_rate,
                momentum=muon_momentum,
                nesterov=muon_nesterov,
                ns_steps=muon_ns_steps,
                weight_decay=muon_weight_decay,
            ))
        if soap_params:
            optimizers.append(SOAPOptimizer(
                soap_params,
                lr=soap_learning_rate,
                betas=soap_betas,
                eps=soap_eps,
                weight_decay=soap_weight_decay,
                precondition_freq=soap_precondition_freq,
                max_precondition_dim=soap_max_precondition_dim,
            ))
        return optimizers

    def synthetic_sft_refinement_phase(
        self,
        generated_data: Iterable[Any],
        seq_len: int = 1152,
        alpha_diff: float = 0.0,
        shuffle_seed: Optional[int] = 0,
        *,
        dpo_beta: float = 0.1,
        dpo_label_smoothing: float = 0.0,
        muon_learning_rate: float = 0.003,
        muon_momentum: float = 0.9,
        muon_nesterov: bool = True,
        muon_ns_steps: int = 3,
        muon_weight_decay: float = 0.0,
        soap_learning_rate: float = 1e-4,
        soap_betas: Tuple[float, float] = (0.9, 0.95),
        soap_eps: float = 1e-8,
        soap_weight_decay: float = 0.0,
        soap_precondition_freq: int = 2,
        soap_max_precondition_dim: int = 512,
        gradient_clip_norm: float = 1.0,
    ) -> List[Dict[str, Any]]:
        # seq_len defaults to 1152 to match the SFT phase (Owner iter-2: raised 512->1152 so trace-enriched DPO
        # chosen/rejected (up to 1031 tokens) fit; a truncated DPO pair inverts the preference contrast).
        # The previous default of 32 truncated realistic harvested prompts (instruction
        # + error log + boilerplate is reliably > 32 tokens) to the prompt span alone,
        # so _response_only_labels masked away the ENTIRE window for both chosen and
        # rejected -> sequence_logprobs == 0 -> DPO/ORPO loss with zero gradient: the
        # advertised preference-refinement pass changed nothing.
        _validate_positive_finite("gradient_clip_norm", gradient_clip_norm)
        optimizers = self._build_refinement_optimizers(
            muon_learning_rate=muon_learning_rate,
            muon_momentum=muon_momentum,
            muon_nesterov=muon_nesterov,
            muon_ns_steps=muon_ns_steps,
            muon_weight_decay=muon_weight_decay,
            soap_learning_rate=soap_learning_rate,
            soap_betas=soap_betas,
            soap_eps=soap_eps,
            soap_weight_decay=soap_weight_decay,
            soap_precondition_freq=soap_precondition_freq,
            soap_max_precondition_dim=soap_max_precondition_dim,
        )
        dpo_criterion = DPOLoss(
            beta=dpo_beta, label_smoothing=dpo_label_smoothing)
        orpo_criterion = ORPOLoss(lambda_or=0.1)
        _validate_alpha_diff(alpha_diff)  # codex MED-2: reject NaN/inf/negative before the gate
        if alpha_diff > 0.0:
            # axis-C 2b gate (c-strict/sp doctrine, same as the SFT path): VISIBILITY warn + STRUCTURAL
            # fail-close. alpha_diff>0 weights the DPO/ORPO loss by per-pair difficulty, but the signals are POC.
            _LOG.warning(
                "axis-C DPO curriculum ACTIVE (alpha_diff=%.3f): per-pair difficulty weighting on the DPO/ORPO "
                "loss, but compute_difficulty signals are still POC heuristics. Harden before production use.",
                alpha_diff)
            if not _alpha_diff_curriculum_unlocked():
                raise RuntimeError(
                    "axis-C DPO curriculum (alpha_diff>0) is LOCKED pending compute_difficulty hardening. Set "
                    "ALPHA_DIFF_EXPERIMENTAL=1 to unlock for measurement runs, or PHASE4_DIFFICULTY_HARDENED=1 "
                    "once the signals are hardened (HARDENED subsumes EXPERIMENTAL).")
        history = []
        self.model.train()

        def make_checked_preference_batch(prompt, chosen, rejected, difficulty=None):
            trunc_before = int(getattr(self, "sft_truncation_count", 0) or 0)
            batch = self.make_preference_batch(
                prompt,
                chosen,
                rejected,
                seq_len=seq_len,
                difficulty=difficulty,
            )
            trunc_after = int(getattr(self, "sft_truncation_count", 0) or 0)
            trunc_delta = trunc_after - trunc_before
            if trunc_delta > 0:
                raise RuntimeError(
                    "Preference truncation REFUSED in "
                    "synthetic_sft_refinement_phase: "
                    f"{trunc_delta} prompt+chosen/rejected sequence(s) "
                    f"exceeded seq_len={seq_len} and would train on sliced "
                    "preference targets. Raise seq_len or shorten the pair.")
            return batch

        for item in _deterministically_shuffled(
                generated_data, shuffle_seed, label="refinement_shuffle_seed"):
            if isinstance(item, PreferenceBatch):
                batch = item
            elif isinstance(item, dict) and "chosen" in item and "rejected" in item:
                # Harvested self-correction pair (see load_preference_pairs): the
                # corrected response is `chosen`, the failed attempt `rejected`.
                prompt = item.get("prompt", "")
                # Guard the degenerate case: if the prompt alone fills the window the
                # response is fully masked and the pair is a silent no-op -- skip it
                # loudly rather than spend a zero-gradient step on it.
                if self._prompt_token_len(prompt) >= seq_len:
                    print(
                        f"[refinement] skipping pair: prompt occupies the full {seq_len}-token "
                        "window, leaving no response tokens to score.",
                        file=sys.stderr,
                    )
                    continue
                batch = make_checked_preference_batch(
                    prompt,
                    item["chosen"],
                    item["rejected"],
                    difficulty=item.get("difficulty"),
                )
            else:
                prompt = str(item)
                pair = rejection_sample_pair(prompt, self.generate_rollouts(prompt), self.judge)
                if pair is None:
                    continue
                batch = make_checked_preference_batch(
                    pair["prompt"],
                    pair["chosen"],
                    pair["rejected"],
                )
            batch = self._move_preference_batch(batch)
            for optimizer in optimizers:
                optimizer.zero_grad()
            chosen_logits = self.forward_logits(batch.chosen_input_ids, batch.chosen_attention_mask)
            rejected_logits = self.forward_logits(batch.rejected_input_ids, batch.rejected_attention_mask)
            # Causal alignment: logits[t] predict token t+1, so shift logits/labels/masks
            # before scoring -- exactly as cold_start_sft_phase and the RL phases do. Without
            # this the preference log-probs (DPO) and the ORPO SFT term are off by one.
            sc_logits, sc_labels = chosen_logits[:, :-1, :], batch.chosen_labels[:, 1:]
            sr_logits, sr_labels = rejected_logits[:, :-1, :], batch.rejected_labels[:, 1:]
            sc_mask = None if batch.chosen_attention_mask is None else batch.chosen_attention_mask[:, 1:]
            sr_mask = None if batch.rejected_attention_mask is None else batch.rejected_attention_mask[:, 1:]
            if self.ref_model is not None:
                with torch.no_grad():
                    ref_chosen_logits = self.ref_model(batch.chosen_input_ids, batch.chosen_attention_mask)[:, :-1, :]
                    ref_rejected_logits = self.ref_model(batch.rejected_input_ids, batch.rejected_attention_mask)[:, :-1, :]
                policy_chosen = sequence_logprobs(sc_logits, sc_labels, sc_mask)
                policy_rejected = sequence_logprobs(sr_logits, sr_labels, sr_mask)
                ref_chosen = sequence_logprobs(ref_chosen_logits, sc_labels, sc_mask)
                ref_rejected = sequence_logprobs(ref_rejected_logits, sr_labels, sr_mask)
                loss, metrics = dpo_criterion(policy_chosen, policy_rejected, ref_chosen, ref_rejected)
                metrics = {**metrics, "objective": "dpo"}
            else:
                loss, metrics = orpo_criterion(
                    sc_logits, sc_labels, sr_logits, sr_labels, sc_mask, sr_mask,
                )
                metrics = {**metrics, "objective": "orpo"}
            # axis-C 2b (agent T01:25Z): per-pair difficulty WEIGHTING (worst-group DRO is a no-op on the
            # per-pair DPO substrate). Extracted to _apply_difficulty_weight for a direct multiplier test (F3).
            loss = self._apply_difficulty_weight(loss, batch, alpha_diff)
            loss = loss + cast(Any, self.model).consume_moe_aux()  # MoE load-balance (no-op when dense)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), float(gradient_clip_norm))
            for optimizer in optimizers:
                optimizer.step()
            history.append({**metrics, "loss": loss.detach()})
        return history

    def mixed_rl_generalization_phase(
        self,
        mixed_prompts: Iterable[str],
        context_curriculum: Sequence[int] = (64, 128, 256),
    ) -> List[Dict[str, Any]]:
        criterion = DualClipPPOLoss(epsilon=0.2, c=3.0)
        optimizer = torch.optim.AdamW(self.trainable_parameters(), lr=1e-5)
        history = []
        self.model.train()
        prompts = list(mixed_prompts)
        for max_seq_len in context_curriculum:
            # Clamp to the model's actual context capacity (not a hard-coded 64) so the
            # documented (64, 128, 256) progressive-context curriculum actually grows.
            # The previous `min(max_seq_len, 64)` trained every stage at 64 tokens, so
            # the 128/256 stages added no context and the logged context_length lied.
            model = cast(Any, self.model)
            seq_len = min(max_seq_len, model.seq_len)
            for prompt in prompts:
                candidates = self.generate_rollouts(prompt, group_size=3)
                # Restore train mode after generate_rollouts' eval() flip (see
                # reasoning_rl_exploration_phase; audit MEDIUM — MoE aux gating).
                self.model.train()
                judge_result = self.judge.score(prompt, candidates)
                encoded = [self.encode_text(f"{prompt}\n{candidate}", seq_len=seq_len) for candidate in candidates]
                input_ids = torch.stack([item[0] for item in encoded]).to(self.device)
                attention_mask = torch.stack([item[1] for item in encoded]).to(self.device)
                # Response-only labels (mask the shared prompt span), so the policy
                # logprob scores the candidate's tokens, not the prompt.
                labels = self._response_only_labels(
                    prompt, input_ids, attention_mask,
                    [f"{prompt}\n{candidate}" for candidate in candidates])
                optimizer.zero_grad()
                logits = self.forward_logits(input_ids, attention_mask)
                # Causal alignment: logits[t] predict token t+1, so shift before scoring.
                token_logps = gather_token_logprobs(logits[:, :-1, :], labels[:, 1:])
                logps = token_logps.unsqueeze(0)
                old_logps = logps.detach()
                # F1 (codex): the PPO action mask must be RESPONSE-ONLY (labels != IGNORE_INDEX), NOT the
                # attention mask -- which includes the prompt span and dilutes the PPO denominator + metrics
                # with zero-gradient prompt positions. Matches the GRPO phase's response-only mask.
                action_mask_shifted = labels[:, 1:].ne(IGNORE_INDEX).unsqueeze(0)
                rewards = torch.tensor(judge_result.scores, dtype=logps.dtype, device=self.device)
                # Normalize advantages to unit scale (DualClipPPO does not normalize
                # internally); mirrors GRPOLoss's (r - mean) / std.clamp_min(eps).
                adv_std = rewards.std(unbiased=False).clamp_min(1e-8)
                advantages = ((rewards - rewards.mean()) / adv_std).unsqueeze(0)
                loss, metrics = criterion(logps, old_logps, advantages, action_mask=action_mask_shifted)
                loss = loss + cast(Any, self.model).consume_moe_aux()  # MoE load-balance (no-op when dense)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)  # M2: bound the step (stability)
                optimizer.step()
                # Report the EFFECTIVE seq_len actually trained, not the curriculum target
                # (which may exceed model capacity); `target_seq_len` keeps the schedule visible.
                history.append({**metrics, "loss": loss.detach(),
                                "context_length": seq_len, "target_seq_len": max_seq_len})
        return history


def _metric_to_float(value: Any) -> Any:
    if torch.is_tensor(value):
        if value.numel() == 1:
            return round(float(value.detach().cpu().item()), 6)
        return value.detach().cpu().tolist()
    return value


def print_metrics(title: str, metrics: Dict[str, Any]) -> None:
    printable = {key: _metric_to_float(value) for key, value in metrics.items()}
    print(f"{title}: {printable}")


def print_latest_metrics(title: str, history: List[Dict[str, Any]]) -> None:
    if history:
        print_metrics(title, history[-1])
    else:
        print_metrics(title, {"steps": 0, "skipped": True})


def naive_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool = False) -> torch.Tensor:
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(q.size(-1))
    if causal:
        tokens = q.size(-2)
        keys = k.size(-2)
        causal_mask = torch.arange(keys, device=q.device).view(1, 1, 1, keys) <= torch.arange(tokens, device=q.device).view(1, 1, tokens, 1)
        scores = scores.masked_fill(~causal_mask, -float("inf"))
    return torch.softmax(scores, dim=-1) @ v


def run_self_tests() -> None:
    torch.manual_seed(7)
    logits = torch.randn(2, 3, 5)
    labels = torch.tensor([[1, 2, 3], [3, 4, IGNORE_INDEX]])
    logps = sequence_logprobs(logits, labels)
    assert logps.shape == (2,)

    sft_go = SFTGOLoss(alpha=0.5, num_groups=1)
    group_ids = torch.zeros_like(labels)
    loss, metrics = sft_go(logits, labels, group_ids=group_ids)
    ce = masked_mean(cross_entropy_per_token(logits, labels), labels.ne(IGNORE_INDEX))
    assert torch.allclose(loss, ce, atol=1e-6), (loss, ce, metrics)

    dpo = DPOLoss(beta=0.1)
    base_loss, _ = dpo(torch.tensor([0.0]), torch.tensor([0.0]), torch.tensor([0.0]), torch.tensor([0.0]))
    better_loss, _ = dpo(torch.tensor([1.0]), torch.tensor([0.0]), torch.tensor([0.0]), torch.tensor([0.0]))
    assert better_loss < base_loss

    orpo = ORPOLoss(lambda_or=0.1)
    chosen_logits = torch.randn(1, 4, 8)
    rejected_logits = torch.randn(1, 4, 8)
    pref_labels = torch.tensor([[1, 2, 3, 4]])
    orpo_loss, orpo_metrics = orpo(chosen_logits, pref_labels, rejected_logits, pref_labels)
    assert orpo_loss.isfinite() and "or_loss" in orpo_metrics

    grpo = GRPOLoss()
    grpo_loss, grpo_metrics = grpo(
        torch.zeros(1, 4),
        torch.zeros(1, 4),
        torch.tensor([[1.0, 2.0, 3.0, 4.0]]),
        ref_logprobs=torch.zeros(1, 4),
    )
    assert grpo_loss.isfinite()
    assert abs(float(grpo_metrics["advantage_mean"])) < 1e-6

    dual = DualClipPPOLoss()
    dual_loss, dual_metrics = dual(torch.zeros(1, 2), torch.zeros(1, 2), torch.tensor([[1.0, -2.0]]))
    assert dual_loss.isfinite() and "dual_clip_fraction" in dual_metrics

    q = torch.randn(2, 2, 5, 4)
    k = torch.randn(2, 2, 5, 4)
    v = torch.randn(2, 2, 5, 4)
    tiled = tiled_scaled_dot_product_attention(q, k, v, block_size=2, causal=True)
    naive = naive_attention(q, k, v, causal=True)
    assert torch.allclose(tiled, naive, atol=1e-5), (tiled - naive).abs().max()

    matrix_param = torch_nn.Parameter(torch.randn(3, 5))
    muon = MuonOptimizer([matrix_param], lr=0.01, ns_steps=2)
    matrix_param.grad = torch.randn_like(matrix_param)
    muon.step()
    assert "momentum_buffer" in muon.state[matrix_param]

    soap_param = torch_nn.Parameter(torch.randn(4, 4))
    soap = SOAPOptimizer([soap_param], lr=0.001, precondition_freq=1)
    soap_param.grad = torch.randn_like(soap_param)
    soap.step()
    assert "left_preconditioner" in soap.state[soap_param]

    adapter_model = TinyLanguageModel(vocab_size=32, d_model=16, num_heads=4)
    adapter_count = inject_lora_adapters(adapter_model, rank=2, alpha=4.0)
    trainable, total = count_trainable_parameters(adapter_model)
    # q_proj + v_proj per block (n_layers blocks) + the lm_head.
    assert adapter_count == 2 * adapter_model.n_layers + 1
    assert 0 < trainable < total


def main() -> int:
    _require_torch()
    torch.manual_seed(11)
    run_self_tests()
    print("Self-tests passed.")

    trainer = create_train_from_scratch_trainer(
        TrainingRunConfig(mode="scratch", vocab_size=128, d_model=48, num_heads=4)
    )
    print_metrics("Train-from-scratch parameter report", trainer.parameter_report())

    sft_history = trainer.cold_start_sft_phase(
        [
            trainer.make_sft_batch(
                [
                    "Solve 2 + 2. The answer is 4.",
                    "Solve 3 + 5. The answer is 8.",
                ],
                seq_len=40,
            )
        ]
    )
    print_latest_metrics("SFT-GO", sft_history)

    prompts = ["Solve 2 + 2. Expected: 4", "Solve 3 + 5. Expected: 8"]
    grpo_history = trainer.reasoning_rl_exploration_phase(prompts)
    print_latest_metrics("GRPO", grpo_history)

    dpo_history = trainer.synthetic_sft_refinement_phase(prompts)
    print_latest_metrics("DPO refinement", dpo_history)

    orpo_model = TinyLanguageModel(vocab_size=128, d_model=48, num_heads=4)
    orpo_trainer = ReasoningModelTrainer(orpo_model)
    orpo_history = orpo_trainer.synthetic_sft_refinement_phase(["Solve 4 + 4. Expected: 8"])
    print_latest_metrics("ORPO refinement", orpo_history)

    adapter_base = TinyLanguageModel(vocab_size=128, d_model=48, num_heads=4)
    adapter_trainer = create_adapter_retrain_trainer(
        adapter_base,
        TrainingRunConfig(
            mode="adapter",
            vocab_size=128,
            d_model=48,
            num_heads=4,
            adapter_rank=4,
            adapter_alpha=8.0,
        ),
    )
    print_metrics("Adapter retrain parameter report", adapter_trainer.parameter_report())
    adapter_history = adapter_trainer.synthetic_sft_refinement_phase(["Solve 5 + 5. Expected: 10"])
    print_latest_metrics("Adapter DPO refinement", adapter_history)

    ppo_history = trainer.mixed_rl_generalization_phase(["Solve 6 + 1. Expected: 7"], context_curriculum=(64, 128))
    print_latest_metrics("Dual-Clip PPO", ppo_history)

    print("Pipeline execution successful. Reference math is implemented and smoke-tested.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
