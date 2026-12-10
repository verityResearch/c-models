"""Byte-level BPE tokenizer (GPT-2-style; exported later as a gpt2 GGUF vocab) for gem_pipeline."""
from __future__ import annotations
import operator
import os
import warnings
from typing import Iterable, List, Sequence
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders

# The first five IDs are an immutable checkpoint compatibility contract.  New
# tokenizers append the Hugging Face-style read aliases at IDs 5/6.  Existing
# five-special tokenizer files remain valid without changing their serialized
# vocabulary. Alias normalization for legacy files happens at converter/parser
# boundaries; rewriting text inside this tokenizer would diverge from GGUF.
LEGACY_SPECIAL_TOKENS = (
    "<pad>", "<bos>", "<eos>", "<thought>", "</thought>",
)
THINK_ALIAS_TOKENS = ("<think>", "</think>")
SPECIAL_TOKENS = (*LEGACY_SPECIAL_TOKENS, *THINK_ALIAS_TOKENS)


def _validate_special_token_contract(tk: Tokenizer, source: str) -> None:
    """Validate either the legacy 0..4 or appended-alias 0..6 schema.

    Partial, reordered, or ordinary-BPE aliases fail closed; accepting those
    would make the same spelling tokenize differently from the declared
    special-token contract.
    """
    for expected, token in enumerate(LEGACY_SPECIAL_TOKENS):
        actual = tk.token_to_id(token)
        if actual != expected:
            raise ValueError(
                f"tokenizer at {source!r}: {token!r} has id={actual} "
                f"expected {expected}; not gem_pipeline-trained"
            )

    alias_ids = tuple(tk.token_to_id(token) for token in THINK_ALIAS_TOKENS)
    if alias_ids == (None, None):
        return
    expected_alias_ids = tuple(
        range(len(LEGACY_SPECIAL_TOKENS), len(SPECIAL_TOKENS)))
    if alias_ids != expected_alias_ids:
        raise ValueError(
            f"tokenizer at {source!r}: think alias token contract has ids="
            f"{alias_ids}, expected both absent for a legacy tokenizer or "
            f"{expected_alias_ids}; not gem_pipeline-trained"
        )
    added_tokens = tk.get_added_tokens_decoder()
    # The equality check above proves the discovered optional IDs match this
    # canonical integer tuple.  Iterate the canonical tuple so current
    # tokenizers type information cannot leak ``None`` into the decoder lookup.
    for token, token_id in zip(THINK_ALIAS_TOKENS, expected_alias_ids):
        added = added_tokens.get(token_id)
        if (
            added is None
            or added.content != token
            or added.single_word
            or added.lstrip
            or added.rstrip
            or added.normalized
            or not added.special
        ):
            raise ValueError(
                f"tokenizer at {source!r}: think alias token contract requires "
                f"{token!r} at id={token_id} to be an exact atomic AddedToken "
                "(single_word/lstrip/rstrip/normalized=false, special=true); "
                "not gem_pipeline-trained"
            )


class _ReadOnlyTokenizer:
    """Compatibility view over a tokenizer whose vocabulary must stay fixed.

    ``tokenizers.Tokenizer`` deliberately exposes mutators such as
    ``add_tokens`` and ``train_from_iterator``.  Keeping that object at
    ``ReasoningTokenizer._tk`` therefore lets otherwise-unrelated code make
    cached vocabulary bounds stale.  This narrow view exposes only operations
    used by repository consumers.  The operational backend remains private so
    mutation through the compatibility attribute cannot affect encoding.
    """

    # ``__dict__`` keeps unittest.mock instrumentation possible without
    # exposing the wrapped backend or any vocabulary mutator.
    __slots__ = ("__backend", "__dict__")

    def __init__(self, backend: Tokenizer):
        self.__backend = backend

    def decode(self, ids: List[int], *, skip_special_tokens: bool = True) -> str:
        return self.__backend.decode(
            ids, skip_special_tokens=skip_special_tokens)

    def encode(self, text: str, *, add_special_tokens: bool = True):
        return self.__backend.encode(
            text, add_special_tokens=add_special_tokens)

    def encode_batch(
        self,
        texts: List[str],
        *,
        add_special_tokens: bool = True,
    ):
        return self.__backend.encode_batch(
            texts, add_special_tokens=add_special_tokens)

    def get_vocab_size(self, with_added_tokens: bool = True) -> int:
        return self.__backend.get_vocab_size(
            with_added_tokens=with_added_tokens)

    def save(self, path: str, pretty: bool = True) -> None:
        self.__backend.save(path, pretty=pretty)

    def token_to_id(self, token: str) -> int | None:
        return self.__backend.token_to_id(token)

    def to_str(self, pretty: bool = False) -> str:
        return self.__backend.to_str(pretty=pretty)


class ReasoningTokenizer:
    """Immutable-vocabulary wrapper around a trained ``Tokenizer``.

    This wrapper clones the supplied backend at construction and exposes only a
    read-only compatibility view.  Caching vocabulary size and control-token
    IDs is therefore safe even if callers later mutate their original backend
    or try to mutate the historical ``_tk`` attribute.
    """

    def __init__(self, tk: Tokenizer):
        # Per sp T09:40Z 57th-pass Pass E C1 CRITICAL (Tier 1a instance-type):
        # pre-fix __init__ accepted any value (None / str / dict / int) →
        # failure cascaded to first encode/decode call. Validate at boundary.
        if not isinstance(tk, (Tokenizer, _ReadOnlyTokenizer)):
            raise TypeError(
                f"ReasoningTokenizer: tk must be a tokenizers.Tokenizer instance, "
                f"got {type(tk).__name__} (Pass E Tier 1a type-completeness; sp 57th)")
        # Tokenizer is mutable and the public constructor previously retained
        # the caller's object. A later caller-side add_tokens() made cached
        # bounds stale. JSON round-trip is the backend's supported exact clone
        # surface and detaches this immutable wrapper from that external owner.
        self.__backend = Tokenizer.from_str(tk.to_str())
        _validate_special_token_contract(
            self.__backend, "<tokenizer backend>")
        self._has_native_think_tokens = (
            self.__backend.token_to_id("<think>"),
            self.__backend.token_to_id("</think>"),
        ) == (5, 6)
        # Keep read-only compatibility for exporter/tests that inspect the
        # serialized vocabulary.  Operational methods use __backend directly;
        # _tk cannot grow it or alter encode/decode configuration.
        self.__view = _ReadOnlyTokenizer(self.__backend)
        # Cache size so decode's range guard does not cross the Python/Rust
        # boundary for every decoded sequence. Direct mutation of the private
        # clone remains unsupported; construct a fresh wrapper instead.
        self._vocab_size = self.__backend.get_vocab_size()
        # Precompute the CONTROL token ids ONCE (decode() filters these every call; recomputing
        # three token_to_id() lookups + a set per call was pure per-call overhead). token_to_id
        # returns Optional[int]; drop any missing so the set stays int-only and robust to a
        # hand-edited/partial tokenizer (a missing special just makes its filtering a no-op).
        self._control_ids = {tid for tid in (
            self.__backend.token_to_id("<pad>"),
            self.__backend.token_to_id("<bos>"),
            self.__backend.token_to_id("<eos>"),
        ) if tid is not None}

    @classmethod
    def train(cls, corpus: Iterable[str], vocab_size: int = 4096) -> "ReasoningTokenizer":
        # Per sp T09:40Z 57th-pass Pass E H1 + H2 + M1-bool (Tier 1a + Tier 2):
        #   H1: corpus None not validated → BpeTrainer obscure failure
        #   H2: vocab_size negative not validated → silently passed to BpeTrainer
        if corpus is None:
            raise ValueError("ReasoningTokenizer.train: corpus must be non-None iterable of strings "
                             "(Pass E Tier 1a; sp 57th)")
        if isinstance(corpus, (str, bytes)):
            # codex 10-pass residual: a bare str/bytes is iterable -> trains over individual CHARACTERS instead
            # of strings (a likely caller mistake -- the same bare-string-container class as the run_grpo
            # prompts pool). Require a non-str iterable of strings.
            raise ValueError(f"ReasoningTokenizer.train: corpus must be an iterable of strings, not a bare "
                             f"{type(corpus).__name__} (which would train over individual characters)")
        if isinstance(vocab_size, bool) or not isinstance(vocab_size, int):
            raise TypeError(f"ReasoningTokenizer.train: vocab_size must be int, "
                            f"got {type(vocab_size).__name__} (Pass E Tier 1a; bool ⊂ int gotcha)")
        if vocab_size < 1:
            raise ValueError(f"ReasoningTokenizer.train: vocab_size must be >= 1, got {vocab_size} "
                             f"(Pass E Tier 2 range-completeness; sp 57th)")
        # Byte-level BPE needs a token for all 256 bytes (no OOV) plus the specials, so the real
        # floor is 256 + len(SPECIAL_TOKENS). A request below that floor is honored UP to the
        # floor -- warn so the caller knows .vocab_size will NOT match the requested value.
        byte_level_floor = len(SPECIAL_TOKENS) + 256
        effective_vocab_size = max(vocab_size, byte_level_floor)
        if vocab_size < byte_level_floor:
            warnings.warn(
                f"ReasoningTokenizer.train: requested vocab_size={vocab_size} is below the byte-level "
                f"floor {byte_level_floor} ({len(SPECIAL_TOKENS)} specials + 256 bytes); using "
                f"{effective_vocab_size} so every byte has a token. The resulting .vocab_size will be "
                f">= {byte_level_floor}, not the requested value.",
                stacklevel=2,
            )
        tk = Tokenizer(models.BPE(unk_token=None))
        tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tk.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=effective_vocab_size,
            special_tokens=list(SPECIAL_TOKENS),
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),  # all 256 bytes -> no OOV
            show_progress=False,
        )
        def _strings_only(it):
            # codex MED-HIGH: validate each corpus ELEMENT is a string AS train_from_iterator consumes it --
            # lazy, so a streaming/generator corpus isn't materialized; a non-str element otherwise reaches
            # BpeTrainer as an obscure failure. Same element contract as the run_grpo prompts pool.
            for i, item in enumerate(it):
                if not isinstance(item, str):
                    raise TypeError(f"ReasoningTokenizer.train: corpus element {i} must be a string, got "
                                    f"{type(item).__name__}")
                yield item
        tk.train_from_iterator(_strings_only(corpus), trainer=trainer)
        return cls(tk)

    @classmethod
    def load(cls, path: str | bytes | os.PathLike[str] | os.PathLike[bytes]) -> "ReasoningTokenizer":
        # Per sp T09:40Z 57th-pass Pass E H3 (Tier 1a): path=None pre-fix would
        # `str(None) == "None"` → load file named "None" silently. Reject at entry.
        if path is None or not isinstance(path, (str, bytes, os.PathLike)):
            raise ValueError(f"ReasoningTokenizer.load: path must be str/bytes/PathLike, got "
                             f"{type(path).__name__} (Pass E Tier 1a; sp 57th)")
        path = os.fsdecode(path)  # codex MED: a bytes path -> str(bytes) is the mangled repr "b'...'"; fsdecode
        #                           decodes it to the correct str (str/PathLike pass through unchanged).
        try:
            tk = Tokenizer.from_file(str(path))
        except Exception as exc:
            raise ValueError(
                f"tokenizer at {str(path)!r} is not valid tokenizer JSON: "
                f"{exc}") from exc
        _validate_special_token_contract(tk, str(path))
        return cls(tk)

    @classmethod
    def from_bytes(
        cls,
        payload: bytes | bytearray | memoryview,
        *,
        source: str = "<held tokenizer bytes>",
    ) -> "ReasoningTokenizer":
        """Load detached tokenizer JSON without reopening a mutable path."""
        if not isinstance(payload, (bytes, bytearray, memoryview)):
            raise TypeError(
                "ReasoningTokenizer.from_bytes: payload must be bytes-like, got "
                f"{type(payload).__name__}")
        try:
            text = bytes(payload).decode("utf-8")
            tk = Tokenizer.from_str(text)
        except Exception as exc:
            raise ValueError(
                f"tokenizer at {source!r} is not valid tokenizer JSON: {exc}") from exc
        _validate_special_token_contract(tk, source)
        return cls(tk)

    def save(self, path: str | bytes | os.PathLike[str] | os.PathLike[bytes]) -> None:
        # Per sp T09:40Z 57th-pass Pass E H4 (Tier 1a): path=None pre-fix would
        # `str(None) == "None"` → save to wrong filename. Reject at entry.
        if path is None or not isinstance(path, (str, bytes, os.PathLike)):
            raise ValueError(f"ReasoningTokenizer.save: path must be str/bytes/PathLike, got "
                             f"{type(path).__name__} (Pass E Tier 1a; sp 57th)")
        path = os.fsdecode(path)  # codex MED: bytes -> correct str path (not the mangled str(bytes) repr)
        self.__backend.save(str(path))

    def encode(self, text: str, add_special: bool = False) -> List[int]:
        # Per sp T09:40Z 57th-pass Pass E H5 + M1:
        #   H5: text=None → self._tk.encode(None, ...) crashes opaquely; reject at entry
        #   M1: add_special=non-bool (bool ⊂ int gotcha edge: True/False already handled,
        #       but 1/0/2/"yes" would silently work) — reject explicit non-bool
        if not isinstance(text, str):
            raise TypeError(f"ReasoningTokenizer.encode: text must be str, got "
                            f"{type(text).__name__} (Pass E Tier 1a; sp 57th)")
        if not isinstance(add_special, bool):
            raise TypeError(f"ReasoningTokenizer.encode: add_special must be bool, got "
                            f"{type(add_special).__name__} (Pass E Tier 1a; bool ⊂ int gotcha)")
        ids = self.__backend.encode(text, add_special_tokens=False).ids
        if add_special:
            ids = [self.bos_id] + ids + [self.eos_id]
        return ids

    def encode_offsets(self, text: str) -> List[tuple[int, int]]:
        """Character spans for the same full-text tokens returned by encode."""
        if not isinstance(text, str):
            raise TypeError("ReasoningTokenizer.encode_offsets: text must be str")
        return self.__backend.encode(text, add_special_tokens=False).offsets

    def encode_batch(
        self,
        texts: Sequence[str],
        add_special: bool = False,
    ) -> List[List[int]]:
        """Encode a string batch through the tokenizer's native parallel path.

        This is semantically identical to ``[encode(text) for text in texts]``;
        it only avoids repeated Python/Rust crossings during SFT batch
        materialization.  Keep the public validation aligned with :meth:`encode`
        so a bare string cannot be mistaken for a batch of one-character rows.
        """
        if isinstance(texts, (str, bytes)):
            raise TypeError(
                "ReasoningTokenizer.encode_batch: texts must be a sequence of "
                f"strings, not a bare {type(texts).__name__}"
            )
        try:
            batch = list(texts)
        except TypeError as exc:
            raise TypeError(
                "ReasoningTokenizer.encode_batch: texts must be an iterable of "
                "strings"
            ) from exc
        for index, text in enumerate(batch):
            if not isinstance(text, str):
                raise TypeError(
                    "ReasoningTokenizer.encode_batch: "
                    f"texts[{index}] must be str, got {type(text).__name__}"
                )
        if not isinstance(add_special, bool):
            raise TypeError(
                "ReasoningTokenizer.encode_batch: add_special must be bool, got "
                f"{type(add_special).__name__}"
            )

        encoded = self.__backend.encode_batch(batch, add_special_tokens=False)
        ids_batch = [encoding.ids for encoding in encoded]
        if add_special:
            bos_id = self.bos_id
            eos_id = self.eos_id
            ids_batch = [[bos_id, *ids, eos_id] for ids in ids_batch]
        return ids_batch

    def decode(self, ids: List[int]) -> str:
        # Per sp T03:28Z 20th-pass NEW CRITICAL: filter ONLY CONTROL tokens
        # (pad/bos/eos) to match c-strict GGUF decoder behavior (CONTROL tokens
        # are SUPPRESSED in c-strict server mode by default; USER_DEFINED
        # tokens like <thought>/</thought> are PRESERVED).
        # Pre-fix asymmetry: Python evaluator saw literal "<eos>" in decoded
        # strings; c-strict deployment suppressed it → same token sequence →
        # DIFFERENT decoded strings between Python evaluator + c-strict
        # deployment. Phase 4 A/B measurements (gated on c-strict MED rewrite)
        # would have included this asymmetry as confound rather than signal.
        #
        # NOTE: skip_special_tokens=True drops ALL added_tokens (CONTROL +
        # USER_DEFINED both), which would also drop <thought>/</thought> and
        # break round-trip semantics on reasoning-bracketed text. The
        # explicit-filter approach matches c-strict's CONTROL-only behavior
        # without collateral USER_DEFINED loss.
        #
        # Per export_gguf.py:31-36 + :38-54: <pad>, <bos>, <eos> are CONTROL;
        # <thought>, </thought> are USER_DEFINED.
        #
        # Per sp T09:40Z 57th-pass Pass E C2 CRITICAL (Tier 1a; ids type+element):
        # pre-fix ids=None would crash at `[i for i in ids]` with TypeError;
        # non-int elements crash at `i not in control_ids` set comparison.
        # Reject at entry (public generation API; silent type violations).
        if ids is None or not isinstance(ids, (list, tuple)):
            raise ValueError(f"ReasoningTokenizer.decode: ids must be list/tuple of ints, got "
                             f"{type(ids).__name__} (Pass E Tier 1a C2 CRITICAL; sp 57th)")
        # M3 (Tier 2 range): token-IDs out of [0, vocab_size) would be invalid downstream.
        # Accept anything usable as an integer index EXCEPT bool -- Python int, numpy integer
        # scalars, and 0-d integer torch/numpy tensors all implement __index__, so operator.index
        # normalizes them to a Python int (float/str/None still raise). Callers commonly pass
        # model/np ids; the old strict `isinstance(_id, int)` rejected that interop for zero
        # safety gain. The upper bound REQUIRES the model LM-head vocab == tokenizer vocab: pad
        # the model vocab TO the tokenizer size, never beyond, or a legit-sampled id raises here.
        vocab_size_local = self._vocab_size
        normalized_ids: List[int] = []
        for _i, _id in enumerate(ids):
            # bool ⊂ int AND bool implements __index__, so exclude it explicitly first.
            if isinstance(_id, bool):
                raise ValueError(f"ReasoningTokenizer.decode: ids[{_i}] must be an integer, got bool "
                                 f"(Pass E Tier 1a; bool ⊂ int gotcha)")
            try:
                _id = operator.index(_id)
            except TypeError:
                raise ValueError(f"ReasoningTokenizer.decode: ids[{_i}] must be an integer, got "
                                 f"{type(_id).__name__} (Pass E Tier 1a; bool ⊂ int gotcha)") from None
            if _id < 0 or _id >= vocab_size_local:
                raise ValueError(f"ReasoningTokenizer.decode: ids[{_i}]={_id} out of range "
                                 f"[0, {vocab_size_local}) (Pass E Tier 2 range; sp 57th M3)")
            normalized_ids.append(_id)
        # Control ids (<pad>/<bos>/<eos>) are precomputed ONCE in __init__ (self._control_ids)
        # instead of re-resolving three token_to_id() lookups + a set on every decode() call.
        # Filtering them matches c-strict's CONTROL-suppression while skip_special_tokens=False
        # preserves USER_DEFINED <thought>/</thought>. A missing special is a harmless no-op
        # filter; the load-bearing None guard is the property-side ValueError in _special_token_id.
        filtered = [i for i in normalized_ids if i not in self._control_ids]
        return self.__backend.decode(filtered, skip_special_tokens=False)

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    @property
    def has_native_think_tokens(self) -> bool:
        """Whether this immutable vocabulary owns atomic alias IDs 5/6."""
        return self._has_native_think_tokens

    @property
    def _tk(self) -> _ReadOnlyTokenizer:
        """Read-only compatibility view of the fixed tokenizer backend."""
        return self.__view

    def _special_token_id(self, name: str) -> int:
        """Resolve a special-token name to its ID with a LOUD failure on missing.

        Per sp T05:15Z 31st-pass + 4 consecutive direct-read confirmations
        (28th-31st HIGH still-open): `token_to_id()` returns Optional[int]
        (None if token missing). Pre-fix properties returned the bare Optional,
        violating their `int` type annotation + producing downstream confusion
        (e.g., `[bos_id] + ids + [eos_id]` at encode would insert None → call
        fails opaquely; comparisons like `id == eos_id` could silently treat
        valid IDs as not-equal-to-None).

        This helper raises an actionable ValueError naming the missing token +
        the operator-friendly remediation path (rebuild the tokenizer) instead
        of returning None to a caller expecting int. Used by the pad_id /
        bos_id / eos_id properties; behavior on a sound tokenizer is
        byte-unchanged (the int passes through).
        """
        # Per sp T09:40Z 57th-pass Pass E M2 (Tier 1a): name=None/non-str
        # would crash opaquely at token_to_id. Defensive Pass E paranoia parity.
        if not isinstance(name, str):
            raise TypeError(f"ReasoningTokenizer._special_token_id: name must be str, got "
                            f"{type(name).__name__} (Pass E Tier 1a; sp 57th M2)")
        tid = self._tk.token_to_id(name)
        if tid is None:
            raise ValueError(
                f"ReasoningTokenizer: special token {name!r} missing from "
                f"vocabulary (tokenizer corrupted or built without the standard "
                f"special-token set). Rebuild via ReasoningTokenizer.train(...) "
                f"which always adds the canonical "
                f"{{<pad>, <bos>, <eos>, <thought>, </thought>}} set."
            )
        return tid

    @property
    def pad_id(self) -> int:
        return self._special_token_id("<pad>")

    @property
    def bos_id(self) -> int:
        return self._special_token_id("<bos>")

    @property
    def eos_id(self) -> int:
        return self._special_token_id("<eos>")
