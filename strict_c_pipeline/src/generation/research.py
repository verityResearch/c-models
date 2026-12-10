"""Research phase: prefetch curated grounding once per run, then generate fast.

Rather than paying a tool/web-search round-trip on every one of ~50k samples, the
research phase gathers authoritative grounding for each *category* once (≈ dozens of
calls), curates it down to verifiable anchors, and caches it. The Teacher then injects
the matching category's brief at generation time (`generate_quadruplet(grounding=...)`),
so the hot path stays on the fast non-interactive endpoint with no tools.

Backend is pluggable. By default the brief is extracted from the Teacher LLM's own
knowledge (consistency + the curation filter catches its hallucinated rule ids). Pass a
`search_fn(query) -> str` to ground it in real external sources (web search / man pages)
once the sample API exposes a tool — the curation step is backend-agnostic.
"""
import os
import re
import sys
from typing import Any, Dict, List, Optional

# Anchors that mark a snippet as *authoritative* rather than vague prose. A brief must
# carry several of these to be cached; otherwise it is discarded (or falls back to seed).
# NOTE: the function-hook (man-page API) anchor is handled SEPARATELY (via _FN_HOOK +
# _NON_ANCHOR_WORDS) so ordinary prose parentheticals don't inflate the count -- see F-R5-3.
_ANCHOR = re.compile(
    r"\b[A-Z]{3}\d{2}-C\b"          # SEI CERT C rule id, e.g. MEM35-C
    r"|\bCWE-\d+\b"                 # CWE reference
    r"|-W[a-z][\w=+-]*"             # gcc warning, e.g. -Wanalyzer-use-after-free
    r"|-f[a-z][\w=+-]*"            # gcc flag, e.g. -fanalyzer
    r"|\bISO\s*C11\b|\bC11\b|\bMISRA\b|\bPOSIX\b|\bISO/IEC\s*9899\b"
)

# --- Rule-ID VALIDITY (F-R5-1) --------------------------------------------------------
# The curation filter must reject a brief that cites a HALLUCINATED rule id, because a fake
# anchor grounds a training sample in an authority that does not exist. We use ROBUST
# STRUCTURAL validity (shape + category prefix + a generous numeric range), NOT an
# exhaustive hand-listed rule set -- an exhaustive list would itself be hallucination-prone
# and risks false-rejecting real rules as the standards evolve.

# The COMPLETE published set of SEI CERT C rule-category prefixes (rules + recommendations).
# A token shaped like AAA00-C is a valid CERT anchor only if its 3-letter prefix is one of
# these; a bad prefix (e.g. XYZ) is structurally impossible and disqualifies the brief.
CERT_C_PREFIXES = frozenset({
    "PRE", "DCL", "EXP", "INT", "FLP", "ARR", "STR", "MEM", "FIO", "ENV",
    "SIG", "ERR", "CON", "MSC", "POS", "WIN", "API",
})
# Assigned SEI CERT C rule numbers are two digits and top out in the mid-50s; 90-99 are
# treated as hallucinated placeholders. A generous ceiling (mirrors the CWE range below):
# huge headroom over the real max, but still rejects the obvious "99" sentinel.
CERT_RULE_NUM_MAX = 89
# CWE has ~1400 published entries; 1500 is a generous ceiling that still rejects CWE-9999.
CWE_MIN = 1
CWE_MAX = 1500

# Shapes used to FIND rule-id candidates to validity-check (capture prefix/number).
_CERT_SHAPE = re.compile(r"\b([A-Z]{3})(\d{2})-C\b")
_CWE_SHAPE = re.compile(r"\bCWE-(\d+)\b")

# Function-hook (man-page API) anchor: a C identifier immediately followed by a
# parenthesized argument list. Post-filtered against _NON_ANCHOR_WORDS (F-R5-3) so plain
# prose/control-flow parentheticals don't count toward MIN_ANCHORS.
_FN_HOOK = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\([^)]*\)")
# Reserved C keywords that take '(' (never function names) + common English prose words
# seen as `word(...)` in briefs. A hook whose identifier (lowercased) is one of these is
# prose or control flow, not an API anchor. Extend as new prose offenders are observed.
_NON_ANCHOR_WORDS = frozenset({
    # C control-flow / operator keywords that precede '('
    "if", "for", "while", "switch", "return", "sizeof", "do", "else", "case",
    "default", "goto", "break", "continue", "defined", "alignof", "_alignof",
    "_generic", "static_assert", "_static_assert",
    # common English prose words that appear as word(...) in a brief
    "e", "g", "eg", "ie", "etc", "example", "examples", "note", "notes",
    "see", "cf", "ref", "fig", "figure", "section", "sec", "step", "item",
    "i", "a", "an", "the",
})


def _has_hallucinated_rule_id(text: str) -> bool:
    """True if `text` carries any CERT/CWE-SHAPED anchor that FAILS structural validity.

    Only CERT/CWE-shaped tokens are checked -- an ISO-only / gcc-flag brief carries no such
    tokens and is unaffected. A single failing token disqualifies the whole brief."""
    for m in _CERT_SHAPE.finditer(text):
        prefix, number = m.group(1), int(m.group(2))
        if prefix not in CERT_C_PREFIXES or number > CERT_RULE_NUM_MAX:
            return True
    for m in _CWE_SHAPE.finditer(text):
        n = int(m.group(1))
        if n < CWE_MIN or n > CWE_MAX:
            return True
    return False


def _valid_anchors(text: str) -> set:
    """Distinct anchors that count toward MIN_ANCHORS: the authoritative CERT/CWE/flag/ISO
    anchors, plus man-page function hooks whose identifier is NOT a prose/control-flow word."""
    anchors = set(_ANCHOR.findall(text))
    for m in _FN_HOOK.finditer(text):
        if m.group(1).lower() not in _NON_ANCHOR_WORDS:
            anchors.add(m.group(0))
    return anchors

# Categories whose samples genuinely benefit from grounding. Self-verifying categories
# (their answer is its own check) are intentionally skipped -- grounding adds latency for
# no lift. Tune this set as the lift is measured per category.
DEFAULT_RESEARCH_CATEGORIES = {
    "Diagnostic-Driven Repair",
    "Undefined Behavior Cartography",
    "Security-Critical C (MISRA/CERT)",
    "Systems & POSIX",
    "String & I/O Safety",
    "Type System & Integer Semantics",
    "C11 Memory Model & Concurrency",
    "Standard Library & Numerics",
}

MIN_ANCHORS = 2


def slug(category: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", category.lower()).strip("_")


def curate(text: Any, min_anchors: int = MIN_ANCHORS) -> Optional[str]:
    """Keep a researched brief only if it is authoritative AND rule-id-clean.

    Rejects the brief when:
      * it is not a string;
      * it cites any CERT/CWE-SHAPED anchor that fails structural validity (F-R5-1) -- a
        hallucinated rule-id must never ground a training sample; or
      * it carries fewer than `min_anchors` distinct VALID anchors, where prose/control-flow
        parentheticals no longer count as man-page function hooks (F-R5-3).
    """
    if not isinstance(text, str):
        return None
    if _has_hallucinated_rule_id(text):
        return None
    anchors = _valid_anchors(text)
    if len(anchors) < min_anchors:
        return None
    # gen-audit MED: fn-hook tokens (`ident(...)`) are NOT validity-checked, so two FABRICATED
    # call-shaped tokens (`safe_copy()`, `validate_input()`) could satisfy MIN_ANCHORS with ZERO real
    # authority -- a fully-hallucinated brief grounding a training sample, the exact thing this gate
    # exists to stop. Require at least ONE VALIDATED authoritative anchor (CERT/CWE/gcc-flag/ISO); an
    # invented fn-hook can no longer, on its own, make a brief "authoritative".
    if not _ANCHOR.findall(text):
        return None
    return text.strip()


def load_grounding(category: str, cache_dir: str = "strict_c_pipeline/data/grounding") -> str:
    """Return the cached brief for a category, or '' if none (fast path -> ungrounded)."""
    path = os.path.join(cache_dir, f"{slug(category)}.md")
    if os.path.exists(path):
        with open(path, "r") as f:
            cached = f.read()
        # codex sample-gen audit (MED, 2026-07-02): re-run the SAME curation gate newly-researched
        # briefs pass. A cached brief was returned verbatim, so a stale/poisoned WebSearch/LLM brief
        # with hallucinated CERT/CWE ids, too few anchors, or injected prose was reused indefinitely
        # as generation grounding. curate() failing -> '' (ungrounded, the safe fast-path fallback).
        return curate(cached) or ""
    return ""


def grounding_for_topic(topic: str, cache_dir: str = "strict_c_pipeline/data/grounding") -> str:
    """Map a "Category: Subtopic" topic to its cached grounding brief ('' if none).

    Suitable as the orchestrator's `grounding_lookup`."""
    category = topic.split(":", 1)[0].strip()
    return load_grounding(category, cache_dir)


class ResearchPhase:
    """Builds and caches per-category grounding briefs before a generation run."""

    def __init__(self, teacher: Any,
                 cache_dir: str = "strict_c_pipeline/data/grounding",
                 categories: Optional[set] = None,
                 seed: Optional[str] = None,
                 tools: Optional[List[str]] = None):
        self.teacher = teacher
        self.cache_dir = cache_dir
        self.categories = categories if categories is not None else DEFAULT_RESEARCH_CATEGORIES
        self.seed = seed      # fallback grounding (e.g. C_REFS.md) if research is thin
        # API-side tools for the research call, e.g. ["WebSearch"]. The server only honours
        # tools it allowlisted (CLAUDE_ALLOWED_TOOLS), so this web-grounds the brief when
        # enabled and is a harmless no-op otherwise. The brief is built+curated in one call.
        self.tools = tools

    async def _research_one(self, category: str, subtopics: List[str]) -> Optional[str]:
        system = (
            "You are a C standards librarian. Produce a concise GROUNDING BRIEF listing the "
            "EXACT authoritative anchors a C teacher must cite for this topic: SEI CERT rule "
            "ids (e.g. MEM35-C), relevant gcc -fanalyzer/-W flags, ISO C11 / POSIX clauses, and "
            "key API signatures. Be specific and correct; no filler. "
            + ("Use web search to verify rule ids, flags, and signatures against the current "
               "standards before answering. " if self.tools else "")
            + 'Output JSON {"brief": "..."}.'
        )
        user = (f"Topic category: {category}\nSubtopics:\n- " + "\n- ".join(subtopics) +
                "\n\nList the precise rule ids, flags, clauses, and APIs to cite.")
        extra = {"tools": self.tools} if self.tools else {}
        try:
            result = await self.teacher._call_llm(
                [{"role": "system", "content": system}, {"role": "user", "content": user}],
                required_keys=["brief"], temperature=0.2, **extra)
        except Exception as exc:
            # Sp T03:07Z 18th-pass NEW HIGH: silent `pass`/return None on
            # research failures (API timeout / network / OOM / malformed
            # response) silently degrades grounding quality — downstream
            # `grounding_lookup(topic)` falls back to RAG_context (or no
            # grounding) without citing authoritative standards, lowering
            # SFT training-sample citation quality without operator
            # visibility. Twin-gap with converter.py's _log_failure
            # discipline. LOUD-stderr signal so the operator can see when
            # grounding fallback is exercised; return None preserves
            # the existing degrade-to-fallback semantics (no behavior
            # change downstream).
            # Per codex T10:15Z (lead-relay): the original 5127557 fix referenced
            # `topic` which doesn't exist in this scope — would NameError on
            # actual failure (worse than the prior silent `return None`).
            # The function signature is `_research_one(self, category, subtopics)`;
            # use category as the operator-visible label.
            sys.stderr.write(
                f"[RESEARCH_FAILED] category={category!r} "
                f"exc={type(exc).__name__}: {exc}; "
                f"grounding will fall back to RAG_context (citation quality "
                f"degraded for this category).\n"
            )
            return None
        return curate(result.get("brief", "")) or (self.seed if self.seed and curate(self.seed) else None)

    async def run(self, topic_tree: Dict[str, List[str]], force: bool = False) -> Dict[str, str]:
        """Research every targeted category, caching briefs. Cached categories are reused
        unless `force`. Returns {category: brief} for everything now grounded."""
        os.makedirs(self.cache_dir, exist_ok=True)
        grounding: Dict[str, str] = {}
        for category, subtopics in topic_tree.items():
            if category not in self.categories:
                continue
            path = os.path.join(self.cache_dir, f"{slug(category)}.md")
            if os.path.exists(path) and not force:
                with open(path, "r") as f:
                    cached = f.read()
                # codex sample-gen audit (MED): re-curate the cached brief. A stale/poisoned cache entry
                # (hallucinated anchors / injected text / too few anchors) must NOT be reused verbatim —
                # if it no longer passes curate(), fall through to re-research + rewrite instead of trusting it.
                curated_cache = curate(cached)
                if curated_cache:
                    grounding[category] = curated_cache
                    continue
            brief = await self._research_one(category, subtopics)
            if brief:
                with open(path, "w") as f:
                    f.write(brief)
                grounding[category] = brief
        return grounding
