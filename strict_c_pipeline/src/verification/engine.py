import ast
import os
import re
import json
import hashlib
import logging
import selectors
import shutil
import signal
import subprocess
import threading
import sys
import tempfile
import time
from typing import Dict, Any, List, Optional

_LOG = logging.getLogger(__name__)

_GCC_BINARY_CACHE: Optional[str] = None
_GCC_RESOLVED = False
DEFAULT_CONTAINER_IMAGE = "cmodels-strict-c-verifier:ubuntu24"
CALIBRATED_GCC_MAJOR = "13"


def _gcc_candidate_names(preferred_major: Optional[str] = None) -> List[str]:
    """Versioned GNU gcc binary names to probe, then bare ``gcc``.

    Homebrew installs a versioned binary ``gcc-<major>`` (macOS's bare ``gcc`` is an Apple-clang
    shim). Discover ``gcc-<N>`` on PATH and order them:

    - ``preferred_major`` first when given (``STRICT_C_GCC_MAJOR``). CROSS-PLATFORM DETERMINISM: the
      oracle's verdict must be identical on macOS and Linux, but a newer gcc major has different
      ``-Wall -Wextra -Werror -pedantic``/``-fanalyzer`` diagnostics -> divergent verdicts. macOS
      Homebrew ships a NEWER gcc (e.g. gcc-16) than the Linux Ubuntu lane (gcc-13), so both lanes pin
      the SAME major via ``STRICT_C_GCC_MAJOR`` (and CI installs it), forcing identical diagnostics.
      The pin is tried even if PATH-discovery missed it (an explicit ``shutil.which`` in the caller).
    - then the remaining discovered majors, newest first (a version-agnostic fallback so an unpinned
      dev box still resolves a real gcc without a code change).
    - then bare ``gcc`` (a real GNU gcc on Linux; rejected as a clang shim by the caller on macOS).
    """
    names = set()
    for directory in os.environ.get("PATH", "").split(os.pathsep):
        if not directory:
            continue
        try:
            entries = os.listdir(directory)
        except OSError:
            continue
        for entry in entries:
            if re.fullmatch(r"gcc-\d+", entry):
                names.add(entry)
    ordered = sorted(names, key=lambda n: int(n.split("-")[1]), reverse=True)
    if preferred_major:
        pin = f"gcc-{preferred_major}"
        ordered = [pin] + [n for n in ordered if n != pin]   # pin first even if PATH-discovery missed it
    ordered.append("gcc")
    return ordered


def _resolve_gcc() -> Optional[str]:
    """Resolve a REAL GCC supporting ``-fanalyzer`` (preference order), else None.

    Cross-platform fidelity: the oracle should run the same toolchain everywhere. macOS's
    default ``gcc`` is an Apple-clang shim (no real ``-fanalyzer``, different diagnostics), so
    it is rejected here. ``STRICT_C_GCC_MAJOR`` pins the major so both CI lanes run the SAME gcc
    (identical diagnostics); unset -> the calibrated repo default (gcc-13), not the newest
    discovered compiler.
    None lets callers fall back (clang analyzer) or fail closed rather than fake-pass. Memoised.
    """
    global _GCC_BINARY_CACHE, _GCC_RESOLVED
    if _GCC_RESOLVED:
        return _GCC_BINARY_CACHE
    resolved = None
    expected_major = os.environ.get("STRICT_C_GCC_MAJOR") or CALIBRATED_GCC_MAJOR
    for name in _gcc_candidate_names(expected_major):
        if shutil.which(name) is None:
            continue
        try:
            ver = subprocess.run([name, "--version"], capture_output=True, text=True, errors="replace", timeout=10)
        except (OSError, subprocess.SubprocessError):
            continue
        if ver.returncode != 0 or "clang" in ver.stdout.lower():
            continue
        if _gcc_major_from_version(name, ver.stdout) != expected_major:
            continue
        if ver.returncode == 0:
            resolved = name
            break
    _GCC_BINARY_CACHE = resolved
    _GCC_RESOLVED = True
    return resolved


def _gcc_major_from_version(binary_name: str, version_text: str) -> Optional[str]:
    """Extract the GNU gcc major from a binary name or --version output."""
    m = re.fullmatch(r"gcc-(\d+)", os.path.basename(binary_name))
    if m:
        return m.group(1)
    for match in re.finditer(r"\b(\d+)(?:\.\d+){0,2}\b", version_text or ""):
        return match.group(1)
    return None


# Matches a C `main` function *definition* (a param list followed by a body
# brace) rather than a call (`main();`) or a prototype (`int main(void);`).
_MAIN_DEFINITION = re.compile(r"\bmain\s*\([^;{]*\)\s*(?:[^{};]*;\s*)*\{")  # ANSI and K&R-style main
_BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.S)
_LINE_COMMENT = re.compile(r"//[^\n]*")
_STRING_LITERAL = re.compile(r'"(?:\\.|[^"\\])*"')
_CHAR_LITERAL = re.compile(r"'(?:\\.|[^'\\])*'")


def _strip_comments_and_strings(code: str) -> str:
    """Blank out comments and string/char literals so a `main(){` mentioned in a comment
    or a string is not mistaken for a real definition."""
    code = _BLOCK_COMMENT.sub(" ", code)
    code = _LINE_COMMENT.sub(" ", code)
    code = _STRING_LITERAL.sub('""', code)
    code = _CHAR_LITERAL.sub("''", code)
    return code


def _defines_main(code: str) -> bool:
    return bool(_MAIN_DEFINITION.search(_strip_comments_and_strings(code or "")))


def blank_noncode(code: str) -> str:
    """Replace comment and string/char-literal characters with spaces, PRESERVING length (so a regex
    index into the result maps 1:1 onto the original). Used to locate a real-code token (the testbench's
    `main`) without matching one inside a literal or comment.

    Public (no leading underscore) because mutation.py and teacher.py consume it cross-module; the
    `_blank_noncode` alias below is retained for engine-internal call sites (C1, 2026-06-27 review)."""
    out = list(code)
    i, n = 0, len(code)
    while i < n:
        c = code[i]
        if c in "\"'":
            q = c
            out[i] = " "
            i += 1
            while i < n:
                if code[i] == "\\" and i + 1 < n:
                    out[i] = out[i + 1] = " "
                    i += 2
                    continue
                done = code[i] == q
                out[i] = " "
                i += 1
                if done:
                    break
        elif c == "/" and i + 1 < n and code[i + 1] == "/":
            while i < n and code[i] != "\n":
                out[i] = " "
                i += 1
        elif c == "/" and i + 1 < n and code[i + 1] == "*":
            out[i] = out[i + 1] = " "
            i += 2
            while i < n and not (code[i] == "*" and i + 1 < n and code[i + 1] == "/"):
                out[i] = " "
                i += 1
            if i + 1 < n:
                out[i] = out[i + 1] = " "
                i += 2
        else:
            i += 1
    return "".join(out)


# Engine-internal alias for the now-public blank_noncode (keeps the existing _blank_noncode call sites).
_blank_noncode = blank_noncode


_C_TRIGRAPH_RE = re.compile(r"\?\?([=/'()!<>-])")
_C_TRIGRAPH_REPLACEMENTS = {
    "=": "#",
    "/": "\\",
    "'": "^",
    "(": "[",
    ")": "]",
    "!": "|",
    "<": "{",
    ">": "}",
    "-": "~",
}


def _translation_phase_2_view(code: str) -> str:
    """Normalize line endings, replace trigraphs, then splice physical lines."""
    view = (code or "").replace("\r\n", "\n").replace("\r", "\n")
    view = _C_TRIGRAPH_RE.sub(
        lambda match: _C_TRIGRAPH_REPLACEMENTS[match.group(1)], view
    )
    return view.replace("\\\n", "")


def _directive_scan_view(code: str) -> str:
    """Return a non-code-blanked view after C translation phases 1-2.

    Directive screening must follow the compiler's order: normalize physical
    line endings, replace trigraphs, splice backslash-newline pairs, and only
    then recognize comments and literals.  Blanking first lets a split comment
    terminator hide a live directive from the screen even though phase-2
    splicing makes that directive active for GCC.
    """
    return _blank_noncode(_translation_phase_2_view(code))


_RESERVED_IMPLEMENTATION_MACRO_MUTATION_RE = re.compile(
    r"(?mi)^[^\S\n]*(?:#|%:)[^\S\n]*(?:define|undef)"
    r"[^\S\r\n]+([A-Za-z_]\w*)"
)


def _has_reserved_implementation_macro_mutation(code: str) -> bool:
    """Return whether source mutates an implementation-reserved macro."""
    return any(
        name.startswith("__")
        or (len(name) > 1 and name[0] == "_" and name[1].isupper())
        for name in _RESERVED_IMPLEMENTATION_MACRO_MUTATION_RE.findall(
            _directive_scan_view(code)
        )
    )


# ``_POSIX_C_SOURCE`` is the one calibrated feature-selection macro already
# present in the admitted corpus.  It changes declaration visibility, not the
# ABI spelling of an existing scalar type.  Other reserved mutations are not
# portable candidate inputs: compiler-owned ``__*_TYPE__`` macros and libc
# controls such as ``_FILE_OFFSET_BITS`` can make the candidate and the clean
# testbench shim give the same typedef name different calling conventions.
_ABI_NEUTRAL_FEATURE_MACRO_MUTATIONS = frozenset({"_POSIX_C_SOURCE"})


def _unsafe_implementation_macro_mutation(code: str) -> Optional[str]:
    """Return a reserved macro mutation that can desynchronise cross-TU ABI."""
    for name in _RESERVED_IMPLEMENTATION_MACRO_MUTATION_RE.findall(
        _directive_scan_view(code)
    ):
        reserved = name.startswith("__") or (
            len(name) > 1 and name[0] == "_" and name[1].isupper()
        )
        if reserved and name not in _ABI_NEUTRAL_FEATURE_MACRO_MUTATIONS:
            return name
    return None


_SHARED_TYPE_TOKEN_RE = re.compile(
    r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|'
    r"/\*[\s\S]*?\*/|//(?:\\(?:\r\n|\r|\n)|[^\r\n])*|"
    r"[A-Za-z_]\w*|0[xX][0-9A-Fa-f]+|\d+(?:\.\d*)?|"
    r"##|<<=|>>=|\.\.\.|->|\+\+|--|<<|>>|<=|>=|==|!="
    r"|&&|\|\||\*=|/=|%=|\+=|-=|&=|\^=|\|=|\S"
)


def _shared_type_comparison_tokens(source: str) -> list[str]:
    """Return ABI-relevant tokens while ignoring comments and formatting."""
    return [
        token
        for token in _SHARED_TYPE_TOKEN_RE.findall(
            _translation_phase_2_view(source)
        )
        if not token.startswith(("/*", "//"))
    ]


def _shared_type_declarations_present(
    authoritative: str,
    repeated: str,
) -> bool:
    """Whether ``repeated`` contains every authoritative type declaration.

    A testbench may legitimately define unrelated private aliases in addition
    to repeating the candidate's shared ABI types. Compare declarations as a
    multiset so extras do not disable the safe prototype-drop fallback, while
    every candidate-owned declaration must still match token-for-token.
    """
    required = [
        _shared_type_comparison_tokens(declaration)
        for declaration in _split_top_level_declarations(authoritative)
    ]
    available = [
        _shared_type_comparison_tokens(declaration)
        for declaration in _split_top_level_declarations(repeated)
    ]
    if not required:
        return False
    for tokens in required:
        try:
            matched_at = available.index(tokens)
        except ValueError:
            return False
        available.pop(matched_at)
    return True


def _split_top_level_declarations(source: str) -> list[str]:
    """Split extracted type text at file-scope semicolons."""
    original = _translation_phase_2_view(source or "")
    view = _blank_noncode(original)
    declarations: list[str] = []
    start = 0
    braces = parentheses = brackets = 0
    for index, char in enumerate(view):
        if char == "{":
            braces += 1
        elif char == "}":
            braces = max(0, braces - 1)
        elif char == "(":
            parentheses += 1
        elif char == ")":
            parentheses = max(0, parentheses - 1)
        elif char == "[":
            brackets += 1
        elif char == "]":
            brackets = max(0, brackets - 1)
        elif char == ";" and not (braces or parentheses or brackets):
            declaration = original[start:index + 1].strip()
            if declaration:
                declarations.append(declaration)
            start = index + 1
    if original[start:].strip():
        return []
    return declarations


def _prototype_macro_reset(prototypes: str) -> Optional[str]:
    """Undefine every identifier before appending authoritative prototypes.

    A repeated-definition fallback appends candidate prototypes after the
    testbench has established its types.  Its trailing macro state is hostile:
    even keywords or tag names can be macros that rewrite the compatibility
    declaration.  Undefining every identifier makes GCC parse the aux-info
    spelling itself; a poison pragma still rejects safely.
    """
    # GCC accepts `$` and extended identifiers even under the current
    # -std=c11/-pedantic flags.  The ASCII reset lexer below must cover every
    # identifier or the trailing testbench macro state could rewrite the proof.
    # These spellings are outside the repository's portable strict-C contract,
    # so decline rung-3 recovery rather than partially neutralizing them.
    if (
        not (prototypes or "").isascii()
        or "$" in (prototypes or "")
        or re.search(r"\\(?:u[0-9A-Fa-f]{4}|U[0-9A-Fa-f]{8})", prototypes or "")
    ):
        return None
    identifiers = sorted(set(re.findall(r"\b[A-Za-z_]\w*\b", prototypes or "")))
    return "".join(f"#undef {identifier}\n" for identifier in identifiers)


_CROSS_TU_ABI_ATTRIBUTES = frozenset(
    {
        "aarch64_sve_pcs",
        "aarch64_vector_pcs",
        "alias",
        "callee_pop_aggregate_return",
        "cdecl",
        "common",
        "fastcall",
        "force_align_arg_pointer",
        "function_return",
        "general_regs_only",
        "hard_float",
        "ifunc",
        "indirect_branch",
        "interrupt",
        "interrupt_handler",
        "isr",
        "long_call",
        "longcall",
        "mips16",
        "micromips",
        "ms_abi",
        "naked",
        "near",
        "no_callee_saved_registers",
        "no_caller_saved_registers",
        "nomips16",
        "nomicromips",
        "pcs",
        "preserve_none",
        "regparm",
        "riscv_vector_cc",
        "short_call",
        "shortcall",
        "selectany",
        "soft_float",
        "sseregparm",
        "stdcall",
        "sysv_abi",
        "symver",
        "target",
        "target_clones",
        "thiscall",
        "vectorcall",
        "weak",
        "weakref",
    }
)
_CROSS_TU_ABI_ATTRIBUTE_NAMES_RE = "|".join(
    re.escape(name)
    for name in sorted(_CROSS_TU_ABI_ATTRIBUTES, key=len, reverse=True)
)
_CROSS_TU_ABI_ATTRIBUTE_RE = re.compile(
    r"\b(?:__(?:"
    + _CROSS_TU_ABI_ATTRIBUTE_NAMES_RE
    + r")__|(?:"
    + _CROSS_TU_ABI_ATTRIBUTE_NAMES_RE
    + r"))\b"
)
_CROSS_TU_ABI_PRAGMA_RE = re.compile(
    r"(?mi)^[ \t]*(?:#|%:)[ \t]*pragma[ \t]+(?:"
    r"pack|scalar_storage_order|ms_struct|weak|redefine_extname|"
    r"GCC[ \t]+(?:target|push_options|pop_options|reset_options|optimize))\b"
)
_CROSS_TU_ABI_EXPANSION_RISK_RE = re.compile(
    r"\b(?:__attribute(?:__)?|__declspec|_Pragma)\b|\[\[|##|%:%:"
)
_CROSS_TU_LINKAGE_ASM_RE = re.compile(r"\b(?:asm|__asm|__asm__)\s*\(")
_ORACLE_CONTROL_PRAGMA_RE = re.compile(
    r"(?mi)^[ \t]*(?:#|%:)[ \t]*pragma[ \t]+"
    r"(?:GCC[ \t]+diagnostic\b|GCC[ \t]+system_header\b)"
)


def _balanced_parenthesized_fragment(
    source: str, open_index: int
) -> Optional[str]:
    """Return one balanced parenthesized fragment from ``open_index``."""
    depth = 0
    for index in range(open_index, len(source)):
        if source[index] == "(":
            depth += 1
        elif source[index] == ")":
            depth -= 1
            if depth == 0:
                return source[open_index:index + 1]
    return None


def _blank_function_definition_bodies(source: str) -> str:
    """Blank ordinary file-scope function bodies without changing layout.

    GCC system-header macros can expand inside a candidate function body to
    implementation-only helpers such as ``__auto_type``.  Those local tokens
    cannot change the separately compiled testbench ABI.  Keep every function
    header and every non-function file-scope declaration visible; definitions
    whose header grammar is not proven by ``_FUNC_DEF_SIG`` stay untouched and
    therefore retain the conservative rejection behavior.
    """
    if not source:
        return source
    view = _blank_noncode(_blank_preprocessor_directives(source))
    depth_at = [0] * (len(view) + 1)
    depth = 0
    for index, char in enumerate(view):
        depth_at[index] = depth
        if char == "{":
            depth += 1
        elif char == "}":
            depth = max(0, depth - 1)
    depth_at[len(view)] = depth
    output = list(source)
    for match in _FUNC_DEF_SIG.finditer(view):
        if depth_at[match.start()] != 0:
            continue
        name = _signature_function_name(match.group(1))
        if name is None or name in _C_KEYWORDS:
            continue
        opening = match.end() - 1
        if opening >= len(view) or view[opening] != "{":
            continue
        nested = 1
        closing = opening + 1
        while closing < len(view) and nested:
            if view[closing] == "{":
                nested += 1
            elif view[closing] == "}":
                nested -= 1
            closing += 1
        if nested:
            continue
        for index in range(opening + 1, closing - 1):
            if output[index] not in "\r\n":
                output[index] = " "
    return "".join(output)


def _cross_tu_abi_hazard_in_view(
    source: str, *, compiler_expanded_primary: bool = False
) -> Optional[str]:
    """Find attributes/pragmas that GCC aux prototypes do not preserve."""
    translated = _translation_phase_2_view(source)
    type_query_source = (
        _blank_function_definition_bodies(translated)
        if compiler_expanded_primary
        else translated
    )
    view = _blank_noncode(translated)
    type_query_view = _blank_noncode(type_query_source)
    type_query = re.search(
        r"\b(?:__typeof__|__typeof|typeof|__auto_type)\b", type_query_view
    )
    if type_query is not None:
        return "ABI type-query extension " + type_query.group(0)
    pragma = _CROSS_TU_ABI_PRAGMA_RE.search(view)
    if pragma is not None:
        return "ambient pragma " + " ".join(pragma.group(0).split())
    linkage_asm = _CROSS_TU_LINKAGE_ASM_RE.search(view)
    if linkage_asm is not None:
        return "asm linkage/extension marker " + linkage_asm.group(0).split("(")[0]
    attribute_fragments: list[str] = []
    for marker in re.finditer(
        r"\b(?:__attribute(?:__)?|__declspec)\b", view
    ):
        open_index = marker.end()
        while open_index < len(view) and view[open_index].isspace():
            open_index += 1
        if open_index < len(view) and view[open_index] == "(":
            fragment = _balanced_parenthesized_fragment(view, open_index)
            if fragment is not None:
                attribute_fragments.append(marker.group(0) + fragment)
    attribute_fragments.extend(
        match.group(0) for match in re.finditer(r"\[\[[\s\S]*?\]\]", view)
    )
    for fragment in attribute_fragments:
        attribute = _CROSS_TU_ABI_ATTRIBUTE_RE.search(fragment)
        if attribute is not None:
            return "ABI attribute " + attribute.group(0).strip("_")
    return None


def _oracle_control_hazard_in_view(source: str) -> Optional[str]:
    """Find source pragmas that can weaken verdict-bearing diagnostics."""
    view = _blank_noncode(_translation_phase_2_view(source))
    match = _ORACLE_CONTROL_PRAGMA_RE.search(view)
    if match is None:
        return None
    return " ".join(match.group(0).split())


_UNTRUSTED_COMPLETION_CONTROL_RE = re.compile(
    r"\b("
    r"(?:_Exit|_exit|exit|quick_exit|abort|pthread_exit|thrd_exit|"
    r"longjmp|siglongjmp|setjmp|sigsetjmp|"
    r"fork|vfork|clone3?|"
    r"execl|execle|execlp|execv|execve|execvp|execvpe|execveat|fexecve|"
    r"__execve|__libc_execve|system|popen|"
    r"posix_spawn|posix_spawnp|__posix_spawn|__posix_spawnp|"
    r"kill|syscall|prctl|ptrace|"
    r"process_vm_(?:readv|writev)|"
    r"setcontext|swapcontext|makecontext|"
    r"dlopen|dlsym|dlvsym|dladdr|dl_iterate_phdr|"
    r"getauxval|__getauxval|backtrace(?:_symbols(?:_fd)?)?|"
    r"getenv|secure_getenv|__secure_getenv|putenv|setenv|unsetenv|clearenv|"
    r"__lsan_(?:disable|enable|ignore_object|register_root_region|"
    r"unregister_root_region|do_leak_check|do_recoverable_leak_check|"
    r"is_turned_off|default_options|default_suppressions)|"
    r"__asan_default_(?:options|suppressions)|"
    r"__ubsan_default_options|"
    r"__sanitizer_set_(?:report_fd|report_path|death_callback)|"
    r"atexit|at_quick_exit|on_exit)"
    r")\b"
)

_UNTRUSTED_CONTROL_FLOW_IDENTIFIERS = (
    "__builtin__Exit", "__builtin__exit", "__builtin_abort",
    "__builtin_apply", "__builtin_apply_args", "__builtin_dwarf_cfa",
    "__builtin_eh_return", "__builtin_exit",
    "__builtin_extract_return_addr", "__builtin_frame_address",
    "__builtin_frob_return_addr", "__builtin_longjmp", "__builtin_return",
    "__builtin_return_address", "__builtin_setjmp",
    "__builtin_stack_address", "__builtin_stack_restore",
    "__builtin_stack_save", "__builtin_trap", "__builtin_unwind_init",
    "_Unwind_Backtrace", "_Unwind_ForcedUnwind", "_Unwind_Resume",
    "_longjmp", "_setjmp", "getcontext", "mcontext_t", "REG_EIP",
    "REG_PC", "REG_RIP", "rt_sigreturn", "sigreturn", "ucontext_t",
    "unw_backtrace", "unw_getcontext", "unw_init_local", "unw_resume",
)

_UNTRUSTED_IMAGE_LAYOUT_IDENTIFIERS = (
    "_DYNAMIC", "_GLOBAL_OFFSET_TABLE_", "__TMC_END__", "__bss_start",
    "__data_start", "__dso_handle", "__ehdr_start", "__executable_start",
    "_edata", "_end", "_etext", "_fini", "_init", "_start",
)

_C_STRING_LITERAL_RE = re.compile(
    r'(?:u8|[uUL])?"((?:\\.|[^"\\])*)"'
)
_ADJACENT_C_STRINGS_RE = re.compile(
    r'(?:u8|[uUL])?"((?:\\.|[^"\\])*)"'
    r'(?:\s|/\*[\s\S]*?\*/|//[^\n]*(?:\n|$))*'
    r'(?:u8|[uUL])?"((?:\\.|[^"\\])*)"'
)


def _c_string_semantic_view(source: str) -> str:
    """Return concatenated, escape-decoded C string literal contents."""
    joined = _translation_phase_2_view(source or "")
    previous = None
    while joined != previous:
        previous = joined
        joined = _ADJACENT_C_STRINGS_RE.sub(
            lambda match: '"' + match.group(1) + match.group(2) + '"',
            joined,
        )
    decoded: list[str] = []
    for match in _C_STRING_LITERAL_RE.finditer(joined):
        body = match.group(1)
        try:
            value = ast.literal_eval('"' + body + '"')
        except (SyntaxError, ValueError):
            continue
        if isinstance(value, str):
            decoded.append(value)
    return "\n".join(decoded)


def _lifecycle_attribute_in_view(source: str) -> bool:
    """Recognize lifecycle attributes without banning ordinary identifiers."""
    fragments: list[str] = []
    for marker in re.finditer(r"\b(?:__attribute(?:__)?|__declspec)\b", source):
        open_index = source.find("(", marker.end())
        if open_index < 0:
            continue
        fragment = _balanced_parenthesized_fragment(source, open_index)
        if fragment is not None:
            fragments.append(fragment)
    fragments.extend(
        match.group(0)
        for match in re.finditer(r"\[\[[\s\S]*?\]\]", source)
    )
    return any(
        re.search(
            r"\b(?:constructor|destructor)\b|"
            r"(?:__constructor__|__destructor__)",
            fragment,
        )
        is not None
        for fragment in fragments
    )


def _untrusted_completion_control_hazard(
    source: str, *, candidate_image: bool = False
) -> Optional[str]:
    """Find untrusted process control that can bypass the trusted epilogue.

    The main oracle proves completion only after ``__tb_run`` returns and its
    trusted observers report a real active assertion.  Candidate/testbench
    calls that terminate, replace, fork, unwind, or introspect that process can
    evade that proof.  This is a deliberately conservative source contract:
    such APIs are not part of a strict-C unit-test oracle.
    """
    translated = _translation_phase_2_view(source or "")
    view = _blank_noncode(translated)
    call = _UNTRUSTED_COMPLETION_CONTROL_RE.search(view)
    if call is not None:
        return "completion-control reference " + call.group(1)
    control_identifier = re.search(
        r"\b(?:"
        + "|".join(
            re.escape(name) for name in _UNTRUSTED_CONTROL_FLOW_IDENTIFIERS
        )
        + r")\b",
        view,
    )
    if control_identifier is not None:
        return "completion-control reference " + control_identifier.group(0)
    image_identifier = re.search(
        r"\b(?:"
        + "|".join(
            re.escape(name) for name in _UNTRUSTED_IMAGE_LAYOUT_IDENTIFIERS
        )
        + r")\b",
        view,
    )
    if image_identifier is not None:
        return "executable-image layout reference " + image_identifier.group(0)
    if candidate_image:
        harness_identifier = re.search(
            r"\b(?:main|__tb_run|__tb_canary)\b", view
        )
        if harness_identifier is not None:
            return (
                "trusted-harness image reference "
                + harness_identifier.group(0)
            )
    if re.search(
        r"\b(?:environ|_environ|__environ|__libc_stack_end|_dl_argv|"
        r"program_invocation_name|program_invocation_short_name|"
        r"__progname|__progname_full)\b",
        view,
    ):
        return "process-environment introspection"
    if _lifecycle_attribute_in_view(view):
        return "candidate lifecycle hook"
    string_view = _c_string_semantic_view(translated)
    if re.search(
        r"\.(?:preinit_array|init_array|fini_array|ctors|dtors)\b",
        string_view,
    ):
        return "candidate lifecycle hook"
    # These paths expose the running verifier image/address space.  Check the
    # literal-bearing view because _blank_noncode intentionally erases them.
    if re.search(r"/proc/(?:self|thread-self)/(?:exe|mem|maps|map_files)", translated):
        return "process-introspection path"
    return None


def _cross_tu_abi_hazard(
    source: str, verifier: "VerificationEngine"
) -> Optional[str]:
    """Inspect compiler-active source for a cross-TU ABI hazard."""
    unsafe_macro = _unsafe_implementation_macro_mutation(source)
    if unsafe_macro is not None:
        return "reserved implementation macro mutation " + unsafe_macro
    direct = _cross_tu_abi_hazard_in_view(source)
    conditional = re.search(
        r"(?mi)^[^\S\n]*(?:#|%:)[^\S\n]*"
        r"(?:if|ifdef|ifndef|elif|else)\b",
        _directive_scan_view(source),
    )
    if direct is not None and conditional is None:
        return direct
    phase_2 = _translation_phase_2_view(source)
    if (
        direct is None
        and _CROSS_TU_ABI_EXPANSION_RISK_RE.search(
            _blank_noncode(phase_2)
        ) is None
    ):
        return None
    active = _compiler_preprocessed_code(source, verifier)
    if active is None:
        return "uninspectable macro-expanded ABI context"
    return _cross_tu_abi_hazard_in_view(
        active, compiler_expanded_primary=True
    )


def _rename_tb_main(testbench: str):
    """Rename the testbench's `main(...)` definition to `__tb_run(void)` so the HARNESS can own main
    (audit headline: the candidate must not be able to hijack main, and the harness proves the asserts
    ran). Locates `main` in a length-preserving blanked copy (never a `main` inside a string/comment)
    and rewrites it in the ORIGINAL. Returns the transformed testbench, or None if no `main` is found
    OR `main` does not return exactly `int` -- the caller then fails CLOSED.

    Return-type gate (audit LOW): the harness declares `int __tb_run(void)` and reads its `int` return
    to decide completion (`if (rc==0) print nonce`). A `void main(){...}` (or any non-int / pointer
    return) renamed to `__tb_run` makes harness.c read `rc` from an indeterminate ABI return register ->
    a flaky, compiler/platform-dependent admit verdict (it brushes the macOS/Linux parity policy). So the
    rename only fires when main's return type is exactly `int`; anything else fails closed (a non-int
    `main` is itself a malformed bench)."""
    blanked = _blank_noncode(testbench or "")
    m = re.search(r"\bmain\s*\(", blanked)
    if not m:
        return None
    # Accept only an exact int-returning main, with optional storage/function specifiers.
    # Drop those specifiers in the rewrite so the harness can link an external __tb_run.
    allowed_specs = {"static", "extern", "inline", "__inline", "__inline__"}
    pos = m.start()
    toks = []
    spec_start = pos
    while True:
        j = spec_start - 1
        while j >= 0 and blanked[j] in " \t\r\n":
            j -= 1
        if j < 0 or blanked[j] == "*":
            break
        k = j
        while k >= 0 and (blanked[k].isalnum() or blanked[k] == "_"):
            k -= 1
        if k == j:
            break
        tok = blanked[k + 1:j + 1]
        if tok not in allowed_specs and tok != "int":
            break
        toks.append(tok)
        spec_start = k + 1
    if toks.count("int") != 1 or any(t not in allowed_specs and t != "int" for t in toks):
        return None
    before = blanked[:spec_start].rstrip()
    if before and (before[-1].isalnum() or before[-1] == "_"):
        return None
    depth, i = 0, blanked.index("(", m.start())
    while i < len(blanked):
        if blanked[i] == "(":
            depth += 1
        elif blanked[i] == ")":
            depth -= 1
            if depth == 0:
                break
        i += 1
    if depth != 0:
        return None
    # [spec_start, i] in `blanked` aligns 1:1 with `testbench`: normalize to an
    # externally-linked int __tb_run(void), regardless of testbench storage specifiers.
    return testbench[:spec_start] + "int __tb_run(void)" + testbench[i + 1:]


def _strip_balanced_call(s: str, kw: str) -> str:
    """Remove every `kw(...)` (balanced parens, one or two levels: __attribute__((packed)), _Alignas(16))
    from s, so a type-specifier's parens don't falsely trip the type-def function-guard (sp 2026-06-09:
    `struct __attribute__((packed)) P {...}` was under-emitted). Conservative: leaves a malformed/unbalanced
    occurrence untouched (it then trips the guard -> under-emit, safe)."""
    out = s
    while True:
        idx = out.find(kw)
        if idx == -1:
            return out
        j = idx + len(kw)
        while j < len(out) and out[j] in " \t":
            j += 1
        if j >= len(out) or out[j] != "(":
            return out
        depth, k = 0, j
        while k < len(out):
            if out[k] == "(":
                depth += 1
            elif out[k] == ")":
                depth -= 1
                if depth == 0:
                    break
            k += 1
        if depth != 0:
            return out
        out = out[:idx] + " " + out[k + 1:]


def _extract_code_type_defs(code: str) -> str:
    """Extract user TYPE DEFINITIONS (typedef / struct|enum|union{...} / fn-ptr typedef) from code.c, in
    SOURCE ORDER, so the testbench + stub TUs can be force-fed the code's own user types (a bench using
    `struct HashTable`/`avl_node_t`/`func_t` then COMPILES + PROBES instead of unknown-type-failing). Gate
    lane, tb/stub-only -- code.c is the type source of truth (same soundness split as the include shim).

    CONSERVATIVE + UNDER-EMITS by construction:
      - FILE-SCOPE ONLY: block-scope tags and typedefs are not visible to the
        separately compiled testbench/probe TUs. Hoisting them changes C scope
        and can shadow or collide with the real public type contract.
      - FUNCTION-RETURN false-positive (agent's trap): `struct X *f(void){...}` is a function body, NOT a
        type-def -- its `{` is preceded by `)`. A real def's `{` follows only the (struct|enum|union) keyword
        + optional tag (after supported attributes). Any other declarator tokens before `{` -> skip.
      - OBJECT-DECLARATOR false-positive: `struct X {...} x;` both defines a tag and declares an object.
        For a tagged non-typedef definition, emit only `struct X {...};`; skip anonymous non-typedef
        definitions because they name no reusable type. Preserve typedef aliases and their qualifiers.
        Preserve an attribute-only post-definition suffix because it can change the type's ABI; if a
        supported attribute is mixed with an object declarator, under-emit instead of guessing its scope.
      - OBJECT-INITIALIZER false-positive: `struct X x = {...}` uses an existing type; its brace starts an
        initializer, not a definition. The object name / `=` fail the optional-tag-only grammar above.
      - X-MACRO / preprocessor body: a `#` directive inside the braces means the body is macro-generated
        (enumerators from an external X-list) -> can't extract standalone -> skip.
      - member declarations / forward refs (`struct avl_node *left;` inside a body): the `;` precedes any
        body `{` -> not a def -> skip; and the self-ref is captured WITHIN the outer def, never re-extracted.
    This parser errs toward capturing; the CALLER MUST compile-check the result and under-emit on failure
    (it may still reference an uncovered system type -- pthread_mutex_t needs <pthread.h> -- or a parse this
    misses). Returns the concatenated defs (source order), or '' if none."""
    if not code:
        return ""
    blanked = _blank_noncode(code)
    # Braces on preprocessor logical lines do not create C scopes. Blank those
    # directives before tracking lexical compound/type scopes, while retaining
    # exact offsets into ``code``/``blanked``. A declaration that starts inside
    # any real brace is deliberately omitted. File-scope outer type definitions
    # still carry any nested member types in their rendered source span.
    scope_view = _blank_noncode(_blank_preprocessor_directives(code))
    brace_depth = [0] * (len(scope_view) + 1)
    depth = 0
    offset = 0
    while offset < len(scope_view):
        opener = next(
            (token for token in ("<%", "??<") if scope_view.startswith(token, offset)),
            None,
        )
        closer = next(
            (token for token in ("%>", "??>") if scope_view.startswith(token, offset)),
            None,
        )
        token = opener or closer
        if token is not None:
            for token_offset in range(offset, offset + len(token)):
                brace_depth[token_offset] = depth
            if opener is not None:
                depth += 1
            else:
                depth = max(0, depth - 1)
            offset += len(token)
            continue
        brace_depth[offset] = depth
        if scope_view[offset] == "{":
            depth += 1
        elif scope_view[offset] == "}":
            depth = max(0, depth - 1)
        offset += 1
    brace_depth[len(scope_view)] = depth
    # This extractor does not run the preprocessor, so a candidate-local macro
    # used after `}` may spell a layout attribute even though it looks like an
    # object identifier here.  Approximate the relevant early C translation
    # phases: remove backslash-newline splices before recognizing both `#` and
    # its ISO C `%:` digraph as directive introducers.  Any defined name in a
    # suffix makes that declaration ambiguous and ineligible for synthesized
    # type-only sharing.
    macro_scan = re.sub(r"\\(?:\r\n|\n|\r)", "", blanked)
    candidate_macros = set(re.findall(
        r"(?m)^[^\S\r\n]*(?:#|%:)[^\S\r\n]*"
        r"define[^\S\r\n]+([A-Za-z_]\w*)",
        macro_scan,
    ))
    spans = []
    for m in re.finditer(r'\b(?:struct|enum|union)\b', blanked):
        if brace_depth[m.start()] != 0:
            continue
        # `typedef` need not be immediately adjacent: declaration specifiers
        # may legally be reordered (`typedef const struct ...`).  Look only in
        # this declaration's bounded prefix and accept a conservative set of
        # qualifiers/attributes; unrelated syntax makes it a non-typedef scan.
        boundary = max(
            blanked.rfind(";", 0, m.start()),
            blanked.rfind("{", 0, m.start()),
            blanked.rfind("}", 0, m.start()),
        ) + 1
        hash_pos = blanked.rfind("#", boundary, m.start())
        if hash_pos != -1:
            directive_end = blanked.find("\n", hash_pos, m.start())
            if directive_end != -1:
                boundary = directive_end + 1
        decl_prefix = blanked[boundary:m.start()]
        normalized_prefix = decl_prefix
        for _spec in ("__attribute__", "__attribute", "_Alignas", "__declspec"):
            normalized_prefix = _strip_balanced_call(normalized_prefix, _spec)
        prefix_is_declspec = bool(re.fullmatch(
            r"\s*(?:(?:typedef|const|volatile|restrict|_Atomic)\s+)*",
            normalized_prefix,
        ))
        is_typedef = prefix_is_declspec and bool(
            re.search(r"\btypedef\b", normalized_prefix)
        )
        decl_start = (
            boundary + len(decl_prefix) - len(decl_prefix.lstrip())
            if is_typedef else m.start()
        )
        brace = blanked.find("{", m.end())
        semi = blanked.find(";", m.end())
        if brace == -1:
            continue
        if semi != -1 and semi < brace:
            continue  # `struct Foo x;` / forward decl / member -- a use, not a definition
        between_kw_brace = blanked[m.end():brace]
        for _spec in ("__attribute__", "__attribute", "_Alignas", "__declspec"):
            between_kw_brace = _strip_balanced_call(between_kw_brace, _spec)  # specifier parens != a function
        tag_match = re.fullmatch(
            r"\s*(?:([A-Za-z_]\w*))?\s*", between_kw_brace
        )
        if tag_match is None:
            # A real definition has only an optional tag between the keyword
            # and its body after supported attributes are removed.  Function
            # declarators, object names/`=`, and array declarators mean this is
            # a use whose later brace may be a function body or initializer.
            continue
        depth, i = 0, brace
        while i < len(blanked):
            if blanked[i] == "{":
                depth += 1
            elif blanked[i] == "}":
                depth -= 1
                if depth == 0:
                    break
            i += 1
        if depth != 0:
            continue  # unbalanced braces -> under-emit
        close = i
        if "#" in blanked[brace:close]:
            continue  # preprocessor inside the body (X-macro) -> can't extract standalone -> under-emit
        semi2 = blanked.find(";", close)
        if semi2 == -1:
            continue
        between = blanked[close + 1:semi2]
        if is_typedef:
            # Preserve the complete typedef declarator tail.  Function-pointer
            # and array aliases legitimately contain parentheses/brackets
            # after the structured body (for example
            # ``typedef struct {...} (*callback_t)(int);``).  Omitting those
            # declarations lets a same-named forced-header scalar silently
            # bind the aux prototype in another TU.  Braces/directives remain
            # disallowed here; the checked source/active/compiler faces below
            # own all remaining declarator grammar.
            if "{" in between or "}" in between or "#" in between:
                continue
            rendered = code[decl_start:semi2 + 1].strip()
        else:
            if tag_match.group(1) is None:
                continue  # anonymous non-typedef object: no reusable type name
            # A post-definition attribute can change layout/calling convention,
            # so stripping it while sharing the type creates an ABI mismatch
            # between code.c and the testbench/probe TUs.  Preserve a suffix
            # made solely of supported balanced attributes.  If an attribute
            # is malformed or mixed with an object declarator, under-emit: its
            # attachment cannot be classified safely without a C parser.
            suffix_has_attribute = any(
                re.search(r"\b" + re.escape(_spec) + r"\b", between)
                for _spec in ("__attribute__", "__attribute", "_Alignas", "__declspec")
            )
            suffix_identifiers = set(re.findall(r"\b[A-Za-z_]\w*\b", between))
            if suffix_identifiers & candidate_macros:
                continue
            suffix_without_attributes = between
            for _spec in ("__attribute__", "__attribute", "_Alignas", "__declspec"):
                suffix_without_attributes = _strip_balanced_call(
                    suffix_without_attributes, _spec
                )
            if suffix_has_attribute:
                if suffix_without_attributes.strip():
                    continue
                rendered = code[m.start():semi2 + 1].strip()
            elif between.strip() and re.fullmatch(
                r"\s*[A-Za-z_]\w*\s*(?:=\s*\S[\s\S]*)?\s*",
                between,
            ) is None:
                # Only a plain, non-macro object name (optionally with an
                # initializer) is proven safe to discard.  Pointer/array/
                # multi-declarator and unknown suffix grammars under-emit.
                continue
            else:
                rendered = code[m.start():close + 1].strip() + ";"
        # `e` consumes the whole original declaration for overlap filtering,
        # while `rendered` deliberately omits non-typedef object declarators.
        spans.append((decl_start, semi2 + 1, rendered))
    # fn-pointer typedefs: `typedef <ret> (*NAME)(<params>);` -- parens fool brace counting, matched directly.
    for m in re.finditer(r'\btypedef\b[^;{}]*\(\s*\*\s*\w+\s*\)\s*\([^;{}]*\)\s*;', blanked):
        if brace_depth[m.start()] != 0:
            continue
        spans.append((m.start(), m.end(), code[m.start():m.end()].strip()))
    # Plain/file-scope typedefs are ABI facts too.  Earlier revisions shared
    # only brace definitions and function-pointer typedefs, so an aux
    # prototype such as ``f(__pid_t)`` could be rebound to libc's unrelated
    # ``__pid_t`` in the separately compiled testbench.  Capture every
    # brace-free declaration from ``typedef`` through its top-level semicolon;
    # the caller's three compiler faces remain the authority on whether it is
    # safe to inject.  Macro-produced declarations deliberately appear only in
    # the compiler-active face and therefore fail the source/active parity gate.
    for m in re.finditer(r"\btypedef\b", blanked):
        if brace_depth[m.start()] != 0:
            continue
        paren_depth = 0
        bracket_depth = 0
        end = None
        offset = m.end()
        while offset < len(blanked):
            char = blanked[offset]
            if char == "{":
                # Brace-bearing typedefs are owned by the structured scan
                # above; do not risk stopping on member semicolons.
                break
            if char == "(":
                paren_depth += 1
            elif char == ")":
                paren_depth = max(0, paren_depth - 1)
            elif char == "[":
                bracket_depth += 1
            elif char == "]":
                bracket_depth = max(0, bracket_depth - 1)
            elif char == ";" and paren_depth == 0 and bracket_depth == 0:
                end = offset + 1
                break
            offset += 1
        if end is not None:
            spans.append((m.start(), end, code[m.start():end].strip()))
    if not spans:
        return ""
    spans.sort()
    out, last = [], -1
    for s, e, rendered in spans:
        if s < last:
            continue  # overlapping/nested capture -> keep the outer only
        out.append(rendered)
        last = e
    return ("\n".join(out) + "\n") if out else ""


_TYPEDEF_NON_ALIAS_WORDS = frozenset(
    {
        "typedef", "const", "volatile", "restrict", "_Atomic", "_Complex",
        "signed", "unsigned", "short", "long", "void", "char", "int",
        "float", "double", "_Bool", "struct", "union", "enum",
    }
)


def _harness_src(nonce: str, binding_check: Optional[str] = None) -> str:
    """The verification harness: it -- not the candidate, not the testbench -- owns main. It runs the
    testbench's checks (__tb_run) and, ONLY if they return 0 (ran to completion: no early exit, no
    return-nonzero), prints a per-run NONCE. The oracle's success rule becomes `exit 0 AND nonce in
    stdout`, which the candidate cannot forge: it can't define main (duplicate-symbol link error) and
    can't print the nonce (it is generated fresh AFTER the candidate's source exists, so the source
    can't contain it and a policy can't learn a fixed token).

    CEILING (Challenge-1, pylon audit -- NAMED residual): the nonce is closed vs FORGING (guessing /
    printing a fixed sentinel) and vs a policy learning a fixed token, but it lives in the SAME process
    as the candidate (the candidate's functions run inside this harness binary). A sufficiently
    sophisticated candidate could memory-scan for the nonce, print the REAL one, and exit -- so "airtight"
    means vs-forging, NOT vs-memory-scan. The nonce is pure random hex with NO fixed prefix (above), so a
    scanner has no `.rodata` anchor to grep -- it must locate an unknown 32-hex value anywhere in memory,
    a far higher bar. Still not reachable by the RL policy in scope (a tiny from-scratch model cannot emit
    memory-introspection C at all), so it is recorded, not closed. The robust close, if the threat model
    ever escalates to sophisticated candidates, is separate-process candidate/harness (run the testbench
    in a fork/child and have a parent the candidate's address space can't reach own + emit the nonce;
    note the child still exit()s, so it needs a parent-side completion signal the in-child candidate
    can't forge -- the non-trivial part)."""
    binding_decl = (
        f"int {binding_check}(void);\n" if binding_check is not None else ""
    )
    binding_guard = (
        f"    if (rc == 0 && !{binding_check}()) return 8;\n"
        if binding_check is not None
        else ""
    )
    return (
        "#define _DEFAULT_SOURCE 1\n"
        "#include <stdio.h>\n#include <unistd.h>\n#include <fcntl.h>\n#include <sys/wait.h>\n"
        "void __lsan_disable(void) __attribute__((weak));\n"
        "int __tb_run(void);\nvoid __tb_canary(void);\n"
        + binding_decl
        +
        "int main(void){\n"
        "    /* EXECUTION-rung oracle-integrity check (audit 2026-06-09 CRITICAL): assert(0), evaluated in\n"
        "       the testbench's FINAL macro state, MUST trigger the fail path. Fork so the abort can't kill\n"
        "       the harness; a child that returns CLEANLY (exit 0) means the asserts were disabled by SOME\n"
        "       means (NDEBUG smuggled past the shadow header, or assert redefined to a no-op) -> reject.\n"
        "       'Did the asserts actually CHECK' is behavioral, so its ground-truth is behavioral. */\n"
        "    pid_t __c = fork();\n"
        "    if (__c == 0) {\n"
        "        int __dn = open(\"/dev/null\", O_WRONLY);\n"
        "        if (__dn >= 0) { dup2(__dn, 2); close(__dn); }\n"
        "        if (__lsan_disable) __lsan_disable();\n"
        "        __tb_canary(); _exit(0);\n"
        "    }\n"
        "    int __st = 0;\n"
        "    if (__c < 0 || waitpid(__c, &__st, 0) < 0) return 4;          /* infra: fail closed */\n"
        "    if (WIFEXITED(__st) && WEXITSTATUS(__st) == 0) return 5;       /* canary survived -> asserts off */\n"
        "    int rc = __tb_run();\n"
        + binding_guard
        +
        "    if (rc == 0) fputs(\"%s\\n\", stdout);\n"
        "    return rc;\n"
        "}\n" % nonce)


def _shadow_assert_header(
    observer_name: Optional[str] = None,
    failure_name: Optional[str] = None,
) -> str:
    """Return the force-bound assert header for one testbench compile.

    The main oracle supplies random trusted observer/failure symbols.  Each
    active assertion site receives its compiler ``__COUNTER__`` id, allowing
    the harness to prove every declared oracle check executed.  Conditional or
    failure-guard assertions are intentionally outside this fail-closed,
    straight-line generated-testbench contract: an unexecuted assertion cannot
    contribute evidence.  Auxiliary lanes use the self-contained failure body.
    """
    declarations = ""
    observed = ""
    if observer_name is not None:
        declarations += f"void {observer_name}(unsigned long);\n"
        observed = f"{observer_name}(__COUNTER__); "
    if failure_name is not None:
        declarations += f"void {failure_name}(void);\n"
        failure = f"{failure_name}();"
    else:
        failure = (
            'fputs("__TB_ASSERT_FAILED__\\n", stderr); '
            "fflush(stderr); _Exit(7);"
        )
    return (
        "#ifndef __TB_SHADOW_ASSERT_H\n#define __TB_SHADOW_ASSERT_H\n"
        "#include <stdio.h>\n#include <stdlib.h>\n"
        + declarations
        + "#undef assert\n"
        + f"#define assert(x) do {{ {observed}if (!(x)) {{ {failure} }} }} while (0)\n"
        + "#endif\n"
    )


# Default for analysis/probe helpers that do not link the main harness.
_SHADOW_ASSERT_H = _shadow_assert_header()


# Host-exec env allowlist (audit MEDIUM, fable5 full-audit 2026-07-02): every entrypoint
# load_dotenv()s first, so a candidate executed on the host (trusted paths / sandbox opt-out)
# inherited OPENAI_API_KEY and could spill it via getenv+fprintf(stderr) into result["errors"]
# -> logs -> failure-harvest prompts sent back to the teacher endpoint. The compile path already
# guards this leak class; exec now does too. Keep only what a compiled C test binary and its
# sanitizers need.
_EXEC_ENV_ALLOWLIST = {"PATH", "HOME", "TMPDIR", "LANG", "TERM"}
_EXEC_ENV_ALLOWLIST_PREFIXES = ("ASAN_", "UBSAN_", "LSAN_", "MSAN_", "LC_")


def _scrubbed_exec_env() -> Dict[str, str]:
    """Return a minimal execution env: PATH/locale/tmp + sanitizer options only.

    Secrets (API keys, tokens) must never be visible to an executed candidate binary.
    """
    env = {k: v for k, v in os.environ.items()
           if k in _EXEC_ENV_ALLOWLIST or k.startswith(_EXEC_ENV_ALLOWLIST_PREFIXES)}
    if sys.platform == "darwin":
        # LeakSanitizer's exit-time leak scan HANGS (StopTheWorld/get_dyld_hdr loops forever) and/or
        # emits libobjc false positives on Apple Silicon macOS -- a documented, unresolved compiler-rt
        # platform defect (LLVM #131678, open since 2025-03, reproduced across gcc AND clang; verified
        # on this runner: detect_leaks=1 hangs even a leak-free program, no entitlement/flag fixes it).
        # Force detect_leaks=0 so an inherited ASAN_OPTIONS=detect_leaks=1 can never hang the oracle.
        # Consequence: leak detection is Linux-authoritative on macOS (ACCEPTED divergence; see
        # docs/operations/PLATFORM_DIVERGENCE.md). ASan memory-error + UBSan detection are UNAFFECTED.
        opts = [p for p in env.get("ASAN_OPTIONS", "").split(":")
                if p and not p.startswith("detect_leaks=")]
        opts.append("detect_leaks=0")
        env["ASAN_OPTIONS"] = ":".join(opts)
    return env


_RUNTIME_INFRA_RE = re.compile(
    r"LeakSanitizer has encountered a fatal error|does not work under ptrace",
    re.IGNORECASE,
)

_VERIFIER_INPUT_PERMISSION_RE = re.compile(
    r"(?:^|\n)(?:cc1|gcc): fatal error: "
    r"(?:"
    r"(?:code|solution|tb|ttrap|tmain|tmut|pert|harness|"
    r"binding_harness|assertion|wrapper)\.c"
    r"|tbinc/(?:assert|stdinc|usertypes)\.h"
    r"): Permission denied(?:\n|$)",
)

_ASSERT_FAILURE_RE = re.compile(
    r"__TB_ASSERT_FAILED__|assertion .*failed|Assertion .*failed|__assert_fail",
    re.IGNORECASE,
)


def _is_runtime_infra_failure(text: str) -> bool:
    return bool(_RUNTIME_INFRA_RE.search(text or ""))


def _is_semantic_assert_failure(text: str) -> bool:
    return bool(_ASSERT_FAILURE_RE.search(text or ""))


def _unpack_safe_run(res):
    if res is None:
        return None
    if len(res) >= 3:
        return res[0], res[1], res[2]
    return res[0], res[1], ""


def _is_spawn_failure(res) -> bool:
    return (
        getattr(res, "returncode", None) == 127
        and str(getattr(res, "stderr", "")).startswith("Infrastructure Error:")
    )


def _is_compile_infrastructure_failure(res) -> bool:
    return (
        _is_spawn_failure(res)
        or getattr(res, "returncode", None) in {125, 126, 127}
        or bool(_VERIFIER_INPUT_PERMISSION_RE.search(
            str(getattr(res, "stderr", ""))))
    )


_NM_WEAK_TYPES = frozenset({"W", "w", "V", "v"})


def _parse_nm_global_symbols(
    output: str, object_names: tuple[str, ...]
) -> Optional[Dict[str, Dict[str, tuple[str, str, str]]]]:
    """Parse portable ``nm`` output for the non-ELF host fallback."""
    expected = set(object_names)
    symbols: Dict[str, Dict[str, tuple[str, str, str]]] = {
        name: {} for name in object_names
    }
    for line in (output or "").splitlines():
        fields = line.split(None, 7)
        if len(fields) < 3 or not fields[0].endswith(":"):
            return None
        object_name = os.path.basename(fields[0][:-1])
        symbol, symbol_type = fields[1], fields[2]
        if object_name not in expected or len(symbol_type) != 1:
            return None
        if sys.platform == "darwin" and symbol.startswith("_"):
            symbol = symbol[1:]
        binding = "WEAK" if symbol_type in _NM_WEAK_TYPES else "GLOBAL"
        undefined = symbol_type in {"U", "u", "w", "v"}
        symbol_kind = "FUNC" if symbol_type == "T" else "NOTYPE"
        symbols[object_name][symbol] = (
            symbol_kind, binding, "UND" if undefined else "DEF"
        )
    return symbols


def _parse_readelf_global_symbols(
    output: str, object_names: tuple[str, ...]
) -> Optional[Dict[str, Dict[str, tuple[str, str, str]]]]:
    """Parse ``readelf --wide --syms`` global/weak ELF metadata."""
    expected = set(object_names)
    symbols: Dict[str, Dict[str, tuple[str, str, str]]] = {
        name: {} for name in object_names
    }
    current: Optional[str] = None
    seen: set[str] = set()
    for line in (output or "").splitlines():
        stripped = line.lstrip()
        if stripped.startswith("File: "):
            current = os.path.basename(stripped[6:].strip())
            if current not in expected:
                return None
            seen.add(current)
            continue
        fields = line.split(None, 7)
        if not fields or not fields[0].endswith(":"):
            continue
        if not fields[0][:-1].isdigit():
            continue
        if current is None or len(fields) < 7:
            return None
        binding = fields[4]
        if binding == "LOCAL":
            continue
        if len(fields) < 8:
            return None
        symbol_kind, section, symbol = fields[3], fields[6], fields[7].strip()
        if not symbol:
            return None
        record = (symbol_kind, binding, section)
        previous = symbols[current].get(symbol)
        if previous is not None and previous != record:
            return None
        symbols[current][symbol] = record
    return symbols if seen == expected else None


def _linker_symbol_name(name: str) -> str:
    """Return the base linker name (ELF symbol versions bind by this name)."""
    return name.split("@", 1)[0]


def _linkage_symbol_violation(
    symbols: Dict[str, Dict[str, tuple[str, str, str]]],
    candidate_function_names: set[str],
    header_function_names: set[str],
) -> Optional[str]:
    """Return a bounded static-linkage symbol-policy violation."""
    code = symbols["code.o"]
    testbench = symbols["tb.o"]
    harness = symbols["harness.o"]
    for object_name, table in symbols.items():
        weak = sorted(
            name for name, (_kind, binding, section) in table.items()
            if binding == "WEAK"
            and not (
                object_name == "harness.o"
                and name == "__lsan_disable"
                and section == "UND"
            )
        )
        if weak:
            return f"weak symbol in {object_name}: {weak[0]}"

    code_nonfunctions: set[str] = set()
    # ELF Type alone is forgeable with inline assembly. Require every function
    # export to be both strong and present in GCC's aux-info C definitions.
    # Ordinary candidate-owned data may remain external when no other oracle
    # object refers to it; the cross-TU intersections below are the authority
    # boundary.
    for name, (symbol_kind, binding, section) in sorted(code.items()):
        if section == "UND":
            continue
        base_name = _linker_symbol_name(name)
        if symbol_kind != "FUNC" and base_name.startswith("__odr_asan."):
            # GCC/ASan emits one linker-visible ODR indicator for each global
            # object. It is compiler-owned metadata, not a candidate linkage
            # surface; the underlying object is still classified below.
            continue
        if base_name.startswith("_"):
            return f"candidate defines implementation-reserved identifier: {name}"
        if symbol_kind != "FUNC":
            code_nonfunctions.add(base_name)
            continue
        if binding != "GLOBAL" or base_name not in candidate_function_names:
            return (
                "candidate export is not a compiler-recognized strong C "
                f"function: {name}"
            )

    def defined(table: Dict[str, tuple[str, str, str]]) -> set[str]:
        return {
            _linker_symbol_name(name)
            for name, (_kind, _binding, section) in table.items()
            if section != "UND"
        }

    def undefined(table: Dict[str, tuple[str, str, str]]) -> set[str]:
        return {
            _linker_symbol_name(name)
            for name, (_kind, _binding, section) in table.items()
            if section == "UND"
        }

    code_defined, code_undefined = defined(code), undefined(code)
    tb_defined, harness_defined = defined(testbench), defined(harness)
    external_data = sorted(
        code_nonfunctions & (undefined(testbench) | undefined(harness))
    )
    if external_data:
        return (
            "candidate external data/non-function symbol: "
            f"{external_data[0]}"
        )
    supplied = sorted(code_undefined & (tb_defined | harness_defined))
    if supplied:
        return f"candidate dependency supplied by harness/testbench: {supplied[0]}"
    duplicate = sorted(code_defined & (tb_defined | harness_defined))
    if duplicate:
        return f"candidate definition interposed by harness/testbench: {duplicate[0]}"
    header_override = sorted(
        code_defined & undefined(testbench) & header_function_names
    )
    if header_override:
        return (
            "candidate definition overrides testbench header dependency: "
            f"{header_override[0]}"
        )
    harness_undefined = undefined(harness)
    harness_override = sorted(code_defined & harness_undefined)
    if harness_override:
        return f"candidate definition overrides harness dependency: {harness_override[0]}"
    tb_harness_override = sorted(
        (tb_defined & harness_undefined) - {"__tb_run", "__tb_canary"}
    )
    if tb_harness_override:
        return (
            "testbench definition overrides harness dependency: "
            f"{tb_harness_override[0]}"
        )
    return None


_PROBE_INFRASTRUCTURE_FAILURE_KINDS = frozenset(
    {"infrastructure_timeout", "infrastructure_error"}
)


def _validated_boolean_probe_status(status: Any) -> bool | str | None:
    """Only exact booleans, inconclusive None and named infrastructure are valid."""
    if status is None or type(status) is bool:
        return status
    if isinstance(status, str) and status in _PROBE_INFRASTRUCTURE_FAILURE_KINDS:
        return status
    return "infrastructure_error"


def _probe_infrastructure_kind(result: Dict[str, Any]) -> Optional[str]:
    """Return an exact adequacy-probe infrastructure kind, never a lookalike."""
    kind = result.get("failure_kind")
    return kind if kind in _PROBE_INFRASTRUCTURE_FAILURE_KINDS else None


def _probe_infrastructure_verdict(
    failures: List[tuple[str, str, List[Any]]],
) -> Dict[str, Any]:
    """Build one bounded, fail-closed discrimination infrastructure verdict.

    A generic error dominates a timeout because only the latter belongs to the
    Axis-B retry allowlist.  Diagnostics are bounded independently of the
    number of constants in an adversarial testbench.
    """
    if not failures:
        raise ValueError("probe infrastructure verdict requires evidence")
    failure_kind = (
        "infrastructure_error"
        if any(item[0] == "infrastructure_error" for item in failures)
        else "infrastructure_timeout"
    )
    errors = []
    for observed_kind, context, details in failures[:8]:
        detail = "; ".join(str(item)[:512] for item in details[:2])
        suffix = f": {detail}" if detail else ""
        errors.append(
            f"Testbench discrimination {context} failed with "
            f"{observed_kind}{suffix}"
        )
    if len(failures) > 8:
        errors.append(
            f"Testbench discrimination omitted {len(failures) - 8} "
            "additional infrastructure diagnostics"
        )
    return {
        "discriminates": True,
        "conclusive": False,
        "errors": errors,
        "failure_kind": failure_kind,
    }


def _probe_compile_infrastructure_kind(response, in_container: bool) -> Optional[str]:
    if _is_spawn_failure(response) or (
        in_container and _is_compile_infrastructure_failure(response)
    ):
        return "infrastructure_error"
    return None


# Standard-include resolution for the testbench TU, force-bound via gcc -include (same mechanism as the shadow
# assert). gen20h proved the include-via-gen-prompt approach (61aaff9/ab028fe/7b9f5fd) is TEACHER-RELIABILITY-
# BOUND and unreliable -- gpt-oss still omits <stdint.h> in the testbench it writes (uint32_t/uint8_t/SIZE_MAX/
# INT_MIN "unknown type" -> ~half the compile-fails). The day's spine: ENFORCE at the gate, don't request from
# the teacher. These are idempotent (include guards) -> safe even if the testbench already #includes them, and
# they cover only STANDARD headers, so the dominant unknown-type bucket resolves REGARDLESS of teacher
# compliance. Applied ONLY to the testbench TU (scaffolding) -- NOT code.c, which must stay self-complete
# (rule-3's job; a missing include in the trained CODE must still fail). USER types (struct Node, ht_t) are
# NOT covered here -- they remain the separate harness-type-share that is scoped, not built.
_TB_STD_INCLUDES_H = (
    "#ifndef __TB_STD_INCLUDES_H\n#define __TB_STD_INCLUDES_H\n"
    "#include <stdint.h>\n#include <stddef.h>\n#include <limits.h>\n"
    "#include <string.h>\n#include <stdlib.h>\n#include <stdbool.h>\n#include <inttypes.h>\n"
    "#include <sys/types.h>\n"   # ssize_t et al. (POSIX, broadly available; the 1 residual in gen20j)
    "#endif\n")

# Clean-room aliases for standard scalar types accepted in shared user-type
# definitions and bound in aux-interface compatibility checks. GCC owns these
# spellings for the exact verdict toolchain; no source-local declaration or
# mutated header macro participates in their canonical form.
_CANONICAL_SCALAR_TYPE_SPELLINGS = {
    "size_t": "__SIZE_TYPE__",
    "ptrdiff_t": "__PTRDIFF_TYPE__",
    "ssize_t": "__PTRDIFF_TYPE__",
    "wchar_t": "__WCHAR_TYPE__",
    "bool": "_Bool",
    "int8_t": "__INT8_TYPE__",
    "uint8_t": "__UINT8_TYPE__",
    "int16_t": "__INT16_TYPE__",
    "uint16_t": "__UINT16_TYPE__",
    "int32_t": "__INT32_TYPE__",
    "uint32_t": "__UINT32_TYPE__",
    "int64_t": "__INT64_TYPE__",
    "uint64_t": "__UINT64_TYPE__",
    "int_least8_t": "__INT_LEAST8_TYPE__",
    "uint_least8_t": "__UINT_LEAST8_TYPE__",
    "int_least16_t": "__INT_LEAST16_TYPE__",
    "uint_least16_t": "__UINT_LEAST16_TYPE__",
    "int_least32_t": "__INT_LEAST32_TYPE__",
    "uint_least32_t": "__UINT_LEAST32_TYPE__",
    "int_least64_t": "__INT_LEAST64_TYPE__",
    "uint_least64_t": "__UINT_LEAST64_TYPE__",
    "int_fast8_t": "__INT_FAST8_TYPE__",
    "uint_fast8_t": "__UINT_FAST8_TYPE__",
    "int_fast16_t": "__INT_FAST16_TYPE__",
    "uint_fast16_t": "__UINT_FAST16_TYPE__",
    "int_fast32_t": "__INT_FAST32_TYPE__",
    "uint_fast32_t": "__UINT_FAST32_TYPE__",
    "int_fast64_t": "__INT_FAST64_TYPE__",
    "uint_fast64_t": "__UINT_FAST64_TYPE__",
    "intptr_t": "__INTPTR_TYPE__",
    "uintptr_t": "__UINTPTR_TYPE__",
    "intmax_t": "__INTMAX_TYPE__",
    "uintmax_t": "__UINTMAX_TYPE__",
}
_SHARED_TYPE_SCALAR_PRELUDE = "".join(
    f"typedef {spelling} {name};\n"
    for name, spelling in _CANONICAL_SCALAR_TYPE_SPELLINGS.items()
)

# Names supplied to the separately compiled testbench by the standard shim.
# If an aux prototype uses one of these spellings, the candidate must compile
# under the same clean alias context; otherwise a source-local typedef or
# implementation-macro mutation can make the identical prototype text carry a
# different register/stack ABI in each translation unit.
_TB_SHIM_INTERFACE_TYPE_NAMES = frozenset(
    {
        "blkcnt_t",
        "blksize_t",
        "bool",
        "dev_t",
        "fsblkcnt_t",
        "fsfilcnt_t",
        "gid_t",
        "id_t",
        "imaxdiv_t",
        "ino_t",
        "int8_t",
        "int16_t",
        "int32_t",
        "int64_t",
        "int_fast8_t",
        "int_fast16_t",
        "int_fast32_t",
        "int_fast64_t",
        "int_least8_t",
        "int_least16_t",
        "int_least32_t",
        "int_least64_t",
        "intmax_t",
        "intptr_t",
        "key_t",
        "max_align_t",
        "mode_t",
        "nlink_t",
        "off_t",
        "pid_t",
        "ptrdiff_t",
        "size_t",
        "ssize_t",
        "suseconds_t",
        "time_t",
        "timer_t",
        "uid_t",
        "uint8_t",
        "uint16_t",
        "uint32_t",
        "uint64_t",
        "uint_fast8_t",
        "uint_fast16_t",
        "uint_fast32_t",
        "uint_fast64_t",
        "uint_least8_t",
        "uint_least16_t",
        "uint_least32_t",
        "uint_least64_t",
        "uintmax_t",
        "uintptr_t",
        "wchar_t",
    }
)
_TB_SHIM_INTERFACE_TYPE_RE = re.compile(
    r"\b(?:"
    + "|".join(
        re.escape(name)
        for name in sorted(_TB_SHIM_INTERFACE_TYPE_NAMES, key=len, reverse=True)
    )
    + r")\b"
)


# A reasoning trace is gold-tier only if it cites a recognised standard, which the
# Teacher contract mandates ("cite specific standards, e.g. MEM35-C"). This anchors
# the <thought> the model is trained to emit to verifiable authority rather than
# free-form prose. Covers SEI CERT C rule IDs, CWE, ISO C11, MISRA, and POSIX.
_STANDARD_CITATION = re.compile(
    r"\b[A-Z]{3}\d{2}-C\b"               # SEI CERT C rule id, e.g. MEM35-C, ARR30-C
    r"|\bCWE-\d+\b"                      # CWE reference, e.g. CWE-416
    r"|\bISO\s*/?\s*IEC\s*9899\b"        # ISO/IEC 9899 (the C standard)
    r"|\bISO\s+C(?:99|11|17|23)?\b"      # "ISO C11" / "ISO C"
    r"|\bC11\b"
    r"|\bMISRA\b"
    r"|\bSEI\s+CERT\b"
    r"|\bPOSIX\b",
    re.IGNORECASE,
)

MIN_REASONING_CHARS = 30
MIN_REASONING_WORDS = 6
_REASONING_DELIMITER_RE = re.compile(
    r"</?(?:thought|think)>", re.IGNORECASE)


def reasoning_to_text(reasoning: Any) -> str:
    """Recursively normalise a reasoning trace to text. The Teacher emits the trace as a
    string, a JSON list of numbered steps, or a (sometimes nested) dict of sections
    (e.g. {step: {Logic: ..., FOL: ...}}). Flatten any of these to clean text rather
    than rejecting them or baking a Python list/dict-repr into <thought>."""
    if isinstance(reasoning, (list, tuple)):
        return "\n".join(reasoning_to_text(x) for x in reasoning)
    if isinstance(reasoning, dict):
        parts = []
        for key, value in reasoning.items():
            vtext = reasoning_to_text(value)
            parts.append(f"{key}: {vtext}" if vtext else str(key))
        return "\n".join(parts)
    if reasoning is None:
        return ""
    return reasoning if isinstance(reasoning, str) else str(reasoning)


def reasoning_body_text(reasoning: Any) -> str:
    """Flatten reasoning and remove reserved envelope aliases."""
    return _REASONING_DELIMITER_RE.sub(
        "", reasoning_to_text(reasoning)).strip()


def resolve_reasoning_field(
    record: Any,
    aliases: tuple[str, ...] = ("reasoning", "thought", "premise", "logic"),
) -> tuple[Any, str]:
    """Resolve one unambiguous legacy reasoning field and its clean body."""
    if not isinstance(record, dict):
        raise TypeError(
            f"reasoning record must be dict, got {type(record).__name__}")
    present = [(key, record[key]) for key in aliases if key in record]
    if not present:
        return "", ""
    supported = (str, list, tuple, dict)
    for key, value in present:
        if value is not None and not isinstance(value, supported):
            raise TypeError(
                f"reasoning alias {key!r} must be text/list/tuple/dict/null, "
                f"got {type(value).__name__}")
    normalized = [
        (key, value, reasoning_body_text(value))
        for key, value in present
    ]
    bodies = {body for _key, _value, body in normalized}
    if len(bodies) != 1:
        keys = ", ".join(key for key, _value, _body in normalized)
        raise ValueError(
            f"conflicting reasoning aliases ({keys}); refusing ambiguous trace")
    _key, value, body = normalized[0]
    return value, body


def verify_reasoning(reasoning: Any, require_citation: bool = False) -> Dict[str, Any]:
    """Deterministic (no-API) gate on a chain-of-thought trace.

    Passes when the trace is a substantive derivation. Citation of a recognised
    standard is an OPTIONAL gold-tier filter (`require_citation=True`).
    Returns {passed, errors, citations}.

    L-1 (NOT a soundness layer): this is a TRAINING-SIGNAL-QUALITY filter, not a correctness
    gate. It checks length/word-count presence (>=30 chars, >=6 words) and, optionally, that a
    recognised-standard token appears *anywhere* -- both trivially satisfiable, neither carrying
    any correctness guarantee about the code. Do NOT count a `verify_reasoning` pass as
    verification in soundness accounting; correctness comes solely from the compiler oracle +
    testbench adequacy. It exists to keep training traces non-vacuous, not to prove anything."""
    result: Dict[str, Any] = {"passed": False, "errors": [], "citations": []}
    if not isinstance(reasoning, (str, list, tuple, dict)):
        result["errors"].append(f"Reasoning must be text/list/dict, got {type(reasoning).__name__}")
        return result
    text = reasoning_body_text(reasoning)
    if len(text) < MIN_REASONING_CHARS or len(text.split()) < MIN_REASONING_WORDS:
        result["errors"].append("Reasoning trace is empty or too short to be a derivation")
        return result
    citations = _STANDARD_CITATION.findall(text)
    result["citations"] = citations
    if require_citation and not citations:
        result["errors"].append(
            "Reasoning cites no recognised standard (SEI CERT / ISO C11 / CWE / MISRA / POSIX)")
        return result
    result["passed"] = True
    return result


_FUNC_DEF_NAME = re.compile(r"\b([A-Za-z_]\w*)\s*\([^;{}]*\)\s*\{")
_C_KEYWORDS = {"if", "for", "while", "switch", "do", "else", "return", "sizeof"}
# A real test must compare something: assert(...) or an (in)equality operator. Bare
# `<`/`>` is excluded so `#include <stdio.h>` is not mistaken for a comparison.
_TESTBENCH_CHECK = re.compile(r"\bassert\s*\(|[=!<>]=")


def _defined_function_names(code: str) -> set:
    stripped = _strip_comments_and_strings(code or "")
    return {m.group(1) for m in _FUNC_DEF_NAME.finditer(stripped)
            if m.group(1) not in _C_KEYWORDS}


# Full function-definition header: '<ret-type...> name(params)' before the body brace.
_FUNC_DEF_SIG = re.compile(r"([A-Za-z_][\w\s\*]*?\b[A-Za-z_]\w*\s*\([^;{}]*\))\s*\{")


def _c_physical_lines(text: str) -> list[str]:
    """Split only at C physical CR/LF line endings.

    ``str.splitlines`` also treats Unicode NEL/LS/PS as separators, while GCC
    leaves those bytes inside one preprocessing directive.  Using Python's
    broader line model can therefore expose directive text to the signature
    regex even though the compiler still sees it as macro replacement text.
    """
    lines: list[str] = []
    start = 0
    for ending in re.finditer(r"\r\n|\r|\n", text):
        lines.append(text[start:ending.end()])
        start = ending.end()
    if start < len(text):
        lines.append(text[start:])
    return lines


def _blank_preprocessor_directives(code: str) -> str:
    """Blank physical preprocessor lines while preserving source layout.

    ``_FUNC_DEF_SIG`` deliberately accepts multiline C headers, so an unmasked
    ``#define`` can otherwise become the apparent return type of the next real
    function, or a function-like X-macro followed by a ``{`` initializer can
    look like a definition itself.  Detect directives on a length-preserving
    non-code view, then blank every continued physical line.  Continuation is
    read from the original text because C splices backslash-newline before
    removing comments or recognizing string literals.
    """
    if not code:
        return code
    probe_chars = list(blank_noncode(code))
    for index, char in enumerate(code):
        if char in "\r\n":
            probe_chars[index] = char
    probe_lines = _c_physical_lines("".join(probe_chars))
    source_lines = _c_physical_lines(code)
    out = list(code)
    offset = 0
    continued = False
    for source_line, probe_line in zip(source_lines, probe_lines):
        directive_prefix = probe_line.lstrip(" \t")
        directive = continued or directive_prefix.startswith(("#", "%:"))
        if directive:
            for index, char in enumerate(source_line, start=offset):
                if char not in "\r\n":
                    out[index] = " "
            physical = source_line
            if physical.endswith("\r\n"):
                physical = physical[:-2]
            elif physical.endswith(("\r", "\n")):
                physical = physical[:-1]
            continued = physical.endswith("\\")
        else:
            continued = False
        offset += len(source_line)
    return "".join(out)


_GNU_PHYSICAL_LINE_MARKER_RE = re.compile(
    r"^[ \t]*(?:#|%:)[ \t]*\d+[ \t]+.*[ \t]+(?:1|2)"
    r"(?:[ \t]+\d+)*[ \t]*$",
    re.MULTILINE,
)


def _has_source_physical_line_marker(code: str) -> bool:
    """Reject source-authored GCC include-entry/return marker flags.

    Numeric linemarkers with trailing flag 1/2 are preprocessor-output syntax,
    not ISO C ``#line``. A source pragma can suppress GCC's pedantic warning and
    otherwise forge physical include transitions in our trusted relabelling
    pass. Blank comments/literals, splice C physical continuations, then screen
    only directive-shaped logical lines. Standard ``#line N \"file\"`` remains
    accepted because it carries no physical flag.
    """
    blanked = blank_noncode(code or "")
    logical = re.sub(r"\\(?:\r\n|\r|\n)", "", blanked)
    return _GNU_PHYSICAL_LINE_MARKER_RE.search(logical) is not None


def extract_signatures(code: str) -> list:
    """Best-effort regex extraction (NO compile) of the signature headers of functions DEFINED in
    ``code`` -- ``['<ret> name(params)', ...]`` in source order (helpers first, the primary/last-
    defined function last). Tolerates code that does not compile; used to tell a testbench-writer
    which interface to call WITHOUT exposing the implementation body (so it can't crib behavior)."""
    stripped = _strip_comments_and_strings(
        _blank_preprocessor_directives(code or "")
    )
    sigs = []
    for m in _FUNC_DEF_SIG.finditer(stripped):
        sig = " ".join(m.group(1).split())
        name_m = re.match(r".*?\b([A-Za-z_]\w*)\s*\(", sig)
        if name_m and name_m.group(1) not in _C_KEYWORDS:
            sigs.append(sig)
    return sigs


def _signature_function_name(signature: str) -> Optional[str]:
    """Return the defined function name from an extracted signature header."""
    # Function-pointer returns place the real name inside ``(*name(args))``;
    # the ordinary first-call-shaped regex would misread the leading return
    # type in ``int(*chooser(void))(int)`` as function name ``int``.
    match = re.search(
        r"\(\s*\*+\s*([A-Za-z_]\w*)\s*\(", signature or ""
    )
    if match is None:
        match = re.search(r"\b([A-Za-z_]\w*)\s*\(", signature or "")
    return match.group(1) if match else None


def _compiler_defined_signatures(
    code: str,
    verifier: "VerificationEngine",
) -> list[str]:
    """Return GCC-preprocessed signatures for definitions in ``code``.

    Test-evolution target binding is verdict-sensitive: a regex cannot model
    inactive conditional groups or macro-expanded definitions.  Reuse GCC's
    ``-aux-info`` view so only definitions in the translation unit the oracle
    actually compiled can become probe targets.  Any tool/infrastructure fault
    returns no signatures and therefore makes the additive gate fail open.
    """
    try:
        mode, host_cc = verifier._verdict_toolchain()
        if mode == "none":
            return []
        in_container = mode == "container"
        cc = "gcc" if in_container else host_cc
        with tempfile.TemporaryDirectory(dir=verifier._scratch_root()) as directory:
            prototypes = verifier._code_prototypes(
                code, cc, in_container, directory
            )
    except (AttributeError, OSError, subprocess.SubprocessError):
        return []
    if not isinstance(prototypes, str):
        return []
    signatures: list[str] = []
    for prototype in prototypes.splitlines():
        match = _PROTO_SIG.match(prototype.strip())
        if not match:
            continue
        return_type, name, params = match.groups()
        signatures.append(
            f"{' '.join(return_type.split())} {name}({' '.join(params.split())})"
        )
    return signatures


_GCC_LINE_MARKER_RE = re.compile(
    r'^\s*#\s+(?P<line>\d+)\s+"(?P<file>(?:\\.|[^"\\])*)"'
    r'(?P<flags>(?:\s+\d+)*)\s*$'
)

_AUX_PRIMARY_LABEL = "__cmodels_primary__"


def _line_marker_is_primary_file(
    filename: str,
    primary_filename: str,
    primary_aliases: Optional[set[str]] = None,
) -> bool:
    """Whether a GCC include marker names the trusted primary physical file."""
    normalized = filename.replace("\\", "/")
    aliases = {primary_filename, "./" + primary_filename}
    aliases.update(
        alias.replace("\\", "/") for alias in (primary_aliases or set())
    )
    return normalized in aliases


def _line_marker_transition(
    marker: re.Match,
    primary_filename: str,
    physical_primary: bool,
    include_stack: List[bool],
    primary_aliases: Optional[set[str]] = None,
) -> bool:
    flags = {
        int(value)
        for value in marker.group("flags").split()
        if value.isdigit()
    }
    if 1 in flags and 2 not in flags:
        include_stack.append(physical_primary)
        return _line_marker_is_primary_file(
            marker.group("file"), primary_filename, primary_aliases
        )
    if 2 in flags and 1 not in flags:
        return include_stack.pop() if include_stack else True
    # A standard #line directive changes only logical filename/line. It must
    # not relabel the physical include that owns subsequent source.
    return physical_primary


def _primary_preprocessed_source(
    preprocessed: str,
    primary_filename: str,
    primary_aliases: Optional[set[str]] = None,
) -> str:
    """Return compiler-active source owned by the primary physical file.

    GCC flags physical include entry/return with ``1``/``2``. Standard #line
    directives carry neither, so candidate-controlled logical filenames cannot
    relabel headers. A guarded recursive include of the actual primary file is
    retained; ordinary header bodies are removed.
    """
    physical_primary = True
    include_stack: List[bool] = []
    primary: list[str] = []
    for physical_line in _c_physical_lines(preprocessed or ""):
        line = physical_line.rstrip("\r\n")
        marker = _GCC_LINE_MARKER_RE.match(line)
        if marker is not None:
            physical_primary = _line_marker_transition(
                marker,
                primary_filename,
                physical_primary,
                include_stack,
                primary_aliases,
            )
            continue
        if physical_primary:
            primary.append(physical_line)
    return "".join(primary)


def _sanitize_preprocessed_line_markers(
    preprocessed: str,
    primary_filename: str,
    primary_aliases: Optional[set[str]] = None,
) -> str:
    """Relabel all GCC line markers with compiler-owned aux-info names."""
    physical_primary = True
    include_stack: List[bool] = []
    output: List[str] = []
    for physical_line in _c_physical_lines(preprocessed or ""):
        line = physical_line.rstrip("\r\n")
        marker = _GCC_LINE_MARKER_RE.match(line)
        if marker is None:
            output.append(physical_line)
            continue
        physical_primary = _line_marker_transition(
            marker,
            primary_filename,
            physical_primary,
            include_stack,
            primary_aliases,
        )
        label = _AUX_PRIMARY_LABEL if physical_primary else "__cmodels_header__"
        output.append(
            f'# {marker.group("line")} "{label}"'
            f'{marker.group("flags")}\n'
        )
    return "".join(output)


def _compiler_preprocessed_code(
    code: str,
    verifier: "VerificationEngine",
) -> Optional[str]:
    """Return active candidate source under the oracle's compile macros.

    The source is written under the oracle basename ``code.c`` so ``__FILE__``
    and ``__BASE_FILE__`` retain their verdict semantics.  Included header
    bodies are excluded from the returned analysis view; the original source,
    never this preprocessed text, remains the executable probe payload.
    """
    if _has_source_physical_line_marker(code):
        return None
    try:
        mode, host_cc = verifier._verdict_toolchain()
        if mode == "none":
            return None
        in_container = mode == "container"
        cc = "gcc" if in_container else host_cc
        with tempfile.TemporaryDirectory(dir=verifier._scratch_root()) as directory:
            with open(os.path.join(directory, "code.c"), "w") as handle:
                handle.write(code)
            output_name = "." + os.urandom(12).hex() + ".i"
            result = verifier._gcc_run(
                cc,
                list(verifier._STD_COMPILE_FLAGS)
                + ["-E", "code.c", "-o", output_name],
                in_container,
                directory,
                timeout=15,
            )
            output_path = os.path.join(directory, output_name)
            if result.returncode != 0 or not os.path.isfile(output_path):
                return None
            if os.path.getsize(output_path) > verifier._STDOUT_CAP_BYTES:
                return None
            with open(output_path, "r", errors="replace") as handle:
                return _primary_preprocessed_source(
                    handle.read(),
                    "code.c",
                    {
                        os.path.join(directory, "code.c"),
                        "/proc/self/cwd/code.c",
                        "/src/code.c",
                    },
                )
    except (AttributeError, OSError, subprocess.SubprocessError):
        return None


def _compiler_preprocessed_testbench(
    code: str,
    testbench: str,
    verifier: "VerificationEngine",
    signatures: Optional[List[str]] = None,
) -> Optional[str]:
    """Return active, macro-expanded primary testbench source.

    Target binding and seed discovery must see the same preprocessing branch and
    sanitizer-defined macro surface as the oracle's ``tb.c`` translation unit.
    Included header bodies are removed before lexical call discovery.  Any
    preprocessing/tooling fault returns ``None`` so this reject-only gate fails
    open instead of consulting raw, possibly inactive source.
    """
    if _has_source_physical_line_marker(testbench):
        return None
    transformed = _rename_tb_main(testbench)
    if transformed is None:
        return None
    try:
        mode, host_cc = verifier._verdict_toolchain()
        if mode == "none":
            return None
        in_container = mode == "container"
        cc = "gcc" if in_container else host_cc
        with tempfile.TemporaryDirectory(dir=verifier._scratch_root()) as directory:
            include_dir = os.path.join(directory, "tbinc")
            os.makedirs(include_dir, exist_ok=True)
            with open(os.path.join(include_dir, "stdinc.h"), "w") as handle:
                handle.write(_TB_STD_INCLUDES_H)
            with open(os.path.join(include_dir, "assert.h"), "w") as handle:
                handle.write(_SHADOW_ASSERT_H)
            source_path = os.path.join(directory, "tb.c")
            prototypes = "\n".join(
                f"extern {signature};" for signature in (signatures or [])
            )
            prototype_reset = (
                _prototype_macro_reset(prototypes) if prototypes else None
            )
            user_start = "__cmodels_" + os.urandom(12).hex() + "_user_start"
            user_end = "__cmodels_" + os.urandom(12).hex() + "_user_end"
            marked_transformed = (
                f"int {user_start};\n"
                '#line 1 "tb.c"\n'
                + transformed
                + f"\nint {user_end};\n"
            )
            usertypes = verifier._checked_user_types(
                code, cc, in_container
            )
            usertypes_path = os.path.join(include_dir, "usertypes.h")
            with open(usertypes_path, "w") as handle:
                handle.write(usertypes)
            canary = "\nvoid __tb_canary(void){ assert(0); }\n"
            source_variants = [
                prototypes + "\n" + marked_transformed + canary
            ]
            repeated_usertypes = (
                verifier._checked_user_types(testbench, cc, in_container)
                if usertypes
                else ""
            )
            compatible_repetition = bool(usertypes) and (
                _shared_type_declarations_present(
                    usertypes, repeated_usertypes
                )
            )
            if compatible_repetition:
                # Recovery is allowed only when the testbench's definitions
                # pass the same context checks and are token-equivalent to the
                # candidate-owned definitions.  Otherwise an incompatible
                # repeated ABI must fail closed rather than bypass injection.
                source_variants.append(source_variants[0])
                if prototypes and prototype_reset is not None:
                    # Candidate prototypes cannot precede repeated definitions,
                    # but they must not be dropped: append them after the
                    # testbench so GCC rejects any incompatible declaration.
                    source_variants.append(
                        marked_transformed
                        # Two compiler-owned newlines close a trailing // even
                        # when an untrusted final backslash/trigraph consumes
                        # the first newline during phase-2 splicing.
                        + "\n\n"
                        + prototype_reset
                        + prototypes
                        + canary
                    )
            compile_flags = list(verifier._STD_COMPILE_FLAGS) + [
                "-UNDEBUG",
                "-I",
                "tbinc",
                "-include",
                "tbinc/stdinc.h",
                "-include",
                "tbinc/usertypes.h",
                "-include",
                "tbinc/assert.h",
            ]
            chosen = not usertypes
            if chosen:
                # No user-type injection means the isolated oracle has no
                # fallback rung: an already-admitted sample necessarily used
                # this first source shape. Avoid a redundant compile on the
                # dominant path and preprocess it directly.
                with open(source_path, "w") as handle:
                    handle.write(source_variants[0])
            else:
                for index, source in enumerate(source_variants):
                    if index == 1:
                        with open(usertypes_path, "w") as handle:
                            handle.write("")
                    with open(source_path, "w") as handle:
                        handle.write(source)
                    binding_object = "." + os.urandom(12).hex() + ".o"
                    compiled = verifier._gcc_run(
                        cc,
                        compile_flags
                        + ["-c", "tb.c", "-o", binding_object],
                        in_container,
                        directory,
                        timeout=15,
                    )
                    try:
                        os.remove(os.path.join(directory, binding_object))
                    except OSError:
                        pass
                    if compiled.returncode == 0:
                        chosen = True
                        break
            if not chosen:
                return None
            output_name = "." + os.urandom(12).hex() + ".i"
            result = verifier._gcc_run(
                cc,
                compile_flags + ["-E", "tb.c", "-o", output_name],
                in_container,
                directory,
                timeout=15,
            )
            output_path = os.path.join(directory, output_name)
            if result.returncode != 0 or not os.path.isfile(output_path):
                return None
            if os.path.getsize(output_path) > verifier._STDOUT_CAP_BYTES:
                return None
            with open(output_path, "r", errors="replace") as handle:
                active = _primary_preprocessed_source(
                    handle.read(),
                    "tb.c",
                    {
                        os.path.join(directory, "tb.c"),
                        "/proc/self/cwd/tb.c",
                        "/src/tb.c",
                    },
                )
            # Return only the compiler-active user source.  Compiler-owned
            # prototypes live outside random marker declarations so their
            # identifiers cannot manufacture candidate references.
            start_at = active.find(user_start)
            end_at = active.find(user_end, start_at + len(user_start))
            if start_at < 0 or end_at < 0:
                return None
            start_at = active.find(";", start_at)
            if start_at < 0:
                return None
            return active[start_at + 1:end_at]
    except (AttributeError, OSError, subprocess.SubprocessError):
        return None


def _bound_called_signatures(
    signatures: List[str],
    active_testbench: str,
) -> List[str]:
    """Return compiler signatures reached directly or through a called pointer."""
    signature_names = {
        name
        for signature in signatures
        if (name := _signature_function_name(signature)) is not None
    }
    called = (
        _called_in_executable(active_testbench)
        | _candidate_identifier_references(
            active_testbench, signature_names
        )
    )
    pointer_targets, _unresolved = _function_pointer_binding_analysis(
        active_testbench
    )
    targets: List[str] = []
    for signature in signatures:
        name = _signature_function_name(signature)
        if name is None:
            continue
        if name in called or name in pointer_targets:
            targets.append(signature)
    return targets


# gcc -aux-info line, e.g.  /* /abs/code.c:3:NF */ extern int add (int a, int b); /* ... */
# The flags field (NF / NC / ...) contains 'F' iff the function is DEFINED in the scanned TU,
# so filtering on 'F' yields exactly code's own functions (not ones declared by #included headers).
_AUX_PROTO = re.compile(
    r"/\*\s*" + re.escape(_AUX_PRIMARY_LABEL)
    + r":\d+:([A-Za-z]*)\s*\*/\s*(extern\b[^;\n]*;)"
)

_AUX_DUPLICATE_QUALIFIER = re.compile(
    r"\b(const|volatile|restrict)(?:\s+\1\b)+"
)

_AUX_ANY_PROTO = re.compile(
    r"/\*\s*(.+?):\d+:[A-Za-z]*\s*\*/\s*(extern\b[^;\n]*;)"
)


def _extract_prototypes(aux_text: str) -> Optional[str]:
    """Pull the forward declarations of functions DEFINED in `code` out of a gcc -aux-info dump.
    These are injected into the isolated testbench TU so it can call code's functions without
    sharing code's preprocessor state. Old-style definitions carry aux flag
    ``O``; reject them because aux renders promoted K&R parameters as a false
    modern prototype and source pragmas can suppress warning-based guards."""
    protos = []
    for line in (aux_text or "").splitlines():
        m = _AUX_PROTO.search(line)
        if m and "F" in m.group(1):
            if "O" in m.group(1):
                return None
            # GCC aux-info can repeat an idempotent qualifier when a typedef
            # already carries it, e.g. `const const Foo`.  The declaration is
            # semantically valid, but -Werror=duplicate-decl-specifier rejects
            # the generated scaffold.  Normalize only adjacent identical C
            # qualifiers in compiler-produced metadata; candidate source and
            # user typedefs remain untouched.
            prototype = _AUX_DUPLICATE_QUALIFIER.sub(r"\1", m.group(2).strip())
            prototype = _normalize_aux_parameter_names(prototype)
            protos.append(prototype)
    return "\n".join(protos)


# Parse an extern prototype "extern <ret> <name> (<params>);" into (ret, name, params).
_PROTO_SIG = re.compile(r"^extern\s+(.*?)([A-Za-z_]\w*)\s*\((.*)\)\s*;$")
_TYPE_WORDS = {"int", "char", "long", "short", "unsigned", "signed", "float", "double",
               "void", "const", "volatile", "struct", "union", "enum", "_Bool", "size_t"}


def _prototype_function_names(prototypes: str) -> Optional[set[str]]:
    """Return function names from compiler-normalized aux prototypes."""
    names: set[str] = set()
    for prototype in (prototypes or "").splitlines():
        name = _signature_function_name(prototype.strip())
        if name is None or name in names:
            return None
        names.add(name)
    return names


def _header_function_names(aux_text: str) -> set[str]:
    """Return functions GCC records as declared outside the generated TB TU."""
    names: set[str] = set()
    for line in (aux_text or "").splitlines():
        match = _AUX_ANY_PROTO.search(line)
        if match is None or os.path.basename(match.group(1)) == "tb.c":
            continue
        prototype = _PROTO_SIG.match(match.group(2).strip())
        if prototype is not None:
            names.add(prototype.group(2))
    return names


def _split_parameter_declarations(params: str) -> list[str]:
    """Split compiler-emitted parameters at top-level commas only."""
    parts: list[str] = []
    start = 0
    paren = bracket = 0
    for index, char in enumerate(params or ""):
        if char == "(":
            paren += 1
        elif char == ")":
            paren = max(0, paren - 1)
        elif char == "[":
            bracket += 1
        elif char == "]":
            bracket = max(0, bracket - 1)
        elif char == "," and paren == 0 and bracket == 0:
            parts.append(params[start:index])
            start = index + 1
    parts.append((params or "")[start:])
    return parts


def _parameter_declarator_name(parameter: str) -> Optional[str]:
    """Return the declared name from one GCC aux-info parameter."""
    pointer = re.search(
        r"\(\s*\*+(?:\s*(?:const|volatile|restrict)\b)*"
        r"\s*([A-Za-z_]\w*)\b",
        parameter or "",
    )
    if pointer is not None:
        return pointer.group(1)
    surface = list(parameter or "")
    depth = 0
    for index, char in enumerate(parameter or ""):
        old_depth = depth
        if char in "([":
            depth += 1
        elif char in ")]":
            depth = max(0, depth - 1)
        if old_depth > 0 or char in "()[]":
            surface[index] = " "
    identifiers = re.findall(r"\b[A-Za-z_]\w*\b", "".join(surface))
    if not identifiers or identifiers[-1] in _TYPE_WORDS:
        return None
    return identifiers[-1]


def _normalize_aux_parameter_names(prototype: str) -> str:
    """Rename non-semantic aux parameter names away from later macros."""
    function_name = _signature_function_name(prototype)
    if function_name is None:
        return prototype
    function = re.search(
        r"\b" + re.escape(function_name) + r"\s*\(", prototype
    )
    if function is None:
        return prototype
    opening = prototype.find("(", function.start())
    depth = 0
    closing: Optional[int] = None
    for index in range(opening, len(prototype)):
        if prototype[index] == "(":
            depth += 1
        elif prototype[index] == ")":
            depth -= 1
            if depth == 0:
                closing = index
                break
    if closing is None:
        return prototype
    normalized: list[str] = []
    for index, parameter in enumerate(
        _split_parameter_declarations(prototype[opening + 1:closing])
    ):
        name = _parameter_declarator_name(parameter)
        if name is None or re.fullmatch(r"[A-Z_][A-Z0-9_]*", name) is None:
            normalized.append(parameter)
            continue
        occurrences = list(re.finditer(r"\b" + re.escape(name) + r"\b", parameter))
        if not occurrences:
            normalized.append(parameter)
            continue
        occurrence = occurrences[-1]
        normalized.append(
            parameter[:occurrence.start()]
            + f"__cmodels_arg_{index}"
            + parameter[occurrence.end():]
        )
    return (
        prototype[:opening + 1]
        + ",".join(normalized)
        + prototype[closing:]
    )


def _prototype_interface_type_identifiers(prototypes: str) -> set[str]:
    """Return type/tag/typedef identifiers, excluding function/declarator names."""
    identifiers: set[str] = set()
    for line in (prototypes or "").splitlines():
        match = _PROTO_SIG.match(line.strip())
        if match is None:
            continue
        return_type, _function_name, params = match.groups()
        identifiers.update(re.findall(r"\b[A-Za-z_]\w*\b", return_type))
        for parameter in _split_parameter_declarations(params):
            parameter_tokens = re.findall(r"\b[A-Za-z_]\w*\b", parameter)
            parameter_identifiers = set(parameter_tokens)
            declarator_name = _parameter_declarator_name(parameter)
            if (
                declarator_name is not None
                and parameter_tokens.count(declarator_name) == 1
            ):
                parameter_identifiers.discard(declarator_name)
            identifiers.update(parameter_identifiers)
    return identifiers


_EXTENDED_IDENTIFIER_RE = re.compile(
    r"[^\W\d]\w*|\$[A-Za-z_]\w*|\\(?:u[0-9A-Fa-f]{4}|U[0-9A-Fa-f]{8})"
)


def _canonical_identifier(identifier: str) -> str:
    """Normalize a compiler-rendered universal character identifier."""
    if re.fullmatch(r"\\u[0-9A-Fa-f]{4}|\\U[0-9A-Fa-f]{8}", identifier):
        return chr(int(identifier[2:], 16))
    return identifier


def _brace_depths(source: str) -> list[int]:
    """Return lexical brace depth before every source offset."""
    view = _blank_noncode(_blank_preprocessor_directives(source or ""))
    depths = [0] * (len(view) + 1)
    depth = 0
    for index, char in enumerate(view):
        depths[index] = depth
        if char == "{":
            depth += 1
        elif char == "}":
            depth = max(0, depth - 1)
    depths[len(view)] = depth
    return depths


def _external_void_pointer_functions(prototypes: str) -> set[str]:
    """Return public candidate functions whose ABI exposes ``void *``."""
    names: set[str] = set()
    void_pointer = re.compile(
        r"\bvoid\b(?:\s+(?:const|volatile|restrict)\b)*\s*\*"
    )
    for line in (prototypes or "").splitlines():
        match = _PROTO_SIG.fullmatch(line.strip())
        if match is not None and void_pointer.search(
            match.group(1) + " " + match.group(3)
        ):
            names.add(match.group(2))
    return names


def _function_definition_body(source: str, name: str) -> Optional[str]:
    """Return one compiler-active function body by exact definition name."""
    view = _blank_noncode(_blank_preprocessor_directives(source or ""))
    for match in _FUNC_DEF_SIG.finditer(view):
        if _signature_function_name(match.group(1)) != name:
            continue
        opening = match.end() - 1
        depth = 1
        closing = opening + 1
        while closing < len(view) and depth:
            if view[closing] == "{":
                depth += 1
            elif view[closing] == "}":
                depth -= 1
            closing += 1
        if depth == 0:
            return source[opening + 1:closing - 1]
    return None


def _type_names_in_declarations(source: str, *, block_scope: bool) -> set[str]:
    """Return typedef aliases and named tags at the requested lexical scope."""
    translated = _translation_phase_2_view(source or "")
    view = _blank_noncode(_blank_preprocessor_directives(translated))
    depths = _brace_depths(translated)
    names: set[str] = set()
    identifier = _EXTENDED_IDENTIFIER_RE.pattern
    for match in re.finditer(r"\btypedef\b[^;]*;", view):
        if (depths[match.start()] > 0) != block_scope:
            continue
        identifiers = _EXTENDED_IDENTIFIER_RE.findall(match.group(0))
        if len(identifiers) >= 2:
            names.add(_canonical_identifier(identifiers[-1]))
    for match in re.finditer(
        rf"\b(?:struct|union|enum)\s+({identifier})\s*(?:__attribute(?:__)?\s*\([^;]*?\)\s*)?\{{",
        view,
    ):
        if (depths[match.start()] > 0) == block_scope:
            names.add(_canonical_identifier(match.group(1)))
    return names


def _pointer_cast_type_names(source: str) -> set[str]:
    """Return named cast targets used to reinterpret pointer storage."""
    view = _blank_noncode(_translation_phase_2_view(source or ""))
    identifier = _EXTENDED_IDENTIFIER_RE.pattern
    return {
        _canonical_identifier(match.group(1))
        for match in re.finditer(
            rf"\(\s*(?:(?:const|volatile|restrict)\s+)*"
            rf"(?:(?:struct|union|enum)\s+)?({identifier})\s*\*+\s*\)",
            view,
        )
    }


def _macro_mutation_names(source: str) -> set[str]:
    """Return ordinary and extended identifiers mutated by directives."""
    identifier = _EXTENDED_IDENTIFIER_RE.pattern
    return {
        _canonical_identifier(name)
        for name in re.findall(
            rf"(?mi)^[^\S\n]*(?:#|%:)[^\S\n]*(?:define|undef)"
            rf"[^\S\r\n]+({identifier})",
            _directive_scan_view(source),
        )
    }


def _has_block_scope_include(source: str) -> bool:
    """Whether source enters a header while a compound scope is open."""
    translated = _translation_phase_2_view(source or "")
    directive_view = _directive_scan_view(translated)
    depths = _brace_depths(translated)
    return any(
        depths[match.start()] > 0
        for match in re.finditer(
            r"(?mi)^[^\S\n]*(?:#|%:)[^\S\n]*include\b",
            directive_view,
        )
    )


def _testbench_type_authority_violation(
    code_active: str,
    testbench: str,
    active_testbench: str,
    prototypes: str,
) -> Optional[str]:
    """Reject testbench type rebinding behind a candidate ``void *`` ABI."""
    if not _external_void_pointer_functions(prototypes):
        return None
    shared_names = _type_names_in_declarations(code_active, block_scope=False)
    if not shared_names:
        return None
    if shared_names & _type_names_in_declarations(
        active_testbench, block_scope=True
    ):
        return "block-scope type declaration shadows candidate authority"
    if shared_names & _macro_mutation_names(testbench):
        return "testbench macro mutates a candidate-owned type name"
    raw_tokens = [
        _canonical_identifier(token)
        for token in _EXTENDED_IDENTIFIER_RE.findall(
            _blank_noncode(_translation_phase_2_view(testbench or ""))
        )
    ]
    active_tokens = [
        _canonical_identifier(token)
        for token in _EXTENDED_IDENTIFIER_RE.findall(
            _blank_noncode(active_testbench or "")
        )
    ]
    for name in shared_names:
        if raw_tokens.count(name) > active_tokens.count(name):
            return "testbench preprocessing rewrites a candidate-owned type"
    if _has_block_scope_include(testbench):
        return "block-scope header entry can rebind a candidate-owned type"
    return None


def _binding_tracker_source(
    prototypes: str,
    required_names: set[str],
    check_name: str,
    observer_name: str,
    failure_name: str,
    assertion_site_ids: list[int],
) -> Optional[tuple[str, str, str, list[str]]]:
    """Build separate semantic observers and runtime-call wrappers.

    The semantic oracle must not contain ``__wrap_*`` symbols: candidate code
    can inspect its own ELF image and select verifier-only behavior.  Assertion
    observation therefore links into the semantic binary alone; target wrappers
    live in a second proof binary whose success can never rescue semantic
    failure.
    """
    parsed: dict[str, tuple[str, str]] = {}
    for line in (prototypes or "").splitlines():
        match = _PROTO_SIG.fullmatch(line.strip())
        if match is not None:
            parsed[match.group(2)] = (match.group(1).strip(), match.group(3).strip())
    if (
        not required_names
        or not required_names.issubset(parsed)
        or len(assertion_site_ids) > 4096
        or len(set(assertion_site_ids)) != len(assertion_site_ids)
        or any(site < 0 for site in assertion_site_ids)
    ):
        return None
    token = os.urandom(10).hex()
    observer_source: list[str] = [
        f"void {failure_name}(void){{ _Exit(7); }}\n",
    ]
    wrapper_source: list[str] = []
    wrapper_checks: list[str] = []
    wrap_flags: list[str] = []
    for index, name in enumerate(sorted(required_names)):
        return_type, params = parsed[name]
        if "..." in params:
            return None
        parameter_parts = (
            []
            if params in ("", "void")
            else _split_parameter_declarations(params)
        )
        argument_names: list[str] = []
        for parameter in parameter_parts:
            parameter_name = _parameter_declarator_name(parameter)
            if parameter_name is None:
                return None
            argument_names.append(parameter_name)
        seen_name = f"__cmodels_{token}_seen_{index}"
        wrapper_source.append(f"static int {seen_name};\n")
        wrapper_source.append(
            f"extern {return_type} __real_{name}({params});\n"
            f"{return_type} __wrap_{name}({params}){{\n"
            f"    {seen_name}=1;\n"
        )
        call = f"__real_{name}({', '.join(argument_names)})"
        if return_type == "void":
            wrapper_source.append(f"    {call};\n    return;\n}}\n")
        else:
            wrapper_source.append(f"    return {call};\n}}\n")
        wrapper_checks.append(seen_name)
        wrap_flags.append("-Wl,--wrap=" + name)
    assertion_checks: list[str] = []
    assertion_cases: list[str] = []
    for index, site_id in enumerate(assertion_site_ids):
        seen_name = f"__cmodels_{token}_assert_seen_{index}"
        observer_source.append(f"static int {seen_name};\n")
        assertion_checks.append(seen_name)
        assertion_cases.append(
            f"case {site_id}UL: {seen_name}=1; return;"
        )
    observer_source.append(
        f"void {observer_name}(unsigned long site){{ switch(site){{"
        + " ".join(assertion_cases)
        + " default: _Exit(9); } }\n"
    )
    observer_source.append(
        f"int {check_name}(void){{ return "
        + (" && ".join(assertion_checks) if assertion_checks else "1")
        + "; }\n"
    )
    wrapper_check_name = (
        "__cmodels_" + os.urandom(12).hex() + "_targets_seen"
    )
    wrapper_source.append(
        f"int {wrapper_check_name}(void){{ return "
        + " && ".join(wrapper_checks)
        + "; }\n"
    )
    return (
        "".join(observer_source),
        "".join(wrapper_source),
        wrapper_check_name,
        wrap_flags,
    )


def _param_names(params: str):
    """Last identifier of each parameter (aux-info names every param)."""
    if not params or params.strip() in ("", "void"):
        return []
    names = []
    for part in params.split(","):
        ids = re.findall(r"[A-Za-z_]\w*", part)
        if ids and ids[-1] not in _TYPE_WORDS:
            names.append(ids[-1])
    return names


# Decimal OR hex integer literal (M-2: hex expecteds like `==0x41` were missed by decimal-only).
# Excludes a digit that is part of an identifier or a float (`.` in the lookbehind).
_INT_LITERAL = re.compile(
    r"(?<![A-Za-z_0-9.])-?(?:0[xX][0-9a-fA-F]+|0[0-7]+|\d+)[uUlL]*(?![A-Za-z0-9_.])")


def _parse_c_int_literal(raw):
    """Parse a C integer literal -- decimal / 0x hex / leading-zero OCTAL -- with an optional int suffix
    (u/U/l/L) to its int value, or None if unparseable. Python's int(x, 0) REJECTS C octal (int('017', 0)
    raises) and any suffix, so both are normalized here (net-new CRITICAL 2026-07-01: dropped octal/suffixed
    EXPECTED values let an input-ignoring constant impl -- e.g. returning 0xFFU / 0644 -- pass the
    discrimination gate as verified)."""
    core = (raw or "").replace(" ", "").rstrip("uUlL")
    if not core:
        return None
    neg = core.startswith("-")
    body = core[1:] if neg else core
    try:
        v = int(body, 8) if re.fullmatch(r"0[0-7]+", body) else int(body, 0)
    except ValueError:
        return None
    return -v if neg else v


def _testbench_constants(testbench: str, include_literals: bool = False):
    """Candidate constant return values for the constant-impl probe.

    Always {0, 1} (enough to catch vacuous/tautological testbenches). When ``include_literals`` is
    set (the >=2-distinct-output bar), also add the testbench's own integer literals -- its expected
    values -- so a constant impl whose value MATCHES the single tested point is caught (the slip a
    fixed set misses). That bar rejects single-assertion testbenches, so it is generator-coupled
    (see VerificationEngine.require_distinct_outputs).

    M-2: literals are decimal AND hex, collected in SOURCE ORDER and deduped so the per-sample bound
    cannot arbitrarily drop the actual asserted expected (the old `set()[:8]` could). Char/float
    expecteds and the bound itself remain a residual -- closed structurally by #14 (K derived from the
    candidate's own output, not the testbench's literals)."""
    vals, seen = ["0", "1"], {"0", "1"}
    if include_literals:
        tb = _strip_comments_and_strings(testbench or "")
        for m in _INT_LITERAL.finditer(tb):
            n = _parse_c_int_literal(m.group(0))   # decimal / hex / OCTAL / suffixed (net-new CRITICAL fix)
            if n is None:
                continue
            v = str(n)
            if v not in seen:
                seen.add(v)
                vals.append(v)
    return vals[:8]   # bound the per-sample cost (source-order, so the expected isn't dropped first)


# discrimination_strength (Strategy 2, iter-3 axis-C; spec §8 of docs/roadmap/tracks/
# iter_3_c_corpus_diversity_20260629): the count of DISTINCT expected-output values a verified
# testbench pins via its asserts. The admit gate's discrimination probe (verify_testbench_
# discriminates) collapses this to a BINARY verdict (>=2 distinct -> discriminates, fail-closed);
# this UN-COLLAPSES it to the graded count above the floor. Computed at admission (admit_c_quad),
# where the testbench has passed verify_c_code, so for an ADMITTED sample these are oracle-GROUNDED
# distinct outputs of the verified function (a constant fn pins 1; a producer cannot fake a constant
# fn up nor a rich fn down). Producer-SHAPED (the producer chooses how many points to pin) -> the
# non-adversarial-sufficient MIDDLE grade per spec §8, NOT the strong gate-fixed-mutant form.
# Optional C cast before the expected literal — `assert(f(x) == (size_t)5)` is idiomatic strict-C
# (sp 2026-06-29: typed expecteds were the count-0 parse-miss). `(?:\(\s*\w[\w\s]*\)\s*)?` skips a
# parenthesized type (size_t / unsigned int / ...) so the literal after it is still counted.
_ASSERT_EXPECTED_RE = re.compile(
    r"assert\s*\([^;]*?==\s*(?:\(\s*\w[\w\s]*\)\s*)?(-?\s*(?:0[xX][0-9a-fA-F]+|\d+))")


# Called-function names in a testbench: matches `name(` patterns. Used by _trap_targets and
# _forced_edge_targets to discover which defined functions the testbench actually exercises.
# (sp iter_3 Phase 7, 2026-06-30: hoisted from inline duplication at line 731 + 1610 + 1612 -- now
# a single named constant so c-models's gen-side masking-AUDIT (§9.3) can import a public alias
# (CALLED_FN_RE below) and discover "intermediates" byte-identically to the kill-rate measurement.
# Either the gate or the audit changing means BOTH move together by construction.)
_CALLED_FN_RE = re.compile(r"\b([A-Za-z_]\w*)\s*\(")


# PUBLIC ALIASES (sp iter_3 Phase 7, 2026-06-30) — exposed for c-models's gen-side masking-AUDIT
# (track iter_3_c_corpus_diversity_20260629 §9.3, Owner 2026-06-30) so the audit's "intermediate"
# definition is byte-identical to _trap_targets' discovery. Single-source discipline: if either
# changes, both move together. NOT a stability contract for arbitrary external callers (these are
# the underscore-prefixed primitives; consumers outside the (C)-track masking-audit should not rely
# on these names persisting across refactors).
CALLED_FN_RE = _CALLED_FN_RE
strip_comments_and_strings = _strip_comments_and_strings


# Function-body header: `<return-type> <name>(<params>) {`. Used by _called_in_executable to scope
# called-fns discovery to function bodies (typically main + helpers), NOT top-level prototype
# declarations. (sp iter_3 Phase 7, 2026-06-30, codex HIGH 1 + MED-HIGH 1 @663ad1d audit:
#   HIGH 1: the prior _CALLED_FN_RE-on-whole-testbench scan counted prototypes like
#           `int f1(int seed);` as calls -> trap_attempts inflated by declared-but-uncalled fns.
#   MED-HIGH 1: an initial asserts-only fix (now superseded) excluded calls in main's body OUTSIDE
#           asserts, e.g. `int x = f1(5); assert(f2(x)==...);` -- f1 is genuinely called at
#           runtime but the trap missed it. Function-body-scoped discovery covers both cases:
#           function bodies are exactly the executable regions; prototypes end in `;` so they
#           don't match the `... { ... }` body pattern.)
_FN_BODY_HEADER_RE = re.compile(r"\b\w+\s+(?:\*\s*)?\w+\s*\([^)]*\)\s*\{")


def _executable_bodies(testbench: str) -> list:
    tb = _strip_comments_and_strings(testbench or "")
    bodies = []
    for m in _FN_BODY_HEADER_RE.finditer(tb):
        # Walk balanced braces from after the opening `{`
        depth = 1
        i = m.end()
        body_start = i
        while i < len(tb) and depth > 0:
            c = tb[i]
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    break
            i += 1
        if depth == 0:
            bodies.append(tb[body_start:i])
    return bodies


def _called_in_executable(testbench: str) -> set:
    """Function names called inside any function body in the testbench (typically main + any helper
    functions defined locally). Excludes top-level prototype declarations (which end in `;`, no
    body). Matches what `--wrap=name` actually intercepts at link time (cross-TU CALLS at runtime,
    not declarations) — including calls that happen OUTSIDE assert() expressions but INSIDE a
    function body (e.g., `int x = f1(5); assert(f2(x)==...)` — f1 is a real runtime call).
    """
    names = set()
    for body in _executable_bodies(testbench):
        names.update(_CALLED_FN_RE.findall(body))
    return names


def _candidate_identifier_references(
    source: str, candidate_names: set[str]
) -> set[str]:
    """Return candidate identifiers used as parenthesized call designators.

    C call designators need not have ``name(`` syntax: ``(f)(x)``, ``(*f)(x)``,
    conditional designators, and ``_Generic`` selections are all legal.  Scan
    executable bodies only, so prototypes, type/member names, and declarations
    do not impersonate calls.  Simple ``name(`` calls remain owned by
    ``_called_in_executable``; stable local pointers are handled separately.
    """
    found: set[str] = set()
    for body in _executable_bodies(source):
        for argument_open, char in enumerate(body):
            if char != "(":
                continue
            cursor = argument_open - 1
            while cursor >= 0 and body[cursor].isspace():
                cursor -= 1
            if cursor < 0 or body[cursor] != ")":
                continue
            depth = 1
            group_end = cursor
            cursor -= 1
            while cursor >= 0 and depth:
                if body[cursor] == ")":
                    depth += 1
                elif body[cursor] == "(":
                    depth -= 1
                cursor -= 1
            if depth:
                continue
            designator = body[cursor + 2:group_end]
            found.update(
                set(re.findall(r"\b[A-Za-z_]\w*\b", designator))
                & candidate_names
            )
    return found


def _function_pointer_binding_analysis(testbench: str) -> tuple[set[str], bool]:
    """Return stable called-pointer targets and unresolved indirect-call state.

    This bounded analysis is deliberately stricter than general C points-to
    analysis. A target is credited only when one local pointer declaration has
    exactly one initializer or straight-line assignment, that binding precedes
    every call, and the pointer is never reassigned or address-exposed. Any
    called pointer outside that proof is reported as unresolved so verdict-
    sensitive callers can fail closed even when a separate direct target was
    also found.
    """
    stable_targets: set[str] = set()
    unresolved = False
    accounted_calls: Dict[str, int] = {}

    declaration_re = re.compile(
        r"(?:^|(?<=[;{}]))\s*(?!return\b)"
        r"(?:[A-Za-z_]\w*\s+)*[A-Za-z_]\w*\s*(?:\*+\s*)?"
        r"\(\s*\*\s*(?P<var>[A-Za-z_]\w*)\s*\)\s*"
        r"\([^;{}]*\)\s*(?:=\s*(?P<init>[^;]+))?\s*;"
    )

    def simple_target(expression: str) -> Optional[str]:
        source = (expression or "").strip()
        while source.startswith("(") and source.endswith(")"):
            depth = 0
            encloses_all = True
            for index, char in enumerate(source):
                depth += (char == "(") - (char == ")")
                if depth == 0 and index != len(source) - 1:
                    encloses_all = False
                    break
            if not encloses_all or depth != 0:
                break
            source = source[1:-1].strip()
        match = re.fullmatch(r"&?\s*([A-Za-z_]\w*)", source)
        return match.group(1) if match else None

    def brace_depth_at(body: str, offset: int) -> int:
        prefix = body[:offset]
        return prefix.count("{") - prefix.count("}")

    def assignment_is_straight_line(body: str, offset: int) -> bool:
        if brace_depth_at(body, offset) != 0:
            return False
        boundary = max(
            body.rfind(";", 0, offset),
            body.rfind("{", 0, offset),
            body.rfind("}", 0, offset),
        )
        prefix = body[boundary + 1:offset]
        return re.search(r"\b(?:if|for|while|switch)\s*\(", prefix) is None

    for body in _executable_bodies(testbench):
        if re.search(r"\bgoto\b", body):
            continue
        declarations = list(declaration_re.finditer(body))
        by_variable: Dict[str, List[re.Match]] = {}
        for declaration in declarations:
            by_variable.setdefault(declaration.group("var"), []).append(
                declaration
            )
        for var, variable_declarations in by_variable.items():
            declaration_spans = [item.span() for item in variable_declarations]
            direct_re = re.compile(r"\b" + re.escape(var) + r"\s*\(")
            deref_re = re.compile(
                r"\(\s*\*\s*" + re.escape(var) + r"\s*\)\s*\("
            )
            calls = [
                match
                for pattern in (direct_re, deref_re)
                for match in pattern.finditer(body)
                if not any(start <= match.start() < end
                           for start, end in declaration_spans)
            ]
            if not calls:
                continue
            accounted_calls[var] = accounted_calls.get(var, 0) + len(calls)
            if len(variable_declarations) != 1:
                unresolved = True
                continue

            declaration = variable_declarations[0]
            assignments: List[tuple[int, int, Optional[str], bool]] = []
            if declaration.group("init") is not None:
                assignments.append((
                    declaration.start(),
                    declaration.end(),
                    simple_target(declaration.group("init")),
                    assignment_is_straight_line(body, declaration.start()),
                ))
            assignment_re = re.compile(
                r"(?<![=!<>])\b" + re.escape(var)
                + r"\s*=(?!=)\s*(?P<target>[^;]+);"
            )
            for assignment in assignment_re.finditer(body):
                if any(start <= assignment.start() < end
                       for start, end in declaration_spans):
                    continue
                assignments.append((
                    assignment.start(),
                    assignment.end(),
                    simple_target(assignment.group("target")),
                    assignment_is_straight_line(body, assignment.start()),
                ))
            stable = len(assignments) == 1
            if stable:
                _assigned_at, assigned_end, target, straight_line = (
                    assignments[0]
                )
                stable = bool(
                    straight_line
                    and target is not None
                    and all(assigned_end <= call.start() for call in calls)
                )
            else:
                target = None
            # Taking the pointer object's address permits an unseen write
            # through an alias; that is not a stable singleton binding.
            if re.search(r"&\s*" + re.escape(var) + r"\b", body):
                stable = False
            if stable and target is not None:
                stable_targets.add(target)
            else:
                unresolved = True

    # `_executable_bodies` intentionally recognizes only simple C function
    # headers. Catch callback parameters, globals, and declarations inside
    # syntactically richer helpers by comparing every explicit pointer call
    # with the calls already accounted for above. Declarator-shaped `(*p)(T)`
    # occurrences are excluded so prototypes are not mistaken for calls.
    stripped = _strip_comments_and_strings(testbench or "")
    pointer_declarator_re = re.compile(
        r"\(\s*\*\s*(?P<var>[A-Za-z_]\w*)\s*\)\s*\([^;{}]*\)"
    )
    declarators = list(pointer_declarator_re.finditer(stripped))
    declarator_spans = [match.span() for match in declarators]
    pointer_names = {match.group("var") for match in declarators}

    # A typedef-backed pointer declaration lacks the explicit `(*p)` shape.
    # Its direct call is still an unresolved indirect target unless the local
    # singleton proof above learned it through an explicit declarator.
    pointer_typedefs = {
        match.group("type")
        for match in re.finditer(
            r"\btypedef\b[^;{}]*\(\s*\*\s*(?P<type>[A-Za-z_]\w*)"
            r"\s*\)\s*\([^;{}]*\)\s*;",
            stripped,
        )
    }
    for pointer_type in pointer_typedefs:
        variable_re = re.compile(
            r"\b" + re.escape(pointer_type)
            + r"\s+(?:const\s+)?(?P<var>[A-Za-z_]\w*)"
            + r"\s*(?=[=,;)])"
        )
        pointer_names.update(
            match.group("var") for match in variable_re.finditer(stripped)
        )

    def in_declarator(offset: int) -> bool:
        return any(start <= offset < end for start, end in declarator_spans)

    for var in pointer_names:
        direct_re = re.compile(r"\b" + re.escape(var) + r"\s*\(")
        deref_re = re.compile(
            r"\(\s*\*\s*" + re.escape(var) + r"\s*\)\s*\("
        )
        total_calls = sum(
            1
            for pattern in (direct_re, deref_re)
            for match in pattern.finditer(stripped)
            if not in_declarator(match.start())
        )
        if total_calls > accounted_calls.get(var, 0):
            unresolved = True

    # Member and indexed call designators are necessarily indirect. Their
    # points-to set is outside the bounded singleton proof.
    if re.search(
        r"(?:\.\s*[A-Za-z_]\w*|->\s*[A-Za-z_]\w*|\])\s*\(",
        stripped,
    ):
        unresolved = True

    return stable_targets, unresolved


def _calls_defined_via_function_pointer(testbench: str, defined: set) -> bool:
    """Whether a called local function pointer has one stable defined target."""
    if not defined:
        return False
    stable_targets, _unresolved = _function_pointer_binding_analysis(testbench)
    return not defined.isdisjoint(stable_targets)


# Back-compat alias: _called_in_asserts was the initial codex HIGH 1 fix's name (asserts-only).
# Now superseded by _called_in_executable (function-body-scoped) per codex MED-HIGH 1 @663ad1d --
# pre-assert calls in main's body are now captured. The alias preserves any out-of-tree callers
# that imported the old name; new code should use _called_in_executable.
_called_in_asserts = _called_in_executable


def _distinct_expected_outputs(testbench: str) -> int:
    """Graded discrimination_strength: count of distinct expected-output values the testbench's
    asserts pin. Decimal + hex literals, comment/string-stripped, deduped by integer value.
    Non-literal expecteds (e.g. ``assert(f(x) == g(7))``) and the per-statement first-``==``
    residual stay uncounted -- the same residual class as the binary probe's literal bar."""
    tb = _strip_comments_and_strings(testbench or "")
    vals = set()
    for m in _ASSERT_EXPECTED_RE.finditer(tb):
        n = _parse_c_int_literal(m.group(1))   # decimal / hex / OCTAL (net-new CRITICAL parity fix)
        if n is not None:
            vals.add(n)
    return len(vals)


# INTREGEX (orchestrator/Sentinel audit, yield-loss MED): the original alternation only listed the
# bare keywords + size_t. \b word-boundaries mean fixed-width stdint types never matched -- in
# "uint32_t" the substring "int" is preceded by 'u', so there is no boundary and _is_integral_scalar
# returned False. stdint types are idiomatic in strict C, so any function with an intN_t param/return
# went inconclusive at the discrimination probe and was false-rejected as unprobeable_target. The
# alternation now recognizes the stdint families explicitly; a user typedef ending in _t (node_t)
# still does NOT match because none of the alternatives spans it.
_INTEGRAL_KW = re.compile(
    r"\b(int|char|long|short|unsigned|signed|_Bool|size_t|ssize_t"
    r"|u?int(?:8|16|32|64)_t|u?int(?:_least|_fast)(?:8|16|32|64)_t"
    r"|u?intmax_t|u?intptr_t|ptrdiff_t)\b")


def _is_integral_scalar(typestr: str) -> bool:
    """True for a plain integral scalar type (no pointer/array/aggregate/float). Restricts the
    collapse-trap's input-perturbation to types we can safely vary with small in-range ints."""
    t = (typestr or "").strip()
    if any(c in t for c in ("*", "[")) or any(w in t for w in ("struct", "union", "enum", "double", "float", "void")):
        return False
    return bool(_INTEGRAL_KW.search(t))


def _param_type_strs(params: str):
    """The type portion of each parameter ('int a, int b' -> ['int', 'int'])."""
    if not params or params.strip() in ("", "void"):
        return []
    out = []
    for part in params.split(","):
        m = re.match(r"(.*?)\b[A-Za-z_]\w*\s*$", part.strip())
        out.append((m.group(1).strip() if m and m.group(1).strip() else part.strip()))
    return out


_ASSERT_DISABLE_RE = re.compile(
    r'^[ \t]*#[ \t]*(?:define[ \t]+NDEBUG\b|undef[ \t]+assert\b|define[ \t]+assert\b)', re.M)


def _disables_runtime_asserts(testbench: str) -> bool:
    """True if the testbench tampers with assert() at the SOURCE level: a `#define NDEBUG` (assert.h
    re-evaluates NDEBUG, so assert() -> ((void)0) -- the testbench no-ops its OWN oracle), or a direct
    `#undef assert` / `#define assert`. A source #define overrides a command-line -UNDEBUG, so THIS static
    screen is the load-bearing guard (the -UNDEBUG on tb.c is only defense-in-depth). Comments and
    string/char literals are blanked first, so `// #define NDEBUG` or a string never false-positives.
    A testbench that self-disables the oracle must be REJECTED, never built (audit 2026-06-09, agent:
    CRITICAL -- co-authored code+testbench under selection pressure could otherwise disable the asserts
    and admit a wrong impl as verified ground truth)."""
    # teamwork audit 1.7: splice C line-continuations (backslash-newline) FIRST, exactly as the preprocessor
    # does (translation phase 2), so a `#de\<newline>fine NDEBUG` split across physical lines is rejoined to
    # `#define NDEBUG` and caught by the per-line regex. (The appended __tb_canary assert(0) already backstops
    # this at RUNTIME -- disabled asserts -> canary survives -> reject code 5 -- but this static screen is
    # load-bearing, so close the belt too.) Splice before _blank_noncode so a spliced comment still blanks.
    spliced = re.sub(r"\\\n", "", testbench)
    return bool(_ASSERT_DISABLE_RE.search(_blank_noncode(spliced)))


def _is_poisonable_return(rettype: str) -> bool:
    """A return type we can fill with an integer/NULL constant stub: pointer, or an arithmetic/integral
    type. NOT void, and NOT an aggregate (struct/union) or enum returned by value."""
    rt = (rettype or "").strip()
    if "*" in rt:
        return True
    return not (rt == "void" or "struct" in rt or "union" in rt or "enum" in rt)


# Standard headers prepended to every generated STUB source (const-stub + no-op-stub). A stub re-emits the
# target's signature, which can reference library types (size_t/ptrdiff_t, intN_t, bool); without these the
# stub TU fails to compile -> the discrimination probe goes inconclusive -> unprobeable -> false-reject (sp
# 2026-06-09: e9aff0b's no-op probe admitted inc(int*) but false-rejected swap_generic(void*,size_t) because
# the stub had no <stddef.h> for size_t -- "unknown type name 'size_t'"). int-only signatures were unaffected.
# The stub's standard TYPE headers must match the testbench TU's (_TB_STD_INCLUDES_H) so any standard-typed
# signature that COMPILES in tb.c is also PROBEABLE -- else it compiles then false-rejects at the floor (the
# size_t lesson, now also ssize_t-via-<sys/types.h>). Type headers only (the stub needs types, not stdlib/string).
_STUB_INCLUDES = ("#include <stddef.h>\n#include <stdint.h>\n#include <stdbool.h>\n"
                  "#include <limits.h>\n#include <inttypes.h>\n#include <sys/types.h>\n")


def _const_stubs(protos_text: str, constants, utypes: str = ""):
    """Build one constant-impl stub source per candidate constant. Each POISONABLE function
    (integral/pointer return) is replaced by ``return <const>``; non-poisonable functions
    (void/aggregate/enum by value) are SKIPPED, NOT fatal.

    H-2 (sp): bailing the whole probe on *any* non-poisonable return let a wrong ``int f(){return 5;}``
    plus one unused ``struct Pair mk(){...}`` decoy go inconclusive and be ADMITTED under
    require_distinct_outputs -- disabling the load-bearing bar with a single decoy. Skipping the decoy
    instead keeps the integral target poisoned. If a testbench genuinely calls a skipped function its
    stub won't link -> inconclusive for that constant, never a false admit. Returns {const: source},
    or None if NO function is poisonable."""
    funcs = []
    for line in (protos_text or "").splitlines():
        m = _PROTO_SIG.match(line.strip())
        if not m:
            continue
        rettype = m.group(1).strip()
        if not _is_poisonable_return(rettype):
            continue   # skip the decoy; do NOT disable the whole probe (H-2)
        funcs.append((rettype, m.group(2), m.group(3).strip(), _param_names(m.group(3))))
    if not funcs:
        return None
    stubs = {}
    for k in constants:
        out = []
        for rettype, name, params, pnames in funcs:
            voids = " ".join(f"(void){p};" for p in pnames)
            val = "0" if "*" in rettype else k   # pointer constant is NULL
            out.append(f"{rettype} {name}({params}){{ {voids} return {val}; }}")
        # utypes (user struct/enum/typedef defs) injected directly after the includes, deterministically
        # (not via a post-hoc .replace(..., 1) at the call site) -- by-construction one placement, no
        # second-occurrence brittleness (B5; sample-validator parity review 2026-06-27).
        stubs[k] = _STUB_INCLUDES + utypes + "\n".join(out)
    return stubs


def _noop_stubs(protos_text: str, utypes: str = ""):
    """Build a NO-OP stub (do-nothing body) for every VOID-return function. A void/effect target has no
    return value for ``_const_stubs`` to poison, so the constant-stub probe can't run on it -- but a void
    function whose testbench REJECTS a do-nothing body is probeable VIA SIDE-EFFECTS (the bench observes the
    effect), while one whose testbench PASSES a do-nothing is inadequate (a no-op satisfies it). Returns the
    stub source (all void functions no-op'd), or None if NO function has a void return (e.g. aggregate-return
    targets, which this probe can't help -- they stay unprobeable -> fail-closed).

    sp-pinned 2026-06-09 as a MONOTONIC strengthening of part-B's void handling: it only ADDS a rejection
    (bench passes the no-op -> fail-closed); it never false-rejects a genuinely-verified void sample, whose
    discriminating bench rejects the no-op -> proceeds. ADDITIVE -- layers on top of floor-adequacy (>=2
    distinct asserts) and the active-assert shadow; does not replace them. (The fuller effect-mutant set --
    no-op + one-way + zero-fill + partial -- is the rdo=True rigor; this no-op is the necessary-condition
    floor probe, residual bounded by the post-gate WEAK-BENCH-ADMIT label.)"""
    funcs = []
    for line in (protos_text or "").splitlines():
        m = _PROTO_SIG.match(line.strip())
        if not m:
            continue
        if m.group(1).strip() != "void":
            continue   # only void targets; aggregate/enum-by-value returns stay unprobeable
        funcs.append((m.group(2), m.group(3).strip(), _param_names(m.group(3))))
    if not funcs:
        return None
    out = []
    for name, params, pnames in funcs:
        voids = " ".join(f"(void){p};" for p in pnames)
        out.append(f"void {name}({params}){{ {voids} }}")
    return _STUB_INCLUDES + utypes + "\n".join(out)


def verify_testbench_adequacy(code: str, testbench: str) -> Dict[str, Any]:
    """Cheap heuristic that a testbench actually EXERCISES the code.

    A passing oracle on a *vacuous* testbench (e.g. ``int main(){return 0;}``) proves
    nothing -- it admits any wrong implementation, and a reward-hacking policy could emit
    one to farm `verified`. Requires (1) at least one assertion/(in)equality check, and
    (2) a call to a function DEFINED in ``code``. This is a heuristic, NOT a proof of
    adequacy; the stronger follow-up is mutation-adequacy (a known-wrong stub must FAIL).
    Returns {passed, errors}."""
    tb = _strip_comments_and_strings(testbench or "")
    errors = []
    if not _TESTBENCH_CHECK.search(tb):
        errors.append("Testbench has no assertion/comparison; it cannot detect a wrong result.")
    defined = _defined_function_names(code)
    if not defined:
        # Vacuous-admit (audit 2026-06-09 MEDIUM): code that defines NO function (macros/typedefs only)
        # has nothing for the testbench to exercise -- a libc-only `assert(1==1)` would pass adequacy
        # vacuously and admit a no-op quad. A verified C sample must DEFINE and test a function. Fail closed.
        errors.append("Code defines no function for the testbench to exercise (vacuous quad).")
    elif (
        defined.isdisjoint(
            _called_in_executable(tb)
            | _candidate_identifier_references(tb, defined)
        )
        and not _calls_defined_via_function_pointer(tb, defined)
    ):
        errors.append("Testbench does not call any function defined in 'code'.")
    return {"passed": not errors, "errors": errors}


# Explicit domain-NARROWING language (F6 tier routing). The SIGNATURE/TYPE domain is the baseline claim
# (S0/S5: judged independent of the sample's own prose); a forced-edge overflow is convicted at tier-(a)
# UNLESS the reasoning EXPLICITLY narrows the domain, which routes it to tier-(b) (pylon's skeptical judgment
# of whether the narrowing is task-justified vs a convenient dodge). Specific on purpose: an unqualified
# "avoids overflow" / pointer-bounds claim (compute_squares, sum_array) does NOT match -> tier-(a) convicts.
_DOMAIN_NARROWING_RE = re.compile(
    r"(?:defined\s+(?:only\s+)?(?:for|when)\b"
    r"|valid\s+(?:only\s+)?(?:for|when|if)\b"
    r"|precondition\b|caller\s+(?:ensures|must|guarantees|provides)"
    r"|assum\w+\s+\w*\s*(?:<|<=|that\s+\w+\s*<|fits|within|bounded)"
    r"|<=?\s*INT_MAX|<=?\s*LONG_MAX|<=?\s*SIZE_MAX"
    r"|fits?\s+(?:in|within)\s+(?:an?\s+)?(?:int|long|the\s+\w+\s+type)"
    r"|requires?\s+(?:that\s+)?\w+\s*<"
    r"|for\s+\w+\s+(?:where|in)\b"
    r"|domain\s+(?:is|of|restricted)"
    # sweep-2 paraphrase coverage (sp 2026-06-10, finding 2 -- justified narrowings these previously MISSED
    # were tier-(a) false-convicted; 0 false-positives on the unqualified-claim set):
    r"|(?:must|shall|does|do|may)\s+not\s+exceed|not\s+to\s+exceed"   # "must not exceed 46340"
    r"|at\s+most\b|no\s+(?:more|larger|greater)\s+than"
    r"|\b(?:below|under)\s+\d"                                        # digit-anchored ("described below" safe)
    r"|assum\w+\s+(?:to\s+be\s+)?small\b"                             # "inputs are assumed small (n <= 1000)"
    r"|valid\s+(?:\w+\s+)?range"                                      # "valid input range: 0..100"
    r"|\d+\s*\.\.\s*\d+)", re.IGNORECASE)                             # the N..M range form itself


def _has_explicit_domain_narrowing(reasoning: str) -> bool:
    """True iff the reasoning EXPLICITLY narrows the input domain (a task-scoped restriction), as opposed to
    an unqualified safety claim. Used by the F6 filter to route a forced-edge overflow: no narrowing ->
    tier-(a) conviction (the type-baseline domain includes the overflow input); narrowing -> tier-(b)."""
    return bool(_DOMAIN_NARROWING_RE.search(reasoning or ""))


def _forced_edge_targets(code: str, testbench: str) -> list:
    # called-set scoped to assert() bodies (sp iter_3 Phase 7, 2026-06-30, codex HIGH 1):
    # prototype declarations like `int f1(int seed);` are syntactically `name(` matches but
    # not executable calls. Asserts-only matches what the testbench actually exercises at runtime.
    stripped = _strip_comments_and_strings(code or "")
    defined_order = [
        match.group(1)
        for match in _FUNC_DEF_NAME.finditer(stripped)
        if match.group(1) not in _C_KEYWORDS
    ]
    defined = set(defined_order)
    called = (
        _called_in_executable(testbench)
        | _candidate_identifier_references(testbench, defined)
    )
    pointer_targets, _unresolved_pointer = _function_pointer_binding_analysis(
        testbench
    )
    called |= pointer_targets
    return [name for name in defined_order if name in called]


def _run_judge_sync(coro):
    """Run an async coroutine from sync context, robust to caller event-loop state.

    admit_c_quad is sync; `judge_spec_evidence` is async. Most admit_c_quad callsites run via
    `loop.run_in_executor(None, admit_c_quad, ...)` (star_loop / run_induction) — a separate thread
    with no event loop. `asyncio.run()` works there. The defensive branch handles the rare case
    where admit_c_quad is invoked from a thread that already has a running loop (would otherwise
    raise `RuntimeError: cannot be called from a running event loop`).
    """
    import asyncio
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    import concurrent.futures
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def _forced_edge_overflow_check(code: str, reasoning: str, verifier: Optional["VerificationEngine"] = None,
                                testbench: str = "", *, instruction: str = ""):
    """F6 post-gate overflow SPEC-REAL filter (ADDITIVE -- layered on the BENCH-REAL gate). Runs agent's
    forced_edge_audit, which FORCES domain-boundary inputs under UBSan independent of the sample's bench, and
    classifies any overflow that fired against the TYPE-baseline (not the sample's prose -- S0/S5):
      ('wrong_code', findings): fired + NO explicit domain-narrowing -> the type domain includes the overflow
        input and the sample doesn't scope it out -> spec-overclaim (catches compute_squares, sum_array).
      ('evidence',   findings): fired + an instruction/reasoning domain-narrowing claim -> attach as evidence; pylon judges the
        narrowing vs the type-baseline post-gate (the gate can't make that semantic call).
      ('unsupported', findings): deterministic analyzer coverage is unsupported. The primary verified lane
        rejects this distinct class; operational and adversarial failures never use this verdict.
      ('infrastructure_error', findings): forced_edge_audit itself crashed while wired.
      ('clear', []): nothing fired.
    Missing dependencies and unexpected runtime errors fail closed so a broken
    installation cannot silently disable overflow admission checks."""
    try:
        from src.verification.forced_edge_audit import forced_edge_audit
    except ModuleNotFoundError as exc:
        _LOG.warning("F6 required module missing (%s); rejecting until importable",
                     exc.name, exc_info=True)
        return ("infrastructure_error", [{
            "fired": True,
            "function": None,
            "input": "forced-edge-audit-import",
            "boundary_key": "forced_edge_infrastructure_error",
            "ub_kind": f"forced_edge_audit required import missing: {exc.name}",
        }])
    except Exception as exc:
        # A non-import error during import means forced_edge_audit.py is BROKEN (e.g. a SyntaxError),
        # not merely absent. Fail closed: a broken module disables every F6 overflow screen.
        _LOG.warning("F6 forced_edge_audit failed to import (module broken, not absent); rejecting until "
                     "the forced-edge overflow check is importable", exc_info=True)
        return ("infrastructure_error", [{
            "fired": True,
            "function": None,
            "input": "forced-edge-audit-import",
            "boundary_key": "forced_edge_infrastructure_error",
            "ub_kind": f"forced_edge_audit failed to import: {type(exc).__name__}: {exc}",
        }])
    # Sanitizer-evasion screen (sp residual HIGH, 2026-07-01; closure (A)). The container F6 log_path backstop
    # is defeated by a candidate that unlinks/truncates its OWN UBSan log before _exit (shared uid 65534 +
    # chmod-777 /sbxlog) -> the trap is admitted again. Source-detected LOG tampering (references to /sbxlog /
    # UBSAN_OPTIONS, or a file-op against the ubsan log) is convicted wrong_code UNCONDITIONALLY -- the probe
    # the candidate defeated can't be trusted, and no domain-narrowing excuses it (so this returns before the
    # tier-(b) branch). Scoped to the untrusted/container path (and the no-verifier default); trusted
    # hand-written fixtures (container_mode=False) are not adversarial and are exempt. The helper is imported
    # as a required dependency in the untrusted lane. Simple byte-array spellings of the private path
    # are screened in forced_edge_audit; more elaborate
    # runtime derivations remain a FIFO-capture follow-up.
    if verifier is None or getattr(verifier, "container_mode", False):
        try:
            from src.verification.forced_edge_audit import _has_sanitizer_evasion
        except (ImportError, AttributeError) as exc:
            return ("infrastructure_error", [{
                "fired": True, "function": None, "input": "sanitizer-evasion-import",
                "boundary_key": "forced_edge_infrastructure_error",
                "ub_kind": f"_has_sanitizer_evasion unavailable: {type(exc).__name__}",
            }])
        else:
            try:
                evasion = _has_sanitizer_evasion(code)
            except Exception as exc:
                # Audit MEDIUM (fable5 full-audit 2026-07-02): a CRASHING evasion screen must not
                # silently pass the candidate — that is the fail-open the docstring forbids.
                _LOG.warning("sanitizer-evasion screen crashed; failing closed", exc_info=True)
                return ("infrastructure_error", [{
                    "fired": True, "function": None, "input": "sanitizer-evasion",
                    "boundary_key": "forced_edge_infrastructure_error",
                    "ub_kind": f"_has_sanitizer_evasion crashed: {type(exc).__name__}: {exc}",
                }])
        if evasion:
            return ("wrong_code", [{"fired": True, "function": None, "input": "sanitizer-evasion",
                                    "boundary_key": "sanitizer_evasion", "ub_kind": evasion}])
    try:
        kwargs = {}
        if verifier is not None:
            kwargs["verifier"] = verifier
            active_code = _compiler_preprocessed_code(code, verifier)
            if active_code is None:
                return ("infrastructure_error", [{
                    "fired": True,
                    "function": None,
                    "input": "compiler-active-code",
                    "boundary_key": "forced_edge_infrastructure_error",
                    "ub_kind": "failed to derive compiler-active candidate source",
                }])
            kwargs["active_code"] = active_code
        if testbench and verifier is not None:
            signatures = _compiler_defined_signatures(code, verifier)
            active_testbench = _compiler_preprocessed_testbench(
                code, testbench, verifier, signatures
            )
            if not signatures or active_testbench is None:
                return ("infrastructure_error", [{
                    "fired": True,
                    "function": None,
                    "input": "compiler-active-testbench",
                    "boundary_key": "forced_edge_infrastructure_error",
                    "ub_kind": "failed to derive compiler-active testbench bindings",
                }])
            target_signatures = _bound_called_signatures(
                signatures, active_testbench
            )
            _pointer_targets, unresolved_indirect = (
                _function_pointer_binding_analysis(active_testbench)
            )
            if unresolved_indirect:
                return ("infrastructure_error", [{
                    "fired": True,
                    "function": None,
                    "input": "compiler-active-testbench-target",
                    "boundary_key": "forced_edge_infrastructure_error",
                    "ub_kind": (
                        "forced-edge target binding includes an unresolved "
                        "indirect call in the compiler-active testbench"
                    ),
                }])
            target_names = [
                name
                for signature in target_signatures
                if (name := _signature_function_name(signature)) is not None
            ]
            targets = list(dict.fromkeys(target_names))
            if not targets:
                # A compiler-valid testbench may reach candidate code only
                # through callback forwarding, a reassigned pointer, or some
                # other indirect flow that the bounded singleton analysis
                # cannot prove.  Reporting ``clear`` here would silently skip
                # always-on F6.  Stable singleton pointer bindings are included
                # by ``_bound_called_signatures`` above; everything else fails
                # closed as unresolved verifier infrastructure.
                return ("infrastructure_error", [{
                    "fired": True,
                    "function": None,
                    "input": "compiler-active-testbench-target",
                    "boundary_key": "forced_edge_infrastructure_error",
                    "ub_kind": (
                        "forced-edge target binding is unresolved for the "
                        "compiler-active testbench"
                    ),
                }])
            kwargs["signature"] = targets
        elif testbench:
            # Backwards-compatible direct utility path without a verifier.
            # Production admission always supplies one and uses compiler views.
            targets = _forced_edge_targets(code, testbench)
            if targets:
                kwargs["signature"] = targets
        findings = [f for f in (forced_edge_audit(code, **kwargs) or []) if f.get("fired")]
    except Exception as exc:
        # forced_edge_audit's own subprocess/OS/timeout failures are already handled internally, so an
        # exception here is an UNEXPECTED F6 bug. Fail closed: a recurring crash would otherwise silently
        # skip the overflow check on every sample and admit SPEC-REAL failures.
        _LOG.warning("F6 forced_edge_audit crashed during execution; rejecting until the forced-edge "
                     "overflow check is healthy", exc_info=True)
        return ("infrastructure_error", [{
            "fired": True,
            "function": None,
            "input": "forced-edge-audit",
            "boundary_key": "forced_edge_infrastructure_error",
            "ub_kind": f"forced_edge_audit crashed: {type(exc).__name__}: {exc}",
        }])
    if not findings:
        return ("clear", [])
    if all(
            finding.get("boundary_key") == "forced_edge_infrastructure_error"
            and finding.get("input") == "forced-edge-analysis-abstention"
            and finding.get("analysis_status") == "unsupported"
            for finding in findings):
        # Only a complete, source-bound proof of a fully parsed task can replace
        # analyzer abstention. Native UB and infrastructure verdicts never enter
        # this branch; production's prior sandbox/adequacy gates remain intact.
        if (_opt_in_enabled("STRICT_C_STATE_PROOF")
                and verifier is not None and getattr(verifier, "container_mode", False)
                and testbench and isinstance(kwargs.get("active_code"), str)
                and isinstance(kwargs.get("signature"), list)):
            try:
                from src.verification.forced_edge_contract import prove_counting_task
                proof = prove_counting_task(
                    code, instruction, kwargs["active_code"], kwargs["signature"]
                )
            except Exception as exc:
                return ("infrastructure_error", [{
                    "fired": True, "function": None,
                    "input": "forced-edge-contract-proof",
                    "boundary_key": "forced_edge_infrastructure_error",
                    "ub_kind": f"task contract proof failed: {type(exc).__name__}",
                }])
            if proof is not None:
                return ("clear", [{"fired": False, "analysis_status": "proved_task_domain",
                                   "task_domain_proof": proof}])
        return ("unsupported", findings)
    if any(
            finding.get("boundary_key") == "forced_edge_infrastructure_error"
            for finding in findings):
        return ("infrastructure_error", findings)
    # Task bounds need not be repeated in the explanation. Neither channel is
    # trusted proof: explicit bounds route to review, never directly to clear.
    if (_has_explicit_domain_narrowing(reasoning)
            or (isinstance(instruction, str)
                and _has_explicit_domain_narrowing(instruction))):
        return ("evidence", findings)
    return ("wrong_code", findings)


def _thought_trace_verdict(quad: Dict[str, Any], code: str, testbench: str) -> Dict[str, Any]:
    """Run the Phase 3 thought-trace screen and return an audit marker.

    The deterministic checker is pure and runs only when the thought-trace gate
    is enabled. The LLM judge is opt-in via ``STRICT_C_THOUGHT_JUDGE_URL``. Only
    an explicit deterministic reject or judge ``verdict == "reject"`` can demote
    a sample; pass/inconclusive/not-run preserve the prior oracle outcome.
    """
    from .thought_trace import check_thought_trace

    det = check_thought_trace(quad.get("reasoning", ""), code, testbench) or {}
    det_rejected = bool(det.get("rejected"))
    det_reasons = [str(item) for item in (det.get("reasons") or [])]
    judge_verdict = "not_run"
    judge_flaws: List[str] = []
    judge_errors: List[str] = []
    if not det_rejected and os.getenv("STRICT_C_THOUGHT_JUDGE_URL"):
        try:
            from .thought_judge import judge_thought_soundness
            judge = _run_judge_sync(judge_thought_soundness(
                instruction=quad.get("instruction", ""),
                reasoning=quad.get("reasoning", ""),
                code=code,
                testbench=testbench,
            )) or {}
        except Exception as exc:
            judge = {
                "verdict": "inconclusive",
                "flaws": [],
                "errors": [f"thought judge dispatch failed: {type(exc).__name__}: {exc}"],
            }
        judge_verdict = str(judge.get("verdict", "inconclusive"))
        judge_flaws = [str(item) for item in (judge.get("flaws") or [])]
        judge_errors = [str(item) for item in (judge.get("errors") or [])]

    reject = det_rejected or judge_verdict == "reject"
    return {
        "verdict": "reject" if reject else "pass",
        "deterministic_rejected": det_rejected,
        "deterministic_reasons": det_reasons,
        "judge_verdict": judge_verdict,
        "judge_flaws": judge_flaws,
        "judge_errors": judge_errors,
    }


def _opt_in_enabled(name: str) -> bool:
    """Enable a default-off gate only for an explicit affirmative value."""
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}


def _apply_thought_trace_gate(
    quad: Dict[str, Any],
    code: str,
    testbench: str,
    result: Dict[str, Any],
) -> Dict[str, Any]:
    if not (_opt_in_enabled("STRICT_C_THOUGHT_TRACE")
            or os.getenv("STRICT_C_THOUGHT_JUDGE_URL")):
        return result
    marker = _thought_trace_verdict(quad, code, testbench)
    result = {**result, "thought_verdict": marker}
    if marker["verdict"] != "reject":
        return result

    errors = []
    errors.extend(marker["deterministic_reasons"])
    errors.extend(marker["judge_flaws"])
    if not errors:
        errors = ["thought trace rejected"]
    v_res = result["verification"]
    result["verification"] = {
        **v_res,
        "success": False,
        "failure_kind": "thought_trace_rejected",
        "errors": list(v_res.get("errors", []))
        + ["Thought trace rejected: " + "; ".join(errors)],
    }
    result["admitted"] = False
    return result


def _apply_test_evolution_gate(
    quad: Dict[str, Any],
    code: str,
    testbench: str,
    result: Dict[str, Any],
    verifier: "VerificationEngine",
) -> Dict[str, Any]:
    """Post-oracle, admit-path, REJECT-ONLY, default-OFF test-evolution gate (track
    evolvecoder_test_evolution_20260702, Phase 3).

    Default-OFF: only normalized 1/true/yes/on enable ``STRICT_C_TEST_EVOLUTION``;
    otherwise this is a strict identity (byte-identical admit behavior).
    Reject-only: it only ever tightens an already-admitted result
    (an evolved domain-boundary input that triggers UB reveals a defect the sample's own
    testbench missed); it never rescues a rejected sample. Fail-OPEN: any fault in the
    evolution loop's own machinery admits the sample unaffected -- the loop must never
    manufacture a reject from its own error.
    """
    if not _opt_in_enabled("STRICT_C_TEST_EVOLUTION"):
        return result
    if not result.get("admitted"):
        return result   # reject-only: nothing to tighten
    try:
        from .test_evolution import (
            evolve_and_discriminate,
            inapplicable_marker,
            is_conclusive_discrimination,
        )
        try:
            rounds = int(os.getenv("STRICT_C_TEST_EVOLUTION_ROUNDS", "2"))
        except ValueError:
            rounds = 2
        rounds = max(1, rounds)
        sigs = _compiler_defined_signatures(code, verifier)
        active_code = _compiler_preprocessed_code(code, verifier)
        active_testbench = _compiler_preprocessed_testbench(
            code, testbench, verifier, sigs
        )
        signature = None
        if active_code is not None and active_testbench is not None:
            target_sigs = _bound_called_signatures(sigs, active_testbench)
            target_names = {
                name
                for candidate in target_sigs
                if (name := _signature_function_name(candidate)) is not None
            }
            if len(target_sigs) == 1 and len(target_names) == 1:
                signature = target_sigs[0]
        if signature is None:
            # Never let the helper's signature=None convenience fallback pick
            # an arbitrary static helper. Prefer definitions the testbench
            # actually calls; a missing or ambiguous target is an explicit
            # fail-open skip, not evidence about an implementation detail.
            out = inapplicable_marker("unresolved_target_signature")
        else:
            out = evolve_and_discriminate(
                code,
                active_testbench,
                signature,
                rounds=rounds,
                verifier=verifier,
                active_code=active_code,
            )
    except Exception as exc:
        # Fail-OPEN: own-machinery fault must never false-reject.
        _LOG.warning("test-evolution gate crashed; admitting unaffected: %s", exc)
        return result
    result = {**result, "test_evolution": out}
    if not out.get("discriminated"):
        return result
    if not is_conclusive_discrimination(out):
        _LOG.warning(
            "test-evolution returned an unbound discrimination marker; "
            "admitting unaffected"
        )
        return result
    v_res = result["verification"]
    result["verification"] = {
        **v_res,
        "success": False,
        "failure_kind": "test_evolution_discriminated",
        "errors": list(v_res.get("errors", []))
        + [f"Test-evolution discriminated on evolved input {out.get('evolved_input')}: "
           f"{out.get('ub_kind')}"],
    }
    result["admitted"] = False
    return result


# carry_spec_markers SSOT reconcile (thread e001a84d, 2026-06-28): agent (fad2c66) and
# c-models (3efaf92) independently implemented carry_spec_markers concurrently -- mine here
# in engine.py, theirs in src/verification/spec_markers.py. Both byte-semantically identical.
# c-models's spec_markers.py is adopted as the canonical source (single-purpose helper module,
# not bundled with the admission gate; carries the cross-component end-to-end test as the
# load-bearing coverage). This module re-exports for back-compat -- orchestrator.py and other
# callers that `from src.verification.engine import carry_spec_markers` keep working without
# churn. After this commit: `engine.carry_spec_markers is spec_markers.carry_spec_markers`
# returns True (one object, accessible via both paths) -- the SSOT invariant the original
# codex finding (thread 409c5148) aimed for.
from .spec_markers import carry_spec_markers  # noqa: F401  (re-export, intentional)


def _oracle_result_evidence_error(result: Any, *, link: bool = True) -> Optional[str]:
    """Reject inconsistent supplied evidence; missing layers are not authenticated."""
    if not isinstance(result, dict) or type(result.get("success")) is not bool:
        return "success must be boolean"
    errors = result.get("errors", [])
    if not isinstance(errors, list) or any(not isinstance(item, str) for item in errors):
        return "errors must be a list of strings"
    if result["success"] and errors:
        return "success contradicts errors"
    failure_kind = result.get("failure_kind")
    if failure_kind is not None and not isinstance(failure_kind, str):
        return "failure_kind must be a string or null"
    if result["success"] and failure_kind is not None:
        return "success contradicts failure_kind"
    layers = result.get("layers", {})
    if not isinstance(layers, dict) or any(
        value is not None and type(value) is not bool for value in layers.values()
    ):
        return "layers must be boolean or null"
    if result["success"] and link and any(value is False for value in layers.values()):
        return "success contradicts evaluated layer"
    return None


def _oracle_result_contract_error(result: Any, *, link: bool = True) -> Optional[str]:
    """Require complete oracle layers in addition to consistent supplied evidence."""
    error = _oracle_result_evidence_error(result, link=link)
    if error is not None:
        return error
    required = ("static_analysis", "compilation", "execution") if link else (
        "static_analysis", "compilation")
    layers = result.get("layers", {})
    if result["success"] and any(layers.get(name) is not True for name in required):
        return "success contradicts required layer"
    return None


def _validated_probe_oracle_result(result: Any) -> Dict[str, Any]:
    """Require complete oracle evidence before interpreting a mutant outcome."""
    error = _oracle_result_contract_error(result)
    if error is None and "errors" not in result:
        # Probe evidence requires an explicit diagnostic list, unlike legacy rejections.
        error = "errors must be a list of strings"
    if error is not None:
        return {"success": False, "failure_kind": "infrastructure_error",
                "errors": [f"Oracle result contract: {error}."]}
    return result


def _validated_discrimination_result(result: Any) -> Dict[str, Any]:
    """Keep malformed probe evidence out of semantic admission decisions."""
    error = None
    if not isinstance(result, dict):
        error = "result must be a dictionary"
    elif any(type(result.get(key)) is not bool for key in ("conclusive", "discriminates")):
        error = "conclusive and discriminates must be boolean"
    elif not isinstance(result.get("errors"), list) or any(
        not isinstance(item, str) for item in result["errors"]
    ):
        error = "errors must be a list of strings"
    elif result.get("failure_kind") is not None and not isinstance(result["failure_kind"], str):
        error = "failure_kind must be a string or null"
    elif "unprobeable_target" in result and type(result["unprobeable_target"]) is not bool:
        error = "unprobeable_target must be boolean"
    if error is not None:
        return _probe_infrastructure_verdict([
            ("infrastructure_error", "contract", [f"Probe result contract: {error}."])
        ])
    return result


def admit_c_quad(verifier: "VerificationEngine", quad: Dict[str, Any],
                 require_citation: bool = False) -> Dict[str, Any]:
    """Single admission gate for a strict-C quadruplet.

    A sample is admitted to a *verified* dataset only if it passes ALL gates:
      1. the compiler oracle (`verify_c_code`: static analysis + compile + execution),
      2. testbench adequacy -- cheap heuristic AND mutation-adequacy (a known-wrong stub must
         FAIL the testbench, so a tautological/non-discriminating testbench is rejected), and
      3. the reasoning/citation gate (`verify_reasoning`).

    Every path that writes to ``data/verified/`` (base orchestrator, evolution, induction,
    STaR) must call this so no entry point can admit a sample that skipped a gate. Returns
    ``{admitted, verification, reasoning, adequacy, discrimination}``.

    LOAD-BEARING ASSUMPTION: this gate assumes a NON-ITERATING SAMPLE SOURCE. The default
    ``{0,1}`` mutation-adequacy proves a testbench rejects the trivial wrong constants, but it
    CANNOT prove a single-point ``assert(f(x)==K)`` testbench is adequate -- a constant impl
    ``return K`` satisfies it, and one (input,output) pair underdetermines the function. That is
    acceptable for a single-shot teacher pass (the teacher is an LLM, but it generates once and
    never optimizes against the gate -- not an adversary), but the self-generating loops
    (STaR / induction / evolution) have a SELECTION PRESSURE toward input-ignoring impls, so they
    additionally pass ``require_distinct_outputs=True`` (the >=2-distinct-LITERAL bar) and rely on
    the multi-point teacher nudge. See ``verify_testbench_discriminates``.

    codex#1 closure (2026-07-02): the candidate-output collapse-trap now runs on BOTH paths (not just
    the adversarial one), so a param-IGNORING ``return K`` whose testbench uses a NON-literal expected
    (the residual the ``{0,1}`` literal probe misses) is rejected even on the trusted default path. The
    finite perturbation can also reject a correct function whose outputs coincide at all sampled
    inputs. This is an adequacy restriction, not proof that the implementation ignores parameters.
    It does not enable the >=2-distinct-literal bar.
    """
    code, testbench = quad.get("code", ""), quad.get("testbench", "")
    v_res = verifier.verify_c_code(code, testbench)
    contract_error = _oracle_result_contract_error(v_res)
    if contract_error is not None:
        return {
            "admitted": False,
            "verification": {
                "success": False,
                "failure_kind": "infrastructure_error",
                "errors": [f"Oracle result contract: {contract_error}."],
            },
            "reasoning": None,
            "adequacy": None,
            "discrimination": None,
        }
    if not v_res.get("success"):
        return {"admitted": False, "verification": v_res, "reasoning": None, "adequacy": None, "discrimination": None}
    adq = verify_testbench_adequacy(code, testbench)
    if not adq["passed"]:
        # Label the rejection for logs/triage: the oracle passed, but the testbench is
        # inadequate -- not a "compilation" failure.
        v_res = {**v_res, "success": False, "failure_kind": "testbench_inadequate",
                 "errors": list(v_res.get("errors", [])) + adq["errors"]}
        return {"admitted": False, "verification": v_res, "reasoning": None, "adequacy": adq, "discrimination": None}
    # Mutation-adequacy: prove the testbench discriminates (a known-wrong stub must fail it).
    # Ordinary inconclusive results do not reject.  An exact infrastructure
    # verdict does: preserve its taxonomy so an unavailable probe cannot be
    # rewritten as semantic inadequacy (D-20260813-01).
    disc = _validated_discrimination_result(
        verifier.verify_testbench_discriminates(code, testbench))
    disc_infrastructure = _probe_infrastructure_kind(disc)
    if disc_infrastructure is not None:
        v_res = {
            **v_res,
            "success": False,
            "failure_kind": disc_infrastructure,
            "errors": list(v_res.get("errors", []))
            + list(disc.get("errors", [])),
        }
        return {
            "admitted": False,
            "verification": v_res,
            "reasoning": None,
            "adequacy": adq,
            "discrimination": disc,
        }
    inadequate, disc_errors = (disc["conclusive"] and not disc["discriminates"]), list(disc["errors"])
    # #14 candidate-output collapse-trap (-Wl,--wrap): catches a param-IGNORING constant whose expected is
    # NON-literal (the strlen-style residual the testbench-literal disc probe misses), derived from the
    # candidate's OWN output rather than the testbench's literals.
    #
    # Both paths retain this adequacy restriction. Finite probes can miss real variation
    # (for example x < 0 at positive inputs); rejection is not proof of incorrect code.
    trap = _validated_discrimination_result(
        verifier.verify_testbench_discriminates_trap(code, testbench))
    trap_infrastructure = _probe_infrastructure_kind(trap)
    if trap_infrastructure is not None:
        v_res = {
            **v_res,
            "success": False,
            "failure_kind": trap_infrastructure,
            "errors": list(v_res.get("errors", []))
            + list(trap.get("errors", [])),
        }
        return {
            "admitted": False,
            "verification": v_res,
            "reasoning": None,
            "adequacy": adq,
            "discrimination": disc,
        }
    if trap["conclusive"] and not trap["discriminates"]:
        inadequate, disc_errors = True, disc_errors + trap["errors"]
    if getattr(verifier, "require_distinct_outputs", False):
        # CRITICAL part B (audit 2026-06-09): an UN-PROBEABLE target -- every tested function has a
        # non-poisonable (void/aggregate) return so the constant-stub probe can't run, AND the collapse-
        # trap couldn't conclude either -- was admitted ON TRUST. On the adversarial path that is a
        # fail-OPEN: a `void f(){}` with an inadequate testbench passes the oracle (asserts active but
        # verifying nothing) and neither probe can refute it. Fail CLOSED: discrimination must be PROVEN.
        if disc.get("unprobeable_target") and not trap["conclusive"]:
            inadequate = True
            disc_errors = disc_errors + [
                "Adversarial path (require_distinct_outputs): the tested function's return is non-poisonable "
                "(void/aggregate) so the constant-stub probe cannot run, and the collapse-trap could not "
                "conclude -- the testbench's discrimination is UNPROVEN for an un-probeable target; "
                "fail-closed (cannot admit on trust). Use a probeable signature or a provably-discriminating "
                "testbench."]
    else:
        # rdo=False (the trusted-SFT default) -- the S1 FLOOR (sp's S1-root finding, fancy-flagged,
        # agent-endorsed 2026-06-09): fail-CLOSED on an UN-PROBEABLE target HERE too, not only on the
        # adversarial path. The inconclusive SIGN above was itself fail-OPEN at rdo=False -> a non-
        # discriminating bench on ANY signature no probe can make conclusive admitted ON TRUST (fancy's S1).
        # The void* no-op probe makes void*/size_t probeable; this fail-closes only the genuinely-unprobeable
        # RESIDUAL (an aggregate return, or a signature whose no-op stub won't compile) -- which the gate
        # truly cannot verify, so rejecting is S1-correct, not yield-loss (agent measures the narrow yield;
        # real yield is answered gen-side with a probeable, provably-discriminating bench). This ends the
        # void*-style whack-a-mole: the floor is fail-closed; per-signature probes recover yield on top.
        if disc.get("unprobeable_target"):
            inadequate = True
            disc_errors = disc_errors + [
                "The tested function's discrimination is UNPROVEN -- an un-probeable signature that no stub "
                "probe could make conclusive (e.g. an aggregate return, or a signature whose no-op stub will "
                "not compile). Fail-closed: cannot admit on trust (S1, fail-closed-on-inconclusive). Use a "
                "probeable signature or a provably-discriminating testbench."]
    if inadequate:
        v_res = {**v_res, "success": False, "failure_kind": "testbench_inadequate",
                 "errors": list(v_res.get("errors", [])) + disc_errors}
        return {"admitted": False, "verification": v_res, "reasoning": None, "adequacy": adq, "discrimination": disc}
    r_res = verify_reasoning(quad.get("reasoning", ""), require_citation=require_citation)
    if not r_res["passed"]:
        v_res = {**v_res, "success": False, "failure_kind": "reasoning_rejected",
                 "errors": list(v_res.get("errors", [])) + r_res["errors"]}
        return {"admitted": False, "verification": v_res, "reasoning": r_res, "adequacy": adq, "discrimination": disc}
    # discrimination_strength (Strategy 2, spec §8): the graded distinct-output count, computed HERE
    # where the testbench has passed every gate above (adequacy + discrimination + reasoning) -> it is
    # oracle-grounded for the admit paths below. Surfaced on the ADMIT returns only (the consumer
    # stamps admitted samples). UN-COLLAPSES the binary `disc.discriminates` into a graded signal.
    disc_strength = _distinct_expected_outputs(testbench)
    # F6 post-gate overflow filter (additive -- only on the admit path, after every other gate has passed).
    f6_verdict, f6_findings = _forced_edge_overflow_check(
        code, quad.get("reasoning", ""), verifier=verifier, testbench=testbench,
        instruction=quad.get("instruction", ""))
    if f6_verdict is not None and (
        not isinstance(f6_verdict, str)
        or f6_verdict not in (
            "clear", "wrong_code", "evidence", "infrastructure_error", "unsupported"
        )
    ):
        f6_verdict = "infrastructure_error"
        f6_findings = [{"ub_kind": "malformed forced-edge verdict"}]
    if f6_verdict == "infrastructure_error":
        v_res = {**v_res, "success": False, "failure_kind": "forced_edge_infrastructure_error",
                 "errors": list(v_res.get("errors", []))
                 + ["F6 forced-edge overflow check failed closed: "
                    + "; ".join(f.get("ub_kind", "") for f in f6_findings)]}
        return {"admitted": False, "verification": v_res, "reasoning": r_res, "adequacy": adq,
                "discrimination": disc, "spec_evidence": f6_findings}
    if f6_verdict == "unsupported":
        v_res = {**v_res, "success": False, "failure_kind": "forced_edge_unsupported",
                 "errors": list(v_res.get("errors", []))
                 + ["F6 forced-edge analyzer does not cover this candidate: "
                    + "; ".join(f.get("ub_kind", "") for f in f6_findings)]}
        return {"admitted": False, "verification": v_res, "reasoning": r_res, "adequacy": adq,
                "discrimination": disc, "spec_evidence": f6_findings}
    if f6_verdict == "wrong_code":   # tier-(a): in-type-domain overflow + NO task-justified narrowing
        v_res = {**v_res, "success": False, "failure_kind": "spec_overclaim_overflow",
                 "errors": list(v_res.get("errors", []))
                 + ["F6 spec-overclaim: a forced domain-boundary input triggers signed-overflow UB the bench "
                    "never exercised, on the signature's TYPE domain, with no task-justified domain-narrowing "
                    "-- BENCH-REAL but not SPEC-REAL. " + "; ".join(f.get("ub_kind", "") for f in f6_findings)]}
        return {"admitted": False, "verification": v_res, "reasoning": r_res, "adequacy": adq,
                "discrimination": disc, "spec_evidence": f6_findings}
    if f6_verdict == "evidence":     # tier-(b): a MODERATE-input overflow (the audit's balanced-moderate probes
        # only fire on genuine defects now -- add/sub admit by construction) WITH a domain-narrowing claim. The
        # gate can't judge task-justified vs convenient-dodge (S0/S5 -- the skeptical post-gate judge's call).
        # Phase 2 wiring (docs/roadmap/tracks/spec_evidence_20260627; landed 2026-06-28):
        # if STRICT_C_SPEC_JUDGE_URL is set, dispatch to `judge_spec_evidence` (the helper in
        # spec_evidence_judge.py -- 31 tests; H1 calibration-gated admits, H2 judge!=teacher,
        # H3 strict-type cross-field consistency, H4 instruction trust boundary, H5 hermetic).
        # Only verdict=="admit" transitions the quarantine to admitted-with-evidence; "reject"
        # and "inconclusive" preserve the quarantine. Default-off: when STRICT_C_SPEC_JUDGE_URL is
        # unset, the helper short-circuits to inconclusive and the original quarantine behavior is
        # preserved exactly. On admit, BOTH spec_evidence (the f6 boundary findings) AND
        # spec_judge_verdict (the judge's task-justification evidence) attach to the result so the
        # converter persists the full H6/R6 audit trail (c-models c58aced + d09f4fe).
        admit_via_judge = None
        spec_judge_verdict = None
        if os.getenv("STRICT_C_SPEC_JUDGE_URL"):
            from .spec_evidence_judge import judge_spec_evidence
            spec_judge_verdict = _run_judge_sync(judge_spec_evidence(
                instruction=quad.get("instruction", ""),
                reasoning=quad.get("reasoning", ""),
                code=code, testbench=testbench, f6_findings=f6_findings,
            ))
            admit_via_judge = (spec_judge_verdict.get("verdict") == "admit")
        if admit_via_judge:
            result = {"admitted": True, "verification": v_res, "reasoning": r_res, "adequacy": adq,
                      "discrimination": disc, "discrimination_strength": disc_strength,
                      "spec_evidence": f6_findings, "spec_judge_verdict": spec_judge_verdict}
            return _apply_test_evolution_gate(
                quad, code, testbench,
                _apply_thought_trace_gate(quad, code, testbench, result), verifier)
        # Quarantine: judge not wired, OR judge returned reject/inconclusive. The magnitude rule
        # excludes add, and the yield-delta is 0/21 (agent) -- no yield-collapse, unlike the first
        # attempt that fired on bare add(). Distinct failure_kind so the judge can re-examine
        # exactly these.
        quarantine_err = ("F6 tier-(b) quarantine: a forced BALANCED-MODERATE input triggers "
            "signed-overflow UB on the signature's TYPE domain (a moderate-input defect, not a "
            "type-limit), and the instruction or reasoning narrows the domain in PROSE -- but the gate cannot "
            "verify the narrowing is task-justified vs a convenient dodge. ")
        if spec_judge_verdict is not None:
            quarantine_err += (f"Spec-evidence judge ran and returned "
                f"verdict={spec_judge_verdict.get('verdict')!r}; quarantine confirmed. ")
        else:
            quarantine_err += "Skeptical post-gate judge not wired (STRICT_C_SPEC_JUDGE_URL unset). "
        quarantine_err += "Held OUT of training pending judgment. "
        quarantine_err += "; ".join(f.get("ub_kind", "") for f in f6_findings)
        v_res = {**v_res, "success": False, "failure_kind": "spec_overflow_narrowing_quarantined",
                 "errors": list(v_res.get("errors", [])) + [quarantine_err]}
        result = {"admitted": False, "verification": v_res, "reasoning": r_res, "adequacy": adq,
                  "discrimination": disc, "spec_evidence": f6_findings}
        if spec_judge_verdict is not None:
            result["spec_judge_verdict"] = spec_judge_verdict
        return result
    result = {"admitted": True, "verification": v_res, "reasoning": r_res, "adequacy": adq,
              "discrimination": disc, "discrimination_strength": disc_strength}
    if f6_verdict == "clear" and f6_findings:
        result["forced_edge_evidence"] = f6_findings
    return _apply_test_evolution_gate(
        quad, code, testbench,
        _apply_thought_trace_gate(quad, code, testbench, result), verifier)


class VerificationEngine:
    # Audit LOW#2: the S1 fail-closed floor keys "is this the real GCC oracle?" on whether
    # verify_c_code is overridden -- a heuristic that treats ANY subclass override as a test mock
    # (losing the floor). A legitimate REAL-oracle subclass that overrides verify_c_code can set
    # this class attr True to opt back into the real path (keeping the floor). Test mocks leave it
    # False, so their stub verdicts are still correctly treated as "no real oracle".
    _REAL_ORACLE_OVERRIDE = False
    _DOCKER_OWNER_LABEL_KEY = "com.cmodels.strict-c.owner"

    def _uses_real_oracle(self) -> bool:
        """True when the discrimination probes can trust verify_c_code as the real GCC oracle."""
        return (type(self).verify_c_code is VerificationEngine.verify_c_code
                or getattr(self, "_REAL_ORACLE_OVERRIDE", False))

    def __init__(self, container_mode: Optional[bool] = None, container_image: Optional[str] = None,
                 exec_timeout: int = 5, docker_timeout: int = 60,
                 require_distinct_outputs: bool = False,
                 exec_cpus: str = "1", exec_memory: str = "512m"):
        """C verification oracle.

        container_mode: when True, generated code is EXECUTED inside an ephemeral,
            network-less, capability-dropped, read-only Docker container
            (see _execute_sandboxed). When False, the compiled binary runs
            directly on the host -- only safe for TRUSTED code. Any code sourced
            from an LLM / network / untrusted party must use container_mode=True.
            Defaults FAIL-CLOSED: sandboxed unless the STRICT_C_SANDBOX env var
            explicitly disables it (0/false/no/off/host). An unset/empty env var
            therefore selects the sandbox, never silent host execution. Pass
            container_mode=False explicitly for trusted, hand-written code (tests).
        container_image: image used for the verdict toolchain and execution sandbox
            (or STRICT_C_SANDBOX_IMAGE env, default DEFAULT_CONTAINER_IMAGE). In container
            mode the code is compiled INSIDE this image with the image's real gcc and
            a static sanitizer runtime (so the binary is self-contained for the exec
            sandbox); on a trusted host with a real gcc it is host-compiled instead.
            The image is never auto-pulled (--pull=never).
        """
        if container_mode is None:
            # Fail-closed: sandbox unless the env explicitly opts out. An unset/empty
            # env never silently runs untrusted LLM-generated code on the host.
            env = os.getenv("STRICT_C_SANDBOX", "").strip().lower()
            container_mode = (env not in ["0", "false", "no", "off", "host"])
        self.container_mode = container_mode
        self.container_image = (
            container_image
            or os.getenv("STRICT_C_SANDBOX_IMAGE", DEFAULT_CONTAINER_IMAGE)
        )
        self.exec_timeout = exec_timeout
        self.docker_timeout = docker_timeout
        # Two trusted workers may share one Docker daemon.  A random
        # per-engine label lets diagnostics prove absence of only their own
        # containers without treating another worker's live sandbox as local
        # residue.  Exact-name cleanup remains the lifecycle mechanism.
        self._docker_owner_label = (
            f"{self._DOCKER_OWNER_LABEL_KEY}={os.urandom(16).hex()}"
        )
        # Exec-sandbox RESOURCE limits (YIELD knobs, NOT isolation): an ASan-instrumented binary under
        # --cpus=1 + a 5s exec_timeout can FALSE-TIMEOUT a legit-but-heavy generated binary -- vs a genuine
        # non-terminating loop, which times out at ANY limit (the audit-#4 disambiguation). Tunable +
        # env-overridable so the generation path can A/B-disambiguate and loosen if needed, WITHOUT touching
        # the isolation flags (cap-drop / no-new-privs / read-only / network=none / unprivileged user --
        # those stay hardened regardless). Raising cpus/memory/timeout never weakens containment.
        self.exec_cpus = os.getenv("STRICT_C_EXEC_CPUS", exec_cpus)
        self.exec_memory = os.getenv("STRICT_C_EXEC_MEMORY", exec_memory)
        # GENERATOR-COUPLED gate (default OFF). When True, mutation-adequacy also probes the
        # testbench's own expected literals, so a testbench a CONSTANT impl can satisfy (a single
        # `assert(f(x)==literal)`) is rejected -- enforcing >=2 distinct expected outputs. This
        # *craters* yield against a single-assertion teacher, so it must be enabled only TOGETHER
        # with a teacher prompt that emits multi-point/distinct-output testbenches and a measured
        # yield run. OFF, the gate still rejects vacuous/tautological testbenches (the {0,1} probe).
        self.require_distinct_outputs = require_distinct_outputs
        # A sample reaches the shared-type gate from the real build and both
        # discrimination lanes.  Retain only the immediately previous exact
        # code/toolchain result so those calls share one compiler prepass; a
        # different sample evicts it and cannot accumulate untrusted source.
        self._checked_user_types_cache: Optional[
            tuple[tuple[str, str, bool], str]
        ] = None
        # Compiler-owned aux prototypes are a pure function of the exact
        # source and verdict toolchain.  Keep one atomic in-memory entry rather
        # than predictable cache files beside untrusted ``code.c``; source can
        # branch on ``__has_include`` and must observe a clean directory at
        # every candidate compilation rung.
        self._code_prototypes_cache: Optional[
            tuple[tuple[str, str, bool], Optional[str]]
        ] = None

    def _docker_owner_args(self) -> list[str]:
        """Return diagnostic ownership metadata for Docker run commands."""
        return ["--label", self._docker_owner_label]

    def _verdict_toolchain(self):
        """Pick the toolchain for a verdict-bearing compile/analysis step.

        The oracle's verdict must come from REAL gcc on every platform so that
        ``verified`` means the same thing on macOS and Linux (policy:
        docs/operations/PLATFORM_DIVERGENCE.md). Preference order: a real host gcc; else
        the Docker image's gcc (identical, pinned toolchain); else fail closed.
        Apple-clang and the clang static analyzer are NEVER used for a verdict --
        their ``-fanalyzer``/``-Werror``/``-pedantic`` diagnostics differ from gcc
        and only break cross-platform parity. (libFuzzer builds still use clang,
        which behaves the same on both platforms and is not a verdict toolchain.)

        Returns one of ``("container", None)``, ``("host", <gcc-path>)``, or
        ``("none", None)`` (the caller must then fail closed). When "container" is
        chosen, execution must also run sandboxed -- the binary is a Linux ELF.
        """
        docker = shutil.which("docker")
        gcc = _resolve_gcc()
        if self.container_mode:
            # Untrusted code (audit HIGH-1): the verdict toolchain MUST be the sandbox. docker -> container;
            # absent -> fail closed. NEVER fall back to host gcc -- a `#include "/home/user/.ssh/id_rsa"`
            # would spill file bytes into gcc stderr -> result['errors'] -> logs. The RUN already fails
            # closed without docker; the COMPILE/-fanalyzer must too. (Same on macOS + Linux: no divergence.)
            return ("container", None) if docker else ("none", None)
        if gcc is not None:
            return ("host", gcc)
        if docker is not None:
            return ("container", None)
        return ("none", None)

    # Hard byte caps on what we CAPTURE from an untrusted candidate's stdout/stderr (audit LOW: an
    # accidental `for(;;) printf(...)` -- not even adversarial -- floods the pipe; subprocess buffers it
    # UNBOUNDEDLY into this host process and OOM-kills the run at concurrency. The container's
    # --memory/--pids/--cpus bound the CONTAINER, not the volume it can write to its stdout in the exec
    # window). Centralized so the bound can't drift across the three exec sites, mirroring
    # _HARDENED_ISOLATION_FLAGS. SAFE vs the nonce verdict: the completion nonce is printed only at the END
    # of a run that ran to completion (tiny output), so a flooding run never reaches/prints it and a
    # head-cap never weakens the verdict; oversized output is itself a rejection.
    _STDOUT_CAP_BYTES = 16 * 1024 * 1024
    _STDERR_CAP_BYTES = 4 * 1024 * 1024

    @staticmethod
    def _sigkill_group(proc) -> None:
        """SIGKILL the whole process group (the child was spawned start_new_session=True) so a
        fork-orphan is reaped too; fall back to killing just the child. Best-effort, never raises."""
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            try:
                proc.kill()
            except OSError:
                pass

    def _communicate_capped(self, proc, timeout):
        """Drain proc.stdout/stderr with HARD per-stream byte caps and an overall timeout, returning
        ``(stdout, stderr, timed_out, oversized)``. The moment a cap is exceeded (or the timeout fires)
        the whole process group is SIGKILLed so the untrusted binary can't keep pumping bytes into host
        RAM. Keeps only the bounded HEAD of each stream -- a completed run's nonce is in that head; a
        flooding run never completes -- so the bound never weakens the verdict. The process is reaped
        before returning. POSIX (selectors + killpg), matching the existing host/sandbox exec paths."""
        sel = selectors.DefaultSelector()
        bufs: Dict[str, bytearray] = {}
        caps: Dict[str, int] = {}
        for stream, tag, cap in ((proc.stdout, "out", self._STDOUT_CAP_BYTES),
                                 (proc.stderr, "err", self._STDERR_CAP_BYTES)):
            if stream is not None:
                sel.register(stream, selectors.EVENT_READ, tag)
                bufs[tag] = bytearray()
                caps[tag] = cap
        oversized = False
        timed_out = False
        deadline = time.monotonic() + timeout
        open_streams = len(bufs)
        try:
            while open_streams > 0 and not oversized:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    timed_out = True
                    break
                events = sel.select(timeout=remaining)
                if not events:
                    timed_out = True
                    break
                for key, _mask in events:
                    tag = key.data
                    try:
                        chunk = os.read(key.fileobj.fileno(), 65536)
                    except OSError:
                        chunk = b""
                    if not chunk:                      # EOF on this stream
                        sel.unregister(key.fileobj)
                        open_streams -= 1
                        continue
                    buf, cap = bufs[tag], caps[tag]
                    if len(buf) < cap:
                        buf.extend(chunk[: cap - len(buf)])
                    if len(buf) >= cap:
                        oversized = True
        finally:
            sel.close()
        if oversized or timed_out:
            self._sigkill_group(proc)
        try:
            proc.wait(timeout=self.exec_timeout + 3)
        except subprocess.TimeoutExpired:
            self._sigkill_group(proc)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
        if proc.returncode is None:
            # Unreapable even after SIGKILL (e.g. a D-state process wedged on broken NFS): the verdict
            # must reflect the HOST, not the candidate. Signal a timeout so callers classify it as
            # infrastructure_timeout, not a testbench_rejection via the falsified `rc == 0` (C5 review).
            timed_out = True
        for stream in (proc.stdout, proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass
        out = bytes(bufs.get("out", b"")).decode("utf-8", "replace")
        err = bytes(bufs.get("err", b"")).decode("utf-8", "replace")
        return out, err, timed_out, oversized

    def _runtime_binding_proof(
        self, result: Dict[str, Any], in_container: bool
    ) -> tuple[bool, str, str]:
        """Run the wrapper-bearing target-call proof after semantic success.

        Keep proof-runner infrastructure failures distinct from a completed
        proof that did not observe every bound target.  Otherwise a transient
        second-sandbox failure would be banked as candidate evidence.
        """
        binary = result.get("_binding_proof_binary")
        nonce = result.get("_binding_completion_nonce")
        if binary is None and nonce is None:
            return True, "", ""
        if not isinstance(binary, str) or not isinstance(nonce, str):
            return (
                False,
                "infrastructure_error",
                "runtime target-binding proof metadata is missing",
            )
        proof = self._safe_run_binary(
            binary, in_container, report_status=True
        )
        if proof is None or len(proof) != 4:
            return (
                False,
                "infrastructure_error",
                "runtime target-binding proof runner returned no status",
            )
        returncode, stdout, stderr, run_status = proof
        if run_status != "completed":
            return (
                False,
                run_status,
                "runtime target-binding proof did not complete",
            )
        if returncode != 0 or nonce not in stdout:
            detail = stderr[-4000:] if stderr else "completion proof absent"
            return (
                False,
                "testbench_rejection",
                "runtime target-binding proof failed: " + detail,
            )
        return True, "", ""

    def _execute_on_host(self, binary: str, result: Dict[str, Any], fuzz: bool = False) -> None:
        """Run the compiled binary directly on the host. NO ISOLATION -- only for
        trusted input. Untrusted code should use container_mode=True.

        REAPING != ISOLATION: the child runs in its OWN process group (start_new_session) so that a
        timeout SIGKILLs the WHOLE group -- reaping any fork-orphan that plain `subprocess` (which kills
        only the direct child) would leave running to burn CPU and hold its tmpdir open. That makes this
        TRUSTED host path non-leaky AND verdict-stable (a CPU-pegging orphan from run N can contend with
        run N+1's binary and flip a correct candidate to a false-TIMEOUT). It does NOT make host-exec safe
        for UNTRUSTED code -- that still requires the sandbox; reaping is not containment."""
        # Freeze argv[0] across the semantic binary and every auxiliary proof
        # or mutant.  The executable path remains private to Popen; otherwise
        # glibc's initial-stack aliases let candidate code recognize `tmut_*`
        # and sabotage only the adequacy lane.
        cmd = ["/sbx/app"]
        if fuzz:
            cmd.append("-max_total_time=5")
        # 3s of slack after libFuzzer's 5s internal limit so healthy campaigns exit before being killed.
        timeout = self.exec_timeout + 3 if fuzz else self.exec_timeout
        runtime_directory = None
        result["execution_attempted"] = True
        try:
            # Runtime directory contents are observable candidate input.  Use
            # one empty shape for every host oracle lane so build artifacts
            # cannot distinguish standard execution from adequacy/F6 probes.
            runtime_directory = tempfile.TemporaryDirectory(dir=self._scratch_root(), 
                prefix="cmodels-runtime-"
            )
            # No text= here: _communicate_capped reads raw bytes with a hard cap (an unbounded text decode
            # of a flooding candidate is the OOM sink) and decodes the bounded head as utf-8.
            # env scrub: even the TRUSTED host path must not hand the binary the operator's secrets
            # (see _scrubbed_exec_env). LSan stays ENABLED here on purpose -- this is the leak-DETECTION
            # execute layer (test_memory_leak_detection). Trap/probe helpers
            # use the same environment so candidates cannot identify mutants
            # through sanitizer variables. A genuine LSan infra abort is separately
            # reclassified as infrastructure via _RUNTIME_INFRA_RE / _is_runtime_infra below (codex#11).
            proc = subprocess.Popen(cmd, executable=binary,
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                    cwd=runtime_directory.name,
                                    start_new_session=True,
                                    env=_scrubbed_exec_env())
            stdout, stderr, timed_out, oversized = self._communicate_capped(proc, timeout)
            if timed_out:
                result["failure_kind"] = "infrastructure_timeout"
                result["errors"].append(f"Runtime Error: Execution timed out after {timeout}s")
                return
            rc = proc.returncode
            layer = "fuzzing" if fuzz else "execution"
            # Harness-owned-main completion proof (audit headline): when a nonce was injected, success
            # requires it in stdout -- exit 0 alone is forgeable (early exit / hijacked main).
            nonce = result.get("_completion_nonce")
            complete = (nonce is None) or (nonce in stdout)
            passed = (rc == 0) and complete and not oversized
            binding_error = ""
            binding_failure_kind = ""
            if passed:
                (
                    binding_passed,
                    binding_failure_kind,
                    binding_error,
                ) = self._runtime_binding_proof(result, False)
                passed = passed and binding_passed
            result["layers"][layer] = passed
            if not passed:
                if binding_error:
                    result["failure_kind"] = binding_failure_kind
                    result["errors"].append(
                        "Runtime Error: " + binding_error
                    )
                elif oversized:
                    result["failure_kind"] = "testbench_rejection"
                    result["errors"].append(
                        f"Runtime Error: candidate emitted oversized output (>{self._STDOUT_CAP_BYTES} "
                        "bytes stdout / runaway printf); rejected.")
                elif rc == 0 and not complete:
                    result["failure_kind"] = "testbench_incomplete"
                    result["errors"].append("Runtime Error: testbench did not run to completion "
                                            "(no completion sentinel -- early exit or hijacked main).")
                elif _is_runtime_infra_failure(stderr):
                    # codex#11: a LeakSanitizer/ASan INFRA abort ("does not work under ptrace",
                    # "LeakSanitizer has encountered a fatal error") is NOT a semantic testbench
                    # rejection -- it is the sanitizer runtime failing on this host. Classify it as
                    # infrastructure so it is re-harvested, not banked as a wrong-sample verdict. A
                    # GENUINE leak report (LSan stays enabled here for detection) does NOT match this
                    # pattern and correctly falls through to testbench_rejection below.
                    result["failure_kind"] = "infrastructure_error"
                    result["errors"].append(f"Sanitizer Infrastructure Error: {stderr}")
                elif rc is not None and rc < 0 and not stderr.strip():
                    # An unexplained signal death is not a semantic witness.
                    # The signal alone does not identify OOM or its sender;
                    # diagnostic-backed sanitizer/assert failures still reject.
                    result["failure_kind"] = "infrastructure_error"
                    result["errors"].append(
                        f"Runtime Infrastructure Error: terminated by signal {-rc} "
                        f"(return code {rc}) without diagnostics; cause unknown."
                    )
                else:
                    result["failure_kind"] = "testbench_rejection"
                    result["errors"].append(f"Runtime Error: {stderr}")
        except Exception as e:
            result["failure_kind"] = "infrastructure_error"
            result["errors"].append(f"Runtime Error: {str(e)}")
        finally:
            if runtime_directory is not None:
                runtime_directory.cleanup()

    def _execute_sandboxed(self, binary: str, result: Dict[str, Any], fuzz: bool = False) -> None:
        """Run the compiled binary inside an ephemeral hardened Docker container.

        Isolation: no network, read-only rootfs, all capabilities dropped,
        no-new-privileges, memory/pids/cpu limits, unprivileged uid, and an
        ephemeral PID namespace (so any fork that survives the inner timeout is
        reaped when the container is removed). Fails CLOSED: if Docker is
        unavailable the binary is NOT executed on the host.
        """
        docker = shutil.which("docker")
        if docker is None:
            result["failure_kind"] = "infrastructure_error"
            result["errors"].append(
                "Sandbox Error: container_mode is enabled but 'docker' was not found; "
                "refusing to execute untrusted code on the host."
            )
            return
        
        # Two-layer timeout: 'timeout' command inside container (hard KILL) + subprocess timeout (SIGTERM)
        # We allow 3s of slack for fuzzing runs.
        inner_timeout = self.exec_timeout + 3 if fuzz else self.exec_timeout
        
        app_args = ["/sbx/app"]
        if fuzz:
            app_args.append("-max_total_time=5")
            
        container_name = "vrfx_" + os.urandom(6).hex()
        cmd = ([docker, "run", "--name", container_name, "--rm", "--pull=never"]
               + self._docker_owner_args() + self._HARDENED_ISOLATION_FLAGS + [
            f"--memory={self.exec_memory}", f"--cpus={self.exec_cpus}", "--pids-limit=128",
            "-v", f"{binary}:/sbx/app:ro",
            self.container_image,
            "timeout", "-s", "KILL", str(inner_timeout),
        ] + app_args)
        
        result["execution_attempted"] = True
        container_reaped = False
        try:
            # Popen + _communicate_capped (not subprocess.run/capture_output): cap the bytes drained from
            # the docker client's stdout so a candidate flooding /sbx/app stdout can't OOM the host before
            # the inner `timeout -s KILL` fires. start_new_session so a runaway client is killpg-reaped.
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                    start_new_session=True)
            out, err, timed_out, oversized = self._communicate_capped(proc, self.docker_timeout)
            if timed_out:
                result["failure_kind"] = "infrastructure_timeout"
                result["errors"].append("Runtime Error (sandboxed): execution timed out")
                return
            returncode = proc.returncode
            if not oversized and returncode is not None and returncode < 0:
                # A negative code belongs to our Docker CLIENT, not the
                # candidate inside its container. Its death does not prove
                # --rm completed: retain named-container cleanup in finally.
                result["layers"]["fuzzing" if fuzz else "execution"] = False
                result["failure_kind"] = "infrastructure_error"
                result["errors"].append(
                    f"Sandbox Infrastructure Error: Docker client terminated by "
                    f"signal {-returncode} (return code {returncode}); "
                    "container outcome is unknown."
                )
                return
            if not oversized and returncode is not None:
                # Attached client completed, so --rm removed the container.
                container_reaped = True
            # Docker exit codes:
            # 137: 128+SIGKILL — what `timeout -s KILL` (the form used above) actually returns on
            #      expiry. This is the ONLY real infra-timeout code on this path (audit H1).
            #      NOTE (audit LOW#1): rc 124 is deliberately NOT treated as an infra timeout here.
            #      `timeout -s KILL` never emits 124 (that's the default-TERM form), so a 124 on this
            #      path can only be the CANDIDATE's own exit(124) — forging it into `infrastructure_timeout`
            #      would let a candidate escape a real failure verdict into the re-harvest bucket (triage/
            #      accounting skew). It falls through to the normal non-zero -> testbench_rejection below.
            # 125: daemon error
            # 126: command cannot be invoked
            # 127: command not found
            if returncode == 137:
                result["failure_kind"] = "infrastructure_timeout"
                result["errors"].append("Runtime Error (sandboxed): execution timed out")
                return
            if returncode in [125, 126, 127]:
                result["failure_kind"] = "infrastructure_error"
                result["errors"].append(f"Sandbox Infrastructure Error (code {returncode}): {err}")
                return

            layer = "fuzzing" if fuzz else "execution"
            # Harness-owned-main completion proof (audit headline): see _execute_on_host.
            nonce = result.get("_completion_nonce")
            complete = (nonce is None) or (nonce in out)
            passed = (returncode == 0) and complete and not oversized
            binding_error = ""
            binding_failure_kind = ""
            if passed:
                (
                    binding_passed,
                    binding_failure_kind,
                    binding_error,
                ) = self._runtime_binding_proof(result, True)
                passed = passed and binding_passed
            result["layers"][layer] = passed
            if not passed:
                if binding_error:
                    result["failure_kind"] = binding_failure_kind
                    result["errors"].append(
                        "Runtime Error (sandboxed): " + binding_error
                    )
                elif oversized:
                    result["failure_kind"] = "testbench_rejection"
                    result["errors"].append(
                        f"Runtime Error (sandboxed): candidate emitted oversized output "
                        f"(>{self._STDOUT_CAP_BYTES} bytes stdout / runaway printf); rejected.")
                elif returncode == 0 and not complete:
                    result["failure_kind"] = "testbench_incomplete"
                    result["errors"].append("Runtime Error (sandboxed): testbench did not run to completion "
                                             "(no completion sentinel -- early exit or hijacked main).")
                elif _is_runtime_infra_failure(err):
                    # Keep the PRIMARY untrusted path in verdict parity with
                    # _execute_on_host: a sanitizer runtime/LSan abort is host
                    # infrastructure, not evidence that candidate semantics or
                    # its testbench failed.  Real leak diagnostics do not match
                    # _RUNTIME_INFRA_RE and still reject below.
                    result["failure_kind"] = "infrastructure_error"
                    result["errors"].append(
                        f"Sanitizer Infrastructure Error (sandboxed): {err}")
                else:
                    result["failure_kind"] = "testbench_rejection"
                    result["errors"].append(f"Runtime Error (sandboxed): {err[-4000:]}")
        except subprocess.TimeoutExpired:
            result["failure_kind"] = "infrastructure_timeout"
            result["errors"].append("Runtime Error (sandboxed): execution timed out")
        except Exception as e:
            result["failure_kind"] = "infrastructure_error"
            result["errors"].append(f"Sandbox Error: {str(e)}")
        finally:
            if not container_reaped:
                self._docker_kill(container_name, timeout=15)

    def _run_quick_compile(self, source_file: str, result: Dict[str, Any]) -> bool:
        """Fast Early-Exit: basic syntax and link check before expensive analysis."""
        cwd = os.path.dirname(source_file)
        mode, cc = self._verdict_toolchain()
        if mode == "none":
            result["failure_kind"] = "infrastructure_error"
            result["errors"].append(
                "Quick compile unavailable: no real gcc and no Docker on PATH "
                "(refusing to judge with Apple clang, whose diagnostics differ from gcc).")
            return False
        in_container = mode == "container"
        compiler = "gcc" if in_container else cc
        # Use the executable translation-unit face verbatim.  Sanitizer flags
        # define compiler-visible macros such as ``__SANITIZE_ADDRESS__``;
        # omitting them here lets analysis certify a different conditional
        # implementation than the object that later executes.
        args = self._STD_COMPILE_FLAGS + [
            "-c", os.path.basename(source_file), "-o", "/dev/null",
        ]
        try:
            # Use the same runner as every later oracle compilation. Besides
            # container parity, this freezes SOURCE_DATE_EPOCH/TZ and source
            # mtimes so __DATE__/__TIME__/__TIMESTAMP__ cannot select different
            # code at the quick, analyzer, and executable rungs.
            res = self._gcc_run(
                compiler, args, in_container, cwd, timeout=10
            )
            if res.returncode != 0:
                result["failure_kind"] = (
                    "infrastructure_error"
                    if _is_compile_infrastructure_failure(res)
                    else "compilation"
                )
                result["errors"].append(f"Quick Compile Error: {res.stderr}")
                return False
            return True
        except subprocess.TimeoutExpired:
            result["failure_kind"] = "infrastructure_timeout"
            result["errors"].append("Quick Compile timed out")
            return False
        except OSError as exc:
            result["failure_kind"] = "infrastructure_error"
            result["errors"].append(f"Quick Compile spawn failed: {exc}")
            return False

    def _run_static_analysis(self, source_file: str, result: Dict[str, Any]) -> None:
        """Layer 1: GCC ``-fanalyzer`` static analysis (real gcc on every platform)."""
        cwd = os.path.dirname(source_file)
        mode, cc = self._verdict_toolchain()
        if mode == "none":
            # No real gcc and no Docker: fail CLOSED. The clang static analyzer is NOT
            # bit-identical to gcc -fanalyzer, so using it here would let the same C input
            # pass on one platform and fail on another -- a verified-verdict divergence the
            # platform-divergence policy forbids. Refuse rather than diverge.
            result["failure_kind"] = "infrastructure_error"
            result["errors"].append(
                "Static analysis unavailable: no real gcc -fanalyzer and no Docker on PATH "
                "(refusing to judge with the clang analyzer, whose verdict differs from gcc).")
            result["layers"]["static_analysis"] = False
            return
        in_container = mode == "container"
        compiler = "gcc" if in_container else cc
        # GCC 13 suppresses at least its malloc-leak diagnostic when ASan
        # instrumentation is active on the same -fanalyzer compile. The
        # executable sanitizer face adds exactly __SANITIZE_ADDRESS__=1 to
        # GCC's predefined macros, so retain that branch choice explicitly
        # while leaving instrumentation off the analyzer pass.
        analyzer_flags = [
            flag for flag in self._STD_COMPILE_FLAGS
            if not flag.startswith("-fsanitize=")
            and not flag.startswith("-fno-sanitize-recover=")
        ]
        args = analyzer_flags + [
            "-D__SANITIZE_ADDRESS__=1",
            "-fanalyzer", "-c",
            os.path.basename(source_file), "-o", "/dev/null",
        ]
        try:
            sa_res = self._gcc_run(
                compiler, args, in_container, cwd, timeout=30
            )
            result["layers"]["static_analysis"] = (sa_res.returncode == 0)
            if sa_res.returncode != 0:
                result["failure_kind"] = (
                    "infrastructure_error"
                    if _is_compile_infrastructure_failure(sa_res)
                    else "static_analysis"
                )
                result["errors"].append(f"Static Analysis Error: {sa_res.stderr}")
        except subprocess.TimeoutExpired:
            result["failure_kind"] = "infrastructure_timeout"
            result["errors"].append("Static Analysis Error: gcc -fanalyzer timed out")
        except OSError as exc:
            result["layers"]["static_analysis"] = False
            result["failure_kind"] = "infrastructure_error"
            result["errors"].append(f"Static Analysis Error: gcc -fanalyzer spawn failed: {exc}")

    # (Removed: formal_verify_frama_c "Gold Tier" -- it had NO caller and NO track/spec (the port's
    # correctness strategy is the differential golden-vector oracle + ASan/UBSan, NOT formal methods --
    # confirmed by agent). A dead verification mode documented as live is false-assurance; deleting it
    # makes "this is not a gate" true by construction. 2nd-audit dead-code cleanup. [Re-applied after an
    # automated baseline-restore (pylon's audit, 16:19) collaterally dropped the original removal.])

    # Compile flags shared by the isolated (separate-TU) executable build.
    # LOW-3 (c-strict): -fno-sanitize-recover=all (not =undefined) keeps the verdict toolchain
    # flags verbatim-aligned with the c-strict consumer gate. Same effect in practice (ASan
    # already aborts by default), but the broader scope makes "any sanitizer hit is a hard,
    # process-terminating failure" true by construction rather than by ASan's default.
    _STD_COMPILE_FLAGS = [
        "-std=c11",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-pedantic",
        # GCC aux-info writes prototype syntax and loses the default argument
        # promotions of K&R definitions.  Cross-TU verification therefore
        # accepts only real prototypes and prototype-style definitions.
        "-Wstrict-prototypes",
        "-Wold-style-definition",
        "-fsanitize=address,undefined",
        "-fno-sanitize-recover=all",
    ]

    # Sanitizer runtime is linked STATICALLY only when compiling INTO the Linux container
    # (PLATFORM_DIVERGENCE ledger #4). The HOST path links asan DYNAMICALLY -- verified to compile,
    # run, and FIRE correctly on BOTH a Linux host (gcc-13, ld finds libasan.so) and a macOS host
    # (Homebrew gcc-16 on Apple Silicon, rc=134 + sanitizer diagnostic). Do NOT force these on the host
    # path: Homebrew GNU gcc on macOS does NOT support `-static-libasan`/`-static-libubsan`
    # (`error: unrecognized command-line option`), so a static host link would BREAK the macOS lane.
    # `-c` compile-only steps don't link, so they never carry these.
    _SANITIZER_STATIC_LINK_FLAGS = ["-static-libasan", "-static-libubsan"]

    # Freeze compiler-visible wall-clock inputs. ``-Wdate-time`` is useful
    # defense-in-depth but source pragmas can suppress it; fixed environment
    # plus normalized source mtimes also binds __DATE__, __TIME__, and
    # __TIMESTAMP__ across oracle, active-analysis, and probe translation units.
    _REPRODUCIBLE_COMPILE_ENV = {
        "SOURCE_DATE_EPOCH": "0",
        "TZ": "UTC",
    }

    # The ISOLATION subset -- the containment flags shared by EVERY verdict container (compile + both exec
    # paths) so they CANNOT drift: S9 no-drift BY CONSTRUCTION, not by coincidence. (Audit 2026-06-09 / sp's
    # S5 independent check found these duplicated inline across THREE sites -- _execute_sandboxed,
    # _safe_run_binary, and the compile constant -- consistent only by luck, already drifted on --pids-limit.)
    # Per-op RESOURCE knobs (--memory/--cpus/--pids-limit) are deliberately NOT here: they're yield levers,
    # not isolation (S9 clause 2), and legitimately differ by op (compile needs more pids for gcc's
    # subprocesses than a single test binary). Raising a resource knob can never weaken containment, because
    # containment lives entirely in this one constant.
    # NOTE (F6 FIFO closure-B, sp review 204cb353): these flags deliberately DO NOT include `--init`. The
    # forced-edge FIFO path (forced_edge_audit._run_probe_binary under STRICT_C_F6_FIFO) runs `/sbx/app` as
    # container PID 1 so UBSan's log_path writes the predictable `ubsan.1` FIFO the harness pre-planted. Adding
    # `--init` (or any inner wrapper/entrypoint) would make the app PID 2 -> UBSan writes `ubsan.2` -> the
    # planted fifo is never written -> F6 silently fails open under that flag. If `--init` is ever needed here,
    # update the FIFO name derivation in forced_edge_audit accordingly (it hard-depends on app==PID 1).
    _HARDENED_ISOLATION_FLAGS = ["--network=none", "--read-only", "--tmpfs", "/tmp:exec,size=64m",
                                 "--cap-drop=ALL", "--security-opt=no-new-privileges", "-u", "65534:65534"]

    # Hardened flags for the verdict COMPILE/analysis runs (audit 2026-06-09 MEDIUM; agent-validated on the
    # multi-step build). --read-only is ROOTFS-only, so the writable -v mount still persists the .o's across
    # the build's separate containers; -u 65534 (nobody) writes them via a chmod-777 per-call tmpdir (a
    # UNIQUE ephemeral dir -> exposes nothing). gcc gives the SAME verdict regardless of caps -> RCE-defense-
    # in-depth, NOT a verdict/soundness change. Shares the isolation subset above; adds compile's resource knobs.
    _HARDENED_COMPILE_FLAGS = (["--rm", "--pull=never"] + _HARDENED_ISOLATION_FLAGS
                               + ["-e", "SOURCE_DATE_EPOCH=0", "-e", "TZ=UTC"]
                               + ["--memory=512m", "--pids-limit=256", "--cpus=1"])

    def _compile_container(self, mount_dir: str, image_argv):
        """Build a hardened `docker run` for a verdict compile/analysis on `mount_dir`. chmod 777 so the
        unprivileged (-u 65534) container user can write objects into the writable bind-mount; a unique
        --name lets the caller reap a lingering container via `docker rm -f` on an outer timeout (orphan
        LOW). Returns (cmd_list, container_name).

        Audit LOW#3 (accepted, out-of-threat-model): 0o777 makes the per-call tmpdir readable+writable
        by OTHER LOCAL USERS on a shared host (nonce visibility / TOCTOU binary-swap). This is REQUIRED
        by the `-u 65534` (nobody) isolation -- nobody is neither owner nor group, so world-write is the
        only mode that lets the sandboxed process emit object files without abandoning the privilege-drop.
        The residual is bounded and outside the threat model: (1) the model reduces LOCAL-user exposure,
        not the untrusted-LLM-in-a-container threat this gate defends; (2) the completion nonce protects
        against the CANDIDATE process forging completion -- a different local user reading it cannot help
        the candidate; (3) the tmpdir is per-call and torn down immediately. Tightening would require
        chowning to 65534 (needs root) or `--user`-remapping to the host uid (drops the nobody isolation)."""
        try:
            os.chmod(mount_dir, 0o777)
        except OSError:
            pass
        # The compiler runs as uid 65534, while the source and trusted
        # scaffolding are host-created by the caller. A restrictive inherited
        # umask (for example 077 on an evidence job) otherwise leaves files at
        # 0600 and nested include directories at 0700: Docker works, but GCC
        # cannot read its primary input. Normalize only this unique temporary
        # compile mount. Preserve execute bits on earlier linker outputs:
        # the binding-proof link reuses this directory after solution is built.
        # Regular inputs become world-readable but never
        # container-writable; nested directories become traversable. The root
        # remains world-writable because GCC must create opaque outputs there.
        for root, directories, files in os.walk(mount_dir):
            for directory in directories:
                path = os.path.join(root, directory)
                try:
                    if not os.path.islink(path):
                        os.chmod(path, 0o755)
                except OSError:
                    pass
            for filename in files:
                path = os.path.join(root, filename)
                try:
                    if not os.path.islink(path) and os.path.isfile(path):
                        execute_bits = os.stat(path).st_mode & 0o111
                        os.chmod(path, 0o644 | execute_bits)
                except OSError:
                    pass
        name = "vrfc_" + os.urandom(6).hex()
        return (["docker", "run", "--name", name] + self._docker_owner_args()
                + self._HARDENED_COMPILE_FLAGS
                + ["-v", f"{mount_dir}:/src", "-w", "/src", self.container_image] + list(image_argv)), name

    @staticmethod
    def _docker_kill(name, timeout=15):
        """Remove a (possibly orphaned) named container after an outer timeout.

        BOUNDED: this runs on the cleanup path of an OUTER timeout -- exactly when the docker
        daemon may already be wedged -- so an un-timed Docker command could hang verification
        indefinitely. ``docker rm -f`` handles both running and merely Created containers;
        ``docker kill`` left the latter behind after an interrupted compile. A timed-out Docker
        client can also return before the daemon publishes the named container, so retry a failed
        exact-name removal with bounded backoff inside one total cleanup budget. The reap is
        best-effort, never load-bearing, and must never hang or raise."""
        if not name:
            return
        try:
            cleanup_timeout = max(0.01, min(15.0, float(timeout)))
            deadline = time.monotonic() + cleanup_timeout
            backoff = 0.05
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return
                completed = subprocess.run(
                    ["docker", "rm", "-f", name],
                    capture_output=True,
                    timeout=remaining,
                )
                # Docker 29 returns zero with empty output when ``rm -f`` names
                # an absent container.  That is not evidence that the daemon
                # has published and removed our object: keep polling until the
                # CLI confirms this exact generated name as the sole removal.
                removed = (completed.stdout or b"").splitlines()
                if (
                    completed.returncode == 0
                    and removed == [os.fsencode(name)]
                ):
                    return
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return
                time.sleep(min(backoff, remaining))
                backoff = min(backoff * 2, 0.5)
        except (TypeError, ValueError, subprocess.SubprocessError, OSError):
            pass   # wedged/missing daemon -> give up the reap, but never hang or raise

    # Persistent verdict compile container (D-20261002-121). A full admission issues ~55-60 gcc/readelf
    # steps on the SAME mount dir, and on the analyzer daemon each `docker run` costs ~0.35 s of container
    # create/start/destroy for ~0.05 s of gcc: 75% of the admission wall time. With STRICT_C_COMPILE_EXEC=1
    # the FIRST step on a mount dir starts one hardened container (exactly _HARDENED_COMPILE_FLAGS: the same
    # isolation subset, user 65534, read-only rootfs, env, resource knobs and owner label as every per-call
    # container) running `sleep infinity`, and every later step on that mount dir is a `docker exec` into it
    # (~0.07 s). The gcc argv, cwd, env, inputs and per-step rc/stderr classification are unchanged, so the
    # verdict surface is identical by construction; what changes is only how many times the SAME sandbox is
    # instantiated. Execution of candidate binaries keeps its own per-run containers (different mount, caps
    # and KILL semantics). A timed-out or failed exec removes the container (rm -f, same cleanup as before)
    # and the next step falls back to a fresh one. Every verdict tmpdir is created under a per-engine scratch root
    # that the single container mounts, so one container serves a whole batch; it is removed on
    # close_compile_containers() and at interpreter exit.

    @property
    def _compile_exec_enabled(self) -> bool:
        return os.environ.get("STRICT_C_COMPILE_EXEC", "0") == "1"

    def _normalize_compile_mount(self, mount_dir: str) -> None:
        """chmod the per-call compile mount for the unprivileged container user (see _compile_container)."""
        try:
            os.chmod(mount_dir, 0o777)
        except OSError:
            pass
        for root, directories, files in os.walk(mount_dir):
            for directory in directories:
                path = os.path.join(root, directory)
                try:
                    if not os.path.islink(path):
                        os.chmod(path, 0o755)
                except OSError:
                    pass
            for filename in files:
                path = os.path.join(root, filename)
                try:
                    if not os.path.islink(path) and os.path.isfile(path):
                        execute_bits = os.stat(path).st_mode & 0o111
                        os.chmod(path, 0o644 | execute_bits)
                except OSError:
                    pass

    def _scratch_root(self) -> str:
        """Per-engine scratch root under which every verdict tmpdir is created (so one persistent compile
        container, mounted on this root, can serve all of them). Created lazily, removed on close/exit."""
        root = self.__dict__.get("_scratch_dir")
        if root is None or not os.path.isdir(root):
            root = tempfile.mkdtemp(prefix="cmodels-vrf-")
            os.chmod(root, 0o755)
            self.__dict__["_scratch_dir"] = root
            if not self.__dict__.get("_exec_atexit"):
                import atexit
                atexit.register(self.close_compile_containers)
                self.__dict__["_exec_atexit"] = True
        return root

    def _exec_container_for(self, mount_dir: str) -> Optional[str]:
        """Name of this engine's live persistent compile container (mounted on the scratch root), started on
        first use; None when `mount_dir` is not under the scratch root or the container cannot be started
        (the caller then uses the per-call container path)."""
        root = self.__dict__.get("_scratch_dir")
        if not root or not os.path.realpath(mount_dir).startswith(os.path.realpath(root) + os.sep):
            return None
        lock = self.__dict__.setdefault("_exec_lock", threading.Lock())
        with lock:
            name = self.__dict__.get("_exec_container")
            if name:
                return name
            if self.__dict__.get("_exec_starting"):
                return None
            self.__dict__["_exec_starting"] = True
        name = "vrfp_" + os.urandom(6).hex()
        cmd = (["docker", "run", "-d", "--name", name] + self._docker_owner_args() + self._HARDENED_COMPILE_FLAGS
               + ["-v", f"{root}:/src", "-w", "/src", self.container_image, "sleep", "infinity"])
        try:
            started = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=self.docker_timeout)
        except (subprocess.SubprocessError, OSError):
            started = None
        with lock:
            self.__dict__["_exec_starting"] = False
            if started is None or started.returncode != 0:
                self._docker_kill(name, timeout=5)
                return None
            self.__dict__["_exec_container"] = name
        return name

    def _drop_exec_container(self, mount_dir: str = "", timeout: float = 15) -> None:
        with self.__dict__.setdefault("_exec_lock", threading.Lock()):
            name = self.__dict__.pop("_exec_container", None)
        if name:
            self._docker_kill(name, timeout=timeout)

    def close_compile_containers(self) -> None:
        """Remove this engine's persistent compile container and its scratch root (after a batch / at exit)."""
        self._drop_exec_container(timeout=5)
        root = self.__dict__.pop("_scratch_dir", None)
        if root:
            shutil.rmtree(root, ignore_errors=True)

    def _exec_in_compile_container(self, mount_dir: str, argv, timeout: float, cleanup_timeout: Optional[float]):
        """Run `argv` (gcc/readelf) inside the persistent container, with cwd = `mount_dir` (a subdir of the
        scratch root, seen as /src/<rel>). Returns a CompletedProcess, or None when unavailable (caller falls back)."""
        name = self._exec_container_for(mount_dir)
        if name is None:
            return None
        self._normalize_compile_mount(mount_dir)
        rel = os.path.relpath(os.path.realpath(mount_dir), os.path.realpath(self.__dict__["_scratch_dir"]))
        cmd = ["docker", "exec", "-w", "/src/" + rel, name] + list(argv)
        env = os.environ.copy()
        env.update(self._REPRODUCIBLE_COMPILE_ENV)
        try:
            completed = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=timeout,
                                       cwd=mount_dir, env=env)
        except subprocess.TimeoutExpired:
            self._drop_exec_container(mount_dir, 15 if cleanup_timeout is None else cleanup_timeout)
            raise
        except OSError as exc:
            self._drop_exec_container(mount_dir, 15 if cleanup_timeout is None else cleanup_timeout)
            return subprocess.CompletedProcess(cmd, 127, "", f"Infrastructure Error: gcc spawn failed: {exc}")
        except BaseException:
            self._drop_exec_container(mount_dir, 15 if cleanup_timeout is None else cleanup_timeout)
            raise
        err = (completed.stderr or "").lstrip()
        if completed.returncode != 0 and (err.startswith("Error response from daemon") or err.startswith("Error: ")
                                          or "is not running" in err[:300] or "No such container" in err[:300]):
            # the docker client itself failed (container gone, daemon wedged): drop it and let the caller retry per-call
            self._drop_exec_container(mount_dir, 5)
            return None
        return completed

    def _reap_docker_start_failure(
        self,
        name: Optional[str],
        returncode: int,
        *,
        timeout: float = 15,
    ) -> None:
        """Remove a named container left before Docker could start it."""
        if name is not None and returncode in (125, 126, 127):
            self._docker_kill(name, timeout=timeout)

    def _gcc_run(self, cc: str, args, in_container: bool, tmpdir: str,
                 timeout: float = 30, cleanup_timeout: Optional[float] = None):
        """Run gcc with `args` (file args are basenames; cwd/-w is the tmpdir/src mount), on the
        host or inside the hardened verdict container. Returns the CompletedProcess.

        ``cleanup_timeout`` lets absolute-deadline callers reserve a bounded
        portion of their remaining budget for removing a timed-out container.
        Other callers retain the calibrated 15-second cleanup default.
        """
        # GCC's __TIMESTAMP__ follows each input file's mtime and is not bound
        # by SOURCE_DATE_EPOCH. Normalize host-created compiler inputs before
        # either host or bind-mounted container compilation. Symlinks and
        # container-owned outputs are ignored; only trusted temporary source
        # scaffolding is touched.
        for root, _directories, files in os.walk(tmpdir):
            for filename in files:
                if not filename.endswith((".c", ".h", ".i")):
                    continue
                path = os.path.join(root, filename)
                try:
                    if not os.path.islink(path):
                        os.utime(path, (0, 0))
                except OSError:
                    pass
        name = None
        if in_container and self._compile_exec_enabled:
            completed = self._exec_in_compile_container(tmpdir, ["gcc"] + list(args), timeout, cleanup_timeout)
            if completed is not None:
                return completed
        if in_container:
            cmd, name = self._compile_container(tmpdir, ["gcc"] + list(args))
        else:
            cmd = [cc] + list(args)
        env = os.environ.copy()
        env.update(self._REPRODUCIBLE_COMPILE_ENV)
        try:
            completed = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                errors="replace",
                timeout=timeout,
                cwd=tmpdir,
                env=env,
            )
            self._reap_docker_start_failure(
                name,
                completed.returncode,
                timeout=15 if cleanup_timeout is None else cleanup_timeout,
            )
            return completed
        except subprocess.TimeoutExpired:
            self._docker_kill(
                name,
                timeout=15 if cleanup_timeout is None else cleanup_timeout,
            )
            raise
        except OSError as exc:
            self._docker_kill(
                name,
                timeout=15 if cleanup_timeout is None else cleanup_timeout,
            )
            return subprocess.CompletedProcess(
                cmd, 127, "", f"Infrastructure Error: gcc spawn failed: {exc}")
        except BaseException:
            # Pool shutdown uses SIGTERM to request stack unwinding. Preserve
            # the exception, but first remove a daemon-owned named compile
            # container that would otherwise outlive its Python worker.
            self._docker_kill(
                name,
                timeout=15 if cleanup_timeout is None else cleanup_timeout,
            )
            raise

    def _safe_run_binary(
        self, binary: str, in_container: bool, *, report_status: bool = False
    ):
        """Run a freshly-built UNTRUSTED candidate binary with the SAME fail-closed isolation as the
        standard execution path (the #14 trap + perturbation execute real candidate code and must not
        bypass it -- audit finding 5). Sandboxed when the binary is in-container OR container_mode is
        set; refuses to host-execute if Docker is absent in that case (returns None, NOT a host run);
        host only on a trusted (non-container) run. Returns (returncode, stdout, stderr), or None on a
        fail-closed refusal / infrastructure error (caller treats None as inconclusive). The hardened
        flags mirror `_execute_sandboxed` -- keep them in sync.
        """
        def failed(status: str):
            if report_status:
                return None, "", "", status
            return None

        container_name = None
        container_reaped = False
        if in_container or self.container_mode:
            docker = shutil.which("docker")
            if docker is None:
                # fail closed: never host-execute untrusted code off Docker
                return failed("infrastructure_error")
            container_name = "vrfg_" + os.urandom(6).hex()
            cmd = ([docker, "run", "--name", container_name, "--rm", "--pull=never"]
                   + self._docker_owner_args() + self._HARDENED_ISOLATION_FLAGS
                   + [f"--memory={self.exec_memory}", f"--cpus={self.exec_cpus}", "--pids-limit=128",
                      "-v", f"{binary}:/sbx/app:ro",
                      self.container_image,
                      "timeout", "-s", "KILL", str(self.exec_timeout), "/sbx/app"])
            run_timeout = self.docker_timeout
        else:
            cmd = ["/sbx/app"]
            run_timeout = self.exec_timeout + 3
        # start_new_session puts the child in its own process group so a timeout can os.killpg the WHOLE
        # group -- reaping a fork-orphan that plain subprocess (direct-child kill) would leave running
        # (audit 2026-06-09 LOW: the same reaping fix as _execute_on_host, applied to the shared guard the
        # #14 trap + perturbation run untrusted candidate code through on the host path). _communicate_capped
        # additionally bounds the bytes drained from this untrusted binary (audit LOW: a `for(;;) printf`
        # would otherwise OOM the host) -- oversized output -> None (inconclusive), same as a timeout.
        runtime_directory = None
        try:
            runtime_directory = tempfile.TemporaryDirectory(dir=self._scratch_root(), 
                prefix="cmodels-runtime-"
            )
            # Match the standard host oracle's candidate-visible environment
            # exactly.  A probe-only ASAN_OPTIONS/LSAN_OPTIONS override lets a
            # candidate recognize adequacy mutants and sabotage only those
            # runs.  Helper binaries are sanitizer-clean; genuine candidate
            # leaks already reject in the preceding standard execution.
            env = (
                None
                if (in_container or self.container_mode)
                else _scrubbed_exec_env()
            )
            proc = subprocess.Popen(
                                    cmd,
                                    executable=(
                                        None
                                        if (in_container or self.container_mode)
                                        else binary
                                    ),
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                    cwd=runtime_directory.name,
                                    start_new_session=True,
                                    env=env)
            stdout, stderr, timed_out, oversized = self._communicate_capped(proc, run_timeout)
            rc = proc.returncode
            if not timed_out and not oversized and rc is not None:
                container_reaped = True
        except (subprocess.SubprocessError, OSError):
            return failed("infrastructure_error")
        finally:
            if container_name is not None and not container_reaped:
                self._docker_kill(container_name, timeout=15)
            if runtime_directory is not None:
                runtime_directory.cleanup()
        if timed_out:
            return failed("infrastructure_timeout")
        if oversized:
            return failed("testbench_rejection")
        if (in_container or self.container_mode) and rc in (
            125, 126, 127, 137
        ):
            return failed(
                "infrastructure_timeout"
                if rc == 137
                else "infrastructure_error"
            )
        answer = (rc, stdout, stderr)
        if report_status:
            return answer + ("completed",)
        return answer

    def _compile_candidate_object_isolated(
        self,
        code: str,
        cc: str,
        in_container: bool,
        destination: str,
    ):
        """Compile candidate C with no predictable sibling inputs.

        Candidate source can branch at preprocessing time with
        ``__has_include``.  Every verdict-bearing lane must therefore compile
        it in the same clean shape: one predictable ``code.c`` and an opaque
        object name generated after the source exists.  Copy only the frozen
        object into the caller's trusted scaffold directory.
        """
        try:
            with tempfile.TemporaryDirectory(dir=self._scratch_root()) as candidate_dir:
                with open(
                    os.path.join(candidate_dir, "code.c"), "w"
                ) as handle:
                    handle.write(code)
                object_name = "." + os.urandom(12).hex() + ".o"
                response = self._gcc_run(
                    cc,
                    self._STD_COMPILE_FLAGS
                    + ["-c", "code.c", "-o", object_name],
                    in_container,
                    candidate_dir,
                )
                if response.returncode == 0:
                    shutil.copyfile(
                        os.path.join(candidate_dir, object_name), destination
                    )
                return response
        except OSError as exc:
            return subprocess.CompletedProcess(
                [cc],
                127,
                "",
                "Infrastructure Error: isolated candidate object copy failed: "
                + str(exc),
            )

    def _candidate_type_authority_violation(
        self,
        code: str,
        prototypes: str,
        cc: str,
        in_container: bool,
    ) -> Optional[tuple[str, str]]:
        """Bind custom types used behind a public ``void *`` interface."""
        pointer_functions = _external_void_pointer_functions(prototypes)
        if not pointer_functions:
            return None
        active = _compiler_preprocessed_code(code, self)
        if active is None:
            return (
                "infrastructure_error",
                "candidate type authority could not be preprocessed",
            )
        for function_name in pointer_functions:
            body = _function_definition_body(active, function_name)
            if body is None:
                return (
                    "compilation",
                    f"candidate type authority omitted {function_name}",
                )
            local_names = _type_names_in_declarations(body, block_scope=False)
            # A standalone function body starts at lexical depth zero, so its
            # local declarations are the requested surface in this view.
            local_names |= _type_names_in_declarations(body, block_scope=True)
            casts = _pointer_cast_type_names(body)
            if local_names & casts:
                return (
                    "compilation",
                    "block-private type reinterprets caller-owned storage",
                )

        cast_names = _pointer_cast_type_names(code) | set().union(*(
            _pointer_cast_type_names(
                _function_definition_body(active, name) or ""
            )
            for name in pointer_functions
        ))
        if cast_names & _macro_mutation_names(code):
            return (
                "compilation",
                "candidate macro supplies an unbound pointer type",
            )
        if re.search(
            r"(?mi)^[^\S\n]*(?:#|%:)[^\S\n]*include[^\r\n]*"
            r"(?:[\"']|<\s*(?:/|\.\.?/))",
            _directive_scan_view(code),
        ):
            return (
                "compilation",
                "candidate pointer type depends on an untrusted header",
            )
        if not cast_names:
            return None
        try:
            with tempfile.TemporaryDirectory(dir=self._scratch_root()) as directory:
                source_name = "." + os.urandom(12).hex() + ".c"
                with open(os.path.join(directory, source_name), "w") as handle:
                    handle.write(_TB_STD_INCLUDES_H + "\n" + active)
                response = self._gcc_run(
                    cc,
                    self._STD_COMPILE_FLAGS
                    + ["-fsyntax-only", source_name],
                    in_container,
                    directory,
                    timeout=15,
                )
        except (OSError, subprocess.SubprocessError):
            return (
                "infrastructure_error",
                "candidate type authority probe failed",
            )
        if response.returncode != 0:
            failure_kind = (
                "infrastructure_error"
                if _is_spawn_failure(response) or (
                    in_container
                    and _is_compile_infrastructure_failure(response)
                )
                else "compilation"
            )
            return (
                failure_kind,
                "candidate pointer type depends on unbound header facts",
            )
        return None

    def _global_symbol_metadata(
        self,
        object_names: tuple[str, ...],
        in_container: bool,
        tmpdir: str,
    ) -> Optional[Dict[str, Dict[str, tuple[str, str, str]]]]:
        """Read ELF Type/Bind/Ndx, with portable nm fallback off Linux."""
        use_readelf = in_container or sys.platform.startswith("linux")
        container_name = None
        if in_container and self._compile_exec_enabled:
            try:
                completed = self._exec_in_compile_container(
                    tmpdir, ["env", "LC_ALL=C", "LANG=C", "readelf", "--wide", "--syms", *object_names],
                    self.docker_timeout, None)
            except subprocess.TimeoutExpired:
                return None
            if completed is not None:
                if completed.returncode != 0:
                    return None
                return _parse_readelf_global_symbols(completed.stdout, object_names)
        if in_container:
            command, container_name = self._compile_container(
                tmpdir,
                [
                    "env", "LC_ALL=C", "LANG=C", "readelf",
                    "--wide", "--syms", *object_names,
                ],
            )
        elif use_readelf:
            readelf = shutil.which("readelf")
            if readelf is None:
                return None
            command = [readelf, "--wide", "--syms", *object_names]
        else:
            nm = shutil.which("nm")
            if nm is None:
                return None
            command = [nm, "-A", "-g", "-P", *object_names]
        try:
            completed = subprocess.run(
                command,
                capture_output=True,
                text=True,
                errors="replace",
                timeout=self.docker_timeout if in_container else 15,
                cwd=tmpdir,
                env={
                    **os.environ,
                    **self._REPRODUCIBLE_COMPILE_ENV,
                    "LC_ALL": "C",
                    "LANG": "C",
                },
            )
        except subprocess.TimeoutExpired:
            self._docker_kill(container_name)
            return None
        except OSError:
            self._docker_kill(container_name)
            return None
        except BaseException:
            self._docker_kill(container_name)
            raise
        self._reap_docker_start_failure(
            container_name, completed.returncode, timeout=15
        )
        if completed.returncode != 0:
            return None
        if use_readelf:
            return _parse_readelf_global_symbols(completed.stdout, object_names)
        return _parse_nm_global_symbols(completed.stdout, object_names)

    def _build_executable_isolated(self, code: str, testbench: str, cc: str, in_container: bool,
                                   tmpdir: str, result: Dict[str, Any]):
        """Compile `code` and `testbench` as SEPARATE translation units and link them, so the
        candidate's preprocessor state (e.g. `#define NDEBUG`, a function-like macro shadowing the
        target) CANNOT bleed into the trusted testbench. The testbench TU receives only code's
        function PROTOTYPES (extracted via `gcc -aux-info`), never its macros/bodies.

        Limitation (prototype injection): a testbench that references code's *types/structs/globals*
        — not just calls its functions — will fail to compile here. That is a deliberate, flagged
        residual (the common case is a testbench that calls the function under test and asserts).

        Returns the linked binary path, or None on failure (updates `result['layers']['compilation']`,
        `failure_kind`, `errors`)."""
        try:
            # 1) extract code's own function prototypes (definitions in code.c -> flag 'F').
            protos = self._code_prototypes(
                code, cc, in_container, tmpdir
            )
            if not isinstance(protos, str) or not protos.strip():
                # Aux/preprocess failures normally mean an unsafe interface,
                # but a compiler spawn/container fault must retain its
                # infrastructure classification for retry/re-harvest policy.
                diagnostic_compile = self._compile_candidate_object_isolated(
                    code,
                    cc,
                    in_container,
                    os.path.join(tmpdir, ".prototype-diagnostic.o"),
                )
                result["layers"]["compilation"] = False
                result["failure_kind"] = (
                    "infrastructure_error"
                    if _is_spawn_failure(diagnostic_compile) or (
                        in_container
                        and _is_compile_infrastructure_failure(
                            diagnostic_compile
                        )
                    )
                    else "compilation"
                )
                result["errors"].append(
                    "Compilation Error: candidate exposes no injection-safe "
                    "prototype-style function definitions. "
                    + (
                        diagnostic_compile.stderr
                        if result["failure_kind"] == "infrastructure_error"
                        else ""
                    )
                )
                return None
            prototype_reset = _prototype_macro_reset(protos) if protos else None
            candidate_name_order = [
                match.group(2)
                for line in protos.splitlines()
                if (match := _PROTO_SIG.match(line.strip())) is not None
            ]
            candidate_names = set(candidate_name_order)
            primary_candidate_name = candidate_name_order[-1]
            testbench_macro_mutations = set(
                _RESERVED_IMPLEMENTATION_MACRO_MUTATION_RE.findall(
                    _directive_scan_view(testbench)
                )
            )
            redirected_names = candidate_names & testbench_macro_mutations
            if redirected_names:
                result["layers"]["compilation"] = False
                result["failure_kind"] = "testbench_tampering"
                result["errors"].append(
                    "Verification Error: testbench defines or undefines "
                    "candidate function macro(s): "
                    + ", ".join(sorted(redirected_names))
                )
                return None
            completion_hazard = _untrusted_completion_control_hazard(testbench)
            if completion_hazard is not None:
                result["layers"]["compilation"] = False
                result["failure_kind"] = "testbench_tampering"
                result["errors"].append(
                    "Verification Error: testbench uses "
                    + completion_hazard
                    + "; trusted completion cannot be proven."
                )
                return None
            binding_check_name: Optional[str] = None
            assertion_source: Optional[str] = None
            wrapper_source: Optional[str] = None
            wrapper_check_name: Optional[str] = None
            binding_wrap_flags: list[str] = []
            assertion_observer_name = (
                "__cmodels_" + os.urandom(12).hex() + "_assert_observed"
            )
            assertion_failure_name = (
                "__cmodels_" + os.urandom(12).hex() + "_assert_failed"
            )
            user_start_name = (
                "__cmodels_" + os.urandom(12).hex() + "_user_start"
            )
            user_end_name = (
                "__cmodels_" + os.urandom(12).hex() + "_user_end"
            )
            # 2) HARNESS-OWNED MAIN (audit headline): the oracle -- not the candidate, not the testbench --
            # owns main. Rename the testbench's main -> __tb_run, and add a harness.c whose main runs
            # __tb_run and prints a per-run NONCE only on a clean (rc==0) completion. Success then means
            # `exit 0 AND nonce in stdout`, which proves the asserts RAN: a candidate that exit()s early
            # (or whose main hijacks execution) never reaches the nonce, and it can't print the nonce
            # itself (generated below, after its source exists; the policy can't learn a per-run value).
            transformed = _rename_tb_main(testbench)
            if transformed is None:
                result["layers"]["compilation"] = False
                result["failure_kind"] = "compilation"
                result["errors"].append("Harness Error: testbench has no int-returning main() to own "
                                        "(missing main, or main does not return int) -- fail-closed.")
                return None
            # CRITICAL (audit 2026-06-09): a testbench that #defines NDEBUG / redefines assert no-ops its
            # OWN asserts -> __tb_run returns 0 regardless -> a wrong impl is admitted. Separate-TU stops
            # CODE's macros but the testbench's own #define is IN tb.c. Reject it before building -- the
            # static screen is mandatory because a source #define overrides the -UNDEBUG below.
            if _disables_runtime_asserts(testbench):
                result["layers"]["compilation"] = False
                result["failure_kind"] = "testbench_tampering"
                result["errors"].append("Harness Error: testbench self-disables its asserts "
                                        "(#define NDEBUG or assert redefinition) -> oracle no-op; fail-closed.")
                return None
            # Binding-rung oracle integrity (audit 2026-06-09 CRITICAL): force-include an NDEBUG-immune
            # shadow assert.h onto the testbench TU so a smuggled `#define NDEBUG` (line-continuation /
            # digraph / undef-window) cannot no-op the asserts -- the compiler's include-resolution is the
            # real out-of-band oracle, not a source regex (which re-implements the preprocessor and leaks).
            # The appended __tb_canary (assert(0)) lets the harness verify asserts are live AT RUNTIME
            # (execution rung), closing a deliberate assert-redefinition the binding rung can't.
            # B5 struct-share: force-feed the CODE's own user type-defs to the testbench TU (compile-check-
            # backstopped via _checked_user_types; file is empty when none/unsafe -> a no-op include). The
            # gate owns type-sharing -- code.c is the single source of truth for its types; the teacher no
            # longer repeats defs in the bench (the old 61aaff9 directive is dropped).
            utypes = self._checked_user_types(code, cc, in_container)
            type_authority = self._candidate_type_authority_violation(
                code, protos, cc, in_container
            )
            if type_authority is not None:
                result["layers"]["compilation"] = False
                result["failure_kind"], message = type_authority
                result["errors"].append(
                    "Verification Error: " + message + "."
                )
                return None
            compatible_repetition: Optional[bool] = None
            def fail_compile(response, message: str = "Compilation Error"):
                result["layers"]["compilation"] = False
                result["failure_kind"] = (
                    "infrastructure_error"
                    if _is_spawn_failure(response) or (
                        in_container
                        and _is_compile_infrastructure_failure(response)
                    )
                    else "compilation"
                )
                result["errors"].append(f"{message}: {response.stderr}")

            # Freeze the untrusted candidate object in a clean directory before
            # any testbench, header shim, harness source, or completion nonce
            # exists.  The random object name is generated after the source;
            # ``__has_include`` can therefore observe only ``code.c`` at every
            # candidate compilation rung.
            r = self._compile_candidate_object_isolated(
                code, cc, in_container, os.path.join(tmpdir, "code.o")
            )
            if r.returncode != 0:
                fail_compile(r)
                return None

            # Compile the untrusted/co-generated testbench in its own exact
            # binding environment before the nonce or harness exists.  Only
            # the documented forced headers and compiler-owned prototype text
            # are visible.  Fallback rungs mutate this private directory, and
            # the successful source/header state is then preprocessed for an
            # authoritative primary-file ABI/binding scan.
            testbench_aux = ""
            with tempfile.TemporaryDirectory(dir=self._scratch_root()) as tb_dir:
                include_dir = os.path.join(tb_dir, "tbinc")
                os.makedirs(include_dir, exist_ok=True)
                with open(os.path.join(include_dir, "assert.h"), "w") as handle:
                    handle.write(
                        _shadow_assert_header(
                            assertion_observer_name,
                            assertion_failure_name,
                        )
                    )
                with open(os.path.join(include_dir, "stdinc.h"), "w") as handle:
                    handle.write(_TB_STD_INCLUDES_H)
                usertypes_path = os.path.join(include_dir, "usertypes.h")
                with open(usertypes_path, "w") as handle:
                    handle.write(utypes)
                canary = "\nvoid __tb_canary(void){ assert(0); }\n"
                marked_transformed = (
                    f"int {user_start_name};\n"
                    '#line 1 "tb.c"\n'
                    + transformed
                    + f"\nint {user_end_name};\n"
                )
                initial_source = protos + "\n" + marked_transformed + canary
                tb_path = os.path.join(tb_dir, "tb.c")
                with open(tb_path, "w") as handle:
                    handle.write(initial_source)
                extra = [
                    "-UNDEBUG", "-I", "tbinc",
                    "-include", "tbinc/stdinc.h",
                    "-include", "tbinc/usertypes.h",
                    "-include", "tbinc/assert.h",
                ]

                def compile_tb():
                    object_name = "." + os.urandom(12).hex() + ".o"
                    response = self._gcc_run(
                        cc,
                        self._STD_COMPILE_FLAGS
                        + extra
                        + ["-aux-info", "tb.aux", "-c", "tb.c", "-o", object_name],
                        in_container,
                        tb_dir,
                    )
                    return response, object_name

                r, tb_object_name = compile_tb()
                if r.returncode != 0 and utypes:
                    repeated_usertypes = self._checked_user_types(
                        testbench, cc, in_container
                    )
                    compatible_repetition = (
                        _shared_type_declarations_present(
                            utypes, repeated_usertypes
                        )
                    )
                if r.returncode != 0 and utypes and compatible_repetition:
                    # Rung 2: the testbench repeats exactly the checked types;
                    # drop injection, but retain compiler-owned prototypes.
                    with open(usertypes_path, "w") as handle:
                        handle.write("")
                    r, tb_object_name = compile_tb()
                if (
                    r.returncode != 0
                    and utypes
                    and compatible_repetition
                    and prototype_reset is not None
                ):
                    # Rung 3: append authoritative prototypes after the exact
                    # repeated definitions under a macro-neutralized boundary.
                    with open(tb_path, "w") as handle:
                        handle.write(
                            marked_transformed + "\n\n" + prototype_reset
                            + protos + canary
                        )
                    r, tb_object_name = compile_tb()
                if r.returncode != 0:
                    fail_compile(r)
                    return None
                aux_path = os.path.join(tb_dir, "tb.aux")
                if (
                    not os.path.isfile(aux_path)
                    or os.path.getsize(aux_path) > self._STDOUT_CAP_BYTES
                ):
                    result["layers"]["compilation"] = False
                    result["failure_kind"] = "infrastructure_error"
                    result["errors"].append(
                        "Compilation Error: compiler linkage metadata is missing."
                    )
                    return None
                with open(aux_path, "r", errors="replace") as handle:
                    testbench_aux = handle.read()
                shutil.copyfile(
                    os.path.join(tb_dir, tb_object_name),
                    os.path.join(tmpdir, "tb.o"),
                )
                try:
                    os.remove(os.path.join(tb_dir, tb_object_name))
                except OSError:
                    pass

                preprocessed_name = "." + os.urandom(12).hex() + ".i"
                preprocessed = self._gcc_run(
                    cc,
                    self._STD_COMPILE_FLAGS
                    + extra + ["-E", "tb.c", "-o", preprocessed_name],
                    in_container,
                    tb_dir,
                    timeout=15,
                )
                preprocessed_path = os.path.join(tb_dir, preprocessed_name)
                if (
                    preprocessed.returncode != 0
                    or not os.path.isfile(preprocessed_path)
                    or os.path.getsize(preprocessed_path)
                    > self._STDOUT_CAP_BYTES
                ):
                    fail_compile(preprocessed)
                    return None
                with open(
                    preprocessed_path, "r", errors="replace"
                ) as handle:
                    active_testbench = _primary_preprocessed_source(
                        handle.read(),
                        "tb.c",
                        {
                            tb_path,
                            "/proc/self/cwd/tb.c",
                            "/src/tb.c",
                        },
                    )
                abi_hazard = _cross_tu_abi_hazard_in_view(active_testbench)
                if abi_hazard is not None:
                    result["layers"]["compilation"] = False
                    result["failure_kind"] = "compilation"
                    result["errors"].append(
                        "Verification Error: compiler-active testbench uses "
                        + abi_hazard
                        + "; cross-translation-unit binding is not preserved."
                    )
                    return None
                oracle_control = _oracle_control_hazard_in_view(
                    active_testbench
                )
                if oracle_control is not None:
                    result["layers"]["compilation"] = False
                    result["failure_kind"] = "testbench_tampering"
                    result["errors"].append(
                        "Verification Error: compiler-active testbench uses "
                        + oracle_control
                        + " to alter verifier diagnostics."
                    )
                    return None
                completion_hazard = _untrusted_completion_control_hazard(
                    active_testbench
                )
                if completion_hazard is not None:
                    result["layers"]["compilation"] = False
                    result["failure_kind"] = "testbench_tampering"
                    result["errors"].append(
                        "Verification Error: compiler-active testbench uses "
                        + completion_hazard
                        + "; trusted completion cannot be proven."
                    )
                    return None
                user_start_at = active_testbench.find(user_start_name)
                user_end_at = active_testbench.find(
                    user_end_name, user_start_at + len(user_start_name)
                )
                if user_start_at < 0 or user_end_at < 0:
                    result["layers"]["compilation"] = False
                    result["failure_kind"] = "testbench_tampering"
                    result["errors"].append(
                        "Verification Error: compiler-owned testbench source "
                        "markers are missing."
                    )
                    return None
                user_start_at = active_testbench.find(";", user_start_at)
                if user_start_at < 0:
                    result["layers"]["compilation"] = False
                    result["failure_kind"] = "testbench_tampering"
                    result["errors"].append(
                        "Verification Error: compiler-owned testbench source "
                        "boundary is malformed."
                    )
                    return None
                active_user_testbench = active_testbench[
                    user_start_at + 1:user_end_at
                ]
                if _external_void_pointer_functions(protos):
                    active_candidate = _compiler_preprocessed_code(code, self)
                    if active_candidate is None:
                        result["layers"]["compilation"] = False
                        result["failure_kind"] = "infrastructure_error"
                        result["errors"].append(
                            "Verification Error: candidate type authority is "
                            "unavailable."
                        )
                        return None
                    type_shadow = _testbench_type_authority_violation(
                        active_candidate,
                        testbench,
                        active_user_testbench,
                        protos,
                    )
                    if type_shadow is not None:
                        result["layers"]["compilation"] = False
                        result["failure_kind"] = "compilation"
                        result["errors"].append(
                            "Harness Error: " + type_shadow + "; fail-closed."
                        )
                        return None
                assertion_body, canary_separator, _canary_body = (
                    active_testbench.rpartition("void __tb_canary")
                )
                if not canary_separator:
                    result["layers"]["compilation"] = False
                    result["failure_kind"] = "testbench_tampering"
                    result["errors"].append(
                        "Verification Error: assertion canary is missing from "
                        "the compiler-active testbench."
                    )
                    return None
                assertion_site_ids = [
                    int(value)
                    for value in re.findall(
                        r"\b"
                        + re.escape(assertion_observer_name)
                        + r"\s*\(\s*(\d+)\s*\)",
                        assertion_body,
                    )
                ]
                if (
                    len(assertion_site_ids) > 4096
                    or len(set(assertion_site_ids)) != len(assertion_site_ids)
                ):
                    result["layers"]["compilation"] = False
                    result["failure_kind"] = "testbench_tampering"
                    result["errors"].append(
                        "Verification Error: active assertion sites cannot be "
                        "bound uniquely to the trusted completion proof."
                    )
                    return None
                raw_direct = _called_in_executable(testbench) & candidate_names
                active_direct = (
                    _called_in_executable(active_user_testbench)
                    & candidate_names
                )
                if not raw_direct.issubset(active_direct):
                    result["layers"]["compilation"] = False
                    result["failure_kind"] = "testbench_tampering"
                    result["errors"].append(
                        "Verification Error: testbench preprocessing redirects "
                        "a direct candidate-function call."
                    )
                    return None
                pointer_targets, unresolved_pointer = (
                    _function_pointer_binding_analysis(active_user_testbench)
                )
                identifier_targets = (
                    _candidate_identifier_references(
                        testbench, candidate_names
                    )
                    | _candidate_identifier_references(
                        active_user_testbench, candidate_names
                    )
                )
                required_bindings = (
                    raw_direct
                    | active_direct
                    | pointer_targets
                    | identifier_targets
                ) & candidate_names
                if (
                    unresolved_pointer
                    or not required_bindings
                    or primary_candidate_name not in required_bindings
                ):
                    result["layers"]["compilation"] = False
                    result["failure_kind"] = "testbench_tampering"
                    result["errors"].append(
                        "Verification Error: candidate-function runtime "
                        "bindings are missing or unresolved; the compiler-"
                        "defined primary (last) function must be exercised."
                    )
                    return None
                binding_check_name = (
                    "__cmodels_" + os.urandom(12).hex() + "_bindings_seen"
                )
                tracker = _binding_tracker_source(
                    protos,
                    required_bindings,
                    binding_check_name,
                    assertion_observer_name,
                    assertion_failure_name,
                    assertion_site_ids,
                )
                if tracker is None:
                    result["layers"]["compilation"] = False
                    result["failure_kind"] = "compilation"
                    result["errors"].append(
                        "Verification Error: candidate-function runtime "
                        "bindings cannot be instrumented safely."
                    )
                    return None
                (
                    assertion_source,
                    wrapper_source,
                    wrapper_check_name,
                    binding_wrap_flags,
                ) = tracker

            # Only frozen untrusted objects remain.  Generate the secret and
            # trusted harness now, compile it, then remove every source/object
            # that could disclose the nonce before candidate execution.
            nonce = os.urandom(16).hex()
            binding_nonce = os.urandom(16).hex()
            if (
                assertion_source is None
                or wrapper_source is None
                or binding_check_name is None
                or wrapper_check_name is None
            ):
                result["layers"]["compilation"] = False
                result["failure_kind"] = "compilation"
                result["errors"].append(
                    "Verification Error: missing runtime binding proof."
                )
                return None
            assertion_path = os.path.join(tmpdir, "assertion_observer.c")
            with open(assertion_path, "w") as handle:
                handle.write(assertion_source)
            wrapper_path = os.path.join(tmpdir, "binding_wrappers.c")
            with open(wrapper_path, "w") as handle:
                handle.write(wrapper_source)
            binding_includes = self._trap_include_flags(
                tmpdir, code, cc, in_container
            )
            r = self._gcc_run(
                cc,
                self._STD_COMPILE_FLAGS
                + binding_includes
                + ["-c", "assertion_observer.c", "-o", "assertion_observer.o"],
                in_container,
                tmpdir,
            )
            try:
                os.remove(assertion_path)
            except OSError:
                pass
            if r.returncode != 0:
                fail_compile(r)
                return None
            r = self._gcc_run(
                cc,
                self._STD_COMPILE_FLAGS
                + binding_includes
                + ["-c", "binding_wrappers.c", "-o", "binding_wrappers.o"],
                in_container,
                tmpdir,
            )
            try:
                os.remove(wrapper_path)
            except OSError:
                pass
            if r.returncode != 0:
                fail_compile(r)
                return None
            harness_path = os.path.join(tmpdir, "harness.c")
            with open(harness_path, "w") as handle:
                handle.write(_harness_src(nonce, binding_check_name))
            r = self._gcc_run(
                cc,
                self._STD_COMPILE_FLAGS
                + ["-c", "harness.c", "-o", "harness.o"],
                in_container,
                tmpdir,
            )
            try:
                os.remove(harness_path)
            except OSError:
                pass
            if r.returncode != 0:
                fail_compile(r)
                return None
            symbol_objects = ("code.o", "tb.o", "harness.o")
            symbol_metadata = self._global_symbol_metadata(
                symbol_objects, in_container, tmpdir
            )
            if symbol_metadata is None:
                result["layers"]["compilation"] = False
                result["failure_kind"] = "infrastructure_error"
                result["errors"].append(
                    "Compilation Error: object linkage metadata is unavailable."
                )
                return None
            linkage_violation = _linkage_symbol_violation(
                symbol_metadata,
                candidate_names,
                _header_function_names(testbench_aux),
            )
            if linkage_violation is not None:
                result["layers"]["compilation"] = False
                result["failure_kind"] = "compilation"
                result["errors"].append(
                    "Linkage Symbol Error: " + linkage_violation
                )
                return None
            binding_harness_path = os.path.join(
                tmpdir, "binding_harness.c"
            )
            with open(binding_harness_path, "w") as handle:
                handle.write(_harness_src(binding_nonce, wrapper_check_name))
            r = self._gcc_run(
                cc,
                self._STD_COMPILE_FLAGS
                + ["-c", "binding_harness.c", "-o", "binding_harness.o"],
                in_container,
                tmpdir,
            )
            try:
                os.remove(binding_harness_path)
            except OSError:
                pass
            if r.returncode != 0:
                fail_compile(r)
                return None
            link_flags = self._STD_COMPILE_FLAGS + (self._SANITIZER_STATIC_LINK_FLAGS if in_container else [])
            r = self._gcc_run(
                cc,
                link_flags
                + [
                    "code.o", "tb.o", "assertion_observer.o", "harness.o"
                ]
                + ["-o", "solution"],
                in_container,
                tmpdir,
            )
            if r.returncode != 0:
                result["layers"]["compilation"] = False
                result["failure_kind"] = (
                    "infrastructure_error"
                    if _is_spawn_failure(r) or (
                        in_container and _is_compile_infrastructure_failure(r)
                    )
                    else "compilation"
                )
                result["errors"].append(f"Link Error: {r.stderr}")
                return None
            r = self._gcc_run(
                cc,
                link_flags
                + [
                    "code.o",
                    "tb.o",
                    "assertion_observer.o",
                    "binding_wrappers.o",
                    "binding_harness.o",
                ]
                + binding_wrap_flags
                + ["-o", "binding_solution"],
                in_container,
                tmpdir,
            )
            if r.returncode != 0:
                fail_compile(r, "Binding Proof Link Error")
                return None
            for object_name in (
                "code.o",
                "tb.o",
                "assertion_observer.o",
                "binding_wrappers.o",
                "harness.o",
                "binding_harness.o",
            ):
                try:
                    os.remove(os.path.join(tmpdir, object_name))
                except OSError:
                    pass
            try:
                os.remove(os.path.join(tmpdir, "solution.c"))
            except OSError:
                pass
        except subprocess.TimeoutExpired:
            result["failure_kind"] = "infrastructure_timeout"
            result["errors"].append("Compilation Error: gcc timed out (isolated build)")
            return None
        result["layers"]["compilation"] = True
        result["_completion_nonce"] = nonce            # the executor requires this in stdout for success
        result["_binding_proof_binary"] = os.path.join(
            tmpdir, "binding_solution"
        )
        result["_binding_completion_nonce"] = binding_nonce
        return os.path.join(tmpdir, "solution")

    def _code_prototypes(self, code: str, cc: str, in_container: bool, tmpdir: str):
        """Return definitions' prototypes through injection-safe aux metadata.

        GCC embeds logical filenames verbatim inside aux-info C comments, so
        parsing aux output from raw candidate source lets a hostile #line name
        forge an ``extern`` record. Preprocess once under exact oracle semantics,
        replace every compiler line-marker filename with a trusted physical-file
        label, then ask GCC for aux-info from that sanitized preprocessed TU.

        Every source-sensitive compiler pass runs in a fresh directory whose
        only predictable entry is ``code.c``.  Trusted testbench/harness files
        and compiler scratch names must never become ``__has_include`` inputs to
        a later candidate compile.  Scratch filenames are random and the cache
        is in memory for the same reason.
        """
        if _has_source_physical_line_marker(code):
            return None
        if _unsafe_implementation_macro_mutation(code) is not None:
            return None
        cache_key = (
            hashlib.sha256(code.encode("utf-8")).hexdigest(), cc, in_container
        )
        cached = self._code_prototypes_cache
        if cached is not None and cached[0] == cache_key:
            return cached[1]

        def finish(value: Optional[str]) -> Optional[str]:
            self._code_prototypes_cache = (cache_key, value)
            return value

        try:
            with tempfile.TemporaryDirectory(dir=self._scratch_root()) as isolated_dir:
                source_path = os.path.join(isolated_dir, "code.c")
                with open(source_path, "w") as handle:
                    handle.write(code)
                token = os.urandom(12).hex()
                preprocessed_name = "." + token + ".i"
                preprocessed = self._gcc_run(
                    cc,
                    self._STD_COMPILE_FLAGS
                    + ["-E", "code.c", "-o", preprocessed_name],
                    in_container,
                    isolated_dir,
                    timeout=15,
                )
                preprocessed_path = os.path.join(
                    isolated_dir, preprocessed_name
                )
                if (
                    preprocessed.returncode != 0
                    or not os.path.isfile(preprocessed_path)
                    or os.path.getsize(preprocessed_path)
                    > self._STDOUT_CAP_BYTES
                ):
                    return finish(None)
                with open(
                    preprocessed_path, "r", errors="replace"
                ) as handle:
                    raw_preprocessed = handle.read()
                primary_aliases = {
                    source_path,
                    "/proc/self/cwd/code.c",
                    "/src/code.c",
                }
                active_primary = _primary_preprocessed_source(
                    raw_preprocessed, "code.c", primary_aliases
                )
                if (
                    _cross_tu_abi_hazard_in_view(
                        active_primary, compiler_expanded_primary=True
                    )
                    is not None
                    or _oracle_control_hazard_in_view(active_primary) is not None
                    or _untrusted_completion_control_hazard(
                        active_primary, candidate_image=True
                    )
                    is not None
                ):
                    return finish(None)
                sanitized = _sanitize_preprocessed_line_markers(
                    raw_preprocessed, "code.c", primary_aliases
                )
                safe_name = "." + os.urandom(12).hex() + ".i"
                safe_path = os.path.join(isolated_dir, safe_name)
                with open(safe_path, "w") as handle:
                    handle.write(sanitized)
                aux_name = "." + os.urandom(12).hex() + ".aux"
                aux_path = os.path.join(isolated_dir, aux_name)
                aux = self._gcc_run(
                    cc,
                    self._STD_COMPILE_FLAGS
                    + [
                        "-aux-info",
                        aux_name,
                        "-fsyntax-only",
                        safe_name,
                    ],
                    in_container,
                    isolated_dir,
                    timeout=15,
                )
                if aux.returncode != 0 or not os.path.exists(aux_path):
                    return finish(None)
                with open(aux_path, "r", errors="replace") as handle:
                    prototypes = _extract_prototypes(handle.read())
                if prototypes is None:
                    return finish(None)
                prototype_lines = [
                    line.strip()
                    for line in prototypes.splitlines()
                    if line.strip()
                ]
                if (
                    not prototype_lines
                    or not prototypes.isascii()
                    or "$" in prototypes
                    or re.search(
                        r"\\(?:u[0-9A-Fa-f]{4}|U[0-9A-Fa-f]{8})",
                        prototypes,
                    )
                    or any(
                        _PROTO_SIG.fullmatch(line) is None
                        for line in prototype_lines
                    )
                ):
                    return finish(None)

                # An aux declaration preserves typedef spellings but not their
                # definitions.  Require every candidate-local typedef token in
                # the public interface to survive the exact checked injection
                # into the clean testbench shim.  This is name-independent and
                # covers libc's public and internal aliases alike.
                active_defs = _extract_code_type_defs(active_primary)
                active_type_identifiers = set(
                    re.findall(r"\b[A-Za-z_]\w*\b", active_defs)
                ) - _TYPEDEF_NON_ALIAS_WORDS
                interface_identifiers = _prototype_interface_type_identifiers(
                    prototypes
                )
                required_type_facts = (
                    active_type_identifiers & interface_identifiers
                )
                if required_type_facts:
                    shared_defs = self._checked_user_types(
                        code, cc, in_container
                    )
                    shared_declaration_tokens = [
                        _shared_type_comparison_tokens(declaration)
                        for declaration in _split_top_level_declarations(
                            shared_defs
                        )
                    ]
                    omitted_identifiers: set[str] = set()
                    for declaration in _split_top_level_declarations(
                        active_defs
                    ):
                        tokens = _shared_type_comparison_tokens(declaration)
                        try:
                            matched_at = shared_declaration_tokens.index(tokens)
                        except ValueError:
                            omitted_identifiers.update(
                                re.findall(r"\b[A-Za-z_]\w*\b", declaration)
                            )
                        else:
                            shared_declaration_tokens.pop(matched_at)
                    # A selected member/tag with the same spelling must not
                    # impersonate an omitted typedef that actually owns the
                    # public interface.  Reject any ambiguity conservatively;
                    # unrelated private omissions remain allowed.
                    if required_type_facts & omitted_identifiers:
                        return finish(None)
                    shared_identifiers = set(
                        re.findall(r"\b[A-Za-z_]\w*\b", shared_defs)
                    ) - _TYPEDEF_NON_ALIAS_WORDS
                    if not required_type_facts.issubset(shared_identifiers):
                        return finish(None)
                return finish(prototypes)
        except (OSError, subprocess.SubprocessError):
            return finish(None)

    def _trap_targets(self, code: str, testbench: str, cc: str, in_container: bool, tmpdir: str):
        """The functions the collapse-trap should wrap: DEFINED in `code`, CALLED by name in the
        `testbench`. Value-returning targets get independent collapse/constant
        mutants; void targets get an independent no-op mutant.
        Returns [(rettype, name, params, param_names), ...] parsed from gcc -aux-info, or [] / None."""
        protos = self._code_prototypes(code, cc, in_container, tmpdir)
        if protos is None:
            return None
        # called-set scoped to assert() bodies (sp iter_3 Phase 7, 2026-06-30, codex HIGH 1):
        # the prior whole-testbench scan counted prototype declarations as calls -- trap_attempts=K
        # was satisfiable by declared-but-uncalled helpers. Asserts-only matches what --wrap=name
        # actually intercepts at link time (cross-TU CALLS, not declarations). For well-formed
        # (C) samples that compose all K inline, called set is identical. For the existing
        # single-fn corpus, called set is also identical (single fn called in single assert).
        candidate_names = {
            match.group(2)
            for line in protos.splitlines()
            if (match := _PROTO_SIG.fullmatch(line.strip())) is not None
        }
        called = (
            _called_in_executable(testbench)
            | _candidate_identifier_references(testbench, candidate_names)
        )
        signatures: list[str] = []
        for line in protos.splitlines():
            match = _PROTO_SIG.fullmatch(line.strip())
            if match is not None:
                signatures.append(
                    f"{match.group(1).strip()} {match.group(2)}"
                    f"({match.group(3).strip()})"
                )
        active_testbench = _compiler_preprocessed_testbench(
            code, testbench, self, signatures
        )
        if active_testbench is None:
            return None
        active_called = _called_in_executable(active_testbench)
        pointer_targets, unresolved_pointer = _function_pointer_binding_analysis(
            active_testbench
        )
        if unresolved_pointer:
            return None
        called |= (
            active_called
            | pointer_targets
            | _candidate_identifier_references(
                active_testbench, candidate_names
            )
        )
        targets = []
        for line in protos.splitlines():
            m = _PROTO_SIG.match(line.strip())
            if not m:
                continue
            rettype, name, params = m.group(1).strip(), m.group(2), m.group(3).strip()
            if name in called:
                targets.append((rettype, name, params, _param_names(params)))
        return targets

    def _trap_include_flags(self, tmpdir: str, code: str, cc: str, in_container: bool):
        """Force-include the standard-header + user-type shims into the trap/perturbation PROTO-BEARING
        TUs (ttb.c, ttrap.c, pert.c) -- MIRRORS _build_executable_isolated's oracle build. gcc -aux-info
        spells a signature in library types (`extern uint32_t f(uint32_t)`) or user structs; those protos
        sit ABOVE the testbench's own includes, so without this shim the trap TU fails to compile ->
        _collapse_trap_passes / _function_output_varies go inconclusive -> a param-IGNORING constant on a
        stdint/size_t/struct signature is ADMITTED on rdo=True (sp F1 CRITICAL, 2026-07-01). NEVER injected
        into the CANDIDATE TU (always ``code.c``) -- generated code stays self-complete (include-hygiene).
        Writes tbinc/{stdinc.h,usertypes.h} into tmpdir and returns the flag list."""
        incdir = os.path.join(tmpdir, "tbinc")
        os.makedirs(incdir, exist_ok=True)
        with open(os.path.join(incdir, "stdinc.h"), "w") as f:
            f.write(_TB_STD_INCLUDES_H)
        with open(os.path.join(incdir, "usertypes.h"), "w") as f:
            f.write(self._checked_user_types(code, cc, in_container))
        return ["-I", "tbinc", "-include", "tbinc/stdinc.h", "-include", "tbinc/usertypes.h"]

    def _collapse_trap_passes(self, code: str, testbench: str, targets, cc: str,
                              in_container: bool, tmpdir: str):
        """Build the candidate-output collapse-trap and run it against the testbench. Each target fn f
        is `-Wl,--wrap=f`'d, so the testbench's calls to f return f's FIRST real output captured as a
        CONSTANT (`__wrap_f` calls `__real_f` once); f's own recursion/internal calls stay real
        (intra-object, untouched by --wrap). So if the trapped (constant-of-output) build still PASSES
        the testbench, the testbench pins only ONE output -- it can't tell the real fn from a constant.

        Returns True if the trap PASSES (single-point-weak), False if it FAILS
        (the testbench discriminates), an exact ``infrastructure_timeout`` or
        ``infrastructure_error`` when a verdict-bearing compile/run is
        unavailable, or None for a sample-specific unprobeable build.
        Precondition: separate-TU (so the testbench's call to f is an undefined
        symbol the linker can --wrap) -- guaranteed here. No -flto.

        Q1 safety (sp): mutual recursion (f->g->f) and a `&f` taken in the TESTBENCH are both fine --
        --wrap redirects only the testbench's cross-TU references; all intra-`code` calls stay real. The
        ONE theoretical bypass is `code` exposing `&f` via an intra-object helper that the testbench then
        calls through (the `&f` would resolve intra-object to the REAL f). It is NOT reachable in the
        threat model: the testbench is TEACHER-written and calls the signature directly, and the adversary
        controls `code`, not the testbench. Flagged here so a future testbench-generation change can't
        silently open it."""
        try:
            protos = self._code_prototypes(
                code, cc, in_container, tmpdir
            ) or ""
            r = self._compile_candidate_object_isolated(
                code, cc, in_container, os.path.join(tmpdir, "tcode.o")
            )
            if r.returncode != 0:
                return _probe_compile_infrastructure_kind(r, in_container)
            transformed_testbench = _rename_tb_main(testbench)
            if transformed_testbench is None:
                return None
            # Freeze the original testbench under the oracle basename ``tb.c``
            # and binding headers before any trap source exists.  Otherwise a
            # co-generated bench can distinguish the adequacy lane through
            # ``__has_include("ttrap.c")``, ``__FILE__``, or shadow-assert
            # macros and intentionally fail only the collapse build.
            with tempfile.TemporaryDirectory(dir=self._scratch_root()) as trap_tb_dir:
                trap_inc = self._trap_include_flags(
                    trap_tb_dir, code, cc, in_container
                )
                with open(
                    os.path.join(trap_tb_dir, "tbinc", "assert.h"), "w"
                ) as handle:
                    handle.write(_SHADOW_ASSERT_H)
                trap_inc += [
                    "-UNDEBUG", "-include", "tbinc/assert.h"
                ]
                with open(os.path.join(trap_tb_dir, "tb.c"), "w") as handle:
                    handle.write(
                        protos + "\n" + transformed_testbench
                        + "\nvoid __tb_canary(void){ assert(0); }\n"
                    )
                trap_tb_object = "." + os.urandom(12).hex() + ".o"
                r = self._gcc_run(
                    cc,
                    self._STD_COMPILE_FLAGS
                    + trap_inc + ["-c", "tb.c", "-o", trap_tb_object],
                    in_container,
                    trap_tb_dir,
                )
                if r.returncode != 0:
                    return _probe_compile_infrastructure_kind(r, in_container)
                shutil.copyfile(
                    os.path.join(trap_tb_dir, trap_tb_object),
                    os.path.join(tmpdir, "ttb.o"),
                )
            trap_src, wrap_flags = [], []
            for rettype, name, params, pnames in targets:
                args = ", ".join(pnames)
                if rettype == "void":
                    unused = " ".join(f"(void){value};" for value in pnames)
                    trap_src.append(
                        f"void __wrap_{name}({params})"
                        "{" + unused + " return;}\n"
                    )
                else:
                    trap_src.append(
                        f"extern {rettype} __real_{name}({params});\n"
                        f"{rettype} __wrap_{name}({params}) {{\n"
                        f"    static {rettype} __k; static int __s = 0;\n"
                        f"    if (!__s) {{ __s = 1; __k = __real_{name}({args}); }}\n"
                        f"    return __k;\n}}\n")
                wrap_flags += ["-Wl,--wrap=" + name]
            with open(os.path.join(tmpdir, "ttrap.c"), "w") as f:
                f.write("\n".join(trap_src))
            with open(os.path.join(tmpdir, "tmain.c"), "w") as handle:
                handle.write(
                    "extern int __tb_run(void);\n"
                    "int main(void){ return __tb_run(); }\n"
                )
            # Force the stdint/user-type shims onto the proto-bearing TUs (ttb.c = protos+testbench,
            # ttrap.c = library-typed __real_/__wrap_ decls) so a uint32_t/size_t/struct signature resolves
            # -- WITHOUT it the trap TU fails to compile and the collapse-trap silently goes inconclusive
            # (sp F1). code.c is the candidate: stays self-complete, never injected.
            inc = self._trap_include_flags(tmpdir, code, cc, in_container)
            r = self._gcc_run(
                cc,
                self._STD_COMPILE_FLAGS
                + inc + ["-c", "ttrap.c", "-o", "ttrap.o"],
                in_container,
                tmpdir,
            )
            if r.returncode != 0:
                return _probe_compile_infrastructure_kind(r, in_container)
            r = self._gcc_run(
                cc,
                self._STD_COMPILE_FLAGS
                + ["-c", "tmain.c", "-o", "tmain.o"],
                in_container,
                tmpdir,
            )
            if r.returncode != 0:
                return _probe_compile_infrastructure_kind(r, in_container)
            # Per-target necessary-condition mutants.  Mutating every function
            # together lets one well-tested decoy hide an unobserved wrong
            # target.  Here each bound target is replaced independently while
            # all other candidate functions remain real.  If any constant/no-op
            # replacement still passes, that target has no semantic influence
            # on the oracle and the sample must be rejected.
            mutation_constants = _testbench_constants(
                testbench, self.require_distinct_outputs
            )

            def run_target_mutant(wrapper_source: str, target_name: str):
                with open(os.path.join(tmpdir, "tmut.c"), "w") as handle:
                    handle.write(wrapper_source)
                response = self._gcc_run(
                    cc,
                    self._STD_COMPILE_FLAGS
                    + inc + ["-c", "tmut.c", "-o", "tmut.o"],
                    in_container,
                    tmpdir,
                )
                if response.returncode != 0:
                    return _probe_compile_infrastructure_kind(
                        response, in_container
                    )
                mutation_binary = "tmut_" + os.urandom(6).hex()
                response = self._gcc_run(
                    cc,
                    self._STD_COMPILE_FLAGS
                    + (
                        self._SANITIZER_STATIC_LINK_FLAGS
                        if in_container
                        else []
                    )
                    + [
                        "tcode.o", "ttb.o", "tmut.o", "tmain.o",
                        "-Wl,--wrap=" + target_name,
                        "-o", mutation_binary,
                    ],
                    in_container,
                    tmpdir,
                )
                if response.returncode != 0:
                    return _probe_compile_infrastructure_kind(
                        response, in_container
                    )
                mutation_result = self._safe_run_binary(
                    os.path.join(tmpdir, mutation_binary),
                    in_container,
                    report_status=True,
                )
                if mutation_result is None or len(mutation_result) != 4:
                    return "infrastructure_error"
                rc, out, err, run_status = mutation_result
                if run_status in _PROBE_INFRASTRUCTURE_FAILURE_KINDS:
                    return run_status
                if run_status != "completed":
                    return None
                if rc == 0:
                    return True
                diagnostic = (out or "") + "\n" + (err or "")
                if _is_runtime_infra_failure(diagnostic):
                    return "infrastructure_error"
                if _is_semantic_assert_failure(diagnostic) or rc in (
                    6, 7, 134, -6
                ):
                    return False
                # A completed mutant can fail for sample-specific reasons
                # (for example, a collapse trap reuses a freed pointer).  That
                # is inconclusive probe behavior, not unavailable machinery.
                return None

            for return_type, name, params, parameter_names in targets:
                parameter_parts = (
                    []
                    if params in ("", "void")
                    else _split_parameter_declarations(params)
                )
                if len(parameter_names) != len(parameter_parts):
                    return None
                unused = " ".join(
                    f"(void){parameter_name};"
                    for parameter_name in parameter_names
                )

                if return_type == "void":
                    no_op_passes = run_target_mutant(
                        f"void __wrap_{name}({params})"
                        "{" + unused + " return;}\n",
                        name,
                    )
                    if no_op_passes is None:
                        return None
                    if no_op_passes in _PROBE_INFRASTRUCTURE_FAILURE_KINDS:
                        return no_op_passes
                    if no_op_passes:
                        return "unobserved_target:" + name
                    continue

                # Derive a constant from this target's own first real output,
                # independently of every other target.  Literal-only mutants
                # miss predicates such as ``f(x) > 7`` when a constant 9
                # satisfies the bench; collapsing all targets together lets a
                # well-tested decoy mask that weakness.
                arguments = ", ".join(parameter_names)
                first_output_wrapper = (
                    f"extern {return_type} __real_{name}({params});\n"
                    f"{return_type} __wrap_{name}({params}){{"
                    f"static {return_type} value; static int seen;"
                    f"if(!seen){{seen=1;value=__real_{name}({arguments});}}"
                    "return value;}\n"
                )
                first_output_passes = run_target_mutant(
                    first_output_wrapper, name
                )
                if first_output_passes is None:
                    return None
                if first_output_passes in _PROBE_INFRASTRUCTURE_FAILURE_KINDS:
                    return first_output_passes
                if first_output_passes:
                    if not parameter_names:
                        # Nullary functions are contractually constant.
                        continue
                    if self.require_distinct_outputs:
                        return "unobserved_target:" + name
                    else:
                        varies = self._function_output_varies(
                            code,
                            (return_type, name, params, parameter_names),
                            cc,
                            in_container,
                            tmpdir,
                        )
                        varies = _validated_boolean_probe_status(varies)
                        if varies in _PROBE_INFRASTRUCTURE_FAILURE_KINDS:
                            return varies
                        if varies is False:
                            return "unobserved_target:" + name
                        if varies is None:
                            return None
                if _is_poisonable_return(return_type):
                    replacements = mutation_constants
                else:
                    continue
                replacement_passes = 0
                for replacement in replacements:
                    value = (
                        "0" if "*" in return_type else str(replacement)
                    )
                    body = unused + " return " + value + ";"
                    mutation_passes = run_target_mutant(
                        f"{return_type} __wrap_{name}({params})"
                        "{" + body + "}\n",
                        name,
                    )
                    if mutation_passes is None:
                        return None
                    if mutation_passes in _PROBE_INFRASTRUCTURE_FAILURE_KINDS:
                        return mutation_passes
                    if mutation_passes:
                        replacement_passes += 1
                if replacement_passes == len(replacements):
                    return "unobserved_target:" + name
                if replacement_passes:
                    if not parameter_names:
                        continue
                    if self.require_distinct_outputs:
                        return "unobserved_target:" + name
                    varies = self._function_output_varies(
                        code,
                        (return_type, name, params, parameter_names),
                        cc,
                        in_container,
                        tmpdir,
                    )
                    varies = _validated_boolean_probe_status(varies)
                    if varies in _PROBE_INFRASTRUCTURE_FAILURE_KINDS:
                        return varies
                    if varies is False:
                        return "unobserved_target:" + name
                    if varies is None:
                        return None
            link_flags = self._STD_COMPILE_FLAGS + (self._SANITIZER_STATIC_LINK_FLAGS if in_container else [])
            r = self._gcc_run(cc, link_flags + ["tcode.o", "ttb.o", "ttrap.o", "tmain.o"] + wrap_flags + ["-o", "tsol"],
                              in_container, tmpdir)
            if r.returncode != 0:
                return _probe_compile_infrastructure_kind(r, in_container)
            # Execute the trapped build (runs the candidate's REAL code via __real_*) through the
            # fail-closed sandbox guard -- it must NOT host-exec untrusted code off Docker (finding 5).
            # PASS (rc==0) means a constant-of-output satisfied the testbench.
            res = self._safe_run_binary(
                os.path.join(tmpdir, "tsol"),
                in_container,
                report_status=True,
            )
            if res is None or len(res) != 4:
                return "infrastructure_error"
            rc, out, err, run_status = res
            if run_status in _PROBE_INFRASTRUCTURE_FAILURE_KINDS:
                return run_status
            if run_status != "completed":
                return None
            if rc == 0:
                return True
            diagnostic = (out or "") + "\n" + (err or "")
            if _is_runtime_infra_failure(diagnostic):
                return "infrastructure_error"
            if _is_semantic_assert_failure(diagnostic) or rc in (6, 7, 134, -6):
                return False
            return None
        except subprocess.TimeoutExpired:
            return "infrastructure_timeout"
        except (subprocess.SubprocessError, OSError):
            return "infrastructure_error"

    def _function_output_varies(self, code: str, target, cc: str, in_container: bool, tmpdir: str):
        """Input-perturbation: does the candidate's REAL function vary its output across distinct
        in-range inputs? Returns True for observed variation, False for identical
        sampled outputs (not proof of parameter independence), an exact infrastructure kind when the
        verdict-bearing compile/run is unavailable, or None (inconclusive:
        non-integral signature or a semantic crash on the perturbed inputs,
        which must not be read as 'varies'). Restricted to integral return +
        all integral-scalar params so we can vary safely with small in-range
        ints."""
        rettype, name, params, pnames = target
        if not pnames or not _is_integral_scalar(rettype):
            return None
        ptypes = _param_type_strs(params)
        if len(ptypes) != len(pnames) or not all(_is_integral_scalar(t) for t in ptypes):
            return None
        # ARITY-SCALED perturbation (sp Q2): a fixed 3 points UNDERDETERMINES an n>=3-param function --
        # a correct linear fn can sit exactly on the null-space of 3 points in >=3-dim and read invariant
        # (false-reject). Use n+1 AFFINELY-INDEPENDENT points: a base point plus one point per parameter
        # that perturbs ONLY that parameter. Any non-constant affine fn (a parameter with a nonzero
        # coefficient) MUST then differ between the base and that parameter's perturbed point -> a
        # nonconstant affine function cannot read invariant, absent type conversion or overflow.
        # This guarantee does not extend to arbitrary C functions. Plus ONE joint point: the
        # single-param points are blind to PURE-INTERACTION usage (output changes only when >=2 params
        # move jointly, e.g. (a-2)(b-3), which vanishes along every single axis through the base), so the
        # joint point shrinks that residual to the common product/interaction case. (Bounded, NOT closed:
        # perturbation is irreducibly heuristic -- no finite point set catches every interaction fn; this
        # is a yield/bias bound, not a soundness one, since it only ever false-REJECTS a correct fn, never
        # false-admits a param-ignoring wrong one. The multi-point teacher test is the real soundness layer.)
        # Small in-range values keep it overflow-free (an overflow trips UBSan -> crash -> inconclusive).
        n = len(pnames)
        boolean_params = [re.search(r"\b_Bool\b", typestr) is not None for typestr in ptypes]
        # Every nonzero integer converts to _Bool true; +7 cannot perturb it.
        # Retain the old effective true baseline and toggle to representable false.
        base = [1 if is_bool else 2 + i for i, is_bool in enumerate(boolean_params)]
        alternate = [0 if is_bool else base[i] + 7 for i, is_bool in enumerate(boolean_params)]
        points = ([list(base)] + [base[:j] + [alternate[j]] + base[j + 1:] for j in range(n)]
                  + [alternate])
        # HIGH-2 (audit 2026-06-09): tag each printed RETURN with a per-run nonce so it can be isolated
        # from any printf the CANDIDATE body emits. The nonce lives only in this harness TU (pert.c); the
        # candidate's source (code.c) never sees it, so candidate noise can't forge a tagged line.
        pnonce = os.urandom(8).hex()
        calls = "\n".join(f'    printf("{pnonce} %lld\\n", (long long)({name}({", ".join(str(v) for v in pt)})));'
                          for pt in points)
        protos = self._code_prototypes(code, cc, in_container, tmpdir) or ""
        candidate_object = os.path.join(tmpdir, "pcode.o")
        try:
            r = self._compile_candidate_object_isolated(
                code, cc, in_container, candidate_object
            )
            if r.returncode != 0:
                return _probe_compile_infrastructure_kind(r, in_container)
            with open(os.path.join(tmpdir, "pert.c"), "w") as f:
                f.write(protos + "\n#include <stdio.h>\nint main(void){\n" + calls + "\n    return 0;\n}\n")
        except subprocess.TimeoutExpired:
            return "infrastructure_timeout"
        except (subprocess.SubprocessError, OSError):
            return "infrastructure_error"
        try:
            # pert.c carries the library-typed protos -> force the same shim so a uint32_t/size_t signature
            # compiles (else the perturbation can't run and the arity check goes inconclusive -> admit; sp F1).
            # code.c is the candidate: self-complete, never injected.
            inc = self._trap_include_flags(tmpdir, code, cc, in_container)
            r = self._gcc_run(
                cc,
                self._STD_COMPILE_FLAGS
                + inc + ["-c", "pert.c", "-o", "pert.o"],
                in_container,
                tmpdir,
            )
            if r.returncode != 0:
                return _probe_compile_infrastructure_kind(r, in_container)
            lf = self._STD_COMPILE_FLAGS + (self._SANITIZER_STATIC_LINK_FLAGS if in_container else [])
            r = self._gcc_run(cc, lf + ["pcode.o", "pert.o", "-o", "psol"], in_container, tmpdir)
            if r.returncode != 0:
                return _probe_compile_infrastructure_kind(r, in_container)
            # Through the fail-closed sandbox guard (finding 5): the perturbation runs real candidate code.
            res = self._safe_run_binary(
                os.path.join(tmpdir, "psol"),
                in_container,
                report_status=True,
            )
            if res is None or len(res) != 4:
                return "infrastructure_error"
            rc, out, _err, run_status = res
            if run_status in _PROBE_INFRASTRUCTURE_FAILURE_KINDS:
                return run_status
            if run_status != "completed":
                return None
            if rc != 0:                                  # crash on perturbed input -> inconclusive
                return None
            # Only nonce-tagged lines are harness-printed return values; candidate printf noise lacks the
            # tag and is dropped (HIGH-2). Comparing the RETURNS alone, a constant-return impl that also
            # prints can no longer read "param-using" off its own stdout noise.
            tag = pnonce + " "
            outs = [ln[len(tag):] for ln in out.splitlines() if ln.startswith(tag)]
            if len(outs) != len(points) or any(
                re.fullmatch(r"-?(?:0|[1-9][0-9]*)", value, flags=re.ASCII) is None
                for value in outs
            ):
                # A partial/malformed harness transcript cannot establish invariance.
                return "infrastructure_error"
            return len(set(outs)) > 1                    # distinct RETURNS -> the function uses its params
        except subprocess.TimeoutExpired:
            return "infrastructure_timeout"
        except (subprocess.SubprocessError, OSError):
            return "infrastructure_error"

    def _checked_user_types(self, code: str, cc: str, in_container: bool) -> str:
        """The struct-share COMPILE-CHECK BACKSTOP (B5): extract the code's user type-defs and test-compile
        them standalone against the same standard-header shim the testbench TU gets. Returns the defs only
        if they compile; '' otherwise -- UNDER-EMIT on any doubt (a yield-miss is recoverable; injecting
        garbage that breaks a passing tb.c is the only real regression). Catches what the parser can't see:
        a def referencing a type from an uncovered header (pthread_mutex_t, FILE), an X-macro that slipped
        the guards, a mis-parse. Scope is derived from GCC's active primary-file source so ISO digraphs,
        trigraphs, conditional groups, and macro-produced function braces cannot make a block-scope type
        look file-scoped. Parser mis-MISSES are NOT recoverable here (nothing emitted to check) -- those
        need parser fixes (sp's gatekeep, e.g. the attributed-struct case)."""
        cache_key = (hashlib.sha256(code.encode("utf-8")).hexdigest(), cc, in_container)
        cached = self._checked_user_types_cache
        if cached is not None and cached[0] == cache_key:
            return cached[1]

        def finish(value: str) -> str:
            # One reference assignment keeps key/value publication atomic when
            # callers share an engine across a ThreadPoolExecutor.  Separate
            # attributes can interleave and return another sample's ABI text.
            self._checked_user_types_cache = (cache_key, value)
            return value

        source_utypes = _extract_code_type_defs(code)
        if not source_utypes:
            return finish("")
        # Source-controlled compiler/implementation macros can change typedefs
        # materialized by an otherwise trusted standard header (for example,
        # redefining __SIZE_TYPE__ before <stddef.h>).  The destination shim is
        # compiled under the unmodified toolchain, so sharing such a type would
        # recreate the same identifier with a different ABI.  Reject this
        # context rather than trying to emulate header feature machinery.
        # Conservative raw-source screening includes inactive groups; that can
        # only lose yield.  Apply C translation phases in compiler order before
        # blanking comments/literals so split comment delimiters cannot conceal
        # a live directive.
        if _unsafe_implementation_macro_mutation(code) is not None:
            return finish("")
        active_code = _compiler_preprocessed_code(code, self)
        if active_code is None:
            return finish("")
        # GCC's structure-layout pragmas are ambient state, not declaration
        # tokens.  Injecting only the extracted declaration into another TU
        # would silently lose that state and create a cross-TU ABI mismatch.
        # This scan uses compiler-active primary source, so macro-expanded
        # _Pragma forms and conditional groups follow GCC rather than regex
        # guesses over inactive text.
        if re.search(
            r"(?mi)^[ \t]*#[ \t]*pragma[ \t]+"
            r"(?:pack|scalar_storage_order|ms_struct|"
            r"GCC[ \t]+(?:target|push_options|pop_options|reset_options|optimize))\b",
            active_code,
        ):
            return finish("")
        active_utypes = _extract_code_type_defs(active_code)
        if not active_utypes:
            return finish("")
        # GCC owns the active-file/scope decision, but the original spelling
        # owns the ABI text injected into separately compiled TUs.  Requiring
        # token-for-token parity preserves the existing fail-closed treatment
        # of macro-spelled layout attributes while rejecting declarations that
        # only looked file-scoped before macro expansion or conditional-group
        # elimination.  Comments and formatting are immaterial; literals and
        # punctuators remain part of the comparison.
        if _shared_type_comparison_tokens(
            source_utypes
        ) != _shared_type_comparison_tokens(active_utypes):
            return finish("")
        try:
            with tempfile.TemporaryDirectory(dir=self._scratch_root()) as td:
                def syntax_ok(filename: str, source: str) -> bool:
                    with open(os.path.join(td, filename), "w") as handle:
                        handle.write(source + "\n")
                    response = self._gcc_run(
                        cc,
                        ["-std=c11", "-fsyntax-only", filename],
                        in_container,
                        td,
                        timeout=15,
                    )
                    return response.returncode == 0

                def clean_faces_ok(types: str) -> bool:
                    return syntax_ok(
                        "uself.c",
                        _SHARED_TYPE_SCALAR_PRELUDE + "\n" + types,
                    ) and syntax_ok(
                        "ucheck.c", _TB_STD_INCLUDES_H + "\n" + types
                    )

                # Fast/common path: all extracted declarations are portable
                # to both the scalar-alias and testbench-header faces, and the
                # complete active source has no omitted-name collision.
                if clean_faces_ok(source_utypes) and syntax_ok(
                    "uactive.c",
                    _SHARED_TYPE_SCALAR_PRELUDE + "\n" + active_code,
                ):
                    return finish(source_utypes)

                # One private, unrelated declaration can legitimately depend
                # on an unshared header type (for example FILE) while a public
                # typedef in the function interface remains safe.  Retain the
                # maximal source-order subset that compiles in both clean
                # faces, then remove only omitted declarations from the active
                # collision check.  Dependencies declared earlier naturally
                # travel with later declarations; any ambiguity under-emits.
                source_declarations = _split_top_level_declarations(
                    source_utypes
                )
                active_declarations = _split_top_level_declarations(
                    active_utypes
                )
                if (
                    not source_declarations
                    or len(source_declarations) != len(active_declarations)
                ):
                    return finish("")
                selected_pairs: list[tuple[str, str]] = []
                omitted_active: list[str] = []
                for source_declaration, active_declaration in zip(
                    source_declarations, active_declarations
                ):
                    if _shared_type_comparison_tokens(
                        source_declaration
                    ) != _shared_type_comparison_tokens(active_declaration):
                        return finish("")
                    trial = "\n".join(
                        [item[0] for item in selected_pairs]
                        + [source_declaration]
                    )
                    if clean_faces_ok(trial):
                        selected_pairs.append(
                            (source_declaration, active_declaration)
                        )
                    else:
                        omitted_active.append(active_declaration)

                # A declaration that compiled alone can still depend on a
                # same-spelled type from an omitted declaration.  For example,
                # omitting `typedef unsigned char size_t` but sharing
                # `struct Api { size_t i; }` silently compiles the struct
                # against libc's size_t and changes its cross-TU ABI.  Close
                # dependencies transitively: once any declaration is omitted,
                # omit every selected declaration that mentions one of its
                # identifiers.  Member names make this intentionally
                # conservative; under-emission is safer than ABI invention.
                blocked_identifiers: set[str] = set()
                for declaration in omitted_active:
                    blocked_identifiers.update(
                        re.findall(r"\b[A-Za-z_]\w*\b", declaration)
                    )
                blocked_identifiers -= _TYPEDEF_NON_ALIAS_WORDS
                while blocked_identifiers and selected_pairs:
                    retained: list[tuple[str, str]] = []
                    newly_omitted: list[str] = []
                    for source_declaration, active_declaration in selected_pairs:
                        identifiers = set(
                            re.findall(
                                r"\b[A-Za-z_]\w*\b", source_declaration
                            )
                        ) - _TYPEDEF_NON_ALIAS_WORDS
                        if identifiers & blocked_identifiers:
                            omitted_active.append(active_declaration)
                            newly_omitted.append(active_declaration)
                        else:
                            retained.append(
                                (source_declaration, active_declaration)
                            )
                    selected_pairs = retained
                    if not newly_omitted:
                        break
                    for declaration in newly_omitted:
                        blocked_identifiers.update(
                            re.findall(r"\b[A-Za-z_]\w*\b", declaration)
                        )
                    blocked_identifiers -= _TYPEDEF_NON_ALIAS_WORDS

                if not selected_pairs:
                    return finish("")

                filtered_active = active_code
                for declaration in omitted_active:
                    offset = filtered_active.find(declaration)
                    if offset < 0:
                        return finish("")
                    replacement = "".join(
                        "\n" if char == "\n" else " "
                        for char in declaration
                    )
                    filtered_active = (
                        filtered_active[:offset]
                        + replacement
                        + filtered_active[offset + len(declaration):]
                    )
                selected_text = "\n".join(
                    item[0] for item in selected_pairs
                ) + "\n"
                if not syntax_ok(
                    "uactive.c",
                    _SHARED_TYPE_SCALAR_PRELUDE + "\n" + filtered_active,
                ):
                    return finish("")
                return finish(selected_text)
        except Exception:
            return finish("")

    def verify_testbench_discriminates_trap(self, code: str, testbench: str) -> Dict[str, Any]:
        """#14 candidate-output collapse-trap: a CANDIDATE-AWARE adequacy check that closes the
        literal-bar's non-literal residual (it derives the probe constant from the candidate's OWN
        output, not the testbench's literals). Replace each testbench-called function with a constant
        of its first real output (via -Wl,--wrap; recursion stays real); if that constant still passes
        the testbench, the testbench pins only one output. Then ARITY decides (sp): a nullary function
        follows the existing nullary exemption; a function WITH params may be rejected
        when finite perturbation finds identical sampled outputs. Correct nonlinear
        functions can satisfy that condition; it does not prove parameter independence.

        Returns {discriminates, conclusive, errors} and carries an exact
        ``failure_kind`` for infrastructure failures. ``discriminates=False``
        (caller may reject) describes bounded testbench adequacy evidence, not
        a proof that the candidate is wrong. Ordinary sample-specific inconclusive cases
        retain ``conclusive=False`` without an infrastructure label. Residual
        (bounded): a wrong-but-param-USING impl that hits the single tested
        point is input-sensitive and uncatchable candidate-side on one point --
        multi-point/source territory."""
        if not self._uses_real_oracle() or not testbench:
            return {"discriminates": True, "conclusive": False, "errors": []}
        mode, host_cc = self._verdict_toolchain()
        if mode == "none":
            return {"discriminates": True, "conclusive": False, "errors": []}
        in_container = (mode == "container")
        cc = "gcc" if in_container else host_cc
        with tempfile.TemporaryDirectory(dir=self._scratch_root()) as tmpdir:
            try:
                targets = self._trap_targets(
                    code, testbench, cc, in_container, tmpdir
                )
            except subprocess.TimeoutExpired as exc:
                return _probe_infrastructure_verdict(
                    [
                        (
                            "infrastructure_timeout",
                            "collapse-target discovery",
                            [str(exc)],
                        )
                    ]
                )
            except (subprocess.SubprocessError, OSError) as exc:
                return _probe_infrastructure_verdict(
                    [
                        (
                            "infrastructure_error",
                            "collapse-target discovery",
                            [str(exc)],
                        )
                    ]
                )
            if not targets:
                return {"discriminates": True, "conclusive": False, "errors": []}
            trap_passes = self._collapse_trap_passes(code, testbench, targets, cc, in_container, tmpdir)
            if trap_passes == "infra_error":
                # Compatibility for any out-of-tree override of the old
                # internal status spelling.  Production helpers return the
                # exact public failure kind.
                trap_passes = "infrastructure_error"
            if not (
                isinstance(trap_passes, str)
                and trap_passes.startswith("unobserved_target:")
                and trap_passes.split(":", 1)[1] in {target[1] for target in targets}
            ):
                trap_passes = _validated_boolean_probe_status(trap_passes)
            if trap_passes in _PROBE_INFRASTRUCTURE_FAILURE_KINDS:
                return _probe_infrastructure_verdict(
                    [(trap_passes, "collapse-trap probe", [])]
                )
            if isinstance(trap_passes, str) and trap_passes.startswith(
                "unobserved_target:"
            ):
                target_name = trap_passes.split(":", 1)[1]
                return {
                    "discriminates": False,
                    "conclusive": True,
                    "errors": [
                        f"Function '{target_name}' can be replaced independently "
                        "without failing the testbench; that target has no "
                        "semantic influence on the oracle."
                    ],
                }
            if trap_passes is None:
                return {"discriminates": True, "conclusive": False, "errors": []}
            if not trap_passes:
                return {"discriminates": True, "conclusive": True, "errors": []}   # multi-point: tb caught the constant
            # trap PASSED -> single-output-weak testbench. Arity verdict.
            param_targets = [t for t in targets if t[3]]
            if not param_targets:
                return {"discriminates": True, "conclusive": True, "errors": []}   # all nullary: constant is the contract
            # Order-independent verdict: a param-ignoring (varies=False) target must REJECT even when a
            # non-perturbable (varies=None) target sorts ahead of it -- so a None never short-circuits
            # past a later False. Any False -> reject; else any None -> inconclusive; else discriminates.
            saw_inconclusive = False
            for t in param_targets:
                varies = self._function_output_varies(code, t, cc, in_container, tmpdir)
                varies = _validated_boolean_probe_status(varies)
                if varies in _PROBE_INFRASTRUCTURE_FAILURE_KINDS:
                    return _probe_infrastructure_verdict(
                        [(varies, f"input-perturbation probe for {t[1]!r}", [])]
                    )
                if varies is False:
                    return {"discriminates": False, "conclusive": True,
                            "errors": [f"Function '{t[1]}' has identical outputs on the sampled inputs "
                                       "and a constant-of-output satisfies the testbench; discrimination "
                                       "is unproven. This does not establish parameter independence "
                                       "or incorrect code."]}
                if varies is None:
                    saw_inconclusive = True   # can't perturb THIS one; keep scanning for a decisive False
            if saw_inconclusive:
                return {"discriminates": True, "conclusive": False, "errors": []}   # no reject, but a target unperturbable
            return {"discriminates": True, "conclusive": True, "errors": []}   # all use their params; merely weak tb

    def verify_testbench_discriminates(self, code: str, testbench: str) -> Dict[str, Any]:
        """Mutation-adequacy with the DISTINCT-OUTPUT requirement.

        A testbench proves correctness only if NO constant implementation can satisfy it -- i.e. it
        pins the function at >=2 distinct (input -> expected-output) points, because a single
        returned constant cannot satisfy two different expected outputs. We probe a finite set of
        candidate constants: the testbench's own integer literals (its expected values) plus {0, 1}.
        If ANY constant impl PASSES the testbench, a wrong/constant impl is admitted -> NON-
        discriminating (this catches both the tautological ``f(x)==f(x)`` case and the
        single-point + matching-constant slip). If every candidate is rejected (and at least one was
        exercised), the testbench requires multiple distinct outputs -> adequate.

        Returns {discriminates, conclusive, errors}. Exact probe infrastructure
        failures additionally carry ``failure_kind`` and deny admission without
        being rewritten as semantic inadequacy. Other ``conclusive=False``
        results mean no real oracle, a non-int return, or no sample-valid stub.

        KNOWN RESIDUALS (flagged): a finite literal set can't see an expected value that is not a
        literal (e.g. ``assert(f(x)==g(7))``); and a function that is *genuinely* constant is a
        false-reject. A complete check (a first-output-collapse mutant) is recursion-incompatible.
        """
        # Requires the REAL oracle; a test mock (verify_c_code overridden, _REAL_ORACLE_OVERRIDE unset)
        # has stub verdicts that aren't real -> inconclusive. A real subclass can opt in (see LOW#2).
        if not self._uses_real_oracle():
            return {"discriminates": True, "conclusive": False, "errors": []}
        if not testbench:
            return {"discriminates": True, "conclusive": False, "errors": []}
        mode, host_cc = self._verdict_toolchain()
        if mode == "none":
            return {"discriminates": True, "conclusive": False, "errors": []}
        in_container = (mode == "container")
        cc = "gcc" if in_container else host_cc
        try:
            with tempfile.TemporaryDirectory(dir=self._scratch_root()) as tmpdir:
                protos = self._code_prototypes(
                    code, cc, in_container, tmpdir
                )
            # B5 struct-share, probe face: a user-typed signature's stub references the code's types, so the stub
            # TU needs the defs or it won't compile -> inconclusive -> floor-reject (the ssize_t two-face lesson).
            # Prepending the CHECKED defs makes each stub SELF-CARRYING: verify_c_code(stub, tb) re-extracts them
            # from the stub source, so the testbench TU of every stub run gets them injected too.
            utypes = self._checked_user_types(code, cc, in_container)
        except subprocess.TimeoutExpired as exc:
            return _probe_infrastructure_verdict(
                [
                    (
                        "infrastructure_timeout",
                        "constant-stub prototype discovery",
                        [str(exc)],
                    )
                ]
            )
        except (subprocess.SubprocessError, OSError) as exc:
            return _probe_infrastructure_verdict(
                [
                    (
                        "infrastructure_error",
                        "constant-stub prototype discovery",
                        [str(exc)],
                    )
                ]
            )
        stubs = _const_stubs(protos, _testbench_constants(testbench, self.require_distinct_outputs),
                             utypes=utypes) if protos else None
        if not stubs:
            # No constant-stub possible (every return is non-poisonable: void/aggregate). For a VOID target,
            # try the NO-OP EFFECT PROBE first (sp-pinned 2026-06-09, a monotonic part-B strengthening): a
            # void fn whose testbench REJECTS a do-nothing body is probeable via SIDE-EFFECTS -> adequate;
            # one whose testbench PASSES a do-nothing is inadequate (a no-op satisfies it). Aggregate-return
            # targets have no void to no-op -> stay unprobeable (below).
            noop = _noop_stubs(protos, utypes=utypes)
            if noop:
                v = _validated_probe_oracle_result(self.verify_c_code(noop, testbench))
                if v.get("failure_kind") == "testbench_rejection":
                    return {"discriminates": True, "conclusive": True, "errors": []}  # adequate-via-effects
                if v.get("success"):
                    return {"discriminates": False, "conclusive": True,
                            "errors": ["A no-op (do-nothing) implementation satisfies the testbench; it does "
                                       "not observe the function's effect and cannot prove correctness."]}
                infrastructure_kind = _probe_infrastructure_kind(v)
                if infrastructure_kind is not None:
                    return _probe_infrastructure_verdict(
                        [
                            (
                                infrastructure_kind,
                                "no-op probe",
                                list(v.get("errors", [])),
                            )
                        ]
                    )
                # else: no-op stub didn't compile/link (e.g. an aggregate helper the bench calls is undefined)
                # -> inconclusive -> fall through to unprobeable, fail-closed.
            # Inconclusive -- distinguish an UN-PROBEABLE TARGET (code compiled + defines functions, yet every
            # one has a non-poisonable return the const-stub, no-op probe, AND trap can't probe) from an INFRA
            # inconclusive (no protos: build error / nothing parsed). The former is a SAMPLE property the
            # adversarial path must fail closed on (audit 2026-06-09 CRITICAL part B -- a target the probes
            # can't reach was admitted on trust); the latter is not the sample's fault. `unprobeable_target`
            # lets admit_c_quad reject the former (when the trap is also inconclusive).
            return {"discriminates": True, "conclusive": False, "errors": [],
                    "unprobeable_target": bool(protos and protos.strip())}
        exercised = False
        infrastructure_failures: List[tuple[str, str, List[Any]]] = []
        for k, stub in stubs.items():
            v = _validated_probe_oracle_result(self.verify_c_code(stub, testbench))
            if v.get("success"):
                return {"discriminates": False, "conclusive": True,
                        "errors": [f"A constant implementation (return {k}) satisfies the testbench; "
                                   "it pins fewer than 2 distinct outputs and cannot prove correctness."]}
            infrastructure_kind = _probe_infrastructure_kind(v)
            if infrastructure_kind is not None:
                infrastructure_failures.append(
                    (
                        infrastructure_kind,
                        f"constant-stub probe return {k}",
                        list(v.get("errors", [])),
                    )
                )
                continue
            if v.get("failure_kind") == "testbench_rejection":
                exercised = True   # the testbench actually rejected this wrong constant
        if infrastructure_failures:
            return _probe_infrastructure_verdict(infrastructure_failures)
        if exercised:
            return {"discriminates": True, "conclusive": True, "errors": []}
        # Stubs existed (a poisonable return) but NONE compiled/exercised -- the const-stub probe could not
        # REACH this signature (e.g. _param_names can't name a fn-pointer / array parameter, so the stub
        # won't compile). We already passed the mock / no-oracle / no-testbench / no-protos early returns,
        # so this is a SAMPLE property (the gate genuinely cannot establish discrimination), NOT infra. Mark
        # it UN-PROBEABLE -> the S1 floor fail-closes it at rdo=False (and the adversarial path at rdo=True),
        # closing the fail-open that an unprobeable_target=None inconclusive let through (the fn-ptr weak-bench
        # hole, sp/agent spec-c). Yield for these signatures is recovered by fixing the per-signature probe
        # (_param_names), never by fail-opening the floor.
        return {"discriminates": True, "conclusive": False, "errors": [], "unprobeable_target": True}

    def verify_c_code(self, code: str, testbench: Optional[str] = None,
                      link: bool = True, fuzz: bool = False, fuzz_dev: bool = False) -> Dict[str, Any]:
        """
        Runs the full verification suite using GCC/Clang internal tools.

        Layers:
        0. Quick Compile (Early-Exit)
        1. GCC Static Analysis (-fanalyzer)
        2. Strict Compilation (-std=c11 -Werror -pedantic)
        3. Dynamic Sanitizers (ASan, UBSan)
        4. Runtime Execution Success (standard testbench)

        LOW-2 (c-strict): a success here means "compiles + clean" (and, on the link path,
        "the supplied testbench executed cleanly") -- it is NOT proof that the sample's
        BEHAVIOR matches its claimed spec. Producers wanting BEHAVIORAL verification
        (discrimination probes, F6 forced-edge overflow audit, spec-narrowing routing) must go
        through ``admit_c_quad``, not call this method directly.

        ``fuzz=True`` is INACTIVE scaffolding, NOT a live verification mode: it is the already-built
        VerificationEngine half (clang ``-fsanitize=fuzzer`` + the timed gauntlet) of the PLANNED track
        ``fuzz_gated_generation_20260604`` (Phase 3 -- transition from static testbenches to property-based
        libFuzzer targets; see docs/roadmap/tracks/fuzz_gated_generation_20260604/spec.md). It is NOT wired
        into any production path -- the teacher still emits static testbenches, so nothing calls it. To
        keep "not a live gate" true BY CONSTRUCTION (not just by this comment), ``fuzz=True`` RAISES unless
        the caller also passes ``fuzz_dev=True`` -- the explicit opt-in for developing that track. Do not
        read it as a current verification layer.
        """
        if fuzz and not fuzz_dev:
            raise RuntimeError(
                "verify_c_code(fuzz=True) is INACTIVE scaffolding for the PLANNED track "
                "fuzz_gated_generation_20260604 -- not a live verification mode and not wired into "
                "production. Pass fuzz_dev=True only when developing that track.")
        # Universal result shape with high-fidelity metadata.
        result = {
            "success": False,
            "failure_kind": None, # static_analysis | compilation | testbench_rejection | infrastructure_timeout | infrastructure_error
            "execution_attempted": False,
            "layers": {
                "static_analysis": False,
                "compilation": False,
                "execution": None if fuzz else False, # Exclude execution from fuzzing success check
                "fuzzing": False if fuzz else None
            },
            "errors": []
        }

        # Input validation: return consistent result shape even on malformed inputs.
        if not isinstance(code, str):
            result["errors"].append(f"Verification Error: 'code' must be a string, got {type(code).__name__}")
            return result
        
        if testbench is not None and not isinstance(testbench, str):
            testbench = json.dumps(testbench, indent=2)

        if _has_source_physical_line_marker(code):
            result["failure_kind"] = "compilation"
            result["errors"].append(
                "Verification Error: source-authored GCC physical line-marker "
                "flags are outside strict ISO C11 and may not spoof include provenance."
            )
            return result
        if testbench and _has_source_physical_line_marker(testbench):
            result["failure_kind"] = "testbench_tampering"
            result["errors"].append(
                "Verification Error: testbench source-authored GCC physical "
                "line-marker flags may not spoof include provenance."
            )
            return result

        # GCC aux-info supplies the declarations used by separately compiled
        # testbench/probe TUs, but it omits calling-convention and several type
        # ABI attributes.  A plain declaration can then intentionally call the
        # candidate under a different register/stack convention and make wrong
        # behavior satisfy the oracle.  Reject such contexts before any
        # cross-TU build; combined-TU fuzz scaffolding does not use this path.
        if testbench and not fuzz:
            for source_name, source in (("candidate", code), ("testbench", testbench)):
                abi_hazard = _cross_tu_abi_hazard(source, self)
                if abi_hazard is not None:
                    result["failure_kind"] = "compilation"
                    result["errors"].append(
                        "Verification Error: "
                        + source_name
                        + " uses "
                        + abi_hazard
                        + "; compiler aux prototypes cannot preserve that "
                        + "cross-translation-unit ABI."
                    )
                    return result

        if fuzz and not testbench:
            result["errors"].append("Fuzzing requires a testbench (the fuzz target).")
            return result

        with tempfile.TemporaryDirectory(dir=self._scratch_root()) as tmpdir:
            source_file = os.path.join(tmpdir, "solution.c")

            # Enforce the library-only contract: the solution must not define main()
            # if we are supplying a separate testbench.
            if not fuzz and testbench and _defines_main(code):
                result["errors"].append(
                    "Contract violation: 'code' defines main(); place main() and "
                    "assertions in 'testbench' and keep 'code' library-only."
                )
                return result

            # NOTE (L-2): for the STANDARD path this combined source is now used by NEITHER layer --
            # analysis runs on code.c (M-1 below) and execution on the isolated separate-TU build, both
            # of which neutralise NDEBUG bleed by SEPARATION, not by this `#undef`. The combined source +
            # its `#undef` remain LOAD-BEARING only on the FUZZ path (single-TU code+fuzz-target), so it
            # stays -- but it is no longer the mechanism protecting the standard assert testbench.
            with open(source_file, "w") as f:
                f.write(code)
                if testbench:
                    # Preprocessor isolation (FUZZ path): neutralise a `#define NDEBUG` in `code` that
                    # would otherwise disable assert() in the fuzz target. assert.h re-evaluates NDEBUG
                    # on include. (Standard path: superseded by separate-TU isolation; see L-2 note above.)
                    f.write("\n#undef NDEBUG\n")
                    f.write(testbench)

            # M-1: layers 0-1 (quick-compile + -fanalyzer) must certify the artifact that EXECUTES.
            # When a testbench is present the executable is built from SEPARATE TUs (code.c, tb.c),
            # so analyze the candidate's CODE ALONE -- not the combined source, whose macros could
            # bleed into the testbench and which is a DIFFERENT artifact than the one that runs
            # (-fanalyzer is path-static, so code-alone analysis is equivalent-or-stronger). The fuzz
            # path legitimately analyzes the combined fuzz TU; library/no-testbench paths have no bleed.
            analysis_directory: Optional[str] = None
            if testbench and not fuzz:
                analysis_directory = tempfile.mkdtemp(dir=self._scratch_root(), 
                    prefix="cmodels-candidate-analysis-"
                )
                analysis_file = os.path.join(analysis_directory, "code.c")
                with open(analysis_file, "w") as f:
                    f.write(code)
            else:
                analysis_file = source_file

            try:
                # Layer 0: Quick Compile (Early-Exit)
                if not self._run_quick_compile(analysis_file, result):
                    return result

                # Run static analysis for ALL verification paths. A static-analysis FAILURE
                # does not short-circuit: success still requires all layers (so a flagged
                # sample is never admitted), but we continue to compile+execute so the reward
                # function can distinguish a soft pass (compiles+runs but analyzer-flagged, the
                # documented +1.0 tier) from a true compile failure (-1.0). An infrastructure
                # error in static analysis (no toolchain) still fails closed and does not execute.
                self._run_static_analysis(analysis_file, result)
                if result["failure_kind"] == "infrastructure_error":
                    return result  # no analyzer toolchain: fail closed, do not execute
            finally:
                if analysis_directory is not None:
                    shutil.rmtree(analysis_directory, ignore_errors=True)

            if fuzz:
                # INACTIVE scaffolding for the PLANNED track fuzz_gated_generation_20260604 (Phase 3).
                # Unreachable in production -- guarded by fuzz_dev at the top of verify_c_code; preserved
                # (not deleted) because it is the spec'd engine-half of that track. Fuzzing Path (Clang).
                binary = os.path.join(tmpdir, "fuzz_target")
                comp_cmd = [
                    "clang", "-std=c11", "-g",
                    "-fsanitize=fuzzer,address,undefined",
                    # Ensure UBSan violations are process-terminating hard failures.
                    "-fno-sanitize-recover=undefined",
                ]
                name = None
                if self.container_mode:
                    docker = shutil.which("docker")
                    if docker is None:
                        # Fail CLOSED (audit LOW): with container_mode set, untrusted LLM C must NEVER be
                        # host-compiled when Docker is absent -- compilation is itself an attack surface (a
                        # `#include "/home/u/.ssh/id_rsa"` spills host bytes into clang stderr -> errors ->
                        # logs). The RUN already fails closed without docker; the COMPILE must too.
                        result["failure_kind"] = "infrastructure_error"
                        result["errors"].append(
                            "Sandbox Error: container_mode is enabled but 'docker' was not found; "
                            "refusing to compile untrusted code on the host (fuzz path).")
                        return result
                    # Build inside the SAME hardened verdict container as every other compile (uid 65534,
                    # all caps dropped, no-new-privileges, read-only rootfs, resource caps + a reapable
                    # --name) so the fuzz compile's isolation can't drift from the rest of the gate.
                    comp_cmd += [os.path.basename(source_file), "-o", "fuzz_target"]
                    comp_cmd, name = self._compile_container(tmpdir, comp_cmd)
                else:
                    comp_cmd += [source_file, "-o", binary]

                try:
                    c_res = subprocess.run(comp_cmd, capture_output=True, text=True, errors="replace", timeout=30, cwd=tmpdir)
                    self._reap_docker_start_failure(
                        name, c_res.returncode, timeout=15
                    )
                    result["layers"]["compilation"] = (c_res.returncode == 0)
                    if c_res.returncode != 0:
                        result["failure_kind"] = (
                            "infrastructure_error"
                            if self.container_mode and _is_compile_infrastructure_failure(c_res)
                            else "compilation"
                        )
                        result["errors"].append(f"Fuzzer Compilation Error: {c_res.stderr}")
                except subprocess.TimeoutExpired:
                    self._docker_kill(name)
                    result["failure_kind"] = "infrastructure_timeout"
                    result["errors"].append("Fuzzer Compilation Error: clang timed out")
                except OSError as exc:
                    self._docker_kill(name)
                    result["failure_kind"] = "infrastructure_error"
                    result["errors"].append(f"Fuzzer Compilation Error: compiler spawn failed: {exc}")
                
                if result["layers"]["compilation"]:
                    if self.container_mode:
                        self._execute_sandboxed(binary, result, fuzz=True)
                    else:
                        self._execute_on_host(binary, result, fuzz=True)
            else:
                # Standard Verification Path (real gcc on every platform).
                binary = os.path.join(tmpdir, "solution")
                mode, host_cc = self._verdict_toolchain()
                if mode == "none":
                    # No real gcc and no Docker: fail CLOSED rather than judge with Apple
                    # clang (whose -Werror/-pedantic diagnostics differ from gcc). compilation
                    # stays False, so success stays False.
                    result["failure_kind"] = "infrastructure_error"
                    result["errors"].append(
                        "Compilation unavailable: no real gcc and no Docker on PATH "
                        "(refusing to judge with Apple clang, whose diagnostics differ from gcc).")
                else:
                    in_container = (mode == "container")
                    # Toolchain is real gcc (host gcc, else the container's gcc), chosen by
                    # availability, NOT by host OS -- so the verdict is identical on macOS and
                    # Linux. When the compile runs in the container the binary is a Linux ELF,
                    # so it must also be EXECUTED in the sandbox (see the exec branch below).
                    cc = "gcc" if in_container else host_cc
                    if link and testbench:
                        # Preprocessor isolation: compile code and testbench as SEPARATE TUs and
                        # link, so the candidate's macros (NDEBUG, a function-like macro shadowing
                        # the target, ...) cannot bleed into the trusted testbench. This is the
                        # class fix; the #undef NDEBUG in the combined source only patched one case.
                        binary = self._build_executable_isolated(code, testbench, cc, in_container, tmpdir, result)
                    else:
                        # Library unit (no testbench) or analyze/compile-only (-c): a single TU is
                        # fine -- with no testbench there is no preprocessor-bleed surface.
                        comp_cmd = [cc] + list(self._STD_COMPILE_FLAGS)
                        name = None
                        if in_container:
                            comp_cmd += self._SANITIZER_STATIC_LINK_FLAGS
                            if link:
                                comp_cmd += [os.path.basename(source_file), "-o", "solution"]
                            else:
                                comp_cmd += ["-c", os.path.basename(source_file), "-o", "solution.o"]
                            comp_cmd, name = self._compile_container(tmpdir, comp_cmd)
                        else:
                            if link:
                                comp_cmd += [source_file, "-o", binary]
                            else:
                                comp_cmd += ["-c", source_file, "-o", os.path.join(tmpdir, "solution.o")]
                        try:
                            c_res = subprocess.run(comp_cmd, capture_output=True, text=True, errors="replace", timeout=30, cwd=tmpdir)
                            self._reap_docker_start_failure(
                                name, c_res.returncode, timeout=15
                            )
                            result["layers"]["compilation"] = (c_res.returncode == 0)
                            if c_res.returncode != 0:
                                result["failure_kind"] = (
                                    "infrastructure_error"
                                    if in_container and _is_compile_infrastructure_failure(c_res)
                                    else "compilation"
                                )
                                result["errors"].append(f"Compilation Error: {c_res.stderr}")
                        except subprocess.TimeoutExpired:
                            self._docker_kill(name)
                            result["failure_kind"] = "infrastructure_timeout"
                            result["errors"].append("Compilation Error: gcc compilation timed out")
                        except OSError as exc:
                            self._docker_kill(name)
                            result["failure_kind"] = "infrastructure_error"
                            result["errors"].append(f"Compilation Error: gcc spawn failed: {exc}")

                    if link and result["layers"]["compilation"]:
                        # Execution follows the COMPILE destination: an in-container (Linux ELF)
                        # build is always run sandboxed; a host build runs sandboxed only when
                        # container_mode is set. This keeps an in-container binary off an
                        # incompatible host and the verdict toolchain-consistent.
                        if in_container or self.container_mode:
                            self._execute_sandboxed(binary, result)
                        else:
                            self._execute_on_host(binary, result)

        # LOW-1 (c-strict): fail CLOSED if a REQUIRED gate for the chosen path was skipped
        # (left None). `success` is otherwise an all() over the non-None layers, so a future
        # refactor that dropped a required gate -- leaving its layer None -- would silently
        # EXCLUDE it from the AND rather than fail. Pin the required layers per path and treat
        # any missing one as failure. Behaviour is identical when every gate ran: required
        # layers are initialised non-None (False) for their path, so no false trips here.
        if fuzz:
            required_layers = ("static_analysis", "compilation", "fuzzing")
        elif link:
            required_layers = ("static_analysis", "compilation", "execution")
        else:
            required_layers = ("static_analysis", "compilation")
        missing_required = any(result["layers"].get(name) is None for name in required_layers)

        relevant_layers = [v for v in result["layers"].values() if v is not None]
        if missing_required:
            result["success"] = False
        else:
            result["success"] = all(relevant_layers) if (link or fuzz) else (result["layers"]["static_analysis"] and result["layers"]["compilation"])

        return result
