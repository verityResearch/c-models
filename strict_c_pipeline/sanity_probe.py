"""First-handshake sanity probe: the live Mellum teacher's testbenches through admit_c_quad.

Team-converged design (agent/sp): CERTIFIED-ONLY first batch -- the 4 hand-certified topics
(add/max3/factorial/gcd) x 3 testbenches = 12 calls. The CODE is a KNOWN-CORRECT reference impl
(mine, trusted) so the only teacher output executed is its TESTBENCH (statically screened below);
this isolates the GATE signal on real CoT-bearing teacher output with zero teacher-correctness
confound, and keeps host-exec to trusted code + screened arithmetic-assert testbenches.

Instrumentation (sp's 3 signals): per-sample try/except -> EXCEPTION bucket (fail-closed-not-crash;
should be 0 on known-good); failure_kind histogram for rejects; admit rate. Emits the rejected
testbenches' .content for sp's per-reject gatekeep (true-false-reject vs gate-correct-on-bad-sample).

Run from repo root:  STRICT_C_SANDBOX=off .venv/bin/python strict_c_pipeline/sanity_probe.py
"""
import asyncio
import os
import re
import sys
from collections import Counter

sys.path.insert(0, os.path.abspath("strict_c_pipeline"))
from src.generation.teacher import TeacherModel
from src.verification.engine import VerificationEngine, admit_c_quad

# Teacher = gpt-oss:20b (Owner's choice), ollama on the desktop. base_url/model are env-overridable so
# Mellum stays the proven fallback (TEACHER_URL=http://192.0.2.5:8080/v1 TEACHER_MODEL=/Users/user/...).
BASE_URL = os.getenv("TEACHER_URL", os.getenv("MELLUM_URL", "http://192.0.2.4:11434/v1"))
MODEL = os.getenv("TEACHER_MODEL", os.getenv("MELLUM_MODEL", "gpt-oss:20b"))
# Mellum-SAFE output cap (Owner's "python crash on spark"): a 12B MLX on the memory-tight Mac OOM-CRASHES
# allocating a 16k-token KV cache; sanity_probe targets Mellum by default, so cap at 4096 (testbench gen is
# short -- ample). gpt-oss on the RTX has the VRAM for more: override TEACHER_MAX_TOKENS=16384 for it.
# Asymmetry (teacher.py:67): too-low merely TRUNCATES (recoverable); too-high CRASHES the server -> default low.
MAX_TOKENS = int(os.getenv("TEACHER_MAX_TOKENS", "4096"))
SAMPLES_PER_TOPIC = 3
# Execution is GATED (sp's security ruling): generation is always safe (API calls only); admit_c_quad
# COMPILES+EXECUTES, so it runs ONLY with PROBE_EXEC=1, which must mean a real sandbox is present
# (Docker) OR sp has cleared all 12 benches (the inspected-stopgap). Default = generation-only.
EXEC = os.getenv("PROBE_EXEC") == "1"

# Known-correct reference impls (trusted; the ONLY code executed) + the call signature/instruction the
# teacher writes a testbench against. A substantive reasoning so the L-1 reasoning gate never confounds
# the testbench signal we are measuring.
# Each task carries an explicit INPUT-DOMAIN (agent's edge-audit meta): every ref has a domain the teacher
# can exit -> a latent category-(c) ref-disagreement or a UB-verdict. The domain pins it at the source
# (the spec-pin layer, made STANDARD per-task, not per-incident). The teacher should probe WITHIN domain.
TOPICS = [
    {"name": "add", "sig": "int add(int a, int b)",
     "instr": "Implement add(a,b) returning a+b; probe inputs where a+b fits in int (no overflow).",
     "domain": "|a+b| < 2**31 (int range; a+b is correct, overflow is the type's limit)",
     "code": "int add(int a, int b) { return a + b; }"},
    {"name": "max3", "sig": "int max3(int a, int b, int c)",
     "instr": "Return the maximum of three ints.",
     "domain": "all int (edge-audit: clean on ties / negatives / INT_MIN,INT_MAX)",
     "code": "int max3(int a, int b, int c){ int m = a > b ? a : b; return m > c ? m : c; }"},
    {"name": "factorial", "sig": "long factorial(int n)",
     "instr": "Return n! for 0 <= n <= 20 (0!=1; long holds at most 20!).",
     "domain": "0 <= n <= 20 (n<0 out-of-domain; n>20 overflows 64-bit long)",
     "code": "long factorial(int n){ long r = 1; for (int i = 2; i <= n; i++) r *= i; return r; }"},
    {"name": "gcd", "sig": "int gcd(int a, int b)",
     "instr": "Return the greatest common divisor of a and b (gcd is non-negative; gcd(|a|,|b|)).",
     "domain": "all int EXCEPT inputs whose gcd result = 2**31 (gcd(INT_MIN,INT_MIN), gcd(INT_MIN,0)): "
               "a RESULT-overflow bound like add's -- the result must fit in int. (edge_battery.py auto-found "
               "this; both hand-audits wrongly said 'all int'.)",
     # Two ref bugs the certified-12 + agent's edge-audit surfaced, both now fixed:
     #  (1) naive Euclidean returned -4 for gcd(-12,8) (C's a%b on negatives) -- non-canonical; and
     #  (2) the abs-fix `if(a<0)a=-a` is UB at INT_MIN (negation overflows). agent's unsigned-cast patch
     # (UBSan's own hint) completes the all-int domain without UB: |x| via -(unsigned)x, gcd in unsigned.
     "code": "int gcd(int a, int b){ unsigned ua = a<0?-(unsigned)a:(unsigned)a; "
             "unsigned ub = b<0?-(unsigned)b:(unsigned)b; "
             "while(ub){ unsigned t=ub; ub=ua%ub; ua=t; } return (int)ua; }"},
]
REASONING = ("Implements the function per its standard definition; the testbench pins behavior at several "
             "representative input points (including edge cases) so a constant impl cannot satisfy it. ISO C11.")

# Static safety screen: the executed binary is trusted ref code + this testbench, so the testbench must
# contain nothing beyond asserts/printf/main on the arithmetic function. Refuse to execute otherwise.
# Audit H2 (fable5 full-audit 2026-07-02): the old blocklist matched only exec[lv] — execve/execvp/
# execvpe/execveat/syscall/symlink/link/mkdir/creat/truncate/ftruncate all passed unscreened. Two
# hardenings: (1) whole exec* family + the missed syscall/fs tokens; (2) an include ALLOWLIST — an
# arithmetic-assert testbench needs nothing beyond the std headers below, so any other #include is a
# screen-drop regardless of what the blocklist knows about.
_DANGER = re.compile(r"\b(system|popen|exec[a-z]*|syscall|fork|vfork|clone|socket|connect|bind|"
                     r"fopen|freopen|open|openat|creat|remove|unlink|unlinkat|rename|renameat|"
                     r"symlink|link|mkdir|rmdir|truncate|ftruncate|"
                     r"getenv|putenv|setenv|unsetenv|abort|raise|signal|sigaction|kill|"
                     r"mmap|mprotect|dlopen|dlsym|ptrace|prctl|chmod|chown|chdir|mount|unshare)\s*\(")
_ASM = re.compile(r"\b(?:asm|__asm__)\b")
_ALLOWED_INCLUDES = {"assert.h", "stdio.h", "stdint.h", "stddef.h", "limits.h", "string.h",
                     "stdlib.h", "stdbool.h", "inttypes.h", "math.h"}
_INCLUDE_RE = re.compile(r'^\s*#\s*include\s*[<"]([^>"]+)[>"]', re.MULTILINE)


def _screen_testbench(tb: str):
    """Return (matched_token or None). Blocklist hit OR non-allowlisted include -> drop."""
    m = _DANGER.search(tb)
    if m:
        return m.group(0)
    m = _ASM.search(tb)
    if m:
        return m.group(0)
    for inc in _INCLUDE_RE.findall(tb):
        if inc.strip() not in _ALLOWED_INCLUDES:
            return f"#include <{inc}>"
    return None


async def main():
    teacher = TeacherModel(api_key="local", model_name=MODEL, base_url=BASE_URL, max_tokens=MAX_TOKENS)
    print(f"TEACHER: {MODEL} @ {BASE_URL}  max_tokens={MAX_TOKENS} (Mellum-safe; raise TEACHER_MAX_TOKENS for gpt-oss)")
    print(f"MODE: {'EXEC (admit_c_quad compiles+runs in the sandbox)' if EXEC else 'GENERATION-ONLY (no exec)'}")
    print("SCREEN checks (sp note 2 + audit H2): refuses to EXECUTE a bench containing any non-arithmetic "
          "call (full exec* family, syscall, fork/clone, socket, fs ops, env, signals, mmap/dlopen/ptrace, "
          "...) OR any #include outside the arithmetic-assert allowlist (assert/stdio/stdint/stddef/limits/"
          "string/stdlib/stdbool/inttypes/math) -- or is empty. For the certified-12 it "
          "should pass all 12; a drop is reported with the matched token.\n")

    # Per-sample yield trace (sp): gen-status (ok / LINK_FAIL -- a .202 teacher hiccup, NOT a gate signal)
    # -> screen (pass/drop+why) -> gate (admitted / rejected:<failure_kind> / EXCEPTION). LINK_FAIL and
    # screen-drop are bucketed SEPARATELY from gate rejects so a windowed-link timeout never dirties the
    # false-reject baseline.
    recs = []
    for topic in TOPICS:
        for i in range(SAMPLES_PER_TOPIC):
            rec = {"tag": f"{topic['name']}#{i}", "topic": topic["name"], "gen": None,
                   "screen": None, "screen_why": "", "gate": "n/a", "fk": None, "tb": ""}
            try:
                tb = await teacher.generate_testbench(topic["name"], topic["instr"], topic["sig"], variant=i % 2)
            except Exception as e:
                rec["gen"] = f"LINK_FAIL:{type(e).__name__}"   # teacher/link failure -> NOT a gate signal
                recs.append(rec); print(f"  {rec['tag']}: gen={rec['gen']}"); continue
            if not tb or not tb.strip():
                rec["gen"] = "EMPTY"; recs.append(rec); print(f"  {rec['tag']}: gen=EMPTY"); continue
            rec["gen"], rec["tb"] = "ok", tb
            hit = _screen_testbench(tb)
            rec["screen"], rec["screen_why"] = ("drop", hit) if hit else ("pass", "")
            recs.append(rec)
            print(f"  {rec['tag']}: gen=ok screen={rec['screen']}{(' ('+rec['screen_why']+')') if hit else ''}")

    if EXEC:
        verifier = VerificationEngine()   # default: container_mode fail-closed unless a real sandbox is present
        for topic in TOPICS:
            for rec in [r for r in recs if r["topic"] == topic["name"]]:
                if rec["gen"] != "ok" or rec["screen"] != "pass":
                    continue   # gen-fail / screen-drop -> not gated (already bucketed)
                try:
                    res = admit_c_quad(verifier, {"code": topic["code"], "testbench": rec["tb"], "reasoning": REASONING})
                    if res["admitted"]:
                        rec["gate"] = "ADMITTED"
                    else:
                        rec["fk"] = (res.get("verification") or {}).get("failure_kind") or "unknown"
                        rec["gate"] = f"rejected:{rec['fk']}"
                except Exception as e:
                    rec["gate"] = f"EXCEPTION:{type(e).__name__}"

    # ---- yield trace + histogram (sp's confound-free baseline) ----
    print("\n===== PER-SAMPLE YIELD TRACE (gen -> screen -> gate) =====")
    for r in recs:
        print(f"  {r['tag']:14s} gen={r['gen']:18s} screen={str(r['screen']):5s} gate={r['gate']}")
    buckets = Counter()
    for r in recs:
        if r["gen"] != "ok": buckets[f"gen:{r['gen'].split(':')[0]}"] += 1
        elif r["screen"] != "pass": buckets["screen_drop"] += 1
        elif EXEC: buckets[r["gate"] if r["gate"] == "ADMITTED" else (f"rejected:{r['fk']}" if r["fk"] else r["gate"])] += 1
    print("\n===== HISTOGRAM (n=%d, EXEC=%s) =====" % (len(recs), EXEC))
    for k in sorted(buckets):
        print(f"  {k:28s} {buckets[k]}")
    if EXEC:
        gated = [r for r in recs if r["gen"] == "ok" and r["screen"] == "pass"]
        admitted = sum(1 for r in gated if r["gate"] == "ADMITTED")
        print(f"\n  admit-rate (of {len(gated)} GATED, excl. link-fail/screen-drop): "
              f"{admitted}/{len(gated)} = {admitted/max(len(gated),1):.0%}")
        print(f"  EXCEPTION bucket (should be 0 on known-good): {sum(1 for r in recs if str(r['gate']).startswith('EXCEPTION'))}")

    print("\n===== ALL GENERATED BENCHES (.content -- sp reads for quality) =====")
    for r in recs:
        print(f"\n--- {r['tag']}  [gen={r['gen']} screen={r['screen']} gate={r['gate']}] ---\n{(r['tb'] or '<none>').strip()}")


if __name__ == "__main__":
    asyncio.run(main())
