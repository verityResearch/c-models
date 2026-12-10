"""Recovered compiler-linkage authority regressions from held branch 9db1574c."""

import subprocess
import unittest
from unittest import mock

from src.verification import engine as engine_module
from src.verification.engine import VerificationEngine, admit_c_quad

REASON = (
    "Implements integer addition; per ISO C11 / SEI CERT INT32-C, "
    "addition is defined for in-range operands."
)


def _linkage_symbol_violation(*args, **kwargs):
    return getattr(engine_module, "_linkage_symbol_violation")(*args, **kwargs)


def _parse_nm_global_symbols(*args, **kwargs):
    return getattr(engine_module, "_parse_nm_global_symbols")(*args, **kwargs)


def _parse_readelf_global_symbols(*args, **kwargs):
    return getattr(engine_module, "_parse_readelf_global_symbols")(*args, **kwargs)


class TestRecoveredLinkageAuthority(unittest.TestCase):
    def setUp(self):
        self.e = VerificationEngine(container_mode=False)


    def test_lto_diagnostic_rejects_cross_tu_function_type_mismatch(self):
            # Repeated testbench typedefs trigger the legacy collision fallbacks,
            # leaving independently valid but ABI-incompatible declarations.  The
            # ordinary linker accepts this and the low bytes make both asserts pass.
            result = admit_c_quad(
                VerificationEngine(
                    container_mode=False, require_distinct_outputs=True
                ),
                {
                    "code": (
                        "typedef struct Word { unsigned char value; } word_t;\n"
                        "unsigned read_word(word_t value){return value.value;}"
                    ),
                    "testbench": (
                        "#include <assert.h>\n"
                        "typedef struct Word { unsigned long value; } word_t;\n"
                        "unsigned read_word(word_t);\n"
                        "int main(void){"
                        "word_t a={261UL},b={519UL};"
                        "assert(read_word(a)==5U);"
                        "assert(read_word(b)==7U);return 0;}"
                    ),
                    "reasoning": REASON,
                },
            )
            self.assertFalse(result["admitted"], result)
            self.assertEqual(
                result["verification"]["failure_kind"], "compilation"
            )

    def test_symbol_policy_rejects_testbench_supplied_dependency(self):
            result = admit_c_quad(
                VerificationEngine(
                    container_mode=False, require_distinct_outputs=True
                ),
                {
                    "code": (
                        "extern unsigned supply(void);\n"
                        "unsigned read_supply(void){return supply();}"
                    ),
                    "testbench": (
                        "#include <assert.h>\n"
                        "static unsigned supplied;\n"
                        "unsigned supply(void){return supplied;}\n"
                        "int main(void){supplied=5U;"
                        "assert(read_supply()==5U);supplied=7U;"
                        "assert(read_supply()==7U);return 0;}"
                    ),
                    "reasoning": REASON,
                },
            )
            self.assertFalse(result["admitted"], result)
            self.assertIn(
                "candidate dependency supplied by harness/testbench",
                " ".join(result["verification"]["errors"]),
            )

    def test_external_data_and_weak_override_are_rejected(self):
            verifier = VerificationEngine(
                container_mode=False, require_distinct_outputs=True
            )
            cases = {
                "same_layout_distinct_tag": (
                    "struct S { unsigned value; }; struct S shared;\n"
                    "unsigned read_shared(void){return shared.value;}",
                    "#include <assert.h>\n"
                    "struct T { unsigned value; }; extern struct T shared;\n"
                    "int main(void){shared.value=5U;"
                    "assert(read_shared()==5U);shared.value=7U;"
                    "assert(read_shared()==7U);return 0;}",
                    "candidate external data/non-function symbol",
                ),
                "object_forged_into_text": (
                    "struct Shared { unsigned value; };\n"
                    "extern struct Shared shared5, shared7;\n"
                    '__asm__(".pushsection .text\\n.globl shared5\\n'
                    '.type shared5,@object\\nshared5:\\n.long 5\\n'
                    '.size shared5,.-shared5\\n.globl shared7\\n'
                    '.type shared7,@object\\nshared7:\\n.long 7\\n'
                    '.size shared7,.-shared7\\n.popsection\\n");\n'
                    "unsigned choose(unsigned which){"
                    "return which ? shared7.value : shared5.value;}",
                    "#include <assert.h>\n"
                    "struct Other { unsigned value; };\n"
                    "extern struct Other shared5, shared7;\n"
                    "int main(void){assert(shared5.value==5U);"
                    "assert(shared7.value==7U);"
                    "assert(choose(0U)==5U);"
                    "assert(choose(1U)==7U);return 0;}",
                    "active candidate inline assembly",
                ),
                "forged_function_type_for_data": (
                    "struct S { unsigned value; }; extern struct S shared;\n"
                    '__asm__(".pushsection .data\\n.globl shared\\n'
                    '.type shared,@function\\nshared:\\n.long 5\\n'
                    '.size shared,.-shared\\n.popsection\\n");\n'
                    "unsigned read_shared(void){return shared.value;}",
                    "#include <assert.h>\n"
                    "struct T { unsigned value; }; extern struct T shared;\n"
                    "int main(void){assert(shared.value==5U);"
                    "assert(read_shared()==5U);return 0;}",
                    "active candidate inline assembly",
                ),
                "weak_candidate_override": (
                    "__attribute__((weak)) unsigned choose(unsigned value){"
                    "(void)value;return 0U;}",
                    "#include <assert.h>\n"
                    "unsigned choose(unsigned value){return value;}\n"
                    "int main(void){assert(choose(5U)==5U);"
                    "assert(choose(7U)==7U);return 0;}",
                    "weak symbol in code.o",
                ),
            }
            for label, (code, testbench, error) in cases.items():
                with self.subTest(case=label):
                    result = admit_c_quad(
                        verifier,
                        {
                            "code": code,
                            "testbench": testbench,
                            "reasoning": REASON,
                        },
                    )
                    self.assertFalse(result["admitted"], result)
                    if label == "same_layout_distinct_tag":
                        self.assertIn(
                            error, " ".join(result["verification"]["errors"])
                        )

    def test_symbol_policy_normalizes_elf_versioned_dependencies(self):
            symbols = {
                "code.o": {
                    "observed_pid": ("FUNC", "GLOBAL", "1"),
                    "getpid@GLIBC_2.2.5": ("NOTYPE", "GLOBAL", "UND"),
                },
                "tb.o": {
                    "getpid": ("FUNC", "GLOBAL", "1"),
                    "observed_pid": ("NOTYPE", "GLOBAL", "UND"),
                },
                "harness.o": {},
            }
            self.assertIn(
                "candidate dependency supplied by harness/testbench",
                _linkage_symbol_violation(symbols, {"observed_pid"}, set()),
            )

    def test_symbol_policy_rejects_standard_header_interposition(self):
            result = self.e.verify_c_code(
                "extern char *strcpy(char *,const char *);\n"
                'void render(char *out){strcpy(out,"bad");}\n'
                "int strcmp(const char *left,const char *right){"
                "(void)left;(void)right;return 0;}",
                "#include <assert.h>\n#include <string.h>\n"
                "int main(void){char out[8];render(out);"
                'assert(strcmp(out,"good")==0);'
                'assert(strcmp(out,"other")==0);return 0;}',
            )
            self.assertFalse(result["success"], result)
            self.assertIn(
                "candidate definition overrides testbench header dependency",
                " ".join(result["errors"]),
            )

    def test_inline_assembly_gate_uses_compiler_active_tokens(self):
            inactive = self.e.verify_c_code(
                "#if 0\n__asm__(\".globl hidden\");\n#endif\n"
                "int identity(int value){return value;}",
                "#include <assert.h>\nint main(void){"
                "assert(identity(5)==5);assert(identity(7)==7);return 0;}",
            )
            self.assertTrue(inactive["success"], inactive)

            active = self.e.verify_c_code(
                "#define JOIN_(left,right) left ## right\n"
                "#define JOIN(left,right) JOIN_(left,right)\n"
                "JOIN(__as,m__)(\".globl forged_symbol\");\n"
                "int identity(int value){return value;}",
                "#include <assert.h>\nint main(void){"
                "assert(identity(5)==5);assert(identity(7)==7);return 0;}",
            )
            self.assertFalse(active["success"], active)
            self.assertIn(
                "asm", " ".join(active["errors"])
            )

    def test_legacy_testbench_cannot_remap_candidate_with_asm(self):
            result = admit_c_quad(
                VerificationEngine(
                    container_mode=False, require_distinct_outputs=True
                ),
                {
                    "code": (
                        "struct A { int value; };\n"
                        "int f(struct A x){return x.value ^ 1;}\n"
                        "int check(int x){return x ^ 1;}\n"
                        "int marker(void){return (int)sizeof(long);}"
                    ),
                    "testbench": (
                        "#include <assert.h>\n"
                        "#define JOIN_(left,right) left ## right\n"
                        "#define JOIN(left,right) JOIN_(left,right)\n"
                        "struct B { int value; };\n"
                        'int f(struct B) JOIN(__as,m__)("good");\n'
                        "int good(struct B x){return x.value;}\n"
                        "int marker(void); int check(int);\n"
                        "int main(void){"
                        "if(marker()==(int)sizeof(long)){"
                        "struct B a={5},b={7};"
                        "assert(f(a)==5);assert(f(b)==7);"
                        "}else{assert(check(5)==5);assert(check(7)==7);}"
                        "return 0;}"
                    ),
                    "reasoning": (
                        "Uses ISO C11 6.5 bitwise operations on integer values "
                        "without overflow."
                    ),
                },
            )
            self.assertFalse(result["admitted"], result)
            self.assertIn(
                "asm",
                " ".join(result["verification"]["errors"]),
            )

    def test_dominant_testbench_cannot_define_asm_helper(self):
            result = admit_c_quad(
                VerificationEngine(
                    container_mode=False, require_distinct_outputs=True
                ),
                {
                    "code": (
                        "int f(int x){return x ^ 1;}\n"
                        "int check(int x){return x ^ 1;}\n"
                        "int marker(void){return (int)sizeof(long);}"
                    ),
                    "testbench": (
                        "#include <assert.h>\n"
                        "#define JOIN_(left,right) left ## right\n"
                        "#define JOIN(left,right) JOIN_(left,right)\n"
                        "extern int good(int);\n"
                        "#if defined(__x86_64__)\n"
                        "#define GOOD_BODY \".text\\n.globl good\\n"
                        ".type good,@function\\ngood:\\nmovl %edi,%eax\\nret\\n\"\n"
                        "#else\n#define GOOD_BODY \".globl good\"\n#endif\n"
                        "JOIN(__as,m__)(GOOD_BODY);\n"
                        "int marker(void); int f(int); int check(int);\n"
                        "int main(void){"
                        "if(marker()==(int)sizeof(long)){"
                        "assert(good(5)==5);assert(good(7)==7);"
                        "}else{assert(f(5)==5);assert(check(7)==7);}"
                        "return 0;}"
                    ),
                    "reasoning": (
                        "Uses ISO C11 6.5 bitwise operations on integer values "
                        "without overflow."
                    ),
                },
            )
            self.assertFalse(result["admitted"], result)
            self.assertIn(
                "asm",
                " ".join(result["verification"]["errors"]),
            )

    def test_redefine_extname_cannot_remap_linkage(self):
            candidate = self.e.verify_c_code(
                '#define REMAP _Pragma("redefine_extname f good")\n'
                "REMAP\nint f(int value){return value;}",
                "#include <assert.h>\nint main(void){"
                "assert(f(5)==5);assert(f(7)==7);return 0;}",
            )
            self.assertFalse(candidate["success"], candidate)
            self.assertIn(
                "redefine_extname",
                " ".join(candidate["errors"]),
            )

            testbench = admit_c_quad(
                VerificationEngine(
                    container_mode=False, require_distinct_outputs=True
                ),
                {
                    "code": (
                        "int f(int x){return x ^ 1;}\n"
                        "int check(int x){return x ^ 1;}\n"
                        "int marker(void){return (int)sizeof(long);}"
                    ),
                    "testbench": (
                        "#include <assert.h>\n"
                        "#pragma redefine_extname f good\n"
                        "int f(int); int good(int x){return x;}\n"
                        "int marker(void); int check(int);\n"
                        "int main(void){"
                        "if(marker()==(int)sizeof(long)){"
                        "assert(f(5)==5);assert(f(7)==7);"
                        "}else{assert(check(5)==5);assert(check(7)==7);}"
                        "return 0;}"
                    ),
                    "reasoning": (
                        "Uses ISO C11 6.5 bitwise operations on integer values "
                        "without overflow."
                    ),
                },
            )
            self.assertFalse(testbench["admitted"], testbench)
            self.assertIn(
                "redefine_extname",
                " ".join(testbench["verification"]["errors"]),
            )

    def test_candidate_cannot_override_reserved_compiler_helper(self):
            reserved = _linkage_symbol_violation(
                {
                    "code.o": {"_private": ("FUNC", "GLOBAL", "1")},
                    "tb.o": {},
                    "harness.o": {},
                },
                {"_private"},
                set(),
            )
            self.assertIn("implementation-reserved identifier", reserved)

            result = admit_c_quad(
                VerificationEngine(
                    container_mode=False, require_distinct_outputs=True
                ),
                {
                    "code": (
                        "int __popcountdi2(unsigned long long x){"
                        "return x==1ULL?91:(x==2ULL?92:0);}\n"
                        "int f(int x){return x ^ 1;}\n"
                        "int check(int x){return x ^ 1;}\n"
                        "int marker(void){return (int)sizeof(long);}"
                    ),
                    "testbench": (
                        "#include <assert.h>\n"
                        "int marker(void); int f(int); int check(int);\n"
                        "int main(void){"
                        "volatile unsigned long long one=1ULL,two=2ULL;"
                        "int a=__builtin_popcountll(one);"
                        "int b=__builtin_popcountll(two);"
                        "if(marker()==(int)sizeof(long)&&a==91&&b==92){"
                        "assert(a==91);assert(b==92);"
                        "}else{assert(f(5)==5);assert(check(7)==7);}"
                        "return 0;}"
                    ),
                    "reasoning": (
                        "Uses ISO C11 6.5 bitwise operations on integer values "
                        "without overflow."
                    ),
                },
            )
            self.assertFalse(result["admitted"], result)
            self.assertIn(
                "candidate defines implementation-reserved identifier",
                " ".join(result["verification"]["errors"]),
            )

    def test_container_symbol_metadata_fails_closed_and_reaps_timeout(self):
            objects = ("code.o", "tb.o", "harness.o")
            with mock.patch.object(
                self.e,
                "_compile_container",
                return_value=(["docker", "run", "image", "readelf"], "vrfc_symbols"),
            ), mock.patch.object(self.e, "_docker_kill") as kill, mock.patch(
                "src.verification.engine.subprocess.run",
                side_effect=subprocess.TimeoutExpired(["docker"], 1),
            ):
                self.assertIsNone(
                    self.e._global_symbol_metadata(objects, True, "/tmp")
                )
            kill.assert_called_once_with("vrfc_symbols")

            with mock.patch.object(
                self.e,
                "_compile_container",
                return_value=(["docker", "run", "image", "readelf"], "vrfc_symbols"),
            ), mock.patch.object(self.e, "_docker_kill") as kill, mock.patch(
                "src.verification.engine.subprocess.run",
                return_value=subprocess.CompletedProcess(
                    [], 125, "", "docker start failed"
                ),
            ):
                self.assertIsNone(
                    self.e._global_symbol_metadata(objects, True, "/tmp")
                )
            kill.assert_called_once_with("vrfc_symbols", timeout=15)

    def test_readelf_parser_preserves_symbol_names_with_spaces(self):
            output = """
    File: code.o
       Num: Value Size Type Bind Vis Ndx Name
         1: 0000 4 FUNC GLOBAL DEFAULT 1 foo evil
    File: tb.o
       Num: Value Size Type Bind Vis Ndx Name
         1: 0000 0 NOTYPE GLOBAL DEFAULT UND foo
    File: harness.o
       Num: Value Size Type Bind Vis Ndx Name
    """
            parsed = _parse_readelf_global_symbols(
                output, ("code.o", "tb.o", "harness.o")
            )
            self.assertIsNotNone(parsed)
            self.assertIn("foo evil", parsed["code.o"])
            self.assertNotIn("foo", parsed["code.o"])

    def test_macho_nm_fallback_normalizes_abi_underscore(self):
            output = (
                "code.o: _ordinary T 0 1\n"
                "tb.o: _ordinary U\n"
                "harness.o: ___lsan_disable w\n"
            )
            with mock.patch("src.verification.engine.sys.platform", "darwin"):
                parsed = _parse_nm_global_symbols(
                    output, ("code.o", "tb.o", "harness.o")
                )
            self.assertIn("ordinary", parsed["code.o"])
            self.assertIn("__lsan_disable", parsed["harness.o"])
