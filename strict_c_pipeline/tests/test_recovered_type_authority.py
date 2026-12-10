"""Recovered compiler-type authority regressions from held branch 27bde15c."""

import os
import tempfile
import unittest
from unittest import mock

from src.verification.engine import VerificationEngine, admit_c_quad

REASON = (
    "Implements integer addition; per ISO C11 / SEI CERT INT32-C, "
    "addition is defined for in-range operands."
)


class TestRecoveredTypeAuthority(unittest.TestCase):
    def setUp(self):
        self.e = VerificationEngine(container_mode=False)


    def test_inline_tagged_objects_respect_scope_authority(self):
            cases = [
                (
                    "global_struct",
                    "struct GlobalAcc { long bias; } global_acc;\n"
                    "long fold_global(int seed){ global_acc.bias = 1; "
                    "return (long)(seed % 10) + global_acc.bias; }",
                    "long fold_global(int seed);\n"
                    "int main(void){ assert(fold_global(3) == 4L); "
                    "assert(fold_global(7) == 8L); return 0; }",
                ),
                (
                    "local_struct",
                    "long fold_local(int seed){ "
                    "struct LocalAcc { long sum; long high; } acc; "
                    "acc.sum = (long)(seed % 10); acc.high = 1; "
                    "return acc.sum + acc.high; }",
                    "long fold_local(int seed);\n"
                    "int main(void){ assert(fold_local(3) == 4L); "
                    "assert(fold_local(7) == 8L); return 0; }",
                ),
                (
                    "enum_union",
                    "enum Mode { MODE_LOW, MODE_HIGH } mode;\n"
                    "union Cell { long signed_value; unsigned long bits; } cell;\n"
                    "long fold_tags(int seed){ cell.signed_value = (long)(seed % 10); "
                    "mode = (seed & 1) ? MODE_HIGH : MODE_LOW; "
                    "return cell.signed_value + (long)mode; }",
                    "long fold_tags(int seed);\n"
                    "int main(void){ assert(fold_tags(3) == 4L); "
                    "assert(fold_tags(8) == 8L); return 0; }",
                ),
            ]
            reasoning = (
                "ISO C11 remainder bounds each seed modulo 10; every struct, enum, "
                "and union object is assigned before use, and adding at most one "
                "cannot overflow long, so the asserted results follow."
            )
            for name, code, body in cases:
                testbench = "#include <assert.h>\n" + body
                with self.subTest(case=name):
                    res = admit_c_quad(
                        self.e,
                        {
                            "code": code,
                            "testbench": testbench,
                            "reasoning": reasoning,
                        },
                    )
                    # Later mainline work proved that a purely local tagged
                    # object does not cross the separately compiled ABI.  The
                    # held branch's blanket rejection was therefore
                    # superseded; only an actual caller-owned type channel is
                    # fail-closed below.
                    self.assertTrue(res["admitted"], res)

    def test_attribute_alias_cannot_hide_type_surface_behind_void_pointer(self):
            verifier = VerificationEngine(
                container_mode=False, require_distinct_outputs=True
            )
            code = (
                "struct __attribute((packed)) Repeat { "
                "unsigned char pad; unsigned int value; };\n"
                "unsigned int read_repeat(const void *pointer){ "
                "return ((const struct Repeat *)pointer)->pad; }"
            )
            testbench = (
                "#include <assert.h>\n"
                "struct Repeat { unsigned int value; };\n"
                "unsigned int read_repeat(const void *);\n"
                "int main(void){ struct Repeat a={5U}, b={7U}; "
                "assert(read_repeat(&a)==5U); assert(read_repeat(&b)==7U); "
                "return 0; }"
            )
            result = admit_c_quad(
                verifier,
                {"code": code, "testbench": testbench, "reasoning": REASON},
            )
            self.assertFalse(result["admitted"], result)
            self.assertEqual(result["verification"]["failure_kind"], "compilation")

    def test_header_type_cannot_hide_behind_void_pointer(self):
            verifier = VerificationEngine(
                container_mode=False, require_distinct_outputs=True
            )
            code = (
                "#include <stdint.h>\n#include <sys/epoll.h>\n"
                "uint32_t read_data(const void *pointer){ "
                "return ((const struct epoll_event *)pointer)->events; }"
            )
            testbench = (
                "#include <assert.h>\n#include <stdint.h>\n"
                "struct epoll_event { uint32_t data; };\n"
                "uint32_t read_data(const void *);\n"
                "int main(void){ struct epoll_event a={5U}, b={7U}; "
                "assert(read_data(&a)==5U); assert(read_data(&b)==7U); "
                "return 0; }"
            )
            result = admit_c_quad(
                verifier,
                {"code": code, "testbench": testbench, "reasoning": REASON},
            )
            self.assertFalse(result["admitted"], result)
            self.assertEqual(result["verification"]["failure_kind"], "compilation")

    def test_header_function_cannot_forward_declare_hidden_aggregate(self):
            verifier = VerificationEngine(
                container_mode=False, require_distinct_outputs=True
            )
            code = (
                "#define _POSIX_C_SOURCE 200809L\n#include <time.h>\n"
                "int minute_from_epoch(long value, void *output){ "
                "time_t input=(time_t)value; "
                "if(gmtime_r(&input, (struct tm *)output)==0) return -1; "
                "return ((int *)output)[1]; }"
            )
            testbench = (
                "#include <assert.h>\n"
                "struct tm { int slots[16]; };\n"
                "int minute_from_epoch(long, void *);\n"
                "int main(void){ struct tm a={{0}}, b={{0}}; "
                "assert(minute_from_epoch(0L, &a)==0); "
                "assert(minute_from_epoch(60L, &b)==1); return 0; }"
            )
            result = admit_c_quad(
                verifier,
                {"code": code, "testbench": testbench, "reasoning": REASON},
            )
            self.assertFalse(result["admitted"], result)
            self.assertEqual(result["verification"]["failure_kind"], "compilation")

    def test_private_header_types_and_inline_bodies_cannot_rebind(self):
            import os

            verifier = VerificationEngine(
                container_mode=False, require_distinct_outputs=True
            )
            with tempfile.TemporaryDirectory(dir="/tmp") as directory:
                basename = os.path.basename(directory)
                with open(os.path.join(directory, "shadow_size.h"), "w") as handle:
                    handle.write("typedef unsigned char size_t;\n")
                with open(os.path.join(directory, "hidden_inline.h"), "w") as handle:
                    handle.write(
                        "struct HiddenByte { unsigned char value; };\n"
                        "static inline unsigned header_read(const void *pointer){ "
                        "return ((const struct HiddenByte *)pointer)->value; }\n"
                    )
                cases = {
                    "trusted_name_rebinding": (
                        f"#include <../../tmp/{basename}/shadow_size.h>\n"
                        "unsigned read_alias(const void *pointer){ "
                        "return *(const size_t *)pointer; }"
                    ),
                    "transitive_inline_body": (
                        f"#include <../../tmp/{basename}/hidden_inline.h>\n"
                        "unsigned read_hidden(const void *pointer){ "
                        "return header_read(pointer); }"
                    ),
                }
                for label, code in cases.items():
                    with self.subTest(case=label):
                        testbench = (
                            "#include <assert.h>\n#include <stddef.h>\n"
                            "int main(void){ size_t a=261U, b=519U; "
                            + (
                                "assert(read_alias(&a)==5U); "
                                "assert(read_alias(&b)==7U); "
                                if label == "trusted_name_rebinding"
                                else "assert(read_hidden(&a)==5U); "
                                "assert(read_hidden(&b)==7U); "
                            )
                            + "return 0; }"
                        )
                        result = admit_c_quad(
                            verifier,
                            {
                                "code": code,
                                "testbench": testbench,
                                "reasoning": REASON,
                            },
                        )
                        self.assertFalse(result["admitted"], result)
                        self.assertEqual(
                            result["verification"]["failure_kind"], "compilation"
                        )

    def test_trusted_header_macro_cannot_launder_shared_type(self):
            verifier = VerificationEngine(
                container_mode=False, require_distinct_outputs=True
            )
            code = (
                "typedef unsigned char complex;\n"
                "unsigned read_complex(const void *pointer){ "
                "return *(const complex *)pointer; }"
            )
            # <complex.h> is trusted, but it defines ``complex`` after the forced
            # usertypes header and can otherwise make this TU use ``_Complex``
            # while code.c keeps the one-byte typedef.
            testbench = (
                "#include <assert.h>\n#include <complex.h>\n"
                "unsigned read_complex(const void *);\n"
                "int main(void){ double complex a=0.0, b=0.0; "
                "((unsigned char *)&a)[0]=5U; "
                "((unsigned char *)&b)[0]=7U; "
                "assert(read_complex(&a)==5U); "
                "assert(read_complex(&b)==7U); return 0; }"
            )
            result = admit_c_quad(
                verifier,
                {"code": code, "testbench": testbench, "reasoning": REASON},
            )
            self.assertFalse(result["admitted"], result)
            self.assertEqual(result["verification"]["failure_kind"], "compilation")

    def test_reserved_type_macro_mutation_cannot_rebind_trusted_header(self):
            verifier = VerificationEngine(
                container_mode=False, require_distinct_outputs=True
            )
            code = (
                "#undef __SIZE_TYPE__\n#define __SIZE_TYPE__ unsigned char\n"
                "#include <stddef.h>\n"
                "unsigned read_size(const void *pointer){ "
                "return *(const size_t *)pointer; }"
            )
            testbench = (
                "#include <assert.h>\n#include <stddef.h>\n"
                "int main(void){ size_t a=261U, b=519U; "
                "assert(read_size(&a)==5U); assert(read_size(&b)==7U); "
                "return 0; }"
            )
            result = admit_c_quad(
                verifier,
                {"code": code, "testbench": testbench, "reasoning": REASON},
            )
            self.assertFalse(result["admitted"], result)
            self.assertEqual(result["verification"]["failure_kind"], "compilation")

    def test_trusted_type_macro_alias_and_trigraph_mutation_reject(self):
            verifier = VerificationEngine(
                container_mode=False, require_distinct_outputs=True
            )
            cases = {
                "alias_macro": (
                    "#include <stddef.h>\n#define size_t unsigned char\n"
                    "unsigned read_size_alias(const void *pointer){ "
                    "return *(const size_t *)pointer; }",
                    "read_size_alias",
                ),
                "trigraph_reserved_macro": (
                    "#pragma GCC diagnostic ignored \"-Wtrigraphs\"\n"
                    "??=undef __SIZE_TYPE__\n"
                    "??=define __SIZE_TYPE__ unsigned char\n"
                    "#include <stddef.h>\n"
                    "unsigned read_size_trigraph(const void *pointer){ "
                    "return *(const size_t *)pointer; }",
                    "read_size_trigraph",
                ),
            }
            for label, (code, function) in cases.items():
                with self.subTest(case=label):
                    testbench = (
                        "#include <assert.h>\n#include <stddef.h>\n"
                        f"unsigned {function}(const void *);\n"
                        "int main(void){ size_t a=261U, b=519U; "
                        f"assert({function}(&a)==5U); "
                        f"assert({function}(&b)==7U); return 0; }}"
                    )
                    result = admit_c_quad(
                        verifier,
                        {
                            "code": code,
                            "testbench": testbench,
                            "reasoning": REASON,
                        },
                    )
                    self.assertFalse(result["admitted"], result)
                    self.assertEqual(
                        result["verification"]["failure_kind"], "compilation"
                    )

    def test_extended_identifier_macro_shadow_rejects(self):
            verifier = VerificationEngine(
                container_mode=False, require_distinct_outputs=True
            )
            code = (
                "typedef unsigned char Δ;\n"
                "unsigned read_unicode_alias(const void *pointer){ "
                "return *(const Δ *)pointer; }"
            )
            testbench = (
                "#include <assert.h>\n#define Δ unsigned long\n"
                "unsigned read_unicode_alias(const void *);\n"
                "int main(void){ Δ a=261UL, b=519UL; "
                "assert(read_unicode_alias(&a)==5U); "
                "assert(read_unicode_alias(&b)==7U); return 0; }"
            )
            result = admit_c_quad(
                verifier,
                {"code": code, "testbench": testbench, "reasoning": REASON},
            )
            self.assertFalse(result["admitted"], result)
            self.assertEqual(result["verification"]["failure_kind"], "compilation")

    def test_block_private_types_cannot_reinterpret_caller_storage(self):
            verifier = VerificationEngine(
                container_mode=False, require_distinct_outputs=True
            )
            cases = {
                "local_typedef": (
                    "unsigned read_local(const void *pointer){ "
                    "typedef unsigned char size_t; "
                    "return *(const size_t *)pointer; }",
                    "read_local",
                ),
                "inner_shadow": (
                    "typedef unsigned long word_t;\n"
                    "unsigned read_shadow(const void *pointer){ "
                    "typedef unsigned char word_t; "
                    "return *(const word_t *)pointer; }",
                    "read_shadow",
                ),
                "local_tag": (
                    "unsigned read_tag(const void *pointer){ "
                    "struct LocalByte { unsigned char value; }; "
                    "return ((const struct LocalByte *)pointer)->value; }",
                    "read_tag",
                ),
                "local_ucn_tag": (
                    "unsigned read_ucn(const void *pointer){ "
                    "struct \\u0394 { unsigned char value; }; "
                    "return ((const struct \\u0394 *)pointer)->value; }",
                    "read_ucn",
                ),
                "local_unicode_tag": (
                    "unsigned read_unicode(const void *pointer){ "
                    "struct Δ { unsigned char value; }; "
                    "return ((const struct Δ *)pointer)->value; }",
                    "read_unicode",
                ),
                "local_dollar_tag": (
                    "unsigned read_dollar(const void *pointer){ "
                    "struct $Local { unsigned char value; }; "
                    "return ((const struct $Local *)pointer)->value; }",
                    "read_dollar",
                ),
            }
            for label, (code, function) in cases.items():
                with self.subTest(case=label):
                    testbench = (
                        "#include <assert.h>\n#include <stddef.h>\n"
                        f"unsigned {function}(const void *);\n"
                        "int main(void){ size_t a=261U, b=519U; "
                        f"assert({function}(&a)==5U); "
                        f"assert({function}(&b)==7U); return 0; }}"
                    )
                    result = admit_c_quad(
                        verifier,
                        {
                            "code": code,
                            "testbench": testbench,
                            "reasoning": REASON,
                        },
                    )
                    self.assertFalse(result["admitted"], result)
                    self.assertEqual(
                        result["verification"]["failure_kind"], "compilation"
                    )

    def test_testbench_block_types_cannot_shadow_candidate_authority(self):
            verifier = VerificationEngine(
                container_mode=False, require_distinct_outputs=True
            )
            cases = {
                "local_typedef": (
                    "typedef unsigned char Shared;\n"
                    "unsigned read_shared(const void *pointer){ "
                    "return *(const Shared *)pointer; }",
                    "typedef unsigned long Shared; "
                    "Shared a=261UL, b=519UL;",
                ),
                "local_tag": (
                    "struct Shared { unsigned char value; };\n"
                    "unsigned read_shared(const void *pointer){ "
                    "return ((const struct Shared *)pointer)->value; }",
                    "struct Shared { unsigned long value; }; "
                    "struct Shared a={261UL}, b={519UL};",
                ),
            }
            for label, (code, declarations) in cases.items():
                with self.subTest(case=label):
                    testbench = (
                        "#include <assert.h>\n"
                        "unsigned read_shared(const void *);\n"
                        f"int main(void){{ {declarations} "
                        "assert(read_shared(&a)==5U); "
                        "assert(read_shared(&b)==7U); return 0; }"
                    )
                    result = admit_c_quad(
                        verifier,
                        {
                            "code": code,
                            "testbench": testbench,
                            "reasoning": REASON,
                        },
                    )
                    self.assertFalse(result["admitted"], result)
                    self.assertEqual(
                        result["verification"]["failure_kind"], "compilation"
                    )

            safe = admit_c_quad(
                verifier,
                {
                    "code": "int identity(int value){return value;}",
                    "testbench": (
                        "#include <assert.h>\nint main(void){\n#if 0\n"
                        "typedef unsigned long Hidden;\n#endif\n"
                        "assert(identity(5)==5); "
                        "assert(identity(7)==7); return 0; }"
                    ),
                    "reasoning": REASON,
                },
            )
            self.assertTrue(safe["admitted"], safe)

    def test_testbench_block_header_cannot_hide_type_shadow(self):
            verifier = VerificationEngine(
                container_mode=False, require_distinct_outputs=True
            )
            code = (
                "struct Shared { unsigned char value; };\n"
                "unsigned read_shared(const void *pointer){ "
                "return ((const struct Shared *)pointer)->value; }"
            )
            with tempfile.TemporaryDirectory() as directory:
                header = directory + "/shadow.h"
                with open(header, "w") as handle:
                    handle.write("struct Shared { unsigned long value; };\n")
                testbench = (
                    "#include <assert.h>\nunsigned read_shared(const void *);\n"
                    "int main(void){\n#include \"" + header + "\"\n"
                    "struct Shared a={261UL}, b={519UL}; "
                    "assert(read_shared(&a)==5U); "
                    "assert(read_shared(&b)==7U); return 0; }"
                )
                result = admit_c_quad(
                    verifier,
                    {
                        "code": code,
                        "testbench": testbench,
                        "reasoning": REASON,
                    },
                )
            self.assertFalse(result["admitted"], result)
            self.assertEqual(result["verification"]["failure_kind"], "compilation")

    def test_testbench_file_header_cannot_macro_shadow_shared_type(self):
            verifier = VerificationEngine(
                container_mode=False, require_distinct_outputs=True
            )
            code = (
                "typedef unsigned char scalar_t;\n"
                "unsigned read_scalar(const void *pointer){ "
                "return *(const scalar_t *)pointer; }"
            )
            with tempfile.TemporaryDirectory() as directory:
                header = directory + "/shadow_macro.h"
                with open(header, "w") as handle:
                    handle.write("#define scalar_t unsigned long\n")
                testbench = (
                    "#include <assert.h>\n#include \"" + header + "\"\n"
                    "unsigned read_scalar(const void *);\n"
                    "int main(void){ scalar_t a=261UL, b=519UL; "
                    "assert(read_scalar(&a)==5U); "
                    "assert(read_scalar(&b)==7U); return 0; }"
                )
                result = admit_c_quad(
                    verifier,
                    {
                        "code": code,
                        "testbench": testbench,
                        "reasoning": REASON,
                    },
                )
            self.assertFalse(result["admitted"], result)
            self.assertEqual(result["verification"]["failure_kind"], "compilation")

    def test_primary_authority_keeps_trusted_stdint_and_size_t(self):
            verifier = VerificationEngine(container_mode=False)
            code = (
                "#include <stddef.h>\n#include <stdint.h>\n"
                "uint32_t low_size(size_t value){ "
                "return (uint32_t)(value & (size_t)255U); }"
            )
            testbench = (
                "#include <assert.h>\n"
                "int main(void){ assert(low_size(5U)==5U); "
                "assert(low_size(263U)==7U); return 0; }"
            )
            result = verifier.verify_c_code(code, testbench)
            self.assertTrue(result["success"], result)
            mode, host_cc = verifier._verdict_toolchain()
            cc = "gcc" if mode == "container" else host_cc
            self.assertEqual(
                verifier._checked_user_types(code, cc, mode == "container"), ""
            )

    def test_primary_authority_keeps_referenced_header_functions(self):
            cases = {
                "stdio": (
                    "#include <stddef.h>\n#include <stdio.h>\n"
                    "int render(char *out, size_t cap, int value){ "
                    "return snprintf(out, cap, \"%d\", value); }",
                    "#include <assert.h>\n#include <string.h>\n"
                    "int main(void){ char out[8]; "
                    "assert(render(out, sizeof out, 42)==2); "
                    "assert(strcmp(out, \"42\")==0); return 0; }",
                ),
                "candidate_assert": (
                    "#include <assert.h>\n"
                    "int increment_positive(int value){ "
                    "assert(value > 0); return value + 1; }",
                    "#include <assert.h>\nint main(void){ "
                    "assert(increment_positive(1)==2); "
                    "assert(increment_positive(4)==5); return 0; }",
                ),
            }
            for label, (code, testbench) in cases.items():
                with self.subTest(case=label):
                    result = self.e.verify_c_code(code, testbench)
                    self.assertTrue(result["success"], result)

    def test_primary_authority_does_not_reexpand_parameter_macro_names(self):
            code = "int echo_size_name(int SIZE_MAX){return SIZE_MAX;}"
            testbench = (
                "int main(void){ return echo_size_name(7) != 7 "
                "|| echo_size_name(11) != 11; }"
            )
            result = self.e.verify_c_code(code, testbench)
            self.assertTrue(result["success"], result)

    def test_private_types_remain_local_without_cross_tu_binding(self):
            verifier = VerificationEngine(
                container_mode=False, require_distinct_outputs=True
            )
            code = (
                "int low_nibble(int value){ typedef unsigned char private_t; "
                "private_t narrowed=(private_t)(value & 15); return (int)narrowed; }\n"
                "int add_bias(int value){ typedef unsigned long private_t; "
                "private_t widened=(unsigned long)(value & 15); return (int)widened+1; }"
            )
            testbench = (
                "#include <assert.h>\nint low_nibble(int); int add_bias(int);\n"
                "int main(void){assert(low_nibble(18)==2); assert(low_nibble(23)==7); "
                "assert(add_bias(18)==3); assert(add_bias(23)==8); return 0;}"
            )
            result = admit_c_quad(
                verifier,
                {"code": code, "testbench": testbench, "reasoning": REASON},
            )
            # Distinct block-local aliases never appear in the public
            # prototypes and cannot select a testbench-owned ABI.
            self.assertTrue(result["admitted"], result)
