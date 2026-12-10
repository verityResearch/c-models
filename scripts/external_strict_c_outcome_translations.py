"""Explicit human-authored Strict-C translations for the sealed outcome source."""

from __future__ import annotations

from textwrap import dedent
from typing import Any


def _c(source: str) -> str:
    return dedent(source).lstrip()


def _case(
    *,
    case_id: str,
    task_id: str,
    family: str,
    stratum: str,
    adapter: str,
    function: str,
    prototype: str,
    instruction: str,
    reference_code: str,
    known_bad_code: str,
) -> dict[str, Any]:
    return {
        "case_id": case_id,
        "upstream_task_id": task_id,
        "family": family,
        "stratum": stratum,
        "adapter": adapter,
        "function": function,
        "prototype": prototype,
        "instruction": instruction,
        "reference_code": _c(reference_code),
        "known_bad_code": _c(known_bad_code),
    }


TRANSLATION_CASES = (
    _case(
        case_id="outcome-humaneval-046-fib4-term",
        task_id="HumanEval/46",
        family="recurrence_count",
        stratum="one_int_to_int",
        adapter="scalar_i64",
        function="rx2_he046_fib4_term",
        prototype="long long rx2_he046_fib4_term(int n);",
        instruction=(
            "Implement long long rx2_he046_fib4_term(int n). For 0 <= n <= 40, "
            "return the n-th term of the sequence 0, 0, 2, 0 where each later "
            "term is the sum of the preceding four. Use an iterative C11 "
            "implementation; the result fits in long long."
        ),
        reference_code="""
            long long rx2_he046_fib4_term(int n) {
                if (n < 0 || n > 40) {
                    return 0;
                }
                if (n == 0 || n == 1) {
                    return 0;
                }
                if (n == 2) {
                    return 2;
                }
                if (n == 3) {
                    return 0;
                }
                long long a = 0;
                long long b = 0;
                long long c = 2;
                long long d = 0;
                for (int index = 4; index <= n; ++index) {
                    long long next = a + b + c + d;
                    a = b;
                    b = c;
                    c = d;
                    d = next;
                }
                return d;
            }
        """,
        known_bad_code="""
            long long rx2_he046_fib4_term(int n) {
                (void)n;
                return 0;
            }
        """,
    ),
    _case(
        case_id="outcome-humaneval-083-boundary-one-count",
        task_id="HumanEval/83",
        family="recurrence_count",
        stratum="one_int_to_int",
        adapter="scalar_i64",
        function="rx2_he083_boundary_one_count",
        prototype="long long rx2_he083_boundary_one_count(int digits);",
        instruction=(
            "Implement long long rx2_he083_boundary_one_count(int digits). For "
            "1 <= digits <= 18, return the number of positive decimal integers "
            "with exactly digits digits whose first or last digit is 1. The "
            "result fits in long long."
        ),
        reference_code="""
            long long rx2_he083_boundary_one_count(int digits) {
                if (digits < 1 || digits > 18) {
                    return 0;
                }
                static const long long counts[] = {
                    0LL,
                    1LL,
                    18LL,
                    180LL,
                    1800LL,
                    18000LL,
                    180000LL,
                    1800000LL,
                    18000000LL,
                    180000000LL,
                    1800000000LL,
                    18000000000LL,
                    180000000000LL,
                    1800000000000LL,
                    18000000000000LL,
                    180000000000000LL,
                    1800000000000000LL,
                    18000000000000000LL,
                    180000000000000000LL
                };
                return counts[digits];
            }
        """,
        known_bad_code="""
            long long rx2_he083_boundary_one_count(int digits) {
                (void)digits;
                return 0;
            }
        """,
    ),
    _case(
        case_id="outcome-humaneval-150-prime-choice",
        task_id="HumanEval/150",
        family="numeric_selection",
        stratum="multi_int_to_int",
        adapter="scalar_int",
        function="rx2_he150_prime_choice",
        prototype="int rx2_he150_prime_choice(int n, int if_prime, int otherwise);",
        instruction=(
            "Implement int rx2_he150_prime_choice(int n, int if_prime, int "
            "otherwise). For positive n, return if_prime exactly when n is "
            "prime and otherwise return otherwise."
        ),
        reference_code="""
            #include <stdbool.h>

            int rx2_he150_prime_choice(int n, int if_prime, int otherwise) {
                if (n < 2) {
                    return otherwise;
                }
                unsigned int value = (unsigned int)n;
                for (unsigned int divisor = 2U;
                        divisor <= value / divisor; ++divisor) {
                    if (value % divisor == 0U) {
                        return otherwise;
                    }
                }
                return if_prime;
            }
        """,
        known_bad_code="""
            int rx2_he150_prime_choice(int n, int if_prime, int otherwise) {
                (void)n;
                (void)if_prime;
                return otherwise;
            }
        """,
    ),
    _case(
        case_id="outcome-humaneval-102-largest-even",
        task_id="HumanEval/102",
        family="numeric_selection",
        stratum="multi_int_to_int",
        adapter="scalar_int",
        function="rx2_he102_largest_even",
        prototype="int rx2_he102_largest_even(int lower, int upper);",
        instruction=(
            "Implement int rx2_he102_largest_even(int lower, int upper). Return "
            "the greatest even integer in the inclusive positive range [lower, "
            "upper], or -1 when the range is reversed or contains no even value."
        ),
        reference_code="""
            int rx2_he102_largest_even(int lower, int upper) {
                if (lower > upper) {
                    return -1;
                }
                if (upper % 2 == 0) {
                    return upper;
                }
                if (upper - 1 >= lower) {
                    return upper - 1;
                }
                return -1;
            }
        """,
        known_bad_code="""
            int rx2_he102_largest_even(int lower, int upper) {
                (void)lower;
                (void)upper;
                return -1;
            }
        """,
    ),
    _case(
        case_id="outcome-humaneval-075-three-prime-product",
        task_id="HumanEval/75",
        family="number_property",
        stratum="one_int_to_bool",
        adapter="scalar_bool",
        function="rx2_he075_three_prime_product",
        prototype="bool rx2_he075_three_prime_product(int value);",
        instruction=(
            "Implement bool rx2_he075_three_prime_product(int value). Return true "
            "exactly when positive value is a product of three prime factors, "
            "counting multiplicity."
        ),
        reference_code="""
            #include <stdbool.h>
            #include <stddef.h>

            static unsigned int rx2_he075_divide(
                    unsigned int dividend,
                    unsigned int divisor,
                    unsigned int *remainder_out) {
                if (divisor == 0U || remainder_out == NULL) {
                    return 0U;
                }
                unsigned int quotient = 0U;
                unsigned long long remainder = 0ULL;
                for (unsigned int bit = 0U; bit < 32U; ++bit) {
                    unsigned int shift = 31U - bit;
                    remainder = (remainder << 1U)
                        | (unsigned long long)((dividend >> shift) & 1U);
                    if (remainder >= (unsigned long long)divisor) {
                        remainder -= (unsigned long long)divisor;
                        quotient |= 1U << shift;
                    }
                }
                *remainder_out = (unsigned int)remainder;
                return quotient;
            }

            bool rx2_he075_three_prime_product(int value) {
                if (value < 2) {
                    return false;
                }
                unsigned int remaining = (unsigned int)value;
                int factor_count = 0;
                for (unsigned int factor = 2U;
                        (unsigned long long)factor * factor <= remaining; ++factor) {
                    unsigned int remainder = 0U;
                    unsigned int quotient = rx2_he075_divide(
                        remaining, factor, &remainder);
                    while (remainder == 0U) {
                        remaining = quotient;
                        ++factor_count;
                        if (factor_count > 3) {
                            return false;
                        }
                        quotient = rx2_he075_divide(
                            remaining, factor, &remainder);
                    }
                }
                if (remaining > 1U) {
                    ++factor_count;
                }
                return factor_count == 3;
            }
        """,
        known_bad_code="""
            #include <stdbool.h>

            bool rx2_he075_three_prime_product(int value) {
                (void)value;
                return false;
            }
        """,
    ),
    _case(
        case_id="outcome-humaneval-077-integer-cube",
        task_id="HumanEval/77",
        family="number_property",
        stratum="one_int_to_bool",
        adapter="scalar_bool",
        function="rx2_he077_integer_cube",
        prototype="bool rx2_he077_integer_cube(int value);",
        instruction=(
            "Implement bool rx2_he077_integer_cube(int value). Return true "
            "exactly when value is the cube of an integer, including zero and "
            "negative cubes."
        ),
        reference_code="""
            #include <stdbool.h>

            bool rx2_he077_integer_cube(int value) {
                unsigned long long magnitude = value < 0
                    ? (unsigned long long)(-(long long)value)
                    : (unsigned long long)value;
                unsigned long long cube = 0ULL;
                unsigned long long first_difference = 1ULL;
                unsigned long long second_difference = 6ULL;
                while (cube < magnitude) {
                    cube += first_difference;
                    first_difference += second_difference;
                    second_difference += 6ULL;
                }
                return cube == magnitude;
            }
        """,
        known_bad_code="""
            #include <stdbool.h>

            bool rx2_he077_integer_cube(int value) {
                (void)value;
                return false;
            }
        """,
    ),
    _case(
        case_id="outcome-humaneval-124-calendar-date",
        task_id="HumanEval/124",
        family="string_validation",
        stratum="one_str_to_bool",
        adapter="string_bool",
        function="rx2_he124_calendar_date",
        prototype="bool rx2_he124_calendar_date(const char *date);",
        instruction=(
            "Implement bool rx2_he124_calendar_date(const char *date). Return "
            "true exactly for a non-null mm-dd-yyyy ASCII string with two month "
            "digits, two day digits, four year digits, month 1..12, and a day in "
            "1..31 for long months, 1..30 for short months, or 1..29 for February."
        ),
        reference_code="""
            #include <stdbool.h>
            #include <stddef.h>
            #include <string.h>

            static bool rx2_he124_digit(char value) {
                return value >= '0' && value <= '9';
            }

            bool rx2_he124_calendar_date(const char *date) {
                if (date == NULL || strlen(date) != 10U) {
                    return false;
                }
                if (date[2] != '-' || date[5] != '-') {
                    return false;
                }
                const size_t positions[] = {0U, 1U, 3U, 4U, 6U, 7U, 8U, 9U};
                for (size_t index = 0U; index < 8U; ++index) {
                    if (!rx2_he124_digit(date[positions[index]])) {
                        return false;
                    }
                }
                static const int tens[] = {
                    0, 10, 20, 30, 40, 50, 60, 70, 80, 90
                };
                int month = tens[date[0] - '0'] + (date[1] - '0');
                int day = tens[date[3] - '0'] + (date[4] - '0');
                if (month < 1 || month > 12 || day < 1) {
                    return false;
                }
                int maximum = 31;
                if (month == 2) {
                    maximum = 29;
                } else if (month == 4 || month == 6 || month == 9 || month == 11) {
                    maximum = 30;
                }
                return day <= maximum;
            }
        """,
        known_bad_code="""
            #include <stdbool.h>

            bool rx2_he124_calendar_date(const char *date) {
                (void)date;
                return false;
            }
        """,
    ),
    _case(
        case_id="outcome-humaneval-132-nested-brackets",
        task_id="HumanEval/132",
        family="string_validation",
        stratum="one_str_to_bool",
        adapter="string_bool",
        function="rx2_he132_nested_brackets",
        prototype="bool rx2_he132_nested_brackets(const char *brackets);",
        instruction=(
            "Implement bool rx2_he132_nested_brackets(const char *brackets). "
            "The non-null input contains only '[' and ']'. Return true exactly "
            "when it has a subsequence of two opening brackets followed by two "
            "closing brackets."
        ),
        reference_code="""
            #include <stdbool.h>
            #include <stddef.h>

            bool rx2_he132_nested_brackets(const char *brackets) {
                if (brackets == NULL) {
                    return false;
                }
                size_t closing_count = 0U;
                for (size_t index = 0U; brackets[index] != '\\0'; ++index) {
                    if (brackets[index] == ']') {
                        ++closing_count;
                    } else if (brackets[index] != '[') {
                        return false;
                    }
                }
                size_t opening_count = 0U;
                for (size_t index = 0U; brackets[index] != '\\0'; ++index) {
                    if (brackets[index] == '[') {
                        ++opening_count;
                    } else {
                        --closing_count;
                    }
                    if (opening_count >= 2U && closing_count >= 2U) {
                        return true;
                    }
                }
                return false;
            }
        """,
        known_bad_code="""
            #include <stdbool.h>

            bool rx2_he132_nested_brackets(const char *brackets) {
                (void)brackets;
                return false;
            }
        """,
    ),
    _case(
        case_id="outcome-humaneval-091-bored-sentences",
        task_id="HumanEval/91",
        family="text_count",
        stratum="one_str_to_int",
        adapter="string_int",
        function="rx2_he091_bored_sentences",
        prototype="int rx2_he091_bored_sentences(const char *text);",
        instruction=(
            "Implement int rx2_he091_bored_sentences(const char *text). Split the "
            "non-null text at '.', '?' or '!', consume whitespace after each "
            "delimiter, and count resulting sentences whose first two bytes are "
            "exactly 'I' followed by one space."
        ),
        reference_code="""
            #include <stdbool.h>
            #include <ctype.h>
            #include <stddef.h>

            static bool rx2_he091_delimiter(char value) {
                return value == '.' || value == '?' || value == '!';
            }

            int rx2_he091_bored_sentences(const char *text) {
                if (text == NULL) {
                    return 0;
                }
                int count = 0;
                size_t index = 0U;
                while (text[index] != '\\0') {
                    if (text[index] == 'I' && text[index + 1U] == ' ') {
                        ++count;
                    }
                    while (text[index] != '\\0' && !rx2_he091_delimiter(text[index])) {
                        ++index;
                    }
                    if (text[index] == '\\0') {
                        break;
                    }
                    ++index;
                    while (text[index] != '\\0' && isspace((unsigned char)text[index])) {
                        ++index;
                    }
                }
                return count;
            }
        """,
        known_bad_code="""
            int rx2_he091_bored_sentences(const char *text) {
                (void)text;
                return 0;
            }
        """,
    ),
    _case(
        case_id="outcome-humaneval-064-vowel-count",
        task_id="HumanEval/64",
        family="text_count",
        stratum="one_str_to_int",
        adapter="string_int",
        function="rx2_he064_vowel_count",
        prototype="int rx2_he064_vowel_count(const char *word);",
        instruction=(
            "Implement int rx2_he064_vowel_count(const char *word). Count ASCII "
            "a, e, i, o, and u case-insensitively in the non-null word, and also "
            "count y or Y exactly when it is the final byte."
        ),
        reference_code="""
            #include <stddef.h>
            #include <string.h>

            static int rx2_he064_plain_vowel(char value) {
                return value == 'a' || value == 'e' || value == 'i' || value == 'o'
                    || value == 'u' || value == 'A' || value == 'E' || value == 'I'
                    || value == 'O' || value == 'U';
            }

            int rx2_he064_vowel_count(const char *word) {
                if (word == NULL) {
                    return 0;
                }
                size_t length = strlen(word);
                int count = 0;
                for (size_t index = 0U; index < length; ++index) {
                    if (rx2_he064_plain_vowel(word[index])) {
                        ++count;
                    }
                }
                if (length != 0U && (word[length - 1U] == 'y' || word[length - 1U] == 'Y')) {
                    ++count;
                }
                return count;
            }
        """,
        known_bad_code="""
            int rx2_he064_vowel_count(const char *word) {
                (void)word;
                return 0;
            }
        """,
    ),
    _case(
        case_id="outcome-humaneval-094-largest-prime-digits",
        task_id="HumanEval/94",
        family="list_numeric",
        stratum="one_int_list_to_int",
        adapter="int_list_i64",
        function="rx2_he094_largest_prime_digits",
        prototype=(
            "long long rx2_he094_largest_prime_digits(const int *values, "
            "size_t count);"
        ),
        instruction=(
            "Implement long long rx2_he094_largest_prime_digits(const int "
            "*values, size_t count). Find the largest prime in the nonnegative "
            "array and return the sum of its decimal digits; return 0 when no "
            "prime exists. values is valid whenever count is nonzero."
        ),
        reference_code="""
            #include <stdbool.h>
            #include <stddef.h>

            static unsigned int rx2_he094_divide(
                    unsigned int dividend,
                    unsigned int divisor,
                    unsigned int *remainder_out) {
                if (divisor == 0U || remainder_out == NULL) {
                    return 0U;
                }
                unsigned int quotient = 0U;
                unsigned long long remainder = 0ULL;
                for (unsigned int bit = 0U; bit < 32U; ++bit) {
                    unsigned int shift = 31U - bit;
                    remainder = (remainder << 1U)
                        | (unsigned long long)((dividend >> shift) & 1U);
                    if (remainder >= (unsigned long long)divisor) {
                        remainder -= (unsigned long long)divisor;
                        quotient |= 1U << shift;
                    }
                }
                *remainder_out = (unsigned int)remainder;
                return quotient;
            }

            static bool rx2_he094_is_prime(unsigned int value) {
                if (value < 2) {
                    return false;
                }
                for (unsigned int divisor = 2U;
                        (unsigned long long)divisor * divisor <= value; ++divisor) {
                    unsigned int remainder = 0U;
                    (void)rx2_he094_divide(value, divisor, &remainder);
                    if (remainder == 0U) {
                        return false;
                    }
                }
                return true;
            }

            long long rx2_he094_largest_prime_digits(const int *values, size_t count) {
                if (values == NULL && count != 0U) {
                    return 0;
                }
                unsigned int largest = 0U;
                for (size_t index = 0U; index < count; ++index) {
                    if (values[index] > 0
                            && (unsigned int)values[index] > largest
                            && rx2_he094_is_prime((unsigned int)values[index])) {
                        largest = (unsigned int)values[index];
                    }
                }
                long long sum = 0;
                while (largest > 0U) {
                    unsigned int remainder = 0U;
                    largest = rx2_he094_divide(largest, 10U, &remainder);
                    sum += (long long)remainder;
                }
                return sum;
            }
        """,
        known_bad_code="""
            #include <stddef.h>

            long long rx2_he094_largest_prime_digits(const int *values, size_t count) {
                (void)values;
                (void)count;
                return 0;
            }
        """,
    ),
    _case(
        case_id="outcome-humaneval-121-odd-even-position-sum",
        task_id="HumanEval/121",
        family="list_numeric",
        stratum="one_int_list_to_int",
        adapter="int_list_i64",
        function="rx2_he121_odd_even_position_sum",
        prototype=(
            "long long rx2_he121_odd_even_position_sum(const int *values, "
            "size_t count);"
        ),
        instruction=(
            "Implement long long rx2_he121_odd_even_position_sum(const int "
            "*values, size_t count). Return the sum of odd-valued elements at "
            "zero-based even indices. values is valid whenever count is nonzero, "
            "and the sum fits in long long."
        ),
        reference_code="""
            #include <stddef.h>

            long long rx2_he121_odd_even_position_sum(const int *values, size_t count) {
                if (values == NULL && count != 0U) {
                    return 0;
                }
                long long sum = 0;
                for (size_t index = 0U; index < count; index += 2U) {
                    if (values[index] % 2 != 0) {
                        sum += values[index];
                    }
                }
                return sum;
            }
        """,
        known_bad_code="""
            #include <stddef.h>

            long long rx2_he121_odd_even_position_sum(const int *values, size_t count) {
                (void)values;
                (void)count;
                return 0;
            }
        """,
    ),
    _case(
        case_id="outcome-humaneval-109-rotation-sorted",
        task_id="HumanEval/109",
        family="list_ordering",
        stratum="one_int_list_to_bool",
        adapter="int_list_bool",
        function="rx2_he109_rotation_sorted",
        prototype=(
            "bool rx2_he109_rotation_sorted(const int *values, size_t count);"
        ),
        instruction=(
            "Implement bool rx2_he109_rotation_sorted(const int *values, size_t "
            "count). The values are unique. Return true exactly when zero or more "
            "cyclic right rotations can make the array nondecreasing; the empty "
            "array is accepted. values is valid whenever count is nonzero."
        ),
        reference_code="""
            #include <stdbool.h>
            #include <stddef.h>

            bool rx2_he109_rotation_sorted(const int *values, size_t count) {
                if (values == NULL && count != 0U) {
                    return false;
                }
                if (count < 2U) {
                    return true;
                }
                size_t descents = 0U;
                for (size_t index = 0U; index < count; ++index) {
                    size_t next = index + 1U == count ? 0U : index + 1U;
                    if (values[index] > values[next]) {
                        ++descents;
                    }
                }
                return descents <= 1U;
            }
        """,
        known_bad_code="""
            #include <stdbool.h>
            #include <stddef.h>

            bool rx2_he109_rotation_sorted(const int *values, size_t count) {
                (void)values;
                (void)count;
                return false;
            }
        """,
    ),
    _case(
        case_id="outcome-humaneval-126-bounded-duplicates",
        task_id="HumanEval/126",
        family="list_ordering",
        stratum="one_int_list_to_bool",
        adapter="int_list_bool",
        function="rx2_he126_bounded_duplicates",
        prototype=(
            "bool rx2_he126_bounded_duplicates(const int *values, size_t count);"
        ),
        instruction=(
            "Implement bool rx2_he126_bounded_duplicates(const int *values, "
            "size_t count). Return true exactly when the array is nondecreasing "
            "and no value occurs more than twice; the empty array is accepted. "
            "values is valid whenever count is nonzero."
        ),
        reference_code="""
            #include <stdbool.h>
            #include <stddef.h>

            bool rx2_he126_bounded_duplicates(const int *values, size_t count) {
                if (values == NULL && count != 0U) {
                    return false;
                }
                size_t run_length = count == 0U ? 0U : 1U;
                for (size_t index = 1U; index < count; ++index) {
                    if (values[index - 1U] > values[index]) {
                        return false;
                    }
                    if (values[index - 1U] == values[index]) {
                        ++run_length;
                        if (run_length > 2U) {
                            return false;
                        }
                    } else {
                        run_length = 1U;
                    }
                }
                return true;
            }
        """,
        known_bad_code="""
            #include <stdbool.h>
            #include <stddef.h>

            bool rx2_he126_bounded_duplicates(const int *values, size_t count) {
                (void)values;
                (void)count;
                return false;
            }
        """,
    ),
    _case(
        case_id="outcome-humaneval-093-encode-message",
        task_id="HumanEval/93",
        family="string_transform",
        stratum="one_str_to_str",
        adapter="string_output",
        function="rx2_he093_encode_message",
        prototype=(
            "bool rx2_he093_encode_message(const char *input, char *output, "
            "size_t capacity);"
        ),
        instruction=(
            "Implement bool rx2_he093_encode_message(const char *input, char "
            "*output, size_t capacity). Swap the ASCII case of each letter, then "
            "replace every vowel in the swapped text by the ASCII letter two "
            "positions later. Preserve other bytes. Write a NUL-terminated result "
            "and return true; return false without an out-of-bounds write for null "
            "pointers or insufficient capacity."
        ),
        reference_code="""
            #include <stdbool.h>
            #include <stddef.h>
            #include <string.h>

            static char rx2_he093_swap(char value) {
                if (value >= 'a' && value <= 'z') {
                    return (char)('A' + (value - 'a'));
                }
                if (value >= 'A' && value <= 'Z') {
                    return (char)('a' + (value - 'A'));
                }
                return value;
            }

            static char rx2_he093_shift_vowel(char value) {
                if (value == 'a' || value == 'e' || value == 'i'
                        || value == 'o' || value == 'u'
                        || value == 'A' || value == 'E' || value == 'I'
                        || value == 'O' || value == 'U') {
                    return (char)(value + 2);
                }
                return value;
            }

            bool rx2_he093_encode_message(const char *input, char *output, size_t capacity) {
                if (input == NULL || output == NULL) {
                    return false;
                }
                size_t length = strlen(input);
                if (length >= capacity) {
                    return false;
                }
                for (size_t index = 0U; index < length; ++index) {
                    output[index] = rx2_he093_shift_vowel(rx2_he093_swap(input[index]));
                }
                output[length] = '\\0';
                return true;
            }
        """,
        known_bad_code="""
            #include <stdbool.h>
            #include <stddef.h>

            bool rx2_he093_encode_message(const char *input, char *output, size_t capacity) {
                (void)input;
                if (output == NULL || capacity == 0U) {
                    return false;
                }
                output[0] = '\\0';
                return true;
            }
        """,
    ),
    _case(
        case_id="outcome-humaneval-118-closest-vowel",
        task_id="HumanEval/118",
        family="string_transform",
        stratum="one_str_to_str",
        adapter="string_output",
        function="rx2_he118_closest_vowel",
        prototype=(
            "bool rx2_he118_closest_vowel(const char *word, char *output, "
            "size_t capacity);"
        ),
        instruction=(
            "Implement bool rx2_he118_closest_vowel(const char *word, char "
            "*output, size_t capacity). Scanning from right to left, write the "
            "rightmost case-sensitive ASCII vowel that is neither an endpoint nor "
            "adjacent to a vowel. Write an empty string when none exists. capacity "
            "is at least 2; return false for null pointers or smaller capacity."
        ),
        reference_code="""
            #include <stdbool.h>
            #include <stddef.h>
            #include <string.h>

            static bool rx2_he118_vowel(char value) {
                return value == 'a' || value == 'e' || value == 'i'
                    || value == 'o' || value == 'u' || value == 'A'
                    || value == 'E' || value == 'I' || value == 'O' || value == 'U';
            }

            bool rx2_he118_closest_vowel(const char *word, char *output, size_t capacity) {
                if (word == NULL || output == NULL || capacity < 2U) {
                    return false;
                }
                size_t length = strlen(word);
                if (length >= 3U) {
                    for (size_t index = length - 2U; index > 0U; --index) {
                        if (rx2_he118_vowel(word[index])
                                && !rx2_he118_vowel(word[index - 1U])
                                && !rx2_he118_vowel(word[index + 1U])) {
                            output[0] = word[index];
                            output[1] = '\\0';
                            return true;
                        }
                    }
                }
                output[0] = '\\0';
                return true;
            }
        """,
        known_bad_code="""
            #include <stdbool.h>
            #include <stddef.h>

            bool rx2_he118_closest_vowel(const char *word, char *output, size_t capacity) {
                (void)word;
                if (output == NULL || capacity == 0U) {
                    return false;
                }
                output[0] = '\\0';
                return true;
            }
        """,
    ),
)
