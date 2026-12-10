C_EVOLVE_EXAMPLES = [
    {
        # codex sample-gen audit (MED, high-effort rerun): the prior lock-free/thread-safe/ABA example
        # primed scale_complexity to emit samples whose LABEL claims concurrency correctness the compiler
        # oracle cannot establish (a superficially-passing single-threaded testbench admits it). Replaced
        # with a DETERMINISTIC, oracle-checkable C11 evolution over the same base data structure.
        "base_instruction": "Implement a simple singly linked list in C.",
        "evolved_instruction": "Evolve the singly linked list into an intrusive, index-stable list with O(1) push-back via a maintained tail pointer and a length counter, plus a `list_nth` accessor with explicit out-of-range handling (return a status code, never read past the end). Provide a testbench asserting length, tail identity, and several distinct `list_nth` results including the out-of-range case.",
        "reasoning_trace": "This stays strictly ISO C11 and fully oracle-checkable: maintaining a `tail` pointer and a `size_t length` turns append and length queries into O(1) invariants a deterministic single-threaded testbench can assert directly. `list_nth` returns a status code and writes through an out-parameter, guarding the out-of-range index (n >= length) instead of dereferencing past the tail (avoiding UB, per SEI CERT ARR30-C). Every assertion has a distinct expected value so the discrimination gate rejects a constant-return stub."
    },
    {
        # codex sample-gen audit (LOW): the prior example requested GNU-only features (_GNU_SOURCE,
        # __attribute__((symver)), dl_iterate_phdr) that the strict-C ISO C11 oracle cannot validate, so it
        # steered evolution toward non-portable ABI tasks. Replaced with a PORTABLE C11 evolution whose
        # instruction, code, and testbench the existing oracle can fully check.
        "base_instruction": "Implement a function that returns the maximum value in an int array.",
        "evolved_instruction": "Implement an overflow-safe running maximum over an int array using a single pass with `const int *restrict` and a compile-time-checked non-empty precondition. Return the maximum via an out-parameter and a status code (0 on success, non-zero on an empty array), and provide a testbench asserting several distinct arrays including the single-element and all-negative cases.",
        "reasoning_trace": "We keep the algorithm strictly ISO C11: a `const int *restrict data` plus `size_t n` signal no aliasing to the optimizer without any GNU extension. We guard the empty-array case (n == 0) by returning a non-zero status instead of reading data[0] (avoiding UB), and use a running comparison so no intermediate can overflow (per SEI CERT ARR30-C / INT32-C). The testbench asserts >=2 distinct expected maxima so a constant-return stub is rejected by the discrimination gate."
    }
]
