"""Training-absent phase-2 family: finite-state transition checksum."""


TOPIC = "finite state transition checksum (phase2 algorithmic)"


def held_state_checksum(idx, complexity=0):
    """Fold a bounded symbol stream through a small deterministic automaton."""
    complexity = max(0, min(int(complexity), 3))
    fn = f"f_{idx}"
    count = 9 + ((idx + complexity) % 4)
    multiplier = 2 + complexity
    salt = 1 + (idx % 7)

    def reference(seed):
        base = seed % 29
        state = base % 4
        checksum = 0
        for position in range(count):
            symbol = (base + position * multiplier + salt) % 3
            state = (state + symbol + 1) % 4
            checksum += state * (position + 1)
        return checksum + base

    seeds = (-17, 0, 3, 19, 42)
    expected = [reference(seed) for seed in seeds]
    code = (
        "#include <stddef.h>\n\n"
        f"static unsigned int automaton_checksum_{idx}(unsigned int base) {{\n"
        "    unsigned int state = base % 4U;\n"
        "    unsigned int checksum = 0U;\n"
        f"    for (size_t position = 0; position < {count}U; ++position) {{\n"
        f"        unsigned int symbol = (base + (unsigned int)position * "
        f"{multiplier}U + {salt}U) % 3U;\n"
        "        state = (state + symbol + 1U) % 4U;\n"
        "        checksum += state * ((unsigned int)position + 1U);\n"
        "    }\n"
        "    return checksum;\n"
        "}\n\n"
        f"int {fn}(int seed) {{\n"
        "    int base = seed % 29;\n"
        "    if (base < 0) base += 29;\n"
        f"    unsigned int checksum = automaton_checksum_{idx}((unsigned int)base);\n"
        "    return (int)checksum + base;\n"
        "}\n"
    )
    assertions = "\n".join(
        f"    assert({fn}({seed}) == {value});"
        for seed, value in zip(seeds, expected)
    )
    return {
        "instruction": (
            f"Implement int {fn}(int seed): normalize seed modulo 29, start in "
            f"state base%4, generate {count} symbols "
            f"(base+position*{multiplier}+{salt})%3, update state to "
            "(state+symbol+1)%4, accumulate state*(position+1), and return "
            "checksum + base."),
        "reasoning": (
            "The automaton has four states and a fixed stream length; each weighted "
            "term and the total are tightly bounded, satisfying SEI CERT INT32-C. "
            "The transition sequence is therefore a load-bearing deterministic fold."),
        "code": code,
        "testbench": (
            "#include <assert.h>\n"
            f"int {fn}(int seed);\n"
            "int main(void) {\n" + assertions + "\n    return 0;\n}\n"),
        "topic": "finite state transition checksum (phase2 algorithmic)",
    }


held_state_checksum.strict_c_family_topics = (TOPIC,)
