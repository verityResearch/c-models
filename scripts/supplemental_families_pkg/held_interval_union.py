"""Training-absent phase-2 family: interval sorting and union length."""


TOPIC = "interval union length (phase2 algorithmic)"


def held_interval_union(idx, complexity=0):
    """Generate, sort, and merge a bounded set of half-open intervals."""
    complexity = max(0, min(int(complexity), 3))
    fn = f"f_{idx}"
    count = 5 + ((idx + complexity) % 3)
    step = 3 + complexity
    salt = 1 + (idx % 9)

    def reference(seed):
        base = seed % 23
        intervals = []
        for item in range(count):
            start = (base + item * step + salt) % 23
            length = 1 + ((base + item * 2 + salt) % 5)
            intervals.append((start, start + length))
        intervals.sort()
        total = 0
        current_start, current_end = intervals[0]
        for start, end in intervals[1:]:
            if start > current_end:
                total += current_end - current_start
                current_start, current_end = start, end
            elif end > current_end:
                current_end = end
        return total + current_end - current_start + base

    seeds = (-17, 0, 3, 19, 42)
    expected = [reference(seed) for seed in seeds]
    code = (
        "#include <stddef.h>\n\n"
        f"struct interval_{idx} {{ unsigned int start; unsigned int end; }};\n\n"
        f"static unsigned int union_length_{idx}(unsigned int base) {{\n"
        f"    struct interval_{idx} values[{count}];\n"
        f"    for (size_t item = 0; item < {count}U; ++item) {{\n"
        f"        unsigned int start = (base + (unsigned int)item * {step}U + "
        f"{salt}U) % 23U;\n"
        f"        unsigned int length = 1U + ((base + (unsigned int)item * 2U + "
        f"{salt}U) % 5U);\n"
        "        values[item].start = start;\n"
        "        values[item].end = start + length;\n"
        "    }\n"
        f"    for (size_t item = 1; item < {count}U; ++item) {{\n"
        f"        struct interval_{idx} held = values[item];\n"
        "        size_t position = item;\n"
        "        while (position > 0U &&\n"
        "               values[position - 1U].start > held.start) {\n"
        "            values[position] = values[position - 1U];\n"
        "            --position;\n"
        "        }\n"
        "        values[position] = held;\n"
        "    }\n"
        "    unsigned int total = 0U;\n"
        "    unsigned int current_start = values[0].start;\n"
        "    unsigned int current_end = values[0].end;\n"
        f"    for (size_t item = 1; item < {count}U; ++item) {{\n"
        "        if (values[item].start > current_end) {\n"
        "            total += current_end - current_start;\n"
        "            current_start = values[item].start;\n"
        "            current_end = values[item].end;\n"
        "        } else if (values[item].end > current_end) {\n"
        "            current_end = values[item].end;\n"
        "        }\n"
        "    }\n"
        "    return total + current_end - current_start;\n"
        "}\n\n"
        f"int {fn}(int seed) {{\n"
        "    int base = seed % 23;\n"
        "    if (base < 0) base += 23;\n"
        f"    unsigned int covered = union_length_{idx}((unsigned int)base);\n"
        "    return (int)covered + base;\n"
        "}\n"
    )
    assertions = "\n".join(
        f"    assert({fn}({seed}) == {value});"
        for seed, value in zip(seeds, expected)
    )
    return {
        "instruction": (
            f"Implement int {fn}(int seed): normalize seed modulo 23, generate "
            f"{count} half-open intervals with start=(base+i*{step}+{salt})%23 "
            f"and length=1+(base+2*i+{salt})%5, insertion-sort them by start, "
            "merge overlaps, and return covered union length + base."),
        "reasoning": (
            "All interval endpoints are in [0,27], insertion sort preserves every "
            "interval, and merging adds only disjoint spans. Thus the fixed-size "
            "accumulation is SEI CERT INT32-C safe and every stage affects output."),
        "code": code,
        "testbench": (
            "#include <assert.h>\n"
            f"int {fn}(int seed);\n"
            "int main(void) {\n" + assertions + "\n    return 0;\n}\n"),
        "topic": "interval union length (phase2 algorithmic)",
    }


held_interval_union.strict_c_family_topics = (TOPIC,)
