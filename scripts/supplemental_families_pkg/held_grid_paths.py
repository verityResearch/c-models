"""Training-absent phase-2 family: bounded grid path dynamic programming."""


TOPIC = "grid path dynamic programming (phase2 algorithmic)"


def held_grid_paths(idx, complexity=0):
    """Count monotone paths through a deterministic seed-derived obstacle grid."""
    complexity = max(0, min(int(complexity), 3))
    fn = f"f_{idx}"
    n = 4 + ((idx + complexity) % 2)
    obstacle_modulus = 5 + complexity
    salt = 1 + (idx % 7)

    def reference(seed):
        base = seed % 19
        paths = [[0] * n for _ in range(n)]
        paths[0][0] = 1
        for row in range(n):
            for column in range(n):
                if row == 0 and column == 0:
                    continue
                blocked = (
                    (row * 3 + column * 5 + base + salt) % obstacle_modulus == 0
                    and not (row == n - 1 and column == n - 1)
                )
                if blocked:
                    continue
                above = paths[row - 1][column] if row else 0
                left = paths[row][column - 1] if column else 0
                paths[row][column] = above + left
        return paths[n - 1][n - 1] + base

    seeds = (-17, 0, 3, 19, 42)
    expected = [reference(seed) for seed in seeds]
    code = (
        "#include <stddef.h>\n\n"
        f"static unsigned int path_count_{idx}(unsigned int base) {{\n"
        f"    unsigned int paths[{n}][{n}] = {{ {{ 0U }} }};\n"
        "    paths[0][0] = 1U;\n"
        f"    for (size_t row = 0; row < {n}U; ++row) {{\n"
        f"        for (size_t column = 0; column < {n}U; ++column) {{\n"
        "            if (row == 0U && column == 0U) continue;\n"
        "            unsigned int marker = ((unsigned int)row * 3U +\n"
        f"                (unsigned int)column * 5U + base + {salt}U) % "
        f"{obstacle_modulus}U;\n"
        f"            if (marker == 0U && !(row == {n - 1}U && column == {n - 1}U))\n"
        "                continue;\n"
        "            unsigned int above = row == 0U ? 0U : paths[row - 1U][column];\n"
        "            unsigned int left = column == 0U ? 0U : paths[row][column - 1U];\n"
        "            paths[row][column] = above + left;\n"
        "        }\n"
        "    }\n"
        f"    return paths[{n - 1}][{n - 1}];\n"
        "}\n\n"
        f"int {fn}(int seed) {{\n"
        "    int base = seed % 19;\n"
        "    if (base < 0) base += 19;\n"
        f"    unsigned int paths = path_count_{idx}((unsigned int)base);\n"
        "    return (int)paths + base;\n"
        "}\n"
    )
    assertions = "\n".join(
        f"    assert({fn}({seed}) == {value});"
        for seed, value in zip(seeds, expected)
    )
    return {
        "instruction": (
            f"Implement int {fn}(int seed): normalize seed modulo 19, build a "
            f"{n}x{n} grid whose non-end cell (r,c) is blocked when "
            f"(3*r+5*c+base+{salt})%{obstacle_modulus} is zero, count paths "
            "from the open start to the open end using only down/right moves, "
            "and return path_count + base."),
        "reasoning": (
            "Dynamic programming visits each fixed grid cell once. The largest "
            "possible path count is bounded by a small binomial coefficient, so "
            "every addition is SEI CERT INT32-C safe and the result is load-bearing."),
        "code": code,
        "testbench": (
            "#include <assert.h>\n"
            f"int {fn}(int seed);\n"
            "int main(void) {\n" + assertions + "\n    return 0;\n}\n"),
        "topic": "grid path dynamic programming (phase2 algorithmic)",
    }


held_grid_paths.strict_c_family_topics = (TOPIC,)
