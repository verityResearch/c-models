"""Training-absent phase-2 family: bounded DAG layer analysis."""


TOPIC = "dag topological layers (phase2 algorithmic)"


def held_dag_layers(idx, complexity=0):
    """Build a seed-derived DAG and encode its layer and edge counts."""
    complexity = max(0, min(int(complexity), 3))
    fn = f"f_{idx}"
    n = 5 + ((idx + complexity) % 3)
    modulus = 4 + complexity
    salt = 1 + (idx % 5)

    def reference(seed):
        base = seed % 17
        edges = [[False] * n for _ in range(n)]
        indegree = [0] * n
        edge_count = 0
        for source in range(n):
            for target in range(source + 1, n):
                if (base + source * 3 + target * 5 + salt) % modulus == 0:
                    edges[source][target] = True
                    indegree[target] += 1
                    edge_count += 1
        remaining = n
        layers = 0
        removed = [False] * n
        while remaining:
            frontier = [node for node in range(n)
                        if not removed[node] and indegree[node] == 0]
            if not frontier:
                raise AssertionError("forward-only graph cannot contain a cycle")
            layers += 1
            for node in frontier:
                removed[node] = True
                remaining -= 1
                for target in range(n):
                    if edges[node][target]:
                        indegree[target] -= 1
        return layers * 10 + edge_count + base

    seeds = (-17, 0, 3, 19, 42)
    expected = [reference(seed) for seed in seeds]
    code = (
        "#include <stddef.h>\n\n"
        f"static unsigned int dag_score_{idx}(unsigned int base) {{\n"
        f"    int edge[{n}][{n}] = {{ {{ 0 }} }};\n"
        f"    int indegree[{n}] = {{ 0 }};\n"
        f"    int removed[{n}] = {{ 0 }};\n"
        "    unsigned int edge_count = 0U;\n"
        f"    for (size_t source = 0; source < {n}U; ++source) {{\n"
        f"        for (size_t target = source + 1U; target < {n}U; ++target) {{\n"
        "            unsigned int marker = (base + (unsigned int)source * 3U +\n"
        f"                (unsigned int)target * 5U + {salt}U) % {modulus}U;\n"
        "            if (marker == 0U) {\n"
        "                edge[source][target] = 1;\n"
        "                ++indegree[target];\n"
        "                ++edge_count;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        f"    int remaining = {n};\n"
        "    unsigned int layers = 0U;\n"
        "    while (remaining > 0) {\n"
        f"        int frontier[{n}] = {{ 0 }};\n"
        "        int found = 0;\n"
        f"        for (size_t node = 0; node < {n}U; ++node) {{\n"
        "            if (!removed[node] && indegree[node] == 0) {\n"
        "                frontier[node] = 1;\n"
        "                ++found;\n"
        "            }\n"
        "        }\n"
        "        if (found == 0) return 0U;\n"
        "        ++layers;\n"
        f"        for (size_t node = 0; node < {n}U; ++node) {{\n"
        "            if (!frontier[node]) continue;\n"
        "            removed[node] = 1;\n"
        "            --remaining;\n"
        f"            for (size_t target = 0; target < {n}U; ++target)\n"
        "                if (edge[node][target]) --indegree[target];\n"
        "        }\n"
        "    }\n"
        "    return layers * 10U + edge_count;\n"
        "}\n\n"
        f"int {fn}(int seed) {{\n"
        "    int base = seed % 17;\n"
        "    if (base < 0) base += 17;\n"
        f"    unsigned int score = dag_score_{idx}((unsigned int)base);\n"
        "    return (int)score + base;\n"
        "}\n"
    )
    assertions = "\n".join(
        f"    assert({fn}({seed}) == {value});"
        for seed, value in zip(seeds, expected)
    )
    return {
        "instruction": (
            f"Implement int {fn}(int seed): normalize seed modulo 17, build a "
            f"{n}-vertex forward-only DAG with an edge i->j exactly when "
            f"(base+3*i+5*j+{salt})%{modulus} is zero, then return "
            "10*topological_layer_count + edge_count + base."),
        "reasoning": (
            "All edges point from a lower to a higher vertex, so Kahn layers "
            "must terminate. Vertex, edge, and score bounds are fixed and small, "
            "satisfying SEI CERT INT32-C; every helper result affects the return."),
        "code": code,
        "testbench": (
            "#include <assert.h>\n"
            f"int {fn}(int seed);\n"
            "int main(void) {\n" + assertions + "\n    return 0;\n}\n"),
        "topic": "dag topological layers (phase2 algorithmic)",
    }


held_dag_layers.strict_c_family_topics = (TOPIC,)
