#!/usr/bin/env python3
"""Deterministic c-models -> cmRepo package allocation (proposals only).

Produced the approved allocation in docs/reference/catalog/cmrepo-module-allocations.a36ccfcb.json.
Re-run to propose packages for new modules; output needs owner approval before the
builder (scripts/build_cmrepo_packages.py) will accept it.

Inputs: the verified import graph and the role-based seed allocation. Steps:
 1. seed corrections (model layer; strict-C entry points are generation drivers);
 2. condense SCCs (a cycle moves as one unit);
 3. push-down fixpoint: a unit imported from a lower-ranked package moves down to the lowest such
    package when every dependency of the unit already sits at or below that rank;
 4. report residual lower->higher edges (need a code split) and the checks.
Strict total ORDER (no ties) makes 'no violations' equivalent to an acyclic package graph.
"""
import collections, json, sys

if len(sys.argv) != 4:
    raise SystemExit("usage: allocate_cmrepo_packages.py <import-graph.json> <seed-allocation.json> <out.json>")
GRAPH, SEED, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
ORDER = ["c_models_core", "c_models_model", "c_models_verification", "c_models_analyzer_closure",
         "c_models_generation", "c_models_audit_reporting", "c_models_judging_admission",
         "c_models_corpus", "c_models_training", "c_models_evaluation_export",
         "c_models_operations"]
RANK = {p: i for i, p in enumerate(ORDER)}
MODEL = {f"gem_pipeline.{m}" for m in (
    "main", "tokenizer", "reasoning_envelope", "src_root_loader", "milestone1_observation",
    "authority_json", "checkpoint_metadata", "checkpoint_model_loader", "checkpoint_sidecar_validation",
    "active_prefix_contract", "normalized_metric", "model_lineage_authority", "judge_authority")}
STRICT_VERIFY_ENTRY = {f"strict_c_pipeline.{m}" for m in ("verify_my_samples", "edge_battery", "mock_server")}
# Owner-reviewable role overrides (each resolves a residual lower->higher edge by role, not by code split).
ROLE = {
    "strict_c_pipeline.sanity_probe": "c_models_generation",  # drives the teacher; not an oracle
    "gem_pipeline.checkpoint_sidecar_validation": "c_models_training",  # validates stage observations (training contract)
    "scripts.audits.build_forward_edge_runtime_resolver_candidate_report": "c_models_audit_reporting",
    "scripts.export_frontier_training": "c_models_judging_admission",  # frontier judge cluster
    "scripts.fable_token_audit": "c_models_judging_admission",
    "scripts.generate_fable_gpt55_batch": "c_models_judging_admission",
    "scripts.build_holdout_v2_thought_pilot": "c_models_judging_admission",  # holdout builders are judge inputs
    "scripts.build_holdout_v2_judge_pilot": "c_models_judging_admission",
    "scripts.select_holdout_v2_english": "c_models_judging_admission",
}

g = json.load(open(GRAPH))
seed = json.load(open(SEED))
alloc = dict(seed["modules"]) if isinstance(seed["modules"], dict) else {a["module"]: a["package"] for a in seed["modules"]}
is_test = lambda m: ".tests." in m or m.split(".")[-1].startswith("test_")

changes = []
def set_pkg(m, p, why):
    if m in alloc and alloc[m] != p:
        changes.append({"module": m, "from": alloc[m], "to": p, "why": why})
        alloc[m] = p

for m in list(alloc):
    if m in ROLE:
        set_pkg(m, ROLE[m], "role override")
    elif m in MODEL:
        set_pkg(m, "c_models_model", "model definition/contract shared by training and evaluation")

    elif m.startswith("strict_c_pipeline.") and m.count(".") == 1 and m != "strict_c_pipeline.src" and not is_test(m):
        set_pkg(m, "c_models_verification" if m in STRICT_VERIFY_ENTRY else "c_models_generation",
                "strict-C top-level entry point allocated by role")

mods = [m for m in alloc if not is_test(m)]
modset = set(mods)
deps = {m: {b for b in g["edges"].get(m, []) if b in modset and b != m} for m in mods}

# SCC condensation (only multi-module SCCs from the graph; everything else is a singleton unit).
unit_of = {m: m for m in mods}
for scc in g["strongly_connected_components"]:
    members = [m for m in scc if m in modset]
    if len(members) > 1:
        head = sorted(members)[0]
        for m in members:
            unit_of[m] = head
units = collections.defaultdict(list)
for m in mods:
    units[unit_of[m]].append(m)
# a unit takes the package of its lowest-ranked member (cycles must share one package)
for u, ms in units.items():
    p = min((alloc[m] for m in ms), key=RANK.__getitem__)
    for m in ms:
        if alloc[m] != p:
            set_pkg(m, p, "SCC member aligned to its unit's package")

udeps = {u: {unit_of[d] for m in ms for d in deps[m]} - {u} for u, ms in units.items()}
uimporters = collections.defaultdict(set)
for u, ds in udeps.items():
    for d in ds:
        uimporters[d].add(u)
upkg = {u: alloc[ms[0]] for u, ms in units.items()}

moved = True
rounds = 0
while moved:
    moved = False
    rounds += 1
    for u in sorted(units):
        lower = [upkg[i] for i in uimporters[u] if RANK[upkg[i]] < RANK[upkg[u]]]
        if not lower:
            continue
        target = min(lower, key=RANK.__getitem__)
        if all(RANK[upkg[d]] <= RANK[target] for d in udeps[u]):
            for m in units[u]:
                set_pkg(m, target, f"pushed down: imported from {target}")
            upkg[u] = target
            moved = True

residual = []
for m in mods:
    for d in deps[m]:
        if RANK[alloc[m]] < RANK[alloc[d]]:
            residual.append({"from": m, "from_package": alloc[m], "to": d, "to_package": alloc[d],
                             "blocking_deps_of_target": sorted(x for x in deps[d] if RANK[alloc[x]] > RANK[alloc[m]])[:6]})
pkg_edges = collections.Counter((alloc[m], alloc[d]) for m in mods for d in deps[m] if alloc[m] != alloc[d])
into_ops = sum(n for (a, b), n in pkg_edges.items() if b == "c_models_operations")
multi_scc = sum(1 for ms in units.values() if len({alloc[m] for m in ms}) > 1)
share = collections.Counter(alloc[m] for m in mods)
total = len(mods)
report = {
    "source_graph": GRAPH, "source_commit": g.get("source_commit"), "order_lowest_first": ORDER,
    "non_test_modules": total, "push_down_rounds": rounds, "changes": len(changes),
    "package_sizes": {p: share.get(p, 0) for p in ORDER},
    "max_share": round(max(share.values()) / total, 3), "into_operations": into_ops,
    "multi_package_sccs": multi_scc, "residual_violations": len(residual),
    "residual_by_pair": collections.Counter(f"{r['from_package']}->{r['to_package']}" for r in residual).most_common(),
}
json.dump({"report": report, "allocation": dict(sorted(alloc.items())), "changes": changes, "residual": residual,
           "package_edges": {f"{a}->{b}": n for (a, b), n in sorted(pkg_edges.items())}},
          open(OUT, "w"), indent=1)
print(json.dumps(report, indent=1))
