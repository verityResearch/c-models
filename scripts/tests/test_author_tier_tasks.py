import json
import random

import pytest

import author_tier_tasks as t
from build_tier_acceptance import project_row


def rows():
    return t.generate(11, 3, 3, 2, tiers=(2, 3, 4, 5, 6))


def test_rows_project_and_cover_every_behaviour_and_kind():
    rs = rows()
    assert {r["behavior"] for r in rs} == {"direct", "repair", "tool_trace", "clarification"}
    assert {r["family"].split("_")[2 if r["behavior"] == "clarification" else 1] for r in rs} == set(t.KINDS)
    for r in rs:
        assert project_row(r, "f", 1)[0]["candidate"]["response"].strip()


def test_orders_and_rotations_match_independent_recomputation():
    rng = random.Random(2)
    for _ in range(30):
        spec = t.build_order(rng, 4)
        steps, final = spec["compute"]()
        a = spec["args"]
        import itertools
        n = sum(1 for p in itertools.permutations(a["tasks"]) if all(p.index(x) < p.index(y) for x, y in a["edges"]))
        assert final == str(n)
        spec = t.build_rotate(rng, 4)
        xs, ks, m = spec["args"]["xs"], spec["args"]["ks"], spec["args"]["m"]
        cur = xs
        for k in ks:
            cur = cur[-k:] + cur[:-k]  # a right rotation puts position i at (i+k) mod n
        assert spec["compute"]()[1] == str(cur[m])


def test_events_final_matches_set_arithmetic():
    rng = random.Random(3)
    for _ in range(30):
        spec = t.build_events(rng, 4)
        a = spec["args"]
        ia = {n for n, s in a["A"] if a["lo"] <= s <= a["hi"]}
        ib = {n for n, s in a["B"] if a["lo"] <= s <= a["hi"]}
        short = {n: a["need"][n] - a["supply"][n] for n in ia ^ ib if a["supply"][n] < a["need"][n]}
        want = ("sufficient" if not short else "insufficient") + f"; shortfall={dict(sorted(short.items()))}"
        assert spec["compute"]()[1] == want


def test_repair_rows_have_a_wrong_first_attempt_and_json_rows_use_the_contract():
    for r in rows():
        if r["behavior"] == "repair":
            wrong, right = r["messages"][2]["content"], r["messages"][4]["content"]
            assert wrong != right and right.splitlines()[-1].startswith("Final:")
        if r["behavior"] == "clarification" and "JSON" in r["messages"][1]["content"] or \
                r["behavior"] == "clarification" and "json" in r["messages"][1]["content"].lower():
            assert set(json.loads(r["messages"][2]["content"])) == {"missing", "next_action"}


def test_cli_stamps_task_rows_with_the_requested_version(tmp_path):
    import subprocess, sys, pathlib
    here = pathlib.Path(__file__).resolve().parents[1]
    subprocess.run([sys.executable, str(here / "author_tier_rows_v2.py"), "--out", str(tmp_path), "--seed", "1",
                    "--version", "V2", "--tiers", "2", "--work-per-cell", "1", "--task-per-cell", "2",
                    "--json-clarifications-per-tier", "1", "--plain-clarifications-per-tier", "1"],
                   check=True, capture_output=True, cwd=here)
    assert sorted(p.name for p in tmp_path.glob("T*V*")) == ["T1V2", "T2V2"]
