#!/usr/bin/env python3
"""Read-only end-to-end dedupe verification of a built tier dataset (e.g. base-candidate3).

Measures; never modifies. Imports the builder's own key functions (problem_key, normalized_response,
_shingles) from a cmSamples checkout so the checks test what the builder actually does, and recomputes
everything else independently. Usage:
    dedupe_verify.py <dataset_dir> --cmsamples ~/cmSamples [--out report.json]
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import sys
from pathlib import Path


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def load_jsonl(p: Path):
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def tree_sha(root: Path) -> str:
    """sha256 over sorted 'relpath\0sha256(file)' lines for every file in the dataset dir."""
    lines = [f"{p.relative_to(root)}\0{sha(p.read_bytes())}" for p in sorted(root.rglob("*")) if p.is_file()]
    return sha("\n".join(lines).encode())

def git_head(path: Path):
    import subprocess
    r = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True)
    return r.stdout.strip() or None


def user_text(row):
    return " ".join(m.get("content") or "" for m in row["messages"] if m.get("role") == "user")


def target_text(row):
    return "\n".join(str(row["messages"][i].get("content") or "") for i in row.get("target_turn_indices") or [])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset_pos", nargs="?", type=Path, metavar="dataset")
    ap.add_argument("--dataset", type=Path, help="dataset dir (same as the positional)")
    ap.add_argument("--print-dataset-sha", action="store_true",
                    help="print only the dataset dir sha256 (sorted 'relpath\\0sha256(file)' lines) and exit")
    ap.add_argument("--cmsamples", type=Path, default=Path.home() / "cmSamples")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--threshold", type=float, default=0.8)
    a = ap.parse_args(argv)
    a.dataset = a.dataset or a.dataset_pos
    if a.dataset is None:
        ap.error("a dataset dir is required")
    sys.path.insert(0, str(a.cmsamples / "tools"))
    import build_teacher_datasets_from_release as B  # read-only use of the builder's key functions

    D = a.dataset
    if a.print_dataset_sha:
        print(tree_sha(D))
        return 0
    m = json.loads((D / "manifest.json").read_text())
    R: dict = {"dataset": str(D), "checks": {}}


    def check(name, ok, **detail):
        R["checks"][name] = {"pass": bool(ok), **detail}

    # --- 1. Binding: every hash in the manifest recomputes ---------------------------------------------------
    for dom, info in m["domains"].items():
        check(f"{dom}.corpus_sha256", sha((D / dom / "corpus.jsonl").read_bytes()) == info["corpus_sha256"])
        check(f"{dom}.train_sha256", sha((D / dom / "train.jsonl").read_bytes()) == info["train_sha256"])
    # Mirror the builder: only report keys present in the manifest are hashed (base-candidate4 dropped the
    # eval near_duplicate_report with the discarded eval split; base-candidate3 still had it).
    declared = m.get("dedupe_hash_keys")
    if declared is not None:   # a manifest that declares its hashed keys is verified against exactly that declaration
        hashed = {k: m.get(k, {}) for k in declared}
    else:
        hashed = {"dedupe_report": m["dedupe_report"],
                  "train_near_duplicate_report": m.get("train_near_duplicate_report", {}),
                  "extra_rows": m.get("extra_rows", {})}
        if "near_duplicate_report" in m:
            hashed["near_duplicate_report"] = m["near_duplicate_report"]
    rep = sha(json.dumps(hashed, sort_keys=True, separators=(",", ":")).encode())
    check("dedupe_report_sha256", rep == m["dedupe_report_sha256"])

    # --- 1b. Exclusion list (D-20261002-69): present, hashed, the file matches, and none of its ids is in the dataset -------
    excluded_ids: set = set()
    ex_keys = sorted(k for k in m if re.fullmatch(r"exclusions(_\d+)?", k))
    for k in ex_keys:
        ex = m[k]
        p = Path(ex["path"])
        p = p if p.is_absolute() else Path(__file__).resolve().parents[1] / p
        exists = p.is_file()
        check(f"{k}.file_sha256", exists and sha(p.read_bytes()) == ex["sha256"], path=str(p))
        ids_here = set(json.loads(p.read_text())["sample_ids"]) if exists else set()
        excluded_ids |= ids_here
        check(f"{k}.count", len(ids_here) == ex["count"], listed=len(ids_here), declared=ex["count"])
        check(f"{k}.in_hash", k in (declared or []))
    ex = bool(ex_keys)

    for dom, info in m["domains"].items():
        train = load_jsonl(D / dom / "train.jsonl")
        corpus = load_jsonl(D / dom / "corpus.jsonl")
        detail = {r["sample_id"]: r for r in info["rows_detail"]}
        signed = [r for r in train if r.get("provenance") != "unsigned_candidate"]
        extra = [r for r in train if r.get("provenance") == "unsigned_candidate"]
        P = f"{dom}."

        if ex:
            present = sorted({r["id"] for r in train} & excluded_ids) + sorted({r["sample_id"] for r in corpus} & excluded_ids)
            check(P + "no_excluded_rows", not present, present=present[:10])

        # --- 2. Identity: no repeated ids, content keys, payloads or exact training rows --------------------
        ids = collections.Counter(r["id"] for r in train)
        check(P + "unique_ids", max(ids.values()) == 1, repeated=[k for k, n in ids.items() if n > 1][:10])
        ck = collections.Counter(r["content_key"] for r in info["rows_detail"])
        check(P + "unique_content_key", max(ck.values()) == 1, repeated=sum(n - 1 for n in ck.values()))
        check(P + "corpus_matches_signed_train", [c["sample_id"] for c in corpus] == [r["id"] for r in signed])
        payload_ok = all(sha(c["payload"].encode()) == c["sample_sha256"] for c in corpus)
        check(P + "payload_sha_matches", payload_ok)
        exact = collections.Counter(json.dumps(r["messages"], sort_keys=True) for r in train)
        check(P + "no_exact_duplicate_rows", max(exact.values()) == 1, extra_copies=sum(n - 1 for n in exact.values()))
        if extra:
            R.setdefault("notes", []).append(f"{dom}: {len(extra)} unsigned extra rows; rows_sha256 recompute needs the "
                                             "builder's raw pool rows (not reconstructible from train.jsonl alone)")

        # --- 3. Caps honoured on what was actually emitted (signed AND extra rows) ---------------------------
        cap = m["dedupe_report"][dom]
        fam = collections.Counter(detail[r["id"]]["family_key"] for r in signed)
        check(P + "family_cap_signed", max(fam.values()) <= cap["family_cap"] or dom == "strict_c",
              max=max(fam.values()), cap=cap["family_cap"])
        probs = collections.Counter(B.problem_key(r["messages"]) for r in train)
        if dom == "teacher":
            check(P + "problem_cap_all_rows", max(probs.values()) <= cap["problem_cap"],
                  max=max(probs.values()), cap=cap["problem_cap"],
                  over=sum(1 for n in probs.values() if n > cap["problem_cap"]))
        cat = lambda r: r["id"].split("/")[1] if r.get("provenance") != "unsigned_candidate" else "extra:" + r.get("family", "?")
        resp_signed = collections.Counter((cat(r), B.normalized_response(r["messages"], r["target_turn_indices"])) for r in signed)
        check(P + "response_cap_signed", max(resp_signed.values()) <= cap["response_cap"], max=max(resp_signed.values()))
        resp_all = collections.Counter(B.normalized_response(r["messages"], r["target_turn_indices"]) for r in train)
        resp_extra = collections.Counter(B.normalized_response(r["messages"], r["target_turn_indices"]) for r in extra)
        check(P + "response_cap_extra_rows", not extra or max(resp_extra.values()) <= cap["response_cap"],
              rows=len(extra), distinct=len(resp_extra), max=max(resp_extra.values(), default=0),
              top=[[k[:90], n] for k, n in resp_extra.most_common(3)])
        # The builder's cap is per (category, normalised response); extras count under the category they join.
        excat = lambda r: cat(r) if r.get("provenance") != "unsigned_candidate" else "strict-c-clarification"
        resp_joint = collections.Counter((excat(r), B.normalized_response(r["messages"], r["target_turn_indices"])) for r in train)
        check(P + "response_cap_joint_per_category", max(resp_joint.values()) <= cap["response_cap"],
              max=max(resp_joint.values()))
        R.setdefault("notes", []).append(f"{dom}: max copies of one normalised response across ALL categories = "
                                         f"{max(resp_all.values())} (informational; the cap is per category)")

        # --- 4. problem_key distinctness per family ------------------------------------------------------------
        per_cat = collections.defaultdict(list)
        for r in train:
            per_cat[cat(r)].append(B.problem_key(r["messages"]))
        R.setdefault("problem_key_by_category", {})[dom] = {
            c: {"rows": len(v), "distinct_problem_keys": len(set(v)), "ratio": round(len(set(v)) / len(v), 3)}
            for c, v in sorted(per_cat.items())}

        # --- 5. Train-vs-train near duplicates: exhaustive, then classify each pair ---------------------------
        sh = [B._shingles(user_text(r)) for r in train]
        resp = [B.normalized_response(r["messages"], r["target_turn_indices"]) for r in train]
        raw_resp = [re.sub(r"\s+", " ", target_text(r)).strip().lower() for r in train]
        inv = collections.defaultdict(list)
        for i, s in enumerate(sh):
            for g in s:
                inv[g].append(i)
        pairs = set()
        for i, s in enumerate(sh):
            cnt = collections.Counter()
            for g in s:
                if len(inv[g]) > 2000:  # stop-shingle: still exact because Jaccard is recomputed below
                    pass
                for j in inv[g]:
                    if j > i:
                        cnt[j] += 1
            for j, inter in cnt.items():
                if inter / (len(s) + len(sh[j]) - inter) >= a.threshold:
                    pairs.add((i, j))
        parent = list(range(len(train)))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        for i, j in pairs:
            parent[find(i)] = find(j)
        sizes = collections.Counter(find(i) for i in range(len(train)))
        clusters = [n for n in sizes.values() if n > 1]
        kinds = collections.Counter()
        for i, j in pairs:
            if raw_resp[i] == raw_resp[j]:
                same_user = re.sub(r"\s+", " ", user_text(train[i])).strip().lower() == \
                    re.sub(r"\s+", " ", user_text(train[j])).strip().lower()
                # identical answer AND identical prompt (case/space only) = true duplicate; identical answer to a
                # prompt with different numbers is usually a templated reply (e.g. a clarification), not a duplicate
                kinds["true_duplicate" if same_user else "same_answer_different_prompt"] += 1
            elif resp[i] == resp[j]:
                kinds["same_answer_modulo_digits"] += 1  # template twin: numbers differ, answer shape same
            else:
                kinds["different_answer"] += 1           # hard negative: similar prompt, different correct answer
        reported = m.get("train_near_duplicate_report", {}).get(dom, {})
        check(P + "train_near_dup_report_matches_exhaustive",
              reported.get("clusters") == len(clusters) and reported.get("rows_in_clusters") == sum(clusters),
              exhaustive={"pairs": len(pairs), "clusters": len(clusters), "rows_in_clusters": sum(clusters),
                          "largest": max(clusters, default=1)},
              reported={k: reported.get(k) for k in ("clusters", "rows_in_clusters", "largest_cluster")})
        R.setdefault("near_dup_pair_kinds", {})[dom] = dict(kinds)

        # --- 6. Old (discarded) evals must not ship in a candidate base ---------------------------------------
        check(P + "no_discarded_eval_set_shipped", not (D / dom / "eval.jsonl").exists(),
              note="owner discarded all frozen evals 2026-10-04; any NEW eval needs a content-based leakage check")

    checks = [{"id": k, "passed": c["pass"], "detail": {x: y for x, y in c.items() if x != "pass"}} for k, c in R["checks"].items()]
    report = {"schema_version": "cmsamples-dedupe-verify/1",
              "checks": checks,
              "all_passed": all(c["passed"] for c in checks),
              "failed": [c["id"] for c in checks if not c["passed"]],
              "dataset_sha256": tree_sha(D),
              "manifest_sha256": sha((D / "manifest.json").read_bytes()),
              "tool_commit": {"runner": git_head(Path(__file__).resolve().parent), "cmsamples": git_head(a.cmsamples)},
              "params": {"threshold": a.threshold, "dataset": str(D), "cmsamples": str(a.cmsamples)},
              "measurements": {k: R[k] for k in ("problem_key_by_category", "near_dup_pair_kinds", "notes") if k in R}}
    out = json.dumps(report, indent=1, ensure_ascii=False)
    (a.out.write_text(out + "\n") if a.out else print(out))
    if a.out:
        print(json.dumps({"all_passed": report["all_passed"], "failed": report["failed"]}, indent=1))
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
