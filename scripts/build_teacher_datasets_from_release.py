#!/usr/bin/env python3
"""Build teacher training datasets from a signed accepted-corpus training release.

For each domain this writes:
  <domain>/corpus.jsonl  - the release rows themselves, byte-for-byte (one per line), for
                           modelwire record-run to verify and content-bind;
  <domain>/train.jsonl   - the same rows rendered as chat for scripts/train_gpu_teachers.py;
  manifest.json          - release manifest sha, and per chat row: release id, original record
                           sha256, acceptance binding, corpus line sha256.
Only rows with training_eligible true are used; nothing is invented or repaired.

    python3 scripts/build_teacher_datasets_from_release.py --release <release dir> --out <dir>
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import subprocess
import json
from pathlib import Path

SYSTEM = {
    "english": "You are the English-reasoning teacher. Reason exactly from the stated premises and give the "
               "requested answer plainly.",
    "smart_contract": "You are the smart-contract teacher. Reason exactly from the given Solidity source or EVM bytecode, "
                      "show the checkable steps, then give the requested answer plainly.",
    "strict_c": "You are the strict-C teacher. Explain the reasoning, then give one complete C11 implementation "
                "that compiles warning-free under -std=c11 -Wall -Wextra -Werror -pedantic.",
}


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def chat(domain: str, candidate: dict) -> list[dict]:
    if domain in ("english", "smart_contract"):
        answer = candidate["response"]
    else:
        answer = f"{candidate['evidence'].strip()}\n\n```c\n{candidate['code'].rstrip()}\n```"
    return [{"role": "system", "content": SYSTEM[domain]},
            {"role": "user", "content": candidate["instruction"]},
            {"role": "assistant", "content": answer}]


def tier_chat(domain: str, candidate: dict) -> tuple[list[dict], list[int]]:
    """Teacher: system + turns + target turn. Judge: task/solve/candidate/review, targets on both assistant turns."""
    if domain == "teacher":
        target = {"role": "assistant", "content": candidate["response"]}
        if "tool_calls" in candidate:
            target["tool_calls"] = candidate["tool_calls"]
        messages = [{"role": "system", "content": candidate["system"]}, *candidate["turns"], target]
        return messages, [len(messages) - 1]
    review = candidate["review"]
    messages = [{"role": "system", "content": candidate["system"]},
                {"role": "user", "content": candidate["task"]},
                {"role": "assistant", "content": candidate["independent_solve"]},
                {"role": "user", "content": candidate["candidate_answer"]},
                {"role": "assistant", "content": review}]
    return messages, [2, 4]


def normalized_response(messages, targets) -> str:
    """The trained target text with case, whitespace and digits normalized: rows whose answers are the same sentence
    with different numbers count as one answer."""
    import re
    text = "\n".join(str(messages[i].get("content") or "") for i in targets)
    return re.sub(r"\d+", "N", re.sub(r"\s+", " ", text).strip().lower())


SHOW_STEPS_LINE = "Show each step on its own line, then finish with 'Final: <answer>'."
JSON_ASK_LINES = ('Return JSON with keys "missing" and "next_action".', "Answer in JSON with the keys missing and next_action.",
                  'Respond only with JSON of the form {"missing": ..., "next_action": ...}.',
                  "If something is missing, reply as JSON: missing and next_action.")


def problem_key(messages) -> str:
    """One key per base problem across its variants (D-20261002-52). Program text: everything before the question line,
    with only NUMBERED IDENTIFIERS blanked (f_12 and f_7 are one program renamed) while constants, signs and bounds stay,
    so 'weights 2,5,8' and '1,4,7' stay different problems. The JSON-asking suffix, the show-your-steps suffix and the
    behaviour are not part of the key, so a problem's clarification twins and its direct/repair/tool-trace rows share it."""
    import re
    norm = lambda x: re.sub(r"\s+", " ", x).strip().lower()
    text = next((m.get("content") or "" for m in messages if m.get("role") == "user"), "")
    text = re.split(r" what does f_\w+\(", norm(text), maxsplit=1)[0]   # normalise FIRST, then cut at the normalised question line
    for ask in JSON_ASK_LINES + (SHOW_STEPS_LINE,):
        text = text.replace(" " + norm(ask), "").replace(norm(ask), "")
    return re.sub(r"\b[a-z_][a-z0-9_]*?_\d+\b", lambda m: re.sub(r"\d+$", "N", m.group()), text).strip()


def _shingles(text: str, k: int = 5) -> set:
    import re
    words = re.sub(r"\d+", "N", re.sub(r"\s+", " ", text).strip().lower()).split(" ")
    if len(words) <= k:
        return {" ".join(words)}
    return {" ".join(words[i:i + k]) for i in range(len(words) - k + 1)}


def near_duplicate_report(train_rows, eval_rows, threshold=0.8) -> dict:
    """Report-only train-versus-eval check: per eval row, an exact match after digits are blanked, or a train row with
    shingle Jaccard >= threshold on the user text or on the assistant text. Brute force; the inputs are a few thousand rows."""
    import re

    def view(row):
        user = " ".join(m.get("content") or "" for m in row["messages"] if m.get("role") == "user")
        targets = row.get("target_turn_indices") or []
        asst = " ".join(str(row["messages"][i].get("content") or "") for i in targets)
        return user, asst

    blank = lambda t: re.sub(r"\d+", "N", re.sub(r"\s+", " ", t).strip().lower())
    train = [view(r) for r in train_rows]
    t_user = [_shingles(u) for u, _ in train]
    t_asst = [_shingles(a) for _, a in train]
    blank_user = {blank(u) for u, _ in train}
    blank_asst = {blank(a) for _, a in train}
    flagged, exact_blank = [], 0
    for row in eval_rows:
        u, a = view(row)
        su, sa = _shingles(u), _shingles(a)
        is_exact = blank(u) in blank_user or blank(a) in blank_asst
        jac = lambda x, y: len(x & y) / len(x | y) if x and y else 0.0
        near = any(jac(su, t) >= threshold for t in t_user) or any(jac(sa, t) >= threshold for t in t_asst)
        exact_blank += is_exact
        if is_exact or near:
            flagged.append({"id": row.get("id"), "digits_blanked_exact": is_exact, "near_duplicate": near})
    return {"threshold": threshold, "eval_rows": len(eval_rows), "train_rows": len(train_rows),
            "eval_rows_with_digits_blanked_exact_match": exact_blank, "eval_rows_flagged": len(flagged),
            "flagged": flagged[:50], "policy": "report only; nothing is removed or rebuilt"}


def train_near_duplicate_report(train_rows, threshold=0.8) -> dict:
    """Report-only train-versus-train check on the user text: clusters of rows whose five-word-shingle Jaccard is at least
    `threshold`. MinHash (64 values, 16 bands of 4) proposes candidate pairs, the exact Jaccard decides; nothing is removed."""
    import hashlib

    def view(row):
        return " ".join(m.get("content") or "" for m in row["messages"] if m.get("role") == "user")

    shingles = [_shingles(view(r)) for r in train_rows]
    seeds = [int.from_bytes(hashlib.blake2b(bytes([i]), digest_size=8).digest(), "big") for i in range(64)]
    sig = []
    for sh in shingles:
        hs = [int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "big") for s in sh]
        sig.append([min(h ^ sd for h in hs) for sd in seeds])
    buckets = collections.defaultdict(list)
    for i, s in enumerate(sig):
        for b in range(16):
            buckets[(b, tuple(s[b * 4:(b + 1) * 4]))].append(i)
    parent = list(range(len(train_rows)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    checked = set()
    for members in buckets.values():
        for ai in range(len(members)):
            for bi in range(ai + 1, min(len(members), ai + 60)):
                i, j = members[ai], members[bi]
                if (i, j) in checked:
                    continue
                checked.add((i, j))
                u = shingles[i] | shingles[j]
                if u and len(shingles[i] & shingles[j]) / len(u) >= threshold:
                    parent[find(i)] = find(j)
    sizes = collections.Counter(find(i) for i in range(len(train_rows)))
    clusters = [n for n in sizes.values() if n > 1]
    return {"threshold": threshold, "train_rows": len(train_rows), "clusters": len(clusters),
            "rows_in_clusters": sum(clusters), "share_in_clusters": round(sum(clusters) / max(1, len(train_rows)), 4),
            "largest_cluster": max(clusters, default=1), "policy": "report only; nothing is removed"}


def select_extra_rows(extra_dir: Path, base_count: int, share: float, role_cap: float, taken_problems: set,
                      responses=None, response_cap: int = 0, category: str = "strict-c-clarification",
                      problems=None, problem_cap: int = 0):
    """Unsigned candidate rows (D-20261002-54) added to the teacher mix so they make up `share` of the final train set.
    Deterministic: round-robin over roles (family) in sha256(id) order, no role above `role_cap` of the added rows, rows whose
    problem_key already appears in the base dropped. Returns (rows, report)."""
    pool = [json.loads(l) for p in sorted(extra_dir.glob("T*V*/strict-c-teacher/train.jsonl")) for l in p.read_text().splitlines() if l.strip()]
    want = round(share * base_count / (1 - share))
    cap = int(role_cap * want)
    by_role, collided = collections.defaultdict(list), 0
    for r in sorted(pool, key=lambda r: hashlib.sha256(r["id"].encode()).hexdigest()):
        if not problem_cap and problem_key(r["messages"]) in taken_problems:   # no cap given: a problem already in the base is dropped
            collided += 1
            continue
        by_role[r["family"]].append(r)
    chosen, used, capped = [], collections.Counter(), 0
    responses = collections.Counter() if responses is None else responses
    problems = collections.Counter() if problems is None else problems
    while len(chosen) < want:
        progressed = False
        for role in sorted(by_role):
            while len(chosen) < want and by_role[role] and used[role] < cap:
                candidate = by_role[role].pop(0)
                if problem_cap:                                          # the problem cap holds for the whole train set too
                    pkey = problem_key(candidate["messages"])
                    if problems[pkey] >= problem_cap:
                        collided += 1
                        continue
                key = (category, normalized_response(candidate["messages"], candidate["target_turn_indices"]))
                if response_cap and responses[key] >= response_cap:   # the response cap holds for the whole train set
                    capped += 1
                    continue
                responses[key] += 1
                if problem_cap:
                    problems[pkey] += 1
                chosen.append(candidate)
                used[role] += 1
                progressed = True
                break
        if not progressed:
            break
    chosen.sort(key=lambda r: r["id"])
    return chosen, {"pool": len(pool), "problem_key_collisions_with_base": collided, "wanted": want, "added": len(chosen),
                    "skipped_by_response_cap": capped, "role_cap_rows": cap, "by_role": dict(sorted(used.items())), "status": "unsigned candidate rows; not filed"}


def build_from_cmsamples(a) -> int:
    """English and tier domains capped at --english-family-cap per family_key (lowest sample_id first);
    strict_c exact. Tier eval-split rows (independent_evaluation_eligible) go to <domain>/eval.jsonl only."""
    from cmsamples_index import load_index, read_payload
    idx = load_index(a.cmsamples)
    head = subprocess.run(["git", "-C", str(a.cmsamples), "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=True).stdout.strip()
    out = {"eval_split": "discarded by the owner (2026-10-04, confirmed 2026-10-05): not built, not reused", "cmsamples_commit": head, "catalog_sha256": sha((a.cmsamples / "catalog" / "catalog.jsonl").read_bytes()),
           "english_family_cap": a.english_family_cap, "domains": {}}
    a.out.mkdir(parents=True)
    seen = collections.Counter()
    out["dedupe_report"] = {}
    excluded, exclusion_keys = {}, []
    for n, path in enumerate(a.exclude_ids or [], 1):
        excl = json.loads(path.read_text())
        key = "exclusions" if n == 1 else f"exclusions_{n}"
        exclusion_keys.append(key)
        out[key] = {"path": path.as_posix(), "sha256": sha(path.read_bytes()), "count": len(set(excl["sample_ids"])),
                    "decision": excl.get("decision"), "reason": excl.get("reason"), "removed": {}}
        for sid in excl["sample_ids"]:
            excluded.setdefault(sid, key)          # a row in two lists is counted under the first
    for domain in a.domains:
        report = {"family_cap": a.english_family_cap, "response_cap": a.response_cap, "problem_cap": a.problem_cap,
                  "removed_by_family_cap": 0, "removed_by_response_cap": 0, "removed_by_problem_cap": 0}
        problems = collections.Counter()
        responses = collections.Counter()
        (a.out / domain).mkdir()
        corpus, train, rows = [], [], []
        for row in sorted((r for r in idx.rows if r["domain"] == domain and r["training_eligible"] is True),
                          key=lambda r: r["sample_id"]):
            if row["sample_id"] in excluded:   # left out of this build only; counted nowhere, caps unaffected
                removed = out[excluded[row["sample_id"]]]["removed"]
                removed[domain] = removed.get(domain, 0) + 1
                continue
            if domain != "strict_c":
                seen[row["family_key"]] += 1
                if seen[row["family_key"]] > a.english_family_cap:
                    report["removed_by_family_cap"] += 1
                    continue
            payload = read_payload(a.cmsamples, row, a.gpg_home)
            body = json.loads(payload)
            cand = body["candidate"]
            card = body.get("training_card")
            if card is not None:  # standalone signed card: the training row is exactly what was signed
                if card.get("schema") != "cmsamples-training-card/1" or card.get("use") != "train":
                    raise SystemExit(f"{row['sample_id']}: training card is not a train card")
                messages, targets = card["messages"], card["target_turn_indices"]
                if domain in ("teacher", "judge"):
                    import tier_judge_view
                    tier_judge_view.validate(domain, cand)
            elif domain in ("teacher", "judge"):
                import tier_judge_view
                tier_judge_view.validate(domain, cand)
                messages, targets = tier_chat(domain, cand)
            else:
                need = ["instruction", "response"] if domain == "english" else ["instruction", "code", "evidence"]
                if any(not isinstance(cand.get(f), str) or not cand[f].strip() for f in need):
                    raise SystemExit(f"{row['sample_id']}: missing one of {need}")
                messages, targets = chat(domain, cand), [2]
            if a.problem_cap and domain == "teacher":
                problems[problem_key(messages)] += 1
                if problems[problem_key(messages)] > a.problem_cap:  # twins and variants of one problem count once
                    report["removed_by_problem_cap"] += 1
                    continue
            if a.response_cap and domain in ("teacher", "judge"):
                key = (row.get("category"), normalized_response(messages, targets))
                responses[key] += 1
                if responses[key] > a.response_cap:  # near-identical answers inflate one behaviour's weight
                    report["removed_by_response_cap"] += 1
                    continue
            # Exact clear-signed payload, so sha256(payload utf-8) == catalog sample_sha256.
            corpus.append(json.dumps({"sample_id": row["sample_id"], "path": row["path"],
                                      "sample_sha256": row["sample_sha256"],
                                      "payload": payload.decode("utf-8")}, ensure_ascii=False).encode())
            train.append(json.dumps({"id": row["sample_id"], "domain": domain, "partition": "train",
                                     "training_eligible": True, "messages": messages,
                                     "target_turn_indices": targets}, ensure_ascii=False).encode())
            rows.append({"sample_id": row["sample_id"], "path": row["path"], "sample_sha256": row["sample_sha256"],
                         "content_key": row["content_key"], "family_key": row["family_key"], "source": row["source"]})
        if domain == "teacher" and a.extra_train:
            taken = {problem_key(json.loads(x)["messages"]) for x in train}
            extra, extra_report = select_extra_rows(a.extra_train, len(train), a.extra_share, a.extra_role_cap, taken, responses, a.response_cap,
                                                  problems=problems, problem_cap=a.problem_cap)
            for r in extra:
                train.append(json.dumps({"id": r["id"], "domain": domain, "partition": "train", "training_eligible": True,
                                         "provenance": "unsigned_candidate", "family": r["family"], "messages": r["messages"],
                                         "target_turn_indices": r["target_turn_indices"]}, ensure_ascii=False).encode())
            extra_report["share_achieved"] = round(len(extra) / len(train), 4)
            extra_report["rows_sha256"] = sha(b"\n".join(json.dumps(r, sort_keys=True).encode() for r in extra))
            out["extra_rows"] = extra_report
        (a.out / domain / "corpus.jsonl").write_bytes(b"\n".join(corpus) + b"\n")
        (a.out / domain / "train.jsonl").write_bytes(b"\n".join(train) + b"\n")
        if domain in ("teacher", "judge"):
            out.setdefault("train_near_duplicate_report", {})[domain] = train_near_duplicate_report([json.loads(x) for x in train])
        out["dedupe_report"][domain] = report
        out["domains"][domain] = {"rows": len(rows), "corpus_sha256": sha((a.out / domain / "corpus.jsonl").read_bytes()),
                                  "train_sha256": sha((a.out / domain / "train.jsonl").read_bytes()),
                                  "rows_detail": rows}
    # One field a governance layer can bind: the hash of every dedupe decision and report this build made.
    # `dedupe_hash_keys` declares exactly which top-level manifest keys are hashed (a missing key counts as {}).
    out["dedupe_hash_keys"] = ["dedupe_report", "train_near_duplicate_report", "extra_rows"] + exclusion_keys
    out["dedupe_report_sha256"] = sha(json.dumps({k: out.get(k, {}) for k in out["dedupe_hash_keys"]},
                                                 sort_keys=True, separators=(",", ":")).encode())
    (a.out / "manifest.json").write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps({d: {k: v for k, v in x.items() if k != "rows_detail"} for d, x in out["domains"].items()}))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--release", type=Path, help="signed training release dir (superseded by --cmsamples)")
    src.add_argument("--cmsamples", type=Path, help="cmSamples clone (canonical, D-20261002-10)")
    ap.add_argument("--english-family-cap", type=int, default=5,
                    help="per-family_key cap for english, teacher and judge (D-20261002-14)")
    ap.add_argument("--response-cap", type=int, default=0,
                    help="teacher/judge only: max rows per (category, normalized target response); 0 = off (D-20261002-50)")
    ap.add_argument("--problem-cap", type=int, default=0,
                    help="teacher only: max rows per base problem across variants (see problem_key); 0 = off (D-20261002-52)")
    ap.add_argument("--extra-train", type=Path, help="unsigned candidate rows laid out as <dir>/T<n>V<m>/strict-c-teacher/train.jsonl")
    ap.add_argument("--extra-share", type=float, default=0.12, help="share of the final teacher train set for --extra-train rows")
    ap.add_argument("--extra-role-cap", type=float, default=0.25, help="largest share of the added rows one role may take")
    ap.add_argument("--exclude-ids", type=Path, nargs="+", help="JSON files with a sample_ids list each: signed rows left out of this build only (the catalogue is unchanged); the first list is manifest key `exclusions`, the next `exclusions_2`, ...")
    ap.add_argument("--domains", nargs="+", default=["english", "strict_c"],
                    choices=["english", "strict_c", "teacher", "judge"])
    ap.add_argument("--gpg-home", help="GnuPG home holding the cmSamples public keys")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"{a.out} exists")
    if a.cmsamples:
        return build_from_cmsamples(a)
    manifest_bytes = (a.release / "manifest.json").read_bytes()
    lines = (a.release / "samples.jsonl").read_bytes().splitlines()
    out = {"release": str(a.release), "release_manifest_sha256": sha(manifest_bytes),
           "release_samples_sha256": sha((a.release / "samples.jsonl").read_bytes()), "domains": {}}
    a.out.mkdir(parents=True)
    for domain in ("english", "strict_c"):
        (a.out / domain).mkdir()
        corpus, train, rows = [], [], []
        for raw in lines:
            row = json.loads(raw)
            if row.get("domain") != domain or row.get("training_eligible") is not True:
                continue
            for field in (["instruction", "response"] if domain == "english" else ["instruction", "code", "evidence"]):
                if not isinstance(row["candidate"].get(field), str) or not row["candidate"][field].strip():
                    raise SystemExit(f"{row['id']}: missing {field}")
            corpus.append(raw)
            train.append(json.dumps({"id": row["id"], "domain": domain, "partition": "train",
                                     "training_eligible": True, "messages": chat(domain, row["candidate"]),
                                     "target_turn_indices": [2]}, ensure_ascii=False).encode())
            rows.append({"id": row["id"], "original_record_sha256": row.get("original_record_sha256"),
                         "acceptance_binding": row.get("acceptance_binding"), "corpus_line_sha256": sha(raw)})
        (a.out / domain / "corpus.jsonl").write_bytes(b"\n".join(corpus) + b"\n")
        (a.out / domain / "train.jsonl").write_bytes(b"\n".join(train) + b"\n")
        out["domains"][domain] = {"rows": len(rows),
                                  "corpus_sha256": sha((a.out / domain / "corpus.jsonl").read_bytes()),
                                  "train_sha256": sha((a.out / domain / "train.jsonl").read_bytes()),
                                  "rows_detail": rows}
    (a.out / "manifest.json").write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps({d: {k: v for k, v in x.items() if k != "rows_detail"} for d, x in out["domains"].items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
