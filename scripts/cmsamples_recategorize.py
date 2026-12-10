#!/usr/bin/env python3
"""Re-categorise filed cmSamples rows in place (owner decision 2026-10-09, cmDev session; D-20261002-122).

    python3 scripts/cmsamples_recategorize.py --repo ~/cmSamples --key <fpr> [--measure-only] [--apply]

Two moves, identity unchanged (content_key, family_key, status, provenance, training_card, training_eligible and the
tier binding are byte-for-byte the same; only domain, category, sample_id and the file path change):
  * domain `teacher` splits by target: teacher/strict-c-<mode> -> strict_c/teacher-<mode>, teacher/english-<mode> ->
    english/teacher-<mode>. The `teacher` domain is then reserved for domain-agnostic sample-writing rows.
    Cross-domain dedupe (owner option b): a moved strict-C teacher row whose (code, testbench) equals a filed strict_c
    row's, or a moved English teacher row whose first user turn equals a filed english row's instruction, is a
    duplicate of that row: it is unfiled (its file removed) and recorded in duplicates.jsonl with duplicate_of.
  * strict_c/historic is categorised from its evidence prefix `f_N audits <Category>: <sub-family> ...` (slug of the
    category; the sub-family is kept as `subfamily` in the catalog row) or, for the five unlabeled generator templates,
    by template; the remaining long tail and empty-evidence rows become `historic-misc` (reported, not guessed).
Every rewritten sample's old signature is verified first (throwaway keyring); new files are clear-signed in parallel
over CMSAMPLES_SIGN_HOMES; the catalog files are re-signed and quick-verified. --measure-only prints the plan counts."""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from c_structure_dedupe import structure_key  # noqa: E402
from cmsamples_catalog import gpg_sign, quick_verify, sha, sign_catalog, slug  # noqa: E402

TEMPLATES = [  # unlabeled historic generator templates (mwDev tally 2026-10-09) -> category
    (re.compile(r"composition pipeline that threads a single bounded"), "control-flow-tracing"),
    (re.compile(r"bounded deterministic state machine over \d+ tape cells"), "control-flow-tracing"),
    (re.compile(r"bounded table-driven token decoder"), "parser-logic"),
    (re.compile(r"bounded frontier propagation over \d+ nodes"), "graph-algorithms"),
    (re.compile(r"audits bounded interval conflicts"), "scheduling-logic"),
]
PREFIX = re.compile(r"\s*f_\d+ audits ([A-Z][A-Za-z ]+?):\s*([^.]+?)(?: for | with | over |\.)")


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def historic_category(candidate: dict) -> tuple[str, str | None]:
    ev = candidate.get("evidence") or ""
    m = PREFIX.match(ev)
    if m:
        return slug(m.group(1)), norm(m.group(2))[:80]
    for rx, cat in TEMPLATES:
        if rx.search(ev):
            return cat, None
    return "historic-misc", None


def fingerprint(domain: str, category: str, candidate: dict) -> str | None:
    if domain == "strict_c" or (domain == "teacher" and category.startswith("strict-c")):
        return hashlib.sha256((norm(candidate.get("code")) + "\x00" + norm(candidate.get("testbench"))).encode()).hexdigest()
    if domain == "english":
        return hashlib.sha256(norm(candidate.get("instruction")).encode()).hexdigest()
    if domain == "teacher":
        turns = candidate.get("turns") or [{}]
        return hashlib.sha256(norm(turns[0].get("content", "")).encode()).hexdigest()
    return None


def read_body(repo: Path, rel: str) -> dict:
    text = (repo / rel).read_text(errors="replace")
    return json.loads(text[text.index("{"):text.rindex("}") + 1])


def plan(repo: Path, catalog: list[dict], procs: int, teacher_dup_mode: str = "link") -> dict:
    """Compute every move and duplicate without touching the repository."""
    def load(entry):
        body = read_body(repo, entry["path"])
        cand = body["candidate"]
        variant = None
        if entry["domain"] == "teacher":
            turns = cand.get("turns") or [{}]
            m = re.search(r"What does (\w+\([^)]*\)) return", turns[0].get("content", ""))
            variant = m.group(1) if m else None
        skey = structure_key({"code": cand.get("code", ""), "testbench": cand.get("testbench", "")}) if cand.get("code") else None
        return entry["content_key"], fingerprint(entry["domain"], entry["category"], cand), \
            (historic_category(cand) if entry["domain"] == "strict_c" and entry["category"] == "historic" else None), \
            cand.get("target_domain"), variant, skey
    with ThreadPoolExecutor(procs) as pool:
        info = dict(zip((e["content_key"] for e in catalog), pool.map(load, catalog)))
    # anchors for the cross-domain dedupe: fingerprints of the rows that are NOT teacher rows
    anchor = {}
    extra = {}
    for e in catalog:
        _, fp, _, _, variant, skey = info[e["content_key"]]
        extra[e["content_key"]] = {"program_key": fp, "structure_key": skey, "trace_variant": variant}
        if fp and e["domain"] != "teacher":
            anchor.setdefault(fp, e["sample_id"])
    moves, dups, counts = {}, {}, collections.Counter()
    for e in catalog:
        _, fp, hist, target, _, _ = info[e["content_key"]]
        if e["domain"] == "teacher" and e["category"] != "domain-agnostic":
            mode = e["category"].split("-", 2)[-1] if e["category"].startswith("strict-c-") else e["category"].split("-", 1)[-1]
            new_domain = "strict_c" if e["category"].startswith("strict-c") else "english"
            if target and target not in (new_domain, "strict-c" if new_domain == "strict_c" else new_domain):
                counts["teacher_target_mismatch"] += 1
            if fp and fp in anchor and teacher_dup_mode == "unfile":
                dups[e["content_key"]] = anchor[fp]
                counts[f"dup:{e['domain']}/{e['category']}->{new_domain}"] += 1
                continue
            if fp and fp in anchor:
                counts[f"linked:{e['domain']}/{e['category']}->derived_from"] += 1
            moves[e["content_key"]] = (new_domain, f"teacher-{mode}", None, anchor.get(fp) if fp else None)
            counts[f"move:{e['domain']}/{e['category']}->{new_domain}/teacher-{mode}"] += 1
        elif hist:
            cat, sub = hist
            moves[e["content_key"]] = ("strict_c", cat, sub, None)
            counts[f"move:strict_c/historic->strict_c/{cat}"] += 1
    return {"moves": moves, "dups": dups, "counts": counts, "extra": extra}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--key", required=True)
    ap.add_argument("--procs", type=int, default=16)
    ap.add_argument("--measure-only", action="store_true")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--teacher-dup-mode", choices=("link", "unfile"), default="link",
                    help="teacher rows sharing their program with a filed row: link = relabel + derived_from (default); unfile = drop as duplicates")
    a = ap.parse_args(argv)
    catalog_path = a.repo / "catalog" / "catalog.jsonl"
    catalog = [json.loads(l) for l in catalog_path.read_text().splitlines() if l]
    before = collections.Counter((c["domain"], c["category"]) for c in catalog)
    p = plan(a.repo, catalog, a.procs, a.teacher_dup_mode)
    print(json.dumps({"rows": len(catalog), "moves": len(p["moves"]), "duplicates": len(p["dups"]),
                      "counts": dict(sorted(p["counts"].items()))}, indent=1))
    if a.measure_only or not a.apply:
        return 0
    probe = subprocess.run(["gpg", "--batch", "--pinentry-mode", "error", "--local-user", a.key, "--clearsign"],
                           input=b"probe\n", capture_output=True)
    if probe.returncode:
        print("signing key locked", file=sys.stderr)
        return 2
    homes = [h for h in os.environ.get("CMSAMPLES_SIGN_HOMES", "").split(":") if h] or [None]
    dup_path = a.repo / "catalog" / "duplicates.jsonl"
    dups_out = [json.loads(l) for l in dup_path.read_text().splitlines() if l] if dup_path.exists() else []
    new_catalog, to_sign, new_paths, sha_by_path = [], [], [], {}
    existing_ids = {c["sample_id"] for c in catalog}
    with tempfile.TemporaryDirectory() as home:
        env = {**os.environ, "GNUPGHOME": home}
        subprocess.run(["gpg", "--quiet", "--import", str(a.repo / "keys/owner-tony-hopper.pub.asc"),
                        str(a.repo / "keys/cmsamples-signing-key.pub.asc")], env=env, capture_output=True)

        def verify_old(entry):
            proc = subprocess.run(["gpg", "--batch", "--decrypt", str(a.repo / entry["path"])], env=env, capture_output=True)
            if proc.returncode or sha(proc.stdout) != entry["sample_sha256"]:
                raise SystemExit(f"refusing to rewrite {entry['path']}: signature or catalog hash does not verify")
            return json.loads(proc.stdout)

        touched = [e for e in catalog if e["content_key"] in p["moves"] or e["content_key"] in p["dups"]]
        with ThreadPoolExecutor(a.procs) as pool:
            bodies = dict(zip((e["content_key"] for e in touched), pool.map(verify_old, touched)))
    for e in catalog:
        k = e["content_key"]
        if k in p["dups"]:
            dups_out.append({"duplicate_of": p["dups"][k], "domain": e["domain"], "source": e["source"],
                             "provenance": {"recategorized_from": e["sample_id"], "content_key": k, "rule": "cross-domain (owner option b, 2026-10-09)"}})
            (a.repo / e["path"]).unlink(missing_ok=True)
            continue
        if k not in p["moves"]:
            new_catalog.append(e)
            continue
        new_domain, new_cat, sub, derived = p["moves"][k]
        body = bodies[k]
        body["domain"], body["category"] = new_domain, new_cat
        body["sample_id"] = f"{new_domain}/{new_cat}/{k[:16]}"
        if body["sample_id"] in existing_ids and body["sample_id"] != e["sample_id"]:
            raise SystemExit(f"sample_id collision: {body['sample_id']}")
        data = json.dumps(body, sort_keys=True, indent=1, ensure_ascii=False).encode() + b"\n"
        rel = Path("samples") / new_domain / new_cat / (k[:16] + ".json")
        (a.repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (a.repo / rel).write_bytes(data)
        (a.repo / e["path"]).unlink(missing_ok=True)
        to_sign.append(a.repo / rel)
        entry = {**e, "domain": new_domain, "category": new_cat, "sample_id": body["sample_id"],
                 "path": f"{rel}.asc", "sample_sha256": sha(data), "recategorized_from": e["sample_id"]}
        if sub:
            entry["subfamily"] = sub
        if derived:
            entry["derived_from"] = derived      # same program as this filed row (traced from it); per-task identity kept
        x = p["extra"].get(k) or {}
        if new_domain == "strict_c":            # program-level keys for split construction (agent, 2026-10-09)
            if x.get("program_key"):
                entry["program_key"] = x["program_key"]
            if x.get("structure_key"):
                entry["structure_key"] = x["structure_key"]
            if x.get("trace_variant"):
                entry["trace_variant"] = x["trace_variant"]
        new_paths.append(entry["path"]); sha_by_path[entry["path"]] = entry["sample_sha256"]
        new_catalog.append(entry)
    with ThreadPoolExecutor(int(os.environ.get("CMSAMPLES_SIGN_THREADS", str(2 * len(homes))))) as pool:
        for _ in pool.map(lambda job: gpg_sign(a.key, job[1], homes[job[0] % len(homes)]), list(enumerate(to_sign))):
            pass
    new_catalog.sort(key=lambda c: c["sample_id"])
    catalog_path.write_text("".join(json.dumps(c, sort_keys=True) + "\n" for c in new_catalog))
    dup_path.write_text("".join(json.dumps(d, sort_keys=True) + "\n" for d in dups_out))
    counts = collections.Counter((c["domain"], c["category"]) for c in new_catalog)
    summary = json.loads((a.repo / "catalog" / "summary.json").read_text())
    summary.update({"unique": len(new_catalog), "duplicates_removed": len(dups_out),
                    "training_eligible": sum(c["training_eligible"] for c in new_catalog),
                    "by_domain": dict(collections.Counter(c["domain"] for c in new_catalog)),
                    "categories": {f"{d}/{c}": n for (d, c), n in sorted(counts.items())},
                    "recategorized": "D-20261002-122 (owner 2026-10-09): teacher split by target domain; strict_c/historic by evidence category"})
    (a.repo / "catalog" / "summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n")
    sign_catalog(a.repo, a.key)
    verify = quick_verify(a.repo, new_paths, sha_by_path)
    after = collections.Counter((c["domain"], c["category"]) for c in new_catalog)
    print(json.dumps({"before": {f"{d}/{c}": n for (d, c), n in sorted(before.items()) if n >= 100},
                      "after": {f"{d}/{c}": n for (d, c), n in sorted(after.items()) if n >= 100},
                      "rewritten": len(to_sign), "unfiled_duplicates": len(p["dups"]), "verify": verify.stdout}, indent=1))
    return verify.returncode


if __name__ == "__main__":
    raise SystemExit(main())
