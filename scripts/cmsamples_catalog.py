#!/usr/bin/env python3
"""Sample acceptance step: file and clear-sign domain-admitted samples into cmSamples (D-20261001-04).

A sample filed here and clear-signed by the owner-certified cmSamples key is owner-accepted and
training-eligible. Only these inputs are accepted:
  --accepted-corpus  dump of the owner-signed accepted corpus (``git log -1 --oneline`` line, then
                     ``current/samples.jsonl``), with --revoked (``revoked-samples.txt``)
  --release          a strict-C oracle release directory (manifest.json + samples/), as written for
                     D-20261001-02; repeatable
Dedupe identity is ``frontier_acceptance.domain_content_key`` across everything filed. Unchanged
payloads keep their existing signatures; changed or new ones are re-signed. The script finishes by
running the repository's ``verify.sh`` and fails if it does not verify every sample. The signing key
is passphrase-protected: unlock it first (the script refuses, without changes, while it is locked).

    python3 scripts/cmsamples_catalog.py --repo <cmSamples clone> --key <fpr> \
        --accepted-corpus <dump> --revoked <file> --release <dir> [--release <dir> ...]
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from frontier_acceptance import domain_content_key, domain_family_key  # noqa: E402

ACCEPTANCE = "owner-accepted (D-20261001-04 cmSamples clear-sign)"


def canon(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-")[:48] or "uncategorized"


def english_category(raw: dict, candidate: dict) -> str:
    kind = (raw.get("_check") or {}).get("kind")
    if kind:
        return slug(kind)
    if isinstance(raw.get("family"), str):
        return slug(raw["family"])
    return "thought-reasoning" if "<thought>" in (candidate.get("response") or "") else "freeform"


TIER_DOMAINS = ("teacher", "judge")


def tier_category(domain: str, candidate: dict) -> str:
    if domain == "teacher":
        return slug(f"{candidate['target_domain']}-{candidate['behavior']}")
    return slug(f"verdict-{candidate['verdict']}")


def c_category(topic: str | None) -> str:
    topic = topic or ""
    return slug(topic.split(":", 1)[0] if ":" in topic else re.sub(r"\(.*?\)", "", topic))


def corpus_records(dump: Path, revoked_path: Path | None) -> list[dict]:
    lines = dump.read_text().splitlines()
    commit = lines[0].split()[0]
    revoked = set()
    if revoked_path:
        revoked = {m.group(1) for m in (re.match(r"\[([0-9a-f]{64})\]", l)
                                         for l in revoked_path.read_text().splitlines()) if m}
    out = []
    for line in lines:
        if not line.startswith("{"):
            continue
        r = json.loads(line)
        if {r.get("id"), r.get("acceptance_binding"), r.get("original_record_sha256")} & revoked:
            continue
        # Judge-DB records keep domain/origins under "task"; accepted-corpus rows keep them top-level.
        task = r.get("task") or {}
        r.setdefault("domain", task.get("domain"))
        r.setdefault("historical_origins", task.get("historical_origins") or [])
        if r.get("accepted") is False:
            continue
        raw = json.loads(r["historical_origins"][0]["raw_json"]) if r.get("historical_origins") else {}
        tier_provenance = None
        status, training, evaluation = ("owner-accepted (signed accepted corpus)", r.get("training_eligible") is True,
                                        r.get("independent_evaluation_eligible") is True)
        if r.get("acceptance") == "coop_judge":     # D-20261002-112: cooperative judge team, owner-signed on filing
            status = "coop-judged historical review (D-20261002-112; cmSamples clear-sign)"
            training = False
        if r.get("acceptance") == "coop_judge_c":   # strict-C coop judge (D-20261002-130): oracle-admitted + mutation-discriminating
            status = ("strict-C coop-judge training row (oracle-admitted, mutation-discriminating, adversarial skeptic + quality "
                      "verdict; D-20261002-130)" if r.get("training_eligible") is True else
                      "strict-C coop-judge historical review (D-20261002-130)")
            training, evaluation = r.get("training_eligible") is True, False
        if r.get("acceptance") == "verifier_checked":   # owner-approved 2026-10-09: independently verified English evaluation material
            status = "independently verified English evaluation material (filing agent solvers; owner approval 2026-10-09; cmSamples clear-sign)"
            training, evaluation = False, False
        if r.get("acceptance") == "generated_verified":   # owner "Yes, confirmed" 2026-10-09: new generated English rows, train share training-eligible
            status = ("independently verified generated English row (owner approval 2026-10-09; D-20261002-125; cmSamples clear-sign)"
                      if r["domain"] == "english" else
                      "independently re-derived, oracle-executed generated smart_contract row (owner approval 2026-10-10; D-20261002-129 addendum 4; cmSamples clear-sign)")
            training, evaluation = r.get("training_eligible") is True, False
        if r["domain"] in TIER_DOMAINS:
            # Judge-accepted tier rows (D-20261002-15): the split decides training vs frozen evaluation use.
            split = raw.get("split") or raw.get("partition")
            if split not in ("train", "eval"):
                raise SystemExit(f"tier record without a train/eval split: {r.get('sample_sha256')}")
            category = tier_category(r["domain"], r["candidate"])
            origin = (r["historical_origins"][0].get("origin") or {})
            tier = re.search(r"/(T[1-9]V[0-9]+)/", origin.get("path", ""))
            if not tier:
                raise SystemExit(f"tier record without a T1V1..T6V1 source path: {r.get('sample_sha256')}")
            tier_provenance = {"tier": tier.group(1), "split": split, "binding": r.get("binding"),
                               "sample_sha256": r.get("sample_sha256"),
                               "origin": {"row_sha256": origin.get("row_sha256")}}
            status = ("code-verified tier row (D-20261002-36; cmSamples clear-sign)" if r.get("acceptance") == "code_verified"
                      else "gate-verified judge row (admit_c_quad verdicts; D-20261002-123; cmSamples clear-sign)" if r.get("acceptance") == "gate_verified"
                      else "judge-accepted tier row (D-20261002-15; cmSamples clear-sign)")
            training, evaluation = split == "train", split == "eval"
        elif r["domain"] in ("english", "smart_contract"):
            category = english_category(raw, r["candidate"])
        else:
            category = c_category(raw.get("topic") or (raw.get("quadruplet") or {}).get("topic"))
        out.append({"domain": r["domain"], "category": category, "candidate": r["candidate"],
                    "source": "accepted-corpus", "status": status,
                    "training_eligible": training,
                    "independent_evaluation_eligible": evaluation,
                    "provenance": {"accepted_commit": commit, "id": r.get("id"),
                                   "acceptance_binding": r.get("acceptance_binding"),
                                   "original_record_sha256": r.get("original_record_sha256"),
                                   **({"tier_source": tier_provenance} if tier_provenance else {})},
                    "origins": r.get("historical_origins") or [],
                    "structure_id": raw.get("structure_id") or raw.get("family")})
    return out


def release_records(release: Path) -> list[dict]:
    manifest_bytes = (release / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    out = []
    for row in manifest["rows"]:
        data = (release / "samples" / (row["sample_id"].replace("/", "__") + ".json")).read_bytes()
        if sha(data) != row["sample_sha256"]:
            raise SystemExit(f"{release}: sample bytes do not match manifest for {row['sample_id']}")
        q = json.loads(data)
        candidate = {"code": q["code"], "evidence": q.get("reasoning", ""),
                     "instruction": q["instruction"], "testbench": q["testbench"]}
        out.append({"domain": "strict_c", "category": c_category(q.get("topic")), "candidate": candidate,
                    "source": release.parent.name, "status": ACCEPTANCE, "training_eligible": True,
                    "independent_evaluation_eligible": False,
                    "provenance": {"release_manifest_sha256": sha(manifest_bytes), "decision": manifest.get("decision"),
                                   "sample_id": row["sample_id"], "sample_sha256": row["sample_sha256"],
                                   "evidence_sha256": row["evidence_sha256"],
                                   "admission_source_sha": manifest.get("admission_source_sha"),
                                   "oracle_image": manifest.get("oracle_image")},
                    "origins": []})
    return out


def quick_verify(repo: Path, new_paths: list[str], sha_by_path: dict):
    """Catalog signatures plus every newly signed sample, in a throwaway keyring (as verify.sh does)."""
    import os
    import tempfile
    with tempfile.TemporaryDirectory() as home:
        env = {**os.environ, "GNUPGHOME": home}
        subprocess.run(["gpg", "--quiet", "--import", str(repo / "keys/owner-tony-hopper.pub.asc"),
                        str(repo / "keys/cmsamples-signing-key.pub.asc")], env=env, capture_output=True)
        failed = []
        for f in sorted((repo / "catalog").glob("*.asc")):
            if subprocess.run(["gpg", "--verify", str(f)], env=env, capture_output=True).returncode:
                failed.append(str(f))
        for rel in new_paths:
            proc = subprocess.run(["gpg", "--batch", "--decrypt", str(repo / rel)], env=env, capture_output=True)
            if proc.returncode or sha(proc.stdout) != sha_by_path[rel]:
                failed.append(rel)
    out = json.dumps({"quick_verified_new": len(new_paths) - len([f for f in failed if f in new_paths]),
                      "catalog_signatures_ok": not [f for f in failed if f.endswith(".asc") and f.startswith(str(repo))],
                      "failed": failed[:5]})
    return subprocess.CompletedProcess([], 1 if failed else 0, out, "failed: " + ", ".join(failed[:5]))


def self_contained(provenance: dict) -> dict:
    """A clear-signed sample is authoritative by itself (owner, 2026-10-04): no host, path or line of the
    source it was filed from. The source row's sha256 stays as a content fingerprint, not a reference."""
    source = (provenance.get("tier_source") or {})
    if "origin" in source:
        source = {**source, "origin": {"row_sha256": (source["origin"] or {}).get("row_sha256")}}
        provenance = {**provenance, "tier_source": source}
    return provenance


CARD_SCHEMA = "cmsamples-training-card/1"


def training_card(domain: str, candidate: dict, *, training: bool) -> dict:
    """The sample as a ready-to-train chat: exact messages, which assistant turns carry loss, and its use.
    Frozen evaluation samples get the same card marked evaluation-only; they are never trained on."""
    from build_teacher_datasets_from_release import chat, tier_chat
    if domain in TIER_DOMAINS:
        messages, targets = tier_chat(domain, candidate)
    else:
        messages, targets = chat(domain, candidate), [2]
    return {"schema": CARD_SCHEMA, "use": "train" if training else "evaluation_only", "messages": messages,
            "target_turn_indices": targets, "loss": "assistant turns at target_turn_indices only"}


def sign_catalog(repo: Path, key: str) -> None:
    for name in ("catalog.jsonl", "duplicates.jsonl", "summary.json"):
        subprocess.run(["gpg", "--batch", "--yes", "--pinentry-mode", "error", "--local-user", key,
                        "--clearsign", "--output", str(repo / "catalog" / f"{name}.asc"),
                        str(repo / "catalog" / name)], check=True)


def make_self_contained(repo: Path, key: str) -> dict:
    """Rewrite every filed sample whose provenance still names a source path, then re-sign it and the catalog.
    Each old signature is verified first; the sample content, content_key and sample_id are unchanged."""
    import os
    import tempfile
    catalog_path = repo / "catalog" / "catalog.jsonl"
    catalog = [json.loads(l) for l in catalog_path.read_text().splitlines() if l]
    changed = 0
    with tempfile.TemporaryDirectory() as home:
        env = {**os.environ, "GNUPGHOME": home}
        subprocess.run(["gpg", "--quiet", "--import", str(repo / "keys/owner-tony-hopper.pub.asc"),
                        str(repo / "keys/cmsamples-signing-key.pub.asc")], env=env, capture_output=True)
        for entry in catalog:
            path = repo / entry["path"]
            proc = subprocess.run(["gpg", "--batch", "--decrypt", str(path)], env=env, capture_output=True)
            if proc.returncode or sha(proc.stdout) != entry["sample_sha256"]:
                raise SystemExit(f"refusing to rewrite {entry['path']}: signature or catalog hash does not verify")
            body = json.loads(proc.stdout)
            clean = self_contained(body["provenance"])
            card = training_card(body["domain"], body["candidate"], training=body["training_eligible"] is True)
            if clean == body["provenance"] and body.get("training_card") == card:
                continue
            body["provenance"], body["training_card"] = clean, card
            data = json.dumps(body, sort_keys=True, indent=1, ensure_ascii=False).encode() + b"\n"
            raw = path.with_suffix("")  # strip .asc
            raw.write_bytes(data)
            gpg_sign(key, raw)
            entry["sample_sha256"] = sha(data)
            changed += 1
    catalog_path.write_text("".join(json.dumps(c, sort_keys=True) + "\n" for c in catalog))
    dup_path = repo / "catalog" / "duplicates.jsonl"
    dups = [json.loads(l) for l in dup_path.read_text().splitlines() if l]
    for d in dups:
        d["provenance"] = self_contained(d.get("provenance") or {})
    dup_path.write_text("".join(json.dumps(d, sort_keys=True) + "\n" for d in dups))
    summary_path = repo / "catalog" / "summary.json"
    sign_catalog(repo, key)
    return {"rewritten": changed, "catalog": len(catalog)}


def gpg_sign(key: str, path: Path, homedir: str | None = None) -> None:
    subprocess.run(["gpg", *(["--homedir", homedir] if homedir else []), "--batch", "--yes", "--pinentry-mode", "error",
                    "--local-user", key, "--clearsign", "--output", f"{path}.asc", str(path)], check=True)
    path.unlink()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--key", required=True, help="owner-certified cmSamples signing key fingerprint")
    ap.add_argument("--accepted-corpus", type=Path, action="append", default=[],
                    help="accepted-corpus dump (repeatable; each: header line, then records)")
    ap.add_argument("--revoked", type=Path)
    ap.add_argument("--release", type=Path, action="append", default=[])
    ap.add_argument("--incremental", action="store_true",
                    help="keep every filed sample as is and add only new content; inputs need not repeat old ones")
    ap.add_argument("--quick-verify", action="store_true",
                    help="verify catalog signatures and the newly signed samples instead of the whole repository")
    ap.add_argument("--make-self-contained", action="store_true",
                    help="rewrite filed samples as standalone: no source host/path/line and a training card, then re-sign")
    a = ap.parse_args(argv)

    # The key is passphrase-protected: the owner unlocks it (gpg-agent caches it) before a filing
    # run. Never prompt mid-run; refuse before touching the repository if it is locked.
    probe = subprocess.run(["gpg", "--batch", "--pinentry-mode", "error", "--local-user", a.key,
                            "--clearsign"], input=b"cmsamples unlock probe\n", capture_output=True)
    if probe.returncode != 0:
        print(f"cmSamples key {a.key} is locked. Unlock it, then rerun:\n"
              f"  echo unlock | gpg --local-user {a.key} --clearsign >/dev/null", file=sys.stderr)
        return 2

    if a.make_self_contained:
        result = make_self_contained(a.repo, a.key)
        verify = subprocess.run(["bash", str(a.repo / "verify.sh")], capture_output=True, text=True)
        print(json.dumps({**result, "verify": verify.stdout.strip()[-400:]}))
        return verify.returncode

    records = []
    for dump in a.accepted_corpus:
        records += corpus_records(dump, a.revoked)
    for release in a.release:
        records += release_records(release)

    catalog_path = a.repo / "catalog" / "catalog.jsonl"
    previous = {}
    if catalog_path.exists():
        previous = {json.loads(l)["content_key"]: json.loads(l) for l in catalog_path.read_text().splitlines()}

    seen, unique, dups = {}, [], []
    for rec in records:
        key = domain_content_key({"domain": rec["domain"], "candidate": rec["candidate"]})
        if key in seen:
            dups.append({"duplicate_of": seen[key], "domain": rec["domain"], "source": rec["source"],
                         "provenance": self_contained(rec["provenance"])})
            continue
        rec["content_key"] = key
        rec["family_key"] = domain_family_key({"domain": rec["domain"], "candidate": rec["candidate"],
                                               "origins": rec["origins"], "structure_id": rec.get("structure_id")})
        rec["sample_id"] = seen[key] = f"{rec['domain']}/{rec['category']}/{key[:16]}"
        unique.append(rec)
    if a.incremental:
        unique = [r for r in unique if r["content_key"] not in previous]
    dropped = [] if a.incremental else sorted(set(previous) - set(seen))
    if dropped:
        raise SystemExit(f"{len(dropped)} filed samples are missing from the inputs; refusing to unfile "
                         f"(first: {previous[dropped[0]]['sample_id']})")

    catalog, signed, new_paths, to_sign = [], 0, [], []
    for rec in sorted(unique, key=lambda r: r["sample_id"]):
        body = {k: rec[k] for k in ("sample_id", "domain", "category", "candidate", "source", "status",
                                     "content_key", "family_key", "training_eligible",
                                     "independent_evaluation_eligible", "provenance")}
        body["training_card"] = training_card(rec["domain"], rec["candidate"], training=rec["training_eligible"] is True)
        data = json.dumps(body, sort_keys=True, indent=1, ensure_ascii=False).encode() + b"\n"
        rel = Path("samples") / rec["domain"] / rec["category"] / (rec["content_key"][:16] + ".json")
        old = previous.get(rec["content_key"])
        if not (old and old["sample_sha256"] == sha(data) and old["path"] == f"{rel}.asc"
                and (a.repo / old["path"]).exists()):
            if old and old["path"] != f"{rel}.asc" and (a.repo / old["path"]).exists():
                (a.repo / old["path"]).unlink()
            (a.repo / rel).parent.mkdir(parents=True, exist_ok=True)
            (a.repo / rel).write_bytes(data)
            to_sign.append(a.repo / rel)       # signed in parallel after the loop (D-20261002-114): gpg process start dominates
            signed += 1
            new_paths.append(f"{rel}.asc")
        catalog.append({k: body[k] for k in ("sample_id", "domain", "category", "source", "status",
                                             "content_key", "family_key", "training_eligible",
                                             "independent_evaluation_eligible")}
                       | ({"tier": body["provenance"]["tier_source"]["tier"]} if "tier_source" in body["provenance"] else {})
                       | {"path": f"{rel}.asc", "sample_sha256": sha(data)})

    if to_sign:
        from concurrent.futures import ThreadPoolExecutor
        # One gpg-agent signs about 3 samples per second (it unprotects the key per signature). CMSAMPLES_SIGN_HOMES is a
        # colon-separated list of extra GnuPG home directories, each holding a copy of the key unlocked by the owner once;
        # signatures are spread round-robin over them (and the default home when the list is empty).
        homes = [h for h in os.environ.get("CMSAMPLES_SIGN_HOMES", "").split(":") if h] or [None]
        jobs = list(enumerate(to_sign))
        with ThreadPoolExecutor(max_workers=int(os.environ.get("CMSAMPLES_SIGN_THREADS", str(2 * len(homes))))) as pool:
            for _ in pool.map(lambda job: gpg_sign(a.key, job[1], homes[job[0] % len(homes)]), jobs):   # re-raises the first failure
                pass

    if a.incremental:
        catalog = sorted(list(previous.values()) + catalog, key=lambda c: c["sample_id"])
        dup_path = a.repo / "catalog" / "duplicates.jsonl"
        prior = [json.loads(l) for l in dup_path.read_text().splitlines() if l] if dup_path.exists() else []
        dups = prior + dups
    (a.repo / "catalog").mkdir(parents=True, exist_ok=True)
    catalog_path.write_text("".join(json.dumps(c, sort_keys=True) + "\n" for c in catalog))
    (a.repo / "catalog" / "duplicates.jsonl").write_text("".join(json.dumps(d, sort_keys=True) + "\n" for d in dups))
    counts = collections.Counter((c["domain"], c["category"]) for c in catalog)
    summary = {"unique": len(catalog), "duplicates_removed": len(dups),
               "training_eligible": sum(c["training_eligible"] for c in catalog),
               "by_source": dict(collections.Counter(c["source"] for c in catalog)),
               "by_domain": dict(collections.Counter(c["domain"] for c in catalog)),
               "by_status": dict(collections.Counter(c["status"] for c in catalog)),
               "categories": {f"{d}/{c}": n for (d, c), n in sorted(counts.items())},
               "dedupe_identity": "frontier_acceptance.domain_content_key (english-core-v1 / strict-C exact-v1 / smart_contract exact-v1 / teacher-v1 / judge-v1)",
               "acceptance_rule": "D-20261001-04"}
    (a.repo / "catalog" / "summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n")
    sign_catalog(a.repo, a.key)
    if a.quick_verify:
        verify = quick_verify(a.repo, new_paths, {c["path"]: c["sample_sha256"] for c in catalog})
    else:
        verify = subprocess.run(["bash", str(a.repo / "verify.sh")], capture_output=True, text=True)
    print(json.dumps({"filed": len(catalog), "signed_now": signed, "duplicates_removed": len(dups),
                      "training_eligible": summary["training_eligible"], "verify": verify.stdout.strip()}))
    if verify.returncode != 0:
        print(verify.stderr[-2000:], file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
