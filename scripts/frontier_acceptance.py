"""Owner-signed acceptance store. No model calls or automatic training launch."""
import json
import re
import subprocess
import tempfile
from pathlib import Path

from cli_judge_receipt import digest
from judge_owner_authority import OWNER_PUBLIC_KEY, load_certified_judge_key
from judge_review_consumer import authenticate_final_reviews, candidate_binding

NAMESPACE = "c-models-accepted-sample-v1"
ENGLISH_CORE_KEY_VERSION = "english-core-v1"
ENGLISH_FAMILY_KEY_VERSION = "english-structure-v2"
# D-20261002-13: tier-derived teacher/judge domains; system prompt excluded from identity.
TIER_KEY_VERSIONS = {"teacher": "teacher-v1", "judge": "judge-v1"}
_SCENARIO_PREFIX = re.compile(
    r"^\s*Scenario frame:\s*(?P<frame>[^.\n]{1,200})\.\s*", re.IGNORECASE)
_SCENARIO_SUFFIX = re.compile(
    r"\s*This conclusion is stated for the\s+(?P<frame>[^.\n]{1,200})\s+"
    r"scenario frame\.\s*$", re.IGNORECASE)


def _normalize_content(value, *, casefold=True):
    if isinstance(value, str):
        normalized = re.sub(r"\s+", " ", value).strip()
        return normalized.casefold() if casefold else normalized
    if isinstance(value, list):
        return [_normalize_content(item, casefold=casefold) for item in value]
    if isinstance(value, dict):
        return {key: _normalize_content(value[key], casefold=casefold) for key in sorted(value)}
    return value


def english_core_candidate(candidate):
    """Remove a matched synthetic scenario envelope for duplicate identity only."""
    normalized = _normalize_content(candidate)
    instruction = candidate.get("instruction")
    if not isinstance(instruction, str):
        return normalized
    prefix = _SCENARIO_PREFIX.match(instruction)
    if prefix is None:
        return normalized
    frame = _normalize_content(prefix.group("frame"))
    normalized["instruction"] = _normalize_content(instruction[prefix.end():])
    for field in ("evidence", "response"):
        value = candidate.get(field)
        if not isinstance(value, str):
            continue
        suffix = _SCENARIO_SUFFIX.search(value)
        if suffix is not None and _normalize_content(suffix.group("frame")) == frame:
            normalized[field] = _normalize_content(value[:suffix.start()])
    return normalized


def domain_content_key(record):
    """Identify duplicate candidate content without changing Strict-C meaning."""
    domain = record.get("task", {}).get("domain", record.get("domain"))
    if domain in TIER_KEY_VERSIONS:
        candidate = {k: _normalize_content(v) for k, v in record["candidate"].items() if k != "system"}
        return digest({"version": TIER_KEY_VERSIONS[domain], "domain": domain, "candidate": candidate})
    if domain not in ("english", "strict_c", "smart_contract"):   # smart_contract: exact content, D-20261002-129 addendum 4
        raise ValueError("Unknown candidate domain")
    candidate = (english_core_candidate(record["candidate"])
                 if domain == "english" else record["candidate"])
    return digest({"version": ENGLISH_CORE_KEY_VERSION if domain == "english" else "exact-v1",
                   "domain": domain, "candidate": candidate})


def domain_family_key(record):
    """Recompute a provenance-backed structure; never trust a stored skeleton ID."""
    task = record.get("task", {})
    domain = task.get("domain", record.get("domain"))
    if domain in TIER_KEY_VERSIONS:
        structure = record.get("structure_id")
        if not isinstance(structure, str) or not structure.strip():
            return domain_content_key(record)
        target = record["candidate"].get("target_domain", "")
        return digest({"version": TIER_KEY_VERSIONS[domain] + "-structure", "domain": domain,
                       "target_domain": target, "structure_id": structure.strip()})
    if domain != "english":
        return domain_content_key(record)
    origins = record.get("origins", task.get("historical_origins", []))
    families = set()
    for origin in origins if isinstance(origins, list) else ():
        raw = origin.get("raw_json") if isinstance(origin, dict) else None
        if not isinstance(raw, str):
            continue
        try:
            source = json.loads(raw)
        except (TypeError, ValueError):
            continue
        try:
            from generate_english_candidates import sample_skeleton
            families.add(("structure", sample_skeleton(source)))
        except (ImportError, KeyError, TypeError, ValueError):
            if isinstance(source.get("family"), str) and source["family"].strip():
                families.add(("declared", source.get("source"),
                              source["family"].strip().casefold()))
    if len(families) != 1:
        return domain_content_key(record)
    return digest({"version": ENGLISH_FAMILY_KEY_VERSION, "domain": domain,
                   "family": next(iter(families))})


def domain_dedupe_keys(record):
    """Return every conservative identity that independently makes a duplicate."""
    content = domain_content_key(record)
    domain = record.get("task", {}).get("domain", record.get("domain"))
    if domain in TIER_KEY_VERSIONS:
        # Tier structure families are a dataset-time quota, never a duplicate (D-20261002-14).
        return (f"content:{content}",)
    family = domain_family_key(record)
    keys = [("content", content)]
    if family != content:
        keys.append(("family", family))
    return tuple(f"{kind}:{key}" for kind, key in keys)


def prepare_records(*, record_path, signature_path, expected_key_id,
                    expected_public_key_sha256, expected_source_pins, expected_cli_sha256,
                    envelope, observation, request, result, cases, domain_reports):
    """Prepare only accepted cases using host-selected policy and domain evidence.

    The caller must obtain policy pins and reports from its trusted run snapshot,
    never from candidate text. Replay/dedup are enforced by commit_records.
    """
    if request.get("domain_acceptance") is not True or not isinstance(domain_reports, dict):
        raise ValueError("Single semantic judge and bound domain reports required")
    registered = {"judge-cli-20260917-01": "gpt-5.5",
                  "judge-sonnet-20260917-01": "claude-sonnet-5",
                  "judge-sonnet-20260918-01": "claude-sonnet-5"}
    if expected_key_id in registered and observation.get("model_observed") != registered[expected_key_id]:
        raise ValueError("Certified judge identity does not match observed model")
    if (not expected_source_pins or observation.get("source_pins") != expected_source_pins
            or observation.get("cli_sha256") != expected_cli_sha256):
        raise ValueError("Judge deployment policy mismatch")
    key = load_certified_judge_key(record_path, signature_path,
        expected_key_id=expected_key_id, expected_public_key_sha256=expected_public_key_sha256)
    reviewed = authenticate_final_reviews(envelope=envelope, observation=observation,
        request=request, result=result, cases=cases, public_key=key,
        key_id=expected_key_id, domain_reports=domain_reports)
    records = []
    for name, verdict in reviewed["verdicts"].items():
        if verdict["verdict"] != "accept":
            continue
        task, candidate = cases[name]
        historical = task.get("partition") == "review"
        if historical:
            if (task.get("training_eligible") is not False
                    or task.get("historical_candidate_sha256") != digest(candidate)
                    or not isinstance(task.get("historical_origins"), list)
                    or not task["historical_origins"]):
                raise ValueError("Historical acceptance requires unchanged candidate and provenance")
        elif task.get("partition") != "train":
            raise ValueError("Only explicitly designated training tasks may be admitted")
        records.append({"kind": NAMESPACE, "task": task, "candidate": candidate,
            "binding": candidate_binding(task, candidate), "sample_sha256": digest(candidate),
            "domain_report": domain_reports[name], "judge_verdict": verdict,
            "judge_receipt": envelope, "judge_request_sha256": digest(request),
            "judge_request": request, "judge_result": result,
            "judge_result_sha256": digest(result), "accepted": True,
            **({"training_eligible": False, "acceptance_scope": "historical_review"} if historical else {})})
    if not records:
        raise ValueError("No judge-accepted samples")
    return records


def verify_owner_signature(raw, signature):
    """Verify stored exact bytes without access to the owner's private key."""
    with tempfile.TemporaryDirectory(prefix="cmodels-acceptance-") as directory:
        root = Path(directory)
        (root / "allowed").write_text(f'c-models-owner namespaces="{NAMESPACE}" {OWNER_PUBLIC_KEY}\n')
        (root / "signature").write_bytes(signature)
        verified = subprocess.run(["ssh-keygen", "-Y", "verify", "-f", str(root / "allowed"),
            "-I", "c-models-owner", "-n", NAMESPACE, "-s", str(root / "signature")],
            input=raw, capture_output=True, timeout=10, check=False)
    if verified.returncode:
        raise ValueError("Acceptance signature is not from the selected owner")


def _sign(record, owner_key_path):
    raw = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    signed = subprocess.run(["ssh-keygen", "-Y", "sign", "-f", str(owner_key_path),
        "-n", NAMESPACE], input=raw, capture_output=True, timeout=20, check=True)
    verify_owner_signature(raw, signed.stdout)
    return raw, signed.stdout


def already_committed(*, database, **evidence):
    """Authenticate a retry; existence alone never establishes admission."""
    records = prepare_records(**evidence)
    if database.in_transaction:
        raise ValueError("Independent acceptance read transaction required")
    database.execute("BEGIN")
    try:
        tables = {row[0] for row in database.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")}
        if not {'accepted_reviews', 'accepted_samples'} <= tables:
            if tables & {'accepted_reviews', 'accepted_samples'}:
                raise ValueError("Incomplete acceptance schema")
            return False
        nonce = evidence['observation']['nonce']
        review = database.execute("SELECT receipt_sha256 FROM accepted_reviews WHERE nonce=?", (nonce,)).fetchone()
        if review is None:
            return False
        if review[0] != digest(evidence['envelope']):
            raise ValueError("Conflicting stored review")
        rows = database.execute(
            "SELECT sample_sha256,binding,record,owner_signature FROM accepted_samples WHERE nonce=?", (nonce,)).fetchall()
        aliases = (database.execute(
            "SELECT sample_sha256,binding FROM accepted_dedupe_aliases WHERE nonce=?",
            (nonce,)).fetchall() if 'accepted_dedupe_aliases' in tables else [])
        if len(rows) + len(aliases) != len(records):
            raise ValueError("Incomplete stored accepted subset")
        expected = {r['binding']: r for r in records}
        for sample_hash, binding, raw, signature in rows:
            record = expected.pop(binding, None)
            if record is None or sample_hash != record['sample_sha256']:
                raise ValueError("Conflicting stored sample identity")
            canonical = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
            if raw != canonical:
                raise ValueError("Conflicting stored sample bytes")
            verify_owner_signature(raw, signature)
        for sample_hash, binding in aliases:
            record = expected.pop(binding, None)
            if record is None or sample_hash != record['sample_sha256']:
                raise ValueError("Conflicting stored duplicate identity")
        if expected:
            raise ValueError("Incomplete stored accepted identities")
        return True
    finally:
        database.rollback()


def commit_records(*, database, owner_key_path, **evidence):
    """Authenticate, sign, then atomically store a complete accepted subset.

    The database is the canonical signed corpus store, not a replay cache.
    Signing failures store no rows; duplicate samples/nonces roll back the batch.
    Caller owns this private persistent database and must not rotate it per run.
    """
    if database.in_transaction:
        raise ValueError("Independent acceptance transaction required")
    locations = database.execute("PRAGMA database_list").fetchall()
    if not any(row[1] == "main" and row[2] for row in locations):
        raise ValueError("Persistent acceptance database required")
    if (database.execute("PRAGMA journal_mode").fetchone()[0] not in ("delete", "truncate", "persist", "wal")
            or database.execute("PRAGMA synchronous").fetchone()[0] < 2):
        raise ValueError("Durable acceptance journal required")
    records = prepare_records(**evidence)
    nonce = evidence["observation"]["nonce"]
    try:
        database.execute("BEGIN IMMEDIATE")
        database.execute("CREATE TABLE IF NOT EXISTS accepted_reviews (nonce TEXT PRIMARY KEY, receipt_sha256 TEXT NOT NULL)")
        database.execute("CREATE TABLE IF NOT EXISTS accepted_samples (sample_sha256 TEXT PRIMARY KEY, binding TEXT NOT NULL UNIQUE, nonce TEXT NOT NULL, record BLOB NOT NULL, owner_signature BLOB NOT NULL)")
        database.execute("CREATE TABLE IF NOT EXISTS accepted_content_keys (content_key TEXT PRIMARY KEY, sample_sha256 TEXT NOT NULL UNIQUE)")
        database.execute("CREATE TABLE IF NOT EXISTS accepted_content_aliases (sample_sha256 TEXT PRIMARY KEY, content_key TEXT NOT NULL, representative_sha256 TEXT NOT NULL)")
        database.execute("CREATE TABLE IF NOT EXISTS accepted_dedupe_keys (dedupe_key TEXT PRIMARY KEY, sample_sha256 TEXT NOT NULL)")
        database.execute("CREATE TABLE IF NOT EXISTS accepted_dedupe_aliases (sample_sha256 TEXT PRIMARY KEY, binding TEXT NOT NULL UNIQUE, nonce TEXT NOT NULL, dedupe_key TEXT NOT NULL, representative_sha256 TEXT NOT NULL)")
        stored = database.execute(
            "SELECT sample_sha256,record FROM accepted_samples ORDER BY sample_sha256"
        ).fetchall()
        database.execute("DELETE FROM accepted_content_keys")
        database.execute("DELETE FROM accepted_content_aliases")
        database.execute("DELETE FROM accepted_dedupe_keys")
        for sample_hash, raw in stored:
            for dedupe_key in domain_dedupe_keys(json.loads(raw)):
                database.execute(
                    "INSERT OR IGNORE INTO accepted_dedupe_keys VALUES (?,?)",
                    (dedupe_key, sample_hash),
                )
        unique, aliases = [], []
        reserved = {}
        for record in records:
            collision = None
            for dedupe_key in domain_dedupe_keys(record):
                representative = reserved.get(dedupe_key)
                if representative is None:
                    row = database.execute(
                        "SELECT sample_sha256 FROM accepted_dedupe_keys WHERE dedupe_key=?",
                        (dedupe_key,)).fetchone()
                    representative = row[0] if row else None
                if representative is not None:
                    collision = (dedupe_key, representative)
                    break
            if collision is not None:
                aliases.append((record, *collision))
                continue
            unique.append(record)
            reserved.update((key, record['sample_sha256'])
                            for key in domain_dedupe_keys(record))
        signed = [_sign(record, owner_key_path) for record in unique]
        database.execute("INSERT INTO accepted_reviews VALUES (?,?)", (nonce, digest(evidence["envelope"])))
        for record, (raw, signature) in zip(unique, signed):
            database.execute("INSERT INTO accepted_samples VALUES (?,?,?,?,?)",
                (record["sample_sha256"], record["binding"], nonce, raw, signature))
            for dedupe_key in domain_dedupe_keys(record):
                database.execute("INSERT INTO accepted_dedupe_keys VALUES (?,?)",
                    (dedupe_key, record["sample_sha256"]))
        database.executemany("INSERT INTO accepted_dedupe_aliases VALUES (?,?,?,?,?)",
            ((record['sample_sha256'], record['binding'], nonce, key, representative)
             for record, key, representative in aliases))
        database.commit()
    except BaseException:
        database.rollback()
        raise
    return {"admitted": True, "count": len(unique), "deduplicated": len(aliases),
            "bindings": [record["binding"] for record in unique], "store": "accepted_samples"}
