"""Project tier chat rows into domain-acceptance candidates (offline only)."""
import argparse, hashlib, json, re
from pathlib import Path

from frontier_acceptance import domain_dedupe_keys
from cmsamples_index import load_index


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _turns(row):
    messages = row.get('messages')
    indices = row.get('target_turn_indices')
    if not isinstance(messages, list) or not isinstance(indices, list) or not indices:
        raise ValueError('chat row requires messages and target_turn_indices')
    user = next((m.get('content') for m in messages if m.get('role') == 'user'), None)
    answers = [messages[i].get('content') for i in indices
               if isinstance(i, int) and 0 <= i < len(messages)
               and messages[i].get('role') == 'assistant']
    if not isinstance(user, str) or not answers:
        raise ValueError('row has no user/target assistant turns')
    return user, '\n\n'.join(answers)


TARGET_DOMAINS = {"english-teacher": "english", "strict-c-teacher": "strict_c", "strict_c-teacher": "strict_c"}
# Structure quotas govern training allocation, not acceptance (D-20260919-01): candidates are
# deduped by content only; family_key is recorded for the dataset builder to cap later.
_VERDICT = re.compile(r"\bverdict\s*:\s*(admit|accept|reject|uncertain|request_repair|insufficient_evidence)\b", re.I)


def _parse_verdict(text):
    m = _VERDICT.search(text or "")
    if not m:
        return None
    v = m.group(1).lower()
    return "admit" if v in ("admit", "accept") else v


TURN_KEYS = ("role", "content", "tool_calls", "name", "tool_call_id")


def _turn(message):
    """Keep every chat field that carries meaning, including tool calls and tool results."""
    return {k: message[k] for k in TURN_KEYS if k in message}


def project_row(row, source, line):
    """Tier chat row -> one candidate per target assistant turn (D-20261002-13).

    teacher: {target_domain, behavior, system, turns (all turns before the target), response}
    judge:   {system, task, independent_solve, candidate_answer, verdict, review}
    """
    messages, indices = row.get("messages"), row.get("target_turn_indices")
    if not isinstance(messages, list) or not isinstance(indices, list) or not indices:
        raise ValueError("chat row requires messages and target_turn_indices")
    target = row.get("target") or f"{row.get('domain', '').replace('_', '-')}-teacher"
    system = next((m["content"] for m in messages if m.get("role") == "system"), "")
    raw = json.dumps(row, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    base = {"origins": [{"source_file": str(source), "line": line, "row_sha256": _sha(raw)}],
            "tier": row.get("tier") or row.get("corpus_version") or "T1V1", "target": target,
            "split": row.get("split") or row.get("partition"), "split_group": row.get("split_group"),
            "structure_id": row.get("structure_id") or row.get("family"), "behavior": row.get("behavior"),
            "original_id": row.get("id")}
    out = []
    if target == "judge":
        convo = [m for m in messages if m.get("role") != "system"]
        if len(convo) < 4 or [m["role"] for m in convo[:4]] != ["user", "assistant", "user", "assistant"]:
            raise ValueError("judge row must be task/solve/candidate/review")
        review = convo[3]["content"]
        cand = {"system": system, "task": convo[0]["content"], "independent_solve": convo[1]["content"],
                "candidate_answer": convo[2]["content"], "verdict": _parse_verdict(review), "review": review}
        if cand["verdict"] is None:
            raise ValueError("judge review has no parseable verdict")
        out.append({**base, "id": row.get("id") or _sha(raw), "domain": "judge", "candidate": cand})
        return out
    if target not in TARGET_DOMAINS:
        raise ValueError(f"unsupported tier target: {target!r}")
    for t in sorted(i for i in indices if isinstance(i, int) and 0 <= i < len(messages)):
        if messages[t].get("role") != "assistant":
            raise ValueError("target turn is not an assistant turn")
        turns = [_turn(m) for m in messages[:t] if m.get("role") != "system"]
        cand = {"target_domain": TARGET_DOMAINS[target], "behavior": row.get("behavior") or "direct",
                "system": system, "turns": turns, "response": messages[t]["content"]}
        if messages[t].get("tool_calls"):
            # Tool-use targets keep their calls (D-20261002-15); an empty content is then valid.
            cand["tool_calls"] = messages[t]["tool_calls"]
        if cand["target_domain"] == "strict_c":
            # Executable evidence only when the row carries explicit code+testbench fields;
            # traced prose is reasoning-only and must never be called oracle-verified.
            code, testbench = row.get("code"), row.get("testbench")
            if isinstance(code, str) and isinstance(testbench, str):
                cand.update(code=code, testbench=testbench, evidence_mode="sandbox_candidate")
            else:
                cand["evidence_mode"] = "reasoning_only"
        rid = row.get("id") or _sha(raw)
        out.append({**base, "id": f"{rid}#{t}" if len(indices) > 1 else rid, "domain": "teacher", "candidate": cand})
    return out


def build(input_root, output, accepted_database=None, cmsamples=None):
    rows, seen, family_counts = [], {}, {}
    cm = load_index(Path(cmsamples)) if cmsamples else None
    paths = [path for tier in Path(input_root).glob('T[1-9]V[0-9]*')
             for target in tier.iterdir() if target.is_dir()
             for split in ('train', 'eval')
             for path in [target / f'{split}.jsonl'] if path.is_file()]
    for path in sorted(paths):
        with path.open(encoding='utf-8') as stream:
            for line, raw in enumerate(stream, 1):
                if not raw.strip():
                    continue
                for record in project_row(json.loads(raw), path, line):
                    keys = domain_dedupe_keys(record)
                    content = keys[0].split(':', 1)[1]
                    family = keys[1].split(':', 1)[1] if len(keys) > 1 else None
                    if cm and cm.has_content(content):
                        record['dedupe_of'] = 'cmSamples'
                    elif content in seen:
                        record['dedupe_of'] = seen[content]
                    else:
                        seen[content] = record['id']
                        if family:
                            family_counts[family] = family_counts.get(family, 0) + 1
                    record['content_key'], record['family_key'] = content, family
                    rows.append(record)
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest = {'schema': 1, 'source_root': str(input_root), 'rows': rows,
                'judge_calls_if_all_unique': 2 * ((sum(1 for r in rows if not r.get('dedupe_of')) + 3) // 4)}
    output.write_text(json.dumps(manifest, sort_keys=True, indent=2) + '\n')
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cmsamples', type=Path)
    args = parser.parse_args()
    result = build(args.input_root, args.output, cmsamples=args.cmsamples)
    print(json.dumps({'rows': len(result['rows']), 'unique': sum(not r.get('dedupe_of') for r in result['rows']),
                      'expected_judge_calls': result['judge_calls_if_all_unique']}))


if __name__ == '__main__': main()
