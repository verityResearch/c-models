"""Tests for scripts/dedupe_verify.py against a tiny synthetic dataset and a stub builder module."""
import hashlib
import json
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

RUNNER = Path(__file__).resolve().parents[1] / "dedupe_verify.py"
STUB = textwrap.dedent('''
    import re
    def problem_key(messages):
        return next(m["content"] for m in messages if m["role"] == "user").lower()
    def normalized_response(messages, targets):
        return re.sub(r"\\d+", "N", " ".join(messages[i]["content"] for i in targets).lower())
    def _shingles(text, k=5):
        w = re.sub(r"\\d+", "N", text.lower()).split()
        return {" ".join(w)} if len(w) <= k else {" ".join(w[i:i + k]) for i in range(len(w) - k + 1)}
''')


def sha(b):
    return hashlib.sha256(b).hexdigest()


def build(root: Path, rows, eval_split=False, exclude=None, undeclared=False):
    (root / "cms" / "tools").mkdir(parents=True)
    (root / "cms" / "tools" / "build_teacher_datasets_from_release.py").write_text(STUB)
    d = root / "ds"
    (d / "teacher").mkdir(parents=True)
    train, corpus, detail = [], [], []
    for i, (user, answer) in enumerate(rows):
        sid = f"teacher/cat/{i:04d}"
        payload = json.dumps({"n": i})
        train.append(json.dumps({"id": sid, "messages": [{"role": "user", "content": user},
                                                          {"role": "assistant", "content": answer}],
                                 "target_turn_indices": [1]}).encode())
        corpus.append(json.dumps({"sample_id": sid, "payload": payload, "sample_sha256": sha(payload.encode())}).encode())
        detail.append({"sample_id": sid, "content_key": sha(user.encode() + answer.encode()), "family_key": f"f{i % 3}"})
    (d / "teacher" / "train.jsonl").write_bytes(b"\n".join(train) + b"\n")
    (d / "teacher" / "corpus.jsonl").write_bytes(b"\n".join(corpus) + b"\n")
    if eval_split:
        (d / "teacher" / "eval.jsonl").write_text("{}\n")
    rep = {"teacher": {"family_cap": 20, "problem_cap": 6, "response_cap": 20}}
    m = {"dedupe_report": rep, "train_near_duplicate_report": {"teacher": {"clusters": 0, "rows_in_clusters": 0}},
         "extra_rows": {},
         "domains": {"teacher": {"corpus_sha256": sha((d / "teacher" / "corpus.jsonl").read_bytes()),
                                 "train_sha256": sha((d / "teacher" / "train.jsonl").read_bytes()), "rows_detail": detail}}}
    m["dedupe_report_sha256"] = sha(json.dumps({"dedupe_report": rep, "train_near_duplicate_report": m["train_near_duplicate_report"],
                                                "extra_rows": {}}, sort_keys=True, separators=(",", ":")).encode())
    if exclude is not None:     # exclude: list of ids written to an exclusion file whose sha256 the manifest carries, inside the hash
        ef = root / "excl.json"
        ef.write_text(json.dumps({"sample_ids": exclude}))
        m["exclusions"] = {"path": str(ef), "sha256": sha(ef.read_bytes()), "count": len(exclude), "decision": "D-test"}
        m["dedupe_hash_keys"] = ["dedupe_report", "train_near_duplicate_report", "extra_rows"] + ([] if undeclared else ["exclusions"])
        m["dedupe_report_sha256"] = sha(json.dumps({k: m.get(k, {}) for k in m["dedupe_hash_keys"]}, sort_keys=True,
                                                    separators=(",", ":")).encode())
    (d / "manifest.json").write_text(json.dumps(m))
    return d, root / "cms"


def run(d, cms, *extra):
    out = d.parent / "report.json"
    p = subprocess.run([sys.executable, str(RUNNER), "--dataset", str(d), "--cmsamples", str(cms), "--out", str(out), *extra],
                       capture_output=True, text=True)
    return p.returncode, (json.loads(out.read_text()) if out.exists() else None)


class DedupeVerifyTests(unittest.TestCase):
    def test_clean_dataset_passes_with_schema(self):
        with tempfile.TemporaryDirectory() as t:
            d, cms = build(Path(t), [(w + " is the topic of this distinct question", "answer " + w) for w in ("alpha", "bravo", "charlie", "delta", "echo")])
            code, r = run(d, cms)
            self.assertEqual(code, 0, r and r["failed"])
            self.assertEqual(r["schema_version"], "cmsamples-dedupe-verify/1")
            self.assertTrue(r["all_passed"])
            self.assertEqual(r["manifest_sha256"], sha((d / "manifest.json").read_bytes()))

    def test_exact_duplicate_and_shipped_eval_fail(self):
        with tempfile.TemporaryDirectory() as t:
            d, cms = build(Path(t), [("same question", "same answer"), ("same question", "same answer")], eval_split=True)
            code, r = run(d, cms)
            self.assertEqual(code, 1)
            self.assertIn("teacher.no_exact_duplicate_rows", r["failed"])
            self.assertIn("teacher.no_discarded_eval_set_shipped", r["failed"])

    def test_tampered_train_breaks_binding(self):
        with tempfile.TemporaryDirectory() as t:
            d, cms = build(Path(t), [("q one", "a"), ("q two", "b")])
            with open(d / "teacher" / "train.jsonl", "a") as f:
                f.write("\n")
            code, r = run(d, cms)
            self.assertIn("teacher.train_sha256", r["failed"])

    def test_print_dataset_sha_matches_report(self):
        with tempfile.TemporaryDirectory() as t:
            d, cms = build(Path(t), [("q one", "a"), ("q two", "b")])
            _, r = run(d, cms)
            p = subprocess.run([sys.executable, str(RUNNER), "--print-dataset-sha", "--dataset", str(d)],
                               capture_output=True, text=True)
            self.assertEqual(p.stdout.strip(), r["dataset_sha256"])

    def test_declared_hash_keys_and_exclusion_list_are_verified(self):
        rows = [(w + " is the topic of this distinct question", "answer " + w) for w in ("alpha", "bravo", "charlie", "delta")]
        with tempfile.TemporaryDirectory() as t:
            d, cms = build(Path(t), rows, exclude=["teacher/other/9999"])
            code, r = run(d, cms)
            self.assertEqual(code, 0, r and r["failed"])
            self.assertIn("exclusions.file_sha256", [c["id"] for c in r["checks"]])
        with tempfile.TemporaryDirectory() as t:       # a dataset that still contains an excluded id fails
            d, cms = build(Path(t), rows, exclude=["teacher/cat/0001"])
            code, r = run(d, cms)
            self.assertEqual(code, 1)
            self.assertIn("teacher.no_excluded_rows", r["failed"])
        with tempfile.TemporaryDirectory() as t:       # an exclusion list that is not inside the declared hash fails
            d, cms = build(Path(t), rows, exclude=["teacher/other/9999"], undeclared=True)
            code, r = run(d, cms)
            self.assertIn("exclusions.in_hash", r["failed"])


if __name__ == "__main__":
    unittest.main()
