import os
import sys
from contextlib import contextmanager

import pytest


SCRIPTS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)

import admit_english_candidates as english_admit  # noqa: E402
import admit_output_candidates as strict_admit  # noqa: E402


def _install_lock_spies(monkeypatch, module):
    events = []

    @contextmanager
    def fake_lock(path):
        events.append(("lock", os.fspath(path)))
        try:
            yield
        finally:
            events.append(("unlock", os.fspath(path)))

    def fake_locked(args, seed_path, out_path, **kwargs):
        assert events == [("lock", os.fspath(out_path))]
        events.append(("transaction", os.fspath(out_path)))
        return 17

    monkeypatch.setattr(module, "verified_dataset_transaction_lock", fake_lock)
    monkeypatch.setattr(module, "_main_locked", fake_locked)
    return events


def test_english_main_holds_destination_lock_around_complete_transaction(
    monkeypatch, tmp_path
):
    events = _install_lock_spies(monkeypatch, english_admit)
    out = tmp_path / "english-worker.json"
    source_root = tmp_path / "source"
    source_root.mkdir()
    source = source_root / "english_candidates_0001.jsonl"
    source.write_text("", encoding="utf-8")
    rc = english_admit.main([
        "--seed", str(tmp_path / "seed.json"),
        "--out", str(out),
        "--source", str(source),
    ])
    assert rc == 17
    assert events == [
        ("lock", str(out)),
        ("transaction", str(out)),
        ("unlock", str(out)),
    ]


def test_strict_main_holds_destination_lock_around_complete_transaction(
    monkeypatch, tmp_path
):
    events = _install_lock_spies(monkeypatch, strict_admit)
    out = tmp_path / "strict-worker.json"
    source = tmp_path / "candidate.jsonl"
    source.write_text("", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", [
        "admit_output_candidates.py",
        "--seed", str(tmp_path / "seed.json"),
        "--out", str(out),
        "--source", str(source),
    ])
    rc = strict_admit.main()
    assert rc == 17
    assert events == [
        ("lock", str(out)),
        ("transaction", str(out)),
        ("unlock", str(out)),
    ]


@pytest.mark.parametrize("protected", ["out", "seed", "source"])
def test_strict_rejects_audit_alias_before_io(tmp_path, protected):
    seed = tmp_path / "seed.json"
    out = tmp_path / "out.json"
    source = tmp_path / "candidate.jsonl"
    paths = {"seed": seed, "out": out, "source": source}
    with pytest.raises(ValueError, match="--audit-log aliases"):
        strict_admit._validate_transaction_paths(
            seed, out, [source], str(paths[protected])
        )


def test_strict_rejects_symlinked_audit_source_alias(tmp_path):
    source = tmp_path / "candidate.jsonl"
    source.write_text("{}\n", encoding="utf-8")
    audit = tmp_path / "audit.jsonl"
    audit.symlink_to(source)
    with pytest.raises(ValueError, match="candidate source"):
        strict_admit._validate_transaction_paths(
            tmp_path / "seed.json",
            tmp_path / "out.json",
            [source],
            str(audit),
        )


@pytest.mark.parametrize("module", [strict_admit, english_admit])
@pytest.mark.parametrize("alias_kind", ["same", "symlink", "hardlink"])
def test_admission_rejects_seed_out_aliases(tmp_path, module, alias_kind):
    seed = tmp_path / "seed.json"
    seed.write_text("[]", encoding="utf-8")
    if alias_kind == "same":
        out = seed
    else:
        out = tmp_path / "out.json"
        if alias_kind == "symlink":
            out.symlink_to(seed)
        else:
            os.link(seed, out)
    source_root = tmp_path / "source"
    source_root.mkdir()
    source = source_root / "english_candidates_0001.jsonl"
    source.write_text("{}\n", encoding="utf-8")

    args = (seed, out, [source], [], None) if module is english_admit else (
        seed, out, [source], None)
    with pytest.raises(ValueError, match="--out aliases --seed"):
        module._validate_transaction_paths(*args)


@pytest.mark.parametrize("label", ["seed", "out", "audit"])
def test_english_rejects_paths_inside_manifest_root(tmp_path, label):
    root = tmp_path / "generation"
    root.mkdir()
    source = root / "english_candidates_0001.jsonl"
    values = {
        "seed": root / "seed.json",
        "out": root / "out.json",
        "audit": root / "audit.jsonl",
    }
    seed = values["seed"] if label == "seed" else tmp_path / "seed.json"
    out = values["out"] if label == "out" else tmp_path / "out.json"
    audit = str(values["audit"]) if label == "audit" else None
    with pytest.raises(ValueError, match=f"--{label}"):
        english_admit._validate_transaction_paths(
            seed, out, [source], [], audit
        )


def test_english_rejects_destination_inside_external_dupe_root(tmp_path):
    source_root = tmp_path / "source"
    source_root.mkdir()
    source = source_root / "english_candidates_0001.jsonl"
    dupe_root = tmp_path / "dupes"
    dupe_root.mkdir()
    with pytest.raises(ValueError, match="--out"):
        english_admit._validate_transaction_paths(
            tmp_path / "seed.json",
            dupe_root / "out.json",
            [source],
            [dupe_root],
            None,
        )


@pytest.mark.parametrize("label", ["seed", "out"])
def test_english_rejects_hardlinked_dataset_candidate_alias(tmp_path, label):
    source_root = tmp_path / "source"
    source_root.mkdir()
    source = source_root / "english_candidates_0001.jsonl"
    source.write_text("{}\n", encoding="utf-8")
    seed = tmp_path / "seed.json"
    out = tmp_path / "out.json"
    os.link(source, seed if label == "seed" else out)

    with pytest.raises(ValueError, match=f"--{label} aliases candidate"):
        english_admit._validate_transaction_paths(
            seed, out, [source], [], None
        )


@pytest.mark.parametrize("protected_kind", ["source", "dupe"])
def test_english_main_rejects_contained_out_without_root_mutation(
    tmp_path, protected_kind
):
    source_root = tmp_path / "source"
    source_root.mkdir()
    source = source_root / "english_candidates_0001.jsonl"
    source.write_text("", encoding="utf-8")
    dupe_root = tmp_path / "dupe"
    dupe_root.mkdir()
    (dupe_root / "english_candidates_0001.jsonl").write_text(
        "", encoding="utf-8"
    )
    protected = source_root if protected_kind == "source" else dupe_root
    before = sorted(path.name for path in protected.iterdir())
    args = [
        "--seed", str(tmp_path / "seed.json"),
        "--out", str(protected / "worker.json"),
        "--source", str(source),
    ]
    if protected_kind == "dupe":
        args.extend(["--dupe-root", str(dupe_root)])
    with pytest.raises(ValueError, match="--out"):
        english_admit.main(args)
    assert sorted(path.name for path in protected.iterdir()) == before


@pytest.mark.parametrize("protected_name", [
    ".english_generation_run.json",
    "english_candidates_0002.jsonl",
])
def test_english_audit_open_rejects_hardlinked_protected_input(
    tmp_path, protected_name
):
    root = tmp_path / "generation"
    root.mkdir()
    source = root / "english_candidates_0001.jsonl"
    source.write_text("", encoding="utf-8")
    protected = root / protected_name
    protected.write_text("protected", encoding="utf-8")
    audit = tmp_path / "audit.jsonl"
    os.link(protected, audit)
    before = protected.read_bytes()
    with pytest.raises(ValueError, match="singly-linked|protected input"):
        english_admit.open_disjoint_append_log(
            audit,
            protected_paths=english_admit._iter_protected_tree_entries([root]),
        )
    assert protected.read_bytes() == before
