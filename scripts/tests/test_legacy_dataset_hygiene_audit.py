import importlib.util
import json
from pathlib import Path


REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "audits" / "legacy_dataset_hygiene_audit.py"


def load_module():
    spec = importlib.util.spec_from_file_location(
        "legacy_dataset_hygiene_audit_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + "\n", encoding="utf-8")


def test_quarantined_weak_mutations_do_not_fail(tmp_path):
    module = load_module()
    write_json(
        tmp_path / "strict_c_pipeline/data/quarantine_pre_hardened_gate/"
        "mutated_dataset.json",
        [{"verification": {"success": True}}],
    )
    write_json(
        tmp_path / "strict_c_pipeline/data/quarantine/dropped_records.json",
        {"dataset.json": [{"id": 1}], "star_dataset_iter1.json": []},
    )
    write_json(
        tmp_path / "strict_c_pipeline/data/bugfix_candidates.json",
        [{"verification": {"success": False}}],
    )

    report = module.audit_legacy_hygiene(tmp_path)

    assert report["ok"] is True
    assert report["failures"] == []
    assert report["observations"]["quarantined_weak_mutation_rows"] == 1
    assert report["observations"]["dropped_record_rows"] == 1
    assert report["observations"]["bugfix_candidate_rows"] == 1


def test_live_verified_legacy_mutated_dataset_fails(tmp_path):
    module = load_module()
    write_json(
        tmp_path / "strict_c_pipeline/data/verified/mutated_dataset.json",
        [{"verification": {"success": True}}],
    )

    report = module.audit_legacy_hygiene(tmp_path)

    assert report["ok"] is False
    assert report["failures"] == [{
        "path": "strict_c_pipeline/data/verified/mutated_dataset.json",
        "row": 0,
        "reason": module.LIVE_MUTATION_REASON,
    }]


def test_live_root_legacy_mutated_dataset_fails(tmp_path):
    module = load_module()
    write_json(
        tmp_path / "strict_c_pipeline/data/mutated_dataset.json",
        [{"verification": {"success": True}}],
    )

    report = module.audit_legacy_hygiene(tmp_path)

    assert report["ok"] is False
    assert report["failures"][0]["path"] == (
        "strict_c_pipeline/data/mutated_dataset.json"
    )
    assert report["failures"][0]["row"] == 0


def test_live_current_mutation_pairs_are_allowed(tmp_path):
    module = load_module()
    write_json(
        tmp_path / "strict_c_pipeline/data/verified/mutated_dataset.json",
        [
            {
                "source": "mutation-verified",
                "verification": {
                    "success": True,
                    "original_passes": True,
                    "buggy_fails": True,
                },
            },
            {
                "source": "rejudge-gold-defect-repaired",
                "verification": {"success": True},
                "buggy_verification": {
                    "buggy_fails": True,
                    "failure_kind": "testbench_rejection",
                },
            },
        ],
    )

    report = module.audit_legacy_hygiene(tmp_path)

    assert report["ok"] is True
    assert report["observations"]["live_current_mutation_rows"] == 2


def test_main_returns_nonzero_for_live_legacy_path(tmp_path, capsys):
    module = load_module()
    write_json(
        tmp_path / "strict_c_pipeline/data/verified/mutated_dataset.json",
        [{"verification": {"success": True}}],
    )

    rc = module.main([str(tmp_path), "--json"])

    assert rc == 1
    output = json.loads(capsys.readouterr().out)
    assert output["ok"] is False
