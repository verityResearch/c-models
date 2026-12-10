import py_compile
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]


def test_promoted_measurement_scripts_are_visible_and_portable():
    scripts = [
        ROOT / "scripts" / "audits" / "q3_admit_tightening.py",
        ROOT / "scripts" / "audits" / "p3_acceptance_check.py",
        ROOT / "scripts" / "audits" / "masked_mechanism_probe.py",
        ROOT / "scripts" / "audits" / "plan_seq_len_buckets.py",
    ]

    for script in scripts:
        assert script.exists()
        source = script.read_text()
        assert "/home/user" not in source
        py_compile.compile(str(script), doraise=True)


def test_masked_probe_does_not_weaken_process_sandbox_default():
    source = (
        ROOT / "scripts" / "audits" / "masked_mechanism_probe.py"
    ).read_text(encoding="utf-8")
    assert 'os.environ.setdefault("STRICT_C_SANDBOX"' not in source
    assert 'os.environ["STRICT_C_SANDBOX"]' not in source
    assert "VerificationEngine(container_mode=False)" in source


@pytest.mark.parametrize(
    "member",
    (
        '"metadata":NaN',
        '"metadata":1e400',
        '"metadata":1,"metadata":2',
    ),
)
def test_p3_gate_rejects_ambiguous_verified_corpus(
    tmp_path, monkeypatch, member
):
    from audits import p3_acceptance_check as p3

    row = (
        '{"verification":{"success":true},'
        '"quadruplet":{"instruction":"x"},'
        + member
        + "}"
    )
    corpus = tmp_path / "corpus.json"
    corpus.write_text("[" + ",".join([row] * 32) + "]", encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "p3_acceptance_check.py",
            "--corpus",
            str(corpus),
            "--axis",
            "composition_depth",
            "--edges",
            "0.5",
            "--n-min",
            "1",
        ],
    )
    with pytest.raises(ValueError):
        p3.main()
