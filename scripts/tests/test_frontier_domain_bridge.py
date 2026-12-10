import json
import pytest
import fable_gpt55_transport as transport
from judge_review_consumer import candidate_binding


@pytest.mark.parametrize("response", ["Yes.", "Undetermined."])
def test_english_prechecks_leave_semantics_to_single_judge(tmp_path, monkeypatch, response):
    pins = {"fixture": "a" * 64}
    monkeypatch.setattr(transport, "source_pins", lambda: pins)
    (tmp_path / "sources.json").write_text(json.dumps(pins))
    task = {"domain": "english", "instruction": "Given P, is Q determined?",
            "validator_sha256": transport.shared._digest(transport.Path(transport.__file__))}
    candidate = {"instruction": task["instruction"], "response": response,
                 "evidence": "No premise fixes Q; both values are possible."}
    result = transport.dispatch("verify-domain", tmp_path, {"task": task, "candidate": candidate})
    assert result["status"] == "pass"
    assert result["semantic_acceptance"] == "pending_single_judge"
    assert result["local_evidence"]["domain_verified"] is False
    assert result["binding"] == candidate_binding(task, candidate)
    assert (tmp_path / ("domain-" + result["binding"] + ".json")).is_file()


def test_bridge_rejects_stale_source_before_verification(tmp_path, monkeypatch):
    monkeypatch.setattr(transport, "source_pins", lambda: {"fixture": "a" * 64})
    (tmp_path / "sources.json").write_text('{}')
    task = {"domain": "english", "instruction": "Given P, does P follow?"}
    candidate = {"instruction": task["instruction"], "response": "Yes.", "evidence": "P is a premise."}
    with pytest.raises(ValueError, match="sources changed"):
        transport.dispatch("verify-domain", tmp_path, {"task": task, "candidate": candidate})
