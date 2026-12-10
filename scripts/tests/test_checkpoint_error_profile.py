import copy

import pytest

from checkpoint_error_profile import (
    require_targetable_profile_signal,
    validate_checkpoint_error_profile,
)


def _profile():
    return {
        "schema_version": 2,
        "generated_by": "gem_pipeline/harvest_checkpoint_errors.py",
        "histogram": {"compile_error": 2, "wrong_output": 1},
        "provenance": {
            "source_revision": "0" * 40,
            "checkpoint": "checkpoint.pt",
            "checkpoint_sha256": "a" * 64,
            "checkpoint_training_state_sha256": "2" * 64,
            "tokenizer": "tokenizer.json",
            "tokenizer_sha256": "b" * 64,
            "tokenizer_manifest": "tokenizer.json.manifest.json",
            "tokenizer_manifest_sha256": "c" * 64,
            "dataset": "dataset.json",
            "dataset_sha256": "d" * 64,
            "dataset_rows": 10,
            "jsonl_sha256": "e" * 64,
            "reasoning_format": "think-v1",
            "architecture": {
                "d_model": 32, "num_heads": 4, "n_layers": 1,
                "n_kv_heads": 4, "seq_len": 64, "rope_theta": 10000.0,
                "d_ff": 128, "use_mla": False, "use_moe": False,
                "num_experts": 0, "moe_top_k": 2, "moe_aux_coef": 0.01,
            },
            "selected_case_sha256": "f" * 64,
            "result_sha256": "1" * 64,
            "sampling": {
                "seed": 0, "sample_count": 2, "group_size": 2,
                "max_new_tokens": 64, "seq_len": 64,
                "temperature": 0.8, "top_k": 10, "greedy": False,
            },
            "verifier": {
                "container_mode": True, "link": True,
                "require_distinct_outputs": True,
                "container_image_reference": "verifier:test",
                "container_image": "sha256:" + "9" * 64,
                "gcc_version": "gcc 13.3.0",
                "exec_timeout": 5, "docker_timeout": 60,
                "exec_cpus": "1", "exec_memory": "512m",
            },
            "runtime": {
                "deterministic_algorithms": True,
                "python": "3.12", "torch": "2.12", "device": "cpu",
            },
            "stats": {
                "cases": 2, "rollouts": 4, "classified": 3,
                "excluded": 1, "passed": 0,
                "raw_failure_kinds": {"compilation": 2,
                                      "testbench_rejection": 1,
                                      "no_generation": 1},
            },
        },
    }


def test_accepts_complete_consistent_profile():
    assert validate_checkpoint_error_profile(_profile())["histogram"] == {
        "compile_error": 2, "wrong_output": 1,
    }


def test_rejects_single_rollout_group_even_when_accounting_is_consistent():
    document = _profile()
    document["histogram"] = {"compile_error": 2}
    document["provenance"]["sampling"]["group_size"] = 1
    document["provenance"]["stats"].update({
        "rollouts": 2,
        "classified": 2,
        "excluded": 0,
        "passed": 0,
        "raw_failure_kinds": {"compilation": 2},
    })

    with pytest.raises(ValueError, match=r"sampling\.group_size must be at least 2"):
        validate_checkpoint_error_profile(document)


@pytest.mark.parametrize("mutate", [
    lambda doc: doc.update(schema_version=1),
    lambda doc: doc["histogram"].update(mystery=1),
    lambda doc: doc["provenance"].update(dataset_sha256="not-a-hash"),
    lambda doc: doc["provenance"]["stats"].update(classified=2),
    lambda doc: doc["provenance"]["architecture"].update(d_model=None),
    lambda doc: doc["provenance"]["sampling"].update(seq_len=None),
    lambda doc: doc["provenance"]["runtime"].update(
        deterministic_algorithms=False),
])
def test_rejects_schema_provenance_and_accounting_drift(mutate):
    document = copy.deepcopy(_profile())
    mutate(document)
    with pytest.raises(ValueError):
        validate_checkpoint_error_profile(document)


def test_targetable_signal_refuses_compile_only_profile():
    with pytest.raises(RuntimeError, match="only 0 targetable"):
        require_targetable_profile_signal({"compile_error": 100})

    signal = require_targetable_profile_signal({
        "compile_error": 100, "sanitizer": 20, "wrong_output": 15,
    })
    assert signal["targetable_total"] == 35
