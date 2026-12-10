import json
import os
import sys

import pytest
import torch


GEM = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(GEM)
if GEM not in sys.path:
    sys.path.insert(0, GEM)
if REPO not in sys.path:
    sys.path.insert(0, REPO)

import train_synthetic_weights as milestone  # noqa: E402
from checkpoint_metadata import (  # noqa: E402
    load_checkpoint_consumer_bundle,
    load_checkpoint_run_config,
    sha256_file,
)
from tokenizer import ReasoningTokenizer  # noqa: E402
from train_tokenizer import train_canonical_bundle  # noqa: E402


@pytest.fixture
def restore_pipeline_imports():
    paths = list(sys.path)
    modules = {
        name: module for name, module in sys.modules.items()
        if name == "src" or name.startswith("src.")
    }
    try:
        yield
    finally:
        sys.path[:] = paths
        for name in list(sys.modules):
            if name == "src" or name.startswith("src."):
                del sys.modules[name]
        sys.modules.update(modules)


def test_tiny_fresh_think_v1_chain_is_exactly_bound(
    tmp_path, monkeypatch, restore_pipeline_imports,
):
    monkeypatch.setenv("C_MODELS_DEVICE", "cpu")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "manual_seed_all", lambda seed: None)
    dataset_json = tmp_path / "strict.json"
    strict_jsonl = tmp_path / "strict.jsonl"
    english_jsonl = tmp_path / "english.jsonl"
    tokenizer_path = tmp_path / "tokenizer.think-v1.json"
    checkpoint_path = tmp_path / "milestone1.pt"
    reasoning = (
        "Per ISO C11, returning zero is defined for this parameter-free "
        "function and exactly satisfies the requested result."
    )
    dataset_json.write_text(json.dumps([{
        "quadruplet": {
            "instruction": "Implement int f(void) returning zero.",
            "reasoning": reasoning,
            "code": "int f(void){return 0;}",
            "testbench": "int main(void){return 0;}",
        }
    }]), encoding="utf-8")

    convert = milestone._load_c_converter()
    convert(
        str(dataset_json), str(strict_jsonl), require_verification=False)
    english_jsonl.write_text(json.dumps({
        "instruction": "Does P entail P?",
        "response": (
            "<think>By identity, proposition P entails itself exactly.</think>"
            "Yes."
        ),
    }) + "\n", encoding="utf-8")
    train_canonical_bundle(
        [str(strict_jsonl), str(english_jsonl)],
        str(tokenizer_path),
        vocab_size=320,
    )

    history = milestone.run(
        dataset_json=str(dataset_json),
        dataset_jsonl=str(strict_jsonl),
        tokenizer_path=str(tokenizer_path),
        checkpoint_path=str(checkpoint_path),
        seq_len=256,
        d_model=32,
        num_heads=4,
        n_layers=1,
        vocab_size=320,
        batch_size=1,
        require_verification=False,
    )

    assert history
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    assert state and all(torch.isfinite(value).all() for value in state.values())
    tokenizer = ReasoningTokenizer.load(tokenizer_path)
    assert tokenizer.has_native_think_tokens
    run_config = load_checkpoint_run_config(checkpoint_path)
    assert run_config["reasoning_format"] == "think-v1"
    assert run_config["tokenizer_sha256"] == sha256_file(tokenizer_path)
    assert run_config["jsonl_sha256"] == sha256_file(strict_jsonl)

    with load_checkpoint_consumer_bundle(
        checkpoint_path,
        tokenizer_path,
        {field: None for field in (
            "d_model", "num_heads", "n_layers", "n_kv_heads", "seq_len",
            "rope_theta", "d_ff", "use_mla", "use_moe", "num_experts",
            "moe_top_k", "moe_aux_coef",
        )},
    ) as bundle:
        assert bundle.snapshot.tokenizer_sha256 == sha256_file(tokenizer_path)
        assert bundle.snapshot.run_config["reasoning_format"] == "think-v1"

    # Exercise real stage writers and optimizers, not oracle or sampling quality.
    import run_grpo_reinforcement as grpo
    import train_english_meaning as english
    import train_evolved_weights as evolved
    from main import TinyLanguageModel
    from validate_checkpoint_chain import validate_sequential_checkpoint_chain
    from src.generation import teacher, topic_tree
    from src.verification import engine, reward

    testbench = "int f(void); int main(void){return f()==0?0:1;}"

    class FixtureTeacher:
        model_name = "offline-fixture"
        base_url = "http://127.0.0.1:1"
        max_tokens = 64
        reasoning_effort = "low"
        samples_per_call = 1
        teacher_profile = "standard"

        def __init__(self, **kwargs):
            pass

        async def generate_quadruplet(self, topic):
            return {
                "instruction": "Implement int f(void) returning zero.",
                "code": "int f(void){return 0;}",
                "testbench": testbench,
            }

        async def generate_testbench(self, *args, **kwargs):
            return testbench

    class FixtureVerifier:
        def __init__(self, *, container_mode, require_distinct_outputs):
            assert container_mode is True and require_distinct_outputs is True
            self.container_mode = container_mode
            self.require_distinct_outputs = require_distinct_outputs

        def verify_testbench_discriminates(self, code, tests):
            assert code == "int f(void){return 0;}" and tests == testbench
            return {"conclusive": True, "discriminates": True}

    class FixtureReward:
        def __init__(self, verifier):
            self.verifier = verifier

        def correctness_reward_corroborated_checked(self, code, tests):
            assert tests and all(tb == testbench and disc for tb, disc in tests)
            assert code in {"int f(void){return 0;}", "int f(void){return 1;}"}
            return 3.0 if "return 0;" in code else 2.0

    def fixture_generate(self, input_ids, **kwargs):
        assert input_ids.device.type == "cpu"
        completions = [
            tokenizer.encode(f"Defined.</think>int f(void){{return {value};}}")
            + [tokenizer.eos_id]
            for value in (0, 1)
        ]
        assert input_ids.shape[0] == len(completions)
        assert max(map(len, completions)) <= kwargs["max_new_tokens"]
        width = max(map(len, completions))
        rows = [
            prefix.tolist() + completion
            + [tokenizer.eos_id] * (width - len(completion))
            for prefix, completion in zip(input_ids, completions)
        ]
        return torch.tensor(rows, dtype=torch.long, device=input_ids.device)

    grpo_path = tmp_path / "grpo.pt"
    with monkeypatch.context() as external:
        external.setattr(teacher, "TeacherModel", FixtureTeacher)
        external.setattr(topic_tree, "get_all_topics", lambda: ["Return zero"])
        external.setattr(engine, "VerificationEngine", FixtureVerifier)
        external.setattr(reward, "VerificationReward", FixtureReward)
        external.setattr(TinyLanguageModel, "generate", fixture_generate)
        external.setattr(sys, "argv", [
            "run_grpo_reinforcement.py", "--checkpoint", str(checkpoint_path),
            "--tokenizer", str(tokenizer_path), "--out", str(grpo_path),
            "--epochs", "1", "--topics-per-epoch", "1", "--group-size", "2",
            "--max-new-tokens", "64",
        ])
        grpo.main()

    english_source = tmp_path / "english.json"
    english_source.write_text(json.dumps([{
        "instruction": "Does P entail P?",
        "thought": (
            "By the identity rule of formal logic, assuming proposition P "
            "directly establishes P without any additional premises."
        ),
        "response": "Yes.",
    }]), encoding="utf-8")
    english_path = tmp_path / "english.pt"
    monkeypatch.setattr(sys, "argv", [
        "train_english_meaning.py", "--base-weights", str(grpo_path),
        "--dataset-json", str(english_source),
        "--dataset-jsonl", str(tmp_path / "english-continuation.jsonl"),
        "--tokenizer", str(tokenizer_path), "--out", str(english_path),
        "--allow-unverified",
    ])
    english.main()

    for name in (
        "DEFAULT_STRICT_C_EVOLVED_JSONL", "DEFAULT_ENGLISH_EVOLVED_JSONL",
        "DEFAULT_COMBINED_EVOLVED_JSONL",
    ):
        monkeypatch.setattr(evolved, name, str(tmp_path / f"{name}.jsonl"))
    evolved_path = tmp_path / "evolved.pt"
    monkeypatch.setattr(sys, "argv", [
        "train_evolved_weights.py", "--base-weights", str(english_path),
        "--c-evolved", str(dataset_json), "--eng-evolved", str(english_source),
        "--tokenizer", str(tokenizer_path), "--out", str(evolved_path),
        "--allow-unverified", "--skip-default-preference-refinement",
    ])
    evolved.main()

    paths = {
        "milestone1": checkpoint_path, "grpo": grpo_path,
        "english_continuation": english_path, "evolved_continuation": evolved_path,
    }
    previous = state
    for path in (grpo_path, english_path, evolved_path):
        current = torch.load(path, map_location="cpu", weights_only=True)
        assert all(torch.isfinite(value).all() for value in current.values())
        assert any(not torch.equal(current[key], previous[key]) for key in current)
        previous = current
    validate_sequential_checkpoint_chain(
        paths, tokenizer_path,
        tokenizer_manifest_path=run_config["tokenizer_manifest"],
        tokenizer_source_paths={
            str(path): path for path in (strict_jsonl, english_jsonl)
        },
        grpo_reward_replayer=FixtureReward(FixtureVerifier(
            container_mode=True, require_distinct_outputs=True)),
    )
