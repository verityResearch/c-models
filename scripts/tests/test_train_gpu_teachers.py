import hashlib
import json

import pytest

import train_gpu_teachers as t


class FakeTokenizer:
    """Character-level stand-in that renders text and merges "\n\n" into one token,
    like Qwen3.6, and refuses a system-only list."""

    tags = {"system": "S:", "user": "U:", "assistant": "A:\n"}

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        if not any(m["role"] == "user" for m in messages):
            raise ValueError("No user query found in messages")
        text = "".join(self.tags[m["role"]] + m["content"] + "|" for m in messages)
        if add_generation_prompt:
            text += "A:\n"
        return text

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        ids, offsets, i = [], [], 0
        while i < len(text):
            step = 2 if text.startswith("\n\n", i) else 1
            ids.append(sum(map(ord, text[i:i + step])))
            offsets.append((i, i + step))
            i += step
        return {"input_ids": ids, "offset_mapping": offsets}


def row(i, domain="strict_c", **over):
    base = {"id": f"r{i}", "domain": domain, "partition": "train", "training_eligible": True,
            "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "q"},
                         {"role": "assistant", "content": "ans"}],
            "target_turn_indices": [2]}
    base.update(over)
    return base


def write(tmp_path, rows):
    p = tmp_path / "train.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return p, hashlib.sha256(p.read_bytes()).hexdigest()


def test_corpus_verified_and_loaded(tmp_path):
    p, sha = write(tmp_path, [row(1), row(2)])
    assert [r["id"] for r in t.load_corpus(p, sha, "strict_c")] == ["r1", "r2"]


@pytest.mark.parametrize("bad", [
    {"domain": "english"}, {"partition": "eval"}, {"training_eligible": False},
    {"target_turn_indices": [1]}, {"target_turn_indices": [9]}, {"target_turn_indices": []},
])
def test_corpus_rejects_bad_rows(tmp_path, bad):
    p, sha = write(tmp_path, [row(1, **bad)])
    with pytest.raises(SystemExit):
        t.load_corpus(p, sha, "strict_c")


def test_corpus_hash_mismatch_refuses(tmp_path):
    p, _ = write(tmp_path, [row(1)])
    with pytest.raises(SystemExit):
        t.load_corpus(p, "0" * 64, "strict_c")


def test_labels_cover_only_target_turns():
    [block] = t.tokenize([row(1)], FakeTokenizer(), context=64)
    prompt_len = len("S:s|U:q|A:\n")
    assert block["labels"][:prompt_len] == [-100] * prompt_len
    assert all(v != -100 for v in block["labels"][prompt_len:])


def test_boundary_newline_merge_is_labelled_not_rejected():
    # The generation prompt ends "A:\n"; the completion starts "\n..." so "\n\n" merges
    # across the boundary (the Qwen3.6 <think> case) and must not fail the check.
    r = row(1, messages=[{"role": "system", "content": "s"}, {"role": "user", "content": "q"},
                         {"role": "assistant", "content": "\n\nans"}])
    [block] = t.tokenize([r], FakeTokenizer(), context=64)
    assert sum(v != -100 for v in block["labels"]) >= 1


def test_multi_turn_target_gets_its_own_block_and_never_renders_system_alone():
    r = row(1, messages=[{"role": "system", "content": "s"}, {"role": "user", "content": "q"},
                         {"role": "assistant", "content": "a"}, {"role": "user", "content": "r"},
                         {"role": "assistant", "content": "b"}], target_turn_indices=[4])
    [block] = t.tokenize([r], FakeTokenizer(), context=64)
    assert block["id"] == "r1#4"
    labelled = [i for i, v in enumerate(block["labels"]) if v != -100]
    assert labelled and labelled[0] >= len("S:s|U:q|A:\na|U:r|A:\n") - 1


def test_overlong_example_refuses_instead_of_truncating():
    with pytest.raises(SystemExit):
        t.tokenize([row(1)], FakeTokenizer(), context=5)


def test_existing_output_refuses(tmp_path):
    p, sha = write(tmp_path, [row(1)])
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(SystemExit):
        t.main(["--domain", "strict_c", "--corpus", str(p), "--corpus-sha256", sha, "--base", str(tmp_path),
                "--base-repo", "x/y", "--base-revision", "a" * 40, "--governed-base-sha256", "b" * 64,
                "--track", "t1v1", "--output", str(out), "--dry-run"])


def test_qwen3_5_moe_targets_cover_text_attention_linear_attention_and_shared_experts_only():
    import re
    pattern = re.compile(t.lora_targets("qwen3_5_moe"))
    yes = ["model.language_model.layers.3.self_attn.q_proj", "model.language_model.layers.3.self_attn.o_proj",
           "model.language_model.layers.0.linear_attn.in_proj_qkv", "model.language_model.layers.0.linear_attn.in_proj_z",
           "model.language_model.layers.0.linear_attn.out_proj", "model.language_model.layers.5.mlp.shared_expert.up_proj"]
    no = ["model.language_model.layers.5.mlp.experts.gate_up_proj", "model.language_model.layers.5.mlp.gate",
          "model.visual.blocks.0.attn.qkv", "mtp.layers.0.self_attn.q_proj",
          "model.language_model.layers.0.linear_attn.in_proj_a"]
    assert all(pattern.fullmatch(n) for n in yes)
    assert not any(pattern.fullmatch(n) for n in no)
    assert t.lora_targets("gpt_oss") == list(t.TARGET_MODULES)


def test_expert_offload_map_puts_only_fused_experts_on_cpu():
    names = ["model.language_model.embed_tokens", "model.visual.blocks.0.attn.qkv",
             "model.language_model.layers.0.linear_attn.in_proj_qkv",
             "model.language_model.layers.0.mlp.experts",
             "model.language_model.layers.0.mlp.shared_expert.up_proj",
             "model.language_model.layers.39.self_attn.q_proj",
             "model.language_model.layers.39.mlp.experts",
             "model.language_model.norm", "lm_head"]
    names += [f"model.language_model.layers.{i}.input_layernorm" for i in range(40)]
    m = t.expert_offload_device_map(names, 2)
    assert {k for k, v in m.items() if v == "cpu"} == {
        "model.language_model.layers.0.mlp.experts", "model.language_model.layers.39.mlp.experts"}
    assert m["model.language_model.layers.0.linear_attn.in_proj_qkv"] == 0
    assert m["model.language_model.layers.39.self_attn.q_proj"] == 1
    assert m["model.language_model.embed_tokens"] == 0 and m["model.visual.blocks.0.attn.qkv"] == 0
    assert m["lm_head"] == 1 and m["model.language_model.norm"] == 1


def test_single_gpu_expert_offload_keeps_every_non_expert_on_gpu0():
    names = ["model.language_model.embed_tokens", "model.language_model.layers.0.mlp.experts",
             "model.language_model.layers.0.mlp.shared_expert.up_proj",
             "model.language_model.layers.39.self_attn.q_proj", "model.language_model.layers.39.mlp.experts",
             "lm_head", "mtp.layers.0.self_attn.q_proj"]
    m = t.expert_offload_device_map(names, 1)
    assert {v for k, v in m.items() if not k.endswith(".mlp.experts")} == {0}
    assert {v for k, v in m.items() if k.endswith(".mlp.experts")} == {"cpu"}


def test_text_only_qwen_load_gets_hybrid_targets_with_model_layers_prefix():
    import re
    pattern = re.compile(t.lora_targets("qwen3_5_moe_text"))
    for n in ("model.layers.3.self_attn.q_proj", "model.layers.0.linear_attn.in_proj_qkv",
              "model.layers.0.linear_attn.out_proj", "model.layers.5.mlp.shared_expert.gate_proj"):
        assert pattern.fullmatch(n), n
    for n in ("model.layers.5.mlp.experts.gate_up_proj", "model.layers.0.linear_attn.in_proj_a",
              "mtp.layers.0.self_attn.q_proj"):
        assert not pattern.fullmatch(n), n
    assert t.HYBRID_REQUIRED["qwen3_5_moe_text"] == ("linear_attn", "shared_expert")


def test_teacher_and_judge_domains_load_with_tool_calls_and_two_targets(tmp_path):
    call = [{"id": "c", "type": "function", "function": {"name": "f", "arguments": {}}}]
    teacher = row(1, "teacher", messages=[
        {"role": "system", "content": "s"}, {"role": "user", "content": "q"},
        {"role": "assistant", "content": "", "tool_calls": call},
        {"role": "tool", "name": "f", "tool_call_id": "c", "content": "{}"},
        {"role": "assistant", "content": "done"}], target_turn_indices=[2, 4])
    judge = row(2, "judge", messages=[
        {"role": "system", "content": "s"}, {"role": "user", "content": "task"},
        {"role": "assistant", "content": "solve"}, {"role": "user", "content": "cand"},
        {"role": "assistant", "content": "ok. Verdict: admit."}], target_turn_indices=[2, 4])
    assert "teacher" in t.DOMAINS and "judge" in t.DOMAINS
    for domain, value in (("teacher", teacher), ("judge", judge)):
        path = tmp_path / f"{domain}.jsonl"
        path.write_text(json.dumps(value) + "\n")
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        rows = t.load_corpus(path, sha, domain)
        assert rows[0]["target_turn_indices"] == [2, 4]
        with pytest.raises(SystemExit):
            t.load_corpus(path, sha, "english")


def test_draw_plan_legacy_is_unchanged_and_epochs_cover_every_block():
    import random
    legacy = t.draw_plan(322, 60, 5, 3407, 0)
    rnd = random.Random(3407)
    assert legacy == [[rnd.randrange(322) for _ in range(5)] for _ in range(60)]
    assert len({i for step in legacy for i in step}) < 322  # with replacement leaves blocks unseen
    steps = -(-2 * 322 // 5)
    plan = t.draw_plan(322, steps, 5, 3407, 2)
    flat = [i for step in plan for i in step]
    first, second = flat[:322], flat[322:644]
    assert sorted(first) == sorted(second) == list(range(322)) and first != second
    assert t.draw_plan(322, steps, 5, 3407, 2) == plan


def test_rank_share_partitions_every_draw_once_in_order():
    draws = [11, 7, 3, 9, 2, 5]
    parts = [t.rank_share(draws, r, 2) for r in range(2)]
    assert parts == [[11, 3, 2], [7, 9, 5]]
    assert sorted(sum(parts, [])) == sorted(draws)
    assert t.rank_share(draws, 0, 1) == draws


def test_device_map_first_gpu_shifts_only_the_gpu_index():
    names = ["model.embed_tokens", "model.layers.0.self_attn.q_proj", "model.layers.0.mlp.experts", "lm_head"]
    base = t.expert_offload_device_map(names, 1)
    shifted = t.expert_offload_device_map(names, 1, first_gpu=1)
    assert base == {"model.embed_tokens": 0, "model.layers.0.self_attn.q_proj": 0, "model.layers.0.mlp.experts": "cpu", "lm_head": 0}
    assert shifted == {"model.embed_tokens": 1, "model.layers.0.self_attn.q_proj": 1, "model.layers.0.mlp.experts": "cpu", "lm_head": 1}


def test_data_parallel_refuses_an_accumulation_that_changes_the_effective_batch(tmp_path):
    p, sha = write(tmp_path, [row(1)])
    args = ["--domain", "strict_c", "--corpus", str(p), "--corpus-sha256", sha, "--base", str(tmp_path),
            "--base-repo", "x/y", "--base-revision", "a" * 40, "--governed-base-sha256", "b" * 64,
            "--track", "t1v1", "--output", str(tmp_path / "out"), "--accumulation", "5", "--world-size", "2"]
    with pytest.raises(SystemExit) as err:
        t.main(args)
    assert "multiple of --world-size" in str(err.value)
    with pytest.raises(SystemExit):
        t.main(args[:-1] + ["0"])


def test_world_size_one_dry_run_is_unchanged(tmp_path, capsys):
    p, sha = write(tmp_path, [row(1)])
    base = tmp_path / "base"
    base.mkdir()
    (base / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"w": "m.safetensors"}}))
    (base / "m.safetensors").write_bytes(b"x")
    # no tokenizer in the fake base: the run must fail at tokenizer load, never at the new data-parallel code
    with pytest.raises(Exception):
        t.main(["--domain", "strict_c", "--corpus", str(p), "--corpus-sha256", sha, "--base", str(base),
                "--base-repo", "x/y", "--base-revision", "a" * 40, "--governed-base-sha256", "b" * 64,
                "--track", "t1v1", "--output", str(tmp_path / "out2"), "--dry-run"])


def test_micro_batches_default_is_one_row_per_forward_in_draw_order():
    lengths = {5: 100, 3: 50, 9: 200}
    assert t.micro_batches([5, 3, 9], lengths, 1, 0) == [[5], [3], [9]]
    assert t.micro_batches([5, 3, 9], lengths, 2, 0) == [[5, 3], [9]]


def test_micro_batch_tokens_packs_sorted_rows_within_the_padded_budget():
    lengths = {1: 100, 2: 900, 3: 400, 4: 450}
    groups = t.micro_batches([1, 2, 3, 4], lengths, 1, 1000)
    assert sorted(sum(groups, [])) == [1, 2, 3, 4]              # every draw exactly once
    for g in groups:
        assert len(g) * max(lengths[d] for d in g) <= 1000 or len(g) == 1
    assert groups == [[1, 3], [4], [2]]                          # 2 x 400 fits; adding 450 would make 3 x 450 > 1000


def test_gpu_experts_nf4_needs_one_rank(tmp_path):
    p, sha = write(tmp_path, [row(1)])
    args = ["--domain", "strict_c", "--corpus", str(p), "--corpus-sha256", sha, "--base", str(tmp_path),
            "--base-repo", "x/y", "--base-revision", "a" * 40, "--governed-base-sha256", "b" * 64,
            "--track", "t1v1", "--output", str(tmp_path / "out"), "--accumulation", "4", "--world-size", "2", "--gpu-experts", "nf4"]
    with pytest.raises(SystemExit) as err:
        t.main(args)
    assert "needs --world-size 1" in str(err.value)
    with pytest.raises(SystemExit):
        t.main(args[:-4] + ["--micro-batch", "0"])


def test_qexperts_module_compiles_and_nothing_is_imported_by_default():
    import py_compile
    py_compile.compile(str(__import__("pathlib").Path(t.__file__).with_name("qexperts.py")), doraise=True)
    assert "qexperts" not in __import__("sys").modules


def test_gpu_experts_nf4_needs_cpu_memory_flag_and_ce_chunk_is_validated(tmp_path):
    p, sha = write(tmp_path, [row(1)])
    base = ["--domain", "strict_c", "--corpus", str(p), "--corpus-sha256", sha, "--base", str(tmp_path),
            "--base-repo", "x/y", "--base-revision", "a" * 40, "--governed-base-sha256", "b" * 64,
            "--track", "t1v1", "--output", str(tmp_path / "out")]
    with pytest.raises(SystemExit) as err:
        t.main(base + ["--gpu-experts", "nf4"])
    assert "needs --max-cpu-memory" in str(err.value)
    with pytest.raises(SystemExit) as err:
        t.main(base + ["--ce-chunk", "8"])
    assert "--ce-chunk" in str(err.value)


def test_per_row_mean_loss_math_matches_cross_entropy_per_row():
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F
    torch.manual_seed(0)
    rows, width, vocab = 3, 7, 11
    logits = torch.randn(rows, width, vocab)
    labels = torch.randint(0, vocab, (rows, width))
    labels[0, :3] = -100
    labels[2, 5:] = -100                                   # right padding / unlabelled prompt
    target = labels[:, 1:]
    mask = target != -100
    ce = F.cross_entropy(logits[:, :-1][mask], target[mask], reduction="none")
    who = torch.arange(rows).unsqueeze(1).expand_as(target)[mask]
    per_row = torch.zeros(rows).index_add_(0, who, ce) / mask.sum(1).clamp(min=1)
    for i in range(rows):
        ref = F.cross_entropy(logits[i, :-1], labels[i, 1:], ignore_index=-100)
        assert torch.allclose(per_row[i], ref, atol=1e-6)


def test_expert_lora_needs_nf4_gpu_experts(tmp_path):
    p, sha = write(tmp_path, [row(1)])
    base = ["--domain", "strict_c", "--corpus", str(p), "--corpus-sha256", sha, "--base", str(tmp_path),
            "--base-repo", "x/y", "--base-revision", "a" * 40, "--governed-base-sha256", "b" * 64,
            "--track", "t1v1", "--output", str(tmp_path / "out")]
    with pytest.raises(SystemExit) as err:
        t.main(base + ["--expert-lora-r", "4"])
    assert "needs --gpu-experts nf4" in str(err.value)


def test_loss_after_think_labels_only_the_answer_line_and_default_is_unchanged():
    r = row(1, messages=[{"role": "system", "content": "s"}, {"role": "user", "content": "q"},
                         {"role": "assistant", "content": "<think>\nwork it out\n</think>\nAnswer: yes"}])
    tok = FakeTokenizer()
    [full_block] = t.tokenize([r], tok, context=256)
    [ans_block] = t.tokenize([r], tok, context=256, loss_after_think=True)
    assert full_block["input_ids"] == ans_block["input_ids"]                       # same sequence, different mask
    text = tok.apply_chat_template(r["messages"], add_generation_prompt=False)
    answer_start = text.index("</think>") + len("</think>")
    assert all(v == -100 for v in ans_block["labels"][:answer_start])               # the think span and its close are context
    assert all(v != -100 for v in ans_block["labels"][answer_start + 1:])           # the answer text is trained
    assert sum(v != -100 for v in ans_block["labels"]) < sum(v != -100 for v in full_block["labels"])
    assert t.tokenize([r], tok, context=256) == [full_block]                        # default untouched


def test_loss_after_think_refuses_a_target_without_a_close_tag():
    with pytest.raises(SystemExit, match="no </think>"):
        t.tokenize([row(1)], FakeTokenizer(), context=64, loss_after_think=True)
