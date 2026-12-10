#!/usr/bin/env python3
"""GPU QLoRA teacher-adapter trainer (D-20261002-01, amended by D-20261002-03).

Trains one LoRA adapter for one domain on a 4-bit (bitsandbytes NF4) load of a
pinned HF base, on CUDA with ``device_map="auto"``. It keeps the choices of the
retired CPU pilot (``train_cpu_teachers.py``): LoRA r=8, alpha=16 on
q/k/v/o_proj; AdamW lr 2e-5; seed 3407; loss only on ``target_turn_indices``.

The governed base is the GGUF named by ``--governed-base-sha256``. Training runs
on a 4-bit load of the HF weights, and the receipt records that. Inputs are
verified before any weight is loaded; ``--dry-run`` stops after verification and
tokenization. Every saved step is a PEFT checkpoint plus a receipt entry.

    python3 scripts/train_gpu_teachers.py --domain strict_c \
        --corpus <train.jsonl> --corpus-sha256 <sha> \
        --base <hf snapshot dir> --base-repo Qwen/Qwen3.6-35B-A3B \
        --base-revision <rev> --governed-base-sha256 <gguf sha> \
        --track t1v1 --output <new dir> [--dry-run]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import sys
import time
from importlib import metadata
from pathlib import Path

DOMAINS = ("english", "strict_c", "teacher", "judge", "smart_contract")  # teacher/judge: D-20261002-13/-17 (messages consumed as-is); smart_contract: D-20261002-129 addendum
TARGET_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj")
# Qwen3.6-35B-A3B (model_type qwen3_5_moe) is a hybrid: about 11 of 40 text layers
# use full attention (self_attn.q/k/v/o_proj), the rest linear attention
# (linear_attn.in_proj_*/out_proj). Its 256 routed experts are fused 3D tensors
# that bitsandbytes cannot quantize; they stay frozen and are not LoRA targets.
# The vision tower and MTP head are excluded. Text layers only.
_QWEN35_TARGETS = (r"(?:model\.language_model|model)\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj"
                   r"|linear_attn\.(in_proj_qkv|in_proj_z|out_proj)"
                   r"|mlp\.shared_expert\.(gate|up|down)_proj)")
# Full multimodal loads report qwen3_5_moe (model.language_model.layers.N); text-only
# loads report qwen3_5_moe_text (model.layers.N). Both must hit the hybrid targets.
TARGETS_BY_MODEL_TYPE = {"qwen3_5_moe": _QWEN35_TARGETS, "qwen3_5_moe_text": _QWEN35_TARGETS}
HYBRID_REQUIRED = {"qwen3_5_moe": ("linear_attn", "shared_expert"),
                   "qwen3_5_moe_text": ("linear_attn", "shared_expert")}


def expert_offload_device_map(module_names, gpus: int, first_gpu: int = 0) -> dict:
    """Explicit placement: fused routed experts on CPU, everything else on GPU.

    bitsandbytes cannot offload 4-bit modules (device_map="auto" placed some on
    CPU, and dispatch then failed reading meta quant state), so only the
    unquantizable fused ``mlp.experts`` modules go to CPU. Decoder layers are
    split evenly across GPUs; modules before the layers go to GPU 0, after them
    to the last GPU. ``first_gpu`` shifts every GPU index (data-parallel rank r uses
    cuda:r with gpus=1); the default 0 is today's placement.
    """
    import re
    layer = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")
    indices = sorted({int(m.group(1)) for n in module_names if (m := layer.search(n))})
    count = len(indices) or 1
    out = {}
    for name in module_names:
        if re.search(r"\.mlp\.experts$", name):
            out[name] = "cpu"
            continue
        m = layer.search(name)
        if m and not name.startswith("mtp"):
            out[name] = first_gpu + min(gpus - 1, int(m.group(1)) * gpus // count)
        elif any(k in name for k in ("embed", "visual", "vision")):
            out[name] = first_gpu
        else:
            out[name] = first_gpu + gpus - 1
    return out


def lora_targets(model_type: str):
    """A regex for known hybrid layouts, else the dense attention projections."""
    return TARGETS_BY_MODEL_TYPE.get(model_type, list(TARGET_MODULES))
HEX64 = set("0123456789abcdef")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_sha(value: str) -> bool:
    return isinstance(value, str) and len(value) == 64 and set(value) <= HEX64


def load_corpus(path: Path, expected_sha: str, domain: str) -> list[dict]:
    actual = sha256_file(path)
    if actual != expected_sha:
        raise SystemExit(f"corpus sha256 {actual} != expected {expected_sha}")
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("domain") != domain:
            raise SystemExit(f"line {number}: domain {row.get('domain')!r} is not {domain!r}")
        if row.get("partition") != "train":
            raise SystemExit(f"line {number}: partition {row.get('partition')!r} is not 'train'")
        if row.get("training_eligible") is not True:
            raise SystemExit(f"line {number}: row is not training_eligible")
        messages, targets = row.get("messages"), row.get("target_turn_indices")
        if (not isinstance(messages, list) or not messages or not isinstance(targets, list) or not targets
                or any(type(i) is not int or not 0 <= i < len(messages) for i in targets)
                or any(messages[i].get("role") != "assistant" for i in targets)):
            raise SystemExit(f"line {number}: invalid messages/target_turn_indices")
        rows.append(row)
    if not rows:
        raise SystemExit("corpus is empty")
    return rows


def tokenize(rows: list[dict], tokenizer, context: int, loss_after_think: bool = False) -> list[dict]:
    """One block per target assistant turn; labels cover only that turn.

    ``loss_after_think`` (opt-in, D-20261002-149, English recipe option B): the loss covers only the text AFTER the
    turn's closing ``</think>`` (the answer line), so the <think> span is context and is never trained. Default off.

    Works in text space. For target turn t, ``prompt`` is messages[:t] rendered
    with the generation prompt and ``full`` is messages[:t + 1], both as text;
    ``full`` must start with ``prompt``. ``full`` is tokenized once with offsets,
    and every token ending past ``len(prompt)`` is labelled. That includes a
    token merged across the boundary (Qwen3.6 merges the prompt's trailing
    "\n" with the completion's "\n"), because it carries completion text.
    System-only lists are never rendered (Qwen3.6's template refuses them).
    """
    blocks = []
    for row in rows:
        messages = row["messages"]
        for t in sorted(row["target_turn_indices"]):
            prompt = tokenizer.apply_chat_template(messages[:t], tokenize=False, add_generation_prompt=True)
            full = tokenizer.apply_chat_template(messages[:t + 1], tokenize=False, add_generation_prompt=False)
            if not full.startswith(prompt) or len(full) == len(prompt):
                raise SystemExit(f"{row['id']}: turn {t} text is not a strict extension of its generation prompt")
            enc = tokenizer(full, add_special_tokens=False, return_offsets_mapping=True)
            ids, offsets = list(enc["input_ids"]), list(enc["offset_mapping"])
            if len(ids) > context:
                raise SystemExit(f"{row['id']}: turn {t} has {len(ids)} tokens, exceeds --context {context} (no silent truncation)")
            start = len(prompt)
            if loss_after_think:
                close = full.find("</think>", len(prompt))
                if close < 0:
                    raise SystemExit(f"{row['id']}: turn {t} has no </think> in its completion (--loss-after-think needs one)")
                start = close + len("</think>")
            labels = [tok if end > start else -100 for tok, (_, end) in zip(ids, offsets)]
            if all(v == -100 for v in labels):
                raise SystemExit(f"{row['id']}: turn {t} has no target tokens")
            blocks.append({"id": f"{row['id']}#{t}", "input_ids": ids, "labels": labels})
    return blocks


def draw_plan(blocks: int, steps: int, accumulation: int, seed: int, epochs: int) -> list[list[int]]:
    """Block indices per optimizer step.

    ``epochs`` 0 keeps the original behaviour (independent draws with replacement, so 300 draws from
    322 blocks touch only about 63% of them). ``epochs`` > 0 walks fresh shuffles of every block, so a
    run of N epochs sees each block N times (D-20261002-21).
    """
    rnd = random.Random(seed)
    if not epochs:
        return [[rnd.randrange(blocks) for _ in range(accumulation)] for _ in range(steps)]
    sequence: list[int] = []
    while len(sequence) < steps * accumulation:
        permutation = list(range(blocks))
        rnd.shuffle(permutation)
        sequence += permutation
    return [sequence[i * accumulation:(i + 1) * accumulation] for i in range(steps)]


def rank_share(draws: list[int], rank: int, world: int) -> list[int]:
    """The micro-batch draws one data-parallel rank runs: every world-th draw from its own offset.

    The full accumulation list is identical on every rank (same seed and plan); summing the
    per-rank gradients of loss/accumulation reproduces the single-process gradient exactly
    when accumulation is a multiple of world (mathematically equal, not bit-identical: the floating-point
    summation order differs, so compare loss curves, not adapter hashes, against a single-rank run).
    """
    return draws[rank::world]


def micro_batches(draws: list[int], lengths: dict, micro_batch: int, micro_batch_tokens: int) -> list[list[int]]:
    """Group a rank's draws into forward passes. ``micro_batch_tokens`` packs rows (sorted by length) so that
    rows x longest row (the padded size) stays within the budget; otherwise fixed groups of ``micro_batch`` rows in draw order.
    One row per group (micro_batch=1, no budget) is today's path."""
    if micro_batch_tokens:
        groups, cur = [], []
        for d in sorted(draws, key=lambda x: lengths[x]):
            if cur and (len(cur) + 1) * lengths[d] > micro_batch_tokens:
                groups.append(cur)
                cur = []
            cur.append(d)
        if cur:
            groups.append(cur)
        return groups
    return [draws[i:i + micro_batch] for i in range(0, len(draws), micro_batch)]


def versions() -> dict:
    out = {"python": platform.python_version()}
    for name in ("torch", "transformers", "peft", "accelerate", "bitsandbytes", "safetensors", "tokenizers"):
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def _dp_worker(rank: int, argv: list[str]) -> None:
    """mp.spawn entry: one data-parallel rank re-enters main() with its own rank id."""
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    code = main(argv + ["--_rank", str(rank)])
    if code:
        raise SystemExit(code)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--domain", choices=DOMAINS, required=True)
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--corpus-sha256", required=True)
    ap.add_argument("--base", type=Path, required=True, help="local HF snapshot directory (may be a read-only mount)")
    ap.add_argument("--base-repo", required=True)
    ap.add_argument("--base-revision", required=True)
    ap.add_argument("--governed-base-sha256", required=True)
    ap.add_argument("--track", required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=0,
                    help="if > 0, ignore --steps and run ceil(epochs * blocks / accumulation) steps over shuffled epochs")
    ap.add_argument("--lora-r", type=int, default=8)
    ap.add_argument("--lora-alpha", type=int, default=16)
    ap.add_argument("--accumulation", type=int, default=5)
    ap.add_argument("--context", type=int, default=1024)
    ap.add_argument("--learning-rate", type=float, default=2e-5)
    ap.add_argument("--seed", type=int, default=3407)
    ap.add_argument("--max-gpu-memory", default="14GiB", help="per-GPU cap for device_map=auto")
    ap.add_argument("--max-cpu-memory", default="0",
                    help="CPU memory for frozen, unquantizable weights (e.g. fused MoE experts); 0 = GPU only")
    ap.add_argument("--loss-after-think", action="store_true",
                    help="train only the text after </think> (the answer line); the think span is context, not loss (option B). Default off")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--world-size", type=int, default=1,
                    help="data-parallel ranks (one GPU each, same single-GPU placement per rank; default 1 = today's behaviour)")
    ap.add_argument("--cpu-threads", type=int, default=0,
                    help="torch CPU threads per rank (0 = leave the default; with --world-size > 1 and 0, cores // world-size)")
    ap.add_argument("--dist-backend", choices=("nccl", "gloo"), default="nccl")
    ap.add_argument("--dist-port", type=int, default=29517)
    ap.add_argument("--gpu-experts", choices=("none", "nf4"), default="none",
                    help="nf4: keep the fused routed experts on the GPUs as bitsandbytes NF4 (scripts/qexperts.py) and split the layers over "
                         "all visible GPUs (requires --world-size 1); none = experts on the CPU (today's behaviour)")
    ap.add_argument("--expert-lora-r", type=int, default=0,
                    help="rank of a trainable per-expert LoRA on the NF4 GPU experts (scripts/qexperts.py); 0 = off. Needs --gpu-experts nf4")
    ap.add_argument("--expert-lora-alpha", type=float, default=8.0)
    ap.add_argument("--expert-lora-layers", default="every:4", help="all | every:N[@S] (layer index %% N == N-1, index >= S) | i,j,k")
    ap.add_argument("--expert-chunks", type=int, default=1,
                    help="with --gpu-experts nf4: quantise each layer's experts in N expert-chunks and dequantise one chunk at a time "
                         "(checkpointed) in forward, so the transient bf16 copy is 1/N of the layer; 1 = today's whole-layer path")
    ap.add_argument("--micro-batch", type=int, default=1, help="rows per forward (right-padded, per-row mean loss kept); 1 = today's path")
    ap.add_argument("--micro-batch-tokens", type=int, default=0,
                    help="pack rows (sorted by length) into forwards of at most this many padded tokens; 3200 is the ceiling on 16 GB cards")
    ap.add_argument("--ce-chunk", type=int, default=1024,
                    help="labelled positions per checkpointed language-model-head chunk in the micro-batch path (fp32 logits are chunk x vocab; "
                         "2,048 needed 5-7 GB on the last GPU, lower it if gpu_peak_gb is close to the card size)")
    ap.add_argument("--_rank", type=int, default=-1, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)

    if not all(is_sha(x) for x in (a.corpus_sha256, a.governed_base_sha256)):
        raise SystemExit("--corpus-sha256 and --governed-base-sha256 must be 64-hex sha256")
    if len(a.base_revision) != 40 or not set(a.base_revision) <= HEX64:
        raise SystemExit("--base-revision must be a full 40-hex commit")
    if a.output.exists():
        raise SystemExit(f"{a.output} exists; refusing to overwrite a run")
    if min(a.steps, a.accumulation, a.lora_r, a.lora_alpha) < 1 or a.epochs < 0 or a.context < 16 or a.learning_rate <= 0:
        raise SystemExit("invalid steps/accumulation/context/learning-rate")
    if a.world_size < 1 or a.cpu_threads < 0 or a.micro_batch < 1 or a.micro_batch_tokens < 0:
        raise SystemExit("invalid --world-size/--cpu-threads/--micro-batch/--micro-batch-tokens")
    if a.gpu_experts == "nf4" and a.world_size != 1:
        raise SystemExit("--gpu-experts nf4 splits the layers over all GPUs and needs --world-size 1")
    if a.expert_lora_r < 0 or (a.expert_lora_r and a.gpu_experts != "nf4"):
        raise SystemExit("--expert-lora-r needs --gpu-experts nf4 (the LoRA lives inside the NF4 GPU experts)")
    if a.expert_chunks < 1:
        raise SystemExit("--expert-chunks must be >= 1")
    if a.expert_chunks > 1 and a.gpu_experts != "nf4":
        raise SystemExit("--expert-chunks needs --gpu-experts nf4 (chunked dequantisation lives inside the NF4 GPU experts)")
    if a.gpu_experts == "nf4" and a.max_cpu_memory in ("0", ""):
        raise SystemExit("--gpu-experts nf4 needs --max-cpu-memory (the explicit expert-offload device map is built only then; "
                         "without it device_map=auto would load the bf16 experts onto the GPUs and run out of memory)")
    if a.ce_chunk < 64:
        raise SystemExit("invalid --ce-chunk")
    if a.world_size > 1 and a.accumulation % a.world_size:
        raise SystemExit(f"--accumulation {a.accumulation} must be a multiple of --world-size {a.world_size}: "
                         "the effective batch must not change")
    world, rank = a.world_size, max(a._rank, 0)
    if world > 1 and a._rank < 0 and not a.dry_run:
        # Parent process: spawn one worker per rank, each re-running main() with its own rank.
        import torch.multiprocessing as mp
        argv_full = list(sys.argv[1:] if argv is None else argv)
        mp.spawn(_dp_worker, args=(argv_full,), nprocs=world, join=True)
        return 0

    # Inputs are verified before any weight is loaded.
    rows = load_corpus(a.corpus, a.corpus_sha256, a.domain)
    index_file = a.base / "model.safetensors.index.json"
    if not index_file.is_file():
        raise SystemExit(f"{index_file} missing: base snapshot incomplete")
    shards = sorted(set(json.loads(index_file.read_text())["weight_map"].values()))
    missing = [s for s in shards if not (a.base / s).is_file()]
    if missing:
        raise SystemExit(f"base snapshot missing {len(missing)} shards (first: {missing[0]})")

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(a.base)
    blocks = tokenize(rows, tokenizer, a.context, a.loss_after_think)
    if a.epochs:
        a.steps = -(-a.epochs * len(blocks) // a.accumulation)
    target_tokens = sum(sum(v != -100 for v in b["labels"]) for b in blocks)
    plan = {"rows": len(rows), "blocks": len(blocks), "steps": a.steps, "epochs": a.epochs,
            "lora_r": a.lora_r, "lora_alpha": a.lora_alpha, "target_tokens": target_tokens,
            "max_tokens": max(len(b["input_ids"]) for b in blocks), "shards": len(shards)}
    print(json.dumps({"verified": True, **plan}), flush=True)
    if a.dry_run:
        return 0

    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required (refusing a silent CPU fallback)")
    if world > 1:
        if torch.cuda.device_count() < world:
            raise SystemExit(f"--world-size {world} needs {world} GPUs, found {torch.cuda.device_count()}")
        import torch.distributed as dist
        torch.cuda.set_device(rank)
        os.environ.update({"MASTER_PORT": str(a.dist_port), "RANK": str(rank), "WORLD_SIZE": str(world)})
        if a.dist_backend == "nccl":      # slate's two 5070 Ti have no P2P (host bridge only): go through host memory, no IB probing
            os.environ.setdefault("NCCL_P2P_DISABLE", "1")
            os.environ.setdefault("NCCL_IB_DISABLE", "1")
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        import datetime
        # The first collective (the adapter broadcast) only happens after each rank has loaded ~60 GB of experts and
        # quantised, and two concurrent loads can differ by more than the 10-minute default: allow 90 minutes.
        dist.init_process_group(a.dist_backend, rank=rank, world_size=world, timeout=datetime.timedelta(minutes=90))
        torch.set_num_threads(a.cpu_threads or max(1, (os.cpu_count() or world) // world // 2))
    elif a.cpu_threads:
        torch.set_num_threads(a.cpu_threads)
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    offload = a.max_cpu_memory not in ("0", "")
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16,
                               llm_int8_enable_fp32_cpu_offload=offload)
    max_memory = {i: a.max_gpu_memory for i in (range(torch.cuda.device_count()) if world == 1 else [rank])}
    device_map = "auto"
    if offload:
        max_memory["cpu"] = a.max_cpu_memory
        from accelerate import init_empty_weights
        from transformers import AutoConfig
        with init_empty_weights():
            skeleton = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(a.base))
        owners = sorted({n.rsplit(".", 1)[0] for n, _ in
                         list(skeleton.named_parameters()) + list(skeleton.named_buffers())})
        # One GPU: the CPU-offloaded experts return their output on cuda:0, so every
        # layer must live there too (a 2-GPU layer split mixed cuda:0 and cuda:1 in
        # the shared-expert add). The 4-bit non-expert footprint is ~9 GB.
        nf4 = a.gpu_experts == "nf4"
        device_map = expert_offload_device_map(owners, torch.cuda.device_count() if nf4 else 1, first_gpu=0 if nf4 else rank)
        del skeleton
    started = time.time()
    model = AutoModelForCausalLM.from_pretrained(a.base, quantization_config=quant, device_map=device_map,
                                                 max_memory=max_memory, dtype=torch.bfloat16)
    if any(str(v) == "disk" for v in getattr(model, "hf_device_map", {}).values()):
        raise SystemExit("device map spilled to disk; refusing")
    gpu_experts = None
    elora = None
    if a.gpu_experts == "nf4":
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import qexperts
        elora = {"r": a.expert_lora_r, "alpha": a.expert_lora_alpha, "layers": a.expert_lora_layers} if a.expert_lora_r else None
        layers_q = qexperts.install(model, lora=elora, chunks=a.expert_chunks)
        if layers_q < 1:
            raise SystemExit("--gpu-experts nf4 found no fused experts to move to the GPUs; refusing to continue with CPU experts")
        gpu_experts = {"mode": "nf4", "quant_type": "nf4", "blocksize": 64, "compress_statistics": True, "layers": layers_q,
                       "note": "adapters are trained against NF4-dequantized experts and served on the MXFP4 GGUF: compare the served adapter on held-out sets"}
        if a.expert_chunks > 1:
            gpu_experts["chunks"] = a.expert_chunks
        print(json.dumps({"gpu_experts": gpu_experts, "load_seconds": round(time.time() - started, 1)}), flush=True)
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model_type = getattr(model.config, "model_type", "")
    targets = lora_targets(model_type)
    lora = LoraConfig(r=a.lora_r, lora_alpha=a.lora_alpha, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
                      target_modules=targets)
    model = get_peft_model(model, lora)
    expert_lora = None
    if elora:
        mods = qexperts.expert_lora_modules(model)
        if not mods:
            raise SystemExit(f"--expert-lora-layers {a.expert_lora_layers!r} selected no layers; refusing")
        expert_lora = {"r": a.expert_lora_r, "alpha": a.expert_lora_alpha, "layers": sorted(mods), "layer_spec": a.expert_lora_layers,
                       "params": qexperts.set_trainable(model)}
    adapted = sorted({n.rsplit(".lora_", 1)[0] for n, _ in model.named_parameters() if ".lora_" in n})
    if not adapted:
        raise SystemExit("LoRA matched no modules; refusing")
    missing = [part for part in HYBRID_REQUIRED.get(model_type, ()) if not any(part in n for n in adapted)]
    if model_type.startswith("qwen3_5") and model_type not in TARGETS_BY_MODEL_TYPE:
        raise SystemExit(f"unknown hybrid model_type {model_type!r}; refusing a dense-target fallback")
    if missing:
        raise SystemExit(f"LoRA on {model_type} adapted no {missing} modules; refusing a partial target set")
    placement = {}
    for module, dev in getattr(model.base_model.model, "hf_device_map", {}).items():
        placement[str(dev)] = placement.get(str(dev), 0) + 1
    trainable = [p for p in model.parameters() if p.requires_grad]
    if world > 1:
        for p in trainable:                      # identical adapters on every rank, whatever the RNG did during the load
            dist.broadcast(p.data, src=0)
    optimizer = torch.optim.AdamW(trainable, lr=a.learning_rate)
    device = next(model.parameters()).device

    if rank == 0:
        a.output.mkdir(parents=True)
    if world > 1:
        dist.barrier()
    receipt = {
        "schema_version": 1, "decision": ["D-20261002-01", "D-20261002-03"], "track": a.track,
        "domain": a.domain, "host": platform.node(),
        "trainer_sha256": sha256_file(Path(__file__)),
        "corpus": {"path": str(a.corpus), "sha256": a.corpus_sha256, **plan},
        "base": {"repo": a.base_repo, "revision": a.base_revision, "snapshot": str(a.base),
                 "governed_base_sha256": a.governed_base_sha256,
                 "training_quantization": "bitsandbytes 4-bit NF4, double quant, bf16 compute, applied at load; "
                                          "the governed base is the GGUF named above, not this load"},
        "model_type": model_type,
        "lora": {"r": 8, "alpha": 16, "dropout": 0.0,
                 "target_modules": targets if isinstance(targets, str) else list(targets),
                 "adapted_module_count": len(adapted), "adapted_modules_sha256":
                 hashlib.sha256("\n".join(adapted).encode()).hexdigest()},
        "device_placement": placement, "max_memory": {str(k): v for k, v in max_memory.items()},
        "optim": {"name": "AdamW", "lr": a.learning_rate, "steps": a.steps, "accumulation": a.accumulation,
                  "seed": a.seed, "context": a.context, "epochs": a.epochs,
                  "lora_r": a.lora_r, "lora_alpha": a.lora_alpha},
        "versions": versions(),
        "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        "load_seconds": round(time.time() - started, 1), "steps": [],
    }
    if gpu_experts:
        receipt["gpu_experts"] = gpu_experts
    if expert_lora:
        receipt["expert_lora"] = expert_lora
    if a.micro_batch > 1 or a.micro_batch_tokens:
        if getattr(model.config, "output_router_logits", False) or getattr(getattr(model.config, "text_config", None), "output_router_logits", False):
            raise SystemExit("config.output_router_logits is set: the micro-batch path omits the router aux loss that model(labels=) would add")
        receipt["micro_batch"] = {"rows": a.micro_batch, "tokens": a.micro_batch_tokens, "ce_chunk": a.ce_chunk,
                                  "padding": "right, attention-masked, per-row mean loss", "router_aux_loss": False}
    if world > 1:
        mine = {"rank": rank, "corpus_sha256": a.corpus_sha256, "governed_base_sha256": a.governed_base_sha256,
                "base_revision": a.base_revision, "trainer_sha256": receipt["trainer_sha256"],
                "adapted_modules_sha256": receipt["lora"]["adapted_modules_sha256"], "device": str(device)}
        gathered = [None] * world
        dist.all_gather_object(gathered, mine)
        keys = ("corpus_sha256", "governed_base_sha256", "base_revision", "trainer_sha256", "adapted_modules_sha256")
        if any(g[k] != gathered[0][k] for g in gathered for k in keys):
            raise SystemExit(f"ranks disagree on verified inputs: {gathered}")
        receipt["data_parallel"] = {"world_size": world, "backend": a.dist_backend, "accumulation_per_rank": a.accumulation // world,
                                    "cpu_threads_per_rank": torch.get_num_threads(), "ranks": gathered}
    schedule = draw_plan(len(blocks), a.steps, a.accumulation, a.seed, a.epochs)
    model.train()
    for step in range(1, a.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        picked, losses = [], []
        draws = schedule[step - 1]
        mine = list(draws if world == 1 else rank_share(draws, rank, world))
        if a.micro_batch > 1 or a.micro_batch_tokens:
            import torch.nn.functional as F
            from torch.utils.checkpoint import checkpoint
            inner = model.base_model.model
            pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
            lengths = {d: len(blocks[d]["input_ids"]) for d in mine}
            for group in micro_batches(mine, lengths, a.micro_batch, a.micro_batch_tokens):
                chunk = [blocks[d] for d in group]
                picked.extend(b["id"] for b in chunk)
                rows, width = len(chunk), max(len(b["input_ids"]) for b in chunk)
                ids = torch.full((rows, width), pad, dtype=torch.long)
                lab = torch.full((rows, width), -100, dtype=torch.long)
                att = torch.zeros((rows, width), dtype=torch.long)
                for i, b in enumerate(chunk):
                    n = len(b["input_ids"])
                    ids[i, :n] = torch.tensor(b["input_ids"])
                    lab[i, :n] = torch.tensor(b["labels"])
                    att[i, :n] = 1
                hidden = inner.model(input_ids=ids.to(device), attention_mask=att.to(device)).last_hidden_state
                target = lab[:, 1:].to(hidden.device)
                mask = target != -100
                h_sel, t_sel = hidden[:, :-1][mask], target[mask]
                who = torch.arange(rows, device=hidden.device).unsqueeze(1).expand_as(target)[mask]

                def _ce(hs, ts):
                    return F.cross_entropy(inner.lm_head(hs.to(inner.lm_head.weight.dtype)).float(), ts, reduction="none")
                # lm_head only at labelled positions, in checkpointed chunks, so the full-vocab logits never exist for a whole row
                ce = torch.cat([checkpoint(_ce, h_sel[i:i + a.ce_chunk], t_sel[i:i + a.ce_chunk], use_reentrant=False)
                                for i in range(0, h_sel.shape[0], a.ce_chunk)])
                per_row = torch.zeros(rows, device=hidden.device).index_add_(0, who, ce) / mask.sum(1).clamp(min=1)
                (per_row.sum() / a.accumulation).backward()
                losses.extend(float(v) for v in per_row.detach())
        else:
            for draw in mine:
                block = blocks[draw]
                picked.append(block["id"])
                ids = torch.tensor([block["input_ids"]], device=device)
                labels = torch.tensor([block["labels"]], device=device)
                loss = model(input_ids=ids, labels=labels).loss / a.accumulation
                loss.backward()
                losses.append(float(loss) * a.accumulation)
        if world > 1:
            for p in trainable:                  # sum of per-rank gradients of loss/accumulation = the single-process gradient
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
                dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
            total = torch.tensor([sum(losses), float(len(losses))], device=device)
            dist.all_reduce(total, op=dist.ReduceOp.SUM)
        optimizer.step()
        if world > 1 and step % 50 == 0:         # adapters must stay identical: a diverged all_reduce would otherwise go unseen
            check = torch.tensor([sum(float(p.detach().double().sum()) for p in trainable)], device=device, dtype=torch.float64)
            seen = [torch.zeros_like(check) for _ in range(world)]
            dist.all_gather(seen, check)
            if any(float(x) != float(seen[0]) for x in seen):
                raise SystemExit(f"adapter weights diverged across ranks at step {step}: {[float(x) for x in seen]}")
        if rank:
            continue
        checkpoint = a.output / f"step-{step}" / a.domain
        model.save_pretrained(checkpoint, safe_serialization=True)
        weights = checkpoint / "adapter_model.safetensors"
        mean_loss = sum(losses) / len(losses) if world == 1 else float(total[0] / total[1])
        entry = {"step": step, "mean_loss": mean_loss, "rows": [blocks[d]["id"] for d in draws] if world > 1 else picked,
                 "adapter_sha256": sha256_file(weights), "elapsed_seconds": round(time.time() - started, 1)}
        if expert_lora:
            entry["expert_lora_sha256"] = qexperts.save_expert_lora(model, checkpoint / "expert_lora.safetensors")
            cfg_path = checkpoint / "adapter_config.json"
            cfg = json.loads(cfg_path.read_text())
            cfg["expert_lora"] = {k: expert_lora[k] for k in ("r", "alpha", "layers")}
            cfg_path.write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n")
        if gpu_experts or a.micro_batch > 1 or a.micro_batch_tokens:
            entry["gpu_peak_gb"] = [round(torch.cuda.max_memory_allocated(i) / 2**30, 2) for i in range(torch.cuda.device_count())]
            for i in range(torch.cuda.device_count()):
                torch.cuda.reset_peak_memory_stats(i)
        if world > 1:
            entry["rows_per_rank"] = {str(r): [blocks[d]["id"] for d in rank_share(draws, r, world)] for r in range(world)}
        receipt["steps"].append(entry)
        (a.output / "receipt.json").write_text(json.dumps(receipt, indent=1, sort_keys=True) + "\n")
        print(json.dumps(entry), flush=True)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()
    if rank:
        return 0
    receipt["completed"] = True
    (a.output / "receipt.json").write_text(json.dumps(receipt, indent=1, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
