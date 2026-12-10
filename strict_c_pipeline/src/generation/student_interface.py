import importlib
import importlib.machinery
import importlib.util
import os
import sys
from typing import Dict, Any

import torch


_GEM_PACKAGE_ROOT = os.path.realpath(os.path.join(
    os.path.dirname(__file__), "../../../gem_pipeline"))
_GEM_PACKAGE_NAMESPACE = "_strict_student_gem_pipeline"


def _install_gem_package_namespace() -> None:
    existing = sys.modules.get(_GEM_PACKAGE_NAMESPACE)
    if existing is not None:
        paths = getattr(existing, "__path__", None)
        resolved = () if paths is None else tuple(
            os.path.realpath(os.fspath(path)) for path in paths)
        if resolved != (_GEM_PACKAGE_ROOT,):
            raise ImportError(
                f"{_GEM_PACKAGE_NAMESPACE} is already bound outside "
                f"{_GEM_PACKAGE_ROOT}")
        return

    spec = importlib.machinery.ModuleSpec(
        _GEM_PACKAGE_NAMESPACE, loader=None, is_package=True)
    spec.submodule_search_locations = [_GEM_PACKAGE_ROOT]
    package = importlib.util.module_from_spec(spec)
    sys.modules[_GEM_PACKAGE_NAMESPACE] = package


def _load_gem_module(name: str):
    _install_gem_package_namespace()
    module = importlib.import_module(f"{_GEM_PACKAGE_NAMESPACE}.{name}")
    expected = os.path.join(_GEM_PACKAGE_ROOT, f"{name}.py")
    if os.path.realpath(module.__file__) != expected:
        raise ImportError(
            f"{name} resolved outside the repository GEM package: "
            f"{module.__file__}")
    return module


_gem_main = _load_gem_module("main")
_gem_tok = _load_gem_module("tokenizer")
_gem_reasoning = _load_gem_module("reasoning_envelope")
_gem_checkpoint_metadata = _load_gem_module("checkpoint_metadata")
create_train_from_scratch_trainer = _gem_main.create_train_from_scratch_trainer
TrainingRunConfig = _gem_main.TrainingRunConfig
ReasoningTokenizer = _gem_tok.ReasoningTokenizer
prompt_with_reasoning_seed = _gem_reasoning.prompt_with_reasoning_seed
reasoning_format_from_run_config = (
    _gem_reasoning.reasoning_format_from_run_config)
split_seeded_reasoning_completion = (
    _gem_reasoning.split_seeded_reasoning_completion
)
CheckpointMetadataError = _gem_checkpoint_metadata.CheckpointMetadataError
resolve_checkpoint_architecture = (
    _gem_checkpoint_metadata.resolve_checkpoint_architecture
)
validate_checkpoint_tokenizer_bytes = (
    _gem_checkpoint_metadata.validate_checkpoint_tokenizer_bytes
)
snapshot_checkpoint_bundle = (
    _gem_checkpoint_metadata.snapshot_checkpoint_bundle
)
snapshot_tokenizer_file = (
    _gem_checkpoint_metadata.snapshot_tokenizer_file
)
training_state_path = _gem_checkpoint_metadata.training_state_path

_RANDOM_BOOTSTRAP_ARCHITECTURE = {
    "d_model": 256,
    "num_heads": 8,
    "n_layers": 2,
    "n_kv_heads": 8,
    "seq_len": 512,
    "rope_theta": 10000.0,
    "d_ff": 1024,
    "use_mla": False,
    "use_moe": False,
    "num_experts": 0,
    "moe_top_k": 2,
    "moe_aux_coef": 0.01,
}


def _student_architecture(
    checkpoint_path: str,
    *,
    checkpoint_exists: bool,
    d_model: int | None,
    num_heads: int | None,
    n_layers: int | None,
    n_kv_heads: int | None,
    seq_len: int | None,
    rope_theta: float | None,
    d_ff: int | None,
    use_mla: bool | None,
    use_moe: bool | None,
    num_experts: int | None,
    moe_top_k: int | None,
    moe_aux_coef: float | None,
    prevalidated_run_config: Dict[str, Any] | None = None,
    preloaded_state: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Resolve a checkpoint exactly, or retain random-bootstrap defaults."""
    requested = {
        "d_model": d_model,
        "num_heads": num_heads,
        "n_layers": n_layers,
        "n_kv_heads": n_kv_heads,
        "seq_len": seq_len,
        "rope_theta": rope_theta,
        "d_ff": d_ff,
        "use_mla": use_mla,
        "use_moe": use_moe,
        "num_experts": num_experts,
        "moe_top_k": moe_top_k,
        "moe_aux_coef": moe_aux_coef,
    }
    if checkpoint_exists:
        return resolve_checkpoint_architecture(
            checkpoint_path,
            requested,
            prevalidated_run_config=prevalidated_run_config,
            preloaded_state=preloaded_state,
        )

    # A missing checkpoint intentionally bootstraps random weights. Preserve the
    # historical model defaults in that mode; they are not claims about saved
    # weights and therefore need no sidecar.
    bootstrap = {
        field: (
            _RANDOM_BOOTSTRAP_ARCHITECTURE[field]
            if value is None else value
        )
        for field, value in requested.items()
    }
    # These two defaults are shape-dependent sentinels, not fixed values. A
    # caller overriding model width/head count must get the same effective
    # defaults as TinyLanguageModel rather than retaining the 256-wide preset.
    if n_kv_heads is None:
        bootstrap["n_kv_heads"] = bootstrap["num_heads"]
    if d_ff is None:
        bootstrap["d_ff"] = 4 * bootstrap["d_model"]
    return resolve_checkpoint_architecture(
        checkpoint_path,
        bootstrap,
        prevalidated_run_config=None,
    )


def _bootstrap_path_identity(path: str) -> tuple[int, ...] | None:
    """Return one lstat identity without following a bootstrap path."""
    try:
        path_stat = os.lstat(path)
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise CheckpointMetadataError(
            f"could not inspect random-bootstrap path {path}: {exc}") from exc
    return (
        int(path_stat.st_dev),
        int(path_stat.st_ino),
        int(path_stat.st_mode),
        int(path_stat.st_size),
        int(path_stat.st_mtime_ns),
        int(path_stat.st_ctime_ns),
    )


def _capture_missing_checkpoint_bootstrap(
    checkpoint_path: str,
) -> tuple[str, tuple[int, ...] | None]:
    """Freeze checkpoint absence plus the ignored sidecar's lstat state."""
    if _bootstrap_path_identity(checkpoint_path) is not None:
        raise CheckpointMetadataError(
            f"student checkpoint appeared before random bootstrap: "
            f"{checkpoint_path}; retry with one complete checkpoint bundle")
    sidecar_path = training_state_path(checkpoint_path)
    return sidecar_path, _bootstrap_path_identity(sidecar_path)


def _assert_missing_checkpoint_bootstrap_unchanged(
    checkpoint_path: str,
    sidecar_path: str,
    sidecar_identity: tuple[int, ...] | None,
) -> None:
    """Reject any checkpoint appearance or ignored-sidecar state change."""
    if _bootstrap_path_identity(checkpoint_path) is not None:
        raise CheckpointMetadataError(
            f"student checkpoint appeared during random bootstrap: "
            f"{checkpoint_path}; retry with one complete checkpoint bundle")
    if _bootstrap_path_identity(sidecar_path) != sidecar_identity:
        raise CheckpointMetadataError(
            "student checkpoint sidecar changed during random bootstrap: "
            f"{sidecar_path}; retry with one complete checkpoint bundle")


class StudentGenerator:
    """The trained local model acting as a generator, for STaR recursive bootstrapping.

    Performs REAL autoregressive generation (tokenizer.encode -> model.generate -> decode),
    not a stub. An untrained/early checkpoint will produce poor output that the verifier
    rejects and the Teacher rationalises -- which is exactly the STaR signal."""

    def __init__(self, checkpoint_path: str,
                 tokenizer_path: str = "gem_pipeline/artifacts/tokenizer.think-v1.json",
                 d_model: int | None = None,
                 num_heads: int | None = None,
                 seq_len: int | None = None,
                 n_layers: int | None = None,
                 n_kv_heads: int | None = None,
                 rope_theta: float | None = None,
                 d_ff: int | None = None,
                 use_mla: bool | None = None,
                 use_moe: bool | None = None,
                 num_experts: int | None = None,
                 moe_top_k: int | None = None,
                 moe_aux_coef: float | None = None):
        self.checkpoint_path = checkpoint_path
        # lexists keeps a dangling/replaced symlink on the snapshot path, where
        # O_NOFOLLOW rejects it; never mistake one for an absent bootstrap.
        checkpoint_exists = os.path.lexists(checkpoint_path)
        bootstrap_state = (
            None
            if checkpoint_exists
            else _capture_missing_checkpoint_bootstrap(checkpoint_path)
        )
        bundle_context = (
            snapshot_checkpoint_bundle(
                checkpoint_path, tokenizer_path=tokenizer_path)
            if checkpoint_exists else snapshot_tokenizer_file(tokenizer_path)
        )
        with bundle_context as snapshot:
            if checkpoint_exists:
                bundle = snapshot
                bundle.assert_unchanged()
                active_checkpoint = bundle.checkpoint_path
                tokenizer_bytes = bundle.read_tokenizer_bytes()
                tokenizer_sha256 = bundle.tokenizer_sha256
            else:
                bundle = None
                assert bootstrap_state is not None
                _assert_missing_checkpoint_bootstrap_unchanged(
                    checkpoint_path, *bootstrap_state)
                tokenizer_bytes = snapshot.read_bytes()
                tokenizer_sha256 = snapshot.sha256
                active_checkpoint = checkpoint_path
            state = None
            if bundle is not None:
                with bundle.open_checkpoint() as checkpoint_handle:
                    loaded_state = torch.load(
                        checkpoint_handle,
                        map_location="cpu",
                        weights_only=True,
                    )
                if not isinstance(loaded_state, dict):
                    raise CheckpointMetadataError(
                        f"{checkpoint_path} must contain a model state-dict mapping")
                state = loaded_state
            self.tokenizer = ReasoningTokenizer.from_bytes(
                tokenizer_bytes,
                source=f"snapshot of {tokenizer_path}",
            )
            self.reasoning_format = reasoning_format_from_run_config(
                bundle.run_config if bundle is not None else None)
            if bundle is not None:
                bundle.assert_unchanged()
            else:
                _assert_missing_checkpoint_bootstrap_unchanged(
                    checkpoint_path, *bootstrap_state)
            architecture = _student_architecture(
                active_checkpoint,
                checkpoint_exists=checkpoint_exists,
                d_model=d_model,
                num_heads=num_heads,
                n_layers=n_layers,
                n_kv_heads=n_kv_heads,
                seq_len=seq_len,
                rope_theta=rope_theta,
                d_ff=d_ff,
                use_mla=use_mla,
                use_moe=use_moe,
                num_experts=num_experts,
                moe_top_k=moe_top_k,
                moe_aux_coef=moe_aux_coef,
                prevalidated_run_config=(
                    dict(bundle.run_config)
                    if bundle is not None and bundle.run_config is not None
                    else None
                ),
                preloaded_state=state,
            )
            if bundle is not None:
                bundle.assert_unchanged()
            else:
                _assert_missing_checkpoint_bootstrap_unchanged(
                    checkpoint_path, *bootstrap_state)
            self.seq_len = architecture["seq_len"]
            if checkpoint_exists:
                if (bundle.checkpoint_sha256 is None
                        or bundle.tokenizer_sha256 is None):
                    raise CheckpointMetadataError(
                        "checkpoint bundle is missing copy-time digests")
                validate_checkpoint_tokenizer_bytes(
                    active_checkpoint,
                    tokenizer_bytes,
                    run_config=bundle.run_config,
                    actual_tokenizer_sha256=tokenizer_sha256,
                )
                bundle.assert_unchanged()
            config = TrainingRunConfig(
                mode="scratch", vocab_size=self.tokenizer.vocab_size,
                d_model=architecture["d_model"],
                num_heads=architecture["num_heads"],
                n_layers=architecture["n_layers"],
                n_kv_heads=architecture["n_kv_heads"],
                seq_len=architecture["seq_len"],
                rope_theta=architecture["rope_theta"],
                d_ff=architecture["d_ff"],
                use_mla=architecture["use_mla"],
                use_moe=architecture["use_moe"],
                num_experts=architecture["num_experts"],
                moe_top_k=architecture["moe_top_k"],
                moe_aux_coef=architecture["moe_aux_coef"],
            )
            trainer = create_train_from_scratch_trainer(
                config, with_reference=False, tokenizer=self.tokenizer)
            if bundle is None:
                _assert_missing_checkpoint_bootstrap_unchanged(
                    checkpoint_path, *bootstrap_state)
            if checkpoint_exists:
                assert state is not None
                trainer.model.load_state_dict(state)
                bundle.assert_unchanged()
                print(f"Loaded student weights from {checkpoint_path}")
            else:
                # Not fatal (STaR can bootstrap an untrained student), but never silent:
                # a missing checkpoint means RANDOM weights -> garbage output until trained.
                print(f"WARNING: student checkpoint not found: {checkpoint_path}. "
                      f"Generating from RANDOM weights (expect rejected output until a "
                      f"checkpoint exists).")
                _assert_missing_checkpoint_bootstrap_unchanged(
                    checkpoint_path, *bootstrap_state)
        self.model = trainer.model
        self.model.eval()

    def generate_quadruplet(self, topic: str, max_new_tokens: int = 256) -> Dict[str, Any]:
        """Autoregressively generate a (reasoning, code) completion for `topic`."""
        instruction = f"Write strict ISO C11 for: {topic}"
        prompt = prompt_with_reasoning_seed(
            instruction, self.tokenizer, self.reasoning_format)
        ids = self.tokenizer.encode(prompt)[: self.seq_len]
        # Build the input on the MODEL's device. create_train_from_scratch_trainer moves the
        # model to cuda when a GPU is present (gem main.py ReasoningModelTrainer.__init__), so a
        # CPU-default input tensor would raise "Expected all tensors to be on the same device"
        # on any CUDA host (invisible on CPU-only CI).
        device = next(self.model.parameters()).device
        try:
            out = self.model.generate(
                torch.tensor([ids], dtype=torch.long, device=device),
                max_new_tokens=max_new_tokens, eos_id=self.tokenizer.eos_id,
            )
        except Exception as exc:
            # An OOM / device error inside generate() must NOT crash the whole STaR batch.
            # Return an EMPTY quad -- the orchestrator treats an empty testbench/code as a
            # rejected sample (contract_violation) and moves on. The 0-token slice path below
            # is already safe, so only the generate() call itself needs guarding.
            sys.stderr.write(
                f"[STUDENT_GENERATE_FAILED] topic={topic!r} "
                f"exc={type(exc).__name__}: {exc}; returning empty quad (sample rejected).\n"
            )
            return {
                "topic": topic,
                "instruction": instruction,
                "reasoning": "",
                "code": "",
                "testbench": "",
            }
        gen_ids = out[0, len(ids):].tolist()
        if self.tokenizer.eos_id in gen_ids:       # drop EOS + anything after it
            gen_ids = gen_ids[:gen_ids.index(self.tokenizer.eos_id)]
        text = self.tokenizer.decode(gen_ids)
        reasoning, code, _closed = split_seeded_reasoning_completion(text)
        return {
            "topic": topic,
            "instruction": instruction,
            "reasoning": reasoning.strip(),
            "code": code.strip(),
            "testbench": "",  # the student proposes code; the Teacher supplies/asserts the testbench
        }
