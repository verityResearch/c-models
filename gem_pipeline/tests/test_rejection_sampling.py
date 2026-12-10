import importlib
import sys
import types


def _import_main_with_fake_torch(monkeypatch):
    torch = types.ModuleType("torch")
    optim = types.ModuleType("torch.optim")
    nn = types.ModuleType("torch.nn")
    functional = types.ModuleType("torch.nn.functional")

    class Optimizer:
        def __init__(self, *args, **kwargs):
            pass

    class Module:
        pass

    def no_grad(*args, **kwargs):
        if args and callable(args[0]):
            return args[0]

        def decorate(fn):
            return fn

        return decorate

    torch.Tensor = object
    torch.optim = optim
    torch.nn = nn
    torch.no_grad = no_grad
    torch.is_tensor = lambda value: False
    optim.Optimizer = Optimizer
    nn.Module = Module

    for name, module in {
        "torch": torch,
        "torch.optim": optim,
        "torch.nn": nn,
        "torch.nn.functional": functional,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.delitem(sys.modules, "main", raising=False)
    return importlib.import_module("main")


def test_rejection_sampling_skips_low_confidence_wrong_pairs(monkeypatch):
    main = _import_main_with_fake_torch(monkeypatch)
    pair = main.rejection_sample_pair(
        "answer: 4",
        ["therefore the answer is 5", "5"],
        main.HeuristicMathJudge(),
    )
    assert pair is None


def test_rejection_sampling_requires_a_real_margin(monkeypatch):
    main = _import_main_with_fake_torch(monkeypatch)
    pair = main.rejection_sample_pair(
        "answer: 4",
        ["4", "therefore the answer is 4"],
        main.HeuristicMathJudge(),
    )
    assert pair is None


def test_rejection_sampling_accepts_confident_correct_pair(monkeypatch):
    main = _import_main_with_fake_torch(monkeypatch)
    pair = main.rejection_sample_pair(
        "answer: 4",
        ["therefore the answer is 4", "therefore the answer is 5"],
        main.HeuristicMathJudge(),
    )
    assert pair is not None
    assert pair["chosen"] == "therefore the answer is 4"
    assert pair["score_gap"] >= 0.1


def test_rejection_sampling_accepts_decimal_boundary_gap(monkeypatch):
    main = _import_main_with_fake_torch(monkeypatch)

    class FixedJudge:
        def score(self, prompt, candidates):
            return main.JudgeResult(0, 1, [1.0, 0.9], "fixed")

    pair = main.rejection_sample_pair("prompt", ["chosen", "rejected"], FixedJudge())
    assert pair is not None
    assert pair["chosen"] == "chosen"


def test_print_latest_metrics_handles_empty_history(monkeypatch, capsys):
    main = _import_main_with_fake_torch(monkeypatch)
    main.print_latest_metrics("DPO refinement", [])
    out = capsys.readouterr().out
    assert "DPO refinement" in out
    assert "'skipped': True" in out
