from pathlib import Path


def test_zero_yield_outage_guard_exits_nonzero_not_success_break():
    source = Path(__file__).resolve().parents[1] / "main.py"
    text = source.read_text(encoding="utf-8")
    start = text.index("if consecutive_empty >= args.max_empty_batches:")
    end = text.index("# Incremental save", start)
    guard = text[start:end]

    assert "sys.exit(1)" in guard or "raise SystemExit" in guard
    assert "\n            break\n" not in guard
