"""P2-F5 (codex audit): train_to_file must fail closed on an empty corpus.

When every corpus source is missing/invalid, build_corpus yields nothing. The
old behavior silently substituted a 2-string toy corpus and still wrote a
tokenizer, masking upstream conversion failure. The fix raises by default and
only falls back to the toy corpus behind an explicit allow_toy_fallback flag.
"""
import os, sys, json, tempfile

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from train_tokenizer import train_to_file
from tokenizer import ReasoningTokenizer


def test_all_missing_sources_raises_by_default():
    with tempfile.TemporaryDirectory() as tmp:
        missing = os.path.join(tmp, "does_not_exist.jsonl")
        out = os.path.join(tmp, "tokenizer.json")
        with pytest.raises(ValueError) as exc:
            train_to_file([missing], out, vocab_size=256)
        msg = str(exc.value)
        assert "EMPTY" in msg
        assert "1 missing" in msg
        assert missing in msg
        assert not os.path.exists(out)  # no tokenizer written on failure


def test_invalid_source_counted_invalid_and_raises():
    with tempfile.TemporaryDirectory() as tmp:
        bad = os.path.join(tmp, "bad.jsonl")
        with open(bad, "w") as f:
            f.write("not json\n")
            f.write("\n")  # blank, skipped
        out = os.path.join(tmp, "tokenizer.json")
        with pytest.raises(ValueError) as exc:
            train_to_file([bad], out, vocab_size=256)
        msg = str(exc.value)
        assert "1 invalid" in msg
        assert bad in msg
        assert not os.path.exists(out)


def test_allow_toy_fallback_still_writes_tokenizer():
    with tempfile.TemporaryDirectory() as tmp:
        missing = os.path.join(tmp, "does_not_exist.jsonl")
        out = os.path.join(tmp, "tokenizer.json")
        with pytest.warns(
                UserWarning,
                match="requested vocab_size=256 is below the byte-level floor"):
            n = train_to_file([missing], out, vocab_size=256, allow_toy_fallback=True)
        assert os.path.exists(out) and n >= 256
        tok = ReasoningTokenizer.load(out)
        assert tok.decode(tok.encode("int main(void){return 0;}")) == "int main(void){return 0;}"
