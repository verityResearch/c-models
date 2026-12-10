import json
import math
import os
import sys

import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.dirname(_HERE)
sys.path.insert(0, _SCRIPTS)

from explore.mixer import DiversityMixer, make_weighted_schedule
from explore.sources import BuiltCandidate
from explore.writer import ExplorationWriter


class StaticSource:
    def __init__(self, name, code_return):
        self.source = name
        self.source_version = name + "_v1"
        self.code_return = code_return

    def build(self, serial):
        fn = f"f_{serial}"
        return BuiltCandidate(
            source=self.source,
            source_version=self.source_version,
            quad={
                "instruction": f"Implement int {fn}(int seed).",
                "reasoning": "The bounded testbench uses varied expected values.",
                "code": f"int {fn}(int seed){{ return (seed + {self.code_return}) % 5; }}",
                "testbench": (
                    "#include <assert.h>\n"
                    f"int {fn}(int seed);\n"
                    f"int main(void){{ assert({fn}(1) == 1); assert({fn}(2) == 2); "
                    f"assert({fn}(3) == 3); return 0; }}\n"
                ),
                "topic": self.source,
                "candidate": True,
                "verified": False,
            },
            meta={"depth": 2, "primitive_sequence": [self.source]},
        )


class FailingAcceptWriter:
    def accept(self, row):
        raise OSError("durable write failed")

    def reject(self, reason, event):
        raise AssertionError("reject should not be called")


def test_weighted_schedule_has_expected_counts():
    schedule = make_weighted_schedule({
        "composition": 0.65,
        "masked_composition_diverse": 0.25,
        "legacy_all_families": 0.10,
    })

    assert len(schedule) == 100
    assert schedule.count("composition") == 65
    assert schedule.count("masked_composition_diverse") == 25
    assert schedule.count("legacy_all_families") == 10


def test_weighted_schedule_interleaves_weighted_sources():
    schedule = make_weighted_schedule({"a": 0.6, "b": 0.3, "c": 0.1}, slots=10)

    assert len(schedule) == 10
    assert schedule.count("a") == 6
    assert schedule.count("b") == 3
    assert schedule.count("c") == 1
    assert schedule.index("b") < 6
    assert schedule.index("c") < 9


def test_weighted_schedule_rejects_negative_weights():
    with pytest.raises(ValueError):
        make_weighted_schedule({"a": 1, "b": -0.1}, slots=10)


def test_weighted_schedule_rejects_non_finite_weights():
    for weight in (math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError):
            make_weighted_schedule({"a": 1, "b": weight}, slots=10)


def test_writer_records_accepts_rejects_and_manifest(tmp_path):
    writer = ExplorationWriter(tmp_path, per_file=2)
    row = {
        "instruction": "i",
        "reasoning": "r",
        "code": "c",
        "testbench": "t",
        "topic": "unit",
        "source": "unit",
        "candidate": True,
        "verified": False,
        "exploration": True,
    }

    writer.accept(row)
    writer.reject("weak_testbench", {"source": "unit"})
    manifest_path = writer.write_manifest({"git_head": "abc123", "source_weights": {"unit": 1.0}})

    assert (tmp_path / "explore_0001.jsonl").exists()
    assert (tmp_path / ".per_file").read_text() == "2\n"
    assert (tmp_path / "rejects" / "weak_testbench.jsonl").exists()
    manifest = json.loads(manifest_path.read_text())
    assert manifest["counts"]["accepted"] == 1
    assert manifest["counts"]["accepted_by_source"] == {"unit": 1}
    assert "sources" not in manifest["counts"]
    assert manifest["counts"]["rejected"]["weak_testbench"] == 1
    assert manifest["git_head"] == "abc123"


def test_writer_refuses_existing_accepted_files(tmp_path):
    (tmp_path / "explore_0001.jsonl").write_text("{}\n")

    with pytest.raises(ValueError):
        ExplorationWriter(tmp_path, per_file=2)


def test_writer_accepts_existing_matching_per_file_marker(tmp_path):
    (tmp_path / ".per_file").write_text("2\n")

    writer = ExplorationWriter(tmp_path, per_file=2)

    assert writer.per_file == 2
    assert (tmp_path / ".per_file").read_text() == "2\n"


def test_writer_rejects_existing_mismatched_per_file_marker(tmp_path):
    (tmp_path / ".per_file").write_text("1000\n")

    with pytest.raises(ValueError):
        ExplorationWriter(tmp_path, per_file=2)


def test_writer_rejects_existing_non_integer_per_file_marker(tmp_path):
    (tmp_path / ".per_file").write_text("not-an-int\n")

    with pytest.raises(ValueError):
        ExplorationWriter(tmp_path, per_file=2)


def test_writer_sanitizes_reject_reason_paths(tmp_path):
    writer = ExplorationWriter(tmp_path, per_file=2)

    writer.reject("../bad/reason", {"source": "unit"})

    assert (tmp_path / "rejects" / "bad_reason.jsonl").exists()
    assert not (tmp_path / "bad").exists()


def test_writer_rolls_over_by_per_file(tmp_path):
    writer = ExplorationWriter(tmp_path, per_file=2)
    row = {
        "instruction": "i",
        "reasoning": "r",
        "code": "c",
        "testbench": "t",
        "topic": "unit",
        "candidate": True,
        "verified": False,
        "exploration": True,
    }

    writer.accept(dict(row, source="unit"))
    writer.accept(dict(row, source="unit"))
    writer.accept(dict(row, source="unit"))

    assert len((tmp_path / "explore_0001.jsonl").read_text().splitlines()) == 2
    assert len((tmp_path / "explore_0002.jsonl").read_text().splitlines()) == 1


def test_mixer_writes_exploration_rows_and_rejects_low_novelty(tmp_path):
    writer = ExplorationWriter(tmp_path, per_file=10)
    mixer = DiversityMixer(
        sources={"composition": StaticSource("composition", 0)},
        source_weights={"composition": 1.0},
        writer=writer,
        max_code_skeleton=1,
        max_instruction_template=10,
    )

    result = mixer.run(count=2, max_attempts=5)

    accepted_lines = (tmp_path / "explore_0001.jsonl").read_text().strip().splitlines()
    accepted = [json.loads(line) for line in accepted_lines]
    reject_path = tmp_path / "rejects" / "low_novelty.jsonl"

    assert result["accepted"] == 1
    assert result["rejected"]["low_novelty"] >= 1
    assert reject_path.exists()
    assert accepted[0]["exploration"] is True
    assert accepted[0]["candidate"] is True
    assert accepted[0]["verified"] is False
    assert accepted[0]["source"] == "composition"
    assert "novelty" in accepted[0]
    assert "quality" in accepted[0]


def test_mixer_does_not_advance_tracker_when_writer_accept_fails():
    mixer = DiversityMixer(
        sources={"composition": StaticSource("composition", 0)},
        source_weights={"composition": 1.0},
        writer=FailingAcceptWriter(),
    )

    with pytest.raises(OSError):
        mixer.run(count=1, max_attempts=1)

    assert mixer.tracker.code_counts == {}
    assert mixer.tracker.instruction_counts == {}
    assert mixer.tracker.sequence_counts == {}
    assert mixer.tracker.source_counts == {}
