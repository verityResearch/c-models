import json
import os
import sys


_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.dirname(_HERE)
sys.path.insert(0, _SCRIPTS)

from repair_topic41_shift_width_prompts import repair_records


def test_repair_records_adds_width_to_hidden_topic_only():
    records = [
        {
            "quadruplet": {
                "instruction": "Implement int f_1(int seed): classify descriptors.",
                "reasoning": "f_1 classifies descriptors without performing shifts.",
                "code": "static int classify_1(int op,int sign,int amount) {\n"
                        "    const int width = 32;\n"
                        "    return amount >= width;\n"
                        "}\n",
                "testbench": "int main(void){return 0;}",
                "topic": ("Undefined Behavior Cartography: Distinguishing "
                          "implementation-defined from undefined behavior"),
            },
            "verification": {"success": True},
            "verified": True,
        },
        {
            "quadruplet": {
                "instruction": "Implement int f_2(int seed): classify descriptors.",
                "reasoning": "f_2 classifies descriptors.",
                "code": "static int classify_2(int op,int sign,int amount) {\n"
                        "    const int width = 32;\n"
                        "    return amount >= width;\n"
                        "}\n",
                "testbench": "int main(void){return 0;}",
                "topic": "Other Topic",
            }
        },
    ]

    changed = repair_records(records)

    assert changed == 1
    repaired = records[0]["quadruplet"]
    assert "32-bit shift-count bound" in repaired["instruction"]
    assert "32-bit shift-count bound" in repaired["reasoning"]
    assert "32-bit" not in records[1]["quadruplet"]["instruction"]


def test_repair_records_is_idempotent():
    records = [
        {
            "quadruplet": {
                "instruction": "Implement int f_1(int seed): use a 16-bit shift-count bound.",
                "reasoning": "f_1 uses a 16-bit shift-count bound.",
                "code": "const int width = 16;",
                "topic": ("Undefined Behavior Cartography: Distinguishing "
                          "implementation-defined from undefined behavior"),
            }
        }
    ]

    assert repair_records(records) == 0


def test_repair_records_normalizes_eight_bit_article():
    records = [
        {
            "quadruplet": {
                "instruction": "Use a 8-bit shift-count bound.",
                "reasoning": "The explicit a 8-bit shift-count bound is present.",
                "code": "const int width = 8;",
                "topic": ("Undefined Behavior Cartography: Distinguishing "
                          "implementation-defined from undefined behavior"),
            }
        }
    ]

    assert repair_records(records) == 1
    q = records[0]["quadruplet"]
    assert "an 8-bit shift-count bound" in q["instruction"]
    assert "an 8-bit shift-count bound" in q["reasoning"]


def test_repair_records_adds_descriptor_amount_formula():
    records = [
        {
            "quadruplet": {
                "instruction": "Implement int f_9(int seed): use a 32-bit shift-count bound.",
                "reasoning": "f_9 uses a 32-bit shift-count bound.",
                "code": "int f_9(int seed) {\n"
                        "    int s = (((seed % 49) + 49) % 49);\n"
                        "    int amount = (s + (int)i * 1 + 6) % 49;\n"
                        "    return amount;\n"
                        "}\n",
                "topic": ("Undefined Behavior Cartography: Distinguishing "
                          "implementation-defined from undefined behavior"),
            }
        }
    ]

    assert repair_records(records) == 1
    q = records[0]["quadruplet"]
    assert "amount=(s+i*1+6) mod 49" in q["instruction"]
    assert "amount=(s+i*1+6) mod 49" in q["reasoning"]


def test_json_round_trip_shape(tmp_path):
    from repair_topic41_shift_width_prompts import repair_json_file

    path = tmp_path / "dataset.json"
    records = [{
        "quadruplet": {
            "instruction": "Implement int f_3(int seed): classify descriptors.",
            "reasoning": "f_3 classifies descriptors.",
            "code": "const int width = 8;",
            "topic": ("Undefined Behavior Cartography: Distinguishing "
                      "implementation-defined from undefined behavior"),
        }
    }]
    path.write_text(json.dumps(records), encoding="utf-8")

    changed = repair_json_file(path, path)

    assert changed == 1
    backups = sorted(tmp_path.glob("dataset.json.bak-*"))
    assert len(backups) == 1
    assert json.loads(backups[0].read_text(encoding="utf-8")) == records
    loaded = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(loaded, list)
    assert "8-bit shift-count bound" in loaded[0]["quadruplet"]["instruction"]
