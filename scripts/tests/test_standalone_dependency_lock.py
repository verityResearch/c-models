"""Structural checks; actual wheel hashes and closure are checked by offline pip."""

import csv
import json
from pathlib import Path
import re
import shlex

from packaging.requirements import Requirement
from packaging.tags import compatible_tags, cpython_tags
from packaging.utils import canonicalize_name, parse_wheel_filename
from packaging.version import Version


ASSETS = Path(__file__).resolve().parents[1] / "standalone_runtime"


def test_verifier_image_pin_preserves_oci_identity_and_nonacceptance():
    pin = json.loads((ASSETS / "verifier-linux-amd64.json").read_text())
    assert pin["schema_version"] == 1
    assert pin["status"] == "retained_image_candidate"
    assert pin["archive"] == {
        "filename": "cmodels-strict-c-verifier-7f3b7743.tar.zst",
        "bytes": 134102149,
        "sha256": "a6460538997ab2cf47e462cdcc28d401da9363993f738b6fac836637492d5360",
    }
    assert pin["oci_manifest"]["digest"] == (
        "sha256:7f3b7743ecfe5b5ccdc1c7490ddc40b3547f7a230d5a3ad5e68a7f53c6ed79db")
    assert pin["config"]["digest"] == (
        "sha256:3f98f6c29693fdb4925db6a77059e0154697d6f25788bac8fc0ea741d31e1a89")
    assert pin["oci_manifest"]["digest"] != pin["config"]["digest"]
    assert pin["os"] == "linux" and pin["architecture"] == "amd64"
    assert pin["requires_containerd_image_store"] is True
    assert pin["native_acceptance"] is False and pin["license_clearance"] is False
    assert len(pin["layers"]) == 2
    for row in [pin["oci_manifest"], pin["config"], *pin["layers"]]:
        assert re.fullmatch(r"sha256:[0-9a-f]{64}", row["digest"])
        assert type(row["size"]) is int and row["size"] > 0


def test_standalone_cpu_lock_and_wheel_inventory_agree():
    requirements = {}
    for line in (ASSETS / "requirements-linux-x86_64-cpu.lock").read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        tokens = shlex.split(line)
        assert len(tokens) == 2
        requirement = Requirement(tokens[0])
        assert not requirement.url and not requirement.extras and not requirement.marker
        pins = list(requirement.specifier)
        assert len(pins) == 1 and pins[0].operator == "=="
        assert "*" not in pins[0].version
        assert re.fullmatch(r"--hash=sha256:[0-9a-f]{64}", tokens[1])
        name = canonicalize_name(requirement.name)
        assert name == requirement.name and name not in requirements
        requirements[name] = (Version(pins[0].version), tokens[1].removeprefix("--hash=sha256:"))
    assert list(requirements) == sorted(requirements)
    assert {"torch", "tokenizers", "numpy", "pip", "pytest"} <= requirements.keys()
    assert requirements["torch"][0].local == "cpu"
    assert not any(name.startswith(("nvidia-", "cuda-", "triton")) for name in requirements)

    platforms = ["manylinux_2_28_x86_64", "manylinux_2_17_x86_64", "manylinux2014_x86_64"]
    target_tags = set(cpython_tags((3, 12), abis=["cp312"], platforms=platforms))
    target_tags.update(compatible_tags((3, 12), interpreter="cp312", platforms=platforms))
    with (ASSETS / "wheelhouse-inventory.tsv").open(newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        assert reader.fieldnames == ["filename", "bytes", "sha256"]
        rows = list(reader)
    assert [row["filename"] for row in rows] == sorted(row["filename"] for row in rows)
    inventory = {}
    for row in rows:
        filename = row["filename"]
        assert Path(filename).name == filename and "\\" not in filename
        name, version, _, tags = parse_wheel_filename(filename)
        assert name not in inventory
        assert tags.intersection(target_tags), filename
        assert re.fullmatch(r"[1-9][0-9]*", row["bytes"])
        assert re.fullmatch(r"[0-9a-f]{64}", row["sha256"])
        inventory[name] = (version, row["sha256"])
    assert inventory == requirements
