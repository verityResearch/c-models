import hashlib
import json
import subprocess
import zipfile
from pathlib import Path

import pytest

import build_cmrepo_packages as b

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    out = tmp_path_factory.mktemp("cmrepo-build")
    assert b.main(["--sha", "HEAD", "--out", str(out), "--version", "0.0.0", "--dry-run"]) == 0
    return out


def wheels(out):
    return {w.name.split("-")[0]: zipfile.ZipFile(w) for w in sorted(out.glob("*.whl"))}


def test_ships_exactly_the_allocated_non_test_modules(built):
    alloc = json.loads(b.ALLOCATION.read_text())["modules"]
    shipped = {}
    for pkg, z in wheels(built).items():
        for m in json.loads(z.read(f"{pkg}/MANIFEST.json"))["modules"]:
            assert m not in shipped, m
            shipped[m] = pkg
    tests = {m for m in alloc if m.split(".")[-1] == "tests"}
    assert set(shipped) == set(alloc) - tests
    # production modules named test_* still ship
    assert "strict_c_pipeline.src.verification.test_evolution" in shipped


def test_files_are_git_blobs_and_partition_the_tree(built):
    sha = b.git("rev-parse", "HEAD").strip()
    seen = set()
    for pkg, z in wheels(built).items():
        for name in z.namelist():
            if not name.startswith(b.TREE + "/"):
                continue
            path = name[len(b.TREE) + 1:]
            assert path not in seen, path
            seen.add(path)
            blob = subprocess.run(["git", "-C", str(ROOT), "show", f"{sha}:{path}"], capture_output=True, check=True).stdout
            assert z.read(name) == blob, path


def test_every_shipped_file_has_its_ancestor_inits_in_same_or_lower_package(built):
    order = json.loads(b.ALLOCATION.read_text())["order_lowest_first"]
    rank = {p: i for i, p in enumerate(order)}
    owner = {}
    for pkg, z in wheels(built).items():
        for name in z.namelist():
            if name.startswith(b.TREE + "/"):
                owner[name[len(b.TREE) + 1:]] = pkg
    for path, pkg in owner.items():
        parts = Path(path).parts
        for i in range(1, len(parts)):
            init = "/".join(parts[:i]) + "/__init__.py"
            if init in owner and init != path:
                assert rank[owner[init]] <= rank[pkg], (path, init)


def test_record_and_manifest_hashes_match(built):
    manifest = json.loads((built / "build-manifest.json").read_text())
    for pkg, z in wheels(built).items():
        info = manifest["packages"][pkg]
        assert hashlib.sha256((built / info["wheel"]).read_bytes()).hexdigest() == info["wheel_sha256"]
        record = z.read(f"{pkg}-0.0.0.dist-info/RECORD").decode().splitlines()
        for line in record:
            name, digest, size = line.rsplit(",", 2)
            if digest:
                assert b.record_hash(z.read(name)) == digest and int(size) == len(z.read(name))


def test_lower_package_dependencies_only(built):
    manifest = json.loads((built / "build-manifest.json").read_text())
    rank = {p: i for i, p in enumerate(manifest["order_lowest_first"])}
    for pkg, info in manifest["packages"].items():
        assert all(rank[d] < rank[pkg] for d in info["depends_on"]), pkg


def test_unallocated_module_blocks_g1(tmp_path):
    approved = json.loads(b.ALLOCATION.read_text())
    approved["modules"].pop("scripts.dedupe_candidates")
    alloc = tmp_path / "alloc.json"
    alloc.write_text(json.dumps(approved))
    with pytest.raises(b.GateError) as exc:
        b.plan("HEAD", alloc, dry_run=True)
    assert exc.value.gate == "G1 source"
    assert any("scripts.dedupe_candidates" in p for p in exc.value.problems)


def test_layer_violation_blocks_g2(tmp_path):
    approved = json.loads(b.ALLOCATION.read_text())
    approved["modules"]["scripts.dedupe_candidates"] = "c_models_core"  # imports admission code above core
    alloc = tmp_path / "alloc.json"
    alloc.write_text(json.dumps(approved))
    with pytest.raises(b.GateError) as exc:
        b.plan("HEAD", alloc, dry_run=True)
    assert exc.value.gate == "G2 layering"


def test_structural_detection():
    assert b.structural(b"")
    assert b.structural(b'"""doc only."""\n')
    assert not b.structural(b"X = 1\n")
