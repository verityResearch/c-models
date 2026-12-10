#!/usr/bin/env python3
"""Build cmRepo `c_models_*` wheels and sdists from one pinned c-models commit.

Implements phase P1 of docs/roadmap/cmrepo-package-builder-spec.md: gates
G1 (source), G2 (layering), G3 (ownership), G4 (byte identity) and G7
(reproducibility). Source is read from Git objects only; nothing is moved or
rewritten. Every shipped module keeps its repository path under the shared
namespace directory ``c_models_tree/``. Stdlib only; no network.

    python3 scripts/build_cmrepo_packages.py --sha <commit> --out <dir> --version 0.1.0
"""
from __future__ import annotations

import argparse
import ast
import base64
import gzip
import hashlib
import io
import json
import subprocess
import sys
import tarfile
import tempfile
import time
import zipfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from cmrepo_import_graph import build_graph  # noqa: E402

TREE = "c_models_tree"
ALLOCATION = ROOT / "docs/reference/catalog/cmrepo-module-allocations.a36ccfcb.json"
REQUIREMENTS = {
    "strict_c_pipeline": "strict_c_pipeline/requirements.txt",
    "english_meaning_pipeline": "english_meaning_pipeline/requirements.txt",
    "gem_pipeline": "gem_pipeline/requirements.txt",
}


class GateError(SystemExit):
    def __init__(self, gate: str, problems: list):
        self.gate, self.problems = gate, problems
        shown = "\n  ".join(str(p) for p in problems[:25])
        more = f"\n  ... {len(problems) - 25} more" if len(problems) > 25 else ""
        super().__init__(f"{gate} failed ({len(problems)}):\n  {shown}{more}")


def git(*args: str, binary: bool = False):
    out = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, check=True)
    return out.stdout if binary else out.stdout.decode()


def is_test(module: str) -> bool:
    parts = module.split(".")
    return "tests" in parts or parts[-1].startswith("test_")


def module_of(path: str) -> str:
    parts = list(Path(path).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def structural(source: bytes) -> bool:
    """Empty or docstring-only module."""
    body = ast.parse(source).body
    return not body or (len(body) == 1 and isinstance(body[0], ast.Expr)
                        and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str))


def record_hash(data: bytes) -> str:
    return "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()


# ---------------------------------------------------------------- planning

def plan(sha: str, allocation_path: Path, dry_run: bool) -> dict:
    full = git("rev-parse", "--verify", f"{sha}^{{commit}}").strip()
    problems = []
    # Source is read from Git objects, so untracked files can never enter a build.
    if git("status", "--porcelain", "--untracked-files=no").strip() and not dry_run:
        problems.append("tracked working-tree changes present (source is read from Git, but releases require a clean checkout)")
    published = subprocess.run(["git", "-C", str(ROOT), "merge-base", "--is-ancestor", full, "origin/main"]).returncode == 0
    if not published and not dry_run:
        problems.append(f"{full[:8]} is not contained in origin/main")
    approved = json.loads(allocation_path.read_text())
    order = approved["order_lowest_first"]
    rank = {p: i for i, p in enumerate(order)}
    alloc = approved["modules"]
    roots = sorted({m.split(".")[0] for m in alloc})

    files = [p for p in git("ls-tree", "-r", "--name-only", full).splitlines()
             if p.endswith(".py") and p.split("/")[0] in roots]
    blobs = {p: git("show", f"{full}:{p}", binary=True) for p in files}
    by_module = {module_of(p): p for p in files}
    # Allocated modules ship (including production modules named test_*); anything
    # else that is not a test or a package __init__ needs an owner allocation.
    shipped = {m for m in by_module if m in alloc}
    build_tools = {'scripts.allocate_cmrepo_packages', 'scripts.build_cmrepo_packages'}
    unallocated = sorted(m for m in by_module if m not in alloc and m not in build_tools and not is_test(m)
                         and not by_module[m].endswith("__init__.py"))
    missing = sorted(m for m in alloc if m not in by_module)
    problems += [f"unallocated module (owner must allocate): {m}" for m in unallocated]
    problems += [f"allocated module missing at {full[:8]}: {m}" for m in missing]
    if problems:
        raise GateError("G1 source", problems)

    # G2: layering on the graph regenerated at this commit.
    graph = build_graph(ROOT, full)
    owner_of = {m: alloc[m] for m in shipped if m in alloc}
    violations, pkg_deps = [], defaultdict(set)
    for src, targets in graph["edges"].items():
        if src not in owner_of:
            continue
        for dst in targets:
            if dst in owner_of and owner_of[dst] != owner_of[src]:
                pkg_deps[owner_of[src]].add(owner_of[dst])
                if rank[owner_of[src]] < rank[owner_of[dst]]:
                    violations.append(f"{src} ({owner_of[src]}) -> {dst} ({owner_of[dst]})")
    for scc in graph["strongly_connected_components"]:
        pkgs = {owner_of[m] for m in scc if m in owner_of}
        if len(pkgs) > 1:
            violations.append(f"SCC spans {sorted(pkgs)}: {sorted(scc)[:4]}")
    if violations:
        raise GateError("G2 layering", violations)

    # G3: ownership. Leaf modules follow the allocation; structural __init__.py
    # files go to the lowest package owning anything beneath them.
    owner = {by_module[m]: owner_of[m] for m in owner_of if not by_module[m].endswith("__init__.py")}
    inits = {p for p in files if p.endswith("__init__.py") and "tests" not in Path(p).parts}
    below = defaultdict(set)
    for path, pkg in owner.items():
        parts = Path(path).parts
        for i in range(1, len(parts)):
            init = "/".join(parts[:i]) + "/__init__.py"
            if init in inits:
                below[init].add(pkg)
    overrides, problems = [], []
    for init in sorted(inits):
        if not below[init]:
            continue  # nothing shipped beneath it
        lowest = min(below[init], key=rank.__getitem__)
        declared = alloc.get(module_of(init))
        if structural(blobs[init]):
            owner[init] = lowest
            if declared and declared != lowest:
                overrides.append({"file": init, "allocated": declared, "owner": lowest})
        elif declared and rank[declared] > rank[lowest]:
            problems.append(f"substantive {init} ({declared}) has descendants in lower {lowest}")
        else:
            owner[init] = declared or lowest
    for path, pkg in owner.items():
        parts = Path(path).parts
        for i in range(1, len(parts) - (path.endswith("__init__.py"))):
            init = "/".join(parts[:i]) + "/__init__.py"
            if init in inits and init != path and rank[owner[init]] > rank[pkg]:
                problems.append(f"{path} ({pkg}) needs {init} owned by higher {owner[init]}")
    if problems:
        raise GateError("G3 ownership", problems)

    commit_time = int(git("show", "-s", "--format=%ct", full).strip())
    return {"sha": full, "published": published, "dry_run": dry_run, "order": order, "rank": rank, "owner": owner,
            "blobs": blobs, "pkg_deps": {p: sorted(d) for p, d in pkg_deps.items()},
            "overrides": overrides, "commit_time": commit_time,
            "graph_manifest_sha256": graph["source_manifest_sha256"],
            "allocation_sha256": hashlib.sha256(allocation_path.read_bytes()).hexdigest()}


# ---------------------------------------------------------------- emitting

API = '''"""cmRepo package {dist}: c-models {pkg} modules built from {sha}.

Generated by scripts/build_cmrepo_packages.py; holds no c-models logic. The
shipped modules live at their repository paths under ``c_models_tree/``.
"""
import json
import subprocess
import sys
from pathlib import Path

MANIFEST = json.loads((Path(__file__).with_name("MANIFEST.json")).read_text())
TREE_ROOT = Path(__file__).resolve().parent.parent / "c_models_tree"


def modules():
    return list(MANIFEST["modules"])


def entry_points():
    return list(MANIFEST["entry_points"])


def run(entry, argv=(), **kwargs):
    """Run an owned entry point exactly like ``python3 <entry> ...`` (own process)."""
    if entry not in MANIFEST["entry_points"]:
        raise ValueError(f"{{entry}} is not an entry point of {dist}")
    return subprocess.run([sys.executable, str(TREE_ROOT / entry), *argv], **kwargs)
'''


def requirements(blobs_sha: str, components: set) -> tuple[list, list]:
    reqs, unpinned = [], []
    for comp in sorted(components):
        path = REQUIREMENTS.get(comp)
        if not path:
            continue
        try:
            text = git("show", f"{blobs_sha}:{path}")
        except subprocess.CalledProcessError:
            continue
        for line in text.splitlines():
            line = line.split("#", 1)[0].strip()
            if line and not line.startswith("-") and line not in reqs:
                reqs.append(line)
                if "==" not in line:
                    unpinned.append(line)
    return reqs, unpinned


def zinfo(name: str, when: tuple, mode: int = 0o644) -> zipfile.ZipInfo:
    info = zipfile.ZipInfo(name, date_time=when)
    info.external_attr = (0o100000 | mode) << 16
    info.compress_type = zipfile.ZIP_DEFLATED
    return info


def emit(p: dict, out: Path, version: str) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    when = time.gmtime(max(p["commit_time"], 315532800))[:6]
    files_by_pkg = defaultdict(list)
    for path, pkg in p["owner"].items():
        files_by_pkg[pkg].append(path)
    release = {"schema_version": 1, "source_commit": p["sha"], "published_source": p["published"], "dry_run": p["dry_run"],
               "version": version, "order_lowest_first": p["order"],
               "allocation_sha256": p["allocation_sha256"], "graph_manifest_sha256": p["graph_manifest_sha256"],
               "structural_init_overrides": p["overrides"], "packages": {}}
    for pkg in p["order"]:
        paths = sorted(files_by_pkg.get(pkg, []))
        if not paths:
            continue
        dist = pkg.replace("_", "-")
        deps = [d for d in p["pkg_deps"].get(pkg, []) if files_by_pkg.get(d)]
        reqs, unpinned = requirements(p["sha"], {x.split("/")[0] for x in paths})
        entries = sorted(x for x in paths if not x.endswith("__init__.py")
                         and (p["blobs"][x].startswith(b"#!") or b'__name__ == "__main__"' in p["blobs"][x]
                              or b"__name__ == '__main__'" in p["blobs"][x]))
        file_hashes = {x: hashlib.sha256(p["blobs"][x]).hexdigest() for x in paths}
        manifest = {"package": pkg, "distribution": dist, "version": version, "source_commit": p["sha"],
                    "modules": sorted(module_of(x) for x in paths), "entry_points": entries,
                    "files": file_hashes, "depends_on": deps, "requirements": reqs,
                    "unpinned_requirements": unpinned}
        content = {f"{TREE}/{x}": p["blobs"][x] for x in paths}
        content[f"{pkg}/__init__.py"] = API.format(dist=dist, pkg=pkg, sha=p["sha"][:8]).encode()
        content[f"{pkg}/MANIFEST.json"] = (json.dumps(manifest, indent=1, sort_keys=True) + "\n").encode()
        di = f"{pkg}-{version}.dist-info"
        meta = [f"Metadata-Version: 2.1", f"Name: {dist}", f"Version: {version}",
                f"Summary: c-models {pkg} modules from {p['sha'][:8]}", "Requires-Python: >=3.12"]
        meta += [f"Requires-Dist: {d.replace('_', '-')}=={version}" for d in deps]
        meta += [f"Requires-Dist: {r}" for r in reqs]
        content[f"{di}/METADATA"] = ("\n".join(meta) + "\n").encode()
        content[f"{di}/WHEEL"] = b"Wheel-Version: 1.0\nGenerator: c-models build_cmrepo_packages\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
        record = "".join(f"{n},{record_hash(d)},{len(d)}\n" for n, d in sorted(content.items())) + f"{di}/RECORD,,\n"
        content[f"{di}/RECORD"] = record.encode()

        wheel = out / f"{pkg}-{version}-py3-none-any.whl"
        with zipfile.ZipFile(wheel, "w") as z:
            for name in sorted(content):
                z.writestr(zinfo(name, when), content[name], compresslevel=9)
        # G4: what landed in the wheel must equal the Git blobs.
        with zipfile.ZipFile(wheel) as z:
            bad = [x for x in paths if hashlib.sha256(z.read(f"{TREE}/{x}")).hexdigest() != file_hashes[x]]
        if bad:
            raise GateError("G4 byte identity", bad)

        sdist = out / f"{pkg}-{version}.tar.gz"
        base = f"{pkg}-{version}"
        pkg_info = content[f"{di}/METADATA"]
        pyproject = (f'[build-system]\nrequires = ["setuptools>=68"]\nbuild-backend = "setuptools.build_meta"\n\n'
                     f'[project]\nname = "{dist}"\nversion = "{version}"\nrequires-python = ">=3.12"\n'
                     f'dependencies = {json.dumps([f"{d.replace("_", "-")}=={version}" for d in deps] + reqs)}\n\n'
                     f'[tool.setuptools.packages.find]\ninclude = ["{pkg}*", "{TREE}*"]\nnamespaces = true\n\n'
                     f'[tool.setuptools.package-data]\n"{pkg}" = ["MANIFEST.json"]\n').encode()
        sdist_files = {f"{base}/PKG-INFO": pkg_info, f"{base}/pyproject.toml": pyproject}
        sdist_files.update({f"{base}/{n}": d for n, d in content.items() if not n.startswith(di)})
        raw = io.BytesIO()
        with tarfile.open(fileobj=raw, mode="w", format=tarfile.PAX_FORMAT) as t:
            for name in sorted(sdist_files):
                data = sdist_files[name]
                ti = tarfile.TarInfo(name)
                ti.size, ti.mtime, ti.mode, ti.uid, ti.gid, ti.uname, ti.gname = len(data), p["commit_time"], 0o644, 0, 0, "", ""
                t.addfile(ti, io.BytesIO(data))
        with open(sdist, "wb") as fh, gzip.GzipFile(fileobj=fh, mode="wb", mtime=0, filename="") as gz:
            gz.write(raw.getvalue())

        release["packages"][pkg] = {
            "distribution": dist, "files": len(paths), "modules": len(manifest["modules"]),
            "entry_points": len(entries), "depends_on": deps, "unpinned_requirements": unpinned,
            "wheel": wheel.name, "wheel_sha256": hashlib.sha256(wheel.read_bytes()).hexdigest(),
            "sdist": sdist.name, "sdist_sha256": hashlib.sha256(sdist.read_bytes()).hexdigest(),
            "files_sha256": hashlib.sha256(json.dumps(file_hashes, sort_keys=True).encode()).hexdigest()}
    (out / "build-manifest.json").write_text(json.dumps(release, indent=1, sort_keys=True) + "\n")
    return release


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--sha", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--version", required=True)
    ap.add_argument("--allocation", type=Path, default=ALLOCATION)
    ap.add_argument("--dry-run", action="store_true",
                    help="permit an unpublished commit or tracked local changes; recorded in the manifest, never publishable")
    a = ap.parse_args(argv)
    p = plan(a.sha, a.allocation, a.dry_run)
    release = emit(p, a.out, a.version)
    # G7: a second build from the same plan must be byte-identical.
    with tempfile.TemporaryDirectory() as tmp:
        again = emit(p, Path(tmp), a.version)
    diff = [k for k in release["packages"]
            if (release["packages"][k]["wheel_sha256"], release["packages"][k]["sdist_sha256"])
            != (again["packages"][k]["wheel_sha256"], again["packages"][k]["sdist_sha256"])]
    if diff:
        raise GateError("G7 reproducibility", diff)
    print(json.dumps({"source_commit": p["sha"], "version": a.version, "structural_init_overrides": len(p["overrides"]),
                      "packages": {k: {"files": v["files"], "entry_points": v["entry_points"], "depends_on": v["depends_on"]}
                                   for k, v in release["packages"].items()}}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
