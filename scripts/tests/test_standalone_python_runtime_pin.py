"""Check the pinned candidate recipe, not target-platform acceptance."""

import hashlib
import json
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit


ROOT = Path(__file__).resolve().parents[1] / "standalone_runtime"


def test_embedded_python_candidate_is_pinned_to_the_cpu_lock():
    pin = json.loads((ROOT / "python-linux-x86_64.json").read_text())
    assert pin["schema_version"] == 1
    assert pin["status"] == "development_candidate"
    assert pin["python_version"] == "3.12.14"
    assert pin["target_triple"] == "x86_64-unknown-linux-gnu"
    assert pin["interpreter"] == "python/bin/python3.12"
    assert pin["module_entrypoints_required"] is True
    assert pin["release"] == "20260901"
    assert re.fullmatch(r"[0-9a-f]{40}", pin["source_commit"])
    for key in ("runtime_archive", "full_build_archive", "supplement_source"):
        artifact = pin[key]
        assert isinstance(artifact["bytes"], int) and not isinstance(artifact["bytes"], bool)
        assert artifact["bytes"] > 0
        assert re.fullmatch(r"[0-9a-f]{64}", artifact["sha256"])
        assert Path(artifact["filename"]).name == artifact["filename"]
        parsed = urlsplit(artifact["url"])
        assert parsed.scheme == "https" and parsed.netloc == "github.com"
        assert not parsed.query and not parsed.fragment
        if key != "supplement_source":
            assert parsed.path.startswith("/astral-sh/python-build-standalone/releases/download/20260901/")
            assert unquote(parsed.path.rsplit("/", 1)[-1]) == artifact["filename"]
    assert pin["runtime_archive"]["filename"].endswith("-install_only_stripped.tar.gz")
    assert pin["full_build_archive"]["filename"].endswith("-pgo+lto-full.tar.zst")
    assert pin["dependency_lock"]["path"] == "requirements-linux-x86_64-cpu.lock"
    lock = ROOT / pin["dependency_lock"]["path"]
    assert hashlib.sha256(lock.read_bytes()).hexdigest() == pin["dependency_lock"]["sha256"]
