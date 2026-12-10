import json
from pathlib import Path

import pytest
import fable_analyzer_dropbox as dropbox


def prepared_workspace(root: Path, name: str = "run") -> Path:
    workspace = root / name
    events = workspace / "working" / "dropbox" / "events"
    events.mkdir(parents=True)
    return workspace


def test_dropbox_appends_immutable_sequenced_updates(tmp_path, monkeypatch):
    monkeypatch.setattr(dropbox, "SCRATCH_ROOT", tmp_path)
    workspace = prepared_workspace(tmp_path)
    first = dropbox.add_event(workspace, "owner", "focus on array bounds")
    second = dropbox.add_event(workspace, "owner", "check the superseding replay")
    assert first["event_id"] == "update-000001"
    assert second["event_id"] == "update-000002"
    assert dropbox.read_events(workspace) == [first, second]
    assert json.loads((workspace / "working/dropbox/events/update-000001.json").read_text()) == first


@pytest.mark.parametrize("sender,message", [("../owner", "x"), ("owner", " "), ("owner", "x" * 4001)])
def test_dropbox_rejects_invalid_update(tmp_path, monkeypatch, sender, message):
    monkeypatch.setattr(dropbox, "SCRATCH_ROOT", tmp_path)
    workspace = prepared_workspace(tmp_path)
    with pytest.raises(ValueError):
        dropbox.add_event(workspace, sender, message)


def test_dropbox_rejects_workspace_escape(tmp_path, monkeypatch):
    monkeypatch.setattr(dropbox, "SCRATCH_ROOT", tmp_path)
    outside = tmp_path.parent / "outside"
    outside.mkdir()
    with pytest.raises(ValueError, match="under the scoped scratch root"):
        dropbox.resolve_workspace(str(outside))
