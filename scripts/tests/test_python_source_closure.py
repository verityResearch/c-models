from pathlib import Path
import ast
import os

import pytest

import python_source_closure as closure


def test_import_scan_skips_expression_descendants_and_preserves_nested_imports(
    tmp_path, monkeypatch,
):
    source_path = tmp_path / "scripts/entry.py"
    _write(source_path, '''
import top
value = sum(x * x for x in range(100))
def function():
    if value:
        import conditional
    try:
        from package import member
    except Exception:
        import handler
    finally:
        import cleanup
    match value:
        case 1:
            import matched
class Example:
    import class_body
async def asynchronous():
    async with context():
        import async_body
''')
    original = ast.iter_child_nodes
    expression_visits = []

    def observe(node):
        if isinstance(node, ast.expr):
            expression_visits.append(type(node).__name__)
        yield from original(node)

    monkeypatch.setattr(ast, "iter_child_nodes", observe)
    source = closure._ModuleSource(
        path=source_path, module="entry", root_name="scripts",
        root=tmp_path / "scripts", is_package=False,
    )
    assert set(closure._import_targets(source)) == {
        "top", "conditional", "package", "package.member", "handler",
        "cleanup", "matched", "class_body", "async_body",
    }
    assert expression_visits == []


def test_import_scan_rereads_changed_source(tmp_path):
    source_path = tmp_path / "scripts/entry.py"
    _write(source_path, "import before\n")
    source = closure._ModuleSource(
        path=source_path, module="entry", root_name="scripts",
        root=tmp_path / "scripts", is_package=False,
    )
    assert closure._import_targets(source) == ("before",)
    _write(source_path, "import after_\n")
    assert closure._import_targets(source) == ("after_",)
    _write(source_path, "import (\n")
    with pytest.raises(ValueError, match="cannot parse bound"):
        closure._import_targets(source)


def _write(path: Path, text: str = "") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_axis_b_real_closure_binds_authority_json_parser():
    repo_root = Path(__file__).resolve().parents[2]
    relative = {
        path.relative_to(repo_root)
        for path in closure.axis_b_source_paths(repo_root, [103])
    }

    assert Path("gem_pipeline/authority_json.py") in relative


def test_static_closure_includes_cross_root_imports_and_package_initializers(tmp_path):
    _write(tmp_path / "scripts/entry.py", "import helper\nfrom topic_families import shared\n")
    _write(tmp_path / "scripts/helper.py", "from src.verification import engine\n")
    _write(tmp_path / "scripts/topic_families/__init__.py")
    _write(tmp_path / "scripts/topic_families/shared.py", "VALUE = 1\n")
    _write(tmp_path / "strict_c_pipeline/src/__init__.py")
    _write(tmp_path / "strict_c_pipeline/src/verification/__init__.py")
    _write(tmp_path / "strict_c_pipeline/src/verification/engine.py", "VALUE = 2\n")
    _write(tmp_path / "gem_pipeline/unused.py", "raise AssertionError\n")

    paths = closure.resolve_python_source_closure(tmp_path, ["scripts/entry.py"])
    relative = {str(path.relative_to(tmp_path)) for path in paths}
    assert relative == {
        "scripts/entry.py",
        "scripts/helper.py",
        "scripts/topic_families/__init__.py",
        "scripts/topic_families/shared.py",
        "strict_c_pipeline/src/__init__.py",
        "strict_c_pipeline/src/verification/__init__.py",
        "strict_c_pipeline/src/verification/engine.py",
    }


def test_relative_imports_resolve_within_the_importing_component(tmp_path):
    _write(tmp_path / "scripts/topic_families/__init__.py")
    _write(tmp_path / "scripts/topic_families/family.py", "from .shared import VALUE\n")
    _write(tmp_path / "scripts/topic_families/shared.py", "VALUE = 1\n")
    _write(tmp_path / "gem_pipeline/shared.py", "VALUE = 2\n")

    paths = closure.resolve_python_source_closure(
        tmp_path, ["scripts/topic_families/family.py"])
    relative = {str(path.relative_to(tmp_path)) for path in paths}
    assert relative == {
        "scripts/topic_families/__init__.py",
        "scripts/topic_families/family.py",
        "scripts/topic_families/shared.py",
    }


def test_closure_rejects_empty_or_out_of_root_entries(tmp_path):
    (tmp_path / "scripts").mkdir()
    with pytest.raises(ValueError, match="at least one"):
        closure.resolve_python_source_closure(tmp_path, [])
    outside = tmp_path / "outside.py"
    outside.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="outside local roots"):
        closure.resolve_python_source_closure(tmp_path, [outside])


def test_axis_b_binding_requires_the_exact_current_canonical_closure(tmp_path):
    entries = closure.axis_b_source_entry_paths([103])
    for entry in entries:
        _write(tmp_path / entry, "VALUE = 1\n")
    bindings = closure.axis_b_source_bindings(tmp_path, [103])
    assert set(bindings["files"]) == {str(path) for path in entries}
    assert closure.validate_axis_b_source_bindings(
        tmp_path, [103], bindings) == bindings

    partial = {
        "profile": closure.SOURCE_BINDING_PROFILE,
        "files": {next(iter(bindings["files"].items()))[0]:
                  next(iter(bindings["files"].items()))[1]},
        "aggregate_sha256": bindings["aggregate_sha256"],
    }
    with pytest.raises(ValueError, match="exact deterministic closure"):
        closure.validate_axis_b_source_bindings(tmp_path, [103], partial)

    (tmp_path / "scripts/topic_families/family_topic_103.py").write_text(
        "VALUE = 2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="source digest is stale"):
        closure.validate_axis_b_source_bindings(tmp_path, [103], bindings)


@pytest.mark.parametrize("alias_kind", ["symlink", "hardlink"])
def test_axis_b_binding_rejects_source_aliases(tmp_path, alias_kind):
    entries = closure.axis_b_source_entry_paths([103])
    for entry in entries:
        _write(tmp_path / entry, "VALUE = 1\n")
    family = tmp_path / "scripts/topic_families/family_topic_103.py"
    alias_target = tmp_path / "alias-target.py"
    alias_target.write_text("VALUE = 1\n", encoding="utf-8")
    family.unlink()
    if alias_kind == "symlink":
        family.symlink_to(alias_target)
        match = "regular non-symlink"
    else:
        os.link(alias_target, family)
        match = "singly linked"
    with pytest.raises(ValueError, match=match):
        closure.axis_b_source_bindings(tmp_path, [103])
