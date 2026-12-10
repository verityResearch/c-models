"""Selected paths must follow exact Git object bytes, not rendered listings."""

import hashlib
import subprocess
import pytest
import english_judge_conversion_review_v2_git_tree as replay

from english_judge_conversion_review_v2_git_tree import replay_selected_source_tree
from validate_english_judge_conversion_review import ConversionReviewValidationError


def oid(kind, data):
    return hashlib.sha1(f"{kind} {len(data)}\0".encode() + data).hexdigest()


def entry(mode, name, target):
    return mode.encode() + b" " + name.encode() + b"\0" + bytes.fromhex(target)


def fixture(mode="100644", data=b"pass\n"):
    leaf = entry(mode, "a.py", oid("blob", data))
    root = entry("40000", "scripts", oid("tree", leaf))
    commit = b"tree " + oid("tree", root).encode() + b"\n\nfixture\n"
    return dict(commit_oid=oid("commit", commit), commit_bytes=commit,
                trees=((oid("tree", root), root), (oid("tree", leaf), leaf)),
                sources=(("scripts/a.py", data),))


@pytest.mark.parametrize("mode", ["100644", "100755"])
@pytest.mark.parametrize("data", [b"", b"pass\n"])
def test_selected_membership_without_designation_authority(mode, data):
    result = replay_selected_source_tree(**fixture(mode, data))
    assert result["selected_path_membership_matched"] is True
    assert result["members"][0]["mode"] == mode
    assert result["source_designation_authenticated"] is False
    assert result["complete_import_closure_proved"] is False
    assert result["conversion_review_authority"] is False


@pytest.mark.parametrize("mode", ["120000", "160000"])
def test_nonregular_selected_source_rejects(mode):
    with pytest.raises(ConversionReviewValidationError):
        replay_selected_source_tree(**fixture(mode))


@pytest.mark.parametrize("mutation", ["commit", "tree", "source", "missing", "duplicate", "unused"])
def test_object_or_inventory_substitution_rejects(mutation):
    args = fixture()
    if mutation == "commit":
        args["commit_bytes"] += b"changed"
    elif mutation == "tree":
        key, data = args["trees"][0]
        args["trees"] = ((key, data + b"changed"),) + args["trees"][1:]
    elif mutation == "source":
        args["sources"] = (("scripts/a.py", b"evil\n"),)
    elif mutation == "missing":
        args["trees"] = args["trees"][:1]
    elif mutation == "duplicate":
        args["trees"] += args["trees"][:1]
    else:
        args["trees"] += ((oid("tree", b""), b""),)
    with pytest.raises(ConversionReviewValidationError):
        replay_selected_source_tree(**args)


def with_leaf(raw):
    args = fixture()
    root = entry("40000", "scripts", oid("tree", raw))
    commit = b"tree " + oid("tree", root).encode() + b"\n\nfixture\n"
    args.update(commit_oid=oid("commit", commit), commit_bytes=commit,
                trees=((oid("tree", root), root), (oid("tree", raw), raw)))
    return args


@pytest.mark.parametrize("raw", [b"100644 a.py\0short", b"100644 a.py", b"garbage",
    entry("100644", "a.py", "0" * 40) * 2,
    entry("100644", "b.py", "0" * 40) + entry("100644", "a.py", "0" * 40),
    entry("040000", "a.py", "0" * 40), entry("100644", "../a.py", "0" * 40)])
def test_rehashed_malformed_trees_reject(raw):
    with pytest.raises(ConversionReviewValidationError):
        replay_selected_source_tree(**with_leaf(raw))


@pytest.mark.parametrize("tree_header", [b"", b"tree bad", b"tree " + b"a" * 40 + b"\ntree " + b"b" * 40])
def test_rehashed_invalid_commit_headers_reject(tree_header):
    args = fixture()
    args["commit_bytes"] = tree_header + b"\n\nfixture"
    args["commit_oid"] = oid("commit", args["commit_bytes"])
    with pytest.raises(ConversionReviewValidationError):
        replay_selected_source_tree(**args)


def test_intermediate_symlink_rejects():
    args = fixture()
    root = entry("120000", "scripts", oid("blob", b"elsewhere"))
    commit = b"tree " + oid("tree", root).encode() + b"\n\nfixture\n"
    args.update(commit_oid=oid("commit", commit), commit_bytes=commit,
                trees=((oid("tree", root), root),))
    with pytest.raises(ConversionReviewValidationError, match="ancestor"):
        replay_selected_source_tree(**args)


def test_entry_budget_rejects(monkeypatch):
    monkeypatch.setattr(replay, "MAX_TREE_ENTRIES", 1)
    with pytest.raises(ConversionReviewValidationError, match="entry budget"):
        replay_selected_source_tree(**fixture())


def test_total_byte_bounds_precede_hashing(monkeypatch):
    args = fixture()
    monkeypatch.setattr(replay, "MAX_TOTAL_TREE_BYTES", 1)
    def forbidden(*args, **kwargs):
        pytest.fail("hashing began before inventory bounds")
    monkeypatch.setattr(replay, "_oid", forbidden)
    with pytest.raises(ConversionReviewValidationError, match="tree budget"):
        replay_selected_source_tree(**args)


def test_git_mktree_parity_and_unselected_siblings(tmp_path):
    subprocess.run(["git", "init", "--bare", str(tmp_path / "repo")],
                   capture_output=True, check=True)
    argv = ["git", "--git-dir=" + str(tmp_path / "repo")]
    blob = oid("blob", b"pass\n")
    # Git itself sorts file/directory prefix names, not the Python fixture.
    listing = (f"100644 blob {blob}\ta.py\n40000 tree {'0' * 40}\ta\n"
               f"100644 blob {blob}\ta.c\n").encode()
    tree = subprocess.run(argv + ["mktree", "--missing"], input=listing,
                          capture_output=True, check=True).stdout.decode().strip()
    raw = subprocess.run(argv + ["cat-file", "tree", tree], capture_output=True,
                         check=True).stdout
    assert oid("tree", raw) == tree
    result = replay_selected_source_tree(**with_leaf(raw))
    assert result["selected_path_membership_matched"] is True


@pytest.mark.parametrize("field,value", [
    ("commit_oid", None), ("commit_oid", "A" * 40), ("commit_bytes", bytearray(b"x")),
    ("trees", []), ("trees", ()), ("trees", (("a" * 40, bytearray(b"x")),)),
    ("trees", (("a" * 40,),)), ("sources", []), ("sources", ()),
    ("sources", (("scripts/a.py", bytearray(b"pass")),)),
    ("sources", (("../a.py", b"pass"),)),
    ("sources", (("/a.py", b"pass"),)),
    ("sources", (("a\\b.py", b"pass"),)),
    ("sources", (("a//b.py", b"pass"),)),
    ("sources", (("a.py", b"pass", "extra"),)),
    ("sources", (("a.py", b"pass"), ("a.py", b"pass"))),
])
def test_invalid_inputs_reject_before_hashing(monkeypatch, field, value):
    args = fixture()
    args[field] = value
    def forbidden(*args, **kwargs):
        pytest.fail("hashing began before malformed-input rejection")
    monkeypatch.setattr(replay, "_oid", forbidden)
    with pytest.raises(ConversionReviewValidationError):
        replay_selected_source_tree(**args)


@pytest.mark.parametrize("constant,measure", [
    ("MAX_COMMIT_BYTES", lambda args: len(args["commit_bytes"])),
    ("MAX_TREE_BYTES", lambda args: max(len(data) for _, data in args["trees"])),
    ("MAX_TOTAL_TREE_BYTES", lambda args: sum(len(data) for _, data in args["trees"])),
    ("MAX_TREE_ENTRIES", lambda args: 2),
])
def test_budget_exact_boundary_and_one_below(monkeypatch, constant, measure):
    args = fixture()
    size = measure(args)
    monkeypatch.setattr(replay, constant, size)
    assert replay_selected_source_tree(**args)["selected_path_membership_matched"]
    monkeypatch.setattr(replay, constant, size - 1)
    with pytest.raises(ConversionReviewValidationError):
        replay_selected_source_tree(**args)


def test_selected_path_absent_even_with_valid_objects():
    args = fixture()
    args["sources"] = (("scripts/missing.py", b"pass\n"),)
    with pytest.raises(ConversionReviewValidationError, match="path absent"):
        replay_selected_source_tree(**args)
