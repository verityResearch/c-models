"""Original source bytes must match both inventory digests."""

import hashlib
import subprocess

import pytest
import english_judge_conversion_review_v2_source_bytes as inventory

from english_judge_conversion_review_v2_source_bytes import bind_source_bytes
from validate_english_judge_conversion_review import ConversionReviewValidationError


def _binding(path, data):
    oid = subprocess.run(["git", "hash-object", "--stdin"], input=data,
                         capture_output=True, check=True).stdout.decode().strip()
    return path, oid, hashlib.sha256(data).hexdigest()


@pytest.mark.parametrize("data", [b"", b"pass\n", b"raise RuntimeError('not executed')\n"])
def test_git_parity_and_no_authority(data):
    result = bind_source_bytes(sources=(("scripts/a.py", data),),
                               bindings=(_binding("scripts/a.py", data),))
    assert result["source_bytes_matched"] is True
    for key in ("source_executed", "commit_tree_authenticated",
                "complete_import_closure_proved", "conversion_review_authority"):
        assert result[key] is False


@pytest.mark.parametrize("field", [1, 2])
def test_independent_digest_substitution_rejects(field):
    binding = list(_binding("a.py", b"pass"))
    binding[field] = "0" * len(binding[field])
    with pytest.raises(ConversionReviewValidationError):
        bind_source_bytes(sources=(("a.py", b"pass"),), bindings=(tuple(binding),))


@pytest.mark.parametrize("path", ["/a.py", "../a.py", "a//b.py", "./a.py", "a/../b.py",
                                 "a\\b.py", "a\0.py", "a.txt", "caf\u00e9.py"])
def test_noncanonical_paths_reject(path):
    with pytest.raises(ConversionReviewValidationError):
        bind_source_bytes(sources=((path, b"pass"),), bindings=(_binding(path, b"pass"),))


@pytest.mark.parametrize("sources", [[], (), (("a.py", bytearray(b"pass")),),
                                      (("a.py", b"pass"), ("a.py", b"pass")),
                                      (("b.py", b"pass"), ("a.py", b"pass"))])
def test_bad_inventory_rejects(sources):
    with pytest.raises(ConversionReviewValidationError):
        bind_source_bytes(sources=sources, bindings=(_binding("a.py", b"pass"),))


def test_changed_original_bytes_reject():
    with pytest.raises(ConversionReviewValidationError):
        bind_source_bytes(sources=(("a.py", b"evil"),), bindings=(_binding("a.py", b"pass"),))


@pytest.mark.parametrize("field,value", [(0, "b.py"), (1, "A" * 40), (2, "f" * 63),
                                       (1, None), (2, True)])
def test_binding_shape_and_path_reject(field, value):
    binding = list(_binding("a.py", b"pass"))
    binding[field] = value
    with pytest.raises(ConversionReviewValidationError):
        bind_source_bytes(sources=(("a.py", b"pass"),), bindings=(tuple(binding),))


def test_bounds_checked_before_hashing(monkeypatch):
    bindings = (_binding("a.py", b"1234"), _binding("b.py", b"5678"))
    monkeypatch.setattr(inventory, "MAX_SOURCE_GRAPH_BYTES", 7)
    def forbidden(*args, **kwargs):
        pytest.fail("hashing started before aggregate validation")
    monkeypatch.setattr(inventory.hashlib, "sha1", forbidden)
    with pytest.raises(ConversionReviewValidationError, match="aggregate"):
        bind_source_bytes(sources=(("a.py", b"1234"), ("b.py", b"5678")), bindings=bindings)


def test_member_size_boundary(monkeypatch):
    monkeypatch.setattr(inventory, "MAX_SOURCE_BYTES", 4)
    assert bind_source_bytes(sources=(("a.py", b"1234"),),
                             bindings=(_binding("a.py", b"1234"),))["source_bytes_matched"]
    with pytest.raises(ConversionReviewValidationError, match="bounded exact source bytes"):
        bind_source_bytes(sources=(("a.py", b"12345"),),
                          bindings=(_binding("a.py", b"12345"),))


def test_member_count_boundary():
    sources = tuple((f"a{i:03}.py", b"") for i in range(128))
    empty = _binding("unused.py", b"")
    bindings = tuple((name, empty[1], empty[2]) for name, _ in sources)
    assert bind_source_bytes(sources=sources, bindings=bindings)["member_count"] == 128
    with pytest.raises(ConversionReviewValidationError):
        bind_source_bytes(sources=sources + (("z.py", b""),),
                          bindings=bindings + (("z.py", empty[1], empty[2]),))
