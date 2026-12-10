from __future__ import annotations

import pytest

import strict_c_family_authority as authority


def _family(_idx, complexity=0):
    return {"topic": "held label"}


_family.strict_c_family_topics = ("Held  label",)


def test_family_group_descriptor_excludes_complexity(monkeypatch):
    monkeypatch.setattr(authority, "SUPPLEMENTAL_FAMILIES", [_family])

    descriptor = authority.family_group_descriptor(0)

    assert descriptor["canonical_families"] == ["held label"]
    assert "complexity" not in descriptor
    assert descriptor == authority.family_group_descriptor(0)


def test_family_group_descriptor_requires_declared_topic_catalog(monkeypatch):
    def undeclared(_idx, complexity=0):
        return {"topic": "cosmetic label"}

    monkeypatch.setattr(authority, "SUPPLEMENTAL_FAMILIES", [undeclared])
    with pytest.raises(ValueError, match="topic catalog"):
        authority.family_group_descriptor(0)


def test_family_group_descriptor_rejects_omitted_sibling_topic(monkeypatch):
    def tiered(_idx, complexity=0):
        if complexity:
            return {"topic": "training-seen sibling"}
        return {"topic": "held label"}

    tiered.strict_c_family_topics = ("held label",)
    monkeypatch.setattr(authority, "SUPPLEMENTAL_FAMILIES", [tiered])
    with pytest.raises(ValueError, match="single stable return"):
        authority.family_group_descriptor(0)


def test_family_group_descriptor_rejects_locally_rebound_topic_name(monkeypatch):
    topic = "held label"

    def locally_rebound(_idx, complexity=0):
        topic = "held label" if complexity == 0 else "training-seen sibling"
        return {"topic": topic}

    locally_rebound.strict_c_family_topics = (topic,)
    monkeypatch.setattr(authority, "SUPPLEMENTAL_FAMILIES", [locally_rebound])

    with pytest.raises(ValueError, match="literal topic"):
        authority.family_group_descriptor(0)


def test_family_group_descriptor_rejects_mapping_unpack_topic_override(monkeypatch):
    def unpacked(_idx, complexity=0):
        return {
            "topic": "held label",
            **{
                "topic": (
                    "training-seen sibling" if complexity else "held label"
                ),
            },
        }

    unpacked.strict_c_family_topics = ("held label",)
    monkeypatch.setattr(authority, "SUPPLEMENTAL_FAMILIES", [unpacked])

    with pytest.raises(ValueError, match="literal mapping keys"):
        authority.family_group_descriptor(0)


def test_family_group_descriptor_rejects_computed_topic_key(monkeypatch):
    def computed(_idx, complexity=0):
        return {"to" + "pic": "held label"}

    computed.strict_c_family_topics = ("held label",)
    monkeypatch.setattr(authority, "SUPPLEMENTAL_FAMILIES", [computed])

    with pytest.raises(ValueError, match="literal mapping keys"):
        authority.family_group_descriptor(0)


def test_family_group_validation_rejects_alias_or_seen_catalog(monkeypatch):
    monkeypatch.setattr(authority, "SUPPLEMENTAL_FAMILIES", [_family])
    provenance = {
        "registry_index": 0,
        "registry_namespace": "supplemental",
        "callable_module": _family.__module__,
        "callable_name": _family.__name__,
        "family": "held label",
    }
    descriptor = authority.validate_training_absent_family_group(
        provenance, {}, label="fixture")
    assert descriptor["group_id"]

    aliased = dict(provenance, callable_name="alias")
    with pytest.raises(ValueError, match="callable identity"):
        authority.validate_training_absent_family_group(
            aliased, {}, label="fixture")
    with pytest.raises(ValueError, match="present in bound training"):
        authority.validate_training_absent_family_group(
            provenance, {"held label": 1}, label="fixture")
