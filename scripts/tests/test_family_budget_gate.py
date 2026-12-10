import importlib
import json
import os
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SCRIPTS = os.path.join(REPO, "scripts")
sys.path.insert(0, SCRIPTS)

import certify_families  # noqa: E402
import verify_family  # noqa: E402


_POLICY_SHA256 = "1" * 64


def test_certify_family_checks_producer_token_budget(monkeypatch):
    def fake_build_candidate(idx, family_index=None, complexity=0):
        return {
            "instruction": "I" * 200,
            "reasoning": "R",
            "code": "int f(void){return 0;}",
        }

    calls = []

    def fake_assert_within_budget(quad, family_name, **kwargs):
        calls.append((family_name, quad["instruction"]))
        raise RuntimeError("budget gate tripped")

    monkeypatch.setattr(certify_families.gc, "build_candidate", fake_build_candidate)
    monkeypatch.setattr(
        certify_families, "assert_within_budget", fake_assert_within_budget,
        raising=False)
    monkeypatch.setattr(
        certify_families,
        "admit_c_quad",
        lambda verifier, quad, require_citation=True: {"admitted": True},
    )

    result = certify_families.certify_family(
        verifier=object(),
        fidx=0,
        samples=1,
        rng=0,
        policy_sha256=_POLICY_SHA256,
    )

    assert calls
    assert result["admitted"] == 0
    assert result["failures"][0]["kind"] == "exception:RuntimeError"


def test_exhaustive_certification_checks_every_index_and_complexity(monkeypatch):
    calls = []

    def fake_family(idx, complexity=0):
        return {}

    fake_family.__name__ = "fake_family"

    def fake_build_candidate(idx, family_index=None, complexity=0):
        calls.append((idx, family_index, complexity))
        return {
            "instruction": "Implement f.",
            "reasoning": "Return zero.",
            "code": "int f(void){return 0;}",
            "testbench": "int main(void){return 0;}",
        }

    monkeypatch.setattr(certify_families, "ALL_FAMILIES", [fake_family])
    monkeypatch.setattr(certify_families.gc, "build_candidate", fake_build_candidate)
    monkeypatch.setattr(certify_families, "assert_within_budget", lambda *args: None)
    monkeypatch.setattr(
        certify_families,
        "admit_c_quad",
        lambda *args, **kwargs: {"admitted": True},
    )
    monkeypatch.setattr(
        certify_families.cert_policy,
        "validate_exhaustive_environment",
        lambda verifier: None,
    )

    result = certify_families.certify_family(
        verifier=object(), fidx=0, samples=1, rng=2, exhaustive=True,
        policy_sha256=_POLICY_SHA256,
    )

    assert calls == [
        (idx, 0, complexity)
        for complexity in range(4)
        for idx in range(3)
    ]
    assert result["cert_schema"] == "strict-c-family-cert-v4"
    assert result["policy_schema"] == "strict-c-family-policy-v1"
    assert result["policy_sha256"] == _POLICY_SHA256
    assert result["cert_type"] == "exhaustive_pass"
    assert result["exhaustive"] is True
    assert result["checked"] == result["admitted"] == 12
    assert result["domain_sha256"] == certify_families.gc.candidate_domain_sha256(
        0, 2, [0, 1, 2, 3]
    )


def test_sampled_certification_stays_diagnostic(monkeypatch):
    monkeypatch.setattr(
        certify_families.gc,
        "build_candidate",
        lambda *args, **kwargs: {
            "instruction": "Implement f.",
            "reasoning": "Return zero.",
            "code": "int f(void){return 0;}",
            "testbench": "int main(void){return 0;}",
        },
    )
    monkeypatch.setattr(certify_families, "assert_within_budget", lambda *args: None)
    monkeypatch.setattr(
        certify_families,
        "admit_c_quad",
        lambda *args, **kwargs: {"admitted": True},
    )

    result = certify_families.certify_family(
        verifier=object(), fidx=0, samples=1, rng=0,
        policy_sha256=_POLICY_SHA256,
    )

    assert result["cert_type"] == "sampled_pass"
    assert result["certified"] is True
    assert result["exhaustive"] is False
    assert result["domain_sha256"] is None


def test_certification_verifier_executes_immutable_image_digest(monkeypatch, tmp_path):
    mutable_tag = "local/verifier:mutable"
    image_digest = "sha256:" + "a" * 64
    monkeypatch.setenv("STRICT_C_SANDBOX_IMAGE", mutable_tag)
    monkeypatch.setattr(
        certify_families.cert_policy,
        "_run_text",
        lambda command: image_digest,
    )

    verifier = certify_families.cert_policy.build_certification_verifier()
    command, _ = verifier._compile_container(str(tmp_path), ["gcc", "--version"])

    assert verifier.certification_image_ref == mutable_tag
    assert verifier.container_image == image_digest
    assert image_digest in command
    assert mutable_tag not in command


def test_certificate_policy_ignores_cached_english_src(monkeypatch):
    from src_root_loader import activate_src_root

    image_digest = "sha256:" + "b" * 64
    monkeypatch.setattr(
        certify_families.cert_policy,
        "_run_text",
        lambda command: image_digest,
    )
    activate_src_root("english_meaning_pipeline")
    try:
        import src.verification.engine as english_engine

        assert not hasattr(english_engine, "DEFAULT_CONTAINER_IMAGE")
        verifier = certify_families.cert_policy.build_certification_verifier()
        payload = certify_families.cert_policy.policy_payload(verifier)
        strict_engine = importlib.import_module("src.verification.engine")
        strict_forced_edge = importlib.import_module(
            "src.verification.forced_edge_audit"
        )
        assert verifier.container_image == image_digest
        assert "strict_c_pipeline" in strict_engine.__file__
        assert "strict_c_pipeline" in strict_forced_edge.__file__
        assert payload["engine"]["default_container_image"] == (
            "cmodels-strict-c-verifier:ubuntu24"
        )
        verdict, findings = strict_engine._forced_edge_overflow_check(
            'int f(void) { const char *p = "UBSAN_OPTIONS"; return p != 0; }',
            "",
            verifier=verifier,
        )
        assert verdict == "wrong_code"
        assert findings[0]["boundary_key"] == "sanitizer_evasion"
    finally:
        activate_src_root("strict_c_pipeline")


def test_policy_source_manifest_binds_src_root_loader():
    loader = (
        certify_families.cert_policy.GEM_ROOT / "src_root_loader.py"
    ).resolve()
    manifest = {
        path.resolve()
        for path in certify_families.cert_policy._policy_source_paths()
    }
    assert loader in manifest


def test_policy_binds_effective_fifo_default_and_external_tracer(monkeypatch):
    policy = certify_families.cert_policy
    monkeypatch.delenv("STRICT_C_F6_FIFO", raising=False)
    monkeypatch.setenv("STRICT_C_F6_EXTERNAL_TRACER", "1")
    monkeypatch.setattr(policy, "policy_source_sha256", lambda: "a" * 64)
    monkeypatch.setattr(
        policy,
        "_toolchain_descriptor",
        lambda _verifier: {
            "mode": "container",
            "image": "sha256:" + "b" * 64,
            "image_id": "sha256:" + "b" * 64,
            "version": "13.3.0",
            "target": "x86_64-linux-gnu",
        },
    )

    class Verifier:
        container_mode = True
        container_image = "sha256:" + "b" * 64
        certification_image_ref = "strict-c:test"
        exec_timeout = 5
        docker_timeout = 60
        exec_cpus = "1"
        exec_memory = "512m"

    payload = policy.policy_payload(Verifier())
    forced_edge = importlib.import_module("src.verification.forced_edge_audit")
    assert payload["optional_gates"]["forced_edge_fifo"] == (
        forced_edge._f6_fifo_enabled()
    )
    assert payload["optional_gates"]["forced_edge_external_tracer"] is True


def _resume_record(fake_family, **overrides):
    record = {
        "cert_schema": "strict-c-family-cert-v4",
        "policy_schema": "strict-c-family-policy-v1",
        "policy_sha256": _POLICY_SHA256,
        "family_index": 0,
        "name": fake_family.__name__,
        "checked": 4,
        "admitted": 4,
        "exhaustive": True,
        "cert_type": "exhaustive_pass",
        "samples": 1,
        "idx_range": 0,
        "complexities": [0, 1, 2, 3],
        "domain_sha256": "d" * 64,
        "certified": True,
        "failures": [],
    }
    record.update(overrides)
    return record


@pytest.mark.parametrize(
    "overrides",
    [
        {"cert_type": "failed", "certified": False, "admitted": 3},
        {"policy_sha256": "2" * 64},
        {"checked": 3, "admitted": 3},
    ],
)
def test_certifier_resume_recomputes_failed_stale_and_incomplete_records(
    monkeypatch, tmp_path, overrides,
):
    def fake_family(idx, complexity=0):
        return {}

    fake_family.__name__ = "fake_family"
    monkeypatch.setattr(certify_families, "ALL_FAMILIES", [fake_family])
    monkeypatch.setattr(
        certify_families.gc, "candidate_domain_sha256", lambda *args: "d" * 64,
    )
    monkeypatch.setattr(
        certify_families.cert_policy, "build_certification_verifier", lambda: object(),
    )
    monkeypatch.setattr(
        certify_families.cert_policy,
        "validate_exhaustive_environment",
        lambda verifier: None,
    )
    monkeypatch.setattr(
        certify_families.cert_policy,
        "current_policy_sha256",
        lambda verifier=None: _POLICY_SHA256,
    )
    calls = []

    def fake_certify(*args, **kwargs):
        calls.append((args, kwargs))
        return _resume_record(fake_family)

    monkeypatch.setattr(certify_families, "certify_family", fake_certify)
    path = tmp_path / "cert_000_fake_family.json"
    path.write_text(
        json.dumps(_resume_record(fake_family, **overrides)), encoding="utf-8"
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "certify_families.py", "--start", "0", "--end", "1",
            "--samples", "1", "--range", "0", "--exhaustive",
            "--out", str(tmp_path),
        ],
    )

    certify_families.main()

    assert len(calls) == 1
    assert json.loads(path.read_text(encoding="utf-8"))["cert_type"] == "exhaustive_pass"


def test_certifier_resume_skips_only_current_exhaustive_pass(monkeypatch, tmp_path):
    def fake_family(idx, complexity=0):
        return {}

    fake_family.__name__ = "fake_family"
    monkeypatch.setattr(certify_families, "ALL_FAMILIES", [fake_family])
    monkeypatch.setattr(
        certify_families.gc, "candidate_domain_sha256", lambda *args: "d" * 64,
    )
    monkeypatch.setattr(
        certify_families.cert_policy, "build_certification_verifier", lambda: object(),
    )
    monkeypatch.setattr(
        certify_families.cert_policy,
        "validate_exhaustive_environment",
        lambda verifier: None,
    )
    monkeypatch.setattr(
        certify_families.cert_policy,
        "current_policy_sha256",
        lambda verifier=None: _POLICY_SHA256,
    )
    monkeypatch.setattr(
        certify_families,
        "certify_family",
        lambda *args, **kwargs: pytest.fail("current exhaustive pass was recomputed"),
    )
    path = tmp_path / "cert_000_fake_family.json"
    path.write_text(json.dumps(_resume_record(fake_family)), encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "certify_families.py", "--start", "0", "--end", "1",
            "--samples", "1", "--range", "0", "--exhaustive",
            "--out", str(tmp_path),
        ],
    )

    certify_families.main()


def test_certifier_resume_aborts_if_policy_drifts_during_skip(monkeypatch, tmp_path):
    def fake_family(idx, complexity=0):
        return {}

    fake_family.__name__ = "fake_family"
    monkeypatch.setattr(certify_families, "ALL_FAMILIES", [fake_family])
    monkeypatch.setattr(
        certify_families.gc, "candidate_domain_sha256", lambda *args: "d" * 64,
    )
    monkeypatch.setattr(
        certify_families.cert_policy, "build_certification_verifier", lambda: object(),
    )
    monkeypatch.setattr(
        certify_families.cert_policy,
        "validate_exhaustive_environment",
        lambda verifier: None,
    )
    policy_results = iter([_POLICY_SHA256, _POLICY_SHA256, "2" * 64])
    monkeypatch.setattr(
        certify_families.cert_policy,
        "current_policy_sha256",
        lambda verifier=None: next(policy_results),
    )
    monkeypatch.setattr(
        certify_families,
        "certify_family",
        lambda *args, **kwargs: pytest.fail("drifted certificate was skipped/recomputed"),
    )
    path = tmp_path / "cert_000_fake_family.json"
    original = _resume_record(fake_family)
    path.write_text(json.dumps(original), encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "certify_families.py", "--start", "0", "--end", "1",
            "--samples", "1", "--range", "0", "--exhaustive",
            "--out", str(tmp_path),
        ],
    )

    with pytest.raises(SystemExit, match="changed while checking a resumable"):
        certify_families.main()

    assert json.loads(path.read_text(encoding="utf-8")) == original


def test_certifier_aborts_policy_drift_before_atomic_publish(monkeypatch, tmp_path):
    def fake_family(idx, complexity=0):
        return {}

    fake_family.__name__ = "fake_family"
    monkeypatch.setattr(certify_families, "ALL_FAMILIES", [fake_family])
    monkeypatch.setattr(
        certify_families.cert_policy, "build_certification_verifier", lambda: object(),
    )
    monkeypatch.setattr(
        certify_families.cert_policy,
        "validate_exhaustive_environment",
        lambda verifier: None,
    )
    policy_results = iter([
        _POLICY_SHA256,
        _POLICY_SHA256,
        _POLICY_SHA256,
        "2" * 64,
    ])
    monkeypatch.setattr(
        certify_families.cert_policy,
        "current_policy_sha256",
        lambda verifier=None: next(policy_results),
    )
    monkeypatch.setattr(
        certify_families,
        "certify_family",
        lambda *args, **kwargs: _resume_record(fake_family),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "certify_families.py", "--start", "0", "--end", "1",
            "--samples", "1", "--range", "0", "--exhaustive",
            "--out", str(tmp_path),
        ],
    )

    with pytest.raises(SystemExit, match="immediately before certificate publication"):
        certify_families.main()

    assert not (tmp_path / "cert_000_fake_family.json").exists()
    assert not (tmp_path / "cert_000_fake_family.json.tmp").exists()


def test_verify_family_checks_producer_token_budget(monkeypatch):
    def fake_family(idx):
        return {
            "instruction": "I" * 200,
            "reasoning": "R",
            "code": "int f(void){return 0;}",
        }

    fake_family.__name__ = "family_budget"
    calls = []

    def fake_assert_within_budget(quad, family_name, **kwargs):
        calls.append((family_name, quad["instruction"]))
        raise RuntimeError("budget gate tripped")

    monkeypatch.setattr(verify_family, "load_family", lambda name: fake_family)
    monkeypatch.setattr(verify_family, "VerificationEngine", lambda **kwargs: object())
    monkeypatch.setattr(
        verify_family,
        "admit_c_quad",
        lambda verifier, quad, require_citation=True: {"admitted": True},
    )
    monkeypatch.setattr(
        verify_family, "assert_within_budget", fake_assert_within_budget,
        raising=False)
    monkeypatch.setattr(sys, "argv", ["verify_family.py", "family_budget", "0"])

    rc = verify_family.main()

    assert calls
    assert rc == 1
