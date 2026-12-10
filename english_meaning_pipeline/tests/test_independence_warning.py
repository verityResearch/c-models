"""Pass-1 #03: the English production entrypoint must WARN when generation and validation share an
endpoint (self-grading) -- the 'verified' gate's HIGH-3 independence only holds with a distinct judge.
We warn (not fail-closed): a single-instance local-teacher run is an intentional dev config."""
from main import independence_warning, _normalize_url


def test_shared_endpoint_warns_self_grading():
    w = independence_warning("http://gen-host.test:3000", "http://gen-host.test:3000")
    assert w is not None
    assert "self-grading" in w and "HIGH-3" in w


def test_distinct_endpoints_no_warning():
    assert independence_warning("http://gen:3000", "http://val:3001") is None


def test_trailing_slash_alias_warns():
    # codex F4: http://h:p and http://h:p/ are the SAME endpoint -- the raw-string check missed it.
    w = independence_warning("http://gen-host.test:3000", "http://gen-host.test:3000/")
    assert w is not None
    assert "self-grading" in w


def test_host_case_alias_warns():
    # codex F4: host is case-insensitive (RFC 3986) -- case-variant aliases are the same endpoint.
    w = independence_warning("http://Host:3000/", "http://host:3000")
    assert w is not None
    assert "self-grading" in w


def test_schemeless_host_port_collapses_to_scheme_variants():
    # URLNORM (Sentinel H2/independence bypass): a scheme-less `host:port` formerly landed
    # entirely in PATH (urlsplit sees `gen-host.test` as not-a-scheme -> netloc=""), so it
    # never compared equal to `http://gen-host.test:3000` and self-grading slipped through.
    # All spellings of the SAME instance (id'd by host:port, not scheme) must collapse.
    keys = {
        _normalize_url("gen-host.test:3000"),
        _normalize_url("http://gen-host.test:3000"),
        _normalize_url("http://gen-host.test:3000/"),
        _normalize_url("https://gen-host.test:3000"),
    }
    assert len(keys) == 1, keys


def test_schemeless_alias_warns():
    # URLNORM: generator names the endpoint scheme-less; validator with http -- same instance.
    w = independence_warning("gen-host.test:3000", "http://gen-host.test:3000")
    assert w is not None
    assert "self-grading" in w


def test_distinct_host_or_port_still_unequal():
    # URLNORM: the soundness-leaning collapse must NOT over-merge genuinely distinct endpoints.
    assert _normalize_url("http://gen-host.test:3000") != _normalize_url("http://other-host.test:3000")
    assert _normalize_url("http://gen-host.test:3000") != _normalize_url("http://gen-host.test:3001")
    assert independence_warning("gen-host.test:3000", "gen-host.test:3001") is None


def test_dot_segment_path_alias_warns_self_grading():
    left = "http://gen-host.test:3000/v1/../judge"
    right = "http://gen-host.test:3000/judge"
    assert _normalize_url(left) == _normalize_url(right)
    warning = independence_warning(left, right)
    assert warning is not None and "self-grading" in warning


def test_loopback_aliases_warn_and_share_one_identity():
    aliases = (
        "http://localhost:3000",
        "http://localhost4:3000",
        "http://localhost4.localdomain4:3000",
        "http://127.0.0.2:3000",
        "http://127.1:3000",
        "http://2130706433:3000",
        "http://[::1]:3000",
        "http://[0:0:0:0:0:0:0:1]:3000",
        "http://[::ffff:127.0.0.1]:3000",
        "http://ip6-loopback:3000",
    )
    assert len({_normalize_url(value) for value in aliases}) == 1
    for alias in aliases[1:]:
        assert independence_warning(aliases[0], alias) is not None


def test_unspecified_local_aliases_cannot_manufacture_independence():
    # Linux routes outbound wildcard destinations to the local host. Treat
    # modern, mapped, and legacy-numeric spellings as the same local principal
    # as loopback so two URLs cannot disguise one local model as two judges.
    aliases = (
        "http://localhost:3000",
        "http://0.0.0.0:3000",
        "http://0:3000",
        "http://0x0:3000",
        "http://[::]:3000",
        "http://[::ffff:0.0.0.0]:3000",
    )
    assert len({_normalize_url(value) for value in aliases}) == 1
    for alias in aliases[1:]:
        warning = independence_warning(aliases[0], alias)
        assert warning is not None and "self-grading" in warning


def test_nonlocal_ipv6_scope_identity_is_preserved():
    eth0 = _normalize_url("http://[fe80::1%25eth0]:3000")
    eth1 = _normalize_url("http://[fe80::1%25eth1]:3000")
    assert eth0 == "fe80::1%eth0|3000|"
    assert eth1 == "fe80::1%eth1|3000|"
    assert eth0 != eth1


def test_credentials_and_idna_do_not_manufacture_independence():
    assert _normalize_url("http://user:secret@host.test:3000/api/") == (
        _normalize_url("https://HOST.test:3000/api")
    )
    assert independence_warning(
        "http://user:secret@host.test:3000/api/",
        "https://host.test:3000/api",
    ) is not None
    assert _normalize_url("http://bücher.test:3000") == _normalize_url(
        "http://xn--bcher-kva.test:3000"
    )


def test_default_port_aliases_fail_closed():
    aliases = (
        "http://host.test",
        "https://host.test",
        "http://host.test:80",
        "https://host.test:443",
    )
    assert len({_normalize_url(value) for value in aliases}) == 1
    for alias in aliases[1:]:
        assert independence_warning(aliases[0], alias) is not None


def test_malformed_endpoint_cannot_claim_independence():
    malformed = (
        "http://host.test:invalid",
        "http://bad host.test:3000",
        "http://bad%00host.test:3000",
        "http://bad%2fhost.test:3000",
        "http://bad\\host.test:3000",
        "http://bad%3fhost.test:3000",
        "http://bad%40host.test:3000",
        "http://bad%5bhost.test:3000",
        "http://bad%25host.test:3000",
    )
    for endpoint in malformed:
        assert _normalize_url(endpoint) is None
        warning = independence_warning(
            "http://generator.test:3000", endpoint
        )
        assert warning is not None and "unproven" in warning
