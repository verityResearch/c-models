import ipaddress
import os
import posixpath
import socket
from typing import Optional
from urllib.parse import unquote, urlsplit


DEFAULT_BASE_URL_ENV = "ENGLISH_BASE_URL"


class EnglishEndpointConfigError(ValueError):
    """Raised when a prompt-API endpoint was not configured."""


_LOOPBACK_HOSTNAMES = frozenset({
    "localhost",
    "localhost.localdomain",
    "localhost4",
    "localhost4.localdomain4",
    "localhost6",
    "localhost6.localdomain6",
    "ip6-localhost",
    "ip6-loopback",
})
_DEFAULT_PORTS = frozenset({80, 443})


def _canonical_endpoint_host(host: str) -> str | None:
    """Return a DNS-free host identity for independence comparisons.

    Prompt endpoints are security principals in the English reasoning gate:
    spelling the generator and judge differently must not manufacture model
    independence.  Resolve only static aliases here; live DNS would make the
    result network-dependent and introduce rebinding races.
    """
    host = unquote(host).casefold()
    # ``urlsplit`` deliberately performs only syntactic decomposition and can
    # leave malformed authority bytes in ``hostname``.  Do not let decoded
    # controls, whitespace, or authority delimiters manufacture a distinct
    # security principal.  Colons and ``%zone`` remain available for valid
    # bracketed IPv6 addresses and scoped interface identities below.
    if any(
        ch.isspace()
        or ord(ch) < 0x20
        or 0x7F <= ord(ch) <= 0x9F
        or ch in "/\\?#@[]"
        for ch in host
    ):
        return None
    host = host.rstrip(".")
    if not host:
        return None
    # A zone identifier does not make a loopback IPv6 address a different
    # model endpoint.  Preserve zones for non-loopback addresses because they
    # can select genuinely different interfaces for link-local addresses.
    address_host, separator, zone = host.partition("%")
    try:
        address = ipaddress.ip_address(address_host)
    except ValueError:
        address = None
    if separator and address is None:
        # A percent sign is meaningful here only as an IPv6 scope delimiter;
        # a DNS-looking hostname with a decoded percent remains ambiguous.
        return None
    if address is not None:
        mapped = (
            address.ipv4_mapped
            if isinstance(address, ipaddress.IPv6Address)
            else None
        )
        if (
            address.is_loopback
            or address.is_unspecified
            or (
                mapped is not None
                and (mapped.is_loopback or mapped.is_unspecified)
            )
        ):
            return "<loopback>"
        canonical = address.compressed.casefold()
        return canonical + (f"%{zone}" if separator and zone else "")

    # POSIX accepts shortened, integer, octal, and hexadecimal IPv4 spellings
    # such as 127.1 or 0x7f000001.  inet_aton is a local parser, not DNS.
    try:
        legacy_ipv4 = ipaddress.IPv4Address(socket.inet_aton(host))
    except (OSError, ValueError):
        legacy_ipv4 = None
    if legacy_ipv4 is not None:
        return (
            "<loopback>"
            if legacy_ipv4.is_loopback or legacy_ipv4.is_unspecified
            else str(legacy_ipv4)
        )

    if host in _LOOPBACK_HOSTNAMES:
        return "<loopback>"
    try:
        # Collapse Unicode and punycode spellings without consulting DNS.
        return host.encode("idna").decode("ascii").casefold()
    except UnicodeError:
        return None


def normalize_prompt_endpoint(url: object) -> str | None:
    """Return a conservative model-endpoint identity, or ``None`` if invalid.

    Scheme is deliberately excluded: this guard identifies the backing model
    instance, not transport policy.  Consequently omitted ports plus HTTP/HTTPS
    default ports all collapse.  Credentials are transport authentication and
    likewise do not create an independent model.  Path remains significant so
    reverse-proxy routes can represent distinct instances.
    """
    if not isinstance(url, str) or not url.strip():
        return None
    value = url.strip()
    try:
        parts = urlsplit(value if "://" in value else "//" + value)
        host = parts.hostname
        port = parts.port
    except (TypeError, ValueError):
        return None
    if host is None:
        return None
    canonical_host = _canonical_endpoint_host(host)
    if canonical_host is None:
        return None
    if port in _DEFAULT_PORTS:
        port = None
    raw_path = unquote(parts.path)
    if raw_path:
        # aiohttp/yarl removes RFC 3986 dot segments before sending. Mirror
        # that identity here so `/v1/../judge` cannot masquerade as a distinct
        # model from `/judge`. Collapsing repeated leading separators is a
        # conservative over-merge (false reject), safe for an independence gate.
        path = posixpath.normpath("/" + raw_path.lstrip("/"))
        if path == "/":
            path = ""
    else:
        path = ""
    return f"{canonical_host}|{'' if port is None else port}|{path}"


def prompt_endpoints_are_distinct(left: object, right: object) -> bool:
    """Prove two model endpoints distinct; ambiguity fails closed."""
    left_key = normalize_prompt_endpoint(left)
    right_key = normalize_prompt_endpoint(right)
    return (
        left_key is not None
        and right_key is not None
        and left_key != right_key
    )


def resolve_prompt_base_url(
    base_url: Optional[str] = None,
    *,
    env_var: str = DEFAULT_BASE_URL_ENV,
    role: str = "English prompt API",
) -> str:
    """Return an explicit or environment-provided prompt API base URL.

    The English pipeline used to default to one private LAN endpoint. That made
    default runs silently target a machine-specific service. Require an explicit
    URL or an environment value instead.
    """
    value = (base_url or os.getenv(env_var) or "").strip()
    if not value:
        raise EnglishEndpointConfigError(
            f"{role} base URL is required; pass it explicitly or set {env_var}."
        )
    return value.rstrip("/")
