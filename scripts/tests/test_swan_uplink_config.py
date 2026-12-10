"""Static contracts for the additive, independent Swan uplink settings."""

import configparser
from pathlib import Path


CONFIG = Path(__file__).resolve().parents[2] / "scripts" / "config"
LINK = CONFIG / "swan-direct-link-local-only.conf"
DNS = CONFIG / "swan-independent-dns.conf"


def _parser() -> configparser.ConfigParser:
    parser = configparser.ConfigParser(interpolation=None)
    parser.optionxform = str
    return parser


def test_direct_link_refuses_shared_gateway_and_resolvers() -> None:
    parser = _parser()
    with LINK.open(encoding="utf-8") as stream:
        parser.read_file(stream)
    assert set(parser.sections()) == {"Network", "DHCPv4"}
    assert dict(parser["Network"]) == {
        "DNSDefaultRoute": "no",
        "IPv6AcceptRA": "no",
    }
    assert dict(parser["DHCPv4"]) == {
        "UseRoutes": "no",
        "UseGateway": "no",
        "UseDNS": "no",
        "UseNTP": "no",
        "UseDomains": "no",
    }


def test_direct_link_preserves_generated_address_and_link_local_contract() -> None:
    parser = _parser()
    parser.read_dict({
        "Match": {"Name": "eno1", "PermanentMACAddress": "00:00:5e:00:53:00"},
        "Network": {"DHCP": "ipv4", "LinkLocalAddressing": "ipv6"},
        "DHCP": {"RouteMetric": "50", "UseMTU": "true"},
    })
    with LINK.open(encoding="utf-8") as stream:
        parser.read_file(stream)
    assert dict(parser["Match"]) == {
        "Name": "eno1", "PermanentMACAddress": "00:00:5e:00:53:00",
    }
    assert parser["Network"]["DHCP"] == "ipv4"
    assert parser["Network"]["LinkLocalAddressing"] == "ipv6"
    assert dict(parser["DHCP"]) == {"RouteMetric": "50", "UseMTU": "true"}


def test_global_dns_reset_preserves_unicast_and_multicast_policy() -> None:
    parser = _parser()
    parser.read_dict({"Resolve": {
        "DNS": "192.0.2.3", "Domains": "~lan",
        "ResolveUnicastSingleLabel": "yes", "MulticastDNS": "yes", "LLMNR": "no",
    }})
    with DNS.open(encoding="utf-8") as stream:
        parser.read_file(stream)
    assert dict(parser["Resolve"]) == {
        "DNS": "", "Domains": "",
        "ResolveUnicastSingleLabel": "yes", "MulticastDNS": "yes", "LLMNR": "no",
    }
    only_dropin = _parser()
    with DNS.open(encoding="utf-8") as stream:
        only_dropin.read_file(stream)
    assert only_dropin.sections() == ["Resolve"]
    assert dict(only_dropin["Resolve"]) == {"DNS": "", "Domains": ""}


def test_baseline_control_retains_the_demonstrated_dependency() -> None:
    parser = _parser()
    parser.read_dict({"Resolve": {"DNS": "192.0.2.3", "Domains": "~lan"}})
    assert parser["Resolve"]["DNS"] == "192.0.2.3"
    assert parser["Resolve"]["Domains"] == "~lan"
