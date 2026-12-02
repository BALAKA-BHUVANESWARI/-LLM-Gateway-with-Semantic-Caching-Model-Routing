"""Which address the lockout counts a caller under. Getting this wrong either lets an attacker dodge the lockout by forging
X-Forwarded-For, or locks out every user behind a proxy because they all look like the proxy."""
import ipaddress

from starlette.requests import Request

from app.security.auth import client_ip

PROXIES = [ipaddress.ip_network("10.0.0.0/8"), ipaddress.ip_network("172.16.0.0/12")]


def req(peer, forwarded=None):
    headers = [(b"x-forwarded-for", forwarded.encode())] if forwarded is not None else []
    return Request({"type": "http", "method": "GET", "path": "/", "headers": headers, "client": (peer, 50000) if peer else None})


def test_with_no_trusted_proxy_configured_the_header_is_never_believed():
    assert client_ip(req("203.0.113.9", "1.1.1.1"), []) == "203.0.113.9"


def test_a_header_sent_by_an_untrusted_peer_is_ignored():
    assert client_ip(req("203.0.113.9", "1.1.1.1"), PROXIES) == "203.0.113.9"          # nobody chooses their own address


def test_behind_a_trusted_proxy_the_address_it_saw_is_used():
    assert client_ip(req("10.0.0.5", "198.51.100.7"), PROXIES) == "198.51.100.7"


def test_the_rightmost_untrusted_hop_wins_so_a_forged_prefix_is_ignored():
    # the caller sent "X-Forwarded-For: 9.9.9.9"; our edge proxy appended what it saw; an inner proxy appended itself
    assert client_ip(req("10.0.0.5", "9.9.9.9, 198.51.100.7, 172.16.0.3"), PROXIES) == "198.51.100.7"


def test_a_trusted_peer_that_sent_no_header_counts_as_itself():
    assert client_ip(req("10.0.0.5"), PROXIES) == "10.0.0.5"
    assert client_ip(req("10.0.0.5", ""), PROXIES) == "10.0.0.5"
    assert client_ip(req("10.0.0.5", "10.0.0.9, 172.16.0.2"), PROXIES) == "10.0.0.5"   # only proxies in the chain


def test_a_junk_hop_is_not_an_identity():
    for junk in ("garbage", "198.51.100.7, not-an-ip", "999.1.1.1", "1.2.3", "198.51.100.7:8080"):
        assert client_ip(req("10.0.0.5", junk), PROXIES) == "10.0.0.5", junk           # fall back to the proxy, never to attacker text


def test_the_same_address_written_differently_is_one_caller():
    expected = "2001:db8::1"
    for text in ("2001:DB8::1", "2001:0db8:0000:0000:0000:0000:0000:0001", " 2001:db8::1 "):
        assert client_ip(req("10.0.0.5", text), PROXIES) == expected, text
    assert client_ip(req("10.0.0.5", "::ffff:198.51.100.7"), PROXIES) == "198.51.100.7"  # IPv4-mapped IPv6 is the IPv4 address


def test_a_proxy_connecting_over_ipv6_mapped_ipv4_is_still_recognised():
    assert client_ip(req("::ffff:10.0.0.5", "198.51.100.7"), PROXIES) == "198.51.100.7"


def test_no_peer_or_a_non_ip_peer_never_trusts_the_header():
    assert client_ip(req(None, "1.1.1.1"), PROXIES) == "unknown"
    assert client_ip(req("testclient", "1.1.1.1"), PROXIES) == "testclient"
