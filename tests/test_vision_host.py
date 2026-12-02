"""Unit tests for the Lemonade base URL host check (#2), xgen.vision.lemonade.

All OFFLINE: check_base_url() parses the URL and never resolves DNS.
"""

from __future__ import annotations

import pytest

from xgen.config import AppConfig
from xgen.vision.lemonade import LemonadeHostError, check_base_url, is_local_host

ALLOWED = [
    ("http://localhost:13305/api/v1", "localhost"),
    ("http://LOCALHOST.:13305/api/v1", "localhost."),
    ("http://lemonade.localhost/api/v1", "lemonade.localhost"),
    ("http://my-lemonade-host.local:13305/api/v1", "my-lemonade-host.local"),
    ("http://127.0.0.1:13305/api/v1", "127.0.0.1"),
    ("http://127.8.9.10/api/v1", "127.8.9.10"),
    ("http://10.1.2.3/api/v1", "10.1.2.3"),
    ("http://172.16.0.5/api/v1", "172.16.0.5"),
    ("http://172.31.255.254/api/v1", "172.31.255.254"),
    ("https://192.168.1.20:8443/api/v1", "192.168.1.20"),
    ("http://169.254.10.20/api/v1", "169.254.10.20"),
    ("http://[::1]:13305/api/v1", "::1"),
    ("http://[fd12:3456::7]/api/v1", "fd12:3456::7"),
    ("http://[fe80::1%25en0]/api/v1", "fe80::1%25en0"),
    ("http://[::ffff:192.168.0.9]/api/v1", "::ffff:192.168.0.9"),
]

REFUSED = [
    ("http://8.8.8.8/api/v1", "8.8.8.8"),
    ("http://172.32.0.1/api/v1", "172.32.0.1"),
    ("http://0.0.0.0:13305/api/v1", "0.0.0.0"),
    ("http://[2001:4860:4860::8888]/api/v1", "2001:4860:4860::8888"),
    ("http://[::ffff:8.8.8.8]/api/v1", "::ffff:8.8.8.8"),
    ("https://api.example.com/v1", "api.example.com"),
    # Not resolved: a plain hostname needs the opt-in even if it is on the LAN.
    ("http://my-lemonade-host:13305/api/v1", "my-lemonade-host"),
    ("http://localhost.example.com/api/v1", "localhost.example.com"),
    ("http://evil.local.example.com/api/v1", "evil.local.example.com"),
]

MALFORMED = [
    "",
    "localhost:13305/api/v1",
    "ftp://localhost/api/v1",
    "http:///api/v1",
    "http://[::1/api/v1",
    "http://localhost:notaport/api/v1",
    "http://localhost:99999/api/v1",
]


@pytest.mark.parametrize(("url", "host"), ALLOWED)
def test_check_base_url_allows(url: str, host: str) -> None:
    assert check_base_url(url, allow_remote=False) == host
    assert is_local_host(host)


@pytest.mark.parametrize(("url", "host"), REFUSED)
def test_check_base_url_refuses(url: str, host: str) -> None:
    with pytest.raises(LemonadeHostError) as info:
        check_base_url(url, allow_remote=False)
    assert info.value.host == host
    message = str(info.value)
    assert repr(host) in message
    assert "--allow-remote" in message and "XGEN_LEMONADE_ALLOW_REMOTE" in message


@pytest.mark.parametrize(("url", "host"), REFUSED)
def test_check_base_url_allow_remote(url: str, host: str) -> None:
    assert check_base_url(url, allow_remote=True) == host


CONTROL_CHARS = [
    "http://evil.com\t@localhost:1/api/v1",
    "http://localhost:13305/api/v1\n",
    "http://local\rhost:13305/api/v1",
    "http://localhost:13305/api /v1",
    "http://localhost:13305/api/v1\x7f",
    " http://localhost:13305/api/v1",
]


@pytest.mark.parametrize("url", CONTROL_CHARS)
@pytest.mark.parametrize("allow_remote", [False, True])
def test_check_base_url_control_chars(url: str, allow_remote: bool) -> None:
    """#2: whitespace or a control character is refused, even with the opt-in."""
    with pytest.raises(LemonadeHostError, match="malformed"):
        check_base_url(url, allow_remote=allow_remote)


@pytest.mark.parametrize("url", MALFORMED)
@pytest.mark.parametrize("allow_remote", [False, True])
def test_check_base_url_malformed(url: str, allow_remote: bool) -> None:
    """Fail closed: a URL without a usable host is refused, even with the opt-in."""
    with pytest.raises(LemonadeHostError, match="malformed"):
        check_base_url(url, allow_remote=allow_remote)


def test_allow_remote_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    assert AppConfig(_env_file=None).lemonade_allow_remote is False
    monkeypatch.setenv("XGEN_LEMONADE_ALLOW_REMOTE", "1")
    assert AppConfig(_env_file=None).lemonade_allow_remote is True
