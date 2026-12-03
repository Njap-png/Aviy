from __future__ import annotations

import socket
from typing import cast

import pytest

from aviy.data_ingestion import url_service
from aviy.data_ingestion.url_service import (
    _PinnedHTTPConnection,
    _normalized_hosts,
    _resolve_url,
    _validate_url,
)


def test_requires_explicit_allowlisted_host():
    hosts = _normalized_hosts(["datasets.example.org"])
    with pytest.raises(ValueError, match="not allowlisted"):
        _validate_url("https://other.example.org/data.jsonl", hosts)


def test_rejects_non_http_schemes():
    hosts = _normalized_hosts(["datasets.example.org"])
    with pytest.raises(ValueError, match="Only HTTP and HTTPS"):
        _validate_url("file:///etc/passwd", hosts)


def test_rejects_url_credentials():
    hosts = _normalized_hosts(["datasets.example.org"])
    with pytest.raises(ValueError, match="must not contain credentials"):
        _validate_url("https://user:pass@datasets.example.org/data.jsonl", hosts)


def test_rejects_nonstandard_ports():
    hosts = _normalized_hosts(["datasets.example.org"])
    with pytest.raises(ValueError, match="standard HTTP/HTTPS ports"):
        _validate_url("https://datasets.example.org:8443/data.jsonl", hosts)


def test_rejects_private_ip_literal():
    hosts = _normalized_hosts(["127.0.0.1"])
    with pytest.raises(ValueError, match="non-public IP"):
        _validate_url("http://127.0.0.1/data.jsonl", hosts)


def test_rejects_invalid_or_empty_host_allowlist():
    with pytest.raises(ValueError, match="explicit"):
        _normalized_hosts([])
    with pytest.raises(ValueError):
        _normalized_hosts([""])


def test_ipv6_literal_is_supported_and_normalized():
    hosts = _normalized_hosts(["2606:4700:4700::1111"])
    scheme, hostname, port, addresses = _resolve_url(
        "https://[2606:4700:4700::1111]/records.jsonl",
        hosts,
    )
    assert scheme == "https"
    assert hostname == "2606:4700:4700::1111"
    assert port == 443
    assert addresses == ["2606:4700:4700::1111"]


def test_rejects_mixed_public_and_private_dns_answers(monkeypatch):
    def mixed_answers(host, port, type):
        return [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port)),
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", port)),
        ]

    monkeypatch.setattr(url_service.socket, "getaddrinfo", mixed_answers)
    with pytest.raises(ValueError, match="non-public IP"):
        _resolve_url(
            "https://datasets.example.org/records.jsonl",
            {"datasets.example.org"},
        )


def test_dns_answers_are_sorted_and_returned_for_connection_pinning(monkeypatch):
    def answers(host, port, type):
        return [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.35", port)),
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port)),
        ]

    monkeypatch.setattr(url_service.socket, "getaddrinfo", answers)
    _, _, _, addresses = _resolve_url(
        "https://datasets.example.org/records.jsonl",
        {"datasets.example.org"},
    )
    assert addresses == ["93.184.216.34", "93.184.216.35"]


def test_http_connection_uses_pinned_ip_without_resolving_hostname(monkeypatch):
    captured = {}

    class FakeSocket:
        pass

    def fake_create_connection(address, timeout, source_address):
        captured["address"] = address
        captured["timeout"] = timeout
        return FakeSocket()

    monkeypatch.setattr(
        url_service.socket,
        "create_connection",
        fake_create_connection,
    )
    connection = _PinnedHTTPConnection(
        "datasets.example.org",
        80,
        "93.184.216.34",
        12,
    )
    connection.connect()
    assert captured == {
        "address": ("93.184.216.34", 80),
        "timeout": 12,
        "source_address": None,
    }
    connection.close()


def test_rejects_non_global_ipv6_literal():
    hosts = _normalized_hosts(["::1"])
    with pytest.raises(ValueError, match="non-public IP"):
        _resolve_url("https://[::1]/records.jsonl", hosts)
