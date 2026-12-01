from __future__ import annotations

import ipaddress

import pytest

from aviy.data_ingestion.url_service import (
    _normalized_hosts,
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
