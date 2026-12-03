from __future__ import annotations

import json
import socket
import ssl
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
        def close(self):
            return None

    def fake_create_connection(address, timeout, source_address):
        captured["address"] = address
        captured["timeout"] = timeout
        captured["source_address"] = source_address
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


METADATA = {
    "source_id": "synthetic_url_test",
    "source_name": "Synthetic URL test",
    "source_uri": "https://datasets.example.org/records.jsonl",
    "revision": "test-v1",
    "license_id": "CC0-1.0",
    "license_evidence_uri": "https://datasets.example.org/license",
    "terms_uri": "https://datasets.example.org/terms",
    "attribution_text": "Synthetic test material.",
    "rights_scope": "dataset_and_contents",
    "underlying_rights_status": "covered",
    "language": "en",
    "script": "Latn",
}

PASSAGE = (
    "Synthetic educational material for verifying atomic Aviy URL retrieval "
    "provenance publication without granting training approval."
)


def test_retrieval_provenance_exists_before_completion_report(
    tmp_path,
    monkeypatch,
):
    from aviy.data_ingestion import service

    monkeypatch.setattr(
        url_service,
        "_resolve_url",
        lambda url, hosts: ("https", "datasets.example.org", 443, ["93.184.216.34"]),
    )
    monkeypatch.setattr(
        url_service,
        "_download",
        lambda url, allowed_hosts, timeout: (
            (json.dumps({"text": PASSAGE}) + "\\n").encode(),
            url,
            "application/x-ndjson",
        ),
    )
    monkeypatch.setattr(
        service,
        "run_batch",
        lambda *args, **kwargs: {"status": "COMPLETED"},
    )

    original_atomic_json = service._atomic_json
    publication_checks = []

    def checked_atomic_json(path, value):
        if path.name == "ingestion_report.json":
            provenance = path.parent / "url_retrieval_provenance.json"
            publication_checks.append(provenance.is_file())
        original_atomic_json(path, value)

    monkeypatch.setattr(service, "_atomic_json", checked_atomic_json)

    result = url_service.download_and_intake(
        "https://datasets.example.org/records.jsonl",
        METADATA,
        allowed_hosts=["datasets.example.org"],
        storage_root=tmp_path / "storage",
    )

    run_dir = tmp_path / "storage" / "runs" / result["ingestion"]["ingestion_id"]
    provenance_path = run_dir / "url_retrieval_provenance.json"
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))

    assert publication_checks == [True]
    assert provenance["public_domain_status"] == "UNVERIFIED"
    assert provenance["legal_rights_independently_verified"] is False
    assert provenance["pretraining_authorized"] is False
    assert provenance["tokenizer_training_authorized"] is False
    assert provenance["training_started"] is False
    assert result["ingestion"]["records_approved_for_training"] is False


def test_duplicate_intake_adds_missing_retrieval_provenance(
    tmp_path,
    monkeypatch,
):
    from aviy.data_ingestion import service
    from aviy.data_ingestion.service import intake_bytes

    monkeypatch.setattr(
        service,
        "run_batch",
        lambda *args, **kwargs: {"status": "COMPLETED"},
    )
    monkeypatch.setattr(
        url_service,
        "_download",
        lambda url, allowed_hosts, timeout: (
            (json.dumps({"text": PASSAGE}) + "\\n").encode(),
            url,
            "application/x-ndjson",
        ),
    )

    first = intake_bytes(
        "records.jsonl",
        (json.dumps({"text": PASSAGE}) + "\\n").encode(),
        METADATA,
        storage_root=tmp_path / "storage",
    )
    result = url_service.download_and_intake(
        "https://datasets.example.org/records.jsonl",
        METADATA,
        allowed_hosts=["datasets.example.org"],
        storage_root=tmp_path / "storage",
    )

    sidecar = (
        tmp_path
        / "storage"
        / "runs"
        / first["ingestion_id"]
        / "url_retrieval_provenance.json"
    )
    assert result["ingestion"]["duplicate_submission"] is True
    assert sidecar.is_file()


def test_https_connection_pins_ip_and_keeps_hostname_for_tls(monkeypatch):
    captured = {}

    class FakeSocket:
        def close(self):
            return None

    class FakeContext:
        def wrap_socket(self, raw_socket, *, server_hostname):
            captured["server_hostname"] = server_hostname
            return FakeSocket()

    monkeypatch.setattr(
        url_service.socket,
        "create_connection",
        lambda address, timeout, source_address: captured.update(
            {"address": address}
        ) or FakeSocket(),
    )
    connection = url_service._PinnedHTTPSConnection(
        "datasets.example.org",
        443,
        "93.184.216.34",
        10,
        cast(ssl.SSLContext, FakeContext()),
    )
    connection.connect()
    assert captured["address"] == ("93.184.216.34", 443)
    assert captured["server_hostname"] == "datasets.example.org"
    connection.close()
