from __future__ import annotations

import hashlib
import ipaddress
import json
import socket
import ssl
from datetime import UTC, datetime
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin, urlsplit
from urllib.request import (
    HTTPRedirectHandler,
    HTTPSHandler,
    ProxyHandler,
    Request,
    build_opener,
)

from aviy.data_ingestion.service import intake_bytes

MAX_DOWNLOAD_BYTES = 50 * 1024 * 1024
CHUNK_SIZE = 64 * 1024
MAX_REDIRECTS = 5
SUPPORTED_SUFFIXES = {".jsonl", ".json", ".csv", ".txt"}
ALLOWED_CONTENT_TYPES = {
    "application/octet-stream",
    "application/json",
    "application/x-ndjson",
    "application/ndjson",
    "text/plain",
    "text/csv",
    "application/csv",
}


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _normalized_hosts(hosts: list[str]) -> set[str]:
    if not hosts:
        raise ValueError("At least one explicit --allowed-host is required.")
    normalized = set()
    for host in hosts:
        candidate = host.strip().rstrip(".").encode("idna").decode("ascii").lower()
        if not candidate or "/" in candidate or ":" in candidate:
            raise ValueError(f"Invalid allowed hostname: {host!r}")
        normalized.add(candidate)
    return normalized


def _validate_url(url: str, allowed_hosts: set[str]) -> str:
    try:
        parsed = urlsplit(url)
        hostname = parsed.hostname
        port = parsed.port
    except ValueError as exc:
        raise ValueError(f"Invalid dataset URL: {exc}") from exc

    if parsed.scheme.lower() not in {"http", "https"}:
        raise ValueError("Only HTTP and HTTPS dataset URLs are supported.")
    if not hostname or parsed.username is not None or parsed.password is not None:
        raise ValueError("URL must have a hostname and must not contain credentials.")
    if parsed.fragment:
        raise ValueError("URL fragments are not permitted.")
    hostname = hostname.rstrip(".").encode("idna").decode("ascii").lower()
    if hostname not in allowed_hosts:
        raise ValueError(f"Hostname is not allowlisted: {hostname}")
    if port is not None and port not in {80, 443}:
        raise ValueError("Only standard HTTP/HTTPS ports 80 and 443 are permitted.")

    # Reject private, loopback, link-local, reserved, multicast and other
    # non-global destinations, including literal IP addresses.
    try:
        literal = ipaddress.ip_address(hostname)
    except ValueError:
        literal = None
    if literal is not None:
        if not literal.is_global:
            raise ValueError("Dataset URL resolves to a non-public IP address.")
    else:
        try:
            addresses = {
                item[4][0]
                for item in socket.getaddrinfo(
                    hostname, port or (443 if parsed.scheme == "https" else 80),
                    type=socket.SOCK_STREAM,
                )
            }
        except OSError as exc:
            raise ValueError(f"Could not resolve dataset host: {exc}") from exc
        if not addresses:
            raise ValueError("Dataset hostname did not resolve to an address.")
        for address in addresses:
            if not ipaddress.ip_address(address).is_global:
                raise ValueError(
                    "Dataset hostname resolves to a non-public IP address."
                )
    return url


def _download(url: str, allowed_hosts: set[str], timeout: int) -> tuple[bytes, str, str]:
    context = ssl.create_default_context()
    opener = build_opener(
        ProxyHandler({}),
        _NoRedirect(),
        HTTPSHandler(context=context),
    )
    current_url = url

    for redirect_number in range(MAX_REDIRECTS + 1):
        _validate_url(current_url, allowed_hosts)
        request = Request(
            current_url,
            headers={
                "User-Agent": "Aviy-Dataset-Ingestion/1.0",
                "Accept": (
                    "application/json, application/x-ndjson, text/plain, "
                    "text/csv, application/octet-stream"
                ),
            },
            method="GET",
        )
        try:
            response = opener.open(request, timeout=timeout)
        except HTTPError as exc:
            if exc.code in {301, 302, 303, 307, 308}:
                location = exc.headers.get("Location")
                exc.close()
                if not location:
                    raise ValueError("Redirect response did not include Location.")
                if redirect_number >= MAX_REDIRECTS:
                    raise ValueError("Dataset URL exceeded the redirect limit.")
                current_url = urljoin(current_url, location)
                continue
            raise ValueError(f"Dataset server returned HTTP {exc.code}.") from exc
        except (URLError, OSError, TimeoutError) as exc:
            raise ValueError(f"Dataset download failed: {exc}") from exc

        with response:
            final_url = response.geturl()
            _validate_url(final_url, allowed_hosts)
            content_type = (
                response.headers.get_content_type().strip().lower()
            )
            if content_type not in ALLOWED_CONTENT_TYPES:
                raise ValueError(
                    f"Unsupported dataset Content-Type: {content_type}"
                )
            declared_length = response.headers.get("Content-Length")
            if declared_length:
                try:
                    if int(declared_length) > MAX_DOWNLOAD_BYTES:
                        raise ValueError("Dataset exceeds the 50 MiB download limit.")
                except ValueError as exc:
                    if "50 MiB" in str(exc):
                        raise
                    raise ValueError("Invalid Content-Length header.") from exc

            chunks = []
            total = 0
            while True:
                chunk = response.read(min(CHUNK_SIZE, MAX_DOWNLOAD_BYTES + 1 - total))
                if not chunk:
                    break
                total += len(chunk)
                if total > MAX_DOWNLOAD_BYTES:
                    raise ValueError("Dataset exceeds the 50 MiB download limit.")
                chunks.append(chunk)
            if total == 0:
                raise ValueError("Downloaded dataset is empty.")
            return b"".join(chunks), final_url, content_type

    raise ValueError("Dataset URL redirect processing failed.")


def download_and_intake(
    url: str,
    metadata: dict,
    *,
    allowed_hosts: list[str],
    storage_root: str | Path = Path("data/ingestion"),
    timeout: int = 30,
) -> dict:
    """Download an allowlisted dataset and submit bytes to existing ingestion.

    This function does not establish public-domain status, approve records,
    authorize tokenizer training, or authorize model pretraining.
    """
    if not isinstance(metadata, dict):
        raise TypeError("Source metadata must be a JSON object.")
    if not isinstance(timeout, int) or isinstance(timeout, bool) or not 1 <= timeout <= 120:
        raise ValueError("timeout must be between 1 and 120 seconds.")

    hosts = _normalized_hosts(allowed_hosts)
    _validate_url(url, hosts)

    declared_source_uri = metadata.get("source_uri")
    if declared_source_uri != url:
        raise ValueError(
            "Metadata source_uri must exactly match the supplied dataset URL."
        )

    parsed_path = urlsplit(url).path
    filename = Path(parsed_path).name
    suffix = Path(filename).suffix.lower()
    if not filename or suffix not in SUPPORTED_SUFFIXES:
        raise ValueError(
            "Dataset URL must end in .jsonl, .json, .csv, or .txt."
        )

    content, final_url, content_type = _download(url, hosts, timeout)
    digest = hashlib.sha256(content).hexdigest()
    retrieved_at = datetime.now(UTC).isoformat()

    ingestion = intake_bytes(
        filename,
        content,
        metadata,
        storage_root=Path(storage_root),
        file_format=suffix.lstrip("."),
    )

    run_dir = Path(storage_root) / "runs" / ingestion["ingestion_id"]
    provenance = {
        "schema_version": "1.0",
        "original_url": url,
        "final_url": final_url,
        "allowed_hosts": sorted(hosts),
        "retrieved_at": retrieved_at,
        "content_type": content_type,
        "bytes": len(content),
        "sha256": digest,
        "legal_rights_independently_verified": False,
        "public_domain_status": "UNVERIFIED",
        "records_approved_for_training": False,
        "tokenizer_training_authorized": False,
        "pretraining_authorized": False,
        "training_started": False,
    }
    sidecar = run_dir / "url_retrieval_provenance.json"
    sidecar.write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    return {
        "status": "URL_DOWNLOADED_AND_INGESTED",
        "ingestion": ingestion,
        "retrieval_provenance": str(sidecar),
        "retrieval": provenance,
        "next_gate": (
            "Human rights review and explicit public-domain evidence are still "
            "required. Ingestion is not training approval."
        ),
    }
