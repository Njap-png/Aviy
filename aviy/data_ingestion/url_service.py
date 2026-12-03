from __future__ import annotations

import hashlib
import http.client
import ipaddress
import socket
import ssl
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urljoin, urlsplit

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


def _normalized_hosts(hosts: list[str]) -> set[str]:
    if not hosts:
        raise ValueError("At least one explicit --allowed-host is required.")
    normalized: set[str] = set()
    for host in hosts:
        value = host.strip().rstrip(".")
        if not value:
            raise ValueError(f"Invalid allowed hostname: {host!r}")
        try:
            candidate = ipaddress.ip_address(value).compressed.lower()
        except ValueError:
            if "/" in value or ":" in value or "@" in value:
                raise ValueError(f"Invalid allowed hostname: {host!r}")
            candidate = value.encode("idna").decode("ascii").lower()
        normalized.add(candidate)
    return normalized


def _resolve_url(
    url: str,
    allowed_hosts: set[str],
) -> tuple[str, str, int, list[str]]:
    try:
        parsed = urlsplit(url)
        hostname = parsed.hostname
        port = parsed.port
    except ValueError as exc:
        raise ValueError(f"Invalid dataset URL: {exc}") from exc

    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"}:
        raise ValueError("Only HTTP and HTTPS dataset URLs are supported.")
    if not hostname or parsed.username is not None or parsed.password is not None:
        raise ValueError("URL must have a hostname and must not contain credentials.")
    if parsed.fragment:
        raise ValueError("URL fragments are not permitted.")

    try:
        normalized_host = ipaddress.ip_address(hostname).compressed.lower()
    except ValueError:
        normalized_host = hostname.rstrip(".").encode("idna").decode("ascii").lower()

    if normalized_host not in allowed_hosts:
        raise ValueError(f"Hostname is not allowlisted: {normalized_host}")
    if port is not None and port not in {80, 443}:
        raise ValueError("Only standard HTTP/HTTPS ports 80 and 443 are permitted.")

    effective_port = port or (443 if scheme == "https" else 80)
    try:
        literal = ipaddress.ip_address(normalized_host)
    except ValueError:
        literal = None

    if literal is not None:
        addresses = [literal.compressed]
    else:
        try:
            answers = socket.getaddrinfo(
                normalized_host,
                effective_port,
                type=socket.SOCK_STREAM,
            )
        except OSError as exc:
            raise ValueError(f"Could not resolve dataset host: {exc}") from exc
        resolved_addresses: set[str] = set()
        for answer in answers:
            sockaddr = answer[4]
            if (
                not isinstance(sockaddr, tuple)
                or not sockaddr
                or not isinstance(sockaddr[0], str)
            ):
                raise ValueError("DNS resolver returned an invalid address.")
            resolved_addresses.add(sockaddr[0].split("%", 1)[0])
        addresses = sorted(resolved_addresses)

    if not addresses:
        raise ValueError("Dataset hostname did not resolve to an address.")

    # Fail closed if even one DNS answer is non-public. The returned addresses
    # are the exact addresses used by the connection; no second DNS lookup occurs.
    for address in addresses:
        if not ipaddress.ip_address(address).is_global:
            raise ValueError(
                "Dataset hostname resolves to a non-public IP address."
            )

    return scheme, normalized_host, effective_port, addresses


def _validate_url(url: str, allowed_hosts: set[str]) -> str:
    _resolve_url(url, allowed_hosts)
    return url


class _PinnedHTTPConnection(http.client.HTTPConnection):
    """HTTP connection that connects to a previously validated numeric IP."""

    def __init__(
        self,
        host: str,
        port: int,
        pinned_ip: str,
        timeout: int,
    ) -> None:
        super().__init__(host, port=port, timeout=timeout)
        self._pinned_ip = pinned_ip

    def connect(self) -> None:
        self.sock = socket.create_connection(
            (self._pinned_ip, self.port),
            self.timeout,
            None,
        )


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    """HTTPS connection pinned to an IP while verifying the original hostname."""

    def __init__(
        self,
        host: str,
        port: int,
        pinned_ip: str,
        timeout: int,
        context: ssl.SSLContext,
    ) -> None:
        super().__init__(host, port=port, timeout=timeout, context=context)
        self._pinned_ip = pinned_ip
        self._ssl_context = context
        self._tls_server_name = host.strip("[]")

    def connect(self) -> None:
        raw_socket = socket.create_connection(
            (self._pinned_ip, self.port),
            self.timeout,
            None,
        )
        try:
            self.sock = self._ssl_context.wrap_socket(
                raw_socket,
                server_hostname=self._tls_server_name,
            )
        except BaseException:
            raw_socket.close()
            raise


def _download(
    url: str,
    allowed_hosts: set[str],
    timeout: int,
) -> tuple[bytes, str, str]:
    context = ssl.create_default_context()
    current_url = url

    for redirect_number in range(MAX_REDIRECTS + 1):
        scheme, hostname, port, addresses = _resolve_url(
            current_url,
            allowed_hosts,
        )
        parsed = urlsplit(current_url)
        target = parsed.path or "/"
        if parsed.query:
            target = f"{target}?{parsed.query}"

        pinned_ip = addresses[0]
        connection_host = f"[{hostname}]" if ":" in hostname else hostname
        if scheme == "https":
            connection: http.client.HTTPConnection = _PinnedHTTPSConnection(
                connection_host,
                port,
                pinned_ip,
                timeout,
                context,
            )
        else:
            connection = _PinnedHTTPConnection(
                connection_host,
                port,
                pinned_ip,
                timeout,
            )

        try:
            connection.request(
                "GET",
                target,
                headers={
                    "User-Agent": "Aviy-Dataset-Ingestion/1.0",
                    "Accept": (
                        "application/json, application/x-ndjson, text/plain, "
                        "text/csv, application/octet-stream"
                    ),
                    "Accept-Encoding": "identity",
                },
            )
            response = connection.getresponse()

            if response.status in {301, 302, 303, 307, 308}:
                location = response.getheader("Location")
                if not location:
                    raise ValueError("Redirect response did not include Location.")
                if redirect_number >= MAX_REDIRECTS:
                    raise ValueError("Dataset URL exceeded the redirect limit.")
                current_url = urljoin(current_url, location)
                continue

            if response.status < 200 or response.status >= 300:
                raise ValueError(
                    f"Dataset server returned HTTP {response.status}."
                )

            content_type_header = response.getheader("Content-Type", "")
            content_type = content_type_header.split(";", 1)[0].strip().lower()
            if content_type not in ALLOWED_CONTENT_TYPES:
                raise ValueError(
                    f"Unsupported dataset Content-Type: {content_type}"
                )

            declared_length = response.getheader("Content-Length")
            if declared_length is not None:
                try:
                    length = int(declared_length)
                except ValueError as exc:
                    raise ValueError("Invalid Content-Length header.") from exc
                if length < 0:
                    raise ValueError("Invalid Content-Length header.")
                if length > MAX_DOWNLOAD_BYTES:
                    raise ValueError("Dataset exceeds the 50 MiB download limit.")

            chunks: list[bytes] = []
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
            return b"".join(chunks), current_url, content_type

        except (OSError, http.client.HTTPException, ssl.SSLError, TimeoutError) as exc:
            raise ValueError(f"Dataset download failed: {exc}") from exc
        finally:
            connection.close()

    raise ValueError("Dataset URL redirect processing failed.")


def download_and_intake(
    url: str,
    metadata: dict,
    *,
    allowed_hosts: list[str],
    storage_root: str | Path = Path("data/ingestion"),
    timeout: int = 30,
) -> dict:
    """Download an allowlisted dataset without granting any training approval.

    This function does not establish public-domain status, approve records,
    authorize tokenizer training, or authorize model pretraining.
    """
    if not isinstance(metadata, dict):
        raise TypeError("Source metadata must be a JSON object.")
    if (
        not isinstance(timeout, int)
        or isinstance(timeout, bool)
        or not 1 <= timeout <= 120
    ):
        raise ValueError("timeout must be between 1 and 120 seconds.")

    hosts = _normalized_hosts(allowed_hosts)
    if metadata.get("source_uri") != url:
        raise ValueError(
            "Metadata source_uri must exactly match the supplied dataset URL."
        )

    filename = Path(urlsplit(url).path).name
    suffix = Path(filename).suffix.lower()
    if not filename or suffix not in SUPPORTED_SUFFIXES:
        raise ValueError(
            "Dataset URL must end in .jsonl, .json, .csv, or .txt."
        )

    content, final_url, content_type = _download(url, hosts, timeout)
    digest = hashlib.sha256(content).hexdigest()
    retrieved_at = datetime.now(UTC).isoformat()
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

    storage = Path(storage_root).expanduser().resolve()
    ingestion = intake_bytes(
        filename,
        content,
        metadata,
        storage_root=storage,
        file_format=suffix.lstrip("."),
        retrieval_provenance=provenance,
    )

    run_dir = storage / "runs" / ingestion["ingestion_id"]
    sidecar = run_dir / "url_retrieval_provenance.json"
    if not sidecar.is_file():
        raise RuntimeError("Ingestion completed without retrieval provenance.")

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
