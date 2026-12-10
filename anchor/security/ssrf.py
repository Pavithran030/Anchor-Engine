"""SSRF protection for outbound web connectors and webhook fetches."""

from __future__ import annotations

import ipaddress
import socket
from dataclasses import dataclass
from urllib.parse import urlparse, urlunparse

import httpx

from anchor.core.errors import SSRFBlockedError

_BLOCKED_HOSTNAMES = {"localhost", "localhost.localdomain", "metadata.google.internal"}


def _is_forbidden_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(ip_obj, ipaddress.IPv6Address):
        mapped = ip_obj.ipv4_mapped or ip_obj.sixtofour
        if mapped is not None and _is_forbidden_ip(mapped):
            return True
    return (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
        or not ip_obj.is_global
    )


def _resolve_public_ips(hostname: str, port: int) -> list[str]:
    try:
        infos = socket.getaddrinfo(hostname, port, proto=socket.IPPROTO_TCP)
    except socket.gaierror as exc:
        raise SSRFBlockedError(f"Failed DNS resolution for {hostname}: {exc}") from exc
    addrs: list[str] = []
    for info in infos:
        addr_str = str(info[4][0]).split("%")[0]
        try:
            ip_resolved = ipaddress.ip_address(addr_str)
        except ValueError:
            continue
        if _is_forbidden_ip(ip_resolved):
            raise SSRFBlockedError(f"Blocked resolved IP {addr_str} for host {hostname}")
        if addr_str not in addrs:
            addrs.append(addr_str)
    if not addrs:
        raise SSRFBlockedError(f"No usable public address for host {hostname}")
    return addrs


def validate_outbound_url(
    url: str,
    *,
    allowed_domains: list[str] | None = None,
    allow_http: bool = False,
    resolve_dns: bool = True,
) -> str:
    """Validate that an outbound URL targets a safe public host without SSRF vectors."""
    parsed = urlparse(url.strip())
    allowed_schemes = {"https", "http"} if allow_http else {"https"}
    if parsed.scheme.lower() not in allowed_schemes:
        raise SSRFBlockedError(f"Blocked URL scheme: {parsed.scheme!r}")

    hostname = (parsed.hostname or "").strip().lower()
    if not hostname:
        raise SSRFBlockedError("URL missing hostname")

    if hostname in _BLOCKED_HOSTNAMES or hostname.endswith((".local", ".internal", ".localhost")):
        raise SSRFBlockedError(f"Blocked internal hostname: {hostname}")

    if allowed_domains:
        normalized_allow = {d.lower().lstrip(".") for d in allowed_domains}
        if not any(hostname == d or hostname.endswith(f".{d}") for d in normalized_allow):
            raise SSRFBlockedError(f"Hostname {hostname!r} not in allowed_domains")

    # Literal IP check
    try:
        ip_literal = ipaddress.ip_address(hostname)
    except ValueError:
        ip_literal = None

    if ip_literal is not None:
        if _is_forbidden_ip(ip_literal):
            raise SSRFBlockedError(f"Blocked literal IP address: {hostname}")
        return url

    if resolve_dns:
        _resolve_public_ips(hostname, parsed.port or (443 if parsed.scheme == "https" else 80))

    return url


@dataclass(frozen=True)
class PinnedTarget:
    """A validated outbound URL plus the public IP it must be fetched from (rebinding-safe)."""

    url: str
    hostname: str
    pinned_ip: str | None


def resolve_pinned_target(
    url: str,
    *,
    allowed_domains: list[str] | None = None,
    allow_http: bool = False,
    resolve_dns: bool = True,
) -> PinnedTarget:
    """Validate ``url`` and pin it to one resolved public IP to defeat DNS rebinding."""
    safe_url = validate_outbound_url(
        url, allowed_domains=allowed_domains, allow_http=allow_http, resolve_dns=False
    )
    parsed = urlparse(safe_url)
    hostname = (parsed.hostname or "").lower()
    try:
        ipaddress.ip_address(hostname)
        return PinnedTarget(url=safe_url, hostname=hostname, pinned_ip=hostname)
    except ValueError:
        pass
    if not resolve_dns:
        return PinnedTarget(url=safe_url, hostname=hostname, pinned_ip=None)
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    return PinnedTarget(url=safe_url, hostname=hostname, pinned_ip=_resolve_public_ips(hostname, port)[0])


async def fetch_pinned(
    client: httpx.AsyncClient,
    target: PinnedTarget,
    *,
    max_bytes: int,
) -> httpx.Response:
    """GET a pinned target without following redirects, streaming with a hard byte cap.

    The TCP connection goes to the pre-validated IP while TLS SNI/certificate verification and the
    Host header keep using the original hostname.
    """
    parsed = urlparse(target.url)
    request_url = target.url
    headers: dict[str, str] = {}
    extensions: dict[str, object] = {}
    if target.pinned_ip is not None and target.pinned_ip != target.hostname:
        ip_host = f"[{target.pinned_ip}]" if ":" in target.pinned_ip else target.pinned_ip
        netloc = ip_host if parsed.port is None else f"{ip_host}:{parsed.port}"
        request_url = urlunparse(parsed._replace(netloc=netloc))
        headers["Host"] = parsed.netloc
        extensions["sni_hostname"] = target.hostname

    request = client.build_request("GET", request_url, headers=headers, extensions=extensions)
    response = await client.send(request, stream=True, follow_redirects=False)
    try:
        declared = response.headers.get("content-length")
        if declared is not None and declared.isdigit() and int(declared) > max_bytes:
            raise SSRFBlockedError(f"Response from {target.hostname} exceeds {max_bytes} bytes")
        body = bytearray()
        async for part in response.aiter_bytes():
            body.extend(part)
            if len(body) > max_bytes:
                raise SSRFBlockedError(f"Response from {target.hostname} exceeds {max_bytes} bytes")
    finally:
        await response.aclose()
    return httpx.Response(
        status_code=response.status_code,
        headers={k: v for k, v in response.headers.items() if k.lower() not in {"content-encoding", "content-length"}},
        content=bytes(body),
        request=httpx.Request("GET", target.url),
    )
