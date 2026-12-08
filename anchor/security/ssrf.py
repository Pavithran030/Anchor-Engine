"""SSRF protection for outbound web connectors and webhook fetches."""

from __future__ import annotations

import ipaddress
import socket
from urllib.parse import urlparse

from anchor.core.errors import SSRFBlockedError

_BLOCKED_HOSTNAMES = {"localhost", "localhost.localdomain", "metadata.google.internal"}


def _is_forbidden_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    return (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
    )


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
        try:
            infos = socket.getaddrinfo(hostname, parsed.port or (443 if parsed.scheme == "https" else 80))
        except socket.gaierror as exc:
            raise SSRFBlockedError(f"Failed DNS resolution for {hostname}: {exc}") from exc
        for info in infos:
            addr_str = info[4][0]
            try:
                ip_resolved = ipaddress.ip_address(addr_str.split("%")[0])
            except ValueError:
                continue
            if _is_forbidden_ip(ip_resolved):
                raise SSRFBlockedError(f"Blocked resolved IP {addr_str} for host {hostname}")

    return url
