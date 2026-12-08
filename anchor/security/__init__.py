"""Anchor security package: authentication, ACLs, PII, injection guard, SSRF, headers, audit."""

from anchor.security.acl import (
    compile_sqlite_acl_where,
    compile_sqlite_metadata_where,
    is_principal_authorized,
    matches_metadata_filter,
)
from anchor.security.audit import InMemoryAuditLogger, SQLiteAuditLogger
from anchor.security.auth import AuthManager, verify_admin_key
from anchor.security.compliance import (
    ComplianceFinding,
    ComplianceReport,
    evaluate_compliance,
    format_compliance_report,
)
from anchor.security.headers import SecurityHeadersMiddleware
from anchor.security.injection import sanitize_document_content, scan_prompt_injection
from anchor.security.pii import detect_pii, redact_pii
from anchor.security.ssrf import validate_outbound_url

__all__ = [
    "AuthManager",
    "ComplianceFinding",
    "ComplianceReport",
    "InMemoryAuditLogger",
    "SQLiteAuditLogger",
    "SecurityHeadersMiddleware",
    "compile_sqlite_acl_where",
    "compile_sqlite_metadata_where",
    "detect_pii",
    "evaluate_compliance",
    "format_compliance_report",
    "is_principal_authorized",
    "matches_metadata_filter",
    "redact_pii",
    "sanitize_document_content",
    "scan_prompt_injection",
    "validate_outbound_url",
    "verify_admin_key",
]
