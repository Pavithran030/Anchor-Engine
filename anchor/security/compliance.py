"""Automated legal, privacy, security, and responsible-AI compliance preflight checks."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field

from anchor.core.config import PipelineConfig
from anchor.core.interfaces import LLMProvider

if TYPE_CHECKING:
    from anchor.security.auth import AuthManager


class ComplianceFinding(BaseModel):
    """Single legal, privacy, security, or ethical compliance assessment finding."""

    code: str
    category: Literal["legal", "privacy", "security", "ethics", "transparency"]
    severity: Literal["pass", "warn", "fail"]
    message: str
    remediation: str = ""


class ComplianceReport(BaseModel):
    """Aggregated compliance report produced by evaluate_compliance()."""

    passed: bool
    strict_passed: bool
    findings: list[ComplianceFinding] = Field(default_factory=list)

    def summary(self) -> dict[str, int]:
        counts = {"pass": 0, "warn": 0, "fail": 0}
        for finding in self.findings:
            counts[finding.severity] += 1
        return counts


def evaluate_compliance(
    config: PipelineConfig,
    *,
    host: str = "127.0.0.1",
    allow_anonymous: bool = False,
    auth_manager: AuthManager | None = None,
    providers: list[LLMProvider] | None = None,
) -> ComplianceReport:
    """Evaluate legal, privacy, security, and ethical configuration posture."""
    findings: list[ComplianceFinding] = []

    # 1. License hygiene check (default permissive pypdf vs opt-in AGPL pymupdf)
    if config.ingestion.pdf.engine == "pypdf":
        findings.append(
            ComplianceFinding(
                code="LEGAL_PDF_ENGINE",
                category="legal",
                severity="pass",
                message="PDF parser uses permissive BSD-3-Clause 'pypdf' engine.",
            )
        )
    else:
        findings.append(
            ComplianceFinding(
                code="LEGAL_PDF_ENGINE",
                category="legal",
                severity="warn",
                message=f"PDF engine '{config.ingestion.pdf.engine}' may invoke optional PyMuPDF (AGPL-3.0 / commercial license).",
                remediation="Use pdf.engine='pypdf' for purely permissive Apache-2.0 compatibility unless licensed for AGPL/Artifex.",
            )
        )

    # 2. Privacy: PII protection gate
    pii_mode = config.ingestion.pii_mode
    if pii_mode in {"redact", "block"}:
        findings.append(
            ComplianceFinding(
                code="PRIVACY_PII_GATE",
                category="privacy",
                severity="pass",
                message=f"Ingestion PII gate active in '{pii_mode}' mode.",
            )
        )
    elif pii_mode == "detect":
        findings.append(
            ComplianceFinding(
                code="PRIVACY_PII_GATE",
                category="privacy",
                severity="warn",
                message="Ingestion PII mode is 'detect' (logs warnings without redacting raw PII before storage).",
                remediation="Set ingestion.pii_mode='redact' or 'block' before ingesting personal data.",
            )
        )
    else:
        findings.append(
            ComplianceFinding(
                code="PRIVACY_PII_GATE",
                category="privacy",
                severity="fail",
                message="Ingestion PII detection is turned 'off'.",
                remediation="Enable ingestion.pii_mode='redact' or 'detect'.",
            )
        )

    # 3. Security: Mandatory ACL enforcement
    if config.security.acl == "required":
        findings.append(
            ComplianceFinding(
                code="SECURITY_ACL_ENFORCEMENT",
                category="security",
                severity="pass",
                message="ACL-in-query enforcement is set to 'required'.",
            )
        )
    else:
        findings.append(
            ComplianceFinding(
                code="SECURITY_ACL_ENFORCEMENT",
                category="security",
                severity="fail",
                message="security.acl is 'optional', disabling mandatory ACL query filtering.",
                remediation="Set security.acl='required' for multi-user or multi-tenant deployments.",
            )
        )

    # 4. Security: Untrusted context injection defense + source shielding
    if config.ingestion.injection_mode != "off" and config.security.shield_sources:
        findings.append(
            ComplianceFinding(
                code="SECURITY_INJECTION_GUARD",
                category="security",
                severity="pass",
                message="Prompt-injection scanning and source shielding are both enabled.",
            )
        )
    elif config.ingestion.injection_mode == "off" and not config.security.shield_sources:
        findings.append(
            ComplianceFinding(
                code="SECURITY_INJECTION_GUARD",
                category="security",
                severity="fail",
                message="Both ingestion prompt-injection scanning and prompt source shielding are disabled.",
                remediation="Enable ingestion.injection_mode='sanitize' and security.shield_sources=true.",
            )
        )
    else:
        findings.append(
            ComplianceFinding(
                code="SECURITY_INJECTION_GUARD",
                category="security",
                severity="warn",
                message="Indirect prompt-injection defense is partially disabled (injection_mode or shield_sources).",
                remediation="Enable both ingestion.injection_mode='sanitize' and security.shield_sources=true.",
            )
        )

    # 5. Privacy & Governance: Provider data egress policy
    if config.security.acl == "required" and "public-free-tier" in config.security.allowed_provider_policies:
        findings.append(
            ComplianceFinding(
                code="PRIVACY_PROVIDER_POLICY",
                category="privacy",
                severity="fail",
                message="allowed_provider_policies permits 'public-free-tier' on an ACL-enforced workspace.",
                remediation="Restrict security.allowed_provider_policies to ['local', 'trusted-cloud'] for private data.",
            )
        )
    else:
        findings.append(
            ComplianceFinding(
                code="PRIVACY_PROVIDER_POLICY",
                category="privacy",
                severity="pass",
                message=f"Provider data egress restricted to {list(config.security.allowed_provider_policies)}.",
            )
        )

    # 6. Ethics & Transparency: Grounded citation verification & honest abstention
    if config.generation.verify.mode == "strict":
        findings.append(
            ComplianceFinding(
                code="ETHICS_CLAIM_VERIFICATION",
                category="ethics",
                severity="pass",
                message=f"Strict claim-citation verification active (on_unsupported='{config.generation.verify.on_unsupported}').",
            )
        )
    else:
        findings.append(
            ComplianceFinding(
                code="ETHICS_CLAIM_VERIFICATION",
                category="ethics",
                severity="warn",
                message=f"Claim verification mode is '{config.generation.verify.mode}'; unverified LLM claims may be returned.",
                remediation="Set generation.verify.mode='strict' with on_unsupported='abstain' or 'regenerate'.",
            )
        )

    # 7. Security: Network exposure, CORS, and authentication posture
    is_local_bind = host in {"127.0.0.1", "localhost", "::1"}
    has_auth = bool(auth_manager and auth_manager.has_configured_keys())
    anonymous_effective = bool(allow_anonymous) and not has_auth
    has_wildcard_cors = "*" in config.security.cors_origins
    if has_wildcard_cors:
        findings.append(
            ComplianceFinding(
                code="SECURITY_NETWORK_AUTH",
                category="security",
                severity="fail",
                message="CORS allows wildcard '*' origin.",
                remediation="Specify explicit trusted origins in security.cors_origins.",
            )
        )
    elif not is_local_bind and anonymous_effective:
        findings.append(
            ComplianceFinding(
                code="SECURITY_NETWORK_AUTH",
                category="security",
                severity="fail",
                message=f"Binding on non-loopback host '{host}' with anonymous access enabled and no API/JWT keys.",
                remediation="Configure ANCHOR_API_KEYS/ANCHOR_JWT_SECRET and run with --require-auth.",
            )
        )
    elif not is_local_bind and not has_auth:
        findings.append(
            ComplianceFinding(
                code="SECURITY_NETWORK_AUTH",
                category="security",
                severity="warn",
                message=f"Binding on '{host}' without API keys or a JWT secret: every request will be rejected.",
                remediation="Configure ANCHOR_API_KEYS and/or ANCHOR_JWT_SECRET.",
            )
        )
    else:
        findings.append(
            ComplianceFinding(
                code="SECURITY_NETWORK_AUTH",
                category="security",
                severity="pass",
                message="Network bind, CORS origins, and authentication settings are safely configured.",
            )
        )

    # 7b. Security: admin key strength
    admin_key = getattr(auth_manager, "_admin_key", "") if auth_manager else ""
    if admin_key and len(admin_key) < 24:
        findings.append(
            ComplianceFinding(
                code="SECURITY_ADMIN_KEY",
                category="security",
                severity="warn",
                message="ANCHOR_ADMIN_KEY is shorter than 24 characters.",
                remediation="Use a long random admin key, e.g. `python -c \"import secrets;print(secrets.token_urlsafe(32))\"`.",
            )
        )

    # 7c. Security: network-triggerable connectors
    risky = sorted(set(config.security.sources.allowed_types) & {"filesystem", "git", "sql_table"})
    if risky:
        findings.append(
            ComplianceFinding(
                code="SECURITY_SOURCE_POLICY",
                category="security",
                severity="warn",
                message=f"Admins may trigger server-side connectors over the API: {risky}.",
                remediation="Keep security.sources.filesystem_roots / sql_dsns as narrow as possible.",
            )
        )

    # 8. Transparency: Active generation mode disclosure
    if providers is not None:
        configured_names = [f"{p.name}({p.policy})" for p in providers if p.is_configured()]
        msg = (
            f"Active generation cascade: {', '.join(configured_names)}"
            if configured_names
            else "No external LLM providers configured; using grounded verbatim extractive fallback."
        )
        findings.append(
            ComplianceFinding(
                code="TRANSPARENCY_PROVIDER_DISCLOSURE",
                category="transparency",
                severity="pass",
                message=msg,
            )
        )

    passed = all(f.severity != "fail" for f in findings)
    strict_passed = all(f.severity == "pass" for f in findings)
    return ComplianceReport(passed=passed, strict_passed=strict_passed, findings=findings)


def format_compliance_report(report: ComplianceReport) -> dict[str, Any]:
    """Return a JSON-serializable compliance summary dictionary."""
    return {
        "passed": report.passed,
        "strict_passed": report.strict_passed,
        "summary": report.summary(),
        "findings": [f.model_dump() for f in report.findings],
    }
