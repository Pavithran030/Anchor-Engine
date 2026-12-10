"""Anchor Typer CLI: init, serve, ingest, attach, search, ask, eval, autotune, rollback, erase, mcp."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Annotated

import typer
import uvicorn

from anchor.core.config import (
    PipelineConfig,
    dump_pipeline_config_yaml,
    load_anchor_env,
    load_pipeline_config,
)
from anchor.core.models import ACL, DocumentInput, Principal
from anchor.eval.autotune import run_autotune
from anchor.eval.runner import check_ci_thresholds, evaluate_engine, load_eval_dataset
from anchor.mcp.server import create_mcp_server
from anchor.sdk.engine import AnchorEngine
from anchor.security.auth import AuthManager
from anchor.security.compliance import evaluate_compliance, format_compliance_report

app = typer.Typer(
    name="anchor",
    help="Anchor: standalone, drop-in RAG engine CLI (local-first, zero-Docker).",
    no_args_is_help=True,
)


_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
_VISIBILITIES = ("public", "private", "restricted")


def _load_cfg(config_path: Path | None) -> PipelineConfig:
    load_anchor_env()
    if config_path is not None:
        if not config_path.exists():
            typer.echo(f"Config file not found: {config_path}", err=True)
            raise typer.Exit(code=2)
        return load_pipeline_config(config_path)
    default_path = Path("pipeline.yaml")
    if default_path.exists():
        return load_pipeline_config(default_path)
    return PipelineConfig()


@app.command()
def init(
    directory: Annotated[Path, typer.Option("--dir", help="Target directory for pipeline.yaml")] = Path("."),
    collection: Annotated[str, typer.Option("--collection", help="Default collection name")] = "default",
) -> None:
    """Initialize a local Anchor workspace with pipeline.yaml and .anchor_data/."""
    directory = directory.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    cfg = PipelineConfig(collection=collection)
    cfg.store.data_dir = str((directory / ".anchor_data").as_posix())
    cfg_file = directory / "pipeline.yaml"
    try:
        with cfg_file.open("x", encoding="utf-8") as stream:
            stream.write(dump_pipeline_config_yaml(cfg))
    except FileExistsError as exc:
        raise typer.BadParameter(f"Configuration already exists at {cfg_file}") from exc
    (directory / ".anchor_data").mkdir(parents=True, exist_ok=True)
    typer.echo(f"Initialized Anchor config at {cfg_file}")


@app.command()
def serve(
    config: Annotated[Path | None, typer.Option("--config", "-c", help="Path to pipeline.yaml")] = None,
    host: Annotated[str, typer.Option("--host", help="Bind host")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", help="Bind port")] = 8000,
    allow_anonymous: Annotated[
        bool | None,
        typer.Option(
            "--allow-anonymous/--require-auth",
            help=(
                "Anonymous local-dev access (identity taken from X-Tenant-Id/X-User-Id/X-Roles). "
                "Default: allowed only on a loopback host with no API keys or JWT secret configured."
            ),
        ),
    ] = None,
    proxy_headers: Annotated[bool, typer.Option("--proxy-headers/--no-proxy-headers", help="Trust X-Forwarded-* from a reverse proxy")] = False,
) -> None:
    """Start the Anchor FastAPI + SSE + Admin Console server (no Docker)."""
    from anchor.api.app import create_app

    cfg = _load_cfg(config)
    loopback = host in _LOOPBACK_HOSTS
    anonymous = loopback if allow_anonymous is None else allow_anonymous
    auth = AuthManager(allow_anonymous=anonymous)
    if anonymous and not loopback and not auth.has_configured_keys():
        typer.echo(
            f"Refusing to serve anonymously on non-loopback host {host!r}. Configure "
            "ANCHOR_API_KEYS or ANCHOR_JWT_SECRET (and use --require-auth).",
            err=True,
        )
        raise typer.Exit(code=2)
    if not auth.allow_anonymous and not auth.has_configured_keys() and not loopback:
        typer.echo(
            "Warning: no API keys or JWT secret configured; every /v1 request will be rejected.",
            err=True,
        )
    if auth.allow_anonymous:
        typer.echo(
            "Anonymous local-development mode: identity headers are trusted. Do not expose this port.",
            err=True,
        )
    api_app = create_app(config=cfg, auth_manager=auth)
    uvicorn.run(
        api_app,
        host=host,
        port=port,
        log_level="info",
        proxy_headers=proxy_headers,
        server_header=False,
    )


@app.command()
def ingest(
    path: Annotated[Path, typer.Argument(help="File or directory to ingest")],
    config: Annotated[Path | None, typer.Option("--config", "-c")] = None,
    collection: Annotated[str | None, typer.Option("--collection")] = None,
    tenant: Annotated[str, typer.Option("--tenant")] = "default",
    visibility: Annotated[str, typer.Option("--visibility", help="public | private | restricted")] = "public",
    owner: Annotated[str | None, typer.Option("--owner", help="Owner user id for the ingested documents")] = None,
    roles: Annotated[str, typer.Option("--roles", help="Comma-separated roles allowed to read")] = "",
) -> None:
    """Ingest a local file or directory into an Anchor collection."""
    if visibility not in _VISIBILITIES:
        typer.echo(f"--visibility must be one of {', '.join(_VISIBILITIES)}", err=True)
        raise typer.Exit(code=2)
    cfg = _load_cfg(config)
    collection = collection or cfg.collection

    async def _run() -> None:
        engine = AnchorEngine(config=cfg)
        await engine.initialize(warmup=False)
        try:
            acl = ACL(
                visibility=visibility,  # type: ignore[arg-type]
                owner_id=owner,
                allowed_roles=[r.strip() for r in roles.split(",") if r.strip()],
            )
            if path.is_dir():
                results = await engine.sync_source(
                    source_type="filesystem",
                    connector_config={
                        "root_dir": str(path),
                        "tenant_id": tenant,
                        "collection_id": collection,
                        "acl": acl.model_dump(),
                    },
                )
                typer.echo(
                    f"Ingested {len(results)} files ({sum(r.chunks_written for r in results)} chunks written)"
                )
            elif path.is_file():
                res = await engine.ingest(
                    DocumentInput(
                        tenant_id=tenant,
                        collection_id=collection,
                        source_uri=f"fs://{path.resolve().as_posix()}",
                        display_name=path.name,
                        content=path.read_bytes(),
                        acl=acl,
                    )
                )
                typer.echo(
                    f"Ingested {path.name} -> document_id={res.document_id} chunks={res.chunks_written}"
                )
            else:
                typer.echo(f"Path not found: {path}", err=True)
                raise typer.Exit(code=1)
        finally:
            await engine.close()

    asyncio.run(_run())


@app.command()
def attach(
    dsn: Annotated[str, typer.Argument(help="Database DSN (sqlite:///... or postgresql://...)")],
    table: Annotated[str, typer.Option("--table", help="Source table name")],
    text_cols: Annotated[str, typer.Option("--text-cols", help="Comma-separated text columns")],
    id_col: Annotated[str, typer.Option("--id-col", help="Primary key column")] = "id",
    acl_col: Annotated[str | None, typer.Option("--acl-col", help="Optional ACL tenant/org column")] = None,
    config: Annotated[Path | None, typer.Option("--config", "-c")] = None,
    collection: Annotated[str | None, typer.Option("--collection")] = None,
    tenant: Annotated[str, typer.Option("--tenant")] = "default",
) -> None:
    """Attach an existing SQLite or PostgreSQL table directly to an Anchor collection."""
    cfg = _load_cfg(config)
    collection = collection or cfg.collection
    cols = [c.strip() for c in text_cols.split(",") if c.strip()]

    async def _run() -> None:
        engine = AnchorEngine(config=cfg)
        await engine.initialize(warmup=False)
        try:
            results = await engine.sync_source(
                source_type="sql_table",
                connector_config={
                    "dsn": dsn,
                    "table": table,
                    "id_col": id_col,
                    "text_cols": cols,
                    "acl_col": acl_col,
                    "tenant_id": tenant,
                    "collection_id": collection,
                },
            )
            typer.echo(
                f"Attached table '{table}': {len(results)} rows -> {sum(r.chunks_written for r in results)} chunks"
            )
        finally:
            await engine.close()

    asyncio.run(_run())


@app.command()
def search(
    query: Annotated[str, typer.Argument(help="Search query")],
    config: Annotated[Path | None, typer.Option("--config", "-c")] = None,
    collection: Annotated[str | None, typer.Option("--collection")] = None,
    tenant: Annotated[str, typer.Option("--tenant")] = "default",
    user: Annotated[str, typer.Option("--user")] = "cli-user",
    roles: Annotated[str, typer.Option("--roles")] = "",
    top_k: Annotated[int, typer.Option("--top-k")] = 5,
) -> None:
    """Run hybrid retrieval + reranking from the CLI."""
    cfg = _load_cfg(config)
    collection = collection or cfg.collection
    role_list = [r.strip() for r in roles.split(",") if r.strip()]

    async def _run() -> None:
        engine = AnchorEngine(config=cfg)
        await engine.initialize(warmup=False)
        try:
            res = await engine.search(
                query,
                principal=Principal(tenant_id=tenant, user_id=user, roles=role_list),
                collection_id=collection,
                top_k=top_k,
            )
            typer.echo(res.model_dump_json(indent=2))
        finally:
            await engine.close()

    asyncio.run(_run())


@app.command()
def ask(
    query: Annotated[str, typer.Argument(help="Question to answer")],
    config: Annotated[Path | None, typer.Option("--config", "-c")] = None,
    collection: Annotated[str | None, typer.Option("--collection")] = None,
    tenant: Annotated[str, typer.Option("--tenant")] = "default",
    user: Annotated[str, typer.Option("--user")] = "cli-user",
    roles: Annotated[str, typer.Option("--roles")] = "",
    as_json: Annotated[bool, typer.Option("--json", help="Emit structured JSON")] = False,
) -> None:
    """Ask a question using Anchor's full adaptive CRAG pipeline."""
    cfg = _load_cfg(config)
    collection = collection or cfg.collection
    role_list = [r.strip() for r in roles.split(",") if r.strip()]

    async def _run() -> None:
        engine = AnchorEngine(config=cfg)
        await engine.initialize(warmup=False)
        try:
            res = await engine.answer(
                query,
                principal=Principal(tenant_id=tenant, user_id=user, roles=role_list),
                collection_id=collection,
            )
            if as_json:
                typer.echo(res.model_dump_json(indent=2))
            else:
                typer.echo(f"[{res.lane} | trace={res.trace_id} | gen={res.index_generation}]")
                typer.echo(res.answer)
                if res.citations:
                    typer.echo("\nCitations:")
                    for cit in res.citations:
                        typer.echo(f"  - {cit.ref_id}: {cit.display_name} ({cit.section_path or 'root'})")
        finally:
            await engine.close()

    asyncio.run(_run())


@app.command(name="eval")
def eval_cmd(
    eval_set: Annotated[Path, typer.Option("--set", help="Path to golden .jsonl or .json eval set")],
    config: Annotated[Path | None, typer.Option("--config", "-c")] = None,
    collection: Annotated[str | None, typer.Option("--collection")] = None,
    tenant: Annotated[str, typer.Option("--tenant")] = "default",
    fail_under: Annotated[str | None, typer.Option("--fail-under", help="Comma-separated thresholds, e.g. recall@20=0.85,router_acc=0.90")] = None,
) -> None:
    """Evaluate Anchor quality/cost/latency metrics with optional CI threshold gate."""
    cfg = _load_cfg(config)
    collection = collection or cfg.collection
    items = load_eval_dataset(eval_set)

    async def _run() -> int:
        engine = AnchorEngine(config=cfg)
        await engine.initialize(warmup=False)
        try:
            report = await evaluate_engine(
                engine=engine, items=items, collection_id=collection, tenant_id=tenant
            )
            typer.echo(report.model_dump_json(indent=2))
            if fail_under:
                thresholds: dict[str, float] = {}
                for part in fail_under.split(","):
                    if "=" not in part:
                        raise typer.BadParameter("Threshold must be metric=value")
                    k, v = part.split("=", 1)
                    try:
                        thresholds[k.strip()] = float(v.strip())
                    except ValueError as exc:
                        raise typer.BadParameter("Threshold must be numeric") from exc
                failures = check_ci_thresholds(report, thresholds)
                if failures:
                    for msg in failures:
                        typer.echo(f"CI GATE FAILED: {msg}", err=True)
                    return 1
            return 0
        finally:
            await engine.close()

    exit_code = asyncio.run(_run())
    if exit_code != 0:
        raise typer.Exit(code=exit_code)


@app.command()
def autotune(
    eval_set: Annotated[Path, typer.Option("--set", help="Path to golden .jsonl or .json eval set")],
    corpus_dir: Annotated[Path, typer.Option("--corpus", help="Directory of corpus files to tune over")],
    config: Annotated[Path | None, typer.Option("--config", "-c")] = None,
    collection: Annotated[str | None, typer.Option("--collection")] = None,
    out_yaml: Annotated[Path | None, typer.Option("--out", help="Optional path to save recommended YAML")] = None,
    max_trials: Annotated[int, typer.Option("--max-trials")] = 4,
) -> None:
    """Run AutoTune v1 Pareto search across chunking, fusion weights, and confidence threshold τ."""
    cfg = _load_cfg(config)
    collection = collection or cfg.collection
    items = load_eval_dataset(eval_set)

    async def _run() -> None:
        from anchor.ingest.connectors import LocalFilesystemConnector

        docs = await LocalFilesystemConnector().fetch_documents(
            {"root_dir": str(corpus_dir), "collection_id": collection}
        )
        report = await run_autotune(
            base_config=cfg,
            documents=docs,
            eval_items=items,
            collection_id=collection,
            max_trials=max_trials,
        )
        if out_yaml is not None:
            out_yaml.write_text(report.recommended_yaml, encoding="utf-8")
            typer.echo(f"Wrote recommended config to {out_yaml}")
        typer.echo(json.dumps(report.model_dump(mode="json"), indent=2))

    asyncio.run(_run())


@app.command()
def rollback(
    collection: Annotated[str | None, typer.Option("--collection")] = None,
    tenant: Annotated[str, typer.Option("--tenant")] = "default",
    generation_id: Annotated[str | None, typer.Option("--generation", help="Target generation ID (defaults to previous retired)")] = None,
    config: Annotated[Path | None, typer.Option("--config", "-c")] = None,
) -> None:
    """Atomically roll back a collection's active index generation."""
    cfg = _load_cfg(config)
    collection = collection or cfg.collection

    async def _run() -> None:
        engine = AnchorEngine(config=cfg)
        await engine.initialize(warmup=False)
        try:
            col = await engine.rollback(tenant, collection, generation_id)
            typer.echo(
                f"Rolled back {tenant}/{collection} -> active_generation_id={col.active_generation_id}"
            )
        finally:
            await engine.close()

    asyncio.run(_run())


@app.command()
def compliance(
    config: Annotated[Path | None, typer.Option("--config", "-c")] = None,
    host: Annotated[str, typer.Option("--host")] = "127.0.0.1",
    allow_anonymous: Annotated[bool | None, typer.Option("--allow-anonymous/--require-auth")] = None,
    strict: Annotated[bool, typer.Option("--strict", help="Treat warnings as failures")] = False,
    as_json: Annotated[bool, typer.Option("--json", help="Emit structured JSON report")] = False,
) -> None:
    """Run legal, privacy, security, and responsible-AI preflight checks."""
    cfg = _load_cfg(config)
    anonymous = (host in _LOOPBACK_HOSTS) if allow_anonymous is None else allow_anonymous
    auth = AuthManager(allow_anonymous=anonymous)
    report = evaluate_compliance(
        cfg,
        host=host,
        allow_anonymous=auth.allow_anonymous,
        auth_manager=auth,
    )
    if as_json:
        typer.echo(json.dumps(format_compliance_report(report), indent=2))
    else:
        for finding in report.findings:
            badge = finding.severity.upper()
            typer.echo(f"[{badge}] {finding.category}.{finding.code}: {finding.message}")
            if finding.remediation:
                typer.echo(f"       -> Remediation: {finding.remediation}")
        counts = report.summary()
        typer.echo(
            f"\nCompliance summary: pass={counts['pass']} warn={counts['warn']} fail={counts['fail']}"
        )
    ok = report.strict_passed if strict else report.passed
    if not ok:
        raise typer.Exit(code=1)


@app.command()
def mcp(
    config: Annotated[Path | None, typer.Option("--config", "-c")] = None,
    transport: Annotated[str, typer.Option("--transport", help="stdio or streamable-http")] = "stdio",
    tenant: Annotated[str, typer.Option("--tenant", help="Tenant for stdio sessions")] = "default",
    user: Annotated[str, typer.Option("--user", help="User id for stdio sessions")] = "mcp-agent",
    roles: Annotated[str, typer.Option("--roles", help="Comma-separated roles for stdio sessions")] = "",
    host: Annotated[str, typer.Option("--host", help="Bind host for streamable-http")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", help="Bind port for streamable-http")] = 8001,
) -> None:
    """Start the Anchor MCP server for IDEs and agents.

    stdio sessions act as the principal given by --tenant/--user/--roles. streamable-http requires
    a bearer token (Anchor API key or JWT) on every request.
    """
    if transport not in {"stdio", "streamable-http"}:
        typer.echo("--transport must be 'stdio' or 'streamable-http'", err=True)
        raise typer.Exit(code=2)
    cfg = _load_cfg(config)
    engine = AnchorEngine(config=cfg)
    if transport == "stdio":
        principal = Principal(
            tenant_id=tenant,
            user_id=user,
            roles=[r.strip() for r in roles.split(",") if r.strip()],
            auth_method="mcp_stdio",
        )
        create_mcp_server(engine=engine, principal=principal).run(transport="stdio")
        return
    if not engine.auth.has_configured_keys():
        typer.echo(
            "streamable-http requires ANCHOR_API_KEYS or ANCHOR_JWT_SECRET to authenticate clients.",
            err=True,
        )
        raise typer.Exit(code=2)
    server = create_mcp_server(engine=engine, http_auth=True, host=host, port=port)
    server.run(transport="streamable-http", host=host, port=port)


@app.command()
def erase(
    owner_id: Annotated[str, typer.Argument(help="Data subject (document owner) to erase")],
    tenant: Annotated[str, typer.Option("--tenant")] = "default",
    collection: Annotated[str | None, typer.Option("--collection", help="Limit to one collection")] = None,
    config: Annotated[Path | None, typer.Option("--config", "-c")] = None,
    yes: Annotated[bool, typer.Option("--yes", help="Do not ask for confirmation")] = False,
) -> None:
    """GDPR/CCPA right-to-erasure: delete a data subject's documents from every generation."""
    if not yes:
        typer.confirm(
            f"Permanently delete all documents owned by {owner_id!r} in tenant {tenant!r}?",
            abort=True,
        )
    cfg = _load_cfg(config)

    async def _run() -> None:
        engine = AnchorEngine(config=cfg)
        await engine.initialize(warmup=False)
        try:
            deleted = await engine.erase_owner_data(owner_id, tenant_id=tenant, collection_id=collection)
            typer.echo(f"Erased {deleted} document(s) owned by {owner_id!r} in tenant {tenant!r}")
        finally:
            await engine.close()

    asyncio.run(_run())


@app.command(name="purge-generations")
def purge_generations(
    collection: Annotated[str | None, typer.Option("--collection")] = None,
    tenant: Annotated[str, typer.Option("--tenant")] = "default",
    keep: Annotated[int, typer.Option("--keep", help="Retired generations to keep for rollback")] = 1,
    config: Annotated[Path | None, typer.Option("--config", "-c")] = None,
) -> None:
    """Physically delete old retired index generations to reclaim disk space."""
    cfg = _load_cfg(config)
    collection = collection or cfg.collection

    async def _run() -> None:
        engine = AnchorEngine(config=cfg)
        await engine.initialize(warmup=False)
        try:
            purged = await engine.purge_generations(tenant, collection, keep_retired=keep)
            typer.echo(f"Purged {purged} retired generation(s) from {tenant}/{collection}")
        finally:
            await engine.close()

    asyncio.run(_run())


@app.command()
def version() -> None:
    """Print the installed anchor-rag version."""
    from anchor import __version__

    typer.echo(__version__)


if __name__ == "__main__":
    app()
