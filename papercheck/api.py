"""Local FastAPI server: upload and parse PDFs, queue and run analyses, serve reports and exports.

ui.py and batch.py call it over HTTP on 127.0.0.1; runs execute one at a time in a background worker.
Route handlers and request models carry # comments, not docstrings: FastAPI would publish docstrings
in /openapi.json (whose content tests check).
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import ipaddress
import json
import logging
import multiprocessing
import re
import uuid
import zipfile
from concurrent.futures import ProcessPoolExecutor
from contextlib import asynccontextmanager
from datetime import date
from logging.handlers import RotatingFileHandler
from pathlib import PurePosixPath, PureWindowsPath
from urllib.parse import urlsplit

from dotenv import set_key
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, Field, SecretStr

from .models import ParsedPaper, RunConfig, RunReport, RunState, utcnow
from .parser import ParseError, parse_pdf, render_page
from .pipeline import execute_run
from .providers.gemini_catalog import GeminiCatalog
from .providers.scholarly import AuditedHTTP, enrich_paper_bounded
from .settings import PROVIDER_PRESETS, ROOT, Settings, current_depth
from .storage import Store


# Body of /api/providers/configure: provider, model and an optional key; remember writes them to .env.
class ProviderSetup(BaseModel):
    provider: str
    model: str
    api_key: SecretStr = SecretStr("")
    base_url: str = ""
    remember: bool = False


# Body of /api/literature/configure: Crossref contact email and OpenAlex key for literature searches.
class LiteratureSetup(BaseModel):
    # Blank fields keep the saved value.
    email: str = ""
    openalex_api_key: SecretStr = SecretStr("")
    remember: bool = True


def local_settings_ui(request: Request) -> bool:
    """Only the local settings UI may load stored credentials, never a browser page or remote client."""
    try:
        local = request.client is not None and ipaddress.ip_address(request.client.host).is_loopback
    except ValueError:
        local = False
    return (
        local
        and not request.headers.get("origin")
        and request.headers.get("x-paperchecker-settings") == "local-ui"
    )


# Body of /api/exports/pdf: the runs to export, optionally followed by the publication itself.
class PDFExportRequest(BaseModel):
    run_ids: list[str] = Field(min_length=1, max_length=100)
    include_publication: bool = False


# Body of DELETE /api/history: the runs to remove (no body clears all finished runs).
class HistoryDeleteRequest(BaseModel):
    run_ids: list[str] = Field(min_length=1, max_length=1000)


# Body of /api/batches. Reusing a request_id with the same analyses returns the existing batch, so a
# retried request never queues duplicates.
class BatchRequest(BaseModel):
    analyses: list[RunConfig] = Field(min_length=1, max_length=100)
    request_id: str | None = Field(default=None, pattern=r"^[a-zA-Z0-9_-]{1,100}$")


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the app around one Settings object, which the configure endpoints change in place."""
    settings = settings or Settings()
    gemini_catalog = GeminiCatalog()

    @asynccontextmanager
    async def lifespan(app):
        """Open storage, start the worker processes and the run worker; stop them all on shutdown."""
        store = Store(settings.data_dir)
        # Runs left queued or running by a previous server process can never finish.
        store.interrupt_unfinished()
        # Single-worker processes for CPU-bound PDF work: `pool` for analyses and page rendering,
        # `upload_pool` for parsing uploads, so an upload does not wait behind a running analysis.
        pool = ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn"))
        upload_pool = ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn"))
        app.state.upload_pool = upload_pool
        # Submitted runs wait here; the single worker below runs them one at a time, in order.
        queue = asyncio.Queue()
        handler = RotatingFileHandler(
            store.root / "papercheck.log", maxBytes=5_000_000, backupCount=2, encoding="utf-8"
        )
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
        logger = logging.getLogger("papercheck")
        logger.setLevel(logging.INFO)
        logger.addHandler(handler)
        app.state.store, app.state.pool, app.state.queue = store, pool, queue
        app.state.run_tasks = {}

        async def worker():
            """Run queued analyses one at a time, skipping runs stopped or deleted while queued."""
            while True:
                state, run_settings = await queue.get()
                try:
                    # A queued run may have been stopped, then cleared from history.
                    try:
                        state = store.run(state.run_id)
                    except FileNotFoundError:
                        continue
                    if state.status != "queued":
                        continue
                    run_task = asyncio.create_task(execute_run(run_settings, store, state, pool))
                    app.state.run_tasks[state.run_id] = (run_task, state)
                    try:
                        await run_task
                    except asyncio.CancelledError:
                        # Cancellation before execute_run starts still needs a
                        # terminal state. Normally execute_run records its own timing.
                        if state.status in {"queued", "running"}:
                            state.status = "interrupted"
                            state.finished_at = utcnow()
                            state.elapsed_seconds = (
                                max(0, (state.finished_at - state.started_at).total_seconds())
                                if state.started_at
                                else 0
                            )
                            state.queue_seconds = (
                                state.queue_seconds
                                if state.started_at
                                else max(0, (state.finished_at - state.created_at).total_seconds())
                            )
                            state.message = (
                                "Stopped by user. Saved stages are retained."
                                if state.stop_requested_at
                                else "The server stopped. Saved stages are retained."
                            )
                            store.save_run(state)
                        # Re-raise only when the worker itself is cancelled (server shutdown); a
                        # stopped run must not stop the worker.
                        if asyncio.current_task().cancelling():
                            raise
                    finally:
                        app.state.run_tasks.pop(state.run_id, None)
                finally:
                    queue.task_done()

        task = asyncio.create_task(worker())
        try:
            yield
        finally:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            pool.shutdown(wait=True, cancel_futures=True)
            upload_pool.shutdown(wait=True, cancel_futures=True)
            logger.removeHandler(handler)
            handler.close()

    app = FastAPI(
        title="PaperCheck",
        version="0.1.0",
        lifespan=lifespan,
        description="Local manuscript review: originality, falsification, demonstration and methods. Upload PDFs, submit individual runs or batches, poll status and export saved reports. See /docs for the API contract.",
    )

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_, exc):
        # Never echo a password field in an API validation error.
        return JSONResponse(
            status_code=422,
            content={
                "detail": [
                    {key: value for key, value in error.items() if key in {"loc", "msg", "type"}}
                    for error in exc.errors()
                ]
            },
        )

    @app.post("/api/providers/configure")
    async def configure_provider(config: ProviderSetup):
        # Select the provider and model for new analyses; with `remember`, also save them to .env.
        provider, model = config.provider, config.model.strip()
        if provider not in settings.providers() or not model:
            raise HTTPException(422, "Select a supported provider and enter a model ID.")
        secret = config.api_key.get_secret_value().strip()
        if "\n" in secret or "\r" in secret:
            raise HTTPException(422, "The API key must be a single line.")
        changed = {}
        if provider in PROVIDER_PRESETS:
            existing = settings.extra_providers.get(provider, {}).copy()
            existing.update({"model": model})
            if secret:
                existing["api_key"] = secret
            settings.extra_providers[provider] = existing
            changed["PAPERCHECK_EXTRA_PROVIDERS"] = json.dumps(settings.extra_providers)
        else:
            fields = {
                "gemini": ("gemini_model", "gemini_api_key", "GEMINI_API_KEY"),
                "openai": ("llm_model", "openai_api_key", "OPENAI_API_KEY"),
                "anthropic": ("anthropic_model", "anthropic_api_key", "ANTHROPIC_API_KEY"),
                "compatible": ("compatible_model", "compatible_api_key", "PAPERCHECK_COMPATIBLE_API_KEY"),
            }
            model_field, key_field, env_key = fields[provider]
            if provider == "compatible":
                parsed = urlsplit(config.base_url)
                if (
                    parsed.scheme not in {"http", "https"}
                    or not parsed.hostname
                    or parsed.username
                    or parsed.password
                    or parsed.query
                    or parsed.fragment
                ):
                    raise HTTPException(
                        422, "Enter an HTTP(S) API base URL without credentials or query parameters."
                    )
                settings.compatible_base_url = config.base_url.rstrip("/")
                changed["PAPERCHECK_COMPATIBLE_BASE_URL"] = settings.compatible_base_url
            setattr(settings, model_field, model)
            changed["PAPERCHECK_" + model_field.upper()] = model
            if secret:
                setattr(settings, key_field, secret)
                changed[env_key] = secret
        settings.preferred_provider = provider
        changed["PAPERCHECK_PREFERRED_PROVIDER"] = provider
        if config.remember:
            for name, value in changed.items():
                set_key(str(ROOT / ".env"), name, value)
        return {
            "provider": provider,
            "configured": settings.providers()[provider]["ready"],
            "remembered": config.remember,
            "message": f"{settings.providers()[provider]['name']} selected for new analyses. Saved reports keep their original provider and model.",
        }

    @app.post("/api/providers/{provider}/credential", include_in_schema=False)
    async def provider_credential(provider: str, request: Request):
        # Only the local settings UI may load one password field. Never include
        # credentials in health, configuration responses, reports or audit files.
        if not local_settings_ui(request):
            raise HTTPException(403, "Stored credentials are only available to the local settings UI.")
        if provider not in settings.providers():
            raise HTTPException(404, "Unknown provider.")
        return JSONResponse(
            {"api_key": settings.api_key_for(provider)},
            headers={"Cache-Control": "no-store", "Pragma": "no-cache"},
        )

    @app.post("/api/literature/configure")
    async def configure_literature(config: LiteratureSetup):
        # Save the literature contact email and OpenAlex key for new analyses.
        email, key = config.email.strip(), config.openalex_api_key.get_secret_value().strip()
        if email and not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
            raise HTTPException(422, "Enter a valid email address.")
        if any(c in key for c in "\r\n "):
            raise HTTPException(422, "The OpenAlex key must be a single word.")
        changed = {}
        if email:
            settings.crossref_mailto = email
            changed["CROSSREF_MAILTO"] = email
        if key:
            settings.openalex_api_key = key
            changed["OPENALEX_API_KEY"] = key
        if config.remember:
            for name, value in changed.items():
                set_key(str(ROOT / ".env"), name, value)
        return {
            "email_configured": bool(settings.crossref_mailto),
            "openalex_key_configured": bool(settings.openalex_api_key),
            "message": "Literature database settings saved for new analyses." if changed else "No changes.",
        }

    @app.post("/api/literature/credentials", include_in_schema=False)
    async def literature_credentials(request: Request):
        # Same local-settings-UI-only rule as provider_credential above.
        if not local_settings_ui(request):
            raise HTTPException(403, "Stored credentials are only available to the local settings UI.")
        return JSONResponse(
            {"email": settings.crossref_mailto, "openalex_api_key": settings.openalex_api_key},
            headers={"Cache-Control": "no-store", "Pragma": "no-cache"},
        )

    @app.get("/api/providers/gemini/free-models")
    async def free_gemini_models(refresh: bool = False):
        # Documented free-tier Gemini models; refresh=true checks availability for the stored key.
        try:
            return await gemini_catalog.get(settings.gemini_api_key, refresh)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from None
        except RuntimeError as exc:
            raise HTTPException(503, str(exc)) from None

    @app.exception_handler(FileNotFoundError)
    async def not_found(_, exc):
        return JSONResponse(status_code=404, content={"detail": "Paper, run or artifact not found"})

    @app.exception_handler(ValueError)
    async def bad_value(_, exc):
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    @app.get("/api/health")
    async def health():
        # Liveness plus the public configuration (no credentials); the launcher checks it at start-up.
        return {"status": "ok", "version": "0.1.0", **settings.public_config()}

    @app.post("/api/papers", response_model=ParsedPaper, status_code=201)
    async def upload_paper(file: UploadFile = File(...), enrich: bool = Form(True)):
        # Store the PDF by content hash, parse it in the upload worker process and, unless
        # enrich=false, add bounded publication metadata (network) before saving the parsed paper.
        logging.getLogger("papercheck.api").info("stage=parsing Reading uploaded PDF")
        # Read in 1 MB chunks and stop as soon as the size limit is exceeded.
        content = bytearray()
        while chunk := await file.read(1024 * 1024):
            content.extend(chunk)
            if len(content) > settings.max_pdf_mb * 1024 * 1024:
                raise HTTPException(413, f"Maximum PDF size is {settings.max_pdf_mb} MB")
        if not content.startswith(b"%PDF-"):
            raise HTTPException(400, "Upload a valid PDF file")
        store = app.state.store
        digest = store.save_document(bytes(content))
        filename = PureWindowsPath(PurePosixPath(file.filename or "paper.pdf").name).name
        try:
            paper = await asyncio.get_running_loop().run_in_executor(
                app.state.upload_pool,
                parse_pdf,
                str(store.document_path(digest)),
                filename,
                settings.max_pdf_pages,
            )
        except ParseError as exc:
            raise HTTPException(422, str(exc)) from exc
        if enrich:
            http = AuditedHTTP(settings, store)
            try:
                paper = await enrich_paper_bounded(paper, http)
            finally:
                await http.close()
        store.save_paper(paper)
        logging.getLogger("papercheck.api").info(
            "stage=parsing paper=%s pages=%s complete", paper.paper_id, paper.page_count
        )
        return paper

    @app.get("/api/papers/{paper_id}", response_model=ParsedPaper)
    async def get_paper(paper_id: str):
        return app.state.store.paper(paper_id)

    @app.get("/api/papers/{paper_id}/pdf")
    async def paper_pdf(paper_id: str):
        # The uploaded manuscript PDF.
        paper = app.state.store.paper(paper_id)
        return FileResponse(
            app.state.store.document_path(paper.sha256), media_type="application/pdf", filename=paper.filename
        )

    @app.get("/api/papers/{paper_id}/pages/{page}")
    async def paper_page(paper_id: str, page: int, chunk_id: str | None = None):
        # PNG of one manuscript page, with the given text block highlighted.
        paper = app.state.store.paper(paper_id)
        chunk = next((c for c in paper.chunks if c.chunk_id == chunk_id and c.location.page == page), None)
        if chunk_id and not chunk:
            raise HTTPException(404, "Chunk not found on this page")
        rendered = await asyncio.get_running_loop().run_in_executor(
            app.state.pool,
            render_page,
            str(app.state.store.document_path(paper.sha256)),
            page,
            chunk.location.bbox if chunk else None,
        )
        return Response(rendered, media_type="image/png")

    async def validate_run(config: RunConfig):
        """Check a requested analysis and return a normalized copy: legacy depth mapped, provider and
        model resolved. Raises HTTPException when the paper, cutoff or provider is not usable."""
        config = config.model_copy(deep=True)
        app.state.store.paper(config.paper_id)
        if not date(1500, 1, 2) <= config.cutoff <= date.today():
            raise HTTPException(422, "Cutoff must be a historical date between 1500 and today")
        config.analysis_depth = current_depth(config.analysis_depth)
        if config.mode == "live":
            config.provider = settings.resolve_provider(config.provider)
            if config.provider not in settings.providers():
                raise HTTPException(422, f"{config.provider} is no longer offered; choose another AI provider.")
            config.model = (config.model or settings.providers()[config.provider]["model"]).strip()
            if not settings.with_model(config.provider, config.model).providers()[config.provider]["ready"]:
                raise HTTPException(
                    409,
                    f"Configure credentials for {config.provider} in .env and restart the server, or select Demo mode.",
                )
        return config

    @app.post("/api/runs", response_model=RunState, status_code=202)
    async def start_run(config: RunConfig):
        # Queue one analysis with a snapshot of the current settings; poll /api/runs/{id} for progress.
        state = RunState(run_id=uuid.uuid4().hex, config=await validate_run(config))
        app.state.store.save_run(state)
        await app.state.queue.put((state, settings.model_copy(deep=True)))
        return state

    @app.post("/api/batches", status_code=202)
    async def start_batch(request: BatchRequest):
        # Queue several analyses at once; the fingerprint detects a reused request_id with other analyses.
        fingerprint = hashlib.sha256(
            json.dumps([c.model_dump(mode="json") for c in request.analyses], sort_keys=True).encode()
        ).hexdigest()
        # Validate every item before creating or queuing any run.
        configs = [await validate_run(c) for c in request.analyses]
        try:
            record, states = app.state.store.create_batch(
                request.request_id or uuid.uuid4().hex, fingerprint, configs
            )
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from None
        for state in states:
            app.state.queue.put_nowait((state, settings.model_copy(deep=True)))
        return app.state.store.batch(record["batch_id"])

    @app.get("/api/batches/{batch_id}")
    async def batch_status(batch_id: str):
        # Status of every run in a batch, with counts and whether all have finished.
        return app.state.store.batch(batch_id)

    @app.get("/api/batches/{batch_id}/reports")
    async def batch_reports(batch_id: str):
        # All finished reports of a batch, plus the runs whose report is not available.
        store = app.state.store
        with store.lock:
            batch = store.batch(batch_id)
            return {
                "batch_id": batch_id,
                "finished": batch["finished"],
                "reports": [
                    store.report(item["run_id"]).model_dump(mode="json")
                    for item in batch["items"]
                    if item["report_ready"]
                ],
                "unavailable": [
                    {"run_id": item["run_id"], "status": item["status"]}
                    for item in batch["items"]
                    if not item["report_ready"]
                ],
            }

    @app.get("/api/runs", response_model=list[RunState])
    async def list_runs():
        return app.state.store.runs()

    @app.get("/api/history")
    async def history(limit: int = Query(25, ge=1, le=100), offset: int = Query(0, ge=0)):
        # One page of the analysis history (runs in a thread: it reads many report files).
        return await asyncio.to_thread(app.state.store.history, limit, offset)

    @app.delete("/api/history")
    async def clear_history(selection: HistoryDeleteRequest | None = None):
        # Delete the selected finished runs, or all finished runs; active runs are kept.
        return await asyncio.to_thread(
            app.state.store.clear_history, selection.run_ids if selection else None
        )

    @app.get("/api/current-analysis", response_model=RunState | None)
    async def current_analysis():
        # The run the UI shows on opening: running, else queued, else the latest.
        return app.state.store.current_analysis()

    @app.post("/api/exports/pdf")
    async def pdf_export(config: PDFExportRequest):
        # PDF of one or more saved reports (exports.py); built in a thread.
        from .exports import export_pdf

        try:
            content, media_type, filename = await asyncio.to_thread(
                export_pdf, app.state.store, config.run_ids, config.include_publication
            )
        except (OSError, ValueError) as exc:
            raise HTTPException(409, str(exc)) from None
        return Response(
            content,
            media_type=media_type,
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    @app.get("/api/runs/{run_id}", response_model=RunState)
    async def get_run(run_id: str):
        return app.state.store.run(run_id)

    @app.post(
        "/api/runs/{run_id}/stop",
        response_model=RunState,
        responses={202: {"description": "Stop requested; poll run status until interrupted or completed."}},
    )
    async def stop_run(run_id: str, response: Response):
        # Stop a queued or running analysis. A running one is cancelled and answers 202 until it
        # reaches the interrupted state; a queued one is marked interrupted at once.
        store = app.state.store
        state = store.run(run_id)
        if state.status not in {"queued", "running"}:
            return state
        active = app.state.run_tasks.get(run_id)
        if active and not active[0].done():
            run_task, state = active
            if state.stop_requested_at is None:
                state.stop_requested_at = utcnow()
                state.message = "Stopping analysis; retaining completed stages."
                store.save_run(state)
                # Cancel this run, not the worker that processes the next run.
                run_task.cancel()
            response.status_code = 202
            return state
        if state.status == "running":
            raise HTTPException(409, "This analysis is not controlled by this server process.")
        state.stop_requested_at = state.finished_at = utcnow()
        state.status = "interrupted"
        state.elapsed_seconds = 0
        state.queue_seconds = max(0, (state.finished_at - state.created_at).total_seconds())
        state.message = "Stopped by user before processing started."
        store.save_run(state)
        return state

    @app.get("/api/runs/{run_id}/report", response_model=RunReport)
    async def get_report(run_id: str):
        # The saved report of a completed run.
        state = app.state.store.run(run_id)
        if state.status != "completed":
            raise HTTPException(409, "The report is not ready; check the run's status")
        return app.state.store.report(run_id)

    @app.get("/api/runs/{run_id}/artifacts")
    async def artifacts(run_id: str):
        # Zip of every JSON artifact of a run (its audit archive).
        app.state.store.run(run_id)
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(app.state.store.run_dir(run_id).glob("*.json")):
                archive.write(path, path.name)
        return Response(
            buffer.getvalue(),
            media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="papercheck-{run_id}.zip"'},
        )

    def find_source(run_id: str, source_id: str):
        """The evidence source of a saved report that has a stored PDF; 404 otherwise."""
        report = app.state.store.report(run_id)
        source = next((s for s in report.result.sources if s.source_id == source_id), None)
        if not source or not source.document_id:
            raise HTTPException(404, "No local PDF for this evidence source")
        return source

    @app.get("/api/runs/{run_id}/sources/{source_id}/pdf")
    async def source_pdf(run_id: str, source_id: str):
        # The stored PDF behind one evidence source.
        source = find_source(run_id, source_id)
        return FileResponse(
            app.state.store.document_path(source.document_id),
            media_type="application/pdf",
            filename=f"{source.candidate_id}.pdf",
        )

    @app.get("/api/runs/{run_id}/sources/{source_id}/page")
    async def source_page(run_id: str, source_id: str):
        # PNG of the evidence source's page, with its passage highlighted.
        source = find_source(run_id, source_id)
        if not source.location:
            raise HTTPException(404, "No page location for this source")
        rendered = await asyncio.get_running_loop().run_in_executor(
            app.state.pool,
            render_page,
            str(app.state.store.document_path(source.document_id)),
            source.location.page,
            source.location.bbox,
        )
        return Response(rendered, media_type="image/png")

    return app


# Module-level app for uvicorn (papercheck.api:app).
app = create_app()
