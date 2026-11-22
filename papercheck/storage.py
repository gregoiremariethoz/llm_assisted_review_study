"""Local storage under .papercheck: SQLite run index, atomic JSON artifacts and content-addressed PDFs.

Layout: papers/ (parsed papers), runs/<run_id>/ (artifacts and report.json), documents/ (PDFs by
sha256), cache/ (model and download caches). Used by the API, CLI, pipeline and services.
"""

import hashlib
import json
import re
import shutil
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from .models import ParsedPaper, RunReport, RunState, utcnow


def jsonable(value: Any) -> Any:
    """Convert pydantic records, dicts, lists and tuples recursively into JSON-ready values."""
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    return value


def safe_id(value: str) -> str:
    """Return `value` if it is a safe file-name id (letters, digits, _ and -), else raise ValueError.
    Guards every path built from a run, paper, artifact or cache id against path traversal."""
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,100}", value):
        raise ValueError("Invalid identifier")
    return value


class Store:
    """File and SQLite storage for papers, runs, reports, documents and caches.

    A re-entrant lock serializes writes from API threads and run tasks within one process.
    """

    def __init__(self, root: Path):
        """Create the storage folders and SQLite tables if missing."""
        self.root = root.resolve()
        self.lock = threading.RLock()
        for folder in ("papers", "runs", "documents", "cache"):
            (self.root / folder).mkdir(parents=True, exist_ok=True)
        self.db = self.root / "papercheck.sqlite3"
        with sqlite3.connect(self.db) as con:
            con.execute("CREATE TABLE IF NOT EXISTS runs (id TEXT PRIMARY KEY, state TEXT NOT NULL)")
            con.execute(
                "CREATE TABLE IF NOT EXISTS batches (id TEXT PRIMARY KEY, fingerprint TEXT NOT NULL, record TEXT NOT NULL)"
            )

    def create_batch(self, batch_id, fingerprint, configs):
        """Persist all runs together; a retried request cannot enqueue duplicate analyses."""
        safe_id(batch_id)
        with self.lock, sqlite3.connect(self.db, timeout=30) as con:
            existing = con.execute(
                "SELECT fingerprint, record FROM batches WHERE id = ?", (batch_id,)
            ).fetchone()
            if existing:
                if existing[0] != fingerprint:
                    raise ValueError("This batch request_id was already used with different analyses.")
                return json.loads(existing[1]), []
            states = [RunState(run_id=uuid.uuid4().hex, config=c) for c in configs]
            record = {
                "batch_id": batch_id,
                "created_at": utcnow().isoformat(),
                "run_ids": [s.run_id for s in states],
            }
            for state in states:
                self.artifact(state.run_id, "run", state)
                con.execute("INSERT INTO runs VALUES (?, ?)", (state.run_id, state.model_dump_json()))
            con.execute("INSERT INTO batches VALUES (?, ?, ?)", (batch_id, fingerprint, json.dumps(record)))
            return record, states

    def batch(self, batch_id):
        """A batch record with the current status of each run, counts per status and `finished`."""
        safe_id(batch_id)
        with sqlite3.connect(self.db) as con:
            row = con.execute("SELECT record FROM batches WHERE id = ?", (batch_id,)).fetchone()
        if not row:
            raise FileNotFoundError(batch_id)
        record = json.loads(row[0])
        items, counts = [], {}
        with self.lock:
            for run_id in record["run_ids"]:
                try:
                    state = self.run(run_id)
                    ready = (self.run_dir(run_id) / "report.json").is_file()
                    item = {**state.model_dump(mode="json"), "report_ready": ready}
                    if ready:
                        item["assessment_status"] = self.report(run_id).result.assessment_status
                except FileNotFoundError:
                    item = {"run_id": run_id, "status": "deleted", "report_ready": False}
                items.append(item)
                counts[item["status"]] = counts.get(item["status"], 0) + 1
        return {
            **record,
            "items": items,
            "counts": counts,
            "finished": not (counts.get("queued") or counts.get("running")),
        }

    def write_json(self, path: Path, value: Any):
        """Write JSON atomically: to a unique temporary file, then replace the target."""
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
        try:
            temporary.write_text(
                json.dumps(jsonable(value), ensure_ascii=False, indent=2, default=str), encoding="utf-8"
            )
            # On Windows, replace() fails while another process (antivirus, OneDrive, a reader) holds
            # the target open; retry briefly with backoff.
            for attempt in range(5):
                try:
                    temporary.replace(path)
                    break
                except PermissionError:
                    if attempt == 4:
                        raise
                    time.sleep(0.01 * 2**attempt)
        finally:
            temporary.unlink(missing_ok=True)

    def artifact(self, run_id: str, name: str, value: Any):
        """Save one named artifact as runs/<run_id>/<name>.json (overwrites an earlier one)."""
        with self.lock:
            self.write_json(self.root / "runs" / safe_id(run_id) / (safe_id(name) + ".json"), value)

    def run_dir(self, run_id: str) -> Path:
        """Folder holding a run's artifacts and report."""
        return self.root / "runs" / safe_id(run_id)

    def document_path(self, document_id: str) -> Path:
        """Path of a stored PDF; its id is the sha256 of its content."""
        return self.root / "documents" / (safe_id(document_id) + ".pdf")

    def save_document(self, content: bytes) -> str:
        """Store PDF bytes once under their sha256 and return that digest."""
        digest = hashlib.sha256(content).hexdigest()
        path = self.document_path(digest)
        if not path.exists():
            path.write_bytes(content)
        return digest

    def save_paper(self, paper: ParsedPaper):
        """Save a parsed paper as papers/<paper_id>.json."""
        self.write_json(self.root / "papers" / (safe_id(paper.paper_id) + ".json"), paper)

    def paper(self, paper_id: str) -> ParsedPaper:
        """Load a parsed paper; raises FileNotFoundError when unknown."""
        return ParsedPaper.model_validate_json(
            (self.root / "papers" / (safe_id(paper_id) + ".json")).read_text("utf-8")
        )

    def save_run(self, state: RunState):
        """Save the run state to the SQLite index (polled by the UI) and as run.json in the run folder."""
        with self.lock:
            state.updated_at = state.finished_at or utcnow()
            serialized = state.model_dump_json()
            with sqlite3.connect(self.db, timeout=30) as con:
                con.execute(
                    "INSERT INTO runs(id, state) VALUES (?, ?) "
                    "ON CONFLICT(id) DO UPDATE SET state=excluded.state",
                    (state.run_id, serialized),
                )
            self.artifact(state.run_id, "run", state)

    def complete_report(self, report: RunReport):
        """Save report.json, then the final run state."""
        with self.lock:
            # Report first: a run marked completed must already have its report on disk.
            self.artifact(report.run.run_id, "report", report)
            self.save_run(report.run)

    def run(self, run_id: str) -> RunState:
        """Load one run state from the index; raises FileNotFoundError when unknown."""
        safe_id(run_id)
        with sqlite3.connect(self.db) as con:
            row = con.execute("SELECT state FROM runs WHERE id = ?", (run_id,)).fetchone()
        if not row:
            raise FileNotFoundError(run_id)
        return RunState.model_validate_json(row[0])

    def runs(self, limit=100, offset=0) -> list[RunState]:
        """Run states, newest first (limit -1 returns all)."""
        with sqlite3.connect(self.db) as con:
            rows = con.execute(
                "SELECT state FROM runs ORDER BY rowid DESC LIMIT ? OFFSET ?", (limit, offset)
            ).fetchall()
        return [RunState.model_validate_json(row[0]) for row in rows]

    def history(self, limit=25, offset=0):
        """One page of the analysis history for the UI: title, model, duration and report availability
        per run, plus totals and how many runs can be cleared."""
        with self.lock:
            with sqlite3.connect(self.db) as con:
                total, active = con.execute(
                    "SELECT COUNT(*), COALESCE(SUM(json_extract(state, '$.status') IN ('queued', 'running')), 0) FROM runs"
                ).fetchone()
            states = self.runs(limit, offset)
            items = []
            for state in states:
                ready = (self.run_dir(state.run_id) / "report.json").is_file()
                publication_available = False
                title, model, elapsed = state.config.paper_id, state.config.provider, state.elapsed_seconds
                try:
                    paper = self.paper(state.config.paper_id)
                    title = paper.title
                    publication_available = self.document_path(paper.sha256).is_file()
                    if ready:
                        report = self.report(state.run_id)
                        model = report.result.model_id or model
                        elapsed = elapsed if elapsed is not None else report.result.timings.get("total")
                except (OSError, ValueError):
                    ready = False
                items.append(
                    {
                        "run": state.model_dump(mode="json"),
                        "title": title,
                        "model": model,
                        "elapsed_seconds": elapsed,
                        "report_ready": ready,
                        "publication_available": publication_available,
                    }
                )
            return {
                "items": items,
                "total": total,
                "offset": offset,
                "limit": limit,
                "clearable_count": total - active,
                "active_count": active,
            }

    def current_analysis(self):
        """The run to show first: a running one, else a queued one, else the most recent."""
        with sqlite3.connect(self.db) as con:
            row = con.execute(
                "SELECT state FROM runs ORDER BY CASE json_extract(state, '$.status') "
                "WHEN 'running' THEN 0 WHEN 'queued' THEN 1 ELSE 2 END, json_extract(state, '$.created_at') DESC, rowid DESC LIMIT 1"
            ).fetchone()
        return RunState.model_validate_json(row[0]) if row else None

    def clear_history(self, run_ids=None):
        """Delete finished runs (all, or the given ids) with their folders; queued and running runs are
        kept. Returns deleted ids, failures and retained active ids. Never follows links."""
        deleted, failures, retained = [], [], []
        selected = None if run_ids is None else {safe_id(run_id) for run_id in run_ids}
        with self.lock, sqlite3.connect(self.db, timeout=30) as con:
            # Hold the database write lock throughout, so no run state changes while runs are deleted.
            con.execute("BEGIN IMMEDIATE")
            rows = con.execute("SELECT id, state FROM runs").fetchall()
            if selected is not None:
                found = {run_id for run_id, _ in rows}
                failures.extend(
                    {"run_id": run_id, "error": "Analysis no longer exists."}
                    for run_id in sorted(selected - found)
                )
                rows = [(run_id, raw) for run_id, raw in rows if run_id in selected]
            boundary = (self.root / "runs").resolve()
            for run_id, raw in rows:
                state = RunState.model_validate_json(raw)
                if state.status in {"queued", "running"}:
                    retained.append(run_id)
                    continue
                try:
                    directory = self.run_dir(run_id)
                    target = directory.resolve()
                    if target.parent != boundary or directory.is_symlink() or directory.is_junction():
                        raise ValueError("Run directory is outside its storage boundary or is a link")
                    # Verify every resolved child before recursive removal, including Windows junctions.
                    for child in directory.rglob("*"):
                        if (
                            not child.resolve().is_relative_to(target)
                            or child.is_symlink()
                            or child.is_junction()
                        ):
                            raise ValueError("Run directory contains a link or an external path")
                    if target.exists():
                        shutil.rmtree(target)
                    con.execute("DELETE FROM runs WHERE id = ?", (run_id,))
                    deleted.append(run_id)
                except (OSError, ValueError) as exc:
                    failures.append({"run_id": run_id, "error": str(exc)})
        return {"deleted_ids": deleted, "failures": failures, "retained_active_ids": retained}

    def interrupt_unfinished(self):
        """At server start, mark runs left queued or running by a previous process as interrupted."""
        for state in self.runs(-1):
            if state.status in {"running", "queued"}:
                state.status = "interrupted"
                state.finished_at = state.updated_at
                if state.started_at and state.elapsed_seconds is None:
                    state.elapsed_seconds = max(0, (state.updated_at - state.started_at).total_seconds())
                state.message = "The server stopped before this run finished. Duration ends at the last saved activity and may underestimate processing time. Start a new run; saved evidence is retained."
                self.save_run(state)

    def report(self, run_id: str) -> RunReport:
        """Load a saved report; legacy fields and values are accepted by the models."""
        return RunReport.model_validate_json((self.run_dir(run_id) / "report.json").read_text("utf-8"))

    def cache_get(self, namespace: str, key: str):
        """Cached JSON value for `key` in a namespace (e.g. claim_inventory, fulltext), or None."""
        digest = hashlib.sha256(key.encode()).hexdigest()
        path = self.root / "cache" / safe_id(namespace) / (digest + ".json")
        return json.loads(path.read_text("utf-8")) if path.exists() else None

    def cache_put(self, namespace: str, key: str, value: Any):
        """Store a JSON value under the sha256 of `key` in cache/<namespace>/."""
        digest = hashlib.sha256(key.encode()).hexdigest()
        self.write_json(self.root / "cache" / safe_id(namespace) / (digest + ".json"), value)
