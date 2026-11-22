"""Resumable batch client for the local HTTP API: upload PDFs, queue one batch, download reports.

Progress is kept in a JSON manifest, so an interrupted batch resumes without re-uploading or
re-queuing. No provider credentials are written to manifests. Run as python -m papercheck.batch.
"""

import argparse
import hashlib
import json
import time
import uuid
from pathlib import Path

import httpx


def save(path, record):
    """Write JSON atomically (temporary file, then replace), so a crash never leaves half a manifest."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(record, indent=2), "utf-8")
    temporary.replace(path)


def checked(response):
    """Return the response, or raise RuntimeError with the API's status and message."""
    if response.is_error:
        raise RuntimeError(f"API HTTP {response.status_code}: {response.text[:600]}")
    return response


def process(args):
    """Create or resume a manifest, upload and queue the papers once, then poll the batch and save
    each finished report (and optional PDF) until all runs finish or --no-wait is set."""
    manifest = Path(args.manifest)
    if manifest.exists():
        record = json.loads(manifest.read_text("utf-8"))
        if args.pdfs and [str(Path(p).resolve()) for p in args.pdfs] != [
            item["path"] for item in record["papers"]
        ]:
            raise ValueError(
                "Existing manifest has different files. Resume without filenames or choose another manifest."
            )
        if record["api"] != args.api.rstrip("/"):
            raise ValueError("Use the API URL recorded in this manifest.")
    else:
        if not args.pdfs:
            raise ValueError("Supply PDF filenames, or an existing --manifest to resume.")
        record = {
            "api": args.api.rstrip("/"),
            "request_id": uuid.uuid4().hex,
            "papers": [],
            "provider": args.provider,
            "depth": args.depth,
            "cutoff": args.cutoff,
            "undated_cutoff": args.undated_cutoff,
        }
        for filename in args.pdfs:
            path = Path(filename).resolve()
            content = path.read_bytes()
            if not content.startswith(b"%PDF-"):
                raise ValueError(f"Not a PDF: {path.name}")
            record["papers"].append({"path": str(path), "sha256": hashlib.sha256(content).hexdigest()})
        save(manifest, record)
    # Long timeout: uploads are parsed and enriched, and PDF exports built, before the API answers.
    with httpx.Client(base_url=record["api"], timeout=180) as client:
        # Each paper's config is saved as soon as it is uploaded, so a resumed batch skips it;
        # the fixed request_id means a re-sent batch request returns the batch already queued.
        if not record.get("batch_id"):
            for item in record["papers"]:
                if item.get("config"):
                    continue
                path = Path(item["path"])
                content = path.read_bytes()
                if hashlib.sha256(content).hexdigest() != item["sha256"]:
                    raise ValueError(f"Source changed since the manifest was created: {path.name}")
                paper = checked(
                    client.post(
                        "/api/papers",
                        files={"file": (path.name, content, "application/pdf")},
                        data={"enrich": "true"},
                    )
                ).json()
                # Cutoff priority: explicit batch cutoff, then the paper's exact date, then undated_cutoff.
                cutoff = record["cutoff"] or paper.get("suggested_cutoff") or record["undated_cutoff"]
                if not cutoff:
                    raise ValueError(
                        f"No exact date for {path.name}. Set undated_cutoff in the manifest to an explicit review cutoff and resume."
                    )
                basis = (
                    "Explicit batch cutoff"
                    if record["cutoff"]
                    else (
                        paper.get("cutoff_basis")
                        if paper.get("suggested_cutoff")
                        else "Explicit review cutoff; publication date unknown or imprecise"
                    )
                )
                item["config"] = {
                    "paper_id": paper["paper_id"],
                    "cutoff": cutoff,
                    "cutoff_basis": basis or "Detected date",
                    "provider": record["provider"],
                    "analysis_depth": record["depth"],
                    "mode": "live",
                }
                save(manifest, record)
            batch = checked(
                client.post(
                    "/api/batches",
                    json={
                        "request_id": record["request_id"],
                        "analyses": [i["config"] for i in record["papers"]],
                    },
                )
            ).json()
            record["batch_id"] = batch["batch_id"]
            save(manifest, record)
        output = Path(args.output)
        output.mkdir(parents=True, exist_ok=True)
        while True:
            batch = checked(client.get(f"/api/batches/{record['batch_id']}")).json()
            print(json.dumps({"batch_id": batch["batch_id"], "counts": batch["counts"]}), flush=True)
            for item in batch["items"]:
                run_id = item["run_id"]
                target = output / f"{run_id}.json"
                if item["report_ready"] and not target.exists():
                    report = checked(client.get(f"/api/runs/{run_id}/report")).json()
                    save(target, report)
                pdf = output / f"{run_id}{'-combined' if args.include_publication else ''}.pdf"
                if item["report_ready"] and args.pdf and not pdf.exists():
                    response = checked(
                        client.post(
                            "/api/exports/pdf",
                            json={"run_ids": [run_id], "include_publication": args.include_publication},
                        )
                    )
                    pdf.write_bytes(response.content)
            save(output / f"{record['batch_id']}-status.json", batch)
            if batch["finished"] or args.no_wait:
                return batch
            time.sleep(args.poll)


def main():
    """Parse arguments and run the batch. Exits with status 2 when a run failed or is incomplete."""
    parser = argparse.ArgumentParser(
        description="Upload and review manuscripts through PaperChecker's HTTP API"
    )
    parser.add_argument("pdfs", nargs="*")
    parser.add_argument("--api", default="http://127.0.0.1:8001")
    parser.add_argument("--provider", default="gemini")
    parser.add_argument("--depth", choices=["abstract_first", "full_papers", "debug"], default="full_papers")
    parser.add_argument("--cutoff", help="Explicit originality cutoff for all papers")
    parser.add_argument(
        "--undated-cutoff", help="Explicit review cutoff used only when no exact date is detected"
    )
    parser.add_argument("--manifest", default="papercheck-batch.json")
    parser.add_argument("--output", default="papercheck-reports")
    parser.add_argument("--pdf", action="store_true", help="Also download PDF reports")
    parser.add_argument("--include-publication", action="store_true")
    parser.add_argument("--no-wait", action="store_true")
    parser.add_argument("--poll", type=float, default=10)
    args = parser.parse_args()
    args.poll = max(1, args.poll)
    try:
        batch = process(args)
    except (httpx.HTTPError, RuntimeError, ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from None
    if batch["finished"] and any(
        item["status"] != "completed" or item.get("assessment_status") == "incomplete"
        for item in batch["items"]
    ):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
