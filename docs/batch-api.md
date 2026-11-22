# Direct and batch manuscript review

The same analysis used by the interface is available over the local HTTP API. Start the application
with `python -m papercheck.cli launch`. The default API is `http://127.0.0.1:8001`;
interactive documentation is at `/docs` and the machine-readable contract is `/openapi.json`.
Provider credentials are configured on the server. The client does not need an OpenAI key.

## Python client

From the project virtual environment:

```powershell
python -m papercheck.batch Papers_pdf/mariethoz2010g.pdf Papers_pdf/mahmud2014.pdf --provider gemini --manifest batch.json --output reports --pdf
```

For a manuscript with no exact public date, add `--undated-cutoff 2026-09-14` (substitute your chosen
review cutoff). This is recorded as a review cutoff, not a detected publication date. `--cutoff` overrides
the originality cutoff for every paper explicitly. Neither changes an existing report or the PDF.

Use `--pdf --include-publication` to append each original publication after its report.
JSON reports are always saved. Use `--no-wait` to submit and return immediately.

Resume the saved batch without uploading or paying for duplicate analyses:

```powershell
python -m papercheck.batch --manifest batch.json --output reports --pdf
```

The manifest records file paths/hashes, provider, depth, dates, API URL and batch ID, but no API keys.
On resume it uses those recorded settings. Use a different manifest for a new analysis. A missing-date
error leaves the manifest available: set its `undated_cutoff` explicitly and resume. A batch with failed,
interrupted, deleted or scientifically incomplete items returns exit code 2 after saving available reports;
HTTP or input failures return an error. An incomplete report should be inspected, not treated as a verdict.

## HTTP workflow

1. `POST /api/papers`: multipart `file` (PDF) and optional `enrich=true`; returns parsed metadata and `paper_id`.
2. `POST /api/runs`: one `RunConfig`, or `POST /api/batches` with one to 100 configurations:

```json
{
  "request_id": "my-review-batch-001",
  "analyses": [
    {
      "paper_id": "ID_FROM_UPLOAD",
      "cutoff": "2010-11-20",
      "cutoff_basis": "Detected first public release, reviewed by caller",
      "provider": "gemini",
      "mode": "live",
      "analysis_depth": "fast"
    }
  ]
}
```

All items are validated before any are queued. A stable optional `request_id` prevents duplicate jobs
when submission is retried; reusing it with different configurations returns HTTP 409. Jobs share the
existing sequential analysis queue, with bounded internal claim concurrency. Settings are copied at submission.

3. Poll `GET /api/batches/{batch_id}`. It returns `items`, status counts, `report_ready` per item, and
   `finished`. Run statuses are `queued`, `running`, `completed`, `failed`, `interrupted`; a batch also
   reports `deleted` for history entries subsequently removed. Server restarts mark unfinished jobs
   interrupted; they are not silently rerun. To stop an individual queued or running item, call
   `POST /api/runs/{run_id}/stop`. A 202 response means cancellation is in progress; continue polling.
   A user stop ends with `status: interrupted` and a `stop_requested_at` timestamp, retaining completed
   stages in the audit archive. Other items continue. Repeating Stop on a terminal item changes nothing.
4. Fetch `GET /api/runs/{run_id}/report`, or `GET /api/batches/{batch_id}/reports` for available saved reports
   plus unavailable IDs/statuses. Completed processing does not imply a complete scientific assessment:
   inspect `result.assessment_status`, each claim's falsification/demonstration status, and methods status.
5. `POST /api/exports/pdf` accepts `{"run_ids":["RUN_ID"],"include_publication":false}`. One report returns
   PDF; several return a ZIP containing one PDF per run. Export uses saved results and makes no AI calls.

`GET /api/history` supports `limit` and `offset`. `DELETE /api/history` clears terminal run/report/audit
data across the entire history, retaining active jobs, publications, caches and settings. Existing batch
records retain their identifiers and accurately report deleted members. The UI requests confirmation
before clearing; callers of the deletion API are responsible for choosing when to invoke it.

## Scientific output

Version 2.1 reports retain `checker=falsification_v2` and add a separate per-claim `demonstration` and
manuscript-wide `methods` assessment. Originality, falsification and positive evidence have distinct meanings.
Reference relevance scores are preserved. Legacy reports remain readable/exportable and are not reassessed
on load. Exact quotations, PDF locations, available source provenance, unexecuted tests and operational
failures remain explicit; no label means that PaperChecker executed the authors' experiments or proved a claim true.
