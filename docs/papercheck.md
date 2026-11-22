> This is the documentation of the software as it was developed. It mentions example PDFs and evaluation folders that are not part of this repository.

# PaperChecker

A local research assistant for **falsifiable scientific claims, inspectable evidence and original contributions**. Upload a searchable PDF, check the detected publication date and originality cutoff, and choose Gemini or another supported AI provider. An OpenAI key is optional.

New reports use `falsification_v2`: scoped falsifiers, counterevidence, supporting evidence, proposed unexecuted tests and explicit operational status. The approach page contains all sources and explains the literature and philosophical foundations; it remains available when the backend is offline. PaperChecker supports reviewers and does not infer author motives, detect AI authorship, score researchers or decide publication acceptance.

## Quick start on Windows

Python 3.12 or newer is required. Run these commands in this project folder:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Put your credentials in `.env`. It is excluded from Git, reports and audit exports. For Gemini:

```dotenv
GEMINI_API_KEY=your-key-here
PAPERCHECK_GEMINI_MODEL=gemini-3.5-flash
PAPERCHECK_GEMINI_EMBEDDING_MODEL=gemini-embedding-001
```

Launch the two local services:

```powershell
.\Start-PaperCheck.cmd
```

Open **http://127.0.0.1:8501**. The API and interactive API documentation are at http://127.0.0.1:8001/docs. Both services bind to localhost. The launcher prints the process IDs and keeps logs in `.papercheck/launcher/`. `Stop-PaperCheck.cmd` stops only the processes recorded by this launcher. The native launcher works when PowerShell script execution is disabled; it does not change system execution policy. You can also invoke `.\.venv\Scripts\papercheck.exe launch` and `papercheck.exe stop` directly. The `.ps1` alternatives remain available on systems that permit them.

Alternatively, use two terminals:

```powershell
.\.venv\Scripts\papercheck.exe serve
```

```powershell
.\.venv\Scripts\papercheck.exe ui
```

On macOS/Linux, use `python3 -m venv .venv`, `source .venv/bin/activate`, `pip install -e '.[dev]'`, and then `papercheck serve` / `papercheck ui` in separate terminals.

`requirements.lock` records the exact Windows/Python 3.12 environment used for verification. To reproduce it, install that file before `pip install -e .`.

## Choose a model provider

Open **AI providers and API keys** in the sidebar. Choose Gemini, OpenAI, Anthropic/Claude, DeepSeek, Mistral, or another OpenAI-compatible server (for example a local model), enter a model ID and API key, and save. New analyses use the configuration immediately. "Remember on this computer" saves it in the Git-ignored `.env`; otherwise it lasts until the backend stops. Blank key fields keep existing credentials. Running jobs retain their starting configuration. Keys never appear in health responses or report exports.

**Literature databases (optional)**, in the same sidebar, stores a contact email for Crossref (`CROSSREF_MAILTO`) and an OpenAlex API key (`OPENALEX_API_KEY`). Without the email, Crossref's public pool allows one request per second; with it, searches use the faster polite pool. Without a key, OpenAlex allows roughly 100 searches per day.

| Provider | Required configuration | Default models |
|---|---|---|
| Gemini | `GEMINI_API_KEY` | `gemini-3.5-flash`, `gemini-embedding-001` |
| OpenAI | `OPENAI_API_KEY` | `gpt-5.6-luna`, `text-embedding-3-small` |
| Anthropic | `ANTHROPIC_API_KEY`, optional `PAPERCHECK_ANTHROPIC_MODEL` | `claude-haiku-4-5`; lexical ranking |
| Other hosted providers | Sidebar model and API key; stored in `PAPERCHECK_EXTRA_PROVIDERS` | Editable provider presets |
| OpenAI-compatible | `PAPERCHECK_COMPATIBLE_BASE_URL`, `PAPERCHECK_COMPATIBLE_MODEL`; optional `PAPERCHECK_COMPATIBLE_API_KEY` | Explicitly configured models |

For another server, set its base URL including `/v1`, its language model, and optionally `PAPERCHECK_COMPATIBLE_EMBEDDING_MODEL`. It must support chat completions with JSON object mode. The schema is included in the prompt and responses are validated locally. Mistral also receives the schema as a strict `json_schema` response format; an endpoint that rejects it is retried in JSON object mode. Anthropic uses its native Messages API with structured output, not the OpenAI adapter. Compatibility varies by server; incompatible outputs are reported as failures. An unavailable embedding model activates a disclosed lexical/component ranking fallback. Language-model failures never become fabricated scientific results.

### Choosing a model (October 2026)

A five-claim analysis makes about 20 model calls: roughly 350,000 input and 30,000-50,000 output tokens, with single requests up to about 50,000 tokens.

| Option | Key | Approximate cost per analysis | Suggested use |
|---|---|---|---|
| Gemini `gemini-3.1-flash-lite` | Free from Google AI Studio, no card | Free (about 50 analyses/day), or about $0.16 paid | Default and tests |
| Gemini `gemini-3.8-flash` | Same key | Free with tighter limits | Real reviews |
| Mistral `mistral-small-latest` | Free Experiment plan, no card (about 1 billion tokens/month, about 1 request/s) | Free, or about $0.08 paid | Second free option |
| DeepSeek `deepseek-flash` | Paid | About $0.16 (about $0.08 off-peak) | Cheapest strong paid option |
| OpenAI `gpt-5.6-luna` | Paid | About $0.12 | Cheap paid option |
| Anthropic `claude-haiku-4-5` | Paid | About $0.58 | Comparison runs |

Free tiers of Gemini and Mistral may use submitted text for training (Mistral offers an opt-out in its admin console). Use a paid key for confidential, unpublished manuscripts. Groq, xAI and OpenRouter are no longer offered: Groq's free tier allows only 8,000 tokens per minute (less than one PaperChecker request), xAI offers only one-time credit, and OpenRouter's free models failed this pipeline's structured output in September 2026 tests. Reports made with them remain readable. Prices and limits change; check the provider before relying on them.

The UI runs **Full papers** by default. A collapsed **Advanced** section sets the claims assessed (1-12, default 5), the sources per claim
(**Auto** by default: 4 per claim, plus up to two targeted documents for claims lacking published
evidence; or a fixed 1-30), **Abstracts only** (the Abstract first depth), **Debug** and **Demo mode**.
Through the API, an omitted `sources_per_claim` also means Auto, and an omitted `max_claims` means 5
(CLI: `--claims`).
Abstract first retains manuscript quotations, nearby assumptions and definitions. It starts external
assessment with abstracts, reserving up to two of the per-claim source slots for targeted published
passages (at least one initial slot). At most two targeted documents and 30 retrieval seconds are allowed
per unresolved claim, with retrieval concurrency two. Previously selected sources can be read in full
without using another distinct-source slot. Directly cited sources and matched local PDFs are preferred;
explicitly declared synthetic test documents are excluded from the literature pool. The optional general
LLM assessment is a separate second opinion and never supplies evidence. Contradictions still require
located, relevant published evidence.
The audit, UI and PDF retain fallback provenance and evidence-validation diagnostics. OpenAlex credentials
are optional; the settings panel reports when no key is configured.

Claims are identified in one model call. Bibliography lookup,
local indexing, methods review and reference relevance overlap independent work. HTTP requests are
coalesced and share provider rate-limit state; document parsing and model inputs use versioned caches.
Gemini's SDK retry layer is disabled so the application's three attempts are the actual limit, not a
nested multiplication of retries. Model audits record attempts, durations, cache hits and backoff.

Saved reports keep their recorded depth. New runs given the retired Fast or Balanced depth run as Full papers. Ultrafast (CLI/API only) is an abstracts-only scope, like Debug without its one-claim limit: it extracts located claims across the manuscript, saves their falsifiers, and searches earlier literature plus later counterevidence. It uses up to two originality strategies and one validity strategy, a 50-candidate search pool, and up to six abstract comparisons per claim. Listed references and later citing works supplement searches. Only abstracts are used as assessment evidence; no source PDFs, page images, embeddings or detailed methods review are requested. Candidates without abstracts remain visible but cannot support an assessment. The manuscript claims define the assessment targets; repeating them is not supporting evidence. Reports and PDFs explicitly carry `review_scope: abstracts_only`. Abstract omissions do not establish scientific flaws, and many details require a deeper review.

Full papers uses lexical and claim-component ranking (no embedding calls), retrieves accessible PDFs within the source limit, and reads up to sixteen distinct page images per analysis, at most four per claim. Each claim assessment sees at most four passages per source and about 24,000 characters of external evidence. Bibliography matches, locally supplied PDFs and later citing works supplement retrieval. Originality uses only earlier evidence; validity can use literature through the review date. Accessible PDF candidates are prioritized, with up to twice the successful-document budget in retrieval attempts for backfilling failures.

Claim identification lists up to 12 assertions in one call, independently of the detailed-assessment budget (5 by default, so a reviewer can double-check each one). Debug identifies one. Located scope, assumption, qualification, definition and repetition passages accompany each claim; different scopes are not merged by text similarity. Main contributions with a valid falsification plan and distinct quotations are selected across contribution groups; other identified claims are only counted in the report (they stay in the audit record), with no scientific verdict. Reports are kept short: each claim shows its verdict, quotation, rationale, at most two key evidence quotations, a proposed test, citation support and the closest earlier work; the full evidence trail sits under **Details** in the interface and in the JSON/audit archive. Manuscript/model/prompt-specific inventories are reusable across source budgets, evidence depths, originality cutoffs and review dates; debug has a separate cache. Each testable claim is reviewed independently; proposed contradictions and overstatements receive a second review of scope, evidence and test strength. At most two claim reviews run concurrently. Exact quotations and image identities are validated; a near-identical quotation (spacing or punctuation slips) is matched to the exact source text, and otherwise one evidence-repair attempt is made. A "No counterevidence found" finding that itself reports a missing decisive test or an unresolved material methods concern is reported as "Further testing required". Transient provider errors have bounded retries; exhausted service calls yield incomplete assessments without scientific verdicts. PDF lookups have a 60-second budget. The live view and final report show total analysis duration. Queue time, request attempts and overlapping stage intervals remain in the audit.

Gemini, native OpenAI and Anthropic support selected labeled page images. Compatible endpoints have no declared vision capability and explicitly retain pending visual checks. Image hashes participate in model cache keys; binary images and credentials are excluded from model audit JSON. Search coverage and model accuracy remain limited.

The local Gemini pilot was also tested with `gemini-3.1-flash-lite`, which can be selected in the sidebar. Availability and quota depend on the account. The saved local configuration uses this working model; the generic configuration defaults remain editable.

Gemini uses the Google GenAI SDK; OpenAI uses the Responses API. Relevant vendor references: [Gemini structured outputs](https://ai.google.dev/gemini-api/docs/structured-output), [Gemini embeddings](https://ai.google.dev/gemini-api/docs/embeddings), [OpenAI structured outputs](https://developers.openai.com/api/docs/guides/structured-outputs). Override model names when your account's availability changes.

Live mode sends selected manuscript text, source evidence and relevant page images to the selected model provider. Literature services receive search queries and metadata identifiers. The application keeps original PDFs, extracted text, model requests, outputs and reports on your computer. Configure cloud-provider data settings as appropriate for your manuscripts.

### Microsoft 365 Copilot eligibility

Microsoft 365 Copilot is not yet a connected provider in PaperChecker. As checked on 14 September 2026, Microsoft's [Copilot Chat API (preview)](https://learn.microsoft.com/en-us/microsoft-365/copilot/extensibility/api/ai-services/chat/overview) requires the paid Microsoft 365 Copilot add-on licence; ordinary Copilot Chat access included with an education account does not qualify. The API is included at no extra cost for users with that add-on. [UNIL's public service description](https://wp.unil.ch/iaunil/en/microsoft-copilot-a-secure-ai-language-model-available-at-unil/) describes its institution-wide offering as Microsoft 365 Copilot Chat; it does not establish any individual user's paid add-on entitlement.

A future connection would use an Entra app registration and delegated Microsoft sign-in, rather than an API key. The [current API permissions](https://learn.microsoft.com/en-us/microsoft-365/copilot/extensibility/api/ai-services/chat/copilotconversation-chat) include access to files, mail, chats and other work-account resources, so university IT involvement may be necessary. It is a beta API, and Microsoft does not support production use of beta endpoints. Its text responses would need PaperChecker's existing JSON and evidence validation; compatibility and review quality would require testing.

To check the licence, sign in to Microsoft 365 and inspect the label below your name. Microsoft documents **M365 Copilot (Premium)** as indicating the add-on, while **Copilot Chat (Basic)** and **M365 Copilot (Basic)** do not. See [Microsoft's licence identification guide](https://support.microsoft.com/en-us/microsoft-365-copilot/what-copilot-license-do-i-have).

## Demo and command-line use

Demo mode is fully offline and requires no API credentials. The built-in demonstration contains three synthetic claims. Uploaded PDFs can also use demo mode, but its keyword extraction and synthetic prior papers are **not scientific assessments**. Demo claim findings are explicitly unassessed, and demo reference scores are illustrative heuristics, not scientific assessments.

```powershell
.\.venv\Scripts\papercheck.exe demo
.\.venv\Scripts\papercheck.exe check Papers_pdf\mahmud2014.pdf --cutoff 2014-03-21 --provider gemini
.\.venv\Scripts\papercheck.exe check Papers_pdf\straubhaar2011.pdf --cutoff 2011-03-16 --mode demo
```

The CLI prints the saved report path. Use the browser's saved-analysis selector to inspect reports. A missing or imprecise publication date requires a cutoff. Publication metadata may miss preprints: confirm the **earliest public version**, not the received/accepted date. The Mahmud example uses the accepted article's online-publication date printed in the PDF.

The left panel is the single place to choose the provider and model. The main analysis form shows a read-only summary of that selection. With a saved key, changing the sidebar selection applies directly to the next analysis; Save provider stores credentials and optionally remembers the default. Each submitted run stores its provider and model, so subsequent setting changes do not alter queued jobs or saved reports. `PAPERCHECK_PREFERRED_PROVIDER` stores the remembered default. Reports show the provider and model actually used.

Saved keys appear as password dots in settings; the eye icon reveals the selected key. The local settings UI loads individual credentials through a loopback-only, non-cacheable endpoint; general status responses, reports and audit files exclude credentials.

## How the pipeline works

1. **Parse:** PyMuPDF extracts blocks, page numbers, bounding boxes, raw text and normalized text. Layout heuristics handle columns, repeated margins, headings and reference blocks. Claim locations are derived from verified text spans, not generated page numbers. No OCR is included.
2. **Identify claims and record falsifiers:** Read bounded excerpts across pages and sections, including long-block tails. Identify author assertions, hypotheses and adopted assumptions; exclude cited-only/background assertions and document organization. Preserve atomic subclaims and contribution groups, exact assertion/context quotations and independent falsifiers. Text coverage is disclosed and does not guarantee exhaustive identification. Select the detailed-assessment subset separately; the report counts the rest.
3. **Search two windows:** Search earlier work for originality and later counterevidence for validity. Use OpenAlex/Crossref, available citing works, reference matches and the locally supplied `Papers_pdf` collection. Retain query provenance. Search and metadata stages have bounded time budgets; incomplete retrieval is disclosed.
4. **Filter and rank:** Exclude the manuscript and linked versions from external evidence. Strictly pre-cutoff candidates alone enter originality comparisons. Rank validity evidence independently. Missing dates never establish historical priority.
5. **Retrieve and inspect:** Prioritize matched local PDFs and accessible full text, backfill failed links within the retrieval budget, and validate document identity and dates. A later PDF version cannot enter an originality comparison. Read selected material passages and relevant labeled page images within the per-analysis caps above.
6. **Assess:** Review each claim against its saved falsifier, test quality, auxiliary assumptions and counterevidence. Validate quotations and image IDs. Recheck negative findings and the strength of apparent corroboration. Report Contradicted, Overstated, No counterevidence found in evidence examined, or Further testing required; unclear/non-empirical claims and service failures have separate statuses. Proposed tests remain unexecuted. There are no new numerical claim-truth scores.
7. **Originality and references:** Retain the separate conservative originality comparisons and reference-relevance scores. Missing earlier work never proves novelty. Reference review uses exact citing sentences and identified source abstracts, with explicit heuristic/unassessed fallbacks when necessary.
8. **Report:** Save versioned findings, evidence, model/prompt identifiers, image metadata, operational completeness and duration. Existing legacy reports preserve their original classifications and numbers. Export the saved report alone or followed by the original publication.

## Architecture and interfaces

`papercheck` contains shared Pydantic contracts, a storage layer, replaceable providers, independent services, a `NoveltyChecker` orchestration, FastAPI, a Streamlit client, and a CLI. `PaperChecker.run(ParsedPaper) -> CheckResult` is the extension point for later independent checkers. `LanguageModel.structured(...)`, `Embeddings.embed(...)`, `LiteratureProvider.search(...)`, and `PDFParser.parse(...)` define provider boundaries.

| Model group | Stored information |
|---|---|
| `ParsedPaper`, `TextChunk`, `Location`, `Reference` | Metadata, raw/normalized text, 1-based PDF pages, section/block IDs, bounding boxes, verified character spans, raw reference blocks |
| `Claim`, `ClaimComponents`, `SearchQuery` | Verbatim and normalized claims, claim type, explicit/implicit status, structured scope and query strategy |
| `Candidate`, `PublicationDate`, `Retrieval` | Bibliography, identifiers, date range/precision/source, eligibility, abstracts, OA URLs, each retrieving query/API/time |
| `EvidenceSource`, `Comparison` | Exact source text, PDF hash/page, version-date status, controlled relation, overlap dimensions, validated quotes and limitations |
| `ClaimAssessment`, `RunState`, `RunReport` | Classification, confidence, evidence coverage, uncited warnings, progress, configuration and paper summary |

All API and artifact models reject unexpected fields. New reports and manifests carry schema version `2.0` and checker `falsification_v2`; legacy `1.0` reports remain readable.

| Endpoint | Purpose |
|---|---|
| `GET /api/health` | Service status and non-secret provider configuration |
| `POST /api/providers/configure` | Provider, model, password key, optional base URL and remember flag; takes effect for new runs |
| `POST /api/papers` | Multipart `file`, optional `enrich` flag; return parsed paper |
| `GET /api/papers/{id}` | Parsed metadata and located text |
| `GET /api/papers/{id}/pdf` | Original document |
| `GET /api/papers/{id}/pages/{page}?chunk_id=...` | Rendered page with optional highlighted block |
| `POST /api/runs` | JSON `paper_id`, `cutoff`, `mode`, `provider`, optional `model`, `cutoff_basis`, `analysis_depth` (`abstract_first`, `full_papers` or `debug`), `max_claims` (1-12, default 5), `sources_per_claim` (omitted = Auto) and `general_review` (default false); return queued run |
| `GET /api/runs`, `GET /api/runs/{id}` | History and progress |
| `POST /api/runs/{id}/stop` | Stop a queued or running analysis; repeated requests are safe, and completed reports remain unchanged |
| `GET /api/runs/{id}/report` | Complete structured report |
| `GET /api/runs/{id}/artifacts` | ZIP of JSON audit artifacts, including unfinished stages |
| `GET /api/runs/{id}/sources/{source_id}/pdf` or `/page` | Download prior PDF or inspect its highlighted evidence page |

The backend runs one queued analysis at a time. A single separate process handles PyMuPDF calls. SQLite stores the run index; JSON and content-addressed PDF files store artifacts. No Redis, vector database, Node runtime or distributed worker is required. Restarted, unfinished server jobs are marked interrupted rather than silently rerun with duplicate API charges. Use one backend process; complete command-line jobs before restarting the backend.

**Stop analysis** is available in the live progress view and when opening an active run from Previous analyses. Queued runs are removed from execution; running tasks cancel their pending work and close connections. The queue continues with the next analysis. Saved stages and timing remain available in the audit ZIP, and history labels the run stopped. The API uses `status: interrupted` with `stop_requested_at` to distinguish a user stop from a server interruption; a 202 response means cleanup is still in progress. Stopping cannot recall a request already sent to a remote provider, which may finish or be billed remotely. Stopped runs are not resumed automatically or presented as complete scientific reports.

## Auditability and limits

Data lives in `.papercheck/` by default; change `PAPERCHECK_DATA_DIR` if needed. The directory contains `runs/<run_id>/`, `documents/<sha256>.pdf`, `papers/`, caches, a SQLite index and logs. Keep the active SQLite data directory on a local disk; avoid simultaneously accessing it from multiple computers through a synchronized folder.

Each run records its exact manuscript hash, cutoff, provider/model identifiers, prompt version, dependency versions, queries, response snapshots, selected comparison inputs, comparisons, ranking scores and final assessments. HTTP results are cached for 24 hours. Language-model outputs and embeddings are cached by input and model. Reopening a saved report reproduces that record; a fresh search/model invocation is not guaranteed to produce identical results. The JSON ZIP includes quoted/extracted evidence; stored PDFs can be downloaded separately. Credentials are excluded.

PDF parsing remains heuristic. Reference entries may span several blocks, equations may be imperfectly extracted and only selected figures are visually inspected, and scans are rejected with an OCR explanation. Date precision and downloaded-version uncertainty are explicit. Full-text comparisons use selected passages, not an exhaustive reading. “Not found in references” is a search result, not proof of omission. A topically relevant paper can still have insufficient evidence for a contribution comparison.

PDF upload, citation metrics and contextual reference relevance are implemented. DOI-only submission, OCR, exhaustive verification of every cited full text, statistics, integrity/reproducibility checkers, user accounts, public hosting and benchmark-grade accuracy remain outside scope. Bibliography splitting and citation matching are heuristic: numbered brackets/ranges and author–year citations are supported; ambiguous names, unusual styles and image-only text need human inspection.

## Pages, history and PDF exports

The sidebar has **About Paper Checker** for purpose and credits to Grégoire Mariethoz, UNIL and GAIA Lab, **The approach** for the method and all sources, and **Analysis** containing **New Analysis**, **Previous analyses**, and **Current Analysis** when an analysis is available. Current Analysis returns to its progress or finished report after navigation, including after opening a new upload form. History is paginated and supports selections across pages. Above the table, **Delete**, **Export report only** and **Export report + publication** act on checked rows. Export buttons generate the download directly; Delete confirms the selected count before removing terminal runs. Failed or interrupted runs without reports can be selected for deletion but cannot be exported. One selected report produces a PDF; multiple reports produce a ZIP with a separate PDF for each analysis. Combined files place the report first, preserve the original publication pages and add bookmarks. Exports require no AI call and faithfully label legacy and incomplete reports. If an original PDF is missing, report-only export remains available.

**Clear previous analyses**, under the separate **All history** expander above the table, requires a second confirmation showing the count. It removes every completed, failed and interrupted run, its report and per-run audit files, including records beyond the old 100-item history limit. Active/queued runs, uploaded papers, reusable source caches and settings are retained. Deletion failures are reported; no history is cleared automatically during installation.

New API routes: `GET /api/history?limit=25&offset=0` (items and counts), `GET /api/current-analysis` (active analysis, otherwise latest submitted run), `DELETE /api/history` (all finished runs without a body, or only selected IDs with `{"run_ids": ["id"]}`; returns deleted/failed/retained IDs), and `POST /api/exports/pdf` with `{"run_ids": ["id"], "include_publication": false}`. Exports accept up to 100 IDs and return one PDF or a ZIP. Existing routes and saved report formats remain readable.

PDF rendering uses ReportLab with embedded Unicode fonts and pypdf for assembly. Windows uses Arial; Linux prefers DejaVu Sans, with ReportLab's bundled Vera as a fallback. The supplied publication is never edited. PDF page references distinguish the publication and other source documents from report pagination.

## Tests and evaluation

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check papercheck tests
```

Tests use isolated data directories and blank credentials. They cover PDF locations, the four local pilot documents when present, date precision, self-exclusion, retrieval provenance, evidence validation, conservative assessments, Gemini contracts, ranking, API lifecycle and archive export. Live smoke checks are separate from the offline suite.

`evaluation/` contains templates for the four pilot PDFs, which remain untouched in `Papers_pdf/`. Add human-reviewed claims and known prior DOIs, then run:

```powershell
.\.venv\Scripts\papercheck.exe evaluate evaluation\mahmud2014\ground_truth.json .papercheck\runs\RUN_ID\report.json --output evaluation\results\mahmud2014.json
```

The evaluator measures claim matching, retrieval recall, recall@25, nDCG@25, originality agreement, allowed-verdict agreement and falsifier presence. Unreviewed templates and demo reports are never scored as ground truth.

## Citation metrics and interface toolbar

Published manuscripts are matched by DOI (or a strong title match followed by DOI). Reports and upload previews show separate Crossref and OpenAlex citation counts, retrieval dates and source links. OpenAlex annual counts, FWCI and citation percentile appear when available. Counts are never added across databases and do not influence claim truth or reference relevance. Missing metrics are unavailable, not zero. See [OpenAlex works](https://help.openalex.org/data/works/).

The former Deploy button belongs to Streamlit's cloud publishing workflow. The briefly changing bicycle/wheelchair/running icon is its animated "Running" indicator. The local interface hides both and displays persistent, readable analysis progress. See [Streamlit toolbar configuration](https://docs.streamlit.io/develop/api-reference/configuration/config.toml).

Reference relevance is available as a table, per-reference citation excerpts with PDF highlighting, CSV, report JSON and the audit ZIP. Saved v1 reports remain readable; start a new analysis to obtain the new assessments.

Provider protocol references: [Anthropic structured outputs](https://platform.claude.com/docs/en/build-with-claude/structured-outputs), [DeepSeek API](https://api-docs.deepseek.com/), [Mistral structured outputs](https://docs.mistral.ai/capabilities/structured-output/custom_structured_output/), [Gemini low-latency thinking](https://ai.google.dev/gemini-api/docs/whats-new-gemini-3.5).

The [independent Gemini pilot review](evaluation/mahmud2014/gemini_quality_review.md) compares all five extracted claims and twelve reference assessments against a separate manuscript reading. It records overconfidence and scope errors, the parser repairs they exposed, and the limits of validation on a single paper. It is not expert-reviewed ground truth.

The falsification regression reading and live-run comparison are recorded in `evaluation/falsification_v2/`. These two papers do not establish benchmark-grade accuracy across disciplines.


Direct and resumable batch processing: see [the batch API guide](docs/batch-api.md).

Google Gemini uses a free-tier Model ID dropdown from the documented text-generation catalogue. **Refresh Gemini models** checks the saved key against Google's model-list API and keeps only documented free-tier entries available to that account. This is separate from generation quota and billing tier: a free-tier model can still incur charges in a paid-tier project. The bundled catalogue is available without credentials or a network connection; its pricing-check date is displayed.
