"""Streamlit user interface: a thin client of the local FastAPI backend (api.py).

Left panel: About pages and Settings (analysis navigation, literature databases, AI providers).
Main panel: steps 1 Upload, 2 Read and 3 Analyze, run progress, the report view and previous analyses.
All analysis and durable run state live in the backend; st.session_state only holds per-browser UI state.
"""

import hashlib
import json
from datetime import date
from pathlib import Path
from urllib.parse import urlsplit

import httpx
import streamlit as st

from papercheck.demo_document import demo_pdf
from papercheck.report_digest import VERDICT_ORDER, claim_name, reference_name
from papercheck.report_labels import COLORS, CONCERN_LEGEND, concern_level, status_color
from papercheck.settings import PROVIDER_NAMES, Settings, provider_label

SETTINGS = Settings()
# Base URL of the FastAPI backend; every backend call below goes through request() or this URL.
API = SETTINGS.api_url.rstrip("/")


def request(method: str, path: str, **kwargs):
    """Call the backend and return the httpx response; raise RuntimeError with the API's error detail."""
    # A synchronous request prevents Streamlit from processing navigation until
    # it returns. Long operations explicitly opt in below; normal page reads
    # must fail promptly if the backend is unresponsive.
    kwargs.setdefault("timeout", 10)
    response = httpx.request(method, API + path, **kwargs)
    if response.is_error:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        raise RuntimeError(str(detail))
    return response


def link(label, url, **kwargs):
    """Show a link button, only for http(s) URLs (stored URLs come from external metadata)."""
    if urlsplit(url or "").scheme in {"http", "https"}:
        st.link_button(label, url, **kwargs)


def reset():
    """Forget the uploaded paper, current run and cutoff held in st.session_state (for a new analysis)."""
    for key in ("paper", "current_run", "report", "uploaded_digest", "cutoff"):
        st.session_state.pop(key, None)


def colored_status(label):
    """Return the label as bold Streamlit markdown in its verdict colour."""
    # Streamlit's orange theme color is an accessible amber/yellow warning.
    return f":{status_color(label)}[**{label}**]"


def render_metrics(paper):
    """Show the citation counts received by the uploaded paper (Crossref/OpenAlex), in an expander."""
    metrics = paper.get("citation_metrics", [])
    if not metrics:
        st.caption("Citation metrics: no verified database match is available for this manuscript.")
        return
    with st.expander("Citations received by this publication", expanded=False):
        cols = st.columns(max(2, len(metrics)))
        for col, item in zip(cols, metrics, strict=False):
            col.metric(
                f"Citations received · {item['provider']}",
                item.get("cited_by_count") if item.get("cited_by_count") is not None else "Unavailable",
            )
            col.caption(f"Retrieved {item['retrieved_at'][:10]}")
            if item.get("fwci") is not None:
                col.write(f"Field-weighted citation impact: {item['fwci']:.2f}")
            if item.get("citation_percentile") is not None:
                col.write(f"Citation percentile: {item['citation_percentile']:.1f}")
            link("Database record", item["source_url"])
            years = sorted(item.get("counts_by_year", []), key=lambda row: row["year"])
            if years:
                st.bar_chart(years, x="year", y="cited_by_count", height=180)
        st.caption(
            "These counts show other publications citing this paper, not the references in its bibliography. "
            "Zero means no citing publications indexed in that database at retrieval time. "
            "Counts differ by database and retrieval date. Citation impact does not establish correctness or novelty."
        )


def literature_settings(health):
    """Settings form for the Crossref contact e-mail and the OpenAlex API key.

    Reads the stored values from the backend and saves changes there; the result message is kept in
    st.session_state.provider_notice so it survives the rerun.
    """
    with st.expander("Literature databases (optional)", expanded=False):
        stored = request(
            "POST", "/api/literature/credentials", headers={"X-PaperChecker-Settings": "local-ui"}
        ).json()
        with st.form("literature_form"):
            email = st.text_input(
                "Contact email for Crossref",
                value=stored["email"],
                help="Sent with Crossref requests only. It moves searches to Crossref's polite pool "
                "(about 10 requests per second instead of 1), so literature searches finish sooner.",
            )
            key = st.text_input(
                "OpenAlex API key",
                value=stored["openalex_api_key"],
                type="password",
                help="Free key that raises OpenAlex's daily allowance (about 100 searches per day without "
                "one). The saved key is masked; use the eye icon to reveal it.",
            )
            remember = st.checkbox("Remember on this computer", value=True, key="literature_remember")
            saved = st.form_submit_button("Save literature settings")
        link("OpenAlex API access", "https://help.openalex.org/api/llm-quick-reference/")
        if saved:
            try:
                response = request(
                    "POST",
                    "/api/literature/configure",
                    json={"email": email, "openalex_api_key": key, "remember": remember},
                )
            except RuntimeError as exc:
                st.error(str(exc))
            else:
                st.session_state.provider_notice = response.json()["message"]
                st.rerun()


def provider_settings(health):
    """Settings for the AI provider, model and API key; return {"provider", "model", "ready"}.

    The chosen provider and model are mirrored in st.session_state ("selected_provider",
    "*_selected") so they persist when Streamlit drops the state of widgets that are not shown.
    "ready" is true when a model is chosen and the key (or, for a compatible endpoint, the URL) is saved.
    """
    literature_settings(health)
    # Open only while the chosen provider still needs a key, to keep the sidebar short.
    selected = st.session_state.get("selected_provider", health["default_provider"])
    expanded = not health["providers"].get(selected, {}).get("key_configured")
    with st.expander("AI providers and API keys", expanded=expanded):
        st.session_state.setdefault(
            "configure_provider", st.session_state.get("selected_provider", health["default_provider"])
        )
        if st.session_state.configure_provider not in PROVIDER_NAMES:  # a provider no longer offered
            st.session_state.configure_provider = (
                health["default_provider"] if health["default_provider"] in PROVIDER_NAMES else "gemini"
            )
        provider = st.selectbox(
            "AI provider",
            list(PROVIDER_NAMES),
            format_func=PROVIDER_NAMES.get,
            key="configure_provider",
        )
        st.session_state.selected_provider = provider
        info = health["providers"].get(provider, {})
        credential_owner = provider
        stored_key = request(
            "POST",
            f"/api/providers/{provider}/credential",
            headers={"X-PaperChecker-Settings": "local-ui"},
        ).json()["api_key"]
        # When the stored key changes (e.g. after saving), drop the widget's old value so the
        # masked field shows the stored key rather than what was typed before.
        key_widget = f"provider_key_{credential_owner}"
        loaded_key = f"loaded_key_{credential_owner}"
        if st.session_state.get(loaded_key) != stored_key:
            st.session_state.pop(key_widget, None)
        st.session_state[loaded_key] = stored_key
        if provider == "gemini":
            refresh = st.button("Refresh Gemini models", key="gemini_refresh")
            try:
                catalogue = request(
                    "GET", "/api/providers/gemini/free-models", params={"refresh": refresh}
                ).json()
            except (httpx.HTTPError, RuntimeError) as exc:
                # The account check failed: show why and fall back to the documented free-tier list.
                st.warning(str(exc))
                catalogue = request("GET", "/api/providers/gemini/free-models").json()
            options = [m["id"] for m in catalogue["models"]]
            current = st.session_state.get("gemini_model_selected", info.get("model"))
            # Clear a choice that is no longer in the catalogue, so the selectbox does not fail.
            if st.session_state.get("gemini_model_choice") not in options:
                st.session_state.gemini_model_choice = current if current in options else None
            model = st.selectbox(
                "Model ID",
                options,
                index=None,
                key="gemini_model_choice",
                placeholder="Choose a free-tier Gemini model",
            )
            st.session_state.gemini_model_selected = model
            st.caption(catalogue["notice"])
            st.caption(f"[Google pricing]({catalogue['source']}) · Checked {catalogue['pricing_checked_at']}")
        else:
            model_key = "configured_model_" + provider
            st.session_state.setdefault(
                model_key, st.session_state.get(model_key + "_selected", info.get("model", ""))
            )
            model = st.text_input("Model ID", key=model_key).strip()
            st.session_state[model_key + "_selected"] = model
        with st.form("provider_form_" + provider):
            key = st.text_input(
                "API key",
                value=stored_key,
                type="password",
                key=key_widget,
                help="The saved key is masked. Use the eye icon to reveal it. Replace it to update the key; leave blank to keep it. Keys are excluded from reports and audit files.",
            )
            base_url = (
                st.text_input("API base URL", value=info.get("base_url", ""))
                if provider == "compatible"
                else ""
            )
            remember = st.checkbox("Remember on this computer", value=True, key="provider_remember")
            saved = st.form_submit_button("Save provider", disabled=not model)
        if saved:
            response = request(
                "POST",
                "/api/providers/configure",
                json={
                    "provider": provider,
                    "model": model,
                    "api_key": key,
                    "base_url": base_url,
                    "remember": remember,
                },
            ).json()
            st.session_state.provider_notice = response["message"]
            st.rerun()
        st.caption(
            "New analyses use the provider and model selected here. Saved keys stay in the local .env file; "
            "unremembered keys last until the backend stops."
        )
    return {
        "provider": provider,
        "model": model,
        "ready": bool(
            model and (info.get("base_url") if provider == "compatible" else info.get("key_configured"))
        ),
    }


def render_references(report, show_heading=True):
    """List every bibliography entry with its relevance score, rationale and citing passages.

    "Show citation in PDF" fetches a rendered page image (with the citing block highlighted) from the backend.
    """
    references = report["result"].get("references", [])
    if show_heading:
        st.subheader(f"References and relevance ({len(references)})")
    if not references:
        st.info(
            "Reference relevance was not assessed in this saved report. Run a new analysis to include it."
        )
        return
    st.caption(
        "1 = unrelated; 50 = mixed/background relevance; 100 = central support. Estimates use the citation context. Green: 70-100; amber: 40-69; red: 1-39. Heuristic scores need review; unassessed references have no displayed score. Relevance colors describe citation fit, not truth; a low score alone does not establish an unjustified citation."
    )
    st.caption(
        "General relevance to the paper, not a check of any one claim -- see a claim's own \"Citation support\" for whether *its* citation actually backs it up."
    )
    for item in references:
        ref = item["reference"]
        title = item.get("source_title") or ref.get("title") or ref["raw_text"]
        score = item["relevance_score"]
        color = "green" if score >= 70 else "orange" if score >= 40 else "red"
        score_label = (
            ":gray[Not assessed]" if item["score_method"] == "unassessed" else f":{color}[{score}/100]"
        )
        reference_label = reference_name(ref["reference_id"])
        with st.expander(f"{reference_label} | {score_label} | {title}"):
            st.text(ref["raw_text"])
            st.write(item["rationale"])
            st.caption(f"Assessment: {item['score_method']} · Role: {item['role']}")
            for warning in item["limitations"]:
                st.caption(warning)
            link("Cited source", item.get("source_url"))
            if item.get("source_abstract"):
                st.text(item["source_abstract"])
            for quote in item.get("evidence", []):
                st.text(quote["source_text"])
                st.caption("Verified source: " + quote["source_id"])
            for context in item["contexts"]:
                loc = context["location"]
                st.markdown(f"**Cited on page {loc['page']} · {loc['section']}**")
                st.text(context["text"])
                if st.button(
                    "Show citation in PDF", key=f"reference-{report['run']['run_id']}-{context['context_id']}"
                ):
                    rendered = request(
                        "GET",
                        f"/api/papers/{report['paper']['paper_id']}/pages/{loc['page']}",
                        params={"chunk_id": context["chunk_id"]},
                    )
                    st.image(rendered.content)


def render_claim_context(claim):
    """Show how the claim was identified: assertion kind, attribution, context quotations and notes."""
    if claim.get("assertion_kind"):
        st.caption(
            "Assertion: "
            + claim["assertion_kind"].replace("_", " ")
            + " | Attribution: "
            + claim.get("attribution", "author_assertion").replace("_", " ")
            + (
                " | Contribution: " + claim["contribution_group"].replace("_", " ")
                if claim.get("contribution_group")
                else ""
            )
        )
    for passage in claim.get("context_passages", []):
        loc = passage.get("location") or {}
        st.caption(
            f"{passage['role'].title()} quotation | Publication page {loc.get('page', '?')}, {loc.get('section', '')}"
        )
        st.text(passage["verbatim_text"])
    for note in claim.get("extraction_notes", []):
        st.caption(note)


def render_quote(text, where):
    """Show a quotation on one line, followed by where it comes from."""
    st.caption(f"“{' '.join(str(text).split())}” ({where})")


def render_claim_details(assessment, report, candidates, sources, demo):
    """The full evidence trail of one claim, shown in its collapsed Details expander.

    Covers the falsification review, citation support and the earlier-work comparison with each
    candidate; buttons fetch page images from the backend.
    """
    claim, run, paper = assessment["claim"], report["run"], report["paper"]
    loc = claim["location"]
    st.caption(
        f"{claim['claim_type'].replace('_', ' ').title()} · {claim['explicit_or_implicit']} claim · PDF page {loc['page']} · {loc['section']}"
    )
    render_claim_context(claim)
    if assessment.get("falsification"):
        render_falsification(assessment, report)
    if assessment.get("citation_support"):
        render_citation_support(assessment["citation_support"], report)
    if st.button("Show claim in PDF", key=f"claim-{run['run_id']}-{claim['claim_id']}"):
        image = request(
            "GET",
            f"/api/papers/{paper['paper_id']}/pages/{loc['page']}",
            params={"chunk_id": claim["chunk_id"]},
        )
        st.image(image.content, caption=f"PDF page {loc['page']}; highlighted text block")
    st.markdown("**Earlier-work assessment: " + assessment["classification"] + "**")
    st.write(assessment["summary"])
    coverage = assessment["coverage"]
    st.caption(
        f"Search coverage: {coverage['queries_succeeded']}/{coverage['queries_attempted']} provider queries succeeded · "
        f"{coverage['eligible_candidates']} eligible candidates · {coverage['candidates_compared']} compared · "
        f"{coverage['fulltext_documents']} with full text"
    )
    for warning in coverage["warnings"]:
        st.caption(warning)
    for index, comparison in enumerate(assessment["comparisons"]):
        candidate = candidates[comparison["candidate_id"]]
        label = f"{index + 1}. {candidate['title']} ({candidate['year'] or 'date unknown'}) — {comparison['relation'].replace('_', ' ')}"
        with st.expander(label):
            st.markdown("**Retrieved facts**")
            st.write(", ".join(candidate["authors"]))
            st.caption(candidate["venue"] or "Venue unavailable")
            if candidate["publication_date"]:
                d = candidate["publication_date"]
                st.caption(f"Publication: {d['earliest']} to {d['latest']} · {d['source']}")
            link("DOI / source record", candidate["url"])
            st.write(
                "Citation status: "
                + {
                    "cited": "found in references",
                    "not_found": "not found in extracted references",
                    "unknown": "unknown — reference extraction incomplete",
                }[candidate["citation_status"]]
            )
            if candidate["candidate_id"] in assessment["uncited_prior_work"]:
                st.warning("Potentially important uncited prior work. Verify against the original reference list.")
            st.text(candidate["abstract"] or "Abstract unavailable.")
            st.markdown("**Model interpretation**" if not demo else "**Demo placeholder**")
            st.write(comparison["reasoning_summary"])
            if comparison.get("attribution_note"):
                st.caption("Contribution attribution: " + comparison["attribution_note"])
            if comparison["overlap_dimensions"]:
                st.write("Overlapping concepts: " + ", ".join(comparison["overlap_dimensions"]))
            for evidence_index, evidence in enumerate(comparison["evidence"]):
                source = sources[evidence["source_id"]]
                st.markdown("**Verified evidence excerpt**")
                st.text(evidence["source_text"])
                st.caption(f"Source: {source['kind'].replace('_', ' ')} · {source['version_note'] or ''}")
                if source["location"] and source["document_id"]:
                    page = source["location"]["page"]
                    st.caption(f"PDF page {page} · {source['location']['section']}")
                    key = f"ev-{run['run_id']}-{claim['claim_id']}-{candidate['candidate_id']}-{evidence_index}"
                    if st.button("Show source page", key=key):
                        response = request("GET", f"/api/runs/{run['run_id']}/sources/{source['source_id']}/page")
                        st.image(response.content, caption=f"Earlier paper, PDF page {page}")
                    link(
                        "Open prior-paper PDF",
                        f"{API}/api/runs/{run['run_id']}/sources/{source['source_id']}/pdf",
                    )
            for limitation in comparison["limitations"]:
                st.caption(limitation)


def render_report(report):
    """Show a saved report (dict from the backend) as the main results page.

    Layout: headline metrics and synopsis, then expanders 0 Parsing, 1 Falsification of claims
    (compact claim cards, most serious first), 2 Relevance of the citations, 3 General LLM assessment,
    and limitations/audit, followed by JSON, audit ZIP and PDF downloads.
    """
    from papercheck.exports import duration
    from papercheck.models import RunReport
    from papercheck.report_digest import (
        DISCLAIMER,
        closest_work,
        key_evidence,
        reference_digest,
        reference_short,
        synopsis,
        verdict,
    )

    result, paper, run = report["result"], report["paper"], report["run"]
    # Typed copy for the report_digest helpers shared with the PDF export; the dict is used for display.
    typed = RunReport.model_validate(report)
    candidates = {c["candidate_id"]: c for c in result["candidates"]}
    typed_candidates = {c.candidate_id: c for c in typed.result.candidates}
    sources = {s["source_id"]: s for s in result["sources"]}
    manuscript = {"manuscript_" + c["chunk_id"]: c for c in paper["chunks"]}
    demo = run["config"]["mode"] == "demo"
    v2 = result.get("checker") == "falsification_v2"

    def where(source_id):
        """Describe a quoted source: manuscript page, or earlier work title and page (or abstract)."""
        if source_id in manuscript:
            return f"manuscript p. {manuscript[source_id]['location']['page']}"
        source = sources.get(source_id)
        if source:
            title = candidates.get(source["candidate_id"], {}).get("title", source["candidate_id"])
            return title + (f", source p. {source['location']['page']}" if source.get("location") else ", abstract")
        return source_id

    if demo:
        st.warning("DEMO REPORT · Keyword heuristics and synthetic prior papers. No scientific assessment was performed.")
    st.subheader(paper["title"])
    st.caption(
        f"{provider_label(run['config']['provider'])} · "
        f"{result.get('model_id') or run['config'].get('model') or 'model not recorded'} · "
        f"depth: {run['config']['analysis_depth'].replace('_', ' ')} · originality cutoff: before {run['config']['cutoff']} · "
        f"{paper['page_count']} PDF pages · run {run['run_id'][:8]}"
    )
    if result.get("assessment_status") == "incomplete":
        reasons = result.get("incomplete_reasons") or []
        st.warning(
            "INCOMPLETE ANALYSIS: some searches or assessments could not finish."
            + (
                "\n\n" + "\n".join(f"- {reason}" for reason in reasons)
                if reasons
                else " See the individual findings and limitations."
            )
        )
    # Legacy report (made before the falsification checker): shown as saved, never re-scored.
    if not v2:
        st.info(
            "Legacy report: original classifications and estimates are retained. This analysis has not been reassessed with the falsification approach."
        )
    counts = result["counts"]
    total = len(result["assessments"])
    cols = st.columns(6)
    elapsed = run.get("elapsed_seconds") if run.get("elapsed_seconds") is not None else result.get("timings", {}).get("total")
    cols[0].metric("Total analysis time", duration(elapsed))
    for col, label, value in zip(
        cols[1:],
        ["Claims", "Contradicted", "Overstated", "Further testing", "Incomplete"]
        if v2
        else ["Claims", "Prior overlap", "Incremental", "Likely novel", "Uncertain"],
        [
            total,
            counts.get("Contradicted", 0),
            counts.get("Overstated", 0),
            counts.get("Further testing required", 0),
            counts.get("Incomplete assessments", 0),
        ]
        if v2
        else [
            total,
            counts["Substantial overlap with prior work"] + counts["Likely already published"],
            counts["Incremental extension"],
            counts["Likely novel within searched literature"],
            counts["Insufficient evidence to determine"],
        ],
        strict=True,
    ):
        if v2:
            # st.metric has no colour option: style the metric value through the container's CSS class.
            color = COLORS[status_color(label, value)]
            key = "claim_metric_" + label.lower().replace(" ", "_")
            with col.container(key=key):
                st.markdown(
                    f'<style>.st-key-{key} [data-testid="stMetricValue"] {{color: {color};}}</style>',
                    unsafe_allow_html=True,
                )
                st.metric(label, value)
        else:
            col.metric(label, value)
    st.write(synopsis(typed.result))
    name = paper["filename"].replace("_", r"\_")  # expander labels are Markdown
    with st.expander(f"0) Parsing of the article file {name}"):
        st.caption(
            f"{', '.join(paper['authors']) or 'Authors not identified'} · DOI: {paper['doi'] or 'not identified'} · "
            f"{paper['page_count']} PDF pages · {len(paper['chunks'])} located text blocks · "
            f"{len(paper.get('references', []))} bibliography entries"
        )
        render_publication_date(paper)
        st.caption(
            f"Originality cutoff: works strictly before {run['config']['cutoff']}. "
            + (run["config"].get("cutoff_basis") or "")
        )
        for warning in [*paper.get("warnings", []), *paper.get("date_conflicts", [])]:
            st.caption(warning)
        render_metrics(paper)
    with st.expander(f"1) Falsification of claims identified in {name}"):
        for assessment, typed_assessment in sorted(
            zip(result["assessments"], typed.result.assessments, strict=True),
            key=lambda pair: VERDICT_ORDER.get(verdict(pair[1]), 5),
        ):
            claim = assessment["claim"]
            label = verdict(typed_assessment)
            concern = concern_level(label)
            score_label = (
                f":{status_color(label)}[{concern}/2]" if concern is not None else f":{status_color(label)}[Not scored]"
            )
            with st.expander(
                f"{claim_name(claim['claim_id'])} | {score_label} · {colored_status(label)} · {claim['normalized_claim']}",
                expanded=total <= 5,
            ):
                render_quote(claim["verbatim_text"], f"manuscript p. {claim['location']['page']}")
                review = typed_assessment.falsification
                finding = review.finding if review else None
                if finding:
                    st.write(finding.rationale)
                    for quote in key_evidence(finding):
                        render_quote(quote.source_text, where(quote.source_id))
                    if finding.proposed_tests:
                        st.write("Proposed test (not executed): " + finding.proposed_tests[0].description)
                elif review:
                    message = review.error or (
                        claim["falsification_plan"]["clarification"] if claim.get("falsification_plan") else None
                    )
                    if message:
                        (st.error if review.status == "incomplete" else st.info)(message)
                else:
                    st.write(assessment["summary"])
                support = typed_assessment.citation_support
                if support and support.findings:
                    st.caption(
                        "Citation support: "
                        + "; ".join(
                            (reference_name(f.reference_id) + ": " if f.reference_id else "")
                            + f.verdict.value.lower()
                            for f in support.findings
                        )
                    )
                if review:
                    closest = closest_work(typed_assessment, typed_candidates)
                    st.caption(
                        "Earlier work: " + assessment["classification"] + (". Closest: " + "; ".join(closest) if closest else ".")
                    )
                with st.expander("Details and evidence trail"):
                    render_claim_details(assessment, report, candidates, sources, demo)

        if result.get("methods"):
            render_methods(result["methods"], report)
    with st.expander(f"2) Relevance of the citations in {name}"):
        if typed.result.references:
            summary, flagged = reference_digest(typed.result.references)
            st.write(summary)
            if flagged:
                st.caption("Needing attention (low relevance or not assessed):")
                for ref in flagged:
                    st.caption("- " + reference_short(ref))
            with st.expander(f"All references ({len(typed.result.references)})"):
                render_references(report, show_heading=False)
        else:
            render_references(report, show_heading=False)
    with st.expander(f"3) General LLM assessment of {name}"):
        general = result.get("general_llm")
        # None: legacy report made before this section existed; "skipped": the user turned it off.
        if not general:
            st.info("This saved report predates the general LLM review.")
        elif general["status"] == "skipped":
            st.info("Not requested for this analysis.")
            general = None
        if general:
            st.caption(
                f"Separate opinion of {general['model_id']}, not independently verified; it does not change the findings above."
            )
            if general.get("error"):
                st.warning(general["error"])
            finding = general.get("finding")
            if finding:
                st.write(finding["overview"])
                rows = [
                    {"Claim": c["claim"], "Finding": c["finding"], "Reason": c["evidence"]}
                    for c in finding.get("claims", [])
                ]
                if rows:
                    st.table(rows)
                with st.expander("Details of the general assessment"):
                    st.caption(general["basis"])
                    records = {r["source_id"]: r for r in general.get("sources", [])}
                    for index, item in enumerate(finding.get("claims", []), 1):
                        st.markdown(f"**Claim {index}: {item['claim']}**")
                        st.write("Scope: " + item["scope"])
                        st.write("Assumptions: " + "; ".join(item["assumptions"]))
                        st.write("Possible falsifier: " + item["possible_falsifier"])
                        st.write("Originality: " + item["originality"])
                        st.caption("Manuscript pages: " + ", ".join(map(str, item["paper_pages"])))
                        for source_id in item["source_ids"]:
                            source = records.get(source_id, {})
                            link(source.get("title", source_id), source.get("url"))
                    for item in finding["findings"]:
                        st.write("- " + item)
                    if finding["suggested_checks"]:
                        st.markdown("**Suggested checks (not executed)**")
                        for item in finding["suggested_checks"]:
                            st.write("- " + item)
                    for item in finding["limitations"]:
                        st.caption(item)

    with st.expander("Limitations and audit record"):
        st.caption(DISCLAIMER)
        inventory = result.get("claim_inventory")
        if inventory:
            st.caption(
                f"{len(inventory['claims'])} identified claims; {len(inventory['selected_ids'])} selected for detailed assessment, "
                "prioritizing main contributions across contribution groups, not predicted findings. "
                f"Initial manuscript text coverage: {inventory.get('coverage', {}).get('initial_fraction', 0):.0%}; "
                f"extraction audit: {inventory['audit_status'].replace('_', ' ')}."
                + (" Reused extraction from the same manuscript and model." if inventory.get("cache_hit") else "")
            )
            for warning in inventory.get("warnings", []):
                st.caption(warning)
        st.caption(CONCERN_LEGEND)
        for limitation in result["limitations"]:
            st.write("• " + limitation)
        st.write(result["summary"])
        st.json({"run_id": run["run_id"], "config": run["config"], "paper_sha256": paper["sha256"]})
    left, right = st.columns(2)
    left.download_button(
        "Download report JSON",
        json.dumps(report, ensure_ascii=False, indent=2),
        file_name=f"papercheck-{run['run_id'][:8]}.json",
        mime="application/json",
    )
    right.link_button("Download audit ZIP", f"{API}/api/runs/{run['run_id']}/artifacts")
    export_controls([run["run_id"]], "report")


@st.fragment(run_every=2)
def progress_panel(run_id, from_history=False):
    """Poll the run every 2 seconds and show its progress, elapsed time and a Stop button.

    When the run completes, the whole app reruns once so the report replaces the panel.
    """
    # Ignore late timer events from a fragment on a page the user has left.
    # Progress is exclusive to Current Analysis, never history or the upload form.
    if st.session_state.get("navigation", "Current Analysis") != "Current Analysis":
        return
    state = request("GET", f"/api/runs/{run_id}").json()
    st.caption(
        f"This analysis uses {provider_label(state['config']['provider'])} · {state['config'].get('model') or 'Model recorded when processing starts'}"
    )
    st.write(state["message"])
    st.progress(state["progress"])
    from datetime import datetime, timezone

    from papercheck.exports import duration

    elapsed = state.get("elapsed_seconds")
    if state["status"] == "running" and state.get("started_at"):
        elapsed = (datetime.now(timezone.utc) - datetime.fromisoformat(state["started_at"])).total_seconds()
    st.metric("Total analysis time", duration(elapsed))
    status_label = (
        "stopped" if state.get("stop_requested_at") and state["status"] == "interrupted" else state["status"]
    )
    st.caption(f"Stage: {state['stage'].replace('_', ' ')} · {status_label}")
    if state["status"] in {"queued", "running"}:
        if st.button(
            "Stopping analysis…" if state.get("stop_requested_at") else "Stop analysis",
            key="stop_" + run_id,
            disabled=bool(state.get("stop_requested_at")),
            help="Stop this run and retain saved stages. A request already sent to the provider may still finish remotely.",
        ):
            request("POST", f"/api/runs/{run_id}/stop")
            st.rerun()
    if state["status"] == "completed":
        # A scheduled fragment can arrive after the completed page was rendered.
        # Transition once; repeated terminal polls must never restart the app.
        transition_key = "completed_transition_" + run_id
        if not st.session_state.get(transition_key):
            if not from_history:
                st.session_state.report = request("GET", f"/api/runs/{run_id}/report").json()
            st.session_state[transition_key] = True
            st.rerun(scope="app")
        return
    elif state["status"] in {"failed", "interrupted"}:
        if state.get("stop_requested_at") and state["status"] == "interrupted":
            st.info(state["message"])
        else:
            st.error(state.get("error") or state["message"])
        link("Download saved stages", f"{API}/api/runs/{run_id}/artifacts")


def start_new_analysis():
    """Button callback: clear the current paper and run and show the upload steps."""
    reset()
    st.session_state.navigation = "New Analysis"


def render_publication_date(paper):
    """Show the reconciled publication date and any conflicts between date sources."""
    d = paper.get("publication_date")
    if d:
        text = d["earliest"] if d["precision"] == "day" else f"{d['earliest']} to {d['latest']}"
        st.caption(f"Publication date: {text} | {d['source']}")
    for conflict in paper.get("date_conflicts", []):
        st.warning(conflict)


def render_located_quotes(quotes, report):
    """Show quotations with their location: manuscript page and section, or the external source."""
    chunks = {"manuscript_" + c["chunk_id"]: c for c in report["paper"]["chunks"]}
    sources = {s["source_id"]: s for s in report["result"]["sources"]}
    for quote in quotes:
        st.text(quote["source_text"])
        chunk, source = chunks.get(quote["source_id"]), sources.get(quote["source_id"])
        if chunk:
            st.caption(f"Publication page {chunk['location']['page']} | {chunk['location']['section']}")
        elif source:
            st.caption(f"{source['kind'].replace('_', ' ')} | {quote['source_id']}")
            link("Evidence source", source["url"])
        else:
            st.caption(quote["source_id"])


def render_demonstration(finding, report):
    """Show the "demonstration" assessment, which exists only in reports made before October 2026."""
    st.markdown("**Demonstration**")
    st.markdown(colored_status(finding["judgment"]))
    st.write(finding["rationale"])
    if finding["demonstrated_statement"]:
        st.write("What is shown: " + finding["demonstrated_statement"])
    for label, value in (
        ("Conditions", "; ".join(finding["conditions"])),
        ("Test or derivation", finding["test_or_derivation"]),
        ("Uncertainty", finding["uncertainty"]),
        ("Independence", finding["independence_limits"]),
    ):
        st.write(f"{label}: {value}")
    render_located_quotes(finding["evidence"], report)
    if finding["independent_evidence"]:
        st.markdown("**Independent corroboration examined**")
        render_located_quotes(finding["independent_evidence"], report)
    for observation in finding.get("visual_observations", []):
        st.write("Visual evidence: " + observation["observation"])
        st.caption(observation["image_id"])
    for gap in finding["remaining_gaps"]:
        st.write("Remaining gap: " + gap)
    st.caption("Reported evidence assessed; experiments and code have not been reproduced by PaperChecker.")


def render_citation_support(review, report):
    """Show whether the references cited for this claim support it (one verdict per reference)."""
    findings = review.get("findings") or []
    if not findings:
        return
    st.markdown("**Citation support**")
    st.caption(
        "Whether the reference this claim itself cites actually supports what it asserts — "
        "distinct from checking the claim against the wider literature."
    )
    for finding in findings:
        # Same "Reference N" numbering as the References section below, so the two citation
        # checks -- does this specific claim's citation support it, how relevant is the reference
        # generally -- read as one connected story instead of two unrelated sections.
        label = reference_name(finding["reference_id"]) if finding.get("reference_id") else None
        st.markdown(colored_status(finding["verdict"]) + (f" · {label}" if label else ""))
        st.write(finding["rationale"])
        for quote in finding["evidence"]:
            st.caption(quote["source_text"])
    if review.get("error"):
        st.caption(review["error"])


def render_methods(review, report):
    """Show the paper-level study-design review: observations, quoted evidence and suggested checks."""
    with st.expander("Study design and inference", expanded=True):
        if review["status"] == "incomplete" and review.get("finding"):
            st.warning(
                "Partial methods assessment: "
                + (review.get("error") or "Some observations could not be assessed.")
            )
        finding = review.get("finding")
        if not finding:
            st.info(f"{review['status'].title()}: {review.get('error') or 'No methods assessment recorded.'}")
            return
        st.caption(finding["scope"])
        for i, item in enumerate(finding["observations"], 1):
            st.markdown(f"**Observation {i}. {item['category'].title()}: {item['title']}**")
            st.write(item["implication"])
            render_located_quotes(item["evidence"], report)
            st.write("Countercheck: " + item["countercheck"])
            if item["suggested_check"]:
                st.write("Suggested check (not executed): " + item["suggested_check"])
        for material in finding["missing_materials"]:
            st.caption("Unavailable material: " + material)


def render_falsification(assessment, report):
    """Show the full falsification review of one claim.

    Plan, targeted evidence retrieval, the finding with supporting and challenging quotations,
    figure observations, proposed (not executed) tests and limitations.
    """
    claim, review = assessment["claim"], assessment["falsification"]
    if claim.get("manuscript_label"):
        st.caption("Manuscript numbering: " + claim["manuscript_label"])
    plan = claim.get("falsification_plan")
    if plan:
        st.markdown("**Falsification plan**")
        st.write(plan["statement"])
        st.write("Scope: " + "; ".join(plan["scope"]))
        st.write("Assumptions: " + "; ".join(plan["assumptions"]))
        st.write("Falsifier: " + plan["falsifier"])
        if plan.get("clarification"):
            st.info(plan["clarification"])
    if review.get("error"):
        (st.error if review["status"] == "incomplete" else st.info)(review["error"])
    st.caption(review["visual_status"])
    if review.get("retrieval_fallback"):
        with st.expander("Targeted published evidence"):
            for record in review["retrieval_fallback"]:
                st.write(f"{record.get('source_title', 'Retrieval budget')}: {record['status']}")
                st.caption(record.get("reason", ""))
                st.caption(record.get("method", "").replace("_", " "))
                st.caption(record.get("detail", ""))
                if record.get("url"):
                    st.link_button("Open publication", record["url"])
                for passage in record.get("passages", []):
                    st.caption(
                        f"Source PDF page {passage['page']}"
                        if passage.get("page")
                        else passage.get("section", "Published web text")
                    )
                    st.write(passage["quotation"])
                for warning in record.get("warnings", []):
                    st.caption(warning)
    if review.get("evidence_diagnostics"):
        with st.expander("Evidence validation diagnostics"):
            st.caption(
                "These issues were detected during validation; the final finding and completeness above reflect the outcome."
            )
            for diagnostic in review["evidence_diagnostics"]:
                st.write(diagnostic)
    finding = review.get("finding")
    if not finding:
        return
    st.markdown(colored_status(finding["verdict"]))
    st.write(finding["rationale"])
    if finding.get("established_principle"):
        st.caption("Established principle invoked (no external citation located): " + finding["established_principle"])
    st.write("Test quality: " + finding["test_quality"])
    for response in finding.get("method_concern_responses", []):
        st.write(
            f"Study design concern {response['concern_id'].removeprefix('M')} — {response['resolution'].replace('_', ' ')}: {response['rationale']}"
        )
    if finding.get("decisive_test_missing"):
        st.write("A decisive observation, derivation or experiment is still missing.")
    if finding["scope_mismatch"]:
        st.write("Scope mismatch: " + finding["scope_mismatch"])
    for alternative in finding["alternative_explanations"]:
        st.write("Alternative explanation / assumption check: " + alternative)
    sources = {s["source_id"]: s for s in report["result"]["sources"]}
    candidates = {c["candidate_id"]: c for c in report["result"]["candidates"]}
    manuscript = {"manuscript_" + c["chunk_id"]: c for c in report["paper"]["chunks"]}
    for label, quotes in (
        ("Supporting evidence", finding["supporting_evidence"]),
        ("Challenging evidence", finding["challenging_evidence"]),
    ):
        if quotes:
            st.markdown("**" + label + "**")
        for q in quotes:
            st.text(q["source_text"])
            source, chunk = sources.get(q["source_id"]), manuscript.get(q["source_id"])
            if source:
                c = candidates.get(source["candidate_id"], {})
                st.caption(
                    c.get("title", source["candidate_id"])
                    + (
                        f" | Source PDF page {source['location']['page']}"
                        if source.get("location")
                        else " | Abstract"
                    )
                )
                link("Evidence source", source["url"])
            elif chunk:
                st.caption(f"Publication page {chunk['location']['page']} | {chunk['location']['section']}")
    images = {i["image_id"]: i for i in report["result"].get("reviewed_images", [])}
    for observation in finding["visual_observations"]:
        meta = images.get(observation["image_id"], {})
        st.write("Visual observation: " + observation["observation"])
        st.caption(f"{observation['image_id']} | source PDF page {meta.get('page', '?')}")
    for test in finding["proposed_tests"]:
        st.markdown("**Proposed test - not executed**")
        st.write(test["description"])
        for label, key in (
            ("Data", "required_data"),
            ("Comparison", "comparison"),
            ("Measurements", "measurements"),
            ("Refuting outcome", "refuting_outcome"),
        ):
            st.write(f"{label}: {test[key]}")
    for limitation in finding["limitations"]:
        st.caption(limitation)
    # Only reports made before October 2026 carry a demonstration.
    if finding.get("demonstration"):
        render_demonstration(finding["demonstration"], report)
    if review.get("rechecked"):
        st.caption("The finding underwent a second review of scope, test strength, assumptions and evidence.")


def export_controls(run_ids, key):
    """PDF export of the given runs: choose contents, prepare (backend call), then download.

    The prepared file is kept in st.session_state[key + "_export"] with the selection it was made for,
    so the download button survives reruns and disappears when the selection or contents change.
    """
    st.markdown("**Export selected reports**")
    mode = st.radio(
        "PDF contents", ["Report only", "Report + publication"], horizontal=True, key=key + "_pdf_mode"
    )
    signature = (tuple(sorted(run_ids)), mode)
    if st.button("Prepare PDF download", disabled=not run_ids, key=key + "_prepare"):
        with st.spinner("Building the PDF export from saved reports..."):
            response = request(
                "POST",
                "/api/exports/pdf",
                json={"run_ids": run_ids, "include_publication": mode == "Report + publication"},
                timeout=300,
            )
            name = (
                response.headers.get("content-disposition", 'filename="paperchecker.pdf"')
                .split('filename="')[-1]
                .rstrip('"')
            )
            st.session_state[key + "_export"] = (
                signature,
                response.content,
                name,
                response.headers["content-type"],
            )
    saved = st.session_state.get(key + "_export")
    if saved and saved[0] == signature:
        st.download_button(
            "Download PDF" if len(run_ids) == 1 else "Download PDFs in ZIP",
            saved[1],
            saved[2],
            saved[3],
            key=key + "_download",
        )


def history_page():
    """Previous analyses: a paged table (25 per page) with selection, delete, PDF export and report view.

    Selected run ids are kept in st.session_state.selected_reports so they persist across pages;
    "selected_metadata" remembers the rows of selected runs seen on other pages.
    """
    from papercheck.exports import duration

    st.subheader("Previous analyses")
    offset = st.session_state.get("history_offset", 0)
    data = request("GET", "/api/history", params={"offset": offset, "limit": 25}).json()
    # The page became empty (e.g. after deletions): step back one page.
    if offset and not data["items"]:
        st.session_state.history_offset = max(0, offset - 25)
        st.rerun()
    st.caption(f"{data['total']} saved analyses | {data['active_count']} active")
    toolbar = st.container()
    selected = set(st.session_state.get("selected_reports", []))
    metadata = st.session_state.get("selected_metadata", {})
    for item in data["items"]:
        metadata[item["run"]["run_id"]] = item
    st.session_state.selected_metadata = metadata
    rows = [
        {
            "Select": i["run"]["run_id"] in selected,
            "Paper": i["title"],
            "Date": i["run"]["created_at"][:19].replace("T", " "),
            "Provider": i["run"]["config"]["provider"],
            "Model": i["model"],
            "Status": "stopped"
            if i["run"].get("stop_requested_at") and i["run"]["status"] == "interrupted"
            else i["run"]["status"],
            "Duration": duration(i["elapsed_seconds"]),
            "Report ready": i["report_ready"],
            "Run": i["run"]["run_id"],
        }
        for i in data["items"]
    ]
    if rows:
        visible_ids = {row["Run"] for row in rows}

        def select_visible():
            """Callback of the "Select all" checkbox: add or remove every run shown on this page."""
            current = set(st.session_state.get("selected_reports", []))
            if st.session_state["history_select_all"]:
                current.update(visible_ids)
            else:
                current.difference_update(visible_ids)
            st.session_state.selected_reports = sorted(current)

        def select_row(run_id):
            """Row checkbox callback: add or remove one run from the selection."""
            current = set(st.session_state.get("selected_reports", []))
            if st.session_state["history_select_" + run_id]:
                current.add(run_id)
            else:
                current.discard(run_id)
            st.session_state.selected_reports = sorted(current)

        with st.container(border=True):
            widths = [1, 3, 1.5, 1.3, 2, 1.2, 1]
            header = st.columns(widths)
            # Checkbox states are set from the stored selection on every run, before the widgets are drawn.
            st.session_state.history_select_all = visible_ids <= selected
            header[0].checkbox(
                "Select all",
                key="history_select_all",
                on_change=select_visible,
                help="Select or deselect every analysis on this page. Selections on other pages are retained.",
            )
            for col, label in zip(
                header[1:], ["Paper", "Date", "Provider", "Model", "Status", "Duration"], strict=True
            ):
                col.markdown("**" + label + "**")
            st.divider()
            for row in rows:
                cells = st.columns(widths)
                key = "history_select_" + row["Run"]
                st.session_state[key] = row["Run"] in selected
                cells[0].checkbox(
                    "Select " + row["Paper"],
                    key=key,
                    label_visibility="collapsed",
                    on_change=select_row,
                    args=(row["Run"],),
                )
                for col, field in zip(
                    cells[1:], ["Paper", "Date", "Provider", "Model", "Status", "Duration"], strict=True
                ):
                    col.write(row[field])

    def delete_saved(ids=None):
        """Delete the given runs in the backend (the whole history if None) and clear related UI state."""
        result = request(
            "DELETE", "/api/history", **({"json": {"run_ids": ids}} if ids is not None else {})
        ).json()
        deleted = set(result["deleted_ids"])
        st.session_state.selected_reports = sorted(selected - deleted)
        st.session_state.selected_metadata = {k: v for k, v in metadata.items() if k not in deleted}
        for cache in ("history_export", "report_export", "history_open", "confirm_delete", "confirm_clear"):
            st.session_state.pop(cache, None)
        if st.session_state.get("current_run") in deleted:
            reset()
        if st.session_state.get("current_analysis_id") in deleted:
            st.session_state.pop("current_analysis_id", None)
        # history_epoch and history_baselines are not read anywhere in this module at present.
        st.session_state.history_epoch = st.session_state.get("history_epoch", 0) + 1
        st.session_state.history_baselines = {}
        st.session_state.history_notice = result
        st.rerun()

    with toolbar:
        st.caption(
            f"{len(selected)} analyses selected across pages. Actions below apply to the checked rows."
        )
        cols = st.columns([1, 1.5, 2])
        if cols[0].button("Delete", disabled=not selected or len(selected) > 1000, key="delete_selected"):
            st.session_state.confirm_delete = sorted(selected)
        exportable = (
            bool(selected)
            and len(selected) <= 100
            and all(
                metadata.get(r, {}).get("report_ready")
                and metadata[r]["run"]["status"] not in {"queued", "running"}
                for r in selected
            )
        )
        originals_available = all(metadata.get(r, {}).get("publication_available", False) for r in selected)
        if exportable and not originals_available:
            st.info(
                "An original publication is missing for a selected analysis. Report-only export remains available; restore the original to export report + publication."
            )
        ids = tuple(sorted(selected))
        for col, include, label in (
            (cols[1], False, "Export report only"),
            (cols[2], True, "Export report + publication"),
        ):
            # Streamlit calls this only when clicked; saved reports need no AI calls.
            def download(run_ids=ids, include_publication=include):
                return request(
                    "POST",
                    "/api/exports/pdf",
                    json={"run_ids": list(run_ids), "include_publication": include_publication},
                    timeout=300,
                ).content

            name = (
                ("paperchecker-" + ids[0][:8] + ("-publication" if include else "") + ".pdf")
                if len(ids) == 1
                else "paperchecker-selected.zip"
            )
            col.download_button(
                label,
                data=download,
                file_name=name,
                mime="application/pdf" if len(ids) == 1 else "application/zip",
                disabled=not exportable or (include and not originals_available),
                on_click="ignore",
                key=f"history_download_{include}",
            )
        if selected and not exportable:
            st.caption(
                "PDF exports require a saved report for every selected analysis, with at most 100 selected. Active analyses are retained when deleting."
            )
        pending = st.session_state.get("confirm_delete")
        if pending:
            st.warning(
                f"Delete the {len(pending)} selected analyses, their saved reports and audit files? Active analyses, uploaded papers, source caches and API settings are retained. This cannot be undone."
            )
            if st.button("Confirm delete selected", type="primary"):
                delete_saved(pending)
            if st.button("Cancel", key="cancel_selected_delete"):
                st.session_state.pop("confirm_delete", None)
                st.rerun()
        notice = st.session_state.pop("history_notice", None)
        if notice:
            st.success(
                f"Deleted {len(notice['deleted_ids'])} analyses. Retained {len(notice['retained_active_ids'])} active analyses."
            )
            for failure in notice["failures"]:
                st.error(f"Could not delete {failure['run_id']}: {failure['error']}")

    left, right = st.columns(2)
    if left.button("Previous page", disabled=offset == 0):
        st.session_state.history_offset = max(0, offset - 25)
        st.rerun()
    if right.button("Next page", disabled=offset + 25 >= data["total"]):
        st.session_state.history_offset = offset + 25
        st.rerun()
    if rows:
        options = {
            i["run"]["run_id"]: f"{i['title']} | {i['run']['created_at'][:16]} | {i['run']['run_id'][:8]}"
            for i in data["items"]
            if i["report_ready"] and i["run"]["status"] not in {"queued", "running"}
        }
        chosen = st.selectbox(
            "View an analysis",
            list(options),
            index=None,
            format_func=options.get,
            key=f"history_view_{offset}_{data['total']}",
            placeholder="Choose a saved report",
            help="Only saved reports are listed. Follow running analyses in Current Analysis.",
        )
        if chosen:
            st.session_state.history_open = chosen
    opened = st.session_state.get("history_open")
    if opened:
        state = request("GET", f"/api/runs/{opened}").json()
        saved = metadata.get(opened)
        if state["status"] in {"queued", "running"}:
            st.info(
                "This analysis is still running. Its progress is available in Current Analysis. Choose a saved report above."
            )
        elif state["status"] == "completed" or (saved and saved["report_ready"]):
            st.divider()
            render_report(request("GET", f"/api/runs/{opened}/report").json())
        else:
            st.info("No report was saved for this analysis. Choose another saved report above.")


def navigation_menu():
    """Draw the left-panel navigation (About, Settings > Analysis) and return the page to show.

    The page name lives in st.session_state.navigation; the current analysis id is recovered from the
    backend after a browser reload so a running analysis stays reachable.
    """
    # Older page names that may still be in a browser's session state.
    aliases = {"New analysis": "New Analysis", "Approach": "The approach"}
    page = aliases.get(st.session_state.get("navigation"), st.session_state.get("navigation", "New Analysis"))

    def choose(value):
        """Button callback: switch to another page."""
        st.session_state.navigation = value

    if not st.session_state.get("current_analysis_id"):
        current = st.session_state.get("current_run")
        if not current:
            try:
                latest = request("GET", "/api/current-analysis", timeout=2).json()
                current = latest["run_id"] if latest else None
            except (httpx.HTTPError, RuntimeError):
                current = None
        if current:
            st.session_state.current_analysis_id = current

    with st.sidebar:
        st.header("About")
        for label in ("About Paper Checker", "The approach"):
            st.button(
                label,
                key="nav_" + label,
                use_container_width=True,
                type="primary" if page == label else "secondary",
                on_click=choose,
                args=(label,),
            )
        st.header("Settings")
        with st.expander("Analysis", expanded=True):
            if st.session_state.get("current_analysis_id"):
                st.button(
                    "Current Analysis",
                    key="nav_current",
                    use_container_width=True,
                    type="primary" if page == "Current Analysis" else "secondary",
                    on_click=choose,
                    args=("Current Analysis",),
                )
            st.button(
                "New Analysis",
                key="nav_new",
                use_container_width=True,
                type="primary" if page == "New Analysis" else "secondary",
                on_click=start_new_analysis,
            )
            st.button(
                "Previous analyses",
                key="nav_history",
                use_container_width=True,
                type="primary" if page == "Previous analyses" else "secondary",
                on_click=choose,
                args=("Previous analyses",),
            )
    return page


def main():
    """Render one Streamlit run: navigation, then the selected page.

    Pages: About, the approach, current analysis, previous analyses, or the Upload / Read / Analyze
    steps that start a new run (POST /api/runs).
    """
    st.set_page_config(page_title="PaperChecker", page_icon="📄", layout="wide")
    # Hide the deploy button and tighten the sidebar's vertical spacing so it needs less scrolling.
    st.markdown(
        """<style>
        [data-testid="stAppDeployButton"] {display: none !important;}
        [data-testid="stSidebarHeader"] {height: 2rem; padding-top: 0.5rem; padding-bottom: 0;}
        [data-testid="stSidebarUserContent"] {padding-top: 0;}
        [data-testid="stSidebar"] [data-testid="stVerticalBlock"] {gap: 0.4rem;}
        [data-testid="stSidebar"] h2 {font-size: 1.1rem; line-height: 1.4; padding: 0.5rem 0 0;}
        [data-testid="stSidebar"] [data-testid="stHeading"] [data-testid="stMarkdownContainer"] {margin-bottom: 0;}
        [data-testid="stSidebar"] button {min-height: 2rem; padding-top: 0.2rem; padding-bottom: 0.2rem;}
        [data-testid="stSidebar"] [data-testid="stExpander"] summary {padding-top: 0.4rem; padding-bottom: 0.4rem;}
        [data-testid="stSidebar"] [data-testid="stExpanderDetails"] {padding-bottom: 0.6rem;}
        [data-testid="stSidebar"] [data-testid="stForm"] {padding: 0.6rem;}
        </style>""",
        unsafe_allow_html=True,
    )
    page = navigation_menu()
    st.title("PaperChecker")
    if page != "Previous analyses":
        st.session_state.pop("history_table_active", None)
    if page in {"About Paper Checker", "The approach"}:
        from papercheck.approach import ABOUT, APPROACH, FIGURE_MARKER

        if page == "About Paper Checker":
            st.markdown(ABOUT)
            return
        before, after = APPROACH.split(FIGURE_MARKER)
        st.markdown(before)
        st.image(
            (Path(__file__).parent / "assets" / "claim_workflow.svg").read_text(encoding="utf-8"),
            width=920,
        )
        st.markdown(after)
        return
    st.caption(
        "What does this paper contribute? Falsifiable claims, evidence and original contributions: "
        "a first pass to assist human reviewers."
    )
    try:
        health = request("GET", "/api/health").json()
    except (httpx.HTTPError, RuntimeError):
        st.error("The PaperCheck backend is not running. Start it with: papercheck serve")
        st.stop()
    with st.sidebar:
        selection = provider_settings(health)
        if st.session_state.get("provider_notice"):
            st.success(st.session_state.pop("provider_notice"))
    if page == "Current Analysis":
        run_id = st.session_state.get("current_analysis_id")
        if not run_id:
            st.info("No current analysis is available.")
            return
        # Called directly (not via request()) to tell a deleted run (404) from other errors.
        response = httpx.request("GET", API + f"/api/runs/{run_id}", timeout=10)
        if response.status_code == 404:
            st.session_state.pop("current_analysis_id", None)
            st.info("This analysis has been deleted.")
            return
        response.raise_for_status()
        state = response.json()
        if state["status"] == "completed":
            render_report(request("GET", f"/api/runs/{run_id}/report").json())
        else:
            progress_panel(run_id, from_history=True)
        return
    if page == "Previous analyses":
        history_page()
        return
    st.subheader("1. Upload")
    uploaded = st.file_uploader(
        "Scientific paper (PDF)",
        type=["pdf"],
        help="Searchable PDF, up to 30 MB and 150 pages. OCR is not included.",
    )
    content = uploaded.getvalue() if uploaded else None
    filename = uploaded.name if uploaded else None
    demo_clicked = st.button("Try a built-in demonstration PDF")
    if demo_clicked:
        content, filename = demo_pdf(), "papercheck-demo.pdf"

    st.subheader("2. Read")
    parse_clicked = bool(content) and not demo_clicked and st.button("Read PDF", type="primary")
    if demo_clicked or parse_clicked:
        with st.spinner(
            "Reading PDF and locating text" + ("…" if demo_clicked else "; checking publication metadata…")
        ):
            response = request(
                "POST",
                "/api/papers",
                files={"file": (filename, content, "application/pdf")},
                # The built-in demonstration stays offline; real papers get their publication metadata.
                data={"enrich": "false" if demo_clicked else "true"},
                timeout=180,
            )
            # Keep the parsed paper and a hash of its file, to notice when another file is selected.
            st.session_state.paper = response.json()
            st.session_state.uploaded_digest = hashlib.sha256(content).hexdigest()
            st.session_state.pop("cutoff", None)
    paper = st.session_state.get("paper")
    if uploaded and hashlib.sha256(uploaded.getvalue()).hexdigest() != st.session_state.get(
        "uploaded_digest"
    ):
        st.info("Click Read PDF to load the newly selected file.")
        paper = None
    cutoff = None
    if not paper:
        if not content:
            st.caption("Upload a PDF first.")
    else:
        st.markdown(f"**{paper['title']}**")
        st.caption(
            f"{paper['filename']} · {paper['page_count']} pages · {len(paper['chunks'])} located text blocks · "
            f"{len(paper.get('references', []))} references · DOI: {paper['doi'] or 'not identified'}"
        )
        render_metrics(paper)
        render_publication_date(paper)
        for warning in paper["warnings"]:
            st.warning(warning)
        suggested = date.fromisoformat(paper["suggested_cutoff"]) if paper.get("suggested_cutoff") else None
        cutoff = st.date_input(
            "First public release / prior-literature cutoff",
            value=suggested,
            key="cutoff",
            min_value=date(1500, 1, 2),
            max_value=date.today(),
        )
        st.caption(
            "Only works strictly earlier than this date can count as prior evidence. Correct the date if you know an earlier public version."
            + (f" Detected date source: {paper['cutoff_basis']}" if paper.get("cutoff_basis") else "")
        )

    st.subheader("3. Analyze")
    # Everything that changes how the analysis runs sits in a collapsed Advanced section; the defaults
    # (live analysis, full papers, 5 claims, automatic number of sources) suit a normal review.
    with st.expander("Advanced", expanded=False):
        max_claims = st.slider(
            "Claims assessed",
            min_value=1,
            max_value=12,
            value=5,
            key="max_claims",
            help="Up to 12 claims are identified; this many are assessed in detail, main contributions first. "
            "Each extra claim adds roughly a fifth of a 5-claim run's AI usage.",
        )
        source_limit = st.select_slider(
            "Sources checked per claim",
            options=["Auto", *range(1, 31)],
            value="Auto",
            help="Maximum distinct sources across originality and validity checks for each claim. Auto starts each claim with 4 sources and adds up to 2 targeted documents only to claims that lack published evidence. Fewer may be available. Bibliography relevance is assessed separately. Full-paper retrieval has an overall limit of 100 PDFs.",
        )
        abstract_only = st.checkbox(
            "Abstracts only",
            value=False,
            key="abstract_only",
            help="Start from abstracts and retrieve published passages only when a decisive check needs them. Cheaper and faster; figures are not checked.",
        )
        debug = st.checkbox(
            "Debug",
            value=False,
            key="debug",
            help="Identify only one claim and use abstracts: a quick, cheap test of the whole workflow.",
        )
        # Without a usable AI key, demo mode is preselected so the button still does something.
        demo_mode = st.checkbox(
            "Demo mode (offline)",
            value=not health["live_ready"],
            key="demo_mode",
            help="Offline walkthrough: extracts candidate claims with keywords and displays synthetic prior papers. No AI call is made and no judgment is performed.",
        )
    mode = "demo" if demo_mode else "live"
    depth = "debug" if debug else "abstract_first" if abstract_only else "full_papers"
    provider = selection["provider"]
    model = None
    if mode == "demo":
        st.info(
            "Demo mode: offline walkthrough with keyword-extracted claims and synthetic prior papers. All novelty judgments remain unassessed."
        )
    else:
        model = selection["model"]
        st.caption(f"Using {PROVIDER_NAMES[provider]} · {model or 'Select a model in the left panel'}")
        st.caption(
            f"Selected manuscript text, evidence passages and relevant page images are sent to {PROVIDER_NAMES[provider]}. Literature queries go to public scholarly APIs. Files and reports are stored locally."
        )
        if not selection["ready"]:
            st.warning(
                "Select a model and save this provider's API key in the left panel to enable live analysis, or turn on demo mode under Advanced."
            )
    general_review = st.checkbox(
        "Include an independent general LLM assessment",
        value=False,
        key="general_review",
        help="A separate second opinion on the whole paper (report section 3), about 15% of the analysis' AI "
        "usage. It never changes the claim findings.",
    )
    if st.button(
        "Run Paper Check",
        type="primary",
        disabled=not paper or cutoff is None or (mode == "live" and not selection["ready"]),
        help=None if paper else "Upload and read a PDF first.",
    ):
        response = request(
            "POST",
            "/api/runs",
            json={
                "paper_id": paper["paper_id"],
                "cutoff": cutoff.isoformat(),
                "mode": mode,
                "provider": provider,
                "model": model,
                "analysis_depth": depth,
                "sources_per_claim": None if source_limit == "Auto" else source_limit,
                "max_claims": max_claims,
                "general_review": general_review,
                "cutoff_basis": "User-confirmed in the upload form; "
                + (paper.get("cutoff_basis") or "manually supplied"),
            },
        )
        # Remember the new run and switch to Current Analysis, where progress_panel follows it.
        st.session_state.current_run = response.json()["run_id"]
        st.session_state.current_analysis_id = st.session_state.current_run
        st.session_state.navigation = "Current Analysis"
        st.rerun()


if __name__ == "__main__":
    try:
        main()
    except (httpx.HTTPError, RuntimeError) as exc:
        st.error(str(exc))
