"""Streamlit UI (AppTest): upload and report, settings, navigation, progress, stop, history."""

import asyncio
import time
from datetime import date
from pathlib import Path

import httpx
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from papercheck.api import create_app
from papercheck.approach import ABOUT, APPROACH
from papercheck.storage import Store


def test_streamlit_upload_run_and_expandable_report(settings, monkeypatch):
    with TestClient(create_app(settings), client=("127.0.0.1", 50000)) as client:

        def local_request(method, url, **kwargs):
            kwargs.pop("timeout", None)
            path = str(httpx.URL(url).raw_path, "ascii")
            return client.request(method, path, **kwargs)

        monkeypatch.setattr(httpx, "request", local_request)
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "papercheck" / "ui.py"))
        app.run(timeout=30)
        assert not app.exception
        next(
            button for button in app.button if button.label == "Try a built-in demonstration PDF"
        ).click().run(timeout=30)
        assert not app.exception
        steps = [h.value for h in app.subheader]
        assert steps.index("1. Upload") < steps.index("2. Read") < steps.index("3. Analyze")
        assert any(m.value == "**PaperCheck demonstration manuscript**" for m in app.markdown)
        assert [h.value for h in app.sidebar.header] == ["About", "Settings"]
        assert app.checkbox(key="general_review").value is False  # independent assessment is opt-in
        assert app.title[0].value == "PaperChecker"
        next(button for button in app.button if button.label == "Run Paper Check").click().run(timeout=30)
        for _ in range(20):
            if any(metric.label == "Claims" for metric in app.metric):
                break
            time.sleep(0.1)
            app.run(timeout=30)
        assert not app.exception
        assert any(metric.label == "Claims" and int(metric.value) >= 3 for metric in app.metric)
        assert any("DEMO REPORT" in warning.value for warning in app.warning)
        assert any(e.label.startswith("Reference 1") for e in app.expander)
        assert not app.table
        sections = [e.label for e in app.expander if e.label[:2] in {"0)", "1)", "2)", "3)"}]
        assert sections == [
            "0) Parsing of the article file papercheck-demo.pdf",
            "1) Falsification of claims identified in papercheck-demo.pdf",
            "2) Relevance of the citations in papercheck-demo.pdf",
            "3) General LLM assessment of papercheck-demo.pdf",
        ]
        assert any("Claim 1" in expander.label for expander in app.expander)
        next(b for b in app.button if b.label == "Previous analyses").click().run(timeout=30)
        assert not app.exception
        assert not any(e.label == "All history" for e in app.expander)
        assert any(c.label == "Select all" for c in app.checkbox)
        app.checkbox(key="history_select_all").check().run()
        assert app.session_state["selected_reports"] == [app.session_state["current_analysis_id"]]
        app.checkbox(key="history_select_all").uncheck().run()
        assert app.session_state["selected_reports"] == []
        assert not any(r.label == "PDF contents" for r in app.radio)
        view = next(s for s in app.selectbox if s.label == "View an analysis")
        view.select(app.session_state["current_analysis_id"]).run(timeout=30)
        assert not app.exception
        assert any(metric.label == "Total analysis time" for metric in app.metric)
        next(b for b in app.button if b.label == "New Analysis").click().run(timeout=30)
        next(b for b in app.button if b.label == "Current Analysis").click().run(timeout=30)
        assert any(metric.label == "Claims" for metric in app.metric)


def test_gemini_dropdown_and_ultrafast_option(settings, monkeypatch):
    from papercheck.providers.gemini_catalog import FREE_TIER_MODELS

    settings.preferred_provider = "gemini"
    settings.gemini_model = "gemini-3.1-flash-lite"
    settings.gemini_api_key = "synthetic-test-key"
    with TestClient(create_app(settings), client=("127.0.0.1", 50000)) as client:

        def local_request(method, url, **kwargs):
            kwargs.pop("timeout", None)
            return client.request(method, str(httpx.URL(url).raw_path, "ascii"), **kwargs)

        monkeypatch.setattr(httpx, "request", local_request)
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "papercheck" / "ui.py"))
        app.run(timeout=30)
        models = app.selectbox(key="gemini_model_choice")
        assert set(models.options) == set(FREE_TIER_MODELS)
        assert models.value == "gemini-3.1-flash-lite"
        models.select("gemini-2.5-flash").run()
        assert any("Using Google Gemini" in c.value and "gemini-2.5-flash" in c.value for c in app.caption)
        assert not app.main.selectbox
        advanced = next(e for e in app.expander if e.label == "Advanced")
        assert not advanced.proto.expanded  # collapsed by default
        assert app.checkbox(key="demo_mode").value is False  # a key is configured, so live is the default
        assert app.checkbox(key="abstract_only").value is False and app.checkbox(key="debug").value is False
        claims = app.slider(key="max_claims")
        assert (claims.min, claims.max, claims.value) == (1, 12, 5)
        slider = next(s for s in app.select_slider if s.label == "Sources checked per claim")
        assert slider.options[0] == "Auto" and slider.options[-1] == "30" and slider.value == "Auto"
        app.checkbox(key="abstract_only").check().run()
        assert not app.exception
        next(b for b in app.button if b.label == "About Paper Checker").click().run()
        next(b for b in app.button if b.label == "New Analysis").click().run()
        assert app.selectbox(key="gemini_model_choice").value == "gemini-2.5-flash"


def test_saved_password_and_provider_list_offers_only_cheap_or_free_options(settings, monkeypatch):
    settings.extra_providers = {"mistral": {"api_key": "saved-test-key", "model": "mistral-small-latest"}}
    settings.preferred_provider = "mistral"
    with TestClient(create_app(settings), client=("127.0.0.1", 50000)) as client:

        def local_request(method, url, **kwargs):
            kwargs.pop("timeout", None)
            return client.request(method, str(httpx.URL(url).raw_path, "ascii"), **kwargs)

        monkeypatch.setattr(httpx, "request", local_request)
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "papercheck" / "ui.py"))
        app.run(timeout=30)
        assert not app.exception and not app.error
        providers = app.selectbox(key="configure_provider")
        assert providers.options == [
            "Google Gemini", "OpenAI", "Anthropic / Claude", "DeepSeek", "Mistral",
            "Other / local OpenAI-compatible server",
        ]
        password = app.text_input(key="provider_key_mistral")
        assert password.value == "saved-test-key"
        assert password.proto.type == password.proto.PASSWORD
        assert any("Using Mistral · mistral-small-latest" in c.value for c in app.caption)
        app.text_input(key="provider_key_mistral").set_value("updated-test-key")
        app.checkbox(key="provider_remember").uncheck()
        next(b for b in app.button if b.label == "Save provider").click().run()
        assert not app.exception and not app.error
        assert settings.api_key_for("mistral") == "updated-test-key"
        next(b for b in app.button if b.label == "About Paper Checker").click().run()
        next(b for b in app.button if b.label == "New Analysis").click().run()
        assert app.selectbox(key="configure_provider").value == "mistral"
        assert app.text_input(key="provider_key_mistral").value == "updated-test-key"


def test_sidebar_selection_submitted_and_stop_available_in_progress_and_history(settings, paper, monkeypatch):
    from papercheck.models import CheckResult, RunConfig, RunReport, RunState

    settings.gemini_api_key = "test-gemini-key"
    settings.preferred_provider = "gemini"
    settings.extra_providers = {"mistral": {"api_key": "test-mistral-key", "model": "mistral-small-latest"}}
    store = Store(settings.data_dir)
    store.save_paper(paper)
    store.complete_report(
        RunReport(
            run=RunState(
                run_id="previous",
                config=RunConfig(paper_id=paper.paper_id, cutoff=date(2020, 1, 1)),
                status="completed",
            ),
            paper=paper,
            result=CheckResult(
                checker="falsification_v2",
                assessments=[],
                candidates=[],
                sources=[],
                counts={},
                summary="Previously saved assessment",
                limitations=[],
                timings={},
            ),
        )
    )
    used = []

    async def slow_review(self, paper):
        used.append(self.state.config.model_copy(deep=True))
        self.progress("falsification", 0.5, "Reviewing remaining claims")
        self.save("completed_claim", {"retained": True})
        await asyncio.Event().wait()

    monkeypatch.setattr("papercheck.pipeline.NoveltyChecker._run", slow_review)
    with TestClient(create_app(settings), client=("127.0.0.1", 50000)) as client:

        def local_request(method, url, **kwargs):
            kwargs.pop("timeout", None)
            return client.request(method, str(httpx.URL(url).raw_path, "ascii"), **kwargs)

        monkeypatch.setattr(httpx, "request", local_request)
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "papercheck" / "ui.py"))
        app.session_state["paper"] = paper.model_dump(mode="json")
        app.session_state["cutoff"] = date(2020, 1, 1)
        app.run(timeout=30)
        app.selectbox(key="configure_provider").select("mistral").run()
        app.text_input(key="configured_model_mistral").set_value("mistral-medium-latest").run()
        assert not app.main.selectbox
        assert any("Using Mistral · mistral-medium-latest" in c.value for c in app.caption)
        # Selection alone is sufficient with a saved key: Save provider is not
        # needed to keep the request consistent with the visible sidebar.
        assert settings.preferred_provider == "gemini"
        next(b for b in app.button if b.label == "Run Paper Check").click().run(timeout=30)
        assert not app.exception
        assert used and used[0].provider == "mistral" and used[0].model == "mistral-medium-latest"
        run_id = app.session_state["current_run"]
        assert any(b.label == "Stop analysis" for b in app.button)
        next(b for b in app.button if b.label == "About Paper Checker").click().run()
        next(b for b in app.button if b.label == "New Analysis").click().run()
        assert app.session_state["current_analysis_id"] == run_id
        next(b for b in app.button if b.label == "Current Analysis").click().run()
        assert any(b.label == "Stop analysis" for b in app.button)
        next(b for b in app.button if b.label == "Previous analyses").click().run()
        view = next(s for s in app.selectbox if s.label == "View an analysis")
        assert not any(run_id[:8] in option for option in view.options)
        view.select("previous").run()
        assert not app.get("progress")
        assert any("Previously saved assessment" in m.value for m in app.markdown)
        assert any(e.label.startswith("2) Relevance of the citations") for e in app.expander)
        assert any("Reference relevance was not assessed" in i.value for i in app.info)
        assert store.run(run_id).status == "running"
        app.run()  # An ordinary rerun must retain the selected saved report.
        assert not app.get("progress")
        assert any("Previously saved assessment" in m.value for m in app.markdown)
        next(b for b in app.button if b.label == "Current Analysis").click().run()
        assert app.get("progress")
        next(b for b in app.button if b.label == "Stop analysis").click().run()
        for _ in range(30):
            if client.get(f"/api/runs/{run_id}").json()["status"] == "interrupted":
                break
            time.sleep(0.02)
        app.run()
        assert not app.exception and not app.error
        state = store.run(run_id)
        assert state.status == "interrupted" and state.stop_requested_at
        assert state.finished_at and state.elapsed_seconds >= 0
        assert (store.run_dir(run_id) / "completed_claim.json").exists()
        assert any("Stopped by user" in info.value for info in app.info)
        assert not any(b.label == "Stop analysis" for b in app.button)


def test_approach_is_available_without_backend(monkeypatch):
    def unavailable(*args, **kwargs):
        raise httpx.ConnectError("Backend offline")

    monkeypatch.setattr(httpx, "request", unavailable)
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "papercheck" / "ui.py"))
    app.session_state["navigation"] = "The approach"
    app.run(timeout=30)
    assert not app.exception
    assert any("Annotated bibliography" in block.value and "Duhem" in block.value for block in app.markdown)
    assert not app.error
    # The workflow figure sits between the method text and the numbered steps, never as a raw marker.
    assert len(app.get("image")) == 1
    assert not any("<!-- figure" in block.value for block in app.markdown)


def test_about_credits_and_grouped_navigation_without_backend(monkeypatch):
    assert "https://" not in ABOUT and "## Sources" not in ABOUT
    assert all(name in APPROACH for name in ("Hanson", "Kobak", "Gopalakrishna", "Popper"))
    monkeypatch.setattr(
        httpx, "request", lambda *a, **kw: (_ for _ in ()).throw(httpx.ConnectError("Offline"))
    )
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "papercheck" / "ui.py"))
    app.session_state["navigation"] = "About Paper Checker"
    app.run(timeout=30)
    assert not app.exception and not app.error
    assert any(
        "Grégoire Mariethoz" in block.value and "GAIA Lab" in block.value and "UNIL" in block.value
        for block in app.markdown
    )
    assert any(e.label == "Analysis" for e in app.expander)
    assert any(b.label == "New Analysis" for b in app.button)


def test_completed_fragment_transitions_once_and_navigation_remains_usable(monkeypatch):
    import papercheck.ui as ui

    state = {
        "status": "completed",
        "progress": 1,
        "message": "Finished",
        "stage": "report",
        "elapsed_seconds": 12,
        "config": {"provider": "gemini", "model": "test"},
    }
    monkeypatch.setattr(ui, "request", lambda *a, **k: httpx.Response(200, json=state))
    app = AppTest.from_string("""
import streamlit as st
from papercheck.ui import progress_panel
st.session_state.passes = st.session_state.get("passes", 0) + 1
if st.button("About Paper Checker"):
    st.session_state.left = True
if st.session_state.get("left"):
    st.write("About page reached")
else:
    progress_panel("finished", from_history=True)
""").run(timeout=10)
    assert not app.exception
    assert app.session_state["passes"] == 2
    app.run(timeout=10)
    assert app.session_state["passes"] == 3
    app.button[0].click().run(timeout=10)
    assert not app.exception
    assert any("About page reached" in m.value for m in app.markdown)


def test_stale_progress_timer_does_not_render_on_history(monkeypatch):
    import papercheck.ui as ui

    def unexpected_request(*args, **kwargs):
        raise AssertionError("A stale timer must not fetch the current run on history")

    monkeypatch.setattr(ui, "request", unexpected_request)
    app = AppTest.from_string("""
import streamlit as st
from papercheck.ui import progress_panel
st.session_state.navigation = "Previous analyses"
st.write("Saved report")
progress_panel("running", from_history=True)
""").run()
    assert not app.exception
    assert not app.get("progress")
    assert any(m.value == "Saved report" for m in app.markdown)


def test_history_header_selection_preserves_other_pages(monkeypatch):
    import papercheck.ui as ui

    items = [
        {
            "title": f"Paper {i}",
            "model": "test",
            "elapsed_seconds": 10,
            "report_ready": True,
            "publication_available": True,
            "run": {
                "run_id": f"run{i}",
                "created_at": "2026-09-15T10:00:00",
                "status": "completed",
                "config": {"provider": "gemini"},
            },
        }
        for i in range(26)
    ]

    def history(method, path, **kwargs):
        assert method == "GET" and path == "/api/history"
        offset = kwargs["params"]["offset"]
        return httpx.Response(
            200,
            json={
                "items": items[offset : offset + 25],
                "total": 26,
                "active_count": 0,
                "clearable_count": 26,
            },
        )

    monkeypatch.setattr(ui, "request", history)
    app = AppTest.from_string("from papercheck.ui import history_page\nhistory_page()").run()
    app.checkbox(key="history_select_all").check().run()
    assert len(app.session_state["selected_reports"]) == 25
    app.checkbox(key="history_select_run0").uncheck().run()
    assert not app.checkbox(key="history_select_all").value
    next(b for b in app.button if b.label == "Next page").click().run()
    app.checkbox(key="history_select_all").check().run()
    assert len(app.session_state["selected_reports"]) == 25
    next(b for b in app.button if b.label == "Previous page").click().run()
    assert not app.checkbox(key="history_select_run0").value
    app.checkbox(key="history_select_all").check().run()
    app.checkbox(key="history_select_all").uncheck().run()
    assert app.session_state["selected_reports"] == ["run25"]
    assert not app.exception
