"""Command line entry point (python -m papercheck.cli): launch/stop, serve the API, start the UI,
analyze one PDF without the server (check, demo) and score a report (evaluate).
"""

import argparse
import asyncio
import json
import logging
import multiprocessing
import subprocess
import sys
import uuid
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path

from .demo_document import demo_pdf
from .models import RunConfig, RunState
from .parser import parse_pdf
from .pipeline import execute_run
from .providers.scholarly import AuditedHTTP, enrich_paper
from .settings import Settings
from .storage import Store


async def run_check(args):
    """Parse one PDF (or the built-in demo PDF), run a full analysis in this process and print
    where the report was saved. Live mode makes literature requests and model calls."""
    settings = Settings()
    if args.data_dir:
        settings.data_dir = Path(args.data_dir)
    store = Store(settings.data_dir)
    demo = args.command == "demo" or args.mode == "demo"
    content = Path(args.pdf).read_bytes() if args.pdf else demo_pdf()
    digest = store.save_document(content)
    logging.getLogger(__name__).info("stage=parsing Reading PDF")
    with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as pool:
        paper = await asyncio.get_running_loop().run_in_executor(
            pool,
            parse_pdf,
            str(store.document_path(digest)),
            Path(args.pdf).name if args.pdf else "papercheck-demo.pdf",
            settings.max_pdf_pages,
        )
        if not demo:
            http = AuditedHTTP(settings, store)
            try:
                paper = await enrich_paper(paper, http)
            finally:
                await http.close()
        logging.getLogger(__name__).info(
            "stage=parsing paper=%s pages=%s complete", paper.paper_id, paper.page_count
        )
        # Originality cutoff: --cutoff, else the exact publication date found; never guessed.
        cutoff = date.fromisoformat(args.cutoff) if args.cutoff else paper.suggested_cutoff
        if cutoff is None:
            raise SystemExit(
                "Publication date is unknown or imprecise. Supply --cutoff YYYY-MM-DD (first public release)."
            )
        if not date(1500, 1, 2) <= cutoff <= date.today():
            raise SystemExit("Cutoff must be a historical date between 1500 and today.")
        store.save_paper(paper)
        provider = settings.resolve_provider(args.provider)
        if not demo and not settings.providers()[provider]["ready"]:
            raise SystemExit(f"Configure {provider} in .env, or use --mode demo.")
        config = RunConfig(
            paper_id=paper.paper_id,
            cutoff=cutoff,
            mode="demo" if demo else "live",
            provider=provider,
            model=args.model,
            cutoff_basis="CLI --cutoff" if args.cutoff else (paper.cutoff_basis or "PDF date"),
            analysis_depth=args.depth,
            max_claims=args.claims,
            # Evaluation only: a text file of DOIs (one per line) never used as evidence.
            excluded_dois=Path(args.exclude_dois).read_text(encoding="utf-8").split()
            if args.exclude_dois
            else [],
        )
        state = RunState(run_id=uuid.uuid4().hex, config=config)
        store.save_run(state)
        await execute_run(settings, store, state, pool)
        current = store.run(state.run_id)
        if current.status != "completed":
            raise SystemExit(f"Run {current.run_id}: {current.error or current.message}")
        print(
            json.dumps(
                {
                    "run_id": current.run_id,
                    "mode": config.mode,
                    "provider": config.provider,
                    "report": str(store.run_dir(current.run_id) / "report.json"),
                },
                indent=2,
            )
        )


def main():
    """Parse the command line and dispatch to the chosen command."""
    parser = argparse.ArgumentParser(description="PaperCheck local novelty prototype")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("launch", help="Start both local services in the background")
    sub.add_parser("stop", help="Stop only services started by the native launcher")
    serve = sub.add_parser("serve", help="Start FastAPI on localhost")
    serve.add_argument("--port", type=int, default=8001)
    ui = sub.add_parser("ui", help="Start the Streamlit browser interface")
    ui.add_argument("--port", type=int, default=8501)
    for name in ("check", "demo"):
        command = sub.add_parser(
            name, help="Analyze a PDF" if name == "check" else "Run an offline demonstration"
        )
        command.add_argument("pdf", nargs="?" if name == "demo" else None)
        command.add_argument("--cutoff")
        command.add_argument("--mode", choices=["live", "demo"], default="live")
        command.add_argument("--provider", choices=["auto", *Settings().providers()], default="auto")
        # Only the depths offered to new runs; legacy depths exist only in saved reports.
        command.add_argument("--model", help="Model ID for this run (default: the provider's saved model)")
        command.add_argument("--depth", choices=["abstract_first", "full_papers", "debug"], default="full_papers")
        command.add_argument("--claims", type=int, choices=range(1, 13), metavar="1-12",
                             help="Claims assessed in detail (default 5)")
        command.add_argument("--exclude-dois", help="Evaluation only: file of DOIs never used as evidence")
        command.add_argument("--data-dir")
    evaluate = sub.add_parser("evaluate", help="Evaluate a report against reviewed ground truth")
    evaluate.add_argument("ground_truth")
    evaluate.add_argument("report")
    evaluate.add_argument("--output")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    # HTTP client log lines may include URLs; keep network libraries quiet.
    for name in ("httpx", "httpcore", "google_genai"):
        logging.getLogger(name).setLevel(logging.WARNING)
    if args.command == "launch":
        from .launcher import launch

        launch()
    elif args.command == "stop":
        from .launcher import stop

        stop()
    elif args.command == "serve":
        import uvicorn

        uvicorn.run("papercheck.api:app", host="127.0.0.1", port=args.port, workers=1)
    elif args.command == "ui":
        subprocess.run(
            [
                sys.executable,
                "-m",
                "streamlit",
                "run",
                str(Path(__file__).with_name("ui.py")),
                "--server.address",
                "127.0.0.1",
                "--server.port",
                str(args.port),
                "--browser.gatherUsageStats",
                "false",
                "--client.toolbarMode",
                "minimal",
            ],
            check=True,
        )
    elif args.command == "evaluate":
        from .evaluation import evaluate_report

        result = evaluate_report(Path(args.ground_truth), Path(args.report))
        output = json.dumps(result, indent=2)
        if args.output:
            target = Path(args.output)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(output, encoding="utf-8")
        print(output)
    else:
        asyncio.run(run_check(args))


if __name__ == "__main__":
    main()
