"""Native Python launcher for machines that disable PowerShell scripts.

`launch` starts the API (port 8001) and the Streamlit UI (port 8501) as background processes and
records them; `stop` ends only the processes it recorded. Called by cli.py (launch, stop).
"""

import json
import os
import subprocess
import sys
import time

import httpx
import psutil

from .settings import ROOT, Settings


def launch():
    """Start whichever of the API and UI is not already answering, wait until each is ready, and
    record its PID in .papercheck/launcher/native_processes.json. Logs go to the same folder."""
    settings = Settings()
    directory = settings.data_dir.resolve() / "launcher"
    directory.mkdir(parents=True, exist_ok=True)
    record = directory / "native_processes.json"
    owned = json.loads(record.read_text("utf-8")) if record.exists() else []
    targets = [
        ("api", "http://127.0.0.1:8001/api/health", ["-m", "papercheck.cli", "serve"]),
        (
            "ui",
            "http://127.0.0.1:8501/_stcore/health",
            [
                "-m",
                "streamlit",
                "run",
                str(ROOT / "papercheck" / "ui.py"),
                "--server.address",
                "127.0.0.1",
                "--server.port",
                "8501",
                "--server.headless",
                "true",
                "--browser.gatherUsageStats",
                "false",
                "--client.toolbarMode",
                "minimal",
            ],
        ),
    ]
    for role, url, arguments in targets:
        try:
            response = httpx.get(url, timeout=2)
            if response.is_success:
                # Something answers on 8001 but is not PaperCheck: refuse rather than share the port.
                if role == "api" and "providers" not in response.json():
                    raise RuntimeError("Port 8001 is occupied by a different service.")
                print(f"{role}: already running")
                continue
        except httpx.HTTPError:
            pass
        with (
            (directory / f"{role}.out.log").open("ab") as out,
            (directory / f"{role}.err.log").open("ab") as err,
        ):
            process = subprocess.Popen(
                [sys.executable, *arguments],
                cwd=ROOT,
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=err,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                start_new_session=os.name != "nt",
            )
        # PID plus creation time and executable identify the process, so stop() never kills a
        # different process that later reused the PID.
        identity = psutil.Process(process.pid)
        owned.append(
            {"pid": process.pid, "created": identity.create_time(), "exe": identity.exe(), "role": role}
        )
        record.write_text(json.dumps(owned, indent=2), encoding="utf-8")
        ready = False
        # Wait up to about 20 s (40 x 0.5 s) for the health URL to answer.
        for _ in range(40):
            if process.poll() is not None:
                raise RuntimeError(f"{role} exited. Inspect {directory / (role + '.err.log')}")
            try:
                if httpx.get(url, timeout=1).is_success:
                    ready = True
                    break
            except httpx.HTTPError:
                pass
            time.sleep(0.5)
        if not ready:
            raise RuntimeError(f"{role} did not become ready; inspect its launcher log.")
        print(f"{role}: ready (PID {process.pid})")
    print("PaperCheck: http://127.0.0.1:8501")
    print("API docs:   http://127.0.0.1:8001/docs")


def stop():
    """Terminate the recorded API and UI processes (and their children), then delete the record.
    Processes not started by launch() are left alone."""
    record = Settings().data_dir.resolve() / "launcher" / "native_processes.json"
    if not record.exists():
        print("No native-launcher processes are recorded.")
        return
    for entry in json.loads(record.read_text("utf-8")):
        try:
            process = psutil.Process(entry["pid"])
            if abs(process.create_time() - entry["created"]) > 0.01 or process.exe() != entry["exe"]:
                continue
            command = process.cmdline()
            if "papercheck.cli" not in command and str(ROOT / "papercheck" / "ui.py") not in command:
                continue
            descendants = process.children(recursive=True)
            for child in reversed(descendants):
                child.terminate()
            process.terminate()
            psutil.wait_procs([process, *descendants], timeout=5)
            print(f"Stopped PaperCheck {entry['role']}")
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    record.unlink()
