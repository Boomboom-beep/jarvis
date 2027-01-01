"""Starts llama-server along with Jarvis and shuts it down again, using the command saved by setup.py."""
import contextlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
from pathlib import Path

import jarvis

CONFIG = Path.home() / ".config" / "jarvis" / "llama.json"
LOG = jarvis.VOICE_DIR / "llama-server.log"
LOAD_LIMIT = 900                 # seconds a model may take to load


def load():
    """The saved {"command": ..., "folder": ...}, or None when setup.py has not saved one."""
    try:
        saved = json.loads(CONFIG.read_text(encoding="utf-8"))
        return saved if isinstance(saved["command"], str) and isinstance(saved["folder"], str) else None
    except FileNotFoundError:
        return None
    except (OSError, ValueError, KeyError, TypeError):
        raise jarvis.JarvisError(f"Cannot read {CONFIG}. Run: python setup.py") from None


def health():
    """The HTTP status of the server's health check, or None when nothing answers."""
    try:
        with jarvis.local_http.open(jarvis.SERVER + "/health", timeout=5) as response:
            return response.status
    except urllib.error.HTTPError as e:
        return e.code
    except (OSError, ValueError):
        return None


def start(saved):
    LOG.parent.mkdir(parents=True, exist_ok=True)
    options = {"stdin": subprocess.DEVNULL, "stderr": subprocess.STDOUT, "cwd": saved["folder"]}
    # In a group of its own: Ctrl+C reaches only Jarvis, which then stops the server and anything it started.
    if os.name == "nt":
        command, options["shell"] = saved["command"], True
        options["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        command = [shutil.which("bash") or "/bin/sh", "-c", saved["command"]]
        options["start_new_session"] = True
    try:
        with open(os.open(LOG, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "wb") as log:
            return subprocess.Popen(command, stdout=log, **options)
    except OSError as e:
        raise jarvis.JarvisError(f"Could not start llama-server: {e}. Run: python setup.py") from None


def alive(process):
    """Whether the command, or anything it started, is still running."""
    if process.poll() is None:
        return True
    if os.name == "nt":
        return False
    try:
        os.killpg(process.pid, 0)
        return True
    except OSError:
        return False


def quit_signals():
    """The signals that ask Jarvis to quit, as far as this system has them."""
    return [getattr(signal, name) for name in ("SIGINT", "SIGTERM", "SIGHUP", "SIGQUIT", "SIGBREAK")
            if hasattr(signal, name)]


def stop(process):
    # Nothing may cut this short: a second Ctrl+C or `kill`, or the second hang-up a closing window sends.
    old = {number: signal.signal(number, signal.SIG_IGN) for number in quit_signals()}
    try:
        if not alive(process):
            return
        with contextlib.suppress(OSError):          # the window may be gone; the server must be stopped all the same
            print("Stopping llama-server...", flush=True)
        if os.name == "nt":
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(process.pid)], capture_output=True)
        else:
            for number in (signal.SIGTERM, signal.SIGKILL):
                with contextlib.suppress(OSError):
                    os.killpg(process.pid, number)
                end = time.monotonic() + 10
                while alive(process) and time.monotonic() < end:
                    time.sleep(0.1)
                if not alive(process):
                    return
    finally:
        for number, handler in old.items():
            signal.signal(number, handler)


def last_lines():
    try:
        with open(LOG, "rb") as log:
            log.seek(max(0, os.path.getsize(LOG) - 4000))
            return jarvis.printable("\n".join(log.read().decode(errors="replace").splitlines()[-15:]))
    except OSError:
        return ""


def wait_until_ready(process):
    print(f"Waiting for llama-server to load the model (its messages go to {LOG})...", flush=True)
    end = time.monotonic() + LOAD_LIMIT
    while health() != 200:
        if not alive(process):
            raise jarvis.JarvisError(f"llama-server stopped while starting:\n{last_lines()}")
        if time.monotonic() > end:
            raise jarvis.JarvisError(f"llama-server did not become ready at {jarvis.SERVER}. Check that your command "
                                     f"uses that port, and see {LOG}.")
        time.sleep(0.5)
    print("llama-server is ready.", flush=True)


def leave(number, frame):
    for other in quit_signals():                    # one is enough: another must not interrupt the shutting down
        signal.signal(other, signal.SIG_IGN)
    raise SystemExit(128 + number)                  # so closing the terminal or `kill` still stops the server


@contextlib.contextmanager
def held():
    """Keep a signal back until the server has been started and noted, or nobody would know to stop it."""
    caught = []
    old = {number: signal.getsignal(number) for number in quit_signals()}
    for number, handler in old.items():
        if handler != signal.SIG_IGN:
            signal.signal(number, lambda number, frame: caught.append(number))
    try:
        yield
    finally:
        for number, handler in old.items():
            signal.signal(number, handler)
        if caught:
            signal.raise_signal(caught[0])


@contextlib.contextmanager
def llama():
    """Run the saved command for as long as the block lasts. Does nothing without one."""
    saved = load()
    if not saved:
        yield
        return
    port = re.search(r"--port[ =]+(\d+)", saved["command"])
    if port and not os.environ.get("JARVIS_SERVER"):
        jarvis.SERVER = f"http://127.0.0.1:{port[1]}"
    if health() is not None:                         # started by hand: use it, and leave it running afterwards
        print(f"Using the llama-server already running at {jarvis.SERVER}.", flush=True)
        yield
        return
    handlers = {}
    for number in quit_signals():                    # Ctrl+C already has Python's own handler
        if signal.getsignal(number) == signal.SIG_DFL:
            handlers[number] = signal.signal(number, leave)
    process = None
    try:
        with held():
            process = start(saved)
        wait_until_ready(process)
        yield
    finally:
        if process:
            stop(process)
        for number, old in handlers.items():
            signal.signal(number, old)
