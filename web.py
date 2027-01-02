"""Jarvis in the browser: the same model and the same rule that nothing runs without your approval.

    python web.py [--port 8765] [--no-open]

The page is served to this computer only (127.0.0.1), and every request needs the key in the printed address.
"""
import argparse
import base64
import hmac
import io
import json
import os
import secrets
import signal
import subprocess
import sys
import threading
import time
import wave
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import gestures
import jarvis
import launcher

PAGES = Path(__file__).resolve().parent / "web"
FILES = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
         "/style.css": ("style.css", "text/css")}
MAX_BODY = 20_000_000                 # about five minutes of speech, or a large picture
MAX_OUTPUT = 200_000                  # characters of one command's output sent to the page
SECURITY = {
    "Content-Security-Policy": "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
                               "media-src blob:; img-src data:; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
    "X-Frame-Options": "DENY", "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-store",
}


class Session:
    """What has happened in the conversation, and the command waiting for an answer."""

    def __init__(self):
        self.changed = threading.Condition()
        self.events, self.epoch = [], 0
        self.busy = False
        self.pending = None           # {"id": ..., "reply": None} while a command waits for a button
        self.shown = 0                # output characters of the current command
        self.seen = time.monotonic()  # when a page with Gestures ticked last asked for news
        self.watcher = None           # the camera, while gestures are on
        self.camera = threading.Lock()

    def add(self, kind, **data):
        with self.changed:
            self.events.append({"type": kind, **data})
            self.changed.notify_all()

    # the four functions of jarvis.py that talk to the user
    def page_open(self):
        return time.monotonic() - self.seen < 45          # one with Gestures ticked asks at least every 20 seconds

    def gestures(self, on):
        """Turn the camera on or off for hand gestures."""
        with self.camera:
            if self.watcher and (not on or not self.watcher.running()):
                self.watcher.stop()
                self.watcher = None
            if on and not self.watcher:
                self.seen = time.monotonic()
                self.watcher = gestures.Watcher(lambda name: self.add("gesture", name=name),
                                                lambda text: self.add("error", text=text, camera=True), self.page_open)

    def say(self, text=""):
        if text.strip():
            self.add("note", text=text.strip("\n"))

    def show_output(self, line):
        if self.shown < MAX_OUTPUT:
            self.add("output", text=line[:MAX_OUTPUT - self.shown])
            self.shown += len(line)
            if self.shown >= MAX_OUTPUT:
                self.add("output", text="\n... (more output not shown)\n")

    def show_picture(self, data, kind, title, source):
        self.add("picture", data=f"data:image/{kind};base64,{base64.b64encode(data).decode()}", title=title, source=source)

    def ask_approval(self, command):
        return self.ask(command=command, shell=jarvis.SHELL, folder=os.getcwd(), web=jarvis._web_used)

    def ask_search(self, query):
        return self.ask(command=query, search=True)

    def ask(self, **details):
        ask = {"id": secrets.token_urlsafe(8), "reply": None}
        with self.changed:
            self.pending = ask
        self.add("approval", id=ask["id"], several=jarvis._several, **details)
        with self.changed:
            self.changed.wait_for(lambda: ask["reply"] is not None)
            self.pending = None
        self.shown = 0
        self.add("decision", id=ask["id"], reply=ask["reply"])
        return ask["reply"]

    def answer(self, ident, reply):
        """A button was clicked. Each question can be answered once."""
        with self.changed:
            ask = self.pending
            if not ask or ask["id"] != ident or ask["reply"] is not None or reply not in ("yes", "no", "stop"):
                return False
            ask["reply"] = reply
            self.changed.notify_all()
            return True

    def start(self, text, picture=None, name=""):
        with self.changed:
            if self.busy:
                return False
            self.busy = True
        shown = text if picture is None else f"[Picture: {name}] {text}".rstrip()
        self.add("user", text=shown)
        threading.Thread(target=self.turn, args=(text, picture), daemon=True).start()
        return True

    def speech(self, text):
        self.add("speech", text=text)        # the page fetches the sound if "Read aloud" is ticked

    def turn(self, text, picture=None):
        try:
            self.add("answer", text=jarvis.ask_bot(text, picture))
            jarvis.illustrate(text, picture)
        except jarvis.JarvisError as e:
            self.add("error", text=str(e))
        except Exception as e:                      # the page must not stay "thinking" for ever
            self.add("error", text=f"Something went wrong: {e!r}")
        finally:
            with self.changed:
                self.busy = False
                self.changed.notify_all()

    def reset(self):
        with self.changed:
            if self.busy:
                return False
            jarvis.history.clear()
            self.events, self.epoch = [], self.epoch + 1
            self.changed.notify_all()
            return True

    def since(self, after, epoch, was_busy, wait=20, camera=False):
        """Events the page has not seen, waiting a while for one to happen. `camera`: it has Gestures ticked."""
        if camera:
            self.seen = time.monotonic()

        def news():
            return self.epoch != epoch or len(self.events) > after or self.busy != was_busy
        with self.changed:
            self.changed.wait_for(news, timeout=wait)
            if self.epoch != epoch:
                after = 0
            return {"events": self.events[after:], "next": len(self.events), "epoch": self.epoch, "busy": self.busy}


session = Session()


def stop_command():
    process = jarvis.running
    if process is None:
        return False
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(process.pid)], capture_output=True)
        else:
            os.killpg(process.pid, signal.SIGKILL)       # the command and anything it started
    except (OSError, ProcessLookupError):
        return False
    return True


speech_lock = threading.Lock()        # the speech models are not used by two requests at once
listen_lock = threading.Lock()        # separate, so listening does not wait for the voice
wake = jarvis.Wake()


def spoken_wav(text):
    import numpy as np
    with speech_lock:
        parts = list(jarvis.synthesize(text))
    if not parts:
        return b""
    samples = np.concatenate([p[0] for p in parts])
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(parts[0][1])
        w.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())
    return out.getvalue()


def samples(raw, rate):
    """Audio sent by the page as 32-bit float samples, at the rate the speech model takes."""
    try:
        import numpy as np
    except ImportError:
        raise jarvis.JarvisError("Voice input is not set up. Run: pip install -r requirements.txt") from None
    if not 8000 <= rate <= 192000 or len(raw) % 4:
        raise jarvis.JarvisError("That recording could not be read.")
    audio = np.frombuffer(raw, dtype="<f4")
    if len(audio) and rate != jarvis.SAMPLE_RATE:
        length = int(len(audio) * jarvis.SAMPLE_RATE / rate)
        audio = np.interp(np.linspace(0, len(audio) - 1, length), np.arange(len(audio)), audio)
    return audio.astype("float32")


def heard(raw, rate):
    """Text for a recording."""
    audio = samples(raw, rate)
    if not len(audio):
        return ""
    with listen_lock:
        return jarvis.transcribe(audio)


def woken(raw, rate, reset, follow=False):
    """The next block from the page's microphone, while the wake word is on."""
    audio = samples(raw, rate)
    with listen_lock:
        if reset:
            wake.reset()
            if follow:                          # just answered: no "hey Jarvis" needed
                wake.awake = float(jarvis.WAKE_WAIT)
        try:
            jarvis.load_whisper()
            text = wake.feed(audio) if len(audio) else ""
        except ImportError:
            raise jarvis.JarvisError("Voice input is not set up. Run: pip install -r requirements.txt") from None
        return {"text": text, "awake": wake.awake > 0}


class Handler(BaseHTTPRequestHandler):
    key = ""

    def log_message(self, *args):
        pass                                      # keep the terminal quiet

    def reply(self, code, body=b"", kind="application/json"):
        if not isinstance(body, bytes):
            body = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind + ("; charset=utf-8" if kind.startswith("text") else ""))
        self.send_header("Content-Length", str(len(body)))
        for name, value in SECURITY.items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def local(self):
        """Refuse other host names, so a web site cannot point its own name at this server (DNS rebinding)."""
        port = self.server.server_address[1]
        return self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}")

    def allowed(self):
        return hmac.compare_digest(self.headers.get("X-Jarvis-Key", "").encode(), self.key.encode())

    def do_GET(self):
        url = urlsplit(self.path)
        if not self.local():
            return self.reply(403, {"error": "Wrong address."})
        if url.path in FILES:
            name, kind = FILES[url.path]
            return self.reply(200, (PAGES / name).read_bytes(), kind)
        if url.path != "/api/events":
            return self.reply(404, {"error": "Not found."})
        if not self.allowed():
            return self.reply(401, {"error": "Wrong key."})
        query = {k: v[0] for k, v in parse_qs(url.query).items()}
        try:
            after, epoch = max(0, int(query.get("after", 0))), int(query.get("epoch", 0))
        except ValueError:
            return self.reply(400, {"error": "Bad request."})
        self.reply(200, {"name": jarvis.BOT, **session.since(after, epoch, query.get("busy") == "1",
                                                            camera="camera" in query)})

    def do_POST(self):
        url = urlsplit(self.path)
        if not self.local():
            return self.reply(403, {"error": "Wrong address."})
        if not self.allowed():
            return self.reply(401, {"error": "Wrong key."})
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 <= size <= MAX_BODY:
                return self.reply(413, {"error": "That is too long or too large (20 MB at most)."})
            raw = self.rfile.read(size)
            if url.path == "/api/listen":
                return self.reply(200, {"text": heard(raw, int(parse_qs(url.query).get("rate", ["0"])[0]))})
            if url.path == "/api/wake":
                query = parse_qs(url.query)
                return self.reply(200, woken(raw, int(query.get("rate", ["0"])[0]), "reset" in query, "follow" in query))
            if url.path == "/api/look":
                head, _, raw = raw.partition(b"\n")    # a line of JSON, then the file: a long question fits no address
                data = json.loads(head or b"{}")
                text, name = str(data.get("text", "")).strip(), str(data.get("name", "picture"))[:100]
                if not raw:
                    return self.reply(400, {"error": "That picture is empty."})
                return self.reply(200, {}) if session.start(text, raw, name) else self.reply(409, {"error": "Still working."})
            data = json.loads(raw or b"{}")
            if url.path == "/api/send":
                text = str(data.get("text", "")).strip()
                if not text:
                    return self.reply(400, {"error": "Nothing to send."})
                return self.reply(200, {}) if session.start(text) else self.reply(409, {"error": "Still working."})
            if url.path == "/api/approve":
                if session.answer(data.get("id"), data.get("reply")):
                    return self.reply(200, {})
                return self.reply(409, {"error": "That command is no longer waiting."})
            if url.path == "/api/gestures":
                session.gestures(bool(data.get("on")))
                return self.reply(200, {})
            if url.path == "/api/stop":
                return self.reply(200, {"stopped": stop_command()})
            if url.path == "/api/new":
                return self.reply(200, {}) if session.reset() else self.reply(409, {"error": "Still working."})
            if url.path == "/api/speak":
                return self.reply(200, spoken_wav(str(data.get("text", ""))), "audio/wav")
            self.reply(404, {"error": "Not found."})
        except jarvis.JarvisError as e:
            self.reply(500, {"error": str(e)})
        except Exception as e:
            self.reply(500, {"error": f"Something went wrong: {e}"})


def connect():
    """Point jarvis.py at the page instead of the terminal."""
    jarvis.say, jarvis.show_output, jarvis.ask_approval = session.say, session.show_output, session.ask_approval
    jarvis.ask_search, jarvis.speech = session.ask_search, session.speech
    jarvis.show_picture = session.show_picture
    # No keyboard for commands: they must not wait for typing in the terminal behind the page.
    jarvis.RUN_OPTIONS = {"stdin": subprocess.DEVNULL}
    if os.name == "nt":
        jarvis.RUN_OPTIONS["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        jarvis.RUN_OPTIONS["start_new_session"] = True


def main(argv=None):
    ap = argparse.ArgumentParser(description="Use Jarvis in your browser.")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-open", action="store_true", help="do not open the browser")
    args = ap.parse_args(argv)
    connect()
    Handler.key = secrets.token_urlsafe(24)
    try:
        server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    except OSError as e:
        print(f"Cannot use port {args.port}: {e}. Try --port with another number.", file=sys.stderr)
        return 1
    server.daemon_threads = True
    address = f"http://127.0.0.1:{server.server_address[1]}/#key={Handler.key}"
    try:
        with launcher.llama():                  # starts llama-server if setup.py saved a command for it
            print(f"{jarvis.BOT} is at:\n\n  {address}\n\nKeep that address to yourself. Press Ctrl+C to quit.",
                  flush=True)
            if not args.no_open:
                webbrowser.open(address)
            try:
                server.serve_forever()
            finally:
                stop_command()
                session.gestures(False)
    except KeyboardInterrupt:
        print()
    except jarvis.JarvisError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
