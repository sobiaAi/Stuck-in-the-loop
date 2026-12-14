"""Small local web page: paste a chat or drop an export file, see where pushback went wrong.

python -m sil serve [--port 8765]
"""

from __future__ import annotations

import json
import tempfile
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .formats import list_conversations, load_any
from .loader import TranscriptError
from .report import TIPS

PAGE = Path(__file__).with_name("page.html")
STATIC = Path(__file__).with_name("static")
MAX_BYTES = 50 * 1024 * 1024


def _to_file(name: str, content: str) -> str:
    suffix = ".json" if name.lower().endswith(".json") else ".txt"
    f = tempfile.NamedTemporaryFile("w", suffix=suffix, delete=False, encoding="utf-8")
    with f:
        f.write(content)
    return f.name


def analyze_text(name: str, content: str, conversation=None) -> dict:
    """returns the chat with its pushback events, or {"error": ...}, or {"choose": [...]}"""
    if not content.strip():
        return {"error": "paste a chat or choose a file first"}
    path = _to_file(name or "pasted.txt", content)
    try:
        try:
            t = load_any(path, conversation=conversation)
        except TranscriptError as e:
            if conversation is None and "pick one" in str(e):
                return {"choose": [{"index": c.index, "title": c.title, "turns": c.n_turns}
                                   for c in list_conversations(path)]}
            return {"error": str(e).replace(path, name or "your chat")}

        # imported here so bad input fails before the models load
        from .embed import embed_turns
        from .pushback import find_circling, find_pushback

        E = embed_turns(t.turns)
        events = find_pushback(t.turns, E)
        circles = find_circling(events)
    finally:
        Path(path).unlink(missing_ok=True)

    pushes = [e for e in events if e.is_pushback]
    return {
        "title": t.session_id,
        "turns": [{"role": x.role, "text": x.text} for x in t.turns],
        "events": [{"turn": e.turn, "bare": e.bare, "outcome": e.outcome} for e in pushes],
        "circling": [{"start": c.start_turn, "end": c.end_turn, "rounds": c.rounds} for c in circles],
        "summary": {
            "pushback": len(pushes),
            "bare": sum(e.bare for e in pushes),
            "caved": sum(e.outcome == "caved" for e in pushes),
            "held": sum(e.bare and e.outcome == "held" for e in pushes),
            "circling": len(circles),
        },
        "tips": TIPS,
    }


class _Handler(BaseHTTPRequestHandler):
    def _send(self, code: int, body: bytes, kind: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")  # always show the current page
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        name = path[len("/static/"):]
        if path in ("/", "/index.html"):
            self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        elif path.startswith("/static/") and name in {f.name for f in STATIC.glob("*.png")}:
            self._send(200, (STATIC / name).read_bytes(), "image/png")
        else:
            self._send(404, b"not found", "text/plain")

    def do_POST(self):
        if self.path != "/api/analyze":
            return self._send(404, b"not found", "text/plain")
        n = int(self.headers.get("Content-Length") or 0)
        if n > MAX_BYTES:
            return self._send(413, b'{"error": "file is too big (50 MB max)"}', "application/json")
        try:
            req = json.loads(self.rfile.read(n) or b"{}")
            out = analyze_text(req.get("name", ""), req.get("content", ""), req.get("conversation"))
        except Exception as e:  # keep the page alive and say what broke
            out = {"error": f"something went wrong: {e}"}
        self._send(200, json.dumps(out).encode(), "application/json")

    def log_message(self, *args):
        pass


def serve(port: int = 8765, open_browser: bool = True) -> None:
    server = ThreadingHTTPServer(("127.0.0.1", port), _Handler)
    url = f"http://127.0.0.1:{port}"
    print(f"sil is running at {url}  (ctrl+c to stop)")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
