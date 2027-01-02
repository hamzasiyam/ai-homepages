"""Serve the page on this computer only, at http://127.0.0.1:8000

    python tools/serve.py

`python -m http.server` sends no cache rule. A browser then guesses how long a file stays good, and shows the old
page after a change, even on a reload. This server makes it ask for every file again.
"""
import functools
import http.server
from pathlib import Path


class Handler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    http.server.ThreadingHTTPServer(("127.0.0.1", 8000), functools.partial(Handler, directory=root)).serve_forever()
