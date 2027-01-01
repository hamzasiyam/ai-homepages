"""Render verification screenshots of the live page in headless Chrome (SwiftShader WebGL2).

    python tools/shoot.py NAME[:QUERY] ...      e.g.  bust  full:cam=full  h2:hover=2

Serves the repo root, opens `/?shot=1&upload=NAME&QUERY` once per shot, and saves the PNG that
main.js POSTs to `/__shot/NAME` as `shots/NAME.png`. Query keys main.js reads: cam, hover, yaw,
pitch, dist, ty. Set CHROME to a chrome, edge, or chromium binary to override the browser.
The file name must be that browser; any other program is refused. SHOT_SIZE is WxH
(default 1600x1000), digits only.
"""
import base64
import http.server
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "shots"
CHROME_WIN = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
EDGE_WIN = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
# Basenames we are willing to execute, in the folder that CHROME names.
BASENAMES = frozenset({
    "chrome.exe",
    "chrome",
    "msedge.exe",
    "msedge",
    "google-chrome",
    "chromium",
    "chromium-browser",
})
# Everything this tool can start, by kind.
BROWSERS = {"chrome-win": CHROME_WIN, "edge-win": EDGE_WIN, **{name: name for name in BASENAMES}}
FLAGS = (
    "--headless=new",
    "--use-angle=swiftshader",
    "--enable-unsafe-swiftshader",
    "--ignore-gpu-blocklist",
    "--force-device-scale-factor=1",
    "--no-first-run",
    "--no-default-browser-check",
    "--hide-scrollbars",
)
CAMS = frozenset({"full", "bust", "profile"})
_SIZE = re.compile(r"([1-9]\d{1,4})x([1-9]\d{1,4})\Z")
_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}\Z")
_NUMBER = re.compile(r"[+-]?\d+(?:\.\d+)?\Z")


class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *a, **k):
        super().__init__(*a, directory=str(ROOT), **k)

    def do_POST(self):
        name = Path(self.path.split("/__shot/", 1)[-1]).name  # basename only: no path traversal
        body = self.rfile.read(int(self.headers.get("Content-Length", 0))).decode()
        if not self.path.startswith("/__shot/") or not name or "," not in body:
            self.send_error(400)
            return
        (OUT / f"{name}.png").write_bytes(base64.b64decode(body.split(",", 1)[1]))
        self.send_response(204)
        self.end_headers()

    def log_message(self, *a):
        pass


def _same(path, known):
    return os.path.normcase(str(Path(path).resolve())) == os.path.normcase(str(Path(known).resolve()))


def choose_browser(override, override_is_file, have_chrome_win, have_edge_win, have_google_chrome, have_chromium):
    """Pick a fixed browser. Returns (kind, directory or None).

    kind is a key of BROWSERS. directory is set only when CHROME names another
    install: that browser is looked for there.
    """
    if override:
        path = Path(override)
        base = path.name.lower()
        if base not in BASENAMES:
            sys.exit("CHROME must be chrome, edge, or chromium")
        if not override_is_file:
            sys.exit("no Chrome/Edge found: set CHROME")
        if _same(path, CHROME_WIN):
            return "chrome-win", None
        if _same(path, EDGE_WIN):
            return "edge-win", None
        return base, path.resolve().parent
    if have_chrome_win:
        return "chrome-win", None
    if have_edge_win:
        return "edge-win", None
    if have_google_chrome:
        return "google-chrome", None
    if have_chromium:
        return "chromium", None
    sys.exit("no Chrome/Edge found: set CHROME")


def window_arg(raw):
    match = _SIZE.fullmatch(raw)
    if not match:
        sys.exit("SHOT_SIZE must look like 1600x1000")
    return "--window-size=" + match.group(1) + "," + match.group(2)


def parse_shot(spec):
    name, sep, query = spec.partition(":")
    if not _NAME.fullmatch(name):
        sys.exit("bad shot name: " + name)
    if not sep or query == "":
        return name, ""
    clean = []
    for part in query.split("&"):
        key, eq, val = part.partition("=")
        if eq != "=" or not _check_query(key, val):
            sys.exit("bad shot query: " + query)
        clean.append(key + "=" + val)
    return name, "&".join(clean)


def _check_query(key, val):
    if key == "cam":
        return val in CAMS
    if key == "hover":
        return val == "-1" or (len(val) == 1 and val in "012345")
    if key in ("yaw", "pitch", "dist", "ty"):
        return _NUMBER.fullmatch(val) is not None
    return False


def build_url(port, name, query):
    url = "http://127.0.0.1:" + str(port) + "/?shot=1&upload=" + name
    if query:
        url += "&" + query
    return url


def browser_path(kind, directory):
    """What to run: a program of BROWSERS, never the raw CHROME string."""
    exe = BROWSERS.get(kind)
    if exe is None:
        sys.exit("no Chrome/Edge found: set CHROME")
    if directory is None:
        return exe
    found = directory / exe
    if not found.is_file() or found.resolve().name.lower() not in BASENAMES:
        sys.exit("CHROME must be chrome, edge, or chromium")
    return str(found)


def open_browser(kind, directory, window, profile, url):
    return subprocess.Popen(
        [browser_path(kind, directory), *FLAGS, window, profile, url],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, shell=False)


def main(argv=None):
    shots = sys.argv[1:] if argv is None else list(argv)
    if not shots:
        sys.exit(__doc__)
    parsed = [parse_shot(spec) for spec in shots]
    window = window_arg(os.environ.get("SHOT_SIZE", "1600x1000"))
    override = os.environ.get("CHROME", "")
    kind, directory = choose_browser(
        override,
        bool(override) and Path(override).is_file(),
        Path(CHROME_WIN).is_file(),
        Path(EDGE_WIN).is_file(),
        shutil.which("google-chrome") is not None,
        shutil.which("chromium") is not None,
    )
    OUT.mkdir(exist_ok=True)
    profile = "--user-data-dir=" + str(OUT / ".chrome-profile")
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    failed = 0
    try:
        for name, query in parsed:
            png = OUT / f"{name}.png"
            png.unlink(missing_ok=True)
            url = build_url(port, name, query)
            proc = open_browser(kind, directory, window, profile, url)
            t0 = time.time()
            while not png.exists() and time.time() - t0 < 120 and proc.poll() is None:
                time.sleep(0.25)
            time.sleep(0.3)  # let the write finish
            proc.kill()
            proc.wait()
            if png.exists():
                print(f"{png.relative_to(ROOT)}  ({time.time() - t0:.1f}s)")
            else:
                failed += 1
                print(f"FAILED {name}: no image after {time.time() - t0:.0f}s", file=sys.stderr)
    finally:
        server.shutdown()
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
