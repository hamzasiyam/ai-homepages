"""Render verification screenshots of the live page in headless Chrome (SwiftShader WebGL2).

    python tools/shoot.py NAME[:QUERY] ...      e.g.  full  bust:cam=bust  h2:cam=bust&hover=2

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
# Basenames we are willing to execute. The process image is always one of the
# literals in open_browser, never the raw CHROME string.
BASENAMES = frozenset({
    "chrome.exe",
    "chrome",
    "msedge.exe",
    "msedge",
    "google-chrome",
    "chromium",
    "chromium-browser",
})
CAMS = frozenset({"full", "bust", "profile"})
_SIZE = re.compile(r"([1-9]\d{1,4})x([1-9]\d{1,4})\Z")
_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}\Z")
_NUMBER = re.compile(r"[+-]?\d+(?:\.\d+)?\Z")
_HEADLESS = "--headless=new"
_SWIFT = "--use-angle=swiftshader"
_SWIFT_OK = "--enable-unsafe-swiftshader"
_GPU = "--ignore-gpu-blocklist"
_SCALE = "--force-device-scale-factor=1"
_NO_FIRST = "--no-first-run"
_NO_DEFAULT = "--no-default-browser-check"
_NO_SCROLL = "--hide-scrollbars"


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

    kind is 'chrome-win', 'edge-win', or a name in BASENAMES. directory is set
    only when the browser is not one of the hardcoded installs, so the caller
    can put that folder first on PATH and still execute a literal basename.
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


def _browser_env(kind, directory):
    """PATH override for a checked basename. Hardcoded installs pass directory None."""
    if directory is None or kind in ("chrome-win", "edge-win"):
        return None
    found = directory / kind
    if not found.is_file() or found.resolve().name.lower() not in BASENAMES:
        sys.exit("CHROME must be chrome, edge, or chromium")
    env = os.environ.copy()
    env["PATH"] = str(directory) + os.pathsep + env.get("PATH", "")
    return env


def open_browser(kind, directory, window, profile, url):
    """Start one fixed browser. The executable is a literal at each call."""
    env = _browser_env(kind, directory)
    out = subprocess.DEVNULL
    err = subprocess.DEVNULL
    if kind == "chrome-win":
        return subprocess.Popen(
            [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
             _HEADLESS, _SWIFT, _SWIFT_OK, _GPU, _SCALE, window,
             _NO_FIRST, _NO_DEFAULT, _NO_SCROLL, profile, url],
            stdout=out, stderr=err, shell=False, env=env)
    if kind == "edge-win":
        return subprocess.Popen(
            [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
             _HEADLESS, _SWIFT, _SWIFT_OK, _GPU, _SCALE, window,
             _NO_FIRST, _NO_DEFAULT, _NO_SCROLL, profile, url],
            stdout=out, stderr=err, shell=False, env=env)
    if kind == "chrome.exe":
        return subprocess.Popen(
            ["chrome.exe",
             _HEADLESS, _SWIFT, _SWIFT_OK, _GPU, _SCALE, window,
             _NO_FIRST, _NO_DEFAULT, _NO_SCROLL, profile, url],
            stdout=out, stderr=err, shell=False, env=env)
    if kind == "msedge.exe":
        return subprocess.Popen(
            ["msedge.exe",
             _HEADLESS, _SWIFT, _SWIFT_OK, _GPU, _SCALE, window,
             _NO_FIRST, _NO_DEFAULT, _NO_SCROLL, profile, url],
            stdout=out, stderr=err, shell=False, env=env)
    if kind == "google-chrome":
        return subprocess.Popen(
            ["google-chrome",
             _HEADLESS, _SWIFT, _SWIFT_OK, _GPU, _SCALE, window,
             _NO_FIRST, _NO_DEFAULT, _NO_SCROLL, profile, url],
            stdout=out, stderr=err, shell=False, env=env)
    if kind == "chromium":
        return subprocess.Popen(
            ["chromium",
             _HEADLESS, _SWIFT, _SWIFT_OK, _GPU, _SCALE, window,
             _NO_FIRST, _NO_DEFAULT, _NO_SCROLL, profile, url],
            stdout=out, stderr=err, shell=False, env=env)
    if kind == "chromium-browser":
        return subprocess.Popen(
            ["chromium-browser",
             _HEADLESS, _SWIFT, _SWIFT_OK, _GPU, _SCALE, window,
             _NO_FIRST, _NO_DEFAULT, _NO_SCROLL, profile, url],
            stdout=out, stderr=err, shell=False, env=env)
    if kind == "chrome":
        return subprocess.Popen(
            ["chrome",
             _HEADLESS, _SWIFT, _SWIFT_OK, _GPU, _SCALE, window,
             _NO_FIRST, _NO_DEFAULT, _NO_SCROLL, profile, url],
            stdout=out, stderr=err, shell=False, env=env)
    if kind == "msedge":
        return subprocess.Popen(
            ["msedge",
             _HEADLESS, _SWIFT, _SWIFT_OK, _GPU, _SCALE, window,
             _NO_FIRST, _NO_DEFAULT, _NO_SCROLL, profile, url],
            stdout=out, stderr=err, shell=False, env=env)
    sys.exit("no Chrome/Edge found: set CHROME")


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
