"""Checks that serve.py makes a browser ask for every file again."""
import functools
import http.client
import http.server
import tempfile
import threading
import unittest
from pathlib import Path

import serve


class Quiet(serve.Handler):
    def log_message(self, *a):
        pass


class Serve(unittest.TestCase):
    def test_a_browser_checks_every_file_again(self):
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "main.js").write_text("old")
            server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=folder))
            threading.Thread(target=server.serve_forever, daemon=True).start()

            def get(**headers):
                link = http.client.HTTPConnection(*server.server_address)
                link.request("GET", "/main.js", headers=headers)
                answer = link.getresponse()
                body = answer.read()
                link.close()
                return answer, body

            try:
                first, body = get()
                self.assertEqual((first.status, body, first.headers["Cache-Control"]), (200, b"old", "no-cache"))
                again, _ = get(**{"If-Modified-Since": first.headers["Last-Modified"]})
                self.assertEqual((again.status, again.headers["Cache-Control"]), (304, "no-cache"))
            finally:
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main()
