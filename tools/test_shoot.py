"""Checks that shoot.py cannot turn CHROME, SHOT_SIZE, or a shot spec into a command."""
import ast
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import shoot

SRC = Path(__file__).with_name("shoot.py")
ALLOWED_EXE = {
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    "chrome.exe",
    "msedge.exe",
    "google-chrome",
    "chromium",
    "chromium-browser",
    "chrome",
    "msedge",
}
WINDOW = "--window-size=1600,1000"
PROFILE = "--user-data-dir=C:\\shots\\.chrome-profile"
URL = "http://127.0.0.1:9/?shot=1&upload=full"


class ShootSecurity(unittest.TestCase):
    def test_only_the_fixed_browsers_run(self):
        runs = []
        with mock.patch.object(shoot.subprocess, "Popen", lambda argv, **kwargs: runs.append((argv, kwargs))):
            for kind in shoot.BROWSERS:
                shoot.open_browser(kind, None, WINDOW, PROFILE, URL)
            for kind in ("", "cmd.exe", r"C:\Windows\System32\cmd.exe"):
                with self.assertRaises(SystemExit):
                    shoot.open_browser(kind, None, WINDOW, PROFILE, URL)
        self.assertEqual({argv[0] for argv, _ in runs}, ALLOWED_EXE)
        self.assertEqual({tuple(argv[1:]) for argv, _ in runs}, {(*shoot.FLAGS, WINDOW, PROFILE, URL)})
        for _, kwargs in runs:
            self.assertIs(kwargs["shell"], False)
            self.assertNotIn("executable", kwargs)

    def test_no_other_process_spawn(self):
        tree = ast.parse(SRC.read_text(encoding="utf-8"))
        banned = {"system", "popen", "execv", "execve", "spawnl", "spawnv", "run", "call", "check_call", "check_output"}
        called = [n.func.attr for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)]
        self.assertEqual(banned & set(called), set())
        self.assertEqual(called.count("Popen"), 1)

    def test_window_size_is_rebuilt_from_digits(self):
        self.assertEqual(shoot.window_arg("1600x1000"), "--window-size=1600,1000")
        self.assertEqual(shoot.window_arg("80x60"), "--window-size=80,60")
        for bad in ("1600x1000 & calc", "1600,1000", "1600x1000;id", "", "x1000", "1600x"):
            with self.assertRaises(SystemExit):
                shoot.window_arg(bad)

    def test_shot_spec_rejects_shell_syntax(self):
        self.assertEqual(shoot.parse_shot("full"), ("full", ""))
        self.assertEqual(shoot.parse_shot("bust:cam=bust"), ("bust", "cam=bust"))
        self.assertEqual(shoot.parse_shot("h2:cam=bust&hover=2"), ("h2", "cam=bust&hover=2"))
        self.assertEqual(
            shoot.parse_shot("hip:yaw=1.2&pitch=-0.04&dist=0.5&ty=1.52"),
            ("hip", "yaw=1.2&pitch=-0.04&dist=0.5&ty=1.52"),
        )
        for bad in ("../x", "full;calc", "a:cam=bust;id", "a:hover=9", "a:foo=1", ":cam=full", "a:yaw=1&"):
            with self.assertRaises(SystemExit):
                shoot.parse_shot(bad)

    def test_url_stays_one_http_argument(self):
        url = shoot.build_url(9, "h2", "cam=bust&hover=2")
        self.assertEqual(url, "http://127.0.0.1:9/?shot=1&upload=h2&cam=bust&hover=2")
        self.assertTrue(url.startswith("http://127.0.0.1:"))

    def test_chrome_override_refuses_other_programs(self):
        with self.assertRaises(SystemExit) as caught:
            shoot.choose_browser(r"C:\Windows\System32\cmd.exe", True, True, True, True, True)
        self.assertIn("must be chrome", str(caught.exception.code))
        kind, directory = shoot.choose_browser("", False, True, True, True, True)
        self.assertEqual((kind, directory), ("chrome-win", None))
        kind, directory = shoot.choose_browser("", False, False, True, True, True)
        self.assertEqual((kind, directory), ("edge-win", None))
        kind, directory = shoot.choose_browser("", False, False, False, True, True)
        self.assertEqual((kind, directory), ("google-chrome", None))
        kind, directory = shoot.choose_browser("", False, False, False, False, True)
        self.assertEqual((kind, directory), ("chromium", None))
        with self.assertRaises(SystemExit):
            shoot.choose_browser("", False, False, False, False, False)

    def test_custom_chrome_is_a_known_name_in_its_folder(self):
        raw = r"D:\Apps\Chrome\chrome.exe"
        kind, directory = shoot.choose_browser(raw, True, False, False, False, False)
        self.assertEqual(kind, "chrome.exe")
        self.assertEqual(directory, Path(raw).resolve().parent)
        self.assertNotEqual(kind, raw)

    def test_standard_install_stays_the_literal_path(self):
        kind, directory = shoot.choose_browser(shoot.CHROME_WIN, True, False, False, False, False)
        self.assertEqual((kind, directory), ("chrome-win", None))

    def test_custom_chrome_is_the_program_that_starts(self):
        with tempfile.TemporaryDirectory() as tmp:
            browser = Path(tmp) / "chrome.exe"
            browser.write_bytes(b"")
            seen = {}

            def fake(argv, **kwargs):
                seen["argv"] = list(argv)
                seen["kwargs"] = kwargs
                return object()

            with mock.patch.object(shoot.subprocess, "Popen", fake):
                shoot.open_browser("chrome.exe", browser.parent, WINDOW, PROFILE, URL)
            self.assertEqual(seen["argv"], [str(browser), *shoot.FLAGS, WINDOW, PROFILE, URL])
            self.assertIs(seen["kwargs"]["shell"], False)

    def test_missing_basename_does_not_spawn(self):
        launched = []
        with mock.patch.object(shoot.subprocess, "Popen", lambda *a, **k: launched.append(a)):
            with self.assertRaises(SystemExit):
                shoot.open_browser("chrome.exe", Path(r"D:\no\such\Chrome"), WINDOW, PROFILE, URL)
        self.assertEqual(launched, [])

    def test_main_refuses_shell_binary_and_bad_size(self):
        launched = []
        with tempfile.TemporaryDirectory() as tmp:
            cmd = Path(tmp) / "cmd.exe"
            cmd.write_bytes(b"")
            with mock.patch.object(shoot.subprocess, "Popen", lambda *a, **k: launched.append(a)):
                with mock.patch.dict(os.environ, {"CHROME": str(cmd), "SHOT_SIZE": "1600x1000"}):
                    with self.assertRaises(SystemExit):
                        shoot.main(["full"])
                with mock.patch.dict(os.environ, {"SHOT_SIZE": "1600x1000 & calc"}):
                    with self.assertRaises(SystemExit):
                        shoot.main(["bust:cam=bust"])
                with self.assertRaises(SystemExit):
                    shoot.main(["full;calc"])
        self.assertEqual(launched, [])


if __name__ == "__main__":
    unittest.main()
