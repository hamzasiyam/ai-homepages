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


def _popen_calls(tree):
    for node in ast.walk(tree):
        func = node.func if isinstance(node, ast.Call) else None
        if not isinstance(func, ast.Attribute) or func.attr != "Popen":
            continue
        if not isinstance(func.value, ast.Name) or func.value.id != "subprocess":
            continue
        yield node


class ShootSecurity(unittest.TestCase):
    def test_every_popen_uses_a_literal_browser(self):
        tree = ast.parse(SRC.read_text(encoding="utf-8"))
        calls = list(_popen_calls(tree))
        self.assertGreaterEqual(len(calls), len(ALLOWED_EXE))
        seen = set()
        tails = []
        for call in calls:
            argv = call.args[0]
            self.assertIsInstance(argv, ast.List)
            first = argv.elts[0]
            self.assertIsInstance(first, ast.Constant)
            self.assertIn(first.value, ALLOWED_EXE)
            seen.add(first.value)
            tails.append(ast.dump(ast.List(argv.elts[1:], ctx=ast.Load())))
            keywords = {kw.arg: kw.value for kw in call.keywords}
            self.assertNotIn("executable", keywords)
            shell = keywords["shell"]
            self.assertIsInstance(shell, ast.Constant)
            self.assertIs(shell.value, False)
        self.assertEqual(seen, ALLOWED_EXE)
        self.assertEqual(len(set(tails)), 1)

    def test_no_other_process_spawn(self):
        tree = ast.parse(SRC.read_text(encoding="utf-8"))
        banned = {"system", "popen", "execv", "execve", "spawnl", "spawnv"}
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue
            if node.func.attr == "Popen":
                continue
            self.assertNotIn(node.func.attr, banned)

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

    def test_custom_chrome_exe_keeps_its_directory_off_argv0(self):
        raw = r"D:\Apps\Chrome\chrome.exe"
        kind, directory = shoot.choose_browser(raw, True, False, False, False, False)
        self.assertEqual(kind, "chrome.exe")
        self.assertEqual(directory, Path(raw).resolve().parent)
        self.assertNotEqual(kind, raw)

    def test_standard_install_stays_the_literal_path(self):
        kind, directory = shoot.choose_browser(shoot.CHROME_WIN, True, False, False, False, False)
        self.assertEqual((kind, directory), ("chrome-win", None))

    def test_open_browser_argv_is_the_literal_name(self):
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
            argv = seen["argv"]
            self.assertEqual(argv[0], "chrome.exe")
            self.assertNotIn(str(browser), argv)
            self.assertEqual(argv[6], WINDOW)
            self.assertEqual(argv[-1], URL)
            self.assertIs(seen["kwargs"]["shell"], False)
            self.assertTrue(seen["kwargs"]["env"]["PATH"].startswith(str(browser.parent)))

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
