"""serve/test_skills.py - skills for the web chat (serve/skills.py): the folder a person fills, GET /skills, and the
"strata_skills" field of /v1/chat/completions, against the mock engine (no GPU, no pack, no network beyond loopback).

Helpers are imported from the existing suites, not copied: ScriptedEngine and call_script (serve/test_mcp.py),
RecordingMock and make_server (serve/test_remote.py). The class ToolLoop of test_mcp.py is never imported by name: it
is a TestCase, and pytest collects imported TestCase subclasses, so its tests would run a second time in this file.

serve.skills is imported inside the tests that need it, so this file stays collectable (and Step 1 green) on a commit
made before the module lands.

    python -m pytest serve/test_skills.py -v
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, Service, serve  # noqa: E402
from serve.test_mcp import ScriptedEngine  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CTX = 8192


def make_skill(folder: Path, name: str, body: str, description: str | None = None) -> Path:
    """One skill folder with a SKILL.md in it (the folder itself is not created)."""
    dir_ = folder / name
    dir_.mkdir(parents=True, exist_ok=True)
    header = "" if description is None else f"---\ndescription: {description}\n---\n\n"
    (dir_ / "SKILL.md").write_text(header + body + "\n", encoding="utf-8")
    return dir_


def post_json(base: str, path: str, body: dict) -> tuple:
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        with e:
            return e.code, json.loads(e.read().decode())


def get_json(base: str, path: str, headers=None) -> tuple:
    req = urllib.request.Request(base + path, headers={"Accept": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.loads(r.read().decode()), dict(r.headers.items())
    except urllib.error.HTTPError as e:
        with e:
            return e.code, json.loads(e.read().decode()), dict(e.headers.items())


def start_server(*scripts, skills=None):
    """The mock engine on a free port; svc.skills holds the folder when one is given (a plain attribute on main too)."""
    tok = ByteTokenizer()
    engine = ScriptedEngine(tok, list(scripts))
    svc = Service(engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
    svc.skills = skills
    httpd = serve(svc, port=0)
    return engine, svc, httpd, f"http://127.0.0.1:{httpd.server_address[1]}"


class NoSkills(unittest.TestCase):
    """A request without "strata_skills" is exactly as before, byte for byte."""

    def test_a_request_without_skills_gives_the_same_prompt(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d) / "skills"
            make_skill(folder, "code-review", "Review the code with care.")
            engine, _, httpd, base = start_server("the answer", skills=folder)

            def convo(system):
                msgs = [{"role": "system", "content": "You are helpful."}] if system else []
                return msgs + [{"role": "user", "content": "check it"}]

            try:
                for system in (False, True):
                    with self.subTest(system=system):
                        engine.prompts.clear()
                        ask = {"stream": False, "messages": convo(system)}
                        status, _ = post_json(base, "/v1/chat/completions", ask)
                        self.assertEqual(status, 200)
                        self.assertEqual(len(engine.prompts), 1)
                        _, counted = post_json(base, "/tokenize", {"messages": convo(system)})
                        self.assertEqual(engine.prompts[0], counted["tokens"])
            finally:
                httpd.shutdown()
                httpd.server_close()

    def test_without_the_field_skills_py_is_not_entered(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d) / "skills"
            make_skill(folder, "code-review", "Review the code with care.")
            _, _, httpd, base = start_server("the answer", skills=folder)
            try:
                from serve import skills
                raised = mock.Mock(side_effect=AssertionError("skills.py was entered"))
                with mock.patch.object(skills, "add_to_request", raised, create=True), \
                        mock.patch.object(skills, "find", raised, create=True):
                    status, _ = post_json(base, "/v1/chat/completions",
                                          {"stream": False, "messages": [{"role": "user", "content": "check it"}]})
                    self.assertEqual(status, 200)
            finally:
                httpd.shutdown()
                httpd.server_close()


class Chat(unittest.TestCase):
    """The skills route and the "strata_skills" field of the chat request."""

    def test_get_skills(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d) / "skills"
            make_skill(folder, "b-desc", "Beta body.", description="Beta skill")
            make_skill(folder, "a-desc", "Alpha body.", description="Alpha skill")
            make_skill(folder, "too-long", "x" * (64_000 + 1))
            _, svc, httpd, base = start_server("ok", skills=folder)
            try:
                status, body, headers = get_json(base, "/skills")
                self.assertEqual(status, 200)
                self.assertEqual(body["limit"], 64_000)
                self.assertEqual([s["name"] for s in body["skills"]], ["a-desc", "b-desc", "too-long"])
                self.assertEqual(body["skills"][0],
                                 {"name": "a-desc", "description": "Alpha skill", "size": 11})
                self.assertNotIn("size", body["skills"][2])
                self.assertEqual(body["skills"][2]["problem"], "too long: the limit is 64,000 bytes")
                self.assertNotIn(str(folder), json.dumps(body))          # no disk path anywhere
                svc.api_key = "k"                                        # with a key set, no access without it
                status, _, _ = get_json(base, "/skills")
                self.assertEqual(status, 401)
                status, body, _ = get_json(base, "/skills", {"Authorization": "Bearer k"})
                self.assertEqual(status, 200)
                svc.api_key = None
                svc.cors_origins = ["*"]                                 # no CORS header: the route is outside /v1/
                status, _, headers = get_json(base, "/skills", {"Origin": "http://elsewhere.example"})
                self.assertEqual(status, 200)
                self.assertNotIn("Access-Control-Allow-Origin", headers)
                svc.cors_origins = []
                svc.skills = None                                        # no folder: the empty answer
                status, body, _ = get_json(base, "/skills")
                self.assertEqual(status, 200)
                self.assertEqual(body, {"limit": 64_000, "skills": []})
            finally:
                httpd.shutdown()
                httpd.server_close()


class Files(unittest.TestCase):
    """The skills folder: what the front matter gives, which folders count, where the folder is, the limits."""

    def test_front_matter(self):
        from serve import skills
        cases = {
            "one line": ("---\ndescription: Review code\n---\n\nBody.", "Review code", "Body."),
            "wrapped": ("---\ndescription: Review\n  code with\n  care\n---\n\nBody.",
                        "Review code with care", "Body."),
            "folded >": ("---\ndescription: >\n  Review code\n  with care\n---\n\nBody.",
                         "Review code with care", "Body."),
            "literal |": ("---\ndescription: |\n  Review code\n\n  with care\n---\n\nBody.",
                          "Review code\n\nwith care", "Body."),
            "double quotes": ('---\ndescription: "Review \\"code\\""\n---\n\nBody.', 'Review "code"', "Body."),
            "single quotes": ("---\ndescription: 'Review code'\n---\n\nBody.", "Review code", "Body."),
            "colon in the text": ("---\ndescription: Review: the code\n---\n\nBody.", "Review: the code", "Body."),
            "CRLF": ("---\r\ndescription: Review code\r\n---\r\n\r\nBody.", "Review code", "Body."),
            "BOM": ("\ufeff---\ndescription: Review code\n---\n\nBody.", "Review code", "Body."),
            "no front matter": ("Just instructions.", "", "Just instructions."),
            "no closing ---": ("---\ndescription: Review code\n\nBody continues.", "",
                               "---\ndescription: Review code\n\nBody continues."),
            "a --- rule in the body": ("---\ndescription: Review code\n---\n\nPart one.\n\n---\n\nPart two.",
                                       "Review code", "Part one.\n\n---\n\nPart two."),
            "other fields ignored": ("---\nname: other\nDescription: Wrapped\n  more\ntitle: X\n---\n\nBody.",
                                     "Wrapped more", "Body."),
            "no description key": ("---\nname: x\n---\n\nBody.", "", "Body."),
            "empty description": ("---\ndescription:\n---\n\nBody.", "", "Body."),
        }
        for what, (text, want, body) in cases.items():
            with self.subTest(what=what):
                self.assertEqual(skills.parse(text), (want, body))
        with tempfile.TemporaryDirectory() as d:      # a bad byte: the file is read, one byte becomes three of U+FFFD
            dir_ = Path(d)
            (dir_ / "bad-byte").mkdir()
            (dir_ / "bad-byte" / "SKILL.md").write_bytes(b"---\ndescription: ok\n---\n\nBody \xff bad.")
            item = skills.find(dir_)["bad-byte"]
            self.assertIn("\ufffd", item["body"])
            self.assertEqual(item["size"], len(item["body"].encode("utf-8")))

    def test_which_folders_count(self):
        from serve import skills
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            (folder / "no-skill").mkdir()                                  # no SKILL.md
            make_skill(folder, "empty-body", "   ")                        # a blank body
            make_skill(folder, ".hidden", "Hidden body.")                  # a dot name
            (folder / "plain-file").write_text("not a folder")             # a plain file
            elsewhere = Path(d) / "elsewhere"                              # linked folders and files are followed
            make_skill(elsewhere, "real", "Linked body.")
            (folder / "linked").symlink_to(elsewhere / "real")
            (folder / "file-link").mkdir()
            (folder / "file-link" / "SKILL.md").symlink_to(elsewhere / "real" / "SKILL.md")
            make_skill(folder, "cafe\u0301", "Unicode body.")              # decomposed; the key is NFC
            found = skills.find(folder)
            self.assertEqual(list(found), ["café", "file-link", "linked"])
            self.assertEqual(found["linked"]["body"], "Linked body.")
            self.assertEqual(found["file-link"]["body"], "Linked body.")
            self.assertEqual(found["café"]["body"], "Unicode body.")
            self.assertEqual(skills.find(folder / "missing"), {})
            listed = skills.listing(folder)                                # the limit is answered with no skills too
            self.assertEqual(listed["limit"], 64_000)
            self.assertEqual([s["name"] for s in listed["skills"]], ["café", "file-link", "linked"])

    def test_size_limits(self):
        """The limit is checked on the bytes read and again on the decoded body: one bad byte becomes three bytes."""
        from serve import skills
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            (folder / "ok").mkdir()                                        # the file at the limit, body at the limit too
            (folder / "ok" / "SKILL.md").write_bytes(b"y" * skills.MAX_BYTES)
            make_skill(folder, "too-long", "x" * (skills.MAX_BYTES + 1))   # over on the bytes read
            (folder / "inflate").mkdir()                                   # at the limit in bytes, over once decoded:
            (folder / "inflate" / "SKILL.md").write_bytes(                 # one bad byte becomes three bytes of U+FFFD
                b"y" * (skills.MAX_BYTES - 1) + b"\xff")
            found = skills.find(folder)
            self.assertEqual(found["ok"]["size"], skills.MAX_BYTES)
            self.assertNotIn("body", found["too-long"])
            self.assertEqual(found["too-long"]["problem"], "too long: the limit is 64,000 bytes")
            self.assertNotIn("body", found["inflate"])
            self.assertIn("problem", found["inflate"])

    def test_where_the_folder_is(self):
        from serve import skills
        from strata_control import profiles
        with mock.patch.dict(os.environ):
            os.environ.pop("STRATA_SKILLS_DIR", None)
            with self.assertRaisesRegex(ValueError, "STRATA_SKILLS_DIR: an absolute path"):
                with mock.patch.dict(os.environ, {"STRATA_SKILLS_DIR": "relative/path"}):
                    skills.skills_dir()
            with mock.patch.dict(os.environ, {"STRATA_SKILLS_DIR": "~/skills"}):
                self.assertEqual(skills.skills_dir(), Path.home() / "skills")
            self.assertEqual(skills.skills_dir(), profiles.profile_dir().parent / "skills")
            with mock.patch("pathlib.Path.home", side_effect=RuntimeError("no home")):
                self.assertIsNone(skills.skills_dir())


if __name__ == "__main__":
    unittest.main()
