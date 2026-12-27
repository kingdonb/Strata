"""serve/test_skills.py - skills for the web chat (serve/skills.py): the folder a person fills, GET /skills, and the
"strata_skills" field of /v1/chat/completions, against the mock engine (no GPU, no pack, no network beyond loopback).

Helpers are imported from the existing suites, not copied: ScriptedEngine and call_script (serve/test_mcp.py),
RecordingMock and make_server (serve/test_remote.py). The class ToolLoop of test_mcp.py is never imported by name: it
is a TestCase, and pytest collects imported TestCase subclasses, so its tests would run a second time in this file.

serve.skills is imported inside the tests that need it, so this file stays collectable (and Step 1 green) on a commit
made before the module landed.

    python -m pytest serve/test_skills.py -v
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import ChatTemplate  # noqa: E402
from serve.mcp import McpHub  # noqa: E402
from serve.remote import RemoteEngine  # noqa: E402
from serve.server import ByteTokenizer, Service, serve  # noqa: E402
from serve.test_mcp import ScriptedEngine, call_script, stdio  # noqa: E402
from serve.test_remote import RecordingMock, make_server  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CTX = 8192
INTRO = "The person switched on these skills for this chat. Follow their instructions."


def make_skill(folder: Path, name: str, body: str, description: str | None = None) -> Path:
    """One skill folder with a SKILL.md in it (the folder itself is not created)."""
    dir_ = folder / name
    dir_.mkdir(parents=True, exist_ok=True)
    header = "" if description is None else f"---\ndescription: {description}\n---\n\n"
    (dir_ / "SKILL.md").write_text(header + body + "\n", encoding="utf-8")
    return dir_


def post_json(base: str, path: str, body: dict, headers=None) -> tuple:
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", **(headers or {})})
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


@contextmanager
def server(*scripts, skills=None, hub=None, api_key=None):
    """The mock engine on a free port; svc.skills holds the folder when one is given (a plain attribute on main too)."""
    tok = ByteTokenizer()
    engine = ScriptedEngine(tok, list(scripts))
    svc = Service(engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
    svc.skills = skills
    svc.mcp = hub
    if api_key:
        svc.api_key = api_key
    httpd = serve(svc, port=0)
    try:
        yield engine, svc, f"http://127.0.0.1:{httpd.server_address[1]}"
    finally:
        httpd.shutdown()
        httpd.server_close()


class NoSkills(unittest.TestCase):
    """A request without "strata_skills" is exactly as before, byte for byte."""

    def test_a_request_without_skills_gives_the_same_prompt(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d) / "skills"
            make_skill(folder, "code-review", "Review the code with care.")
            with server("the answer", skills=folder) as (engine, _, base):

                def convo(system):
                    msgs = [{"role": "system", "content": "You are helpful."}] if system else []
                    return msgs + [{"role": "user", "content": "check it"}]

                for system in (False, True):
                    with self.subTest(system=system):
                        engine.prompts.clear()
                        ask = {"stream": False, "messages": convo(system)}
                        status, _ = post_json(base, "/v1/chat/completions", ask)
                        self.assertEqual(status, 200)
                        self.assertEqual(len(engine.prompts), 1)
                        _, counted = post_json(base, "/tokenize", {"messages": convo(system)})
                        self.assertEqual(engine.prompts[0], counted["tokens"])

    def test_without_the_field_skills_py_is_not_entered(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d) / "skills"
            make_skill(folder, "code-review", "Review the code with care.")
            with server("the answer", skills=folder) as (_, _, base):
                from serve import skills
                raised = mock.Mock(side_effect=AssertionError("skills.py was entered"))
                with mock.patch.object(skills, "add_to_request", raised, create=True), \
                        mock.patch.object(skills, "find", raised, create=True):
                    status, _ = post_json(base, "/v1/chat/completions",
                                          {"stream": False, "messages": [{"role": "user", "content": "check it"}]})
                    self.assertEqual(status, 200)


class Chat(unittest.TestCase):
    """The skills route and the "strata_skills" field of the chat request."""

    def test_get_skills(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d) / "skills"
            make_skill(folder, "b-desc", "Beta body.", description="Beta skill")
            make_skill(folder, "a-desc", "Alpha body.", description="Alpha skill")
            make_skill(folder, "too-long", "x" * (64_000 + 1))
            with server("ok", skills=folder) as (_, svc, base):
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
                for path in ("/skills", "/metrics"):
                    status, body, _ = get_json(base, path)
                    self.assertEqual(status, 401)
                    self.assertEqual(body["error"]["type"], "authentication_error")   # how the page knows that Strata itself refused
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

    def test_the_skill_starts_the_prompt_once(self):
        from serve import skills
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d) / "skills"
            make_skill(folder, "code-review", "Review the code with care.")
            with server("ok", skills=folder) as (engine, _, base):
                status, _ = post_json(base, "/v1/chat/completions",
                                      {"stream": False, "strata_skills": ["code-review"],
                                       "messages": [{"role": "user", "content": "check it"}]})
                self.assertEqual(status, 200)
                self.assertEqual(len(engine.prompts), 1)
                text = engine.prompt_text(0)
                self.assertIn(INTRO, text)
                self.assertIn("## Skill: code-review", text)
                self.assertEqual(text.count("Review the code with care."), 1)
                # the merged request carries no field, and the client's own dict is not changed
                original = {"strata_skills": ["code-review"], "messages": [{"role": "user", "content": "hi"}]}
                merged = skills.add_to_request(original, folder)
                self.assertNotIn("strata_skills", merged)
                self.assertIn("strata_skills", original)
                self.assertEqual(merged["messages"][0]["role"], "system")
                self.assertIn("Review the code with care.", merged["messages"][0]["content"])
                self.assertEqual(original["messages"][0], {"role": "user", "content": "hi"})

    def test_it_joins_the_clients_system_message(self):
        from serve import skills
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d) / "skills"
            make_skill(folder, "code-review", "Review the code with care.")
            for role, content in (("system", "Be brief."), ("developer", "Be brief."),
                                  ("system", [{"type": "text", "text": "Be brief."}])):
                with self.subTest(role=role, parts=not isinstance(content, str)):
                    with server("ok", skills=folder) as (engine, _, base):
                        status, _ = post_json(base, "/v1/chat/completions",
                                              {"stream": False, "strata_skills": ["code-review"],
                                               "messages": [{"role": role, "content": content},
                                                            {"role": "user", "content": "check it"}]})
                        self.assertEqual(status, 200)
                        text = engine.prompt_text(0)
                        self.assertEqual(text.count("Review the code with care."), 1)
                        self.assertIn("Review the code with care.\n\nBe brief.", text)   # the skill text first
                merged = skills.add_to_request({"strata_skills": ["code-review"],
                                                "messages": [{"role": role, "content": content},
                                                             {"role": "user", "content": "hi"}]}, folder)
                self.assertEqual([m["role"] for m in merged["messages"]], [role, "user"])   # no second system turn
                joined = merged["messages"][0]["content"]
                skills_text = f"{skills._INTRO}\n\n## Skill: code-review\n\nReview the code with care."
                if isinstance(content, str):
                    self.assertEqual(joined, f"{skills_text}\n\nBe brief.")
                else:
                    self.assertEqual(joined[0], {"type": "text", "text": f"{skills_text}\n\n"})
                    self.assertEqual(joined[1], content[0])

    def test_the_edges_of_the_field(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d) / "skills"
            make_skill(folder, "caf\u00e9", "Coffee instructions.")
            ask = {"stream": False, "messages": [{"role": "user", "content": "check it"}]}
            with server("ok", skills=folder) as (engine, _, base):
                self.assertEqual(post_json(base, "/v1/chat/completions", ask)[0], 200)
                for nothing in ([], None):
                    with self.subTest(nothing=nothing):
                        status, _ = post_json(base, "/v1/chat/completions", {**ask, "strata_skills": nothing})
                        self.assertEqual(status, 200)
                        self.assertEqual(engine.prompts[-1], engine.prompts[0])
                status, _ = post_json(base, "/v1/chat/completions", {**ask, "strata_skills": ["cafe\u0301"]})
                self.assertEqual(status, 200)                             # the decomposed spelling finds it too
                self.assertIn("## Skill: caf\u00e9\n\nCoffee instructions.", engine.prompt_text(-1))
                status, _ = post_json(base, "/v1/chat/completions", {
                    **ask, "strata_skills": ["caf\u00e9"], "messages": [{"role": "system", "content": None}, *ask["messages"]]})
                self.assertEqual(status, 200)                             # a system message without content
                self.assertEqual(engine.prompt_text(-1).count("Coffee instructions."), 1)

    def test_same_bytes_in_every_turn(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d) / "skills"
            make_skill(folder, "alpha", "Alpha instructions.")
            make_skill(folder, "beta", "Beta instructions.")
            with server("answer", skills=folder) as (engine, _, base):
                status, _ = post_json(base, "/v1/chat/completions",
                                      {"stream": False, "strata_skills": ["beta", "alpha"],
                                       "messages": [{"role": "user", "content": "turn one"}]})
                self.assertEqual(status, 200)
                first = engine.prompts[0]
                status, _ = post_json(base, "/v1/chat/completions",
                                      {"stream": False, "strata_skills": ["alpha", "beta", "beta"],
                                       "messages": [{"role": "user", "content": "turn one"},
                                                    {"role": "assistant", "content": "answer one"},
                                                    {"role": "user", "content": "turn two"}]})
                second = engine.prompts[1]
                status, _ = post_json(base, "/v1/chat/completions",
                                      {"stream": False, "strata_skills": ["alpha", "beta"],
                                       "messages": [{"role": "user", "content": "fresh"}]})
                third = engine.prompts[2]
                text0, text2 = engine.prompt_text(0), engine.prompt_text(2)
                # canonical: sorted names, duplicates dropped - the skill part is the same bytes in every order
                self.assertLess(text0.index("Alpha instructions."), text0.index("Beta instructions."))
                cut0, cut2 = text0.index("turn one"), text2.index("fresh")
                self.assertEqual(text0[:cut0], text2[:cut2])
                self.assertEqual(engine.prompt_text(1).count("Alpha instructions."), 1)   # the duplicate is dropped
                self.assertEqual(engine.prompt_text(1).count("Beta instructions."), 1)
                # turn two starts with turn one: the head the engine caches is unchanged
                self.assertTrue(engine.prompt_text(1).startswith(engine.prompt_text(0)))
                _, no_gen = post_json(base, "/tokenize",
                                      {"messages": [{"role": "user", "content": "turn one"}],
                                       "add_generation_prompt": False})
                self.assertEqual(first[:len(no_gen["tokens"])], second[:len(no_gen["tokens"])])

    def test_refusals(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d) / "skills"
            make_skill(folder, "good", "Good body.")
            outside = make_skill(Path(d), "x", "Outside.")                # really there, but not in the skills folder
            make_skill(folder, "second", "y" * (64_000 - 5))             # fits alone, not together with "good"
            (folder / "too-long").mkdir()
            (folder / "too-long" / "SKILL.md").write_text("x" * (64_000 + 1))
            with server("ok", skills=folder) as (engine, _, base):
                cases = {
                    "a wrong type": {"strata_skills": "good"},
                    "a non-string in the list": {"strata_skills": [1]},
                    "an unknown name": {"strata_skills": ["nope"]},
                    "a path in the field": {"strata_skills": ["../x"]},
                    "a full path in the field": {"strata_skills": [str(outside)]},
                    "half of an emoji": {"strata_skills": ["\ud83d"]},      # an answer, not a closed connection
                    "a too long file": {"strata_skills": ["too-long"]},
                    "too much together": {"strata_skills": ["good", "second"]},
                    "strata_prefix": {"strata_skills": ["good"], "strata_prefix": {"messages": 1}},
                    "an empty message list": {"strata_skills": ["good"], "messages": []},
                }
                for what, extra in cases.items():
                    with self.subTest(what=what):
                        engine.prompts.clear()
                        ask = {"stream": False, "messages": [{"role": "user", "content": "check it"}], **extra}
                        status, body = post_json(base, "/v1/chat/completions", ask)
                        self.assertEqual(status, 400, (what, body))
                        self.assertEqual(engine.prompts, [])
                        if what != "an empty message list":              # that one keeps the standard sentence
                            self.assertTrue(body["error"]["message"].startswith("strata_skills"), body)
                        else:
                            self.assertIn("messages", body["error"]["message"])

    def test_only_from_the_own_page(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d) / "skills"
            make_skill(folder, "good", "Good body.")
            with server("ok", skills=folder, api_key="k") as (engine, _, base):   # a key: the foreign-page gate of
                ask = {"stream": False, "strata_skills": ["good"],      # /v1/ passes, so _own_page's own refusal shows
                       "messages": [{"role": "user", "content": "check it"}]}
                auth = {"Authorization": "Bearer k"}
                status, _ = post_json(base, "/v1/chat/completions", ask, {"Content-Type": "text/plain", **auth})
                self.assertEqual(status, 415)
                self.assertEqual(engine.prompts, [])
                status, body = post_json(base, "/v1/chat/completions", ask,
                                         {"Origin": "http://elsewhere.example", **auth})
                self.assertEqual(status, 403, body)
                self.assertIn("skills can be used", body["error"]["message"])
                self.assertEqual(engine.prompts, [])

    def test_tokenize_refuses_the_field(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d) / "skills"
            make_skill(folder, "good", "Good body.")
            with server("ok", skills=folder) as (_, _, base):
                status, body = post_json(base, "/tokenize",
                                         {"strata_skills": ["good"],
                                          "messages": [{"role": "user", "content": "check it"}]})
                self.assertEqual(status, 400)
                self.assertTrue(body["error"]["message"].startswith("strata_skills"), body)
                status, _ = post_json(base, "/tokenize",                    # an empty list counts as before
                                      {"strata_skills": [], "messages": [{"role": "user", "content": "check it"}]})
                self.assertEqual(status, 200)


class WithTools(unittest.TestCase):
    """Skills and MCP tools together: the skill text is in every round's prompt, once."""

    def setUp(self):
        self.log = tempfile.NamedTemporaryFile(delete=False, suffix=".jsonl")
        self.log.close()
        os.environ["FAKE_MCP_LOG"] = self.log.name
        self.hub = McpHub({"fake": stdio()}, {"timeout_s": 10, "max_result_chars": 500, "max_rounds": 2})
        self.hub.start(wait=True)

    def tearDown(self):
        self.hub.close()
        del os.environ["FAKE_MCP_LOG"]
        os.unlink(self.log.name)

    def test_the_skill_is_in_every_round(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d) / "skills"
            make_skill(folder, "code-review", "Review the code with care.")
            with server(call_script("fake__echo", text="round one"),
                        call_script("fake__echo", text="round two"),
                        "the final answer", skills=folder, hub=self.hub) as (engine, _, base):
                status, body = post_json(base, "/v1/chat/completions",
                                         {"stream": False, "strata_mcp": True, "strata_skills": ["code-review"],
                                          "messages": [{"role": "user", "content": "check it"}]})
                self.assertEqual(status, 200, body)
                self.assertEqual(len(engine.prompts), 3)        # two tool rounds, then the limit round
                for i, prompt in enumerate(engine.prompts):
                    with self.subTest(round=i):
                        self.assertEqual(engine.prompt_text(i).count("Review the code with care."), 1)


class Remote(unittest.TestCase):
    """The front-end has the skills folder, the engine host has none - and never sees the field."""

    def test_the_engine_host_reads_it_once(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d) / "skills"
            make_skill(folder, "code-review", "Review the code with care.")
            tok = ByteTokenizer()
            upstream_engine = RecordingMock(tok, ["host answer"], max_context=CTX)
            _, upstream_httpd, upstream_base = make_server(upstream_engine, tok)
            front_engine = RemoteEngine(upstream_base)
            front_svc, front_httpd, base = make_server(front_engine, tok)
            front_svc.skills = folder                     # the front-end owns the folder; the host has none
            try:
                status, body = post_json(base, "/v1/chat/completions",
                                         {"stream": False, "strata_skills": ["code-review"],
                                          "messages": [{"role": "user", "content": "check it"}]})
                self.assertEqual(status, 200, body)
                self.assertEqual(len(upstream_engine.prompts), 1)
                self.assertEqual(upstream_engine.prompts[0].count("Review the code with care."), 1)
                self.assertNotIn("strata_skills", upstream_engine.prompts[0])
            finally:
                front_httpd.shutdown()
                front_httpd.server_close()
                upstream_httpd.shutdown()
                upstream_httpd.server_close()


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
            "half of an emoji": ('---\ndescription: "Cut \\ud83d"\n---\n\nBody.', "Cut ?", "Body."),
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
            make_skill(dir_, "long", "Body.", description="d" * 600)
            rows = {row["name"]: row for row in skills.listing(dir_)["skills"]}
            self.assertEqual(rows["long"]["description"], "d" * 500)       # the list carries the start of it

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
            if os.name != "nt":
                make_skill(folder, "two\nlines", "Body.")                  # a line break in the name
                (folder / "pipe").mkdir()                                  # reading it would wait for ever
                os.mkfifo(folder / "pipe" / "SKILL.md")
            found = skills.find(folder)
            self.assertEqual(list(found), ["café", "file-link", "linked"])
            self.assertEqual(found["linked"]["body"], "Linked body.")
            self.assertEqual(found["file-link"]["body"], "Linked body.")
            self.assertEqual(found["café"]["body"], "Unicode body.")
            self.assertEqual(skills.find(folder / "missing"), {})
            real_open = open
            locked = lambda path, *a, **k: (_ for _ in ()).throw(PermissionError(13, "no")) if "file-link" in str(path) \
                else real_open(path, *a, **k)
            with mock.patch("builtins.open", locked):                      # one that cannot be read: the others stay
                self.assertEqual(list(skills.find(folder)), ["caf\u00e9", "linked"])
            listed = skills.listing(folder)                                # the limit is answered with skills too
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
            with self.assertRaisesRegex(ValueError, "STRATA_SKILLS_DIR: an absolute path"):     # said, not ignored
                with mock.patch.dict(os.environ, {"STRATA_SKILLS_DIR": "~no-such-user-here/skills"}):
                    skills.skills_dir()
            with mock.patch.dict(os.environ, {"STRATA_SKILLS_DIR": "~/skills"}):
                self.assertEqual(skills.skills_dir(), Path.home() / "skills")
            self.assertEqual(skills.skills_dir(), profiles.profile_dir().parent / "skills")
            for name in ("STRATA_PROFILE_DIR", "XDG_CONFIG_HOME", "APPDATA"):       # nothing else says where the settings are
                os.environ.pop(name, None)
            with mock.patch("pathlib.Path.home", side_effect=RuntimeError("no home")):
                self.assertIsNone(skills.skills_dir())


class Start(unittest.TestCase):
    """The server program itself: it finds the folder at the start, and says so when it cannot use it."""

    def start(self, folder, code="import sys; from serve import server; sys.exit(server.main(sys.argv[1:]))"):
        """(exit code or None, what GET /skills said or None, the output) of one start with STRATA_SKILLS_DIR=folder"""
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        with tempfile.TemporaryDirectory() as home, tempfile.TemporaryFile("w+", encoding="utf-8") as out:
            env = {**os.environ, "HOME": home, "USERPROFILE": home, "STRATA_SKILLS_DIR": str(folder), "PYTHONPATH": str(ROOT)}
            p = subprocess.Popen([sys.executable, "-c", code, "--engine", "mock", "--host", "127.0.0.1", "--port", str(port)],
                                 cwd=home, env=env, stdout=out, stderr=subprocess.STDOUT)
            listed, until = None, time.monotonic() + 45
            try:
                while listed is None and p.poll() is None and time.monotonic() < until:
                    try:
                        listed = get_json(f"http://127.0.0.1:{port}", "/skills")[1]
                    except OSError:
                        time.sleep(0.1)
                ended = p.poll()
            finally:
                p.terminate()
                try:
                    p.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait(timeout=15)
            out.seek(0)
            return ended, listed, out.read()

    def test_it_reads_the_folder(self):
        with tempfile.TemporaryDirectory() as d:
            make_skill(Path(d), "good", "Good body.")
            ended, listed, out = self.start(d)
            self.assertIsNone(ended, out)
            self.assertEqual([row["name"] for row in (listed or {}).get("skills", [])], ["good"], out)
            self.assertNotIn("[strata] skills:", out)

    def test_a_relative_folder_stops_the_start(self):
        ended, _, out = self.start("some/skills")
        self.assertEqual(ended, 2, out)
        self.assertIn("STRATA_SKILLS_DIR: an absolute path", out)

    def test_a_folder_it_cannot_open_is_only_a_line(self):
        # a name longer than the system allows: Path.is_dir() raises here on Python 3.12, as for a locked folder
        with tempfile.TemporaryDirectory() as d:
            ended, listed, out = self.start(Path(d) / ("n" * 300))
            self.assertIsNone(ended, out)
            self.assertEqual(listed, {"limit": 64_000, "skills": []}, out)
            self.assertIn("is not a folder this server can open; going on without skills", out)


if __name__ == "__main__":
    unittest.main()
