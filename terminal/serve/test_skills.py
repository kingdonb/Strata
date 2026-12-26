"""serve/test_skills.py - skills for the web chat (serve/skills.py): the folder a person fills, GET /skills, and the
"strata_skills" field of /v1/chat/completions, against the mock engine (no GPU, no pack, no network beyond loopback).

Helpers are imported from the existing suites, not copied: ScriptedEngine and call_script (serve/test_mcp.py),
RecordingMock and make_server (serve/test_remote.py). The class ToolLoop of test_mcp.py is never imported by name: it
is a TestCase, and pytest collects imported TestCase subclasses, so its tests would run a second time in this file.

    python -m pytest serve/test_skills.py -v
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path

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
    header = ""
    if description is not None:
        header = f"---\ndescription: {description}\n---\n\n"
    (dir_ / "SKILL.md").write_text(header + body + "\n", encoding="utf-8")
    return dir_


def post_json(base: str, path: str, body: dict) -> tuple[int, dict]:
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        with e:
            return e.code, json.loads(e.read().decode())


class NoSkills(unittest.TestCase):
    """A request without "strata_skills" is exactly as before, byte for byte."""

    def test_a_request_without_skills_gives_the_same_prompt(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d) / "skills"
            make_skill(folder, "code-review", "Review the code with care.")
            tok = ByteTokenizer()
            engine = ScriptedEngine(tok, ["the answer"])
            svc = Service(engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
            svc.skills = folder                    # plain attribute: unused until the skills step, so this passes on main too
            httpd = serve(svc, port=0)
            base = f"http://127.0.0.1:{httpd.server_address[1]}"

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


if __name__ == "__main__":
    unittest.main()
