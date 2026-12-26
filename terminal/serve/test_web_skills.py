"""serve/test_web_skills.py - the web page's skill switches, the page half of skills.

A skill is a small file with standing instructions for the model (<name>/SKILL.md on the server). The page gets one
switch per skill in Chat settings, below "Use tools from MCP servers"; while a skill is on, every new chat follows it.
The names ride on the chat's first text question (history.js), a chat that has started keeps its skills, and a gone,
too-large or grown skill never blocks a chat. With no skills on the server, or every switch off, the request has exactly
the fields it had before. The server half (GET /skills, "strata_skills") is another ticket; against an older server the
page shows nothing.

The logic runs in Node (serve/test_web_skills.js): history.js required directly, the app.js pieces cut out of the source
and run with stand-ins, as test_web_qwen4_cache_replay.js does. Skipped without node.

    python -m unittest serve.test_web_skills -v
"""
from __future__ import annotations

import shutil
import subprocess
import unittest
from pathlib import Path


@unittest.skipUnless(shutil.which("node"), "node is not installed")
class WebSkillsInNode(unittest.TestCase):
    def test_the_skill_switches_and_what_the_requests_send(self):
        r = subprocess.run([shutil.which("node"), str(Path(__file__).with_name("test_web_skills.js"))],
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)


if __name__ == "__main__":
    unittest.main()
