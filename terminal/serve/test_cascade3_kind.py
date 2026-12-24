"""Unit tests for terminal/serve/cascade3_kind.py."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cascade3_kind as c3k


def load_tests(loader, tests, pattern):
    """`python -m unittest test_cascade3_kind`, for a machine without pytest, runs the plain functions below too."""
    tests.addTests(unittest.FunctionTestCase(f) for name, f in globals().items() if name.startswith("test_"))
    return tests


def test_stop_and_special_tokens():
    assert c3k.BOS_TOKEN_ID == 1
    assert list(c3k.EOS_TOKEN_IDS) == [2, 11]
    assert c3k.PAD_TOKEN_ID == 0


def test_is_cascade3():
    assert c3k.is_cascade3({"arch": "nemotron_h_moe"})
    assert c3k.is_cascade3({"arch": "nemotron_h"})
    assert c3k.is_cascade3({"exe": "component:strata-cascade3"})
    assert c3k.is_cascade3({"exe": "/opt/strata/strata-cascade3"})
    assert c3k.is_cascade3({"exe": r"C:\Strata\strata-cascade3.exe"})
    assert not c3k.is_cascade3({"arch": "nemochonk"})
    assert not c3k.is_cascade3(None)


def test_engine_args_strips_serve():
    # --serve is put first by the caller (server.py's StrataEngine spawn): the kind returns the
    # config's args without it, whether the config stores it (setup writes it via
    # cascade3_fit.engine_args) or not.
    assert c3k.engine_args({"args": ["--serve", "--pack", "/m/x.c3q", "--ctx", "4096"]}) == [
        "--pack", "/m/x.c3q", "--ctx", "4096",
    ]
    assert c3k.engine_args({"args": ["--pack", "/m/x.c3q"]}) == ["--pack", "/m/x.c3q"]
    assert c3k.engine_args({}) == []


class PromptCacheSpread(unittest.TestCase):
    """Upstream a7e938150 (#11095 / #11110) carried to this kind: strata-cascade3 stops on an option it does
    not know (c3_main.cpp, "unknown argument"), and server.py's engine_args returns this list as it is, so the
    kind is the only place that can drop the flag.  A TestCase, so that `python -m unittest test_cascade3_kind`
    runs it on a machine without pytest; pytest collects it like the functions around it."""

    PACK = ["--pack", "/m/x.c3q", "--backend", "cuda", "--ctx", "4096", "--slots", "1"]

    def test_a_saved_config_never_hands_the_engine_the_flag(self):
        # wherever a hand edit, a saved tuning or the app put it: first, in the middle, last, or twice
        for args in (["--prompt-cache-spread", *self.PACK],
                     [*self.PACK[:2], "--prompt-cache-spread", *self.PACK[2:]],
                     [*self.PACK, "--prompt-cache-spread"],
                     ["--serve", "--prompt-cache-spread", *self.PACK, "--prompt-cache-spread"]):
            with self.subTest(args=args):
                self.assertEqual(c3k.engine_args({"args": args}), self.PACK)

    def test_the_other_options_stay_as_they_are(self):
        # only the exact flag goes: a value that merely holds its text is the person's own (a pack path here)
        args = ["--pack", "/m/--prompt-cache-spread/x.c3q", "--prefill-chunk", "512"]
        self.assertEqual(c3k.engine_args({"args": args}), args)


def test_default_serve_flags():
    flags = c3k.default_serve_flags()
    assert flags["stop_token_ids"] == [2, 11]
    assert flags["bos_token_id"] == 1
    assert flags["pad_token_id"] == 0
    assert flags["enable_thinking"] is True
    assert flags["truncate_history_thinking"] is False        # the template keeps earlier thinking unless it is asked to cut
    assert flags["vision"] is False
    assert flags["drafter"] is False

    override = c3k.default_serve_flags({"enable_thinking": False, "truncate_history_thinking": True})
    assert override["enable_thinking"] is False
    assert override["truncate_history_thinking"] is True


def test_family_string():
    # /health reports this verbatim (server.py's set_family chain names it when the engine is
    # the Cascade-3 one); the catalog's family module spells it the same way, and a client
    # asking for the family name stays accepted (check_model's MODEL_IDS aliases).
    assert c3k.FAMILY == "cascade-3"
    assert c3k.FAMILY in c3k.MODEL_IDS


class PictureInAToolResult(unittest.TestCase):
    """Cascade-3 reads no pictures, and its template writes a tool message's content as it is (`{{- message.content }}`):
    a list of parts would reach the model as Python text.  The other families' templates read lists, some with a mark
    or a blank line around every part (Inkling-2-Mini, DeepSeek-V4.1), so for them the list has to stay."""

    NOTE = "[image omitted: this server has no image encoder]"

    @classmethod
    def setUpClass(cls):
        if importlib.util.find_spec("jinja2") is None:
            # serve.server imports jinja2 to render chat templates; nothing here renders one, so a machine without
            # the package gets these names in its place, for this class only
            jinja2 = SimpleNamespace(ext=SimpleNamespace(Extension=object),
                                     sandbox=SimpleNamespace(ImmutableSandboxedEnvironment=object),
                                     exceptions=SimpleNamespace(TemplateError=type("TemplateError", (Exception,), {})),
                                     TemplateSyntaxError=SyntaxError)
            patch = mock.patch.dict(sys.modules, {"jinja2": jinja2, "jinja2.ext": jinja2.ext,
                                                  "jinja2.sandbox": jinja2.sandbox})
            patch.start()
            cls.addClassCleanup(patch.stop)
        from serve import server
        cls.server = server

    def told(self, content, cascade3=True):
        """The tool message's content as the template gets it, for a Claude Code turn whose tool returned `content`."""
        seen = []

        def render(messages, tools=None, **kwargs):
            seen.append([m["content"] for m in messages if m["role"] == "tool"])
            return "prompt"
        engine = SimpleNamespace(cascade3_engine=cascade3, max_context=4096, info={})
        tokenizer = SimpleNamespace(encode=lambda text, parse_special=False, plain=(): [7])
        svc = self.server.Service(engine, tokenizer, SimpleNamespace(source="", render=render))
        messages, tools, kwargs = self.server.anthropic_to_messages(
            {"model": "m", "max_tokens": 8, "messages": [
                {"role": "user", "content": "look at it"},
                {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "Read", "input": {}}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": content}]}]}, False)
        svc.prepare(messages, tools, kwargs)
        return seen[-1][0]

    PAGE = {"type": "text", "text": "page\n'text'"}
    PNG = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="}}

    def test_the_text_and_the_note_are_one_string(self):
        self.assertEqual(self.told([self.PAGE, self.PNG]), "page\n'text'" + self.NOTE)
        self.assertEqual(self.told([self.PNG]), self.NOTE)

    def test_a_cached_picture_that_is_gone(self):
        # the web page's reference to a tool picture: _prepare has written its note before the pictures are looked at
        gone = {"type": "image", "source": {"type": "url", "url": "strata-tool-media:" + "0" * 64 + ".png"}}
        self.assertEqual(self.told([self.PAGE, gone]), "page\n'text'[image omitted: tool image cache is disabled]")

    def test_a_text_result_is_the_string_it_was(self):
        self.assertEqual(self.told([self.PAGE]), "page\n'text'")

    def test_another_family_keeps_its_list(self):
        self.assertEqual(self.told([self.PAGE, self.PNG], cascade3=False), [self.PAGE, {"type": "text", "text": self.NOTE}])
