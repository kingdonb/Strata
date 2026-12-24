"""Unit tests for terminal/serve/cascade3_kind.py."""
from __future__ import annotations

import contextlib
import importlib.util
import io
import os
import queue
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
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


class VramReserve(unittest.TestCase):
    """The saved GPU-memory reserve must not stop an older engine's start (001141): engine_args asks the
    program itself (`<exe> --version`, the hy4_kind.probe shape, one subprocess per program file) and
    drops --vram-reserve-mib with one note line when the engine predates 0.1.93.3, the first version
    that takes the option (the released 0.1.93.1 exits 2 on it).  Asked only when the option is there."""

    def setUp(self):
        c3k._VERSION_PROBES.clear()

    def _exe(self):
        f = tempfile.NamedTemporaryFile(prefix="strata-cascade3-", delete=False)
        f.close()
        self.addCleanup(os.unlink, f.name)
        return f.name

    def _run(self, stdout="", returncode=0):
        done = mock.Mock(returncode=returncode, stdout=stdout)
        return mock.patch("subprocess.run", return_value=done)

    def test_newer_engine_keeps_the_pair(self):
        exe = self._exe()
        cfg = {"args": ["--pack", "/m/x.c3q", "--vram-reserve-mib", "2048"], "exe": exe}
        with self._run("strata-cascade3 0.1.93.3\n"):
            self.assertEqual(c3k.engine_args(cfg, exe),
                             ["--pack", "/m/x.c3q", "--vram-reserve-mib", "2048"])

    def test_older_engine_drops_the_pair_with_one_note(self):
        exe = self._exe()
        base = ["--pack", "/m/x.c3q", "--backend", "cuda", "--ctx", "4096"]
        for args in (["--vram-reserve-mib", "2048", *base],
                     [*base[:2], "--vram-reserve-mib", "2048", *base[2:]],
                     [*base, "--vram-reserve-mib", "2048"],
                     ["--serve", "--vram-reserve-mib=2048", *base],
                     ["--vram-reserve-mib", "2048", "--vram-reserve-mib", "0", *base]):
            with self.subTest(args=args):
                buf = io.StringIO()
                with self._run("strata-cascade3 0.1.93.1\n"), contextlib.redirect_stdout(buf):
                    out = c3k.engine_args({"args": args, "exe": exe}, exe)
                self.assertEqual(out, base)
                self.assertEqual(buf.getvalue().count("[strata]"), 1)
                self.assertIn("0.1.93.3", buf.getvalue())

    def test_no_answer_or_another_name_drops(self):
        exe = self._exe()
        cfg = {"args": ["--pack", "/m/x.c3q", "--vram-reserve-mib", "2048"], "exe": exe}
        with self._run(""):
            self.assertEqual(c3k.engine_args(cfg, exe), ["--pack", "/m/x.c3q"])
        c3k._VERSION_PROBES.clear()
        with mock.patch("subprocess.run", side_effect=subprocess.TimeoutExpired(cmd="x", timeout=10)):
            self.assertEqual(c3k.engine_args(cfg, exe), ["--pack", "/m/x.c3q"])
        c3k._VERSION_PROBES.clear()
        with self._run("strata-hy4 0.2.41\n"):
            self.assertEqual(c3k.engine_args(cfg, exe), ["--pack", "/m/x.c3q"])

    def test_the_probe_is_asked_only_when_the_option_is_there(self):
        exe = self._exe()
        cfg = {"args": ["--pack", "/m/x.c3q", "--ctx", "4096"], "exe": exe}
        with mock.patch("subprocess.run") as run:
            self.assertEqual(c3k.engine_args(cfg, exe), ["--pack", "/m/x.c3q", "--ctx", "4096"])
        run.assert_not_called()

    def test_a_value_that_merely_holds_the_text_stays(self):
        exe = self._exe()
        args = ["--pack", "/m/--vram-reserve-mib/x.c3q", "--ctx", "4096"]
        with mock.patch("subprocess.run") as run:
            self.assertEqual(c3k.engine_args({"args": args, "exe": exe}, exe), args)
        run.assert_not_called()


class Refusals(unittest.TestCase):
    """A request for something strata-cascade3 cannot do is a ValueError (the server's 400), never an answer made
    without it.  The engine's GEN line reads temperature, top_p, top_k and seed (c3_serve_proto.hpp, c3_parse_gen)
    and ignores every other key, so what is not refused here is dropped without a word."""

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

    def engine(self, cascade3=True):
        """A bare StrataEngine with one canned reply in its pipe (test_cascade3_resume.py's shape)."""
        engine = self.server.StrataEngine.__new__(self.server.StrataEngine)
        engine.proc = SimpleNamespace(stdin=io.StringIO(), poll=lambda: None)
        engine.lines = queue.Queue()
        for line in ("T 7", "DONE 1 3 1.0 1.0 stop"):
            engine.lines.put(line)
        engine.can_stop, engine.max_context, engine.cascade3_engine = False, 4096, cascade3
        return engine

    REFUSED = (("logprobs", {"logprobs": True}), ("logprobs", {"logprobs": True, "top_logprobs": 5}),
               ("logprobs", {"logprobs": 0}),
               ("min_p", {"min_p": 0.05}), ("min_p", {"min_p": 1}),
               ("repetition_penalty", {"repetition_penalty": 1.1}), ("repetition_penalty", {"repetition_penalty": 0.9}),
               ("frequency_penalty", {"frequency_penalty": 0.2}), ("frequency_penalty", {"frequency_penalty": -0.2}),
               ("presence_penalty", {"presence_penalty": 1.5}), ("presence_penalty", {"presence_penalty": -1}),
               # llama.cpp's name, and a number sent as text: the chat route asks before check_request_sampling reads them
               ("repetition_penalty", {"repeat_penalty": 1.1}), ("min_p", {"min_p": "0.05"}),
               ("presence_penalty", {"presence_penalty": "0.5"}))

    NEUTRAL = ({"logprobs": False}, {"logprobs": None}, {"logprobs": False, "top_logprobs": 0},
               {"min_p": 0}, {"min_p": 0.0}, {"min_p": "0"}, {"min_p": None},
               {"repetition_penalty": 1}, {"repetition_penalty": 1.0}, {"repetition_penalty": None},
               {"repeat_penalty": 1.0}, {"repetition_penalty": 1.0, "repeat_penalty": 1.1},
               {"frequency_penalty": 0}, {"frequency_penalty": None}, {"presence_penalty": 0.0}, {"presence_penalty": None},
               {"penalty_last_n": 64}, {"repeat_last_n": 64}, {"n": 1}, {"logit_bias": {}}, {"logit_bias": None})

    def test_each_option_the_engine_cannot_do_is_refused(self):
        for name, req in self.REFUSED:
            with self.subTest(req=req):
                with self.assertRaisesRegex(ValueError, f"^{name}: not supported by the Nemotron-Labs-Cascade-3 engine"):
                    self.server.refuse_for_split(self.engine(), dict(req))
                self.server.refuse_for_split(self.engine(cascade3=False), dict(req))     # another engine: not this module's business

    def test_the_engine_is_not_sent_a_refused_request(self):
        # the other routes (/v1/messages, /v1/responses, /v1/completions) and the config's defaults meet the check here
        for name, req in self.REFUSED:
            with self.subTest(req=req):
                engine = self.engine()
                with self.assertRaisesRegex(ValueError, f"^{name}: "):
                    list(engine.generate([1, 2, 3], 8, dict(req), threading.Event()))
                self.assertEqual(engine.proc.stdin.getvalue(), "")

    def test_a_value_that_changes_nothing_passes(self):
        for req in self.NEUTRAL:
            with self.subTest(req=req):
                self.server.refuse_for_split(self.engine(), dict(req))
                engine = self.engine()
                self.assertEqual(list(engine.generate([1, 2, 3], 8, dict(req), threading.Event())), [7])
                self.assertEqual(engine.proc.stdin.getvalue(), "GEN 8 1,2,3\n")

    def test_a_value_that_is_no_number_is_left_to_the_type_check(self):
        for key in ("min_p", "repetition_penalty", "frequency_penalty", "presence_penalty"):
            for value in (True, "abc", []):
                with self.subTest(key=key, value=value):
                    self.server.refuse_for_split(self.engine(), {key: value})
                    with self.assertRaisesRegex(ValueError, f"^{key}: a number"):
                        self.server.check_request_sampling({key: value})

    def test_a_default_of_the_run_config_is_refused_too(self):
        # Service._run's merge: the card, then the config's sampling block, then the request
        for name, block in (("min_p", {"min_p": 0.05}), ("repetition_penalty", {"repeat_penalty": 1.1})):
            with self.subTest(block=block):
                defaults = {**self.server.model_card_sampling(c3k.ARCH, True),
                            **self.server.sampling_defaults_from_config({"sampling": block})}
                engine = self.engine()
                with self.assertRaisesRegex(ValueError, f"^{name}: "):
                    list(engine.generate([1, 2, 3], 8, defaults, threading.Event()))
                self.assertEqual(engine.proc.stdin.getvalue(), "")

    def test_logit_bias_is_the_generic_check_s(self):
        # logit_bias.validate_request refuses it for every engine whose INFO line has no logit_bias=1, in one sentence
        self.assertNotIn("logit_bias", c3k.REFUSED)
        with self.assertRaisesRegex(ValueError, "^logit_bias: this engine does not support token biases"):
            list(self.engine().generate([1, 2, 3], 8, {"logit_bias": {"5": -100}}, threading.Event()))

    def test_the_clients_we_serve_pass(self):
        # bodies written from what the repository says each client sends, not captured from the apps
        chat = {"model": "cascade-3", "messages": [{"role": "user", "content": "hi"}], "stream": True}
        card = " temperature=1 top_p=0.95"                                  # the model card's sampling
        for client, req, keys in (
            ("a chat app that writes out every default",
             {**chat, "temperature": 0.7, "top_p": 1, "top_k": 0, "min_p": 0, "n": 1, "frequency_penalty": 0,
              "presence_penalty": 0, "repeat_penalty": 1, "repetition_penalty": 1, "logprobs": False, "logit_bias": {}},
             " temperature=0.7"),
            # strata_cli/launch/harness.py writes no sampling value into Hermes' or Claude Code's setup
            ("Hermes",
             {**chat, "max_tokens": 4096, "stream_options": {"include_usage": True}, "tool_choice": "auto",
              "tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]}, card),
            ("Claude Code",
             {**chat, "max_tokens": 4096, "system": [{"type": "text", "text": "s"}], "thinking": {"type": "adaptive"},
              "temperature": 1, "tools": [{"name": "f", "input_schema": {"type": "object"}}]}, " temperature=1 top_p=0.95"),
            # web/app.js generateReply: the settings untouched, then every one of them changed
            ("the web page", {**chat, "reasoning_effort": "high", "strata_mcp": True}, card),
            ("the web page, set by hand",
             {**chat, "reasoning_effort": "none", "temperature": 0.3, "top_p": 0.9, "top_k": 40, "seed": 5,
              "max_tokens": 900, "experimental_speed_projection": False}, " temperature=0.3 top_p=0.9 top_k=40 seed=5"),
            # strata_cli/bench_standard.py SAMPLING
            ("strata bench",
             {**chat, "temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0,
              "repetition_penalty": 1.0, "reasoning_effort": "xhigh"}, " temperature=1 top_p=0.95 top_k=20")):
            with self.subTest(client=client):
                engine = self.engine()
                self.server.refuse_for_split(engine, req)                     # the chat route's check, on the body as sent
                self.server.check_request_sampling(req)
                sampling = {**self.server.model_card_sampling(c3k.ARCH, True), **req}      # Service._run's merge
                with mock.patch.object(c3k.secrets, "randbelow", return_value=76):      # a client that names no seed gets a new one
                    self.assertEqual(list(engine.generate([1, 2, 3], 8, sampling, threading.Event())), [7])
                if "seed=" not in keys:
                    keys += " seed=77"
                self.assertEqual(engine.proc.stdin.getvalue(), f"GEN 8{keys} 1,2,3\n")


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


def test_card_sampling_is_the_default_and_the_config_wins():
    # the model card's README: temperature 1.0, top_p 0.95, top_k disabled (the engine's own default, so no key)
    from serve.server_parts.http_api import model_card_sampling, sampling_defaults_from_config
    for thinking in (True, False):
        card = model_card_sampling(c3k.ARCH, thinking)
        assert card == {"temperature": 1.0, "top_p": 0.95}
        assert c3k.sampling_keys({**card, "seed": 5}) == " temperature=1 top_p=0.95 seed=5"
        # Service._run's merge: a person who wants the 0.6 of the releases before keeps it with this block
        block = sampling_defaults_from_config({"sampling": {"temperature": 0.6}})
        assert c3k.sampling_keys({**card, **block, "seed": 5}) == " temperature=0.6 top_p=0.95 seed=5"


def test_a_sampled_request_without_a_seed_gets_a_new_one():
    # the engine's own default is a fixed 42 (c3_serve_proto.hpp): "regenerate" gave the same answer again
    card = {"temperature": 1.0, "top_p": 0.95}
    for named in ({}, {"seed": None}, {"seed": 0}, {"seed": -1}):          # check_request_sampling: a seed <= 0 is unset
        seeds = set()
        for _ in range(8):
            head, _, seed = c3k.sampling_keys({**card, **named}).rpartition(" seed=")
            assert head == " temperature=1 top_p=0.95", named
            assert 0 < int(seed) < 2 ** 31, named
            seeds.add(seed)
        assert len(seeds) > 1, named
    assert c3k.sampling_keys({**card, "seed": 42}) == " temperature=1 top_p=0.95 seed=42"
    for greedy in ({}, {"temperature": 0}, {"temperature": 0, "seed": -1}):      # nothing is drawn, so no seed is sent
        assert c3k.sampling_keys(greedy) == ""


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
