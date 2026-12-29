"""#7044: engine_args adds the engine's own --conversation-cache-mib on a PC with a lot of RAM, and only then (strata_control/conversation_cache_size.py).

    python -m pytest serve/test_conversation_cache_budget.py
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import serve.server as server  # noqa: E402
from strata_control import conversation_cache_size as C  # noqa: E402

GIB = 1024.0


def flag_value(args):
    return args[args.index("--conversation-cache-mib") + 1] if "--conversation-cache-mib" in args else None


class EngineArgsBudget(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.model = Path(d.name) / "m.gguf"
        self.model.write_bytes(b"x" * 1024)
        self.cfg = {"args": ["--native", str(self.model), "--max-context", "8192"]}
        self.big = mock.patch.object(C, "host_ram_mib", return_value=(256 * GIB, 240 * GIB))
        self.big.start()
        self.addCleanup(self.big.stop)

    def args(self, cfg=None, has=True, announce=False):
        with mock.patch.object(server, "engine_has_text", return_value=has):
            return server.engine_args(cfg or self.cfg, "strata", announce=announce)

    def test_a_big_pc_with_an_engine_that_has_the_option(self):
        out = self.args()
        self.assertGreater(int(flag_value(out)), 8192)

    def test_the_other_arguments_are_what_they_were(self):
        # On Metal the default --draft-costs path depends on every argument, including the cache budget.
        self.cfg["draft_costs"] = False
        with_flag = self.args()
        with mock.patch.dict("os.environ", {"STRATA_NO_AUTO_CONVERSATION_CACHE": "1"}):
            plain = self.args()
        self.assertNotIn("--conversation-cache-mib", plain)
        i = with_flag.index("--conversation-cache-mib")
        self.assertEqual(with_flag[:i] + with_flag[i + 2:], plain)

    def test_an_engine_without_the_option_or_an_unreadable_one_gets_nothing(self):
        self.assertNotIn("--conversation-cache-mib", self.args(has=False))
        self.assertNotIn("--conversation-cache-mib", self.args(has=None))

    def test_a_small_pc_gets_nothing(self):
        with mock.patch.object(C, "host_ram_mib", return_value=(16 * GIB, 12 * GIB)):
            self.assertNotIn("--conversation-cache-mib", self.args())

    def test_the_persons_own_value_stays(self):
        cfg = {"args": [*self.cfg["args"], "--conversation-cache-mib", "24576"]}
        out = self.args(cfg)
        self.assertEqual(out.count("--conversation-cache-mib"), 1)
        self.assertEqual(flag_value(out), "24576")
        cfg = {"args": [*self.cfg["args"]], "user_args": ["--conversation-cache-mib", "0"]}
        self.assertEqual(flag_value(self.args(cfg)), "0")

    def test_the_min_tokens_default_follows_q4_73(self):
        # Q4-73: --conversation-cache-min-tokens 1024 is applied when the engine supports it (even alongside auto budget).
        out = self.args()
        self.assertIn("--conversation-cache-min-tokens", out)
        self.assertEqual(out[out.index("--conversation-cache-min-tokens") + 1], "1024")

    def test_a_line_says_what_was_set_when_announced(self):
        said = []
        with mock.patch("builtins.print", side_effect=lambda *a, **k: said.append(" ".join(map(str, a)))):
            self.args(announce=True)
        line = [s for s in said if "conversation cache" in s]
        self.assertEqual(len(line), 1)
        self.assertTrue(line[0].startswith("[strata] conversation cache: "))

    def test_hy4_and_inkling_never_get_it(self):
        for cfg in ({"args": ["--model", "x"], "arch": "hy4flash"}, {"args": ["--model", "x"], "arch": "inkling2"}):
            with mock.patch.object(server.hy4_kind, "is_hy4", return_value=cfg["arch"] == "hy4flash"), \
                    mock.patch.object(server.inkling_kind, "is_inkling", return_value=cfg["arch"] == "inkling2"), \
                    mock.patch.object(server.hy4_kind, "engine_args", return_value=["--a"]), \
                    mock.patch.object(server.inkling_kind, "engine_args", return_value=["--a"]):
                self.assertEqual(server.engine_args(cfg, "strata", announce=False), ["--a"])

    def test_relative_model_paths_use_cfg_cwd(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            trunk = root / "rel.gguf"
            with open(trunk, "wb") as h:
                h.truncate(2 * (1 << 20))
            cfg = {"cwd": str(root), "args": ["--native", "rel.gguf", "--max-context", "8192"]}
            with mock.patch.object(C, "host_ram_mib", return_value=(64 * GIB, 48 * GIB)):
                with mock.patch.object(C, "model_mib", wraps=C.model_mib) as spy:
                    self.args(cfg)
            self.assertEqual(spy.call_args.kwargs.get("cwd"), str(root))


class GlimmerBudget(unittest.TestCase):
    """Muse Glimmer keeps chats in RAM by default, when its engine can (upstream's draft 11421). The programs here are real files: the server looks into them."""

    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.new, self.old = Path(d.name) / "new" / "strata-glimmer", Path(d.name) / "old" / "strata-glimmer"
        for exe, text in ((self.new, b"\0--conversation-cache-mib\0"), (self.old, b"\0--kv-spill-dir\0")):
            exe.parent.mkdir()
            exe.write_bytes(text)
        ram = mock.patch.object(C, "host_ram_mib", return_value=(76 * GIB, 65 * GIB))
        ram.start()
        self.addCleanup(ram.stop)

    def args(self, *more, exe=None, announce=False, **cfg):
        cfg = {"arch": "muse-glimmer", "exe": "component:strata-glimmer",
               "args": ["--model", "m.gguf", "--ctx", "262144", "--parallel", "1", "--kv", "auto", *more], **cfg}
        return server.engine_args(cfg, str(exe or self.new), announce=announce)

    def test_on_by_default_and_the_other_arguments_stay(self):
        out = self.args()
        self.assertEqual(out[:-2], ["--model", "m.gguf", "--ctx", "262144", "--parallel", "1", "--kv", "auto"])
        self.assertEqual(out[-2:], ["--conversation-cache-mib", "19456"])       # a quarter of the RAM of the PC

    def test_a_small_pc_gets_a_small_one_and_a_full_pc_none(self):
        with mock.patch.object(C, "host_ram_mib", return_value=(32 * GIB, 24 * GIB)):
            self.assertEqual(flag_value(self.args()), "7168")
        with mock.patch.object(C, "host_ram_mib", return_value=(16 * GIB, 6 * GIB)):
            self.assertIsNone(flag_value(self.args()))

    def test_upstreams_engine_without_the_option_starts_as_before(self):
        self.assertIsNone(flag_value(self.args(exe=self.old)))
        self.assertIsNone(flag_value(self.args(exe=self.old.with_name("not-there"))))
        self.assertIsNone(flag_value(server.engine_args({"arch": "muse-glimmer", "args": ["--model", "m.gguf"]}, announce=False)))

    def test_the_persons_own_choice_stays(self):
        self.assertEqual(self.args("--conversation-cache-mib", "0")[-2:], ["--conversation-cache-mib", "0"])
        self.assertEqual(flag_value(self.args(user_args=["--conversation-cache-mib", "4096"])), "4096")
        with mock.patch.dict("os.environ", {"STRATA_NO_AUTO_CONVERSATION_CACHE": "1"}):
            self.assertIsNone(flag_value(self.args()))

    def test_not_where_the_engine_would_not_use_it(self):
        for more in (["--parallel", "2"], ["--batch", "4"], ["--gpus", "2"], ["--elastic", "1"], ["--elastic", "on"]):
            self.assertIsNone(flag_value(self.args(*more)), more)
        for backend in ("hip", "sycl", "metal"):
            self.assertIsNone(flag_value(self.args(backend=backend)), backend)
        for more in (["--gpus", "1"], ["--elastic", "0"], ["--elastic", "off"]):
            self.assertIsNotNone(flag_value(self.args(*more)), more)
        self.assertIsNotNone(flag_value(self.args(backend="cuda")))

    def test_the_start_says_it(self):
        with mock.patch("builtins.print") as said:
            self.args(announce=True)
        lines = [c.args[0] for c in said.call_args_list if "conversation cache" in str(c.args[0])]
        self.assertEqual(len(lines), 1)
        self.assertIn("19456 MiB of this PC's 76 GiB of RAM", lines[0])

    def test_the_monitor_counts_what_this_engine_writes(self):
        log = server.ConvCacheLog()
        with tempfile.NamedTemporaryFile("w", suffix=".log", delete=False) as f:
            f.write("[glimmer] conversation cache: parked 93743 tokens in 256.2 ms; parked=1 bytes=598812764 evictions=0\n"
                    "[glimmer] conversation cache: skip parking (3007 tokens, 12 MiB: exceeds available budget)\n"
                    "[glimmer] conversation cache: restored 93743 tokens in 97.1 ms; parked=0 bytes=0\n")
        self.addCleanup(Path(f.name).unlink)
        state = log.poll(f.name, 0)
        self.assertEqual((state["parks"], state["restores"], state["refused_total"]), (1, 1, 1))


if __name__ == "__main__":
    unittest.main()
