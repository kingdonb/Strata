"""Fork: Muse Glimmer keeps chats in RAM by default with the option its engine has (serve/muse_kind.py conversation_cache_args).
No engine, no server: the engine programs here are small files that hold the option's name."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from serve import muse_kind as K
from strata_control import conversation_cache_size as C

RAM = (76 * 1024.0, 46 * 1024.0)      # total, free MiB


class ParkingByDefaultTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        ram = mock.patch.object(C, "host_ram_mib", return_value=RAM)
        ram.start()
        self.addCleanup(ram.stop)
        env = mock.patch.dict("os.environ", {}, clear=False)
        env.start()
        self.addCleanup(env.stop)
        import os
        os.environ.pop("STRATA_NO_AUTO_CONVERSATION_CACHE", None)

    def exe(self, name: str, text: bytes) -> str:
        path = Path(self.dir.name) / name
        path.write_bytes(b"\x7fELF\0" + text + b"\0")
        return str(path)

    def args(self, exe: str, cfg: dict | None = None, extra: list[str] | None = None) -> list[str]:
        cfg = {"arch": "muse-glimmer", "args": ["--model", "m.gguf", "--parallel", "1", *(extra or [])], **(cfg or {})}
        return K.engine_args(cfg, exe, announce=False)

    def test_upstream_engine_gets_the_slot_cache(self):
        out = self.args(self.exe("new", b"--slot-cache-mib"))
        self.assertEqual(out[-2], "--slot-cache-mib")
        self.assertEqual(int(out[-1]), C.budget_mib(RAM[0], RAM[1], 0, min_mib=0))
        self.assertNotIn("--conversation-cache-mib", out)

    def test_the_forks_older_engine_keeps_its_own_option(self):
        out = self.args(self.exe("old", b"--conversation-cache-mib"))
        self.assertEqual(out[-2], "--conversation-cache-mib")
        self.assertNotIn("--slot-cache-mib", out)

    def test_an_engine_without_either_option_starts_as_before(self):
        self.assertEqual(self.args(self.exe("none", b"--ctx")), ["--model", "m.gguf", "--parallel", "1"])

    def test_the_persons_setting_wins(self):
        exe = self.exe("new", b"--slot-cache-mib")
        self.assertNotIn("--slot-cache-mib", self.args(exe, {"slot_cache_mib": 0}))
        got = self.args(exe, {"slot_cache_mib": 2048})
        self.assertEqual(got[got.index("--slot-cache-mib") + 1], "2048")
        self.assertEqual(self.args(exe, extra=["--slot-cache-mib", "512"]).count("--slot-cache-mib"), 1)

    def test_not_where_the_engine_would_not_use_it(self):
        exe = self.exe("new", b"--slot-cache-mib")
        self.assertNotIn("--slot-cache-mib", self.args(exe, {"backend": "hip"}))
        cfg = {"arch": "muse-glimmer", "args": ["--model", "m.gguf", "--parallel", "2"]}
        self.assertNotIn("--slot-cache-mib", K.engine_args(cfg, exe, announce=False))

    def test_the_switch_turns_it_off(self):
        with mock.patch.dict("os.environ", {"STRATA_NO_AUTO_CONVERSATION_CACHE": "1"}):
            self.assertNotIn("--slot-cache-mib", self.args(self.exe("new", b"--slot-cache-mib")))


if __name__ == "__main__":
    unittest.main()
