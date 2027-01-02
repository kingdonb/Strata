"""The model list of `strata launch` on a Linux PC started `nvidia-smi` 354 times, one after the other: every row looks its family up again, and each lookup
asked the tool whether Hy4.1-Flash is offered here (tools/strata_mcp.py Strata.hy4_gguf_visible). It has to ask a few times for the whole list.

    python -m pytest tests/terminal/test_gpu_tool_asked_once.py

No graphics card and no tool here: the PC, the tool and the clock are stand-ins."""
from __future__ import annotations

import os
import subprocess
import unittest
from unittest import mock

from strata_control import drafting, engine_component as ec, hy4_gguf
from tests.terminal.launch_support import Home, catalog


class GpuToolAskedOnce(unittest.TestCase):
    def setUp(self):
        home = Home()
        home.__enter__()
        self.addCleanup(home.__exit__, None, None, None)
        for name in (ec.ENV_BACKEND, "STRATA_HY4_GGUF_SHOW"):
            os.environ.pop(name, None)                      # (Home puts the environment back)
        self.clock, self.starts, self.card = [1000.0], [], "NVIDIA GeForce RTX 5070\n"

        def run(cmd, *a, **kw):
            if cmd[0] != "nvidia-smi":
                raise OSError("no other program is started here")
            self.starts.append(cmd[1])
            if not self.card:                               # the driver does not answer: the tool hangs until its time is up
                self.clock[0] += 8.0
                raise subprocess.TimeoutExpired(cmd, 8)
            return subprocess.CompletedProcess(cmd, 0, self.card, "")
        for p in (mock.patch.object(ec, "host_platform", lambda *a, **kw: "linux-x86_64"),
                  mock.patch.object(ec, "gpu_makes_present", lambda: set()),
                  mock.patch.object(ec, "_drm_vendor_backend", lambda *a: None),
                  mock.patch.object(ec, "_windows_vendor_backend", lambda *a: None),        # the test PC may be Windows
                  mock.patch.object(ec.shutil, "which", lambda name, *a, **kw: name if name == "nvidia-smi" else None),
                  mock.patch.object(ec.subprocess, "run", run),
                  mock.patch.object(ec.time, "monotonic", lambda: self.clock[0]),
                  mock.patch.dict(ec._BACKEND_CACHE, clear=True), mock.patch.dict(ec._BACKEND_MISS, clear=True), mock.patch.object(hy4_gguf, "_PROBED", None),
                  mock.patch.dict(ec._SMI_CACHE, clear=True),                               # what the stand-in says stays in this test
                  mock.patch.object(drafting, "_HARDWARE", []), mock.patch.object(drafting, "_HARDWARE_MISS", [])):
            p.start()
            self.addCleanup(p.stop)
        self.cat = catalog()
        p = mock.patch.object(self.cat.strata, "hy4_visible", lambda: False)     # no older Hy4 files of this computer: the GPU alone decides
        p.start()
        self.addCleanup(p.stop)

    def hy4_listed(self) -> bool:
        return "hy4-flash" in self.cat.strata.own_families()

    def test_the_model_list_does_not_ask_for_every_row(self):
        rows = self.cat.rows()
        self.assertGreater(len(rows), 20)
        self.assertLessEqual(len(self.starts), 5, f"nvidia-smi was started {len(self.starts)} times for {len(rows)} rows")

    def test_a_driver_that_hangs_is_not_waited_for_at_every_row(self):
        self.card = ""
        rows = self.cat.rows()
        self.assertGreater(len(rows), 20)
        self.assertLessEqual(len(self.starts), 5, f"8 seconds were waited {len(self.starts)} times for {len(rows)} rows")

    def test_a_card_that_was_found_is_kept(self):
        """Upstream keeps a card that was found for the whole command, and on the disk for a day (0.2.49, #12714)."""
        self.assertEqual([self.hy4_listed(), self.hy4_listed(), len(self.starts)], [True, True, 1])
        self.clock[0] += self.cat.strata.HW_TTL_S + 1
        self.assertEqual([self.hy4_listed(), len(self.starts)], [True, 1])

    def test_no_card_is_asked_again_after_a_minute(self):
        """#5427: a service started at boot asks before the driver answers, and must find the card soon after."""
        self.card = ""
        self.assertEqual([self.hy4_listed(), self.hy4_listed(), len(self.starts)], [False, False, 1])
        self.card = "NVIDIA GeForce RTX 5070\n"
        self.clock[0] += hy4_gguf.PROBE_SECONDS + 0.1
        self.assertTrue(self.hy4_listed(), "the driver answers now")

    def test_no_card_is_never_kept_on_the_disk(self):
        """v0.2.49 kept "no GPU tool answered" for a day: a start before the driver was up hid the card until then."""
        self.card = ""
        self.assertIsNone(ec.detect_backend()[0])
        self.assertFalse(ec._backend_disk_file(os.environ).exists())
        key = [os.environ.get(ec.ENV_BACKEND, ""), None, "linux-x86_64", os.name]
        ec._backend_disk_write(key, (None, "no GPU tool answered"), os.environ)     # what a v0.2.49 may have left behind
        self.card = "NVIDIA GeForce RTX 5070\n"
        ec._BACKEND_MISS.clear()                                                    # a new command
        self.assertEqual(ec.detect_backend(), ("cuda", "nvidia-smi"))

    def test_a_choice_made_meanwhile_counts_at_once(self):
        self.assertTrue(self.hy4_listed())
        os.environ[ec.ENV_BACKEND] = "cpu"
        self.assertFalse(self.hy4_listed(), "this engine does not run it, whatever card is here")
        del os.environ[ec.ENV_BACKEND]
        self.card = ""
        self.clock[0] += self.cat.strata.HW_TTL_S + 1
        ec._BACKEND_CACHE.clear()                           # another command, and the day the card is kept for is over
        ec._backend_disk_file(os.environ).unlink()
        self.assertFalse(self.hy4_listed(), "no card answers")
        ec.save_backend("hip")                              # `strata launch --backend amd`
        self.assertTrue(self.hy4_listed(), "the saved choice")
        ec.save_backend(None)                               # `strata launch --backend auto`
        self.assertFalse(self.hy4_listed(), "the PC's own answer again")


if __name__ == "__main__":
    unittest.main()
