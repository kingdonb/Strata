"""Two Mac fixes found by the Mac test run (11-16):
M1: `setup.py --family deepseek41` (or a DeepSeek model name) on a Mac printed nothing and stopped with metal/setup_mac.py's own argument error; the
    retired names are now checked before the Mac hand-over: the same sentence and exit 2 as on Linux and Windows.
M2: a plan on a Mac read the IOKit registry (`ioreg`) six times; the registry's static facts are read once per process and a Mac's card memory
    is the Metal working set, so one read is left.
Beside M1, which setup a Mac run is handed to: --family decides, a size name that two families share does not.
Both run anywhere: the Mac is named with sys.platform and the probes are counted, nothing real is started."""

from __future__ import annotations

import contextlib
import io
import sys
import unittest
from unittest import mock

from serve import telemetry
from strata_control import drafting


class RetiredNamesOnAMac(unittest.TestCase):
    def test_deepseek41_hands_over_to_mac_dsv41_setup(self):
        import setup
        for argv in (("--family", "deepseek41"), ("--family", "deepseek41", "--model", "GSQ-RCO-IQ1_S")):
            with mock.patch.object(sys, "argv", ["setup.py", *argv, "--yes"]), mock.patch.object(setup.sys, "platform", "darwin"), \
                    mock.patch.object(setup, "CONTROL", False), \
                    mock.patch.object(setup, "mac_dsv41_setup", return_value=0) as mac:
                code = setup.main()
            self.assertEqual(code, 0, argv)
            mac.assert_called_once()

    def test_a_qwen_run_still_goes_to_the_mac_setup(self):
        import setup
        with mock.patch.object(sys, "argv", ["setup.py", "--yes"]), mock.patch.object(setup.sys, "platform", "darwin"), \
                mock.patch.object(setup, "CONTROL", False), mock.patch.object(setup, "mac_setup", return_value=0) as mac:
            self.assertEqual(setup.main(), 0)
        mac.assert_called_once_with(["--yes"])

    def road(self, *argv):
        """The setup a Mac run with these words is handed to.  Each one is a stand-in that ends the run; the PC's steps end at the first thing they look up."""
        import setup

        class Taken(Exception):
            pass
        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(sys, "argv", ["setup.py", "--setup", *argv, "--yes"]))
            stack.enter_context(mock.patch.object(setup.sys, "platform", "darwin"))
            stack.enter_context(mock.patch.object(setup, "CONTROL", False))
            stack.enter_context(mock.patch.object(setup, "move_over_old_layout", return_value=[]))      # never the files of the clone the test runs in
            stack.enter_context(mock.patch.object(setup, "feed_models_setup", return_value=None))       # nor the network
            for name in ("mac_setup", "mac_inkling_setup", "mac_glimmer_setup", "mac_qwen4_setup", "installed_configs"):
                stack.enter_context(mock.patch.object(setup, name, side_effect=Taken(name)))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            with self.assertRaises(Taken) as taken:
                setup.main()
        return {"installed_configs": "the steps for a PC"}.get(str(taken.exception), str(taken.exception))

    def test_the_family_decides_before_a_size_name_two_families_share(self):
        for argv, want in (
                (("--family", "unsloth"), "mac_setup"),
                (("--family", "unsloth", "--model", "UD-Q5_K_XL"), "mac_setup"),
                (("--family", "unsloth", "--model", "UD-Q4_K_XL"), "mac_setup"),               # these five are sizes of Inkling-2-Mini too
                (("--family", "unsloth", "--model", "UD-Q3_K_XL"), "mac_setup"),
                (("--family", "unsloth", "--model", "UD-Q2_K_XL"), "mac_setup"),
                (("--family", "unsloth", "--model", "UD-IQ3_XXS"), "mac_setup"),
                (("--family", "unsloth", "--model", "UD-IQ1_M"), "mac_setup"),
                (("--family=unsloth", "--model=UD-Q4_K_XL"), "mac_setup"),
                (("--family", "qwen36", "--model", "UD-Q4_K_XL"), "mac_setup"),                # (as --family qwen36 alone: the Mac setup names the families it has)
                (("--family", "qwen4-test", "--model", "Q4_K_M"), "mac_setup"),                # a family of the signed feed, with a size name of Hy4-Flash
                (("--family", "glimmer"), "mac_glimmer_setup"),
                (("--family", "glimmer", "--model", "GSQ-RCO-IQ3_XXS"), "mac_glimmer_setup"),  # Inkling-2-Mini has no such size
                (("--family", "glimmer", "--model", "GSQ-RCO-IQ3_S"), "mac_glimmer_setup"),
                (("--family", "glimmer", "--model", "UD-Q4_K_XL"), "mac_glimmer_setup"),
                (("--family", "inkling-2-mini", "--model", "UD-Q4_K_XL"), "mac_inkling_setup"),
                (("--family", "qwen4-35b-a3b", "--model", "UD-Q4_K_XL"), "mac_qwen4_setup"),
                (("--model", "UD-Q4_K_XL"), "mac_inkling_setup"),                              # no family: the size alone decides, as before
                (("--model", "UD-Q5_K_XL"), "mac_setup")):
            with self.subTest(argv=" ".join(argv)):
                self.assertEqual(self.road(*argv), want)


REGISTRY = ('+-o AGXAcceleratorG16X  <class AGXAcceleratorG16X>\n    "model" = "Apple M5 Max"\n'
            '    "PerformanceStatistics" = {"Device Utilization %"=12,"In use system memory"=123456}\n')


class OneRegistryRead(unittest.TestCase):
    def test_a_plan_reads_the_registry_once(self):
        calls = []

        def run(argv, *a, **kw):
            calls.append(list(argv))
            return mock.Mock(stdout=REGISTRY, returncode=0)
        with mock.patch.object(telemetry.sys, "platform", "darwin"), mock.patch.object(drafting.sys, "platform", "darwin"), \
                mock.patch.object(telemetry._Metal, "_first", [], create=True), mock.patch.object(telemetry._Metal, "_recent", [], create=True), mock.patch.object(telemetry.subprocess, "run", side_effect=run), \
                mock.patch.object(telemetry, "metal_working_set", return_value=48 << 30):
            for _ in range(3):                              # the plan asks for the card's memory more than once
                self.assertEqual(drafting.card_vram_mib({"gpu": 0}, "metal", []), float(48 << 10))
        ioreg = [c for c in calls if c and c[0] == "ioreg"]
        self.assertEqual(len(ioreg), 1, ioreg)

    def test_live_readings_still_read_the_registry_each_time(self):
        calls = []

        def run(argv, *a, **kw):
            calls.append(list(argv))
            return mock.Mock(stdout=REGISTRY, returncode=0)
        with mock.patch.object(telemetry.sys, "platform", "darwin"), mock.patch.object(telemetry._Metal, "_first", [], create=True), mock.patch.object(telemetry._Metal, "_recent", [], create=True), \
                mock.patch.object(telemetry.subprocess, "run", side_effect=run), mock.patch.object(telemetry, "metal_working_set", return_value=1):
            clock = [1000.0]
            with mock.patch.object(telemetry.time, "monotonic", side_effect=lambda: clock[0]):
                g = telemetry.gpu_reader(0)
                self.assertEqual((g.ok(), g.name()), (True, "Apple M5 Max"))
                before = len(calls)
                for _ in range(2):                          # the server's polls, seconds apart
                    clock[0] += 2.0
                    self.assertEqual(g.read()["util"], 12)
        self.assertEqual(len(calls) - before, 2, "the server's telemetry keeps reading the load live")


if __name__ == "__main__":
    unittest.main()
