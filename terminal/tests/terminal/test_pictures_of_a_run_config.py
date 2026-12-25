"""Whether an installed model reads pictures, as `strata launch` sees it (tools/strata_mcp.py `describe_config`).

Setup writes the picture reader of Muse Glimmer, NemoChonk and DeepSeek-V4.1 under a key of its own ("glimmer_mmproj", "nemochonk_vision", "dsv41_mmproj").  `describe_config` looked at "vision" and
`--vision` only and said "off".  So a start with pictures on said "Pictures could not be switched on" while the server read them, and it ran setup again each time, because the installed settings never
matched the ones asked for (found with Glimmer on an RTX 5060 Ti, 2026-12-25)."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from strata_cli.launch import runner, settings as S  # noqa: E402
from strata_control import dsv41_family, glimmer_family, nemochonk_family  # noqa: E402
import strata_mcp  # noqa: E402

FAMILIES = ((glimmer_family, "glimmer"), (nemochonk_family, "nemochonk"), (dsv41_family, "deepseek41"))


class Pictures(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.addCleanup(self.td.cleanup)
        self.root = Path(self.td.name) / "install"
        self.root.mkdir()
        self.reader = Path(self.td.name) / "reader.gguf"
        self.reader.write_bytes(b"x")
        self.path = self.root / "strata-x.json"
        self.s = strata_mcp.Strata(self.root, ROOT)

    def describe(self, cfg: dict) -> dict:
        self.path.write_text(json.dumps(cfg), encoding="utf-8")
        return self.s.describe_config(self.path)

    def config(self, fam, **more) -> dict:
        return {"exe": "engine", "arch": fam.ARCH, "args": ["--model", "m.gguf", "--ctx", "4096"], **more}

    def test_the_reader_under_the_familys_own_key_counts(self):
        for fam, name in FAMILIES:
            with self.subTest(name):
                reader = {fam.VISION_CONFIG_KEY: str(self.reader)}
                self.assertEqual(self.describe(self.config(fam, **reader))["images"], "on")
                for device in ("cpu", "gpu"):
                    self.assertEqual(self.describe(self.config(fam, **reader, **{fam.VISION_DEVICE_KEY: device}))["images"], device)

    def test_no_reader_or_a_reader_that_is_gone_is_off(self):
        for fam, name in FAMILIES:
            with self.subTest(name):
                self.assertEqual(self.describe(self.config(fam))["images"], "off")
                self.assertEqual(self.describe(self.config(fam, **{fam.VISION_CONFIG_KEY: ""}))["images"], "off")
                self.assertEqual(self.describe(self.config(fam, **{fam.VISION_CONFIG_KEY: str(self.reader) + ".gone"}))["images"], "off")

    def test_a_reader_named_in_the_engines_own_words_counts_for_these_families_only(self):
        args = ["--model", "m.gguf", "--mmproj", str(self.reader)]
        for fam, name in FAMILIES:
            with self.subTest(name):
                self.assertEqual(self.describe({**self.config(fam), "args": args})["images"], "on")
        self.assertEqual(self.describe({"exe": "engine", "arch": "nemotron_h_moe", "args": args})["images"], "off")

    def test_the_other_ways_to_name_a_reader_read_as_before(self):
        for cfg, want in (({"vision": {"gpu": True}}, "gpu"), ({"vision": {"exe": "x"}}, "cpu"), ({"args": ["--vision", "v.strata"]}, "on"), ({}, "off")):
            with self.subTest(cfg):
                self.assertEqual(self.describe({"exe": "engine", "arch": "inkling2", "args": [], **cfg})["images"], want)

    def test_a_start_with_pictures_on_takes_the_installed_settings_and_says_nothing(self):
        installed = self.config(glimmer_family, **{glimmer_family.VISION_CONFIG_KEY: str(self.reader), glimmer_family.VISION_DEVICE_KEY: "cpu"})
        said = []
        for vision, reader_there, matches, notices in (("on", True, True, 0), ("on", False, False, 1), ("off", True, False, 0)):
            with self.subTest(vision=vision, reader_there=reader_there):
                cfg = installed if reader_there else self.config(glimmer_family)
                desc = self.describe(cfg)
                want = S.LaunchSettings(family="glimmer", model="GSQ-RCO-IQ3_XXS", vision=vision)
                self.assertIs(runner.desc_matches(desc, want, arch=glimmer_family.ARCH), matches)
                run = SimpleNamespace(s=want, catalog=SimpleNamespace(strata=self.s), notices=[], is_inkling=lambda: False, emit=lambda *a, **k: said.append(a))
                runner.Runner.check_pictures(run, self.path)
                self.assertEqual(len(run.notices), notices, run.notices)


if __name__ == "__main__":
    unittest.main()
