"""The fork: on a Mac, `strata launch --family qwen36` is refused with mac_q36.SOURCE_ONLY before a size is
resolved or anything is downloaded (the packaged Metal engine has no Qwen3.6 path). Every other computer keeps
today's behaviour, and the own-files and saved-preset roads are never the refusal."""

from __future__ import annotations

import contextlib
import io
import json
import unittest
from pathlib import Path
from unittest import mock

from strata_cli.launch import runner as runner_mod, settings as S, store
from strata_cli.cli import main as cli_main
from tests.terminal.launch_support import HW_12, Home

MAC = {"ram_gb": 24.0, "os": "macOS", "mac": True,
       "gpus": [{"index": 0, "name": "Apple M2", "vendor": "apple", "unified_gb": 24.0, "usable": True}]}
SENTENCE = ("Qwen3.6 on a Mac is set up from the Strata source folder, not by the app or `strata launch`; "
            "run there: ./setup.sh --setup --family qwen36")


def cli_on(hw: dict, argv: list[str]) -> tuple[int, str, str]:
    """`strata launch ...` with the computer faked the way the launch tests fake it (launch_support's Catalog)."""
    from strata_cli.launch import catalog as cm
    out, err = io.StringIO(), io.StringIO()
    with mock.patch.object(cm.Catalog, "hardware", lambda self, fresh=False: dict(hw)), \
            contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = cli_main(argv)
        except SystemExit as e:
            code = int(e.code or 0)
    return code, out.getvalue(), err.getvalue()


def machine_json(out: str) -> dict:
    line = next((l for l in out.splitlines() if l.startswith('{"schema_version"')), "")
    return json.loads(line) if line else {}


class Base(unittest.TestCase):
    """An isolated home for every test: the launcher must never read this computer's install folder or presets."""

    def setUp(self) -> None:
        self.home = Home()
        self.home.__enter__()
        self.addCleanup(self.home.__exit__, None, None, None)


class RefusedOnAMac(Base):
    def test_the_plan_refuses_the_family_with_the_sentence(self):
        code, out, _ = cli_on(MAC, ["launch", "--plan", "--family", "qwen36", "--output", "json"])
        self.assertEqual(code, 2)
        d = machine_json(out)
        self.assertFalse(d["ok"])
        self.assertEqual(d["error"]["code"], 2)
        self.assertEqual(d["error"]["message"], SENTENCE)

    def test_a_plain_start_refuses_before_anything_is_downloaded(self):
        def no_run(self):
            raise AssertionError("Runner.run was reached: the refusal must come first")

        with mock.patch.object(runner_mod.Runner, "run", no_run):
            code, out, _ = cli_on(MAC, ["launch", "--yes", "--no-tui", "--family", "qwen36", "--output", "json"])
        self.assertEqual(code, 2)
        self.assertEqual(machine_json(out)["error"]["message"], SENTENCE)

    def test_a_named_size_is_refused_with_the_sentence_too(self):
        for size in ("UD-Q2_K_XL", "UD-Q4_K_XL"):
            with self.subTest(size=size):
                code, out, _ = cli_on(MAC, ["launch", "--plan", "--family", "qwen36", "--model", size, "--output", "json"])
                self.assertEqual(code, 2)
                self.assertEqual(machine_json(out)["error"]["message"], SENTENCE)


class NotRefused(Base):
    def test_a_pc_still_picks_what_the_same_computer_picks_without_the_family(self):
        without = machine_json(cli_on(HW_12, ["launch", "--plan", "--output", "json"])[1])["plan"]["model"]
        code, out, _ = cli_on(HW_12, ["launch", "--plan", "--family", "qwen36", "--output", "json"])
        self.assertEqual(code, 0)
        m = machine_json(out)["plan"]["model"]
        self.assertEqual((m["family"], m["model"]), (without["family"], without["model"]))
        self.assertIn("No model was named", machine_json(out)["plan"]["warnings"][0])

    def test_a_pc_resolves_a_shared_table_size_as_today(self):
        code, out, _ = cli_on(HW_12, ["launch", "--plan", "--family", "qwen36", "--model", "UD-Q4_K_XL", "--output", "json"])
        self.assertEqual(code, 0)
        m = machine_json(out)["plan"]["model"]
        self.assertEqual((m["family"], m["model"]), ("qwen36", "UD-Q4_K_XL"))

    def test_own_files_take_their_own_road_never_the_refusal(self):
        fake = Path(self.home.env["HOME"])
        fake.mkdir(parents=True, exist_ok=True)
        fake = fake / "my-model.gguf"
        fake.write_text("not a model")
        code, out, _ = cli_on(MAC, ["launch", "--plan", "--family", "qwen36", "--model-path", str(fake), "--output", "json"])
        d = machine_json(out)
        self.assertFalse(d["ok"])
        self.assertNotIn("source folder", d["error"]["message"])          # the files' own words, not the family refusal
        self.assertIn("not a GGUF model file", d["error"]["message"])

    def test_a_saved_preset_with_a_model_is_not_refused(self):
        saved = store.save(S.LaunchSettings(family="qwen", model="Q2_0", context=32768), "mac-preset")
        code, out, _ = cli_on(MAC, ["launch", "--plan", "--preset", saved.name, "--output", "json"])
        self.assertEqual(code, 0)
        m = machine_json(out)["plan"]["model"]
        self.assertEqual((m["family"], m["model"]), ("qwen", "Q2_0"))


if __name__ == "__main__":
    unittest.main()
