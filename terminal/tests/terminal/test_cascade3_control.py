"""Unit tests for Cascade-3 Control scaffolding (cascade3_family / cascade3_fit)."""
from __future__ import annotations

import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TERMINAL_ROOT = Path(__file__).resolve().parents[2]
if str(TERMINAL_ROOT) not in sys.path:
    sys.path.insert(0, str(TERMINAL_ROOT))

from strata_control import cascade3_family as F  # noqa: E402
from strata_control import cascade3_fit as FIT  # noqa: E402
from strata_cli.launch import runner as R  # noqa: E402
from strata_cli.launch import settings as S  # noqa: E402


class TestCascade3Control(unittest.TestCase):
    def test_pack_pin_and_sources(self):
        size, sha = F.FILES[F.PACK_FILE]
        self.assertEqual(size, 20_948_321_024)
        self.assertEqual(len(sha), 64)
        self.assertEqual(sha, "7078e81d36ad1aa97a2ae45118bafc42b06de1417c5dbf21fd0acae4960d6b09")
        data = json.loads(F.SOURCES_FILE.read_text(encoding="utf-8"))
        self.assertTrue(data["released"])
        self.assertIn(F.HF_REPO, data["sources"][0]["base"])

    def test_path_detection(self):
        self.assertTrue(F.is_cascade3_path("/models/cascade3-q4g32-bf16trunk.c3q"))
        self.assertFalse(F.is_cascade3_path("/models/NemoChonk-Nano-95B-A7B-Ultra.strata"))
        self.assertFalse(F.is_cascade3_path(None))

    def test_plan_matches_rtx_5060_ti_16gb(self):
        plan = FIT.plan_cascade3(vram_gib=15.48, ram_gib=64.0, ctx=131_072, slots=1)
        self.assertTrue(plan["fits"])
        self.assertEqual(plan["vram_expert_total"], 2944)
        # Expect ~1,800-2,000 VRAM expert slots on 16 GB at 131K (measured: 1,875)
        self.assertGreaterEqual(plan["vram_expert_slots"], 1700)
        self.assertLessEqual(plan["vram_expert_slots"], 2100)
        self.assertAlmostEqual(plan["pinned_ram_gib"], 15.38, places=1)

    def test_engine_args(self):
        args = FIT.engine_args("/m/cascade3-q4g32-bf16trunk.c3q", ctx=65536, slots=1, vram_experts_mb=10000)
        self.assertEqual(
            args,
            [
                "--serve", "--pack", "/m/cascade3-q4g32-bf16trunk.c3q",
                "--backend", "cuda", "--ctx", "65536", "--slots", "1",
                "--vram-experts-mb", "10000",
            ],
        )

    def test_shape_engine_and_serve_kind(self):
        from strata_control import shape_engine
        from serve import cascade3_kind
        self.assertIn("cascade3", shape_engine.CUSTOM_SHAPES)
        self.assertEqual(shape_engine.component_id("cascade3"), "strata-cascade3")
        self.assertTrue(shape_engine.exe_name("cascade3").startswith("strata-cascade3"))
        self.assertEqual(
            cascade3_kind.engine_args({"args": ["--pack", "/m/x.c3q", "--ctx", "4096"]}),
            ["--pack", "/m/x.c3q", "--ctx", "4096"],          # no --serve: the caller (StrataEngine) puts it first
        )
        self.assertEqual(
            cascade3_kind.engine_args({"args": ["--serve", "--pack", "/m/x.c3q"]}),
            ["--pack", "/m/x.c3q"],                            # a config that stores it: not doubled on the command line
        )
        self.assertEqual(cascade3_kind.sampling_keys({"temperature": 0.0}), "")
        self.assertEqual(
            cascade3_kind.sampling_keys({"temperature": 0.6, "top_p": 0.95, "top_k": 40, "seed": 7}),
            " temperature=0.6 top_p=0.95 top_k=40 seed=7",
        )

class TestCascade3ElasticKv(unittest.TestCase):
    """The elastic quantized KV (001093) wired into the Python control plane (001099)."""

    def test_context_constants(self):
        self.assertEqual(F.CONTEXTS, (4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288))
        self.assertEqual(F.MAX_CONTEXT, 524288)
        self.assertEqual(F.MAX_CONTEXT_NEXT, 1_048_576)      # the one-word bump when the engine's paged KV lands
        self.assertEqual(F.DEFAULT_CONTEXT, 131072)          # the shipped default context never moved
        self.assertEqual(F.TRAINED_CONTEXT, 131072)
        self.assertEqual(F.KV_BYTES_PER_TOKEN, 6144)         # the BF16 rate today's readers expect
        self.assertEqual(F.KV_DTYPE_RATES, {"bf16": 6144, "q8": 3120, "fp8": 3120})

    def test_effective_kv_dtype_rule(self):
        # with no choice said: bf16 at the trained context and below, q8 above it (the BF16 planes cost 1.5-3 GiB there)
        self.assertEqual(FIT.effective_kv_dtype(131072), "bf16")
        self.assertEqual(FIT.effective_kv_dtype(262144), "q8")
        self.assertEqual(FIT.effective_kv_dtype(524288), "q8")
        self.assertEqual(FIT.effective_kv_dtype(131_073), "q8")
        # an explicit choice wins over the auto rule; every accepted spelling maps
        self.assertEqual(FIT.effective_kv_dtype(131072, "q8"), "q8")
        self.assertEqual(FIT.effective_kv_dtype(131072, "q8_0"), "q8")       # NemoChonk's spelling is the same thing here
        self.assertEqual(FIT.effective_kv_dtype(524288, "bf16"), "bf16")
        self.assertEqual(FIT.effective_kv_dtype(131072, "fp8"), "fp8")
        self.assertEqual(FIT.effective_kv_dtype(262144, "fp16"), "bf16")     # the engine has no fp16 KV
        self.assertEqual(FIT.effective_kv_dtype(131072, "int8"), "bf16")     # another family's word is no choice
        self.assertEqual(FIT.effective_kv_dtype(131072, None), "bf16")

    def test_engine_args_dtype_flags(self):
        base = ["--serve", "--pack", "/m/x.c3q", "--backend", "cuda", "--ctx", "131072", "--slots", "1"]
        self.assertEqual(FIT.engine_args("/m/x.c3q", ctx=131072), base)      # nothing said: byte-for-byte the pre-elastic flag set
        self.assertEqual(
            FIT.engine_args("/m/x.c3q", ctx=262144, kv_dtype="q8", elastic_kv="on"),
            ["--serve", "--pack", "/m/x.c3q", "--backend", "cuda", "--ctx", "262144", "--slots", "1",
             "--kv-dtype", "q8", "--elastic-kv", "on"],
        )
        self.assertEqual(FIT.engine_args("/m/x.c3q", elastic_kv="off")[-2:], ["--elastic-kv", "off"])
        for bad in ("q4", "int8", "Q8"):
            with self.assertRaises(ValueError):
                FIT.engine_args("/m/x.c3q", kv_dtype=bad)     # the engine's vocabulary only (aliases are the callers' job)
        with self.assertRaises(ValueError):
            FIT.engine_args("/m/x.c3q", elastic_kv="sometimes")

    def test_plan_dtype_rates(self):
        base = FIT.plan_cascade3(15.48, 64.0, ctx=131072)     # the pinned default: unchanged figures
        self.assertEqual(base["kv_dtype"], "bf16")
        q512 = FIT.plan_cascade3(15.48, 64.0, ctx=524288, kv_dtype="q8")
        self.assertEqual(q512["kv_dtype"], "q8")
        self.assertAlmostEqual(q512["kv_gib"], 524288 * 3120 / 2 ** 30, places=2)      # 1.52 GiB
        bf512 = FIT.plan_cascade3(15.48, 64.0, ctx=524288)
        self.assertAlmostEqual(bf512["kv_gib"], 524288 * 6144 / 2 ** 30, places=2)     # 3.00 GiB
        self.assertLess(q512["kv_gib"], bf512["kv_gib"])

    def test_snap_mb_recommend(self):
        self.assertEqual(FIT.snap_mb_recommend(64.0), 4096)   # MiB, the engine's unit: one 512K snapshot is ~1,608 (q8) or ~3,120 (bf16)
        self.assertEqual(FIT.snap_mb_recommend(32.0), 4096)
        self.assertIsNone(FIT.snap_mb_recommend(31.9))
        self.assertIsNone(FIT.snap_mb_recommend(16.0))
        self.assertIsNone(FIT.snap_mb_recommend(None))
        self.assertIsNone(FIT.snap_mb_recommend(0))


class TestCascade3LaunchWiring(unittest.TestCase):
    """The dtype rides the launch's existing choice plumbing: setup writes it, describe_config reads it back,
    desc_matches re-runs setup on a change, apply_choices shows it in the Advanced preview."""

    def test_choices_from_config_reads_kv_dtype(self):
        import setup as st
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "strata-cascade3-q4g32.json"
            p.write_text(json.dumps({
                "model_name": "cascade3-q4g32", "arch": "nemotron_h_moe", "family": "cascade-3",
                "args": ["--serve", "--pack", "/m/x.c3q", "--backend", "cuda", "--ctx", "262144", "--slots", "1",
                         "--kv-dtype", "q8", "--elastic-kv", "on"],
            }), encoding="utf-8")
            ch = st.choices_from_config(p)
            self.assertEqual(ch["family"], "cascade-3")
            self.assertEqual(ch["context"], 262144)
            self.assertEqual(ch["kv_dtype"], "q8")
            self.assertIsNone(ch["kv"])                      # the generic --kv never applies to this family
            plain = Path(td) / "strata-cascade3-q4g32-b.json"
            plain.write_text(json.dumps({
                "model_name": "cascade3-q4g32", "arch": "nemotron_h_moe",
                "args": ["--serve", "--pack", "/m/x.c3q", "--ctx", "131072", "--slots", "1"],
            }), encoding="utf-8")
            self.assertIsNone(st.choices_from_config(plain)["kv_dtype"])     # nothing written: the engine default stands

    def test_desc_matches_dtype(self):
        q8 = S.LaunchSettings(family="cascade-3", context=131072, kv="q8", vision="off")
        self.assertFalse(R.desc_matches({"context": 131072, "images": "off"}, q8))
        self.assertTrue(R.desc_matches({"context": 131072, "images": "off", "kv_dtype": "q8"}, q8))
        self.assertTrue(R.desc_matches({"context": 131072, "images": "off", "kv_dtype": "q8_0"}, q8))   # the spelling maps the same way
        self.assertFalse(R.desc_matches({"context": 131072, "images": "off", "kv_dtype": "fp8"}, q8))
        # nothing named: as installed (the context is what decides)
        plain = S.LaunchSettings(family="cascade-3", context=131072, vision="off")
        self.assertTrue(R.desc_matches({"context": 131072, "images": "off"}, plain))
        self.assertTrue(R.desc_matches({"context": 131072, "images": "off", "kv_dtype": "fp8"}, plain))
        self.assertTrue(R.desc_matches({"context": 262144, "images": "off"},
                                       S.LaunchSettings(family="cascade-3", context=262144, vision="off")))
        # a dtype word of another family's vocabulary is no Cascade-3 choice
        self.assertTrue(R.desc_matches({"context": 131072, "images": "off"},
                                       S.LaunchSettings(family="cascade-3", context=131072, kv="int8", vision="off")))

    def test_apply_choices_puts_dtype(self):
        cfg = {"family": "cascade-3", "arch": "nemotron_h_moe",
               "args": ["--serve", "--pack", "/m/x.c3q", "--backend", "cuda", "--ctx", "131072", "--slots", "1"]}
        out = R.apply_choices(cfg, S.LaunchSettings(family="cascade-3", context=262144, kv="q8"))
        self.assertIn("262144", out["args"])
        self.assertEqual(out["args"][out["args"].index("--kv-dtype") + 1], "q8")
        # an int8 word of another family changes nothing here; a q8_0 spelling maps to q8
        same = R.apply_choices(cfg, S.LaunchSettings(family="cascade-3", context=131072, kv="int8"))
        self.assertNotIn("--kv-dtype", same["args"])
        mapped = R.apply_choices(cfg, S.LaunchSettings(family="cascade-3", kv="q8_0"))
        self.assertEqual(mapped["args"][mapped["args"].index("--kv-dtype") + 1], "q8")

    def test_apply_choices_stops_at_cascade3(self):
        """The Cascade-3 branch returns: nothing after it adds another engine's flags (strata-cascade3 takes --ctx, not --max-context)."""
        cfg = {"family": "cascade-3", "arch": "nemotron_h_moe",
               "args": ["--serve", "--pack", "/m/x.c3q", "--backend", "cuda", "--ctx", "131072", "--slots", "1"]}
        out = R.apply_choices(cfg, S.LaunchSettings(family="cascade-3", context=262144, kv="q8", vision="off"))
        self.assertEqual(out["args"], ["--serve", "--pack", "/m/x.c3q", "--backend", "cuda", "--ctx", "262144", "--slots", "1", "--kv-dtype", "q8"])
        for flag in ("--max-context", "--context", "--kv", "--no-vision"):
            self.assertNotIn(flag, out["args"])

    def test_setup_args_forward_dtype(self):
        r = object.__new__(R.Runner)
        r.s = S.LaunchSettings(family="cascade-3", model="Q4G32", kv="q8", vision="off")
        r._catalog = mock.Mock()
        r._catalog.resolve.side_effect = lambda model, fam: (fam, model)
        r.resolved_drafting = lambda fam: "off"
        r.layer_back = lambda *a, **k: False
        r.feed = None
        r.move_data = False
        r.existing_data_dir = lambda: None
        r.installed_card_args = lambda: []
        with mock.patch.object(R.sys, "platform", "linux"):  # macOS filters --kv-dtype in Runner.setup_args
            args = r.setup_args()
            self.assertEqual(args[args.index("--kv-dtype") + 1], "q8")
            self.assertNotIn("--kv", args)                       # the generic flag never reaches setup for this family
            # an int8 word: nothing forwarded (the auto rule or the engine default decides)
            r.s = S.LaunchSettings(family="cascade-3", model="Q4G32", kv="int8", vision="off")
            self.assertNotIn("--kv-dtype", r.setup_args())
            # a q8_0 spelling forwards as the engine's q8
            r.s = S.LaunchSettings(family="cascade-3", model="Q4G32", kv="q8_0", vision="off")
            args = r.setup_args()
            self.assertEqual(args[args.index("--kv-dtype") + 1], "q8")

    def test_catalog_kv_gb_follows_the_dtype(self):
        from tests.terminal.launch_support import HW_12, Home
        from strata_cli.launch.catalog import Catalog
        with Home():
            cat = Catalog(root=Path(os.environ["STRATA_INSTALL_DIR"]), hardware=HW_12)
            self.assertAlmostEqual(cat.kv_gb(131072, None, "cascade-3"), 131072 * 6144 / 1e9, places=4)      # bf16, the auto at the trained context
            self.assertAlmostEqual(cat.kv_gb(262144, None, "cascade-3"), 262144 * 3120 / 1e9, places=4)      # the auto q8 above it
            self.assertAlmostEqual(cat.kv_gb(262144, "bf16", "cascade-3"), 262144 * 6144 / 1e9, places=4)    # an explicit choice wins
            self.assertAlmostEqual(cat.kv_gb(524288, "q8", "cascade-3"), 524288 * 3120 / 1e9, places=4)
            self.assertAlmostEqual(cat.kv_gb(131072, "int8", "cascade-3"), 131072 * 6144 / 1e9, places=4)    # another family's word: the auto rule

    def test_check_context_cascade3_wording(self):
        notices = S.check_context(S.LaunchSettings(family="cascade-3", context=524288))
        self.assertTrue(any("more than the model was trained on" in n.line() for n in notices))   # upstream's generic wording (the fork's "trained context" wording is gone; the declared number is Cascade-3's own)
        self.assertFalse(any("rope" in n.line() for n in notices))       # NoPE + the Mamba-2 recurrence: no rope scaling involved (the tail only comes when the family declares no maximum)
        self.assertEqual(S.check_context(S.LaunchSettings(family="cascade-3", context=131072)), [])

    def test_install_cascade3_writes_dtype_and_env(self):
        import setup as st
        import types as _types
        with tempfile.TemporaryDirectory() as td:
            data, install = Path(td) / "data", Path(td) / "install"
            folder = data / "models" / "cascade-3"
            folder.mkdir(parents=True)
            (folder / F.PACK_FILE).write_bytes(b"pack")                        # the person already has the pack: nothing downloads
            (folder / "serve_tokenizer").mkdir()
            (folder / "serve_tokenizer" / "vocab.json").write_text("{}")      # the tokenizer is converted: nothing imports it
            st.SHAPE_ENGINE.clear()
            base = {"download": lambda *x, **k: None, "engine_step": lambda *x, **k: None,
                    "data_folder_for": lambda a_: (data, None), "home": lambda: install,
                    "free_gb": lambda p: 500.0}
            args = _types.SimpleNamespace(context=524288, kv_dtype=None, kv=None, host=None, api_key=None,
                                          browser=None, model_path=None)
            def run(context, kv_dtype=None, kv=None, ram=64.0, **env):
                with mock.patch.dict(os.environ, {k: v for k, v in env.items()}), \
                     mock.patch.object(st, "home", return_value=install), \
                     mock.patch.object(st, "download", lambda *x, **k: None), \
                     mock.patch.object(st, "engine_step", lambda *x, **k: None), \
                     mock.patch.object(st, "data_folder_for", lambda a_: (data, None)):
                    args = _types.SimpleNamespace(context=context, kv_dtype=kv_dtype, kv=kv, host=None,
                                                  api_key=None, browser=None, model_path=None)
                    self.assertEqual(st.install_cascade3(args, F.FAMILY, None, False, False, None, [], None, ram, None), 0)
                    return json.loads((install / f"strata-{F.TAG}{F.DEFAULT_BUILD.lower()}.json").read_text(encoding="utf-8"))
            cfg = run(524288)                                                  # 512K, no format said: the auto q8 + the ladder switch
            self.assertEqual(cfg["args"][cfg["args"].index("--ctx") + 1], "524288")   # not clamped to 128K
            self.assertEqual(cfg["args"][cfg["args"].index("--kv-dtype") + 1], "q8")
            self.assertEqual(cfg["args"][cfg["args"].index("--elastic-kv") + 1], "on")
            self.assertEqual(cfg["kv_dtype"], "q8")
            self.assertEqual(cfg["env"], {"STRATA_C3_HOST_SNAP_MB": "4096"})   # 64 GB of RAM: the 512K snapshots fit
            cfg = run(131072, kv_dtype="q8")                                   # an explicit q8 at the trained context
            self.assertEqual(cfg["args"][cfg["args"].index("--kv-dtype") + 1], "q8")
            self.assertNotIn("--elastic-kv", cfg["args"])                      # the engine's auto ladder is on from 65536 anyway
            cfg = run(262144, kv_dtype="bf16")                                 # an explicit bf16 wins over the auto rule
            self.assertEqual(cfg["kv_dtype"], "bf16")
            self.assertEqual(cfg["args"][cfg["args"].index("--kv-dtype") + 1], "bf16")   # said: written, so the engine does not guess
            self.assertNotIn("--elastic-kv", cfg["args"])
            cfg = run(131072)                                                  # 128K, nothing said: byte-for-byte the shipped flag set
            self.assertNotIn("--kv-dtype", cfg["args"])
            self.assertNotIn("--elastic-kv", cfg["args"])
            self.assertEqual(cfg["kv_dtype"], "bf16")
            cfg = run(524288, ram=16.0)                                        # a small host: no env line, the engine default stands
            self.assertNotIn("env", cfg)
            cfg = run(524288, **{"STRATA_C3_HOST_SNAP_MB": "8192"})            # the person's own budget wins (the lanecell rule): setup backs off, the environment flows through
            self.assertNotIn("env", cfg)


class TestCascade3SetupAgain(unittest.TestCase):
    """The run config is the person's file (setup.py write_fork_config): this setup run's choices win, then what the person added and setup does not own; setup's own
    values are renewed. Before 2026-12-23 a second setup wrote the file whole and kept no copy."""

    ADDED = {"mcp_servers": {"tickets": {"url": "http://127.0.0.1/mcp", "headers": {"Authorization": "Bearer x"}}}, "api_key": "mine", "host": "0.0.0.0", "port": 8095,
             "allowed_hosts": ["box"], "sampling": {"temperature": 0.3}, "system_prompt": "Be brief."}

    def setUp(self):
        import setup as st
        self.st = st
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data, self.install = Path(tmp.name) / "data", Path(tmp.name) / "install"
        folder = self.data / "models" / "cascade-3"
        (folder / "serve_tokenizer").mkdir(parents=True)
        (folder / F.PACK_FILE).write_bytes(b"pack")
        (folder / "serve_tokenizer" / "vocab.json").write_text("{}")
        self.path = self.install / f"strata-{F.TAG}{F.DEFAULT_BUILD.lower()}.json"
        self.bak = self.path.with_name(self.path.name + ".bak")

    def run_setup(self, context, ram=64.0, env=None, adopted=None, **asked):
        """install_cascade3 with the engine and the downloads left out; returns (the config, what was said)."""
        import contextlib
        import io
        import types
        st, said = self.st, io.StringIO()
        a = types.SimpleNamespace(**{**dict(context=context, kv_dtype=None, kv=None, host=None, port=None, api_key=None, browser=None, model_path=None), **asked})
        with mock.patch.dict(os.environ, env or {}), mock.patch.object(st, "home", return_value=self.install), mock.patch.object(st, "download") as self.download, \
                mock.patch.object(st, "engine_step"), mock.patch.object(st, "data_folder_for", return_value=(self.data, None)), contextlib.redirect_stdout(said):
            if env is None:
                os.environ.pop("STRATA_C3_HOST_SNAP_MB", None)
            self.assertEqual(st.install_cascade3(a, F.FAMILY, None, False, False, None, [], a.port or 8080, ram, adopted), 0)
        return json.loads(self.path.read_text(encoding="utf-8")), said.getvalue()

    def edit(self, cfg, **changes):
        self.path.write_text(json.dumps({**cfg, **changes}), encoding="utf-8")

    def value(self, cfg, flag):
        return cfg["args"][cfg["args"].index(flag) + 1] if flag in cfg["args"] else None

    def test_what_the_person_added_stays_and_the_earlier_file_is_kept(self):
        cfg, _ = self.run_setup(131072)
        args = [*cfg["args"], "--vram-experts-mb", "4000"]                       # typed into the file
        args[args.index("--ctx") + 1] = "65536"
        self.edit(cfg, args=args, **self.ADDED)
        before = json.loads(self.path.read_text(encoding="utf-8"))
        cfg, said = self.run_setup(262144)
        self.assertEqual({k: cfg.get(k) for k in self.ADDED}, self.ADDED)
        self.assertEqual(self.value(cfg, "--vram-experts-mb"), "4000")
        self.assertEqual((self.value(cfg, "--ctx"), cfg["args"].count("--ctx")), ("262144", 1))      # the context this run asked for, not the hand edit
        self.assertEqual(cfg["user_args"], ["--vram-experts-mb", "4000"])
        self.assertEqual(json.loads(self.bak.read_text(encoding="utf-8")), before)
        for word in ("mcp_servers", "api_key", "host", "--vram-experts-mb", self.bak.name, "--ctx is 262144 now", "the earlier file had 65536"):
            self.assertIn(word, said)
        self.assertNotIn("Bearer", said)
        self.assertNotIn("mine", said)
        if os.name != "nt":
            self.assertEqual([p.stat().st_mode & 0o777 for p in (self.path, self.bak)], [0o600, 0o600])
        again, _ = self.run_setup(131072)                                        # and once more: nothing piles up, nothing goes
        self.assertEqual({k: again.get(k) for k in self.ADDED}, self.ADDED)
        self.assertEqual((self.value(again, "--ctx"), again["user_args"]), ("131072", ["--vram-experts-mb", "4000"]))
        self.assertNotIn("--elastic-kv", again["args"])

    def test_what_this_run_names_wins_over_the_file(self):
        cfg, _ = self.run_setup(131072)
        self.edit(cfg, **self.ADDED)
        cfg, _ = self.run_setup(131072, host="127.0.0.1", port=8081, api_key="new", kv_dtype="q8")
        self.assertEqual((cfg["host"], cfg["port"], cfg["api_key"], cfg["kv_dtype"], self.value(cfg, "--kv-dtype")), ("127.0.0.1", 8081, "new", "q8", "q8"))
        self.assertEqual(cfg["mcp_servers"], self.ADDED["mcp_servers"])

    def test_setups_own_options_never_come_back_from_the_file(self):
        """A config of an earlier Strata has no "args_written": its --elastic-kv was setup's. In "user_args" the three choices would beat every later run."""
        cfg, _ = self.run_setup(262144)
        self.assertEqual(self.value(cfg, "--elastic-kv"), "on")
        old = {k: v for k, v in cfg.items() if k not in ("args_written", "state_epoch", "user_args")}
        for extra in ({}, {"user_args": ["--ctx", "8192", "--kv-dtype", "fp8", "--elastic-kv", "off", "--vram-reserve-mib", "900", "--cpu-fallback"]}):
            with self.subTest(extra=extra):
                self.path.write_text(json.dumps({**old, **extra}), encoding="utf-8")
                new, _ = self.run_setup(131072)
                self.assertEqual((self.value(new, "--ctx"), self.value(new, "--kv-dtype"), self.value(new, "--elastic-kv")), ("131072", None, None))
                self.assertNotIn("--vram-reserve-mib", new["args"])             # the engine stops at an option it does not know
                self.assertEqual(new.get("user_args"), ["--cpu-fallback"] if extra else None)

    def test_the_model_file_is_the_one_this_run_found(self):
        """Another --pack in the file would win on every later run, and setup could not repair a config whose model file is gone."""
        cfg, _ = self.run_setup(131072)
        edited = [*cfg["args"]]
        edited[edited.index("--pack") + 1] = "/gone/other.c3q"
        for changes in ({"args": edited}, {"user_args": ["--pack", "/gone/other.c3q"]}, {"args": edited, "user_args": ["--pack", "/gone/other.c3q", "--cpu-fallback"]}):
            with self.subTest(changes=changes):
                self.edit(cfg, **changes)
                new, _ = self.run_setup(131072)
                self.assertEqual((self.value(new, "--pack"), new["args"].count("--pack")), (str(self.data / "models" / "cascade-3" / F.PACK_FILE), 1))
                self.assertNotIn("--pack", new.get("user_args", []))

    def test_a_choice_that_differs_from_the_earlier_file_is_said_with_both_values(self):
        self.assertNotIn("the earlier file had", self.run_setup(131072, kv_dtype="q8")[1])       # a first install has no earlier file
        cfg, said = self.run_setup(131072)                                       # q8, then none named
        self.assertIn("--kv-dtype is not set now (this setup run's choice); the earlier file had q8", said)
        self.assertNotIn("the earlier file had", self.run_setup(131072)[1])      # nothing changed
        self.assertIn("--kv-dtype is q8 now (this setup run's choice); the earlier file had none", self.run_setup(262144)[1])
        for changes in ({"user_args": ["--ctx", "8192"]}, {"args": [*cfg["args"], "--ctx", "8192"]}):      # over "args", or typed a second time: what the engine ran with
            with self.subTest(changes=changes):
                self.edit(cfg, **changes)
                new, said = self.run_setup(131072)
                self.assertIn("--ctx is 131072 now (this setup run's choice); the earlier file had 8192", said)
                self.assertNotIn("user_args", new)
                self.assertNotIn("kept from your earlier", said)                 # the list held nothing but this run's choice: it is not kept, and not said to be

    def test_the_snapshot_budget_is_setups_until_the_person_changes_it(self):
        name = "STRATA_C3_HOST_SNAP_MB"
        cfg, _ = self.run_setup(131072)
        self.assertEqual(cfg["env"], {name: "4096"})
        self.edit(cfg, env={**cfg["env"], "STRATA_X": "1"})
        self.assertEqual(self.run_setup(131072, ram=16.0)[0]["env"], {"STRATA_X": "1"})          # less memory: setup's own value goes, the person's entry stays
        for value in ("4096", "1024"):
            self.edit(cfg, env={name: value})
            new, said = self.run_setup(131072, env={name: "8192"})
            self.assertNotIn("env", new)                                                          # exported: this run's choice, the config must not hide it
            self.assertNotIn(name, said)
        self.edit(cfg, env={name: "1024"})
        self.assertEqual(self.run_setup(131072)[0]["env"], {name: "1024"})

    def test_a_new_copy_takes_them_from_the_earlier_install(self):
        cfg, _ = self.run_setup(131072)
        earlier = self.data / self.path.name
        earlier.write_text(json.dumps({**cfg, **self.ADDED}), encoding="utf-8")
        self.path.unlink()
        cfg, _ = self.run_setup(131072, adopted=earlier)
        self.assertEqual({k: cfg.get(k) for k in self.ADDED}, self.ADDED)
        self.assertFalse(self.bak.exists())

    @unittest.skipIf(os.name == "nt", "the mode bits do not decide who reads a file on Windows")
    def test_a_private_file_of_the_earlier_install_stays_private(self):
        """No key that holds_secret knows is in it: the mode is all that says the file is private. The new copy's folder is not there yet (#7012)."""
        import shutil
        self.addCleanup(os.umask, os.umask(0o022))
        cfg, _ = self.run_setup(131072)
        earlier = self.data / self.path.name
        earlier.write_text(json.dumps({**cfg, "mcp_servers": {"x": {"command": "x", "args": ["t"]}}}), encoding="utf-8")
        earlier.chmod(0o600)
        for context in (131072, 262144):                                         # the same choices, and others (then there is a copy too)
            with self.subTest(context=context):
                shutil.rmtree(self.install)
                cfg, _ = self.run_setup(context, adopted=earlier)
                self.assertEqual(cfg["mcp_servers"], {"x": {"command": "x", "args": ["t"]}})
                self.assertEqual({p.name: oct(p.stat().st_mode & 0o777) for p in self.install.iterdir()},
                                 {p.name: "0o600" for p in ([self.path] if context == 131072 else [self.path, self.bak])})

    def test_no_other_family_gets_this_rule(self):
        self.assertEqual(self.st.fork_choice_flags({"arch": "ling32"}), frozenset())
        self.assertEqual(self.st.fork_choice_flags({"arch": "qwen35moe"}), frozenset())           # Qwen3.6 on a PC is upstream's
        old = {"args": ["--ctx", "1"], "args_written": ["--ctx", "2"]}
        cfg = {"arch": "ling32", "args": ["--ctx", "2"]}
        self.st.carry_user_args(old, cfg)
        self.assertEqual(cfg["user_args"], ["--ctx", "1"])


def small_pack(tensors=2, version=1, group=32, reserved=0):
    """A whole .c3q of a few hundred bytes: the 24-byte header, a 160-byte entry per tensor, the data."""
    start = 24 + 160 * tensors
    table = b"".join(struct.pack("<128sIIQQB7x", b"t%d" % i, 1, 32, start + 32 * i, 32, 1) for i in range(tensors))
    return struct.pack("<4sIIIQ", b"C3Q4", version, tensors, group, reserved) + table + bytes(32 * tensors)


class TestCascade3OwnPack(unittest.TestCase):
    """A pack the person names (setup --gguf-dir, launch --model-path) is used where it lies. Before 2026-12-23 setup downloaded the 19.51 GiB again."""

    run_setup, value = TestCascade3SetupAgain.run_setup, TestCascade3SetupAgain.value

    def setUp(self):
        TestCascade3SetupAgain.setUp(self)
        self.published = self.data / "models" / "cascade-3" / F.PACK_FILE
        self.published.unlink()                                                  # Strata's own folder has no pack
        self.own = self.data.parent / "mine" / "my-pack.c3q"
        self.own.parent.mkdir()
        self.own.write_bytes(small_pack())

    def downloads(self):
        return [Path(c.args[1]).name for c in self.download.call_args_list if Path(c.args[1]).name == F.PACK_FILE]

    def test_a_named_file_or_folder_is_used_where_it_lies(self):
        before = (self.own.read_bytes(), self.own.stat().st_mtime_ns)
        for named in (self.own, self.own.parent):
            with self.subTest(named=named.name):
                cfg, said = self.run_setup(131072, gguf_dir=str(named))
                self.assertEqual((self.value(cfg, "--pack"), self.downloads()), (str(self.own), []))
                self.assertIn(f"model file: {self.own} (your own file: used where it is, never moved or changed)", said)
        self.assertEqual((self.own.read_bytes(), self.own.stat().st_mtime_ns), before)
        self.assertEqual([p.name for p in self.own.parent.iterdir()], [self.own.name])
        self.assertFalse(self.published.exists())

    def test_the_named_file_wins_over_the_one_in_the_data_folder(self):
        self.published.write_bytes(small_pack())
        self.assertEqual(self.value(self.run_setup(131072, gguf_dir=str(self.own))[0], "--pack"), str(self.own))
        cfg, said = self.run_setup(131072)
        self.assertEqual(self.value(cfg, "--pack"), str(self.published))
        self.assertNotIn("used where it is", said)

    def test_a_file_that_is_no_whole_pack_stops_setup_and_is_left_alone(self):
        whole = small_pack()
        for content, word in ((whole[:-1], "cut short"), (whole[:100], "cut short"), (b"GGUF" + whole[4:], "does not begin like"), (b"", "does not begin like"),
                              (small_pack(version=2), "version 2"), (small_pack(group=64), "group size 64"), (small_pack(tensors=0), "0 tensors")):
            with self.subTest(word=word, size=len(content)):
                self.own.write_bytes(content)
                with self.assertRaises(SystemExit):
                    self.run_setup(131072, gguf_dir=str(self.own))
                with self.assertRaisesRegex(ValueError, word):
                    F.own_pack(self.own)
                self.assertEqual((self.downloads(), self.own.read_bytes(), self.path.exists()), ([], content, False))
        self.own.write_bytes(small_pack(reserved=0x4000))
        self.assertIsNone(F.pack_problem(self.own), "the reserved bytes are the engine's to judge")

    def test_what_own_pack_cannot_choose_it_says(self):
        with self.assertRaisesRegex(ValueError, "no Cascade-3 pack"):
            F.own_pack(self.own.parent / "gone.c3q")
        with self.assertRaisesRegex(ValueError, "no Cascade-3 pack"):
            F.own_pack(self.data)
        other_name = self.own.with_name("my-pack.bin")
        other_name.write_bytes(small_pack())                                     # whole, but the launch and Delete know a pack by .c3q
        with self.assertRaisesRegex(ValueError, "no Cascade-3 pack"):
            F.own_pack(other_name)
        (self.own.parent / "second.c3q").write_bytes(small_pack())
        with self.assertRaisesRegex(ValueError, "several .c3q files"):
            F.own_pack(self.own.parent)
        (self.own.parent / F.PACK_FILE).write_bytes(small_pack())
        self.assertEqual(F.own_pack(self.own.parent).name, F.PACK_FILE, "the published name first")

    def test_a_later_run_that_does_not_name_the_file_again_still_uses_it(self):
        self.run_setup(131072, gguf_dir=str(self.own))
        cfg, said = self.run_setup(262144)
        self.assertEqual((self.value(cfg, "--pack"), self.downloads()), (str(self.own), []))
        self.assertIn("named in your earlier run config: used where it is", said)
        cfg, _ = self.run_setup(262144, set_default_data_dir=True)               # `strata launch --data-dir D` sends it every time, also for the folder in use
        self.assertEqual((self.value(cfg, "--pack"), self.downloads()), (str(self.own), []))
        self.own.unlink()                                                        # gone: setup repairs the config
        cfg, _ = self.run_setup(131072)
        self.assertEqual((self.value(cfg, "--pack"), self.downloads()), (str(self.published), [F.PACK_FILE]))

    def test_the_pack_an_adopted_config_names_is_used(self):
        """A new Strata folder has no config yet: setup hands over the one of another folder."""
        cfg, _ = self.run_setup(131072, gguf_dir=str(self.own))
        adopted = self.data / self.path.name
        adopted.write_text(json.dumps(cfg), encoding="utf-8")
        self.path.unlink()
        cfg, _ = self.run_setup(131072, adopted=adopted)
        self.assertEqual((self.value(cfg, "--pack"), self.downloads()), (str(self.own), []))

    def test_a_pack_cut_short_after_setup_is_replaced_and_left_alone(self):
        self.run_setup(131072, gguf_dir=str(self.own))
        cut = small_pack()[:-1]
        self.own.write_bytes(cut)
        cfg, _ = self.run_setup(131072)
        self.assertEqual((self.value(cfg, "--pack"), self.downloads()), (str(self.published), [F.PACK_FILE]))
        self.assertEqual(self.own.read_bytes(), cut)

    def test_the_data_folder_is_the_one_with_stratas_part_not_the_one_around_the_file(self):
        """The next launch gave setup the folder two above the pack as --data-dir: ~ for ~/Downloads/x.c3q, / for /mnt/x.c3q."""
        from strata_control import discovery
        cfg, _ = self.run_setup(131072, gguf_dir=str(self.own))
        found = discovery.footprint(cfg, self.path)
        self.assertEqual((found.data_dir, found.weights, found.pack, found.missing()), (self.data, [self.own], None, []))
        r = object.__new__(R.Runner)
        r._catalog = mock.Mock()
        r._catalog.installed_config.side_effect = lambda tag: self.path
        r.s = S.LaunchSettings(family="cascade-3", model="Q4G32", context=262144)
        self.assertEqual(r.existing_data_dir(), self.data)
        self.own.unlink()
        self.assertEqual([m.kind for m in discovery.footprint(cfg, self.path).missing()], ["weights"])

    def test_launch_gives_setup_the_file_and_reuses_the_install_it_made(self):
        r = object.__new__(R.Runner)
        r._catalog = mock.Mock()
        r._catalog.resolve.side_effect = lambda model, fam: (fam, model)
        r.resolved_drafting, r.layer_back, r.existing_data_dir, r.installed_card_args = (lambda fam: "off"), (lambda *a, **k: False), (lambda: None), (lambda: [])
        r.feed, r.move_data = None, False
        for asked in ({"family": "cascade-3"}, {}):                              # a .c3q file needs no --family
            r.s = S.LaunchSettings(model_path=str(self.own), vision="off", **asked)
            r.resolve_own_files()
            self.assertEqual((r.s.family, r.s.model, r.s.model_path), ("cascade-3", "Q4G32", str(self.own)))
            args = r.setup_args()
            self.assertEqual(args[args.index("--gguf-dir") + 1], str(self.own))
        self.run_setup(131072, gguf_dir=str(self.own))
        for folder, same in ((None, True), (self.data, True), (self.data.parent / "elsewhere", False)):      # --data-dir too: the folder of Strata's own part counts
            r.s.data_dir = folder and str(folder)
            self.assertIs(r.installed_serves_request(self.path), same, folder)
        r.s.data_dir, r.notices, r.emit = str(self.data), [], mock.Mock()
        r.say_reused_data(self.path)
        self.assertEqual(r.notices, [], "the person named that file: it is not Strata's prepared data in another folder")
        r.s.data_dir = None
        other = self.own.with_name("other.c3q")
        other.write_bytes(small_pack())
        r.s.model_path = str(other)
        self.assertFalse(r.installed_serves_request(self.path))
        other.write_bytes(b"x")
        with self.assertRaises(R.LaunchError) as stop:
            r.resolve_own_files()
        self.assertIn("is not a usable Cascade-3 pack", str(stop.exception))

    def test_delete_keeps_the_persons_pack_and_frees_the_one_strata_downloaded(self):
        """strata_remove took --pack for a folder Strata prepared: a pack of the person's inside the data folder would have gone with the model."""
        sys.path.insert(0, str(TERMINAL_ROOT / "tools"))
        self.addCleanup(sys.path.remove, str(TERMINAL_ROOT / "tools"))
        import strata_mcp
        app = object.__new__(strata_mcp.Strata)
        app.root, app.data_dir, app.configs = self.install, (lambda: self.data), (lambda: [])
        self.published.write_bytes(small_pack())
        cfg, _ = self.run_setup(131072)
        plan = app.removal_plan(self.path)
        self.assertEqual([k["path"] for k in plan["keep"]], [str(self.published)], "no record of a download")
        self.published.with_name(F.PACK_FILE + ".done").write_text("ok")         # setup's finish mark
        self.assertIn((str(self.published), "file"), [(r["path"], r["kind"]) for r in app.removal_plan(self.path)["remove"]])


class TestCascade3FamilyAlone(unittest.TestCase):
    """`strata launch --family cascade-3` with no --model (the commands of docs/CASCADE3.md) starts Cascade-3, never the computer's general recommendation."""

    def _launch(self, hw, *flags):
        import argparse
        from strata_cli.launch import cmd as C
        from tests.terminal.launch_support import Home, catalog
        ap = argparse.ArgumentParser()
        C.add_parsers(ap.add_subparsers())
        args = ap.parse_args(["launch", "--family", "cascade-3", *flags])
        with Home():
            cat = catalog(hw)
            s, said = C.settings_from_args(args, cat)
            s, notes = C.apply_defaults(s, cat)
        return s, [*said, *notes]

    def test_the_documented_commands_start_cascade3(self):
        from tests.terminal.launch_support import HW_12
        for flags, context, kv in (((), 131072, None), (("--context", "256k"), 262144, None),
                                   (("--context", "512k"), 524288, None), (("--kv", "q8"), 131072, "q8")):
            with self.subTest(flags=flags):
                s, notes = self._launch(HW_12, *flags)
                self.assertEqual((s.family, s.model, s.context, s.kv), (F.FAMILY, F.DEFAULT_BUILD, context, kv))
                self.assertEqual([n.line() for n in notes if n.level == "error" or "Strata picked" in n.text], [])

    def test_a_computer_without_an_nvidia_card_is_told_and_gets_no_other_model(self):
        from tests.terminal.launch_support import HW_12
        mac = {**HW_12, "os": "macOS", "mac": True, "ram_gb": 24.0,
               "gpus": [{"index": 0, "name": "Apple M2", "vram_gb": 24.0, "unified_gb": 24.0, "usable": True, "vendor": "apple"}]}
        amd = {**HW_12, "gpus": [{"index": 0, "name": "AMD Radeon RX 9070 XT", "vram_gb": 16.0, "usable": True, "vendor": "amd"}]}
        for name, hw in (("mac", mac), ("amd", amd), ("no card", {**HW_12, "gpus": []})):
            with self.subTest(computer=name):
                s, notes = self._launch(hw)
                self.assertEqual((s.family, s.model), (F.FAMILY, F.DEFAULT_BUILD))
                errors = [n.text for n in notes if n.level == "error"]
                self.assertTrue(errors and "is not offered on this computer" in errors[0], errors)
                self.assertFalse([n.text for n in notes if "Strata picked" in n.text])


class TestCascade3StandardBench(unittest.TestCase):
    """The standard benchmark's frozen prompts are sized in Qwen tokens: a Cascade-3 run is judged by its own token counts (#10520, as NemoChonk's is)."""

    def test_consistent_token_counts_clear_the_qwen_length_mismatch(self):
        from strata_cli import bench_standard as bs
        fam = bs._non_qwen_family(F.TAG + F.DEFAULT_BUILD.lower(), {}, {})      # the name setup writes and the server gives
        self.assertEqual(fam, "Cascade-3")
        self.assertEqual(bs._non_qwen_family(None, {"model_path": f"/models/cascade-3/{F.PACK_FILE}"}, None), "Cascade-3")
        records = [{"id": f"performance-prompt-4k-r{i}", "case_id": "prompt-4k", "tokens": {"input_tokens": n}} for i, n in enumerate((2999, 2999, 3001), 1)]      # made-up counts
        extras = {r["id"]: {"length_outside_tolerance": True} for r in records}
        self.assertIn("Cascade-3", bs._apply_family_length_tolerance(records, extras, fam))
        self.assertFalse(any(extras[r["id"]]["length_outside_tolerance"] for r in records))

    def test_no_other_family_is_taken_for_cascade3(self):
        import setup as st
        from strata_cli import bench_standard as bs
        for table in ("FAMILIES", "OWN_PATH_FAMILIES", "HY4_FAMILIES", "INKLING_FAMILIES", "LING32_FAMILIES", "NEMOCHONK_FAMILIES", "QWEN4_FAMILIES",
                      "GLIMMER_FAMILIES", "DSV41_FAMILIES"):
            for key, fam in getattr(st, table).items():
                words = " ".join(str(x) for x in (key, fam["title"], fam.get("name"), fam.get("tag"), fam.get("arch"), *fam.get("models", ())))
                self.assertNotEqual(bs._non_qwen_family(words, {}, {}), "Cascade-3", key)


class TestCascade3DeleteModelFiles(unittest.TestCase):
    """"Delete model files from disk" and the one 20 GB pack file: Strata's download may go, a person's own copy stays."""

    def plan(self, folder: str, downloaded: bool) -> dict:
        from strata_control import model_delete, provenance
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        state = mock.patch.dict(os.environ, {"XDG_STATE_HOME": str(root / "state"), "LOCALAPPDATA": str(root / "state")})      # the download record is read here, not in the real state folder
        state.start()
        self.addCleanup(state.stop)
        self.pack = root / folder / F.PACK_FILE
        self.pack.parent.mkdir(parents=True)
        self.pack.write_bytes(b"x")
        if downloaded:
            provenance.record_download(self.pack)
        cfg = root / "install" / "strata-cascade3-q4g32.json"
        cfg.parent.mkdir()
        cfg.write_text(json.dumps({"arch": F.ARCH, "family": F.FAMILY, "args": FIT.engine_args(str(self.pack), backend="cuda", ctx=4096, slots=1)}), encoding="utf-8")
        return model_delete.plan_delete(cfg, all_configs=[cfg])

    def test_a_downloaded_pack_can_be_deleted(self):
        self.assertEqual(self.plan("data/models/cascade-3", True)["disk_files"], [self.pack])

    def test_a_persons_own_pack_in_a_folder_called_models_is_kept(self):
        plan = self.plan("models/nvidia", False)
        self.assertEqual((plan["disk_files"], plan["disk_dirs"], plan["can_delete_disk"]), ([], [], False))
        self.assertIn(self.pack, plan["kept_external"])


if __name__ == "__main__":
    unittest.main()
