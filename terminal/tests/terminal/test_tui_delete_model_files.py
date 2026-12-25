"""Unit and Textual TUI tests for #10925: deleting local model files from disk via TUI."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TERMINAL_DIR = Path(__file__).resolve().parents[2]
if str(TERMINAL_DIR) not in sys.path:
    sys.path.insert(0, str(TERMINAL_DIR))

from strata_control import model_delete, prepared_files, provenance, qwen4_family  # noqa: E402


def finish_mark(path: Path) -> None:
    """The mark setup leaves beside every file it has downloaded."""
    path.with_name(path.name + ".done").write_text("ok", encoding="utf-8")


class ModelDeleteControlTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.data = self.root / "strata_data"
        (self.data / "models").mkdir(parents=True)
        (self.data / "packs").mkdir(parents=True)
        self.install = self.root / "install"
        self.install.mkdir(parents=True)
        state = str(self.root / "state")  # the download record (provenance.py) is read from here, not from the real state folder
        env = mock.patch.dict(os.environ, {"XDG_STATE_HOME": state, "LOCALAPPDATA": state})
        env.start()
        self.addCleanup(env.stop)

    def tearDown(self):
        self._tmp.cleanup()

    def _write_cfg(self, name: str, args: list[str], extra: dict | None = None) -> Path:
        cfg = {"model_name": name, "arch": "qwen4exp_q4_lite", "args": args}
        if extra:
            cfg.update(extra)
        p = self.install / f"strata-{name}.json"
        p.write_text(json.dumps(cfg), encoding="utf-8")
        return p

    def test_deletes_managed_shards_pack_and_sidecars_and_prunes_empty_subdir(self):
        mdir = self.data / "models" / "qwen4" / "UD-Q4_K_XL"
        mdir.mkdir(parents=True)
        s1 = mdir / "Qwen4-00001-of-00002.gguf"
        s2 = mdir / "Qwen4-00002-of-00002.gguf"
        s1.write_bytes(b"a" * 4096)
        s2.write_bytes(b"b" * 2048)
        finish_mark(s1)
        finish_mark(s2)
        pdir = self.data / "packs" / "qwen4-ud-q4"
        pdir.mkdir(parents=True)
        (pdir / "experts.bin").write_bytes(b"c" * 1024)
        cfg = self._write_cfg("qwen4-ud-q4", ["--native", str(s1), "--pack", str(pdir)])

        plan = model_delete.plan_delete(cfg, all_configs=[cfg])
        self.assertTrue(plan["can_delete_disk"])
        self.assertGreaterEqual(plan["disk_bytes"], 4096 + 2048 + 1024)

        res = model_delete.apply_delete(plan, delete_files=True, running_check=lambda _p: False)
        self.assertFalse(s1.exists())
        self.assertFalse(s2.exists())
        self.assertFalse((mdir / (s1.name + ".done")).exists())
        self.assertFalse(pdir.exists())
        self.assertFalse(cfg.exists())
        self.assertFalse(mdir.exists())  # empty model subdir pruned
        self.assertTrue((self.data / "models").is_dir())  # root models/ preserved
        self.assertTrue((self.data / "packs").is_dir())   # root packs/ preserved
        self.assertGreaterEqual(res["bytes_freed"], 4096 + 2048 + 1024)

    def test_keeps_shared_files_used_by_another_installed_model(self):
        mdir = self.data / "models" / "qwen4"
        mdir.mkdir(parents=True)
        w_a = mdir / "Compact.strata"
        w_b = mdir / "Balanced.strata"
        shared_ple = mdir / "PLE.gguf"
        w_a.write_bytes(b"a" * 2048)
        w_b.write_bytes(b"b" * 2048)
        shared_ple.write_bytes(b"p" * 1024)
        for f in (w_a, w_b, shared_ple):
            finish_mark(f)
        cfg_a = self._write_cfg("qwen4-compact", ["--native", str(w_a), "--ple-gguf", str(shared_ple)])
        cfg_b = self._write_cfg("qwen4-balanced", ["--native", str(w_b), "--ple-gguf", str(shared_ple)])

        plan = model_delete.plan_delete(cfg_a, all_configs=[cfg_a, cfg_b])
        self.assertTrue(plan["can_delete_disk"])
        self.assertIn(shared_ple, plan["kept_shared"])
        model_delete.apply_delete(plan, delete_files=True, running_check=lambda _p: False)
        self.assertFalse(w_a.exists())
        self.assertTrue(w_b.exists())
        self.assertTrue(shared_ple.exists())

    def test_qwen4_lists_its_own_shard1_and_no_other_builds(self):
        mdir = self.data / "models" / "qwen4-35b-a3b"
        (mdir / "mtp-rt-blk40").mkdir(parents=True)
        ple = mdir / "Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf"    # the table both GSQ builds use
        other = mdir / "Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf"  # on disk, no run config
        head = mdir / "mtp-rt-blk40" / "experts.bin"
        cfgs, trunks, shards = [], [], []
        for build in ("GSQ-RCO-IQ3_XXS", "GSQ-RCO-IQ3_XXS-abliterated"):
            trunks.append(mdir / f"trunk40-{build}.gguf")
            shards.append(mdir / f"Qwen4-35B-A3B-{build}-00001-of-00002.gguf")
            cfgs.append(self._write_cfg(build, ["--native", str(trunks[-1]), "--ple-gguf", str(ple)],
                                        extra={"mtp_sidecar": str(head.parent)}))
        done = shards[0].with_name(shards[0].name + ".done")
        for f in (ple, other, head, done, *trunks, *shards):
            f.write_bytes(b"x")
            provenance.record_download(f)

        plan = model_delete.plan_delete(cfgs[0], all_configs=cfgs)
        self.assertEqual(set(plan["disk_files"]), {trunks[0], shards[0], done})
        self.assertEqual(plan["kept_shared"], [ple])
        model_delete.apply_delete(plan, delete_files=True, running_check=lambda _p: False)

        last = model_delete.plan_delete(cfgs[1], all_configs=[cfgs[1]])
        self.assertEqual(set(last["disk_files"]), {trunks[1], shards[1], ple})
        model_delete.apply_delete(last, delete_files=True, running_check=lambda _p: False)
        self.assertTrue(other.is_file())
        self.assertTrue(head.is_file())

    def test_qwen4_unsloth_shard1_goes_while_its_table_is_still_used(self):
        mdir = self.data / "models" / "qwen4-35b-a3b"
        mdir.mkdir(parents=True)
        ple = mdir / "Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf"
        shard1 = mdir / "Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf"
        trunk = mdir / "trunk40-UD-Q6_K_XL.gguf"
        gsq = mdir / "trunk40-GSQ-RCO-IQ3_XXS.gguf"
        for f in (ple, shard1, trunk, gsq):
            f.write_bytes(b"x")
            provenance.record_download(f)
        cfg = self._write_cfg("q6", ["--native", str(trunk), "--ple-gguf", str(ple)])
        cfg_gsq = self._write_cfg("gsq", ["--native", str(gsq), "--ple-gguf", str(ple)])

        plan = model_delete.plan_delete(cfg, all_configs=[cfg, cfg_gsq])
        self.assertEqual(set(plan["disk_files"]), {trunk, shard1})
        self.assertEqual(plan["kept_shared"], [ple])

        own = self._write_cfg("own", ["--native", str(trunk), "--ple-gguf", str(ple)], extra={"own_gguf_dir": str(mdir)})
        self.assertEqual(model_delete.plan_delete(own, all_configs=[own])["disk_files"], [])

        # A named build can read Strata's downloads and keep its trunk elsewhere: shard 1 is still in use.
        named_trunk = str(mdir / "prepared" / trunk.name)
        for extra in ({"own_gguf_dir": str(mdir)},
                      {"own_gguf_dir": str(self.root), "own_gguf_files": {"shard1": str(shard1)}}):
            named = self._write_cfg("named", ["--native", named_trunk, "--ple-gguf", str(ple)], extra=extra)
            self.assertEqual(model_delete.plan_delete(cfg, all_configs=[cfg, named])["disk_files"], [trunk])

    def test_one_file_for_weights_and_table_still_lists_every_shard(self):
        mdir = self.data / "models" / "swift"
        mdir.mkdir(parents=True)
        shards = [mdir / f"Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-{i:05d}-of-00002.gguf" for i in (1, 2)]
        for f in shards:
            f.write_bytes(b"x")
            provenance.record_download(f)
        cfg = self._write_cfg("swift", ["--native", str(shards[0]), "--ple-gguf", str(shards[0])], extra={"arch": "qwen4exp"})
        self.assertEqual(model_delete.plan_delete(cfg, all_configs=[cfg])["disk_files"], shards)

    def test_never_deletes_custom_external_or_hf_cache_weights(self):
        ext = self.root / "my_external_weights" / "model.gguf"
        ext.parent.mkdir(parents=True)
        ext.write_bytes(b"x" * 2048)
        cfg = self._write_cfg("custom-one", ["--native", str(ext)], extra={"custom_model": True, "display_name": "My Build"})
        plan = model_delete.plan_delete(cfg, all_configs=[cfg])
        self.assertFalse(plan["can_delete_disk"])
        self.assertIn(ext, plan["kept_external"])
        model_delete.apply_delete(plan, delete_files=True, running_check=lambda _p: False)
        self.assertTrue(ext.is_file())   # external file preserved
        self.assertFalse(cfg.exists())   # only config removed

        hf_file = self.root / "hf" / "models--org--repo" / "snapshots" / "abc" / "model.gguf"
        hf_file.parent.mkdir(parents=True)
        hf_file.write_bytes(b"h" * 2048)
        cfg_hf = self._write_cfg("hf-ref", ["--native", str(hf_file)])
        plan_hf = model_delete.plan_delete(cfg_hf, all_configs=[cfg_hf], managed_roots=[self.root / "hf"])
        self.assertFalse(plan_hf["can_delete_disk"])
        self.assertTrue(hf_file.is_file())

    def test_keeps_a_persons_own_file_in_a_folder_called_models(self):
        for folder in ("nemo", "nemo/main"):  # strata launch --model-path ~/models/nemo (only qwen4-35b-a3b/main is setup's folder)
            with self.subTest(folder=folder):
                own = self.root / "home" / "models" / folder / "Compact.strata"
                own.parent.mkdir(parents=True, exist_ok=True)
                own.write_bytes(b"x" * 2048)
                cfg = self._write_cfg("nemochonk-compact", ["--model", str(own)], extra={"arch": "nemochonk"})
                plan = model_delete.plan_delete(cfg, all_configs=[cfg])
                self.assertFalse(plan["can_delete_disk"])
                self.assertEqual(plan["kept_external"], [own])
                model_delete.apply_delete(plan, delete_files=True, running_check=lambda _p: False)
                self.assertTrue(own.is_file())
                self.assertFalse(cfg.exists())

    def test_deletes_a_file_with_a_sign_that_strata_downloaded_or_made_it(self):
        w = self.data / "models" / "qwen4" / "trunk40.gguf"
        w.parent.mkdir(parents=True)
        w.write_bytes(b"a" * 1024)
        cfg = self._write_cfg("qwen4", ["--native", str(w)])

        def offered() -> bool:
            return w in model_delete.plan_delete(cfg, all_configs=[cfg])["disk_files"]

        self.assertFalse(offered())
        prepared_files.stamp(w, "qwen4_split_gguf")  # setup made it
        self.assertTrue(offered())
        prepared_files.stamp_path(w).unlink()
        provenance.record_download(w)  # the app's download service fetched it
        self.assertTrue(offered())
        finish_mark(w)
        provenance.record_user(w)  # the person said it is theirs: this wins over any mark
        self.assertFalse(offered())

    def test_deletes_the_files_setup_converted_from_a_qwen4_strata_build(self):
        for paths_of in (qwen4_family.main_paths, qwen4_family.metal_paths):
            made = paths_of(self.data / "models" / qwen4_family.FAMILY, "Compact")
            made["pack"].mkdir(parents=True)
            made["mmproj"].parent.mkdir(parents=True)
            for f in (made["gguf"], made["mmproj"]):
                f.write_bytes(b"c" * 1024)  # not every one has a mark: the picture files and the Metal model file have none
            cfg = self._write_cfg("qwen4-compact", ["--pack", str(made["pack"]), "--native", str(made["gguf"])],
                                  extra={"vision": {"mmproj": str(made["mmproj"])}})
            plan = model_delete.plan_delete(cfg, all_configs=[cfg])
            self.assertEqual(plan["disk_files"], [made["gguf"], made["mmproj"]])
            self.assertEqual(plan["disk_dirs"], [made["pack"]])

    def _pack(self, pack: Path) -> Path:
        pack.mkdir(parents=True)
        for name in ("index.txt", "conversions.json", "notes.txt"):  # iq_pack.py writes the first two, whoever runs it
            (pack / name).write_text("x", encoding="utf-8")
        return pack

    def test_deletes_glimmers_picture_reader_that_was_fetched_later(self):
        """Turning pictures on downloads Glimmer's picture reader (2.1 GB) after the install: it goes with the model, like every other download."""
        from strata_control import glimmer_family, pictures
        model = self.data / "models" / "glimmer" / "Muse-Glimmer.gguf"
        model.parent.mkdir(parents=True)
        model.write_bytes(b"g" * 1024)
        finish_mark(model)
        cfg = self._write_cfg("glimmer", ["--model", str(model)], extra={"arch": "muse-glimmer", "exe": "component:strata-glimmer"})
        with mock.patch.object(pictures.transfer, "download", lambda url, partial, **kw: partial.write_bytes(b"p" * 512)), \
             mock.patch.object(pictures.acquisition, "require", lambda *a, **kw: None), mock.patch.object(pictures, "_room", lambda *a: None):
            got = pictures.fetch(cfg, engine_dir=None, asked="yes", data_dir=self.data, online=lambda url: True)
        reader = Path(got["mmproj"])
        self.assertEqual((got["fetched"], reader.name), (True, glimmer_family.MMPROJ_FILE))
        cfg = self._write_cfg("glimmer", ["--model", str(model), "--mmproj", str(reader)], extra={"arch": "muse-glimmer", "exe": "component:strata-glimmer"})
        self.assertLessEqual({model, reader}, set(model_delete.plan_delete(cfg, all_configs=[cfg])["disk_files"]))

    def test_keeps_a_persons_own_pack_folder(self):
        home = self.root / "home"
        own = home / "models" / "hy4" / "Hy4-flash-Q4_K_M.gguf"
        own.parent.mkdir(parents=True)
        own.write_bytes(b"x" * 2048)
        # beside the GGUF (the launcher looks there first), and three folders named with --pack-path
        for pack in (own.parent / "pack", home / "packs" / "mine", home / "models" / "hy4-flash-q4_k_m", self.data / "packs" / "mine"):
            with self.subTest(pack=pack):
                self._pack(pack)
                cfg = self._write_cfg("hy4-flash-q4_k_m", ["--native", str(own), "--pack", str(pack)], extra={"arch": "hy4-flash"})
                plan = model_delete.plan_delete(cfg, all_configs=[cfg])
                self.assertFalse(plan["can_delete_disk"])
                self.assertEqual(plan["kept_external"], [own, pack])
                model_delete.apply_delete(plan, delete_files=True, running_check=lambda _p: False)
                self.assertTrue((pack / "notes.txt").is_file())
                self.assertTrue(own.is_file())

    def test_deletes_each_kind_of_pack_that_setup_makes(self):
        named = self._pack(self.data / "packs" / "iq3_s")  # packs/<tag> of strata-<tag>.json: not every one has a stamp
        stamped = self._pack(self.data / "packs" / "earlier-tag")
        prepared_files.stamp(stamped, "iq_pack")
        fetched = self._pack(self.data / "models" / "owner--repo" / "pack")  # a ready-made model: each file is a download
        finish_mark(fetched / "index.txt")
        by_app = self._pack(self.data / "models" / "owner--other" / "pack")  # the same, fetched by the app's download service
        provenance.record_download(by_app / "index.txt")
        local = self._pack(self.data / "models" / "owner--repo" / "prepared" / "pack")  # tools/nvfp4_local_pack.py
        finish_mark(local)
        for pack in (named, stamped, fetched, by_app, local):  # (Qwen4's main/ and metal/: the test above)
            with self.subTest(pack=pack):
                cfg = self._write_cfg("iq3_s", ["--pack", str(pack)])
                plan = model_delete.plan_delete(cfg, all_configs=[cfg])
                self.assertEqual(plan["disk_dirs"], [pack])
                model_delete.apply_delete(plan, delete_files=True, running_check=lambda _p: False)
                self.assertFalse(pack.exists())
        cfg = self._write_cfg("iq3_s", ["--pack", str(self._pack(named))])
        provenance.record_user(named)  # the person said it is theirs: this wins over the name
        self.assertEqual(model_delete.plan_delete(cfg, all_configs=[cfg])["disk_dirs"], [])

    def test_refuses_disk_delete_while_model_is_running(self):
        mdir = self.data / "models" / "qwen4"
        mdir.mkdir(parents=True)
        w = mdir / "Compact.strata"
        w.write_bytes(b"a" * 1024)
        cfg = self._write_cfg("qwen4-compact", ["--native", str(w)])
        plan = model_delete.plan_delete(cfg, all_configs=[cfg])
        with self.assertRaises(model_delete.ModelDeleteError):
            model_delete.apply_delete(plan, delete_files=True, running_check=lambda _p: True)
        self.assertTrue(w.is_file())
        self.assertTrue(cfg.is_file())

    def test_default_check_refuses_disk_delete_while_any_model_serves(self):
        mdir = self.data / "models" / "qwen4"
        mdir.mkdir(parents=True)
        w = mdir / "Compact.strata"
        w.write_bytes(b"a" * 1024)
        provenance.record_download(w)
        cfg = self._write_cfg("qwen4-compact", ["--native", str(w)])
        plan = model_delete.plan_delete(cfg, all_configs=[cfg])
        serving = [{"profile": "a running Strata server", "state": "serving"}]
        for answer in ({"return_value": serving}, {"side_effect": RuntimeError("no answer")}):
            with mock.patch("strata_control.updater.serving_now", **answer):
                with self.assertRaises(model_delete.ModelDeleteError):
                    model_delete.apply_delete(plan, delete_files=True)
            self.assertTrue(w.is_file())
            self.assertTrue(cfg.is_file())
        with mock.patch("strata_control.updater.serving_now", return_value=[]):
            model_delete.apply_delete(plan, delete_files=True)
        self.assertFalse(w.exists())


class TuiDeleteModelFilesTests(unittest.TestCase):
    def setUp(self):
        from tests.terminal.launch_support import Home
        self.home = Home().__enter__()
        self.addCleanup(self.home.__exit__, None, None, None)
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.data = self.root / "strata_data"
        (self.data / "models" / "qwen" / "Q2_0").mkdir(parents=True)
        self.weight = self.data / "models" / "qwen" / "Q2_0" / "model.gguf"
        self.weight.write_bytes(b"w" * 8192)
        finish_mark(self.weight)
        self.cfg = self.root / "install" / "strata-q2_0.json"
        self.cfg.parent.mkdir(parents=True)
        self.cfg.write_text(json.dumps({"model_name": "qwen-Q2_0", "args": ["--native", str(self.weight)]}), encoding="utf-8")

    def _run_tui(self, body, *, presets=None):
        from strata_cli.launch import settings as S
        from strata_cli.launch import store
        from strata_cli.launch.app import Ctx, LaunchApp
        from strata_cli.launch.widgets import Glyphs
        from tests.terminal.launch_support import HW_12, catalog, text_of

        async def press(pilot, *keys, pause=0.1):
            for k in keys:
                await pilot.press(k)
                await pilot.pause(pause)

        cat = catalog(HW_12)
        orig_rows = cat.rows
        cfg_ref = self.cfg
        data_ref = self.data

        def patched_rows(hw=None):
            out = orig_rows(hw)
            for r in out:
                if (r.family, r.model) == ("qwen", "Q2_0"):
                    r.installed = cfg_ref.is_file()
            return out

        cat.rows = patched_rows
        cat.installed_config = lambda tag: cfg_ref if (tag in ("q2_0", "qwen-q2_0") and cfg_ref.is_file()) else None
        cat.data_dir = lambda: str(data_ref)

        with mock.patch.object(model_delete, "_is_model_running", return_value=False):
            for p in (presets or []):
                store.save(p)
            comp = cat.computer()
            ctx = Ctx(catalog=cat, computer=comp, rows=cat.rows(comp.raw), settings=S.LaunchSettings(), glyphs=Glyphs(True))
            a = LaunchApp(ctx)

            async def runner():
                async with a.run_test(size=(110, 40)) as pilot:
                    await pilot.pause(0.15)
                    await body(a, pilot, ctx, press, text_of, store)

            asyncio.run(runner())

    def test_model_screen_d_deletes_local_files_from_disk(self):
        async def body(a, pilot, ctx, press, text_of, _store):
            await press(pilot, "enter")  # "Set up from the beginning" -> ModelScreen
            idx = next(i for i, r in enumerate(ctx.rows) if (r.family, r.model) == ("qwen", "Q2_0"))
            await press(pilot, "home")
            if idx:
                await press(pilot, *(["down"] * idx))
            await press(pilot, "d")
            t = text_of(a)
            self.assertIn("Delete Qwen3.8-Flash-Next Q2_0?", t)
            self.assertIn("Delete model files from disk", t)
            # Default option is Cancel -> pressing enter keeps everything safe
            await press(pilot, "enter")
            self.assertTrue(self.weight.is_file())
            self.assertTrue(self.cfg.is_file())
            # Press d again, move down twice to "Delete model files from disk", press enter
            await press(pilot, "d", "down", "down", "enter")
            self.assertFalse(self.weight.exists())
            self.assertFalse(self.cfg.exists())
            self.assertIn("Deleted Qwen3.8-Flash-Next Q2_0 from disk", text_of(a))

        self._run_tui(body)

    def test_model_screen_d_remove_from_strata_keeps_disk_files(self):
        async def body(a, pilot, ctx, press, text_of, _store):
            await press(pilot, "enter")
            idx = next(i for i, r in enumerate(ctx.rows) if (r.family, r.model) == ("qwen", "Q2_0"))
            await press(pilot, "home")
            if idx:
                await press(pilot, *(["down"] * idx))
            await press(pilot, "d", "down", "enter")  # option 1: Remove from Strata only
            self.assertTrue(self.weight.is_file())
            self.assertFalse(self.cfg.exists())
            self.assertIn("Model files stay on disk", text_of(a))

        self._run_tui(body)

    def test_start_screen_preset_delete_offers_disk_cleanup(self):
        from strata_cli.launch import settings as S

        async def body(a, pilot, ctx, press, text_of, store):
            await press(pilot, "d")
            t = text_of(a)
            self.assertIn("Delete the preset 'MyQ2'?", t)
            self.assertIn("Delete preset and local model files", t)
            # Move to 3rd option ("Delete preset and local model files"), confirm second dialog
            await press(pilot, "down", "down", "enter")
            t2 = text_of(a)
            self.assertIn("Delete local model files for 'MyQ2' from disk?", t2)
            await press(pilot, "down", "enter")
            self.assertFalse(self.weight.exists())
            self.assertFalse(self.cfg.exists())
            self.assertEqual(store.list_presets(), [])
            self.assertIn("and its local model files", text_of(a))

        self._run_tui(body, presets=[S.LaunchSettings(name="MyQ2", family="qwen", model="Q2_0", context=32768)])


if __name__ == "__main__":
    unittest.main()
