"""Qwen3.6 setup on a Mac (metal/setup_mac_q36.py): chosen by its family, never by a bare size name.

    python tools/test_setup_mac_q36.py

No Mac, no GPU, no download: the pure parts (the command-line test, the file search, the run config), the hand-over
from metal/setup_mac.py, and the names both files take from setup.py.
"""
import ast
import contextlib
import importlib.util
import io
import json
import os
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def load(name):
    spec = importlib.util.spec_from_file_location(f"t_{name}", ROOT.parent / "engine" / "metal" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


Q = load("setup_mac_q36")
M = load("setup_mac")
S = Q.S


class Chosen(unittest.TestCase):
    def test_only_the_family_selects_the_qwen36_flow(self):
        self.assertTrue(Q.wanted(["--setup", "--family", "qwen36", "--model", "UD-Q2_K_XL"]))
        self.assertTrue(Q.wanted(["--family=qwen36"]))
        for argv in (["--model", "UD-Q2_K_XL"], ["--family", "unsloth", "--model", "UD-Q2_K_XL"], ["--family"], [], None,
                     ["--model", "qwen36"]):
            self.assertFalse(Q.wanted(argv), argv)

    def test_setup_mac_hands_a_qwen36_run_over_and_nothing_else(self):
        self.assertIsNone(M.qwen36_setup(["--setup", "--yes", "--model", "UD-Q2_K_XL"]))
        self.assertIsNone(M.qwen36_setup(["--family", "unsloth", "--model", "UD-Q2_K_XL"]))
        self.assertIsNone(M.qwen36_setup(["--family"]))
        module = M.qwen36_setup(["--yes", "--family", "qwen36"])
        self.assertEqual(module.FAMILY, "qwen36")
        with mock.patch.object(M, "qwen36_setup") as pick:
            pick.return_value.main.return_value = 7
            self.assertEqual(M.main(["--family", "qwen36", "--no-start"]), 7)
            args, kwargs = pick.return_value.main.call_args
            self.assertEqual(args[0], ["--family", "qwen36", "--no-start"])
            self.assertIs(kwargs["build_engine"], M.build_engine)
            self.assertIs(kwargs["start"], M.start)

    def test_the_shared_size_names_stay_flash_next_in_the_bare_name_tables(self):
        """UD-Q2_K_XL, UD-Q4_K_XL and UD-Q6_K_XL are Flash-Next sets where a table is keyed by the bare name."""
        for name in ("UD-Q2_K_XL", "UD-Q4_K_XL", "UD-Q6_K_XL"):
            self.assertNotIn("qwen36", S.MODELS[name].get("families", ()), name)
            self.assertEqual(M.MAC_MODELS[name].get("family"), "unsloth", name)

    def test_the_mac_size_is_not_offered_on_a_pc(self):
        """setup.py's family table is the family as the CUDA / HIP path runs it: a size added there is offered, and for little RAM recommended, on every PC."""
        self.assertEqual(list(S.OWN_PATH_FAMILIES["qwen36"]["models"]), ["UD-Q4_K_XL", "UD-Q6_K_XL", "Q8_0"])
        self.assertNotIn(Q.gguf_name("UD-Q2_K_XL"), S.OWN_PATH_FAMILIES["qwen36"]["sha256"])
        self.assertEqual(Q.DEFAULT_MODEL, "UD-Q2_K_XL")
        sizes = Q.sizes()
        self.assertEqual(list(sizes), ["UD-Q2_K_XL", "UD-Q4_K_XL", "UD-Q6_K_XL", "Q8_0"], "the Mac's own size first, then the family's")
        self.assertEqual([m for m, d in sizes.items() if d["mac"]], ["UD-Q2_K_XL"])

    def test_every_size_is_pinned_by_size_and_sha256(self):
        for model, d in Q.sizes().items():
            self.assertEqual(d["file"], f"Qwen3.6-35B-A3B-{model}.gguf")
            self.assertGreater(d["size"], 10 ** 10, model)
            self.assertRegex(d["sha256"], r"^[0-9a-f]{64}$", model)
        mac = Q.MAC_SIZES["UD-Q2_K_XL"]
        self.assertEqual(round(mac["size"] / 1e9, 1), mac["download_gb"])

    def route(self, *argv, platform="darwin", control=False):
        """Where setup.py's main() sends this command line: its lines up to the hand-over to the Mac setup, and nothing after them."""
        main = next(n for n in syntax_tree(ROOT / "setup.py").body if isinstance(n, ast.FunctionDef) and n.name == "main")
        last = max(i for i, n in enumerate(main.body) if isinstance(n, ast.If) and "mac_setup(" in ast.unparse(n))
        main.body = [n for n in main.body[:last + 1] if not isinstance(n, ast.Try)] + ast.parse("return 'goes on in setup.py'").body      # (the try blocks set up the process)
        names = {**vars(S), "sys": types.SimpleNamespace(platform=platform, argv=["setup.py", *argv]), "CONTROL": control, "mac_setup": lambda given: ("Mac setup", given)}
        exec(compile(ast.Module([ast.fix_missing_locations(main)], []), "setup.py", "exec"), names)
        return names["main"]()

    def test_setup_py_sends_every_qwen36_run_on_a_mac_to_the_mac_setup(self):
        """UD-Q2_K_XL and UD-Q4_K_XL are Inkling-2-Mini sizes too: with --model the run went on into the CUDA / HIP setup."""
        for argv in (["--setup", "--family", "qwen36"], *(["--setup", "--family", "qwen36", "--model", m] for m in Q.sizes()), ["--family=qwen36", "--model=UD-Q2_K_XL"]):
            with self.subTest(argv=argv):
                self.assertEqual(self.route(*argv), ("Mac setup", argv))
                self.assertEqual(self.route(*argv, control=True), "goes on in setup.py")
                self.assertEqual(self.route(*argv, platform="linux"), "goes on in setup.py")
        for argv in (["--family", "inkling-2-mini", "--model", "UD-Q4_K_XL"], ["--family", "hy4-flash"], ["--family", "nemochonk"]):
            self.assertEqual(self.route(*argv), "goes on in setup.py", argv)
        self.assertEqual(self.route("--model", "Q2_0"), ("Mac setup", ["--model", "Q2_0"]))


class NotFromTheApp(unittest.TestCase):
    """The app and `strata launch` cannot install Qwen3.6 on a Mac. The model list said it fits, and the installers named models and sizes that did not help."""

    HOW = "./setup.sh --setup --family qwen36"

    def setUp(self):
        sys.path.insert(0, str(ROOT / "tools"))
        self.addCleanup(sys.path.remove, str(ROOT / "tools"))
        import strata_mcp
        self.M = strata_mcp

    def row(self, *have, control=False):
        with mock.patch.object(self.M, "CONTROL", control):
            table = object.__new__(self.M.Strata)._mac_qwen36({"qwen36": S.OWN_PATH_FAMILIES["qwen36"]}, set(have), 24.0)
        return table and table["sizes"][0]

    def test_the_list_says_how_until_it_is_installed(self):
        self.assertIn(self.HOW, self.row()["about"])
        self.assertIsNone(self.row(control=True), "the app does not list what it cannot install")
        for name in ("qwen36-ud-q2_k_xl", "q36_q2"):
            for control in (False, True):
                row = self.row(name, control=control)
                self.assertEqual((row["installed"], row["id"], row["about"]), (True, name, Q.MAC_SIZES["UD-Q2_K_XL"]["about"]))

    def test_the_installers_say_how(self):
        from strata_control import mac_fit
        a, said = types.SimpleNamespace(family="qwen36", model="UD-Q2_K_XL", check=False, models_dir=None), io.StringIO()
        with mock.patch.object(mac_fit, "mac_info", return_value={"chip": "Apple M2", "ram_gb": 24, "macos": "15.0"}), mock.patch.object(mac_fit, "mac_problems", return_value=[]), \
                mock.patch.object(S, "data_folder_for", return_value=(ROOT, [])), mock.patch.object(S, "free_gb", return_value=100.0), contextlib.redirect_stdout(said), self.assertRaises(SystemExit):
            S.mac_control_setup(a)
        self.assertIn(self.HOW, said.getvalue())
        s = mock.Mock()
        s.tables.return_value = ({}, {"qwen36": S.OWN_PATH_FAMILIES["qwen36"]}, [], None)
        s.hardware.return_value = {"mac": True, "ram_gb": 24}
        for model in ("UD-Q2_K_XL", "UD-Q4_K_XL"):
            with self.assertRaisesRegex(self.M.ToolError, self.HOW):
                self.M.Tools(s).install_plan("qwen36", model, None, None, None, None, None, None, None, None, None)


class Files(unittest.TestCase):
    def test_the_model_file_is_found_where_earlier_setups_put_it(self):
        name = Q.gguf_name("UD-Q2_K_XL")
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            models, data, other = tmp / "models", tmp / "data", tmp / "other"
            tag = "qwen36-UD-Q2_K_XL"
            self.assertIsNone(Q.find_gguf(name, None, models, tag, [data]))
            (data / "models" / "qwen36").mkdir(parents=True)
            (data / "models" / "qwen36" / name).write_bytes(b"GGUF")
            self.assertEqual(Q.find_gguf(name, None, models, tag, [data]), data / "models" / "qwen36" / name)
            (models / tag).mkdir(parents=True)
            (models / tag / name).write_bytes(b"GGUF")
            self.assertEqual(Q.find_gguf(name, None, models, tag, [data]), models / tag / name, "the models folder first")
            other.mkdir()
            (other / name).write_bytes(b"GGUF")
            self.assertEqual(Q.find_gguf(name, str(other), models, tag, [data]), other / name, "--gguf-dir before everything")


class Config(unittest.TestCase):
    def test_the_run_config_is_a_qwen36_config_and_not_a_flash_next_one(self):
        cfg = Q.run_config(Path("/e/strata"), Path("/m/q.gguf"), Path("/p/tokenizer"), "UD-Q2_K_XL", 32768, 8095, Path("/d/x.log"))
        self.assertEqual(cfg["arch"], "qwen35moe")
        self.assertTrue(S.own_path_config(cfg), "setup reads --mtp as a draft count for this config")
        self.assertEqual(cfg["model_name"], "qwen3.6-35b-a3b-ud-q2_k_xl")
        self.assertEqual(cfg["backend"], "metal")
        args = cfg["args"]
        self.assertEqual(args[:4], ["--native", str(Path("/m/q.gguf")), "--max-context", "32768"])
        self.assertEqual(args[args.index("--mtp") + 1], str(S.OWN_PATH_FAMILIES["qwen36"]["mtp"]))
        self.assertEqual(args[args.index("--draft-vocab") + 1], "8192")
        self.assertNotIn("--pack", args)
        self.assertNotIn("--ple-gguf", args)
        for knob in ("STRATA_Q36M_PREFILL", "STRATA_Q36M_ATTN_GQA", "STRATA_Q36M_GDN_WY", "STRATA_Q36M_DENSE_MMA"):
            self.assertEqual(cfg["env"][knob], "1", knob)
        other = Q.run_config(Path("/e/strata"), Path("/m/q.gguf"), Path("/p/tokenizer"), "UD-Q2_K_XL", 4096, 8080, Path("/d/x.log"))
        other["env"]["X"] = "1"
        self.assertNotIn("X", Q.ENGINE_ENV, "each config gets its own copy of the environment")

    def test_setup_reads_the_choices_back_from_the_config_it_wrote(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "strata-qwen36-ud-q2_k_xl.json"
            S.write_config(path, Q.run_config(Path("/e/strata"), Path("/m/q.gguf"), Path("/p/tokenizer"), "UD-Q2_K_XL", 32768, 8095,
                                              Path("/d/x.log")))
            choices = S.choices_from_config(path)
            # (the size is not one of setup.py's own for this family, so it reads back as None: on a Mac the Qwen3.6 flow takes its default)
            self.assertEqual((choices["family"], choices["model"], choices["context"]), ("qwen36", None, 32768))


class SetupAgain(unittest.TestCase):
    """Step 7 keeps what the person put in the run config (setup.py write_fork_config). An earlier Strata had it at the clone's root."""

    NAME = "strata-qwen36-ud-q2_k_xl.json"
    ADDED = {"mcp_servers": {"tickets": {"url": "http://127.0.0.1/mcp", "headers": {"Authorization": "Bearer x"}}}, "api_key": "mine", "sampling": {"temperature": 0.3}}

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for name in ("engine", "terminal"):
            (self.root / name).mkdir()

    def save(self, ctx, port=None, **asked):
        cfg = Q.run_config(Path("/e/strata"), Path("/m/q.gguf"), Path("/p/tokenizer"), "UD-Q2_K_XL", ctx, port or 8080, Path("/d/x.log"))
        a, said = types.SimpleNamespace(**{"host": None, "api_key": None, "port": port, **asked}), io.StringIO()
        with mock.patch.object(Q, "ROOT", self.root / "engine"), mock.patch.object(S, "home", return_value=self.root / "terminal"), contextlib.redirect_stdout(said):
            path = Q.save_config(a, self.NAME, cfg)
        self.assertEqual(path, self.root / "terminal" / self.NAME, "where the Terminal, the app and upstream's setup look (S.home())")
        self.assertEqual(json.loads(path.read_text(encoding="utf-8")), cfg, "main() reads the port and open_browser from the dict it passed")
        return cfg, said.getvalue()

    def test_a_config_from_before_the_merge_gives_what_the_person_added(self):
        old = {"args": ["--native", "/old/q.gguf", "--ctx", "65536", "--mtp", "2"], "port": 8095, "exe": "/old/strata", "env": {"STRATA_METAL_STREAM": "0", "MINE": "1"}, **self.ADDED}
        for place in (self.root, self.root / "engine", self.root / "terminal" / "engine"):      # engine/: where this setup wrote it before 2026-12-23
            with self.subTest(place=place.name):
                place.mkdir(exist_ok=True)
                (place / self.NAME).write_text(json.dumps(old), encoding="utf-8")
                (self.root / "terminal" / self.NAME).unlink(missing_ok=True)
                cfg, said = self.save(32768)
                self.assertEqual({k: cfg.get(k) for k in self.ADDED}, self.ADDED)
                self.assertEqual((cfg["port"], cfg["arch"], cfg["exe"]), (8095, "qwen35moe", str(Path("/e/strata"))))
                self.assertNotIn("--ctx", cfg["args"])
                self.assertEqual(cfg["args"][cfg["args"].index("--max-context") + 1], "32768")
                self.assertEqual(cfg["env"], {**Q.ENGINE_ENV, "MINE": "1"})
                self.assertEqual(json.loads((place / self.NAME).read_text(encoding="utf-8")), old, "the old file is left as it is")
                self.assertIn("mcp_servers", said)
                self.assertNotIn("Bearer", said)
                (place / self.NAME).unlink()

    def test_the_context_of_this_run_wins_over_a_hand_edit(self):
        cfg, _ = self.save(32768)
        for flag in ("--max-context", "--ctx"):                      # the engine takes both names, and the last one counts
            with self.subTest(flag=flag):
                edited = {**cfg, **self.ADDED, "args": [*cfg["args"], "--prompt-cache-spread", flag, "65536"], "user_args": [flag, "65536"]}
                (self.root / "terminal" / self.NAME).write_text(json.dumps(edited), encoding="utf-8")
                new, _ = self.save(16384, port=8081, api_key="new")
                self.assertNotIn("65536", new["args"])
                self.assertEqual(new["args"][new["args"].index("--max-context") + 1], "16384")
                self.assertEqual(new["user_args"], ["--prompt-cache-spread"])
                self.assertEqual((new["port"], new["mcp_servers"]), (8081, self.ADDED["mcp_servers"]))
                self.assertEqual(json.loads((self.root / "terminal" / (self.NAME + ".bak")).read_text(encoding="utf-8")), edited)

    def test_the_model_file_is_the_one_this_run_found(self):
        """With another --native in the file the start stops at a missing file and says to run setup again: that has to repair it."""
        cfg, _ = self.save(32768)
        edited = [*cfg["args"]]
        edited[edited.index("--native") + 1] = "/gone/q.gguf"
        for changes in ({"args": edited}, {"user_args": ["--native", "/gone/q.gguf"]}):
            with self.subTest(changes=changes):
                (self.root / "terminal" / self.NAME).write_text(json.dumps({**cfg, **changes}), encoding="utf-8")
                new, _ = self.save(32768)
                self.assertEqual((new["args"][new["args"].index("--native") + 1], new["args"].count("--native")), (str(Path("/m/q.gguf")), 1))
                self.assertNotIn("--native", new.get("user_args", []))

    @unittest.skipIf(os.name == "nt", "the mode bits do not decide who reads a file on Windows")
    def test_a_private_file_at_the_clones_root_stays_private(self):
        """No key that holds_secret knows is in it: the mode is all that says the file is private."""
        self.addCleanup(os.umask, os.umask(0o022))
        old = self.root / self.NAME
        old.write_text(json.dumps({"args": [], "mcp_servers": {"x": {"command": "x", "args": ["t"]}}}), encoding="utf-8")
        old.chmod(0o600)
        cfg, _ = self.save(32768)
        self.assertEqual(cfg["mcp_servers"], {"x": {"command": "x", "args": ["t"]}})
        self.assertEqual({p.name: oct(p.stat().st_mode & 0o777) for p in (self.root / "terminal").iterdir()}, {self.NAME: "0o600", self.NAME + ".bak": "0o600"})

    def write(self, place, data, age, name=NAME):
        """An earlier file, `age` seconds old."""
        path = self.root / place / name
        path.write_text(json.dumps(data), encoding="utf-8")
        os.utime(path, (time.time() - age,) * 2)
        return path

    def test_the_rest_of_strata_finds_the_config(self):
        """In engine/ the model was not installed for the app, for strata launch and for setup's own list."""
        self.save(32768)
        with mock.patch.object(S, "home", return_value=self.root / "terminal"):
            self.assertEqual(S.installed_configs(), [self.root / "terminal" / self.NAME])
            self.assertEqual(M.mac_configs(), [self.root / "terminal" / self.NAME])
        self.assertEqual(list((self.root / "engine").iterdir()), [])

    def test_the_newest_earlier_config_is_taken_over_and_no_file_is_lost(self):
        """terminal/ can hold one too: setup.py moved the root's there, and this setup then wrote its own to engine/."""
        older, newer = {"args": [], "api_key": "older", "MINE": 1}, {"args": [], "api_key": "newer"}
        moved, left = self.write("terminal", older, 200), self.write("engine", newer, 100)
        cfg, said = self.save(32768)
        self.assertEqual((cfg["api_key"], cfg.get("MINE")), ("newer", None))
        self.assertEqual(json.loads(left.read_text(encoding="utf-8")), newer)
        self.assertEqual(json.loads(moved.with_name(self.NAME + ".earlier").read_text(encoding="utf-8")), older)
        self.assertIn(str(left), said)
        moved.write_text(json.dumps({**cfg, "api_key": "edited"}), encoding="utf-8")      # from now on terminal/ has the newest
        cfg, said = self.save(16384)
        self.assertEqual(cfg["api_key"], "edited")
        self.assertNotIn("taking over", said)

    def test_a_cut_off_file_does_not_win_over_a_good_one(self):
        """A write that did not finish is the newest file: the key and the MCP servers of the good one were lost."""
        self.write("terminal", {"args": [], **self.ADDED}, 200)
        cut = self.write("engine", {}, 100)
        cut.write_text('{"args": [', encoding="utf-8")
        cfg, said = self.save(32768)
        self.assertEqual({k: cfg.get(k) for k in self.ADDED}, self.ADDED)
        self.assertIn(f"skipped the earlier config {cut}", said)
        self.assertNotIn("taking over", said)
        self.assertEqual(cut.read_text(encoding="utf-8"), '{"args": [')

    def test_the_chat_settings_beside_the_config_come_along(self):
        """The server keeps them next to the config it was started with (serve/server.py shared_path)."""
        chat = self.NAME.replace(".json", ".shared-settings.json")
        self.write("engine", {"args": []}, 100)
        left = self.write("engine", {"system": "Be brief."}, 100, chat)
        left.chmod(0o600)
        self.save(32768)
        taken = self.root / "terminal" / chat
        self.assertEqual(json.loads(taken.read_text(encoding="utf-8")), {"system": "Be brief."})
        self.assertTrue(left.is_file())
        if os.name != "nt":
            self.assertEqual(taken.stat().st_mode & 0o777, 0o600)
        taken.write_text(json.dumps({"system": "Now this."}), encoding="utf-8")
        self.save(32768)
        self.assertEqual(json.loads(taken.read_text(encoding="utf-8")), {"system": "Now this."})


def syntax_tree(path):
    return ast.parse(path.read_text(encoding="utf-8"), str(path))


def top_level_names(tree):
    """The names a module binds at its top level, also inside an if / try / with / for there."""
    names, todo = set(), list(tree.body)
    while todo:
        node = todo.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update((a.asname or a.name).split(".")[0] for a in node.names)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names.add(node.id)
        elif not isinstance(node, (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            todo.extend(ast.iter_child_nodes(node))
    return names


class NamesFromSetup(unittest.TestCase):
    """Upstream owns setup.py and removes names from it (gguf_py_env went in v0.2.24, and step 6 here still called it). Read from the source; nothing runs."""

    def test_every_setup_name_the_mac_scripts_use_is_in_setup_py(self):
        have = top_level_names(syntax_tree(ROOT / "setup.py"))
        for name in ("setup_mac_q36.py", "setup_mac.py"):
            with self.subTest(script=name):
                used = {n.attr for n in ast.walk(syntax_tree(ROOT.parent / "engine" / "metal" / name))
                        if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "S"}      # both say `import setup as S`
                self.assertIn("run", used)
                self.assertEqual(sorted(used - have), [])


if __name__ == "__main__":
    unittest.main()
