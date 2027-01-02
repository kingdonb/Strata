"""kingdonb fork: the Wolf release train's tooling (tools/fork/fork_release.py --train, tools/fork/trains/wolf.json) and its workflow
(.github/workflows/fork-wolf-release.yml).

The tree's own tests never see baked code, and nobody can run the workflow before it is merged. So this file bakes a small scratch copy of the
real files a bake touches and checks every rewrite; carries, signs and audits a feed with throwaway keys; reads the workflow as data; and runs
the publish job's own step texts against a stand-in for gh (a model of GitHub's releases, not GitHub). What
it pins: a Wolf build reads the rolling release (never releases/latest), trusts upstream's key and the Wolf key (never the mbp.rtx key),
follows the feed channel "wolf", carries only the engines of the train's shapes, and is not published before the audit passes. And the bake
without --train still does exactly what it did before trains existed.

Every bake here uses the real policy module (terminal/strata_control/train_policy.py): its table of hook places is read when the tests run,
so a place added to the table is baked and checked here without a change to this file."""
from __future__ import annotations

import ast
import base64
import contextlib
import functools
import hashlib
import io
import json
import re
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(REPO / "tools" / "packaging"))
sys.path.insert(0, str(REPO / "tools" / "fork"))

import feed_tool  # noqa: E402
import fork_release as fr  # noqa: E402
from strata_control import feed as feedmod, signing, train_policy  # noqa: E402

UPSTREAM_KEY = "5d1bc23abbeffd0d"
MBP_RTX_KEY = "e52bcd0bc55781a9"
ROLLING = "https://github.com/kingdonb/Strata/releases/download/wolf"
#: the page of that release: where a Wolf Terminal sends a person for another package
ROLLING_PAGE = "https://github.com/kingdonb/Strata/releases/tag/wolf"
PAGE_FILE = "terminal/strata_control/engine_component.py"
WORKFLOW = REPO / ".github" / "workflows" / "fork-wolf-release.yml"
GUIDE = "docs/TERMINAL_LAUNCH.md"
CLI = "terminal/strata_cli/cli.py"
#: the one line of the launch guide that names a model the train leaves out and stays: it is the name of a client app, not of a model to run
CLIENT_APP = "the DeepSeek Harness"
#: sizes and builds of left-out models that upstream's launch guide uses in examples; the policy's "not_named" list has makers' names only
OTHER_SIZES = ("IQ3_XXS", "IQ3_S", "Q2_0", "Gyro-S", "Gyro-M")
MAIN_GUARD = 'if __name__ == "__main__":'

#: the real files a bake reads or writes, copied into a scratch tree with their paths (a few more ride along so that the owner/repository
#: replace has something to do in each baked folder). make_tree adds the policy module, every file its table of hook places names, and
#: terminal/data whole.
COPIED = ("terminal/strata.py", "terminal/setup.py", "terminal/tools/strata_mcp.py", GUIDE, "docs/MANAGEMENT_PROTOCOL.md",
          "tools/packaging/install.sh", "tools/packaging/install.ps1",
          "terminal/strata_cli/__init__.py", "terminal/strata_cli/update_cmd.py", CLI,
          "terminal/strata_control/__init__.py", "terminal/strata_control/update_keys.json", "terminal/strata_control/updater.py", "terminal/strata_control/feed_models.py",
          "terminal/strata_control/drafting_fetch.py", "terminal/strata_control/driver_floor.py", "terminal/strata_control/engine_component.py",
          # the four family modules and Inkling's fit module: the bake's size comparison reads their build tables in a child of its own
          "terminal/strata_control/inkling_family.py", "terminal/strata_control/inkling_fit.py", "terminal/strata_control/nemochonk_family.py",
          "terminal/strata_control/glimmer_family.py", "terminal/strata_control/cascade3_family.py",
          "terminal/serve/web/index.html",
          "terminal/strata_cli/launch/runner.py")      # upstream v0.2.48: a fifth place that names the feed channel (missing_hip_shape_note)
#: what a desktop leaves in a folder: never part of a checkout made for a build
JUNK = (".DS_Store", "Thumbs.db", "__pycache__")


def hook_files() -> tuple:
    """The files the policy module's table names, read now: the table grows without a change here."""
    return tuple(str(site["file"]) for site in train_policy.HOOK_SITES)


def data_files(root: Path) -> list[str]:
    """Every file of terminal/data under `root`, as paths from the top."""
    return sorted(p.relative_to(root).as_posix() for p in (root / fr.DATA_DIR).rglob("*") if p.is_file() and not set(p.parts) & set(JUNK))


def make_tree(parent: Path, train: dict, name: str = "tree") -> Path:
    """A scratch checkout: the handful of real files above, the real policy module, the files it hooks and terminal/data."""
    tree = parent / name
    for rel in dict.fromkeys(COPIED + (fr.POLICY_MODULE,) + hook_files()):
        (tree / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO / rel, tree / rel)
    shutil.copytree(REPO / fr.DATA_DIR, tree / fr.DATA_DIR, ignore=shutil.ignore_patterns(*JUNK))
    return tree


def snapshot(tree: Path) -> dict:
    return {p.relative_to(tree).as_posix(): p.read_bytes() for p in sorted(tree.rglob("*")) if p.is_file()}


def lines_of(data: bytes) -> list[str]:
    return [one.rstrip("\r\n") for one in data.decode("utf-8").splitlines(keepends=True)]


def append(path: Path, text: str) -> None:
    """Add lines to a file of a scratch tree, in the file's own line endings (a Windows checkout has CRLF)."""
    raw = path.read_bytes()
    path.write_bytes(raw + text.encode("utf-8").replace(b"\n", b"\r\n" if b"\r\n" in raw else b"\n"))


def write_public(path: Path, key: dict) -> Path:
    path.write_text(json.dumps({"keys": [signing.public_part(key)]}, indent=1) + "\n", encoding="utf-8")
    return path


def trusted_of(key: dict) -> dict:
    return {key["key_id"]: base64.b64decode(key["public"])}


def run_main(*argv: str) -> tuple[int, str]:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = fr.main([str(a) for a in argv])
    return code, out.getvalue()


def todays_bake(tree: Path) -> list[str]:
    """What `bake TREE` did before trains existed, written out again from the 0.2.35 fork release's tool: the owner/repository replace over the
    same files (and, since the fork's 0.2.41, the package's install page), then the mbp.rtx key beside upstream's. The bake without --train must
    give exactly this."""
    files = [tree / n for n in ("terminal/strata.py", "tools/packaging/install.sh", "tools/packaging/install.ps1", GUIDE) if (tree / n).is_file()]
    for folder in ("terminal/strata_cli", "terminal/strata_control", "terminal/serve"):
        for p in sorted((tree / folder).rglob("*")):
            if p.is_file() and p.suffix in {".py", ".html", ".js", ".mjs", ".sh", ".ps1", ".md", ".txt"} and "fixtures" not in p.parts \
                    and not p.name.startswith("test_") and not p.name.endswith("_test.py"):
                files.append(p)
    changed = []
    for p in files:
        raw = p.read_bytes()
        new = raw.replace(b"Niko1221/Strata", b"kingdonb/Strata")
        if new != raw:
            p.write_bytes(new)
            changed.append(str(p.relative_to(tree)))
    keys_path = tree / "terminal" / "strata_control" / "update_keys.json"
    keys = json.loads(keys_path.read_text(encoding="utf-8-sig"))
    keys["keys"].append(json.loads((REPO / "tools" / "packaging" / "fork" / "feed-key.pub.json").read_text(encoding="utf-8"))["keys"][0])
    keys_path.write_text(json.dumps(keys, indent=2) + "\n", encoding="utf-8")
    changed.append("terminal/strata_control/update_keys.json")
    return changed


@functools.lru_cache(maxsize=None)
def packaged_tools() -> frozenset:
    """The tools/ modules a Control package carries, by package_terminal.py's own tables and its own reading of the imports. Nothing is built."""
    import package_terminal as pt
    named = set(pt.INSTALLER_TOOLS) | set(pt.INSTALLER_SCRIPTS) | set(pt.setup_tool_imports(pt.ROOT))
    return frozenset(pt.local_imports(pt.ROOT, tuple(sorted(named)))) | {Path(name).stem for name in pt.TOOLS_SUBSET}


def packaged(rel: str) -> bool:
    """Is this file of the repository in a Control package (tools/packaging/package_terminal.py: PAYLOAD, the installer's files, its data)?"""
    import package_terminal as pt
    if rel.startswith("docs/"):
        return rel in pt.PAYLOAD
    if not rel.startswith("terminal/"):
        return False
    path = rel[len("terminal/"):]
    parts = path.split("/")
    for item in pt.PAYLOAD:
        if path == item:
            return True
        if path.startswith(item + "/"):                                              # a folder of the payload, minus what its copy leaves out
            return not any(parts[i] in pt.ignore(str(Path(pt.ROOT, *parts[:i])), [parts[i]]) for i in range(1, len(parts)))
    if path in pt.INSTALLER_FILES or path.startswith(pt.INSTALLER_DATA + "/"):
        return True
    return len(parts) == 2 and parts[0] == "tools" and path.endswith(".py") and parts[1][:-3] in packaged_tools()


# ------------------------------------------------------------------------------------------ an upstream-like feed, signed with a throwaway key

SHAPES = {"inkling2": "strata-inkling", "nemochonk": "strata-nemochonk", "glimmer": "strata-glimmer", "hy4": "strata-hy4", "ling32": "strata-ling32", "q4_lite": "strata-q4-lite"}
SYSTEMS = (("linux-x86_64", "cuda", "cuda13"), ("macos-arm64", "metal", ""), ("windows-x86_64", "cuda", "cuda13"))
OLD_RELEASE = "https://github.com/Niko1221/Strata/releases/download/v9.9.8/"
NEW_RELEASE = "https://github.com/Niko1221/Strata/releases/download/v9.9.9/"


def engine_entry(shape: str, platform: str, backend: str, variant: str, version: str, url: str) -> dict:
    entry = {"version": version, "platform": platform, "backend": backend, "variant": variant, "archs": ["apple-gpu" if backend == "metal" else "sm_86"],
             "min_driver": {}, "min_runtime": None, "build_id": f"stub-{version}", "format": "tar.gz", "url": url, "size": 1000,
             "sha256": hashlib.sha256(url.encode()).hexdigest(), "manifest_sha256": hashlib.sha256((url + " manifest").encode()).hexdigest(),
             "installed_bytes": 2000, "notes": ""}
    if shape:
        entry["shape"] = shape
    return entry


# the fork's own engines, as (shape, program, platform, backend, variant, version): Cascade-3, which only the fork builds, and its build of Glimmer
# for one card, one version part above the engine source (the tests that use it say the source is at 0.9.9, the scratch upstream's number)
OWN_CASCADE3 = ("cascade3", "strata-cascade3", "linux-x86_64", "cuda", "cuda13", "0.9.9")
OWN_GLIMMER = ("glimmer", "strata-glimmer", "linux-x86_64", "cuda", "cuda13", "0.9.9.1")


def source_at(version: str):
    """The engine source of this tree is at `version`, as far as the release tool can tell."""
    return mock.patch.object(fr, "engine_source_version", lambda tree: version)


def upstream_document(without_shape: str = "") -> dict:
    """A feed like upstream's: the main engine, two Qwen drafters, the frozen DeepSeek member, Control, and all six shapes on three systems.
    As in upstream's own feed, some addresses are relative (this release's files) and some absolute (an earlier release's)."""
    shapes = []
    for shape, program in SHAPES.items():
        if shape == without_shape:
            continue
        for platform, backend, variant in SYSTEMS:
            name = f"{program}-0.9.9-{platform}-{backend}{'-' + variant if variant else ''}.tar.gz"
            shapes.append(engine_entry(shape, platform, backend, variant, "0.9.9", name if shape in ("nemochonk", "q4_lite", "glimmer") else OLD_RELEASE + name))
    engines = [engine_entry("", platform, backend, variant, "0.9.8", f"{OLD_RELEASE}strata-engine-0.9.8-{platform}-{backend}.tar.gz") for platform, backend, variant in SYSTEMS]
    drafters = [{"name": f"qwen3.8-flash-next-dflash2.{n}.bin", "version": "1", "url": f"qwen3.8-flash-next-dflash2.{n}.bin", "size": 10,
                 "sha256": hashlib.sha256(str(n).encode()).hexdigest(), "backends": ["cuda"]} for n in (1, 2)]
    control = {"version": "0.9.9", "packages": [{"platform": p, "format": "tar.gz", "url": f"strata-control-0.9.9-{p}.tar.gz", "size": 5, "installed_bytes": 9,
                                                 "sha256": hashlib.sha256(p.encode()).hexdigest(), "entry": "strata.py"} for p in ("linux-x86_64", "macos-arm64")]}
    return {"schema_version": 1, "feed": "strata-updates", "channel": "stable", "sequence": 160, "generated_at": "2026-12-01T00:00:00Z", "expires_at": None,
            "engine": {"packages": engines}, "drafters": {"packages": drafters}, "shape_engines": {"packages": shapes}, "control": control,
            "dsv41": {"packages": [engine_entry("", "linux-x86_64", "cuda", "cuda13", "0.1.50", "https://github.com/Niko1221/Strata/releases/download/v0.2.13/strata-dsv41.tar.gz")]}}


def write_signed(folder: Path, document: dict, key: dict) -> tuple[Path, Path]:
    folder.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(document, indent=1, sort_keys=True) + "\n").encode("utf-8")
    (folder / "strata-feed.json").write_bytes(payload)
    (folder / "strata-feed.json.sig").write_text(json.dumps(signing.sign_bytes(key, payload)) + "\n", encoding="utf-8")
    return folder / "strata-feed.json", folder / "strata-feed.json.sig"


class Scratch(unittest.TestCase):
    """A temp folder per class, the real train file, a throwaway "Wolf" key and a throwaway "upstream" key."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="strata-wolf-test-"))
        cls.addClassCleanup(shutil.rmtree, cls.tmp, True)
        cls.train = fr.load_train("wolf")
        cls.key = signing.generate_key()
        cls.pub = write_public(cls.tmp / "wolf.pub.json", cls.key)
        cls.upstream_key = signing.generate_key()
        cls.up_feed, cls.up_sig = write_signed(cls.tmp / "up", upstream_document(), cls.upstream_key)

    def folder(self, name: str = "") -> Path:
        path = Path(tempfile.mkdtemp(prefix=(name or "case") + "-", dir=self.tmp))
        return path

    def bake(self, tree: Path, **kw) -> list[str]:
        return fr.bake(tree, force=True, train=kw.pop("train", self.train), pub=kw.pop("pub", self.pub), **kw)

    def with_package(self, **changes) -> dict:
        """The train with other package rules (what load_train would hand over for another train file)."""
        return {**self.train, "package": {**self.train["package"], **changes}}


# ---------------------------------------------------------------------------------------------- the train file

class TrainFile(Scratch):
    def test_the_wolf_train_is_what_the_owner_settled(self):
        t = self.train
        self.assertEqual((t["train"], t["tag_suffix"], t["channel"], t["sequence_offset"]), ("wolf", "wolf", "wolf", 500))
        self.assertEqual(t["release"], {"repository": "kingdonb/Strata", "rolling_tag": "wolf"})
        self.assertEqual(t["rolling_url"], ROLLING)
        self.assertEqual(t["public_key"], "tools/packaging/fork/wolf-feed-key.pub.json")
        self.assertEqual(t["feed"]["shapes"], ["inkling2", "nemochonk", "cascade3", "glimmer"])
        self.assertEqual(t["feed"]["fork_shapes"], ["cascade3"])                    # the fork's own engine, which upstream does not have
        self.assertEqual(t["feed"]["fork_builds"], [{"shape": "glimmer", "platform": "linux-x86_64", "backend": "cuda", "variant": "cuda13"}])   # ... and its one build of an engine upstream has
        self.assertEqual((t["feed"]["main_engine"], t["feed"]["drafters"], t["feed"]["mac_engines"]), (False, False, True))
        self.assertEqual(t["max_n"], 499)
        self.assertEqual(fr.train_names(), ["wolf"])                                # wolf.policy.json is the train's second file, not a train

    def test_the_policy_names_the_same_shapes_as_the_feed(self):
        raw, policy = fr.load_policy(self.train)
        self.assertEqual(raw, (REPO / self.train["policy"]).read_bytes())
        self.assertEqual({f["shape"] for f in policy["families"]}, set(self.train["feed"]["shapes"]))
        self.assertEqual({f["title"]: f["maker"] for f in policy["families"]},
                         {"Inkling-2-Mini": "Thinking Machines", "NemoChonk-Nano-95B-A7B": "Mistral AI", "Nemotron-Labs-Cascade-3-30B-A3B": "NVIDIA",
                          "Meta Muse-Glimmer 1.5 30B": "Meta Superintelligence Labs"})
        with self.assertRaises(SystemExit) as stop:                                  # a feed with engines for one shape and a Terminal that offers two
            fr.load_policy({**self.train, "feed": {**self.train["feed"], "shapes": ["inkling2"]}})
        self.assertIn("the two files must agree", str(stop.exception))
        with self.assertRaises(SystemExit) as stop:
            fr.load_policy({**self.train, "train": "fox"})
        self.assertIn("is not the fox train's policy", str(stop.exception))

    def test_a_train_file_that_is_wrong_says_what_is_wrong(self):
        folder = self.folder("trains")
        good = json.loads((fr.TRAINS / "wolf.json").read_text(encoding="utf-8"))
        cases = {"stable": ("channel", "stable"), "offset": ("sequence_offset", 1000), "suffix": ("tag_suffix", "mbp"), "name": ("train", "fox")}
        for name, (key, value) in cases.items():
            (folder / f"{name}.json").write_text(json.dumps({**good, "train": name, key: value}), encoding="utf-8")
            with self.subTest(case=name), self.assertRaises(SystemExit) as stop:
                fr.load_train(name, folder)
            self.assertIn(key, str(stop.exception))
        for name, feed in (("latest", {"release": {"repository": "kingdonb/Strata", "rolling_tag": "latest"}}),
                           ("engine", {"feed": {**good["feed"], "main_engine": True}}), ("drafter", {"feed": {**good["feed"], "drafters": True}})):
            (folder / f"{name}.json").write_text(json.dumps({**good, "train": name, **feed}), encoding="utf-8")
            with self.subTest(case=name), self.assertRaises(SystemExit):
                fr.load_train(name, folder)
        row = good["feed"]["fork_builds"][0]
        for name, feed, words in (("ownshape", {"fork_shapes": ["hy4"]}, "feed.fork_shapes"), ("ownlist", {"fork_builds": "glimmer"}, "feed.fork_builds"),
                                  ("ownrow", {"fork_builds": [{"shape": "glimmer", "platform": "linux-x86_64"}]}, "feed.fork_builds"),
                                  ("ownother", {"fork_builds": [{**row, "shape": "hy4"}]}, "feed.fork_builds"),
                                  ("owntwice", {"fork_builds": [{**row, "shape": "cascade3"}]}, "feed.fork_builds")):   # a shape is the fork's alone, or upstream's with a build of the fork's
            (folder / f"{name}.json").write_text(json.dumps({**good, "train": name, "feed": {**good["feed"], **feed}}), encoding="utf-8")
            with self.subTest(case=name), self.assertRaises(SystemExit) as stop:
                fr.load_train(name, folder)
            self.assertIn(words, str(stop.exception))
        (folder / "plain.json").write_text(json.dumps({**good, "train": "plain", "feed": {k: v for k, v in good["feed"].items() if not k.startswith("fork_")}}), encoding="utf-8")
        self.assertEqual(fr.load_train("plain", folder)["feed"].get("fork_builds"), None)          # a train that builds no engine itself names neither
        with self.assertRaises(SystemExit) as stop:
            fr.load_train("nosuch", folder)
        self.assertIn("there is no release train", str(stop.exception))
        with self.assertRaises(SystemExit):
            fr.load_train("../wolf")

    def test_a_train_file_with_wrong_package_rules_says_what_is_wrong(self):
        folder = self.folder("trains")
        good = json.loads((fr.TRAINS / "wolf.json").read_text(encoding="utf-8"))
        package = good["package"]
        guide_rows = package["replace"][GUIDE]
        cases = {
            "nokeep": ({k: v for k, v in package.items() if k != "keep"}, '"package.keep" must list'),
            "keepout": ({**package, "keep": package["keep"] + ["terminal/strata.py"]}, '"package.keep" must list'),
            "keeptwice": ({**package, "keep": package["keep"] + package["keep"][:1]}, '"package.keep" must list'),
            "keepandremove": ({**package, "keep": package["keep"] + ["terminal/data/draft_vocab.bin"]}, "one ruling per file"),
            "keepinremoved": ({**package, "keep": package["keep"] + ["terminal/data/experimental-speed-projection/README.md"]}, "one ruling per file"),
            "keepandsources": ({**package, "keep": package["keep"] + ["terminal/data/hy4-sources.json"]}, "one ruling per file"),
            "sourcesempty": ({**package, "sources": {"terminal/data/hy4-sources.json": {}}}, 'needs "set" (values to write), "keep_hosts"'),
            "sourcesother": ({**package, "sources": {"terminal/data/hy4-sources.json": {"set": {"sources": []}, "drop": ["x"]}}}, 'needs "set" (values to write), "keep_hosts"'),
            "sourcesnoset": ({**package, "sources": {"terminal/data/hy4-sources.json": {"set": {}, "keep_hosts": ["huggingface.co"]}}}, 'needs "set" (values to write), "keep_hosts"'),
            "sourcesnohost": ({**package, "sources": {"terminal/data/hy4-sources.json": {"set": {"sources": []}, "keep_hosts": []}}}, 'needs "set" (values to write), "keep_hosts"'),
            "replacelist": ({**package, "replace": [GUIDE]}, '"package.replace" must be an object'),
            "replaceout": ({**package, "replace": {"../x.md": guide_rows}}, "is not a path inside the repository"),
            "replacerow": ({**package, "replace": {GUIDE: [["only the old text"]]}}, "needs a list of"),
            "replacesame": ({**package, "replace": {GUIDE: [["a", "a"]]}}, "needs a list of"),
            "replacelines": ({**package, "replace": {GUIDE: [["two\nlines", "one"]]}}, "needs a list of"),
            "replaceempty": ({**package, "replace": {GUIDE: []}}, "needs a list of"),
        }
        for name, (changed, words) in cases.items():
            (folder / f"{name}.json").write_text(json.dumps({**good, "train": name, "package": changed}), encoding="utf-8")
            with self.subTest(case=name), self.assertRaises(SystemExit) as stop:
                fr.load_train(name, folder)
            self.assertIn(words, str(stop.exception))
        (folder / "noreplace.json").write_text(json.dumps({**good, "train": "noreplace", "package": {k: v for k, v in package.items() if k != "replace"}}), encoding="utf-8")
        self.assertNotIn("replace", fr.load_train("noreplace", folder)["package"])   # a train may have no text to rewrite; it must still rule on the data
        both = {"set": {"released": True}, "keep_hosts": ["huggingface.co"]}           # one rule may write values and choose hosts
        (folder / "both.json").write_text(json.dumps({**good, "train": "both", "package": {**package, "sources": {**package["sources"], "terminal/data/qwen4-sources.json": both}}}), encoding="utf-8")
        self.assertEqual(fr.load_train("both", folder)["package"]["sources"]["terminal/data/qwen4-sources.json"], both)

    def test_every_file_of_terminal_data_has_one_ruling(self):
        package = self.train["package"]
        ruled = {rel: fr.data_ruling(self.train, rel) for rel in data_files(REPO)}
        self.assertEqual([rel for rel, ruling in ruled.items() if ruling is None], [])   # a new file of upstream's: rule on it in wolf.json (keep_note)
        self.assertEqual(sorted(rel for rel, ruling in ruled.items() if ruling == "keep"), sorted(package["keep"]))
        self.assertEqual(sorted(rel for rel, ruling in ruled.items() if ruling == "sources"), sorted(package["sources"]))
        for rel in package["remove"]:
            self.assertTrue((REPO / rel).exists(), rel)
        self.assertIsNone(fr.data_ruling(self.train, "terminal/data/draft_vocab.bin.new"))          # a name that only starts like a ruled one
        self.assertIsNone(fr.data_ruling(self.train, "terminal/data/quant_quality/v2/agent.txt"))   # a folder is not a ruling: every file is named
        self.assertEqual(fr.data_ruling(self.train, "terminal/data/experimental-speed-projection/README.md"), "remove")

    def test_the_text_the_train_rewrites_is_in_the_tree_once_and_names_sizes_the_family_has(self):
        from strata_control import inkling_fit
        _, policy = fr.load_policy(self.train)
        families = {f["id"] for f in policy["families"]}
        sizes = {name.lower() for name in inkling_fit.build_names()}
        for rel, rows in self.train["package"]["replace"].items():
            text = (REPO / rel).read_text(encoding="utf-8")
            self.assertTrue(packaged(rel), rel)
            for old, new in rows:
                with self.subTest(old=old[:50]):
                    self.assertEqual(text.count(old), 1)
                    self.assertEqual(fr._family_commands(new, policy), [])
                    for family, size in re.findall(r"--family (\S+) --model (\S+)", new):
                        self.assertIn(family, families)
                        self.assertIn(size.lower(), sizes)                           # (the install help spells a size as setup does: SQ-15)
                    for name in policy["not_named"]:                                 # the new text names no model the train leaves out
                        self.assertNotIn(name.lower(), new.lower())
        self.assertEqual(len(fr._family_commands((REPO / GUIDE).read_text(encoding="utf-8"), policy)), 4)   # the tree's own guide still names qwen there
        self.assertEqual(sorted(self.train["package"]["replace"]), [GUIDE, CLI])

    def test_what_the_reworded_option_rows_say_is_what_the_code_does(self):
        """Rows of package.replace put sentences into the launch guide that say what --kv, --parallel, --mtp and --drafting do for the train's two
        models, what the Parallel step offers, that the Auto drafter policy is not theirs, and which names `strata launch --preset`,
        `strata models import` and `strata models explain` take. Each sentence was written from the code read here. When upstream changes one
        of these facts this test fails, and the row in wolf.json is read again."""
        from serve import inkling_kind
        from strata_cli import models_explain
        from strata_cli.launch import runner, settings
        from strata_control import drafting as main_drafting, inkling_family, inkling_fit, models, nemochonk_family, nemochonk_fit
        rows = dict(self.train["package"]["replace"][GUIDE])
        kv = rows[next(old for old in rows if old.startswith("Conversation memory format."))]
        parallel = rows[next(old for old in rows if old.startswith("Requests answered at the same time"))]
        mtp = rows[next(old for old in rows if old.startswith("The draft layer."))]
        drafting = rows[next(old for old in rows if old.startswith("Which drafter guesses ahead."))]
        explain = rows[next(old for old in rows if "qwen/IQ3_S" in old)]
        preset = rows[next(old for old in rows if old.startswith("strata launch --preset "))]
        own_files = rows[next(old for old in rows if old.startswith("strata launch --model-path "))]
        step = rows[next(old for old in rows if old.startswith('"fit to your card"'))]
        policy_row = rows[next(old for old in rows if old.startswith("`--set draft-conf=off`"))]
        imported = rows[next(old for old in rows if "Gyro-S" in old)]
        shapes = rows["(`q4_lite`, `nemochonk`, `hy4`, `dsv41`, `glimmer`, `ling32`, `inkling2`)"]               # upstream 0.2.48: `strata update --want-shape SHAPE`
        self.assertEqual(sorted(re.findall(r"`(\w+)`", shapes)), sorted(self.train["feed"]["shapes"]))             # the engines the train's feed carries, and no other
        # --kv
        self.assertIn("Inkling-2-Mini takes `fp16` or `fp8`, and on an NVIDIA card also `k8v8` and `k8v4`.", kv)
        self.assertEqual(settings.inkling_kv_modes("cuda"), ("fp16", "fp8", "k8v8", "k8v4"))
        self.assertIn("On an AMD or Intel card and on a Mac, `k8v8` and `k8v4` become `fp8`, and the start says so.", kv)
        for backend in ("hip", "sycl", "metal"):
            self.assertEqual(settings.inkling_kv_modes(backend), ("fp16", "fp8"), backend)
            for word in ("k8v8", "k8v4"):
                self.assertEqual(settings.safe_inkling_kv(word, backend), ("fp8", True), (word, backend))
                self.assertIn("using --kv fp8 instead", settings.inkling_kv_note(word, backend))
        self.assertIn("The other words the option takes (`int8`, `bf16`, `q8`, `auto`, `q5_0`, `q4_1`, `nvfp4`, `q4_0`, `q8_0`) are not formats of Inkling-2-Mini: the start says so and the engine "
                      "keeps its own default.", kv)
        self.assertIn("Muse-Glimmer 1.5 takes `auto` (the default), `q5_0`, `q4_1`, `nvfp4`, `q4_0` and `q8_0` as its `--kv`.", kv)
        self.assertIn("Cascade-3 reads `bf16`, `q8` and `fp8` as its `--kv-dtype`", kv)
        self.assertNotIn("Any other word", kv)                                       # a word outside the option's list is not such a word: it ends the command
        others = [word for word in settings.KV_MODES if word not in settings.inkling_kv_modes("cuda")]
        self.assertEqual(others, ["int8", "q4_0", "bf16", "q8_0", "auto", "q5_0", "q4_1", "nvfp4", "q8"])              # the nine the sentence names (auto/q5_0/q4_1/nvfp4: Muse-Glimmer's; q8: Cascade-3's KV dtype)
        for backend in ("cuda", "hip", "sycl", "metal"):
            for word in others:
                self.assertEqual(settings.safe_inkling_kv(word, backend), (None, False), (word, backend))
                self.assertIn("so the engine's own default is used", settings.inkling_kv_note(word, backend))
        import argparse
        from strata_cli.launch import cmd as launch_cmd
        parser = argparse.ArgumentParser(prog="strata")
        launch_cmd.add_parsers(parser.add_subparsers(dest="command"))
        with self.assertRaises(SystemExit) as stop, contextlib.redirect_stderr(io.StringIO()) as said:
            parser.parse_args(["launch", "--kv", "q5"])
        self.assertEqual(stop.exception.code, 2)
        self.assertIn("'q5' is not a memory format.", said.getvalue())
        self.assertIn("Choose one of: int8, q4_0, k8v4, fp16, fp8, k8v8, bf16, q8_0, auto, q5_0, q4_1, nvfp4, q8.", said.getvalue())       # q8: Cascade-3's KV dtype; auto/q5_0/q4_1/nvfp4: Muse-Glimmer's words joined the option
        self.assertIn("NemoChonk on an NVIDIA or AMD card takes `bf16`, `q8_0` (also written `int8` or `q8`), `q4_0` and `fp8`, and keeps the one you name. "
                      "With `auto` no `--kv` is passed and its engine picks the format, as it does with none said; any other word is not passed on. "
                      "On an Intel card and on a Mac NemoChonk is started without `--kv`.", kv)
        self.assertEqual(nemochonk_family.OFFICIAL_BUILDS, ("Ultra", "Compact"))
        # upstream 0.2.41 added two packs made by a third party; this train does not offer them (test_fork_train_policy.py, Names), and the
        # loop below runs over all four.  A fifth build fails here, so that the sentence above is read again.
        self.assertEqual(nemochonk_family.BUILDS, ("Ultra", "Compact") + nemochonk_family.CHIPS_BUILDS)
        self.assertEqual(nemochonk_family.CHIPS_BUILDS, ("CHiPS-Ultra", "CHiPS-Compact"))
        self.assertEqual(nemochonk_fit.PACK_ENGINE_FLAGS["kv"], "--kv")                # upstream 0.2.47 passes it on; before, a pack was started without it
        self.assertNotIn("--kv", nemochonk_fit.METAL_ENGINE_FLAGS.values())
        for build in nemochonk_family.BUILDS:
            pack = "/models/" + nemochonk_family.MODEL_FILES[build]
            self.assertTrue(pack.endswith(".strata"), pack)
            def words(backend, word, left=()):
                args = runner.apply_nemochonk_choices({"backend": backend}, ["--model", pack, "--ctx", "4096", *left],
                                                      settings.LaunchSettings(family="nemochonk", kv=word))["args"]
                return [args[i + 1] for i, a in enumerate(args) if a == "--kv"]
            for backend in ("cuda", "hip"):
                for word in (None, *settings.KV_MODES):                              # upstream 0.2.48 passes bf16 on too: a format that is named is kept by the engine
                    want = {"bf16": ["bf16"], "q8_0": ["q8_0"], "int8": ["q8_0"], "q8": ["q8_0"], "q4_0": ["q4_0"], "fp8": ["fp8"]}.get(word, [])
                    self.assertEqual(words(backend, word), want, (build, backend, word))
                self.assertEqual(words(backend, "auto", ("--kv", "q8_0")), [], (build, backend))      # back to the engine's own choice
            for backend in ("sycl", "metal"):                                        # an Intel card and a Mac: neither one left in a run config nor one asked for stays
                for word in (None, *settings.KV_MODES):
                    self.assertEqual(words(backend, word, ("--kv", "q8_0")), [], (build, backend, word))
        # --parallel
        self.assertIn("Inkling-2-Mini runs up to 64. NemoChonk answers up to 4 at the same time on one NVIDIA card, without drafting and without parking chats "
                      "while it does; on any other card, on several cards and on a Mac it answers one at a time, and launch refuses a higher N.", parallel)
        self.assertEqual((settings.max_parallel("inkling-2-mini"), settings.max_parallel("nemochonk", "nvidia"), inkling_family.MAX_PARALLEL), (64, 4, 64))    # upstream 0.2.48: NemoChonk takes --parallel 2..4
        self.assertEqual(nemochonk_family.PARALLEL_CHOICES, (1, 2, 3, 4))
        for vendor in (None, "amd", "intel", "apple"):
            self.assertEqual(settings.max_parallel("nemochonk", vendor), 1, vendor)
        notices = lambda **how: [(n.level, n.text) for n in settings.check_parallel(settings.LaunchSettings(family="nemochonk", **how.pop("asked")), **how)]  # noqa: E731
        self.assertEqual(notices(asked={"parallel": 4}, vram_gb=24.0, vendor="nvidia"),
                         [("warn", "Concurrent NemoChonk requests turn off drafting and conversation parking.")])
        for how in ({"vendor": "amd"}, {"vendor": "intel"}, {"vendor": None}):         # any other card
            self.assertEqual(notices(asked={"parallel": 2}, vram_gb=24.0, **how), [("error", "This NemoChonk setup supports up to 1 concurrent requests.")], how)
        self.assertEqual(notices(asked={"parallel": 2, "gpus": [0, 1]}, vram_gb=24.0, vendor="nvidia"),                # several cards
                         [("error", "This NemoChonk setup supports up to 1 concurrent requests.")])
        self.assertEqual(notices(asked={"parallel": 5}, vram_gb=24.0, vendor="nvidia"), [("error", "This NemoChonk setup supports up to 4 concurrent requests.")])
        self.assertEqual(notices(asked={"parallel": 1}, vram_gb=24.0, vendor="nvidia"), [])
        self.assertIn("Default for Inkling-2-Mini: fit to your card.", parallel)
        for card in (12.0, 24.0, 48.0):                                              # what launch takes when --parallel is not given: the card's table, or fewer
            table = settings.fit_parallel(card)
            self.assertIn(inkling_fit.launch_parallel("SQ-15", card, 64.0, 32768, table), range(1, table + 1), card)
        # --mtp: NemoChonk's DMTP5 file, on where the card drafts well (0.1.96's rule) and on a Mac, off elsewhere; nothing of an Inkling start reads it
        self.assertIn("NemoChonk's drafter, DMTP5, a 1 GiB file beside the model.", mtp)
        self.assertEqual(round(nemochonk_family.FILES[nemochonk_family.DMTP5_FILE][0] / 2 ** 30, 2), 1.0)
        self.assertIn("`on` starts with it when the file is there, and `off` starts without it.", mtp)
        self.assertIn("Default: on where the card drafts well (a 12 GB RTX 50 card or larger, a 24 GB RTX 30 or 40 card) and on a Mac, off elsewhere.", mtp)
        drafts = {(name, gb): nemochonk_family.default_dmtp5("cuda", {"vendor": "nvidia", "name": f"NVIDIA GeForce {name}"}, vram_gib=gb)
                  for name, gb in (("RTX 5060 Ti", 7.96), ("RTX 5070", 11.99), ("RTX 5060 Ti", 15.93), ("RTX 5090", 31.84),
                                   ("RTX 4080", 15.99), ("RTX 4090", 23.99), ("RTX 3080", 11.99), ("RTX 3090", 24.0), ("RTX 2080 Ti", 11.0))}
        self.assertEqual({card for card, on in drafts.items() if on}, {("RTX 5070", 11.99), ("RTX 5060 Ti", 15.93), ("RTX 5090", 31.84), ("RTX 4090", 23.99), ("RTX 3090", 24.0)})
        self.assertEqual((nemochonk_family.DEFAULT_DMTP5, nemochonk_family.DEFAULT_DMTP5_METAL), (False, True))
        self.assertEqual([nemochonk_family.default_dmtp5(b) for b in ("metal", "cuda", "hip", "sycl", None)], [True, False, False, False, False])
        home = self.folder("dmtp5")
        pack, shard = home / nemochonk_family.MODEL_FILES["Ultra"], home / nemochonk_family.DMTP5_FILE

        def start(backend, word):
            base = {"exe": "component:strata-nemochonk", "arch": "nemochonk", "backend": backend, "model_name": "nemochonk-ultra", "args": ["--model", str(pack), "--ctx", "4096"]}
            cfg = runner.derive_config(base, settings.LaunchSettings(family="nemochonk", mtp=word), bool_flags=frozenset())
            return ("--dmtp5" in cfg["args"], cfg.get(nemochonk_family.DMTP5_CONFIG_KEY))
        self.assertEqual(nemochonk_fit.PACK_ENGINE_FLAGS["dmtp5"], "--dmtp5")
        with mock.patch.dict(nemochonk_family.FILES, {nemochonk_family.DMTP5_FILE: (3, None)}):     # (a stand-in of 3 bytes for the 1 GiB file)
            for backend in ("cuda", "hip", "metal"):                                 # no file beside the model: no drafter, whatever is asked for
                for word in (None, "on", "off", "auto"):
                    self.assertEqual(start(backend, word), (False, None), (backend, word))
            shard.write_bytes(b"abc")
            self.assertEqual(nemochonk_family.companion_of(pack, nemochonk_family.DMTP5_FILE), shard)   # "beside the model": the model file's own folder
            for backend in ("cuda", "hip"):                                          # a PC: only `on` brings it in
                self.assertEqual(start(backend, "on"), (True, str(shard)), backend)
                for word in (None, "auto", "off"):
                    self.assertEqual(start(backend, word), (False, None), (backend, word))
            for word in (None, "auto", "on"):                                        # a Mac: in unless `off` (its server writes --spec-pack from the key)
                self.assertEqual(start("metal", word), (False, str(shard)), word)
            self.assertEqual(start("metal", "off"), (False, None))

        def plan_line(family, word):
            one = object.__new__(runner.Runner)
            one.s = settings.LaunchSettings(family=family, mtp=word)
            return one.drafting_plan_line()
        with mock.patch.object(runner.Runner, "nemochonk_on_mac", return_value=False):
            self.assertEqual([plan_line("nemochonk", w) for w in (None, "off", "on")],
                             ["Drafting: off (--mtp on turns it on)", "Drafting: off (--mtp on turns it on)", "Drafting: DMTP5 (on; downloads a 1 GiB file)"])
        with mock.patch.object(runner.Runner, "nemochonk_on_mac", return_value=True):
            self.assertEqual([plan_line("nemochonk", w) for w in (None, "off")],
                             ["Drafting: DMTP5 (on by default on a Mac; downloads a 1 GiB file; --mtp off turns it off)", "Drafting: off (--mtp on turns it on)"])
        self.assertIn("It changes nothing for Inkling-2-Mini: `--drafting` chooses that model's drafter.", mtp)
        inkling = {"exe": "component:strata-inkling", "arch": "inkling2_loop", "backend": "cuda", "model_name": "inkling-2-mini-sq-15",
                   "args": ["--native", "/models/Inkling-2-Mini-SQ-15.strata"]}
        starts = [runner.derive_config(dict(inkling), settings.LaunchSettings(family="inkling-2-mini", mtp=word), bool_flags=frozenset()) for word in (None, "on", "off", "auto")]
        self.assertEqual(starts[1:], starts[:1] * 3)                                 # the same run config with and without the option
        self.assertEqual(starts[0]["args"], inkling["args"])
        self.assertEqual({plan_line("inkling-2-mini", word) for word in (None, "on", "off", "auto")}, {"Drafting: DFlash 2 (a file beside the model)"})
        without = runner.derive_config(dict(inkling), settings.LaunchSettings(family="inkling-2-mini", drafting="off"), bool_flags=frozenset())
        self.assertEqual(without["args"][-2:], ["--draft", "off"])                   # ... and what does change an Inkling start is --drafting
        # --drafting
        self.assertIn("Inkling-2-Mini has one drafter, DFlash 2, a file beside the model.", drafting)
        self.assertEqual(inkling_family.DEFAULT_DRAFTER, "dflash2")
        self.assertIn("`off` starts without it. `dflash2` starts with it when the file is there.", drafting)
        self.assertIs(inkling_kind.wants_drafter({"drafting": "off"}), False)
        self.assertIs(inkling_kind.wants_drafter({"drafting": "dflash2"}), True)
        asked = {"drafting": "dflash2", "args": ["--native", str(self.tmp / "model.strata")]}
        with mock.patch.object(inkling_family, "dflash2_sidecar", return_value=None):
            self.assertEqual(inkling_kind.drafter_args(asked), ["--draft", "off"])
        with mock.patch.object(inkling_family, "dflash2_sidecar", return_value=self.tmp / "dflash2.safetensors"):
            self.assertEqual(inkling_kind.drafter_args(asked)[:2], ["--draft", "dflash2"])
            self.assertEqual(inkling_kind.drafter_args({**asked, "drafting": "off"}), ["--draft", "off"])
        self.assertIn("With `auto` (the default) a measurement at the first start decides which.", drafting)
        self.assertEqual(inkling_family.default_drafting(), "auto")
        self.assertIs(inkling_kind.wants_drafter({"args": []}), False)                # auto with nothing measured yet: off, and the probe is asked for
        self.assertIn("NemoChonk's drafter is DMTP5, and this option does not choose it: `--mtp on\\|off` does.", drafting)
        pack = "/models/" + nemochonk_family.MODEL_FILES["Ultra"]
        for word in ("dflash2", "mtp", "auto"):                                       # v0.2.36 (PR #10370): --drafting off turns DMTP5 off; the other words keep it
            cfg = runner.apply_nemochonk_choices({"backend": "cuda", nemochonk_family.DMTP5_CONFIG_KEY: "/models/d.strata"},
                                                 ["--model", pack, "--ctx", "4096", "--dmtp5", "/models/d.strata"],
                                                 settings.LaunchSettings(family="nemochonk", drafting=word))
            self.assertEqual(cfg["args"], ["--model", pack, "--ctx", "4096", "--dmtp5", "/models/d.strata"], word)
        cfg = runner.apply_nemochonk_choices({"backend": "cuda", nemochonk_family.DMTP5_CONFIG_KEY: "/models/d.strata"},
                                             ["--model", pack, "--ctx", "4096", "--dmtp5", "/models/d.strata"],
                                             settings.LaunchSettings(family="nemochonk", drafting="off"))
        self.assertEqual((cfg["args"], nemochonk_family.DMTP5_CONFIG_KEY in cfg), (["--model", pack, "--ctx", "4096"], False))
        cfg = runner.apply_nemochonk_choices({"backend": "cuda", nemochonk_family.DMTP5_CONFIG_KEY: "/models/d.strata"},
                                             ["--model", pack, "--ctx", "4096", "--dmtp5", "/models/d.strata"], settings.LaunchSettings(family="nemochonk", mtp="off"))
        self.assertEqual((cfg["args"], nemochonk_family.DMTP5_CONFIG_KEY in cfg), (["--model", pack, "--ctx", "4096"], False))
        # `strata models explain NAME`
        self.assertEqual(explain, "(`SQ-15`, `sq-15` or `inkling-2-mini/SQ-15`)")
        self.assertIn("SQ-15", inkling_fit.build_names())
        self.assertEqual(models_explain._parse("inkling-2-mini/SQ-15", None), ("inkling-2-mini", "SQ-15"))
        # the two examples under "Flags": a preset as launch names it by itself (the size, then the context), and a folder of the person's own
        self.assertEqual(preset, 'strata launch --preset "SQ-15 128K"    ')
        self.assertEqual(f"SQ-15 {settings.context_label(settings.parse_context('128k'))}", "SQ-15 128K")
        launch_source = (ROOT / "strata_cli" / "launch" / "cmd.py").read_text(encoding="utf-8")
        self.assertIn("""s.name = S.unnamed_hy4_gguf_name(s) or f"{s.model or 'model'} {S.context_label(s.context)}\"""", launch_source)
        self.assertEqual(own_files, "strata launch --model-path /data/models/SQ-15 --no-tui    ")
        for old, new in ((o, n) for o, n in rows.items() if n in (preset, own_files)):
            self.assertEqual(len(old), len(new), old)                                # the comment after the command stays in its column
        # the Parallel step of the screens: the numbers it offers per family, and no drafter rule of the main engine
        self.assertEqual(step, '"fit to your card" or a number (Inkling-2-Mini: 1, 4, 8, 32 or 64; NemoChonk: 1 to 4 on one NVIDIA card), with a warning')
        screens = (ROOT / "strata_cli" / "launch" / "screens.py").read_text(encoding="utf-8")
        screen = screens[screens.index("\nclass ParallelScreen(Base):"):]
        screen = screen[:screen.index("\nclass ", 1)]
        self.assertEqual(re.findall(r"^ +choices = \(([^)\n]*)\)$", screen, re.M), ["1, 4, 8, 32, 64", "1, 2, 3, 4"])
        branch = screen.index("\n        if is_inkling:\n")                           # the first numbers are Inkling's, the others every other family's
        self.assertLess(branch, screen.index("choices = (1, 4, 8, 32, 64)"))
        self.assertLess(screen.index("choices = (1, 4, 8, 32, 64)"), screen.index("\n        else:\n", branch))
        self.assertLess(screen.index("\n        else:\n", branch), screen.index("choices = (1, 2, 3, 4)"))
        self.assertEqual((settings.max_parallel("nemochonk", "nvidia"), settings.max_parallel("nemochonk")), (4, 1))
        for family, name, args in (("inkling-2-mini", "inkling-2-mini-sq-15", ["--native", "/m/x.strata"]), ("nemochonk", "nemochonk-ultra", ["--model", "/m/x.strata"])):
            for mode in ("dflash2", "auto", None):                                   # "one when the DFlash2 drafter is used" was the main engine's rule: it holds for neither
                for backend in ("cuda", "hip", "sycl", "metal"):
                    self.assertIs(main_drafting.wants_one_request(mode, model_name=name, family=family, backend=backend, archs=["89"], args=args), False, (family, mode, backend))
        # the sentence after the Auto drafter policy: the server hands the train's two models to their own modules before that policy is asked
        self.assertEqual(policy_row, "Inkling-2-Mini and NemoChonk do not go through this policy: their engines take their own options. To start without a drafter, "
                                     "use `--drafting off` for Inkling-2-Mini and `--mtp off` for NemoChonk.")
        server = (ROOT / "serve" / "server.py").read_text(encoding="utf-8")
        body = server[server.index("\ndef engine_args(cfg: dict"):]
        body = body[:body.index("\ndef ", 1)]
        self.assertEqual(body.count("drafting.apply("), 1)
        for own in ("    if inkling_kind.is_inkling(cfg):", "        return inkling_kind.engine_args(cfg, exe, announce=announce)\n",
                    "    if nemochonk_kind.is_nemochonk(cfg):", "        return nemochonk_kind.engine_args(cfg, exe, announce=announce)\n"):
            self.assertEqual(body.count(own), 1, own)
            self.assertLess(body.index(own), body.index("drafting.apply("), own)
        # `strata models import`: upstream's plan knows the Gyro files by name, and the train leaves that family out
        self.assertEqual(imported, "recognises every file set setup")
        self.assertLessEqual({"gyro/Gyro-S", "gyro/Gyro-M"}, set(models.SUPPORTED_SELECTIONS))
        self.assertIn("gyro", fr.load_policy(self.train)[1]["excluded"])

    def test_every_file_the_audit_reads_from_an_archive_is_in_a_control_package(self):
        # package_terminal.py's own tables, read as data: a hooked file that is not packed would be a hook that never ships
        for rel in dict.fromkeys(hook_files() + (fr.POLICY_MODULE, fr.KEYS_FILE, "terminal/strata_cli/update_cmd.py", fr.RELEASES_PAGE_SITE[0], GUIDE)
                                 + tuple(site for site, _, _ in fr.CHANNEL_SITES) + fr.TRAIN_READ_DOCS + tuple(self.train["package"]["sources"])
                                 + tuple(self.train["package"]["keep"])):
            with self.subTest(file=rel):
                self.assertTrue((REPO / rel).is_file(), rel)
                self.assertTrue(packaged(rel), f"{rel} is not in a Control package (tools/packaging/package_terminal.py)")
        self.assertFalse(packaged("terminal/tests/terminal/test_fork_wolf_release.py"))
        self.assertFalse(packaged("terminal/serve/test_server.py"))
        self.assertFalse(packaged("tools/fork/fork_release.py"))

    def test_the_tool_still_reads_no_private_key_and_uploads_nothing(self):
        source = (REPO / "tools" / "fork" / "fork_release.py").read_text(encoding="utf-8")
        self.assertIn("Nothing here reads a private key and nothing uploads.", source)
        for word in ("sign_bytes", "_load_key", "urlopen", "requests", "gh release", "WOLF_FEED_KEY"):
            self.assertNotIn(word, source)
        # what it imports, at any depth: nothing that opens a connection, and no way to start a program but subprocess
        # (git status, below, and the child that reads the family modules of the tree being baked, _train_sizes)
        imported = set()
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imported.add(node.module or ".")
        self.assertLessEqual(imported, {"__future__", "argparse", "ast", "hashlib", "json", "re", "shutil", "subprocess", "sys", "urllib.parse", "pathlib",
                                        "warnings", "tarfile", "zipfile", "strata_control"})
        started = [node for node in ast.walk(tree) if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "subprocess"]
        self.assertEqual([node.attr for node in started], ["run", "run"])         # two programs are ever started ...
        calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call) and node.func in started]
        self.assertEqual(len(calls), 2)
        for call in calls:
            self.assertNotIn("shell", [word.arg for word in call.keywords])
            self.assertNotIn(None, [word.arg for word in call.keywords])            # (no **options that could bring it in)
        lists = [call.args[0].elts for call in calls]
        git = [elts for elts in lists if not isinstance(elts[0], ast.Attribute)]
        read = [elts for elts in lists if isinstance(elts[0], ast.Attribute)]
        self.assertEqual((len(git), len(read)), (1, 1))
        self.assertEqual([arg.value for arg in git[0] if isinstance(arg, ast.Constant)],
                         ["git", "-C", "status", "--porcelain", "--untracked-files=no"])   # ... one is `git status` ...
        self.assertEqual([ast.unparse(arg) for arg in read[0][:5]],
                         ["sys.executable", "'-I'", "'-B'", "'-c'", "_BAKE_SIZE_READ"])     # ... and one this Python, with the text that reads the build tables
        child = ast.parse(fr._BAKE_SIZE_READ)
        self.assertEqual(sorted(alias.name for node in ast.walk(child) if isinstance(node, ast.Import) for alias in node.names), ["importlib", "json", "sys"])
        self.assertFalse([node for node in ast.walk(child) if isinstance(node, ast.ImportFrom)])
        for word in ("open(", "write", "subprocess", "socket"):
            self.assertNotIn(word, fr._BAKE_SIZE_READ)
        self.assertNotIn('"seed"]', source)                                          # a key's secret half is looked for only to refuse the file
        self.assertEqual(source.count('"seed"'), 1)


# ---------------------------------------------------------------------------------------------- bake --train

class BakeTrain(Scratch):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.tree = make_tree(cls.tmp, cls.train, "baked")
        cls.before = snapshot(cls.tree)
        cls.changed = fr.bake(cls.tree, force=True, train=cls.train, pub=cls.pub)
        cls.after = snapshot(cls.tree)

    def text(self, rel: str) -> str:
        return self.after[rel].decode("utf-8")

    def test_the_release_address_is_the_rolling_release(self):
        self.assertIn(f'DEFAULT_FEED = "{ROLLING}/strata-feed.json"', self.text("terminal/strata_cli/update_cmd.py"))
        self.assertIn('FEED="${STRATA_FEED:-' + ROLLING + '}"', self.text("tools/packaging/install.sh"))
        self.assertIn("else { '" + ROLLING + "' }", self.text("tools/packaging/install.ps1"))
        self.assertIn(f"{ROLLING}/install.sh -o install.sh && sh install.sh", self.text(GUIDE))
        self.assertIn(f"irm -TimeoutSec 120 {ROLLING}/install.ps1 | iex", self.text(GUIDE))
        self.assertIn(f'PREBUILT_URL = "{ROLLING}/"', self.text("terminal/setup.py"))
        self.assertIn('REPO = "kingdonb/Strata"', self.text("terminal/setup.py"))

    def test_the_releases_page_a_terminal_names_is_the_rolling_releases_own(self):
        """A Terminal names one releases page, in two sentences that send a person to "download the ... version" (engine_component.wrong_make_notice
        and updater.make_guard). The owner/repository replace alone makes it the fork's whole list, where the mbp.rtx installers come first. A
        train's bake writes the page of its rolling release, built from the train file's repository and rolling tag."""
        self.assertEqual(fr.RELEASES_PAGE_SITE, (PAGE_FILE, "RELEASES_URL"))
        self.assertEqual(fr.rolling_page(self.train), ROLLING_PAGE)
        self.assertEqual(fr.rolling_page({"release": {"repository": "someone/Else", "rolling_tag": "fox"}}), "https://github.com/someone/Else/releases/tag/fox")
        self.assertEqual(self.before[PAGE_FILE].count(b'RELEASES_URL = "https://github.com/Niko1221/Strata/releases"'), 1)
        self.assertEqual(self.after[PAGE_FILE], self.before[PAGE_FILE].replace(b'RELEASES_URL = "https://github.com/Niko1221/Strata/releases"',
                                                                               f'RELEASES_URL = "{ROLLING_PAGE}"'.encode()).replace(b"Niko1221/Strata", b"kingdonb/Strata"))
        scope: dict = {}
        exec(compile(next(line for line in self.text(PAGE_FILE).splitlines() if line.startswith("RELEASES_URL = ")), PAGE_FILE, "exec"), scope)   # the line as Python reads it
        self.assertEqual(scope["RELEASES_URL"], ROLLING_PAGE)
        self.assertIn("{RELEASES_URL}", self.text(PAGE_FILE))                       # the two sentences take the address from that one name
        self.assertIn("{ec.RELEASES_URL}", self.text("terminal/strata_control/updater.py"))
        whole_list = re.compile(rb"github\.com/[A-Za-z0-9_.-]+/Strata/releases(?!/[\w-]|[\w-])")
        for rel, data in self.after.items():                                         # and no baked file names a whole list of releases any more
            if rel.startswith(("terminal/", "docs/", "tools/packaging/install.")) and not rel.startswith(fr.DATA_DIR + "/"):
                self.assertIsNone(whole_list.search(data), rel)

    def test_no_baked_file_names_upstream_or_a_latest_release(self):
        baked = [rel for rel in self.after if rel.startswith(("terminal/strata_cli/", "terminal/strata_control/", "terminal/serve/")) and not rel.endswith(".json")]
        baked += ["terminal/strata.py", "terminal/setup.py", "terminal/tools/strata_mcp.py", GUIDE, "tools/packaging/install.sh", "tools/packaging/install.ps1"]
        for rel in baked:
            with self.subTest(file=rel):
                self.assertNotIn(b"Niko1221/Strata", self.after[rel])
                self.assertIsNone(re.search(rb"github\.com/(Niko1221|kingdonb)/Strata/releases/latest", self.after[rel]))   # a comment's "<you>" example may stay
        for rel in ("tools/packaging/install.sh", "tools/packaging/install.ps1"):
            self.assertNotIn("releases/latest", self.text(rel))
            self.assertIn('(the "wolf" release\'s files)', self.text(rel))          # the installer's own words about its address follow the address

    def test_a_wolf_terminal_trusts_upstream_and_the_wolf_key_and_not_the_mbp_rtx_key(self):
        keys = json.loads(self.text(fr.KEYS_FILE))
        self.assertEqual([k["key_id"] for k in keys["keys"]], [UPSTREAM_KEY, self.key["key_id"]])
        self.assertNotIn(MBP_RTX_KEY, self.text(fr.KEYS_FILE))
        self.assertEqual(keys["keys"][1], signing.public_part(self.key))
        before = json.loads(self.before[fr.KEYS_FILE].decode("utf-8-sig"))
        self.assertEqual({k: v for k, v in keys.items() if k != "keys"}, {k: v for k, v in before.items() if k != "keys"})   # the app's key and the rest stay

    def test_the_feed_channel_is_the_trains_in_the_five_places(self):
        self.assertIn('    channel: str = "wolf"\n', self.text("terminal/strata_control/updater.py").replace("\r\n", "\n"))
        self.assertEqual(self.text("terminal/strata_control/feed_models.py").count('channel="wolf"'), 1)
        self.assertEqual(self.text("terminal/strata_control/drafting_fetch.py").count('channel="wolf"'), 2)
        self.assertEqual(self.text("terminal/strata_cli/launch/runner.py").count('channel="wolf"'), 1)
        for rel, _, count in fr.CHANNEL_SITES:
            self.assertNotIn('"stable"', self.text(rel))
            self.assertEqual(self.before[rel].count(b'"stable"'), count, rel)      # the tree itself still says stable exactly there
        self.assertEqual(sum(count for _, _, count in fr.CHANNEL_SITES), 5)

    def test_the_one_reader_without_a_channel_is_the_one_that_was_ruled_on(self):
        free = {}
        for rel, data in self.after.items():
            if rel.endswith(".py") and rel.startswith("terminal/"):
                for inside, _line in fr._channel_free_reads(rel, data):
                    free.setdefault((rel, inside), 0)
                    free[(rel, inside)] += 1
        self.assertEqual(free, {("terminal/strata_control/driver_floor.py", "read"): 1})   # it reads a driver floor; the bake passes it by name
        self.assertEqual(set(free), set(fr.CHANNEL_FREE))                                  # ... and the list holds no ruling that nothing needs

    def test_the_policy_file_is_the_trains_byte_for_byte(self):
        self.assertEqual(self.after[fr.POLICY_FILE], (REPO / self.train["policy"]).read_bytes())
        self.assertNotIn(fr.POLICY_FILE, self.before)
        self.assertEqual(self.after[fr.POLICY_MODULE], fr._addressed(self.before[fr.POLICY_MODULE], self.train))   # what the audit compares an archive's module with

    def test_every_hook_place_of_the_real_table_carries_its_line_once(self):
        hooked = sorted(rel for rel, data in self.after.items() if fr.HOOK_MARK in data and rel != fr.POLICY_MODULE)
        self.assertEqual(hooked, sorted(hook_files()))                               # every place of the table, and no other file
        self.assertEqual(len(set(hook_files())), len(hook_files()))
        for site in train_policy.HOOK_SITES:
            rel, line = site["file"], train_policy.hook_line(site["hook"])
            lines, was = lines_of(self.after[rel]), lines_of(self.before[rel])
            was_bytes = self.before[rel]
            for old, new in self.train["package"].get("replace", {}).get(rel, []):     # the bake rewrites the file's text rows before it adds the hook line
                was_bytes = was_bytes.replace(old.encode("utf-8"), new.encode("utf-8"))
            was = lines_of(was_bytes)
            with self.subTest(file=rel):
                self.assertIn(site["where"], ("eof", "before_main"))
                self.assertIn(f'_strata_train_policy.hook("{site["hook"]}", globals())', line)
                self.assertEqual(lines.count(line), 1)
                self.assertEqual(sum(fr.HOOK_MARK.decode() in one for one in lines), 1)
                at = lines.index(line)
                if site["where"] == "eof":
                    self.assertEqual(at, len(lines) - 1)
                else:
                    guards = [i for i, one in enumerate(lines) if one == MAIN_GUARD]
                    self.assertEqual(at, guards[-1] - 1)                             # immediately before the LAST such line
                rest = lines[:at] + lines[at + 1:]                                   # the file without the line: the address rewrites aside, the file as it was
                self.assertEqual(len(rest), len(was))
                self.assertEqual([i for i, (a, b) in enumerate(zip(rest, was)) if a != b and "kingdonb/Strata" not in a], [])
                self.assertIsNone(train_policy.site_problem_in(self.text(rel), site))   # the policy module's own check of the place
                self.assertIsNone(fr._hook_problem(rel, self.after[rel], line))          # ... and the line is code that runs
                compile(self.after[rel], rel, "exec", dont_inherit=True)

    def test_the_package_data_is_the_trains(self):
        package = self.train["package"]
        for rel in package["remove"]:
            self.assertFalse((self.tree / rel).exists(), rel)
            self.assertTrue((REPO / rel).exists(), rel)                              # ... and it is a file the tree really has
        for rel in package["keep"]:
            self.assertEqual(self.after[rel], self.before[rel], rel)                 # kept on purpose (wolf.json says why)
        self.assertEqual(data_files(self.tree), sorted(package["keep"] + list(package["sources"])))   # the allow-list, and nothing beside it
        for rel in ("terminal/data/qwen4-sources.json", "terminal/data/ling32-sources.json"):
            doc = json.loads(self.text(rel))
            self.assertIs(doc["released"], False)
            self.assertEqual(doc["sources"], [])
        hy4 = json.loads(self.text("terminal/data/hy4-sources.json"))
        self.assertEqual((hy4["sources"], hy4["companion_sources"]), ([], []))        # companion_sources: Hy4.1-Flash's drafter and picture reader (upstream 0.2.43)
        nemo = json.loads(self.text("terminal/data/nemochonk-sources.json"))
        self.assertIs(nemo["released"], True)
        self.assertEqual([s["base"] for s in nemo["sources"]], ["https://huggingface.co/strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata/resolve/main"])
        self.assertNotIn("modelscope", json.dumps(nemo["sources"]))
        for rel, rule in package["sources"].items():                                 # upstream's note, or the train's own where upstream's names a third party
            self.assertEqual(json.loads(self.text(rel))["note"], rule.get("set", {}).get("note", json.loads(self.before[rel].decode("utf-8"))["note"]), rel)

    def test_the_package_data_does_not_carry_a_third_partys_packs(self):
        """Upstream 0.2.41's data files switch a third party's packs on and hold their addresses. The bake switches them off and blanks the
        addresses, and no file of the package's data folder names the party or its packs any more."""
        was = json.loads(self.before["terminal/data/nemochonk-sources.json"].decode("utf-8"))
        nemo = json.loads(self.text("terminal/data/nemochonk-sources.json"))
        self.assertIs(was["chips_released"], True)                                   # (upstream's file does carry them: the check below can fail)
        self.assertIs(nemo["chips_released"], False)
        self.assertEqual(nemo["chips_sources"], [])
        self.assertEqual({k: v for k, v in nemo.items() if k not in ("note", "sources", "chips_released", "chips_sources")},
                         {k: v for k, v in was.items() if k not in ("note", "sources", "chips_released", "chips_sources")})   # and nothing else moved
        was = json.loads(self.before["terminal/data/glimmer-sources.json"].decode("utf-8"))
        glimmer = json.loads(self.text("terminal/data/glimmer-sources.json"))
        blank = [k for k in was if k.startswith("kujirachan_")]
        self.assertEqual(len(blank), 4)
        self.assertEqual([glimmer[k] for k in blank], [""] * 4)
        self.assertEqual({k: v for k, v in glimmer.items() if k != "note" and k not in blank}, {k: v for k, v in was.items() if k != "note" and k not in blank})
        # Who still names the party, or uses the packs' own word: one place, the four key names above. They are upstream's (glimmer_family reads
        # them), they are empty, and a bake that dropped them would not notice when upstream renames one.
        named = re.compile(rb'[^\s"]*(?:kujirachan|abliterated)[^\s"]*')
        holds = lambda files: {rel: sorted({w.decode() for w in named.findall(data.lower())}) for rel, data in files.items()  # noqa: E731
                               if rel.startswith(fr.DATA_DIR + "/") and named.search(data.lower())}
        # (qwen4-builds.json, upstream 0.2.45: a Qwen4 table that lists such a pack too; the bake removes the whole file)
        self.assertEqual(sorted(holds(self.before)), ["terminal/data/glimmer-sources.json", "terminal/data/nemochonk-sources.json", "terminal/data/qwen4-builds.json"])
        self.assertEqual(holds(self.after), {"terminal/data/glimmer-sources.json": sorted(blank)})

    def test_the_baked_terminal_still_knows_a_third_partys_packs_and_offers_none(self):
        """A Wolf Terminal tells a third party's file from the maker's by upstream's own tables. The switched data files must not take that away:
        glimmer_family falls back to its built-in repository names when the keys are empty, and nemochonk_family's file names are no data at all.
        Asked in the baked copy, by a child process: its modules, its hook lines, its data files."""
        script = """
import json, sys
sys.path.insert(0, sys.argv[1])
from strata_control import glimmer_family as g, nemochonk_family as n, train_policy as tp
print(json.dumps({
    "policy": tp.name(), "from": [g.__file__, n.__file__, tp.__file__], "keys": sorted(k for k, v in g.sources_doc().items() if v == ""),
    "chips": [n.chips_released(), n.chips_sources({}, {})],
    "nemo_files": {b: n.build_of_file("/m/" + f) for b, f in n.CHIPS_MODEL_FILES.items()},
    "nemo_repo": {b: tp.size_repository("nemochonk", b) for b in n.CHIPS_MODEL_FILES},
    "nemo_allowed": {b: tp.size_allowed("nemochonk", b) for b in n.MODEL_FILES},
    "nemo_listed": n.BUILDS,
    "glimmer_files": all(g.build_of_file("/m/" + f) == b for t in (g.KUJIRACHAN_GSQ_FILENAMES, g.KUJIRACHAN_UNSLOTH_FILENAMES) for b, f in t.items()),
    "glimmer_repo": {b: tp.size_repository("glimmer", b) for b in ("GSQ-RCO-CHiPS-IQ3_S", "CHiPS-NVFP4")},
    "glimmer_third": sorted({tp.size_allowed("glimmer", b) for b in (*g.KUJIRACHAN_GSQ_FILENAMES, *g.KUJIRACHAN_UNSLOTH_FILENAMES)}),
    "glimmer_own": sorted({tp.size_allowed("glimmer", b) for b in (*g.GSQ_FILENAMES, *g.UNSLOTH_FILENAMES, *g.META_FILENAMES)}),
}))
"""
        env = {k: v for k, v in os.environ.items() if not k.startswith("STRATA_")}
        done = subprocess.run([sys.executable, "-I", "-B", "-c", script, str(self.tree / "terminal")], env=env, capture_output=True, text=True, timeout=60)
        self.assertEqual((done.returncode, done.stderr), (0, ""))
        said = json.loads(done.stdout)
        self.assertEqual(said["policy"], "wolf")
        for path in said["from"]:
            self.assertTrue(Path(path).resolve().is_relative_to(self.tree.resolve()), path)   # the copy's own modules, not this checkout's
        self.assertEqual(said["keys"], ["kujirachan_gsq_repo", "kujirachan_gsq_revision", "kujirachan_unsloth_repo", "kujirachan_unsloth_revision"])
        self.assertEqual(said["chips"], [False, []])
        self.assertEqual(said["nemo_files"], {"CHiPS-Ultra": "CHiPS-Ultra", "CHiPS-Compact": "CHiPS-Compact"})
        self.assertEqual(set(said["nemo_repo"].values()), {"Kujirachan/NemoChonk-Nano-95B-A7B-Preview-CHiPS-Abliterated-Strata"})
        self.assertEqual(said["nemo_allowed"], {"Ultra": True, "Compact": True, "CHiPS-Ultra": False, "CHiPS-Compact": False})
        self.assertEqual(said["nemo_listed"], ["Ultra", "Compact"])
        self.assertIs(said["glimmer_files"], True)
        self.assertEqual(said["glimmer_repo"], {"GSQ-RCO-CHiPS-IQ3_S": "Kujirachan/Muse-Glimmer-1.5-30B-GSQ-RCO-CHiPS-Abliterated-GGUF",
                                                "CHiPS-NVFP4": "Kujirachan/Muse-Glimmer-1.5-30B-CHiPS-Abliterated-GGUF"})
        self.assertEqual((said["glimmer_third"], said["glimmer_own"]), ([False], [True]))

    def test_the_switched_sources_are_read_as_switched_by_upstreams_readers(self):
        from strata_control import hy4_family, hy4_gguf, ling32_family, nemochonk_family, qwen4_family
        data = self.tree / "terminal" / "data"
        self.assertFalse(qwen4_family.released(data / "qwen4-sources.json"))
        self.assertEqual(qwen4_family.sources({}, {}, data / "qwen4-sources.json"), [])
        self.assertFalse(ling32_family.released(data / "ling32-sources.json"))
        self.assertEqual(ling32_family.sources({}, {}, data / "ling32-sources.json"), [])
        self.assertEqual(hy4_family.sources({}, {}, data / "hy4-sources.json"), [])
        self.assertEqual(hy4_gguf.companion_sources({}, data / "hy4-sources.json"), [])
        self.assertTrue(nemochonk_family.released(data / "nemochonk-sources.json"))
        self.assertEqual([urllib_host(s["base"]) for s in nemochonk_family.sources({}, {}, data / "nemochonk-sources.json")], ["huggingface.co"])

    def test_the_guide_in_the_package_tells_the_reader_to_run_a_family_of_the_train(self):
        _, policy = fr.load_policy(self.train)
        guide, was = self.text(GUIDE), self.before[GUIDE].decode("utf-8")
        for old, new in self.train["package"]["replace"][GUIDE]:
            self.assertEqual((was.count(old), guide.count(old), guide.count(new)), (1, 0, 1), old)
        self.assertIn("strata launch --plan --family inkling-2-mini --model sq-15 ", guide)       # the Quick start
        self.assertIn("strata launch --family inkling-2-mini --model sq-15 --yes --no-tui ", guide)
        named = re.findall(r"--family[ =]+(\S+)", guide)
        self.assertEqual(set(named), {"inkling-2-mini"})
        self.assertEqual(len(named), 4)
        for word in policy["excluded"]:                                              # no command names a family the train leaves out
            self.assertIsNone(re.search(r"--family[ =]+[\"'`]?" + re.escape(word) + r"(?![a-z0-9._-])", guide, re.I), word)
        self.assertEqual(len(guide.splitlines()), len(was.splitlines()))             # the texts changed within their lines, and nothing moved
        for rel in fr.TRAIN_READ_DOCS:
            self.assertEqual(self.after[rel], self.before[rel], rel)                 # read by the bake, never written

    def test_the_guide_in_the_package_names_no_model_the_policy_says_is_not_named(self):
        """The guide's sentences about --kv, --parallel and --drafting and its `strata models explain` example named Qwen3.6, Ornith, the Qwen engine,
        Hy4-Flash and Qwen3.8-Flash-Next, and its examples named sizes of theirs (a preset "IQ3_XXS 128K", a folder IQ3_XXS, the Gyro-S and Gyro-M
        files) and the main engine's DFlash2 drafter. The bake rewrites them. What is read here is the policy's own list of names (not_named),
        "Flash-Next" and those sizes; the bake itself checks commands only, never the other words. One line stays: a client app's name."""
        _, policy = fr.load_policy(self.train)
        names = [*policy["not_named"], "Flash-Next", *OTHER_SIZES]
        holds = lambda text: [line for line in text.splitlines() if any(name.lower() in line.lower() for name in names)]  # noqa: E731
        self.assertGreaterEqual(len(holds(self.before[GUIDE].decode("utf-8"))), 13)   # (the tree's own guide does name them: the check below can fail)
        self.assertEqual([name for name in OTHER_SIZES if name.lower() not in self.before[GUIDE].decode("utf-8").lower()], [])   # (each is in upstream's page today)
        self.assertNotIn("DFlash2", self.text(GUIDE))                                # the main engine's drafter, as upstream writes it; Inkling's is "DFlash 2"
        self.assertEqual(self.before[GUIDE].count(b"DFlash2"), 3)                    # (the Parallel step, the --parallel row, the Auto drafter policy)
        left = holds(self.text(GUIDE))
        self.assertEqual(len(left), 1, left)
        self.assertIn(CLIENT_APP, left[0])
        self.assertEqual([name for name in names if name.lower() in left[0].lower()], ["DeepSeek"])
        for old, new in self.train["package"]["replace"][GUIDE]:                     # every row changed its text within the one line that held it
            line = next(one for one in self.before[GUIDE].decode("utf-8").splitlines() if old in one)
            self.assertIn(line.replace(old, new), self.text(GUIDE).splitlines())

    def test_the_help_of_strata_install_gives_an_example_of_the_train(self):
        rows = self.train["package"]["replace"][CLI]
        self.assertEqual(len(rows), 1)
        old, new = rows[0]
        self.assertEqual((self.before[CLI].decode("utf-8").count(old), self.text(CLI).count(old), self.text(CLI).count(new)), (1, 0, 1))
        self.assertIn('help="options passed to setup.py, e.g. --family inkling-2-mini --model SQ-15 --yes")', self.text(CLI))
        self.assertEqual(self.after[CLI], self.before[CLI].replace(b"Niko1221/Strata", b"kingdonb/Strata").replace(old.encode(), new.encode()))   # nothing else in the file
        compile(self.after[CLI], CLI, "exec")
        self.assertIn("baked " + CLI, ["baked " + name for name in self.changed])

    def test_a_family_in_a_command_is_judged_by_the_trains_own_list(self):
        _, policy = fr.load_policy(self.train)
        self.assertEqual(fr._family_commands("strata launch --family inkling-2-mini --model sq-15\nstrata launch --family NemoChonk\n`--family`, `--model`\n"
                                             "--family NAME picks the family\n", policy), [])
        for text, found in (("strata launch --family qwen --model q2_0", ["--family qwen"]), ("--family=hy4-flash", ["--family=hy4-flash"]),
                            ("run `--family ornith`.", ["--family ornith"]), ('--family "Qwen36"', ['--family "Qwen36']), ("--family QWEN", ["--family QWEN"]),
                            ("--family  ling-3.2-air.", ["--family  ling-3.2-air."]), ("--family mistral-new", ["--family mistral-new"]),   # not listed anywhere: still not the train's
                            ("--family inkling-2-mini-pro", ["--family inkling-2-mini-pro"])):
            with self.subTest(text=text):
                self.assertEqual(fr._family_commands(text, policy), found)

    def test_the_command_prints_one_baked_line_per_change(self):
        tree = make_tree(self.folder("cli"), self.train)
        code, out = run_main("bake", tree, "--train", "wolf", "--pub", self.pub, "--force")
        self.assertEqual(code, 0)
        self.assertEqual(out.splitlines(), ["baked " + name for name in self.changed])
        self.assertIn("baked terminal/strata_control/train_policy.json", out)
        self.assertIn("baked terminal/data/experimental-speed-projection (removed)", out)
        self.assertIn("baked " + GUIDE, out)
        self.assertEqual(snapshot(tree), self.after)

    def test_baking_a_baked_checkout_is_an_error_and_changes_nothing(self):
        with self.assertRaises(SystemExit) as stop:
            self.bake(self.tree)
        self.assertIn("baked before", str(stop.exception))
        self.assertEqual(snapshot(self.tree), self.after)
        # ... also when only a hook line is left of an earlier bake: no policy file, no fork key, one hooked file
        tree = make_tree(self.folder("hookonly"), self.train)
        site = train_policy.HOOK_SITES[0]
        append(tree / site["file"], train_policy.hook_line(site["hook"]) + "\n")
        before = snapshot(tree)
        with self.assertRaises(SystemExit) as stop:
            self.bake(tree)
        self.assertIn("already carries a train policy hook", str(stop.exception))
        self.assertEqual(snapshot(tree), before)

    def test_a_checkout_baked_for_the_other_train_is_refused(self):
        tree = make_tree(self.folder("mbp"), self.train)
        fr.bake(tree, force=True)
        before = snapshot(tree)
        with self.assertRaises(SystemExit) as stop:
            self.bake(tree)
        self.assertIn("already holds a fork key", str(stop.exception))
        self.assertEqual(snapshot(tree), before)


def urllib_host(url: str) -> str:
    import urllib.parse
    return urllib.parse.urlparse(url).hostname or ""


class BakeStops(Scratch):
    """Every way the bake stops, and that a bake that stops has written nothing."""

    def stops(self, tree: Path, *words: str, **kw) -> None:
        before = snapshot(tree)
        with self.assertRaises(SystemExit) as stop:
            self.bake(tree, **kw)
        for one in words:
            self.assertIn(one, str(stop.exception))
        self.assertEqual(snapshot(tree), before)

    def tree(self) -> Path:
        return make_tree(self.folder(), self.train)

    def test_without_the_public_key_it_says_how_to_make_one(self):
        tree = self.tree()
        train = {**self.train, "public_key": "tools/packaging/fork/a-key-nobody-made.pub.json"}
        before = snapshot(tree)
        with self.assertRaises(SystemExit) as stop:
            fr.bake(tree, force=True, train=train)
        for words in ("feed_tool.py keygen --out KEYDIR", "feed-key.pub.json", "tools/packaging/fork/a-key-nobody-made.pub.json", "commit", "--pub FILE"):
            self.assertIn(words, str(stop.exception))
        self.assertEqual(snapshot(tree), before)

    def test_the_mbp_rtx_key_and_a_secret_key_are_refused_as_the_trains_key(self):
        tree = self.tree()
        self.stops(tree, "mbp.rtx", pub=REPO / "tools" / "packaging" / "fork" / "feed-key.pub.json")
        secret = self.tmp / "secret.json"
        secret.write_text(json.dumps({"keys": [self.key]}), encoding="utf-8")
        self.stops(tree, "secret key", pub=secret)

    def test_a_missing_anchor_stops_the_bake(self):
        tree = self.tree()
        setup = tree / "terminal" / "setup.py"
        setup.write_bytes(setup.read_bytes().replace(MAIN_GUARD.encode(), b'if __name__ == "__main__" and True:'))
        self.stops(tree, "did not find the line")
        tree = self.tree()
        (tree / "terminal" / "strata_control" / "retired.py").unlink()
        self.stops(tree, "terminal/strata_control/retired.py")

    def test_a_changed_channel_literal_stops_the_bake(self):
        tree = self.tree()
        updater = tree / "terminal" / "strata_control" / "updater.py"
        updater.write_bytes(updater.read_bytes().replace(b'channel: str = "stable"', b'channel: str = DEFAULT_CHANNEL'))
        self.stops(tree, "CHANNEL_SITES")
        tree = self.tree()
        append(tree / "terminal" / "strata_control" / "engine_component.py", '\nX = fetch(channel="stable")\n')
        self.stops(tree, "CHANNEL_SITES does not know the place")

    def test_a_reader_of_the_feed_that_names_no_channel_stops_the_bake(self):
        # feed.verify_and_parse checks the channel only when one is given, and a Wolf Terminal trusts upstream's key: such a reader takes upstream's feed
        tree = self.tree()
        (tree / "terminal" / "strata_control" / "model_list.py").write_text(
            "from strata_control import feed as feedmod, signing\n\n\ndef names(source):\n    return feedmod.fetch(source, signing.load_trusted_keys()).models\n", encoding="utf-8")
        self.stops(tree, "terminal/strata_control/model_list.py reads the feed without a channel (line 5, in names)")
        tree = self.tree()
        floor = tree / "terminal" / "strata_control" / "driver_floor.py"                 # the ruling is for one function of one file, not for the file
        append(floor, "\n\ndef other(source):\n    from strata_control import feed as feedmod\n    return feedmod.fetch(source, {})\n")
        self.stops(tree, "terminal/strata_control/driver_floor.py reads the feed without a channel")
        tree = self.tree()                                                           # a hooked file outside the folders the bake rewrites is read too
        hooked = "terminal/tools/quantscope.py"
        self.assertIn(hooked, hook_files())
        self.assertNotIn(hooked, [p.relative_to(tree).as_posix() for p in fr._bake_targets(tree, fr.TRAIN_BAKE_FILES)])
        append(tree / hooked, "\n\ndef other(source):\n    from strata_control import feed as feedmod\n    return feedmod.fetch(source, {})\n")
        self.stops(tree, f"{hooked} reads the feed without a channel")

    def test_what_counts_as_a_reader_without_a_channel(self):
        def reads(source: str) -> list:
            return fr._channel_free_reads("x.py", source.encode("utf-8"))
        self.assertEqual(reads("from strata_control import feed as feedmod\nfeedmod.fetch(s, k)\n"), [("", 2)])
        self.assertEqual(reads("def f():\n    feed.verify_and_parse(p, sig, source=s, trusted=k)\n"), [("f", 2)])
        self.assertEqual(reads("from . import feed as updates\nclass C:\n    async def g(self):\n        return updates.fetch(s, k, timeout=3)\n"), [("g", 4)])
        self.assertEqual(reads("import strata_control.feed as sf\nsf.fetch(s, k)\nimport strata_control.feed\nstrata_control.feed.fetch(s, k)\n"), [("", 2), ("", 4)])
        self.assertEqual(reads("from strata_control import updater\nupdater.feedmod.fetch(s, k)\n"), [("", 2)])   # the module reached through another module
        self.assertEqual(reads("from strata_control.feed import fetch as get, verify_and_parse\nget(s, k)\nverify_and_parse(p, sig, source=s, trusted=k)\n"), [("", 2), ("", 3)])
        self.assertEqual(reads("feedmod.fetch(s, k, channel=None)\nfeedmod.fetch(s, k, channel='')\n"), [("", 1), ("", 2)])   # an empty channel is no channel
        for fine in ('feedmod.fetch(s, k, channel="wolf")\n', "feedmod.fetch(s, k, channel=ctx.channel)\n", "feed.verify_and_parse(p, sig, source=s, trusted=k, **guards)\n",
                     "fetch(s, k)\n", "other.fetch(s, k)\n", "feedmod.parse(p, source=s, key_id=i)\n",
                     "def verify_and_parse(p, sig):\n    return 1\nverify_and_parse(p, sig)\n"):            # feed.py's own call of its own function
            with self.subTest(source=fine):
                self.assertEqual(reads(fine), [])
        # an expression deeper than the recursion limit, as setup.py has (and no deeper than that needs: Python's own parser gives up on a much
        # deeper one, at a depth that differs by system)
        deep = "x = " + " + ".join(["'a'"] * (sys.getrecursionlimit() + 200)) + "\nfeedmod.fetch(s, k)\n"
        self.assertEqual(reads(deep), [("", 2)])
        with self.assertRaises(SystemExit) as stop:
            reads("feedmod.fetch(s, k)\ndef broken(:\n")
        self.assertIn("cannot be read as Python", str(stop.exception))
        self.assertEqual(reads("def broken(:\n"), [])                                # a file that names neither the module nor a reader is not parsed at all

    def test_a_moved_address_or_data_file_stops_the_bake(self):
        tree = self.tree()
        cmd = tree / "terminal" / "strata_cli" / "update_cmd.py"
        cmd.write_bytes(cmd.read_bytes().replace(b"DEFAULT_FEED = ", b"DEFAULT_FEED: str = "))
        self.stops(tree, "terminal/strata_cli/update_cmd.py")
        tree = self.tree()
        shutil.rmtree(tree / "terminal" / "data" / "experimental-speed-projection")
        self.stops(tree, "experimental-speed-projection")
        tree = self.tree()
        nemo = tree / "terminal" / "data" / "nemochonk-sources.json"
        nemo.write_text(json.dumps({**json.loads(nemo.read_text(encoding="utf-8")), "sources": [{"base": "https://www.modelscope.cn/x"}]}), encoding="utf-8")
        self.stops(tree, "nowhere to download from")

    def test_a_switch_of_the_third_partys_packs_that_upstream_renamed_stops_the_bake(self):
        for name, key in (("nemochonk-sources.json", "chips_released"), ("nemochonk-sources.json", "chips_sources"), ("glimmer-sources.json", "kujirachan_gsq_repo"),
                          ("glimmer-sources.json", "kujirachan_unsloth_revision")):
            with self.subTest(key=key):
                tree = self.tree()
                path = tree / "terminal" / "data" / name
                doc = json.loads(path.read_text(encoding="utf-8"))
                doc["renamed_" + key] = doc.pop(key)
                path.write_text(json.dumps(doc), encoding="utf-8")
                self.stops(tree, f"terminal/data/{name} has no '{key}' to set: upstream changed the file's switches")

    def test_a_sources_rule_writes_values_and_chooses_hosts(self):
        hub, mirror = {"base": "https://huggingface.co/x"}, {"base": "https://www.modelscope.cn/x"}
        raw = json.dumps({"note": "n", "extra_released": True, "extra_sources": [hub], "sources": [hub, mirror]}).encode()

        def switched(rule: dict, data: bytes = raw) -> dict:
            return json.loads(fr._switch_sources(data, rule, "x-sources.json"))
        off = {"extra_released": False, "extra_sources": []}
        self.assertEqual(switched({"set": off, "keep_hosts": ["huggingface.co"]}), {"note": "n", **off, "sources": [hub]})
        self.assertEqual(switched({"keep_hosts": ["huggingface.co"]}), {"note": "n", "extra_released": True, "extra_sources": [hub], "sources": [hub]})
        self.assertEqual(switched({"set": off}), {"note": "n", **off, "sources": [hub, mirror]})
        bare = json.dumps({"note": "n", "repo": "a/b"}).encode()                     # a file with no list of sources (glimmer-sources.json): values can be written ...
        self.assertEqual(switched({"set": {"repo": ""}}, bare), {"note": "n", "repo": ""})
        for rule in ({"keep_hosts": ["huggingface.co"]}, {"set": {"repo": ""}, "keep_hosts": ["huggingface.co"]}, {"set": {"sources": []}}):
            with self.subTest(rule=rule), self.assertRaises(SystemExit) as stop:     # ... and a rule about its sources is a rule on a file that changed
                switched(rule, bare)
            self.assertIn("has no list of sources any more", str(stop.exception))
        with self.assertRaises(SystemExit) as stop:
            switched({"set": {"repo": ""}, "keep_hosts": ["huggingface.co"]})
        self.assertIn("has no 'repo' to set", str(stop.exception))
        with self.assertRaises(SystemExit) as stop:
            switched({"set": {"repo": ""}}, b"[]")
        self.assertIn("is not a JSON object", str(stop.exception))

    def test_a_row_that_breaks_a_program_stops_the_bake(self):
        # package.replace may name a Python file (the help of `strata install`). A row whose new text ends the string early leaves a file that
        # does not compile: the bake says so and writes nothing. Without the check it wrote the file, and the package's own start found it.
        rows = self.train["package"]["replace"]
        old, new = rows[CLI][0]
        broken = {**rows, CLI: [[old, new.replace("--family inkling-2-mini", '"--family inkling-2-mini"')]]}
        tree = self.tree()
        self.stops(tree, CLI + " is not valid Python after the train's package.replace rows (line ", "nothing was written", train=self.with_package(replace=broken))
        with self.assertRaises(SystemExit) as stop:
            fr._compiles("x.py", b"def broken(:\n", "after the train's package.replace rows")
        self.assertEqual(str(stop.exception), "x.py is not valid Python after the train's package.replace rows (line 1: invalid syntax); nothing was written")
        self.assertIn(CLI, self.bake(tree))                                          # the same tree bakes with the train's own rows

    def test_a_releases_page_that_moved_or_a_second_one_stops_the_bake(self):
        tree = self.tree()
        page = tree / PAGE_FILE
        page.write_bytes(page.read_bytes().replace(b'RELEASES_URL = "https://', b'RELEASES_URL: str = "https://'))
        self.stops(tree, 'bake expected `RELEASES_URL = "https://github.com/kingdonb/Strata/releases"` once in ' + PAGE_FILE + " and found it 0 times",
                   "update RELEASES_PAGE_SITE in tools/fork/fork_release.py")
        tree = self.tree()                                                           # the whole list of releases, named in one more place
        append(tree / "terminal" / "strata_cli" / "update_cmd.py", '\nHELP = "Other versions: https://github.com/Niko1221/Strata/releases."\n')
        self.stops(tree, "terminal/strata_cli/update_cmd.py still names the repository's whole releases page after the bake", ROLLING_PAGE)
        tree = self.tree()                                                           # the same page written with a slash at its end
        append(tree / "terminal" / "strata_cli" / "update_cmd.py", '\nHELP = "Other versions: https://github.com/Niko1221/Strata/releases/"\n')
        self.stops(tree, "terminal/strata_cli/update_cmd.py still names the repository's whole releases page after the bake", ROLLING_PAGE)
        tree = self.tree()                                                           # a release's own files and a tag's page are not the whole list
        append(tree / "terminal" / "strata_cli" / "update_cmd.py", '\nNOTES = "https://github.com/Niko1221/Strata/releases/tag/v0.2.35"\n')
        self.assertIn("terminal/strata_cli/update_cmd.py", self.bake(tree))

    def test_a_latest_release_address_written_in_another_way_stops_the_bake(self):
        tree = self.tree()
        append(tree / "terminal" / "strata_cli" / "update_cmd.py", '\nNOTES = "https://github.com/Niko1221/Strata/releases/latest"\n')   # no /download: the rewrite leaves it
        self.stops(tree, "terminal/strata_cli/update_cmd.py still names a releases/latest address")

    def test_a_data_file_without_a_ruling_stops_the_bake(self):
        tree = self.tree()
        (tree / "terminal" / "data" / "qwen5-sources.json").write_text(json.dumps({"released": True, "sources": [{"base": "https://huggingface.co/x"}]}), encoding="utf-8")
        self.stops(tree, "the wolf train has no ruling on terminal/data/qwen5-sources.json")
        tree = self.tree()
        (tree / "terminal" / "data" / "quant_quality" / "v2").mkdir()
        (tree / "terminal" / "data" / "quant_quality" / "v2" / "agent.txt").write_text("x\n", encoding="utf-8")     # a kept folder gets a new file
        self.stops(tree, "has no ruling on terminal/data/quant_quality/v2/agent.txt", "tools/fork/trains/wolf.json")   # ... and where the ruling goes
        tree = self.tree()
        (tree / "terminal" / "data" / "gguf_fingerprints.json").unlink()
        self.stops(tree, "keeps terminal/data/gguf_fingerprints.json, which is not a file of the checkout")
        tree = self.tree()                                                           # the same tree passes with the file ruled on
        (tree / "terminal" / "data" / "qwen5-sources.json").write_text("{}", encoding="utf-8")
        self.assertIn("terminal/data/qwen5-sources.json (removed)", self.bake(tree, train=self.with_package(remove=self.train["package"]["remove"] + ["terminal/data/qwen5-sources.json"])))

    def test_a_guide_whose_example_changed_stops_the_bake(self):
        tree = self.tree()
        guide = tree / GUIDE
        guide.write_bytes(guide.read_bytes().replace(b"strata launch --plan --family qwen --model q2_0  ", b"strata launch --plan --family qwen --model iq3_xxs  "))
        self.stops(tree, "bake expected `strata launch --plan --family qwen --model q2_0", f"once in {GUIDE} and found it 0 times")
        tree = self.tree()
        append(tree / GUIDE, "\nstrata launch --family qwen --model q2_0 --context 64k --restart --no-tui\n")
        self.stops(tree, f"once in {GUIDE} and found it 2 times")
        tree = self.tree()                                                           # a new example of upstream's that no row rewrites
        append(tree / GUIDE, "\nOr the smaller one: `strata launch --family hy4-flash --model SQ-64`.\n")
        self.stops(tree, f"{GUIDE} is part of the package and still tells the reader to run `--family hy4-flash`")
        tree = self.tree()
        append(tree / "docs" / "MANAGEMENT_PROTOCOL.md", "\nstrata launch --family=ornith\n")   # the package's other doc is read too
        self.stops(tree, "docs/MANAGEMENT_PROTOCOL.md is part of the package and still tells the reader to run `--family=ornith`")
        tree = self.tree()                                                           # without the rows the tree's own guide stops the bake: the check does not lean on them
        self.stops(tree, "still tells the reader to run `--family qwen` (4 such command(s))", train=self.with_package(replace={}))
        self.stops(tree, "which is not a file the bake writes", train=self.with_package(replace={"docs/WOLF.md": [["a", "b"]]}))
        tree = self.tree()                                                           # the same for a row of a program's file: the help of `strata install`
        cli = tree / CLI
        cli.write_bytes(cli.read_bytes().replace(b"e.g. --family qwen --model Q2_0 --yes", b"e.g. --family qwen --model IQ3_XXS --yes"))
        self.stops(tree, "bake expected `options passed to setup.py, e.g. --family qwen --model Q2_0 --yes` once in " + CLI + " and found it 0 times")

    def test_a_policy_module_that_is_not_this_tools_own_is_refused(self):
        tree = self.tree()
        (tree / fr.POLICY_MODULE).write_text("HOOK_SITES = ()\n", encoding="utf-8")
        self.stops(tree, "differs from this tool's own terminal/strata_control/train_policy.py")
        (tree / fr.POLICY_MODULE).unlink()
        self.stops(tree, "a train's Terminal needs the policy module")

    def test_a_table_of_hook_places_that_is_wrong_stops_the_bake(self):
        line, retired = train_policy.hook_line("retired"), "terminal/strata_control/retired.py"
        tree = self.tree()
        real = fr._hook_sites(tree)
        self.assertEqual([rel for rel, _, _ in real], list(hook_files()))
        for sites, words in (([real[0], real[0]], "twice or outside the checkout"),
                             ([("../x.py", "eof", line)], "twice or outside the checkout"),
                             ([(retired, "eof", line.replace("globals())", "globals("))], "terminal/strata_control/retired.py is not valid Python with the train's hook line in it"),
                             ([(retired, "middle", line)], 'this tool knows "eof" and "before_main"'),
                             ([(retired, "eof", "print('no policy call')")], "is not one line that calls train_policy")):
            with self.subTest(words=words), mock.patch.object(fr, "_hook_sites", lambda _tree, sites=sites: sites):
                self.stops(tree, words)

    def test_a_train_that_both_changes_and_leaves_out_a_file_stops_the_bake(self):
        tree = self.tree()
        package = self.train["package"]
        self.stops(tree, "the wolf train both changes and leaves out terminal/data/hy4-sources.json",
                   train=self.with_package(remove=package["remove"] + ["terminal/data/hy4-sources.json"]))

    def test_a_hook_line_that_lands_inside_a_string_stops_the_bake(self):
        # a script template after the real guard, with a guard line of its own at the left edge: the hook line goes before the LAST such line
        tree = self.tree()
        append(tree / "terminal" / "setup.py", '\nTEMPLATE = """\nimport sys\n' + MAIN_GUARD + '\n    sys.exit(0)\n"""\n')
        compile((tree / "terminal" / "setup.py").read_bytes(), "setup.py", "exec", dont_inherit=True)   # the file is valid Python, with and without the line
        self.stops(tree, "the hook line in terminal/setup.py is not top-level code (it landed inside a string or a block); nothing was written")
        line = train_policy.hook_line("retired")
        live = b"x = 1\n" + line.encode() + b"\n"
        self.assertIsNone(fr._hook_problem("f.py", live, line))
        self.assertIsNone(fr._hook_problem("f.py", live.replace(b"\n", b"\r\n"), line))
        self.assertIn("not top-level code", fr._hook_problem("f.py", b'T = """\n' + line.encode() + b'\n"""\n', line))
        self.assertIn("not top-level code", fr._hook_problem("f.py", b"if DEBUG: \\\n" + line.encode() + b"\n", line))   # a continued line: the hook is the if's body
        self.assertIn("0 times", fr._hook_problem("f.py", b"x = 1\n", line))
        self.assertIn("2 times", fr._hook_problem("f.py", live + line.encode() + b"\n", line))
        self.assertIn("is not valid Python", fr._hook_problem("f.py", b"def broken(:\n" + line.encode() + b"\n", line))
        other = "from strata_control import train_policy  # an import of upstream's own, elsewhere in the file"
        self.assertIn("not top-level code", fr._hook_problem("f.py", other.encode() + b'\nT = """\n' + line.encode() + b'\n"""\n', line))

    def test_hook_lines_are_inserted_where_the_contract_says(self):
        line = train_policy.hook_line("retired")
        self.assertEqual(fr._insert_hook(b"a = 1\n", "eof", line, "f.py"), b"a = 1\n" + line.encode() + b"\n")
        self.assertEqual(fr._insert_hook(b"a = 1", "eof", line, "f.py"), b"a = 1\n" + line.encode() + b"\n")
        self.assertEqual(fr._insert_hook(b"a = 1\r\n", "eof", line, "f.py"), b"a = 1\r\n" + line.encode() + b"\r\n")
        two = b'if __name__ == "__main__":\n    pass\nx = 1\nif __name__ == "__main__":\n    main()\n'
        self.assertEqual(fr._insert_hook(two, "before_main", line, "f.py"),
                         b'if __name__ == "__main__":\n    pass\nx = 1\n' + line.encode() + b'\nif __name__ == "__main__":\n    main()\n')
        for raw, where, bad_line in ((b"x = 1\n", "before_main", line), (b"    if __name__ == \"__main__\":\n", "before_main", line), (b"x\n", "middle", line),
                                     (b"x\n", "eof", "two\nlines train_policy"), (b"x\n", "eof", "print('no policy call')"),
                                     (fr._insert_hook(b"x\n", "eof", line, "f.py"), "eof", line)):
            with self.subTest(where=where, line=bad_line[:20]), self.assertRaises(SystemExit):
                fr._insert_hook(raw, where, bad_line, "f.py")

    # ---- the size ruling (docs/WOLF.md, "After an upstream sync"): a build upstream adds, and one it takes away
    ACME_ABOUT = "a made-up build from a made-up repository, added the way upstream would under a new constant"

    def edited(self, tree: Path, rel: str, edits) -> None:
        path = tree / rel
        text = path.read_text(encoding="utf-8")
        for old, new in edits:
            self.assertEqual(text.count(old), 1, old)
            text = text.replace(old, new)
        path.write_text(text, encoding="utf-8")

    def test_a_made_up_build_on_a_public_list_stops_the_bake(self):
        """A made-up build added to NemoChonk's BUILDS only, with no about entry, the way upstream would do it under a new constant: the bake stops and
        names the build and the family, and writes nothing."""
        tree = self.tree()
        self.edited(tree, "terminal/strata_control/nemochonk_family.py",
                    [('BUILDS = OFFICIAL_BUILDS + CHIPS_BUILDS\n',
                      'ACME_BUILDS = ("Acme-Ultra",)                     # a made-up build from a made-up repository (acme-co/NemoChonk-ACME), added the way upstream would\n'
                      'BUILDS = OFFICIAL_BUILDS + CHIPS_BUILDS + ACME_BUILDS\n')])
        self.stops(tree, "Acme-Ultra", "nemochonk", 'add it to "sizes" or "sizes_left_out"')

    def test_a_made_up_build_of_glimmer_and_of_inkling_stop_the_bake(self):
        """The same for Muse-Glimmer (a new constant on the public lists, with its about entry) and for Inkling-2-Mini (the fit module's ORDER and the
        family module's about table): each tree's bake stops and names the build and the family."""
        tree = self.tree()
        self.edited(tree, "terminal/strata_control/glimmer_family.py",
                    [('BUILDS = GSQ_BUILDS + UNSLOTH_PRIMARY_BUILDS + META_BUILDS + KUJIRACHAN_GSQ_BUILDS + KUJIRACHAN_UNSLOTH_PRIMARY_BUILDS\n',
                      'ACME_BUILDS = ("Acme-Ultra",)                     # a made-up build from a made-up repository (acme-co/Muse-Glimmer-ACME), added the way upstream would\n'
                      'BUILDS = GSQ_BUILDS + UNSLOTH_PRIMARY_BUILDS + META_BUILDS + KUJIRACHAN_GSQ_BUILDS + KUJIRACHAN_UNSLOTH_PRIMARY_BUILDS + ACME_BUILDS\n'),
                     ('ALL_BUILDS = GSQ_BUILDS + UNSLOTH_BUILDS + META_BUILDS + KUJIRACHAN_GSQ_BUILDS + KUJIRACHAN_UNSLOTH_BUILDS\n',
                      'ACME_BUILD_ABOUT = {"Acme-Ultra": "' + self.ACME_ABOUT + '"}\n'
                      'ALL_BUILDS = GSQ_BUILDS + UNSLOTH_BUILDS + META_BUILDS + KUJIRACHAN_GSQ_BUILDS + KUJIRACHAN_UNSLOTH_BUILDS + ACME_BUILDS\n'),
                     ('BUILD_CREDIT = {', 'BUILD_ABOUT.update(ACME_BUILD_ABOUT)\nBUILD_CREDIT = {')])
        self.stops(tree, "Acme-Ultra", "glimmer")
        tree = self.tree()
        self.edited(tree, "terminal/strata_control/inkling_fit.py",
                    [('ORDER = (*STRATA_ORDER, *OFFERED_GGUF_ORDER)                      # what is offered, in display order',
                      'BUILDS["Acme-Ultra"] = {"file": "Inkling-2-Mini-Acme-Ultra.gguf", "footprint_gb": 21.0, "format": "gguf"}    # a made-up build from a made-up repository (acme-co/Inkling-2-Mini-ACME), added the way upstream would\n'
                      'ORDER = (*STRATA_ORDER, *OFFERED_GGUF_ORDER, "Acme-Ultra")         # what is offered, in display order')])
        self.edited(tree, "terminal/strata_control/inkling_family.py",
                    [('    "UD-Q4_K_XL": "Unsloth Dynamic ~4.5-bit GGUF: high-quality GGUF for 16–24 GiB GPUs or hybrid RAM (basic support); DFlash 2 drafter",\n}',
                      '    "UD-Q4_K_XL": "Unsloth Dynamic ~4.5-bit GGUF: high-quality GGUF for 16–24 GiB GPUs or hybrid RAM (basic support); DFlash 2 drafter",\n'
                      '    "Acme-Ultra": "' + self.ACME_ABOUT + '",\n}')])
        self.stops(tree, "Acme-Ultra", "inkling-2-mini")

    def test_a_size_upstream_no_longer_has_stops_the_bake(self):
        """A size the policy offers that upstream's module no longer has under that name (NemoChonk's Compact renamed in every table): the bake stops and
        names the size and the family."""
        tree = self.tree()
        self.edited(tree, "terminal/strata_control/nemochonk_family.py",
                    [('OFFICIAL_BUILDS = ("Ultra", "Compact")', 'OFFICIAL_BUILDS = ("Ultra", "Small")'),
                     ('    "Compact": "NemoChonk-Nano-95B-A7B-Compact.strata",\n', '    "Small": "NemoChonk-Nano-95B-A7B-Compact.strata",\n'),
                     ('    "Compact": "the small build', '    "Small": "the small build')])
        self.stops(tree, "Compact", "nemochonk", 'no longer has', 'take it out of "sizes"')

    def test_the_size_comparison_reads_the_trees_own_modules_with_another_strata_control_imported(self):
        """The bake reads the family modules in a child process of its own (-I -B): a strata_control already imported in the bake's process -- this
        checkout's, or one a test imported first -- must not answer for the tree that is baked."""
        import strata_control.nemochonk_family                                    # the checkout's own module, now in sys.modules
        self.assertEqual(sys.modules["strata_control.nemochonk_family"].__file__, str(REPO / "terminal" / "strata_control" / "nemochonk_family.py"))
        tree = self.tree()
        self.edited(tree, "terminal/strata_control/glimmer_family.py",
                    [('BUILDS = GSQ_BUILDS + UNSLOTH_PRIMARY_BUILDS + META_BUILDS + KUJIRACHAN_GSQ_BUILDS + KUJIRACHAN_UNSLOTH_PRIMARY_BUILDS\n',
                      'ACME_BUILDS = ("Acme-Ultra",)                     # a made-up build from a made-up repository (acme-co/Muse-Glimmer-ACME), added the way upstream would\n'
                      'BUILDS = GSQ_BUILDS + UNSLOTH_PRIMARY_BUILDS + META_BUILDS + KUJIRACHAN_GSQ_BUILDS + KUJIRACHAN_UNSLOTH_PRIMARY_BUILDS + ACME_BUILDS\n'),
                     ('ALL_BUILDS = GSQ_BUILDS + UNSLOTH_BUILDS + META_BUILDS + KUJIRACHAN_GSQ_BUILDS + KUJIRACHAN_UNSLOTH_BUILDS\n',
                      'ACME_BUILD_ABOUT = {"Acme-Ultra": "' + self.ACME_ABOUT + '"}\n'
                      'ALL_BUILDS = GSQ_BUILDS + UNSLOTH_BUILDS + META_BUILDS + KUJIRACHAN_GSQ_BUILDS + KUJIRACHAN_UNSLOTH_BUILDS + ACME_BUILDS\n'),
                     ('BUILD_CREDIT = {', 'BUILD_ABOUT.update(ACME_BUILD_ABOUT)\nBUILD_CREDIT = {')])
        self.stops(tree, "Acme-Ultra", "glimmer")


# ---------------------------------------------------------------------------------------------- the bake without --train

class BakeWithoutTrain(Scratch):
    def test_it_gives_exactly_todays_result(self):
        ours, reference = make_tree(self.folder("ours"), self.train), make_tree(self.folder("reference"), self.train)
        self.assertEqual(snapshot(ours), snapshot(reference))
        changed = fr.bake(ours, force=True)
        self.assertEqual(changed, todays_bake(reference))
        self.assertEqual(snapshot(ours), snapshot(reference))
        after = snapshot(ours)
        # the expected strings of the mbp.rtx train, kept here so that a change of the reference above cannot hide a change of the bake
        self.assertIn(b'DEFAULT_FEED = "https://github.com/kingdonb/Strata/releases/latest/download/strata-feed.json"', after["terminal/strata_cli/update_cmd.py"])
        self.assertIn(b'FEED="${STRATA_FEED:-https://github.com/kingdonb/Strata/releases/latest/download}"', after["tools/packaging/install.sh"])
        self.assertIn(b"else { 'https://github.com/kingdonb/Strata/releases/latest/download' }", after["tools/packaging/install.ps1"])
        self.assertEqual([k["key_id"] for k in json.loads(after[fr.KEYS_FILE])["keys"]], [UPSTREAM_KEY, MBP_RTX_KEY])
        before = snapshot(make_tree(self.folder("pristine"), self.train))
        guide = before[GUIDE].decode("utf-8")
        self.assertIn("https://github.com/Niko1221/Strata/releases/latest/download/install.sh", guide)
        self.assertEqual(after[GUIDE].decode("utf-8"), guide.replace("Niko1221/Strata", "kingdonb/Strata"))     # a reinstall stays on the fork
        for rel in ("terminal/setup.py", "terminal/tools/strata_mcp.py", "terminal/strata_control/updater.py",
                    "terminal/strata_control/retired.py", "terminal/strata_cli/handover.py", *(r for r in before if r.startswith("terminal/data/"))):
            self.assertEqual(after[rel], before[rel], rel)                           # none of a train's rewrites
        self.assertIn(b'channel: str = "stable"', after["terminal/strata_control/updater.py"])
        self.assertNotIn(fr.POLICY_FILE, after)
        self.assertFalse(any(fr.HOOK_MARK in data for rel, data in after.items() if rel != fr.POLICY_MODULE))
        self.assertEqual(set(after), set(before))

    def test_the_command_prints_todays_lines(self):
        ours, reference = make_tree(self.folder("ours"), self.train), make_tree(self.folder("reference"), self.train)
        code, out = run_main("bake", ours, "--force")
        self.assertEqual((code, out.splitlines()), (0, ["baked " + name for name in todays_bake(reference)]))
        with self.assertRaises(SystemExit):
            run_main("bake", ours, "--force", "--pub", self.pub)                     # --pub belongs to a train

    def test_a_checkout_baked_for_a_train_is_refused_before_anything_is_written(self):
        tree = make_tree(self.folder("wolf"), self.train)
        self.bake(tree)
        before = snapshot(tree)
        with self.assertRaises(SystemExit) as stop:
            fr.bake(tree, force=True)                                                # it used to add the mbp.rtx key first and stop afterwards
        self.assertIn("was baked for a release train", str(stop.exception))
        self.assertEqual(snapshot(tree), before)
        self.assertNotIn(MBP_RTX_KEY.encode(), before[fr.KEYS_FILE])


# ---------------------------------------------------------------------------------------------- carry

class Carry(Scratch):
    def carried(self, **kw):
        out = self.folder("carry")
        return out, fr.carry(self.up_feed, self.up_sig, "v9.9.9", out, trusted=trusted_of(self.upstream_key), **kw)

    def test_a_train_carries_only_its_shapes_on_every_system(self):
        out, done = self.carried(train=self.train)
        self.assertEqual(sorted(p.name for p in out.iterdir()), ["shapes"])           # no engine folder, no drafters folder
        entries = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((out / "shapes").glob("*.entry.json"))]
        self.assertEqual(sorted({e["shape"] for e in entries}), ["glimmer", "inkling2", "nemochonk"])
        self.assertEqual(len(entries), 9)
        self.assertEqual(sorted({e["platform"] for e in entries}), ["linux-x86_64", "macos-arm64", "windows-x86_64"])
        urls = sorted(e["url"] for e in entries)
        self.assertIn(NEW_RELEASE + "strata-nemochonk-0.9.9-macos-arm64-metal.tar.gz", urls)                         # relative: made absolute with the tag
        self.assertIn(NEW_RELEASE + "strata-glimmer-0.9.9-linux-x86_64-cuda-cuda13.tar.gz", urls)                     # relative like upstream v0.2.38's glimmer entries
        self.assertIn(OLD_RELEASE + "strata-inkling-0.9.9-linux-x86_64-cuda-cuda13.tar.gz", urls)                     # absolute: as upstream wrote it
        self.assertEqual(sorted(done["shapes"]), sorted(u.rsplit("/", 1)[1] for u in urls))
        self.assertEqual((done["engine"], done["drafters"], done["skipped"]), ([], [], []))
        self.assertEqual(done["carried"], {"cascade3": 0, "glimmer": 3, "inkling2": 3, "nemochonk": 3})
        self.assertEqual(done["left_out"], {"engine": 3, "drafters": 2, "shapes": {"hy4": 3, "ling32": 3, "q4_lite": 3}, "members": ["control", "dsv41"]})
        self.assertEqual((done["train"], done["upstream_sequence"]), ("wolf", 160))
        original = {e["url"].rsplit("/", 1)[-1]: e for e in upstream_document()["shape_engines"]["packages"]}
        for e in entries:                                                            # upstream's sizes and SHA-256, untouched
            self.assertEqual({k: v for k, v in e.items() if k != "url"}, {k: v for k, v in original[e["url"].rsplit("/", 1)[1]].items() if k != "url"})

    def test_a_train_without_mac_engines_skips_them(self):
        out, done = self.carried(train={**self.train, "feed": {**self.train["feed"], "mac_engines": False}})
        self.assertEqual(len(list((out / "shapes").glob("*.entry.json"))), 6)
        self.assertEqual(sorted(done["skipped"]), ["glimmer macos-arm64 metal 0.9.9", "inkling2 macos-arm64 metal 0.9.9", "nemochonk macos-arm64 metal 0.9.9"])

    def test_without_a_train_it_is_todays_carry(self):
        out, done = self.carried(skip_platforms=("macos-arm64",))
        self.assertEqual(list(done), ["engine", "drafters", "shapes", "skipped", "upstream_sequence"])
        self.assertEqual(sorted(p.name for p in out.iterdir()), ["drafters", "engine", "shapes"])
        self.assertEqual((len(done["engine"]), len(done["drafters"]), len(done["shapes"]), len(done["skipped"])), (2, 2, 12, 7))
        self.assertEqual(sorted({json.loads(p.read_text())["shape"] for p in (out / "shapes").glob("*.entry.json")}), sorted(SHAPES))
        _, default = self.carried()
        self.assertEqual(default, done)                                              # the default is still "no Mac engines"

    def test_a_feed_that_upstreams_key_did_not_sign_is_refused(self):
        out = self.folder("carry")
        with self.assertRaises(feedmod.FeedError):
            fr.carry(self.up_feed, self.up_sig, "v9.9.9", out, train=self.train, trusted=trusted_of(self.key))
        with self.assertRaises(feedmod.FeedError):
            fr.carry(self.up_feed, self.up_sig, "v9.9.9", out, train=self.train)      # the tree's own keys: upstream's real key did not sign this either
        self.assertEqual(list(out.rglob("*.entry.json")), [])

    def test_a_shape_upstream_no_longer_lists_stops_the_carry_and_leaves_no_entry_file(self):
        feed, sig = write_signed(self.folder("up"), upstream_document(without_shape="nemochonk"), self.upstream_key)
        out = self.folder("carry")
        with self.assertRaises(SystemExit) as stop:
            fr.carry(feed, sig, "v9.9.9", out, train=self.train, trusted=trusted_of(self.upstream_key))
        self.assertIn("no engine for the shape nemochonk", str(stop.exception))
        self.assertEqual(list(out.rglob("*.entry.json")), [])                        # the inkling entries were read by then; none was written
        fr.carry(self.up_feed, self.up_sig, "v9.9.9", out, train=self.train, trusted=trusted_of(self.upstream_key))   # so the same folder takes the next run

    def test_a_file_name_upstream_lists_twice_stops_the_carry(self):
        document = upstream_document()
        twin = dict(document["shape_engines"]["packages"][0], backend="hip", variant="")     # another build under the same file name
        document["shape_engines"]["packages"].append(twin)
        feed, sig = write_signed(self.folder("up"), document, self.upstream_key)
        out = self.folder("carry")
        with self.assertRaises(SystemExit) as stop:
            fr.carry(feed, sig, "v9.9.9", out, train=self.train, trusted=trusted_of(self.upstream_key))
        self.assertIn("twice: one entry file would replace the other", str(stop.exception))
        self.assertEqual(list(out.rglob("*.entry.json")), [])

    def test_a_folder_with_entries_of_an_earlier_run_is_refused(self):
        out, _ = self.carried(train=self.train)
        with self.assertRaises(SystemExit):
            fr.carry(self.up_feed, self.up_sig, "v9.9.9", out, train=self.train, trusted=trusted_of(self.upstream_key))

    def test_a_trains_carry_is_refused_in_a_baked_checkout(self):
        # a baked checkout trusts the train's key too, so "signed by a key this tree trusts" would no longer mean "signed by upstream"
        baked = self.folder("bakedroot")
        (baked / fr.POLICY_FILE).parent.mkdir(parents=True)
        (baked / fr.POLICY_FILE).write_text("{}", encoding="utf-8")
        out = self.folder("carry")
        with mock.patch.object(fr, "ROOT", baked), self.assertRaises(SystemExit) as stop:
            fr.carry(self.up_feed, self.up_sig, "v9.9.9", out, train=self.train)
        self.assertIn("run it from a checkout that was not baked", str(stop.exception))
        self.assertEqual(list(out.rglob("*")), [])


# ---------------------------------------------------------------------------------------------- sequence, tag, plan

class SequenceTagPlan(Scratch):
    def test_the_sequence_of_a_train_sits_above_the_other_trains(self):
        self.assertEqual(run_main("sequence", "--upstream-feed", self.up_feed, "-n", "3"), (0, "160003\n"))              # unchanged
        self.assertEqual(run_main("sequence", "--upstream-feed", self.up_feed, "-n", "999"), (0, "160999\n"))
        self.assertEqual(run_main("sequence", "--upstream-feed", self.up_feed, "-n", "3", "--train", "wolf"), (0, "160503\n"))
        self.assertEqual(run_main("sequence", "--upstream-feed", self.up_feed, "-n", "499", "--train", "wolf"), (0, "160999\n"))
        self.assertEqual(run_main("sequence", "--upstream-feed", self.up_feed, "-n", "0", "--train", "wolf"), (0, "160500\n"))   # a rehearsal's
        # above the mbp.rtx train's numbers on the same base for as long as that train's N stays below the offset: the plain command still takes N up
        # to 999, and from 500 on its numbers are this train's (the two feeds differ by channel and key, so no machine takes one for the other)
        self.assertLess(160 * 1000 + (self.train["sequence_offset"] - 1), fr.train_sequence(self.train, 160, 0))
        self.assertEqual(160 * 1000 + self.train["sequence_offset"], fr.train_sequence(self.train, 160, 0))
        self.assertLess(fr.train_sequence(self.train, 160, 499), 161 * 1000)
        for argv in (("-n", "500", "--train", "wolf"), ("-n", "-1", "--train", "wolf"), ("-n", "0"), ("-n", "1000")):
            with self.subTest(argv=argv), self.assertRaises(SystemExit):
                run_main("sequence", "--upstream-feed", self.up_feed, *argv)
        with self.assertRaises(SystemExit) as stop:
            run_main("sequence", "--upstream-feed", self.up_feed, "-n", "0")
        self.assertEqual(str(stop.exception), "N is 1 to 999")

    def test_a_wolf_tag_is_read_and_anything_else_is_refused(self):
        code, out = run_main("tag", "v0.2.35-wolf.3")
        self.assertEqual(code, 0)
        self.assertEqual(dict(line.split("=", 1) for line in out.splitlines()),
                         {"tag": "v0.2.35-wolf.3", "train": "wolf", "upstream_version": "0.2.35", "upstream_tag": "v0.2.35", "n": "3", "channel": "wolf",
                          "repository": "kingdonb/Strata", "rolling_tag": "wolf", "rolling_url": ROLLING, "public_key": "tools/packaging/fork/wolf-feed-key.pub.json"})
        self.assertEqual(fr.parse_tag("v0.2.13.1-wolf.12")["upstream_tag"], "v0.2.13.1")
        self.assertEqual(fr.parse_tag("v10.0.20-wolf.499")["upstream_tag"], "v10.0.20")
        for bad in ("v0.2.35-mbp.rtx.1", "v0.2.35", "wolf", "v0.2.35-wolf", "v0.2.35-wolf.0", "v0.2.35-wolf.500", "v0.2.35-wolf.03", "v0.2.35-wolf.3 ",
                    "0.2.35-wolf.3", "v0.2-wolf.3", "v0.2.35-fox.1", "v0.2.35-WOLF.1", "v0.2.35-wolf.1; rm -rf /", "v0.2.35-wolf.1\nx=1", "",
                    "v00.2.35-wolf.1", "v0.02.35-wolf.1", "v0.2.035-wolf.1", "v0.2.13.01-wolf.1"):     # a leading zero names an upstream tag that does not exist
            with self.subTest(tag=bad), self.assertRaises(SystemExit):
                fr.parse_tag(bad)
        self.assertEqual(fr.parse_tag("v0.2.35-wolf.0", rehearsal=True)["n"], 0)
        with self.assertRaises(SystemExit):
            fr.parse_tag("v0.2.35-wolf.1", {**self.train, "tag_suffix": "fox"})

    def tree_at(self, version: str) -> Path:
        tree = self.folder("version")
        (tree / "terminal" / "strata_cli").mkdir(parents=True)
        (tree / "terminal" / "strata_cli" / "__init__.py").write_text(f'SCHEMA_VERSION = 1\nPRODUCT_VERSION = "{version}"\n', encoding="utf-8")
        return tree

    def test_a_tag_on_a_stale_base_stops_early(self):
        self.assertEqual(fr.product_version(REPO), re.search(r'PRODUCT_VERSION = "([^"]+)"', (ROOT / "strata_cli" / "__init__.py").read_text()).group(1))
        self.assertEqual(run_main("tag", "v0.2.35-wolf.3", "--tree", self.tree_at("0.2.35"))[0], 0)
        with self.assertRaises(SystemExit) as stop:
            run_main("tag", "v0.2.35-wolf.3", "--tree", self.tree_at("0.2.34"))
        self.assertIn("0.2.34", str(stop.exception))
        with self.assertRaises(SystemExit):
            fr.product_version(self.folder("empty"))

    def keyed(self, key_file: Path | None = None):
        """The tool looking at a repository that has the train's public key file (a throwaway key, or `key_file`). The real file is the owner's to
        make and commit, so no test may lean on it being there or not."""
        root = self.folder("keyed")
        (root / self.train["public_key"]).parent.mkdir(parents=True)
        shutil.copyfile(key_file or self.pub, root / self.train["public_key"])
        return mock.patch.object(fr, "ROOT", root)

    def plan(self, **kw) -> dict:
        base = {"event": "push", "ref_type": "branch", "ref_name": "wolf-release/try", "tree": self.tree_at("0.2.35")}
        with self.keyed():
            return fr.plan(self.train, **{**base, **kw})

    def test_a_pushed_tag_is_a_release_and_anything_else_a_rehearsal(self):
        release = self.plan(ref_type="tag", ref_name="v0.2.35-wolf.2", repository="kingdonb/Strata")
        self.assertEqual((release["release"], release["tag"], release["upstream_tag"], release["n"]), (True, "v0.2.35-wolf.2", "v0.2.35", 2))
        branch = self.plan()
        self.assertEqual((branch["release"], branch["tag"], branch["n"]), (False, "v0.2.35-wolf.0", 0))
        by_hand = self.plan(event="workflow_dispatch", input_tag="v0.2.35-wolf.0")
        self.assertEqual((by_hand["release"], by_hand["tag"], by_hand["n"]), (False, "v0.2.35-wolf.0", 0))
        on_a_tag = self.plan(event="workflow_dispatch", ref_type="tag", ref_name="v0.2.35-wolf.2")                    # a run by hand on a tag still publishes nothing ...
        self.assertEqual((on_a_tag["release"], on_a_tag["tag"], on_a_tag["n"]), (False, "v0.2.35-wolf.0", 0))        # ... and does not take the tag's number
        for kw in ({"ref_type": "tag", "ref_name": "v0.2.35-wolf.0"}, {"ref_type": "tag", "ref_name": "v0.2.34-wolf.1"},
                   {"ref_type": "tag", "ref_name": "v0.2.35-wolf.1", "repository": "someone/Strata"}, {"event": "workflow_dispatch", "input_tag": "v0.2.34-wolf.0"},
                   {"event": "workflow_dispatch", "input_tag": "main"}):
            with self.subTest(**kw), self.assertRaises(SystemExit):
                self.plan(**kw)

    def test_a_rehearsal_is_always_n_0(self):
        # with a real N a rehearsal's folder would carry that release's name, file names and sequence, signed with a throwaway key
        for kw in ({"event": "workflow_dispatch", "input_tag": "v0.2.35-wolf.7"}, {"input_tag": "v0.2.35-wolf.1"},
                   {"event": "workflow_dispatch", "input_tag": " v0.2.35-wolf.499 ", "input_mac": "true"}):
            with self.subTest(**kw), self.assertRaises(SystemExit) as stop:
                self.plan(**kw)
            self.assertIn("a rehearsal is always N = 0", str(stop.exception))
        with self.assertRaises(SystemExit) as stop:
            run_main("plan", "--train", "wolf", "--tree", self.tree_at("0.2.35"), "--event", "workflow_dispatch", "--ref-type", "branch", "--ref-name", "main",
                     "--input-tag", "v0.2.35-wolf.3")
        self.assertIn("names release 3", str(stop.exception))

    def test_a_release_without_the_trains_public_key_stops_at_the_plan(self):
        # the build jobs (a Mac runner among them) start after the plan: a release that cannot be baked must stop here
        tree, empty = self.tree_at("0.2.35"), self.folder("nokey")
        release = {"event": "push", "ref_type": "tag", "ref_name": "v0.2.35-wolf.1", "repository": "kingdonb/Strata", "tree": tree}
        with mock.patch.object(fr, "ROOT", empty):
            with self.assertRaises(SystemExit) as stop:
                fr.plan(self.train, **release)
            self.assertIn("the wolf train has no public key yet: tools/packaging/fork/wolf-feed-key.pub.json is missing", str(stop.exception))
            self.assertIn("feed_tool.py keygen", str(stop.exception))
            rehearsal = fr.plan(self.train, event="push", ref_type="branch", ref_name="wolf-release/try", tree=tree)   # it brings a throwaway key of its own
            self.assertEqual((rehearsal["release"], rehearsal["n"]), (False, 0))
            self.assertFalse(fr.plan(self.train, event="workflow_dispatch", ref_type="branch", ref_name="main", tree=tree, input_mac="true")["release"])
        with self.keyed(REPO / "tools" / "packaging" / "fork" / "feed-key.pub.json"), self.assertRaises(SystemExit) as stop:
            fr.plan(self.train, **release)                                           # the other train's key under this train's name
        self.assertIn("is the mbp.rtx train's key", str(stop.exception))
        with self.keyed():
            self.assertTrue(fr.plan(self.train, **release)["release"])

    def test_the_mac_row_is_built_for_a_release_or_on_request_only(self):
        mac = {"os": "macos-15", "target": "darwin-arm64", "platform": "macos-arm64"}
        linux = {"os": "ubuntu-24.04", "target": "linux-x86_64", "platform": "linux-x86_64"}
        self.assertEqual(self.plan()["control_matrix"], [linux])                                                      # a rehearsal branch push: never a Mac runner
        self.assertEqual(self.plan(event="workflow_dispatch")["control_matrix"], [linux])
        self.assertEqual(self.plan(event="workflow_dispatch", input_mac="false")["control_matrix"], [linux])
        self.assertEqual(self.plan(event="workflow_dispatch", input_mac="true")["control_matrix"], [linux, mac])
        self.assertEqual(self.plan(ref_type="tag", ref_name="v0.2.35-wolf.1")["control_matrix"], [linux, mac])
        self.assertEqual(self.plan(input_mac="")["mac"], False)

    def test_the_plan_is_printed_as_lines_a_workflow_step_can_append_to_its_outputs(self):
        with self.keyed():
            code, out = run_main("plan", "--train", "wolf", "--tree", self.tree_at("0.2.35"), "--event", "push", "--ref-type", "tag", "--ref-name", "v0.2.35-wolf.4",
                                 "--repository", "kingdonb/Strata", "--input-tag", "", "--input-mac", "")
        lines = dict(line.split("=", 1) for line in out.splitlines())
        self.assertEqual(code, 0)
        self.assertEqual((lines["release"], lines["tag"], lines["upstream_tag"], lines["n"], lines["rolling_tag"], lines["rolling_url"], lines["mac"]),
                         ("true", "v0.2.35-wolf.4", "v0.2.35", "4", "wolf", ROLLING, "true"))
        self.assertEqual([row["os"] for row in json.loads(lines["control_matrix"])], ["ubuntu-24.04", "macos-15"])
        self.assertTrue(all(re.fullmatch(r"[a-z_]+=[^\n]*", line) for line in out.splitlines()))
        with self.assertRaises(SystemExit):
            fr.output_lines({"tag": "a\nb=c"})


# ---------------------------------------------------------------------------------------------- audit and notes

class Release(Scratch):
    """A whole release folder made the way the workflow makes it: a baked tree, packed Control archives, a carried and signed feed."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.tree = make_tree(cls.tmp, cls.train, "baked")
        fr.bake(cls.tree, force=True, train=cls.train, pub=cls.pub)
        # What the audit says of one archive depends on the archive's bytes alone, and most cases here change the feed and leave the two archives
        # as they are. So the baked tree is packed once, and each archive is read once: a second audit of the same bytes gets the same lines.
        real, heard = fr._audit_archive, {}

        def read_once(archive, train, key_id, policy_bytes, policy, say):
            known = (archive.name, fr._sha256(archive), key_id, policy_bytes)
            if known not in heard:
                heard[known] = []
                real(archive, train, key_id, policy_bytes, policy, heard[known].append)
            for line in heard[known]:
                say(line)
        patch = mock.patch.object(fr, "_audit_archive", read_once)
        patch.start()
        cls.addClassCleanup(patch.stop)
        cls.packed = cls.tmp / "packed"
        cls.packed.mkdir()
        folder = cls.terminal(cls, cls.tmp / "unpacked")
        for platform in ("linux-x86_64", "macos-arm64"):
            feed_tool.pack_control(folder, cls.packed, version="0.9.9", platform=platform, url_prefix="")
        shutil.rmtree(folder)
        cls.good = cls.build(cls, "good")

    def terminal(self, parent: Path, keys: bytes | None = None, policy: bool | bytes = True, unbaked: tuple = (), without: tuple = (),
                 extra: dict | None = None) -> Path:
        """An unpacked Terminal laid out as package_terminal.py lays it out: the baked tree's terminal/ at the top, docs/ in it. `unbaked` names
        the files to take as upstream wrote them, `without` the files to leave out, `extra` files to write ({path: bytes})."""
        folder = parent / "terminal"
        shutil.copytree(self.tree / "terminal", folder)
        shutil.copytree(self.tree / "docs", folder / "docs")
        for rel in unbaked:
            (folder / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile((REPO if rel.startswith("docs/") else ROOT) / rel, folder / rel)
        for rel in without:
            (folder / rel).unlink()
        for rel, data in (extra or {}).items():
            (folder / rel).parent.mkdir(parents=True, exist_ok=True)
            (folder / rel).write_bytes(data)
        if keys is not None:
            (folder / "strata_control" / "update_keys.json").write_bytes(keys)
        if not policy:
            (folder / "strata_control" / "train_policy.json").unlink()
        elif policy is not True:
            (folder / "strata_control" / "train_policy.json").write_bytes(policy)
        return folder

    def build(self, name: str, *, sign_key: dict | None = None, channel: str = "wolf", n: int = 3, sequence: int | None = None, hy4: bool = False,
              engine: bool = False, drafter: bool = False, expires: int | None = None, keys: bytes | None = None, policy: bool | bytes = True,
              unbaked: tuple = (), without: tuple = (), extra: dict | None = None, platforms: tuple = ("linux-x86_64", "macos-arm64"), own: tuple = ()) -> Path:
        """`own` names engines the fork built itself (OWN_CASCADE3, OWN_GLIMMER): packed into the carry folder and copied into the release folder,
        as the publish job does before it builds the feed."""
        work = Path(tempfile.mkdtemp(prefix=name + "-", dir=self.tmp))
        release, control, carried = work / "release", work / "build" / "control", work / "carry"
        control.mkdir(parents=True)
        if keys is None and policy is True and not (unbaked or without or extra):    # the baked tree as it is: the archives packed for the class
            for platform in platforms:
                for packed in self.packed.glob(f"strata-control-0.9.9-{platform}.tar.gz*"):
                    shutil.copyfile(packed, control / packed.name)
        else:
            folder = Release.terminal(self, work, keys, policy, unbaked, without, extra)
            for platform in platforms:
                feed_tool.pack_control(folder, control, version="0.9.9", platform=platform, url_prefix="")
            shutil.rmtree(folder)                                                    # the archives hold it now
        fr.carry(self.up_feed, self.up_sig, "v9.9.9", carried, train=self.train, trusted=trusted_of(self.upstream_key))
        more, own_files = {}, {}
        for shape, program, platform, backend, variant, version in own:
            archive = f"{program}-{version}-{platform}-{backend}{'-' + variant if variant else ''}.tar.gz"
            own_files[archive] = f"the fork's own build {archive}".encode()
            entry = {**engine_entry(shape, platform, backend, variant, version, archive), "size": len(own_files[archive]), "sha256": hashlib.sha256(own_files[archive]).hexdigest()}
            (carried / "shapes" / (archive + ".entry.json")).write_text(json.dumps(entry), encoding="utf-8")
        upstream = upstream_document()
        if hy4:
            one = next(e for e in upstream["shape_engines"]["packages"] if e["shape"] == "hy4")
            (carried / "shapes" / "strata-hy4.entry.json").write_text(json.dumps(one), encoding="utf-8")
        if engine:
            (work / "engine").mkdir()
            (work / "engine" / "e.entry.json").write_text(json.dumps(upstream["engine"]["packages"][0]), encoding="utf-8")
            more["engine_dir"] = work / "engine"
        if drafter:
            (work / "drafters").mkdir()
            (work / "drafters" / "d.entry.json").write_text(json.dumps(upstream["drafters"]["packages"][0]), encoding="utf-8")
            more["drafters_dir"] = work / "drafters"
        feed_tool.build_feed(release, key=sign_key or self.key, sequence=fr.train_sequence(self.train, 160, n) if sequence is None else sequence, channel=channel,
                             control_dir=control, shapes_dir=carried / "shapes", expires_days=expires, **more)
        for archive in control.glob("strata-control-*.tar.gz"):
            shutil.copyfile(archive, release / archive.name)
        for installer in ("install.sh", "install.ps1"):
            shutil.copyfile(self.tree / "tools" / "packaging" / installer, release / installer)
        for archive, data in own_files.items():
            (release / archive).write_bytes(data)
        return release

    def copy(self, name: str) -> Path:
        release = Path(tempfile.mkdtemp(prefix=name + "-", dir=self.tmp)) / "release"
        shutil.copytree(self.good, release)
        return release

    def resigned(self, name: str, edit) -> Path:
        """The good folder with its feed changed by `edit(document)` and signed again with the train's key: what only the audit's own reading can catch."""
        release = self.copy(name)
        document = json.loads((release / "strata-feed.json").read_text(encoding="utf-8"))
        edit(document)
        write_signed(release, document, self.key)
        return release

    def problems(self, release: Path, n: int | None = 3, pub: Path | None = None) -> list[str]:
        return fr.audit(release, self.train, pub or self.pub, self.up_feed, n=n)

    def one_problem(self, release: Path, words: str, **kw) -> None:
        found = self.problems(release, **kw)
        self.assertTrue(any(words in line for line in found), f"no problem line says {words!r}: {found}")

    def said(self, found: list[str], *words: str) -> None:
        """One problem line holds all of `words`."""
        self.assertTrue(any(all(w in line for w in words) for line in found), f"no problem line says {words!r}: {found}")


def engine_of(document: dict, shape: str, platform: str) -> dict:
    return next(e for e in document["shape_engines"]["packages"] if e["shape"] == shape and e["platform"] == platform)


class Audit(Release):
    def test_a_good_release_folder_passes(self):
        self.assertEqual(self.problems(self.good), [])
        self.assertEqual(self.problems(self.good, n=None), [])
        self.assertEqual(sorted(p.name for p in self.good.iterdir()),
                         ["install-manifest.txt", "install.ps1", "install.sh", "strata-control-0.9.9-linux-x86_64.tar.gz", "strata-control-0.9.9-macos-arm64.tar.gz",
                          "strata-feed.json", "strata-feed.json.sig"])
        doc = json.loads((self.good / "strata-feed.json").read_text(encoding="utf-8"))
        self.assertEqual(sorted(set(doc) - fr.FEED_HEADER), ["control", "shape_engines"])
        self.assertEqual((doc["channel"], doc["sequence"], doc["expires_at"]), ("wolf", 160503, None))
        code, out = run_main("audit", self.good, "--train", "wolf", "--pub", self.pub, "--upstream-feed", self.up_feed, "-n", "3")
        self.assertEqual(code, 0)
        self.assertTrue(out.startswith("ok: "))
        self.assertEqual(self.problems(self.resigned("resigned", lambda document: None)), [])   # the helper below changes nothing by itself

    def test_the_forks_own_engines_are_files_of_the_release(self):
        """Cascade-3 is the fork's alone. Glimmer is upstream's, and for one card the fork's own build stands beside upstream's package: both are in
        the feed, the fork's as a plain file name with a higher version, and both own archives are in the folder, whole."""
        with source_at("0.9.9"):
            good = self.build("own", own=(OWN_CASCADE3, OWN_GLIMMER))
            self.assertEqual(self.problems(good), [])
            doc = json.loads((good / "strata-feed.json").read_text(encoding="utf-8"))
            card = [e for e in doc["shape_engines"]["packages"] if (e["shape"], e["platform"], e["backend"], e["variant"]) == OWN_GLIMMER[0:1] + OWN_GLIMMER[2:5]]
            self.assertEqual(sorted((e["version"], e["url"]) for e in card), [("0.9.9", NEW_RELEASE + "strata-glimmer-0.9.9-linux-x86_64-cuda-cuda13.tar.gz"),
                                                                              ("0.9.9.1", "strata-glimmer-0.9.9.1-linux-x86_64-cuda-cuda13.tar.gz")])
            self.assertEqual(sum(e["shape"] == "glimmer" for e in doc["shape_engines"]["packages"]), len(SYSTEMS) + 1)   # upstream's for every system, and the one more
            self.assertEqual(sorted(p.name for p in good.iterdir() if "glimmer" in p.name or "cascade3" in p.name),
                             ["strata-cascade3-0.9.9-linux-x86_64-cuda-cuda13.tar.gz", "strata-glimmer-0.9.9.1-linux-x86_64-cuda-cuda13.tar.gz"])
            loaded = feedmod.verify_and_parse((good / "strata-feed.json").read_bytes(), (good / "strata-feed.json.sig").read_bytes(), source="x",
                                              trusted={self.key["key_id"]: base64.b64decode(self.key["public"])}, channel="wolf")
            self.assertEqual(max((feedmod.version_key(p.version), p.url) for p in loaded.shape_engines if p.shape == "glimmer" and p.platform == "linux-x86_64" and p.variant == "cuda13")[1],
                             "strata-glimmer-0.9.9.1-linux-x86_64-cuda-cuda13.tar.gz")       # the newest for that card is the fork's
            for archive in ("strata-glimmer-0.9.9.1-linux-x86_64-cuda-cuda13.tar.gz", "strata-cascade3-0.9.9-linux-x86_64-cuda-cuda13.tar.gz"):
                with self.subTest(archive=archive):
                    for label, change, words in (("gone", lambda path: path.unlink(), "is named by the feed and is not in"),
                                                 ("short", lambda path: path.write_bytes(b"cut"), "bytes and the feed says"),
                                                 ("other", lambda path: path.write_bytes(bytes(reversed(path.read_bytes()))), "does not have the SHA-256")):
                        broken = Path(tempfile.mkdtemp(prefix=label + "-", dir=self.tmp)) / "release"
                        shutil.copytree(good, broken)
                        change(broken / archive)
                        found = self.problems(broken)
                        self.assertEqual(len(found), 1, found)
                        self.said(found, archive, words)

    def test_a_build_of_the_forks_own_that_the_train_does_not_make_is_refused(self):
        windows = ("glimmer", "strata-glimmer", "windows-x86_64", "cuda", "cuda13", "0.9.9.1")
        with source_at("0.9.9"):
            self.one_problem(self.build("othercard", own=(windows,)), "is not a build the wolf train makes itself")
            self.one_problem(self.build("otherbuild", own=(OWN_GLIMMER[:5] + ("0.9.7.1",),)), "from another build")        # numbered after another source
            self.one_problem(self.build("samenumber", own=(OWN_GLIMMER[:5] + ("0.9.10",),)), "from another build")        # no part of the fork's own
            # an engine of a shape the fork builds nothing of is upstream's, and upstream's is named where upstream published it
            self.one_problem(self.build("othershape", own=(("inkling2", "strata-inkling", "linux-x86_64", "cuda", "cuda13", "0.9.9.1"),)), "a carried engine is named where upstream published it")
        with source_at("0.9.8"):                                                     # the source is behind upstream's package: the fork's number would be below it
            self.one_problem(self.build("below", own=(OWN_GLIMMER[:5] + ("0.9.8.1",),)), "is not above upstream's package for the same card")
        with source_at(None):
            self.one_problem(self.build("nosource", own=(OWN_GLIMMER,)), "no version this tool can read")
        self.assertEqual(fr.engine_source_version(REPO), re.search(r"^project\(strata VERSION (\S+) ", (REPO / fr.ENGINE_CMAKE).read_text(encoding="utf-8"), re.M).group(1))
        self.assertIsNone(fr.engine_source_version(self.tmp))                        # a folder that is no checkout

    def test_the_audit_reads_the_archive_itself(self):
        # what the audit takes out of an archive: paths from the folder that has strata.py, the files it asked for, and every member's name
        archive = self.good / "strata-control-0.9.9-linux-x86_64.tar.gz"
        inside, members = fr._archive_files(archive, ("strata_control/train_policy.py", "setup.py", "no/such.py"), ("data",))
        self.assertEqual(inside["strata_control/train_policy.py"], (self.tree / fr.POLICY_MODULE).read_bytes())
        self.assertEqual(inside["setup.py"], (self.tree / "terminal" / "setup.py").read_bytes())
        self.assertNotIn("no/such.py", inside)
        self.assertEqual(sorted(m for m in inside if m.startswith("data/")), [rel[len("terminal/"):] for rel in data_files(self.tree)])
        for rel in hook_files():
            self.assertIn(rel[len("terminal/"):], members)
        self.assertIn("docs/TERMINAL_LAUNCH.md", members)
        nested = self.folder("nested")                                               # the same Terminal one folder down, as package_terminal.py's own archive has it
        (nested / "in" / "strata-terminal-0.9.9").mkdir(parents=True)
        for rel in ("strata.py", "strata_control/retired.py", "data/gguf_fingerprints.json"):
            (nested / "in" / "strata-terminal-0.9.9" / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(self.tree / "terminal" / rel, nested / "in" / "strata-terminal-0.9.9" / rel)
        shutil.make_archive(str(nested / "t"), "zip", nested / "in")
        inside, members = fr._archive_files(nested / "t.zip", ("strata_control/retired.py",), ("data",))
        self.assertEqual(sorted(inside), ["data/gguf_fingerprints.json", "strata_control/retired.py"])
        self.assertEqual(sorted(members), ["data/gguf_fingerprints.json", "strata.py", "strata_control/retired.py"])
        (nested / "in" / "strata-terminal-0.9.9" / "strata.py").unlink()
        shutil.make_archive(str(nested / "u"), "zip", nested / "in")
        with self.assertRaises(ValueError):
            fr._archive_files(nested / "u.zip", ("strata_control/retired.py",))

    def test_a_terminal_of_the_train_would_read_it_and_one_of_another_train_would_not(self):
        payload, sig = (self.good / "strata-feed.json").read_bytes(), (self.good / "strata-feed.json.sig").read_bytes()
        wolf_keys = {k["key_id"]: base64.b64decode(k["public"]) for k in json.loads((self.tree / fr.KEYS_FILE).read_text(encoding="utf-8"))["keys"]}
        loaded = feedmod.verify_and_parse(payload, sig, source="x", trusted=wolf_keys, channel="wolf")
        self.assertEqual((loaded.key_id, len(loaded.engine), len(loaded.drafters), len(loaded.models)), (self.key["key_id"], 0, 0, 0))
        self.assertEqual(sorted({p.shape for p in loaded.shape_engines}), ["glimmer", "inkling2", "nemochonk"])
        with self.assertRaises(feedmod.FeedError):
            feedmod.verify_and_parse(payload, sig, source="x", trusted=wolf_keys, channel="stable")                    # an mbp.rtx or upstream Terminal's channel
        with self.assertRaises(feedmod.FeedError):
            feedmod.verify_and_parse(payload, sig, source="x", trusted=signing.load_trusted_keys(environ={}))          # ... and its keys

    def test_a_feed_signed_with_another_key_is_refused(self):
        other = signing.generate_key()
        self.one_problem(self.build("otherkey", sign_key=other), "signed with the key")
        other_pub = write_public(self.tmp / "other.pub.json", other)
        self.one_problem(self.good, "signed with the key", pub=other_pub)             # the right feed, the wrong public key given
        tampered = self.copy("tampered")
        feed = tampered / "strata-feed.json"
        feed.write_bytes(feed.read_bytes().replace(b'"sequence": 160503', b'"sequence": 160504'))
        self.one_problem(tampered, "signature does not hold")
        (tampered / "strata-feed.json.sig").write_text("not json", encoding="utf-8")
        self.one_problem(tampered, "not a signature file")
        with self.assertRaises(SystemExit):
            self.problems(self.good, pub=REPO / "tools" / "packaging" / "fork" / "feed-key.pub.json")                  # the mbp.rtx key is never a train's

    def test_the_wrong_channel_sequence_or_an_expiry_is_refused(self):
        self.one_problem(self.build("stable", channel="stable"), "channel is 'stable'")
        self.one_problem(self.build("mbp", sequence=160003), "sequence is 160003", n=None)                             # the mbp.rtx train's range
        self.one_problem(self.build("next", sequence=161503), "sequence is 161503", n=None)
        self.one_problem(self.good, "sequence is 160503", n=4)                                                        # not this tag's release
        self.one_problem(self.build("expires", expires=30), "expires")
        rehearsal = self.build("rehearsal", n=0)
        self.assertEqual(self.problems(rehearsal, n=0), [])
        self.one_problem(rehearsal, "sequence is 160500", n=None)                                                     # a rehearsal's number is in no release's range

    def test_anything_but_control_and_the_trains_engines_is_refused(self):
        found = self.problems(self.build("hy4", hy4=True))
        self.said(found, "shape 'hy4'")
        self.said(found, "'strata-hy4'")
        found = self.problems(self.build("engine", engine=True))
        self.said(found, "member 'engine'")
        self.said(found, "'strata-engine'")
        found = self.problems(self.build("drafter", drafter=True))
        self.said(found, "member 'drafters'")
        self.said(found, "'qwen'")

    def test_an_engine_that_is_not_where_upstream_published_it_is_refused(self):
        def edit(document: dict) -> None:
            for shape, platform, url in (
                    ("inkling2", "linux-x86_64", "https://example.com/Niko1221/Strata/releases/download/v9.9.8/{name}"),          # another host
                    ("inkling2", "macos-arm64", "https://github.com/someone/Strata/releases/download/v9.9.8/{name}"),             # a repository the policy does not allow
                    ("inkling2", "windows-x86_64", "https://github.com/Niko1221/Strata/releases/download/v1.0.0/{name}"),         # upstream's repository, another release
                    ("nemochonk", "linux-x86_64", "https://github.com/kingdonb/Strata/releases/download/v9.9.9/{name}"),          # an allowed repository that is not upstream's
                    ("nemochonk", "macos-arm64", "https://github.com/Niko1221/Strata/releases/download/v9.9.9/../v9.9.9/{name}"),
                    ("nemochonk", "windows-x86_64", "https://github.com/Niko1221/Strata/releases/download/v9.9.9/{name}?download=1")):
                e = engine_of(document, shape, platform)
                e["url"] = url.format(name=e["url"].rsplit("/", 1)[1])
        found = self.problems(self.resigned("moved", edit))
        self.said(found, "the engine inkling2 linux-x86_64", "a carried engine is named where upstream published it")
        self.said(found, "the engine inkling2 macos-arm64", "is in the repository someone/Strata, which a Terminal of the train does not download from")
        self.said(found, "the engine inkling2 windows-x86_64", "is not where upstream's feed has that file", OLD_RELEASE + "strata-inkling-0.9.9-windows-x86_64-cuda-cuda13.tar.gz")
        self.said(found, "the engine nemochonk linux-x86_64", "is not where upstream's feed has that file", "https://github.com/Niko1221/Strata/releases/download/<the release>/")
        self.said(found, "the engine nemochonk macos-arm64", "an empty or a dot part")
        self.said(found, "the engine nemochonk windows-x86_64", "something after the file name")
        self.assertEqual(len([line for line in found if "is not an entry of upstream's feed" in line]), 0)   # every one of them is still upstream's file

    def test_an_engine_that_is_not_upstreams_entry_is_refused(self):
        def edit(document: dict) -> None:
            engine_of(document, "inkling2", "linux-x86_64")["sha256"] = "0" * 64
            engine_of(document, "inkling2", "macos-arm64")["size"] += 1
            engine_of(document, "inkling2", "windows-x86_64")["manifest_sha256"] = "1" * 64
            other = engine_of(document, "nemochonk", "linux-x86_64")
            other["url"] = other["url"].rsplit("/", 1)[0] + "/engine-for-nemochonk.tar.gz"            # a file name upstream does not list, and the policy does not allow
            renamed = engine_of(document, "nemochonk", "windows-x86_64")
            renamed["url"] = NEW_RELEASE + "strata-nemochonk-0.9.9-macos-arm64-metal.tar.gz"       # a file name upstream lists, with another entry's fields
        found = self.problems(self.resigned("changed", edit))
        for platform in ("linux-x86_64", "macos-arm64", "windows-x86_64"):
            self.said(found, f"the engine inkling2 {platform}", "is not an entry of upstream's feed")
        self.said(found, "the engine nemochonk linux-x86_64", "is the file engine-for-nemochonk.tar.gz, which the train's policy does not let a Terminal download")
        self.said(found, "the engine nemochonk linux-x86_64 cuda cuda13 (engine-for-nemochonk.tar.gz) is not an entry of upstream's feed")
        self.said(found, "the engine nemochonk windows-x86_64", "is not an entry of upstream's feed")
        self.assertFalse(any("nemochonk macos-arm64" in line for line in found), found)   # the one entry left alone

    def test_a_feed_with_a_hole_or_a_system_too_many_is_refused(self):
        def edit(document: dict) -> None:
            engines = document["shape_engines"]["packages"]
            engines.remove(engine_of(document, "nemochonk", "macos-arm64"))
            engines.append(dict(engine_of(document, "inkling2", "linux-x86_64")))    # the same engine twice: the Terminal's own parser refuses that
            controls = document["control"]["packages"]
            controls.append(dict(controls[0], platform="windows-x86_64", url="strata-control-0.9.9-windows-x86_64.tar.gz"))
            controls[0]["url"] = "control/" + controls[0]["url"]
        found = self.problems(self.resigned("hole", edit))
        self.said(found, "the feed has a Control for macos-arm64 and no nemochonk engine for it")
        self.said(found, "a Terminal would refuse the feed", "twice")
        self.said(found, "the feed has a Control for windows-x86_64, which is not a system the wolf train builds")
        self.said(found, "the feed's Control package is at 'control/strata-control-0.9.9-linux-x86_64.tar.gz': it must be a plain file name")

        def empty(document: dict) -> None:
            document["shape_engines"]["packages"] = []
            document["control"]["packages"] = []
        found = self.problems(self.resigned("empty", empty))
        self.said(found, "the feed lists no shape engines")
        self.said(found, "the feed lists no Control package")
        self.said(found, "the feed has no Control for linux-x86_64, which the wolf train builds")
        self.said(found, "the feed has no Control for macos-arm64, which the wolf train builds")

    def test_a_release_without_a_control_the_train_builds_is_refused_and_a_rehearsal_is_not(self):
        # published like this, the rolling release would lose its Mac archive and Mac installs would stop
        linux_only = self.build("linuxonly", platforms=("linux-x86_64",))
        found = self.problems(linux_only)
        self.assertEqual([line for line in found if "macos-arm64" in line], ["the feed has no Control for macos-arm64, which the wolf train builds: installs on that system would stop"])
        self.assertEqual(len(found), 1, found)
        self.one_problem(linux_only, "the feed has no Control for macos-arm64", n=None)                               # any release number
        rehearsal = self.build("linuxrehearsal", platforms=("linux-x86_64",), n=0)                                    # a rehearsal builds the Mac row on request only
        self.assertEqual(self.problems(rehearsal, n=0), [])
        mac_only = self.build("maconly", platforms=("macos-arm64",), n=0)                                             # ... and its Linux row always
        self.assertEqual(self.problems(mac_only, n=0), ["the feed has no Control for linux-x86_64, which the wolf train builds: installs on that system would stop"])

    def test_a_missing_changed_or_stray_archive_is_refused(self):
        missing = self.copy("missing")
        (missing / "strata-control-0.9.9-macos-arm64.tar.gz").unlink()
        self.one_problem(missing, "strata-control-0.9.9-macos-arm64.tar.gz is named by the feed and is not in")
        changed = self.copy("changed")
        archive = changed / "strata-control-0.9.9-linux-x86_64.tar.gz"
        raw = bytearray(archive.read_bytes())
        raw[-1] ^= 0xFF
        archive.write_bytes(bytes(raw))                                              # the same size, other bytes
        self.one_problem(changed, "does not have the SHA-256")
        archive.write_bytes(bytes(raw) + b"x")
        self.one_problem(changed, "bytes and the feed says")
        stray = self.copy("stray")
        shutil.copyfile(stray / "strata-control-0.9.9-linux-x86_64.tar.gz", stray / "strata-control-0.9.8-linux-x86_64.tar.gz")
        self.one_problem(stray, "the feed does not name it")
        manifest = self.copy("manifest")
        text = (manifest / "install-manifest.txt").read_text(encoding="utf-8")
        (manifest / "install-manifest.txt").write_text(text.splitlines()[0] + "\n", encoding="utf-8")
        self.one_problem(manifest, "install-manifest.txt does not list")
        (manifest / "install-manifest.txt").unlink()
        self.one_problem(manifest, "install-manifest.txt is missing")
        empty = self.copy("nofeed")
        (empty / "strata-feed.json").unlink()
        self.assertEqual(len(self.problems(empty)), 1)

    def test_an_archive_that_is_not_the_trains_is_refused(self):
        keys = json.loads((self.tree / fr.KEYS_FILE).read_text(encoding="utf-8"))
        keys["keys"].append(json.loads((REPO / "tools" / "packaging" / "fork" / "feed-key.pub.json").read_text(encoding="utf-8"))["keys"][0])
        self.one_problem(self.build("mbpkey", keys=json.dumps(keys).encode()), "trusts the mbp.rtx train's key")
        self.one_problem(self.build("upstreamonly", keys=(REPO / fr.KEYS_FILE).read_bytes()), "trusts the keys")       # an unbaked Terminal: it would refuse the feed
        self.one_problem(self.build("nopolicy", policy=False), "carries no train policy")
        wider = json.loads((REPO / self.train["policy"]).read_text(encoding="utf-8"))
        wider["excluded"] = []
        self.one_problem(self.build("widerpolicy", policy=json.dumps(wider).encode()), "carries a policy that is not this tree's")
        unbaked = ("strata_cli/update_cmd.py", *(rel[len("terminal/"):] for rel, _, _ in fr.CHANNEL_SITES))
        found = self.problems(self.build("unbaked", unbaked=unbaked))
        self.said(found, f"does not read its updates from {ROLLING}")
        for rel in unbaked[1:]:                                                      # every place the channel is written, not the updater's alone
            self.said(found, "strata-control-0.9.9-linux-x86_64.tar.gz does not follow the wolf feed channel in " + rel)
        unhooked = [rel for rel in unbaked if "terminal/" + rel in hook_files()]     # none today; a place the table gains later loses its hook here too
        self.assertEqual(len(found), 2 * (len(unbaked) + len(unhooked)), found)      # the same lines for the Mac's archive, and nothing else
        self.one_problem(self.build("notarchive", extra={"strata.py.txt": b"x"}, without=("strata.py",)), "cannot be read as a Control archive (ValueError: no strata.py at its top)")

    def test_an_archive_that_sends_a_person_to_the_whole_list_of_releases_is_refused(self):
        # the releases page a Terminal names: upstream's own file, and the file as the other train's bake leaves it (the fork's whole list)
        packed = PAGE_FILE[len("terminal/"):]
        baked = (self.tree / PAGE_FILE).read_bytes()
        self.assertEqual(baked.count(f'RELEASES_URL = "{ROLLING_PAGE}"'.encode()), 1)
        whole = baked.replace(f'RELEASES_URL = "{ROLLING_PAGE}"'.encode(), b'RELEASES_URL = "https://github.com/kingdonb/Strata/releases"')
        for name, change in (("upstreampage", {"unbaked": (packed,)}), ("wholelist", {"extra": {packed: whole}}), ("nopagefile", {"without": (packed,)})):
            with self.subTest(case=name):
                found = self.problems(self.build(name, **change))
                for archive in ("strata-control-0.9.9-linux-x86_64.tar.gz", "strata-control-0.9.9-macos-arm64.tar.gz"):
                    self.assertIn(f"{archive} does not send a person to {ROLLING_PAGE} for another package ({packed})", found)
                self.assertEqual(len(found), 2, found)

    def test_an_archive_whose_policy_nothing_reads_is_refused(self):
        # the policy file alone enforces nothing: the module reads it, and the one-line hooks make upstream's files ask the module
        first = hook_files()[0][len("terminal/"):]
        found = self.problems(self.build("nomodule", without=("strata_control/train_policy.py",), unbaked=(first, "setup.py")))
        self.said(found, "strata-control-0.9.9-linux-x86_64.tar.gz has no policy module (strata_control/train_policy.py)")
        self.said(found, "strata-control-0.9.9-macos-arm64.tar.gz has no policy module (strata_control/train_policy.py)")
        self.said(found, f"strata-control-0.9.9-linux-x86_64.tar.gz has no train policy hook in {first}: ")
        self.said(found, "strata-control-0.9.9-linux-x86_64.tar.gz has no train policy hook in setup.py: the hook line is not immediately before the last")
        self.assertEqual(len(found), 6, found)
        module = (self.tree / fr.POLICY_MODULE).read_bytes()
        found = self.problems(self.build("othermodule", extra={"strata_control/train_policy.py": module + b"\nHOOK_SITES = ()\n"}))
        self.said(found, "carries a policy module that is not this tree's terminal/strata_control/train_policy.py")
        self.assertEqual(len(found), 2, found)

    def test_every_hooked_file_of_the_table_is_looked_for_in_the_archive(self):
        # one build, every place of the table: a hooked file that is not in the archive, each named in a line of its own
        files = [rel[len("terminal/"):] for rel in hook_files()]
        found = self.problems(self.build("nohookedfiles", without=tuple(files)))
        for rel in files:
            self.said(found, "strata-control-0.9.9-linux-x86_64.tar.gz has no train policy hook in " + rel + ": the file is not in the archive")
        self.assertGreaterEqual(len(found), 2 * len(files), found)

    def test_a_hook_line_that_cannot_run_is_refused_in_the_archive(self):
        # the line is where the table says, immediately before the last `if __name__ == "__main__":` line, and both are text inside a string
        setup = (self.tree / "terminal" / "setup.py").read_bytes()
        line, guard = train_policy.hook_line("setup").encode(), MAIN_GUARD.encode()
        newline = b"\r\n" if b"\r\n" in setup else b"\n"
        self.assertEqual(setup.count(line + newline + guard), 1)
        dead = setup.replace(line + newline, b"") + newline.join((b"", b'TEMPLATE = """', line, guard, b"    main()", b'"""', b""))
        self.assertIsNone(train_policy.site_problem_in(dead.decode("utf-8"), next(s for s in train_policy.HOOK_SITES if s["hook"] == "setup")))   # by its text the place looks right
        compile(dead, "setup.py", "exec", dont_inherit=True)                         # ... and the file is valid Python
        found = self.problems(self.build("deadhook", extra={"setup.py": dead}))
        self.said(found, "has no train policy hook in setup.py: the hook line in setup.py is not top-level code")
        self.assertEqual(len(found), 2, found)

    def test_package_data_and_docs_that_are_not_the_trains_are_refused_in_the_archive(self):
        found = self.problems(self.build("data", unbaked=("data/draft_vocab.bin", "data/qwen4-sources.json", "data/nemochonk-sources.json", "data/glimmer-sources.json",
                                                                "data/experimental-speed-projection/README.md", "docs/TERMINAL_LAUNCH.md"),
                                         without=("data/hy4-sources.json",), extra={"data/qwen5-sources.json": b'{"released": true}', "data/quant_quality/v2/agent.txt": b"x\n"}))
        name = "strata-control-0.9.9-linux-x86_64.tar.gz"
        self.said(found, name + " still carries data/draft_vocab.bin, which the wolf train leaves out")
        self.said(found, name + " still carries data/experimental-speed-projection/README.md, which the wolf train leaves out")
        self.said(found, name + " carries data/qwen5-sources.json, which the wolf train has no ruling on")
        self.said(found, name + " carries data/quant_quality/v2/agent.txt, which the wolf train has no ruling on")
        self.said(found, name + " does not carry data/qwen4-sources.json with its download sources switched")            # upstream's file: released, with sources
        self.said(found, name + " does not carry data/hy4-sources.json with its download sources switched")              # no file: its readers expect it
        self.said(found, name + " does not carry data/nemochonk-sources.json with its download sources switched")        # upstream's file: a third party's packs switched on
        self.said(found, name + " does not carry data/glimmer-sources.json with its download sources switched")          # upstream's file: a third party's addresses
        self.said(found, name + " carries docs/TERMINAL_LAUNCH.md, which tells the reader to run `--family qwen`")
        self.assertEqual(len(found), 18, found)

    def test_an_installer_on_a_latest_release_is_refused(self):
        for installer in ("install.sh", "install.ps1"):
            unbaked = self.copy("unbaked")
            shutil.copyfile(REPO / "tools" / "packaging" / installer, unbaked / installer)                             # upstream's own file
            found = self.problems(unbaked)
            self.assertTrue(any(f"{installer} does not read from {ROLLING}" in line for line in found), found)
            self.assertTrue(any(f"{installer} names a releases/latest address" in line for line in found), found)
        gone = self.copy("gone")
        (gone / "install.ps1").unlink()
        self.one_problem(gone, "install.ps1 is missing")

    def test_the_command_prints_one_line_per_problem_and_fails(self):
        bad = self.build("bad", channel="stable", engine=True)
        (bad / "install.sh").write_text("FEED=https://github.com/kingdonb/Strata/releases/latest/download\n", encoding="utf-8")
        code, out = run_main("audit", bad, "--train", "wolf", "--pub", self.pub, "--upstream-feed", self.up_feed, "-n", "3")
        lines = out.splitlines()
        self.assertEqual(code, 1)
        self.assertEqual(lines[:-1], self.problems(bad))
        self.assertGreaterEqual(len(lines), 5)
        self.assertIn("must not be published", lines[-1])


class MbpRelease(Scratch):
    """The folder of an mbp.rtx release, filled as docs/FORK.md's steps fill it (with throwaway keys and stand-in archives), and the audit without
    --train that reads it before it is published. The stand-in for upstream's feed says it is this tree's release, as upstream's own does."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.tag = f"v{fr.product_version(REPO)}"
        cls.cascade3 = re.search(r'kC3EngineVersion\[\] = "([^"]+)"', (REPO / fr.CASCADE3_MAIN).read_text(encoding="utf-8")).group(1)
        cls.feed, cls.sig = cls.upstream(cls, "up-mbp", cls.tag[1:])
        cls.terminal = cls.tmp / "terminal"
        cls.terminal.mkdir()
        (cls.terminal / "strata.py").write_text("print('a stand-in')\n", encoding="utf-8")

    def upstream(self, name: str, version: str) -> tuple[Path, Path]:
        app = {"version": version, "platforms": {"linux-x86_64": {"url": "https://example.invalid/app", "signature": "none", "sha256": "0" * 64, "size": 1}}}
        return write_signed(self.tmp / name, {**upstream_document(), "app": app}, self.upstream_key)

    def own_engine(self, release: Path, version: str) -> Path:
        """What `feed_tool.py pack-engine` leaves in RELEASE/shapes for the fork's own engine: an archive (here a few bytes) and its entry file."""
        archive = release / "shapes" / f"strata-cascade3-{version}-linux-x86_64-cuda-cuda13.tar.gz"
        archive.write_bytes(f"a stand-in for {version}".encode())
        entry = {**engine_entry("cascade3", "linux-x86_64", "cuda", "cuda13", version, archive.name), "size": archive.stat().st_size, "sha256": fr._sha256(archive)}
        (archive.parent / (archive.name + ".entry.json")).write_text(json.dumps(entry), encoding="utf-8")
        return archive

    def sign(self, release: Path, *, key: dict | None = None, sequence: int = 160001) -> Path:
        with contextlib.redirect_stderr(io.StringIO()):
            feed_tool.build_feed(release, key=key or self.key, sequence=sequence, engine_dir=release / "engine", drafters_dir=release / "drafters",
                                 shapes_dir=release / "shapes", control_dir=release / "control")
        return release

    def release(self, *, tag: str = "", control: str = "0.9.9", cascade3: str = "", platforms: tuple = ("linux-x86_64", "macos-arm64"), **kw) -> Path:
        release = self.folder("mbp") / "RELEASE"
        fr.carry(self.feed, self.sig, tag or self.tag, release, trusted=trusted_of(self.upstream_key))
        (release / "control").mkdir()
        for platform in platforms:
            feed_tool.pack_control(self.terminal, release / "control", version=control, platform=platform, url_prefix="")
        self.own_engine(release, cascade3 or self.cascade3)
        return self.sign(release, **kw)

    def problems(self, release: Path, n: int | None = 1) -> list[str]:
        return fr.audit_mbp(release, self.feed, self.pub, n=n)

    def only(self, release: Path, *words: str) -> None:
        """The audit finds one problem, and its line holds all of `words`."""
        found = self.problems(release)
        self.assertEqual(len(found), 1, found)
        for word in words:
            self.assertIn(word, found[0])

    def test_a_good_folder_passes_and_is_not_changed(self):
        release = self.release()
        before = snapshot(release)
        self.assertEqual((self.problems(release), self.problems(release, n=None)), ([], []))
        code, out = run_main("audit", release, "--upstream-feed", self.feed, "--pub", self.pub, "-n", "1")
        self.assertEqual((code, out), (0, f"ok: {release} holds an mbp.rtx release and nothing else\n"))
        self.assertEqual(snapshot(release), before)

    def test_a_carry_with_the_wrong_tag_or_another_releases_feed_stops_before_it_writes(self):
        out = self.folder("carry") / "RELEASE"
        other = self.upstream("up-other", "0.0.1")
        for feed, tag, words in ((self.feed, "v0.0.1", "the upstream tag v0.0.1 is not this tree's"), (other[0], self.tag, "upstream's feed is the one of Strata 0.0.1")):
            with self.subTest(tag=tag), self.assertRaises(SystemExit) as stop:
                fr.main(["carry", "--upstream-feed", str(feed), "--upstream-sig", str(self.sig), "--upstream-tag", tag, "--out", str(out)])
            self.assertIn(words, str(stop.exception))
        self.assertFalse(out.exists())
        with self.assertRaises(SystemExit) as stop:                                  # the audit reads the same two things again
            fr.audit_mbp(self.release(), other[0], self.pub)
        self.assertIn("upstream's feed is the one of Strata 0.0.1", str(stop.exception))

    def test_addresses_of_another_upstream_release_are_refused(self):
        found = self.problems(self.release(tag="v0.0.1"))                            # signed, and `feed_tool.py verify-feed` says ok
        self.assertEqual(len(found), 8)                                              # the relative ones: three shapes on two systems, two drafters
        for line in found:
            self.assertIn("/releases/download/v0.0.1/", line)
            self.assertIn("carried with another tag", line)

    def test_a_folder_that_was_used_is_refused_by_the_carry(self):
        for where in ("engine", "drafters", "shapes"):
            out = self.folder("used")
            (out / where).mkdir()
            (out / where / "old.tar.gz.entry.json").write_text("{}", encoding="utf-8")
            with self.subTest(folder=where), self.assertRaises(SystemExit) as stop:
                fr.carry(self.feed, self.sig, self.tag, out, trusted=trusted_of(self.upstream_key))
            self.assertIn("already holds entry files", str(stop.exception))
            self.assertEqual([p.name for p in out.rglob("*") if p.is_file()], ["old.tar.gz.entry.json"])

    def test_a_release_without_the_control_of_one_system_is_refused(self):
        self.only(self.release(platforms=("linux-x86_64",)), "no Control for macos-arm64")     # docs/MAC_RUNNER.md: the Mac's can be built apart
        self.only(self.release(platforms=("macos-arm64",)), "no Control for linux-x86_64")

    def test_what_an_older_release_left_is_refused(self):
        self.only(self.release(cascade3="0.0.1.1"), "strata-cascade3-0.0.1.1", f"is at {self.cascade3}")
        beside = self.release()
        self.own_engine(beside, "0.0.1.1")
        self.only(self.sign(beside), "strata-cascade3-0.0.1.1", "from another build")
        unnamed = self.release()
        (unnamed / "control" / "strata-control-0.0.1-linux-x86_64.tar.gz").write_bytes(b"old")
        self.only(unnamed, "strata-control-0.0.1-linux-x86_64.tar.gz", "run build-feed again", "left from another release")
        carried = self.release()
        old = engine_entry("hy4", "linux-x86_64", "cuda", "cuda13", "0.0.1", OLD_RELEASE + "strata-hy4-0.0.1-linux-x86_64-cuda-cuda13.tar.gz")
        (carried / "shapes" / "strata-hy4-0.0.1-linux-x86_64-cuda-cuda13.tar.gz.entry.json").write_text(json.dumps(old), encoding="utf-8")
        self.only(self.sign(carried), "strata-hy4-0.0.1", "not an entry of upstream's feed")
        changed = self.release()                                                     # upstream's address with another SHA-256
        entry = next((changed / "shapes").glob("strata-nemochonk-*.entry.json"))
        entry.write_text(json.dumps({**json.loads(entry.read_text(encoding="utf-8")), "sha256": "0" * 64}), encoding="utf-8")
        self.only(self.sign(changed), "strata-nemochonk", "not an entry of upstream's feed")
        self.only(self.release(control="0.0.1"), "Control is 0.0.1", "has Control 0.9.9")

    def test_a_file_of_the_forks_own_that_is_missing_or_changed_is_refused(self):
        name = f"strata-cascade3-{self.cascade3}-linux-x86_64-cuda-cuda13.tar.gz"
        gone, changed, folder = self.release(), self.release(), self.release()
        (gone / "shapes" / name).unlink()
        self.only(gone, name, "is not in")
        data = (changed / "shapes" / name).read_bytes()
        (changed / "shapes" / name).write_bytes(data[:-1] + b"X")                    # the same size
        self.only(changed, name, "SHA-256")
        entry = folder / "shapes" / (name + ".entry.json")
        entry.write_text(json.dumps({**json.loads(entry.read_text(encoding="utf-8")), "url": "engine/" + name}), encoding="utf-8")
        self.only(self.sign(folder), f"engine/{name}", "no folders")                 # the v0.2.37-mbp.rtx.2 release: the address answered 404

    def test_another_key_or_sequence_is_refused_and_the_command_fails(self):
        self.only(self.release(key=signing.generate_key()), "is not a feed signed with the fork's key")
        wrong = self.release(sequence=161001)
        self.only(wrong, "sequence is 161001", "160001")
        self.assertEqual(len(self.problems(wrong, n=None)), 1)
        code, out = run_main("audit", wrong, "--upstream-feed", self.feed, "--pub", self.pub, "-n", "1")
        self.assertEqual((code, out.splitlines()[-1]), (1, f"1 problem(s): {wrong} must not be published as an mbp.rtx release"))
        with self.assertRaises(SystemExit) as stop:                                  # a train's audit still wants its key named
            run_main("audit", wrong, "--train", "wolf", "--upstream-feed", self.feed)
        self.assertIn("needs --pub", str(stop.exception))


class Cascade3Script(unittest.TestCase):
    """tools/fork/cascade3_release.sh, read as text. The build itself needs a CUDA container, so no test runs it."""

    @classmethod
    def setUpClass(cls):
        cls.text = (REPO / "tools" / "fork" / "cascade3_release.sh").read_text(encoding="utf-8")

    def test_it_builds_in_a_new_folder_and_compares_the_engine_with_the_source(self):
        self.assertLess(self.text.index("\nrm -rf /w/build\n"), self.text.index("\ncmake -S engine/src/cascade3 -B /w/build "))
        sed = re.search(r"^ver=\$\(sed -n 's/(\^.+\.\*)/\\1/p' (\S+)\)$", self.text, re.M)
        source = (REPO / sed.group(2)).read_text(encoding="utf-8")
        read = re.findall(sed.group(1).replace("\\(", "(").replace("\\)", ")"), source, re.M)       # sed writes a group as \( \)
        self.assertEqual(read, [fr._CASCADE3_VERSION.search(source).group(1)])       # the line the script looks for is in the source once
        self.assertLess(self.text.index('[ "$got" = "$ver" ] || {'), self.text.index('cp "$exe" "$stage/"'))      # nothing is staged before the two agree

    def test_the_package_carries_stratas_licence_and_names_only_code_it_holds(self):
        archive = "git archive --format=tar HEAD LICENSE engine tools/packaging terminal/strata_control tools/fork | "
        self.assertIn(archive, self.text)                                            # by hand, and in the Wolf workflow: the licence reaches the build
        self.assertIn(archive, WORKFLOW.read_text(encoding="utf-8"))
        self.assertLess(self.text.index("[ -f LICENSE ] || {"), self.text.index("\ncmake -S"))       # missing: it stops before the long build
        package = self.text.index("package_engine.py --src")
        for line in ('cp LICENSE "$stage/licenses/LICENSE-strata.txt"', '> "$stage/licenses/strata-static-components.txt"'):
            self.assertLess(self.text.index(line), package)
        self.assertIn("--include 'licenses/*'", self.text[package:])
        includes = {name for path in (REPO / "engine" / "src" / "cascade3").rglob("*") if path.suffix in (".cpp", ".hpp", ".cu", ".cuh", ".mm", ".metal")
                    for name in re.findall(r'^#include "([^"]+)"', path.read_text(encoding="utf-8"), re.M)}
        shared = "strata/core/conversation_memory"                                    # the one file of Strata's core it takes: the free RAM (parked conversations)
        self.assertEqual({name for name in includes if not name.rsplit("/", 1)[-1].startswith("c3_")}, {shared + ".hpp"})   # the rest is the engine's own
        taken = (REPO / "engine" / "src" / "core" / "conversation_memory.cpp", REPO / "engine" / "include" / f"{shared}.hpp", REPO / "engine" / "include" / "strata" / "core" / "cgroup_mount.hpp")
        inside = {name for path in taken for name in re.findall(r'^\s*#\s*include "([^"]+)"', path.read_text(encoding="utf-8"), re.M)}
        self.assertEqual(inside, {shared + ".hpp", "strata/core/cgroup_mount.hpp", "strata/platform/commit.hpp"})           # and that one takes nothing from outside Strata


class GlimmerScript(unittest.TestCase):
    """tools/fork/glimmer_release.sh, read as text. The build itself needs a CUDA container, so no test runs it."""

    @classmethod
    def setUpClass(cls):
        cls.text = (REPO / "tools" / "fork" / "glimmer_release.sh").read_text(encoding="utf-8")

    def test_it_numbers_the_engine_one_part_above_the_source_the_audit_reads(self):
        self.assertIn("BASE=$(sed -n 's/^project(strata VERSION \\([0-9.]*\\) .*/\\1/p' " + fr.ENGINE_CMAKE + ")", self.text)
        source = (REPO / fr.ENGINE_CMAKE).read_text(encoding="utf-8")
        read = re.findall(r"^project\(strata VERSION ([0-9.]*) .*", source, re.M)    # the script's sed line, as Python writes it
        self.assertEqual(read, [fr.engine_source_version(REPO)])                     # the line is in the source once, and the audit reads the same number
        self.assertIn('VERSION="$BASE.${FORK_BUILD:-1}"', self.text)
        self.assertIn('--version "$VERSION"', self.text)

    def test_it_stops_before_the_build_when_the_source_is_not_the_forks(self):
        build = self.text.index("python3 tools/packaging/glimmer/build.py")
        for guard in ('[ -f LICENSE ] || {', '[ ! -e .git ] || {', 'grep -q "Chosen here, restored last" engine/src/glimmer/glimmer_engine.cu || {',
                      'grep -q "restore_draft_kv" engine/src/glimmer/glimmer_engine.cu || {',
                      'grep -q "trim_swa_checkpoints" engine/src/glimmer/glimmer_engine.cu || {'):
            self.assertLess(self.text.index(guard), build, guard)
        engine = (REPO / "engine" / "src" / "glimmer" / "glimmer_engine.cu").read_text(encoding="utf-8")
        for word in ("Chosen here, restored last", "restore_draft_kv", "trim_swa_checkpoints"):
            self.assertIn(word, engine)                                              # this tree has the fix the script asks for

    def test_the_workflow_gives_it_the_same_sources_as_a_build_by_hand(self):
        archive = "git archive --format=tar HEAD LICENSE engine tools/packaging terminal/strata_control tools/fork | "
        self.assertIn(archive, self.text)
        self.assertEqual(WORKFLOW.read_text(encoding="utf-8").count(archive), 2)     # the Cascade-3 job and the Glimmer job
        self.assertIn("sh /w/src/tools/fork/glimmer_release.sh", WORKFLOW.read_text(encoding="utf-8"))
        tools = self.text.index("apt-get install")
        self.assertLess(self.text.index("if ! command -v cmake"), tools)             # the tools are fetched only when the image has none: a build by hand runs with no network
        self.assertLess(tools, self.text.index("\ncd /w/src\n"))


class ControlLicence(unittest.TestCase):
    def test_the_control_package_carries_the_repositorys_licence(self):
        """package_terminal.py's own main, with a stand-in for the interpreter it would download and for the probe it would start."""
        import package_terminal
        import tarfile
        with tempfile.TemporaryDirectory(prefix="strata-control-licence-") as temp:
            python = Path(temp) / "python.tar.gz"
            with tarfile.open(python, "w:gz") as tar:
                info = tarfile.TarInfo("python/bin/python3")
                info.size = 1
                tar.addfile(info, io.BytesIO(b"x"))
            with mock.patch.object(package_terminal, "fetch_python", return_value=python), \
                    mock.patch.object(package_terminal, "run_probe", return_value=mock.Mock(stdout="", stderr="", returncode=0)), \
                    mock.patch("sys.argv", ["package_terminal.py", "--out", temp, "--target", "linux-x86_64", "--version", "9.9.9", "--skip-deps",
                                            "--commit", "ab" * 20, "--cache", temp]), contextlib.redirect_stdout(io.StringIO()):
                package_terminal.main()
            with tarfile.open(Path(temp) / "strata-terminal-9.9.9-linux-x86_64.tar.gz") as tar:
                self.assertEqual(tar.extractfile("strata-terminal-9.9.9-linux-x86_64/LICENSE").read(), (REPO / "LICENSE").read_bytes())


class Notes(Release):
    """The notes are written for a tag on this tree's own version (the tool compares the two), so every tag here is made from it. The feeds are
    the scratch ones of Release: their sequence comes from the scratch upstream feed, 160, whatever the version is called."""
    BASE = "v" + fr.product_version(REPO)

    def test_the_notes_say_what_the_release_holds_and_leaves_out(self):
        out = self.tmp / "notes.md"
        code, _ = run_main("notes", "--train", "wolf", "--tag", f"{self.BASE}-wolf.3", "--release", self.good, "--upstream-feed", self.up_feed,
                           "--commit", "0123456789abcdef0123456789abcdef01234567", "--out", out)
        text = out.read_text(encoding="utf-8")
        self.assertEqual(code, 0)
        self.assertEqual(text, fr.notes(self.train, f"{self.BASE}-wolf.3", self.good, self.up_feed, commit="0123456789abcdef0123456789abcdef01234567"))
        for words in (f"# Strata {self.BASE}-wolf.3", "named after the Wolf Amendment", f"upstream Strata {self.BASE}. ", "has sequence 160.", "sequence 160503", "channel `wolf`",
                      f"the key `{self.key['key_id']}`", "Terminal (Control) 0.9.9 for linux-x86_64, macos-arm64", "commit `0123456789ab`",
                      "| Inkling-2-Mini | Thinking Machines |", "| NemoChonk-Nano-95B-A7B | Mistral AI |",
                      "| Inkling-2-Mini | `inkling2` | linux-x86_64 | cuda cuda13 | 0.9.9 |", "| NemoChonk-Nano-95B-A7B | `nemochonk` | macos-arm64 | metal | 0.9.9 |",
                      "the main engine (`engine`): 3 packages", "the drafters (`drafters`): 2 packages", "(`dsv41`): 1 packages",
                      "the engines of the shape `hy4`: 3 packages", "the engines of the shape `ling32`: 3 packages", "the engines of the shape `q4_lite`: 3 packages",
                      f"curl -fsSL --connect-timeout 15 --max-time 120 {ROLLING}/install.sh -o install.sh && sh install.sh",
                      "This release has no Terminal for Windows.", "`strata update` reads the same address", "running the installer again",
                      "https://github.com/kingdonb/Strata/blob/main/docs/FORK.md", "modelscope.cn"):
            self.assertIn(words, text)
        self.assertNotIn("releases/latest", text)
        self.assertNotIn("| iex", text)                                               # no Windows command for a release with no Windows Terminal
        self.assertNotIn("rehearsal", text)
        self.assertNotIn(MBP_RTX_KEY, text)
        for claim in ("complian", "legal", "lawful", "certif", "guarantee", "secure"):
            self.assertNotIn(claim, text.lower())                                     # what it holds and leaves out, and no more than that

    def test_the_notes_say_which_engines_the_fork_built(self):
        with source_at("0.9.9"):
            release = self.build("ownnotes", own=(OWN_CASCADE3, OWN_GLIMMER))
        text = fr.notes(self.train, f"{self.BASE}-wolf.3", release, self.up_feed)
        for words in ("| Family | Shape | System | Builds | Version | Built by |",
                      "| Nemotron-Labs-Cascade-3-30B-A3B | `cascade3` | linux-x86_64 | cuda cuda13 | 0.9.9 | this fork |",
                      "| Meta Muse-Glimmer 1.5 30B | `glimmer` | linux-x86_64 | cuda cuda13 | 0.9.9.1 | this fork |",
                      "| Meta Muse-Glimmer 1.5 30B | `glimmer` | linux-x86_64 | cuda cuda13 | 0.9.9 | upstream |",
                      "| Inkling-2-Mini | `inkling2` | linux-x86_64 | cuda cuda13 | 0.9.9 | upstream |",
                      "A package built by this fork is a file of this release"):
            self.assertIn(words, text)
        plain = fr.notes(self.train, f"{self.BASE}-wolf.3", self.good, self.up_feed)
        self.assertNotIn("| this fork |", plain)                                      # a release that packed none says of none that the fork built it

    def test_a_rehearsals_notes_say_so(self):
        rehearsal = self.build("rehearsal", n=0)
        text = fr.notes(self.train, f"{self.BASE}-wolf.0", rehearsal, self.up_feed)
        self.assertIn("This is a rehearsal build.", text)
        self.assertIn("sequence 160500", text)
        self.assertNotIn("Built from commit", text)
        with self.assertRaises(SystemExit):
            fr.notes(self.train, f"{self.BASE}-mbp.rtx.1", self.good, self.up_feed)

    def test_the_notes_are_refused_for_a_tag_that_is_not_the_feeds_release(self):
        # the notes state the tag's number as a fact: it must be the number the feed was signed with
        for tag in (f"{self.BASE}-wolf.7", f"{self.BASE}-wolf.0", f"{self.BASE}-wolf.4"):
            with self.subTest(tag=tag), self.assertRaises(SystemExit) as stop:
                fr.notes(self.train, tag, self.good, self.up_feed)
            self.assertIn("the notes would describe another release", str(stop.exception))
            self.assertIn("has sequence 160503", str(stop.exception))
        older, _ = write_signed(self.folder("olderbase"), {**upstream_document(), "sequence": 159}, self.upstream_key)   # the feed of another upstream release
        with self.assertRaises(SystemExit) as stop:
            fr.notes(self.train, f"{self.BASE}-wolf.3", self.good, older)
        self.assertIn("which is sequence 159503", str(stop.exception))

    def test_the_notes_are_refused_for_a_tag_on_another_base_than_the_trees(self):
        # the right N, the right feed, and a base that is not this tree's: the sequence check cannot see it (it reads upstream's feed, not the tag),
        # and the notes would say "Built on upstream Strata v0.2.99" over a 0.2.35 release
        other = "v9.9.9" if self.BASE != "v9.9.9" else "v9.9.8"
        self.assertEqual(fr.train_sequence(self.train, 160, 3), json.loads((self.good / "strata-feed.json").read_text(encoding="utf-8"))["sequence"])
        with self.assertRaises(SystemExit) as stop:
            fr.notes(self.train, f"{other}-wolf.3", self.good, self.up_feed)
        self.assertIn(f"the tag {other}-wolf.3 says upstream {other[1:]}, and this tree is Strata {self.BASE[1:]}", str(stop.exception))
        out = self.tmp / "other-base.md"
        with self.assertRaises(SystemExit) as stop:
            run_main("notes", "--train", "wolf", "--tag", f"{other}-wolf.3", "--release", self.good, "--upstream-feed", self.up_feed, "--out", out)
        self.assertIn("this tree is Strata", str(stop.exception))
        self.assertFalse(out.exists())                                                # nothing is written for such a tag
        fr.notes(self.train, f"{self.BASE}-wolf.3", self.good, self.up_feed)         # the same folder under the tree's own base passes

    def test_the_notes_say_in_plain_words_when_a_file_is_missing(self):
        empty = self.folder("norelease")
        for release, upstream in ((empty, self.up_feed), (self.good, empty / "no-feed.json")):
            with self.subTest(release=release.name), self.assertRaises(SystemExit) as stop:     # a SystemExit with words, not a FileNotFoundError traceback
                fr.notes(self.train, f"{self.BASE}-wolf.3", release, upstream)
            self.assertIn("the notes need the signed feed", str(stop.exception))
        broken = self.copy("brokenfeed")
        (broken / "strata-feed.json").write_text("[1, 2]", encoding="utf-8")
        with self.assertRaises(SystemExit) as stop:
            fr.notes(self.train, f"{self.BASE}-wolf.3", broken, self.up_feed)
        self.assertIn("the notes need the signed feed", str(stop.exception))
        with self.assertRaises(SystemExit):
            run_main("notes", "--train", "wolf", "--tag", f"{self.BASE}-wolf.3", "--release", empty, "--upstream-feed", self.up_feed)


# ---------------------------------------------------------------------------------------------- the workflow, read as data

TAG_PUSH = "${{ github.event_name == 'push' && github.ref_type == 'tag' }}"
NOT_TAG_PUSH = "${{ !(github.event_name == 'push' && github.ref_type == 'tag') }}"
SHARED_STEPS = ("Upstream's signed feed for the base release", "Carry the train's engines from upstream's feed", "Lay out the release folder",
                "Check the feed and the release folder", "The packed Terminal accepts the feed", "Write the release notes")
PUBLISH_SIGN = "Sign and pack the Cascade-3 and Glimmer engines, then sign the feed"   # a release packs the fork's two engines first; a rehearsal packs none and keeps the old name
#: every action of the workflow, pinned to a full commit id with its version in a comment (the lead looked them up with git ls-remote on 2026-12-19)
ACTIONS = {"actions/checkout": ("11d5960a326750d5838078e36cf38b85af677262", "v4.4.0"),
           "actions/setup-python": ("a26af69be951a213d495a4c3e4e4022e16d87065", "v5.6.0"),
           "actions/download-artifact": ("d3f86a106a0bac45b974a628896c90dbdf5c8093", "v4.3.0"),
           "actions/upload-artifact": ("ea165f8d65b6e75b540449e92b4886f43607fa02", "v4.6.2"),
           "astral-sh/setup-uv": ("36300bab3f61b84e19f32b6bd26b7897f3c7e951", "v10.4.2")}
#: the one way a step asks GitHub which releases exist: the whole list, drafts too. A call that fails stops the step; nothing reads an error text.
LIST_RELEASES = "gh release list --limit 1000 --json tagName,isDraft,isLatest --jq '.[] | [.tagName, .isDraft, .isLatest] | @tsv' > "
GUARD, ROLLING_EXISTS, PUBLISH_TAG = "The rolling release is not newer than this release", "The rolling release exists", "Publish the release of this tag"
RECHECK, ROLLING_UPDATE = "The files for the rolling release pass the checks", "Bring the rolling release up to date"
READ_BACK, NOT_LATEST = "The rolling address serves what was built", "The repository's latest release is not a Wolf release"
ON_MAIN = "The tagged commit is on main"
COMMIT_LINES = ("commit=$(git rev-parse 'HEAD^{commit}')", "commit=$(git rev-parse --short 'HEAD^{commit}')", "commit=$(git rev-parse --short=12 'HEAD^{commit}')")
RELEASE_FILES = "strata-control-*.tar.gz strata-cascade3-*.tar.gz strata-glimmer-*.tar.gz install-manifest.txt install.sh install.ps1 strata-feed.json strata-feed.json.sig"


def talks_to_github(step: dict) -> bool:
    """A step that runs gh (a word like "through" is not a call)."""
    return bool(re.search(r"\bgh \w", step.get("run", "")))


def commands(run: str) -> list[str]:
    """The lines of a step's script, with a line that ends in a backslash joined to the next one."""
    return [line.strip() for line in run.replace("\\\n", " ").splitlines() if line.strip()]


class Workflow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import yaml
        cls.text = WORKFLOW.read_text(encoding="utf-8")
        cls.data = yaml.safe_load(cls.text)
        cls.on = cls.data.get("on", cls.data.get(True))                               # YAML reads the bare word `on` as true
        cls.jobs = cls.data["jobs"]

    def steps(self, job: str) -> list[dict]:
        return self.jobs[job]["steps"]

    def step(self, job: str, name: str) -> dict:
        return next(s for s in self.steps(job) if s.get("name") == name)

    def runs(self):
        for job, body in self.jobs.items():
            for step in body["steps"]:
                if "run" in step:
                    yield job, step

    def comments(self) -> str:
        """The file's comment lines as one text: a sentence is found wherever its lines break."""
        return " ".join(line.strip().lstrip("#").strip() for line in self.text.splitlines() if line.strip().startswith("#"))

    def test_what_starts_it(self):
        self.assertEqual(self.on["push"], {"tags": ["v*-wolf.*"], "branches": ["wolf-release/**"]})
        self.assertEqual(sorted(self.on), ["push", "workflow_dispatch"])
        self.assertEqual(sorted(self.on["workflow_dispatch"]["inputs"]), ["mac", "tag"])
        self.assertIs(self.on["workflow_dispatch"]["inputs"]["mac"]["default"], False)
        tag = self.on["workflow_dispatch"]["inputs"]["tag"]
        self.assertEqual((tag["default"], tag["required"]), ("", False))
        self.assertIn("It must end in -wolf.0", tag["description"])                    # the plan refuses another N for a rehearsal (fork_release.plan)
        self.assertIn("never publishes", tag["description"])
        self.assertEqual(sorted(self.jobs), ["cascade3", "control", "glimmer", "plan", "publish", "rehearse", "tests"])
        other = (WORKFLOW.parent / "fork-release-build.yml").read_text(encoding="utf-8")
        self.assertNotIn("wolf", other.lower())                                       # the other train's workflow knows nothing of this one
        self.assertNotIn("tags:", other)

    def test_only_the_publish_job_may_write_and_only_it_has_the_environment(self):
        self.assertEqual(self.data["permissions"], {"contents": "read"})
        # releases share one group and a started one is never cut short; a rehearsal has a group per branch, so that it can never push a waiting release out of the queue
        self.assertEqual(self.data["concurrency"], {"group": "fork-wolf-release-${{ (github.event_name == 'push' && github.ref_type == 'tag') && 'publish' || github.ref }}",
                                                    "cancel-in-progress": False})
        for name, job in self.jobs.items():
            with self.subTest(job=name):
                if name == "publish":
                    self.assertEqual(job["permissions"], {"contents": "write"})
                    self.assertEqual(job["environment"], "wolf-release")
                else:
                    self.assertNotIn("permissions", job)
                    self.assertNotIn("environment", job)
                self.assertIn("timeout-minutes", job)
        self.assertEqual(self.text.count("contents: write"), 1)
        self.assertEqual(len(re.findall(r"^\s*environment:", self.text, re.M)), 1)

    def test_the_header_says_what_the_lock_rests_on_and_what_was_never_run(self):
        said = self.comments()
        self.assertIn("This holds only while the environment is limited to the tags v*-wolf.* in the repository's settings and the secret is an environment "
                      "secret, not a repository secret: without that rule any workflow file on any branch can name the environment.", said)
        self.assertIn("Nothing in this repository can check that setting", said)
        for unconditional in ("cannot read it", "never reaches the key", "a run is never cut short", "out of a rehearsal's reach"):
            self.assertNotIn(unconditional, said)
        self.assertIn("this file gives a rehearsal no environment and no secret (the environment's tag rule is what keeps a changed copy away from the key)", said)
        self.assertIn("a third release pushed while one runs and one waits cancels the waiting one", said)
        self.assertIn("Push one Wolf tag at a time", said)
        self.assertIn("the first release is their first run on GitHub", said)         # the steps that talk to GitHub's releases: no rehearsal runs them
        self.assertIn("A seed that does not belong to that public key stops at signing", said)

    def test_what_runs_when(self):
        self.assertEqual(self.jobs["publish"]["if"], TAG_PUSH)
        self.assertEqual(self.jobs["rehearse"]["if"], NOT_TAG_PUSH)
        self.assertEqual(self.jobs["publish"]["needs"], ["plan", "tests", "control", "cascade3", "glimmer"])   # a release waits for the tests, the build and the fork's two engines
        self.assertEqual(self.jobs["rehearse"]["needs"], ["plan", "control"])
        self.assertEqual(self.jobs["control"]["needs"], "plan")
        self.assertEqual(self.jobs["cascade3"]["needs"], "plan")
        self.assertEqual(self.jobs["glimmer"]["needs"], "plan")
        for job in ("plan", "control", "tests", "cascade3", "glimmer"):
            self.assertNotIn("if", self.jobs[job])
        for job in ("plan", "tests", "publish", "rehearse", "cascade3", "glimmer"):
            self.assertEqual(self.jobs[job]["runs-on"], "ubuntu-24.04")              # never the owner's own runner near a key
        for job in ("plan", "tests", "publish", "rehearse"):
            self.assertNotIn("self-hosted", json.dumps(self.jobs[job]))
        self.assertIn("vars.WOLF_MAC_RUNNER == 'self'", self.jobs["control"]["runs-on"])   # the Mac Control package alone may run on the owner's runner (docs/MAC_RUNNER.md)

    def test_the_trains_tests_run_in_a_checkout_that_is_not_baked_and_hold_nothing(self):
        tests = self.jobs["tests"]
        self.assertNotIn("outputs", tests)                                            # it installs packages from PyPI: it says pass or fail and hands on nothing
        self.assertNotIn("secrets", json.dumps(tests))
        self.assertNotIn("github.token", json.dumps(tests))
        scripts = "\n".join(s.get("run", "") for s in tests["steps"])
        self.assertNotIn("fork_release.py bake", scripts)
        self.assertNotIn("upload-artifact", json.dumps(tests))
        run = commands(tests["steps"][-1]["run"])
        self.assertEqual(len(run), 1)
        self.assertTrue(run[0].startswith("python -m pytest -q -p no:cacheprovider "), run[0])
        files = run[0].split()[6:]
        self.assertEqual(sorted(files), ["terminal/tests/terminal/test_cascade3_control.py", "terminal/tests/terminal/test_fork_train_policy.py",
                                         "terminal/tests/terminal/test_fork_wolf_e2e.py", "terminal/tests/terminal/test_fork_wolf_release.py"])
        for rel in files:
            self.assertTrue((REPO / rel).is_file(), rel)
        self.assertIn("pip install -r terminal/requirements.txt -r terminal/requirements-dev.txt", scripts)
        for rel in ("terminal/requirements.txt", "terminal/requirements-dev.txt"):
            self.assertTrue((REPO / rel).is_file(), rel)

    def test_the_mac_runner_starts_only_when_the_plan_lists_it(self):
        control = self.jobs["control"]
        self.assertEqual(control["strategy"]["matrix"], {"include": "${{ fromJSON(needs.plan.outputs.control_matrix) }}"})
        self.assertIs(control["strategy"]["fail-fast"], False)
        self.assertEqual(control["runs-on"], "${{ (matrix.platform == 'macos-arm64' && vars.WOLF_MAC_RUNNER == 'self') && fromJSON('[\"self-hosted\", \"macOS\", \"ARM64\", \"strata-fork-mac\"]') || matrix.os }}")
        self.assertEqual(self.jobs["plan"]["outputs"]["control_matrix"], "${{ steps.plan.outputs.control_matrix }}")
        plan = self.step("plan", "Read the tag and decide what this run does")
        self.assertEqual(plan["id"], "plan")
        self.assertIn('--input-mac "$INPUT_MAC"', plan["run"])
        self.assertEqual(plan["env"]["INPUT_MAC"], "${{ inputs.mac }}")
        code = "\n".join(line for line in self.text.splitlines() if not line.lstrip().startswith("#") and "description:" not in line)
        for line in (l for l in code.splitlines() if "macos" in l.lower()):         # the fork's own Mac runner, gated by the repository variable (docs/MAC_RUNNER.md); the rows are fork_release.plan's (tested above)
            self.assertIn("WOLF_MAC_RUNNER", line)

    def test_every_output_of_the_plan_that_a_job_reads_is_one_the_plan_writes(self):
        outputs = self.jobs["plan"]["outputs"]
        for name, value in outputs.items():
            self.assertEqual(value, "${{ steps.plan.outputs.%s }}" % name)
        train = fr.load_train("wolf")
        planned = fr.plan(train, event="workflow_dispatch", ref_type="branch", ref_name="main", tree=REPO)
        read = set(re.findall(r"needs\.plan\.outputs\.(\w+)", self.text))
        self.assertEqual(read, set(outputs))                                          # nothing is read that is not handed on, and nothing is handed on for nobody
        self.assertLessEqual(read, set(planned))                                      # and the plan command prints every one of them
        for job in ("tests", "control", "publish", "rehearse"):
            needs = self.jobs[job]["needs"]
            if "needs.plan.outputs." in json.dumps(self.jobs[job]):
                self.assertIn("plan", [needs] if isinstance(needs, str) else needs)
        self.assertEqual(set(re.findall(r"steps\.(\w+)\.outputs", self.text)), {"plan"})

    def test_secrets_are_named_only_in_the_publish_job_and_only_as_environment_values(self):
        def strings(value, path=()):
            if isinstance(value, dict):
                for k, v in value.items():
                    yield from strings(v, path + (k,))
            elif isinstance(value, list):
                for i, v in enumerate(value):
                    yield from strings(v, path + (i,))
            elif isinstance(value, str):
                yield path, value
        found = [(path, value) for path, value in strings(self.data) if "secrets." in value or "github.token" in value]
        self.assertEqual(sorted({value for _, value in found}), ["${{ github.token }}", "${{ secrets.WOLF_FEED_KEY }}"])
        for path, _ in found:
            self.assertEqual((path[0], path[1], path[2], path[4]), ("jobs", "publish", "steps", "env"), path)
        self.assertEqual([path[-1] for path, value in found if "secrets." in value], ["WOLF_FEED_KEY"])
        self.assertEqual(len([line for line in self.text.splitlines() if "secrets." in line and not line.lstrip().startswith("#")]), 1)
        for job, step in self.runs():
            self.assertNotIn("secrets.", step["run"])
            self.assertNotIn("github.token", step["run"])
            if "GH_TOKEN" in step.get("env", {}):
                self.assertEqual((job, step["env"]["GH_TOKEN"]), ("publish", "${{ github.token }}"))
                self.assertEqual(step["env"]["GH_REPO"], "${{ github.repository }}")
                self.assertTrue(talks_to_github(step), step.get("name"))              # the token is given to the steps that need it, and to no other
            elif talks_to_github(step):
                self.fail(f"{step.get('name')}: gh is run without GH_TOKEN in env")

    def test_names_from_github_reach_the_shell_through_env_only(self):
        for job, step in self.runs():
            for expression in re.findall(r"\$\{\{(.*?)\}\}", step["run"]):
                with self.subTest(job=job, step=step.get("name")):
                    self.assertRegex(expression.strip(), r"^matrix\.(target|platform)$")    # the train file's own words, as in fork-release-build.yml
            for word in ("github.ref_name", "github.head_ref", "github.event.", "inputs."):
                self.assertNotIn(word, step["run"])
            self.assertNotRegex(step["run"], r"(^|\s)set -[a-z]*x")                   # nothing echoes its commands
        plan = self.step("plan", "Read the tag and decide what this run does")
        self.assertEqual(plan["env"]["REF_NAME"], "${{ github.ref_name }}")
        self.assertEqual(plan["env"]["INPUT_TAG"], "${{ inputs.tag }}")
        self.assertIn('--ref-name "$REF_NAME"', plan["run"])
        self.assertIn('--input-tag "$INPUT_TAG"', plan["run"])
        self.assertIn('>> "$GITHUB_OUTPUT"', plan["run"])

    def test_the_commit_has_one_source(self):
        """The Terminal's COMMIT file, the notes and the rolling release all name the commit of the checkout. GITHUB_SHA is not read anywhere. The
        Cascade-3 and Glimmer builds name the same commit in short form, for the engine's BUILD file (Glimmer's with twelve digits, as its build
        id has on the other train)."""
        naming = []
        for job, step in self.runs():
            self.assertNotIn("GITHUB_SHA", step["run"], step.get("name"))
            lines = commands(step["run"])
            for line in lines:
                if "git rev-parse" in line and "origin/main" not in line:
                    self.assertIn(line, COMMIT_LINES)                               # a line of its own: when git fails, the step stops there
            read = next((line for line in COMMIT_LINES if line in lines), None)
            if any("$commit" in line for line in lines):
                self.assertIsNotNone(read, step.get("name"))
                self.assertLess(lines.index(read), min(i for i, line in enumerate(lines) if "$commit" in line))
                self.assertFalse([line for line in lines[:lines.index(read)] if line.startswith("cd ")])   # read in the checkout
                naming.append((job, step["name"]))
        self.assertEqual(naming, [("plan", ON_MAIN), ("control", "Build the Terminal"), ("cascade3", "Build and verify strata-cascade3 inside CUDA 13 container"),
                                  ("glimmer", "Build and verify strata-glimmer inside CUDA 13 container"),
                                  ("publish", "Write the release notes"), ("publish", ROLLING_EXISTS), ("publish", ROLLING_UPDATE),
                                  ("rehearse", "Write the release notes")])
        self.assertNotIn("github.sha", self.text)
        self.assertIn('--commit "$commit"', self.step("control", "Build the Terminal")["run"])
        self.assertIn('--commit "$commit"', self.step("publish", "Write the release notes")["run"])

    def test_a_release_is_built_from_a_commit_of_main(self):
        checkout = self.steps("plan")[0]
        self.assertEqual(checkout["uses"].split("@")[0], "actions/checkout")
        # a release takes the whole history and a rehearsal one commit. `a pushed tag && 0 || 1` would be 1 every time (0 counts as false), so it is asked the other way round
        self.assertEqual(checkout["with"]["fetch-depth"], "${{ !(github.event_name == 'push' && github.ref_type == 'tag') && 1 || 0 }}")
        names = [s.get("name") or s.get("uses") for s in self.steps("plan")]
        self.assertEqual(names.index(ON_MAIN), names.index("Read the tag and decide what this run does") + 1)
        step = self.step("plan", ON_MAIN)
        self.assertEqual(step["if"], TAG_PUSH)
        self.assertNotIn("env", step)
        self.assertIn('git merge-base --is-ancestor "$commit" origin/main', step["run"])
        self.assertIn("::error::", step["run"])
        for job in ("tests", "control", "publish", "rehearse"):                       # the other checkouts take one commit, as before
            self.assertNotIn("fetch-depth", self.steps(job)[0]["with"])

    def test_no_release_is_ever_marked_latest(self):
        self.assertNotIn("releases/latest", self.text)
        calls = [line.strip() for _, step in self.runs() for line in step["run"].splitlines() if re.search(r"\bgh release (create|edit)\b", line)]
        self.assertEqual(len([c for c in calls if "gh release create" in c]), 2)      # the tag's release and, on first use, the rolling one
        self.assertEqual(len([c for c in calls if "gh release edit" in c]), 2)
        for call in calls:
            self.assertIn("--latest=false", call, call)
        self.assertNotIn("--latest ", self.text.replace("--latest=false", ""))
        create = next(c for c in calls if 'gh release create "$TAG"' in c)
        self.assertIn("--verify-tag", create)
        self.assertIn("--draft", create)
        for call in calls:                                                           # every call that makes or publishes a release of the train gives it this run's notes
            if "being published" not in call:                                        # (but the rolling release's first, empty form: its notes follow in the same run)
                self.assertIn('--notes-file "$RUNNER_TEMP/notes.md"', call, call)
        self.assertNotIn("--prerelease", self.text)

    def test_a_call_that_fails_is_never_read_as_nothing_there(self):
        """No step hides what gh says or turns a failed call into an answer. What exists is read from the list of releases, from a call that worked."""
        asked = []
        for job, step in self.runs():
            with self.subTest(step=step.get("name")):
                self.assertNotIn("2>", step["run"])                                   # no error output is thrown away or read as an answer
                for word in ("|| true", "|| echo none", "|| echo missing", "|| :", "not found", "HTTP 404", "set +e"):
                    self.assertNotIn(word, step["run"])
                for line in commands(step["run"]):
                    if not re.search(r"\bgh \w", line):
                        continue
                    if line.startswith("gh release list"):
                        self.assertTrue(line.startswith(LIST_RELEASES + '"$RUNNER_TEMP/'), line)
                        self.assertNotIn("|", line.replace(LIST_RELEASES, ""))
                        asked.append(step["name"])
                    elif line.startswith("gh api"):                                   # the move of the tag: a refusal is a warning, and the only failure that is let through
                        self.assertRegex(line, r'^gh api --method PATCH "repos/\$GH_REPO/git/refs/tags/\$ROLLING" -f sha="\$commit" -F force=true > /dev/null +\|\| echo "::warning::')
                    elif line.startswith("if "):
                        self.assertEqual(line, 'if gh release upload "$ROLLING" "$file" --clobber; then')   # the three tries of an upload
                    elif "||" in line:
                        self.assertEqual(line, 'strata-control-*|strata-cascade3-*|strata-glimmer-*) [ -f "$name" ] || gh release delete-asset "$ROLLING" "$name" --yes ;;')
                    else:
                        self.assertRegex(line, r"^gh release (view|download|create|upload|edit) ")
                        self.assertNotIn("||", line)
                        self.assertNotIn("&&", line)
        self.assertEqual(asked, [GUARD, ROLLING_EXISTS, PUBLISH_TAG, NOT_LATEST])
        for name in asked:                                                            # every step that asks reads the answer from the file, with no pipe that could hide a failure
            run = self.step("publish", name)["run"]
            self.assertRegex(run, r"\$\(awk -F'\\t' [^|\n]*\"\$RUNNER_TEMP/[\w/-]+\.tsv\"\)")
            self.assertNotRegex(run, r"\| *grep")
        self.assertNotIn("gh release view --json", self.text)                         # no call without a tag: that one would read the latest release

    def test_the_key_is_written_outside_the_checkout_and_removed_whatever_happens(self):
        names = [s.get("name") for s in self.steps("publish")]
        write, sign, remove = names.index("Write the signing key"), names.index(PUBLISH_SIGN), names.index("Remove the signing key")
        self.assertEqual((sign, remove), (write + 1, write + 2))
        key = self.steps("publish")[write]
        self.assertEqual(key["env"]["WOLF_FEED_KEY"], "${{ secrets.WOLF_FEED_KEY }}")
        self.assertIn("umask 077", key["run"])
        self.assertIn('"$RUNNER_TEMP/wolf-key"', key["run"])
        self.assertIn("python -I - <<'PY'\n", key["run"])                             # nothing of the checkout is on the import path of the Python that holds the key
        self.assertIn('print("::add-mask::" + seed)', key["run"])
        self.assertLess(key["run"].index("re.fullmatch(r\"[A-Za-z0-9+/]{43}=\", seed)"), key["run"].index('print("::add-mask::" + seed)'))   # a seed is judged before it is named to the log
        self.assertNotRegex(key["run"], r"print\((raw|key)\b")
        self.assertNotIn("echo", key["run"])
        self.assertEqual(self.steps("publish")[remove]["if"], "${{ always() }}")
        self.assertEqual(self.steps("publish")[remove]["run"], 'rm -rf "$RUNNER_TEMP/wolf-key"')
        self.assertEqual(self.steps("publish")[sign]["env"]["KEY"], "${{ runner.temp }}/wolf-key/feed-key.json")
        self.assertNotIn("WOLF_FEED_KEY", "".join(json.dumps(self.jobs[job]) for job in self.jobs if job != "publish"))
        self.assertNotIn(MBP_RTX_KEY, self.text)
        self.assertNotIn("fork/feed-key.pub.json", self.text)                         # the mbp.rtx train's public key file is never named

    def write_key(self, secret: str, pub_key: dict) -> tuple[subprocess.CompletedProcess, Path]:
        """Run the Python of the step "Write the signing key" as the runner would: the secret in the environment, a temp folder."""
        run = self.step("publish", "Write the signing key")["run"]
        script = run.split("python -I - <<'PY'\n", 1)[1].rsplit("\nPY", 1)[0]
        self.assertEqual(run.rsplit("\nPY", 1)[1].strip(), "")                      # nothing runs after it in this step
        temp = Path(tempfile.mkdtemp(prefix="strata-wolf-key-"))
        self.addCleanup(shutil.rmtree, temp, True)
        (temp / "wolf-key").mkdir()
        pub = write_public(temp / "pub.json", pub_key)
        env = {"WOLF_FEED_KEY": secret, "PUB": str(pub), "RUNNER_TEMP": str(temp), "PATH": os.environ.get("PATH", "")}
        done = subprocess.run([sys.executable, "-I", "-"], input=script, env=env, capture_output=True, text=True, timeout=60)
        return done, temp / "wolf-key" / "feed-key.json"

    def test_the_key_step_takes_the_secret_raw_or_base64_and_prints_no_part_of_it(self):
        key, other = signing.generate_key(), signing.generate_key()
        text = json.dumps(key, indent=1) + "\n"
        encoded = base64.b64encode(text.encode()).decode()
        for label, secret in (("raw", text), ("base64", encoded), ("base64 in lines", "\n".join(encoded[i:i + 76] for i in range(0, len(encoded), 76)) + "\n")):
            with self.subTest(form=label):
                done, path = self.write_key(secret, key)
                self.assertEqual((done.returncode, done.stderr), (0, ""))
                self.assertEqual(done.stdout.splitlines(), ["::add-mask::" + key["seed"], "signing key " + key["key_id"]])   # the mask line, then the public id
                self.assertEqual(json.loads(path.read_text(encoding="utf-8")), key)
                self.assertEqual(feed_tool._load_key(path)["key_id"], key["key_id"])  # the signing tool reads the file it wrote
                if os.name != "nt":
                    self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        relabelled = {**other, "key_id": key["key_id"]}                               # another pair that carries the train's key_id: the label alone must not pass
        for label, secret, pub_key, words in (("another pair", text, other, "they must be one pair"), ("empty", "  \n", key, "is empty"),
                                              ("not a key", "hunter2", key, "neither the text"), ("a public key", json.dumps(signing.public_part(key)), key, "not a key file"),
                                              ("base64 of something else", base64.b64encode(b"[1, 2]").decode(), key, "not a key file"),
                                              ("another pair under the train's key_id", json.dumps(relabelled), key, "they must be one pair"),
                                              ("a key_id that is the seed", json.dumps({**key, "key_id": key["seed"]}), other, "they must be one pair"),
                                              ("a seed that is too short", json.dumps({**key, "seed": key["seed"][:20]}), key, "not 32 bytes of base64 on one line"),
                                              ("a seed with a space", json.dumps({**key, "seed": " " + key["seed"]}), key, "not 32 bytes of base64 on one line")):
            with self.subTest(form=label):
                done, path = self.write_key(secret, pub_key)
                self.assertEqual(done.returncode, 1)
                self.assertIn(words, done.stderr)
                self.assertFalse(path.exists())
                for part in (key["seed"], other["seed"], secret.strip() or "no secret"):
                    self.assertNotIn(part, done.stderr)                              # a refusal never shows what it was given
                self.assertNotIn("Traceback", done.stderr)

    def test_a_seed_with_a_line_break_is_refused_before_any_part_of_it_is_named(self):
        """`::add-mask::` hides one line. A seed in two lines would be masked up to its line break, and the rest would be printed in clear."""
        key = signing.generate_key()
        for label, seed in (("in the middle", key["seed"][:22] + "\n" + key["seed"][22:]), ("at the end", key["seed"] + "\n"), ("a carriage return", key["seed"][:30] + "\r" + key["seed"][30:])):
            with self.subTest(line_break=label):
                done, path = self.write_key(json.dumps({**key, "seed": seed}), key)
                self.assertEqual(done.returncode, 1)
                self.assertIn("not 32 bytes of base64 on one line", done.stderr)
                self.assertFalse(path.exists())
                self.assertNotIn("::add-mask::", done.stdout)
                for part in (key["seed"], key["seed"][:22], key["seed"][22:], key["seed"][:30], key["seed"][30:]):
                    self.assertNotIn(part, done.stdout + done.stderr)

    def test_a_seed_of_another_key_is_stopped_one_step_on_at_signing(self):
        """The key step compares what a key file says of itself (key_id, public). Whether the seed is that key's is the signing code's check, and the
        step's comment says so."""
        key, other = signing.generate_key(), signing.generate_key()
        done, path = self.write_key(json.dumps({**key, "seed": other["seed"]}), key)
        self.assertEqual((done.returncode, done.stderr), (0, ""))
        with self.assertRaises(signing.SignatureError):
            signing.sign_bytes(feed_tool._load_key(path), b"a feed")
        self.assertIn("build-feed", self.step("publish", PUBLISH_SIGN)["run"])       # the next step signs with that file, through sign_bytes

    def test_the_feed_is_built_with_control_and_shape_engines_only(self):
        for job, sign in (("publish", PUBLISH_SIGN), ("rehearse", "Sign the feed")):
            run = self.step(job, sign)["run"]
            for flag in ("build-feed", "--channel wolf", '--sequence "$sequence"', "--shapes ", "--control ", "--no-dsv41-carry", '--key "$KEY"'):
                self.assertIn(flag, run)
            for flag in ("--engine", "--drafters", "--models", "--expires-days", "--carry-dsv41 ", "--app-json"):
                self.assertNotIn(flag, run)
            self.assertIn("sequence --train wolf", run)
            self.assertIn("carry --train wolf", self.step(job, "Carry the train's engines from upstream's feed")["run"])
            check = self.step(job, "Check the feed and the release folder")["run"]
            self.assertIn("verify-feed", check)
            self.assertIn('audit "$RUNNER_TEMP/release" --train wolf --pub "$PUB"', check)
            self.assertIn('-n "$N"', check)
            feed = self.step(job, "Upstream's signed feed for the base release")
            self.assertIn("https://github.com/Niko1221/Strata/releases/download/$UPSTREAM_TAG/$name", feed["run"])
            self.assertIn("--connect-timeout 15 --max-time 120", feed["run"])
            self.assertEqual(list(feed["env"]), ["UPSTREAM_TAG"])                     # no token goes to upstream's repository
        # a release packs the Cascade-3 engine (its own shape) into the carry folder and the release folder before the feed is built; a rehearsal builds none
        pack = self.step("publish", PUBLISH_SIGN)["run"]
        self.assertIn("sign-package", pack)
        self.assertIn('pack-engine "$c3_dir" --out "$RUNNER_TEMP/carry/shapes"', pack)
        self.assertIn("--prefix strata-cascade3", pack)
        self.assertIn('cp "$RUNNER_TEMP"/carry/shapes/strata-cascade3-*.tar.gz "$RUNNER_TEMP/release/"', pack)
        # ... and the fork's own Glimmer build the same way, after upstream's Glimmer entries were carried: both are in the feed
        self.assertIn('pack-engine "$glimmer_dir" --out "$RUNNER_TEMP/carry/shapes"', pack)
        self.assertIn("--prefix strata-glimmer", pack)
        self.assertIn('cp "$RUNNER_TEMP"/carry/shapes/strata-glimmer-*.tar.gz "$RUNNER_TEMP/release/"', pack)
        self.assertEqual(pack.count("sign-package"), 2)
        self.assertEqual(pack.count('--url-prefix=""'), 2)                           # a GitHub release has no folders: both are plain file names in the feed
        self.assertLess(pack.rindex("pack-engine"), pack.index("build-feed"))
        self.assertNotIn("pack-engine", self.step("rehearse", "Sign the feed")["run"])
        self.assertEqual(self.step("publish", "Check the feed and the release folder")["env"]["PUB"], "${{ needs.plan.outputs.public_key }}")
        self.assertEqual(self.step("rehearse", "Check the feed and the release folder")["env"]["PUB"], "${{ runner.temp }}/rehearsal-key/feed-key.pub.json")

    def test_the_rehearsal_runs_the_release_steps_word_for_word(self):
        for name in SHARED_STEPS:
            with self.subTest(step=name):
                self.assertEqual(self.step("rehearse", name)["run"], self.step("publish", name)["run"])
        self.assertFalse([s.get("name") for s in self.steps("rehearse") if talks_to_github(s)])
        release, rehearsal = self.step("publish", PUBLISH_SIGN)["run"], self.step("rehearse", "Sign the feed")["run"]
        self.assertEqual(release[release.index("sequence="):], rehearsal)             # the feed build is the rehearsal's, after the Cascade-3 packaging that only a release does
        self.assertEqual(self.step("rehearse", "Sign the feed")["env"]["KEY"], "${{ runner.temp }}/rehearsal-key/feed-key.json")
        names = [s.get("name") for s in self.steps("rehearse")]                       # the folder is kept before the last check, so it is there when that check fails
        self.assertLess(names.index("Keep the notes beside the release folder"), names.index("The packed Terminal accepts the feed"))

    def test_a_rehearsal_and_a_release_keep_their_packages_apart(self):
        """A rehearsal's packages trust a key whose secret half is an artifact of the run. They carry another name, go after a day, and each job
        takes only its own kind."""
        upload = self.steps("control")[-1]
        self.assertEqual(upload["uses"].split("@")[0], "actions/upload-artifact")
        self.assertEqual(upload["with"]["name"], "${{ (github.event_name == 'push' && github.ref_type == 'tag') && 'wolf-control-' || 'wolf-rehearsal-control-' }}${{ matrix.platform }}")
        self.assertEqual(upload["with"]["retention-days"], "${{ (github.event_name == 'push' && github.ref_type == 'tag') && 30 || 1 }}")
        self.assertNotIn("if", upload)
        self.assertEqual(self.step("publish", "The Control packages")["with"]["pattern"], "wolf-control-*")
        self.assertEqual(self.step("rehearse", "The Control packages")["with"]["pattern"], "wolf-rehearsal-control-*")
        for job in ("publish", "rehearse"):
            self.assertIs(self.step(job, "The Control packages")["with"]["merge-multiple"], True)
        kept = {s["with"]["name"]: (s["with"]["retention-days"], s.get("if")) for job in ("plan", "rehearse") for s in self.steps(job) if s.get("uses", "").startswith("actions/upload-artifact@")}
        self.assertEqual(kept, {"wolf-rehearsal-pub": (1, NOT_TAG_PUSH), "wolf-rehearsal-key": (1, NOT_TAG_PUSH), "wolf-rehearsal-release": (1, None)})
        downloads = [s["with"].get("name") or s["with"]["pattern"] for s in self.steps("publish") if s.get("uses", "").startswith("actions/download-artifact@")]
        self.assertEqual(downloads, ["wolf-control-*", "wolf-cascade3-linux-x86_64", "wolf-glimmer-linux-x86_64"])  # a release takes nothing a rehearsal made: no throwaway key, no rehearsal package

    def test_nothing_is_published_before_the_checks_and_the_feed_goes_up_last(self):
        steps = self.steps("publish")
        names = [s.get("name") for s in steps]
        first_gh = min(i for i, s in enumerate(steps) if talks_to_github(s))
        # packaged code runs before the audit, and nothing but the notes stands between the audit and the first step that talks to GitHub
        self.assertEqual(names[names.index("Remove the signing key"):first_gh + 1], ["Remove the signing key", "The packed Terminal accepts the feed",
                                                                                      "Check the feed and the release folder", "Write the release notes", GUARD])
        self.assertEqual(names[first_gh:], [GUARD, ROLLING_EXISTS, PUBLISH_TAG, RECHECK, ROLLING_UPDATE, READ_BACK, NOT_LATEST])
        older = self.step("publish", GUARD)
        self.assertIn("served > built", older["run"])
        self.assertIn('python -I - "$RUNNER_TEMP/rolling-before/strata-feed.json" "$RUNNER_TEMP/release/strata-feed.json" "$N" <<\'PY\'\n', older["run"])
        self.assertIn("::warning::", older["run"])                                    # a number that does not follow the last one is said, and stops nothing
        for word in ("gh release create", "gh release upload", "gh release edit", "gh api", "delete", "rm "):
            self.assertNotIn(word, older["run"])                                      # the first step that talks to GitHub only reads

        # the rolling release (and with it the tag `wolf`) is made before anything of this release is published
        exists = self.step("publish", ROLLING_EXISTS)["run"]
        self.assertIn('gh release create "$ROLLING" --target "$commit" --latest=false ', exists)
        self.assertNotIn("--draft", exists)                                           # a draft would make the tag only when it is published: a refusal would come too late
        for word in ("gh release upload", "gh release edit", "gh api", "delete", "$TAG"):
            self.assertNotIn(word, exists)

        # the tag's own release: made as a draft, filled, published; one that is published already is the record and is taken, not changed
        tagged = self.step("publish", PUBLISH_TAG)["run"]
        self.assertIn(f'gh release upload "$TAG" --clobber {RELEASE_FILES}\n', tagged)
        self.assertIn(f"rm -f {RELEASE_FILES}\n", tagged)
        self.assertIn('gh release download "$TAG" --dir . --pattern \'strata-control-*.tar.gz\' --pattern \'strata-cascade3-*.tar.gz\' --pattern \'strata-glimmer-*.tar.gz\' --pattern install-manifest.txt --pattern install.sh --pattern install.ps1 '
                      "--pattern strata-feed.json --pattern strata-feed.json.sig\n", tagged)
        self.assertIn('gh release view "$TAG" --json body --jq .body > "$RUNNER_TEMP/notes.md"', tagged)
        self.assertLess(tagged.index("gh release upload"), tagged.index('gh release edit "$TAG" --draft=false --latest=false'))
        self.assertLess(tagged.index("::warning::"), tagged.index("rm -f "))
        self.assertNotIn("left as they are", tagged)
        self.assertNotIn("$ROLLING", tagged)

        # whatever is in the folder then (what was built, or the record) passes the two checks again before the rolling release is touched
        again, first = self.step("publish", RECHECK), self.step("publish", "Check the feed and the release folder")
        self.assertEqual((again["run"], again["env"]), (first["run"], first["env"]))
        self.assertNotIn("if", again)

        # the rolling release: every file tried three times, the feed and its signature last, then the title, then the tag, whose move may be refused
        rolling = self.step("publish", ROLLING_UPDATE)["run"]
        self.assertIn(f"for file in {RELEASE_FILES}; do", rolling)
        self.assertIn('for try in 1 2 3; do\n    if gh release upload "$ROLLING" "$file" --clobber; then\n      break\n    fi\n    if [ "$try" = 3 ]; then\n', rolling)
        self.assertIn("run this job again", rolling)
        self.assertIn("commit=$(git rev-parse 'HEAD^{commit}')\ncd ", rolling)        # (read before the step leaves the checkout)
        self.assertIn('-f sha="$commit"', rolling)
        self.assertNotIn("gh release create", rolling)
        self.assertLess(rolling.index("gh release upload"), rolling.index("gh release delete-asset"))
        self.assertLess(rolling.index("gh release delete-asset"), rolling.index('gh release edit "$ROLLING"'))
        self.assertLess(rolling.index('gh release edit "$ROLLING"'), rolling.index("git/refs/tags/$ROLLING"))
        self.assertEqual(commands(rolling)[-1].split(" > /dev/null")[0], 'gh api --method PATCH "repos/$GH_REPO/git/refs/tags/$ROLLING" -f sha="$commit" -F force=true')

        back = self.step("publish", READ_BACK)
        self.assertEqual(back["env"], {"ROLLING_URL": "${{ needs.plan.outputs.rolling_url }}"})
        self.assertIn('cmp "$RUNNER_TEMP/release/$name" "$RUNNER_TEMP/back/$name"', back["run"])
        self.assertEqual(names[-2:], [READ_BACK, NOT_LATEST])
        for step in steps[first_gh:]:                                                 # after the audit nothing runs packaged code: only gh, curl, cmp and the two tools
            self.assertNotIn("bin/strata", step["run"])
            self.assertNotIn("tar -x", step["run"])

    def test_the_build_job_bakes_tests_packs_and_holds_no_secret(self):
        control = self.jobs["control"]
        names = [s.get("name") or s.get("uses") for s in control["steps"]]
        order = ["Bake the Wolf train", "The train policy's self-test", "Build the Terminal", "Smoke test the archive", "Pack it as the feed's Control package"]
        self.assertEqual([n for n in names if n in order], order)
        self.assertEqual(names.index(order[-1]), len(names) - 2)                      # then the upload, and nothing else
        bake = self.step("control", "Bake the Wolf train")
        self.assertEqual(bake["env"], {"RELEASE": TAG_PUSH})
        self.assertIn("python tools/fork/fork_release.py bake . --train wolf\n", bake["run"])
        self.assertIn('bake . --train wolf --pub "$RUNNER_TEMP/rehearsal-pub/feed-key.pub.json"', bake["run"])
        selftest = self.step("control", "The train policy's self-test")
        self.assertEqual(selftest["run"].split("\n")[:2], ["cd terminal", "python -m strata_control.train_policy --selftest --expect wolf"])
        self.assertEqual(selftest["env"], {"PYTHONDONTWRITEBYTECODE": "1"})
        self.assertIn("--url-prefix=", self.step("control", "Pack it as the feed's Control package")["run"])
        self.assertEqual(self.step("control", "The rehearsal's public key")["if"], NOT_TAG_PUSH)
        self.assertEqual(self.step("control", "The rehearsal's public key")["with"]["name"], "wolf-rehearsal-pub")   # the public half only
        self.assertNotIn("secrets", json.dumps(control))
        for step in self.steps("plan"):
            if "rehearsal" in json.dumps(step):
                self.assertEqual(step["if"], NOT_TAG_PUSH)                            # no throwaway key is made in a release

    def test_the_gate_runs_again_inside_the_archive_that_was_packed(self):
        """The self-test in the baked checkout says the sources are right. What is signed is the archive: it is unpacked into a folder of its own and
        the same self-test runs there, after pack-control and before the upload."""
        pack = self.step("control", "Pack it as the feed's Control package")
        self.assertEqual(pack["env"], {"PYTHONDONTWRITEBYTECODE": "1"})               # nothing is written into a folder that is packed or was packed
        lines = commands(pack["run"])
        packed = next(i for i, line in enumerate(lines) if "feed_tool.py pack-control" in line)
        self.assertEqual(lines[-3:], ['tar -xzf "$RUNNER_TEMP"/release/control/strata-control-*.tar.gz -C "$RUNNER_TEMP/gate"', 'cd "$RUNNER_TEMP/gate"',
                                      "python -m strata_control.train_policy --selftest --expect wolf"])
        self.assertLess(packed, len(lines) - 3)
        self.assertIn('"$RUNNER_TEMP"/unpacked/strata-terminal-* ', lines[packed])   # the folder that is packed is not the one the self-test runs in
        self.assertNotIn("gate", lines[packed])
        self.assertIn('"$RUNNER_TEMP/gate"', lines[1])                                # made empty beside the others (mkdir -p)
        # the layout this step counts on: pack-control puts the folder's files at the archive's top, and that folder is laid out as terminal/ is
        import package_terminal
        self.assertEqual(package_terminal.ROOT, REPO / "terminal")
        for item in ("strata.py", "strata_control"):
            self.assertIn(item, package_terminal.PAYLOAD)
        with tempfile.TemporaryDirectory(prefix="strata-wolf-pack-") as temp:
            folder, out = Path(temp) / "strata-terminal-9.9.9-linux-x86_64", Path(temp) / "out"
            (folder / "strata_control").mkdir(parents=True)
            out.mkdir()
            (folder / "strata.py").write_text("print('a stand-in')\n", encoding="utf-8")
            (folder / "strata_control" / "train_policy.py").write_text("# a stand-in\n", encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                entry = feed_tool.pack_control(folder, out, version="9.9.9", platform="linux-x86_64", url_prefix="")
            import tarfile
            with tarfile.open(out / entry["url"]) as archive:
                self.assertEqual(sorted(archive.getnames()), ["strata.py", "strata_control/train_policy.py"])

    def test_actions_are_pinned_to_a_commit_with_the_version_beside_it(self):
        used = [(job, s["uses"]) for job, body in self.jobs.items() for s in body["steps"] if "uses" in s]
        self.assertEqual({uses.split("@")[0] for _, uses in used}, set(ACTIONS))
        for job, uses in used:
            name, _, ref = uses.partition("@")
            with self.subTest(job=job, action=name):
                self.assertEqual(ref, ACTIONS[name][0])                               # a full commit id: a tag can be moved, and the publish job holds the key
                self.assertRegex(ref, r"^[0-9a-f]{40}$")
        lines = [line.strip() for line in self.text.splitlines() if re.match(r"\s*(- )?uses:", line)]
        self.assertEqual(len(lines), len(used))
        for line in lines:
            name = line.split("uses:", 1)[1].split("@")[0].strip()
            self.assertTrue(line.endswith(f"uses: {name}@{ACTIONS[name][0]}  # {ACTIONS[name][1]}"), line)
        for job in self.jobs.values():
            for step in job["steps"]:
                if step.get("uses", "").startswith("actions/checkout@"):
                    self.assertIs(step["with"]["persist-credentials"], False)


# ---------------------------------------------------------------------------------------------- the publish steps, run against a stand-in for gh
#
# No rehearsal runs the steps that talk to GitHub's releases, so their first run on GitHub is the first release. Here their scripts run as the
# runner starts them (bash --noprofile --norc -eo pipefail), with a stand-in `gh` first on PATH that keeps releases as folders. The stand-in knows
# the calls the workflow makes and stops on any other, so a call that is changed in the workflow fails here until the stand-in is taught it.
# What this proves is the steps' own logic (what is asked, in what order, what stops a run). It does not prove that GitHub answers as the
# stand-in does: the stand-in follows gh's help text and GitHub's documented behaviour as the author understood them, with no network.

STAND_IN_GH = r'''"""A stand-in for gh. Releases are folders under FAKE_GH_STATE. It knows the calls the Wolf workflow makes, and no other."""
import fnmatch
import json
import os
import shutil
import sys
from pathlib import Path

STATE = Path(os.environ["FAKE_GH_STATE"])
ARGV = sys.argv[1:]
LIST_JQ = ".[] | [.tagName, .isDraft, .isLatest] | @tsv"


def stop(code, text):
    sys.stderr.write("gh (stand-in): " + text + "\n")
    sys.exit(code)


def unknown():
    stop(97, "this is not a call the workflow is known to make: " + json.dumps(ARGV))


def load(name, default):
    path = STATE / name
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default


def save(name, value):
    (STATE / name).write_text(json.dumps(value), encoding="utf-8")


def note(kind, call, tag=""):
    with (STATE / "calls.log").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"kind": kind, "call": call, "tag": tag, "argv": ARGV}) + "\n")


def refused(call, tag="", file=""):
    """True when a rule the test wrote says that this call fails now. A rule may let its first matches pass ("skip")."""
    rules = load("fail.json", [])
    for rule in rules:
        if rule["call"] != call or rule.get("tag", tag) != tag or rule.get("file", file) != file:
            continue
        if rule.get("skip", 0) > 0:
            rule["skip"] -= 1
            save("fail.json", rules)
            return False
        if rule.get("times", 0) > 0:
            rule["times"] -= 1
            save("fail.json", rules)
            return True
    return False


def options(args, values=(), switches=(), many=()):
    """(the plain words, the flags) of a call. A flag that is not listed makes the call an unknown one."""
    plain, found, i = [], {}, 0
    while i < len(args):
        arg = args[i]
        name, equals, value = arg.partition("=")
        if arg in values or arg in many:
            if i + 1 >= len(args) or (arg in values and arg in found):
                unknown()
            if arg in many:
                found.setdefault(arg, []).append(args[i + 1])
            else:
                found[arg] = args[i + 1]
            i += 2
            continue
        if name in switches and (not equals or value in ("true", "false")):
            if name in found:
                unknown()
            found[name] = value != "false"
        elif arg.startswith("-"):
            unknown()
        else:
            plain.append(arg)
        i += 1
    return plain, found


def folder(tag):
    return STATE / "releases" / tag


def release(tag):
    path = folder(tag) / "release.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def keep(tag, meta):
    (folder(tag) / "assets").mkdir(parents=True, exist_ok=True)
    (folder(tag) / "release.json").write_text(json.dumps(meta), encoding="utf-8")


def tags():
    top = STATE / "releases"
    return sorted(p.name for p in top.iterdir() if (p / "release.json").is_file()) if top.is_dir() else []


def publish(tag, meta, latest):
    """A release that becomes public. Its tag is made when it is not there. It becomes the latest release unless the call said --latest=false:
    the worst case for this train, and the reason every call of the workflow says it."""
    known = load("tags.json", {})
    known.setdefault(tag, meta.get("target") or "the head of main")
    save("tags.json", known)
    meta["draft"] = False
    if latest is not False:
        for other in tags():
            theirs = release(other)
            if other != tag and theirs["latest"]:
                theirs["latest"] = False
                keep(other, theirs)
        meta["latest"] = True


if os.environ.get("GH_TOKEN") != "stand-in-token" or not os.environ.get("GH_REPO"):
    stop(4, "no token or no repository in the environment (GH_TOKEN, GH_REPO)")
REPO = os.environ["GH_REPO"]

if ARGV[:2] == ["release", "list"]:
    plain, opt = options(ARGV[2:], values=("--limit", "--json", "--jq"))
    if plain or opt != {"--limit": "1000", "--json": "tagName,isDraft,isLatest", "--jq": LIST_JQ}:
        unknown()
    note("read", "list")
    if refused("list"):
        stop(1, "HTTP 502: the list of releases could not be read")
    for tag in tags():
        meta = release(tag)                              # "tag" in a release's file: a second release under a tag that another one carries (two drafts)
        print("\t".join((meta.get("tag", tag), str(meta["draft"]).lower(), str(meta["latest"]).lower())))
elif ARGV[:2] == ["release", "view"]:
    plain, opt = options(ARGV[2:], values=("--json", "--jq"))
    if len(plain) != 1 or opt not in ({"--json": "assets", "--jq": ".assets[].name"}, {"--json": "body", "--jq": ".body"}):
        unknown()
    note("read", "view", plain[0])
    if refused("view", plain[0]):
        stop(1, "HTTP 502: the release could not be read")
    meta = release(plain[0])
    if meta is None:
        stop(1, "release not found")
    if opt["--json"] == "assets":
        for path in sorted((folder(plain[0]) / "assets").iterdir()):
            print(path.name)
    else:
        print(meta["body"])
elif ARGV[:2] == ["release", "download"]:
    plain, opt = options(ARGV[2:], values=("--dir",), switches=("--clobber",), many=("--pattern",))
    if len(plain) != 1 or "--dir" not in opt or not opt.get("--pattern"):
        unknown()
    note("read", "download", plain[0])
    if refused("download", plain[0]):
        stop(1, "HTTP 502: the download failed")
    if release(plain[0]) is None:
        stop(1, "release not found")
    hits = [p for p in sorted((folder(plain[0]) / "assets").iterdir()) if any(fnmatch.fnmatchcase(p.name, pattern) for pattern in opt["--pattern"])]
    if not hits:
        stop(1, "no assets match the file pattern")
    Path(opt["--dir"]).mkdir(parents=True, exist_ok=True)
    for path in hits:
        target = Path(opt["--dir"]) / path.name
        if target.exists() and not opt.get("--clobber"):
            stop(1, path.name + " already exists (use `--clobber` to overwrite file or `--skip-existing` to skip file)")
        shutil.copyfile(path, target)
elif ARGV[:2] == ["release", "create"]:
    plain, opt = options(ARGV[2:], values=("--target", "--title", "--notes", "--notes-file"), switches=("--verify-tag", "--draft", "--latest"))
    if len(plain) != 1 or "--title" not in opt or ("--notes" in opt) == ("--notes-file" in opt):
        unknown()
    tag = plain[0]
    note("write", "create", tag)
    if refused("create", tag):
        stop(1, "HTTP 422: Repository rule violations found: Cannot create ref due to creations being restricted")
    if release(tag) is not None:
        stop(1, "a release with the same tag name already exists: " + tag)
    if opt.get("--verify-tag") and tag not in load("tags.json", {}):
        stop(1, "tag " + tag + " doesn't exist in the repo " + REPO + ", aborting due to --verify-tag flag")
    body = opt["--notes"] if "--notes" in opt else Path(opt["--notes-file"]).read_text(encoding="utf-8")
    meta = {"draft": True, "latest": False, "title": opt["--title"], "body": body, "target": opt.get("--target", "")}
    if not opt.get("--draft"):
        publish(tag, meta, opt.get("--latest"))
    keep(tag, meta)
elif ARGV[:2] == ["release", "upload"]:
    plain, opt = options(ARGV[2:], switches=("--clobber",))
    if len(plain) < 2:
        unknown()
    tag, files = plain[0], plain[1:]
    note("write", "upload", tag)
    if release(tag) is None:
        stop(1, "release not found")
    for name in files:
        if not Path(name).is_file():
            stop(1, name + ": no such file")
    for name in files:
        target = folder(tag) / "assets" / Path(name).name
        if target.exists():
            if not opt.get("--clobber"):
                stop(1, "asset under the same name already exists: " + target.name)
            target.unlink()                              # --clobber removes the asset first: when the upload then fails, the asset is gone
        if refused("upload", tag, target.name):
            stop(1, "HTTP 502: " + target.name + " was not uploaded")
        shutil.copyfile(name, target)
elif ARGV[:2] == ["release", "edit"]:
    plain, opt = options(ARGV[2:], values=("--title", "--notes-file"), switches=("--draft", "--latest"))
    if len(plain) != 1 or not opt or opt.get("--draft") is True:
        unknown()
    tag = plain[0]
    note("write", "edit", tag)
    if refused("edit", tag):
        stop(1, "HTTP 502: the release was not changed")
    meta = release(tag)
    if meta is None:
        stop(1, "release not found")
    if "--title" in opt:
        meta["title"] = opt["--title"]
    if "--notes-file" in opt:
        meta["body"] = Path(opt["--notes-file"]).read_text(encoding="utf-8")
    if not meta["draft"] or opt.get("--draft") is False:
        if opt.get("--latest") is False:
            meta["latest"] = False
        publish(tag, meta, opt.get("--latest"))
    keep(tag, meta)
elif ARGV[:2] == ["release", "delete-asset"]:
    plain, opt = options(ARGV[2:], switches=("--yes",))
    if len(plain) != 2 or not opt.get("--yes"):
        unknown()
    note("write", "delete-asset", plain[0])
    path = folder(plain[0]) / "assets" / plain[1]
    if not path.is_file():
        stop(1, "asset " + plain[1] + " not found in release " + plain[0])
    path.unlink()
elif ARGV[:1] == ["api"]:
    plain, opt = options(ARGV[1:], values=("--method", "-f", "-F"))
    prefix = "repos/" + REPO + "/git/refs/tags/"
    if len(plain) != 1 or not plain[0].startswith(prefix) or set(opt) != {"--method", "-f", "-F"} or opt["--method"] != "PATCH" \
            or not opt["-f"].startswith("sha=") or opt["-F"] != "force=true":
        unknown()
    tag = plain[0][len(prefix):]
    note("write", "api", tag)
    if refused("api", tag):
        stop(1, "HTTP 422: Repository rule violations found: Cannot update this protected ref")
    known = load("tags.json", {})
    if tag not in known:
        stop(1, "HTTP 422: Reference does not exist")
    known[tag] = opt["-f"][len("sha="):]
    save("tags.json", known)
    print(json.dumps({"ref": "refs/tags/" + tag, "object": {"sha": known[tag]}}))
else:
    unknown()
'''

STAND_IN_CURL = r'''"""A stand-in for curl: the one download the publish job makes after it has published, read from the stand-in's rolling release."""
import json
import os
import shutil
import sys
from pathlib import Path

args, out, url, i = sys.argv[1:], None, None, 0
while i < len(args):
    arg = args[i]
    if arg in ("--connect-timeout", "--max-time", "--retry", "--retry-delay", "-o"):
        if arg == "-o":
            out = args[i + 1]
        i += 2
    elif arg in ("-fsSL", "--retry-all-errors"):
        i += 1
    elif arg.startswith("-") or url is not None:
        sys.exit("curl (stand-in): this is not a call the workflow is known to make: " + json.dumps(args))
    else:
        url, i = arg, i + 1
base = os.environ["FAKE_ROLLING_URL"] + "/"
if out is None or url is None or not url.startswith(base) or "/" in url[len(base):]:
    sys.exit("curl (stand-in): this is not a call the workflow is known to make: " + json.dumps(args))
folder = Path(os.environ["FAKE_GH_STATE"]) / "releases" / base.rstrip("/").rsplit("/", 1)[1]
meta, source = folder / "release.json", folder / "assets" / url[len(base):]
if not meta.is_file() or json.loads(meta.read_text(encoding="utf-8"))["draft"] or not source.is_file():
    sys.stderr.write("curl: (22) The requested URL returned error: 404\n")
    sys.exit(22)
shutil.copyfile(source, out)
'''

STAND_IN_GIT = """#!/bin/sh
# A stand-in for git: the publish steps ask it one thing, the commit of the checkout.
if [ "$#" = 2 ] && [ "$1" = rev-parse ] && [ "$2" = 'HEAD^{commit}' ]; then
  echo "$FAKE_COMMIT"
  exit 0
fi
echo "git (stand-in): this is not a call the publish steps are known to make: $*" >&2
exit 97
"""

STAND_IN_SLEEP = """#!/bin/sh
# A stand-in for sleep: the wait between two tries of an upload is written down, not waited.
echo "$1" >> "$FAKE_GH_STATE/sleeps.log"
"""


def run_script(run: str, cwd: Path, env: dict, where: Path) -> subprocess.CompletedProcess:
    """One step's script, started as GitHub's runner starts a step with `shell: bash`."""
    script = Path(where) / "step.sh"
    with open(script, "w", encoding="utf-8", newline="\n") as stream:
        stream.write(run)
    return subprocess.run(["bash", "--noprofile", "--norc", "-eo", "pipefail", str(script)], cwd=cwd, env=env, capture_output=True, text=True, timeout=120)


@unittest.skipIf(os.name == "nt", "the publish job runs on Linux: its steps are bash scripts, and so are the stand-ins")
@unittest.skipUnless(shutil.which("bash"), "no bash here to run the steps with")
class PublishSteps(unittest.TestCase):
    """The steps of the publish job from the first one that talks to GitHub, run in order against the stand-in, as one run of the job on a fresh
    runner. A run stops at the first step that fails, as a job does."""
    REPOSITORY = "kingdonb/Strata"
    COMMIT, LATER_COMMIT = "c0ffee" + "0" * 34, "decade" + "1" * 34
    MBP_RTX = "v0.2.35-mbp.rtx.2"

    @classmethod
    def setUpClass(cls):
        import yaml
        steps = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]["publish"]["steps"]
        names = [s.get("name") for s in steps]
        cls.after_the_notes = steps[names.index("Write the release notes") + 1:]

    def setUp(self):
        self.top = Path(tempfile.mkdtemp(prefix="strata-wolf-gh-"))
        self.addCleanup(shutil.rmtree, self.top, True)
        self.state, self.bin, self.checkout, self.home = (self.top / name for name in ("state", "bin", "checkout", "home"))
        for folder in (self.state, self.bin, self.checkout, self.home):
            folder.mkdir()
        python = sys.executable
        for name, source in (("gh", STAND_IN_GH), ("curl", STAND_IN_CURL)):
            (self.bin / f"{name}.py").write_text(source, encoding="utf-8")
            self.program(name, f'#!/bin/sh\nexec "{python}" -I "{self.bin / (name + ".py")}" "$@"\n')
        self.program("python", f'#!/bin/sh\nexec "{python}" "$@"\n')
        self.program("git", STAND_IN_GIT)
        self.program("sleep", STAND_IN_SLEEP)
        self.runners = 0
        self.temp = None

    def program(self, name: str, text: str) -> None:
        path = self.bin / name
        with open(path, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
        path.chmod(0o755)

    # ------------------------------------------------------------------ the stand-in's state, as a test sets it up and reads it
    def json(self, name: str, default):
        path = self.state / name
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default

    def tag(self, name: str, commit: str | None = None) -> None:
        """A tag that was pushed."""
        tags = self.json("tags.json", {})
        tags[name] = commit or self.COMMIT
        (self.state / "tags.json").write_text(json.dumps(tags), encoding="utf-8")

    def set_release(self, name: str, /, **meta) -> None:
        """A release as the stand-in keeps it: a folder called after its tag. `tag=` gives a second release under a tag another one carries."""
        folder = self.state / "releases" / name
        (folder / "assets").mkdir(parents=True, exist_ok=True)
        was = json.loads((folder / "release.json").read_text(encoding="utf-8")) if (folder / "release.json").is_file() else {"draft": False, "latest": False, "title": name, "body": "", "target": ""}
        (folder / "release.json").write_text(json.dumps({**was, **meta}), encoding="utf-8")

    def meta(self, tag: str) -> dict | None:
        path = self.state / "releases" / tag / "release.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None

    def assets(self, tag: str) -> dict:
        return {p.name: p.read_bytes() for p in sorted((self.state / "releases" / tag / "assets").iterdir())}

    def calls(self, since: int = 0) -> list[dict]:
        path = self.state / "calls.log"
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()][since:] if path.is_file() else []

    def fails(self, **rule) -> None:
        """The stand-in refuses the calls this names: call (list, view, download, create, upload, edit, api), tag, file, times, skip."""
        rules = self.json("fail.json", [])
        rules.append({"times": 1, **rule})
        (self.state / "fail.json").write_text(json.dumps(rules), encoding="utf-8")

    def sleeps(self) -> list[str]:
        path = self.state / "sleeps.log"
        return path.read_text(encoding="utf-8").split() if path.is_file() else []

    @staticmethod
    def built(sequence: int, run: str, version: str = "0.2.35") -> dict:
        """The nine files of a release folder, as the steps before left them (the Control packages, the Cascade-3 and Glimmer engines the two
        engine jobs built, the installers and the signed feed). `run` tells two builds of one release apart: a feed signed again has another time in it, and an
        archive packed again has other bytes."""
        return {f"strata-control-{version}-linux-x86_64.tar.gz": f"the Linux archive of {sequence}, built in run {run}".encode(),
                f"strata-control-{version}-macos-arm64.tar.gz": f"the Mac archive of {sequence}, built in run {run}".encode(),
                f"strata-cascade3-0.9.9-linux-x86_64-cuda-cuda13.tar.gz": f"the Cascade-3 engine of {sequence}, built in run {run}".encode(),
                f"strata-glimmer-0.9.9.1-linux-x86_64-cuda-cuda13.tar.gz": f"the fork's Glimmer engine of {sequence}, built in run {run}".encode(),
                "install-manifest.txt": f"the manifest of {sequence}, run {run}\n".encode(), "install.sh": b"#!/bin/sh\n", "install.ps1": b"# the installer\r\n",
                "strata-feed.json": json.dumps({"sequence": sequence, "generated_at": run}).encode(), "strata-feed.json.sig": f"signed in run {run}".encode()}

    # ------------------------------------------------------------------ one run of the job
    def step_env(self, step: dict, tag: str, n: int, commit: str) -> dict:
        values = {"${{ github.token }}": "stand-in-token", "${{ github.repository }}": self.REPOSITORY, "${{ needs.plan.outputs.tag }}": tag,
                  "${{ needs.plan.outputs.n }}": str(n), "${{ needs.plan.outputs.rolling_tag }}": "wolf", "${{ needs.plan.outputs.rolling_url }}": ROLLING}
        env = {"PATH": f"{self.bin}{os.pathsep}{os.environ.get('PATH', '')}", "HOME": str(self.home), "RUNNER_TEMP": str(self.temp),
               "GITHUB_OUTPUT": str(self.temp / "github-output.txt"), "FAKE_GH_STATE": str(self.state), "FAKE_ROLLING_URL": ROLLING, "FAKE_COMMIT": commit}
        for key, value in step.get("env", {}).items():
            self.assertIn(value, values, f"{step['name']}: the test has no value for {key}: {value}")
            env[key] = values[value]
        return env

    def run_step(self, name: str, tag: str, n: int, commit: str | None = None) -> subprocess.CompletedProcess:
        step = next(s for s in self.after_the_notes if s["name"] == name)
        self.assertNotIn("${{", step["run"])
        return run_script(step["run"], self.checkout, self.step_env(step, tag, n, commit or self.COMMIT), self.temp)

    def release_run(self, tag: str, n: int, files: dict, *, notes: str = "", commit: str | None = None) -> list[tuple[str, subprocess.CompletedProcess]]:
        """One run of the publish job on a fresh runner, from the first step that talks to GitHub. The release folder holds `files` and the notes are
        written, as the steps before leave them. The second run of the two checks is left out: it is the release tool's own, tested above."""
        self.runners += 1
        self.temp = self.top / f"runner-{self.runners}"
        (self.temp / "release").mkdir(parents=True)
        for name, data in files.items():
            (self.temp / "release" / name).write_bytes(data)
        (self.temp / "notes.md").write_text(notes or f"The notes of {tag}, written in run {self.runners}.\n", encoding="utf-8")
        done = []
        for step in self.after_the_notes:
            if step["name"] == RECHECK:
                continue
            done.append((step["name"], self.run_step(step["name"], tag, n, commit)))
            if done[-1][1].returncode != 0:
                break
        return done

    def folder_now(self) -> dict:
        """The release folder of the last run, as its steps left it."""
        return {p.name: p.read_bytes() for p in sorted((self.temp / "release").iterdir())}

    def passed(self, done: list) -> str:
        for name, result in done:
            self.assertEqual(result.returncode, 0, f"{name}\n{result.stdout}\n{result.stderr}")
        self.assertEqual([name for name, _ in done], [s["name"] for s in self.after_the_notes if s["name"] != RECHECK])
        return "".join(result.stdout + result.stderr for _, result in done)

    def stopped_at(self, done: list, name: str) -> str:
        """The run stopped at this step: what the step said."""
        self.assertEqual(done[-1][0], name, [(n, r.returncode) for n, r in done])
        for earlier, result in done[:-1]:
            self.assertEqual(result.returncode, 0, f"{earlier}\n{result.stdout}\n{result.stderr}")
        self.assertNotIn(done[-1][1].returncode, (0, 97), done[-1][1].stderr)         # (97: the stand-in did not know a call. That is a fault of the test, not a stop)
        return done[-1][1].stdout + done[-1][1].stderr

    def said(self, done: list, name: str) -> str:
        return next(result.stdout + result.stderr for step, result in done if step == name)

    def first_release(self, n: int = 1, run: str = "a") -> tuple[str, dict]:
        tag, files = f"v0.2.35-wolf.{n}", self.built(160500 + n, run)
        self.tag(tag)
        self.passed(self.release_run(tag, n, files))
        return tag, files

    # ------------------------------------------------------------------ the cases
    def test_the_steps_it_runs_are_the_publish_jobs_own(self):
        names = [s["name"] for s in self.after_the_notes]
        self.assertEqual(names, [GUARD, ROLLING_EXISTS, PUBLISH_TAG, RECHECK, ROLLING_UPDATE, READ_BACK, NOT_LATEST])
        left_out = [s["name"] for s in self.after_the_notes if not talks_to_github(s) and "curl " not in s["run"]]
        self.assertEqual(left_out, [RECHECK])                                         # the one step here that runs neither gh nor curl: the release tool's two checks

    def test_a_first_release_makes_the_rolling_release_then_the_tags_then_fills_both(self):
        self.set_release(self.MBP_RTX, latest=True)                                   # the other train's release is the repository's latest one, and stays it
        tag, files = "v0.2.35-wolf.1", self.built(160501, "a")
        self.tag(tag)
        done = self.release_run(tag, 1, files)
        said = self.passed(done)
        self.assertEqual(self.assets(tag), files)
        self.assertEqual(self.assets("wolf"), files)
        self.assertEqual({name: (self.meta(name)["draft"], self.meta(name)["latest"]) for name in (tag, "wolf", self.MBP_RTX)},
                         {tag: (False, False), "wolf": (False, False), self.MBP_RTX: (False, True)})
        self.assertEqual(self.meta(tag)["title"], f"Strata {tag}")
        self.assertEqual(self.meta("wolf")["title"], f"Strata Wolf (rolling): {tag}")
        self.assertEqual(self.meta("wolf")["body"], self.meta(tag)["body"])
        self.assertIn(f"The notes of {tag}", self.meta(tag)["body"])
        self.assertEqual(self.json("tags.json", {})["wolf"], self.COMMIT)             # made at the commit of the checkout
        self.assertIn("this is the first one", self.said(done, GUARD))
        self.assertNotIn("::warning::", said)
        self.assertNotIn("::error::", said)
        calls = self.calls()
        self.assertEqual(calls[0]["call"], "list")                                    # the run begins by asking, and writes nothing while it asks
        writes = [c for c in calls if c["kind"] == "write"]
        self.assertEqual((writes[0]["call"], writes[0]["tag"]), ("create", "wolf"))   # the rolling release, and with it the tag `wolf`, before anything of the tag is out
        self.assertEqual([(c["call"], c["tag"]) for c in writes[1:4]], [("create", tag), ("upload", tag), ("edit", tag)])
        rolling = [c["argv"][3] for c in writes if (c["call"], c["tag"]) == ("upload", "wolf")]
        self.assertEqual(sorted(rolling), sorted(files))                              # one file per call
        self.assertEqual(rolling[-2:], ["strata-feed.json", "strata-feed.json.sig"])  # the feed and its signature go up last
        self.assertEqual([(c["call"], c["tag"]) for c in writes[-2:]], [("edit", "wolf"), ("api", "wolf")])
        self.assertEqual(self.sleeps(), [])

    def test_the_next_release_replaces_the_rolling_files_and_leaves_the_record_alone(self):
        first, files_1 = self.first_release()
        second, files_2 = "v0.2.35-wolf.2", self.built(160502, "b")                   # the same upstream version: the archives have the same names
        self.tag(second, self.LATER_COMMIT)
        said = self.passed(self.release_run(second, 2, files_2, commit=self.LATER_COMMIT))
        self.assertNotIn("::warning::", said)
        self.assertEqual(self.assets("wolf"), files_2)
        self.assertEqual(self.assets(second), files_2)
        self.assertEqual(self.assets(first), files_1)
        self.assertEqual(self.meta("wolf")["title"], f"Strata Wolf (rolling): {second}")
        self.assertEqual(self.json("tags.json", {})["wolf"], self.LATER_COMMIT)       # the tag follows the release
        third, files_3 = "v0.2.36-wolf.1", self.built(161501, "c", version="0.2.36")  # the next upstream version: other archive names
        self.tag(third)
        said = self.passed(self.release_run(third, 1, files_3))
        self.assertNotIn("::warning::", said)
        self.assertEqual(self.assets("wolf"), files_3)                                # the archives of the release before are gone from the rolling release
        self.assertEqual(self.assets(second), files_2)
        self.assertFalse([name for name in (first, second, third, "wolf") if self.meta(name)["latest"] or self.meta(name)["draft"]])

    def test_the_same_tag_again_puts_the_records_own_bytes_on_the_rolling_release(self):
        tag, record = self.first_release()
        notes = self.meta(tag)["body"]
        for label, commit in (("the job is run again", self.COMMIT), ("the tag was pushed again on another commit", self.LATER_COMMIT)):
            with self.subTest(case=label):
                before = len(self.calls())
                again = self.built(160501, "another run")                             # signed again: another time in the feed, another signature
                self.assertNotEqual(again, record)
                done = self.release_run(tag, 1, again, notes="Notes written in the later run.\n", commit=commit)
                self.passed(done)
                self.assertEqual(self.assets(tag), record)                            # the record is not changed
                self.assertEqual(self.assets("wolf"), record)                         # and the address serves the record's bytes, not this run's
                self.assertEqual(self.folder_now(), record)                           # the folder the two checks and the read-back look at is the record's
                self.assertEqual(self.meta("wolf")["body"].strip(), notes.strip())    # the notes are the record's too
                self.assertEqual((self.temp / "notes.md").read_text(encoding="utf-8").strip(), notes.strip())
                self.assertIn(f"::warning::The release {tag} was published before this run.", self.said(done, PUBLISH_TAG))
                self.assertFalse([c for c in self.calls(before) if c["kind"] == "write" and c["tag"] == tag])
                self.assertEqual(self.json("tags.json", {})[tag], self.COMMIT)

    def test_an_older_release_stops_before_anything_is_written(self):
        newer, files = self.first_release(n=3)
        older = "v0.2.35-wolf.2"
        self.tag(older)
        before = len(self.calls())
        done = self.release_run(older, 2, self.built(160502, "late"))
        self.assertIn("The rolling release is newer than this release", self.stopped_at(done, GUARD))
        self.assertIn("serves sequence 160503; this release is 160502", self.said(done, GUARD))
        self.assertEqual({c["kind"] for c in self.calls(before)}, {"read"})           # it asked, and wrote nothing
        self.assertIsNone(self.meta(older))
        self.assertEqual(self.assets("wolf"), files)
        self.assertEqual(self.meta("wolf")["title"], f"Strata Wolf (rolling): {newer}")
        for label, feed in (("no sequence", b'{"generated_at": "x"}'), ("a sequence that is not a number", b'{"sequence": "160501"}'), ("not a feed", b"<html>")):
            with self.subTest(rolling_feed=label):                                    # a rolling feed that cannot be compared stops the run too
                (self.state / "releases" / "wolf" / "assets" / "strata-feed.json").write_bytes(feed)
                done = self.release_run("v0.2.35-wolf.4", 4, self.built(160504, "d"))
                said = self.stopped_at(done, GUARD)
                self.assertIn("has no sequence that can be read, so nobody can say which is newer. Nothing was published.", said)   # said in plain words,
                self.assertNotIn("Traceback", said)                                   # not as a crash of the comparison
                self.assertIsNone(self.meta("v0.2.35-wolf.4"))

    def test_a_number_that_does_not_follow_is_a_warning_and_stops_nothing(self):
        tag = "v0.2.35-wolf.3"                                                        # the first release of the train, and not N = 1
        self.tag(tag)
        done = self.release_run(tag, 3, self.built(160503, "a"))
        self.passed(done)
        self.assertIn("::warning::This is the first Wolf release and its N is 3, not 1", self.said(done, GUARD))
        for label, tag, n, sequence, version, words in (("two numbers skipped", "v0.2.35-wolf.6", 6, 160506, "0.2.35", "serves release 3 of the same upstream version: 2 number(s) were skipped"),
                                                        ("the next number", "v0.2.35-wolf.7", 7, 160507, "0.2.35", None),
                                                        ("the next upstream version, not N = 1", "v0.2.36-wolf.2", 2, 161502, "0.2.36", "its N is 2, not 1")):
            with self.subTest(case=label):
                self.tag(tag)
                done = self.release_run(tag, n, self.built(sequence, "b", version=version))
                said = self.passed(done)
                self.assertEqual(self.assets("wolf"), self.assets(tag))
                if words:
                    self.assertIn("::warning::", self.said(done, GUARD))
                    self.assertIn(words, self.said(done, GUARD))
                else:
                    self.assertNotIn("::warning::", said)

    def test_an_upload_that_fails_once_is_tried_again(self):
        self.first_release()
        tag, files = "v0.2.35-wolf.2", self.built(160502, "b")
        self.tag(tag)
        self.fails(call="upload", tag="wolf", file="install-manifest.txt", times=2)
        said = self.passed(self.release_run(tag, 2, files))
        self.assertEqual(self.sleeps(), ["10", "10"])                                 # two waits, the third try worked
        self.assertEqual(self.assets("wolf"), files)
        self.assertNotIn("::error::", said)

    def test_an_upload_that_keeps_failing_stops_the_run_and_a_run_made_again_sets_the_address_right(self):
        _, files_1 = self.first_release()
        tag, files_2 = "v0.2.35-wolf.2", self.built(160502, "b")
        self.tag(tag)
        self.fails(call="upload", tag="wolf", file="install-manifest.txt", times=3)
        done = self.release_run(tag, 2, files_2)
        said = self.stopped_at(done, ROLLING_UPDATE)
        self.assertIn("::error::install-manifest.txt could not be put on the rolling release in three tries.", said)
        self.assertIn("run this job again", said)
        self.assertEqual(self.sleeps(), ["10", "10"])
        # what the address holds now: the new archives, no manifest (gh removed it before the upload that failed), the feed of the release before.
        # An install in this state stops; it does not install something unsigned. The tag's own release is whole.
        half = self.assets("wolf")
        self.assertNotIn("install-manifest.txt", half)
        self.assertEqual(half["strata-control-0.2.35-linux-x86_64.tar.gz"], files_2["strata-control-0.2.35-linux-x86_64.tar.gz"])
        self.assertEqual(half["strata-feed.json"], files_1["strata-feed.json"])
        self.assertEqual(self.assets(tag), files_2)
        self.assertEqual(self.meta("wolf")["title"], "Strata Wolf (rolling): v0.2.35-wolf.1")
        done = self.release_run(tag, 2, self.built(160502, "the run made again"))    # the cure the message names: the job is run again
        self.passed(done)
        self.assertEqual(self.assets("wolf"), files_2)                                # the address is whole again, with the record's bytes
        self.assertEqual(self.assets(tag), files_2)
        self.assertEqual(self.meta("wolf")["title"], f"Strata Wolf (rolling): {tag}")

    def test_a_failed_upload_to_the_tags_release_leaves_a_draft_that_the_next_run_fills(self):
        tag, files = "v0.2.35-wolf.1", self.built(160501, "a")
        self.tag(tag)
        self.fails(call="upload", tag=tag, file="strata-feed.json")
        done = self.release_run(tag, 1, files, notes="Built from commit c0ffee000000.\n")
        self.stopped_at(done, PUBLISH_TAG)
        self.assertIs(self.meta(tag)["draft"], True)                                  # nothing of the release is public yet
        self.assertEqual(self.meta(tag)["body"], "Built from commit c0ffee000000.\n")  # the draft carries the notes of the run that made it
        self.assertEqual(self.assets("wolf"), {})                                     # the rolling release was made and holds no file
        before = len(self.calls())
        self.tag(tag, self.LATER_COMMIT)                                              # the tag is moved to another commit before the job runs again
        again = self.built(160501, "the run made again")
        done = self.release_run(tag, 1, again, notes="Built from commit decade111111.\n", commit=self.LATER_COMMIT)
        self.passed(done)
        self.assertIn("this is the first one", self.said(done, GUARD))                # a rolling release without a feed: nothing to compare
        self.assertEqual(self.assets(tag), again)                                     # a draft is filled with this run's files, all of them
        self.assertEqual(self.assets("wolf"), again)
        self.assertEqual((self.meta(tag)["draft"], self.meta(tag)["latest"]), (False, False))
        self.assertEqual(self.meta(tag)["body"], "Built from commit decade111111.\n")  # ... and is published with this run's notes: the record names the commit its files were built from
        self.assertEqual(self.meta("wolf")["body"], self.meta(tag)["body"])           # the two releases say the same
        self.assertEqual(self.folder_now(), again)                                    # this run's own folder went on to the rolling release
        self.assertFalse([c for c in self.calls(before) if c["call"] == "create"])    # neither release is made a second time
        edits = [c for c in self.calls(before) if c["call"] == "edit" and c["tag"] == tag]
        self.assertEqual(len(edits), 1)                                               # one call publishes the draft and gives it the notes

    def test_two_releases_under_one_tag_stop_the_run_before_it_writes(self):
        """GitHub lets two drafts carry one tag. Which of them a later call would fill is not this workflow's to guess."""
        self.first_release()
        tag = "v0.2.35-wolf.2"
        self.tag(tag)
        self.set_release(tag, draft=True)
        self.set_release("a second draft", draft=True, tag=tag)
        before = len(self.calls())
        done = self.release_run(tag, 2, self.built(160502, "b"))
        said = self.stopped_at(done, PUBLISH_TAG)
        self.assertIn(f"::error::More than one release carries the tag {tag}.", said)
        self.assertEqual({c["kind"] for c in self.calls(before)}, {"read"})
        self.assertEqual(self.assets(tag), {})
        self.assertIs(self.meta(tag)["draft"], True)

    def test_a_refused_move_of_the_rolling_tag_is_a_warning_and_the_release_stands(self):
        self.first_release()
        tag, files = "v0.2.35-wolf.2", self.built(160502, "b")
        self.tag(tag, self.LATER_COMMIT)
        self.fails(call="api", tag="wolf")
        done = self.release_run(tag, 2, files, commit=self.LATER_COMMIT)
        self.passed(done)                                                             # every step ran, the read-back and the last check among them
        said = self.said(done, ROLLING_UPDATE)
        self.assertIn(f"::warning::The tag wolf was not moved to {self.LATER_COMMIT}.", said)
        self.assertIn("Cannot update this protected ref", said)                       # what GitHub said stays in the log
        self.assertEqual(self.json("tags.json", {})["wolf"], self.COMMIT)
        self.assertEqual(self.meta("wolf")["title"], f"Strata Wolf (rolling): {tag}")
        self.assertEqual(self.assets("wolf"), files)

    def test_a_refused_rolling_release_stops_the_run_before_the_tag_is_published(self):
        tag = "v0.2.35-wolf.1"
        self.tag(tag)
        self.fails(call="create", tag="wolf")                                         # a ruleset that lets nobody make the tag `wolf`
        done = self.release_run(tag, 1, self.built(160501, "a"))
        self.assertIn("creations being restricted", self.stopped_at(done, ROLLING_EXISTS))
        self.assertIsNone(self.meta(tag))                                             # not even a draft
        self.assertIsNone(self.meta("wolf"))
        self.assertEqual([(c["call"], c["tag"]) for c in self.calls() if c["kind"] == "write"], [("create", "wolf")])

    def test_a_call_that_fails_stops_the_step_that_made_it(self):
        self.first_release(n=3)
        for label, rule in (("the list", {"call": "list"}), ("the rolling release's files", {"call": "view", "tag": "wolf"}), ("the rolling feed", {"call": "download", "tag": "wolf"})):
            with self.subTest(guard_cannot_read=label):                               # an older release must not get through because GitHub did not answer
                self.tag("v0.2.35-wolf.2")
                before = len(self.calls())
                self.fails(**rule)
                done = self.release_run("v0.2.35-wolf.2", 2, self.built(160502, "late"))
                said = self.stopped_at(done, GUARD)
                self.assertIn("HTTP 502", said)                                       # what GitHub said is in the log
                self.assertNotIn("this is the first one", said)
                self.assertEqual({c["kind"] for c in self.calls(before)}, {"read"})
                self.assertIsNone(self.meta("v0.2.35-wolf.2"))
        for n, (skip, step, published) in enumerate(((1, ROLLING_EXISTS, False), (2, PUBLISH_TAG, False), (3, NOT_LATEST, True)), start=4):
            with self.subTest(list_fails_in=step):
                tag, files = f"v0.2.35-wolf.{n}", self.built(160500 + n, "x")
                self.tag(tag)
                before = len(self.calls())
                self.fails(call="list", skip=skip)
                done = self.release_run(tag, n, files)
                self.assertIn("HTTP 502", self.stopped_at(done, step))
                self.assertEqual(self.meta(tag) is not None, published)
                if not published:
                    self.assertEqual({c["kind"] for c in self.calls(before)}, {"read"})
                else:
                    self.assertEqual(self.assets("wolf"), files)                      # the last step only looks: the release is out, and the run is red

    def test_a_wolf_release_that_github_calls_the_latest_fails_the_last_step(self):
        self.set_release(self.MBP_RTX, latest=True)
        tag, _ = self.first_release()
        for latest, wolf in ((self.MBP_RTX, False), (None, False), ("wolf", True), (tag, True)):
            with self.subTest(latest=latest):
                for name in (self.MBP_RTX, "wolf", tag):
                    self.set_release(name, latest=name == latest)
                done = self.run_step(NOT_LATEST, tag, 1)
                self.assertIn(f"latest release: {latest or 'none'}", done.stdout)
                self.assertEqual(done.returncode, 1 if wolf else 0, done.stdout + done.stderr)
                self.assertEqual(f"::error::GitHub shows the Wolf release {latest} as the latest release of this repository" in done.stdout, wolf)

    def test_a_release_made_without_saying_not_latest_would_be_caught(self):
        """What the last step is for, and that the stand-in would show it: a release published without --latest=false becomes the latest one."""
        self.first_release()
        self.set_release(self.MBP_RTX, latest=True)
        env = self.step_env({"name": "by hand", "env": {"GH_TOKEN": "${{ github.token }}", "GH_REPO": "${{ github.repository }}"}}, "v0.2.35-wolf.1", 1, self.COMMIT)
        run_script('gh release edit wolf --title "edited by hand"\n', self.checkout, env, self.temp)
        self.assertIs(self.meta("wolf")["latest"], True)
        self.assertEqual(self.run_step(NOT_LATEST, "v0.2.35-wolf.1", 1).returncode, 1)

    def test_the_stand_in_stops_on_a_call_the_workflow_does_not_make(self):
        self.first_release()
        env = self.step_env({"name": "by hand", "env": {"GH_TOKEN": "${{ github.token }}", "GH_REPO": "${{ github.repository }}"}}, "v0.2.35-wolf.1", 1, self.COMMIT)
        for script in ("gh release view wolf --json assets", "gh release view --json tagName --jq .tagName", "gh release delete wolf --yes", "gh release list",
                       "gh release upload wolf install.sh --clobber --repo other/place", 'gh release edit wolf --draft', "gh api repos/kingdonb/Strata/releases"):
            with self.subTest(call=script):
                done = run_script(script + "\n", self.temp / "release", env, self.temp)
                self.assertEqual(done.returncode, 97, done.stderr)
        done = run_script("gh release list --limit 1000 --json tagName,isDraft,isLatest --jq '.[] | [.tagName, .isDraft, .isLatest] | @tsv'\n", self.checkout, {**env, "GH_TOKEN": ""}, self.temp)
        self.assertEqual(done.returncode, 4)                                          # and it answers nobody who brings no token


@unittest.skipIf(os.name == "nt", "the plan job runs on Linux: its steps are bash scripts")
@unittest.skipUnless(shutil.which("bash") and shutil.which("git"), "bash and git are needed to run the step")
class TaggedCommit(unittest.TestCase):
    """The plan job's step "The tagged commit is on main", run with git in a small repository made here."""

    def setUp(self):
        import yaml
        plan = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]["plan"]["steps"]
        self.run_text = next(s for s in plan if s.get("name") == ON_MAIN)["run"]
        self.top = Path(tempfile.mkdtemp(prefix="strata-wolf-main-"))
        self.addCleanup(shutil.rmtree, self.top, True)
        self.repo = self.top / "repo"
        self.repo.mkdir()
        self.env = {"PATH": os.environ.get("PATH", ""), "HOME": str(self.top), "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull, "GIT_TERMINAL_PROMPT": "0"}
        self.git("init", "-q")
        self.git("symbolic-ref", "HEAD", "refs/heads/main")
        self.first, self.second = self.commit("one"), self.commit("two")
        self.git("checkout", "-q", "-b", "work")
        self.aside = self.commit("a commit that is on no main")
        self.git("update-ref", "refs/remotes/origin/main", self.second)              # what a checkout with the whole history has

    def git(self, *args: str) -> str:
        done = subprocess.run(["git", "-c", "user.name=a test", "-c", "user.email=test@example.invalid", "-c", "commit.gpgsign=false", "-c", "tag.gpgsign=false", *args],
                              cwd=self.repo, env=self.env, capture_output=True, text=True, timeout=60)
        self.assertEqual(done.returncode, 0, done.stderr)
        return done.stdout.strip()

    def commit(self, text: str) -> str:
        (self.repo / "file.txt").write_text(text + "\n", encoding="utf-8")
        self.git("add", "file.txt")
        self.git("commit", "-q", "-m", text)
        return self.git("rev-parse", "HEAD")

    def step(self, at: str) -> subprocess.CompletedProcess:
        self.git("checkout", "-q", "--detach", at)
        return run_script(self.run_text, self.repo, self.env, self.top)

    def test_a_commit_of_main_passes_and_any_other_stops_the_release(self):
        for label, at in (("the head of main", self.second), ("an earlier commit of main", self.first)):
            with self.subTest(commit=label):
                done = self.step(at)
                self.assertEqual((done.returncode, done.stderr), (0, ""))
                self.assertEqual(done.stdout.strip(), f"the tagged commit {at} is on main")
        done = self.step(self.aside)
        self.assertEqual(done.returncode, 1)
        self.assertIn(f"::error::The tagged commit {self.aside} is not on main.", done.stdout)
        self.assertIn("Nothing is built.", done.stdout)

    def test_an_annotated_tag_is_judged_by_its_commit(self):
        self.git("checkout", "-q", "--detach", self.second)
        self.git("tag", "-a", "v9.9.9-wolf.1", "-m", "an annotated tag")
        done = self.step("v9.9.9-wolf.1")
        self.assertEqual((done.returncode, done.stdout.strip()), (0, f"the tagged commit {self.second} is on main"))

    def test_a_checkout_that_does_not_know_main_stops_the_release(self):
        self.git("update-ref", "-d", "refs/remotes/origin/main")
        done = self.step(self.second)                                                 # the commit is on the local branch main: only origin/main counts
        self.assertEqual(done.returncode, 1)
        self.assertIn("::error::This checkout has no origin/main", done.stdout)
        self.assertNotIn("is not on main", done.stdout)                               # the answer is unknown, and the step says that and nothing else
        self.assertEqual(done.stderr, "")


if __name__ == "__main__":
    unittest.main()
