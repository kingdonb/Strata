"""kingdonb fork: the container images of a fork release (tools/fork/fork_image.py, tools/fork/image/, docs/FORK_IMAGE.md).

An image is made from one published release of one train. It holds the Terminal and the engines that release's signed feed names for an NVIDIA
card on Linux with CUDA 13, and it has no update path. What is pinned here:

* the name of an image, and that no name is ever "latest";
* whose feed the build accepts: one signed with the release's own train key, on that train's channel, with that release's sequence;
* which package it takes for each model shape (the one a Terminal of that train would take), with and without a main engine;
* what it refuses on the way in: a package signed by the other train's key, a changed archive, a manifest that says something else than the feed;
* the Terminal that goes into the image: the release's own Control package, with that train's keys, address, channel and policy;
* that the image's Terminal starts the fork-signed engine and refuses one signed by the other train's key (tools/fork/image/selfcheck.py);
* that nothing in the image reads an update feed, whatever the environment says.

No test needs a container engine, a GPU or the network: every feed here is a folder or a server on 127.0.0.1, signed with throwaway keys.

    python -m pytest -q terminal/tests/terminal/test_fork_image.py
"""
from __future__ import annotations

import contextlib
import json
import os
import platform
import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]              # terminal/
REPO = ROOT.parent
for extra in (ROOT, REPO / "tools" / "fork", REPO / "tools" / "packaging"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import feed_tool  # noqa: E402
import fork_image as fi  # noqa: E402
import fork_release as fr  # noqa: E402
import strata_cli  # noqa: E402
from strata_control import engine_component as ec, feed as feedmod, shape_engine, signing  # noqa: E402
from tests.terminal import update_fixture as fx  # noqa: E402

WOLF_TAG, MBP_TAG = "v0.2.47-wolf.1", "v0.2.47-mbp.rtx.1"
#: the three keys every case knows: upstream's stand-in, this train's and the other train's. Made once: a key pair is slow in pure Python
KEYS: dict = {}
#: a PC with one NVIDIA card that both CUDA builds have code for, as `updater.detect_hardware` would describe it
NVIDIA_PC = {"platform": "linux-x86_64", "backend": "cuda", "nvidia_driver": "595.112", "cuda_archs": ["sm_86"], "runtime": None}


def key(name: str) -> dict:
    if name not in KEYS:
        KEYS[name] = fx.make_key()
    return KEYS[name]


@contextlib.contextmanager
def linux_pc():
    """`update_fixture.cuda_pc` for a block instead of a test case: the packager, the feed tool and the resolver all see a Linux x86_64 machine."""
    with mock.patch.object(platform, "system", lambda: "Linux"), mock.patch.object(platform, "machine", lambda: "x86_64"):
        yield


def release(train: bool = True, *, n: int = 1, tag: str | None = None, signer: str = "T") -> fi.Release:
    """A release as `fork_image.release_of` returns it, with a throwaway key in place of the train's own."""
    public = signing.public_part(key(signer))
    if train:
        wolf = fr.load_train("wolf")
        return fi.Release(tag=tag or WOLF_TAG, train="wolf", upstream_version=strata_cli.PRODUCT_VERSION, n=n, channel=wolf["channel"],
                          repository=wolf["release"]["repository"], key=public, key_id=public["key_id"], sequence_offset=wolf["sequence_offset"],
                          default_feed=f'{wolf["rolling_url"]}/strata-feed.json', policy=True, train_file=wolf)
    return fi.Release(tag=tag or MBP_TAG, train="mbp.rtx", upstream_version=strata_cli.PRODUCT_VERSION, n=n, channel="stable", repository=fr.FORK,
                      key=public, key_id=public["key_id"], sequence_offset=0,
                      default_feed=f"https://github.com/{fr.FORK}/releases/latest/download/strata-feed.json", policy=False, train_file=None)


def sequence_of(rel: fi.Release, upstream: int = 173) -> int:
    return upstream * 1000 + rel.sequence_offset + rel.n


class ReleaseFolder:
    """A release folder as the fork publishes one: shapes/, engine/ and control/ with archives and entry files, and a signed feed at its top."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.count = 0

    def package(self, version: str, *, signer: str | None, shape: str = "", variant: str = "cuda13", min_driver=None, min_runtime: str | None = None) -> Path:
        """One engine package made by the real packager for linux-x86_64 CUDA, signed by `signer` (U, T, B or None), packed into the folder."""
        self.count += 1
        driver = min_driver or {"nvidia": "580.65" if variant == "cuda13" else "575.51"}
        archs = ("sm_86", "compute_89") if variant == "cuda13" else ("sm_60", "sm_86")
        with linux_pc():
            folder = fx.build_package(self.root / "made" / str(self.count), version, key=key(signer) if signer else None, backend="cuda", variant=variant,
                                      shape=shape, min_driver=driver, archs=archs, min_runtime=min_runtime)
            where = "shapes" if shape else "engine"
            feed_tool.pack_engine(folder, self.root / where, url_prefix=where + "/")
        return folder

    def control(self, folder: Path | None = None, *, version: str = "0.1.99") -> None:
        if folder is None:
            folder = self.root / "made" / "control"
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "strata.py").write_text("print('a stand-in for the Terminal')\n", encoding="utf-8")
        for name in ("linux-x86_64", "macos-arm64"):
            feed_tool.pack_control(folder, self.root / "control", version=version, platform=name)

    def sign(self, signer: str, *, channel: str, sequence: int, change=None) -> Path:
        """Write the feed and its signature. `change(document)` edits the feed before it is signed (a member the feed tool has no flag for)."""
        with linux_pc():
            feed_tool.build_feed(self.root, key=key(signer), sequence=sequence, channel=channel,
                                 shapes_dir=self.root / "shapes" if (self.root / "shapes").is_dir() else None,
                                 engine_dir=self.root / "engine" if (self.root / "engine").is_dir() else None,
                                 control_dir=self.root / "control" if (self.root / "control").is_dir() else None)
        if change is not None:
            path = self.root / feedmod.FEED_NAME
            document = json.loads(path.read_text(encoding="utf-8"))
            change(document)
            payload = (json.dumps(document, indent=1, sort_keys=True) + "\n").encode("utf-8")
            path.write_bytes(payload)
            (self.root / (feedmod.FEED_NAME + feedmod.SIGNATURE_SUFFIX)).write_text(json.dumps(signing.sign_bytes(key(signer), payload)) + "\n", encoding="utf-8")
        return self.root


class Case(unittest.TestCase):
    """What every case here stands on: a temp folder, a Linux PC with an NVIDIA card, a Terminal whose key file holds the stand-in for upstream's
    key, and an environment with no update switch of the developer's."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="strata-fork-image-")
        self.addCleanup(self.temp.cleanup)
        self.tmp = Path(self.temp.name).resolve()
        fx.cuda_pc(self)
        shipped = self.tmp / "shipped-keys.json"
        shipped.write_text(json.dumps({"keys": [signing.public_part(key("U"))]}), encoding="utf-8")
        clean = {k: v for k, v in os.environ.items() if not k.startswith("STRATA_")}
        clean["XDG_STATE_HOME"] = str(self.tmp / "state")
        for patch in (mock.patch.object(signing, "BUILTIN_KEYS", shipped), mock.patch.object(fi, "UPSTREAM_KEY_ID", key("U")["key_id"]),
                      mock.patch.dict(os.environ, clean, clear=True)):
            patch.start()
            self.addCleanup(patch.stop)
        ec.register_signature_verifier(None)
        self.addCleanup(ec.register_signature_verifier, None)
        self.said: list[str] = []

    def log(self, line: str) -> None:
        self.said.append(line)

    def folder(self, name: str = "release") -> ReleaseFolder:
        return ReleaseFolder(self.tmp / name)

    def open(self, rel: fi.Release, source: Path):
        return fi.open_feed(rel, str(source), fi.trusted_for(rel), log=self.log)

    def refused(self, rel: fi.Release, source: Path) -> str:
        with self.assertRaises(SystemExit) as stop:
            self.open(rel, source)
        text = str(stop.exception)
        self.assertTrue(text.startswith("fork-image: "), text)
        self.assertNotIn("\n", text.strip())
        return text


# ---------------------------------------------------------------------------------------------- names

class Names(unittest.TestCase):
    def test_the_two_published_releases_have_exactly_these_names(self):
        self.assertEqual(fi.image_name(fi.release_of(WOLF_TAG)), "ghcr.io/kingdonb/strata:0.2.47-wolf.1-cuda13")
        self.assertEqual(fi.image_name(fi.release_of(MBP_TAG)), "ghcr.io/kingdonb/strata:0.2.47-mbp.rtx.1-cuda13")

    def test_a_release_knows_its_train(self):
        wolf, mbp = fi.release_of(WOLF_TAG), fi.release_of(MBP_TAG)
        self.assertEqual((wolf.train, wolf.channel, wolf.n, wolf.sequence_offset, wolf.policy), ("wolf", "wolf", 1, 500, True))
        self.assertEqual((mbp.train, mbp.channel, mbp.n, mbp.sequence_offset, mbp.policy), ("mbp.rtx", "stable", 1, 0, False))
        self.assertEqual(wolf.default_feed, "https://github.com/kingdonb/Strata/releases/download/wolf/strata-feed.json")
        self.assertEqual(mbp.default_feed, "https://github.com/kingdonb/Strata/releases/latest/download/strata-feed.json")
        self.assertEqual((wolf.upstream_version, mbp.upstream_version), ("0.2.47", "0.2.47"))
        self.assertIsNone(mbp.train_file)
        self.assertEqual(wolf.train_file["train"], "wolf")
        self.assertEqual(wolf.key_id, fr.train_public_key(fr.load_train("wolf"))["key_id"])
        self.assertEqual(mbp.key_id, fr.read_public_key(fr.FORK_KEY)["key_id"])
        self.assertNotEqual(wolf.key_id, mbp.key_id)
        self.assertNotIn(fi.UPSTREAM_KEY_ID, (wolf.key_id, mbp.key_id))

    def test_no_name_is_ever_latest(self):
        for tag in (WOLF_TAG, MBP_TAG, "v0.2.48-wolf.12", "v1.0.0.1-mbp.rtx.3"):
            name = fi.image_name(fi.release_of(tag))
            self.assertNotIn("latest", name)
            self.assertTrue(name.startswith("ghcr.io/kingdonb/strata:") and name.endswith("-cuda13"), name)
            self.assertEqual(name.count(":"), 1)

    def test_a_tag_that_is_no_release_of_a_train_is_refused(self):
        for tag in ("v0.2.47", "v0.2.47-wolf.0", "v0.2.47-mbp.rtx.0", "v0.2.47-mbp.1", "0.2.47-wolf.1", "0.2.47-mbp.rtx.1", "v0.2.47-mbp.rtx.01",
                    "v0.2.47-mbp.rtx.1-cuda13", "v0.2.47-bear.1", "latest", "wolf", ""):
            with self.assertRaises(SystemExit, msg=tag) as stop:
                fi.release_of(tag)
            self.assertNotEqual(stop.exception.code, 0, tag)

    def test_there_is_no_option_that_names_another_image_or_pushes(self):
        for option in ("--latest", "--push", "--image=other/name", "--save=x.tar", "--tag=x", "--lat"):
            for command in ("name", "plan", "build"):
                with self.assertRaises(SystemExit, msg=option) as stop, contextlib.redirect_stderr(open(os.devnull, "w")):
                    fi.main([command, "--release-tag", WOLF_TAG, option])
                self.assertEqual(stop.exception.code, 2, f"{command} {option}")

    def test_name_prints_the_one_name_and_nothing_else(self):
        import io
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(fi.main(["name", "--release-tag", MBP_TAG]), 0)
        self.assertEqual(out.getvalue(), "ghcr.io/kingdonb/strata:0.2.47-mbp.rtx.1-cuda13\n")

    def test_the_script_calls_no_push_and_names_no_other_registry(self):
        text = Path(fi.__file__).read_text(encoding="utf-8")
        self.assertNotIn("niko1221", text.lower())
        self.assertIsNone(re.search(r"""["']push["']""", text), "a container engine is never asked to push")
        self.assertIsNone(re.search(r"""["'](?:login|save|load|commit)["']""", text), "nor to log in, save or load an image")
        self.assertEqual(re.findall(r"ghcr\.io/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", text), ["ghcr.io/kingdonb/strata"] * text.count("ghcr.io/"))


# ---------------------------------------------------------------------------------------------- the tooling checkout

class Tooling(Case):
    def test_the_trees_own_key_file_holds_upstreams_key_and_no_other(self):
        baked = (REPO / fr.POLICY_FILE).exists() or fr.FORK in (ROOT / "strata_cli" / "update_cmd.py").read_text(encoding="utf-8")
        if baked:
            self.skipTest("this checkout was baked for a release")
        keys = json.loads((ROOT / "strata_control" / "update_keys.json").read_text(encoding="utf-8"))["keys"]
        self.assertEqual({entry["key_id"] for entry in keys}, {"5d1bc23abbeffd0d"})
        self.assertEqual(Path(fi.__file__).read_text(encoding="utf-8").count('UPSTREAM_KEY_ID = "5d1bc23abbeffd0d"'), 1)

    def test_an_unbaked_checkout_of_the_releases_version_passes(self):
        revision = fi.check_tooling(release())
        self.assertRegex(revision, r"^(?:[0-9a-f]{40}(?:-dirty)?|unknown)$")

    def test_a_checkout_that_trusts_one_more_key_stops_the_run(self):
        for extra in ("B", "T"):                                   # a baked checkout, also one a rehearsal baked with its throwaway key
            path = self.tmp / f"baked-{extra}.json"
            path.write_text(json.dumps({"keys": [signing.public_part(key("U")), signing.public_part(key(extra))]}), encoding="utf-8")
            with mock.patch.object(signing, "BUILTIN_KEYS", path), self.assertRaises(SystemExit) as stop:
                fi.check_tooling(release())
            self.assertIn("baked", str(stop.exception))
            self.assertNotIn("\n", str(stop.exception))

    def test_the_extra_keys_of_the_environment_are_not_what_is_judged(self):
        extra = self.tmp / "extra.json"
        extra.write_text(json.dumps({"keys": [signing.public_part(key("B"))]}), encoding="utf-8")
        with mock.patch.dict(os.environ, {"STRATA_UPDATE_TRUSTED_KEYS": str(extra)}):
            fi.check_tooling(release())
            self.assertEqual(set(fi.trusted_for(release())), {key("U")["key_id"], key("T")["key_id"]})

    def test_a_checkout_of_another_upstream_version_stops_the_run_with_one_line(self):
        rel = release()
        with mock.patch.object(strata_cli, "PRODUCT_VERSION", "0.0.1"), self.assertRaises(SystemExit) as stop:
            fi.check_tooling(rel)
        text = str(stop.exception)
        self.assertIn("Strata 0.0.1", text)
        self.assertIn(rel.upstream_version, text)
        self.assertEqual(text.strip().count("\n"), 0)


# ---------------------------------------------------------------------------------------------- whose feed it is

class FeedTrust(Case):
    def standard(self, signer: str, *, channel: str = "wolf", sequence: int | None = None, rel: fi.Release | None = None) -> Path:
        rel = rel or release()
        folder = self.folder(f"release-{signer}-{channel}-{sequence}")
        folder.package("0.1.99", signer="U", shape="glimmer")
        folder.control()
        return folder.sign(signer, channel=channel, sequence=sequence_of(rel) if sequence is None else sequence)

    def test_a_feed_signed_with_the_trains_key_is_accepted(self):
        feed = self.open(release(), self.standard("T"))
        self.assertEqual((feed.key_id, feed.channel, feed.sequence), (key("T")["key_id"], "wolf", 173501))

    def test_a_feed_signed_with_the_other_trains_key_is_refused(self):
        self.assertIn("not trusted", self.refused(release(), self.standard("B")))

    def test_a_feed_signed_with_upstreams_key_is_not_the_releases_feed(self):
        text = self.refused(release(), self.standard("U"))                   # upstream's key is trusted for packages, and still never signs a fork release
        self.assertIn(key("U")["key_id"], text)
        self.assertIn(key("T")["key_id"], text)
        self.assertNotIn("not trusted", text)

    def test_a_feed_of_another_channel_is_refused(self):
        self.assertIn("'stable' channel", self.refused(release(), self.standard("T", channel="stable")))
        mbp = release(train=False)
        self.assertIn("'wolf' channel", self.refused(mbp, self.standard("T", channel="wolf", sequence=sequence_of(mbp))))

    def test_a_feed_of_another_release_of_the_train_is_refused(self):
        rel = release()
        for wrong in (173502, 173001, 173500, 501, 0):
            text = self.refused(rel, self.standard("T", sequence=wrong))
            self.assertIn(str(wrong), text)
            self.assertIn(rel.tag, text)
        self.open(rel, self.standard("T", sequence=999501))                  # another upstream sequence, the same train and N
        self.open(release(n=7), self.standard("T", sequence=173507))

    def test_the_mbp_rtx_rule_is_upstream_times_a_thousand_plus_n(self):
        mbp = release(train=False)
        self.open(mbp, self.standard("T", channel="stable", sequence=173001))
        self.assertIn("173501", self.refused(mbp, self.standard("T", channel="stable", sequence=173501)))

    def test_extra_trusted_keys_in_the_environment_change_nothing(self):
        extra = self.tmp / "extra.json"
        extra.write_text(json.dumps({"keys": [signing.public_part(key("B"))]}), encoding="utf-8")
        with mock.patch.dict(os.environ, {"STRATA_UPDATE_TRUSTED_KEYS": str(extra)}):
            self.assertEqual(set(signing.load_trusted_keys()), {key("U")["key_id"], key("B")["key_id"]})      # what a Terminal would do with it
            self.assertIn("not trusted", self.refused(release(), self.standard("B")))
            self.open(release(), self.standard("T"))

    def test_a_changed_feed_is_refused(self):
        source = self.standard("T")
        path = source / feedmod.FEED_NAME
        path.write_bytes(path.read_bytes().replace(b'"sequence": 173501', b'"sequence": 174501'))
        self.assertIn("not trusted", self.refused(release(), source))

    def test_the_address_of_a_release_is_its_own_tag_never_a_rolling_one(self):
        self.assertEqual(fi.source_of(fi.release_of(WOLF_TAG), None), "https://github.com/kingdonb/Strata/releases/download/v0.2.47-wolf.1")
        self.assertEqual(fi.source_of(fi.release_of(MBP_TAG), None), "https://github.com/kingdonb/Strata/releases/download/v0.2.47-mbp.rtx.1")
        self.assertEqual(fi.source_of(fi.release_of(MBP_TAG), "/a/folder"), "/a/folder")


# ---------------------------------------------------------------------------------------------- what a train's feed may name

class TrainFeedRules(Case):
    def feed(self, change=None, *, extra_shape: str | None = None, engine: bool = False, rel: fi.Release | None = None, channel: str = "wolf") -> Path:
        rel = rel or release()
        folder = self.folder(f"release-{len(list(self.tmp.iterdir()))}")
        folder.package("0.1.99", signer="U", shape="glimmer")
        folder.package("0.1.96.2", signer="T", shape="cascade3")
        if extra_shape:
            folder.package("0.1.99", signer="U", shape=extra_shape)
        if engine:
            folder.package("0.1.97", signer="U")
        folder.control()
        return folder.sign("T", channel=channel, sequence=sequence_of(rel), change=change)

    @staticmethod
    def drafters(document: dict) -> None:
        document["drafters"] = {"packages": [{"name": "a-drafter.bin", "version": "1", "url": "a-drafter.bin", "size": 10, "sha256": "0" * 64, "backends": ["cuda"]}]}

    def test_a_feed_of_the_trains_shapes_passes(self):
        self.open(release(), self.feed())

    def test_a_main_engine_in_a_train_feed_is_refused(self):
        text = self.refused(release(), self.feed(engine=True))
        self.assertIn("engine", text)

    def test_drafters_in_a_train_feed_are_refused(self):
        self.assertIn("drafters", self.refused(release(), self.feed(self.drafters)))

    def test_a_shape_outside_the_trains_list_is_refused(self):
        self.assertIn("hy4", self.refused(release(), self.feed(extra_shape="hy4")))

    def test_a_refused_word_in_an_address_is_refused(self):
        def rename(document: dict) -> None:
            entry = document["shape_engines"]["packages"][0]
            entry["url"] = "https://example.invalid/releases/Strata-Q4-Lite-" + entry["url"].rsplit("/", 1)[-1]
        self.assertIn("q4-lite", self.refused(release(), self.feed(rename)))

    def test_a_release_without_a_train_file_accepts_the_same_members(self):
        mbp = release(train=False)

        def both(document: dict) -> None:
            self.drafters(document)
        feed = self.open(mbp, self.feed(both, extra_shape="hy4", engine=True, rel=mbp, channel="stable"))
        self.assertEqual(len(feed.engine), 1)
        self.assertEqual({p.shape for p in feed.shape_engines}, {"glimmer", "cascade3", "hy4"})


# ---------------------------------------------------------------------------------------------- which package of each shape

class Picker(Case):
    def feed(self, change=None, *, engine: bool = True, rel: fi.Release | None = None):
        rel = rel or release(train=False)
        folder = self.folder()
        folder.package("0.1.99", signer="U", shape="glimmer")
        folder.package("0.1.99", signer="U", shape="glimmer", variant="cuda12")
        folder.package("0.1.99.1", signer="T", shape="glimmer")                     # the fork's own build of an engine upstream publishes too
        folder.package("0.1.96.2", signer="T", shape="cascade3")                    # the fork's own engine
        folder.package("0.1.83", signer="U", shape="inkling2")
        folder.package("0.1.79", signer="U", shape="q4_lite")
        folder.package("0.1.97", signer="U", shape="q4_lite", min_runtime="0.1.81")
        folder.package("0.1.83", signer="U", shape="ling32", variant="cuda12")       # a shape with no CUDA 13 package
        if engine:
            folder.package("0.1.96", signer="U")
            folder.package("0.1.97", signer="U")
            folder.package("0.1.97", signer="U", variant="cuda12")
        folder.control()
        return self.open(rel, folder.sign("T", channel=rel.channel, sequence=sequence_of(rel), change=change))

    def test_the_forks_newer_build_is_taken_over_upstreams(self):
        plan = fi.pick(self.feed())
        by_shape = {p.shape: p for p in plan.shapes}
        self.assertEqual(by_shape["glimmer"].version, "0.1.99.1")
        self.assertEqual(by_shape["glimmer"].variant, "cuda13")
        self.assertIn(("glimmer", "0.1.99"), {(row.shape, row.version) for row in plan.rows if row.row == "skip"})

    def test_the_forks_own_engine_is_in_the_plan(self):
        plan = fi.pick(self.feed())
        self.assertEqual({p.shape: p.version for p in plan.shapes},
                         {"cascade3": "0.1.96.2", "glimmer": "0.1.99.1", "inkling2": "0.1.83", "q4_lite": "0.1.97"})
        self.assertEqual([p.shape for p in plan.shapes], sorted(p.shape for p in plan.shapes))
        self.assertEqual((plan.engine.version, plan.engine.variant, plan.engine.shape), ("0.1.97", "cuda13", ""))
        self.assertEqual((plan.control.platform, plan.control.version), ("linux-x86_64", "0.1.99"))

    def test_a_shape_with_no_cuda13_package_is_left_out(self):
        plan = fi.pick(self.feed())
        self.assertNotIn("ling32", {p.shape for p in plan.shapes})
        self.assertTrue(all(p.variant == "cuda13" and p.platform == "linux-x86_64" and p.backend == "cuda" for p in plan.shapes))
        self.assertTrue(any(row.row == "note" and row.shape == "ling32" for row in plan.rows), plan.rows)

    def test_a_withdrawn_version_is_passed_over(self):
        def withdraw(document: dict) -> None:
            document["withdrawn"] = [{"version": "0.1.99.1", "shape": "glimmer", "reason": "a test"}, {"version": "0.1.97", "component": "strata-engine", "reason": "a test"}]
        feed = self.feed(withdraw)
        plan = fi.pick(feed)
        self.assertEqual({p.shape: p.version for p in plan.shapes}["glimmer"], "0.1.99")
        self.assertEqual({p.shape: p.version for p in plan.shapes}["q4_lite"], "0.1.97")       # the same number, another component
        self.assertEqual(plan.engine.version, "0.1.96")
        self.assertEqual(shape_engine.choose(feed, "glimmer", NVIDIA_PC)[0], {p.shape: p for p in plan.shapes}["glimmer"])

    def test_the_pick_is_the_one_upstreams_image_tool_and_a_terminal_make(self):
        feed = self.feed()
        plan = fi.pick(feed)
        fetch_engines = fi.fetch_engines()
        picked = {p.shape: p for p in plan.shapes}
        for shape in sorted({p.shape for p in feed.shape_engines}):
            theirs = fetch_engines.pick_shape(feed, shape, "cuda13", None)
            self.assertEqual(picked.get(shape), theirs, shape)
            if theirs is not None:
                self.assertEqual(shape_engine.choose(feed, shape, NVIDIA_PC)[0], theirs, shape)
        self.assertEqual(plan.engine, fetch_engines.pick(feed, "cuda13"))
        self.assertEqual(plan.engine, feedmod.select_engine(feed.engine, NVIDIA_PC)[0])

    def test_a_feed_with_no_control_for_linux_stops(self):
        def drop(document: dict) -> None:
            document["control"]["packages"] = [p for p in document["control"]["packages"] if p["platform"] != "linux-x86_64"]
        with self.assertRaises(SystemExit) as stop:
            fi.pick(self.feed(drop))
        self.assertIn("linux-x86_64", str(stop.exception))
        self.assertNotIn("\n", str(stop.exception))

    def test_a_feed_with_no_main_engine_is_a_normal_plan(self):
        rel = release()
        folder = self.folder("wolf")
        folder.package("0.1.99.1", signer="T", shape="glimmer")
        folder.package("0.1.96.2", signer="T", shape="cascade3")
        folder.control()
        plan = fi.pick(self.open(rel, folder.sign("T", channel="wolf", sequence=sequence_of(rel))))
        self.assertIsNone(plan.engine)
        self.assertEqual([p.shape for p in plan.shapes], ["cascade3", "glimmer"])
        self.assertTrue(any(row.row == "note" and row.kind == "engine" for row in plan.rows))
        self.assertEqual(fi.engine_label(plan), "cascade3=0.1.96.2,glimmer=0.1.99.1")


if __name__ == "__main__":
    unittest.main()
