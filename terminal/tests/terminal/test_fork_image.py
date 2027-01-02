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

import atexit
import contextlib
import io
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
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

#: The releases the cases make are of this tree's own version: the tool refuses a release of another version than its checkout's, so a tag
#: written out here would stop every case that runs the real command line after the next sync with upstream.
VERSION = strata_cli.PRODUCT_VERSION
WOLF_TAG, MBP_TAG = f"v{VERSION}-wolf.1", f"v{VERSION}-mbp.rtx.1"
#: the number a release's Control package carries: the version of the tree's engine source, as the release workflows take it
CONTROL = fr.engine_source_version(REPO)
WOLF_NAME, MBP_NAME = f"ghcr.io/kingdonb/strata:{VERSION}-wolf.1-cuda13", f"ghcr.io/kingdonb/strata:{VERSION}-mbp.rtx.1-cuda13"
SH = shutil.which("sh")
BASH = shutil.which("bash")
IMAGE_FILES = REPO / "tools" / "fork" / "image"
UPSTREAM_DOCKER = REPO / "tools" / "docker"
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

    def control(self, folder: Path | None = None, *, version: str = CONTROL) -> None:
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


_STAGED: dict = {}


def write_keys(terminal: Path, *names: str) -> None:
    """Make a staged Terminal trust exactly these keys."""
    path = terminal / "strata_control" / "update_keys.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    document["keys"] = [signing.public_part(key(name)) for name in names]
    path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")


def staged_terminal(kind: str) -> Path:
    """A Terminal laid out as a release's Control package holds it, made once for the whole file: a plain copy of the files a Terminal is packed
    from, baked by the real command line (`fork_release.py bake COPY --train wolf --pub FILE` for "wolf", `bake COPY` for "mbp"), then staged
    by package_terminal.py's own tables. It trusts the stand-in for upstream's key and this train's key (T). Left out: the bundled
    interpreter and the wheels; a stand-in file is where the interpreter would be."""
    if kind not in _STAGED:
        from tests.terminal import test_fork_wolf_e2e as e2e
        base = Path(tempfile.mkdtemp(prefix="strata-fork-image-staged-")).resolve()
        atexit.register(shutil.rmtree, base, ignore_errors=True)
        copy = e2e.make_copy(base / "copy")
        _, pub = e2e.write_key(base / "keys", key("T"))
        done = e2e.run("tools/fork/fork_release.py", "bake", copy, *(("--train", "wolf", "--pub", pub) if kind == "wolf" else ()), cwd=copy)
        if done.returncode != 0:
            raise AssertionError(f"the {kind} bake failed: {done.stdout[-2000:]}{done.stderr[-2000:]}")
        out = e2e.stage(copy, base / "terminal")
        (out / "bin").mkdir(exist_ok=True)
        shutil.copyfile(ROOT / "bin" / "strata", out / "bin" / "strata")
        (out / "python" / "bin").mkdir(parents=True)
        (out / "python" / "bin" / "python3").write_text("a stand-in for the bundled interpreter\n", encoding="utf-8")
        (out / "VERSION").write_text(CONTROL + "\n", encoding="utf-8")
        (out / "COMMIT").write_text("0123456789abcdef0123456789abcdef01234567\n", encoding="utf-8")
        write_keys(out, "U", "T")
        _STAGED[kind] = out
    return _STAGED[kind]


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
    def test_a_release_has_exactly_one_name(self):
        """The first two are written out: they are published releases, and a name is read from the tag alone, whatever version the tree is."""
        self.assertEqual(fi.image_name(fi.release_of("v0.2.47-wolf.1")), "ghcr.io/kingdonb/strata:0.2.47-wolf.1-cuda13")
        self.assertEqual(fi.image_name(fi.release_of("v0.2.47-mbp.rtx.1")), "ghcr.io/kingdonb/strata:0.2.47-mbp.rtx.1-cuda13")
        self.assertEqual(fi.image_name(fi.release_of(WOLF_TAG)), WOLF_NAME)
        self.assertEqual(fi.image_name(fi.release_of(MBP_TAG)), MBP_NAME)

    def test_a_release_knows_its_train(self):
        wolf, mbp = fi.release_of(WOLF_TAG), fi.release_of(MBP_TAG)
        self.assertEqual((wolf.train, wolf.channel, wolf.n, wolf.sequence_offset, wolf.policy), ("wolf", "wolf", 1, 500, True))
        self.assertEqual((mbp.train, mbp.channel, mbp.n, mbp.sequence_offset, mbp.policy), ("mbp.rtx", "stable", 1, 0, False))
        self.assertEqual(wolf.default_feed, "https://github.com/kingdonb/Strata/releases/download/wolf/strata-feed.json")
        self.assertEqual(mbp.default_feed, "https://github.com/kingdonb/Strata/releases/latest/download/strata-feed.json")
        self.assertEqual((wolf.upstream_version, mbp.upstream_version), (VERSION, VERSION))
        self.assertEqual(fi.release_of("v0.2.47-wolf.1").upstream_version, "0.2.47")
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
        """Each command is otherwise complete (build has its --work), so the only thing wrong with the line is the option: argparse says so."""
        parsed = AssertionError("the option was taken")
        for option in ("--latest", "--push", "--image=other/name", "--save=x.tar", "--tag=x", "--lat", "--name=x", "--registry=x"):
            for command, more in (("name", ()), ("plan", ()), ("build", ("--work", "never-made"))):
                said = io.StringIO()
                with mock.patch.object(fi, "cmd_plan", side_effect=parsed), mock.patch.object(fi, "cmd_build", side_effect=parsed), \
                        mock.patch.object(fi, "image_name", side_effect=parsed), self.assertRaises(SystemExit, msg=f"{command} {option}") as stop, \
                        contextlib.redirect_stderr(said):
                    fi.main([command, "--release-tag", WOLF_TAG, *more, option])
                self.assertEqual(stop.exception.code, 2, f"{command} {option}")
                self.assertIn(f"unrecognized arguments: {option}", said.getvalue(), f"{command} {option}")
        with mock.patch.object(fi, "cmd_build", return_value=0) as build:      # and without the option the same build line is a whole one
            self.assertEqual(fi.main(["build", "--release-tag", WOLF_TAG, "--work", "never-made"]), 0)
        self.assertEqual(build.call_count, 1)

    def test_name_prints_the_one_name_and_nothing_else(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(fi.main(["name", "--release-tag", MBP_TAG]), 0)
        self.assertEqual(out.getvalue(), MBP_NAME + "\n")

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
        self.assertEqual(fi.source_of(fi.release_of(WOLF_TAG), None), f"https://github.com/kingdonb/Strata/releases/download/{WOLF_TAG}")
        self.assertEqual(fi.source_of(fi.release_of(MBP_TAG), None), f"https://github.com/kingdonb/Strata/releases/download/{MBP_TAG}")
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
        self.assertEqual((plan.control.platform, plan.control.version), ("linux-x86_64", CONTROL))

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


# ---------------------------------------------------------------------------------------------- the image's Terminal: what it starts (R3)

class ImageTerminalTrust(Case):
    """tools/fork/image/selfcheck.py, run as the image build runs it (a child, `-I -B`), on a Terminal baked and staged as a release's is."""

    def image(self, kind: str, packages: list, **change) -> tuple[Path, Path, Path]:
        """An image's component folder, image.json and empty feed folder. `packages`: (shape, version, signer)."""
        rel = release(train=kind == "wolf")
        components, listed = self.tmp / "components", []
        made = self.folder("made")
        for shape, version, signer in packages:
            built = made.package(version, signer=signer, shape=shape)
            where = f"shapes/{shape}/engine/{built.name}" if shape else f"engine/{built.name}"
            shutil.copytree(built, components / where)
            listed.append({"kind": "shape" if shape else "engine", "shape": shape, "folder": where, "version": version, "signer": key(signer)["key_id"] if signer else None})
        document = {"release": rel.tag, "train": rel.train, "channel": rel.channel, "default_feed": rel.default_feed, "product_version": strata_cli.PRODUCT_VERSION,
                    "control_version": CONTROL, "policy": rel.policy, "trusted": sorted([key("U")["key_id"], key("T")["key_id"]]),
                    "not_trusted": [key("B")["key_id"]], "packages": listed, "feed_sha256": "0" * 64, "control_sha256": "0" * 64}
        document.update(change)
        path = self.tmp / "image.json"
        path.write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8")
        (self.tmp / "no-feed").mkdir(exist_ok=True)
        return components, path, self.tmp / "no-feed"

    def selfcheck(self, kind: str, components: Path, image: Path, no_feed: Path) -> subprocess.CompletedProcess:
        from tests.terminal import test_fork_wolf_e2e as e2e
        return subprocess.run([sys.executable, "-I", "-B", str(IMAGE_FILES / "selfcheck.py"), "--terminal", str(staged_terminal(kind)), "--components", str(components),
                               "--image", str(image), "--no-feed", str(no_feed)], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=900,
                              stdin=subprocess.DEVNULL, cwd=str(self.tmp), env=e2e.child_env(**e2e.private(self.tmp / "home")))

    def test_a_wolf_terminal_starts_the_engines_its_train_and_upstream_signed(self):
        r = self.selfcheck("wolf", *self.image("wolf", [("glimmer", "0.1.99.1", "T"), ("cascade3", "0.1.96.2", "T"), ("inkling2", "0.1.99", "U")]))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        lines = r.stdout.strip().splitlines()
        self.assertEqual(lines[-1], "selfcheck: ok")
        self.assertEqual(len(lines), 4, r.stdout)
        self.assertIn(f"strata-glimmer 0.1.99.1, signed with {key('T')['key_id']}", r.stdout)
        self.assertIn(f"strata-inkling 0.1.99, signed with {key('U')['key_id']}", r.stdout)
        # (the policy's self-test makes an install folder under the home's data folder, and the Control keeps its answer about the card there
        # (upstream 0.2.49, .backend-cache.json); the image build gives it a home that is removed)
        self.assertEqual(sorted(p.relative_to(self.tmp).as_posix() for p in (self.tmp / "home").rglob("*") if not p.is_dir() and p.name != ".backend-cache.json"), [],
                         "the check wrote a file into the home folder")
        self.assertEqual([p for p in staged_terminal("wolf").rglob("__pycache__")], [])

    def test_a_package_signed_with_the_other_trains_key_is_refused(self):
        for kind in ("wolf", "mbp"):
            r = self.selfcheck(kind, *self.image(kind, [("glimmer", "0.1.99.1", "B")]))
            self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
            self.assertIn("does not trust", r.stdout)
            self.assertIn("would not start it", r.stdout)
            self.assertNotIn("selfcheck: ok", r.stdout)
            shutil.rmtree(self.tmp / "components")
            shutil.rmtree(self.tmp / "made")

    def test_an_unsigned_package_is_refused(self):
        r = self.selfcheck("mbp", *self.image("mbp", [("glimmer", "0.1.99.1", None)]))
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("not signed", r.stdout)

    def test_an_mbp_rtx_terminal_passes_without_a_policy_and_with_a_main_engine(self):
        r = self.selfcheck("mbp", *self.image("mbp", [("", "0.1.97", "U"), ("glimmer", "0.1.99.1", "T")]))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("strata-engine 0.1.97", r.stdout)

    def test_a_terminal_that_also_trusts_the_other_train_fails(self):
        terminal = staged_terminal("mbp")
        write_keys(terminal, "U", "T", "B")
        try:
            components, image, no_feed = self.image("mbp", [("glimmer", "0.1.99.1", "T")])
            r = self.selfcheck("mbp", components, image, no_feed)
            document = json.loads(image.read_text(encoding="utf-8"))          # the same extra key, this time one the image has no name for
            document["not_trusted"] = []
            image.write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8")
            unknown = self.selfcheck("mbp", components, image, no_feed)
        finally:
            write_keys(terminal, "U", "T")
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("a key of another train", r.stdout)
        self.assertIn(key("B")["key_id"], r.stdout)
        self.assertEqual(unknown.returncode, 1, unknown.stdout + unknown.stderr)       # exactly the release's keys: one more is one too many, whoever's it is
        self.assertIn("a Terminal of release", unknown.stdout)
        self.assertIn(key("B")["key_id"], unknown.stdout)
        self.assertNotIn("a key of another train", unknown.stdout)
        self.assertNotIn("selfcheck: ok", unknown.stdout)

    def test_a_folder_the_image_does_not_list_fails(self):
        components, image, no_feed = self.image("mbp", [("glimmer", "0.1.99.1", "T")])
        extra = self.folder("more").package("0.1.99", signer="T", shape="nemochonk")
        shutil.copytree(extra, components / "shapes" / "nemochonk" / "engine" / extra.name)
        r = self.selfcheck("mbp", components, image, no_feed)
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("not in its list of packages", r.stdout)

    def test_a_changed_file_in_a_package_fails(self):
        components, image, no_feed = self.image("mbp", [("glimmer", "0.1.99.1", "T")])
        target = next(components.rglob("engine_main.py"))
        target.write_text(target.read_text(encoding="utf-8") + "# changed\n", encoding="utf-8")
        r = self.selfcheck("mbp", components, image, no_feed)
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("engine_main.py", r.stdout)

    def test_a_feed_folder_that_is_not_empty_fails(self):
        components, image, no_feed = self.image("mbp", [("glimmer", "0.1.99.1", "T")])
        (no_feed / "strata-feed.json").write_text("{}", encoding="utf-8")
        r = self.selfcheck("mbp", components, image, no_feed)
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("is not empty", r.stdout)

    def test_a_terminal_of_the_other_train_fails_on_every_point(self):
        r = self.selfcheck("mbp", *self.image("wolf", [("glimmer", "0.1.99.1", "T")]))      # the image says wolf, the Terminal in it is an mbp.rtx one
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        for words in ("feed channel 'stable'", "feed address is https://github.com/kingdonb/Strata/releases/latest/download/strata-feed.json", "no policy file"):
            self.assertIn(words, r.stdout)
        shutil.rmtree(self.tmp / "components")
        shutil.rmtree(self.tmp / "made")
        r = self.selfcheck("wolf", *self.image("mbp", [("glimmer", "0.1.99.1", "T")]))
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("carries a train's policy file", r.stdout)


# ---------------------------------------------------------------------------------------------- no update path (R4)

HOSTILE = {"ALLOW_ENGINE_UPDATE": "1", "STRATA_UPDATE_FEED": "https://example.invalid/feed", "STRATA_UPDATE_TRUSTED_KEYS": "/data/keys.json",
           "STRATA_UPDATE_MIRROR": "https://example.invalid/mirror", "STRATA_UPDATE_SOURCE": "mirror", "STRATA_UPDATE_ALLOW_HTTP": "1",
           "STRATA_UPDATE_PULLED": "1", "STRATA_UPDATE_SOMETHING_NEW": "1", "STRATA_UPDATE_CHECK": "1", "STRATA_NO_AUTO_UPDATE": "0", "STRATA_NO_HANDOVER": "",
           "STRATA_FEED_MODELS": "1", "STRATA_REQUIRE_SIGNED_COMPONENTS": "0", "STRATA_COMPONENTS_DIR": "/data/components",
           "STRATA_APP_UPDATE_PUBKEY": "abc", "STRATA_HANDOVER_IN_CHECKOUT": "1"}
ENV_STUB = "#!/bin/sh\necho \"STUB $*\"\nenv\n"


@unittest.skipUnless(SH is not None and os.name == "posix", "the image's wrappers are POSIX sh")
class NoUpdate(Case):
    def setUp(self):
        super().setUp()
        self.opt = self.tmp / "opt"
        (self.opt / "fork-image").mkdir(parents=True)
        (self.tmp / "bin").mkdir()
        for name, target in (("closed-updates.sh", self.opt / "fork-image" / "closed-updates.sh"), ("fork-entrypoint.sh", self.opt / "fork-image" / "fork-entrypoint.sh"),
                             ("fork-strata.sh", self.tmp / "bin" / "strata")):
            text = (IMAGE_FILES / name).read_text(encoding="utf-8")
            self.assertIn("/opt/strata", text)
            target.write_text(text.replace("/usr/local/bin/strata", str(self.tmp / "bin" / "strata")).replace("/opt/strata", str(self.opt)), encoding="utf-8")
            target.chmod(0o755)
        for name in ("entrypoint.sh", "strata-wrapper.sh"):                 # upstream's two, replaced by a stub that prints what it was given
            (self.opt / name).write_text(ENV_STUB, encoding="utf-8")
            (self.opt / name).chmod(0o755)
        (self.opt / "fork-image" / "release.txt").write_text(f"{WOLF_TAG}\nwolf\n", encoding="utf-8")
        self.forced = {name: value.replace("/opt/strata", str(self.opt)) for name, (ruling, value) in fi.KNOWN_SWITCHES.items() if ruling == "forced"}

    def start(self, script: Path, *args: str, **env: str) -> tuple[int, dict, str, str]:
        """Run a wrapper with exactly `env` (plus PATH). Returns the exit code, the environment the stub saw, and the two outputs."""
        r = subprocess.run([SH, str(script), *args], env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), **env}, capture_output=True, text=True, timeout=60,
                           stdin=subprocess.DEVNULL)
        seen = dict(line.split("=", 1) for line in r.stdout.splitlines() if re.match(r"[A-Za-z_][A-Za-z0-9_]*=", line))
        return r.returncode, seen, r.stdout, r.stderr

    def entry(self, *args: str, **env: str):
        return self.start(self.opt / "fork-image" / "fork-entrypoint.sh", *args, **env)

    def strata(self, *args: str, **env: str):
        return self.start(self.tmp / "bin" / "strata", *args, **env)

    def assert_closed(self, seen: dict) -> None:
        for name, value in self.forced.items():
            self.assertEqual(seen.get(name), value, name)
        for name, (ruling, _) in fi.KNOWN_SWITCHES.items():
            if ruling == "unset":
                self.assertNotIn(name, seen)
        self.assertEqual(sorted(name for name in seen if name.startswith("STRATA_UPDATE_")), ["STRATA_UPDATE_CHECK", "STRATA_UPDATE_FEED"])
        self.assertNotIn("FORK_IGNORED", seen)

    # (a) the entrypoint
    def test_a_hostile_start_runs_upstreams_entrypoint_with_the_closure(self):
        code, seen, out, err = self.entry(STRATA_SET="STRATA_UPDATE_FEED=https://example.invalid/x prefill=65536 STRATA_COMPONENTS_DIR=/data/c STRATA_PIN_BY_NEED=1",
                                          STRATA_FORK_TRAIN="mbp.rtx", STRATA_FORK_TAG="v9.9.9-mbp.rtx.9", **HOSTILE)
        self.assertEqual(code, 0, err)
        self.assert_closed(seen)
        self.assertEqual(seen["STRATA_SET"], "prefill=65536 STRATA_PIN_BY_NEED=1")
        lines = [line for line in out.splitlines() if "never updates them" in line]
        self.assertEqual(len(lines), 1, out)
        line = lines[0]
        self.assertTrue(line.startswith(f"This image holds the engines and the Terminal of release {WOLF_TAG} (wolf train) and never updates them: "
                                        "ALLOW_ENGINE_UPDATE has no effect. To upgrade, start a newer image. Ignored here: "), line)
        ignored = set(line.split("Ignored here: ", 1)[1].rstrip(".").split(", "))
        self.assertEqual(ignored, set(HOSTILE) | {"STRATA_SET:STRATA_UPDATE_FEED", "STRATA_SET:STRATA_COMPONENTS_DIR"})
        self.assertEqual(out.splitlines()[0], line)                          # the line comes first, then upstream's entrypoint with the same arguments
        self.assertEqual(out.splitlines()[1], "STUB ")
        self.assertNotIn("mbp.rtx", line)

    def test_a_word_of_strata_set_cannot_hide_its_name_behind_white_space(self):
        """`strata launch --set` strips white space from a setting's name, and the shell splits STRATA_SET on space, tab and newline only."""
        from strata_cli.launch.settings import split_setting
        hidden = ("\fSTRATA_COMPONENTS_DIR=/data/c", "STRATA_UPDATE_TRUSTED_KEYS\v=/data/keys.json", "\u00a0STRATA_NO_AUTO_UPDATE=0",
                  "\x1fSTRATA_REQUIRE_SIGNED_COMPONENTS=0", "\fALLOW_ENGINE_UPDATE\f=1")
        closed = {name for name, (ruling, _) in fi.KNOWN_SWITCHES.items() if ruling != "left"}
        for word in hidden:                                              # the Terminal would read each one as a switch this image closes
            self.assertIn(split_setting(word)[0], closed, repr(word))
        code, seen, out, err = self.entry(STRATA_SET=" ".join(("prefill=65536", *hidden, "STRATA_PIN_BY_NEED=1", "pin-by-need=1")))
        self.assertEqual(code, 0, err)
        self.assertEqual(seen["STRATA_SET"], "prefill=65536 STRATA_PIN_BY_NEED=1 pin-by-need=1")
        self.assert_closed(seen)
        ignored = set(out.splitlines()[0].split("Ignored here: ", 1)[1].rstrip(".").split(", "))
        self.assertEqual(ignored, {"STRATA_SET:" + split_setting(word)[0] for word in hidden})

    def test_a_plain_start_lists_nothing(self):
        expected = (f"This image holds the engines and the Terminal of release {WOLF_TAG} (wolf train) and never updates them: ALLOW_ENGINE_UPDATE has no effect. "
                    "To upgrade, start a newer image.")
        for env in ({}, dict(self.forced), {**self.forced, "MODEL": "IQ3_XXS", "STRATA_SET": "prefill=65536"}):
            for args in ((), ("run",), ("serve",)):
                code, seen, out, err = self.entry(*args, **env)
                self.assertEqual(code, 0, err)
                self.assertEqual(out.splitlines()[0], expected)
                self.assertEqual(out.splitlines()[1], ("STUB " + " ".join(args)))
                self.assertEqual(out.count("never updates them"), 1)
                self.assert_closed(seen)
        self.assertEqual(seen["STRATA_SET"], "prefill=65536")
        self.assertEqual(seen["MODEL"], "IQ3_XXS")

    def test_any_other_command_runs_with_the_closure_and_without_the_line(self):
        code, seen, out, err = self.entry("sh", "-c", "true", **HOSTILE)
        self.assertEqual(code, 0, err)
        self.assertEqual(out.splitlines()[0], "STUB sh -c true")
        self.assertNotIn("never updates them", out)
        self.assert_closed(seen)

    def test_strata_through_the_entrypoint_is_the_gated_command(self):
        code, seen, out, err = self.entry("strata", "--version", **HOSTILE)
        self.assertEqual(code, 0, err)
        self.assertEqual(out.splitlines()[0], "STUB --version")              # upstream's strata-wrapper.sh, reached through the fork's
        self.assert_closed(seen)
        code, _, out, err = self.entry("strata", "update", ALLOW_ENGINE_UPDATE="1")
        self.assertEqual(code, 2)
        self.assertNotIn("STUB", out)

    # (b) upstream's own switch
    def test_upstreams_allow_engine_update_block_stays_off_after_the_closure(self):
        text = (UPSTREAM_DOCKER / "entrypoint.sh").read_text(encoding="utf-8")
        found = re.search(r'^if \[ "\$\{ALLOW_ENGINE_UPDATE:-0\}" = "1" \]; then\n.*?^export STRATA_NO_AUTO_UPDATE\n', text, re.M | re.S)
        self.assertIsNotNone(found, "upstream's entrypoint.sh no longer has the ALLOW_ENGINE_UPDATE block this image closes: read what replaced it")
        block = found.group(0)
        self.assertIn("STRATA_NO_AUTO_UPDATE=0", block)
        self.assertEqual(text.count("ALLOW_ENGINE_UPDATE"), 3, "upstream's entrypoint.sh reads ALLOW_ENGINE_UPDATE in a new place: read it")
        tail = block + 'printf "%s\\n" "auto=$STRATA_NO_AUTO_UPDATE"\n'
        open_script, closed_script = self.tmp / "open.sh", self.tmp / "closed.sh"
        open_script.write_text(tail, encoding="utf-8")
        closed_script.write_text(f'. "{self.opt / "fork-image" / "closed-updates.sh"}"\n' + tail, encoding="utf-8")
        _, _, out, _ = self.start(open_script, ALLOW_ENGINE_UPDATE="1")
        self.assertIn("auto=0", out, "without the closure upstream's block switches the update on: the case has teeth")
        for env in ({"ALLOW_ENGINE_UPDATE": "1"}, {"ALLOW_ENGINE_UPDATE": "1", "STRATA_NO_AUTO_UPDATE": "0"}, {"STRATA_NO_AUTO_UPDATE": "0"}, {}):
            code, _, out, err = self.start(closed_script, **env)
            self.assertEqual((code, out.strip()), (0, "auto=1"), err)

    # (d) the command
    def test_the_update_commands_and_feed_options_are_refused(self):
        for args in (["update"], ["update", "--check"], ["components", "update"], ["components", "rollback"], ["components", "install-file", "x"],
                     ["components", "add-build", "x"], ["components", "use", "newest"], ["launch", "--feed", "X"], ["launch", "--feed=X"], ["launch", "--fee", "X"],
                     ["launch", "--mir", "X"], ["launch", "--no-tui", "--model", "IQ3_XXS", "--mirror=X"], ["install", "--feed", "X"], ["launch", "--channel", "stable"],
                     ["components", "engine", "--components-dir", "X"], ["components", "engine", "--comp", "X"], ["models", "list", "--f=X"],
                     ["components", "engine", "--components", "X"], ["doctor", "--components-dir", "X"], ["doctor", "--components=X"], ["doctor", "--component"],
                     ["doctor", "--components", "--feed", "X"], ["launch", "--components"]):
            code, _, out, err = self.strata(*args)
            self.assertEqual(code, 2, args)
            self.assertEqual(out, "", args)
            self.assertEqual(len(err.strip().splitlines()), 1, err)
            self.assertIn("is not available in this image", err)

    def test_everything_else_reaches_the_terminal_with_the_closure(self):
        for args in (["--version"], ["launch", "--family", "glimmer"], ["components", "engine", "--output", "json"], ["models", "update"], ["components", "engines"],
                     ["launch", "--model", "IQ3_XXS", "--context", "256k", "--force"], ["monitor", "--once"], ["components", "remove", "0.1.99"], [],
                     ["doctor", "--components"], ["doctor", "--profile", "x", "--components", "--output", "json"]):
            code, seen, out, err = self.strata(*args, **HOSTILE)
            self.assertEqual(code, 0, f"{args}: {err}")
            self.assertEqual(out.splitlines()[0], ("STUB " + " ".join(args)))
            self.assert_closed(seen)
            self.assertEqual(err, "")

    # (c) the Terminal, with the forced feed address
    def test_with_the_forced_address_nothing_is_fetched_and_the_installed_engine_runs(self):
        from strata_cli import update_cmd
        components, empty = self.tmp / "components", self.tmp / "no-feed"
        empty.mkdir()
        have = self.folder("have").package("0.1.99", signer="T", shape="glimmer")
        shutil.copytree(have, components / "shapes" / "glimmer" / "engine" / have.name)
        offer = self.folder("offer")
        offer.package("0.2.0", signer="T", shape="glimmer")                       # a newer engine, one address away
        offer.control()
        offer.sign("T", channel="wolf", sequence=173501)
        keys = self.tmp / "keys.json"
        keys.write_text(json.dumps({"keys": [signing.public_part(key("U")), signing.public_part(key("T"))]}), encoding="utf-8")
        said: list[str] = []
        with fx.FeedServer(offer.root) as server, mock.patch.object(signing, "BUILTIN_KEYS", keys), \
                mock.patch.object(ec, "cuda_archs_present", return_value=["sm_86"]), mock.patch.object(ec, "nvidia_driver_version", return_value="595.112"), \
                mock.patch.dict(os.environ, {**self.forced, "STRATA_UPDATE_FEED": str(empty), "STRATA_COMPONENTS_DIR": str(components), "STRATA_IN_DOCKER": "1",
                                             "STRATA_ENGINE_BACKEND": "cuda", "HOME": str(self.tmp / "home"), "XDG_CONFIG_HOME": str(self.tmp / "home" / ".config")}):
            source = update_cmd._feed_source(SimpleNamespace(feed=None, mirror=None), components)
            self.assertEqual(source, str(empty))
            for automatic in (True, False):
                exe = shape_engine.ensure("glimmer", source, components=components, hardware=dict(NVIDIA_PC), emit=said.append, automatic=automatic)
                self.assertIsNotNone(exe, said)
                self.assertEqual(Path(exe).parent.name, have.name)
            self.assertEqual(shape_engine.newest_version("glimmer", components), "0.1.99")
            self.assertIsNone(shape_engine.ensure("cascade3", source, components=components, hardware=dict(NVIDIA_PC), emit=said.append))
            with self.assertRaises(feedmod.FeedError):
                feedmod.fetch(source, signing.load_trusted_keys(), channel="wolf")
            self.assertEqual(server.requests, [], "no host was asked")
            # the same Terminal with the offer's address would have taken the newer engine: the closure is what stops it
            feed = feedmod.fetch(server.url, signing.load_trusted_keys(), channel="wolf")
            self.assertEqual(shape_engine.choose(feed, "glimmer", NVIDIA_PC)[0].version, "0.2.0")
        self.assertTrue(any("could not" in line.lower() or "fetch" in line.lower() for line in said), said)

    # (e) every switch has a ruling
    def test_every_update_switch_of_the_terminal_has_a_ruling(self):
        pattern = re.compile(r"\b(ALLOW_\w*UPDATE\w*|STRATA_\w*(?:UPDATE|FEED|HANDOVER|TRUSTED|SIGNED)\w*|STRATA_COMPONENTS_DIR)\b")
        files = [UPSTREAM_DOCKER / "entrypoint.sh", ROOT / "tools" / "download_source.py", ROOT / "setup.py"]
        for folder in (ROOT / "strata_control", ROOT / "strata_cli"):
            files += [p for p in sorted(folder.rglob("*.py")) if not p.name.startswith("test_") and "tests" not in p.parts]
        found: dict[str, str] = {}
        for path in files:
            for name in pattern.findall(path.read_text(encoding="utf-8", errors="replace")):
                found.setdefault(name, path.relative_to(REPO).as_posix())
        self.assertGreaterEqual(len(found), 17)
        missing = {name: where for name, where in found.items() if name not in fi.KNOWN_SWITCHES}
        self.assertEqual(missing, {}, "a switch with no ruling in fork_image.KNOWN_SWITCHES: read what it does and rule on it (forced, unset or left)")
        self.assertEqual({ruling for ruling, _ in fi.KNOWN_SWITCHES.values()}, {"forced", "unset", "left"})
        closure = (IMAGE_FILES / "closed-updates.sh").read_text(encoding="utf-8")
        dockerfile = (IMAGE_FILES / "Dockerfile").read_text(encoding="utf-8")
        for name, (ruling, value) in fi.KNOWN_SWITCHES.items():
            if ruling == "forced":
                self.assertRegex(closure, rf"(?m)^{name}={re.escape(value)}$")
                self.assertRegex(closure, rf"(?m)^fork_differs {name} {re.escape(value)}$")
                self.assertRegex(closure, rf"(?ms)^export [^#]*\b{name}\b")
                self.assertRegex(dockerfile, rf"(?m)^(?:ENV|   ) .*\b{name}={re.escape(value)}(?: |$)")
            elif ruling == "unset":
                self.assertTrue(name.startswith("STRATA_UPDATE_") or re.search(rf"(?m)^for fork_name in [^\n]*\b{name}\b", closure), name)
            if ruling != "left":                                             # and no word of STRATA_SET brings it back
                self.assertTrue(name.startswith("STRATA_UPDATE_") or re.search(rf"[ (|]{name}[|)]", closure), name)
        self.assertIn("STRATA_UPDATE_*", closure)

    # (f) the switches that are left alone
    def test_a_switch_that_is_left_reaches_the_terminal_and_is_not_named(self):
        left = {name: "1" for name, (ruling, _) in fi.KNOWN_SWITCHES.items() if ruling == "left"}
        self.assertEqual(sorted(left), ["STRATA_AFTER_CONTROL_UPDATE", "STRATA_DELTA_UPDATE", "STRATA_HANDOVER"])
        code, seen, out, err = self.entry(STRATA_SET="STRATA_DELTA_UPDATE=1 prefill=65536", **left)
        self.assertEqual(code, 0, err)
        self.assert_closed(seen)
        self.assertEqual({name: seen.get(name) for name in left}, left)
        self.assertEqual(seen["STRATA_SET"], "STRATA_DELTA_UPDATE=1 prefill=65536")
        self.assertTrue(out.splitlines()[0].endswith("To upgrade, start a newer image."), out.splitlines()[0])      # nothing is listed as ignored
        code, seen, out, err = self.strata("launch", "--family", "glimmer", **left)
        self.assertEqual((code, err), (0, ""))
        self.assert_closed(seen)
        self.assertEqual({name: seen.get(name) for name in left}, left)

    def test_the_delta_switch_is_about_pinned_model_files_and_reads_no_feed(self):
        """STRATA_DELTA_UPDATE (upstream v0.2.48) is left as the container was given it. What that ruling stands on, read out of setup.py: the
        switch is read in one place; that place gates one path, inside download(), for a file that is already there and has a pinned size and
        SHA-256; the path asks the file's own address for byte ranges and reads no update feed; and an engine archive is downloaded without a
        pin, so it never takes that path. A sync that moves any of this fails here: read what the switch does now and rule on it again."""
        import ast
        self.assertEqual(fi.KNOWN_SWITCHES["STRATA_DELTA_UPDATE"][0], "left")
        source = (ROOT / "setup.py").read_text(encoding="utf-8")
        if "STRATA_DELTA_UPDATE" not in source:
            self.skipTest("this tree's setup.py does not know STRATA_DELTA_UPDATE (it is older than upstream v0.2.48): there is nothing to read")
        top = {node.name: node for node in ast.parse(source).body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}

        def calls(node, name: str) -> list:
            return [c for c in ast.walk(node) if isinstance(c, ast.Call) and isinstance(c.func, ast.Name) and c.func.id == name]

        def callers(name: str) -> set:
            return {where for where, node in top.items() if calls(node, name)}

        def strings(node) -> set:
            return {c.value for c in ast.walk(node) if isinstance(c, ast.Constant) and isinstance(c.value, str)}

        # read in one place, and nowhere in the Terminal's update code or upstream's entrypoint
        self.assertEqual({where for where, node in top.items() if "STRATA_DELTA_UPDATE" in strings(node)}, {"delta_allowed"})
        others = [UPSTREAM_DOCKER / "entrypoint.sh", ROOT / "tools" / "download_source.py"]
        for folder in (ROOT / "strata_control", ROOT / "strata_cli"):
            others += [p for p in sorted(folder.rglob("*.py")) if not p.name.startswith("test_") and "tests" not in p.parts]
        self.assertEqual([p.relative_to(REPO).as_posix() for p in others if "STRATA_DELTA_UPDATE" in p.read_text(encoding="utf-8", errors="replace")], [])
        # it gates one path: download() asks delta_update(), for a file with a pin
        self.assertEqual(callers("delta_allowed"), {"delta_local_allowed", "delta_update", "download"})
        self.assertEqual(callers("delta_local_allowed"), {"_delta_local_plan"})
        self.assertEqual(callers("delta_update"), {"download"})
        self.assertEqual(callers("delta_tensor_patch"), {"delta_update"})
        asked = calls(top["download"], "delta_update")
        self.assertGreaterEqual(len(asked), 1)
        for call in asked:
            self.assertEqual(([ast.unparse(arg) for arg in call.args], call.keywords), (["cur_url", "dst", "fixed"], []))
        pins = [node.value for node in ast.walk(top["download"]) if isinstance(node, ast.Assign) and [ast.unparse(t) for t in node.targets] == ["fixed"]]
        self.assertEqual(len(pins), 1)
        self.assertEqual({n.id for n in ast.walk(pins[0]) if isinstance(n, ast.Name)}, {"pin", "meta"})      # the pinned size and SHA-256, or the ones the model's host publishes
        # the path itself: the three DELTA switches and no other, no feed, no engine, no components folder
        delta = {name: node for name, node in top.items() if name.startswith(("delta_", "_delta_"))}
        self.assertGreaterEqual(len(delta), 10)
        switches = set()
        for name, node in delta.items():
            text = ast.get_source_segment(source, node).lower()
            for word in ("feed", "engine", "component", "updater", "strata_update", "control"):
                self.assertNotIn(word, text, f"{name} names {word!r}")
            switches |= {s for s in strings(node) if re.fullmatch(r"[A-Z][A-Z0-9_]+", s)}
        self.assertEqual(switches, {"STRATA_DELTA_UPDATE", "STRATA_DELTA_LOCAL", "STRATA_DELTA_DRY"})
        # no delta manifest is published, so the file's own address is the only one the path asks. A sync that fills the table adds a second
        # address (the manifest's): read where it points, and bring the sentence in docs/FORK_IMAGE.md and the comment in KNOWN_SWITCHES in line
        tables = [node.value for node in ast.parse(source).body if isinstance(node, (ast.Assign, ast.AnnAssign))
                  and "DELTA_MANIFESTS" in [ast.unparse(t) for t in (node.targets if isinstance(node, ast.Assign) else [node.target])]]
        self.assertEqual([ast.unparse(value) for value in tables], ["{}"])
        # an engine archive has no pin: download() is given its address, a place and a label, and no size or SHA-256 to expect
        engines = [c for node in top.values() for c in calls(node, "download")
                   if len(c.args) >= 3 and isinstance(c.args[2], ast.Constant) and "engine" in str(c.args[2].value).lower()]
        self.assertGreaterEqual(len(engines), 2)
        for call in engines:
            self.assertEqual((len(call.args), call.keywords), (3, []), ast.unparse(call))


# ---------------------------------------------------------------------------------------------- upstream's entrypoint with no main engine

class EntrypointGate(Case):
    """Upstream's entrypoint.sh decides from `strata components engine --output json` whether there is an engine for this card: it looks for
    `"usable": true` anywhere in the answer and takes the last "backend" in it. A train's image holds shape engines and no main engine."""

    def answer(self, signer: str) -> tuple[int, str]:
        from strata_cli import cli
        components = self.tmp / "components"
        have = self.folder("have").package("0.1.99.1", signer=signer, shape="glimmer")
        shutil.copytree(have, components / "shapes" / "glimmer" / "engine" / have.name)
        keys = self.tmp / "keys.json"
        keys.write_text(json.dumps({"keys": [signing.public_part(key("U")), signing.public_part(key("T"))]}), encoding="utf-8")
        out = io.StringIO()
        with mock.patch.object(signing, "BUILTIN_KEYS", keys), mock.patch.object(ec, "cuda_archs_present", return_value=["sm_86"]), \
                mock.patch.object(ec, "nvidia_driver_version", return_value="595.112"), \
                mock.patch.dict(os.environ, {"STRATA_REQUIRE_SIGNED_COMPONENTS": "1", "STRATA_COMPONENTS_DIR": str(components), "STRATA_ENGINE_BACKEND": "cuda"}), \
                contextlib.redirect_stdout(out):
            code = cli.main(["components", "engine", "--output", "json"])
        return code, out.getvalue()

    def test_a_signed_shape_engine_alone_passes_upstreams_gate(self):
        code, text = self.answer("T")
        self.assertEqual(len(text.strip().splitlines()), 1, text)
        report = json.loads(text)
        self.assertEqual(code, 5)                                            # no main engine: the command itself says no; upstream's entrypoint does not read its exit code
        self.assertIs(report["usable"], False)
        self.assertIs(report["shapes"][0]["usable"], True)
        entrypoint = (UPSTREAM_DOCKER / "entrypoint.sh").read_text(encoding="utf-8")
        self.assertIn('engine_json=$("$STRATA" components engine --output json 2>/dev/null || true)', entrypoint)
        self.assertIn("""grep -q '"usable": *true'""", entrypoint)
        self.assertRegex(text, r'"usable": *true')
        self.assertIn(r"""sed -n 's/.*"backend": *"\([a-z0-9]*\)".*/\1/p'""", entrypoint)
        self.assertEqual(re.findall(r'"backend": *"([a-z0-9]*)"', text)[-1], "cuda")

    def test_an_engine_signed_with_the_other_trains_key_does_not_pass(self):
        _, text = self.answer("B")
        self.assertNotRegex(text, r'"usable": *true')


# ---------------------------------------------------------------------------------------------- the Dockerfile beside upstream's

class DockerfileParity(unittest.TestCase):
    """The fork's Dockerfile repeats the runtime lines of upstream's tools/docker/Dockerfile. After a sync that changes one of them this fails,
    and the fork's file is brought in line by hand."""

    @classmethod
    def setUpClass(cls):
        cls.ours = (IMAGE_FILES / "Dockerfile").read_text(encoding="utf-8")
        cls.theirs = (UPSTREAM_DOCKER / "Dockerfile").read_text(encoding="utf-8")

    def block(self, start: str, end: str) -> str:
        """The lines of upstream's Dockerfile from the one that starts with `start` to the first later one that starts with `end`, without that one."""
        lines = self.theirs.split("\n")
        first = next(i for i, line in enumerate(lines) if line.startswith(start))
        last = next(i for i in range(first + 1, len(lines)) if lines[i].startswith(end))
        return "\n".join(lines[first:last]).rstrip("\n")

    def test_the_system_libraries_are_upstreams_for_its_cuda_flavor(self):
        found = re.search(r'^    pkgs="([^"\n]+)"; \\$', self.theirs, re.M)
        self.assertIsNotNone(found)
        self.assertIn(found.group(0), self.ours)
        self.assertRegex(self.theirs, r"(?m)^      cuda\) ;; \\$")                # the cuda flavor adds nothing to that list
        install = "apt-get update; apt-get install -y --no-install-recommends $pkgs; \\\n    rm -rf /var/lib/apt/lists/* /var/cache/apt/*"
        self.assertIn(install, self.theirs)
        self.assertIn(install, self.ours)

    def test_the_env_block_and_the_library_check_are_upstreams_word_for_word(self):
        env = self.block("ENV STRATA_COMPONENTS_DIR=", "VOLUME ")
        self.assertIn("STRATA_NO_AUTO_UPDATE=1", env)
        self.assertIn(env + "\n", self.ours)
        libraries = self.block("# Does the dynamic linker find every library", "# Everything that is yours")
        self.assertIn("ldd", libraries)
        self.assertIn(libraries + "\n", self.ours)

    def test_the_same_volume_port_health_check_and_stop_signal(self):
        for start in ('VOLUME ["/data"]', "EXPOSE 8080", "HEALTHCHECK ", "STOPSIGNAL SIGTERM", 'CMD ["run"]'):
            theirs = [line for line in self.theirs.split("\n") if line.startswith(start)]
            ours = [line for line in self.ours.split("\n") if line.startswith(start)]
            self.assertEqual(len(theirs), 1, start)
            self.assertEqual(ours, theirs, start)
        self.assertIn('ENTRYPOINT ["/usr/bin/tini", "--", "/opt/strata/entrypoint.sh"]', self.theirs)
        self.assertIn('ENTRYPOINT ["/usr/bin/tini", "--", "/opt/strata/fork-image/fork-entrypoint.sh"]', self.ours)

    def test_strata_in_the_image_is_the_forks_gate(self):
        """/usr/local/bin/strata is the wrapper that refuses the update commands; upstream's wrapper stays where the fork's one calls it."""
        self.assertIn("COPY docker/strata-wrapper.sh /usr/local/bin/strata", self.theirs)
        self.assertEqual(re.findall(r"(?m)^COPY .*\s/usr/local/bin/strata$", self.ours), ["COPY fork/fork-strata.sh /usr/local/bin/strata"])
        self.assertEqual(len(re.findall(r"/usr/local/bin/strata\b", self.ours)), 2)        # that COPY, and the chmod
        self.assertRegex(self.ours, r"(?m)^COPY docker/entrypoint\.sh docker/healthcheck\.sh docker/strata-wrapper\.sh /opt/strata/$")
        self.assertIn("exec /opt/strata/strata-wrapper.sh", (IMAGE_FILES / "fork-strata.sh").read_text(encoding="utf-8"))
        self.assertIn("exec /usr/local/bin/strata", (IMAGE_FILES / "fork-entrypoint.sh").read_text(encoding="utf-8"))

    def test_both_of_upstreams_package_checks_run_and_the_forks_own(self):
        for script in (r'/package_engine\.py"? --verify "\$d"', r'/binary_deps\.py"? "\$d"', r"test -f /opt/strata/terminal/third_party/strata-gguf-py/gguf/__init__\.py",
                       r"/opt/strata/terminal/bin/strata --version"):
            self.assertRegex(self.theirs, script)
            self.assertRegex(self.ours, script)
        self.assertIn('"$py" -I -B /opt/strata/fork-image/selfcheck.py', self.ours)
        self.assertIn("the checks wrote into the Terminal", self.ours)
        self.assertIn("PYTHONDONTWRITEBYTECODE=1", self.ours)
        self.assertNotIn("package_terminal.py", self.ours)                   # the Terminal is the release's package, never built here
        self.assertNotIn("terminal-src", self.ours)

    def test_the_second_env_line_holds_what_the_closure_forces(self):
        found = re.search(r"^ENV STRATA_UPDATE_FEED=.*?(?=^\S)", self.ours, re.M | re.S)
        self.assertIsNotNone(found)
        words = dict(word.split("=", 1) for word in found.group(0).replace("\\\n", " ").split()[1:])
        forced = {name: value for name, (ruling, value) in fi.KNOWN_SWITCHES.items() if ruling == "forced"}
        upstream_env = self.block("ENV STRATA_COMPONENTS_DIR=", "VOLUME ").split()
        for name, value in forced.items():
            self.assertTrue(words.get(name) == value or f"{name}={value}" in upstream_env, name)
        self.assertEqual(set(words) - set(forced), set())

    def test_only_what_the_legacy_builder_knows_and_no_other_name(self):
        self.assertNotIn("<<", self.ours)
        self.assertNotIn("--mount=", self.ours)
        self.assertNotIn("--chmod", self.ours)
        self.assertNotIn("niko1221", self.ours.lower())
        self.assertNotIn("latest", self.ours.lower())
        self.assertNotIn("# syntax", self.ours)
        self.assertEqual(re.findall(r"(?m)^FROM (.*)$", self.ours), ["${BASE_IMAGE} AS terminal", "${BASE_IMAGE}"])
        first_stage = self.ours.split("FROM ${BASE_IMAGE}\n", 1)[0].split("FROM ${BASE_IMAGE} AS terminal\n", 1)[1]
        self.assertNotRegex(first_stage, r"python|bin/strata |--version")     # nothing runs in the stage the Terminal is copied from

    @unittest.skipUnless(SH is not None, "needs a POSIX sh")
    def test_the_scripts_parse_and_end_their_lines_with_lf(self):
        scripts = ("closed-updates.sh", "fork-entrypoint.sh", "fork-strata.sh")
        for name in scripts:
            r = subprocess.run([SH, "-n", str(IMAGE_FILES / name)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            text = (IMAGE_FILES / name).read_text(encoding="utf-8")
            self.assertNotRegex(text, r"\[\[|\bfunction \w|\blocal \w|<<<|\$\{\w+\[|&>|\bsource ", name)      # dash runs them in the image
        for path in sorted(IMAGE_FILES.iterdir()):
            if path.is_file():
                data = path.read_bytes()
                self.assertNotIn(b"\r", data, path.name)
                self.assertTrue(data.endswith(b"\n"), path.name)
        for name in ("fork-entrypoint.sh", "fork-strata.sh"):
            self.assertTrue((IMAGE_FILES / name).read_text(encoding="utf-8").startswith("#!/bin/sh\n"), name)

    def test_the_package_checks_modules_are_read_from_upstreams_dockerfile(self):
        names = fi.packaging_modules()
        self.assertIn("package_engine.py", names)
        self.assertIn("binary_deps.py", names)
        self.assertEqual(len(names), len(set(names)))
        for name in names:
            self.assertTrue((REPO / "tools" / "packaging" / name).is_file(), name)
        for name in fi.UPSTREAM_SCRIPTS:
            self.assertTrue((UPSTREAM_DOCKER / name).is_file(), name)
        self.assertEqual(sorted(p.name for p in IMAGE_FILES.iterdir() if p.is_file()), sorted(["Dockerfile", *fi.FORK_SCRIPTS]))


# ---------------------------------------------------------------------------------------------- build: the work folder, the fetch, the context

_PACKED: dict = {}


def packed_control(kind: str) -> Path:
    """The Control package of a staged Terminal ("wolf" or "mbp"), packed once by the feed tool for linux-x86_64: a folder with the archive and
    its entry file, as a release folder's control/ holds them."""
    if kind not in _PACKED:
        out = Path(tempfile.mkdtemp(prefix="strata-fork-image-packed-")).resolve()
        atexit.register(shutil.rmtree, out, ignore_errors=True)
        feed_tool.pack_control(staged_terminal(kind), out, version=CONTROL, platform="linux-x86_64")
        _PACKED[kind] = out
    return _PACKED[kind]


def control_tree(root: Path, rel: fi.Release, *, keys=("U", "T"), feed: str | None = None, product: str | None = None, channel: str | None = None,
                 policy: bool | None = None, version: str = CONTROL, leave_out: tuple = ()) -> Path:
    """The few files of a Control package that say whose Terminal it is, written by hand: what `fork_image.control_problems` reads."""
    files = {"strata.py": "print('a stand-in')\n", "bin/strata": "#!/bin/sh\n", "python/bin/python3": "a stand-in\n", "VERSION": version + "\n",
             "COMMIT": "0123456789abcdef0123456789abcdef01234567\n",
             "strata_control/update_keys.json": json.dumps({"keys": [signing.public_part(key(name)) for name in keys]}),
             "strata_cli/update_cmd.py": f'DEFAULT_FEED = "{feed or rel.default_feed}"\n',
             "strata_cli/__init__.py": f'PRODUCT_VERSION = "{product or rel.upstream_version}"\n',
             "strata_control/updater.py": f'class Context:\n    channel: str = "{channel or rel.channel}"\n'}
    if rel.policy if policy is None else policy:
        files["strata_control/train_policy.json"] = "{}\n"
    for path, text in files.items():
        if path not in leave_out:
            (root / path).parent.mkdir(parents=True, exist_ok=True)
            (root / path).write_text(text, encoding="utf-8")
    return root


class BuildCase(Case):
    """A release folder of a train, and `build --ctx-only` on it in this process with the throwaway keys in place of the train's own."""

    def release_folder(self, name: str = "release", *, rel: fi.Release | None = None, kind: str | None = None, engine: bool = False,
                       shapes=(("glimmer", "0.1.99", "U"), ("glimmer", "0.1.99.1", "T"), ("cascade3", "0.1.96.2", "T")), change=None,
                       control: Path | None = None, control_version: str = CONTROL) -> tuple[fi.Release, Path]:
        rel = rel or release()
        kind = kind or ("wolf" if rel.policy else "mbp")
        folder = self.folder(name)
        for shape, version, signer in shapes:
            folder.package(version, signer=signer, shape=shape)
        if engine:
            folder.package("0.1.97", signer="U")
        if control is None:
            shutil.copytree(packed_control(kind), folder.root / "control")
        else:
            feed_tool.pack_control(control, folder.root / "control", version=control_version, platform="linux-x86_64")
        return rel, folder.sign("T", channel=rel.channel, sequence=sequence_of(rel), change=change)

    def build(self, rel: fi.Release, source: Path, work: Path, *more: str) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(fi, "release_of", lambda tag: rel), mock.patch.object(fi.shutil, "which", lambda name: None), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):       # no podman and no docker: --ctx-only needs neither
            code = fi.main(["build", "--release-tag", rel.tag, "--work", str(work), "--source", str(source), "--ctx-only", *more])
        return code, out.getvalue(), err.getvalue()

    def plan(self, rel: fi.Release, source: Path, *more: str) -> str:
        """`plan` on a release folder. It never asks whether a container engine is installed: asking fails the case."""
        out = io.StringIO()
        with mock.patch.object(fi, "release_of", lambda tag: rel), mock.patch.object(fi, "find_engine", side_effect=AssertionError("plan looked for a container engine")), \
                mock.patch.object(fi.shutil, "which", lambda name: None), contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(fi.main(["plan", "--release-tag", rel.tag, "--source", str(source), *more]), 0)
        return out.getvalue()

    def stopped(self, rel: fi.Release, source: Path, work: Path) -> str:
        with self.assertRaises(SystemExit) as stop:
            self.build(rel, source, work)
        text = str(stop.exception)
        self.assertTrue(text.startswith("fork-image: "), text)
        self.assertNotIn("\n", text.strip())
        return text

    @staticmethod
    def tree(folder: Path) -> list[str]:
        return sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if not p.is_dir())


class NoMainEngine(BuildCase):
    """A train's feed has no main engine (member `engine`): the image is the Terminal and the shape engines, and that is a normal build."""

    def test_a_wolf_release_becomes_a_context_without_a_main_engine(self):
        rel, source = self.release_folder()
        work = self.tmp / "work"
        code, out, err = self.build(rel, source, work)
        self.assertEqual(code, 0, err)
        ctx = work / "ctx"
        self.assertFalse((ctx / "components" / "engine").exists())
        self.assertEqual(sorted(p.name for p in (ctx / "components" / "shapes").iterdir()), ["cascade3", "glimmer"])
        self.assertEqual([p.name for p in (ctx / "components" / "shapes" / "glimmer" / "engine").iterdir()], ["0.1.99.1-linux-x86_64-cuda-cuda13"])
        self.assertIn("ENGINE_LABEL=cascade3=0.1.96.2,glimmer=0.1.99.1 ", out)
        self.assertNotIn("engine=", out)
        self.assertIn("no container engine was called", out)
        self.assertIn("nothing was built or pushed", out)
        image = json.loads((ctx / "fork" / "image.json").read_text(encoding="utf-8"))
        self.assertEqual([(p["kind"], p["shape"], p["version"], p["signer"]) for p in image["packages"]],
                         [("shape", "cascade3", "0.1.96.2", key("T")["key_id"]), ("shape", "glimmer", "0.1.99.1", key("T")["key_id"])])
        self.assertEqual((image["release"], image["train"], image["channel"], image["policy"]), (WOLF_TAG, "wolf", "wolf", True))
        self.assertEqual(image["trusted"], sorted([key("U")["key_id"], key("T")["key_id"]]))
        self.assertEqual((ctx / "fork" / "release.txt").read_text(encoding="utf-8"), f"{WOLF_TAG}\nwolf\n")

    def test_the_context_is_everything_the_dockerfile_copies_and_nothing_else(self):
        rel, source = self.release_folder()
        work = self.tmp / "work"
        self.assertEqual(self.build(rel, source, work)[0], 0)
        ctx = work / "ctx"
        outside = [p for p in self.tree(ctx) if not p.startswith(("components/", "packaging/notices/"))]
        self.assertEqual(outside, sorted(["Dockerfile", "control/SHA256SUMS", "control/control.tar.gz", "docker/entrypoint.sh", "docker/healthcheck.sh",
                                          "docker/strata-wrapper.sh", "fork/closed-updates.sh", "fork/fork-entrypoint.sh", "fork/fork-strata.sh",
                                          "fork/image.json", "fork/release.txt", "fork/selfcheck.py", *(f"packaging/{name}" for name in fi.packaging_modules())]))
        self.assertTrue((ctx / "packaging" / "notices").is_dir())
        self.assertEqual((ctx / "Dockerfile").read_bytes(), (IMAGE_FILES / "Dockerfile").read_bytes().replace(b"\r\n", b"\n"))
        for name in fi.UPSTREAM_SCRIPTS:                                # upstream's scripts go in as they are
            self.assertEqual((ctx / "docker" / name).read_bytes(), (UPSTREAM_DOCKER / name).read_bytes().replace(b"\r\n", b"\n"), name)
        for path in ctx.rglob("*"):
            self.assertFalse(path.is_symlink(), path)
            if path.suffix in (".sh", ".py") or path.name == "Dockerfile":
                self.assertNotIn(b"\r", path.read_bytes(), path)
        archive = next((source / "control").glob("*.tar.gz"))
        self.assertEqual((ctx / "control" / "control.tar.gz").read_bytes(), archive.read_bytes())
        digest = fi.transfer.sha256_file(archive)
        self.assertEqual((ctx / "control" / "SHA256SUMS").read_text(encoding="utf-8"), f"{digest}  control.tar.gz\n")
        # every COPY source of the Dockerfile is in the context
        for line in (ctx / "Dockerfile").read_text(encoding="utf-8").splitlines():
            if line.startswith("COPY ") and "--from=" not in line:
                for src in line.split()[1:-1]:
                    self.assertTrue((ctx / src).exists(), line)
        self.assertEqual(self.tree(work / "feed"), ["strata-feed.json", "strata-feed.json.sig"])
        self.assertEqual((work / "feed" / "strata-feed.json").read_bytes(), (source / "strata-feed.json").read_bytes())
        self.assertFalse((work / "build.json").exists())

    def test_the_releases_terminal_passes_the_images_own_check_on_that_context(self):
        """What the image build runs last, here without a container: the fork's check with the release's Terminal on the context's packages."""
        from tests.terminal import test_fork_wolf_e2e as e2e
        rel, source = self.release_folder()
        work = self.tmp / "work"
        self.assertEqual(self.build(rel, source, work)[0], 0)
        (self.tmp / "no-feed").mkdir()
        r = subprocess.run([sys.executable, "-I", "-B", str(work / "ctx" / "fork" / "selfcheck.py"), "--terminal", str(staged_terminal("wolf")),
                            "--components", str(work / "ctx" / "components"), "--image", str(work / "ctx" / "fork" / "image.json"), "--no-feed", str(self.tmp / "no-feed")],
                           capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=900, stdin=subprocess.DEVNULL, cwd=str(self.tmp),
                           env=e2e.child_env(**e2e.private(self.tmp / "home")))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(r.stdout.strip().splitlines()[-1], "selfcheck: ok")

    def test_upstreams_package_check_finds_the_terminal_from_where_the_image_puts_it(self):
        """package_engine.py looks for the Terminal two folders above itself: /opt/strata/fork-image/packaging -> /opt/strata/terminal."""
        from tests.terminal import test_fork_wolf_e2e as e2e
        rel, source = self.release_folder()
        work = self.tmp / "work"
        self.assertEqual(self.build(rel, source, work)[0], 0)
        opt = self.tmp / "opt" / "strata"
        shutil.copytree(work / "ctx" / "packaging", opt / "fork-image" / "packaging")
        shutil.copytree(staged_terminal("wolf"), opt / "terminal")
        package = next((work / "ctx" / "components" / "shapes" / "glimmer" / "engine").iterdir())
        r = subprocess.run([sys.executable, "-B", str(opt / "fork-image" / "packaging" / "package_engine.py"), "--verify", str(package)], capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=600, stdin=subprocess.DEVNULL, cwd=str(self.tmp), env=e2e.child_env(**e2e.private(self.tmp / "home")))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(list(opt.rglob("__pycache__")), [])


class FetchChecks(BuildCase):
    """What is refused on the way in. The fetch is upstream's own (tools/docker/fetch-engines.py), with the release's two keys and no other."""

    def test_an_mbp_rtx_release_lands_in_the_images_layout(self):
        rel, source = self.release_folder(rel=release(train=False), engine=True)
        work = self.tmp / "work"
        code, out, err = self.build(rel, source, work)
        self.assertEqual(code, 0, err)
        components = work / "ctx" / "components"
        places = sorted(p.parent.relative_to(components).as_posix() for p in components.rglob(ec.MANIFEST))
        self.assertEqual(places, ["engine/0.1.97-linux-x86_64-cuda-cuda13", "shapes/cascade3/engine/0.1.96.2-linux-x86_64-cuda-cuda13",
                                  "shapes/glimmer/engine/0.1.99.1-linux-x86_64-cuda-cuda13"])
        self.assertFalse((components / ".partial").exists())
        image = json.loads((work / "ctx" / "fork" / "image.json").read_text(encoding="utf-8"))
        self.assertEqual([(p["folder"], p["signer"]) for p in image["packages"]], list(zip(places, [key("U")["key_id"], key("T")["key_id"], key("T")["key_id"]])))
        self.assertEqual((image["train"], image["policy"], image["channel"]), ("mbp.rtx", False, "stable"))
        self.assertIn("ENGINE_LABEL=engine=0.1.97,cascade3=0.1.96.2,glimmer=0.1.99.1 ", out)
        self.assertIn("signature and every file verified", err)
        for place in places:                                           # the folder is what the archive held: the manifest's files and the manifest
            component = ec.read_manifest_any(components / place)
            self.assertEqual(self.tree(components / place), sorted([ec.MANIFEST, *(rel for rel, _, _ in component.files)]))

    def test_the_keys_of_the_fork_this_release_does_not_have_are_named_as_not_trusted(self):
        rel, source = self.release_folder()
        work = self.tmp / "work"
        self.assertEqual(self.build(rel, source, work)[0], 0)
        image = json.loads((work / "ctx" / "fork" / "image.json").read_text(encoding="utf-8"))
        real = {fr.read_public_key(fr.FORK_KEY)["key_id"], fr.train_public_key(fr.load_train("wolf"))["key_id"]}
        self.assertEqual(set(image["not_trusted"]), real)
        self.assertEqual(set(image["not_trusted"]) & set(image["trusted"]), set())
        real_wolf = fi.release_of(WOLF_TAG)                             # with the real keys: the wolf image must not trust the mbp.rtx key, and the other way round
        self.assertEqual(fi.other_fork_keys(real_wolf), [fr.read_public_key(fr.FORK_KEY)["key_id"]])
        self.assertEqual(fi.other_fork_keys(fi.release_of(MBP_TAG)), [real_wolf.key_id])

    def test_a_package_signed_with_the_other_trains_key_is_refused(self):
        rel, source = self.release_folder(shapes=(("glimmer", "0.1.99.1", "B"), ("cascade3", "0.1.96.2", "T")))      # the feed itself is this train's
        work = self.tmp / "work"
        text = self.stopped(rel, source, work)
        self.assertIn("does not trust", text)
        self.assertIn("glimmer", text)
        self.assertFalse((work / "ctx" / "components" / "shapes" / "glimmer" / "engine" / "0.1.99.1-linux-x86_64-cuda-cuda13").exists())
        self.assertFalse((work / "ctx" / "components" / ".partial").exists())
        self.assertFalse((work / "ctx" / "Dockerfile").exists(), "a refused package leaves no context to build from")

    def test_an_unsigned_package_is_refused(self):
        rel, source = self.release_folder(shapes=(("glimmer", "0.1.99.1", None),))
        self.assertIn("not signed", self.stopped(rel, source, self.tmp / "work"))

    def test_a_changed_byte_in_an_archive_is_refused(self):
        rel, source = self.release_folder()
        archive = source / "shapes" / "strata-glimmer-0.1.99.1-linux-x86_64-cuda-cuda13.tar.gz"     # by name: a pattern also matches the .entry.json beside it,
        self.assertTrue(archive.is_file(), sorted(p.name for p in (source / "shapes").iterdir()))    # and which comes first depends on the file system
        data = bytearray(archive.read_bytes())
        data[len(data) // 2] ^= 0x01
        archive.write_bytes(bytes(data))
        work = self.tmp / "work"
        self.assertIn("SHA-256", self.stopped(rel, source, work))
        self.assertEqual([p for p in (work / "ctx" / "components").rglob("*") if p.is_file() and "0.1.99.1" in p.as_posix()], [])

    def test_a_changed_control_archive_is_refused(self):
        rel, source = self.release_folder()
        archive = next((source / "control").glob("*.tar.gz"))
        data = bytearray(archive.read_bytes())
        data[len(data) // 2] ^= 0x01
        archive.write_bytes(bytes(data))
        work = self.tmp / "work"
        self.assertIn("SHA-256", self.stopped(rel, source, work))
        self.assertFalse((work / "ctx" / "control").exists())

    def test_a_feed_that_says_another_min_driver_or_min_runtime_than_the_package_is_refused(self):
        def driver(document: dict) -> None:
            for entry in document["shape_engines"]["packages"]:
                if entry["shape"] == "cascade3":
                    entry["min_driver"] = {"nvidia": "500.00"}

        def runtime(document: dict) -> None:
            for entry in document["shape_engines"]["packages"]:
                if entry["shape"] == "cascade3":
                    entry["min_runtime"] = "0.0.1"

        for name, change, word in (("driver", driver, "min_driver"), ("runtime", runtime, "min_runtime")):
            rel, source = self.release_folder(name, change=change)
            work = self.tmp / f"work-{name}"
            text = self.stopped(rel, source, work)
            self.assertIn(word, text)
            self.assertIn("cascade3", text)
            self.assertFalse((work / "ctx" / "components" / "shapes" / "cascade3" / "engine" / "0.1.96.2-linux-x86_64-cuda-cuda13").exists(), name)


    def test_a_package_archive_without_its_manifest_is_refused_with_one_line(self):
        """Upstream's fetch hashes the manifest before it asks whether there is one: that is an OSError, and it is one line here too."""
        import tarfile

        def no_manifest(document: dict) -> None:
            entry = next(e for e in document["shape_engines"]["packages"] if e["shape"] == "cascade3")
            archive, kept = self.tmp / "release" / entry["url"], self.tmp / "repacked.tar.gz"
            with tarfile.open(archive) as old, tarfile.open(kept, "w:gz") as new:
                for member in old:
                    if Path(member.name).name != ec.MANIFEST:
                        new.addfile(member, old.extractfile(member) if member.isfile() else None)
            shutil.move(str(kept), str(archive))
            entry["size"], entry["sha256"] = archive.stat().st_size, fi.transfer.sha256_file(archive)

        rel, source = self.release_folder(change=no_manifest)
        work = self.tmp / "work"
        text = self.stopped(rel, source, work)
        self.assertIn("the cascade3 engine 0.1.96.2", text)
        self.assertIn(ec.MANIFEST, text)
        self.assertFalse((work / "ctx" / "components" / "shapes" / "cascade3" / "engine" / "0.1.96.2-linux-x86_64-cuda-cuda13").exists())
        self.assertFalse((work / "ctx" / "components" / ".partial").exists())
        self.assertFalse((work / "ctx" / "Dockerfile").exists())

    def test_a_folders_feed_that_names_a_package_by_address_stops_plan_and_build_with_one_line(self):
        """The fork's published feeds name upstream's packages by address, and a feed read from a folder may name only files in the folder."""
        def by_address(document: dict) -> None:
            entry = next(e for e in document["shape_engines"]["packages"] if e["shape"] == "cascade3")
            entry["url"] = "https://example.invalid/releases/" + entry["url"].rsplit("/", 1)[-1]

        rel, source = self.release_folder(change=by_address)
        with mock.patch.object(fi, "release_of", lambda tag: rel), contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()), \
                self.assertRaises(SystemExit) as stop:
            fi.main(["plan", "--release-tag", rel.tag, "--source", str(source)])
        work = self.tmp / "work"
        for text in (str(stop.exception), self.stopped(rel, source, work)):
            self.assertTrue(text.startswith("fork-image: "), text)
            self.assertNotIn("\n", text.strip())
            self.assertIn("the local feed refers to a remote address (https://example.invalid/releases/", text)
            self.assertIn("leave --source out", text)
        self.assertEqual(out.getvalue(), "", "a plan that cannot be whole prints no part of itself")
        self.assertEqual(self.tree(work / "ctx"), [], "the build stops before anything is fetched")
        self.assertEqual(self.tree(work / "control"), [])


class WorkFolder(BuildCase):
    """`build` writes into the folder it is given and nowhere else, and never into a folder that is somebody else's."""

    def test_a_folder_with_something_else_in_it_is_refused_and_left_alone(self):
        rel, source = self.release_folder()
        work = self.tmp / "mine"
        work.mkdir()
        (work / "notes.txt").write_text("not this tool's\n", encoding="utf-8")
        text = self.stopped(rel, source, work)
        self.assertIn("not empty", text)
        self.assertEqual(self.tree(work), ["notes.txt"])
        (self.tmp / "a-file").write_text("x", encoding="utf-8")
        self.assertIn("not a folder", self.stopped(rel, source, self.tmp / "a-file"))

    def test_an_empty_folder_and_one_that_does_not_exist_are_taken(self):
        rel, source = self.release_folder()
        (self.tmp / "empty").mkdir()
        for work in (self.tmp / "empty", self.tmp / "deep" / "new"):
            self.assertEqual(self.build(rel, source, work)[0], 0)
            self.assertEqual((work / ".fork-image-work").read_text(encoding="utf-8"), WOLF_TAG + "\n")
            self.assertEqual(sorted(p.name for p in work.iterdir()), [".fork-image-work", "control", "ctx", "feed", "state", "tmp"])

    def test_the_work_of_another_release_is_removed(self):
        rel, source = self.release_folder()
        work = self.tmp / "work"
        self.assertEqual(self.build(rel, source, work)[0], 0)
        (work / "build.json").write_text("{}\n", encoding="utf-8")
        second = release(n=2, tag=f"v{VERSION}-wolf.2")
        _, other = self.release_folder("second", rel=second, shapes=(("glimmer", "0.1.99.2", "T"), ("nemochonk", "0.1.99", "U")))
        code, out, err = self.build(second, other, work)
        self.assertEqual(code, 0, err)
        self.assertIn(f"holds the work of {WOLF_TAG}: removed", err)
        self.assertEqual((work / ".fork-image-work").read_text(encoding="utf-8"), f"v{VERSION}-wolf.2\n")
        self.assertEqual(sorted(p.name for p in (work / "ctx" / "components" / "shapes").iterdir()), ["glimmer", "nemochonk"])
        self.assertEqual([p.name for p in (work / "ctx" / "components" / "shapes" / "glimmer" / "engine").iterdir()], ["0.1.99.2-linux-x86_64-cuda-cuda13"])
        self.assertFalse((work / "build.json").exists())
        self.assertEqual((work / "feed" / "strata-feed.json").read_bytes(), (other / "strata-feed.json").read_bytes())
        self.assertEqual((work / "ctx" / "fork" / "release.txt").read_text(encoding="utf-8"), f"v{VERSION}-wolf.2\nwolf\n")

    def test_a_second_run_keeps_a_clean_package_and_fetches_a_touched_one_again(self):
        rel, source = self.release_folder()
        work = self.tmp / "work"
        self.assertEqual(self.build(rel, source, work)[0], 0)
        components = work / "ctx" / "components"
        glimmer = components / "shapes" / "glimmer" / "engine" / "0.1.99.1-linux-x86_64-cuda-cuda13"
        cascade = components / "shapes" / "cascade3" / "engine" / "0.1.96.2-linux-x86_64-cuda-cuda13"
        before = self.tree(work / "ctx")
        (glimmer / "planted.so").write_text("not in the manifest\n", encoding="utf-8")                # the hash check reads only the files the manifest names
        (components / "shapes" / "inkling2" / "engine" / "0.1.99-linux-x86_64-cuda-cuda13").mkdir(parents=True)
        (components / "shapes" / "inkling2" / "engine" / "0.1.99-linux-x86_64-cuda-cuda13" / "strata").write_text("left by another plan\n", encoding="utf-8")
        (components / "shapes" / "glimmer" / "engine" / "0.1.99-linux-x86_64-cuda-cuda13").mkdir()
        (components / "engine").mkdir()
        (components / "engine" / "stray.txt").write_text("x", encoding="utf-8")
        (components / ".partial").mkdir()
        (components / ".partial" / "half.tar.gz").write_text("half", encoding="utf-8")
        (work / "ctx" / "extra.txt").write_text("x", encoding="utf-8")
        (work / "ctx" / "fork" / "old.sh").write_text("x", encoding="utf-8")
        code, out, err = self.build(rel, source, work)
        self.assertEqual(code, 0, err)
        self.assertEqual(self.tree(work / "ctx"), before)
        self.assertFalse((components / "engine").exists())
        self.assertFalse((components / "shapes" / "inkling2").exists())
        self.assertIn(f"{cascade.name}: already unpacked", err)                      # the clean one is not downloaded again
        self.assertNotIn(f"{glimmer.name}: already unpacked", err)
        self.assertIn("shapes/glimmer/engine/0.1.99.1-linux-x86_64-cuda-cuda13: not exactly what its manifest lists", err)

    def test_a_link_or_an_empty_folder_in_a_kept_package_makes_it_fetched_again(self):
        rel, source = self.release_folder(shapes=(("glimmer", "0.1.99.1", "T"),))
        work = self.tmp / "work"
        self.assertEqual(self.build(rel, source, work)[0], 0)
        glimmer = work / "ctx" / "components" / "shapes" / "glimmer" / "engine" / "0.1.99.1-linux-x86_64-cuda-cuda13"
        before = self.tree(glimmer)
        for plant in (lambda: os.symlink("/etc/hosts", glimmer / "hosts"), lambda: (glimmer / "more").mkdir(),
                      lambda: (glimmer / "engine_main.py").write_text("changed\n", encoding="utf-8")):
            plant()
            code, out, err = self.build(rel, source, work)
            self.assertEqual(code, 0, err)
            self.assertEqual(self.tree(glimmer), before)
            self.assertEqual([p for p in glimmer.rglob("*") if p.is_symlink() or p.name == "more"], [])
            self.assertIn("downloading", err)
        self.assertNotEqual((glimmer / "engine_main.py").read_text(encoding="utf-8"), "changed\n")

    def test_the_update_switches_of_the_environment_are_named_and_not_used(self):
        rel, source = self.release_folder()
        extra = self.tmp / "extra.json"
        extra.write_text(json.dumps({"keys": [signing.public_part(key("B"))]}), encoding="utf-8")
        _, hostile = self.release_folder("hostile", shapes=(("glimmer", "0.1.99.1", "B"),))
        with mock.patch.dict(os.environ, {"STRATA_UPDATE_TRUSTED_KEYS": str(extra), "STRATA_UPDATE_FEED": str(hostile), "STRATA_UPDATE_MIRROR": str(hostile)}):
            code, out, err = self.build(rel, source, self.tmp / "work")
            self.assertEqual(code, 0, err)
            self.assertIn("STRATA_UPDATE_TRUSTED_KEYS is set and is ignored here", err)
            self.assertIn("does not trust", self.stopped(rel, hostile, self.tmp / "work-2"))      # the other train's key was offered and is still not trusted

    def test_nothing_is_written_outside_the_work_folder(self):
        """`plan` and `build --ctx-only` as a person starts them (children of their own, bytecode writing not switched off): the home folder stays
        empty, the temp folder is left empty, and no compiled file appears in the checkout."""
        rel, source = self.release_folder()
        shipped = self.tmp / "shipped-keys.json"
        driver = self.tmp / "driver.py"
        driver.write_text(
            "import dataclasses, json, runpy, sys\n"
            "from pathlib import Path\n"
            "conf = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))\n"
            "ran = runpy.run_path(conf['script'], run_name='fork_image_under_test')\n"         # the file itself, as `python3 tools/fork/fork_image.py` reads it
            "real = ran['main'].__globals__\n"
            "real['signing'].BUILTIN_KEYS = Path(conf['shipped'])\n"
            "real['UPSTREAM_KEY_ID'] = conf['upstream']\n"
            "release_of = real['release_of']\n"
            "real['release_of'] = lambda tag: dataclasses.replace(release_of(tag), key=conf['key'], key_id=conf['key']['key_id'])\n"
            "sys.exit(ran['main'](sys.argv[2:]))\n", encoding="utf-8")
        conf = self.tmp / "conf.json"
        conf.write_text(json.dumps({"script": str(REPO / "tools" / "fork" / "fork_image.py"), "shipped": str(shipped), "upstream": key("U")["key_id"],
                                    "key": signing.public_part(key("T"))}), encoding="utf-8")
        home, temp, work = self.tmp / "home", self.tmp / "temp", self.tmp / "work"
        home.mkdir()
        temp.mkdir()
        env = {k: v for k, v in os.environ.items() if k in ("PATH", "SYSTEMROOT", "LANG", "LC_ALL")}
        env.update(HOME=str(home), USERPROFILE=str(home), TMPDIR=str(temp), TEMP=str(temp), TMP=str(temp))

        def compiled() -> set:
            return {(str(p), p.stat().st_mtime_ns) for top in (REPO / "tools", REPO / "terminal") for p in top.rglob("*.pyc")}

        before = compiled()
        for args in (["plan", "--release-tag", WOLF_TAG, "--source", str(source)],
                     ["build", "--release-tag", WOLF_TAG, "--source", str(source), "--work", str(work), "--ctx-only"]):
            r = subprocess.run([sys.executable, str(driver), str(conf), *args], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=900,
                               stdin=subprocess.DEVNULL, cwd=str(self.tmp), env=env)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertEqual(self.tree(home), [], args[0])
            self.assertEqual(sorted(p.name for p in temp.iterdir()), [], args[0])
            self.assertEqual(compiled(), before, args[0])
        self.assertIn("nothing was downloaded, built or pushed", subprocess.run([sys.executable, str(driver), str(conf), "plan", "--release-tag", WOLF_TAG, "--source", str(source)],
                                                                               capture_output=True, text=True, env=env, cwd=str(self.tmp), timeout=900).stdout)
        self.assertTrue((work / "ctx" / "Dockerfile").is_file())
        self.assertEqual(sorted(p.name for p in work.iterdir()), [".fork-image-work", "control", "ctx", "feed", "state", "tmp"])


class ContainerCommands(BuildCase):
    """The commands a real build gives the container engine, with a stand-in in place of the engine: none of them pushes, tags a second name or
    leaves the machine but the pull of the base image."""

    def run_build(self, engine: str, *more: str, digest: str = "docker.io/library/ubuntu@sha256:" + "ab" * 32) -> tuple[list, Path, str]:
        rel, source = self.release_folder()
        work = self.tmp / "work"
        calls: list = []

        def stand_in(command, env, *, capture=False):
            calls.append((list(command), dict(env)))
            answer = {"--version": f"{engine} version 0.0.0\n", "pull": ""}.get(command[1], "")
            if command[1:3] == ["image", "inspect"]:
                answer = (digest + "\n") if "RepoDigests" in command[4] else "sha256:" + "cd" * 32 + "\n"
            return subprocess.CompletedProcess(command, 0, stdout=answer, stderr="")

        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(fi, "release_of", lambda tag: rel), mock.patch.object(fi, "_engine", stand_in), mock.patch.object(fi.shutil, "which", lambda name: "/usr/bin/" + name), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = fi.main(["build", "--release-tag", rel.tag, "--work", str(work), "--source", str(source), "--engine", engine, *more])
        self.assertEqual(code, 0, err.getvalue())
        return calls, work, out.getvalue()

    def test_podman_pulls_the_base_names_it_by_digest_and_builds_once(self):
        calls, work, out = self.run_build("podman")
        commands = [c for c, _ in calls]
        self.assertEqual([c[1] for c in commands], ["--version", "pull", "image", "build", "image"])
        self.assertEqual(commands[1], ["podman", "pull", "docker.io/library/ubuntu:24.04"])
        build = commands[3]
        self.assertEqual(build[:4], ["podman", "build", "--format", "docker"])
        self.assertEqual(build[build.index("-t") + 1], WOLF_NAME)
        self.assertEqual(build.count("-t"), 1)
        self.assertEqual(build[-1], str(work / "ctx"))
        self.assertIn("BASE_IMAGE=docker.io/library/ubuntu@sha256:" + "ab" * 32, build)
        self.assertIn(f"STRATA_VERSION={VERSION}-wolf.1", build)
        self.assertIn("ENGINE_LABEL=cascade3=0.1.96.2,glimmer=0.1.99.1", build)
        labels = dict(a.split("=", 1) for a in build[build.index("--label") + 1::2] if "=" in a and build[build.index(a) - 1] == "--label")
        self.assertEqual(labels["io.github.kingdonb.strata.train"], "wolf")
        self.assertEqual(labels["io.github.kingdonb.strata.release"], WOLF_TAG)
        self.assertEqual(labels["io.github.kingdonb.strata.base"], "docker.io/library/ubuntu@sha256:" + "ab" * 32)
        self.assertEqual(labels["org.opencontainers.image.revision"], "0123456789abcdef0123456789abcdef01234567")
        self.assertEqual(labels["org.opencontainers.image.source"], "https://github.com/kingdonb/Strata")
        for command, env in calls:
            self.assertEqual(env["TMPDIR"], str(work / "tmp"))
            self.assertEqual(env.get("HOME"), os.environ.get("HOME"))
            self.assertFalse({"push", "login", "tag", "save", "load", "manifest"} & set(command[1:3]), command)
        record = json.loads((work / "build.json").read_text(encoding="utf-8"))
        self.assertEqual(record["image"], {"name": WOLF_NAME, "id": "sha256:" + "cd" * 32})
        self.assertEqual((record["release"], record["train"], record["base"]["pinned"], record["engine"]["name"]), (WOLF_TAG, "wolf", True, "podman"))
        self.assertEqual([p["signer"] for p in record["packages"]], [key("T")["key_id"]] * 2)
        self.assertIn("own store", out)
        self.assertIn("Nothing was pushed", out)

    def test_docker_builds_without_the_podman_option_and_no_cache_is_passed_on(self):
        calls, _, _ = self.run_build("docker", "--no-cache")
        build = next(c for c, _ in calls if c[1] == "build")
        self.assertEqual(build[:3], ["docker", "build", "--no-cache"])
        self.assertNotIn("--format", build)

    def test_a_base_without_a_digest_is_built_by_name_and_labelled_unpinned(self):
        calls, work, _ = self.run_build("podman", digest="<no value>")
        build = next(c for c, _ in calls if c[1] == "build")
        self.assertIn("BASE_IMAGE=docker.io/library/ubuntu:24.04", build)
        self.assertIn("io.github.kingdonb.strata.base=unpinned", build)
        self.assertFalse(json.loads((work / "build.json").read_text(encoding="utf-8"))["base"]["pinned"])

    def test_a_failed_build_stops_with_one_line_and_writes_no_record(self):
        rel, source = self.release_folder()
        work = self.tmp / "work"

        def stand_in(command, env, *, capture=False):
            return subprocess.CompletedProcess(command, 1 if command[1] == "build" else 0, stdout="x@sha256:" + "ab" * 32 + "\n", stderr="")

        with mock.patch.object(fi, "release_of", lambda tag: rel), mock.patch.object(fi, "_engine", stand_in), mock.patch.object(fi.shutil, "which", lambda name: "/usr/bin/" + name), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as stop:
            fi.main(["build", "--release-tag", rel.tag, "--work", str(work), "--source", str(source), "--engine", "podman"])
        self.assertIn("build failed", str(stop.exception))
        self.assertFalse((work / "build.json").exists())

    def test_plan_and_ctx_only_run_where_no_container_engine_is_installed(self):
        rel, source = self.release_folder()
        text = self.plan(rel, source)
        self.assertIn("engine       podman if present, else docker\n", text)
        self.assertIn(f"build        <engine> build [--format docker] -f <work>/ctx/Dockerfile -t {WOLF_NAME} ", text)
        self.assertTrue(text.endswith("nothing was downloaded, built or pushed\n"), text[-200:])
        self.assertIn("build        docker build -f <work>/ctx/Dockerfile ", self.plan(rel, source, "--engine", "docker"))
        self.assertIn("build        podman build --format docker -f <work>/ctx/Dockerfile ", self.plan(rel, source, "--engine", "podman"))
        for number, (more, first) in enumerate((((), "podman"), (("--engine", "docker"), "docker"), (("--engine", "podman"), "podman"))):
            code, out, err = self.build(rel, source, self.tmp / f"work-{number}", *more)      # shutil.which finds nothing in there
            self.assertEqual(code, 0, err)
            self.assertIn("no container engine was called", out)
            self.assertIn(f"  {first} pull docker.io/library/ubuntu:24.04\n", out)
            self.assertIn(f"  {first} build ", out)

    def test_without_a_container_engine_a_build_stops_before_anything_is_fetched(self):
        rel, source = self.release_folder()
        work = self.tmp / "work"
        with mock.patch.object(fi, "release_of", lambda tag: rel), mock.patch.object(fi.shutil, "which", lambda name: None), \
                contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as stop:
            fi.main(["build", "--release-tag", rel.tag, "--work", str(work), "--source", str(source)])
        self.assertIn("neither podman nor docker", str(stop.exception))
        self.assertFalse(work.exists())


class ControlIdentity(BuildCase):
    """The Terminal that goes into an image is the release's own Control package: read from the archive, before the context is made."""

    def problems(self, rel: fi.Release, tree: Path, *, version: str = CONTROL) -> list[str]:
        out = self.tmp / f"packed-{len(list(self.tmp.iterdir()))}"
        entry = feed_tool.pack_control(tree, out, version=version, platform="linux-x86_64")
        pkg = feedmod.ControlPackage(version=entry["version"], platform="linux-x86_64", url=entry["url"], format=entry["format"], size=entry["size"],
                                     sha256=entry["sha256"], installed_bytes=entry["installed_bytes"])
        problems, _ = fi.control_problems(next(out.glob("*.tar.gz")), rel, pkg)
        for line in problems:
            self.assertNotIn("\n", line)
        return problems

    def test_a_terminal_baked_and_staged_for_the_train_passes(self):
        for kind, rel in (("wolf", release()), ("mbp", release(train=False))):
            archive = next(packed_control(kind).glob("*.tar.gz"))
            entry = json.loads(next(packed_control(kind).glob("*.entry.json")).read_text(encoding="utf-8"))
            pkg = feedmod.ControlPackage(version=entry["version"], platform="linux-x86_64", url=entry["url"], format=entry["format"], size=entry["size"],
                                         sha256=entry["sha256"], installed_bytes=entry["installed_bytes"])
            self.assertEqual(fi.control_problems(archive, rel, pkg), ([], "0123456789abcdef0123456789abcdef01234567"), kind)

    def test_a_terminal_of_the_other_train_fails_on_every_point_that_differs(self):
        archive = next(packed_control("mbp").glob("*.tar.gz"))
        entry = json.loads(next(packed_control("mbp").glob("*.entry.json")).read_text(encoding="utf-8"))
        pkg = feedmod.ControlPackage(version=entry["version"], platform="linux-x86_64", url=entry["url"], format=entry["format"], size=entry["size"],
                                     sha256=entry["sha256"], installed_bytes=entry["installed_bytes"])
        problems, _ = fi.control_problems(archive, release(), pkg)            # an mbp.rtx Terminal offered as the wolf release's
        text = " | ".join(problems)
        for words in ("does not read its updates from https://github.com/kingdonb/Strata/releases/download/wolf/strata-feed.json", "does not follow the wolf feed channel",
                      "carries no train policy"):
            self.assertIn(words, text)

    def test_the_hand_made_tree_of_each_train_passes(self):
        for rel in (release(), release(train=False)):
            self.assertEqual(self.problems(rel, control_tree(self.tmp / f"tree-{rel.train}", rel)), [])

    def test_each_difference_has_a_line_of_its_own(self):
        wolf, mbp = release(), release(train=False)
        cases = (("the other train's key added", wolf, dict(keys=("U", "T", "B")), "trusts the keys"),
                 ("the other train's key in place of its own", wolf, dict(keys=("U", "B")), "trusts the keys"),
                 ("upstream's key alone: an unbaked Terminal", wolf, dict(keys=("U",)), "trusts the keys"),
                 ("no policy on a train", wolf, dict(policy=False), "carries no train policy"),
                 ("a policy on mbp.rtx", mbp, dict(policy=True), "carries a train's policy file"),
                 ("upstream's feed address", wolf, dict(feed="https://github.com/Niko1221/Strata/releases/latest/download/strata-feed.json"), "does not read its updates from"),
                 ("the other train's feed address", mbp, dict(feed=wolf.default_feed), "does not read its updates from"),
                 ("another product version", wolf, dict(product="0.2.46"), "is not a Terminal of Strata"),
                 ("another channel", wolf, dict(channel="stable"), "does not follow the wolf feed channel"),
                 ("another Control version than the feed names", wolf, dict(version="0.0.1"), f"the signed feed names {CONTROL}"),
                 ("no interpreter", wolf, dict(leave_out=("python/bin/python3",)), "has no python/bin/python3"),
                 ("no launcher", wolf, dict(leave_out=("bin/strata",)), "has no bin/strata"))
        for number, (name, rel, change, words) in enumerate(cases):
            version = change.pop("version", CONTROL)
            problems = self.problems(rel, control_tree(self.tmp / f"tree-{number}", rel, version=version, **change))
            self.assertEqual(len(problems), 1, f"{name}: {problems}")
            self.assertIn(words, problems[0], name)

    def test_an_archive_with_everything_one_folder_down_is_refused(self):
        rel = release()
        control_tree(self.tmp / "outer" / "strata-control", rel)
        problems = self.problems(rel, self.tmp / "outer")
        self.assertEqual(len(problems), 1, problems)
        self.assertIn("no strata.py at its top", problems[0])

    def test_a_build_stops_on_a_terminal_that_is_not_the_releases(self):
        rel = release()
        _, source = self.release_folder(control=control_tree(self.tmp / "tree", rel, keys=("U", "T", "B")))
        work = self.tmp / "work"
        text = self.stopped(rel, source, work)
        self.assertIn(f"is not the Terminal of {WOLF_TAG}", text)
        self.assertIn(key("B")["key_id"], text)
        self.assertFalse((work / "ctx" / "control").exists())
        self.assertFalse((work / "ctx" / "Dockerfile").exists())

    def test_a_feed_of_another_upstream_version_stops_at_the_control_before_an_engine_is_fetched(self):
        """The feed's sequence says the train and N, not the upstream version: the Control package does, and it is read first."""
        rel = release()
        _, source = self.release_folder(control=control_tree(self.tmp / "tree", rel, product="0.2.46"))
        work = self.tmp / "work"
        text = self.stopped(rel, source, work)
        self.assertIn(f"is not the Terminal of {WOLF_TAG}", text)
        self.assertIn(f"is not a Terminal of Strata {rel.upstream_version}", text)
        self.assertEqual(self.tree(work / "ctx"), [], "no engine package was fetched")

    def test_a_feed_whose_control_is_another_versions_stops_plan_and_stops_build_before_a_download(self):
        """A folder given as --source can hold the feed of the same train and N on another upstream version: the sequence ends the same. Its
        Control package carries that version's number, not this checkout's, so `plan` does not print it under this release's tag."""
        rel = release()
        self.assertEqual(CONTROL, fr.engine_source_version(REPO))
        self.assertRegex(CONTROL, r"^\d+(\.\d+)+$")
        _, source = self.release_folder(control=control_tree(self.tmp / "tree", rel, version="0.0.1", product="0.0.9"), control_version="0.0.1")
        out = io.StringIO()
        with mock.patch.object(fi, "release_of", lambda tag: rel), contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()), \
                self.assertRaises(SystemExit) as stop:
            fi.main(["plan", "--release-tag", rel.tag, "--source", str(source)])
        text = str(stop.exception)
        self.assertTrue(text.startswith("fork-image: "), text)
        self.assertNotIn("\n", text.strip())
        for words in ("names the Control package 0.0.1", f"carries Control {CONTROL}", "the feed of another upstream version", rel.tag):
            self.assertIn(words, text)
        self.assertEqual(out.getvalue(), "", "nothing was printed under the release's tag")
        work = self.tmp / "work"
        self.assertEqual(self.stopped(rel, source, work), text)
        self.assertEqual(self.tree(work / "control") + self.tree(work / "ctx"), [], "nothing was downloaded")
        # a checkout whose engine source names no version cannot compare: the plan is printed, and build's reading of the archive still decides
        with mock.patch.object(fr, "engine_source_version", lambda tree: None):
            self.assertIn(f"release      {rel.tag}", self.plan(rel, source))
            self.assertIn(f"is not the Terminal of {rel.tag}", self.stopped(rel, source, self.tmp / "work-2"))


# ---------------------------------------------------------------------------------------------- the workflow, read as data

IMAGE_WORKFLOW = REPO / ".github" / "workflows" / "fork-image.yml"


class Workflow(unittest.TestCase):
    """.github/workflows/fork-image.yml: it starts by hand, pushes only when asked and only the one name, and never replaces a published image."""

    @classmethod
    def setUpClass(cls):
        import yaml
        cls.text = IMAGE_WORKFLOW.read_text(encoding="utf-8")
        cls.data = yaml.safe_load(cls.text)
        cls.on = cls.data.get("on", cls.data.get(True))                               # YAML reads the bare word `on` as true
        cls.job = cls.data["jobs"]["image"]
        cls.steps = cls.job["steps"]

    def step(self, name: str) -> dict:
        return next(s for s in self.steps if s.get("name", "").startswith(name))

    def test_it_starts_by_hand_and_asks_for_a_tag_and_whether_to_push(self):
        self.assertEqual(list(self.on), ["workflow_dispatch"])
        inputs = self.on["workflow_dispatch"]["inputs"]
        self.assertEqual(sorted(inputs), ["push", "release_tag"])
        self.assertIs(inputs["release_tag"]["required"], True)
        self.assertEqual(inputs["push"]["type"], "boolean")
        self.assertIs(inputs["push"]["default"], False)
        self.assertEqual(list(self.data["jobs"]), ["image"])

    def test_what_the_run_may_do(self):
        self.assertEqual(self.data["permissions"], {"contents": "read"})
        self.assertEqual(self.job["permissions"], {"contents": "read", "packages": "write"})
        self.assertEqual(self.job["if"], "${{ github.repository_owner == 'kingdonb' }}")
        self.assertEqual(self.job["runs-on"], "ubuntu-24.04")
        self.assertEqual(self.job["timeout-minutes"], 120)
        self.assertEqual(self.data["concurrency"], {"group": "fork-image-${{ inputs.release_tag }}", "cancel-in-progress": False})
        self.assertEqual(re.findall(r"secrets\.\w+", self.text), ["secrets.GITHUB_TOKEN"])
        self.assertNotIn("pull_request", self.text)

    def test_the_one_action_is_pinned_to_a_commit(self):
        from tests.terminal import test_fork_wolf_release as wolf_release
        uses = [s["uses"] for s in self.steps if "uses" in s]
        commit, version = wolf_release.ACTIONS["actions/checkout"]
        self.assertEqual(uses, [f"actions/checkout@{commit}"])
        self.assertIn(f"uses: actions/checkout@{commit}  # {version}", self.text)
        self.assertEqual(self.steps[0]["with"], {"persist-credentials": False})

    def test_no_github_value_is_written_into_a_script(self):
        for step in self.steps:
            self.assertNotIn("${{", step.get("run", ""), step.get("name"))
        self.assertEqual(self.job["env"], {"TAG": "${{ inputs.release_tag }}"})
        for step in self.steps:                                          # the tag is always one quoted word
            for line in step.get("run", "").splitlines():
                for found in re.finditer(r"\$TAG\b|\$\{TAG\}", line):
                    self.assertEqual(line[:found.start()].count('"') % 2, 1, f"{step.get('name')}: {line.strip()}")

    def test_a_push_happens_only_when_asked_and_only_from_main_or_the_releases_tag(self):
        guarded = [s.get("name") for s in self.steps if s.get("if") == "${{ inputs.push }}"]
        self.assertEqual(guarded, ["Where this run may push", "Push"])
        for step in self.steps:
            run = step.get("run", "")
            if re.search(r"docker (?:push|login)\b", run):
                self.assertEqual(step.get("name"), "Push")
        where = self.step("Where this run may push")["run"]
        self.assertIn('refs/heads/main|"refs/tags/$TAG")', where)
        self.assertIn("exit 1", where)
        names = [s.get("name", s.get("uses", "")) for s in self.steps]
        self.assertLess(names.index("Where this run may push"), names.index("Build"))
        self.assertEqual(names[-2:], ["Push", "Summary"])                 # nothing is pushed before the image was started and checked
        self.assertLess(names.index("Start the image without a graphics card"), names.index("Push"))
        self.assertNotIn("continue-on-error", self.text)
        for step in self.steps[:-1]:
            if step.get("name") not in guarded:
                self.assertNotIn("if", step, step.get("name"))

    def test_a_published_name_is_never_replaced(self):
        push = self.step("Push")
        run = push["run"]
        self.assertLess(run.index("docker login ghcr.io"), run.index('docker manifest inspect "$NAME"'))
        self.assertLess(run.index('docker manifest inspect "$NAME"'), run.index('docker push "$NAME"'))
        self.assertEqual(run.count("docker push"), 1)
        self.assertIn("a published tag is never replaced", run)
        self.assertRegex(run, r'if docker manifest inspect "\$NAME"[^\n]*; then\n\s+echo "::error::[^\n]*\n\s+exit 1\n\s*fi\n')
        self.assertIn("--password-stdin", run)
        self.assertEqual(push["env"], {"GITHUB_TOKEN": "${{ secrets.GITHUB_TOKEN }}", "ACTOR": "${{ github.actor }}"})
        self.assertTrue(run.lstrip().startswith("set -eu"))
        self.assertNotIn("docker tag", self.text)
        self.assertNotIn("--force", self.text)

    # the steps themselves, run by the shell GitHub gives a step with no `shell:` (bash -e), with stand-ins for python3 and docker
    PYTHON_STAND_IN = ('#!/bin/sh\n[ "${PLAN_CODE:-0}" = 0 ] || { echo "fork-image: this is not the feed of the release" >&2; exit "$PLAN_CODE"; }\n'
                       f'case "$2" in name) echo {WOLF_NAME} ;; plan) echo "release      $4" ;; esac\n')
    DOCKER_STAND_IN = ('#!/bin/sh\necho "docker $*" >> "$CALLS"\ncase "$1" in\n  login) cat > /dev/null ;;\n'
                       '  manifest) if [ "${THERE:-no}" = yes ]; then echo "{}"; else printf "%s\\n" "$ANSWER" >&2; exit 1; fi ;;\n'
                       '  push) exit "${PUSH_CODE:-0}" ;;\n'
                       '  image) [ "${DIGEST_CODE:-0}" = 0 ] || exit "$DIGEST_CODE"; echo "ghcr.io/kingdonb/strata@sha256:0123" ;;\nesac\n')

    def run_step(self, name: str, box: Path, **env: str) -> tuple[int, str, list[str]]:
        """Run one step's script in `box`. Returns the exit code, what it printed, and the docker commands it gave."""
        if not (box / "bin").is_dir():
            (box / "bin").mkdir(parents=True)
            (box / "temp").mkdir()
            for stand_in, text in (("python3", self.PYTHON_STAND_IN), ("docker", self.DOCKER_STAND_IN)):
                (box / "bin" / stand_in).write_text(text, encoding="utf-8")
                (box / "bin" / stand_in).chmod(0o755)
        calls = box / "calls.txt"
        calls.write_text("", encoding="utf-8")
        r = subprocess.run([BASH, "-e", "-c", self.step(name)["run"]], capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL, cwd=str(box),
                           env={"PATH": f"{box / 'bin'}:/usr/bin:/bin", "TAG": WOLF_TAG, "RUNNER_TEMP": str(box / "temp"), "CALLS": str(calls),
                                "GITHUB_STEP_SUMMARY": str(box / "summary.md"), **env})
        return r.returncode, r.stdout + r.stderr, calls.read_text(encoding="utf-8").splitlines()

    def box(self) -> Path:
        temp = tempfile.TemporaryDirectory(prefix="strata-fork-image-step-")
        self.addCleanup(temp.cleanup)
        return Path(temp.name).resolve()

    def test_a_step_that_pipes_into_tee_asks_for_pipefail(self):
        piped = [s.get("name") for s in self.steps if "| tee" in s.get("run", "")]
        self.assertEqual(piped, ["Plan", "Push"])
        for name in piped:
            self.assertTrue(self.step(name)["run"].lstrip().startswith("set -euo pipefail\n"), name)
        self.assertNotIn("shell", self.job.get("defaults", {}).get("run", {}))      # so every other step is `bash -e`, as the case below runs them

    @unittest.skipUnless(BASH is not None and os.name == "posix", "the steps run in bash on a GitHub runner")
    def test_a_plan_that_fails_stops_the_run(self):
        box = self.box()
        code, out, _ = self.run_step("Plan", box, PLAN_CODE="1")
        self.assertNotEqual(code, 0, out)
        self.assertFalse((box / "summary.md").exists(), "a failed plan writes no plan into the summary")
        code, out, _ = self.run_step("Plan", box)
        self.assertEqual(code, 0, out)
        self.assertIn(f"### Plan for {WOLF_TAG}", (box / "summary.md").read_text(encoding="utf-8"))
        self.assertIn(f"release      {WOLF_TAG}", (box / "summary.md").read_text(encoding="utf-8"))

    @unittest.skipUnless(BASH is not None and os.name == "posix", "the steps run in bash on a GitHub runner")
    def test_only_the_registrys_not_there_lets_a_push_go_on(self):
        name = WOLF_NAME
        secret = {"GITHUB_TOKEN": "a-token-nobody-prints", "ACTOR": "somebody"}
        # the registry has the name: nothing is pushed
        box = self.box()
        code, out, calls = self.run_step("Push", box, THERE="yes", **secret)
        self.assertEqual(code, 1, out)
        self.assertIn("is already in the registry", out)
        self.assertEqual([c.split()[1] for c in calls], ["login", "manifest"])
        self.assertFalse((box / "temp" / "pushed.txt").exists())
        # the registry says the name is not there: its code MANIFEST_UNKNOWN, as docker 29 passes it on (measured against a stand-in registry
        # and against ghcr.io)
        for answer in ("manifest unknown", "manifest unknown: manifest unknown", "errors:\nMANIFEST_UNKNOWN: manifest unknown"):
            box = self.box()
            code, out, calls = self.run_step("Push", box, ANSWER=answer, **secret)
            self.assertEqual(code, 0, out)
            self.assertEqual(calls, ["docker login ghcr.io -u somebody --password-stdin", f"docker manifest inspect {name}", f"docker push {name}",
                                     "docker image inspect --format {{index .RepoDigests 0}} " + name])
            self.assertEqual((box / "temp" / "pushed.txt").read_text(encoding="utf-8"), name + "\n")
            self.assertEqual((box / "temp" / "digest.txt").read_text(encoding="utf-8"), "ghcr.io/kingdonb/strata@sha256:0123\n")
            self.assertNotIn(secret["GITHUB_TOKEN"], out + "\n".join(calls))
        # any other failure of the question says nothing about the name: nothing is pushed. "no such manifest" is one of them: docker 29 says it
        # for a 404 with NAME_UNKNOWN and also for a 401 that came with no challenge (both measured against a stand-in registry)
        for answer in ("received unexpected HTTP status: 500 Internal Server Error", "received unexpected HTTP status: 503 Service Unavailable",
                       "toomanyrequests: retry later", "denied: denied", 'Get "https://ghcr.io/v2/": net/http: request canceled (Client.Timeout exceeded)', "",
                       f"no such manifest: {name}", "name unknown: repository name not known to registry", "unauthorized: authentication required"):
            box = self.box()
            code, out, calls = self.run_step("Push", box, ANSWER=answer, **secret)
            self.assertEqual(code, 1, answer)
            self.assertIn("::error::The registry did not say", out, answer)
            self.assertEqual([c.split()[1] for c in calls], ["login", "manifest"], answer)
            self.assertFalse((box / "temp" / "pushed.txt").exists(), answer)

    @unittest.skipUnless(BASH is not None and os.name == "posix", "the steps run in bash on a GitHub runner")
    def test_the_summary_says_what_was_pushed(self):
        box = self.box()                                                  # the push fails: not pushed
        code, out, _ = self.run_step("Push", box, ANSWER="manifest unknown", PUSH_CODE="1", GITHUB_TOKEN="t", ACTOR="a")
        self.assertEqual(code, 1, out)
        self.assertFalse((box / "temp" / "pushed.txt").exists())
        self.assertEqual(self.run_step("Summary", box, PUSH="true")[0], 0)
        self.assertIn("- pushed: no (this run was asked to push and did not get that far)", (box / "summary.md").read_text(encoding="utf-8"))
        box = self.box()                                                  # the push goes through and its digest cannot be read: pushed, and the step is red
        code, out, _ = self.run_step("Push", box, ANSWER="manifest unknown", DIGEST_CODE="1", GITHUB_TOKEN="t", ACTOR="a")
        self.assertNotEqual(code, 0, out)
        self.assertEqual(self.run_step("Summary", box, PUSH="true")[0], 0)
        summary = (box / "summary.md").read_text(encoding="utf-8")
        self.assertIn("- pushed: yes", summary)
        self.assertIn("- digest: not read", summary)
        box = self.box()                                                  # all of it
        self.assertEqual(self.run_step("Push", box, ANSWER="manifest unknown", GITHUB_TOKEN="t", ACTOR="a")[0], 0)
        self.assertEqual(self.run_step("Summary", box, PUSH="true")[0], 0)
        summary = (box / "summary.md").read_text(encoding="utf-8")
        self.assertIn("- pushed: yes", summary)
        self.assertIn("- digest: `ghcr.io/kingdonb/strata@sha256:0123`", summary)
        box = self.box()                                                  # not asked to
        self.assertEqual(self.run_step("Summary", box, PUSH="false")[0], 0)
        self.assertIn("- pushed: no (not asked to)", (box / "summary.md").read_text(encoding="utf-8"))

    def test_the_name_comes_from_the_tool_and_is_never_latest(self):
        low = self.text.lower()
        for word in ("niko1221", ":latest", "latest-"):
            self.assertNotIn(word, low)
        self.assertEqual(re.findall(r"ghcr\.io/[a-z0-9_.-]+/[a-z0-9_.-]+", low), ["ghcr.io/kingdonb/strata"] * low.count("ghcr.io/"))
        for step in self.steps:
            run = step.get("run", "")
            if "$NAME" in run:
                self.assertIn('NAME=$(python3 tools/fork/fork_image.py name --release-tag "$TAG"', run, step.get("name"))
        self.assertIn('fork_image.py build --release-tag "$TAG" --work "$RUNNER_TEMP/fork-image" --engine docker', self.step("Build")["run"])
        self.assertIn('fork_image.py plan --release-tag "$TAG"', self.step("Plan")["run"])
        self.assertNotIn("setup-python", self.text)

    def test_the_image_is_started_without_a_card_before_anything_is_pushed(self):
        run = self.step("Start the image without a graphics card")["run"]
        for words in ('docker run --rm "$NAME" strata --version', 'docker run --rm -e ALLOW_ENGINE_UPDATE=1 "$NAME" strata update', '[ "$code" -eq 2 ]',
                      '"/opt/strata/no-feed|unset|unset|1|/opt/strata/components"',
                      'docker run --rm --network none "$NAME" /opt/strata/terminal/python/bin/python3 -I -B /opt/strata/fork-image/selfcheck.py',
                      'docker run --rm --network none "$NAME" /opt/strata/terminal/bin/strata update --check --no-control',
                      "never updates them: ALLOW_ENGINE_UPDATE has no effect", '[ "$count" -eq 1 ]', 'exit "$fail"'):
            self.assertIn(words, run)
        for name in ("ALLOW_ENGINE_UPDATE", "STRATA_UPDATE_FEED", "STRATA_UPDATE_TRUSTED_KEYS", "STRATA_REQUIRE_SIGNED_COMPONENTS", "STRATA_COMPONENTS_DIR"):
            self.assertIn(f"-e {name}=", run)
        self.assertNotIn("--gpus", self.text)
        # the line the workflow counts is the one the entrypoint prints, and the forced values are the closure's
        self.assertIn("never updates them: ALLOW_ENGINE_UPDATE has no effect", (IMAGE_FILES / "fork-entrypoint.sh").read_text(encoding="utf-8"))
        self.assertEqual((fi.KNOWN_SWITCHES["STRATA_UPDATE_FEED"], fi.KNOWN_SWITCHES["STRATA_REQUIRE_SIGNED_COMPONENTS"], fi.KNOWN_SWITCHES["STRATA_COMPONENTS_DIR"]),
                         (("forced", "/opt/strata/no-feed"), ("forced", "1"), ("forced", "/opt/strata/components")))

    @unittest.skipUnless(SH is not None and os.name == "posix", "the steps are POSIX sh")
    def test_every_script_parses_and_the_ref_guard_does_what_it_says(self):
        for step in self.steps:
            if "run" in step:
                r = subprocess.run([SH, "-n"], input=step["run"], capture_output=True, text=True, timeout=60)
                self.assertEqual(r.returncode, 0, f"{step.get('name')}: {r.stderr}")
        where = self.step("Where this run may push")["run"]
        for ref, code in (("refs/heads/main", 0), (f"refs/tags/{WOLF_TAG}", 0), ("refs/heads/fork-image/both-trains", 1), (f"refs/tags/v{VERSION}-wolf.2", 1),
                          ("refs/heads/main2", 1), ("refs/pull/1/merge", 1), ("", 1)):
            r = subprocess.run([SH, "-c", where], capture_output=True, text=True, timeout=60, env={"PATH": os.environ.get("PATH", ""), "GITHUB_REF": ref, "TAG": WOLF_TAG})
            self.assertEqual(r.returncode, code, f"{ref}: {r.stdout}{r.stderr}")

    def test_the_fork_check_runs_this_file(self):
        check = (IMAGE_WORKFLOW.parent / "fork-check.yml").read_text(encoding="utf-8")
        self.assertIn("terminal/tests/terminal/test_fork_image.py", check)


# ---------------------------------------------------------------------------------------------- the starter, read as data

START_WORKFLOW = REPO / ".github" / "workflows" / "fork-image-start.yml"


class Starter(unittest.TestCase):
    """.github/workflows/fork-image-start.yml: a published mbp.rtx release starts the image build from its own tag, and the run can do nothing else."""

    GH_STAND_IN = '#!/bin/sh\necho "gh $*" >> "$CALLS"\n[ "${GH_CODE:-0}" = 0 ] || { echo "HTTP 403: Resource not accessible by integration" >&2; exit "$GH_CODE"; }\n'
    #: tags of the mbp.rtx train, and tags that only look like one or are another train's
    GOOD = (MBP_TAG, "v0.2.49-mbp.rtx.1", "v0.2.36.1-mbp.rtx.12", "v1.0.0-mbp.rtx.999")
    BAD = (WOLF_TAG, f"v{VERSION}", "wolf", "v0.2.49-mbp.rtx.0", "v0.2.49-mbp.rtx.01", "v0.2.49-mbp.rtx.1000", "v0.2.49-mbp.rtx.", "v0.2.49-mbp.rtx.1-cuda13",
           "xv0.2.49-mbp.rtx.1", "0.2.49-mbp.rtx.1", "v0.2-mbp.rtx.1", "v00.2.49-mbp.rtx.1", "v0.2.49-mbp_rtx.1", "v0.2.49-mbpxrtx.1", "v0.2.49-wolf.1-mbp.rtx.1",
           'v0.2.49-mbp.rtx.1";echo${IFS}hi;"', "v0.2.49-mbp.rtx.1 -f inputs[push]=true", "$(id)-mbp.rtx.1", "")

    @classmethod
    def setUpClass(cls):
        import yaml
        cls.text = START_WORKFLOW.read_text(encoding="utf-8")
        cls.data = yaml.safe_load(cls.text)
        cls.on = cls.data.get("on", cls.data.get(True))                               # YAML reads the bare word `on` as true
        cls.job = cls.data["jobs"]["start"]
        cls.steps = cls.job["steps"]
        cls.check, cls.start = (s["run"] for s in cls.steps)

    def run_script(self, script: str, tag: str, **env: str) -> tuple[int, str, list[str], Path]:
        """Run one step's script as GitHub does (bash -e), with a stand-in for gh. Returns the exit code, what it printed, gh's calls and the summary file."""
        temp = tempfile.TemporaryDirectory(prefix="strata-fork-image-start-")
        self.addCleanup(temp.cleanup)
        box = Path(temp.name).resolve()
        (box / "bin").mkdir()
        (box / "bin" / "gh").write_text(self.GH_STAND_IN, encoding="utf-8")
        (box / "bin" / "gh").chmod(0o755)
        calls = box / "calls.txt"
        calls.write_text("", encoding="utf-8")
        r = subprocess.run([BASH, "-e", "-c", script], capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL, cwd=str(box),
                           env={"PATH": f"{box / 'bin'}:/usr/bin:/bin", "TAG": tag, "CALLS": str(calls), "GITHUB_STEP_SUMMARY": str(box / "summary.md"), **env})
        return r.returncode, r.stdout + r.stderr, calls.read_text(encoding="utf-8").splitlines(), box / "summary.md"

    def test_only_a_published_release_starts_it(self):
        self.assertEqual(self.on, {"release": {"types": ["released"]}})              # nothing else: not by hand, not a pull request, not a pre-release
        self.assertEqual(list(self.data["jobs"]), ["start"])
        wanted = ("github.repository_owner == 'kingdonb'", "!github.event.release.draft", "!github.event.release.prerelease",
                  "contains(github.event.release.tag_name, '-mbp.rtx.')")
        self.assertEqual(self.job["if"], "${{ " + " && ".join(wanted) + " }}")

    def test_all_the_run_may_do_is_start_a_workflow(self):
        self.assertEqual(self.data["permissions"], {})
        self.assertEqual(self.job["permissions"], {"actions": "write"})
        self.assertEqual(self.job["runs-on"], "ubuntu-24.04")
        self.assertEqual(self.job["timeout-minutes"], 5)
        self.assertEqual(re.findall(r"secrets\.\w+", self.text), ["secrets.GITHUB_TOKEN"])
        self.assertEqual([s for s in self.steps if "uses" in s], [])                  # no action, and no checkout: the run reads no file of the release
        self.assertEqual([s.get("env") for s in self.steps], [None, {"GH_TOKEN": "${{ secrets.GITHUB_TOKEN }}", "GH_REPO": "${{ github.repository }}"}])
        self.assertNotIn("continue-on-error", self.text)
        for step in self.steps:
            self.assertNotIn("if", step, step.get("name"))
        low = self.text.lower()
        for word in ("docker ", "ghcr.io", "packages:", "contents:", "git push", "niko1221"):
            self.assertNotIn(word, low)

    def test_no_github_value_is_written_into_a_script(self):
        self.assertEqual(self.job["env"], {"TAG": "${{ github.event.release.tag_name }}"})
        for step in self.steps:
            self.assertNotIn("${{", step["run"], step.get("name"))
            self.assertTrue(step["run"].startswith("set -eu\n"), step.get("name"))
            for line in step["run"].splitlines():                                     # the tag is always inside one quoted word
                for found in re.finditer(r"\$TAG\b|\$\{TAG\}", line):
                    self.assertEqual(line[:found.start()].count('"') % 2, 1, f"{step.get('name')}: {line.strip()}")

    def test_it_asks_the_builder_for_what_the_builder_takes(self):
        import yaml
        builder = yaml.safe_load(IMAGE_WORKFLOW.read_text(encoding="utf-8"))
        inputs = builder.get("on", builder.get(True))["workflow_dispatch"]["inputs"]
        self.assertEqual(sorted(re.findall(r"inputs\[(\w+)\]=", self.start)), sorted(inputs))
        self.assertEqual(inputs["push"]["type"], "boolean")
        self.assertIn('"repos/$GH_REPO/actions/workflows/fork-image.yml/dispatches"', self.start)
        self.assertEqual(self.start.count("gh api"), 1)
        self.assertEqual(self.text.count("gh "), self.text.count("gh api") + self.text.count("gh workflow run"))    # the other one is advice in an error line

    @unittest.skipUnless(BASH is not None and os.name == "posix", "the steps run in bash on a GitHub runner")
    def test_only_a_tag_of_the_mbp_rtx_train_gets_past_the_first_step(self):
        for tag in self.GOOD:
            self.assertIsNotNone(fi._MBP_TAG.fullmatch(tag), tag)
            code, out, calls, _ = self.run_script(self.check, tag)
            self.assertEqual((code, calls), (0, []), f"{tag}: {out}")
        for tag in self.BAD:
            self.assertIsNone(fi._MBP_TAG.fullmatch(tag), tag)
            code, out, calls, _ = self.run_script(self.check, tag)
            self.assertEqual((code, calls), (1, []), f"{tag}: {out}")
            self.assertIn("No image build was started.", out, tag)

    @unittest.skipUnless(BASH is not None and os.name == "posix", "the steps run in bash on a GitHub runner")
    def test_the_build_is_started_once_from_the_releases_tag_with_push_on(self):
        secret = {"GH_TOKEN": "a-token-nobody-prints", "GH_REPO": "kingdonb/Strata"}
        for tag in self.GOOD:
            code, out, calls, summary = self.run_script(self.start, tag, **secret)
            self.assertEqual(code, 0, out)
            self.assertEqual(calls, [f"gh api --method POST repos/kingdonb/Strata/actions/workflows/fork-image.yml/dispatches "
                                     f"-f ref={tag} -f inputs[release_tag]={tag} -f inputs[push]=true"])
            self.assertIn(f"- release: `{tag}`", summary.read_text(encoding="utf-8"))
            self.assertNotIn(secret["GH_TOKEN"], out + summary.read_text(encoding="utf-8"))
        # GitHub refuses: the run is red, names the command that starts the build by hand, and writes no summary that says it started
        code, out, calls, summary = self.run_script(self.start, MBP_TAG, GH_CODE="1", **secret)
        self.assertEqual(code, 1, out)
        self.assertEqual(len(calls), 1)
        self.assertIn(f'::error::GitHub did not start "Fork image" for {MBP_TAG}', out)
        self.assertIn(f'gh workflow run "Fork image" --ref {MBP_TAG} -f release_tag={MBP_TAG} -f push=true', out)
        self.assertFalse(summary.exists())
        self.assertNotIn(secret["GH_TOKEN"], out)

    @unittest.skipUnless(SH is not None and BASH is not None and os.name == "posix", "the steps are POSIX sh")
    def test_the_tag_it_starts_from_is_one_the_builder_pushes_from(self):
        for step in self.steps:
            r = subprocess.run([SH, "-n"], input=step["run"], capture_output=True, text=True, timeout=60)
            self.assertEqual(r.returncode, 0, f"{step.get('name')}: {r.stderr}")
        _, _, calls, _ = self.run_script(self.start, MBP_TAG, GH_TOKEN="t", GH_REPO="kingdonb/Strata")
        ref = re.search(r"-f ref=(\S+)", calls[0]).group(1)
        self.assertEqual(ref, MBP_TAG)                                                # GitHub makes refs/tags/<tag> of a tag's name
        import yaml
        builder = yaml.safe_load(IMAGE_WORKFLOW.read_text(encoding="utf-8"))
        where = next(s for s in builder["jobs"]["image"]["steps"] if s.get("name") == "Where this run may push")["run"]
        for github_ref, code in ((f"refs/tags/{ref}", 0), (f"refs/heads/{ref}", 1)):  # a branch of that name would be refused by the builder
            r = subprocess.run([SH, "-c", where], capture_output=True, text=True, timeout=60, env={"PATH": os.environ.get("PATH", ""), "GITHUB_REF": github_ref, "TAG": MBP_TAG})
            self.assertEqual(r.returncode, code, f"{github_ref}: {r.stdout}{r.stderr}")


if __name__ == "__main__":
    unittest.main()
