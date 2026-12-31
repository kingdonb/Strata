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

WOLF_TAG, MBP_TAG = "v0.2.47-wolf.1", "v0.2.47-mbp.rtx.1"
SH = shutil.which("sh")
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
        (out / "VERSION").write_text("0.1.99\n", encoding="utf-8")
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
                    "control_version": "0.1.99", "policy": rel.policy, "trusted": sorted([key("U")["key_id"], key("T")["key_id"]]),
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
        # (the policy's self-test makes an empty install folder under the home's data folder; the image build gives it a home that is removed)
        self.assertEqual(sorted(p.relative_to(self.tmp).as_posix() for p in (self.tmp / "home").rglob("*") if not p.is_dir()), [], "the check wrote a file into the home folder")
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
            r = self.selfcheck("mbp", *self.image("mbp", [("glimmer", "0.1.99.1", "T")]))
        finally:
            write_keys(terminal, "U", "T")
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("a key of another train", r.stdout)
        self.assertIn(key("B")["key_id"], r.stdout)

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
                     ["components", "engine", "--components-dir", "X"], ["components", "engine", "--comp", "X"], ["models", "list", "--f=X"]):
            code, _, out, err = self.strata(*args)
            self.assertEqual(code, 2, args)
            self.assertEqual(out, "", args)
            self.assertEqual(len(err.strip().splitlines()), 1, err)
            self.assertIn("is not available in this image", err)

    def test_everything_else_reaches_the_terminal_with_the_closure(self):
        for args in (["--version"], ["launch", "--family", "glimmer"], ["components", "engine", "--output", "json"], ["models", "update"], ["components", "engines"],
                     ["launch", "--model", "IQ3_XXS", "--context", "256k", "--force"], ["monitor", "--once"], ["components", "remove", "0.1.99"], []):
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


if __name__ == "__main__":
    unittest.main()
