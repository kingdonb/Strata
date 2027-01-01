#!/usr/bin/env python3
"""Container images of a fork release (kingdonb/Strata). docs/FORK_IMAGE.md is the guide.

One image is one published release of one train, for NVIDIA cards on Linux x86_64 with CUDA 13:

    ghcr.io/kingdonb/strata:<release tag without the v>-cuda13      for example 0.2.47-wolf.1-cuda13, 0.2.47-mbp.rtx.1-cuda13

There is no other name and no "latest". The image holds what that release's signed feed names for this platform: the release's own
Control package (the Terminal, with the train's keys, address, channel and policy already in it) and one engine package for each model
shape the feed has a CUDA 13 build of, the one a Terminal of that train would take. Nothing in the image reads an update feed: to
upgrade, a newer image is started.

    python3 tools/fork/fork_image.py name  --release-tag TAG
    python3 tools/fork/fork_image.py plan  --release-tag TAG [--source DIR|URL] [--engine podman|docker] [--base IMAGE]
    python3 tools/fork/fork_image.py build --release-tag TAG --work DIR [--source DIR|URL] [--engine podman|docker] [--base IMAGE]
                                           [--no-cache] [--ctx-only]

  name    Print the image's name. No network.
  plan    Read the release's feed and its signature and print what an image of it would hold and how it would be built. No archive is
          downloaded and no container engine is looked for.
  build   Fetch and check everything the plan names into DIR, make the build context in DIR/ctx, pull the base image and build. With
          --ctx-only it stops when the context is ready, prints the container commands and runs none of them.

`build` writes its files into DIR and nowhere else: the feed as it was read (feed/), the Control archive (control/), the build context
(ctx/), the notes of the Terminal's network code (state/), the container engine's temporary files (tmp/, given to it as TMPDIR) and the
record of a finished build (build.json). DIR must not exist yet, be empty, or be a folder an earlier run made (it holds .fork-image-work).
The image itself goes where the container engine keeps its images, its own store, which is not in DIR: `podman image ls` shows it.

What is checked before anything is believed, in this order:

  the checkout   its key file holds upstream's key and no other (a checkout that was baked for a release is refused), and its version is
                 the release's upstream version;
  the feed       signed with the release's own train key (upstream's key signs packages, never a fork release), on that train's channel,
                 with that release's sequence; a train's feed also names nothing the train leaves out (the release audit's rules).
                 Its Control package carries the number a release of this checkout's version carries: the sequence does not say
                 which upstream version a feed is of, and a folder given as --source can hold another version's feed;
  the Terminal   (build) the release's own Control package for Linux x86_64, by size and SHA-256; it is of the release's upstream
                 version, trusts upstream's key and the train's and no other, reads the train's address and channel, and carries a
                 policy file exactly when the train has one. It is fetched first: it is small, and the feed's sequence does not say
                 which upstream version a feed is of;
  a package      (build) as `strata update` checks one: size and SHA-256 against the feed, the manifest the feed names, what it says
                 against the feed, its signature against upstream's key and the train's, every file's hash.
                 Then the image build runs tools/fork/image/selfcheck.py with the Terminal's own Python and code.

STRATA_UPDATE_TRUSTED_KEYS and the other STRATA_UPDATE_* switches of a Terminal are not read here: the keys are upstream's, pinned
below, and the one of the train the tag names. Nothing here pushes an image, and nothing reads a private key. Standard library plus this
tree's strata_control and tools/fork/fork_release.py.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True          # before the imports below: they would write __pycache__ folders into the checkout

import argparse  # noqa: E402
import atexit  # noqa: E402
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
for _extra in (ROOT / "terminal", ROOT / "tools" / "fork"):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

import fork_release as fr  # noqa: E402
import strata_cli  # noqa: E402
from strata_control import engine_component as ec, feed as feedmod, shape_engine, signing, transfer, updater  # noqa: E402

#: the one registry name and the one flavor: nothing else ever names an image
IMAGE = "ghcr.io/kingdonb/strata"
FLAVOR = "cuda13"
#: what the fork builds engines for, as the feed says it
PLATFORM, BACKEND, VARIANT = "linux-x86_64", "cuda", "cuda13"
#: upstream's feed key, the only one in terminal/strata_control/update_keys.json of an unbaked checkout. Upstream's engine packages carry
#: its signature, so every fork Terminal trusts it beside its own train's key.
UPSTREAM_KEY_ID = "5d1bc23abbeffd0d"
DEFAULT_BASE = "docker.io/library/ubuntu:24.04"
#: a rough size of the base image with the few system libraries the Dockerfile adds, for the disk estimate only
BASE_BYTES = 150 << 20
#: the mbp.rtx train's tags: v<upstream version>-mbp.rtx.<N>, N from 1, no leading zeros (fork_release._TAG reads the other trains' tags)
_MBP_TAG = re.compile(r"v((?:0|[1-9]\d*)\.(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)(?:\.(?:0|[1-9]\d*))?)-mbp\.rtx\.([1-9]\d{0,2})")
#: the Terminal's own update switches (every STRATA_UPDATE_* name): never read here, and said so when one is set
_UPDATE_SWITCH = re.compile(r"STRATA_UPDATE_[A-Za-z0-9_]*")

#: the image's own files (the Dockerfile, the two wrappers, the closure they source, the check the image's Terminal runs)
IMAGE_FILES = ROOT / "tools" / "fork" / "image"
FORK_SCRIPTS = ("closed-updates.sh", "fork-entrypoint.sh", "fork-strata.sh", "selfcheck.py")
#: upstream's files that go into the image as they are
DOCKER_FILES = ROOT / "tools" / "docker"
UPSTREAM_SCRIPTS = ("entrypoint.sh", "healthcheck.sh", "strata-wrapper.sh")
#: how upstream's Dockerfile names the modules of its package check (`package_engine.py --verify`, `binary_deps.py`): the image takes the same ones
_PACKAGING_MODULE = re.compile(r"terminal-src/tools/packaging/(\w+\.py)")
PACKAGING_NEEDED = ("package_engine.py", "binary_deps.py")

#: Every switch of the Terminal and of upstream's entrypoint.sh that touches updating, with what a fork image does about it. The image has no
#: update path, and the Terminal in it is the release's own Control package with its update code intact, so the closing is done in the environment
#: (tools/fork/image/closed-updates.sh, sourced by both wrappers):
#:   forced  set to the value given, whatever the container was started with
#:   unset   taken out of the environment
#:   left    not touched; the reason is given
#: terminal/tests/terminal/test_fork_image.py reads the names out of upstream's files and fails on one that has no ruling here, and on a forced
#: or unset one that closed-updates.sh does not handle. After a sync that brings a new switch: read what it does, rule on it here, and bring
#: closed-updates.sh and the Dockerfile's ENV line in step.
KNOWN_SWITCHES = {
    "ALLOW_ENGINE_UPDATE": ("unset", "upstream's entrypoint.sh would switch the automatic engine update on"),
    "STRATA_NO_AUTO_UPDATE": ("forced", "1"),
    "STRATA_UPDATE_FEED": ("forced", "/opt/strata/no-feed"),
    "STRATA_UPDATE_CHECK": ("forced", "0"),
    "STRATA_UPDATE_TRUSTED_KEYS": ("unset", "more keys to trust"),
    "STRATA_UPDATE_MIRROR": ("unset", "another place to read a feed and its files from"),
    "STRATA_UPDATE_SOURCE": ("unset", "which saved update source is used"),
    "STRATA_UPDATE_ALLOW_HTTP": ("unset", "a feed over plain http"),
    "STRATA_UPDATE_PULLED": ("unset", "a mark of setup's own source update; no STRATA_UPDATE_* name stays"),
    "STRATA_APP_UPDATE_PUBKEY": ("unset", "another key for the desktop app's installer"),
    "STRATA_NO_HANDOVER": ("forced", "1"),
    "STRATA_HANDOVER_IN_CHECKOUT": ("unset", "a test switch that allows a hand-over to another Control"),
    "STRATA_HANDOVER": ("left", "marks a process a newer Control was already started for; set, it only turns the hand-over off"),
    "STRATA_AFTER_CONTROL_UPDATE": ("left", "marks the run after a Control update; set, it only turns the hand-over off"),
    "STRATA_FEED_MODELS": ("forced", "0"),
    "STRATA_REQUIRE_SIGNED_COMPONENTS": ("forced", "1"),
    "STRATA_COMPONENTS_DIR": ("forced", "/opt/strata/components"),
    # upstream v0.2.48, terminal/setup.py: only the letters UPDATE make it look like an update switch. Set to 1, setup's download() brings a model
    # file that is already there to its pinned size and SHA-256 by asking the file's own address for the byte ranges that changed, in place of
    # the whole file. It reads no update feed, and an engine or Control package never passes through it: those have no pin in setup.py.
    # In 0.2.48 this needs STRATA_DELTA_LOCAL=1 as well: DELTA_MANIFESTS is empty.
    "STRATA_DELTA_UPDATE": ("left", "setup's opt-in for fetching only the changed parts of a pinned model file from the model's own address; "
                                    "no feed is read and no engine or Terminal file is fetched"),
}


def log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def stop(message: str):
    """End the run with one plain line."""
    raise SystemExit("fork-image: " + " ".join(str(message).split()))


# ---------------------------------------------------------------------------------------------- the tag, the train, the name

@dataclass(frozen=True)
class Release:
    """One release of one train, read from its tag and this tree's train data. `key` is the public key the train signs its feed with."""
    tag: str
    train: str
    upstream_version: str
    n: int
    channel: str
    repository: str
    key: dict
    key_id: str
    sequence_offset: int
    default_feed: str            # where a Terminal of this train reads its feed: what the release's Control package must name
    policy: bool                 # does a Terminal of this train carry a policy file?
    train_file: dict | None      # tools/fork/trains/<name>.json as fork_release.load_train returns it; None for mbp.rtx


def release_of(tag: str) -> Release:
    """The release a tag names. v<upstream version>-mbp.rtx.<N> is the mbp.rtx train's; v<upstream version>-<train>.<N> is a train's of
    tools/fork/trains. N is 1 or more: 0 is a rehearsal, which is never published. Anything else is refused."""
    found = _MBP_TAG.fullmatch(tag) if isinstance(tag, str) else None
    try:
        if found:
            key = fr.read_public_key(fr.FORK_KEY)
            return Release(tag=tag, train="mbp.rtx", upstream_version=found.group(1), n=int(found.group(2)), channel="stable", repository=fr.FORK,
                           key=key, key_id=key["key_id"], sequence_offset=0,
                           default_feed=f"https://github.com/{fr.FORK}/releases/latest/download/{fr.FEED_NAME}", policy=False, train_file=None)
        info = fr.parse_tag(tag)
        train = fr.load_train(info["train"])
        key = fr.train_public_key(train)
    except SystemExit as exc:
        stop(f"{exc} (a release tag reads v<upstream version>-mbp.rtx.<N> or v<upstream version>-<train>.<N>, N from 1)")
    return Release(tag=tag, train=train["train"], upstream_version=info["upstream_version"], n=info["n"], channel=train["channel"],
                   repository=train["release"]["repository"], key=key, key_id=key["key_id"], sequence_offset=train["sequence_offset"],
                   default_feed=f'{train["rolling_url"]}/{fr.FEED_NAME}', policy=True, train_file=train)


def image_name(release: Release) -> str:
    """The one name an image of this release has. A release has one image, so the name carries no "latest" and nothing else makes a name."""
    return f"{IMAGE}:{release.tag[1:]}-{FLAVOR}"


# ---------------------------------------------------------------------------------------------- the checkout this runs from

def tooling_revision() -> str:
    """The commit of this checkout, with -dirty when a tracked file differs; "unknown" without git. For the record only."""
    try:
        head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=30)
        if head.returncode != 0 or not re.fullmatch(r"[0-9a-f]{40,64}", head.stdout.strip()):
            return "unknown"
        dirty = subprocess.run(["git", "--no-optional-locks", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return head.stdout.strip() + ("-dirty" if dirty.returncode != 0 or dirty.stdout.strip() else "")


def check_tooling(release: Release) -> str:
    """Stop unless this checkout can stand in for the release: unbaked, and of the release's upstream version. Returns its revision.

    Unbaked: with an empty environment the key loader reads the checkout's key file alone, and that file holds upstream's key and no other.
    A bake adds a train's key (a rehearsal's throwaway key too) and rewrites addresses, the channel and the package data: the image's checks
    would then be made with a Terminal that is not the tree's. The same version: the package checks that run in the image build come from
    this checkout and run against the release's Terminal."""
    try:
        shipped = set(signing.load_trusted_keys(environ={}))
    except signing.SignatureError as exc:
        stop(f"this checkout's key file cannot be read: {exc}")
    if shipped != {UPSTREAM_KEY_ID}:
        stop(f"this checkout's terminal/strata_control/update_keys.json holds {', '.join(sorted(shipped)) or 'no key'}, not upstream's key "
             f"{UPSTREAM_KEY_ID} alone: it was baked for a release (or is not the fork's tree). Run this from a clean checkout")
    have = strata_cli.PRODUCT_VERSION
    if have != release.upstream_version:
        stop(f"this checkout is Strata {have} and {release.tag} is a release of {release.upstream_version}: run this from a commit of that "
             f"version that holds this tool (docs/FORK_IMAGE.md, Making an image, says which)")
    return tooling_revision()


def ignore_update_switches() -> None:
    """A Terminal's update switches in this process's environment are not for this tool: each one that is set is named once and taken out."""
    for name in sorted(k for k in os.environ if _UPDATE_SWITCH.fullmatch(k)):
        log(f"{name} is set and is ignored here: the keys, the address and the checks are the release's")
        del os.environ[name]


# ---------------------------------------------------------------------------------------------- the feed: whose it is, what it may name

def trusted_for(release: Release) -> dict[str, bytes]:
    """The keys a released Terminal of this train trusts, and so the only ones used here: upstream's and the train's own."""
    try:
        upstream = signing.load_trusted_keys(environ={}).get(UPSTREAM_KEY_ID)
        key_id, public = signing.parse_public(release.key)
    except signing.SignatureError as exc:
        stop(f"a public key cannot be read: {exc}")
    if upstream is None:
        stop(f"this checkout's key file does not hold upstream's key {UPSTREAM_KEY_ID}")
    if key_id == UPSTREAM_KEY_ID or key_id != release.key_id:
        stop(f"the {release.train} train's key is not a key of its own ({key_id})")
    return {UPSTREAM_KEY_ID: upstream, key_id: public}


def source_of(release: Release, source: str | None) -> str:
    """Where the release's feed and files are read: the folder or address given, or the release's own page of files. Never a rolling tag and
    never releases/latest: those move, and an image is of one release."""
    return source or f"https://github.com/{release.repository}/releases/download/{release.tag}"


def train_feed_problems(release: Release, document: dict) -> list[str]:
    """What a train's feed holds that the train leaves out, by the rules of the release audit (fork_release.audit): Control and shape engines
    and no other member, only the train's shapes, and none of its refused words in a package's address or name. Empty for a release of the
    mbp.rtx train, which has no such rules."""
    train = release.train_file
    if train is None:
        return []
    problems = []
    for member in sorted(k for k in document if k not in fr.FEED_HEADER and k not in ("control", "shape_engines")):
        problems.append(f"the feed has a member {member!r}: a {release.train} feed lists Control and shape engines only")
    shapes = train["feed"]["shapes"]
    for entry in fr._packages(document, "shape_engines"):
        if not isinstance(entry, dict) or entry.get("shape") not in shapes:
            problems.append(f"the feed lists an engine for the shape {entry.get('shape') if isinstance(entry, dict) else entry!r}: "
                            f"the {release.train} train carries {', '.join(shapes)}")
    for member in sorted(set(document) - fr.FEED_HEADER):
        for entry in fr._packages(document, member):
            if not isinstance(entry, dict):
                continue
            text = f"{entry.get('url') or ''} {entry.get('name') or ''}".lower()
            word = next((w for w in train["feed"]["refuse_in_names"] if w in text), None)
            if word:
                problems.append(f"a {member} entry names {word!r} ({entry.get('url') or entry.get('name')}): the {release.train} train leaves that out")
    return problems


def open_feed(release: Release, source: str, trusted: dict[str, bytes], *, log=log) -> feedmod.Feed:
    """The release's feed, read and checked: its signature against upstream's key and the train's and no other, its channel, its expiry;
    then that the train's own key signed it, that its sequence is this release's, and (a train) that it names only what the train allows."""
    try:
        feed = feedmod.fetch(source, trusted, channel=release.channel)
    except feedmod.FeedError as exc:
        stop(exc)
    if feed.key_id != release.key_id:
        whose = "upstream's key" if feed.key_id == UPSTREAM_KEY_ID else "another key"
        stop(f"the feed at {source} is signed with {feed.key_id} ({whose}); a release of the {release.train} train is signed with "
             f"{release.key_id}: this is not the feed of {release.tag}")
    want = release.sequence_offset + release.n
    if feed.sequence < 1000 or feed.sequence % 1000 != want:
        stop(f"the feed's sequence is {feed.sequence}; the one of {release.tag} ends in {want:03d} (upstream's sequence * 1000 + "
             f"{release.sequence_offset} + N): this is the feed of another release")
    try:
        document = json.loads(feed.raw.decode("utf-8-sig"))
    except (ValueError, UnicodeError):
        stop("the feed is not valid JSON")
    problems = train_feed_problems(release, document)
    if problems:
        stop(f"the feed is not one the {release.train} train allows: " + "; ".join(problems))
    for line in feed.skipped:
        log(line)
    return feed


# ---------------------------------------------------------------------------------------------- which packages go into the image

@dataclass(frozen=True)
class Row:
    """One line of the plan that is not a package to fetch: a package passed over (skip) or something to know (note)."""
    row: str                     # "skip" or "note"
    kind: str                    # "control", "engine" or "shape"
    shape: str = ""
    version: str = ""
    variant: str = ""
    reason: str = ""


@dataclass(frozen=True)
class Plan:
    control: feedmod.ControlPackage
    engine: feedmod.EnginePackage | None          # the main engine (strata-engine); None when the feed has none (a train's)
    shapes: tuple[feedmod.EnginePackage, ...]     # one package for each shape that has one for this platform, by shape name
    rows: tuple[Row, ...] = ()

    @property
    def packages(self) -> tuple[feedmod.EnginePackage, ...]:
        return ((self.engine,) if self.engine is not None else ()) + self.shapes


def address_of(feed: feedmod.Feed, ref: str) -> str:
    """Where the feed says one of its files is. A feed read from a folder may name only files inside that folder (transfer.resolve_ref), and
    the fork's published feeds name upstream's packages by their address: such a feed is read from the release's own page, not from a copy."""
    try:
        return feed.url(ref)
    except transfer.TransferError as exc:
        stop(f"{exc}. A folder given as --source must hold every file its feed names; leave --source out to read the release's own page")


def _newest(packages, withdrawn, component: str, shape: str, kind: str) -> tuple[feedmod.EnginePackage | None, list[Row]]:
    """The newest package of one component for this platform that the feed has not withdrawn, and a line for each one passed over. A Terminal
    takes the same one: the highest version wins before anything else (feed.select_engine), and a fork build of an engine upstream publishes
    too carries upstream's number with one more part (0.1.99.1 over 0.1.99)."""
    mine = [p for p in packages if p.platform == PLATFORM and p.backend == BACKEND and p.variant == VARIANT]
    rows, allowed = [], []
    for pkg in mine:
        why = feedmod.withdrawn_reason(withdrawn, version=pkg.version, component=component, shape=shape)
        if why:
            rows.append(Row("skip", kind, shape, pkg.version, pkg.variant, f"withdrawn in the signed feed ({why})"))
        else:
            allowed.append(pkg)
    if not allowed:
        return None, rows
    best = max(allowed, key=lambda p: feedmod.version_key(p.version))
    rows.extend(Row("skip", kind, shape, p.version, p.variant, f"older than {best.version}") for p in allowed if p is not best)
    return best, rows


def pick(feed: feedmod.Feed) -> Plan:
    """What an image of this feed holds: the Control package for Linux x86_64, the main engine when the feed has one, and for every model shape
    the feed lists its CUDA 13 package for Linux x86_64. The shapes are read from the feed, so an engine only the fork builds is taken like
    any other. A shape with no CUDA 13 package is left out; there is no falling back to CUDA 12."""
    controls = [c for c in feed.control if c.platform == PLATFORM]
    if len(controls) != 1:
        stop(f"the feed names {len(controls)} Control packages for {PLATFORM}; an image needs exactly one (the release's own Terminal)")
    rows: list[Row] = []
    engine, more = _newest(feed.engine, feed.withdrawn, ec.COMPONENT_ID, "", "engine")
    rows.extend(more)
    if engine is None:
        rows.append(Row("note", "engine", reason="this feed has no main engine for this platform" if feed.engine or more else "this train's feed has no main engine"))
    shapes = []
    for shape in sorted({p.shape for p in feed.shape_engines}):
        mine = [p for p in feed.shape_engines if p.shape == shape]
        pkg, more = _newest(mine, feed.withdrawn, shape_engine.component_id(shape), shape, "shape")
        rows.extend(more)
        if pkg is None:
            if any(p.platform == PLATFORM for p in mine):
                rows.append(Row("note", "shape", shape, reason=f"no {VARIANT} package for {PLATFORM} in this feed: left out of the image"))
            continue
        shapes.append(pkg)
        ahead = [p for p in mine if p.platform == PLATFORM and p.backend == BACKEND and p.variant != VARIANT
                 and feedmod.version_key(p.version) > feedmod.version_key(pkg.version)]
        for other in ahead:
            rows.append(Row("note", "shape", shape, other.version, other.variant, f"newer than the {VARIANT} package {pkg.version}, and not what this image is for"))
    return Plan(control=controls[0], engine=engine, shapes=tuple(shapes), rows=tuple(rows))


def check_feed_version(release: Release, feed: feedmod.Feed, plan: Plan) -> None:
    """Stop when the feed is of another upstream version than the release's. The feed's header names no product version, and its sequence does
    not say it either: only its last three digits are the train's. The Control package's number does. A release packs the Terminal of its own
    tree under the version of that tree's engine source (engine/CMakeLists.txt; the release workflows take it from package_terminal.py), and
    this checkout is of the release's upstream version (check_tooling), so the release's Control package carries this checkout's number.
    The release's own page cannot hold another release's feed; a folder or an address given as --source can, and `plan` would print it under
    this release's tag. `build` reads the Control archive as well (control_problems): that check stays, this one comes before any download."""
    want = fr.engine_source_version(ROOT)
    if want is None:
        return                                             # no number to compare with: `build` still reads the Control archive itself
    if plan.control.version != want:
        stop(f"the feed at {feed.source} names the Control package {plan.control.version}; a release of Strata {release.upstream_version} carries "
             f"Control {want}, this checkout's: this is the feed of another upstream version, not the feed of {release.tag}")


def engine_label(plan: Plan) -> str:
    """What the image says it holds, in one word without spaces (upstream's Dockerfile writes it into an ENV line unquoted):
    engine=0.1.97,cascade3=0.1.96.2,glimmer=0.1.99.1; no engine= part when there is no main engine."""
    return ",".join(f"{pkg.shape or 'engine'}={pkg.version}" for pkg in plan.packages)


_FETCH_ENGINES = None


def fetch_engines():
    """Upstream's tools/docker/fetch-engines.py as a module (its name has a dash): its fetch and its checks are used as they are."""
    global _FETCH_ENGINES
    if _FETCH_ENGINES is None:
        path = ROOT / "tools" / "docker" / "fetch-engines.py"
        spec = importlib.util.spec_from_file_location("strata_docker_fetch_engines", path)
        if spec is None or spec.loader is None:
            stop(f"{path} cannot be loaded")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _FETCH_ENGINES = module
    return _FETCH_ENGINES


def packaging_modules() -> list[str]:
    """The modules of upstream's package check, read from upstream's Dockerfile: the ones it copies beside the Terminal for `package_engine.py
    --verify` and `binary_deps.py`. Read, not listed here, so that a module a sync adds is taken too."""
    names = list(dict.fromkeys(_PACKAGING_MODULE.findall((DOCKER_FILES / "Dockerfile").read_text(encoding="utf-8"))))
    missing = [name for name in PACKAGING_NEEDED if name not in names]
    if missing:
        stop(f"tools/docker/Dockerfile no longer names {', '.join(missing)} among the modules of its package check: upstream moved it; "
             "update tools/fork/fork_image.py")
    return names


# ---------------------------------------------------------------------------------------------- plan: what would be fetched and built

def _gb(count: int) -> str:
    return f"{count / 1e9:.1f}"


def work_bytes(plan: Plan) -> int:
    """About what a build needs in --work: the Control archive twice (as downloaded, and in the context), every package unpacked, and the
    largest package's archive while it is unpacked."""
    return 2 * plan.control.size + sum(p.installed_bytes for p in plan.packages) + max((p.size for p in plan.packages), default=0)


def build_arguments(release: Release, plan: Plan, *, base: str, labels: dict[str, str]) -> list[str]:
    """The arguments of `<engine> build` after the engine's own options: the build arguments and the labels."""
    args = ["--build-arg", f"BASE_IMAGE={base}", "--build-arg", f"STRATA_VERSION={release.tag[1:]}", "--build-arg", f"ENGINE_LABEL={engine_label(plan)}"]
    for name, value in labels.items():
        args += ["--label", f"{name}={value}"]
    return args


def image_labels(release: Release, *, feed_sha256: str, control_sha256: str, revision: str, base: str, control_commit: str = "") -> dict[str, str]:
    labels = {"org.opencontainers.image.title": f"Strata (kingdonb fork, {release.train} train)",
              "org.opencontainers.image.source": f"https://github.com/{fr.FORK}",
              "org.opencontainers.image.version": release.tag[1:]}
    if control_commit:
        labels["org.opencontainers.image.revision"] = control_commit
    own = "io.github.kingdonb.strata."
    labels.update({own + "train": release.train, own + "release": release.tag, own + "feed-sha256": feed_sha256, own + "control-sha256": control_sha256,
                   own + "tooling-revision": revision, own + "base": base})
    return labels


def _quoted(args: list[str]) -> str:
    """One command line for a person to read or paste. A word in square brackets is a part only one of the two engines takes."""
    return " ".join(a if a.startswith("[") or re.fullmatch(r"[A-Za-z0-9_@%+=:,./<>-]+", a) else "'" + a.replace("'", "'\\''") + "'" for a in args)


def plan_lines(release: Release, feed: feedmod.Feed, plan: Plan, *, revision: str, engine: str | None, base: str) -> list[str]:
    """`plan`'s output. The lines that start with fetch, skip or note have nine columns with a tab between them: fetch|skip|note, the kind
    (control, engine, shape), the shape, the version, the variant, the bytes to download, the bytes unpacked, the SHA-256, and the address
    (fetch) or the reason (skip, note). A column with no value holds a dash."""
    feed_sha = hashlib.sha256(feed.raw).hexdigest()
    whose = f"the {release.train} train's key"
    out = [f"release      {release.tag}",
           f"train        {release.train}",
           f"tooling      {strata_cli.PRODUCT_VERSION} at {revision}   (release needs {release.upstream_version}: ok)",
           f"feed         {feed.source}",
           f"feed-sha256  {feed_sha}",
           f"signed-by    {feed.key_id} ({whose})",
           f"trusted      {' '.join(sorted(trusted_for(release)))}",
           f"channel      {feed.channel}",
           f"sequence     {feed.sequence}",
           f"image        {image_name(release)}",
           f"base         {base} (digest read at build)",
           f"engine       {engine or 'podman if present, else docker'}"]

    def row(*cols) -> str:
        return "\t".join("-" if c in ("", None) else str(c) for c in cols)

    control = plan.control
    out.append(row("fetch", "control", "", control.version, "", control.size, control.installed_bytes, control.sha256, address_of(feed, control.url)))
    for item in plan.rows:
        if item.kind == "engine":
            out.append(row(item.row, item.kind, item.shape, item.version, item.variant, "", "", "", item.reason))
    if plan.engine is not None:
        pkg = plan.engine
        out.append(row("fetch", "engine", "", pkg.version, pkg.variant, pkg.size, pkg.installed_bytes, pkg.sha256, address_of(feed, pkg.url)))
    for pkg in plan.shapes:
        out.append(row("fetch", "shape", pkg.shape, pkg.version, pkg.variant, pkg.size, pkg.installed_bytes, pkg.sha256, address_of(feed, pkg.url)))
    for item in plan.rows:
        if item.kind != "engine":
            out.append(row(item.row, item.kind, item.shape, item.version, item.variant, "", "", "", item.reason))
    download = control.size + sum(p.size for p in plan.packages)
    unpacked = sum(p.installed_bytes for p in plan.packages)
    out.append(f"total        {download} bytes to download, {unpacked + control.installed_bytes} bytes unpacked")
    store = 2 * (unpacked + control.installed_bytes) + BASE_BYTES
    out.append(f"disk         about {_gb(work_bytes(plan))} GB in --work and about {_gb(store)} GB in the container engine's store (estimate)")
    labels = image_labels(release, feed_sha256=feed_sha, control_sha256=control.sha256, revision=revision, base="<base@digest>",
                          control_commit="<COMMIT>")
    command = [engine or "<engine>", "build"] + (["--format", "docker"] if engine == "podman" else [] if engine else ["[--format docker]"])
    command += ["-f", "<work>/ctx/Dockerfile", "-t", image_name(release)] + build_arguments(release, plan, base="<base@digest>", labels=labels) + ["<work>/ctx"]
    out.append("build        " + _quoted(command))
    out.append("only build checks: the Control's identity, every file's hash, each package's signature and signer,")
    out.append("  min_driver and min_runtime, that upstream's addresses still answer, the base image's digest")
    out.append("nothing was downloaded, built or pushed")
    return out


def scratch_state() -> None:
    """Keep a refused connection's note out of the home folder: the Terminal's network code writes it under its state folder
    (strata_control/netpolicy.py, paths.state_base). `plan` gives it a temp folder that is removed when the run ends."""
    folder = tempfile.mkdtemp(prefix="fork-image-state-")
    atexit.register(shutil.rmtree, folder, ignore_errors=True)
    os.environ["XDG_STATE_HOME"] = folder


def cmd_plan(a) -> int:
    release = release_of(a.release_tag)
    ignore_update_switches()
    revision = check_tooling(release)
    scratch_state()
    feed = open_feed(release, source_of(release, a.source), trusted_for(release))
    plan = pick(feed)
    check_feed_version(release, feed, plan)
    print("\n".join(plan_lines(release, feed, plan, revision=revision, engine=a.engine, base=a.base)))
    return 0

# ---------------------------------------------------------------------------------------------- build: the folder it works in

#: the one file that marks a folder as this tool's: one line, the release tag of the last run in it
MARKER = ".fork-image-work"
#: what a name that becomes a path here may look like (a shape, a package folder, an archive's file name): no slash, no leading dot
_PLAIN_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.+-]*")


def _remove(path: Path) -> None:
    if path.is_symlink() or not path.is_dir():
        path.unlink(missing_ok=True)
    else:
        shutil.rmtree(path)


def open_work(work, release: Release) -> Path:
    """The folder a build works in, made ready for this release. It must not exist yet, be empty, or be one this tool made (it carries the
    marker): nothing else is ever written into or deleted from. What an earlier run for another release left is removed; of the same release
    the downloaded Control archive and the unpacked packages stay (clean_components decides which), and the rest of the context is made again."""
    work = Path(work).expanduser().resolve()
    marker = work / MARKER
    if work.exists():
        if not work.is_dir():
            stop(f"--work {work} is not a folder")
        if any(work.iterdir()) and not (marker.is_file() and not marker.is_symlink()):
            stop(f"--work {work} is not empty and was not made by this tool (no {MARKER} in it): give a folder that is empty or does not exist yet")
    work.mkdir(parents=True, exist_ok=True)
    last = marker.read_text(encoding="utf-8", errors="replace").strip() if marker.is_file() else ""
    if last != release.tag:
        if last:
            log(f"{work} holds the work of {last}: removed")
        for name in ("ctx", "feed", "control"):
            _remove(work / name)
    marker.write_text(release.tag + "\n", encoding="utf-8")
    _remove(work / "build.json")                       # the record of a finished build: this run writes its own, at its end
    _remove(work / "tmp")
    ctx = work / "ctx"
    if ctx.is_symlink() or (ctx.exists() and not ctx.is_dir()):
        _remove(ctx)
    ctx.mkdir(exist_ok=True)
    for entry in ctx.iterdir():
        if entry.name != "components" or entry.is_symlink() or not entry.is_dir():
            _remove(entry)
    for name in ("feed", "control", "state", "tmp"):
        if (work / name).is_symlink():
            _remove(work / name)
        (work / name).mkdir(exist_ok=True)
    return work


def package_place(pkg: feedmod.EnginePackage) -> str:
    """Where a package's folder sits under the image's component folder: engine/<folder> or shapes/<shape>/engine/<folder>, as the Terminal
    lays them out (updater.folder_name names the folder)."""
    folder = updater.folder_name(pkg)
    for word in (folder, pkg.shape) if pkg.shape else (folder,):
        if not _PLAIN_NAME.fullmatch(word):
            stop(f"the feed names a package that cannot be a folder here ({word!r})")
    return f"shapes/{pkg.shape}/engine/{folder}" if pkg.shape else f"engine/{folder}"


def _component_id(pkg: feedmod.EnginePackage) -> str:
    return shape_engine.component_id(pkg.shape) if pkg.shape else ec.COMPONENT_ID


def exact_package_folder(folder: Path, pkg: feedmod.EnginePackage) -> bool:
    """Does a package folder of an earlier run hold exactly the regular files its manifest names, the manifest, and nothing else (no link, no
    other file, no folder that holds none of them)? The hash check that follows reads only the files the manifest names, so a file somebody
    put beside them would ride into the image unseen."""
    try:
        component = ec.read_manifest(folder, _component_id(pkg))
    except (ValueError, OSError):
        return False
    want = {rel for rel, _, _ in component.files} | {ec.MANIFEST}
    have = set()
    for base, folders, files in os.walk(folder):
        for name in folders:
            path = Path(base) / name
            inside = path.relative_to(folder).as_posix() + "/"
            if path.is_symlink() or not any(rel.startswith(inside) for rel in want):
                return False
        for name in files:
            path = Path(base) / name
            if path.is_symlink() or not path.is_file():
                return False
            have.add(path.relative_to(folder).as_posix())
    return have == want


def clean_components(components: Path, plan: Plan) -> None:
    """Take out of the context's component folder everything that is not a package of this plan: a package the plan does not name, a
    half-downloaded archive, any other file, and a planned package's folder that is not exactly what its manifest lists (it is fetched
    again)."""
    planned = {package_place(pkg): pkg for pkg in plan.packages}

    def sweep(folder: Path, rel: str) -> None:
        for entry in sorted(folder.iterdir()):
            place = f"{rel}{entry.name}"
            real_folder = entry.is_dir() and not entry.is_symlink()
            if place in planned:
                if not (real_folder and exact_package_folder(entry, planned[place])):
                    log(f"  {place}: not exactly what its manifest lists; removed, it is fetched again")
                    _remove(entry)
            elif real_folder and any(p.startswith(place + "/") for p in planned):
                sweep(entry, place + "/")
            else:
                log(f"  {place}: not part of this release's image; removed")
                _remove(entry)

    if components.is_symlink() or (components.exists() and not components.is_dir()):
        _remove(components)
    components.mkdir(parents=True, exist_ok=True)
    sweep(components, "")


# ---------------------------------------------------------------------------------------------- build: the packages and the Terminal

def fetch_packages(feed: feedmod.Feed, plan: Plan, components: Path, trusted: dict[str, bytes]) -> list[dict]:
    """Fetch every engine package of the plan into the context, laid out as in the image, with upstream's own fetch (`fetch_one` of
    tools/docker/fetch-engines.py: size, SHA-256, the manifest's hash, what the manifest says against the feed, the package signature against
    the release's keys with signed packages required, every file's hash). Then the two fields `strata update` compares and that fetch does
    not (min_driver, min_runtime), and who signed it. A package that fails leaves no folder behind; a folder an earlier run left that fails
    is fetched once more before the run stops. Returns one record for each package."""
    fe = fetch_engines()
    records = []
    try:
        for pkg in plan.packages:
            place = package_place(pkg)
            subdir, name = place.rsplit("/", 1)
            what = f"the {pkg.shape} engine {pkg.version}" if pkg.shape else f"the main engine {pkg.version}"
            log(f"{what} ({pkg.variant})")
            for kept in ((True, False) if (components / place).is_dir() else (False,)):
                try:
                    folder = fe.fetch_one(feed, pkg, components, trusted, subdir=subdir)
                    component = ec.read_manifest(folder, _component_id(pkg))
                    break
                except (SystemExit, ValueError, OSError) as exc:     # OSError: upstream's fetch hashes the manifest before it asks whether there is one
                    _remove(components / place)
                    if not kept:
                        stop(f"{what}: {str(exc).removeprefix('fetch-engines: ')}")
                    log(f"  {name}: the folder an earlier run left fails its check ({str(exc).removeprefix('fetch-engines: ')}); removed, it is fetched again")
            different = [word for word, a, b in (("min_driver", component.min_driver, pkg.min_driver), ("min_runtime", component.min_runtime, pkg.min_runtime))
                         if a != b]
            signer = (component.signature or {}).get("key_id")
            if different or signer not in trusted:
                _remove(components / place)
                if different:
                    stop(f"{what}: the package says something different from the signed feed ({', '.join(different)})")
                stop(f"{what}: signed with {signer}, which is not a key of this release")
            records.append({"kind": "shape" if pkg.shape else "engine", "shape": pkg.shape, "folder": place, "version": pkg.version, "signer": signer,
                            "sha256": pkg.sha256, "build_id": pkg.build_id})
    finally:
        shutil.rmtree(components / ".partial", ignore_errors=True)
    return records


#: the files of a Control archive that say whose Terminal it is
_CONTROL_FILES = {"version": "VERSION", "revision": "COMMIT", "keys": "strata_control/update_keys.json", "update_cmd": "strata_cli/update_cmd.py",
                  "cli": "strata_cli/__init__.py", "updater": "strata_control/updater.py", "policy": "strata_control/train_policy.json"}
#: what the image's Dockerfile and upstream's wrapper start: without them the archive is not a Terminal for Linux
_CONTROL_NEEDS = ("strata.py", "bin/strata", "python/bin/python3", "VERSION")


def control_problems(archive: Path, release: Release, pkg: feedmod.ControlPackage) -> tuple[list[str], str]:
    """Is this archive the Terminal of this release? Read from the archive's bytes, nothing is unpacked and nothing in it runs: the files a
    start needs, its version, the keys it trusts (upstream's and this train's, no other), the address and the channel it reads its feed
    from, its product version, and a policy file exactly when the train has one. Returns the problems, one line each, and the commit the
    archive names ("" when it names none)."""
    name = archive.name
    if pkg.format != "tar.gz":
        return [f"{name} is a {pkg.format} archive: the image's Dockerfile unpacks a tar.gz"], ""
    try:
        inside, members = fr._archive_files(archive, tuple(_CONTROL_FILES.values()))
    except Exception as exc:                              # noqa: BLE001 - whatever is wrong with the archive is one line
        return [f"{name} cannot be read as a Control archive ({type(exc).__name__}: {exc})"], ""

    def text(which: str) -> str:
        return (inside.get(_CONTROL_FILES[which]) or b"").decode("utf-8-sig", errors="replace")

    problems = []
    try:
        import tarfile
        with tarfile.open(archive) as tar:
            at_top = any(member.name in ("strata.py", "./strata.py") for member in tar)
    except (OSError, EOFError, tarfile.TarError) as exc:
        return [f"{name} cannot be read ({type(exc).__name__})"], ""
    if not at_top:
        problems.append(f"{name} has no strata.py at its top: the image unpacks it straight into the Terminal's folder")
    missing = [rel for rel in _CONTROL_NEEDS if rel not in members]
    if missing:
        problems.append(f"{name} has no {', '.join(missing)}: it is not a Terminal for {PLATFORM}")
    if text("version").strip() != pkg.version:
        problems.append(f"{name} says it is Control {text('version').strip() or 'of no version'}; the signed feed names {pkg.version}")
    try:
        ids = {entry["key_id"] for entry in json.loads(text("keys") or "{}")["keys"]}
    except (ValueError, KeyError, TypeError):
        ids = set()
    want = {UPSTREAM_KEY_ID, release.key_id}
    if ids != want:
        problems.append(f"{name} trusts the keys {', '.join(sorted(ids)) or 'none'}: a Terminal of the {release.train} train trusts upstream's "
                        f"({UPSTREAM_KEY_ID}) and {release.key_id}, no other")
    if f'DEFAULT_FEED = "{release.default_feed}"' not in text("update_cmd"):
        problems.append(f"{name} does not read its updates from {release.default_feed}")
    if f'PRODUCT_VERSION = "{release.upstream_version}"' not in text("cli"):
        problems.append(f"{name} is not a Terminal of Strata {release.upstream_version}")
    if text("updater").count(f'channel: str = "{release.channel}"') != 1 or len(re.findall(r'channel: str = "', text("updater"))) != 1:
        problems.append(f"{name} does not follow the {release.channel} feed channel")
    has_policy = _CONTROL_FILES["policy"] in members
    if release.policy and not has_policy:
        problems.append(f"{name} carries no train policy: a Terminal of the {release.train} train carries one")
    if has_policy and not release.policy:
        problems.append(f"{name} carries a train's policy file: a Terminal of the {release.train} train has none")
    commit = text("revision").strip()
    return problems, commit if re.fullmatch(r"[0-9a-f]{40,64}", commit) else ""


def fetch_control(feed: feedmod.Feed, release: Release, pkg: feedmod.ControlPackage, folder: Path) -> tuple[Path, str]:
    """The release's own Control package: downloaded into `folder` (size and SHA-256 against the signed feed), hashed once more, and read
    for whose Terminal it is. Returns the archive and the commit it names."""
    name = pkg.url.rsplit("/", 1)[-1]
    if not _PLAIN_NAME.fullmatch(name):
        stop(f"the feed names a Control package that cannot be a file here ({name!r})")
    for entry in folder.iterdir():
        if not (entry.name == name or entry.name.startswith(name + ".")) or entry.is_symlink() or entry.is_dir():
            _remove(entry)
    archive = folder / name
    log(f"the Control package {pkg.version} ({pkg.size / (1 << 20):.0f} MiB)")
    try:
        transfer.download(feed.url(pkg.url), archive, size=pkg.size, sha256=pkg.sha256, what=f"the Control package {pkg.version}")
    except transfer.TransferError as exc:
        stop(f"the Control package: {exc}")
    if archive.is_symlink() or archive.stat().st_size != pkg.size or transfer.sha256_file(archive) != pkg.sha256:
        _remove(archive)
        stop("the Control package on disk is not the one the signed feed names")
    problems, commit = control_problems(archive, release, pkg)
    if problems:
        stop(f"the Control package is not the Terminal of {release.tag}: " + "; ".join(problems))
    log(f"  {name}: size and SHA-256 match the signed feed; it is the Terminal of the {release.train} train" + (f" (commit {commit[:12]})" if commit else ""))
    return archive, commit


# ---------------------------------------------------------------------------------------------- build: the context

def other_fork_keys(release: Release) -> list[str]:
    """Every key of the fork this checkout knows that is not this release's: the image's Terminal must trust none of them."""
    ids = set()
    try:
        ids.add(fr.read_public_key(fr.FORK_KEY)["key_id"])
        for name in fr.train_names():
            ids.add(fr.train_public_key(fr.load_train(name))["key_id"])
    except SystemExit as exc:
        stop(f"a key of the fork cannot be read: {exc}")
    return sorted(ids - {release.key_id, UPSTREAM_KEY_ID})


def _copy_text(src: Path, dst: Path, mode: int) -> None:
    """A script or a module into the context, with Unix line ends (a checkout on Windows may hold CRLF, which a shell in the image refuses)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(src.read_bytes().replace(b"\r\n", b"\n"))
    dst.chmod(mode)


def write_context(ctx: Path, release: Release, feed: feedmod.Feed, plan: Plan, control: Path, records: list[dict]) -> dict:
    """Everything of the build context that is not a package: the Dockerfile, the Control archive with its hash, upstream's three scripts, the
    fork's four, the modules of upstream's package check, and the two files that tell the image what it is. Returns image.json's content."""
    _copy_text(IMAGE_FILES / "Dockerfile", ctx / "Dockerfile", 0o644)
    (ctx / "control").mkdir()
    shutil.copyfile(control, ctx / "control" / "control.tar.gz")
    (ctx / "control" / "SHA256SUMS").write_text(f"{plan.control.sha256}  control.tar.gz\n", encoding="utf-8")
    for name in UPSTREAM_SCRIPTS:
        _copy_text(DOCKER_FILES / name, ctx / "docker" / name, 0o755)
    for name in FORK_SCRIPTS:
        _copy_text(IMAGE_FILES / name, ctx / "fork" / name, 0o755 if name.startswith("fork-") else 0o644)
    for name in packaging_modules():
        _copy_text(ROOT / "tools" / "packaging" / name, ctx / "packaging" / name, 0o644)
    shutil.copytree(ROOT / "tools" / "packaging" / "notices", ctx / "packaging" / "notices")
    (ctx / "fork" / "release.txt").write_text(f"{release.tag}\n{release.train}\n", encoding="utf-8")
    image = {"release": release.tag, "train": release.train, "channel": release.channel, "default_feed": release.default_feed,
             "product_version": release.upstream_version, "control_version": plan.control.version, "policy": release.policy,
             "trusted": sorted(trusted_for(release)), "not_trusted": other_fork_keys(release),
             "packages": [{k: r[k] for k in ("kind", "shape", "folder", "version", "signer")} for r in records],
             "feed_sha256": hashlib.sha256(feed.raw).hexdigest(), "control_sha256": plan.control.sha256}
    (ctx / "fork" / "image.json").write_text(json.dumps(image, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return image


# ---------------------------------------------------------------------------------------------- build: the container engine

def find_engine(asked: str | None, *, needed: bool) -> str:
    """The container engine: the one asked for, else podman when it is on the PATH, else docker. `needed` False (--ctx-only): only its name is
    wanted, for the commands that are printed."""
    if asked:
        if needed and shutil.which(asked) is None:
            stop(f"{asked} is not on the PATH")
        return asked
    for name in ("podman", "docker"):
        if shutil.which(name):
            return name
    if needed:
        stop("neither podman nor docker is on the PATH: install one, or use --ctx-only to make the build context only")
    return "podman"


def build_command(engine: str, release: Release, plan: Plan, ctx: Path, *, base: str, labels: dict[str, str], no_cache: bool) -> list[str]:
    """The one build command. podman writes OCI images unless told otherwise, and an OCI image has no HEALTHCHECK: --format docker keeps it."""
    command = [engine, "build"] + (["--format", "docker"] if engine == "podman" else []) + (["--no-cache"] if no_cache else [])
    return command + ["-f", str(ctx / "Dockerfile"), "-t", image_name(release)] + build_arguments(release, plan, base=base, labels=labels) + [str(ctx)]


def _engine(command: list[str], env: dict, *, capture: bool = False) -> subprocess.CompletedProcess:
    log("+ " + _quoted(command))
    try:
        return subprocess.run(command, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE if capture else sys.stderr,
                              stderr=subprocess.PIPE if capture else None, text=True, encoding="utf-8", errors="replace")
    except OSError as exc:
        stop(f"{command[0]} could not be started ({type(exc).__name__}: {exc})")


def pin_base(engine: str, base: str, env: dict) -> tuple[str, bool]:
    """Pull the base image and name it by its digest, so that both stages of the Dockerfile and the image's label mean the same bytes.
    Returns (the name to build from, was a digest found)."""
    if _engine([engine, "pull", base], env).returncode != 0:
        stop(f"{engine} could not pull the base image {base}")
    if re.search(r"@sha256:[0-9a-f]{64}$", base):
        return base, True
    asked = _engine([engine, "image", "inspect", "--format", "{{index .RepoDigests 0}}", base], env, capture=True)
    found = asked.stdout.strip() if asked.returncode == 0 else ""
    if re.fullmatch(r"[^\s@]+@sha256:[0-9a-f]{64}", found):
        return found, True
    log(f"{engine} names no digest for {base}: the image is built from the name, and its label says the base is unpinned")
    return base, False


def cmd_build(a) -> int:
    release = release_of(a.release_tag)
    ignore_update_switches()
    revision = check_tooling(release)
    engine = find_engine(a.engine, needed=not a.ctx_only)
    work = open_work(a.work, release)
    # Everything this process and the container engine write beside the image itself stays in --work: the Terminal's network code keeps its
    # notes under the state folder, and podman and docker put the context and the layers they copy under TMPDIR. HOME is not changed: the
    # container engine keeps its own store there, and that is where the finished image goes.
    os.environ["XDG_STATE_HOME"] = str(work / "state")
    os.environ["TMPDIR"] = str(work / "tmp")
    trusted = trusted_for(release)
    feed = open_feed(release, source_of(release, a.source), trusted)
    (work / "feed" / feedmod.FEED_NAME).write_bytes(feed.raw)
    (work / "feed" / (feedmod.FEED_NAME + feedmod.SIGNATURE_SUFFIX)).write_bytes(feed.signature)
    plan = pick(feed)
    check_feed_version(release, feed, plan)
    feed_sha = hashlib.sha256(feed.raw).hexdigest()
    control = plan.control
    for item in (control, *plan.packages):                 # every address is one this source may name, before anything is fetched
        address_of(feed, item.url)
    needs = work_bytes(plan)
    free = shutil.disk_usage(work).free
    if free < needs:
        log(f"{work} has {_gb(free)} GB free and this release needs about {_gb(needs)} GB there: the run may stop for want of room")
    ctx = work / "ctx"
    log(f"release {release.tag} ({release.train} train), feed {feed_sha[:12]} signed with {feed.key_id}: {len(plan.packages)} engine packages and the Control package")
    clean_components(ctx / "components", plan)
    # The Control package first: it is small, and its version and keys say whose release this feed is. The feed's sequence alone does not
    # (only its last three digits are the train's). A feed whose Control number is another upstream version's has stopped above
    # (check_feed_version); one that only carries the right number stops here, before the large packages are fetched.
    archive, commit = fetch_control(feed, release, control, work / "control")
    records = fetch_packages(feed, plan, ctx / "components", trusted)
    write_context(ctx, release, feed, plan, archive, records)

    def labels(base: str) -> dict[str, str]:
        return image_labels(release, feed_sha256=feed_sha, control_sha256=control.sha256, revision=revision, base=base, control_commit=commit)

    name, env = image_name(release), dict(os.environ)
    if a.ctx_only:
        print(f"context      {ctx}")
        print(f"image        {name}")
        print("the context is ready and no container engine was called; these are the commands a build runs:")
        print("  " + _quoted([engine, "pull", a.base]))
        print("  " + _quoted([engine, "image", "inspect", "--format", "{{index .RepoDigests 0}}", a.base]) + "    # its answer is <base@digest> below")
        print("  " + _quoted(build_command(engine, release, plan, ctx, base="<base@digest>", labels=labels("<base@digest>"), no_cache=a.no_cache)))
        print("nothing was built or pushed")
        return 0
    version = _engine([engine, "--version"], env, capture=True)
    base, pinned = pin_base(engine, a.base, env)
    if _engine(build_command(engine, release, plan, ctx, base=base, labels=labels(base if pinned else "unpinned"), no_cache=a.no_cache), env).returncode != 0:
        stop(f"{engine} build failed; its own lines above say where. The context is kept in {ctx}")
    asked = _engine([engine, "image", "inspect", "--format", "{{.Id}}", name], env, capture=True)
    image_id = asked.stdout.strip() if asked.returncode == 0 else ""
    if not image_id:
        stop(f"{engine} built {name} and cannot show it")
    record = {"release": release.tag, "train": release.train, "feed_sha256": feed_sha, "feed_signed_by": feed.key_id, "feed_sequence": feed.sequence,
              "control": {"version": control.version, "sha256": control.sha256, "source_revision": commit}, "packages": records,
              "base": {"asked": a.base, "used": base, "pinned": pinned}, "engine": {"name": engine, "version": version.stdout.strip() if version.returncode == 0 else ""},
              "image": {"name": name, "id": image_id}, "tooling_revision": revision}
    (work / "build.json").write_text(json.dumps(record, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"image        {name}")
    print(f"image-id     {image_id}")
    print(f"record       {work / 'build.json'}")
    print(f"the image is in {engine}'s own store, not in {work}: `{engine} image ls` shows it. Nothing was pushed")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="fork_image.py", description=__doc__.split("\n\n")[0], allow_abbrev=False)
    sub = ap.add_subparsers(dest="command", required=True)
    name = sub.add_parser("name", allow_abbrev=False, help="print the image's name (no network)")
    plan = sub.add_parser("plan", allow_abbrev=False, help="read the release's feed and print what would be fetched and built; downloads no archive")
    build = sub.add_parser("build", allow_abbrev=False, help="fetch and check the release's packages into --work and build the image from them")
    for p in (name, plan, build):
        p.add_argument("--release-tag", required=True, metavar="TAG", help="a published release of a train, of the version this checkout has: vX-wolf.N or vX-mbp.rtx.N")
    for p in (plan, build):
        p.add_argument("--source", metavar="DIR|URL", help="a folder or address holding the release's strata-feed.json(.sig) and files (default: the release's own page of files). "
                                                              "A folder must hold every file its feed names: a feed that names a package by address cannot be read from one")
        p.add_argument("--engine", choices=("podman", "docker"), help="the container engine to build with (default: podman if present, else docker)")
        p.add_argument("--base", default=DEFAULT_BASE, metavar="IMAGE", help="the base image (default %(default)s)")
    build.add_argument("--work", required=True, metavar="DIR", help="the folder to work in: it does not exist yet, is empty, or is one an earlier run of this tool made")
    build.add_argument("--no-cache", action="store_true", help="build every layer again")
    build.add_argument("--ctx-only", action="store_true", help="make the build context in DIR/ctx, print the container commands and run none of them")
    a = ap.parse_args(argv)
    if a.command == "name":
        print(image_name(release_of(a.release_tag)))
        return 0
    return cmd_plan(a) if a.command == "plan" else cmd_build(a)


if __name__ == "__main__":
    sys.exit(main())
