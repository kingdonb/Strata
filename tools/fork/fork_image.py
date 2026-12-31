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

  name    Print the image's name. No network.
  plan    Read the release's feed and its signature and print what an image of it would hold and how it would be built. No archive is
          downloaded and no container engine is looked for.

What is checked before anything is believed, in this order:

  the checkout   its key file holds upstream's key and no other (a checkout that was baked for a release is refused), and its version is
                 the release's upstream version;
  the feed       signed with the release's own train key (upstream's key signs packages, never a fork release), on that train's channel,
                 with that release's sequence; a train's feed also names nothing the train leaves out (the release audit's rules).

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
from strata_control import engine_component as ec, feed as feedmod, shape_engine, signing  # noqa: E402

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
             f"version (the release's own tag is one)")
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
    out.append(row("fetch", "control", "", control.version, "", control.size, control.installed_bytes, control.sha256, feed.url(control.url)))
    for item in plan.rows:
        if item.kind == "engine":
            out.append(row(item.row, item.kind, item.shape, item.version, item.variant, "", "", "", item.reason))
    if plan.engine is not None:
        pkg = plan.engine
        out.append(row("fetch", "engine", "", pkg.version, pkg.variant, pkg.size, pkg.installed_bytes, pkg.sha256, feed.url(pkg.url)))
    for pkg in plan.shapes:
        out.append(row("fetch", "shape", pkg.shape, pkg.version, pkg.variant, pkg.size, pkg.installed_bytes, pkg.sha256, feed.url(pkg.url)))
    for item in plan.rows:
        if item.kind != "engine":
            out.append(row(item.row, item.kind, item.shape, item.version, item.variant, "", "", "", item.reason))
    download = control.size + sum(p.size for p in plan.packages)
    unpacked = sum(p.installed_bytes for p in plan.packages)
    out.append(f"total        {download} bytes to download, {unpacked + control.installed_bytes} bytes unpacked")
    work = control.size + unpacked + max((p.size for p in plan.packages), default=0)
    store = 2 * (unpacked + control.installed_bytes) + BASE_BYTES
    out.append(f"disk         about {_gb(work)} GB in --work and about {_gb(store)} GB in the container engine's store (estimate)")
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
    print("\n".join(plan_lines(release, feed, pick(feed), revision=revision, engine=a.engine, base=a.base)))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="fork_image.py", description=__doc__.split("\n\n")[0], allow_abbrev=False)
    sub = ap.add_subparsers(dest="command", required=True)
    name = sub.add_parser("name", allow_abbrev=False, help="print the image's name (no network)")
    plan = sub.add_parser("plan", allow_abbrev=False, help="read the release's feed and print what would be fetched and built; downloads no archive")
    for p in (name, plan):
        p.add_argument("--release-tag", required=True, metavar="TAG", help="a published release of a train, for example v0.2.47-wolf.1 or v0.2.47-mbp.rtx.1")
    plan.add_argument("--source", metavar="DIR|URL", help="a folder or address holding the release's strata-feed.json(.sig) and files (default: the release's own page of files)")
    plan.add_argument("--engine", choices=("podman", "docker"), help="the container engine to build with (default: podman if present, else docker)")
    plan.add_argument("--base", default=DEFAULT_BASE, metavar="IMAGE", help="the base image (default %(default)s)")
    a = ap.parse_args(argv)
    if a.command == "name":
        print(image_name(release_of(a.release_tag)))
        return 0
    return cmd_plan(a)


if __name__ == "__main__":
    sys.exit(main())
