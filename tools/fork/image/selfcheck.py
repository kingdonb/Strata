#!/usr/bin/env python3
"""kingdonb fork: what a fork image's own Terminal says about the image. docs/FORK_IMAGE.md is the guide.

Run with the Python the Terminal brings, in the image build and on demand in the finished image:

    /opt/strata/terminal/python/bin/python3 -I -B /opt/strata/fork-image/selfcheck.py

Every answer comes from the Terminal's own code, the release's Control package as it was published. The image's facts are read from
image.json, which tools/fork/fork_image.py wrote from the release's signed feed. Checked:

1. the keys the Terminal trusts are upstream's and its own train's, and no key of another train of the fork;
2. the feed channel it follows, the feed address it would read, its product version and its own version are the release's;
3. its policy: a train's Terminal passes the policy's own self-test (the release gate); an mbp.rtx Terminal has no policy file;
4. the engine packages in the image are exactly the ones image.json lists, and this Terminal would start each one: the manifest is read
   as the component it belongs to, the signature is checked against the Terminal's keys with signed packages required, every file is
   hashed, and the key that signed it is the one recorded at build time. A package signed with the other train's key fails here;
5. the update feed address the image forces is an empty folder, and the Terminal's feed reader fails on it.

One line per problem and exit 1; or one line per package, then "selfcheck: ok". Nothing is written and no host is asked. Standard
library plus the Terminal's modules.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

sys.dont_write_bytecode = True


def terminal_modules(terminal: Path) -> SimpleNamespace:
    """The Terminal's own modules, from the folder it was unpacked into."""
    if str(terminal) not in sys.path:
        sys.path.insert(0, str(terminal))
    import strata_cli
    from strata_cli import update_cmd
    from strata_control import engine_component, feed, shape_engine, signing, updater
    return SimpleNamespace(strata_cli=strata_cli, update_cmd=update_cmd, ec=engine_component, feed=feed, shape_engine=shape_engine, signing=signing,
                           updater=updater)


def check_identity(t: SimpleNamespace, image: dict) -> tuple[list[str], dict]:
    """Checks 1 and 2. Returns the problems and the keys the Terminal trusts ({key id: public key})."""
    problems = []
    try:
        keys = t.signing.load_trusted_keys(environ={})
    except t.signing.SignatureError as exc:
        return [f"the Terminal's key file cannot be read: {exc}"], {}
    if set(keys) != set(image["trusted"]):
        problems.append(f"the Terminal trusts {', '.join(sorted(keys)) or 'no key'}; a Terminal of release {image['release']} trusts {', '.join(sorted(image['trusted']))}")
    other = sorted(set(keys) & set(image["not_trusted"]))
    if other:
        problems.append(f"the Terminal trusts a key of another train ({', '.join(other)})")
    channel = t.updater.Context.__dataclass_fields__["channel"].default
    if channel != image["channel"]:
        problems.append(f"the Terminal follows the feed channel {channel!r}; the {image['train']} train's is {image['channel']!r}")
    if t.update_cmd.DEFAULT_FEED != image["default_feed"]:
        problems.append(f"the Terminal's feed address is {t.update_cmd.DEFAULT_FEED}; the {image['train']} train's is {image['default_feed']}")
    if t.strata_cli.PRODUCT_VERSION != image["product_version"]:
        problems.append(f"the Terminal is Strata {t.strata_cli.PRODUCT_VERSION}; the release is of {image['product_version']}")
    if t.strata_cli.version() != image["control_version"]:
        problems.append(f"the Terminal's version is {t.strata_cli.version()}; the feed's Control package is {image['control_version']}")
    return problems, keys


def check_policy(image: dict, terminal: Path) -> list[str]:
    """Check 3. A train's Terminal runs the policy module's self-test, as the release workflow does before it publishes."""
    policy_file = terminal / "strata_control" / "train_policy.json"
    if not image["policy"]:
        return [f"the Terminal carries a train's policy file ({policy_file.name}); an {image['train']} Terminal has none"] if policy_file.exists() else []
    if not policy_file.is_file():
        return [f"the Terminal has no policy file; a Terminal of the {image['train']} train carries one"]
    try:
        gate = subprocess.run([sys.executable, "-B", "-m", "strata_control.train_policy", "--selftest", "--expect", image["train"]], cwd=str(terminal),
                              capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=900, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError) as exc:
        return [f"the policy's self-test could not run ({type(exc).__name__}: {exc})"]
    if gate.returncode != 0:
        tail = " | ".join((gate.stdout + gate.stderr).strip().splitlines()[-3:])
        return [f"the {image['train']} policy's self-test failed in this Terminal (exit {gate.returncode}): {tail}"]
    return []


def package_folders(components: Path) -> dict[str, str]:
    """The engine package folders under the image's component folder: {path from that folder: shape, "" for the main engine}."""
    found = {}
    engine = components / "engine"
    if engine.is_dir():
        for folder in sorted(engine.iterdir()):
            if folder.is_dir():
                found[f"engine/{folder.name}"] = ""
    shapes = components / "shapes"
    if shapes.is_dir():
        for shape in sorted(shapes.iterdir()):
            if (shape / "engine").is_dir():
                for folder in sorted((shape / "engine").iterdir()):
                    if folder.is_dir():
                        found[f"shapes/{shape.name}/engine/{folder.name}"] = shape.name
    return found


def check_packages(t: SimpleNamespace, image: dict, components: Path, keys: dict) -> tuple[list[str], list[str]]:
    """Check 4. Returns the problems and one line per package that passed."""
    problems, lines = [], []
    listed = {p["folder"]: p for p in image["packages"]}
    found = package_folders(components)
    for rel in sorted(set(found) - set(listed)):
        problems.append(f"{rel} is in the image and not in its list of packages")
    for rel in sorted(set(listed) - set(found)):
        problems.append(f"{rel} is in the image's list of packages and not in the image")
    if not listed:
        problems.append("the image lists no engine package")
    if not keys:
        return problems + ["no key to check a package with"], lines
    outer = t.ec._verifier
    t.signing.install_component_verifier(keys)
    try:
        for rel in sorted(set(found) & set(listed)):
            entry, shape = listed[rel], found[rel]
            if shape != (entry.get("shape") or ""):
                problems.append(f"{rel} is listed for the shape {entry.get('shape')!r}")
                continue
            try:
                component = t.ec.read_manifest(components / rel, t.shape_engine.component_id(shape) if shape else t.ec.COMPONENT_ID)
                state = t.ec.verify_signature(component, {t.ec.ENV_REQUIRE_SIGNED: "1"})
                t.ec.verify(component, full=True)
            except t.ec.ComponentProblem as exc:
                problems.append(f"{rel}: this Terminal would not start it: {exc}")
                continue
            signer = (component.signature or {}).get("key_id")
            if state != "verified":
                problems.append(f"{rel}: the signature was not checked ({state})")
            elif component.version != entry.get("version"):
                problems.append(f"{rel} is version {component.version}; the image lists {entry.get('version')}")
            elif signer != entry.get("signer"):
                problems.append(f"{rel} is signed with {signer}; at build time it was {entry.get('signer')}")
            else:
                lines.append(f"{rel}: {component.id} {component.version}, signed with {signer}, every file matches")
    finally:
        t.ec.register_signature_verifier(outer)
    return problems, lines


def check_no_feed(t: SimpleNamespace, image: dict, no_feed: Path, keys: dict) -> list[str]:
    """Check 5. The folder the image names as its update feed is empty, and the Terminal's feed reader refuses it."""
    if not no_feed.is_dir():
        return [f"{no_feed} is not a folder: the image's update feed address must be an empty folder"]
    inside = sorted(p.name for p in no_feed.iterdir())
    if inside:
        return [f"{no_feed} is not empty ({', '.join(inside[:3])}): the image's update feed address must be an empty folder"]
    try:
        t.feed.fetch(str(no_feed), keys, channel=image["channel"])
    except t.feed.FeedError:
        return []
    return [f"the Terminal read an update feed from {no_feed}"]


def run(terminal: Path, components: Path, image_path: Path, no_feed: Path) -> tuple[list[str], list[str]]:
    try:
        image = json.loads(image_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return [f"{image_path} cannot be read ({type(exc).__name__})"], []
    missing = [k for k in ("release", "train", "channel", "default_feed", "product_version", "control_version", "policy", "trusted", "not_trusted", "packages")
               if k not in image]
    if missing:
        return [f"{image_path} has no {', '.join(missing)}"], []
    t = terminal_modules(terminal)
    problems, keys = check_identity(t, image)
    problems += check_policy(image, terminal)
    more, lines = check_packages(t, image, components, keys)
    problems += more
    problems += check_no_feed(t, image, no_feed, keys)
    return problems, lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], allow_abbrev=False)
    ap.add_argument("--terminal", type=Path, default=Path("/opt/strata/terminal"))
    ap.add_argument("--components", type=Path, default=Path("/opt/strata/components"))
    ap.add_argument("--image", type=Path, default=Path("/opt/strata/fork-image/image.json"))
    ap.add_argument("--no-feed", type=Path, default=Path("/opt/strata/no-feed"))
    a = ap.parse_args(argv)
    problems, lines = run(a.terminal.resolve(), a.components.resolve(), a.image, a.no_feed)
    if problems:
        for line in problems:
            print("selfcheck: " + " ".join(str(line).split()), flush=True)
        return 1
    for line in lines:
        print(line, flush=True)
    print("selfcheck: ok", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
