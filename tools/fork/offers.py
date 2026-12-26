"""Do the fixes in the patch catalog (docs/PATCHES.md) still fit upstream?

    python3 tools/fork/offers.py v0.2.45            # after `git fetch origin --tags` and `git fetch fork`

Each fix is a branch `offer/<name>`. For each one this says, against the upstream tag or commit you name:

    fits       it can be taken as it is
    taken      upstream has the same change now: retire it from the catalog
    conflict   upstream changed the same lines: look at it again

and it says when the catalog and the branches do not name the same fixes. It reads only; it changes no branch and runs no test.
The exit code is 1 when something needs a hand."""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

PAGE = Path(__file__).resolve().parents[2] / "docs" / "PATCHES.md"


def git(repo, *args, ok=(0,)) -> tuple[int, str]:
    done = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, encoding="utf-8")
    if done.returncode not in ok:
        raise SystemExit(f"git {' '.join(args)}: {done.stderr.strip()}")
    return done.returncode, done.stdout


def state(repo, upstream: str, branch: str) -> tuple[str, list[str]]:
    """("fits" | "taken" | "conflict", the files in conflict)."""
    code, out = git(repo, "merge-tree", "--write-tree", "--name-only", "--no-messages", upstream, branch, ok=(0, 1))
    tree, *files = out.split("\n\n")[0].split()
    if code:
        return "conflict", sorted(set(files))
    return ("taken" if tree == git(repo, "rev-parse", upstream + "^{tree}")[1].strip() else "fits"), []


def branches(repo, remote: str) -> list[str]:
    prefix = f"refs/remotes/{remote}/offer/"
    return [ref.removeprefix(prefix) for ref in git(repo, "for-each-ref", "--format=%(refname)", prefix)[1].split()]


def listed(page: str) -> set[str]:
    """The names the catalog gives a branch: `offer/<name>` anywhere on the page."""
    return set(re.findall(r"`offer/([a-z0-9-]+)`", page))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("upstream", help="upstream's tag or commit, for example v0.2.45")
    ap.add_argument("--remote", default="fork", help="the git remote that has the offer/ branches")
    ap.add_argument("--repo", default=".")
    ap.add_argument("--page", type=Path, default=PAGE)
    a = ap.parse_args(argv)
    names, page = branches(a.repo, a.remote), listed(a.page.read_text(encoding="utf-8"))
    if not names:
        raise SystemExit(f"no offer/ branches at the remote {a.remote}: git fetch {a.remote}")
    todo = 0
    for name in names:
        what, files = state(a.repo, a.upstream, f"{a.remote}/offer/{name}")
        todo += what != "fits"
        print(f"{what:9} {name}" + (f"  ({', '.join(files)})" if files else ""))
    for name in sorted(set(names) - page):
        print(f"not in the catalog: {name}")
    for name in sorted(page - set(names)):
        print(f"in the catalog, but no branch: {name}")
    return 1 if todo or set(names) != page else 0


if __name__ == "__main__":
    sys.exit(main())
