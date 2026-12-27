#!/bin/sh
# tools/fork/glimmer_release.sh - one release only (v0.2.44-mbp.rtx.2): strata-glimmer with chats kept in RAM, Linux x86_64, CUDA 13.
# The engine is upstream's v0.2.44 plus upstream's open draft 11421 (erkineren, TobbyTravel) and TobbyTravel's follow-up 2ebc7c4a4.
# This file and that change stay on the release branch. The release after this one carries upstream's own engine again.
#
#   git archive --format=tar HEAD LICENSE engine tools/packaging terminal/strata_control tools/fork | ssh box 'rm -rf ~/glimmer-release/src && mkdir -p ~/glimmer-release/src && tar -x -C ~/glimmer-release/src'
#   podman run --rm --network none -e COMMIT=<12 hex of the commit> -v ~/glimmer-release:/w:Z IMAGE sh /w/src/tools/fork/glimmer_release.sh
#
# IMAGE is docker.io/nvidia/cuda:13.0.2-devel-ubuntu24.04 with cmake, ninja-build and python3 added.
# Upstream's own builder does the work (tools/packaging/glimmer/build.py), so the cards, the flags, the libraries and the licence files
# are upstream's. Only the version is ours: 0.1.94.1 is above upstream's 0.1.94 and below every later engine of theirs.
set -eu
VERSION=0.1.94.1
cd /w/src
[ -f LICENSE ] || { echo "no LICENSE in /w/src: name it in the git archive command (see the top of this file)"; exit 1; }
grep -q -- "--conversation-cache-mib" engine/src/glimmer/glimmer_main.cpp || { echo "this source has no --conversation-cache-mib: it is not the release branch"; exit 1; }
rm -rf /w/build /w/out
STRATA_COMMIT="${COMMIT:?set COMMIT to the 12 hex digits of the commit}" python3 - "$VERSION" <<'PY'
import sys
sys.path.insert(0, "tools/packaging/glimmer")
import engine_version
engine_version.engine_version = lambda repo=None: sys.argv[1]
import build
raise SystemExit(build.main(["--backend", "cuda", "--variant", "cuda13", "--platform", "linux-x86_64", "--build-dir", "/w/build", "--out", "/w/out"]))
PY
grep -qa -- "--conversation-cache-mib" "$(ls -d /w/out/*/)strata-glimmer" || { echo "the built engine does not name --conversation-cache-mib"; exit 1; }
ls -la /w/out/*/
