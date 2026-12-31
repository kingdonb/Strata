#!/bin/sh
# tools/fork/glimmer_release.sh - the fork's release build of strata-glimmer for Linux x86_64, CUDA 13.
# The engine is upstream's (v0.2.47, with its host RAM slot cache) plus one fix of the fork's: the live chat is parked when a request
# shares only its opening with it, and the drafter's memory of a chat is parked with it (docs/FORK.md). The fork builds this engine until upstream has the fix; then it carries upstream's again.
#
#   git archive --format=tar HEAD LICENSE engine tools/packaging terminal/strata_control tools/fork | ssh box 'rm -rf ~/glimmer-release/src && mkdir -p ~/glimmer-release/src && tar -x -C ~/glimmer-release/src'
#   podman run --rm --network none -e COMMIT=<12 hex of the commit> -v ~/glimmer-release:/w:Z IMAGE sh /w/src/tools/fork/glimmer_release.sh
#
# IMAGE is docker.io/nvidia/cuda:13.0.2-devel-ubuntu24.04. When cmake, ninja or python3 is missing in it, this script installs them, which needs
# the network (the Wolf release workflow runs it that way); with an image that has them it runs with --network none, as above.
# Upstream's own builder does the work (tools/packaging/glimmer/build.py), so the cards, the flags, the libraries and the licence files
# are upstream's. Only the version is ours: upstream's with one more number (0.1.99 gives 0.1.99.1), above the engine it comes from and
# below every later engine of theirs. The builder and its check of the finished package both read it from engine/CMakeLists.txt, so it is
# written there, in the copy at /w/src only.
set -eu
if ! command -v cmake >/dev/null 2>&1 || ! command -v ninja >/dev/null 2>&1 || ! command -v python3 >/dev/null 2>&1; then
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -qq
  apt-get install -y -qq --no-install-recommends cmake ninja-build python3 >/dev/null
fi
cd /w/src
[ -f LICENSE ] || { echo "no LICENSE in /w/src: name it in the git archive command (see the top of this file)"; exit 1; }
[ ! -e .git ] || { echo "/w/src is a checkout: this script changes a file, so give it a copy from git archive"; exit 1; }
grep -q "leaves_conversation" engine/src/glimmer/glimmer_engine.cu || { echo "this source does not have the fork's parking fix"; exit 1; }
grep -q "restore_draft_kv" engine/src/glimmer/glimmer_engine.cu || { echo "this source does not park the drafter's rows"; exit 1; }
grep -q "limit_swa_checkpoints" engine/src/glimmer/glimmer_engine.cu || { echo "this source can restore a checkpoint of another chat"; exit 1; }
BASE=$(sed -n 's/^project(strata VERSION \([0-9.]*\) .*/\1/p' engine/CMakeLists.txt)
case "$BASE" in *.*.*.*) echo "engine/CMakeLists.txt already says $BASE: give this script a new copy"; exit 1;; "") echo "no version in engine/CMakeLists.txt"; exit 1;; esac
VERSION="$BASE.${FORK_BUILD:-1}"
sed -i "s/^project(strata VERSION [0-9.]* /project(strata VERSION $VERSION /" engine/CMakeLists.txt
rm -rf /w/build /w/out
export NVCC_APPEND_FLAGS="--threads=4"          # the cards of one file side by side; the code is the same
STRATA_COMMIT="${COMMIT:?set COMMIT to the 12 hex digits of the commit}" python3 tools/packaging/glimmer/build.py \
  --backend cuda --variant cuda13 --platform linux-x86_64 --version "$VERSION" --build-dir /w/build --out /w/out
grep -qa -- "--slot-cache-mib" "$(ls -d /w/out/*/)strata-glimmer" || { echo "the built engine does not name --slot-cache-mib"; exit 1; }
ls -la /w/out/*/
