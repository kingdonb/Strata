# kingdonb fork: the container image of one fork release, for NVIDIA cards on Linux x86_64 with CUDA 13.
# docs/FORK_IMAGE.md is the guide; tools/fork/fork_image.py makes the build context and runs the build.
#
#   one image = the release's own Control package (the Terminal, with the train's keys, address, channel and policy in it)
#             + the engine packages the release's signed feed names for this platform
#             + upstream's entrypoint.sh, healthcheck.sh and strata-wrapper.sh, unchanged
#             + the fork's two wrappers, which close the update path (fork/closed-updates.sh)
#
# Nothing is compiled and nothing is downloaded but the base image and its system libraries: fork_image.py has fetched the
# packages and checked them against the signed feed before this file runs. The build checks them once more inside the
# image, with the release's own Terminal (fork/selfcheck.py), and stops when that Terminal would not start one of them.
#
# The context (fork_image.py build --work DIR makes it in DIR/ctx):
#     control/     control.tar.gz and SHA256SUMS: the release's Control package for linux-x86_64
#     components/  engine/<package>/ and shapes/<shape>/engine/<package>/, as they sit in the image
#     docker/      upstream's entrypoint.sh, healthcheck.sh, strata-wrapper.sh (tools/docker/)
#     fork/        closed-updates.sh, fork-entrypoint.sh, fork-strata.sh, selfcheck.py, image.json, release.txt
#     packaging/   the modules of upstream's package check (tools/packaging/) and notices/
#
# Only the legacy-builder-safe Dockerfile features are used, as in upstream's tools/docker/Dockerfile, so it builds with
# docker and with podman. The runtime lines below (the system libraries, the library check, ENV, VOLUME, EXPOSE,
# HEALTHCHECK, STOPSIGNAL) are upstream's: terminal/tests/terminal/test_fork_image.py compares them after every sync.

ARG BASE_IMAGE=docker.io/library/ubuntu:24.04

# ---- 1. the Terminal: the release's own Control package, unpacked. Nothing runs from it in this stage.
FROM ${BASE_IMAGE} AS terminal
COPY control/ /control/
RUN cd /control && sha256sum -c SHA256SUMS \
 && mkdir -p /opt/strata/terminal \
 && tar -xzf /control/control.tar.gz --no-same-owner -C /opt/strata/terminal \
 && test -f /opt/strata/terminal/strata.py && test -f /opt/strata/terminal/bin/strata

# ---- 2. the runtime image
FROM ${BASE_IMAGE}
ARG STRATA_VERSION=dev
ARG ENGINE_LABEL=
ENV DEBIAN_FRONTEND=noninteractive

# system libraries the engine packages leave to the OS (SYSTEM-LIBS.txt), plus tini (PID 1: forwards a stop, reaps children):
# upstream's list for its cuda flavor
RUN set -e; \
    pkgs="tini ca-certificates libgomp1 libatomic1 libnuma1 zlib1g"; \
    apt-get update; apt-get install -y --no-install-recommends $pkgs; \
    rm -rf /var/lib/apt/lists/* /var/cache/apt/*

COPY --from=terminal /opt/strata/terminal /opt/strata/terminal
COPY components/ /opt/strata/components/
COPY docker/entrypoint.sh docker/healthcheck.sh docker/strata-wrapper.sh /opt/strata/
COPY fork/ /opt/strata/fork-image/
COPY packaging/ /opt/strata/fork-image/packaging/
COPY fork/fork-strata.sh /usr/local/bin/strata
# /opt/strata/no-feed stays empty: it is the update feed address this image forces, so every read of a feed fails at once
RUN mkdir -p /opt/strata/components/engine /opt/strata/components/shapes /opt/strata/no-feed \
 && chmod 0755 /opt/strata/entrypoint.sh /opt/strata/healthcheck.sh /opt/strata/strata-wrapper.sh \
      /opt/strata/fork-image/fork-entrypoint.sh /usr/local/bin/strata

# The checks, with the release's own Terminal and nothing written into it: it starts; gguf-py is in it (the first start fetches
# nothing from GitHub); every package passes upstream's package check (every file's hash; every library it imports is bundled or
# belongs to the OS or the GPU driver); then the fork's own check (fork/selfcheck.py: the Terminal's keys, address, channel and
# policy are the release's, it would start every package here, and the feed address this image forces cannot be read).
# The runtime image has no system Python: every call uses the Terminal's.
RUN set -e; export PYTHONDONTWRITEBYTECODE=1 HOME=/tmp/fork-check; \
    py=/opt/strata/terminal/python/bin/python3; pk=/opt/strata/fork-image/packaging; \
    before=$(cd /opt/strata/terminal && find . | LC_ALL=C sort | sha256sum); \
    /opt/strata/terminal/bin/strata --version; \
    test -f /opt/strata/terminal/third_party/strata-gguf-py/gguf/__init__.py; \
    n=0; for d in /opt/strata/components/engine/*/ /opt/strata/components/shapes/*/engine/*/; do \
      [ -d "$d" ] || continue; \
      echo "== $d"; \
      "$py" -B "$pk/package_engine.py" --verify "$d"; \
      "$py" -B "$pk/binary_deps.py" "$d"; \
      n=$((n+1)); \
    done; [ "$n" -ge 1 ] || { echo "no engine package in the build context (components/)"; exit 1; }; \
    "$py" -I -B /opt/strata/fork-image/selfcheck.py; \
    after=$(cd /opt/strata/terminal && find . | LC_ALL=C sort | sha256sum); \
    [ "$before" = "$after" ] || { echo "the checks wrote into the Terminal"; exit 1; }; \
    rm -rf /tmp/fork-check

# Does the dynamic linker find every library of the package inside this image? (the GPU driver's libcuda / libnvidia-* come from the host)
RUN set -e; \
    for d in /opt/strata/components/engine/*/ /opt/strata/components/shapes/*/engine/*/; do \
      [ -d "$d" ] || continue; \
      miss=$(find "$d" -type f \( -name 'strata*' -o -name '*.so' -o -name '*.so.*' \) ! -name '*.json' ! -name '*.txt' | while read -r f; do \
               head -c4 "$f" | grep -q ELF || continue; \
               LD_LIBRARY_PATH="$d" ldd "$f" 2>/dev/null | grep 'not found' | grep -v -E 'libcuda\.so|libnvidia|libnvcuvid|libze_intel_gpu|libhsa-runtime64|libdrm_amdgpu' | sed "s|^|$(basename "$f"): |"; \
             done | sort -u); \
      if [ -n "$miss" ]; then echo "MISSING LIBRARIES in $d"; echo "$miss"; exit 1; fi; \
      echo "libraries of $d resolve inside this image"; \
    done

# Everything that is yours lives in /data: model files, the prepared pack, presets, tuning results, the API key, logs.
# The engine and the Terminal are in the image; updating the image never touches /data.
ENV STRATA_COMPONENTS_DIR=/opt/strata/components \
    STRATA_INSTALL_DIR=/data/install \
    XDG_STATE_HOME=/data/state \
    XDG_CONFIG_HOME=/data/config \
    HOME=/data/home \
    PORT=8080 \
    LANG=C.UTF-8 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 \
    STRATA_IN_DOCKER=1 \
    STRATA_NO_AUTO_UPDATE=1 \
    STRATA_IMAGE_VERSION=${STRATA_VERSION} \
    STRATA_IMAGE_ENGINE_LABEL=${ENGINE_LABEL} \
    NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=compute,utility
# The update path is closed (fork/closed-updates.sh sets these again at every start, whatever the container is given)
ENV STRATA_UPDATE_FEED=/opt/strata/no-feed STRATA_NO_HANDOVER=1 STRATA_UPDATE_CHECK=0 \
    STRATA_FEED_MODELS=0 STRATA_REQUIRE_SIGNED_COMPONENTS=1
VOLUME ["/data"]
EXPOSE 8080

# The port only opens after the model is downloaded, prepared and loaded (minutes; hours for a first 70 GB download), so the
# start period is long: "starting" is not "unhealthy".
HEALTHCHECK --interval=30s --timeout=8s --start-period=2h --retries=3 CMD ["/opt/strata/healthcheck.sh"]

# A stop sends SIGTERM to tini, which passes it on; upstream's entrypoint runs `strata launch --stop` (drain, unload, free the
# GPU memory). Give it time: a stop timeout of 120 seconds (Kubernetes: terminationGracePeriodSeconds: 120).
STOPSIGNAL SIGTERM
ENTRYPOINT ["/usr/bin/tini", "--", "/opt/strata/fork-image/fork-entrypoint.sh"]
CMD ["run"]
