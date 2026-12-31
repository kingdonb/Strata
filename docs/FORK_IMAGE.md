# Container images of a fork release

This page is about the fork's own container images (kingdonb/Strata). Upstream's images, and everything a container
of Strata can be told at its start, are in [DOCKER.md](DOCKER.md). The fork's releases are in
[FORK.md](FORK.md#releasing-from-the-fork), and the Wolf train is in [WOLF.md](WOLF.md).

Some words first:

- A **release** is one tag of the fork, for example `v0.2.47-wolf.1` or `v0.2.47-mbp.rtx.1`.
- A **train** is one line of releases. There are two: `mbp.rtx` and `wolf`. Each signs with a key of its own.
- The **feed** is the signed file `strata-feed.json` of a release. It names every package of the release with its
  size and its SHA-256.
- The **Terminal** is the `strata` command with the Python it brings. Its package in a release is called Control.
- An **engine package** is the program that runs one kind of model on the graphics card. The **main engine** runs
  the Qwen families. Every other kind has a package of its own, called a shape engine.

## What the image is

One image is one published release of one train, for an NVIDIA card on Linux x86_64 with CUDA 13:

```
ghcr.io/kingdonb/strata:<release tag without the v>-cuda13
ghcr.io/kingdonb/strata:0.2.47-wolf.1-cuda13
ghcr.io/kingdonb/strata:0.2.47-mbp.rtx.1-cuda13
```

There is no other name. No image is called `latest`, on either train: the name always says which release it is.

The image holds what the release's signed feed names for this platform, and nothing else of Strata:

- the release's own Control package, as it was published. So the Terminal in the image trusts the keys a Terminal of
  that train trusts (upstream's and the train's own, never the other train's), reads that train's channel, and a Wolf
  image carries the Wolf policy;
- one engine package for each kind of model the feed has a CUDA 13 build of. It is the one a Terminal of that train
  would take: the fork's own Muse Glimmer build over upstream's older one, and the fork's Cascade-3 engine. A Wolf
  feed has no main engine, so a Wolf image has none either;
- upstream's three container scripts (`entrypoint.sh`, `healthcheck.sh`, `strata-wrapper.sh`), unchanged, and the
  fork's two small wrappers in front of them.

Nothing is compiled when an image is made. The build downloads the packages, checks each one the way `strata update`
does (size, SHA-256, the manifest the feed names, the package's signature against that train's keys, every file's
hash), and copies them in. Then the image's own Terminal checks them once more inside the image
(`/opt/strata/fork-image/selfcheck.py`). A package signed with the other train's key stops the build.

**The image never updates itself.** There is no update path in it:

- `strata update` and the `strata components` commands that change an engine answer "is not available in this
  image" and end with exit code 2.
- `ALLOW_ENGINE_UPDATE=1`, which switches the engine update on in upstream's image, does nothing here. A start says
  so in one line:
  `This image holds the engines and the Terminal of release <tag> (<train> train) and never updates them:
  ALLOW_ENGINE_UPDATE has no effect. To upgrade, start a newer image.`
- The update switches of the Terminal are set again at every start, whatever the container was given. The feed
  address it would read is an empty folder inside the image.

Model weights are still downloaded on the first start, as in upstream's image, unless you mount files you already
have. A Wolf image downloads only what the Wolf policy allows.

## Making an image

The tool is `tools/fork/fork_image.py`. It needs Python 3.10 or newer and this repository, nothing else. Run it from
a clean checkout that holds the tool and is **of the release's own upstream version**: for `v0.2.47-wolf.1` that is
a commit where Strata is 0.2.47. The tool stops with one line when the version differs, or when the checkout was
changed for a release build.

Which commit that is:

- For a release that was tagged after this tooling was merged: the release's own tag.
- `v0.2.47-wolf.1` and `v0.2.47-mbp.rtx.1` were tagged before it, so their tag does not hold the tool. Use the main
  branch while it is still Strata 0.2.47. After the next sync with upstream the main branch is a newer version, and
  the tool stops there for these two releases. A build by hand then needs the last commit of main before that sync.

So make the images of a release before the next sync, above all the ones that are to be pushed (see below).

First look at what would be built. This reads the release's feed and its signature and downloads no package:

```sh
python3 tools/fork/fork_image.py plan --release-tag v0.2.47-wolf.1
python3 tools/fork/fork_image.py plan --release-tag v0.2.47-mbp.rtx.1
```

It prints the image's name, every package with its size, how much disk the build needs, and the build command. It
needs no container engine, so it runs anywhere.

Then build, on a Linux computer with Podman or Docker. Give each release a folder of its own:

```sh
python3 tools/fork/fork_image.py build --release-tag v0.2.47-wolf.1    --work ~/strata-image/wolf
python3 tools/fork/fork_image.py build --release-tag v0.2.47-mbp.rtx.1 --work ~/strata-image/mbp-rtx
```

- The tool uses Podman when it is installed and Docker otherwise. `--engine docker` or `--engine podman` chooses.
- Everything the tool writes is inside `--work`: the feed it read, the Control package, the build context (`ctx/`),
  the container engine's temporary files (`tmp/`) and, at the end, `build.json` with what was built. The folder must
  not exist yet, be empty, or be one an earlier run made. The tool refuses any other folder and deletes nothing in
  it.
- **The image itself is not in `--work`.** It goes where the container engine keeps its images (`podman image ls`
  shows it). For rootless Podman that is under your home folder.
- A second run in the same folder downloads only what is missing. A package folder that is not exactly what its
  manifest lists is fetched again.
- `--ctx-only` stops when the build context is ready. It prints the container commands and runs none of them.
- Nothing here pushes an image. The tool has no option for another name.

The same build runs on GitHub: the workflow **Fork image** (`.github/workflows/fork-image.yml`). It starts by hand
only, asks for the release tag, and pushes only when "push" is ticked. A run without it builds the image, starts it
a few times without a graphics card, and throws it away. It pushes only from the main branch or from the release's
own tag, and only a name the registry does not have yet. The registry is asked first. When it cannot be asked, or
answers anything but "manifest unknown" (that name is not here), nothing is pushed.

A run reads the workflow from the branch or tag it is started from. The tags of `v0.2.47-wolf.1` and
`v0.2.47-mbp.rtx.1` do not hold it, so these two can be pushed only from the main branch, and only while main is
still Strata 0.2.47. After the next sync no run can push them. Push them before it.

## Running it

The container needs the card, a folder it can write (`/data`), the model's files or leave to download them, and an
API key. With rootless Podman and the NVIDIA Container Toolkit:

```sh
podman run -d --name strata --device nvidia.com/gpu=all -p 127.0.0.1:8080:8080 \
  --ulimit memlock=-1:-1 --shm-size 2g --stop-timeout 120 \
  -v strata-wolf-data:/data -v /srv/models/inkling2:/models:ro \
  -v /srv/strata/api-key:/run/strata-key:ro \
  -e FAMILY=inkling-2-mini -e MODEL=SQ-15 -e MODEL_PATH=/models -e API_KEY_FILE=/run/strata-key \
  ghcr.io/kingdonb/strata:0.2.47-wolf.1-cuda13
```

With Docker the card is passed with `--gpus all`:

```sh
docker run -d --name strata --gpus all -p 127.0.0.1:8080:8080 \
  --ulimit memlock=-1:-1 --shm-size 2g --stop-timeout 120 \
  -v strata-wolf-data:/data -v /srv/models/inkling2:/models:ro \
  -v /srv/strata/api-key:/run/strata-key:ro \
  -e FAMILY=inkling-2-mini -e MODEL=SQ-15 -e MODEL_PATH=/models -e API_KEY_FILE=/run/strata-key \
  ghcr.io/kingdonb/strata:0.2.47-wolf.1-cuda13
```

- `/data` holds everything that is yours: settings, the prepared pack, the key the container made, logs. Keep one
  volume for each train. A Wolf container and an mbp.rtx container should not share one.
- `/models` is the folder with the model's files, mounted read-only. `MODEL_PATH` names it inside the container.
  Leave both out and the first start downloads the model into `/data`.
- `API_KEY_FILE` names a file with the key (16 characters or more). `openssl rand -hex 24 > /srv/strata/api-key`
  makes one.
- The server listens on port 8080 inside the container.
- `--stop-timeout 120` gives the model two minutes to unload. With the default of 10 seconds a large model can be
  killed.

Every other setting is upstream's: [DOCKER.md](DOCKER.md#settings).

## What a Kubernetes Deployment needs

The fork does not ship a manifest. A Deployment that runs this image needs these things:

- **The card.** The NVIDIA runtime class (`runtimeClassName: nvidia`), and the node needs the NVIDIA Container
  Toolkit. How a pod asks for the card depends on the cluster; with NVIDIA's device plugin it is a limit of one
  `nvidia.com/gpu`.
- **The image by its digest** (`ghcr.io/kingdonb/strata@sha256:...`), so that the cluster runs the bytes that were
  checked. The digest is printed at the end of a pushing run.
- **One replica and the `Recreate` strategy.** A card holds one model at a time. A rolling update would start the new
  pod while the old one still holds the card.
- **A root filesystem that can be written, and the container's own user (root).** At the start the Terminal takes a
  lock and keeps notes under `/opt/strata/components`, inside the image. So do not set `readOnlyRootFilesystem`, and
  do not run it as another user.
- **A volume at `/data`** that can be written. One for each train.
- **The model's folder**, mounted read-only, with `MODEL_PATH` naming it. Or neither, and the first start downloads
  the model into `/data`.
- **The key from a mounted file**: a Secret mounted as a file, and `API_KEY_FILE` with its path.
- **`FAMILY` and `MODEL`**, as in the commands above.
- **Port 8080.**
- **A startup probe that waits for the model.** The port opens only after the model is downloaded, prepared and
  loaded: minutes, or hours for a first download. Kubernetes does not read the image's own health check, so name one:
  an `exec` probe that runs `/opt/strata/healthcheck.sh` asks the server with the key, as the image's own check
  does. Give it a long `failureThreshold`.
- **`terminationGracePeriodSeconds: 120`**, so that the model can unload.
- **No memory limit**, or one well above the size of the model's files. The files pass through the page cache while
  the model loads. Upstream saw a container killed for that under Podman, with exit code 137
  ([DOCKER.md](DOCKER.md#podman-rootless-on-ubuntu)).

### Without a registry

An image can go from the computer that built it straight into a cluster's own image store on the same computer. For
k3s:

```sh
podman save -o strata-wolf.tar ghcr.io/kingdonb/strata:0.2.47-wolf.1-cuda13
sudo k3s ctr images import strata-wolf.tar
```

The second command needs root. A Deployment that uses an imported image names it by tag, with
`imagePullPolicy: Never`.

## Upgrading

To upgrade, build or pull the image of the newer release and start that one. Nothing inside a running container
changes its engines or its Terminal, and `ALLOW_ENGINE_UPDATE` does nothing.

A published image is never replaced. The workflow refuses to push a name the registry already has. A mistake gets a
new release and with it a new name.

`/data` stays. A newer image reads the same volume.

## The installed Terminal is unchanged

The image is one more way to run a release. The installers, `strata launch` and `strata update` on the host work as
before, and nothing in an installed Terminal knows about the image.

One card holds one model at a time, so the host and the container take turns:

- Stop the container (`podman stop strata`), or scale the Deployment to 0. Then `strata launch` on the host has the
  card again.
- `strata launch --stop` on the host frees the card for the container.

## What is not closed

- **The update path is closed by the two wrappers, not inside the Terminal.** The Terminal in the image is the
  release's own, with its update code. The wrappers close it in two ways: the environment they set, and the commands
  and options that `strata` refuses. Whoever chooses the container's command can go around both. That is the command
  of `podman run`, a Deployment's `command` or `args`, or an `exec` into the running container.
  - `/opt/strata/terminal/bin/strata update --feed <address>` does not pass through the `strata` wrapper, and
    `--feed` wins over the feed address the image forces. That Terminal reads the feed and can install what it
    offers. No environment of one's own is needed for this.
  - Such a command accepts a feed signed with upstream's key or with its train's key. For an mbp.rtx image that
    includes upstream's own feed.
  - The same person can set `STRATA_UPDATE_TRUSTED_KEYS` for that command. The Terminal then trusts those keys too.

  So an image stays the release it was made from only as long as nobody who should not change it can set its
  command or `exec` into it. Closing this inside the Terminal would mean changing the Control package, and the
  image's Terminal would no longer be the release's own.
- **Model weights are fetched on the first start**, within the train's policy, unless `MODEL_PATH` names files you
  have. To forbid that, give the container no way out to the network.
- **Cascade-3 fetches six tokenizer files** on its first start.
- The image is as trustworthy as the release it was made from. It adds no check of what the engines do.

## Measured

No image had been built with this tooling when this page was written (2026-12-31), so nothing here is measured on
an image. What was run, on a Mac, on 2026-12-31, against the two published releases `v0.2.47-wolf.1` and
`v0.2.47-mbp.rtx.1`:

- `plan` read both signed feeds and accepted them. Wolf: the Control package and four engine packages (Cascade-3
  0.1.96.2, Muse Glimmer 0.1.99.1, Inkling-2-Mini 0.1.99, NemoChonk 0.1.99), 2.2 GB to download, 3.2 GB unpacked.
  mbp.rtx: the Control package, the main engine 0.1.97 and eight shape engines, 5.2 GB to download, 8.4 GB unpacked.
- Both published Control packages for Linux x86_64 were downloaded by hand and matched the feed's size and SHA-256.
  The tool's reading of each archive (whose Terminal is it?) passed for its own train and named four differences
  when it was offered as the other train's.
- The image's own check (`selfcheck.py`) ran against the files of each published Terminal, with the Mac's Python
  in place of the one the package brings. Keys, feed address, channel, version and policy were the release's, and
  the Wolf policy's self-test passed.
- Two published engine packages were unpacked and checked the same way: Cascade-3 0.1.96.2 of the Wolf release
  (signed with the Wolf key) and Ling-3.2-Air 0.1.99 (signed with upstream's key). The Wolf Terminal accepted both.
  The mbp.rtx Terminal accepted upstream's and refused the Wolf-signed one ("the signature was made by a key this
  PC does not trust"). Upstream's package check and its library list passed for both, started from where the
  image keeps them. Both package folders held exactly the files their manifests list.

- What Docker 29.10.2 says when `docker manifest inspect` fails, which is what the workflow reads before a push.
  Against a stand-in registry on the same Mac: "manifest unknown" for a 404 that says the tag is not there, "no such
  manifest" for a 404 that says the package is not there, "denied" for a 403, "toomanyrequests" for a 429, and
  "received unexpected HTTP status" for a 500 and a 503. A 401 that offers no way to log in also reads "no such
  manifest", and that answer says nothing about the name. Against ghcr.io, without a login, for a public package of
  another project: "manifest unknown" for a tag it does not have, and the same for a package it does not have. So
  the workflow goes on to push only after "manifest unknown". After "no such manifest", or anything else, it stops.

The tests in `terminal/tests/terminal/test_fork_image.py` cover the rest with throwaway keys and no container
engine: whose feed the build accepts, which package it takes, what it refuses, the work folder, the build context,
the commands given to the container engine, and that the wrappers close the update switches under upstream's
unchanged `entrypoint.sh`.

## Not measured

- A build. Not with Podman (`--format docker`, the temporary folder, the base image named by its digest) and not
  with Docker.
- The published Control package inside an image: that it unpacks to a Terminal that starts, and that the image's
  own check passes with the Python it brings.
- The download of the packages by the tool itself (the checks above used files fetched by hand), and the other
  engine packages of the two releases.
- Upstream's check that the dynamic linker finds every library of a package inside the image.
- A start with a graphics card: that a model loads and answers, under Podman, Docker or Kubernetes. The commands
  and the Deployment's list above are put together from upstream's page and from reading the scripts.
- The two commands under "Without a registry".
- The workflow. It cannot be started before its file is on the default branch. Not known: whether a GitHub runner
  has the disk for the mbp.rtx image (about 9 GB of packages and about 17 GB in Docker's store, by the plan's
  estimate), whether the registry takes its largest layer, and what the registry answers to a run's own token for
  a name it does not have. If that answer is not "manifest unknown", the run stops before the push and prints it.
  Nothing is lost then: the image can be built by hand, and the check in the workflow is changed only after the
  answer has been read. Also not tested: that a run cannot be started from a tag that does not hold the workflow.
- The two ways around the closure under "What is not closed". They are read from the Terminal's code
  (`--feed` before `STRATA_UPDATE_FEED`, and the extra keys file), not run in an image. What a Wolf Terminal takes
  from a feed signed with an added key was not tried either.
- The size of a finished image, and how long a build takes.
