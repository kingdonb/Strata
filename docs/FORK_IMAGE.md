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

`STRATA_DELTA_UPDATE=1` (Strata 0.2.48 and newer) is left as you set it. Its name has "update" in it, but it is about
model files. It lets setup bring a model file that is already there and has changed upstream up to date by fetching
only the changed parts from the file's own address. In Strata 0.2.48 that happens only when `STRATA_DELTA_LOCAL=1` is
set as well, because no delta manifest is published yet (`DELTA_MANIFESTS` in `terminal/setup.py` is empty). The image
leaves that switch alone too. `STRATA_DELTA_UPDATE` reads no update feed and fetches no engine and no Terminal.

## Making an image

The tool is `tools/fork/fork_image.py`. It needs Python 3.10 or newer and this repository, nothing else.

**The tool builds the release whose version its checkout has.** Run it from a clean checkout that holds the tool and
is of the release's own upstream version: for `v0.2.48-mbp.rtx.1` that is a commit where Strata is 0.2.48. The tool
stops with one line when the version differs, or when the checkout was changed for a release build. The fork's
Dockerfile, its list of update switches and the package checks are written against one version of upstream's files,
so a checkout of another version cannot stand in.

### Which commit builds a release

For a release of upstream version X, take the first of these that holds:

1. **The release's own tag, when it holds the tool.** That is so for every release tagged from a main branch that
   already had this tooling.

   ```sh
   git cat-file -e v0.2.48-mbp.rtx.1:tools/fork/fork_image.py && echo "the tag holds the tool"
   ```

   An error from git in place of that line means the tag does not hold it.

2. **The main branch, while it is still version X and holds the tool.** After the next sync with upstream the main
   branch is a newer version. Then it is the newest commit of main that was still X. This prints it:

   ```sh
   V=0.2.48
   git rev-list --first-parent origin/main | while read -r c; do
     if git show "${c}:terminal/strata_cli/__init__.py" 2>/dev/null | grep -q "PRODUCT_VERSION = \"$V\""; then
       echo "$c"; break
     fi
   done
   ```

   Ask the commit it prints the same question as in 1 (`git cat-file -e <commit>:tools/fork/fork_image.py`). When it
   holds the tool, check it out (`git switch --detach <commit>`) and run the tool there.

3. **Neither: the release is older than the tool.** The main branch never held the tool at version X.
   `v0.2.47-wolf.1` and `v0.2.47-mbp.rtx.1` are such releases. Their image is built by hand, from a branch that puts
   the tool's files on the release's tag:

   ```sh
   git switch -c image-of-v0.2.47-wolf.1 v0.2.47-wolf.1
   git checkout <a commit that holds the tool> -- tools/fork/fork_image.py tools/fork/image \
     terminal/tests/terminal/test_fork_image.py .github/workflows/fork-image.yml .github/workflows/fork-check.yml
   python -m pytest -q terminal/tests/terminal/test_fork_image.py
   git commit -m "The image tool on the tree of v0.2.47-wolf.1"
   ```

   The tests must pass there before the image is believed. They compare the fork's Dockerfile with that version's
   upstream Dockerfile and read that version's update switches. A test that fails names what upstream had
   differently; read it before going on.

### Plan, then build

First look at what would be built. This reads the release's feed and its signature and downloads no package:

```sh
python3 tools/fork/fork_image.py plan --release-tag v0.2.48-mbp.rtx.1
```

It prints the image's name, every package with its size, how much disk the build needs, and the build command. It
needs no container engine, so it runs anywhere.

Then build, on a Linux computer with Podman or Docker. Give each release a folder of its own:

```sh
python3 tools/fork/fork_image.py build --release-tag v0.2.48-mbp.rtx.1 --work ~/strata-image/mbp-rtx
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
- `--source DIR` reads the release from a folder in place of the release's own page. The folder's feed must be that
  release's. A feed whose Control package carries another upstream version's number stops `plan` and `build` with
  one line, before anything is downloaded.
- Nothing here pushes an image. The tool has no option for another name.

### The workflow, and what it can push

The same build runs on GitHub: the workflow **Fork image** (`.github/workflows/fork-image.yml`). It asks for the
release tag, and pushes only when "push" is ticked. A run without it builds the image, starts it a few times
without a graphics card, and throws it away. It pushes only from the main branch or from the release's own tag, and
only a name the registry does not have yet. The registry is asked first. When it cannot be asked, or answers
anything but "manifest unknown" (that name is not here), nothing is pushed.

Two things start it:

- **A published mbp.rtx release starts it by itself.** The workflow **Fork image start**
  (`.github/workflows/fork-image-start.yml`) runs when a release is published. When the tag reads `vX-mbp.rtx.N`,
  and the release is not a draft and not a pre-release, it starts Fork image from that tag with "push" on. It does
  nothing else: it checks nothing out, and its only permission is to start a workflow.
- **A person starts it by hand**, on the Actions page or from a shell. Leave `-f push=true` out for a rehearsal:

  ```sh
  TAG=vX-mbp.rtx.N      # the release's tag
  gh workflow run "Fork image" --ref "$TAG" -f release_tag="$TAG" -f push=true
  ```

What the start by itself needs, and where it does not reach:

- **The release's files must be there when it is published.** The build reads the signed feed and downloads the
  Control package right after the publishing. So upload every file to a draft and publish last
  ([FORK.md](FORK.md#releasing-from-the-fork)). The last four mbp.rtx releases were made that way: each one's last
  file was uploaded 2 to 71 seconds before it was published.
- **The release's tag must hold the starter.** GitHub reads the starter from the release's tag. A release whose tag
  was made from a commit without `fork-image-start.yml` starts nothing; start its image by hand.
- **A Wolf release does not start it.** The Wolf workflow publishes with the run's own token, and GitHub starts no
  workflow from what that token does. A Wolf image is started by hand, with the Wolf tag in the command above.
- **A build that fails pushed nothing.** The run is red and the name is still free. Start it again by hand when the
  cause is gone.
- **To stop images from being made by themselves**, disable the starter: `gh workflow disable "Fork image start"`.
  The builder still starts by hand.
- **A new image changes nothing that runs.** A container is started with the name of one release's image. It moves
  to a newer image only when somebody changes that name.

A run reads the workflow file from the branch or tag it is started from, and the tool stops when that checkout is
of another version than the release. So what the workflow can push follows from the three cases above:

1. The tag holds the tool, and with it the workflow: from the tag, at any time.
2. The main branch builds it: from the main branch, and only while main is still of that release's version. After
   the next sync no run can push it. The commit that builds it is then neither main nor the release's tag.
3. The release is older than the tool: never. Its image is built by hand only, and nothing in this repository pushes
   an image that was built by hand.

Every release tagged before this tooling was merged is of the second or the third kind, and the commands above say
which. `v0.2.47-wolf.1` and `v0.2.47-mbp.rtx.1` are of the third.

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

### The tuned DFlash2 drafter (mbp.rtx images)

A drafter is a small second model that guesses the next words, so that the large model answers faster. For some
sizes of Qwen3.8-Flash-Next on some cards the Terminal uses a tuned drafter, a file of 340 MB:
`qwen3.8-flash-next-dflash2.strata1.q4_0-selq4.pack`. The table is `SET_DEFAULTS` in
`terminal/strata_control/drafting.py`. In Strata 0.2.48 it names, for an NVIDIA card, the sizes IQ3_S and
UD-IQ4_XS-v31.

**An image does not find that file by itself.** The Terminal learns the file's address from the update feed (the
feed's `drafters` list), and the feed address in an image is an empty folder. The lookup finds nothing and reports
nothing, and the start goes on without the file, as on a PC that cannot reach the feed. Nothing fails. Where a
drafter is downloaded, it is the standard one, which comes from the model's own host like the weights. In Strata
0.2.48, upstream's notes in that file measure the tuned drafter 2 to 5 percent faster than the standard one on those
sizes.

To run with the tuned drafter, put the file where the Terminal looks before it asks the feed:

```
/data/Strata-data/dflash2/qwen3.8-flash-next-dflash2.strata1.q4_0-selq4.pack
```

That is inside the `/data` volume. Copy the file there once, or mount it at that path. The Terminal checks its size
and SHA-256 against the values it has built in, so a file that is not the right one is passed over. Where to get
it: it is a file of upstream's release, and an installed Terminal that has fetched it keeps it in the `dflash2`
folder of its data folder.

The Terminal's code also reads a direct address of the same file from `STRATA_DFLASH2_TUNED_URL`, which upstream
made for tests and mirrors. The image leaves that switch alone, and the built-in size and SHA-256 still decide.

A Wolf image is not affected: the Wolf train has no Qwen model.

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

Three images were built with this tooling on 2026-12-31, on a Linux PC with an NVIDIA card (Ubuntu 26.04, rootless
Podman 5.7.0, the system's Python 3.14.4 for the tool), and checked without the card. Nothing was pushed.

| Release | Tool commit | Size | Packages the image's own check names |
|---|---|---|---|
| `v0.2.48-mbp.rtx.1` | `8ba4de910` (Strata 0.2.48) | 8.27 GB | the main engine 0.1.97 and eight shape engines |
| `v0.2.47-wolf.1` | `d91ffb987` (Strata 0.2.47) | 3.32 GB | four shape engines, no main engine |
| `v0.2.47-mbp.rtx.1` | `d91ffb987` (Strata 0.2.47) | 8.49 GB | the main engine 0.1.97 and eight shape engines |

- Every build ended with exit code 0. The tool downloaded each package itself and checked it against the signed feed.
  The base image was named by its digest. The Wolf build took under 3 minutes, an mbp.rtx build about 7. A second
  build of the same release from the same work folder took 45 seconds: nothing was downloaded again and Podman took
  every layer but the labels from its cache, so the checks inside the build did not run a second time. The 0.2.48
  image in the table is a third build, made with `--no-cache` from the tool commit named there: it took 3 minutes
  with the packages already in the work folder, and every check inside the build ran again.
- Inside each build that did not come from the cache, the release's own Terminal started, upstream's package check passed for every
  package, the dynamic linker found every library of every package except the graphics driver's own (`libcuda`,
  `libnvidia-*`), which the check leaves out because they come from the host, and `selfcheck.py` ended with
  "selfcheck: ok", run by the Python the Control package brings. It named the signer of each package: the train's
  own key for Glimmer and Cascade-3, upstream's for the rest.
- In each image, with the network off: `strata --version` printed the release's version and ended with 0. `strata
  update`, started with `ALLOW_ENGINE_UPDATE=1`, was refused and ended with 2. A container given another feed address,
  more trusted keys, `STRATA_REQUIRE_SIGNED_COMPONENTS=0` and another components folder printed
  `/opt/strata/no-feed|unset|unset|1|/opt/strata/components`. The Terminal called past the wrapper, without
  `--feed`, read the forced address and ended with 6.
- A plain start without a card ended with 3, after upstream's own message that the container cannot use the card,
  and printed the one line about never updating exactly once.
- The labels name the release, the train, the feed's and the Control's SHA-256, the tool commit and the base image's
  digest. The health check is upstream's `healthcheck.sh`.

What was run, on a Mac, on 2026-12-31, against the two published releases `v0.2.47-wolf.1` and `v0.2.47-mbp.rtx.1`,
from a checkout of Strata 0.2.47:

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

- After the sync to Strata 0.2.48, from a checkout of that version: `plan` read the signed feed of
  `v0.2.48-mbp.rtx.1` and accepted it. The Control package 0.1.100, the main engine 0.1.97 and eight shape engines,
  5.1 GB to download, 8.2 GB unpacked. The same checkout stops with one line for a v0.2.47 tag.
- The tool's files of 2026-12-31 (written on Strata 0.2.48), copied onto the commit of the two v0.2.47 tags as in
  case 3 of "Which commit builds a release": the image tests there gave 113 passed and 1 skipped (the case about a
  switch that 0.2.47 does not have).
- The lookup of the tuned DFlash2 drafter, with the Terminal's own code on a Mac and an empty folder as the feed
  address: it returned nothing and raised no error.
- What Docker 29.10.2 says when `docker manifest inspect` fails, which is what the workflow reads before a push.
  Against a stand-in registry on the same Mac: "manifest unknown" for a 404 that says the tag is not there, "no such
  manifest" for a 404 that says the package is not there, "denied" for a 403, "toomanyrequests" for a 429, and
  "received unexpected HTTP status" for a 500 and a 503. A 401 that offers no way to log in also reads "no such
  manifest", and that answer says nothing about the name. Against ghcr.io, without a login, for a public package of
  another project: "manifest unknown" for a tag it does not have, and the same for a package it does not have. So
  the workflow goes on to push only after "manifest unknown". After "no such manifest", or anything else, it stops.

The workflow ran once on GitHub, on 2027-01-01, started by hand from the main branch (commit `035001c8f`, Strata
0.2.48) for `v0.2.48-mbp.rtx.1` with "push" on. The runner was GitHub's `ubuntu-24.04` with Docker 28.0.4. The run's
own log gives these numbers:

- The whole run took 12 minutes 19 seconds and ended green.
- Freeing disk space took 1 minute 53 seconds. After it the runner had 106 GB free of 145 GB.
- The build took 4 minutes 32 seconds. That includes downloading the packages (5.1 GB) and the checks inside the
  build. After it, with the build context deleted, 98 GB were free.
- The six starts without a graphics card took 10 seconds, and all passed.
- The registry was asked with the run's own token for a name it did not have. It answered "manifest unknown", so
  the push went on. The push took 5 minutes 28 seconds. The registry took every layer.
- The pushed image is `ghcr.io/kingdonb/strata:0.2.48-mbp.rtx.1-cuda13`, digest
  `sha256:d35fcf8cfc8f409647266769f2b73ea3186aa4e3cea1914e6c8d009645c35566`.

What starts runs at a release, looked up on GitHub on 2027-01-01: upstream's workflow `winget-release.yml` listens
for the same event as the starter. In the fork it ran 2 seconds after each of the last three mbp.rtx releases was
published (`v0.2.46-mbp.rtx.1`, `v0.2.47-mbp.rtx.1`, `v0.2.48-mbp.rtx.1`), each time at the release's tag. It did not
run for the two Wolf releases published in the same days.

The tests in `terminal/tests/terminal/test_fork_image.py` cover the rest with throwaway keys and no container
engine: whose feed the build accepts, which package it takes, what it refuses, the work folder, the build context,
the commands given to the container engine, and that the wrappers close the update switches under upstream's
unchanged `entrypoint.sh`. They also run the starter's two steps with a stand-in for `gh`: which tags get past the
first step, and the one request the second step sends.

## Not measured

- A build with Docker. The three builds above were Podman's.
- A start with a graphics card: that a model loads and answers, under Podman, Docker or Kubernetes. The commands
  and the Deployment's list above are put together from upstream's page and from reading the scripts.
- The two commands under "Without a registry".
- **The starter.** No mbp.rtx release has been published since it was written, so it has never run. Not known from
  a run: that the run's own token may start Fork image, that the build then runs at the release's tag, and that
  "push" arrives switched on. If the starter's run is red, its last line names the command that starts the build
  by hand.
- **The workflow's refusals against the real registry.** Its one run pushed a new name. That a name the registry
  already has stops the run before the push was run with a stand-in for Docker only. If the registry ever answers
  something other than "manifest unknown" for a free name, the run stops before the push and prints the answer.
  Nothing is lost then: the image can be built by hand, and the check in the workflow is changed only after the
  answer has been read.
- **A run of the workflow from a release's tag.** No release tag holds the workflow yet; the one run was from the
  main branch. Also not tested: that a run cannot be started from a tag that does not hold the workflow.
- **A Wolf image from the workflow.** The one run built an mbp.rtx image.
- The tuned DFlash2 drafter in an image. That the start goes on without it, and that a file put at the path above
  is taken, are read from the Terminal's code (`ensure_tuned` in `terminal/strata_control/drafting_fetch.py`).
  Neither was run in an image. `STRATA_DFLASH2_TUNED_URL` was not tried at all.
- `STRATA_DELTA_UPDATE=1` in an image. What it does is read from `terminal/setup.py` and pinned by a test; it was
  not run.
- The two ways around the closure under "What is not closed". They are read from the Terminal's code
  (`--feed` before `STRATA_UPDATE_FEED`, and the extra keys file), not run in an image. What a Wolf Terminal takes
  from a feed signed with an added key was not tried either.
- The disk a build needs at its peak, in the work folder and in the container engine's store. The plan's estimate
  was not compared with it.
