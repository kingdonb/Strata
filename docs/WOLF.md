# The Wolf release train

Wolf is a second release train of this fork (kingdonb/Strata). A Terminal installed from it offers, downloads and
starts only models of Western origin. Today that is four families: **Inkling-2-Mini** (Thinking Machines),
**NemoChonk-Nano-95B-A7B** (Mistral AI), **Nemotron-Labs-Cascade-3-30B-A3B** (NVIDIA, Linux CUDA 13), and
**Meta Muse-Glimmer 1.5 30B** (Meta Superintelligence Labs, added with upstream v0.2.38).

The train is named after the Wolf Amendment, the United States rule that bars NASA from bilateral work with China.
The owner's rule for this train uses the same words: **no bilateral coordination**. It is the owner's rule for this
fork. It is not legal advice, and a Wolf release is not a certificate of compliance with any law.

The other train, `-mbp.rtx.N`, is unchanged. It still offers every model upstream does, and the owner still signs it by
hand ([FORK.md](FORK.md#releasing-from-the-fork)).

## What is in and what is out

The test is where the weights came from, not who repackaged them and not what a maker's name sounds like.

- A model made by a Western party is in.
- A model made by a Chinese entity is out, and so is every copy, quantization, fine-tune or adapter made from it, by
  anyone. Taking such weights and publishing something built on them is the coordination the rule excludes.
- A Western party's own work stays usable even when that party also repackages a Chinese model. Its repackaged copy
  is out; its other work is not.
- A model from a third country is not out by default. The owner decides.
- A model whose origin nobody states stays out until the owner decides.

### The rule is about weights, not ideas

Wolf restricts which weights a Terminal offers. It does not restrict where an engine technique was invented. Papers,
algorithms and open-source code from Chinese labs may inform or be used in this fork, subject to their licences, and so
may engine work first done for a Chinese model. The vetting described below applies to weights, not to research. Code
still goes through this repository's usual review and its
[rules on where code may come from](../.github/CONTRIBUTING.md).

The weights themselves, and anything made from them, stay out, as the list above says.

### Weights only from sources the owner has vetted

The owner's rule, 2026-12-20: **no strange candy from strange sources.** Where weights come from matters for more
than their country. Weights can carry a hidden behaviour that wakes only when a certain trigger shows up in the
input, and then does something harmful without saying so. This has been shown to work. A file passed along by a
stranger is the easy way to plant one.

The fork has never trained a model. Every weight it serves comes from a third party, so the question is always which
third parties.

- **In:** the model's maker; upstream Strata's author, who is a maker too; and Western parties the owner has vetted,
  for their own work. Today that is ISTA-DASLab, Unsloth and Inco AI, as the table below says.
- A vetted party's own research and its builds of a Western model are in. Its copies of Chinese-derived weights are
  out: the fork does not download, reproduce or supply them. Its methods, such as ISTA-DASLab's work on how to
  quantize, stay usable even where they were developed on such weights, as anyone's methods do.
- A LoRA, fine-tune, merge or quant from a source the owner has not vetted is out until the owner vets it.
- The fork does not wait for upstream to bring up a model. Nemotron-Labs-Cascade-3 is the first Wolf model brought
  up this way, as Qwen3.6 was on the other train ([CASCADE3.md](CASCADE3.md)).

| Family | Maker | Wolf | Why |
| --- | --- | --- | --- |
| `inkling-2-mini` (every build: Strata's `.strata` packs, ISTA-DASLab's and Unsloth's GGUF) | Thinking Machines, United States | **in** | |
| Inkling's DFlash 2 drafter | Inco AI, Inc., United States (its founders name UC San Diego and NVIDIA on the company's own page); trained for Inkling-2-Mini | **in** | Owner, 2026-12-19 |
| `nemochonk` (Ultra, Compact, ISTA-DASLab's five GSQ-RCO GGUF builds, the picture reader, the DMTP5 drafter) | Mistral AI, France | **in** | Hugging Face only: the two ModelScope mirrors are dropped. The GSQ-RCO builds came with upstream v0.2.42. They are ISTA-DASLab's own work on Mistral's model, so the rule above lets them in |
| `cascade-3` (Nemotron-Labs-Cascade-3-30B-A3B Q4G32 `.c3q` pack quantized from NVIDIA's BF16 weights at `kingdonb/Nemotron-Labs-Cascade-3-30B-A3B-Q4G32-Strata`) | NVIDIA, United States | **in** (Linux CUDA 13) | Owner, 2026-12-20/21. Fork-built sibling engine `strata-cascade3` (`feed.fork_shapes: ["cascade3"]`, [CASCADE3.md](CASCADE3.md)) |
| `glimmer` (Meta Muse-Glimmer 1.5 30B: ISTA-DASLab's GSQ-RCO builds, Unsloth's and Meta's GGUF builds, the DFlash drafter file and the picture reader beside the model) | Meta Superintelligence Labs, United States | **in** (CUDA, HIP, SYCL, Metal) | Owner, 2026-12-22, with upstream v0.2.38 (`strata-glimmer` 0.1.90). Its companion file `dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf` shares a name with Qwen's blocked DFlash2 drafter but is Meta's own, gated by the policy's repo list. Since v0.2.46 the fork builds one Glimmer engine package itself, for NVIDIA cards on Linux with CUDA 13: upstream's engine with the fork's parking fix ([FORK.md](FORK.md)). It is in the feed beside upstream's package for the same cards, with a higher version, so a Terminal takes it; every other system has upstream's package only |
| `qwen`, `swift`, `coder`, `unsloth`, `gyro`, `nvfp4` | all built on Qwen3.8-Flash-Next (Qwen team, Alibaba Cloud) | out | Chinese base, whoever made the build |
| `qwen36`, `qwen4-35b-a3b` | Qwen | out | |
| `ornith` | Ornith AI | out | Derived from Qwen (owner, 2026-12-19) |
| `hy4-flash` | Tencent | out | |
| `ling-3.2-air` | inclusionAI (Ant Group) | out | |
| `deepseek41` | DeepSeek | out | Upstream brought it back in v0.2.39; a Wolf release lists neither the model nor its engine `strata-dsv41` |
| `--images qwen-image` | Qwen | out | |
| The tuned DFlash 2 packs, the MTP layer and the picture reader of Qwen3.8-Flash-Next | made for or from the Qwen base | out | |
| The Kujirachan CHiPS-Abliterated packs of NemoChonk and Muse-Glimmer that upstream 0.2.41 added (every build, GGUF and `.strata`) | Kujirachan, a third party the owner has not vetted | out | Owner, 2026-12-23. The Wolf train filters the family modules' public size lists at their import, so no Wolf Terminal lists, offers, names or plans one. Upstream's own build names and file tables for them stay in the tree: by them the Terminal recognises such a pack on the disk, and leaves it alone (below) |

Where the tree does not state a maker's country, the country above is from the maker's own public pages, read on
2026-12-19. Nothing in upstream's catalog is Korean or Japanese today.

## Installing

Linux and macOS:

```sh
curl -fsSL --connect-timeout 15 --max-time 120 https://github.com/kingdonb/Strata/releases/download/wolf/install.sh -o install.sh && sh install.sh
```

There is no Windows Terminal in a Wolf release yet (the fork builds none), so `install.ps1` stops and says so.

Then, as with any Strata Terminal:

```sh
strata launch --plan --family inkling-2-mini --model sq-15
strata launch --family inkling-2-mini --model sq-15 --yes --no-tui
```

`strata update` on that machine reads the Wolf address from then on. An mbp.rtx or upstream Terminal on the same
machine stays in its own folder, and a Wolf Terminal does not hand over to it. There is only one `strata` command,
though: it starts the Terminal whose installer you ran last.

### Coming from a newer mbp.rtx release

You need this part only when the machine has run an mbp.rtx release on a newer upstream version than the Wolf release,
for example `v0.2.44-mbp.rtx.1` before `v0.2.42-wolf.1`. The Wolf installer then stops, installs nothing and says:

```text
strata: this update source is older than the one already accepted on this computer (its sequence is 168501, the
accepted one is 170001; refusing a replayed feed).
```

This is a safety check, not a fault. Strata remembers the number of the newest release list it has accepted, so that
nobody can pass you an old release as a new one. Both trains share that memory. If you do want the older Wolf release:

1. See what is running, and stop it:

   ```sh
   strata launch --status
   strata launch --stop
   ```

2. Move the remembered number aside. The message above names the folder. It is this one unless you chose another:

   ```sh
   mv ~/.local/share/strata/components/.updates/state.json ~/.local/share/strata/components/.updates/state.json.before-wolf
   ```

   Run no other `strata` command before step 3. `strata update` and `strata launch` can read the newer list again, and
   then its number is back.
3. Run the Wolf installer line from the top of this section.
4. `strata --version` now shows the Wolf release's version.

`strata update --force` does not help here. The file you moved also holds the update history and, if you went back to an
older engine by hand, that choice. Wolf starts without them.

### Engines the other train installed

The two trains sign the engines they build themselves (Cascade-3, and Muse-Glimmer for NVIDIA cards on Linux) with their
own keys, and a Terminal starts only packages signed by a key it trusts: upstream's and its own train's. So after a
switch, the engines the other train installed do not start:

```text
The engine package failed its integrity check, so it was not started: 0.1.98.1 linux-x86_64-cuda: the signature was
made by a key this PC does not trust ('e52bcd0bc55781a9').
```

Nothing is broken and the model files are untouched. From the first release after `v0.2.46`, `strata update` fetches
this train's package in its place, also when it has the same version number.

`v0.2.46-wolf.1` and `v0.2.46-mbp.rtx.1` do not do that yet: they call the engine current, because its version and its
files match the feed. There, stop the model, delete the refused folders, and launch again:

```sh
E=~/.local/share/strata/components/shapes
rm -rf $E/glimmer/engine/* $E/cascade3/engine/*
rm -f $E/glimmer/.updates/state.json
strata launch
```

The launch fetches the engine of the model you start. `strata update` alone does not: with no engine left for a
family it has nothing to update. Engines of the other families are upstream's packages and need none of this. The
first time this happened was the owner's Ubuntu machine on 2026-12-29, going from `v0.2.46-mbp.rtx.1` to
`v0.2.46-wolf.1`.

To go back to mbp.rtx, stop the model and run that train's installer. A newer release needs no extra step:

```sh
curl -fsSL --connect-timeout 15 --max-time 120 https://github.com/kingdonb/Strata/releases/latest/download/install.sh -o install.sh && sh install.sh
```

Coming from upstream's own release needs none of this: its numbers are much lower (170 for v0.2.44).

## What a Wolf Terminal does differently

- **It lists four families.** The Terminal menu, `strata launch`, the MCP tools and setup all read one catalog, and
  the catalog holds only the families the train's policy file names. A new family that upstream adds later is not
  listed until somebody adds it to the policy file: the list is an allow-list. Muse-Glimmer 1.5 came in exactly that
  way with the v0.2.38 sync.
- **It recommends from those four.** Inkling-2-Mini first, then NemoChonk, Cascade-3 and Muse-Glimmer, by what fits
  the computer.
- **It does not offer the third-party packs.** Upstream 0.2.41 added "Kujirachan CHiPS-Abliterated" packs for NemoChonk and Muse-Glimmer, made
  by a party the owner has not vetted. A Wolf Terminal neither lists nor offers one: every size menu, `--model` name, launch plan and scan row
  holds only the sizes the policy lists, and a third-party name answers with the Terminal's ordinary "there is no model called" line. The same
  holds for what setup says: the family's menu words are the train's, and an unsupported GGUF answer keeps upstream's plain words.
- **It offers only the sizes the policy names.** The policy file gives every family two lists: "sizes", the builds of that family a Wolf Terminal
  offers and keeps working, and "sizes_left_out", the ones it leaves out with a reason in a few words. A build the family's own module knows is
  offered only while "sizes" names it, and nothing else of a family's build tables goes unruled: the bake and the self-test compare the two lists
  with the family modules at every release, so a build upstream adds under a new constant is offered nowhere until somebody has ruled on it here.
  An install that already has a build the policy keeps working (an old Unsloth quant, for example) goes on working as it did.
- **It leaves a third party's pack on the disk alone.** Such a pack can reach the machine some other way: a download
  by hand, another Strata on the same computer, a shared folder. The rule has two halves:
  - A pack that the Terminal recognises as coming from a repository the policy does not list is not set up, not
    listed as startable and not started. The Terminal says that it is not part of the release and stops. It does
    not move, change or delete the file.
  - A community file that Strata does not recognise is treated as upstream treats it. The rule does not judge it.

  The Terminal recognises a pack by its file name, from upstream's own tables, or by the folder of the Hugging Face
  cache it lies in, which names the repository whatever the file is called. It asks in setup and in the MCP install
  tool when they are given a file or a folder, in `strata launch --model-path`, in `strata models import` and in a
  scan. In a folder that also holds a pack of the release, it uses that one. `strata serve` and
  `strata tune run --config` ask it of a run config: a config that starts such a pack is refused with exit code 2,
  and the config and the pack stay as they are.
- **It takes nothing out of the Hugging Face cache that it may not download.** Since v0.2.39 Strata copies a file
  from that cache when the computer already holds it, and sends no request. A Wolf Terminal does this only for the
  repositories the policy lists. For any other repository it acts as if the cache did not hold the file, and the
  download that would follow is refused. This holds for every repository the policy does not list, not only for the
  third-party packs.
- **It refuses the others by name.** `--family qwen`, a Qwen size such as `--model q2_0`, and `--images qwen-image`
  stop with exit code 2 and a sentence that names the train. Setup reads the option as upstream's parser does, so a
  shortened `--fam` and a family given twice are refused too. A setup that names no model stops with upstream's own
  "Setup stopped". On a PC, `setup.py --check` shows the computer's parts and then stops with exit code 2 where
  upstream would list its sizes: they are sizes of other models. It points to `strata launch --plan`.
- **It does not start another family's run config.** A config left on the machine by another install is refused by
  `strata serve` with exit code 2, before anything is prepared or moved. The same holds for a config of the train
  that carries another model's picture generation or picture reader, and for a build of the person's own
  (`"custom": true`) on a model the train leaves out.
- **It does not download from elsewhere.** Downloads go through one opener (`strata_control/netpolicy.py`). Under the
  policy that opener refuses the ModelScope hosts, a model-hub file from a repository the policy does not list, and
  a GitHub release file whose name the policy does not list. A refused download is said once on the error output.
  Two tools fetch by themselves, `tools/quantscope.py` and `tools/local_delta.py` (it plans a delta update of a model
  file; new in upstream v0.2.48): each asks the same rule before every address. The file
  inspection tool (`tools/strata_inspect.py`, `setup.py --inspect`) is off.
- **One family's own commands are off.** `strata drafting` plans and fetches only Inkling's drafter. For another
  family it stops with exit code 2. `strata models update`, `strata models move-to-main` and setup's matching
  switches belong to Qwen4 and are refused.
- **Its MCP server speaks for the four families.** The instructions, the tool descriptions and the install tool's
  choices name only them. A model of another family left on the disk is listed apart, under
  `not_run_by_this_release`, and is not started. It can still be removed.
- **It reads its own feed.** The feed's channel is `wolf`, not `stable`. A Wolf Terminal refuses upstream's feed and
  the mbp.rtx feed, and those Terminals refuse the Wolf feed, by key and by channel.
- **It does not need the main `strata` engine.** Every family has its own engine program, so the feed lists only
  the `inkling2`, `nemochonk` and `glimmer` engines — upstream's own packages with upstream's signatures — and the
  fork's own two: the `cascade3` package, and its build of `glimmer` for NVIDIA cards on Linux. Muse-Glimmer's DFlash drafter file and its picture reader come beside the model
  from the repos the policy names; `strata drafting` stays Inkling-only.

`python -m strata_control.train_policy --show` (from the Terminal's folder) prints the policy in force.
`--selftest --expect wolf` exits 0 only when the release is whole. It checks that each hooked file carries its
line and still has the functions the hook changes, and then it tries the behaviour offline: the catalog, the
refusals of setup and of the server, the address rule, `strata drafting`, and the MCP texts. It does not check
the key, the feed address or the channel; the release audit does that.

A policy file that cannot be read stops the Terminal with one line and exit code 1. It does not fall back to
upstream's behaviour.

### Limits of the filter

**This is a filter, not a lock.** The policy file sits on the person's own disk, and upstream's tools remain free
software. Somebody who wants another model can install another Strata. Wolf promises what a person *receives* by
following the normal commands, not what a determined owner can do to their own machine. A pack on the disk is
recognised by its name and its place, so renaming the file defeats the recognition.

Known gaps, left on purpose or not closed yet:

- **A third party's NemoChonk pack that somebody downloaded by hand can pass for the official one.** On Hugging Face
  the Kujirachan packs have the same file names as the official packs and exactly the same size. Only Strata's own
  download gives them another name. While the file lies in the Hugging Face cache, its folder names the repository
  and the Terminal refuses it. In any other folder it has our name and our size, and this check does not see it: a
  Terminal that is given the file or its folder (`--gguf-dir`, `--model-path`) uses it as the official pack. It does
  not compute the SHA-256 of a file of 38 or 51 GB there. An install by name does: `--model Ultra` checks a pack that
  is already in Strata's own models folder against the official SHA-256. The owner's rule is the same for a file by
  hand: it is out until the owner vets where it comes from. To be sure of one, compare its SHA-256 with the one in
  `FILES` of `strata_control/nemochonk_family.py`.
- The package leaves out DeepSeek's `dsv41-sources.json`, and upstream's `dsv41_family.sources_doc()` answers
  "released" when it cannot read that file. This changes nothing today, because the family is refused by its id
  everywhere.
- The address rule judges model hubs and GitHub. A weights file on another host passes. So does a repository
  address with no owner in it.
- A scan lists every file of the Terminal that opens a connection by itself, and each one is reviewed by hand
  (`train_policy.DIRECT_FETCH_REVIEWED`). The scan knows the usual Python calls. It does not see a third-party
  client or a download program started as a process.
- The server on the scripted test engine (`--engine mock`) loads no model, and its config is not judged by family.
  The release's own smoke test needs that. An image generation section in such a config is still refused.
- Some of upstream's words still name other models, or speak for the main engine: the `--help` texts of `setup.py`
  and `strata launch`, one line of the Terminal's "build of your own" screen, setup's warning on an ARM64 Linux PC
  (the train builds no Terminal for one), and parts of the shipped launch guide (the sizes of the draft layer and
  the picture reader, the Tuning and Advanced steps). The bake rewrites the guide's example commands and the option
  rows that named other models, and stops on any `--family` command for another model; other prose is not checked.
- On a PC with an NVIDIA or AMD card, setup's first step judges RAM by the main engine's smallest size (32 GB).
  That is upstream's flow and it is kept. A Wolf Terminal says whose figure it is and points to
  `strata launch --plan`. Inkling-2-Mini's smallest build, SQ-10, is 10.47 GB. Below upstream's figure, `--yes`
  alone stops, and `--model NAME --yes` goes on.
- `strata launch --plan` with no size named picks one model of the release, Inkling-2-Mini first. To have
  NemoChonk judged, name it: `--family nemochonk --model Ultra`.
- When the installed engine is for another make of graphics card, upstream's sentence says "download the AMD
  version from" the releases page. A Wolf Terminal names the Wolf release's page there, but that page holds no
  package per card: run the installer again, and the Terminal fetches the engine for the card.
- A stop that the train adds in `setup.py` prints one line and exits. With `--output jsonl` it sends no error
  event, except the stop for a setup that names no model.
- An Inkling run config that names the main engine program is refused. Upstream would repair it. Run setup again.

## Making a release

### When to cut a Wolf release (owner policy, 2026-12-21)

**Do not cut a `wolf` tag automatically on every upstream release or every `-mbp.rtx.N` release.**

- **Only publish a `vX-wolf.N` tag when there is a substantive user-facing improvement for Wolf users:** a
  measurable performance gain on a Wolf model (`inkling-2-mini`, `nemochonk`, `cascade-3`), a new Wolf model, a
  meaningful feature, or an important bug/security fix.
- **Aim to average no more than two Wolf releases per week** (going forward; earlier releases do not count against
  the cap). Avoid shipping a Wolf release every day: even when substantive improvements land, hold and batch them so
  every Wolf release delivers genuinely stunning, user-visible gains rather than small daily bumps.
- **Skip `wolf` when changes are foundational or affect only non-Wolf models.** For example, upstream `v0.2.37`
  brought major Qwen4-35B-A3B speedups (which Wolf does not offer) and zero code changes to Inkling or NemoChonk, so
  `v0.2.37-mbp.rtx.1` shipped without a matching `v0.2.37-wolf.1` tag.
- **Write plain-language (ELI5 / executive-level) release notes every time.** State clearly at the top what a person
  actually gains by updating. If a release is maintenance-only or incremental with no measurable speed gain, say so
  frankly so users have accurate expectations.
- **Always live-verify `-mbp.rtx.N` on `chudmax` first** before cutting a Wolf tag from the same commit.

Merge to `main` first, and get our Mac ready to build ([MAC_RUNNER.md](MAC_RUNNER.md)). Then push a tag. That is the
whole release:

```sh
git tag v0.2.35-wolf.1 <commit on main>
git push fork v0.2.35-wolf.1
```

- The tag is `v<upstream version>-wolf.<N>`, with N from 1 to 499. The version must be the tree's own, and the
  tagged commit must be on `main`.
- **Push one Wolf tag at a time and wait for its run to finish.** GitHub keeps one waiting run per group. A third
  release pushed while one runs and one waits cancels the waiting one, and its tag then has no release. Such a tag
  is not run again: push the next N.
- An N that does not follow the last release is a warning, not a stop.

The workflow "Fork Wolf release" (`.github/workflows/fork-wolf-release.yml`) then, with nobody at a keyboard:

1. **Plan.** Reads the tag. Stops when the tagged commit is not on `main` or when the Wolf public key file is not
   in the tree.
2. **Tests.** Runs the train's three test files in a checkout that is not baked. A release waits for them.
3. **Control and the fork's two engines**, in parallel:
   - Control (Linux x86_64 and macOS arm64): bakes the checkout for the train, runs the policy's self-test, builds and
     smoke-tests the Terminal, packs it as a Control package, and runs the self-test again inside the packed archive.
     We build the Mac package on our own Mac: before pushing the tag, set repo variable `WOLF_MAC_RUNNER=self` and
     stand up the ephemeral self-hosted Mac runner ([MAC_RUNNER.md](MAC_RUNNER.md)). Without that the job asks for
     GitHub's `macos-15`.
   - `Engine / cascade3 (linux-x86_64 CUDA 13)`: builds `strata-cascade3` inside `nvidia/cuda:13.0.2-devel-ubuntu24.04`
     via `tools/fork/cascade3_release.sh` (multi-arch `sm_75;80;86;89;120`), verifies with `package_engine.py --verify`
     and `binary_deps.py`, and uploads the engine artifact.
   - `Engine / glimmer (linux-x86_64 CUDA 13)`: builds `strata-glimmer` with upstream's own builder through
     `tools/fork/glimmer_release.sh`, in the same container. The script stops when the source lacks the fork's parking
     fix, numbers the engine one part above the engine source (0.1.98 gives 0.1.98.1), and upstream's builder checks
     the finished package. It compiles for six card generations and is the longest job of a run. A rehearsal builds
     it too, and packs neither engine.
4. **Sign and publish.** It checks upstream's signed feed of the same version against upstream's key and copies the
   carried engine shapes (`inkling2`, `nemochonk`, `glimmer`), signs and packs the fork's `cascade3` engine and its
   `glimmer` build with the Wolf key, signs the feed, and removes the key file. A packed Terminal must accept the feed,
   and `fork_release.py audit` checks channel, sequence, key, every address and name, carried entries, the fork's own
   engines (`feed.fork_shapes`, `feed.fork_builds`) and the baked Control archives. Of an engine of the fork's own it
   checks that the archive is in the folder with the size and SHA-256 the feed gives. Of the fork's build of an
   engine upstream has too it also checks that it is a build the train names, that its number is the engine
   source's with one more part, and that this is above upstream's package for the same card.
5. Only then it publishes: the rolling release `wolf` is made if it is missing, the tag's own release is
   published, and the rolling release is brought up to date, the feed and its signature last.
6. The last step fails if GitHub shows a Wolf release as the repository's latest.

More to know:

- A Wolf release is never marked "latest". The mbp.rtx installers and `strata update` read the repository's latest
  release, and those machines do not trust the Wolf key.
- **Rolling `wolf` ordering on GitHub Releases:** GitHub's Releases page does not sort by `published_at`. It sorts
  first by `created_at` UTC calendar day descending (for a lightweight tag, `created_at` is the tagged commit's
  timestamp), and within the same UTC day by `tag_name` — SemVer tags (`v0.2.36-*`) always appear above non-SemVer
  tags like bare `wolf`, and prerelease suffixes sort alphabetically (`-wolf.3` above `-wolf.12` because `'3' > '1'`,
  and `-wolf.*` above `-mbp.*`). Deleting and recreating the `wolf` release before pushing a new `vX-wolf.N` tag is
  safe (`The rolling release exists` recreates it automatically) and refreshes its `"released X ago"` display, but
  on the same day `wolf` will still sit below same-day `v0.2.36-*` SemVer releases in the sidebar. Regardless of
  sidebar position, `https://github.com/kingdonb/Strata/releases/download/wolf` always serves the current files.
- **The tag's own release is the record.** Once it is published, a later run for the same tag changes nothing in
  it: the run takes the record's files, checks them again and puts them on the rolling release. A fix needs the
  next N.
- While the rolling release is brought up to date, an install can stop at the checksum or at the signature. It
  never installs something unsigned. Each upload is tried three times. If the step still fails, run the publish
  job again.
- A second release on the same upstream version carries the same package numbers, as on the other train. A machine
  takes it by running the installer again.

### The container image

After a release is published, a container image of it can be built for NVIDIA cards on Linux:
`ghcr.io/kingdonb/strata:<version>-wolf.<N>-cuda13` ([FORK_IMAGE.md](FORK_IMAGE.md)). It holds that release's
Terminal, with the Wolf policy, and the engines its feed names. It never updates itself, and a Wolf image never has
a `latest` tag. A Wolf image is started by hand. Publishing a Wolf release starts no build: only an mbp.rtx release
does that ([FORK_IMAGE.md](FORK_IMAGE.md#the-workflow-and-what-it-can-push)).

### Where a release lives

| What | Where |
| --- | --- |
| The address installers and `strata update` read | `https://github.com/kingdonb/Strata/releases/download/wolf` (a rolling release at the fixed tag `wolf`) |
| The record of one release | the GitHub release of its own tag, `v<version>-wolf.<N>`, with the same nine files |
| Feed channel | `wolf` |
| Feed sequence | upstream's × 1000 + 500 + N (v0.2.35-wolf.1: 160 × 1000 + 500 + 1 = 160501) |
| Feed members | `control` and `shape_engines`; no `engine`, `drafters`, `models`, `dsv41` or `app` |
| Keys a Wolf Terminal trusts | upstream's `5d1bc23abbeffd0d` (each engine package carries its signature) and the Wolf key; never the mbp.rtx key `e52bcd0bc55781a9` |

The mbp.rtx train uses upstream's × 1000 + N. The two trains do not share a number as long as an mbp.rtx N stays
below 500 on one upstream version.

### The key, and who can release

The mbp.rtx key never leaves the owner's machine. Wolf is different on purpose (owner, 2026-12-19): its key sits in
GitHub so that a tag is enough. It is a **separate key**, so that what a tag can sign is only the Wolf feed.

One-time setup, by the owner, in this order and before the first tag:

1. Make the pair, outside any checkout: `python tools/packaging/feed_tool.py keygen --out KEYDIR`.
2. Commit the public half as `tools/packaging/fork/wolf-feed-key.pub.json`. A release stops in its plan without it.
3. In the repository's settings, create the environment `wolf-release` and limit its deployment tags to
   `v*-wolf.*`. Do this before step 4.
4. Add `WOLF_FEED_KEY` as a secret **of that environment**, not of the repository: the text of
   `KEYDIR/feed-key.json`, as it is or in base64.
5. Optional and recommended: a tag ruleset that limits who may create tags `v*-wolf.*`. Keep it to that pattern,
   or let the workflow's token create and move the tag `wolf`. If the workflow may not create `wolf`, the first
   release stops before anything is published. If it may not move it later, the run prints a warning and the
   release stands, because installs read the release's files, not the tag.

Nobody has to make the rolling release by hand: the first release makes it.

What that means:

- **Whoever may push a tag `v*-wolf.*` may release.** That person can also change the workflow in the tagged commit,
  so the right to push such tags is the right to use the key.
- **The lock is the environment's tag rule.** Only the publish job names the environment, and this workflow gives a
  rehearsal no environment and no secret. But that keeps the key from a branch only while the environment is
  limited to `v*-wolf.*` and the secret is an environment secret. Without the rule, any workflow file on any branch
  can name the environment and read the key. Nothing in the repository can check that setting.
- The publish job writes the key to the runner's temporary folder, checks that it is the train's key, signs once,
  and removes the file in a step that runs even when signing fails.
- Every action the workflow uses is pinned to a full commit id (looked up on GitHub on 2026-12-20).
- If the key is ever in doubt: make a new pair, commit the new public half, replace the secret, and release. Wolf
  Terminals installed before then keep trusting the old key until they are installed again.

### Rehearsal

A push to a branch named `wolf-release/...`, or a run of the workflow by hand, is a rehearsal. It builds and checks
with a throwaway key made in the run and publishes nothing; the release folder is kept as an artifact for one day.

- A rehearsal is always number 0. A tag given by hand must end in `-wolf.0`.
- It builds for Linux only unless the run asks for the Mac ([MAC_RUNNER.md](MAC_RUNNER.md)).
- Its packages trust upstream's key and the throwaway key. The secret half of that key is an artifact of the run,
  so anyone who can read the run can sign with it. **Never install a rehearsal's packages** and never upload them
  to a release. They are named `wolf-rehearsal-...` so they cannot be taken for a release's.
- It runs none of the steps that talk to GitHub's releases. Those are tested against a stand-in for `gh`. The first
  release is their first run on GitHub: watch it.

## How it is built

The tree stays upstream's. A source checkout, and a build without `--train`, are exactly what they were. Everything
Wolf-specific is one of these:

| File | What it is |
| --- | --- |
| `tools/fork/trains/wolf.json` | How the release is built and what its feed may name |
| `tools/fork/trains/wolf.policy.json` | What a Wolf Terminal may offer, fetch and start. The bake copies it to `terminal/strata_control/train_policy.json` |
| `terminal/strata_control/train_policy.py` | Reads the policy file. With no file it does nothing. With a broken file it refuses to run |
| `tools/fork/fork_release.py` | `bake --train wolf`, `carry --train wolf`, `sequence --train wolf`, `tag`, `plan`, `audit`, `notes`. It reads no private key and uploads nothing |
| `.github/workflows/fork-wolf-release.yml` | The release and the rehearsal |
| `terminal/tests/terminal/test_fork_train_policy.py`, `test_fork_wolf_release.py`, `test_fork_wolf_e2e.py` | The tests |

`bake --train wolf` writes into the build's checkout, never into the repository:

- the Wolf address in place of `releases/latest/download`, and the channel `wolf` in place of `stable`;
- the trusted keys: upstream's and Wolf's;
- the policy file;
- one line in each file of `train_policy.HOOK_SITES`, which calls `train_policy.hook(...)`. The line goes at the
  end of the file, or right before its `if __name__ == "__main__":` line. These are upstream's files, 20 today, and
  the line is the only change to each:
  - in `strata_control/`: `retired.py`, `models.py`, `model_scan.py`, `netpolicy.py`, `hy4_gguf.py`,
    `glimmer_family.py`, `nemochonk_family.py`, `discovery.py`;
  - in `strata_cli/`: `handover.py`, `drafting_cmd.py`, `tier_update_cmd.py`, `route_move_cmd.py`,
    `launch/custom.py`, `launch/catalog.py`, `launch/adopt.py`;
  - `setup.py`, `serve/server.py`, `tools/strata_mcp.py`, `tools/quantscope.py`, `tools/strata_inspect.py`,
    `tools/local_delta.py`;
- the data switches: Qwen4 and Ling marked not released with no sources, Hy4 with no sources, NemoChonk on Hugging
  Face only. The third-party packs of NemoChonk are marked not released with no sources, and the third party's
  repository names are blanked in Muse-Glimmer's file. The Terminal still recognises those packs: the names it
  compares with are in upstream's program files, not in the data;
- the package's data files: every file of `terminal/data` needs a ruling in `wolf.json`, to keep it, remove it or
  switch it. The Qwen-derived files are removed (`experimental-speed-projection/`, the `expert-profile*.bin` and
  `draft_vocab*.bin` files, `qwen4_strp_ranks.bin`). A file with no ruling stops the bake;
- the example commands and option rows of `docs/TERMINAL_LAUNCH.md` that named other models, and the example in
  `strata install --help`, rewritten for the train's models (`package.replace` in `wolf.json`: each old text must
  be in its file exactly once, and a Python file must still compile afterwards);
- the releases page a Terminal names (`RELEASES_URL` in `strata_control/engine_component.py`): the Wolf release's
  own page, not the repository's whole list, where the other train's installers come first.

The bake reads every place it edits first, and stops without writing when one has changed. A bake of a checkout
that is already baked is an error.

### After an upstream sync

What stops by itself, so no release is published:

- a function or a literal that a hook or the bake depends on was renamed or moved: the bake or the self-test fails;
- a new file in `terminal/data` with no ruling: the bake stops;
- a key that the bake writes in a `*-sources.json` file was renamed: the bake stops;
- a guide line the bake rewrites was reworded, or a new `--family` command for another model appeared in a shipped
  guide: the bake stops;
- the line that names the releases page moved, or a second one appeared: the bake stops;
- a new reader of the feed that names no channel, in a file the bake touches: the bake stops;
- a size of one of the train's families that the policy offers which upstream's module no longer has, or a build of a
  family's module that the policy neither offers nor leaves out: the bake stops and the self-test fails, and both name
  the build and the family.

What needs a person:

- **A new family.** It is not offered until it is in the policy file, so nothing leaks. Somebody has to rule on it.
- **A new way to fetch or start a model** that goes around the hooked functions. The scan for direct connections
  and the tests catch the usual forms, not every one. Read the sync's diff for new download and start paths.
- **New words.** A new help text or guide line that names another model is not caught.

After each sync: run the three test files, rule on the sizes the size stop names (add them to "sizes" or
"sizes_left_out" in the policy file), then a rehearsal, and read the rehearsal's release notes.

### Adding or removing a family

1. Check the lineage of every file the family downloads: the model, its drafter, its picture reader, its tokenizer.
2. Add the family to `wolf.policy.json` (id, shape, engine programs, the repositories it downloads from) and its
   shape to `wolf.json`.
3. Run the three test files, then a rehearsal.
4. Record the owner's decision in the table above.

## What was checked, and what was not

Checked on an M2 MacBook (macOS arm64, Python 3.15.2) on 2026-12-20, in a scratch copy with the network blocked:

- The three test files pass: 95 tests of the policy, 129 of the release tool and the workflow, 30 end to end. With
  the repository's workflow, acquisition, debugger, key and config checks beside them the run was 295 passed and 2
  skipped (the two skips are upstream's on a Mac).
- Inside those tests: a real `bake --train wolf` of a copy of the tree with a throwaway key; the self-test in that
  copy and again inside a packed Control archive; `carry`, `build-feed --channel wolf`, `verify-feed`, the audit and
  the notes on upstream's saved v0.2.35 feed; and the real `setup.py`, `strata.py`, `serve/server.py` on the
  scripted engine and the MCP server, started as programs in the baked copy.
- The publishing steps of the workflow, run as shell text against a stand-in for `gh`.
- A bake without `--train` gives the same bytes as before this change (compared with the tool of the commit before).
- The Wolf Python files compile under Python 3.9.
- Small deliberate breaks of the guards were tried in scratch copies. Each one was noticed by a test.

Checked on GitHub on 2026-12-20:

- **One rehearsal passed**, on Linux x86_64 with Python 3.12, from a branch `wolf-release/...`. It ran the three
  test files, baked the checkout, ran the self-test, built a real Terminal package (94 MB) and smoke-tested it,
  packed it, fetched upstream's live v0.2.35 feed, carried the two engine shapes, signed with a throwaway key,
  passed the audit, and the packed Terminal accepted the feed.
- The repository's own checks ran the three test files on Linux and on Windows. The first run found three faults,
  now fixed: the policy module named a model host in its self-test, which an upstream test forbids for a module
  the running Terminal loads; and two tests did not hold on Windows.

Checked on 2026-12-26, with the published `v0.2.44-mbp.rtx.1` and `v0.2.42-wolf.1`:

- **Switching trains with the installers**, in an empty home folder on Ubuntu x86_64 and on an M2 MacBook: mbp.rtx
  installed; Wolf refused with the message above, and mbp.rtx still worked; `state.json` moved aside; Wolf installed and
  `strata update --check` read the Wolf list; the mbp.rtx installer took the machine back. No model was started there.
- **The same switch on the owner's Ubuntu machine**, which had taken 0.2.44 with `strata update`. `strata` starts Wolf
  0.2.42 there although the newer Terminal is still on the disk, and that Wolf Terminal serves Muse-Glimmer (IQ3_XXS,
  NVIDIA RTX 5060 Ti 16 GB). The model file was already on the machine.

Checked on 2026-12-29, with the Glimmer build job (pull request 292):

- **One rehearsal passed** on GitHub from the branch `wolf-release/glimmer-engine`, on upstream v0.2.46. The new job
  built `strata-glimmer` 0.1.98.1 for NVIDIA cards on a hosted Linux runner in 14 minutes: 775 MiB in the folder, the
  same as the build made by hand for `v0.2.46-mbp.rtx.1`, and the package check passed. The audit passed and the
  notes named who built each engine. A rehearsal packs no engine, so signing and packing that package with the Wolf
  key has not run yet: the first release does that.
- **The same engine source on a card**, as the mbp.rtx package: a chat of 33,574 tokens came back from memory in
  under 5 seconds and wrote at 58 tokens per second, the speed and the answer of a chat that never left the card
  (NVIDIA RTX 5060 Ti 16 GB). The package the Wolf workflow builds has not been run on a card.

Not checked yet:

- Going back to mbp.rtx on a machine that chose an older engine by hand, or with models in use.
- The carried Mac engines for the two shapes are upstream's packages; the fork has not run them.
- No model has been served by a Wolf Terminal on a Mac.
- The environment's tag rule and the secret are settings of the repository. Nothing here can test them.
