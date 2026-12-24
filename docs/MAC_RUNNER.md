# Mac runners in the kingdonb fork

The fork keeps its Mac build alive, because the Mac is where it started. But nobody runs it day to day, and GitHub's
macOS runners are the scarcest part of CI: on 2026-12-08 the release build's Mac job was cancelled for lack of capacity
twice in one morning. So the fork uses a Mac runner for one thing only, the macOS Control package of a release, and
never for routine checks. This page says what runs where, and how to stand up and tear down the owner's own Mac as a
runner.

**Our practice since 2026-12-24: releases of both trains build their Mac package on our own Mac**, as the
`strata-runner` user, from the start and not only when GitHub is busy. A project that ships for the Mac usually has one
at hand, and that one needs no queue. `v0.2.41-wolf.1` showed it: its Mac job sat in GitHub's queue until the release
was moved to our Mac, and then it was published within minutes. The same goes for a private fork, where GitHub bills
Mac minutes at a higher rate than Linux ones. The workflows are unchanged: `macos-15` is still their default, so the
switch below is a step of each release.

## What runs on a Mac

| Workflow | Mac job | In this fork |
|---|---|---|
| Fork release build (`fork-release-build.yml`) | Control / macos-arm64 | **Runs.** Each release needs it. `mac_runner` picks GitHub's `macos-15` (the default) or the owner's Mac (`self`). |
| Fork Wolf release (`fork-wolf-release.yml`) | Control / macos-arm64 | **Runs on a tag push** `vX-wolf.N`, on GitHub's `macos-15` by default, or on the owner's Mac when repo variable `WOLF_MAC_RUNNER` is set to `self` (PR #127). A rehearsal (a `wolf-release/...` branch or a run by hand) builds for Linux only, unless the run by hand sets `mac`. |
| Checks (`check.yml`) | macOS / Python terminal/tools/, macOS / host | Off. Upstream marks this job as reporting, not blocking. |
| Backend compile checks (`backends.yml`) | Metal strata | Off. |
| Metal build (`metal-build.yml`) | metal-link | Off. |

Since 2026-12-22 these three workflows are also disabled as a whole in the repository's settings
([FORK.md](FORK.md), "CI in the fork"), so the line below only matters while one of them is enabled again.

"Off" is one line in each of upstream's files, which upstream ignores:

```yaml
if: ${{ github.repository_owner != 'kingdonb' || github.event_name == 'workflow_dispatch' || vars.FORK_MAC_CI == 'on' }}
```

To run a Mac check anyway: start its workflow by hand (Actions, the workflow, "Run workflow"), or set the repository
variable `FORK_MAC_CI` to `on` for a while (Settings, Secrets and variables, Actions, Variables) and remove it after.
On a sync with upstream, keep this line in each of the three jobs.

The release build no longer runs on a tag push either. The release is built before it is signed and tagged, so the
build a tag started was a second one that nothing used. The Wolf train is the other way round: its tag is what starts
the one build ([WOLF.md](WOLF.md)). When GitHub's Mac runners are busy a Wolf release waits or fails; nothing is
published until every package is built, so run it again.

## The owner's Mac as a runner

How we build the Mac package of a release. It runs one job and then removes itself (an *ephemeral* runner), so
nothing stays registered between releases.

**What the first tries found (2026-12-08):**
- `actions/setup-python` doesn't work on this runner. Its macOS Python is an installer package that writes to
  `/Users/runner/hostedtoolcache` and installs with `sudo`. GitHub's own Macs allow that; the runner user here must
  not. The job asked for a password in the runner's terminal, then failed with "strata-runner is not in the sudoers
  file". So on this runner the release build installs Python 3.12 with `uv` into the job's own folder instead, with
  no sudo. **Never give `strata-runner` sudo** to make a job pass.
- The runner user's PATH can include folders from the owner's shell setup (here `/Users/yebyen/.orbstack/bin`). The
  job is denied access to them, as it should be, and the log shows a harmless "permission denied" for each.

### Rules

- **Never run it as the owner's own macOS user.** The feed's signing key is on this Mac. A runner runs whatever the
  workflow file on the dispatched branch says, so it must not be able to read the owner's home folder. Use a separate
  standard (not administrator) user, `strata-runner`, and check that the private key is closed to others:
  `ls -l ~/STRATA-KEYDIR/feed-key.json` must show `-rw-------` (it did on 2026-12-08; the folder itself is 0755, so
  the key file's own mode is what protects it). `chmod 700 ~/STRATA-KEYDIR` closes the folder too.
- **Only while a release is being built.** Stand it up, dispatch the release, let it finish, check that it is gone.
  Don't install it as a service (`svc.sh`): a service would come back on every boot.
- **It is heavy work on the owner's laptop.** Building and smoke-testing the Terminal takes a few minutes at full CPU.
  Do it when the owner has said now is fine, and run it with `nice`.
- **The repository is public.** In Settings, Actions, General, set the approval for fork pull request workflows
  to "Require approval for all external contributors", so a stranger's pull request can't start a job
  that names this runner's labels while it is up.

### Once: make the runner user and install the runner

1. System Settings, Users & Groups: add a Standard user `strata-runner`.
2. As `strata-runner` (`su - strata-runner` from an administrator account, or log in as it), download the runner
   for macOS arm64 from [actions/runner releases](https://github.com/actions/runner/releases). Check its SHA-256
   against the one in that release's notes, then unpack it into `~/actions-runner`.

### Each release: stand it up

1. As the owner, write a 1-hour registration token to a temporary file (avoid shell `!` inside double quotes in zsh, and avoid copying two commands in a row over the clipboard):

```bash
env -u GITHUB_TOKEN gh api -X POST repos/kingdonb/Strata/actions/runners/registration-token -q .token > /tmp/sr-tok && chmod 644 /tmp/sr-tok
```

2. As `strata-runner`, in `~/actions-runner`, clear any stale registration, register as ephemeral, and start it:

```bash
T=$(cat /tmp/sr-tok) && rm -f .runner .credentials .credentials_rsaparams && ./config.sh --url https://github.com/kingdonb/Strata --token "$T" --name "mbp-$(date +%Y%m%d)" --labels strata-fork-mac --ephemeral --unattended && nice -n 10 ./run.sh
```

Remove `/tmp/sr-tok` right after `./config.sh` succeeds. If `./config.sh` ever registers without the custom label (e.g., line-wrapped paste), you do not need to reconfigure — add the label directly via API:

```bash
RID=$(env -u GITHUB_TOKEN gh api repos/kingdonb/Strata/actions/runners --jq '.runners[0].id')
env -u GITHUB_TOKEN gh api -X POST "repos/kingdonb/Strata/actions/runners/$RID/labels" -f 'labels[]=strata-fork-mac'
```

The runner gets the labels `self-hosted`, `macOS`, `ARM64` and `strata-fork-mac`; both release workflows ask for all four. Note: if a job was already queued before the runner came online, GitHub's matcher can take ~1–2 minutes before assigning it.

#### Dispatching `Fork release build` (`mbp.rtx`) on the self-hosted Mac

```bash
env -u GITHUB_TOKEN gh workflow run "Fork release build" --repo kingdonb/Strata --ref main -f mac_runner=self
```

**Faster local fallback for `mbp.rtx` (no runner registration needed):** because `mbp.rtx` is signed locally on the owner's Mac anyway, if `Control / linux-x86_64` already passed in CI and `Control / macos-arm64` is stuck in GitHub's Mac queue, download `fork-control-linux-x86_64` from that CI run, build `macos-arm64` locally in a scratch checkout using `uv venv --python 3.12` + the exact four commands in `.github/workflows/fork-release-build.yml` (`fork_release.py bake .`, `package_terminal.py --target darwin-arm64 --commit <40-char-sha>`, `smoke_terminal.py`, `feed_tool.py pack-control --platform macos-arm64 --url-prefix=`), and cancel the queued GitHub Mac job. Measured ~40 s on the M2 MacBook.

#### Running `Fork Wolf release` (`vX-wolf.N`) on the self-hosted Mac

Because Wolf releases trigger on a tag push (not `workflow_dispatch`), switch the Mac runner via a temporary repository variable before pushing the tag:

```bash
env -u GITHUB_TOKEN gh variable set WOLF_MAC_RUNNER --repo kingdonb/Strata --body self
```

Stand up `strata-runner` (steps 1–2 above), push the `vX-wolf.N` tag, and once `Control / macos-arm64` succeeds, immediately delete the variable so future runs default back to GitHub's `macos-15`:

```bash
env -u GITHUB_TOKEN gh variable delete WOLF_MAC_RUNNER --repo kingdonb/Strata
```

**If the tag was pushed before the variable was set**, the Mac job waits for GitHub's `macos-15`, and setting the variable
does not move a job that is already queued. Do not push another tag. As long as nothing is published, cancel the run, set
the variable, and run the same run again; the jobs that had passed are kept (done for `v0.2.41-wolf.1`):

```bash
env -u GITHUB_TOKEN gh run cancel RUN_ID --repo kingdonb/Strata
env -u GITHUB_TOKEN gh variable set WOLF_MAC_RUNNER --repo kingdonb/Strata --body self
env -u GITHUB_TOKEN gh run rerun RUN_ID --failed --repo kingdonb/Strata
```

Then stand up `strata-runner`.

### Tear it down

After its one job, an ephemeral runner removes itself, and `run.sh` exits. Check that none is left (and if a runner was registered without `--ephemeral`, stop `./run.sh` with `Ctrl+C` and remove it with `gh api -X DELETE repos/kingdonb/Strata/actions/runners/<ID>`):

```bash
env -u GITHUB_TOKEN gh api repos/kingdonb/Strata/actions/runners -q '.runners[] | "\(.id) \(.name) \(.status)"'
```

If one is listed (the job never came, or `run.sh` was stopped), remove it. As the owner, get a removal token:

```bash
env -u GITHUB_TOKEN gh api -X POST repos/kingdonb/Strata/actions/runners/remove-token -q .token
```

Then as `strata-runner`, in `~/actions-runner`:

```bash
./config.sh remove --token TOKEN
```

Finally, as `strata-runner`, delete `~/actions-runner/_work` to free the space the build used.
