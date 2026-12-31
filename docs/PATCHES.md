# Patch catalog

Fixes and ideas from this fork that upstream Strata can use. Take one, take none; each stands on its own.

Every fix here sits on upstream **v0.2.44** and is two commits: a test that fails, then the change that makes it pass. Its page has upstream's
pull request form filled in: what was wrong, how to see it, what was run and what was not.

**Against upstream v0.2.47** (`tools/fork/offers.py`, 2026-12-30; the same answer as against v0.2.45 and v0.2.46): twelve of the seventeen still apply as they are. Five touch lines upstream
changed and have not been cut again yet: `count-picture-tokens`, `glimmer-thinking-untrimmed`, `model-delete-guards`,
`nemochonk-tool-limit-system-prompt` and `pinned-source-first`. Upstream wrote its own fix for what the last two are about, so those two
are likely to be retired, not cut again.

## Taking one

From a checkout of upstream, with the number from the table:

```sh
curl -fsSL https://github.com/kingdonb/Strata/pull/254.patch | git am
```

or with git alone:

```sh
git fetch https://github.com/kingdonb/Strata offer/optional-string-tool-args
git cherry-pick FETCH_HEAD~2..FETCH_HEAD
```

Change what you like. Nobody here minds a fix that comes back in another form.

## Ready

Sizes are lines added, without tests.

| Fix | What a person sees without it | Size | Page |
| --- | --- | --- | --- |
| **Chat and tools** | | | |
| `offer/web-tool-result-names` | Muse Glimmer in the web chat stops with a red error after its first tool ran | 2 | [253](https://github.com/kingdonb/Strata/pull/253) |
| `offer/optional-string-tool-args` | An agent writes `package.json` through an optional text argument, and the client gets an object instead of the file's text (Qwen, Ling, Hy4) | 4 | [254](https://github.com/kingdonb/Strata/pull/254) |
| `offer/vision-workdir-restart` | After a cleaner emptied `/tmp`, every picture fails until the server is started again (#5755) | 8 | [255](https://github.com/kingdonb/Strata/pull/255) |
| `offer/count-picture-tokens` | A picture counts as one token, so an agent thinks the context is nearly empty when it is not | 87 | [261](https://github.com/kingdonb/Strata/pull/261) |
| `offer/glimmer-thinking-untrimmed` | Muse Glimmer reads the whole chat again after some answers: 10 seconds at 15,000 tokens on an RTX 5060 Ti. Take 253 first | 9 | [262](https://github.com/kingdonb/Strata/pull/262) |
| `offer/nemochonk-tool-limit-system-prompt` | NemoChonk forgets the chat's instructions when a chat has used up its tool rounds: its last answer is written without them | 10 | [273](https://github.com/kingdonb/Strata/pull/273) |
| **Keys and files** | | | |
| `offer/private-run-configs` | After an update, the file with the API key can be read by every account on the computer | 74 | [256](https://github.com/kingdonb/Strata/pull/256) |
| `offer/model-delete-guards` | "Delete model files" also deletes a model file or pack the person brought themselves | 33 | [259](https://github.com/kingdonb/Strata/pull/259) |
| `offer/mcp-delete-running-model` | An assistant can delete a model while somebody works with it | 20 | [260](https://github.com/kingdonb/Strata/pull/260) |
| `offer/hy4-delete-engram` | Deleting the last Hy4-Flash build leaves 67.6 GB on the disk, and nothing says so | 1 | [258](https://github.com/kingdonb/Strata/pull/258) |
| **Setup and downloads** | | | |
| `offer/pinned-source-first` | NemoChonk's pinned download address is never asked, only `main` | 17 | [257](https://github.com/kingdonb/Strata/pull/257) |
| `offer/gpu-tool-asked-once` | The model list starts `nvidia-smi` about 350 times, one after the other | 11 | [263](https://github.com/kingdonb/Strata/pull/263) |
| `offer/mac-setup-family-first` | On a Mac, `--family unsloth --model UD-Q4_K_XL` ends in the setup for a PC | 4 | [264](https://github.com/kingdonb/Strata/pull/264) |
| `offer/mcp-strata-downloads-complete` | Finished downloads of `.strata` models are reported as unfinished | 4 | [265](https://github.com/kingdonb/Strata/pull/265) |
| `offer/terminal-archive-licence` | The Terminal archive has the licences of its packages, but not Strata's own | 2 | [266](https://github.com/kingdonb/Strata/pull/266) |

## Needs a word from you first

| Fix | The question | Size | Page |
| --- | --- | --- | --- |
| `offer/glimmer-fresh-seed` | "Regenerate" gives Muse Glimmer's same answer again. The fix changes a default: no seed means a new seed, as NemoChonk has it since v0.2.42. Wanted? | 4 | [267](https://github.com/kingdonb/Strata/pull/267) |
| `offer/frozen-engine-check-batch-path` | The check for a frozen engine leaves out every Inkling request and every request with `--parallel` above 1. It has not been tried on a real frozen engine yet | 35 | [268](https://github.com/kingdonb/Strata/pull/268) |

## Somebody else has it open

We repaired or measured these too, then found an open thread upstream. Theirs come first.

| Fault | Upstream |
| --- | --- |
| The start screen says pictures are off when they are on (DeepSeek, Muse Glimmer) | 11692, 11504, 11135 |
| A kept connection can be used again for another host behind a proxy | 11495 |
| `test_vision_workdir.py` never ends | 11035, 10973 |
| Muse Glimmer in the web chat stops after its first tool ran (`offer/web-tool-result-names` above). The test branch named there repairs it too, no pull request yet | 11891 |
| Glimmer reads the whole chat again after its thinking hit the limit. One line in `muse_dialect.py`; we run it, another user has the same line on a branch | 11555 |

## Written, not cut into a patch yet

This code runs in our `main`. Say which one you want and it becomes a branch like those above.

| What | What a person gets | Size | Good to know |
| --- | --- | --- | --- |
| Thinking under its tool call (web page) | Today all thinking goes into the box at the top. After a tool call it streams there, out of view, and a long answer looks as if it had stopped | 75 and 24 tests | `app.js` applies to v0.2.44 as it is. Tried against a stand-in server and on our own page |
| The 63 engine switches missing in the settings register | The Docs check turns green again. Today it is red on `main` and on every pull request that touches a page | 63 entries, about 2,160 lines of JSON | Over 600 lines, so a word first. Each entry has a status, an owner and a note |
| A test for a lost brace in a Metal kernel | A broken kernel file shows in a check, not as a model that does not start on somebody's Mac | 68, a test only | It finds nothing in the 105 kernel files of v0.2.44. We lost a brace in a merge once |
| Strata's own tools in the web chat | "Which models do I have?" and "show me the log" work without writing a tool server entry by hand. The model cannot stop or delete itself | about 400 | A feature, and on by default here. It would have to be a choice. 11450 asks for something like it |
| "Ask first" also without the agent (app) | A person who chose "Ask first" is asked, also when the app falls back to the plain chat | about 150 | Not ready: one repair is missing, and we do no more work on the app |
| A page about tool servers in a `strata launch` install | Which file takes the servers, and why the next model has no tools | 164, a page | Needs shortening. 6306 asks for it |
| `--engine remote` | The web page, tools and keys on a small home server, the model on another Strata | about 1,150 | Never run between two real machines. An idea with code behind it |
| Qwen3.6-35B-A3B on a Mac | The model runs on a 24 GB Mac | about 5,000 | Slow. Two other people have ported it too (3932, 7457) |
| [Cascade-3](CASCADE3.md) | A new model family with its own engine and pack: 43 to 47 tokens a second on an RTX 5060 Ti 16 GB in our test, about 25 in one live web chat | about 29,000 | 10314 asked for it. Far too large for one pull request |

## Found, no code yet

Read in the code of v0.2.44, and not tried unless it says so. Line numbers are v0.2.44's.

| What happens | Where | Our guess at the work |
| --- | --- | --- |
| **Worth a look first** | | |
| The check that asks whether every pinned download still exists cannot start: it ends with an `IndexError`, because the first source of `hy4-sources.json` is gone (tried). It also does not know NemoChonk, Glimmer, Qwen4 or DeepSeek. v0.2.42 and v0.2.43 went out with a pin that Hugging Face no longer had | `tools/release_grid/fetch_models.py:83` | A few lines for the crash, 30 to 60 for the families |
| 32 engine files point to the licence of Project Maya in `third_party/project-maya/`, and that folder is not there. The two texts were removed in `f1fce3286`; the code came back later. The DeepSeek package's notice does not name it either | `engine/`, `tools/packaging/dsv41/NOTICE-dsv41.txt` | Two texts to put back, 87 lines |
| Someone presses Stop while Glimmer reads a long chat. Everything it knew of the chat is lost, also what it had read before, and the next question starts at the first word | `glimmer_engine.cu:8571`, `:8638` | 20 to 40 lines. 11028 changes the same place |
| **Small, for everybody** | | |
| `--model GSQ-RCO-IQ3_XXS` without a family plans NemoChonk (39 GB). Glimmer has a size with the same name, and nothing says which one was chosen | `launch/catalog.py:809` | 5 to 8 lines for one sentence |
| A tool returns a picture and the model sees it. With the next question, the same picture is sent beside the words "not shown to the model" | `serve/mcp.py:543`, `web/app.js:1798` | 3 to 5 lines |
| An app sends a tool result with a name but with an unknown id. The name is dropped, and Glimmer's template refuses the whole chat | `serve/frontend.py:1036` | 2 to 3 lines |
| Two saved presets share a model. Deleting one with its files deletes the other's model, although the screen says that shared files are never touched | `launch/screens.py:463` | 10 to 15 lines, after `offer/model-delete-guards` |
| A tool server's address that holds a key is printed in the log, on `/mcp` and to the model when the server does not answer | `serve/mcp.py:366` | About 5 lines. 11374 does this for other places |
| `/v1/completions` says nothing when it ignores `grammar` or `response_format`. The chat address refuses them (10623) | `serve/server.py:10495` | About 4 lines |
| `strata models reset` does not look whether the model is running | `strata_cli/cli.py:814` | A few lines; delete already does it |
| The check for a frozen engine has no time limit while it hands over a very long prompt | `serve/server.py:3546` | After `offer/frozen-engine-check-batch-path` |
| Thinking may lose its outer spaces for other families than Glimmer too, and then the chat is read again. From the templates only | `serve/server.py`, `serve/frontend.py` | Like `offer/glimmer-thinking-untrimmed` |
| **Tests** | | |
| Eight Hy4 tests pass only on a computer with a graphics card, because one function asks the real computer and not the stand-in | `terminal/tools/strata_mcp.py:651` | 5 to 10 lines, in tests |
| 14 of 18 jobs of the Checks run on v0.2.44 are red, so nobody can see whether their own change broke something. Four of the failing tests still expect the version 0.2.43 | Run 51833308373 | Several very small changes |
| **An idea** | | |
| Inkling reads pictures on the processor when the card has less than 24 GB. A reader that borrows the card for a moment read a screenshot in 1.4 seconds on 16 GB. That was [our old reader](blog/2026-11-28-two-picture-readers.md), on an older engine | `engine/src/inkling2/ink_vision_policy.h` | Not known |

## Measured here

All on one RTX 5060 Ti 16 GB. The [session logs](chudmax-sessions/) have the commands and the misses.

- **Muse Glimmer keeps chats in RAM (draft 11421 with its follow-up `2ebc7c4a4`):** it works here. Back to a chat of 93,696 tokens after a side request in
  2.0 to 2.6 seconds instead of 61, with the same answer each time. The parked chat takes 571 MiB of RAM.
  [The run](chudmax-sessions/2026-12-25.md#glimmers-third-research-chat-and-chats-kept-in-ram), and [the same as a finished package](chudmax-sessions/2026-12-27.md#glimmer-01941-the-package-itself-through-the-real-server).
  Request 11286 asks for this on the same card.

- **Muse Glimmer, 256K context, reading in steps of 512 instead of 256:** 1,722 tokens a second instead of 1,241, for almost no extra memory. 11555 and 11064 are about this.
  The planner misses the room for 1024 by about 180 MiB here and then falls to 256. With 11064 it picks 512, without a switch.
  One run, and a larger step may be better still: 11290 shows higher numbers on the same card with other settings.
- **Muse Glimmer, `--draft-k 7`:** no clear win here. Plain text is faster. Repeating a file with one name changed was about 45% slower at temperature 1,
  and no slower at temperature 0 (one run). 11290 asks whether 7 should be the default.
- **[Cascade-3](CASCADE3.md) and [NemoChonk](NEMOCHONK.md)** have their own pages.

## How this page is kept

- One fault, one branch `offer/<name>`, one page. A branch starts at upstream's newest release and holds nothing of our fork.
- Before a fix goes on the page we search upstream's open and closed threads, run the failing test and the whole test suite, and write down what we
  did not run.
- For each new upstream release, `python3 tools/fork/offers.py v0.2.45` says for every branch whether it still fits, is already in the release, or
  needs work, and whether this page and the branches name the same fixes. Then the branches move to the new release and keep their page numbers.
- A fix that upstream takes, in any form, leaves the page.
