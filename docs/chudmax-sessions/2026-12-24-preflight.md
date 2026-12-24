# Before you tag `v0.2.41-mbp.rtx.1`: checks by hand on the Linux PC (2026-12-24)

For `chudmax` (RTX 5060 Ti 16 GB). **Nothing in this list has been run.** The commands and the lines to look for come
from reading the code and the session logs. "Guess" marks a time nobody measured. Only the owner stops and starts models.

## First box

**These must exist before you start:**
- [ ] The pull request that repairs the web page's thinking boxes is merged. It was open when this was written. Number: ______
- [ ] The commit you tag; write it here: ________________ (`git fetch fork && git rev-parse fork/main`). Fork check is green
      on it (it runs on pull requests; start it by hand if this commit has no run).
- [ ] The release folder `~/rc-0.2.41` on this PC, built from that commit by steps 1 to 3 of ["Releasing from the fork"](../FORK.md#releasing-from-the-fork):
      all files side by side, `strata-cascade3` 0.1.93.1 in it, signed with the real sequence number, `verify-feed` passed.
- [ ] `~/longprompt.py`: paste the block at the end of this page.
- [ ] Hermes with the long conversation of 12-23, and the internet (NemoChonk's new engine comes from upstream's release).
- [ ] A third window that serves the release folder to this PC only. Leave it open until step 9:
      `python3 -m http.server 8099 --bind 127.0.0.1 --directory ~/rc-0.2.41`
- [ ] Two shells: your tmux for the models, a second one for everything else. Paste this in **both**:
```sh
export STRATA_UPDATE_FEED=http://127.0.0.1:8099/strata-feed.json; LOGS=~/.local/state/strata/launch
thisrun() {     # the engine log is never emptied: this prints only the lines since the last engine start
  n=$(grep -an 'engine started:' "$LOGS/$1.engine.log" | tail -1 | cut -d: -f1)
  if [ -n "$n" ]; then tail -n +"$n" "$LOGS/$1.engine.log"; else echo "no engine start in $1.engine.log"; fi
}
look() { thisrun "$1" | head -1; thisrun "$1" | grep -aE 'kv tier|pool shrink|prefix_cache: .*(hit|miss)|native ERR|out of memory' | tail -12; }
```
Use that web address, not the folder. The feed names NemoChonk's engine at upstream's address, and Strata refuses an
outside address when it reads the feed from a folder ([UPDATES.md](../../tools/packaging/UPDATES.md), "a local feed folder may only name files inside itself").

**STOP, DO NOT TAG, if one of these happens:**
1. `strata update` does not end with `exit=0`, also on a second try, or step 4 shows other versions or another commit.
2. NemoChonk does not start, fails the tool check twice, or fails on the long conversation.
3. Cascade-3 does not start, fails the tool check twice, or fails while its memory grows from 32,768 to 65,536 tokens.
4. Cascade-3 fails `FORK.md`'s own list: parity says `FAIL`, follow-ups never hit the prefix cache, or a forbidden flag is there.
5. A plan prints a traceback or wants to download a model, or others can read a settings file that holds a key.

## If the new version is bad: the way back to your daily model

Read from the code, not tried. **Only the engine is bad.** The update keeps the engine before it:
```sh
strata launch --stop --preset nemochonk-compact-128k
strata components engines               # NemoChonk's old version, noted in step 1, must still be listed
strata components use OLD_VERSION --family shape:nemochonk       # downloads nothing; `newest` instead of OLD_VERSION undoes it
strata launch --preset nemochonk-compact-128k
```
**Strata itself is bad.** Stop the model, put the old Terminal back as below, then do the block above:
```sh
unset STRATA_UPDATE_FEED; C=~/.local/share/strata/components/control
if [ -f ~/rc-before/active.json ]; then cp -p ~/rc-before/active.json $C/; else mv $C/active.json $C/active.json.rc; fi
strata --version                        # must say 0.2.38 again; copies of the settings files are in ~/rc-before
```
The v0.2.38 installer is no way back: this PC has by then accepted a newer feed and refuses the old one. For a second candidate,
`strata update` does not take a rebuilt Control 0.1.93 (run the installer again), and a rebuilt Cascade-3 engine needs 0.1.93.2.

## The steps

NemoChonk is **down twice**: in step 3 (guess: 5 to 10 minutes) and in steps 7 and 8 (guess: 20 to 25 minutes). Take any pause you like between them.

### 1. Note the state, make copies (NemoChonk keeps serving)
```sh
mkdir -p -m 700 ~/rc-before && cd ~/rc-before && mkdir -p install launch
{ strata --version; strata launch --status; strata launch --list-presets; strata components engines
  nvidia-smi --query-gpu=driver_version,memory.used --format=csv; } | tee before.txt
cp -p ~/.local/share/strata/install/strata-*.json* install/; cp -p ~/.local/state/strata/launch/*.json launch/
cp -p ~/.local/share/strata/components/control/active.json . || echo "none: the installer's Terminal is in use"
```
- **Good:** `strata 0.2.38 (build 0.1.90; ...)`, the status names the NemoChonk preset, the driver is 580.65 or newer.
- **Bad:** another version. You can go on, but the release notes must name the version you really started from.
- **Write down:** NemoChonk's engine version ________ Cascade-3's ________

### 2. Ask what the update would do (NemoChonk keeps serving)
```sh
strata update --check      # not only a look: from now on this PC refuses the published v0.2.38 feed as older
```
- **Good:** `signed by e52bcd0bc55781a9`; NemoChonk goes to 0.1.93, Cascade-3 to 0.1.93.1, Control is `available (0.1.93)`.
- **Bad:** a signature error (wrong key), "older than the one already accepted" (number too low), or no Cascade-3 row with 0.1.93.1.
- **Write down:** sequence ________

### 3. Stop, update, start again. NEMOCHONK IS DOWN HERE
```sh
strata launch --status
strata launch --stop --preset nemochonk-compact-128k      # always with the name: a bare --stop once stopped the wrong model
strata update; echo "exit=$?"
strata launch --preset nemochonk-compact-128k             # in your tmux
```
- **Good:** `updated; continuing update with Control 0.1.93...`, a line `Engine for ... updated from ... to ...` for each of the two
  engines, `exit=0`, and NemoChonk serves. This start is their first real test: the update only asks these engines for their version.
- **Bad:** NemoChonk stops while loading: take the way back. `exit=7`: a model is still loaded. `exit=5`: refused, signature or number. `exit=6`: no network,
  or an engine did not start and the old one stays; read the line, try once more. A missing file: the feed's addresses are not flat.
- **Write down:** exit ____ down from ____ to ____ (loading alone took 33.1 s on 12-23, this PC, engine 0.1.88)

### 4. Versions, files, plans (NemoChonk is serving)
```sh
strata --version; strata components engines; strata launch --list-presets
cat ~/.local/share/strata/components/control/0.1.93/COMMIT
grep -o '"commit": "[^"]*"' ~/.local/share/strata/components/shapes/cascade3/engine/0.1.93.1-*/BUILD.json
find ~/.local/share/strata/install ~/.local/state/strata/launch -name '*.json*' -perm /077 -exec grep -lE '"api_key": *"|"mcp_?[sS]ervers"' {} +
strata launch --plan --preset nemochonk-compact-128k
strata launch --plan --family cascade-3 --model q4g32 --context 128k
```
- **Good:** `strata 0.2.41 (build 0.1.93; ...)`; 0.1.93 and 0.1.93.1 in use; the presets of step 1; `COMMIT` is the commit you tag; `find`
  prints nothing. Both plans say `Nothing to download` and `128K`; NemoChonk's names Compact, not `CHiPS-Compact`.
- **Bad:** Cascade-3 names another commit and `git diff --stat THAT..TAG -- engine` prints something. Or `find` names a file and it holds
  a key: others can read it, the 12-08 fault again. `chmod 600` it and do not tag.
- **Write down:** commit of Control ________ of Cascade-3 ________

### 5. NemoChonk: a tool call, a long conversation (serving)
Run `strata connect hermes --check; echo "exit=$?"`. Then `strata connect hermes` shows the model name for Hermes. On 12-23 it still had Cascade-3's name and a
context of 262,144; the context is 131,072. Correct both, send the next message in the long conversation, then run `look nemochonk-compact-128k`.
- **Good:** `PASS` twice, `exit=0`, the long answer arrives, and the first line of `look` holds 0.1.93 and the time you started it. On 12-23, 39,982
  tokens were read in 35.45 s and the pool shrank from 3,696 to 3,600 slots (one run, engine 0.1.88). Other slot numbers are not a fault.
- **Bad:** `out of memory`, no answer, or a later start time (the engine crashed and started again; true in step 7 too). A model can answer the
  tool check in words by chance: run it a second time.
- **Write down:** tool check ____ long answer ____ slots ________

### 6. The web page (NemoChonk is serving)
Open `http://<address>:8080/` and reload without the cache (Ctrl+Shift+R). Ask: `Check the model status and tell me about your serving engine.`
- [ ] There is a row for the tool `strata_status`.
- [ ] The top box holds only the first round: the thinking before the tool call.
- [ ] A second box below the tool row says "Thinking…", then "Thoughts". A click opens it and the next click closes it, while it thinks and after.
- [ ] Ask again. Click that box open while it thinks (already open: click twice) and scroll up in it. When the round ends it is still open, at the same place.
- [ ] A second message gets an answer.

No second box at all means only that the model did not think again: ask again. A box that opened by itself closes when its round ends; that is by design.
**Bad:** a box is not ticked. Check in step 4 that the repair is in this build; the tag is then your call. **Write down:** browser ________ ticked ____ of 5

### 7. Cascade-3, one slot, 128K. NEMOCHONK IS DOWN FROM HERE
```sh
strata launch --status; strata launch --stop --preset nemochonk-compact-128k
strata launch --family cascade-3 --model q4g32 --context 128k --access lan --port 8080     # in your tmux; keep --model
```
**7a. Start and tool call.**
```sh
look q4g32-128k; strata connect hermes --check; echo "exit=$?"
find ~ -path '*Strata-data*' -name 'strata-*.json' -newer ~/rc-before/before.txt 2>/dev/null
```
- **Good:** the first line holds `0.1.93.1`, `--ctx 131072` and `--slots 1`. `PASS` twice. `find` prints nothing: settings do not belong in the model folder.
- **Bad:** `--mtp` or `--prompt-cache-spread` in the first line. `--prefill-chunk` should not be there either: this list checks the default, 512.
- **Write down:** tool check ____

**7b. The long conversation** that failed on 12-23 at 32,768 of 44,303 tokens. Give Hermes Cascade-3's name (`strata connect hermes`; its key:
`strata launch --show-key`), go on with it, then `look q4g32-128k`. No conversation at hand?
`export STRATA_API_KEY=$(strata launch --show-key); python3 ~/longprompt.py --tokens 44000 --seed 1`

You should see `kv tier 16384 -> 32768: the step asks 192.00 MiB, card free X of Y MiB`, the same for `32768 -> 65536` with 384.00 MiB, and one of these:
- **Good, the repair (#180) did it:** `the expert pool released N slots ... and the alloc was retried: fits now`.
- **Good, but no proof of the repair:** only `kv tier 32768 -> 65536 (kv ... GiB, pool N slots, ...)`. It fitted without help, as 43,205 tokens did on 0.1.89.2.
- **Bad, stop:** `the growth failed; the pool is back at N slots`, and the request ends with `out of memory`.
- **Write down:** which case ________ every `card free` ________ prompt tokens (`thisrun q4g32-128k | grep -a 'pp: ' | tail -1`) ________

**7c. Follow-ups.** Send one more message there. Then two messages in one chat on the web page (its temperature is above 0 unless you changed it). `look q4g32-128k`
- **Good:** each follow-up has a `hit N/M` line with N close to M; `miss` and then `host_snap hit N/M` counts too. A chat's first message is a `miss`.
- **Bad:** the follow-ups are only `miss` lines.
- **Write down:** N/M in Hermes ________ on the page ________

**7d. Past 65,536 tokens.** The docs record no Cascade-3 prompt this long on any card.
```sh
export STRATA_API_KEY=$(strata launch --show-key); python3 ~/longprompt.py --tokens 72000 --seed 1; look q4g32-128k
```
- **Good:** `prompt_tokens` is above 65,536 and `kv tier 65536 -> 131072` (it asks 768.00 MiB) succeeds. `found_code: false` is not a memory fault.
- **Your call:** `the growth failed; the pool is back ...`, and a short prompt still answers. The repair is built to end this way. If you tag, the
  notes must name the longest prompt that worked. **Bad, stop:** the server no longer answers.
- **Write down:** prompt tokens ________ result ________ `card free` ________

### 8. Parity, then NemoChonk back. NEMOCHONK IS DOWN UNTIL THE LAST LINE
```sh
line=$(thisrun q4g32-128k | head -1); PACK=$(echo "$line" | sed 's/.* --pack \([^ ]*\).*/\1/')
C3=$(echo "$line" | sed 's/.*engine started: \(.*\) --serve .*/\1/')
strata launch --stop --preset q4g32-128k
LD_LIBRARY_PATH="$(dirname "$C3")" "$C3" --prefill-parity 16 --pack "$PACK"; echo "exit=$?"
strata launch --preset nemochonk-compact-128k             # in your tmux; give Hermes NemoChonk's name again
```
- **Good:** `[c3] parity: PASS (...)`, `exit=0`, NemoChonk serves. (Memory growth is off in this mode, so this says nothing about 7b.)
- **Bad:** `FAIL`, `exit=1`: reading a prompt in chunks and token by token disagree. `exit=2`: it could not run; read the line.
- **Write down:** parity ____ NemoChonk back at ____

### 9. After you have published
```sh
unset STRATA_UPDATE_FEED; strata update --check           # `unset` in both shells
curl -fsSIL https://github.com/kingdonb/Strata/releases/latest/download/strata-cascade3-0.1.93.1-linux-x86_64-cuda-cuda13.tar.gz | grep -i '^HTTP'
```
- **Good:** the sequence of step 2, everything up to date, the last `HTTP` line says 200. Then `rm -r ~/rc-before`: it holds keys.
- **Bad:** 404. The folder cannot show this; it is how v0.2.37-mbp.rtx.2 failed. **Write down:** ____

## Optional
- **NemoChonk's speed** (serving; took 3 min 20 s): `strata bench run --profile launch-nemochonk-compact-128k --no-start`. The [12-23
  record](../benchmarks/2026-12-23-nemochonk-compact-rtx5060ti.md), one nonconforming run: decode 45.5 tok/s, prefill 1,091.5 and 1,233.1 tok/s, 12 of 12 sanity checks.
- **Cascade-3's speed** (reads the log, any time later): `thisrun q4g32-128k | grep -aE 'pp: (4096|12288|32768)/|perf:'`. A `pp:` speed is the average
  since token 0, so only a first read of the same conversation compares with 12-23: 525, 460, 356 tok/s (0.1.90.1, one run). Older ones: [12-21](2026-12-21.md).
- **Before step 8:** 7d again with the same seed (expected, not established: `cached_tokens` near `prompt_tokens`), and step 6 with Cascade-3.
- **The Mac**, only in a window you name. `FORK.md` asks for its Metal build and gates after a merge, not before a tag, and this release ships no Metal engine.
  Do steps 2 and 3 of ["After a merge"](../FORK.md#syncing-with-upstream), with `engine/metal` where it says `metal` (after the v0.2.40 merge `mtl_rt.mm` needed
  the repair `63fb119ec`). The Cascade-3 tests (the 12-23 log records them on an M2 up to `78b1b5539`): `cmake -S engine/src/cascade3 -B /tmp/rc-c3 -DSTRATA_CASCADE3_METAL=ON`, build, `ctest`.

## What this list knows about, and what it leaves out
- Written against `main` at `f0a607099`. It takes into account #180 (memory growth), #184 (`--prefill-chunk 1024` is opt-in, the default stays 512), #185 (CI
  only) and the web page repair of the first box. For anything merged later, read its "Not run" part and add a line here.
- Not covered: `--prefill-chunk 1024`, more than one Cascade-3 slot, 256K and 512K, other KV formats and packs, NemoChonk Ultra, pictures, long soak
  runs, Golden-36 and KL, any ABBA comparison, other cards and systems, the desktop app, the Wolf train (no Wolf tag from this base yet: `FORK.md`).

## What the release notes may say

Only what passed, with your own numbers:
- `strata update` takes v0.2.38-mbp.rtx.1 to Terminal 0.2.41, engine 0.1.93 and strata-cascade3 0.1.93.1 on Linux with an RTX 5060 Ti (until step 9: "from the release folder").
- NemoChonk Compact serves at 128K on one RTX 5060 Ti 16 GB with engine 0.1.93 and makes a tool call. Cascade-3 makes a tool call, and a prompt of N tokens
  completed at 128K with one slot; if 7d failed, name the bound.
- The growth repair "was seen to release the expert pool and retry": only if the `fits now` line appeared.
- "Checked by hand" with the browser and the model named: each round's thinking has its own box, and a click opens and closes it.
- Speeds as "one run, one RTX 5060 Ti 16 GB, not an ABBA". Never "faster" or "slower", and never that one upstream fix was verified.
- Mac, if done: the opt-in Cascade-3 Metal build passes N tests on an M2; the Qwen3.6 engine built from the tagged source generates. Not that Cascade-3 serves on a Mac.

## The helper script

It sends two prompts and changes no settings. Standard library only. Compiled, not run.
```sh
cat > ~/longprompt.py <<'EOF_LONGPROMPT'
"""Send one prompt of about --tokens tokens to a Strata server and print what it measured. The same --seed sends the
same prompt again. The key, if there is one, comes from STRATA_API_KEY."""
import argparse, json, os, random, sys, time, urllib.error, urllib.request

WORDS = """ledger harbor quartz window spiral copper meadow signal anchor violet timber orbit lantern granite pepper
falcon ribbon cactus marble engine saddle canyon velvet hammer orchid tunnel bishop cradle walnut socket glacier pillow
thunder magnet barley compass feather vessel studio prairie""".split()
ap = argparse.ArgumentParser()
ap.add_argument("--tokens", type=int, required=True)
for name, default in (("--url", "http://127.0.0.1:8080"), ("--seed", "1"), ("--max-tokens", 200), ("--timeout", 3600.0)):
    ap.add_argument(name, type=type(default), default=default)
a = ap.parse_args()

def call(path, body=None, timeout=30):
    head = {"Content-Type": "application/json"}
    if os.environ.get("STRATA_API_KEY"):
        head["Authorization"] = "Bearer " + os.environ["STRATA_API_KEY"]
    data = None if body is None else json.dumps(body).encode()
    with urllib.request.urlopen(urllib.request.Request(a.url.rstrip("/") + path, data, head), timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))

def ask(n_words, seed, max_tokens):  # numbered lines of random words, one planted sentence, one question about it
    rng, out, count = random.Random(seed), [], 0
    while count < n_words:
        k = rng.randint(8, 14)
        words = [rng.choice(WORDS) if rng.random() < 0.8 else str(rng.randint(10, 99999)) for _ in range(k)]
        out.append("Line %d of run %s: %s." % (len(out) + 1, seed, " ".join(words)))
        count += k + 5
    out.insert(len(out) // 3, "The secret code for the vault is PURPLE-HORSE-7731.")
    text = "\n".join(out) + "\n\nWhat is the secret code for the vault? Answer with the code only."
    return call("/v1/chat/completions", {"model": model, "max_tokens": max_tokens,
                                         "messages": [{"role": "user", "content": text}]}, a.timeout)

try:
    model = call("/v1/models")["data"][0]["id"]
    per_word = ask(1500, a.seed + "-sample", 1)["usage"]["prompt_tokens"] / 1500.0  # a small sample first
    n_words = max(100, int(a.tokens / per_word))
    print("model %s: %.2f tokens per word, sending %d words" % (model, per_word, n_words), flush=True)
    t0 = time.monotonic()
    d = ask(n_words, a.seed, a.max_tokens)
    wall = time.monotonic() - t0
except urllib.error.HTTPError as e:  # the server's own words, for example an out-of-memory line
    sys.exit("HTTP %d: %s" % (e.code, e.read().decode("utf-8", "replace")[:2000]))
use, tim, choice = d.get("usage") or {}, d.get("timings") or {}, (d.get("choices") or [{}])[0]
msg = choice.get("message") or {}
print(json.dumps({
    "prompt_tokens": use.get("prompt_tokens"), "cached_tokens": (use.get("prompt_tokens_details") or {}).get("cached_tokens"),
    "prompt_n": tim.get("prompt_n"), "prompt_ms": tim.get("prompt_ms"), "prompt_tok_s": tim.get("prompt_per_second"),
    "predicted_n": tim.get("predicted_n"), "decode_tok_s": tim.get("predicted_per_second"), "wall_s": round(wall, 1),
    "found_code": "PURPLE-HORSE-7731" in (msg.get("content") or "") + " " + (msg.get("reasoning_content") or ""),
    "finish": choice.get("finish_reason")}, indent=1))
EOF_LONGPROMPT
```
