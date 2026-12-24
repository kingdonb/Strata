# Cascade-3 quality-harness prompts

Six fixed inputs for the pack-vs-pack quality harness
(`docs/CASCADE3.md`, "Comparing two packs"): every quant ticket measures the
same files, so its numbers land next to the earlier tickets'.

One derived repro input, not one of the six and covered by no `.txt`:
`prose-02-4608.ids` — the first 4,608 ids of twenty tiled copies of
`prose-02.ids` (nine full 512-token serving chunks), the multi-chunk
reproduction prompt the prefill-vs-decode ticket's run-to-run protocol uses
(`docs/CASCADE3.md`, "Prefill path vs decode path"). Regenerate it by tiling;
nothing in it is hand-authored.

Each pair is one prompt in two forms:

- `NAME.txt` — the text, written fresh for this repository (two expository
  passages, two code snippets with prose around them, two tool-call / JSON
  transcripts; nothing copied from a benchmark).
- `NAME.ids` — the token ids, whitespace-separated, wrapped 16 per line with a
  trailing newline. The engine's parity reader is whitespace-agnostic, so a
  reader that takes all ids in one line works too; the wrapping only keeps the
  git diff small.
- `NAME-short.ids` — exactly the first 64 ids of `NAME.ids`, BOS included. The
  working size for a real-pack CPU dump (~10 minutes per pack at the 0.11
  tok/s measured on the quality-harness sandbox); the long files are for a
  machine that can afford ~45 minutes per pack.

All six `.ids` files are 250-350 ids and start with BOS (id 1, `<s>`), prepended
at authoring time. Serving sends no `<s>`: the chat template has none, and the
model's `tokenizer_config.json` says `add_bos_token` false. The `.txt` is the
text without the BOS.

## Which tokenizer made the ids

Strata's own tokenizer for this model — the one `serve` builds at start and
the dump mode's token stream comes from — not the Hugging Face tokenizer's own
encoding. Their split rules differ on digit runs: the HF tokenizer.json splits
digits one at a time (Llama-3 style), while Strata's `nemochonk` pre rule groups
them in threes. Both rules still give the same ids here, because this vocabulary
has no token of two digits. (Checked on the six texts and on a line of long
numbers; this page said the opposite before.)

The ids come from `terminal/tools/nemochonk_tokenizer.py` `load_dir()` over
the directory `terminal/tools/cascade3_tokenizer.py` `convert()` writes
(byte-level BPE, 131,072 vocab, BOS 1 / EOS 2 / pad 0 / `<|im_end|>` 11).

## Reproducing the ids

The tokenizer.json's sha256:

```
3e2ca77237bf38244493a2cc8259ee308923fe008459f886178a523b981f66f8
```

(from HF `kingdonb/Nemotron-Labs-Cascade-3-30B-A3B-Q4G32-Strata`, the pack's
own `tokenizer.json`; the NVIDIA upstream repo `nvidia/
Nemotron-Labs-Cascade-3-30B-A3B` ships the same tokenizer.)

Commands, from a repository checkout, with the two HF files in `.scratch/`
(network needed only for those two downloads):

```
curl -L https://huggingface.co/kingdonb/Nemotron-Labs-Cascade-3-30B-A3B-Q4G32-Strata/resolve/main/tokenizer.json -o .scratch/tokenizer.json
curl -L https://huggingface.co/kingdonb/Nemotron-Labs-Cascade-3-30B-A3B-Q4G32-Strata/resolve/main/chat_template.jinja -o .scratch/chat_template.jinja
sha256sum .scratch/tokenizer.json   # the hash above
```

Then, for each prompt, with `<name>` in `prose-01 prose-02 code-01 code-02
json-01 json-02`:

```
python3 - <<'PY'
import sys; sys.path.insert(0, "terminal/tools")
from pathlib import Path
from nemochonk_tokenizer import load_dir
from cascade3_tokenizer import convert_files

convert_files(".scratch/tokenizer.json", ".scratch/chat_template.jinja", ".scratch/c3-tok")
tok = load_dir(".scratch/c3-tok")
name = "<name>"
text = Path(f"tools/cascade3_prompts/{name}.txt").read_text(encoding="utf-8")
body = tok.encode(text)
assert tok.decode(body) == text, name       # the authoring-time round-trip check
ids = [1] + body                            # BOS 1, added here: serving sends none
lines = (" ".join(map(str, ids[i:i+16])) for i in range(0, len(ids), 16))
Path(f"tools/cascade3_prompts/{name}.ids").write_text("\n".join(lines) + "\n", encoding="utf-8")
Path(f"tools/cascade3_prompts/{name}-short.ids").write_text(
    "\n".join(" ".join(map(str, ids[i:i+16])) for i in range(0, 64, 16)) + "\n", encoding="utf-8")
print(name, len(ids))
PY
```

Notes:

- The round-trip check runs on the body (`decode(encode(text)) == text`).
  Decoding the ids *with* the BOS renders the BOS marker as its own text, so
  the check is deliberately on the body; the BOS prepend is a separate,
  recorded fact.
- The ids were written directly into the repository by the commands above
  (house rule: sample data is written directly, not by a committed generator).
  `tools/test_cascade3_pack_compare.py` re-checks the shape of every committed
  file (id count, range, BOS first, `.txt` present, `-short` == first 64).
- The chat template plays no part in encoding; `convert_files` wants it only
  because it writes the serve directory as a whole.

## The two chat-template prompts (`chat-01`, `chat-02`)

Two conversations for the prefill-vs-decode path-parity check (`docs/CASCADE3.md`, "Prefill
path vs decode path"):

- `chat-01.ids` (180 ids) — a system message, a two-turn prose chat, then a question; the
  prose shape that showed top-1 flips in the suffix drafter's measurements.
- `chat-02.ids` (75 ids) — a system message and one request for a JSON tool list.

**These ids are not what serving sends** (found 2026-12-23). The text is rendered the way serving
renders it, but it is encoded differently:

- `<|im_start|>` and `<|im_end|>` are encoded as plain text (`<`, `|`, `im`, `_start`, `|`, `>`),
  not as their control ids 10 and 11. The recipe below calls `tok.encode(text)`; serving calls it
  with `parse_special=True`.
- A `<s>` (id 1) stands in front. Serving sends none.

Encoded as serving does it, the two texts are 141 and 53 ids and start with `10 25708 1010`. (A
separate script counted them, not the repository's tokenizer; it gives the eight committed prompts
id for id.) The two files stay as they are, because the numbers in `docs/CASCADE3.md` were measured
on them. A served pair, `chat-01-served.ids` and `chat-02-served.ids`, is still to be made: in the
recipe below, `ids = tok.encode(text, parse_special=True)`.

These two sit outside the six pairs' 250-350 band (a short conversation renders short), so
`test_cascade3_pack_compare.py`'s `PROMPT_NAMES` list keeps checking the six pairs only.

The ids were captured with the repository's own renderer, not a hand-written template: the
pack's `chat_template.jinja` fed to `terminal/serve/frontend.py`'s `ChatTemplate` — the same
class `terminal/serve/server.py` constructs for a request — and `render(messages)` with
`add_generation_prompt=True` (the serving default). The message lists:

```python
CONVS = {
  "chat-01": [
    {"role": "system", "content": "You are a helpful assistant. Answer plainly."},
    {"role": "user", "content": "Tell me about the lighthouse at harbour point and why the "
                                "keepers kept a log of every ship that passed."},
    {"role": "assistant", "content": "The lighthouse at harbour point was built to guide the "
        "fishing fleet home. Its keepers kept a log of every ship that passed, noting the "
        "hour, the weather and the flag each vessel flew. The log was the port's memory: it "
        "settled disputes about arrival times, recorded wrecks, and let the town learn the "
        "sea's habits."},
    {"role": "user", "content": "Why did the keepers write the weather down too?"},
  ],
  "chat-02": [
    {"role": "system", "content": "You are a helpful assistant that answers with JSON."},
    {"role": "user", "content": "List the three tools a harbour office needs, as a JSON array "
        "of objects with keys name, purpose and frequency. Answer with JSON only."},
  ],
}
```

The rendering + encoding commands (the same two `.scratch/` files the section above fetches;
the ids follow the same whitespace-separated 16-per-line shape, BOS 1 first, like the six
pairs above):

```
python3 - <<'PY'
import sys
sys.path.insert(0, "terminal")
sys.path.insert(0, "terminal/tools")
from pathlib import Path
from serve.frontend import ChatTemplate
from nemochonk_tokenizer import load_dir
from cascade3_tokenizer import convert_files

convert_files(".scratch/tokenizer.json", ".scratch/chat_template.jinja", ".scratch/c3-tok")
tok = load_dir(".scratch/c3-tok")
ct = ChatTemplate(".scratch/chat_template.jinja")
name, messages = "chat-01", CONVS["chat-01"]     # and "chat-02"
text = ct.render(messages)
body = tok.encode(text)
assert tok.decode(body) == text, name            # the authoring-time round-trip check
ids = [1] + body                                 # as measured: not the served form, see above
lines = (" ".join(map(str, ids[i:i+16])) for i in range(0, len(ids), 16))
Path(f"tools/cascade3_prompts/{name}.ids").write_text("\n".join(lines) + "\n", encoding="utf-8")
print(name, len(ids))
PY
```

The round-trip check runs on the whole rendered text. It passes for both encodings, so it does not
show whether the markers became control ids.
