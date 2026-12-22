# Design: Cascade-3 Pack Compare Tool, Prompt Set, Docs and CI (Slice 2)

## What exists today (codebase findings)

- Slice 1's implemented header (`engine/src/cascade3/c3_logits_dump.hpp`, branch
  `origin/feature/001107-engine-cascade-3-quality`, not merged at spec time; local `main` =
  86e486657): magic `C3LD`, version 1 (u16 @4), header size 256 (u16 @6), vocab (u32 @8), dtype 1
  (u32 @12), rows (u64 @16), row_bytes (u64 @24), token-file sha256 (32 B @32), backend tag (8 B
  NUL-padded @64), engine version (8 B @72), **reserved 0 @80 and @88** (no timestamp), provenance
  ASCII 160 B @96 (`source=<weight source>;tokens=<token file>`). `parse_header` refuses bad
  magic/version/`header_bytes < 256`/dtype and `row_bytes != vocab*2` or vocab 0; the Reader
  additionally refuses a file shorter than the header, `size < 256 + rows*row_bytes` (truncated)
  and `size > want`. The Python side mirrors exactly this.
- `.github/workflows/fork-check.yml` runs cleanroom, a named pytest list (8 files, run with
  `python -m pytest -q -p no:cacheprovider`), and the CPU cmake+ctest of `engine/src/cascade3`.
  numpy is pinned in `terminal/requirements.txt` (2.5.3 on py3.12), so CI has it. Adding the new
  test is one line in that pytest list.
- `docs/CASCADE3.md` carries the Cascade-3 story: quant tables, "Live Q4G32 benchmarks on
  `chudmax`", and a closing "For the agent who picks this up" — the new section goes with the
  measurement content.
- Authoring tokenizer: `terminal/tools/nemochonk_tokenizer.py` — `load_hf(<HF tokenizer.json>)`
  returns a tokenizer with `.encode(text)` / `.decode(ids)`; `BOS_ID = 1` (module constant). It
  needs the HF `tokenizer.json` only at authoring time.
- Tool-test convention in `tools/`: `tools/test_cascade3_reference.py` runs the script under test
  via `subprocess` and skips cleanly when numpy is missing — the new test follows that shape.
- House rules that bind this ticket: sample data is written directly, not generated (the README
  records the commands instead); scratch only under `.scratch/`; cleanroom via
  `tools/check_no_ggml.py --sources`.

## Decision A — the compare tool (`tools/cascade3_pack_compare.py`)

`python3 tools/cascade3_pack_compare.py BASE.c3logits CAND.c3logits [--json]`. numpy, all math in
float64.

**Per-file validation** (mirrors slice 1's C++ reader, one-line reason each): magic `C3LD`; format
version 1; dtype code 1; header size ≥ 256; vocab > 0 and `row_bytes == vocab * 2`; exact file size
`== 256 + rows * row_bytes` (a file shorter than the header, a short payload, and trailing bytes
are all refused with the sizes named).

**Cross-file refusals** (exit 1, one-line reason): different vocab; different row counts;
different token-file sha256; different backend tag. Exit 2 = usage/IO (bad argv, unreadable file);
exit 0 = a clean compare, whatever the KL is (a large KL is a finding, not an error).

**Math, per position i** (rows streamed one at a time — `np.fromfile(f, dtype='<f2', count=vocab)`
sequentially, so memory stays flat even at 2,000 × 131,072; per-row work is a few float64 passes
over ≤ 131,072 elements):

1. Widen each row FP16 → float64 on read (never subtract in FP16).
2. Stable log-softmax directly from the row: `m = max(x)`; `logp = x − m − log(sum(exp(x − m)))`;
   `p = exp(logp)`. Both dumps' logs are computed this way, never as `log()` of a possibly-0
   softmax value, so every log is finite for any FP16 input: `logp ≥ −65504 − log(vocab)`, the
   `sum(exp(...))` is ≥ 1 (the max entry contributes exp(0)), and an underflowed `p = 0.0` entry
   contributes exactly `0 · finite = 0` to the sum — no `0·(−inf)` hazard anywhere.
3. `KL_i = Σ p·(log p − log q)` — **KL(baseline → candidate)**, in nats. Swapping the two files
   gives a different number; direction matters and is printed.

**Reported:** positions compared; mean KL; p99 KL (`np.percentile(kls, 99)` — default method, i.e.
linear interpolation, exactly what the ticket names); max KL and its position (first occurrence);
top-1 agreement in percent (per-row `np.argmax` — its first-max rule returns the lowest id on a
tie, which is the engine's own greedy tie-break); the 5 worst positions as (position, KL, base
top-1 id, cand top-1 id), ordered by KL descending, position ascending on equal KL.

**Output:** default a fixed-width table; `--json` prints one JSON object with the same fields plus
both headers' metadata (backend, engine version, provenance, vocab, rows, tokens sha256 as hex) for
piping into the quant tickets' notes. Reserved fields (offsets 80/88) are not validated and not
reported. Table numbers print at a fixed precision; the JSON carries full precision; the test
asserts agreement to the table's printed precision.

**The one addition beyond the approved refusal list** (flagged in the PR body for veto): a widened
row containing NaN/inf → exit 1, one-line reason ("row i is not finite"). Real dumps cannot contain
one (the engine's non-finite gate stops the run; the writer refuses a non-finite FP16 encoding), so
this only catches a corrupt or hand-made file — without it every reported number silently becomes
NaN.

## Decision B — the test (`tools/test_cascade3_pack_compare.py`)

pytest, no GPU, no model, no network, no tokenizer; skips cleanly if numpy is missing. Builds
synthetic dumps in pure Python (`struct`/`int.to_bytes` + `hashlib`) with a small helper
`_write_dump(path, rows, vocab, token_sha, backend, engine, provenance)` — offset 80 written as 0,
matching slice 1's implemented header. FP16 rows come from exact values (numpy float16 of chosen
halves); the builder packs them little-endian.

- **Known KL, closed form** (not the tool's own formula): vocab 2, BASE row `[0, 0]` → p = (½, ½);
  CAND row `[0, c]` with c = 2 (FP16-exact) → KL = ln((1+e^c)/(2e^{c/2})) = **ln cosh(c/2)** =
  ln cosh(1) ≈ 0.43378. The test computes the expectation from this closed form and asserts the
  tool's mean and max KL match within 1e-5.
- **A 5-6-row dump** with rows of c ∈ {0, 2, 4, 6} plus repeated rows: each row's KL is
  ln cosh(c/2) (c = 0 → exactly 0), so mean, p99 (linear interpolation over few values), max +
  position, the worst-5 ordering, and top-1 agreement are all hand-derived; includes a tie case
  (a row whose max appears twice → top-1 is the lower id in both dumps).
- **Identical dumps** (byte copy): mean KL 0, max 0, 100.0% top-1 agreement.
- **Refusals, each exit 1 with a non-empty message**: wrong magic, wrong version, wrong dtype,
  different vocab, different row count, different token sha256, different backend tag, truncated
  payload, trailing bytes; plus exit 2 for a missing file and exit 0 on the clean compare.
- **Table vs JSON**: run both; every table number equals the corresponding JSON field (to the
  table's precision); the JSON also carries both headers' metadata.
- **Committed prompts sanity block**: each of the six `.ids` parses as whitespace-separated ints,
  holds 250-350 ids, all in [0, 131072), first id 1 (BOS), and the `.txt` sits next to it. The
  decode round-trip is deliberately not re-checked here (no tokenizer in CI) — it is enforced while
  authoring and recorded in the README.

## Decision C — the prompt set (`tools/cascade3_prompts/`)

Six pairs: `prose-01`, `prose-02`, `code-01`, `code-02`, `json-01`, `json-02`. Each pair is `X.txt`
(the text) and `X.ids` (whitespace-separated ids, wrapped 16 per line — the parity reader is
whitespace-agnostic, and wrapping keeps the data diff small), 250-350 ids with BOS (id 1)
prepended at authoring time. The texts are written fresh for this repo — two original expository
passages; two original code snippets with a few sentences of prose around them; two original
tool-call / JSON transcripts. No copied benchmark text. ASCII-only, so encoding never enters the
picture.

Authoring (house rule: sample data is written directly, not generated — the README records the
exact commands so the ids are reproducible without a committed generator script):

```
python3 - <<'PY'
import sys; sys.path.insert(0, "terminal/tools")
from nemochonk_tokenizer import load_hf, BOS_ID
name = "prose-01"
text = open(f"tools/cascade3_prompts/{name}.txt", encoding="utf-8").read()
tok = load_hf("<path-to-HF-tokenizer.json>")
ids = [BOS_ID] + tok.encode(text)
assert tok.decode(ids) == text, name            # the round-trip check, enforced while authoring
lines = (" ".join(map(str, ids[i:i+16])) for i in range(0, len(ids), 16))
open(f"tools/cascade3_prompts/{name}.ids", "w", encoding="utf-8").write("\n".join(lines) + "\n")
PY
```

(sha256sum the tokenizer.json once and put the hash in the README.) The README records: what each
pair is, the BOS-1 prepend, the 16-per-line wrap, the commands above, and the tokenizer.json's
sha256.

## Decision D — docs and CI

- `docs/CASCADE3.md`: a short section "Comparing two packs" with the dump command (slice 1's
  `--logits-dump FILE --pack P.c3q --parity-tokens-file T.ids --backend cpu`), the compare command
  (table and `--json`), what each number means (KL in nats, baseline → candidate; p99; top-1
  agreement; the 5 worst positions), the size arithmetic (a 256-byte header + 256 KiB per row, so
  2,000 positions ≈ 500 MiB), and the two rules the tool enforces (same token file, same backend;
  two dumps of the same pack and token file are byte-identical, i.e. KL exactly 0 — the
  determinism check).
- `.github/workflows/fork-check.yml`: append `tools/test_cascade3_pack_compare.py` to the pytest
  list (one line, after `tools/test_cascade3_reference.py`).

## The header deviation, said plainly

The ticket text's Decision 2 table puts a creation timestamp at offset 80; slice 1's implemented
header put reserved 0 there (two runs of the same weights + token file must come out
byte-identical — the determinism check slice 1 already ran depends on it). This slice follows the
**implemented** header: the tool treats offsets 80 and 88 as opaque, and the synthetic test dumps
write 0 there. If slice 1 merges a different layout for those bytes, only the test's header builder
could change; the tool itself never reads them.

## Size, slicing and the PR

Estimated diff: tool ~230 lines, test ~210, prompts 12 data files + README ~190 (mostly `.ids`
lines), docs ~35, workflow 1 — near the 600-line bar once the data files are counted. One PR:
`[Engine] Cascade-3: the pack-quality compare tool, the prompt set, the docs (slice 2)`, rebased
onto `main` (say which commit). Per guideline §6: if it grows past the bar, stop, push what is
green, and say in the task what a follow-up ticket would hold. The PR body lists what was run and
what was not (command, machine, count per check); the real-dump compare stays in "Not run" unless
slice 1 has merged by then — if it has, dump `tools/cascade3_prompts/prose-01.ids` twice on the CPU
backend (timeout-wrapped; slice 1 measured ~0.12 tok/s on the real pack, so a ~300-id dump is
~40 min per run) and paste the compare output.

## Implementation notes (written during the work)

- **The authoring tokenizer, corrected.** The approved design said ids come from
  `nemochonk_tokenizer.load_hf(<HF tokenizer.json>)` — wrong for this model: `load_hf` enforces the
  NemoChonk Tekken v15 pre rule and the Cascade-3 HF tokenizer.json is Llama-3 style (splits digits
  one at a time), so `load_hf` refuses the file. The engine serves Cascade-3 with pre `nemochonk`
  (`cascade3_tokenizer.convert` writes it — the repo's own serve road), so the ids are authored
  `convert_files(.scratch/tokenizer.json, .scratch/chat_template.jinja, .scratch/c3-tok)` →
  `nemochonk_tokenizer.load_dir(".scratch/c3-tok")` → `encode`. The two tokenizers genuinely differ
  on digit runs (Tekken: groups of three; HF json: single digits), so the ids are pinned to the
  engine's tokenizer and the README says so. BOS is id 1 either way.
- **The round-trip check runs on the body.** `decode(encode(text)) == text` holds for all six
  prompts; decoding the ids *with* BOS renders the BOS marker as text, so the check is deliberately
  on the body and the BOS prepend is a separate recorded fact (README).
- **Prompt id counts** (BOS included): prose-01 330, prose-02 263, code-01 250, code-02 278,
  json-01 315, json-02 344. json-02 needed two trims to get under 351 (started at 452).
- **Diff size:** 23 files, 820 insertions — but ~312 of those are the 12 committed data files
  (`tools/cascade3_prompts/`); code+test+docs alone is ~508 (tool 190, test 285, docs 32, workflow
  1). One PR with the breakdown said plainly in the body, per slice 1's precedent.
- **Reviewer additions landed as asked:** `NAME-short.ids` (first 64 ids incl. BOS) for all six
  prompts, the non-finite-row refusal (exit 1, "row i is not finite"), and the real-pack
  determinism run against `prose-01-short.ids`.
- **Real-pack determinism run (the PR's headline evidence):** pack re-fetched to `.scratch/`
  (19.51 GiB, sha256 verified `7078e81d…d6b09`, same bytes slice 1 used), CPU-only build of
  `strata-cascade3 0.1.90.1` (34/34 targets, ~2 min), ctest on that build 15/15 (21.9 s). Two
  dumps of `prose-01-short.ids` (64 ids): 549.0 s / 547.4 s (0.12 tok/s, matches slice 1's
  number), weights load 18.7 s / 20.4 s, both dump files byte-identical (sha256
  `116eedf45…e4ef5`), and the new tool reports mean KL 0.000000 / p99 0.000000 / max 0.000000 /
  top-1 agreement 100.0% / exit 0. The `--json` path was checked on the real headers too
  (backend/engine/provenance/tokens sha all populated).
- **Local validation:** tool tests 20 passed + 12 subtests (2.5 s); the fork-check pytest line
  (now 9 files) 312 passed, 1 skipped, 381 subtests in 2:52 (sandbox i5-13500); cleanroom
  `check_no_ggml.py --sources` 0 problems.

## Risks / notes for the implementer

- Authoring needs the HF `tokenizer.json` once (network or the Helix filestore); tests never do.
- **np.percentile**'s default method is already "linear" — call it with the positional args and do
  not pass a method, so the ticket's wording stays true by construction. (Landed as written.)
- **np.argmax**'s first-max rule is the lower id — the tie-break comes for free; do not add custom
  tie logic. (Landed as written.)
- The tool has no dependencies beyond numpy; keep it that way (stdlib + numpy only).
- The `.ids` files end with a trailing newline and contain no blank lines (the C++ reader is
  `in >> v`, so it would be harmless, but the format contract in the README says one line of 16).
- Scratch (dump experiments, tokenizer.json copy) under `.scratch/`; nothing from there committed
  (`.gitignore` already excludes `.scratch/`).
