# PR body draft (fill `.github/pull_request_template.md` in order)

**The title must start with its area: [Engine], [GUI], [TUI], [Benchmark], [Docs] or [Other].**

Title: `[Engine] a delegated /v1/responses round keeps custom tool calls, tool searches and namespaces`

## Problem and result

A Strata server that delegates `/v1/responses` to another Strata server (`--engine remote`,
`_responses_round` in `terminal/serve/remote.py`) knew only `function_call` items. Three things the
upstream's Assembler writes were dropped on the way back, so the front server's client lost them:

1. `custom_tool_call` items (Codex's `apply_patch`): the call never arrived; Codex ended the turn as
   if it were done and nothing was edited.
2. `tool_search_call` items (Codex's client-side tool search): the call never arrived.
3. `namespace` on a `function_call` item: the item carries the short name plus the namespace; the
   front's Assembler looks calls up by the flat name (`namespace.name`), so the client got a plain
   function call without the namespace.

Result: the client of a delegating server now gets the same items, in the same order and with the
same call ids, as a client that talks to the other server directly. A custom call's input travels as
`{"input": <the text>}` (what `Assembler.feed` unpacks) and stays text — a patch that happens to be
valid JSON arrives as the same text. A tool search's `arguments` stay an object. A call the output
ended inside (`status: "incomplete"`) is never passed on as a finished call, as for `function_call`
before. Plain function calls, text, reasoning, usage and the stream end are byte for byte as they
were (the untouched lines of the two existing suites all pass unchanged).

## Related discussion

n/a — scoped and approved in this task's Helix spec review (requirements/design/tasks approved with
three reviewer additions, all included); no separate issue thread exists for the fork's serve code.

## Scope and cleanroom

Single area: the serve front-end's delegation path — `terminal/serve/remote.py` and its tests
`terminal/serve/test_remote.py` only. `responses.py` and `server.py` were read but not changed. No
engine code (C++/CUDA/HIP/SYCL/Metal) is touched. Cleanroom confirmed: `python3
tools/check_no_ggml.py --sources` reports "73 files carry provenance wording, 0 problem(s)"; no
`check_no_mmq` applies (no binaries built); zero ggml/llama.cpp/MMQ/MITNC-1.0 code. AI assistance
disclosed: written by an agent in this Helix task; every line of the diff was read and the checks
below were run by the agent in this sandbox.

## Approach

`_responses_round` now recognizes all three `CALL_ITEMS` types in the upstream's SSE stream:

- `response.output_item.added` opens an entry and yields the same `tool_start` event for a
  `custom_tool_call` or `tool_search_call` as it did for a `function_call`, named by a new
  `_call_name(item)` helper: the template's flat name (the item's `namespace` + short `name`), or the
  shared `CLIENT_TOOL_SEARCH` template name for a name-less `tool_search_call` (imported from
  `serve.responses` — no new constants, no import cycle: `serve.responses` imports only
  `serve.frontend`). A foreign item without `namespace`, or with `namespace: null`, keeps its name.
- `response.output_item.done` passes a completed call on as a `tool_call` event: a custom call with
  `{"input": <the item's input text>}`, a tool search with its `arguments` object, a function call
  with the parsed arguments as before. The front's own Assembler then rebuilds each item with the
  right type, namespace and text, exactly as it does for a local run. `custom_tool_call_input.delta`/
  `.done` and `function_call_arguments.done` stay unhandled: the Assembler regenerates them at close.
- The front-end route needed no other change (`remote_responses` included): the request's tool names
  are not needed, because the upstream item itself carries namespace + short name, and the front's
  Assembler resolves the kind from its own `names` map, built from the same request both servers parse.

The tests are driven by the real `Assembler` (`DelegatedCallItems(ScriptedBase)` in
`test_remote.py`): the scripted upstream events are exactly what the Assembler writes for the same
`Service.run` events, so the tests cannot drift from the real format, and the front's non-streaming
items are compared against that Assembler's own output (the per-Assembler item id excluded).

## Validation

Machine for all runs: this Helix sandbox (Ubuntu 24.04, x86-64, CPU-only; no GPU involved — the
delegated path is exercised with an in-process scripted engine host, per the ticket's limits).

**Passed:**

- Baseline at the branch point `ffcbf92c7`, from `terminal/`:
  `../.venv/bin/python -m pytest serve/test_remote.py serve/test_responses.py -q` →
  **129 passed, 1 skipped, 40 subtests passed** (41.1 s).
- Reproduction commit `0824a8f61`: the six new `DelegatedCallItems` tests **fail** on the unfixed
  round (custom call, tool search, namespaced call, mixed turn, incomplete call, streaming order);
  the suite's other 51 tests still pass (`pytest serve/test_remote.py -q --deselect ...DelegatedCallItems`
  → 51 passed, 5 subtests).
- Fix commit `5bc4abdb0` (HEAD): same two-file command →
  **136 passed, 1 skipped, 40 subtests passed** (41.4 s) — the baseline plus the seven new tests,
  with every pre-existing test unchanged.
- `python3 tools/check_no_ggml.py --sources` → "73 files carry provenance wording, 0 problem(s)".
- Whole diff vs `origin/main`: 2 files changed, 146 insertions(+), 8 deletions(-) — under the 200-line
  budget, no new files, no refactor.

**Failed:**

none observed.

**Not run:**

- No real engine, no model download, no real upstream server: the upstream is the suite's scripted
  stand-in host fed by the real `Assembler` (the ticket allows a stand-in). Behavior with a real
  model writing the calls is covered only indirectly, through the same Assembler a local run uses.
- `tools/check --only py-tests` and the full `tools/check` were not run in this sandbox (project
  validation policy: the unrelated Python suite is hang-prone here); the fork check will run the
  fork's Python tests and the Cascade-3 CPU build on the pull request. This change touches no C++,
  so the Cascade-3 build and the CUDA/HIP/SYCL/Metal compile checks are not expected to be affected.
- The two other delegation rounds (`_openai_round`, `_anthropic_round`) were code-read for the same
  class of loss and none was found (the upstream writes the flat name in chat `tool_calls` and
  Anthropic `tool_use` blocks, which the front passes through verbatim); no runtime test was added
  for them, as the ticket says to report such findings without fixing them.

## Quality and parity

n/a — no model math, kernels, quantization or sampling changed; the change only re-maps SSE events
between two servers, and its parity contract is the item comparison in the new tests.

## Limits

- If the two servers disagree about a tool (version drift), the front's `names` lookup misses and the
  item degrades to a plain `function_call` under the flat name — the same fallback a local server
  uses for an undeclared tool. Visible, never a silent drop.
- A custom call whose upstream item's `input` is not a string (not produced by a same-version
  upstream) is passed through verbatim and re-wrapped by the Assembler's own fallback — degraded, not
  silent.
- The response's per-item `id` fields still differ between the two Assemblers (each server names its
  own items); call ids, order, types, text and statuses match. This matches the ticket's contract
  ("the same items, in the same order and with the same call ids").
