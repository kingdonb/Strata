# Requirements: Carry custom tool calls, tool searches and namespaces through a delegated /v1/responses round

## Background

A Strata server can delegate its `/v1/responses` requests to another Strata server (`RemoteEngine` in
`terminal/serve/remote.py`). The round function `_responses_round` reads the upstream server's SSE
stream and turns it back into `Service.run`-style events; the front server's own `Assembler`
(`terminal/serve/responses.py`) builds the client's output items again.

`_responses_round` (remote.py L744-793) knows only `function_call` items. The upstream Assembler also
writes three things it drops, so a delegated client loses them:

1. `custom_tool_call` items (Codex's `apply_patch`): the input travels in
   `response.custom_tool_call_input.delta`/`.done` and in the whole item at `response.output_item.done`.
2. `tool_search_call` items (Codex's client-side tool search): `arguments` as an object, only in
   `response.output_item.done`.
3. `namespace` on a `function_call` item: the item carries the short name plus the namespace; the
   front Assembler looks calls up by the flat name (`namespace.name`), so a short name finds nothing
   and the client gets a plain function call without the namespace.

What a person sees today: Codex through a delegating server says it edits a file, no call arrives,
the turn ends as if it were done, and nothing is edited.

## User stories

1. As a Codex CLI user behind a delegating front-end, when the model runs `apply_patch` (a `custom`
   tool) I receive the `custom_tool_call` item with the patch text verbatim, so my client runs the patch.
2. As a Codex CLI user behind a delegating front-end, when the model calls the client-side
   `tool_search` I receive the `tool_search_call` item with its `arguments` object, so I can answer
   the search and continue the turn.
3. As a client using tools declared inside a namespace (Codex MCP and agent tools), when the model
   calls one I receive the item with its `namespace` (and the short name), so my client matches the
   call to the declared tool and the next round's input round-trips.
4. As a client, a call the output ended inside (`status: "incomplete"`) is never handed to me as a
   finished call.
5. As a client of the plain features (plain function calls, text, reasoning, usage, stream end), I
   see exactly what I saw before this change.

## Acceptance criteria

1. Reproduction first: three tests in `terminal/serve/test_remote.py`, one per case, red on `main`.
   The scripted upstream events are produced by the **real `Assembler`** (driven with the
   `Service.run` events it would receive), so the test cannot drift from the real format.
2. After the fix, for each case the front server's non-streaming `output` items equal the same
   Assembler's own `response["output"]` items (the per-Assembler `id` field excluded): same types,
   same order, same `call_id`s, same text.
3. A custom call: the event's arguments are `{"input": <the text>}` (what `Assembler.feed` unpacks).
   The input is text, not JSON: a patch that happens to be valid JSON arrives as the same text.
   No `tool_args` events are emitted for a custom call; the Assembler sends its input whole, at the end.
4. A tool search: `arguments` arrive as an object, never a JSON string.
5. A namespaced call: the client's item carries `namespace` and the short name (as a direct client gets).
6. A call whose `response.output_item.done` says `status: "incomplete"` is never passed on as a
   finished call — the front client's item ends `incomplete`, as it does for `function_call` today.
7. Streaming: for a custom call the front client's SSE event-name sequence matches the upstream
   Assembler's own sequence (added → input delta → input done → item done → completed).
8. Plain function calls, text, reasoning, usage and the stream end stay byte for byte as they are.
   The existing `serve/test_remote.py` and `serve/test_responses.py` pass unchanged.
9. Limits: only `terminal/serve/remote.py` and `terminal/serve/test_remote.py` change (responses.py
   and server.py are read-only). Under 200 changed lines with tests. No refactor, no new files. No
   model download and no real engine: a scripted stand-in host is enough.
10. Nothing is written to, commented at, or opened at the upstream repository, and no links or
    `owner/repo#number` references to it appear.

## Baseline (measured, for the PR body)

`main` @ `1ec53015e`, sandbox `.venv`, from `terminal/`:

- `../.venv/bin/python -m pytest serve/test_remote.py -q` → 51 passed, 5 subtests passed
- `../.venv/bin/python -m pytest serve/test_responses.py -q` → 78 passed, 1 skipped, 35 subtests passed
- both together → 129 passed, 1 skipped, 40 subtests passed (41.9 s)

## Open Questions

None — the fault, the format and the fix shape were all verified against the current code; the one
judgment call (scripted-host tests driven by the real Assembler, per the task's own recommendation)
is recorded in design.md.
