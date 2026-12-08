# Giving a new model its MCP tools

Every model you set up in Strata has its own settings. The MCP servers its chat can use are part of those settings.
So when you onboard a new model, it starts with none of the tool servers your other models have. This page shows how
to give it the same ones, and how to check that it worked.

We found this on chudmax on 2026-12-04. chudmax is our Strata host: Ubuntu, one RTX 5060 Ti, the fork's Terminal
0.2.26. Qwen3.8 and Inkling had our `chudmax-tickets` server. The new Qwen4-35B-A3B did not. Nothing was broken: the
new model simply had a new settings file.

## Why a new model has no tools

- Each model has a run config: `~/.local/share/strata/install/strata-<model>.json`. Qwen4's Compact build, for
  example, is `strata-qwen4-35b-a3b-compact.json`.
- The MCP servers are listed in that file under `"mcp_servers"`, and their limits under `"mcp"`. (The file format is
  in [DETAILS.md, "Tools from MCP servers"](DETAILS.md#tools-from-mcp-servers).)
- Each time `strata launch` starts a model, it copies them from that file into the launch's own settings
  (`~/.local/state/strata/launch/<preset>.json`). The server reads them from there.
- When `strata launch` sets up a model whose run config already exists, it keeps that file's MCP servers
  (`terminal/strata_cli/launch/adopt.py`). Updates kept them too: on 2026-12-03, `strata update` and
  `strata install --update` left all three of chudmax's run configs unchanged.
- **A new model, or a new size of a model you already have, is a new file.** It starts with no `"mcp_servers"`.

So this is a step for every model you onboard. It is also needed for every size: Qwen4's Balanced and Ultra builds
each get their own file.

## The steps

These are for a Terminal install on Linux or macOS. Run them on the machine that serves the model.

### 1. Find the new model's run config, and the one to copy from

This lists every run config, newest first, with the MCP servers each one has:

```bash
cd ~/.local/share/strata/install && python3 - <<'EOF'
import glob, json, os
for p in sorted(glob.glob("strata-*.json"), key=os.path.getmtime, reverse=True):
    d = json.load(open(p))
    print(p, d.get("model_name"), list(d.get("mcp_servers", {})), d.get("mcp"))
EOF
```

On chudmax it showed:

```
strata-qwen4-35b-a3b-compact.json qwen4-35b-a3b-compact [] None
strata-inkling-2-mini-sq-10.json inkling-2-mini-sq-10 ['chudmax-tickets'] {'max_rounds': 16}
strata-q2_0.json qwen3.8-flash-next-q2_0 ['chudmax-tickets'] {'max_rounds': 16}
strata-qwen36-q8_0.json qwen3.6-35b-a3b-q8_0 [] None
```

The new model is the one at the top with `[]`.

### 2. Back it up

```bash
cd ~/.local/share/strata/install && cp -p strata-qwen4-35b-a3b-compact.json strata-qwen4-35b-a3b-compact.json.pre-tickets.bak
```

### 3. Copy the servers in

Set `FROM` to a config that has the servers, and `TO` to the new one. This copies `"mcp_servers"` and `"mcp"` and
changes nothing else:

```bash
cd ~/.local/share/strata/install && FROM=strata-q2_0.json TO=strata-qwen4-35b-a3b-compact.json python3 - <<'EOF'
import json, os
src = json.load(open(os.environ["FROM"]))
dst_path = os.environ["TO"]
dst = json.load(open(dst_path))
dst["mcp_servers"] = dict(src["mcp_servers"])
if "mcp" in src:
    dst["mcp"] = dict(src["mcp"])
tmp = dst_path + ".tmp"
json.dump(dst, open(tmp, "w"), indent=1)
os.chmod(tmp, 0o600)
os.replace(tmp, dst_path)
print(dst_path, list(dst["mcp_servers"]), dst.get("mcp"))
EOF
```

- **The file is made readable by you only** (`0600`). An MCP entry with `"headers"` holds a key, so the new file
  should be as private as the one you copied from.
- **Updates keep it that way** from the first fork release after v0.2.29-mbp.rtx.1. Before that, setup rewrote a run config readable
  by every user on the machine (`0664` on Ubuntu) when it updated a model, and its `.bak` copy too. If you updated
  with an earlier release, check with `ls -l ~/.local/share/strata/install/` and make each config that holds a key
  private again:

  ```bash
  cd ~/.local/share/strata/install && for f in strata-*.json*; do grep -q '"headers"\|"api_key"' "$f" && chmod 600 "$f"; done
  ```
- **To copy one server**, not all of them, replace the `dst["mcp_servers"] = ...` line with
  `dst.setdefault("mcp_servers", {})["chudmax-tickets"] = src["mcp_servers"]["chudmax-tickets"]`.
- **You don't need to copy the built-in `strata` server.** On chudmax it was offered next to `chudmax-tickets`
  without being listed in the run config.

### 4. Start the model again

The running model read its settings when it started, so it needs a restart. First check what is serving, then stop
that preset by name:

```bash
strata launch --status
```

```bash
strata launch --stop --preset "Compact 128K"
```

```bash
strata launch --preset "Compact 128K" --no-tui --yes
```

Use your own preset's name; `strata launch --list-presets` lists them. Always stop by name. A bare
`strata launch --stop` stops whatever is running, which may not be the model you meant.

### 5. Check that it worked

**The launch carries the servers.** The launch's settings file should now list them:

```bash
python3 -c "import json; d = json.load(open('$HOME/.local/state/strata/launch/compact-128k.json')); print(list(d.get('mcp_servers', {})), d.get('mcp'))"
```

**The server has started them.** `GET /mcp` on the model's server lists each MCP server, its state and its tools:

```bash
K=$(strata launch --show-key --preset "Compact 128K" | grep -o 'sk-strata-[A-Za-z0-9_-]*' | head -1)
curl -s -H "Authorization: Bearer $K" http://127.0.0.1:8080/mcp | python3 -c "
import json, sys
for s in json.load(sys.stdin)['servers']:
    print(s['name'], s['status'], s['transport'], s['error'], len(s['tools']), 'tools')"
```

On chudmax, after the restart:

```
chudmax-tickets ready http None 7 tools
strata ready stdio None 9 tools
```

`ready` with no error is what you want. A server that could not start says why in `error`.

**The chat uses them.** Open the chat page and ask something only the tool can answer, such as "list the open
tickets". Each tool call shows as a small block in the chat.

## Things to know

- **Only requests that ask get the tools.** The web chat asks for them (`"strata_mcp": true`). An API client such as
  an editor or an agent sees the plain API and brings its own tools.
- **The desktop app has its own place for this:** Models → your model → Expert settings → Add tool server. We have
  not used that path; this page covers the Terminal.
- **`strata serve --mcp-config FILE`** reads servers from one file in Claude Desktop's format. It is for running the
  server by hand; `strata launch` uses the run config.
- **MCP tools run with your user's rights,** and the model decides when to call them. Add only servers you trust.

## Checklist for each new model

1. Set up the model.
2. Copy `"mcp_servers"` and `"mcp"` into its run config (steps 1 to 3).
3. Restart it by preset name (step 4).
4. Check `GET /mcp` shows each server `ready` (step 5).
5. Repeat for each size of the model you set up.
