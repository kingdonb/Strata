# MCP tools for every model

Write your MCP servers down once, in one file. Every model on this computer then has them: the ones you use now, a
new one, another size, and the same model after an update.

- Linux and macOS: `~/.config/strata/mcp.json`
- Windows: `%APPDATA%\Strata\mcp.json`

Strata reads the file each time a model starts. It never writes or creates it.

Earlier the servers belonged to each model's own settings, and a new model started with none. We copied them by hand
for every model we set up on chudmax, our Strata host (first noted on 2026-12-04). You no longer need to.

## Write the file

It has the same shape as Claude Desktop's `mcpServers` block:

```json
{
  "mcpServers": {
    "tickets": {"url": "http://127.0.0.1:3000/mcp", "headers": {"Authorization": "Bearer <your key>"}},
    "notes": {"command": "npx", "args": ["-y", "@modelcontextprotocol/server-filesystem", "/home/me/notes"]}
  },
  "mcp": {"max_rounds": 16}
}
```

`"mcp"` holds the limits and can be left out. All fields are in
[DETAILS.md, "Tools from MCP servers"](DETAILS.md#tools-from-mcp-servers). You don't list Strata's own `strata`
server: it is there without an entry.

If an entry has `"headers"` or `"env"`, it often holds a key. Make the file yours only; Strata warns at the start when
others can open it:

```bash
chmod 600 ~/.config/strata/mcp.json
```

Then start the model again. A model reads the file only when it starts.

## Move the servers you have

If a model you set up earlier has the servers in its run config, this writes them into the new file. It stops when the
file is already there, and changes nothing in the run config. Set `FROM` to the run config that has them:

```bash
cd ~/.local/share/strata/install && FROM=strata-q2_0.json python3 - <<'EOF'
import json, os
src = json.load(open(os.environ["FROM"]))
path = os.path.expanduser("~/.config/strata/mcp.json")
os.makedirs(os.path.dirname(path), exist_ok=True)
with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as f:
    json.dump({"mcpServers": src.get("mcp_servers") or src["mcpServers"], "mcp": src.get("mcp") or {}}, f, indent=2)
print(path)
EOF
```

A model that still has its own entry keeps using its own. To see which run configs have one:

```bash
cd ~/.local/share/strata/install && python3 - <<'EOF'
import glob, json
for p in sorted(glob.glob("strata-*.json")):
    d = json.load(open(p))
    if isinstance(d, dict):
        print(p, list(d.get("mcp_servers") or d.get("mcpServers") or {}))
EOF
```

## One model that differs

A model's run config (`~/.local/share/strata/install/strata-<model>.json`) has the last word for that model:

- An entry with the same name under `"mcp_servers"` replaces the shared one.
- `"mcp_servers": {"tickets": {"disabled": true}}` leaves the shared `tickets` server out.
- A value under `"mcp"` replaces the shared value.

## A server in a Kubernetes cluster on the same computer

A program on a cluster's node can reach the cluster's services, but the computer's own DNS does not know their names.
Give the entry the address of the cluster's DNS server as `"dns"`, and the service's full name in the `"url"`:

```json
{"mcpServers": {"tickets": {"url": "http://tickets.tools.svc.cluster.local:8080/mcp", "dns": "10.43.0.10"}}}
```

- The full name is `<service>.<namespace>.svc.cluster.local`. The short forms work only inside the cluster.
- `10.43.0.10` is the usual address with k3s, and `10.96.0.10` with kubeadm. To see yours:
  `kubectl -n kube-system get service kube-dns`.
- Strata asks for the address each time it connects. A service that was deleted and made again has a new address, and
  Strata finds it.
- Only this entry uses that DNS server. The computer's own DNS stays as it is.

On chudmax (k3s) this reached our ticket server from a program on the host on 2026-12-26: 7 tools.

## Check that it worked

The start says which servers came from the file:

```
[strata] MCP servers for every model, from /home/me/.config/strata/mcp.json: tickets, notes
[strata] MCP server 'tickets': 7 tools (list_tickets, get_ticket, ...)
```

`GET /mcp` on the model's server lists each server with its state and its tools. The Monitor tab shows the same.
`ready` with no error is what you want.

- **The file cannot be read:** the start stops and names the file. A model that came up without its tools would hide
  the mistake.
- **An address does not answer:** the model starts without these tools, and says so. Strata tries again when somebody
  opens the page or asks something, at most every 30 seconds. So a server that starts later than Strata is found.
- **A program does not start:** it is not tried again. Correct the entry and start the model again.

## Things to know

- **Only requests that ask get the tools.** The web chat asks for them (`"strata_mcp": true`). An API client such as
  an editor or an agent sees the plain API and brings its own tools.
- **A page in front of another Strata** ([`--engine remote`](DETAILS.md#a-front-end-without-an-engine---engine-remote))
  reads the file on its own computer.
- **A strictly offline start (`--offline`) leaves the file out** and says so.
- **`--mcp-config FILE`** names one more file, for a server you run by hand. Its entries come before all others.
- **MCP tools run with your user's rights,** and the model decides when to call them. Add only servers you trust. When
  the page can be reached from other devices, everybody who has its API key can use the tools: never serve without a
  key there.
