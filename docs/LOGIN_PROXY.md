# Sign in once: a login proxy in front of the Strata page

You have several web apps at home or at work, and each one asks for its own password or key. A **login service** such as
Pocket ID ends that: you sign in there once, for example with a passkey, and every app that knows the service lets you in.

The Strata page has no login of its own. It asks for an API key. A small program in front of it, a **login proxy**, can do the
login for the page and add the key for you. Strata itself needs no change for this.

This page shows the settings that worked in a trial on 2026-12-26, what you see as a person, and what to watch out for.

## Two ways to get in

| | You bring the key | A login proxy adds the key |
| --- | --- | --- |
| What you do | Type the Strata API key once in each browser | Sign in at your login service |
| Who may come in | Whoever has the key | The group of people you name in the login service |
| Shutting one person out | Give each person a key of their own ([`"api_keys"`](DETAILS.md#network-access)), take that one away and start the page again | Take the person out of the group |
| What you need | Nothing more | A login service, a login proxy and HTTPS |

**Strata keeps its API key in both ways.** The login proxy does not replace the key. It knows the key, and you do not have to.
Never run the page without a key because "the proxy is in front of it".

```text
 browser ──HTTPS──> login proxy ──adds the page's key──> Strata page ──its own key──> model
                        │                                    │
                        │ "who is this?"                     └──> tool servers (tickets, readings, ...)
                        v
                  login service
```

## What it feels like

This is what a person saw in the trial, with Pocket ID as the login service:

| You open | What you do |
| --- | --- |
| The Strata page, for the first time | Passkey, the question "Stay signed in?", and once "Continue to Strata" |
| A second app behind the same login service, for the first time | Once "Continue to ...". No passkey |
| The second app again | Nothing. It opens |
| The Strata page in another browser | Passkey and "Stay signed in?" |

## The settings that worked

Tried with [oauth2-proxy](https://github.com/oauth2-proxy/oauth2-proxy) 7.15.6, [Pocket ID](https://pocket-id.org) 3.4.0 and the
Strata page of this fork at commit `3e018831a` (Strata 0.2.44). The names here are examples: `strata.example.com` is the page and
`id.example.com` is the login service.

The recipe is for Linux with [Podman](https://podman.io), everything on one computer. The model can run on another one.

**Use this login proxy for Strata only.** It gives the Strata key to everything it passes requests to. If you add another app to it,
that app gets your key. Give the other app a login proxy of its own.

### 1. Start the page with a key

If your page already asks for a key, take that one and go on with step 2. Otherwise set the key at the start. The trial used the
[page without a model of its own](DETAILS.md#a-front-end-without-an-engine---engine-remote):

```sh
cd terminal/serve
export STRATA_API_KEY="THE-KEY-OF-THE-STRATA-PAGE"
export STRATA_ENGINE_API_KEY="THE-KEY-OF-THE-MODEL"
python server.py --engine remote --engine-url http://THE-COMPUTER-WITH-THE-MODEL:8080 --host 127.0.0.1 --port 8080
```

With `--host 127.0.0.1` only programs on this computer reach the page. Everyone else has to come through the login proxy.

### 2. In the login service

Make a group with the **name** `strata-users` and put the people in. Pocket ID also asks for a "friendly name"; that one does not
count here. Then add a client. That is the entry by which the login service knows the Strata page. Pocket ID calls it an OIDC
client, after OpenID Connect, the common language of such logins.

- **Client ID** `strata`, with a client secret. That is the login proxy's own password at the login service.
- **Callback URL** `https://strata.example.com/oauth2/callback`. The login service sends people back to this address, and to no other.
- **PKCE** on. It makes a login that somebody copied on the way useless.
- **Allowed group** `strata-users`.

The email address of each person has to be marked as verified. If it is not, oauth2-proxy answers "403 Forbidden".

### 3. A folder with three secret files

```sh
umask 077; mkdir -p login
printf 'Bearer %s' "THE-KEY-OF-THE-STRATA-PAGE" > login/strata-authorization
printf %s "THE-CLIENT-SECRET"                   > login/client-secret
printf %s "$(openssl rand -hex 16)"             > login/cookie-secret
```

- The first file gets **the key from step 1**. The word `Bearer` and one space belong into the file, in front of the key. It must be one key. If
  your page has several, separated by commas, take one of them: the page refuses a whole list.
- There must be **no line break at the end** of a file. oauth2-proxy uses the file as it is. In the trial a line break after the
  client secret gave "500 Internal Server Error" after the login. `printf` as above writes none; `echo` does.

### 4. `login/oauth2-proxy.yaml`: where to, and with which key

```yaml
server:
  bindAddress: "127.0.0.1:4180"
upstreamConfig:
  upstreams:
    - id: strata
      path: /
      uri: http://127.0.0.1:8080        # the Strata page
      timeout: 600s                     # the default of 30s cuts off long answers that are not streamed
injectRequestHeaders:                   # goes to every upstream above, so list only the Strata page there
  - name: Authorization                 # what the browser sends under this name is thrown away
    values:
      - secretSource:
          fromFile: /login/strata-authorization
providers:
  - id: pocket-id
    provider: oidc
    clientID: strata
    clientSecretFile: /login/client-secret
    scope: "openid profile email groups offline_access"
    code_challenge_method: S256         # PKCE
    allowedGroups: [strata-users]
    oidcConfig:
      issuerURL: https://id.example.com
```

oauth2-proxy has two settings files. It calls this one its "alpha config": the newer format, which may change without notice. So use
a fixed version of oauth2-proxy, and try a new one before you switch.

### 5. `login/oauth2-proxy.toml`: the login itself

```toml
redirect_url = "https://strata.example.com/oauth2/callback"
email_domains = ["*"]                   # who may come in is decided by the group
cookie_secret_file = "/login/cookie-secret"
cookie_samesite = "lax"                 # important, see "Watch out for"
cookie_refresh = "50m"                  # ask the login service again before its token runs out (60 minutes at Pocket ID)
api_routes = ["^/[^?]"]                 # everything but the start page: 401 instead of a detour to the login
skip_provider_button = true
reverse_proxy = true
trusted_proxy_ips = ["127.0.0.1/32"]    # the address of the program that does HTTPS
whitelist_domains = ["id.example.com"]  # needed for signing out
```

### 6. Start the login proxy

```sh
podman run -d --name strata-login --network host --userns=keep-id:uid=65532,gid=65532 \
  -v "$PWD/login:/login:ro" quay.io/oauth2-proxy/oauth2-proxy:v7.15.6 \
  --config /login/oauth2-proxy.toml --alpha-config /login/oauth2-proxy.yaml
```

- `-v` shows your folder `login` to the container under the name `/login`. That is why the settings say `/login/...`.
- The program in the container runs as user 65532 and not as you. `--userns=...` lets it read your files, and nobody else.
- `127.0.0.1` inside a container normally means the container itself. `--network host` makes it mean the computer, so that the login
  proxy finds the page.

With Docker the same line without `--userns=...` should work once the folder belongs to that user (`sudo chown -R 65532 login`). That was
not tried.

In front of it you need something that does HTTPS for `strata.example.com` and passes the requests on to port 4180. In the trial
that was Traefik 3.6 with its default settings. The login service has to be running and reachable first: without it, oauth2-proxy
stops at the start.

## For Kubernetes administrators

We planned this for our own cluster on 2026-12-02. It is not switched on there yet, so this part is a plan and not a tried recipe. On 2026-12-26 we
compared the plan with our cluster and with the source code of the programs. The points about addresses, labels, keys and the order come from that.

- **The addresses above are for one computer.** In a pod, `127.0.0.1` is the pod itself. There the login proxy listens on `0.0.0.0:4180`, and `uri`
  is the address of the page's Service.
- **Give the login proxy labels of its own.** With the labels of the page, the page's Service would send people to the wrong pods, and
  every rule that lets the page through would let the proxy through too, for example to a tool server.
- **Put the login proxy in first, and switch the route later.** Let it run beside the page while people still use the key. Look at it through a
  port-forward: `/ping` answers 200, and `/` leads to the login service. Then switch the route in a change of its own, so that the way
  back is one step.
- **One value switches between the two ways.** For "bring your own key" the route goes to the page. For the login it goes to the
  login proxy, and the proxy goes to the page. The page is the same in both.
- **Two keys in two Secrets.** The page's key (`STRATA_API_KEY`) is for the page, and the login proxy sends it. The key of the engine
  (`STRATA_ENGINE_API_KEY`) is for the page alone. Let the deployment fail when the page's key is missing; Strata itself only warns.
- **Best is a page key that only the login proxy has.** `STRATA_API_KEY` can hold several keys, separated by commas. Add one for the proxy, and
  the keys of people and programs can change without it. The proxy gets only its own key, with `Bearer` and one space in front. After a
  change of the proxy's key, start both again: each reads it only at its start. One fault to know about: with several keys, Strata's own
  tools cannot ask the page for its status. This matters only where the page and the model run on the same computer.
- **Let only the login proxy reach the page**, with a NetworkPolicy. Take that as a second fence. Depending on the network plugin it
  may not hold back programs that run on the node's own network. The first fence is the Strata key, in both ways.
- **`trusted_proxy_ips` is the address your gateway's requests come from, as the login proxy sees it.** For a gateway on the node's own network
  that can be the node's address on the pod network. A wrong address costs you the visitor's address in the logs. Never leave
  the setting out: then every sender is trusted.
- **Ask `/health` for the probes**, at the page itself and not through the login proxy. It needs no key, and it answers also
  when the model is down.
- **The login service needs one address for everyone.** The login proxy must reach it under the same name as the browser. If the
  name leads somewhere else inside the cluster, give the pod the right address with `hostAliases`.
- **The login proxy stops at its start when the login service is away,** and the cluster then tries again with longer and longer pauses. oauth2-proxy
  has a setting for that, `skipDiscovery`, with the addresses of the login service written down. We have not tried it.
- **Give the login proxy time to end.** Kubernetes stops a pod after 30 seconds, and that cuts a long answer. Set
  `terminationGracePeriodSeconds` to the longest answer you expect, for example the `timeout` from step 4.

## From five logins to one

We have five things that could each ask for a login. This is how it comes down to one:

| | How you get in |
| --- | --- |
| The dashboard of the Kubernetes cluster | It knows the login service itself |
| Hermes, our agent | It knows the login service itself |
| The Strata page | The login proxy on this page |
| Chudmax, our tickets | You do not sign in to it. The page's server talks to it |
| Mecris, our readings | You do not sign in to it. The page's server talks to it |

The last two are [tool servers](MCP_NEW_MODEL.md) that the page uses.

**The price of this:** a tool server talks to the page's server and does not learn which person is asking. Everyone who may use the page
can get the same answers. That fits tools that only read, for people who may all know the same. Do not connect a tool this way that
changes something, or that shows one person's private things to people who should not see them.

Look at Strata's own tools with the same eyes. When the page and the model run on the same computer, they can also install, start,
stop and remove models. When the model runs on another computer, they only look. `"mcp": {"builtin_strata": false}` switches them off.

## Good to know

**When the login has run out while the page is open,** the header says "Signed out" and a message asks you to reload the page. **Reload it.**
You are signed in again without a passkey, as long as you are still signed in at the login service. Your chat and the question you
sent are still there. Without the `api_routes` line the message is "Failed to fetch", and the page says "Server not reachable".

A reload loses text that you typed and did not send. To keep it, open the page in a second tab and sign in there. The first tab comes back by
itself after some seconds.

Up to `v0.2.44-mbp.rtx.1` the page says instead that the server needs an API key, or that your key was not accepted. That is misleading here:
you do not need a key. Reload the page there too. The request monitor for developers (`--api-monitor`, off by default) still asks for a key.

**An answer that is running is finished,** also when the login runs out in the middle.

**Taking somebody out of the group** works within an hour with these settings, not at once. The login proxy asks again after 50 minutes
(`cookie_refresh`), and Pocket ID's access token lasts 60 minutes unless you change it for the client. Keep `cookie_refresh` a little
shorter than the token: then a renewal that fails for a moment can be tried again while the old token is still good. A longer time in
either place keeps the person in for longer. **Without the two settings `cookie_refresh` and `offline_access`, a person you took out can stay in
for up to 7 days.**

**Signing out.** The page has no button for it. `https://strata.example.com/oauth2/sign_out` alone does not help: the login service still
knows you and lets you in again at once. This address signs you out of both, after you confirm it:

```text
https://strata.example.com/oauth2/sign_out?rd=https%3A%2F%2Fid.example.com%2Fapi%2Foidc%2Fend-session
```

Other apps can stay open until their own login runs out. The chats stay in the browser too, so clear them on a computer that you share.

**When the login service is down,** nobody can sign in, and the login proxy cannot start. People who are signed in can go on until their
token runs out, so for an hour at most. When the service is back, they reload the page.

## Watch out for

- **Keep `cookie_samesite` at `lax`.** Your browser sends the login along by itself, also when another web page starts a request. `lax`
  keeps it from doing that for pages of other sites. That matters for the chat: with an API key set, Strata does not check which web
  page sends a plain chat request. For chats with tools or skills and for changes to the settings it still checks that.
- **Put only apps you trust under the same domain,** here `example.com`. `lax` does not hold those back. They could start plain chats
  with your login. That is one thing a typed key does better: the browser never sends it by itself.
- **Nobody should get past the login proxy without the key.** Let the page listen on `127.0.0.1`, or let only the proxy reach it. If
  somebody gets there anyway, the page still asks for the key.
- **Programs cannot sign in with a passkey.** A coding tool or a script gets 401 from the login proxy, also with the right Strata key.
  Give such programs an address without the login proxy, for example the engine's own, and a key.
- **Plain HTTP does not work.** The login cookie is only sent over HTTPS, and passkeys need HTTPS too.

## What was tried

On 2026-12-26. The page, the login proxy, the login service and Traefik ran in containers on one Linux computer. The browser ran on a
Mac: Chromium without a window, with a software passkey. A stand-in took the place of the model and sent words with pauses, so
nothing here says anything about a model's speed.

| Tried | Result |
| --- | --- |
| Nobody signed in | The page leads to the login. `/mcp`, `/skills`, `/v1/models`, `/status`, `/metrics` and the chat answer 401 |
| Signed in, no key typed | The page, the chat, `/mcp` and `/skills` work |
| The browser sends an `Authorization` header of its own | It is replaced. A second app that shows what arrives saw only the key from the file |
| The key in the browser | Not found in 551 answers of the page and the login service, nor in the browser's storage. The text of streamed answers was not searched |
| A person outside the group | Refused by Pocket ID. With the group checked by oauth2-proxy alone: "403 Forbidden" |
| 60 words, one every 0.1 s | Arrived one by one, largest gap 0.14 s |
| 40 s of silence, then a word every second for 4 minutes | All 240 words, one by one, largest gap 1.1 s. The same with a login that ran out in the middle |
| An answer that is not streamed and takes 45 s | Arrives with `timeout: 600s`. With the default of 30 s: "502" after 30 s |
| Eight requests at once for a minute, the login renewed every 15 s | 480 of 480 answered |
| A person taken out of the group, with the hour made a minute in both places | Shut out after 43 s |
| The same without `cookie_refresh` and `offline_access` | Still in when the test ended, after 34 s |
| The login service stopped, with the hour made a minute | The signed-in person went on for 60 s, then got 401. After the service was back, a reload was enough |
| A chat started by a web page of another site | Did not reach the model |
| A chat started by another app under the same domain | A plain chat reached the model. With tools or a skill it did not |

There were two rounds. The second one used the files and the start line as printed above, with other names and ports, a certificate of our
own and shorter times to see the renewal. `cookie_refresh` was `1h` in the file then; the 50 minutes come from oauth2-proxy's documentation. The two rows about long answers are from the first round: the same settings, but the login
proxy ran as root in its container.

**Not tried:** a real model behind it, Docker, Safari and Firefox, a phone, other login services or login proxies, the Kubernetes part, and an
answer that takes longer than 5 minutes.
