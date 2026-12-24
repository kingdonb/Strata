"""Run configs that hold a secret stay readable by their owner only (kingdonb fork, docs/FORK.md).

A run config (strata-<model>.json) can hold the server's API key ("api_key") and, in this fork, the MCP servers its chat
uses ("mcp_servers"), whose "headers" or "env" often carry a key for that server. `strata launch` already writes its own
configs owner-only (strata_cli/launch/runner.py write_private: "it can hold the API key"). Setup's writer did not: it
writes a new temporary file and moves it over the config, so the result had the default mode (0664 on Ubuntu) even when
the file it replaced was 0600, and its .bak copy lost the mode the same way. Seen on chudmax on 2026-12-08, after an update.
The web page's Model settings, the Qwen4 engine move, the move of the model files and `strata models reset` did the same.

The rule here: a config that holds a secret is written 0600; any other rewrite keeps the mode of the file it replaces, so
it never widens it; a new config without a secret gets the system's default, as before. Nothing happens on Windows, where
the mode bits do not decide who can read a file.

A writer makes its temporary file with create_private, writes into it, then calls chmod_for: nobody else can read the file
in between. The keys of a run config that hold a secret are "api_key", "api_keys" (the keys themselves are its names),
"telemetry_read_key", and "headers" and "env" of an entry of "mcp_servers" / "mcpServers".
"""
from __future__ import annotations

import json
import os
import shutil
import stat
from pathlib import Path

PRIVATE = 0o600
_KEYS = ("api_key", "api_keys", "telemetry_read_key")
_MCP_KEYS = ("mcp_servers", "mcpServers")


def holds_secret(cfg) -> bool:
    """True when the config names a key of the server, or an MCP server with headers or an environment of its own."""
    if not isinstance(cfg, dict):
        return False
    if any(cfg.get(key) for key in _KEYS):
        return True
    for key in _MCP_KEYS:
        servers = cfg.get(key)
        if not isinstance(servers, dict):
            continue
        for entry in servers.values():
            if isinstance(entry, dict) and (entry.get("headers") or entry.get("env")):
                return True
    return False


def mode_for(path, cfg) -> int | None:
    """The mode a rewrite of `path` with `cfg` should have: 0600 for a secret, else the current file's mode; None (leave the
    default) for a new file without a secret, or on Windows."""
    if os.name == "nt":
        return None
    if holds_secret(cfg):
        return PRIVATE
    try:
        return stat.S_IMODE(os.stat(path).st_mode)
    except OSError:
        return None


def create_private(target, path, cfg) -> None:
    """Make `target` (the temporary file about to replace `path`, or its .bak) empty and owner-only before anything is written
    into it; chmod_for sets the mode it ends with. An earlier file of that name goes first, with whatever mode it had. Nothing
    is made where mode_for leaves the default. Raises OSError, as the write that follows would."""
    if mode_for(path, cfg) is None:
        return
    Path(target).unlink(missing_ok=True)
    os.close(os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, PRIVATE))


def chmod_for(target, path, cfg) -> None:
    """Give `target` (the temporary file about to replace `path`, or `path` itself) the mode mode_for chooses. Never raises."""
    mode = mode_for(path, cfg)
    if mode is None:
        return
    try:
        os.chmod(target, mode)
    except OSError:
        pass


def copy_keeping_mode(src, dst) -> None:
    """shutil.copyfile with the source's mode on the copy: a .bak of a private config is private too, and so is the .bak of a
    config that holds a secret and was left readable by an earlier Strata."""
    try:
        cfg = json.loads(Path(src).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        cfg = None
    create_private(dst, src, cfg)
    shutil.copyfile(src, dst)
    chmod_for(dst, src, cfg)
