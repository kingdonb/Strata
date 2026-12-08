"""Run configs that hold a secret stay readable by their owner only (kingdonb fork, docs/FORK.md).

A run config (strata-<model>.json) can hold the server's API key ("api_key") and, in this fork, the MCP servers its chat
uses ("mcp_servers"), whose "headers" or "env" often carry a key for that server. `strata launch` already writes its own
configs owner-only (strata_cli/launch/runner.py write_private: "it can hold the API key"). Setup's writer did not: it
writes a new temporary file and moves it over the config, so the result had the default mode (0664 on Ubuntu) even when
the file it replaced was 0600, and its .bak copy lost the mode the same way. Seen on chudmax on 2026-12-08, after an update.

The rule here: a config that holds a secret is written 0600; any other rewrite keeps the mode of the file it replaces, so
it never widens it; a new config without a secret gets the system's default, as before. Nothing happens on Windows, where
the mode bits do not decide who can read a file.
"""
from __future__ import annotations

import os
import shutil
import stat
from pathlib import Path

PRIVATE = 0o600
_MCP_KEYS = ("mcp_servers", "mcpServers")


def holds_secret(cfg) -> bool:
    """True when the config names an API key, or an MCP server with headers or an environment of its own."""
    if not isinstance(cfg, dict):
        return False
    if cfg.get("api_key"):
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
    """shutil.copyfile, then the source's mode on the copy: a .bak of a private config is private too."""
    shutil.copyfile(src, dst)
    if os.name == "nt":
        return
    try:
        shutil.copymode(src, dst)
    except OSError:
        pass
