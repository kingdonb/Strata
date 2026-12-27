"""Run configs that hold a key are readable by their owner only (Linux and macOS).

A run config (strata-<model>.json) can hold the server's API key, and the headers or the environment of an MCP server, which often carry a key too. `strata launch` writes its own configs 0600
(strata_cli/launch/runner.py write_private). Every other writer makes a temporary file and moves it over the config, or a copy beside it, and such a new file has the system's default mode: 0644, on Ubuntu 0664.
So each of them calls prepare() first. It does nothing on Windows, where the mode bits do not decide who reads a file, and for a config without a key.
"""
from __future__ import annotations

import json
import os
from pathlib import Path


def holds_secret(cfg) -> bool:
    """Does this run config hold a key of the server, or an MCP server with headers or an environment of its own?"""
    if not isinstance(cfg, dict):
        return False
    if str(cfg.get("api_key") or "none").lower() != "none":            # "none": served without a key on purpose
        return True
    if cfg.get("api_keys") or cfg.get("telemetry_read_key"):
        return True
    return any(isinstance(entry, dict) and (entry.get("headers") or entry.get("env"))
               for key in ("mcp_servers", "mcpServers") if isinstance(cfg.get(key), dict) for entry in cfg[key].values())


def key_text(value) -> str | None:
    """A run config's "api_key" as the one text that --api-key and a launch take: a list of keys becomes "k1,k2", which the server reads as the same keys.
    None: there is no key ("none" is served without one on purpose). "": there are keys, but no text for them, because a key with a comma in it would
    become two keys, and the one key "none" would serve without a key."""
    if isinstance(value, (list, tuple)):
        keys = [k for k in (str(k).strip() for k in value) if k]
        text = ",".join(keys)
        return "" if any("," in k for k in keys) or text.lower() == "none" else text or None
    text = str(value or "").strip()
    return text if text and text.lower() != "none" else None


def prepare(target, path, cfg=None) -> None:
    """Call this before `target` is written: the temporary file that replaces the run config `path` with `cfg`, or (no `cfg`) a copy of `path`.
    When the config holds a key, or `path` is its owner's only already, `target` is made empty and 0600 here, so nobody else can read it at any moment. Otherwise nothing happens.
    Raises OSError when `path` cannot be read or the file cannot be made, as the write that follows would."""
    if os.name == "nt":
        return
    try:
        old = os.stat(path)
    except OSError:
        old = None                                     # the first config of this name
    if cfg is None:
        try:
            cfg = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        except ValueError:                             # (an OSError goes on: `target` can be the last good copy, and the copy that follows would fail too)
            pass
    if not holds_secret(cfg) and (old is None or old.st_mode & 0o077):
        return
    Path(target).unlink(missing_ok=True)               # one that a stopped run left can be readable
    fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        if old is not None:
            os.fchown(fd, old.st_uid, old.st_gid)      # rewritten with sudo: it stays the account's whose config it was, which could not read it otherwise
    except OSError:
        pass                                           # only root may give a file away
    finally:
        os.close(fd)
