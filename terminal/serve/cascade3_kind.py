"""Nemotron-Labs-Cascade-3-30B-A3B engine metadata as serve sees it.

Cascade-3 runs as a sibling engine binary (``strata-cascade3``,
architecture ``nemotron_h_moe``).  It has no drafter, no vision encoder,
and does not use Mistral's Tekken tokenizer.
"""
from __future__ import annotations

import os
import secrets
import sys
from pathlib import Path

ARCH = "nemotron_h_moe"
ARCH_ALIASES = ("nemotron_h_moe", "nemotron_h")
EXE_PREFIX = "strata-cascade3"
REFERENCE = "component:strata-cascade3"

BOS_TOKEN_ID = 1
EOS_TOKEN_IDS = (2, 11)
PAD_TOKEN_ID = 0
END_TEXTS = ("</s>",)

MODEL_IDS = (
    "cascade-3",
    "cascade3",
    "nemotron-labs-cascade-3-30b-a3b",
    "nemotron-h-moe",
)

FAMILY = "cascade-3"   # /health's family string (strata_control/cascade3_family.py's FAMILY)

ENABLE_THINKING_DEFAULT = True
TRUNCATE_HISTORY_THINKING_DEFAULT = False      # the template's own default: earlier thinking is kept
HAS_VISION = False
HAS_DRAFTER = False

REFUSED = {
    "logprobs": "logprobs: not supported by the Nemotron-Labs-Cascade-3 engine",
    "min_p": "min_p: not supported by the Nemotron-Labs-Cascade-3 engine (it samples with temperature, top_p, top_k and seed)",
    "repetition_penalty": "repetition_penalty: not supported by the Nemotron-Labs-Cascade-3 engine",
    "frequency_penalty": "frequency_penalty: not supported by the Nemotron-Labs-Cascade-3 engine",
    "presence_penalty": "presence_penalty: not supported by the Nemotron-Labs-Cascade-3 engine",
}

VRAM_RESERVE_FLAG = "--vram-reserve-mib"
VRAM_RESERVE_MIN = "0.1.93.3"   # the first strata-cascade3 that takes --vram-reserve-mib
VRAM_RESERVE_NOTE = ("Cascade-3: the saved GPU-memory-for-other-programs needs strata-cascade3 "
                     "0.1.93.3 or newer; this start leaves the engine's own 512 MiB free")
_VERSION_PROBES: dict = {}


def _base(exe) -> str:
    """File name of *exe* regardless of path separator."""
    return str(exe or "").replace("\\", "/").rsplit("/", 1)[-1].lower()


def is_cascade3(cfg: dict | None) -> bool:
    """True when *cfg* describes a Cascade-3 run config."""
    if not isinstance(cfg, dict):
        return False
    if cfg.get("arch") in ARCH_ALIASES:
        return True
    exe = str(cfg.get("exe") or "")
    return exe == REFERENCE or _base(exe).startswith(EXE_PREFIX)


def is_cascade3_exe(exe) -> bool:
    """True when *exe* names the Cascade-3 engine binary."""
    return _base(exe).startswith(EXE_PREFIX)


def default_serve_flags(cfg: dict | None = None) -> dict:
    """Default serve behavior flags for Cascade-3 (no drafter, no vision)."""
    opts = cfg if isinstance(cfg, dict) else {}
    return {
        "stop_token_ids": list(EOS_TOKEN_IDS),
        "bos_token_id": BOS_TOKEN_ID,
        "pad_token_id": PAD_TOKEN_ID,
        "enable_thinking": bool(opts.get("enable_thinking", ENABLE_THINKING_DEFAULT)),
        "truncate_history_thinking": bool(
            opts.get("truncate_history_thinking", TRUNCATE_HISTORY_THINKING_DEFAULT)
        ),
        "vision": False,
        "drafter": False,
    }


def exe_version(exe, cfg: dict | None = None, timeout: float = 10.0) -> str | None:
    """What the engine program says it is: ``<exe> --version``'s "strata-cascade3 0.1.93.1"; None when it
    cannot be asked (not a file, another program's name, no answer, a time-out).  Needs no card and no
    model; asked once per program file (path, mtime, size), the way hy4_kind.probe asks --info."""
    import subprocess
    if not exe:
        return None
    exe = Path(str(exe)).absolute()      # a relative path would miss under cwd=parent (the spawn road makes exe absolute; a hand config may not)
    if not exe.is_file():
        return None
    try:
        st = exe.stat()
        key = (str(exe), st.st_mtime_ns, st.st_size)
    except OSError:
        return None
    if key in _VERSION_PROBES:
        return _VERSION_PROBES[key]
    from strata_control.childenv import quiet_crash_env
    env = quiet_crash_env(dict(os.environ))          # no debugger on a user's machine (the same rule every program of ours is started with)
    dirs = [d for d in ((cfg or {}).get("lib_dirs") or []) if Path(d).is_dir()]
    if dirs:
        var = "PATH" if os.name == "nt" else ("DYLD_LIBRARY_PATH" if sys.platform == "darwin" else "LD_LIBRARY_PATH")
        env[var] = os.pathsep.join(dirs + ([env[var]] if env.get(var) else []))
    try:
        done = subprocess.run([str(exe), "--version"], capture_output=True, text=True,
                              errors="replace", timeout=timeout, env=env, cwd=str(exe.parent))
        out = done.stdout if done.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        out = ""
    version = None
    for line in str(out).splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0] == EXE_PREFIX:
            version = parts[1]
            break
    _VERSION_PROBES[key] = version
    return version


def knows_vram_reserve(exe, cfg: dict | None = None) -> bool:
    """True when the engine program takes --vram-reserve-mib (VRAM_RESERVE_MIN and newer).  False when it
    cannot be asked: an engine of unknown version starts without the option, never against it."""
    from strata_control.engine_component import _version_key
    version = exe_version(exe, cfg)
    return bool(version) and _version_key(version) >= _version_key(VRAM_RESERVE_MIN)


def _drop_vram_reserve(args: list[str]) -> list[str]:
    """The flag goes, with its value (a separate token that is not another flag, or one ``--flag=value``
    word); a value that merely holds its text is the person's own (a pack path) and stays."""
    out: list[str] = []
    i = 0
    while i < len(args):
        a = args[i]
        if a == VRAM_RESERVE_FLAG:
            i += 2 if i + 1 < len(args) and not args[i + 1].startswith("--") else 1
            continue
        if not a.startswith(VRAM_RESERVE_FLAG + "="):
            out.append(a)
        i += 1
    return out


def engine_args(cfg: dict, exe: str | None = None, *, announce: bool = True) -> list[str]:
    """Return the engine CLI arguments for a Cascade-3 run config.

    ``--serve`` is put first by the caller (server.py's StrataEngine spawn), so it is stripped
    here the way nemochonk_kind does - a config that stores it (setup writes --serve via
    cascade3_fit.engine_args) must not spawn a doubled flag.

    ``--prompt-cache-spread`` is dropped too, as every other shape-engine kind drops it (upstream
    a7e938150): ``strata-cascade3`` stops on an option it does not know, and server.py's engine_args
    returns this list before its own check of that flag.  The launcher never writes it for Cascade-3;
    a config edited by hand, a saved tuning or the app could.

    ``--vram-reserve-mib`` (the settings page's "VRAM the engine leaves free") rides the same rule:
    the program itself is asked (``exe_version``, one subprocess per program file) and an engine older
    than 0.1.93.3 starts without it, with one note line - the released 0.1.93.1 exits 2 on the option.
    Asked only when the option is in the args; ``announce=False`` stays silent (the retry roads).
    """
    args = [str(a) for a in cfg.get("args") or [] if str(a) != "--serve"]
    # #11095 / #11110: shape engines do not accept --prompt-cache-spread.
    args = [a for a in args if a != "--prompt-cache-spread"]
    if any(a == VRAM_RESERVE_FLAG or a.startswith(VRAM_RESERVE_FLAG + "=") for a in args):
        if not knows_vram_reserve(exe or (cfg or {}).get("exe"), cfg):
            args = _drop_vram_reserve(args)
            if announce:
                print(f"[strata] {VRAM_RESERVE_NOTE}", flush=True)
    return args


def refuse(engine, req: dict) -> None:
    """A request for something this engine cannot do is a 400 with the reason, never a silent difference in the answer.

    strata-cascade3 ignores a GEN key it does not know, so nothing after this would say a word.  A value that changes
    nothing passes, because many chat apps send one with every request: logprobs false, min_p 0, a penalty of 0,
    repetition_penalty 1.  logit_bias is not here: logit_bias.validate_request refuses it for every engine whose INFO
    line has no logit_bias=1, and this engine prints none.
    """
    if getattr(engine, "cascade3_engine", False) is not True:
        return
    from serve.server_parts.core import top_logprobs
    if top_logprobs(req) is not None:
        raise ValueError(REFUSED["logprobs"])

    def number(key):
        # the chat route asks here before check_request_sampling has read a number sent as text; a value that is no
        # number is None, and that check's own 400
        v = req.get(key)
        try:
            return None if v is None or isinstance(v, bool) else float(v)
        except (TypeError, ValueError, OverflowError):
            return None
    if (number("min_p") or 0.0) > 0.0:
        raise ValueError(REFUSED["min_p"])
    # llama.cpp's repeat_penalty counts when repetition_penalty is not sent, as in check_request_sampling
    repeat = "repetition_penalty" if req.get("repetition_penalty") is not None else "repeat_penalty"
    if number(repeat) not in (None, 1.0):
        raise ValueError(REFUSED["repetition_penalty"])
    for key in ("frequency_penalty", "presence_penalty"):
        if number(key) not in (None, 0.0):
            raise ValueError(REFUSED[key])


def sampling_keys(sampling: dict | None = None) -> str:
    """Format GEN sampling keys supported by ``strata-cascade3`` (temperature, top_p, top_k, seed).

    A sampled request that names no seed (none, or one <= 0: check_request_sampling's rule) gets a new one.  The
    engine's own default is a fixed 42, so asking the same thing again gave the same answer.  A greedy request
    needs none."""
    if not isinstance(sampling, dict):
        return ""
    keys = ""
    t = sampling.get("temperature")
    sampled = isinstance(t, (int, float)) and not isinstance(t, bool) and float(t) > 0.0
    if sampled:
        keys += f" temperature={float(t):g}"
        tp = sampling.get("top_p")
        if isinstance(tp, (int, float)) and not isinstance(tp, bool) and 0.0 < float(tp) < 1.0:
            keys += f" top_p={float(tp):g}"
        tk = sampling.get("top_k")
        if isinstance(tk, int) and not isinstance(tk, bool) and tk > 0:
            keys += f" top_k={tk}"
    seed = sampling.get("seed")
    if isinstance(seed, int) and not isinstance(seed, bool) and seed > 0:
        keys += f" seed={seed}"
    elif sampled:
        keys += f" seed={secrets.randbelow(0x7fffffff - 1) + 1}"
    return keys
