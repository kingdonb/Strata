"""The Nemotron-Labs-Cascade-3-30B-A3B family: its pack pin, engine component, tokens and sources.

Pure data and small helpers; memory sizing and engine flags live in ``cascade3_fit.py``.
Cascade-3 runs as a sibling engine binary (``strata-cascade3``, architecture ``nemotron_h_moe``).
It has no drafter, no vision encoder, and uses a greedy CUDA decode path today.
"""
from __future__ import annotations

import json
import os
import struct
from pathlib import Path

FAMILY = "cascade-3"
TAG = "cascade3-"
MODEL_NAME = "Nemotron-Labs-Cascade-3-30B-A3B"
ARCH = "nemotron_h_moe"
SHAPE = "cascade3"
COMPONENT = "strata-cascade3"
EXE = "strata-cascade3.exe" if os.name == "nt" else "strata-cascade3"
TITLE = "NVIDIA Nemotron-Labs-Cascade-3-30B-A3B"
BY = "Native Q4G32 Strata pack of NVIDIA's OpenMDW-1.1 model"

HF_REPO = "kingdonb/Nemotron-Labs-Cascade-3-30B-A3B-Q4G32-Strata"
ORIGINAL_REPO = "nvidia/Nemotron-Labs-Cascade-3-30B-A3B"
REPO = ORIGINAL_REPO
LICENSE_NOTE = "OpenMDW-1.1 (nvidia/Nemotron-Labs-Cascade-3-30B-A3B)"

BUILDS = ("Q4G32",)
DEFAULT_BUILD = "Q4G32"
PACK_FILE = "cascade3-q4g32-bf16trunk.c3q"
MODEL_FILES = {"Q4G32": PACK_FILE}

#: file name -> (bytes, sha256)
FILES = {
    PACK_FILE: (20_948_321_024, "7078e81d36ad1aa97a2ae45118bafc42b06de1417c5dbf21fd0acae4960d6b09"),
}

TOKENIZER_NEEDED = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
)

BUILD_ABOUT = {
    "Q4G32": (
        "native Q4G32 routed experts with a BF16/FP32 trunk (19.51 GiB .c3q pack); "
        "runs at 32.85 tok/s @ 131K context on an RTX 5060 Ti 16 GB (1,875 / 2,944 VRAM expert slots)"
    ),
}

# ---- model constants ----
BLOCKS = 52
EXPERTS = 2944
VOCAB = 131_072
DEFAULT_CONTEXT = 131_072
#: What quality is verified to; the "past the trained context" note starts above it.
TRAINED_CONTEXT = 131_072
#: The serve ceiling the engine accepts today (c3plan::KV_CTX_CEILING; the engine clamps there
#: and notes it). One entry of its own so the 1M bump is one word when the engine's paged KV lands:
#: MAX_CONTEXT here, CONTEXTS, and the engine ceiling move together.
MAX_CONTEXT = 524_288
MAX_CONTEXT_NEXT = 1_048_576
CONTEXTS = (4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288)
KV_BYTES_PER_TOKEN = 6144       # BF16 KV planes per token per slot (the shipped default)
#: KV planes' bytes per token per slot by storage dtype (engine --kv-dtype: c3_kv_bytes_per_token).
KV_DTYPE_RATES = {"bf16": 6144, "q8": 3120, "fp8": 3120}
#: Spellings a launch may type for the same dtype: NemoChonk's q8_0 is this family's q8,
#: Qwen-style fp16 maps to the BF16 planes (the engine has no fp16 KV).
KV_DTYPE_ALIASES = {"bf16": "bf16", "q8": "q8", "q8_0": "q8", "fp8": "fp8", "fp16": "bf16"}
MAMBA_STATE_MIB_PER_SLOT = 48.0 # FP32 Mamba-2 state per slot
TRUNK_GIB = 4.10
EXPERT_MIB_Q4G32 = 5.35
VRAM_RESERVE_MIB = 512.0
PARALLEL_CHOICES = (1,)
DEFAULT_PARALLEL = 1

# ---- tokens ----
BOS_ID = 1
EOS_IDS = (2, 11)
PAD_ID = 0
END_TEXTS = ("</s>",)

SOURCES_FILE = Path(__file__).resolve().parents[1] / "data" / "cascade3-sources.json"


def load_sources() -> dict:
    """Return parsed ``terminal/data/cascade3-sources.json`` (or a closed default)."""
    try:
        data = json.loads(SOURCES_FILE.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
    except (OSError, ValueError):
        pass
    return {"released": False, "sources": []}


def is_released() -> bool:
    """True only when ``cascade3-sources.json`` sets ``released: true`` or env overrides it."""
    if os.environ.get("STRATA_CASCADE3_SHOW") == "1":
        return True
    return bool(load_sources().get("released"))


def is_cascade3_path(path: str | Path | None) -> bool:
    """True when *path* points at a Cascade-3 ``.c3q`` pack."""
    if not path:
        return False
    name = str(path).replace("\\", "/").rsplit("/", 1)[-1].lower()
    return name.endswith(".c3q") and "cascade3" in name


def pack_problem(path: str | Path) -> str | None:
    """What is wrong with the ``.c3q`` file at *path*, in words, or None for a whole pack.

    The magic, version and group size of the engine's reader (``engine/src/cascade3/quant/c3_q4g32.hpp``: a 24-byte
    header, then one 160-byte entry per tensor), and every tensor inside the file, so a copy that did not finish is
    found before a start.  Reads the header and the table, never the weights.  The rest, with the header's 8 reserved
    bytes, is left to the engine, which knows what its version reads.
    """
    try:
        with open(path, "rb") as f:
            size = f.seek(0, os.SEEK_END)
            f.seek(0)
            head = f.read(24)
            if len(head) < 24 or head[:4] != b"C3Q4":
                return "it does not begin like a Cascade-3 pack"
            version, tensors, group = struct.unpack_from("<III", head, 4)
            if (version, group) != (1, 32) or not tensors:
                return f"its header is not one Strata reads (version {version}, group size {group}, {tensors} tensors)"
            table = f.read(160 * tensors) if 24 + 160 * tensors <= size else b""
    except OSError as e:
        return f"it cannot be read ({e.strerror or e})"
    end = max((at + n for at, n in struct.iter_unpack("<136xQQ8x", table)), default=size + 1)
    return None if end <= size else f"it is cut short ({size:,} bytes; a copy that did not finish?)"


def own_pack(place: str | Path) -> Path:
    """The person's own pack at *place*: a ``.c3q`` file, or a folder that holds one (the published name first).
    ValueError says in words why there is none to use."""
    p = Path(os.path.abspath(os.path.expanduser(place)))
    packs = [p] if p.is_file() else [p / PACK_FILE] if (p / PACK_FILE).is_file() else sorted(p.glob("*.c3q"))
    if len(packs) > 1:
        raise ValueError(f"{p} holds several .c3q files: name the one to use")
    if not packs or packs[0].suffix.lower() != ".c3q":
        raise ValueError(f"there is no Cascade-3 pack (.c3q) at {p}")
    problem = pack_problem(packs[0])
    if problem:
        raise ValueError(f"{packs[0]} is not a usable Cascade-3 pack: {problem}")
    return packs[0]


def pack_of_config(config: str | Path | None) -> Path | None:
    """The pack a run config names, when it is still there and whole."""
    try:
        args = json.loads(Path(config).read_text(encoding="utf-8-sig"))["args"]
        pack = Path(args[args.index("--pack") + 1])
    except (OSError, ValueError, LookupError, TypeError):
        return None
    return pack if pack.is_file() and pack_problem(pack) is None else None
