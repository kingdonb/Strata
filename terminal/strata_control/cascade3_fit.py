"""Memory planning and CLI flag construction for ``strata-cascade3``."""
from __future__ import annotations

from strata_control import cascade3_family as F

#: Flags that ``engine/src/cascade3/c3_main.cpp`` actually parses.
ENGINE_FLAGS = {
    "serve": "--serve",
    "pack": "--pack",
    "model_dir": "--model-dir",
    "backend": "--backend",
    "ctx": "--ctx",
    "slots": "--slots",
    "vram_experts_mb": "--vram-experts-mb",
    "cpu_fallback": "--cpu-fallback",
    "kv_dtype": "--kv-dtype",
    "elastic_kv": "--elastic-kv",
}

MIN_VRAM_GIB = 8.0
MIN_RAM_GIB = 24.0
PINNED_EXPERTS_GIB = (F.EXPERTS * F.EXPERT_MIB_Q4G32) / 1024.0  # ~15.38 GiB

#: The context from which a serve with no explicit dtype choice runs the quantized KV
#: (one above the trained 131,072: at 256K/512K the BF16 planes would cost 1.5-3 GiB, and the
#: measured 32.85 tok/s @ 131K claim is BF16, so the shipped default context keeps its exact
#: flag set until the q8 default flips). --kv q8 stays available at 128K.
AUTO_KV_DTYPE_MIN_CONTEXT = F.TRAINED_CONTEXT + 1

#: STRATA_C3_HOST_SNAP_MB's high-RAM figure (MiB, the engine's unit) and the RAM it asks for:
#: one 512K snapshot is about 1,608 MiB on q8 and 3,120 MiB on bf16, and the engine's default
#: 2,048 MiB budget refuses the bf16 one outright (a snapshot bigger than the whole budget is
#: never saved). 4096 holds either at 512K and two q8 entries (cap 4).
SNAP_MB_HIGH_RAM = 4096
SNAP_MB_HIGH_RAM_MIN_GIB = 32.0


def effective_kv_dtype(ctx: int, kv_dtype: str | None = None) -> str:
    """The KV storage dtype a Cascade-3 serve at ``ctx`` runs: the person's explicit choice
    (any accepted spelling, ``KV_DTYPE_ALIASES``) wins; with none said, ``q8`` above the
    trained context (``AUTO_KV_DTYPE_MIN_CONTEXT``) and ``bf16`` at 131,072 and below."""
    want = F.KV_DTYPE_ALIASES.get(str(kv_dtype or "").strip().lower(), "")
    return want if want in F.KV_DTYPE_RATES else ("q8" if int(ctx) >= AUTO_KV_DTYPE_MIN_CONTEXT else "bf16")


def snap_mb_recommend(ram_gib: float | None) -> int | None:
    """The STRATA_C3_HOST_SNAP_MB value to write for this PC (MiB): 4096 from 32 GB of RAM so
    512K snapshots fit cleanly without eviction, else None (the engine's own default 2048 stands)."""
    if ram_gib is None or float(ram_gib) <= 0:
        return None
    return SNAP_MB_HIGH_RAM if float(ram_gib) >= SNAP_MB_HIGH_RAM_MIN_GIB else None


def plan_cascade3(
    vram_gib: float,
    ram_gib: float,
    ctx: int = F.DEFAULT_CONTEXT,
    slots: int = F.DEFAULT_PARALLEL,
    kv_dtype: str = "bf16",
) -> dict:
    """Estimate VRAM expert slots and host-RAM need for a Q4G32 ``.c3q`` serve.

    ``kv_dtype``: the KV planes' storage (the engine's ``--kv-dtype``); the default bf16 keeps
    the shipped measured figures, q8/fp8 halve the KV's share."""
    want = str(kv_dtype or "").strip().lower()
    eff_dtype = want if want in F.KV_DTYPE_RATES else "bf16"
    rate = F.KV_DTYPE_RATES[eff_dtype]
    eff_ctx = max(1, min(int(ctx), F.MAX_CONTEXT))
    eff_slots = max(1, int(slots))
    kv_gib = (eff_ctx * eff_slots * rate) / (2 ** 30)
    mamba_gib = (eff_slots * F.MAMBA_STATE_MIB_PER_SLOT) / 1024.0
    reserve_gib = F.VRAM_RESERVE_MIB / 1024.0
    free_for_experts_gib = max(0.0, float(vram_gib) - F.TRUNK_GIB - kv_gib - mamba_gib - reserve_gib)
    vram_slots = min(F.EXPERTS, int((free_for_experts_gib * 1024.0) / F.EXPERT_MIB_Q4G32))
    hit_frac = vram_slots / float(F.EXPERTS)
    fits = float(vram_gib) >= MIN_VRAM_GIB and float(ram_gib) >= MIN_RAM_GIB and vram_slots > 0
    return {
        "family": F.FAMILY,
        "build": F.DEFAULT_BUILD,
        "ctx": eff_ctx,
        "slots": eff_slots,
        "kv_dtype": eff_dtype,
        "trunk_gib": round(F.TRUNK_GIB, 2),
        "kv_gib": round(kv_gib, 2),
        "mamba_gib": round(mamba_gib, 2),
        "reserve_gib": round(reserve_gib, 2),
        "pinned_ram_gib": round(PINNED_EXPERTS_GIB, 2),
        "vram_expert_slots": vram_slots,
        "vram_expert_total": F.EXPERTS,
        "vram_expert_fraction": round(hit_frac, 4),
        "fits": fits,
    }


def engine_args(
    pack_path: str,
    *,
    backend: str = "cuda",
    ctx: int = F.DEFAULT_CONTEXT,
    slots: int = F.DEFAULT_PARALLEL,
    vram_experts_mb: int | None = None,
    cpu_fallback: bool = False,
    kv_dtype: str | None = None,
    elastic_kv: str | None = None,
) -> list[str]:
    """Build the ``strata-cascade3`` command-line arguments for ``--serve``.

    ``kv_dtype`` (the engine's ``--kv-dtype``: bf16, q8 or fp8) and ``elastic_kv`` (the
    ``--elastic-kv`` ladder: on, off or auto) are appended only when given, so callers that
    say nothing keep the byte-for-byte flag set of the configs written before the elastic
    cache landed (the engine's own defaults: bf16, auto = the ladder from 65536)."""
    args = [
        ENGINE_FLAGS["serve"],
        ENGINE_FLAGS["pack"], str(pack_path),
        ENGINE_FLAGS["backend"], str(backend),
        ENGINE_FLAGS["ctx"], str(max(1, min(int(ctx), F.MAX_CONTEXT))),
        ENGINE_FLAGS["slots"], str(max(1, int(slots))),
    ]
    if kv_dtype is not None:
        want = str(kv_dtype).strip()
        if want not in F.KV_DTYPE_RATES:                 # exact engine spellings only: c3_main's parser is case-sensitive and would die
            raise ValueError(f"kv_dtype is bf16, q8 or fp8, not {kv_dtype!r}")
        args.extend([ENGINE_FLAGS["kv_dtype"], want])
    if elastic_kv is not None:
        mode = str(elastic_kv).strip()
        if mode not in ("on", "off", "auto"):
            raise ValueError(f"elastic_kv is on, off or auto, not {elastic_kv!r}")
        args.extend([ENGINE_FLAGS["elastic_kv"], mode])
    if vram_experts_mb is not None:
        args.extend([ENGINE_FLAGS["vram_experts_mb"], str(int(vram_experts_mb))])
    if cpu_fallback:
        args.append(ENGINE_FLAGS["cpu_fallback"])
    return args
