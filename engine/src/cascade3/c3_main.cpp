// engine/src/cascade3/c3_main.cpp - the Cascade-3 engine binary (strata-cascade3): the whole
// merged tree in one runnable engine.
//
// It combines the six merged modules around one binary: the config layer (c3_config.hpp, the
// 52-letter pattern and the per-slot sizing), the memory planner (plan/c3_memory_plan.hpp, the
// [c3] PLAN startup line), the safetensors loader (loader/c3_safetensors.hpp, the BF16 shard
// reader), the three block references (mamba2/, attn/, moe/, plain FP32) behind the runtime's
// injected-mixer trunk (runtime/c3_forward.hpp) and the stdin/stdout line protocol
// (serve/c3_serve_proto.hpp).  Under -DSTRATA_CASCADE3_CUDA=ON the GPU execution engine joins
// them (gpu/c3_gpu_engine.{hpp,cu}, through the C++-linkable facade c3_gpu_bridge.{hpp,cu}):
// --backend cuda then runs the real BF16/cuBLAS decode_step on the card instead of serving on
// the CPU references.  The weight-source, expert-cache and mixer shapes below mirror
// c3_parity_check.cpp - the same verified structures, changed to return errors instead of
// die()ing so a serving engine can fail one request cleanly.  Hoisting the shared shapes into
// a header both files include is a later refactor; this file keeps the parity check untouched.
//
// CLI:
//   strata-cascade3 --plan-only [--ctx N] [--slots N]
//   strata-cascade3 --serve [--model-dir DIR | --pack FILE.c3q] [--backend cpu|cuda|metal] [--ctx N]
//                   [--slots N] [--expert-cache-mb N] [--vram-experts-mb N] [--cpu-fallback]
//   strata-cascade3 --help
//
//   --model-dir DIR      the checkpoint directory: model.safetensors.index.json plus the BF16
//                        shards, or a single model.safetensors.  Optional: without a weight
//                        source the session serves the protocol with weights unloaded and
//                        every GEN answers ERR model_not_loaded.  With one, the weights load
//                        before the READY banner and a load failure exits 2 before serving.
//   --pack FILE          a .c3q weight pack from c3_quantize (quant/c3_q4g32.hpp owns the
//                        format), instead of --model-dir: the two are one weight source each,
//                        pass exactly one.  The routed experts keep the pack's Q4G32 bytes
//                        byte for byte (5.35 MiB an expert against BF16's 19 MiB - the VRAM
//                        pool on a 16 GB card holds about 2000 of the 2944 instead of about
//                        500) and the expert GEMV is the Q4G32 warp-per-row kernel, not
//                        cuBLAS.  The trunk rides the card in the engine's forms - BF16 stays
//                        BF16 (a --keep-bf16-trunk pack), FP32 stays FP32, Q4G32 dequantizes
//                        on the host at load (the card's trunk path never changes).  A
//                        --backend cuda knob: --backend cpu, --cpu-fallback, or a binary
//                        without the GPU engine exits 2 (the CPU references cannot read a
//                        pack).
//   --ctx N              the context ceiling per slot, in tokens (default 131072).  The
//                        session caps every request at it; the plan line prints the KV cost.
//                        A cuda serve caps it at the arch's context_length (the card-side KV
//                        planes are sized up front, not grown on demand) and says so.
//   --slots N            parallel slots, each with its own Mamba-2 state and KV slice
//                        (default 1).  A GEN takes the next slot round-robin and resets it:
//                        the protocol has no conversation cache, so a request never reads a
//                        slot's stale state.
//   --plan-only          print the real '[c3] PLAN ...' line for --ctx/--slots and exit 0.
//                        No weights are read, no GPU is touched.
//   --backend cpu|cuda   what the binary reaches for at startup (default: cuda when compiled
//                        with the GPU side, cpu otherwise).  cpu: the verified FP32
//                        references with the streaming routed-expert LRU cache, exactly
//                        c3_parity_check's path.  cuda (a STRATA_CASCADE3_CUDA build): the
//                        GPU engine serves - the trunk loads to the card as the checkpoint's
//                        BF16 bytes (the vectors the kernels read decode to FP32 first), all
//                        2944 routed experts fill the engine's pinned host RAM store, and
//                        every decode_step is one token through the 52-block trunk on one
//                        stream (cuBLAS GEMVs in BF16 with FP32 accumulate, the sibling
//                        kernels, the expert pool as an LRU read cache over the pinned
//                        store).  Sampling: greedy (temperature <= 0) keeps the on-card
//                        argmax path; a GEN with temperature > 0 samples on the card (three
//                        small kernels over the lm_head row, a 4-byte readback, the host's
//                        one splitmix64 draw per token), and a row the card cannot answer
//                        exactly (an overflow or a nucleus past its candidate cutoff) falls
//                        back to the exact host sampler with the same draw.  No card
//                        or driver, or a failed engine start: exit 2 with the reason, or
//                        serve on the CPU references when --cpu-fallback asked for that.
//                        metal (a STRATA_CASCADE3_METAL build, Apple Silicon): never the
//                        default.  With --pack the Metal decode engine serves
//                        (metal/c3_metal_engine.hpp): the pack is mapped where it lies on the
//                        SSD and nothing is copied - the trunk and the routed experts a token
//                        uses are read through the page cache, so a pack larger than the
//                        Mac's RAM can serve.  The prefill runs in large chunks, the
//                        decode one token at a time.  A
//                        failed start exits 2 with the reason.  Without --pack the kernels
//                        are compiled and probed, the result is logged, and the serve stays
//                        on the CPU references (a --model-dir checkpoint).
//   --expert-cache-mb N  the routed-expert LRU budget in MB (default 4096; a top-6 selection
//                        is 240 MB FP32, so 4096 holds about 16 layers' worth).  A cpu-backend
//                        knob: the cuda backend pins the whole expert set in host RAM and
//                        says so once, on a [c3] gpu: line.
//   --vram-experts-mb N  the cuda backend's VRAM expert-pool budget in MB.  Default -1: the
//                        count is computed to fit - the card's free VRAM after the trunk, minus
//                        the KV planes, the per-slot Mamba-2 states, a scratch and cuBLAS
//                        workspace allowance and the reserve (--vram-reserve-mib N when
//                        given, else the plan's 512 MiB), divided by one
//                        expert's bytes.  Given, it caps that count (0 empties the pool, and
//                        every routed-expert step then fails).
//   --cpu-fallback       on a failed cuda start (no GPU or driver, a failed engine init or
//                        load), serve on the CPU references with an honest [c3] line instead
//                        of exiting 2.
//
// Protocol (--serve): the session prints INFO engine=strata-cascade3-0 arch=nemotron_h_moe
// backend=<cpu|cuda> max_ctx=<ctx> blocks=52 vocab=131072 slots=<n> weights=<loaded|unloaded>
// gpu=<...> - the cuda path's gpu= field is cublas-bf16, or cublas-bf16+q4g32-experts when a
// --pack serve loaded the quant experts - then READY <ctx> stop, then answers
// GEN with T lines and a 5-field DONE (or ERR, and stays alive), STOP mid-request, QUIT/EXIT/EOF
// a clean exit 0.  EOS ids 2 and 11 (the config's eos_token_ids).  The [c3] ... startup logs
// share stdout with the protocol lines and all come before the INFO; the plan line is the first
// line printed, the way the family's engines log their startup.
//
// Memory (cpu backend, a loaded model): nothing close to the checkpoint's 63 GB is ever held.
// The routed experts (about 60 GB BF16) stream through the LRU cache, the Mamba-2 and
// attention weights and the shared experts stay resident in FP32 (about 6 GB), the embedding
// table stays as BF16 bits (704 MB, one row decoded per token) and the lm_head is FP32
// (1.4 GB, read by every step).  The KV cache (FP32, the verified dtype, twice the plan's
// BF16 KV rate) grows with the requests up to --ctx.  A bare --serve holds none of this.
//
// Memory (cuda backend, a loaded model): the trunk rides the card as BF16 (about 4.1 GiB: the
// embedding table and the untied lm_head at 704 MB each, the Mamba-2 and attention matrices,
// the shared experts, the router and the norms), plus the engine's own allocations - the KV
// planes in BF16 (6144 B/token/slot at full context), the Mamba-2 states in FP32 (about
// 48 MB/slot) and the step scratch.  All 2944 routed experts (about 54.7 GiB) pin into the
// engine's host RAM store at load; the VRAM slot pool over it (the plan's resident_experts,
// about 500 slots on a 16 GB card after the trunk and the caches) is an LRU read cache, and a
// miss streams one expert up on the serve stream.  --ctx below the arch's 131072 shrinks the
// KV planes; --vram-experts-mb caps the pool.
//
// Memory (cuda backend, --pack): the routed experts pin as the pack's Q4G32 bytes (about
// 15.4 GiB, 5.35 MiB an expert), so the VRAM pool over the pinned store holds about 2000 of
// the 2944 on a 16 GB card instead of BF16's about 500.  The card-side trunk is the same
// either way (BF16 and the FP32 vectors; a Q4G32-stored trunk dequantizes on the host at
// load), so the pack's trunk storage changes the file's size and the load time, not the VRAM.
//
// Exit codes: 0 ran as asked (--plan-only printed its line, --serve ended on QUIT, EXIT or
// EOF), 2 an operational error (bad arguments, a missing or wrong checkpoint, a load failure
// before the banner, a cuda start the binary was asked for and could not deliver and
// --cpu-fallback did not waive).
//
// Build (the CMakeLists.txt beside this file): an optional target, built whenever this tree
// configures, CPU-only by default (the eight ctest targets never change).  Under
// -DSTRATA_CASCADE3_CUDA=ON the gpu/ directory folds in, the binary links the
// libc3_gpu_engine.a engine library plus the bridge TU, and STRATA_CASCADE3_HAS_GPU_ENGINE=1
// turns the --backend cuda serve path on:
//
//   cmake -S engine/src/cascade3 -B build-cascade3
//   cmake --build build-cascade3 --target strata-cascade3
//
// By hand, CPU-only:
//
//   g++ -O2 -std=c++20 -Wall -Wextra c3_main.cpp -o strata-cascade3
#include "c3_config.hpp"
#include "c3_prefix_cache.hpp"
#include "c3_host_snap_cache.hpp"
#include "c3_fatal_gpu.hpp"  // the CUDA road's fatal-error rule (the sites below decide fatal first)
#include "c3_logits_dump.hpp"  // the pack-quality dump mode's file format (c3_logits_dump.hpp owns it)
#include "c3_path_parity.hpp"  // the --path-parity report's row math (c3_path_parity.hpp owns it)
#include "plan/c3_memory_plan.hpp"
#include "loader/c3_safetensors.hpp"
#include "loader/c3_parallel_read.hpp"  // the pack's parallel chunked pread reader
#include "quant/c3_q4g32.hpp"  // the .c3q container and its Q4G32 math (PackSource below, the dump mode's CPU road)
#include "quant/c3_q8g32.hpp"   // the v2 trunk format (dtype 3): PackSource's dequant-at-load read
#include "quant/c3_qg64a.hpp"  // the affine expert formats (dtypes 4/5): the same read road
#include "runtime/c3_forward.hpp"
#include "mamba2/c3_mamba2_ref.hpp"
#include "attn/c3_attn_ref.hpp"
#include "moe/c3_moe_ref.hpp"
#include "serve/c3_serve_proto.hpp"
#include "gpu/c3_gpu_sampling.hpp"  // the shared host sampler (both engines sample with it)

#if C3_MAIN_WITH_CUDA
#include "mamba2/c3_mamba2_cuda.cuh"
#include "attn/c3_attn_cuda.cuh"
#include "moe/c3_moe_cuda.cuh"

#include <cuda_runtime.h>
#endif

#if defined(STRATA_CASCADE3_HAS_GPU_ENGINE)
#include "c3_gpu_bridge.hpp"  // the C++-linkable facade over the nvcc-only engine class
#include "strata/core/conversation_memory.hpp"  // the RAM a parked conversation may take
#endif

#if C3_MAIN_WITH_METAL
#include "metal/c3_metal_bridge.hpp"  // the plain-C++ face of the Metal kernels (--backend metal)
#include "metal/c3_metal_engine.hpp"  // the decode engine over a mapped .c3q pack (--backend metal --pack)
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <list>
#include <mutex>
#include <numeric>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>
#include <filesystem>

#if !defined(_WIN32)
#include <fcntl.h>   // ::open (the pack fd the parallel reader shares)
#include <unistd.h>  // ::pread / ::lseek / ::close
#endif

using namespace strata::cascade3;
using strata::cascade3::loader::C3ShardedSafetensors;
using strata::cascade3::loader::C3SafetensorsShard;
using strata::cascade3::loader::C3TensorInfo;
using strata::cascade3::loader::c3_sf_le_bf16_to_f32;
using strata::cascade3::loader::c3_sf_le_f32;
using strata::cascade3::runtime::c3_argmax;
using strata::cascade3::runtime::c3_forward_step;
namespace c3plan = strata::cascade3::plan;
namespace c3serve = strata::cascade3::serve;

namespace {

// ---- constants ----------------------------------------------------------------

// Compiled with the CUDA kernels (the CMakeLists.txt defines C3_MAIN_WITH_CUDA=1); the
// preprocessor reads an undefined identifier as 0, so the plain g++ line stays CPU-only.
// STRATA_CASCADE3_HAS_GPU_ENGINE (defined beside it, with the gpu/ engine library linked)
// turns the --backend cuda serve path on; without it a CUDA build keeps the probe-only
// backend of the versions before the engine landed.
#if C3_MAIN_WITH_CUDA
constexpr bool kCompiledWithCuda = true;
#else
constexpr bool kCompiledWithCuda = false;
#endif
constexpr long long kDefaultCtx = 131072;            // the config's context_length
// The KV knobs: the storage dtype's elastic switch.  The dtype stays bf16 (the exact path)
// until the q8 default flips; the ladder turns on by itself from kElasticAutoCtx (an
// explicit --elastic-kv on/off overrides).
constexpr long long kElasticAutoCtx = 65536;
constexpr double kDefaultExpertCacheMb = 4096.0;     // the serve default (the parity check's is 2048)
constexpr double kDefaultVramExpertsMb = -1.0;       // -1: the pool fits the free VRAM (see the gpu section)
constexpr char kC3EngineVersion[] = "0.1.96.2";      // what --version prints and the INFO engine= carries; the upstream engine lineage at the merged v0.2.44 (release.json engine_version 0.1.96) plus the fork's patch digit

// ---- exit paths ---------------------------------------------------------------

[[noreturn]] void die(const std::string& msg) {
    // stderr only: the server keeps the engine's stderr as the log (stdout is the protocol
    // pipe), so a stdout-only reason is lost and the start looks transient - it retried
    // three times with the reason never shown.  Nothing reads the stdout line (grepped
    // terminal/, tools/, the ctests), and a stdout twin would print it twice in a
    // terminal.  Exit code stays 2.
    std::fprintf(stderr, "strata-cascade3: error: %s\n", msg.c_str());
    std::exit(2);
}

// The [c3] channel: the startup logs, one line each, all before the protocol banner.
void log_line(const std::string& msg) {
    std::printf("[c3] %s\n", msg.c_str());
    std::fflush(stdout);
}

// ---- arguments ----------------------------------------------------------------

struct Args {
    std::string model_dir;
    std::string pack_path;  // a .c3q pack; the alternative weight source to --model-dir
    long long ctx = kDefaultCtx;
    int slots = 1;
    bool plan_only = false;
    bool serve = false;
    std::string backend;  // "", "cpu", "cuda" or "metal"; "" is the compiled default (never metal)
    double expert_cache_mb = kDefaultExpertCacheMb;
    double vram_experts_mb = kDefaultVramExpertsMb;  // -1: derive the VRAM pool from free VRAM
    long long vram_reserve_mib = -1;  // -1: the engine's 512 MiB reserve (kGpuVramReserveBytes)
    bool cpu_fallback = false;  // a failed cuda start serves on the CPU references instead of exiting
    std::string kv_dtype;       // "", "bf16", "q8" or "fp8" ("" = bf16: the exact reference path)
    std::string elastic_kv;     // "", "on", "off" or "auto" ("" = auto: on from --ctx 65536)
    int prefill_chunk = c3plan::kC3PrefillChunkDefault;  // the cuda serve's prefill chunk (512 or 1024)
    long long prefill_parity = 0;       // > 0: the --prefill-parity mode's prompt token count
    long long graphs_parity = 0;        // > 0: the --graphs-parity mode's prompt token count
    std::string parity_tokens_file;     // the parity prompt's ids (default: a deterministic LCG)
    bool parity_detail = false;         // --parity-detail: the parity rows' per-layer breakdown
    bool path_parity = false;           // --path-parity: the prefill-vs-decode per-position top-1 report
    std::string parity_dump_dir;        // --parity-dump-dir DIR: the dump mode's per-run row/block files
    bool parity_prefill_twice = false;  // --parity-prefill-twice: run the prefill pass twice from a reset slot
    std::string logits_dump;            // --logits-dump FILE: the dump mode's output file
};

void usage() {
    std::printf(
        "strata-cascade3 - the Cascade-3 engine binary: plan, serve, the merged tree in one process\n"
        "\n"
        "usage:\n"
        "  strata-cascade3 --plan-only [--ctx N] [--slots N]\n"
        "  strata-cascade3 --serve [--model-dir DIR | --pack FILE.c3q] [--backend cpu|cuda|metal] [--ctx N]"
        "\n"
        "                  [--slots N] [--expert-cache-mb N] [--vram-experts-mb N] [--cpu-fallback]\n"
        "  strata-cascade3 --prefill-parity N [--model-dir DIR | --pack FILE.c3q] [--ctx N]"
        " [--slots N]\n"
        "                  [--parity-tokens-file FILE]\n"
        "  strata-cascade3 --graphs-parity N [--model-dir DIR | --pack FILE.c3q] [--ctx N]"
        " [--slots N]\n"
        "                  [--parity-tokens-file FILE]\n"
        "  strata-cascade3 --path-parity (--model-dir DIR | --pack FILE.c3q) [--ctx N] [--slots N]"
        "\n"
        "                  --parity-tokens-file FILE\n"
        "  strata-cascade3 --logits-dump FILE (--pack FILE.c3q | --model-dir DIR)\n"
        "                  --parity-tokens-file FILE [--backend cpu] [--ctx N] [--expert-cache-mb N]\n"
        "  strata-cascade3 --help\n"
        "\n"
        "  --model-dir DIR      the checkpoint directory (model.safetensors.index.json plus its\n"
        "                       BF16 shards, or a single model.safetensors).  Optional: without a\n"
        "                       weight source --serve runs with weights unloaded and GEN answers\n"
        "                       ERR model_not_loaded.\n"
        "  --pack FILE          a .c3q weight pack from c3_quantize, instead of --model-dir (pass\n"
        "                       one weight source).  The routed experts keep their Q4G32 bytes\n"
        "                       (5.35 MiB an expert, not 19 - a 16 GB card's VRAM pool holds about\n"
        "                       2000 of the 2944) and the trunk rides the card as the engine reads\n"
        "                       it (BF16 as stored, Q4G32 dequantized at load).  A --backend cuda\n"
        "                       knob: --backend cpu, --cpu-fallback, or a binary without the GPU\n"
        "                       engine exits 2\n"
        "  --ctx N              the context ceiling per slot, tokens (default 131072; accepted up\n"
        "                       to 524288 - beyond the arch's trained 131072 the engine notes that\n"
        "                       the quality there is unverified)\n"
        "  --slots N            parallel slots (default 1); a GEN takes the next slot round-robin\n"
        "  --kv-dtype NAME      the KV planes' storage: bf16 (default, the exact reference path),\n"
        "                       q8 (symmetric int8 rows + fp16 scale) or fp8 (E4M3FN rows + fp16\n"
        "                       scale).  q8/fp8 halve the KV's VRAM and attention's KV read; a\n"
        "                       cuda-backend knob\n"
        "  --elastic-kv MODE    the KV tier ladder: on (start at a 16K tier, grow by doubling -\n"
        "                       16K/32K/64K/.../the ceiling - as the chat needs it, the saved VRAM\n"
        "                       hosting experts), off (allocate the whole ceiling up front), auto\n"
        "                       (default: on from --ctx 65536)\n"
        "  --prefill-chunk N    the cuda serve's prefill chunk, in prompt tokens: 512 (the\n"
        "                       default) or 1024.  1024 batches the prefill into fewer, larger\n"
        "                       chunks (measured prefill gains on the sandbox RTX 4000 are in\n"
        "                       docs/CASCADE3.md) and costs expert-pool slots for the\n"
        "                       bigger row scratch; when the plan says the pool would shrink\n"
        "                       past its floor the serve falls back to 512 and says so in one\n"
        "                       line (STRATA_C3_PREFILL_CHUNK sets the same thing; the flag\n"
        "                       wins)\n"
        "  --plan-only          print the '[c3] PLAN ...' line for --ctx/--slots and exit 0\n"
        "  --backend cpu|cuda   the startup backend (default cuda when compiled with the GPU\n"
        "                       side, cpu otherwise).  cpu: the verified FP32 references with\n"
        "                       the streaming routed-expert LRU cache.  cuda (a CUDA build): the\n"
        "                       GPU engine serves the trunk on the card in BF16/cuBLAS; greedy\n"
        "                       stays the on-card argmax, and temperature > 0 samples on the\n"
        "                       card too (top-k/top-p/seed included; an exact host sampler\n"
        "                       answers the rare rows the card cannot); no card or\n"
        "                       driver exits 2 unless --cpu-fallback waived it.  metal (a\n"
        "                       STRATA_CASCADE3_METAL build): compiles and probes the Metal\n"
        "                       kernels at startup, then serves on the CPU references (the\n"
        "                       Metal decode engine is not built yet); never the default\n"
        "  --expert-cache-mb N  the routed-expert LRU budget in MB (default 4096); a cpu-backend\n"
        "                       knob, the cuda backend pins the whole expert set instead\n"
        "  --vram-experts-mb N  the cuda backend's VRAM expert-pool budget in MB (default: fit\n"
        "                       the free VRAM after the trunk, the KV planes and the states)\n"
        "  --vram-reserve-mib N the VRAM in MiB the cuda backend leaves free for other programs\n"
        "                       (0 or more; default 512; sizes the expert pool and the plan\n"
        "                       line, so --plan and the serve agree)\n"
        "  --cpu-fallback       a failed cuda start serves on the CPU references instead of\n"
        "                       exiting 2\n"
        "  --prefill-parity N   the parity mode: prefill N prompt tokens through the GPU\n"
        "                       engine twice - once token-by-token (decode_step), once in\n"
        "                       chunks (prefill_chunk) - and print the comparisons (the\n"
        "                       first argmax, the hidden state, the Mamba-2 states, an 8-token\n"
        "                       greedy continuation).  Needs a weight source and a card;\n"
        "                       exit 0 on PASS, 1 on FAIL\n"
        "  --parity-tokens-file FILE  the parity prompt's token ids, whitespace-separated\n"
        "                       (default: a deterministic pseudo-random spread over the vocab)\n"
        "  --parity-detail      the parity run's per-layer detail: every Mamba-2 layer's conv\n"
        "                       and ssm cos/max_abs, and the top diverging conv elements\n"
        "                       (default off; a --prefill-parity knob)\n"
        "  --graphs-parity N    the CUDA-graphs parity mode: the same greedy decode through the\n"
        "                       GPU engine twice - graphs forced on, then forced off (the\n"
        "                       direct road) - comparing the token streams, the final hidden\n"
        "                       state, the Mamba-2 states and the logits row bitwise; PASS\n"
        "                       only when every comparison is identical (STRATA_C3_CUDA_GRAPHS\n"
        "                       is overridden for the run)\n"
        "  --path-parity       the path-parity mode: the --parity-tokens-file ids through the GPU\n"
        "                       engine twice - once token-by-token (decode_step), once in chunks\n"
        "                       (prefill_chunk, the serving chunk size) with the lm_head tail on\n"
        "                       every position - then, per position, where the two paths' top-1\n"
        "                       picks differ: the two ids, each path's top-2 gap, the row's max\n"
        "                       abs logit difference; plus the overall max and mean abs.  A\n"
        "                       measurement, not a verdict: a completed run exits 0\n"
        "  --parity-dump-dir DIR  with --path-parity: also write the run's rows and per-block\n"
        "                       residual streams as raw float32 binaries into DIR\n"
        "                       (rows_decode/rows_prefill[2], blocks_decode/blocks_prefill[2],\n"
        "                       routes_prefill[2]); forces STRATA_C3_CUDA_GRAPHS=0 for the run\n"
        "  --parity-prefill-twice  with --path-parity: run the prefill pass a second time from\n"
        "                       a reset slot (the in-process rerun; pairs with the dump dir)\n"
        "  --logits-dump FILE  the pack-quality dump mode: feed the --parity-tokens-file ids one\n"
        "                       at a time (teacher forced - the next input is always the file's\n"
        "                       next token, never the model's own pick) and write each position's\n"
        "                       full logits row as FP16 (a 256-byte header with the token file's\n"
        "                       sha256, the backend and the row count; then one 256 KiB row per\n"
        "                       position, 2,000 positions about 500 MiB).  The CPU backend's road\n"
        "                       (--backend cpu); it is the first that reads a .c3q pack.  Two\n"
        "                       dumps of one pack and one token file come out byte-identical, so\n"
        "                       two packs' dumps on one token file compare row by row\n"
        "\n"
        "exit: 0 ran as asked, 2 an operational error.\n");
}

int parse_int(const char* text, const std::string& what) {
    errno = 0;
    char* end = nullptr;
    const long long v = std::strtoll(text, &end, 10);
    if (end == text || *end != '\0' || errno == ERANGE) die(what + ": '" + text + "' is not an integer");
    if (v > 2147483647LL || v < -2147483648LL) die(what + ": '" + text + "' is out of range");
    return static_cast<int>(v);
}

Args parse_args(int argc, char** argv) {
    Args a;
    // The env form of --prefill-chunk, read first so the flag (parsed below) wins.
    if (const char* env = std::getenv("STRATA_C3_PREFILL_CHUNK");
        env != nullptr && *env != '\0') {
        errno = 0;
        char* end = nullptr;
        const long long v = std::strtoll(env, &end, 10);
        if (end == nullptr || *end != '\0' || errno == ERANGE ||
            (v != c3plan::kC3PrefillChunkDefault && v != c3plan::kC3PrefillChunkMax))
            die("STRATA_C3_PREFILL_CHUNK takes 512 or 1024, not '" + std::string(env) + "'");
        a.prefill_chunk = static_cast<int>(v);
    }
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        std::string name = arg, inline_value;
        bool has_inline = false;
        if (const auto eq = arg.find('='); eq != std::string::npos) {
            name = arg.substr(0, eq);
            inline_value = arg.substr(eq + 1);
            has_inline = true;
        }
        auto value = [&](const std::string& flag) -> const char* {
            if (has_inline) return inline_value.c_str();
            if (i + 1 >= argc) die(flag + " needs a value");
            return argv[++i];
        };
        auto int_value = [&](const std::string& flag) -> int {
            return parse_int(value(flag), flag);
        };
        if (name == "--help" || name == "-h") {
            usage();
            std::exit(0);
        } else if (name == "--version") {
            std::printf("strata-cascade3 %s\n", kC3EngineVersion);
            std::exit(0);
        } else if (name == "--model-dir") {
            a.model_dir = value(name);
        } else if (name == "--pack") {
            a.pack_path = value(name);
        } else if (name == "--ctx") {
            const long long v = int_value(name);
            if (v < 1) die("--ctx must be at least 1 token");
            if (v > 2147483647LL) die("--ctx: the session's context is an int, 2147483647 at most");
            a.ctx = v;
        } else if (name == "--slots") {
            a.slots = int_value(name);
            if (a.slots < 1) die("--slots must be at least 1");
        } else if (name == "--kv-dtype") {
            a.kv_dtype = value(name);
            if (a.kv_dtype != "bf16" && a.kv_dtype != "q8" && a.kv_dtype != "fp8")
                die("--kv-dtype is bf16, q8 or fp8, not '" + a.kv_dtype + "'");
        } else if (name == "--elastic-kv") {
            a.elastic_kv = value(name);
            if (a.elastic_kv != "on" && a.elastic_kv != "off" && a.elastic_kv != "auto")
                die("--elastic-kv is on, off or auto, not '" + a.elastic_kv + "'");
        } else if (name == "--prefill-chunk") {
            a.prefill_chunk = int_value(name);
            if (a.prefill_chunk != c3plan::kC3PrefillChunkDefault &&
                a.prefill_chunk != c3plan::kC3PrefillChunkMax)
                die("--prefill-chunk takes 512 or 1024, not " + std::to_string(a.prefill_chunk));
        } else if (name == "--plan-only") {
            a.plan_only = true;
        } else if (name == "--serve") {
            a.serve = true;
        } else if (name == "--backend") {
            a.backend = value(name);
            if (a.backend != "cpu" && a.backend != "cuda" && a.backend != "metal")
                die("--backend is cpu, cuda or metal, not '" + a.backend + "'");
        } else if (name == "--expert-cache-mb") {
            errno = 0;
            char* end = nullptr;
            const double v = std::strtod(value(name), &end);
            if (end == nullptr || *end != '\0' || errno == ERANGE || !std::isfinite(v) || v < 0.0)
                die("--expert-cache-mb: a finite number of MB, 0 or more");
            a.expert_cache_mb = v;
        } else if (name == "--vram-experts-mb") {
            errno = 0;
            char* end = nullptr;
            const double v = std::strtod(value(name), &end);
            if (end == nullptr || *end != '\0' || errno == ERANGE || !std::isfinite(v) || v < 0.0)
                die("--vram-experts-mb: a finite number of MB, 0 or more");
            a.vram_experts_mb = v;
        } else if (name == "--vram-reserve-mib") {
            const long long v = int_value(name);
            if (v < 0)
                die("--vram-reserve-mib: a whole number of MiB, 0 or more, not " +
                    std::to_string(v));
            a.vram_reserve_mib = v;
        } else if (name == "--cpu-fallback") {
            a.cpu_fallback = true;
        } else if (name == "--prefill-parity") {
            a.prefill_parity = int_value(name);
            if (a.prefill_parity < 2) die("--prefill-parity needs at least 2 prompt tokens");
        } else if (name == "--graphs-parity") {
            a.graphs_parity = int_value(name);
            if (a.graphs_parity < 2) die("--graphs-parity needs at least 2 prompt tokens");
        } else if (name == "--parity-tokens-file") {
            a.parity_tokens_file = value(name);
        } else if (name == "--parity-detail") {
            a.parity_detail = true;
        } else if (name == "--path-parity") {
            a.path_parity = true;
        } else if (name == "--parity-dump-dir") {
            a.parity_dump_dir = value(name);
        } else if (name == "--parity-prefill-twice") {
            a.parity_prefill_twice = true;
        } else if (name == "--logits-dump") {
            a.logits_dump = value(name);
        } else {
            die("unknown argument '" + arg + "' (try --help)");
        }
    }
    if (a.plan_only && a.serve) die("--plan-only and --serve are two modes; pick one");
    if (!a.plan_only && !a.serve && a.prefill_parity <= 0 && a.graphs_parity <= 0 &&
        a.logits_dump.empty() && !a.path_parity)
        die("pick a mode: --plan-only, --serve, --prefill-parity, --graphs-parity, --logits-dump "
            "or --path-parity (try --help)");
    if (!a.logits_dump.empty()) {
        if (a.serve || a.plan_only || a.prefill_parity > 0 || a.graphs_parity > 0)
            die("--logits-dump is its own mode; drop --serve/--plan-only/--prefill-parity/--graphs-parity");
        if (a.model_dir.empty() && a.pack_path.empty())
            die("--logits-dump needs a weight source: --model-dir or --pack");
        if (a.parity_tokens_file.empty())
            die("--logits-dump needs --parity-tokens-file: the ids to feed, one dump row each");
    }
    if (a.prefill_parity > 0 && (a.plan_only || a.serve))
        die("--prefill-parity is its own mode; drop --serve/--plan-only");
    if (a.prefill_parity > 0 && a.model_dir.empty() && a.pack_path.empty())
        die("--prefill-parity needs a weight source: --model-dir or --pack");
    if (a.graphs_parity > 0 && (a.plan_only || a.serve))
        die("--graphs-parity is its own mode; drop --serve/--plan-only");
    if (a.graphs_parity > 0 && a.model_dir.empty() && a.pack_path.empty())
        die("--graphs-parity needs a weight source: --model-dir or --pack");
    if (a.graphs_parity > 0 && a.kv_dtype == "q8")
        die("--kv-dtype q8 and --graphs-parity are two modes; the parity tool pins bf16");
    if (a.graphs_parity > 0 && a.kv_dtype == "fp8")
        die("--kv-dtype fp8 and --graphs-parity are two modes; the parity tool pins bf16");
    if (a.prefill_parity > 0 && a.kv_dtype == "q8")
        die("--kv-dtype q8 and --prefill-parity are two modes; the parity tool pins bf16");
    if (a.prefill_parity > 0 && a.kv_dtype == "fp8")
        die("--kv-dtype fp8 and --prefill-parity are two modes; the parity tool pins bf16");
    if (a.parity_detail && a.prefill_parity <= 0)
        die("--parity-detail belongs to --prefill-parity");
    if ((!a.parity_dump_dir.empty() || a.parity_prefill_twice) && !a.path_parity)
        die("--parity-dump-dir/--parity-prefill-twice belong to --path-parity");
    if (a.parity_prefill_twice && a.parity_dump_dir.empty())
        die("--parity-prefill-twice needs --parity-dump-dir: without the dumps nothing would come of it");
    if (a.path_parity) {
        if (a.serve || a.plan_only || a.prefill_parity > 0 || a.graphs_parity > 0 ||
            !a.logits_dump.empty())
            die("--path-parity is its own mode; drop --serve/--plan-only/--prefill-parity/"
                "--graphs-parity/--logits-dump");
        if (a.model_dir.empty() && a.pack_path.empty())
            die("--path-parity needs a weight source: --model-dir or --pack");
        if (a.parity_tokens_file.empty())
            die("--path-parity needs --parity-tokens-file: the ids to feed, one row pair each");
        if (a.kv_dtype == "q8" || a.kv_dtype == "fp8")
            die("--kv-dtype " + a.kv_dtype +
                " and --path-parity are two modes; the parity tool pins bf16");
    }
    if (!a.pack_path.empty() && !a.model_dir.empty())
        die("--pack and --model-dir are two weight sources; pass exactly one");
    return a;
}

// The resolved KV storage dtype ('' and 'bf16' are the same thing until the default flips).
C3KvDtype resolve_kv_dtype(const Args& a) {
    if (a.kv_dtype == "q8") return C3KvDtype::Q8;
    if (a.kv_dtype == "fp8") return C3KvDtype::FP8;
    return C3KvDtype::BF16;
}

// The elastic ladder's effective switch: on/off as asked, auto from kElasticAutoCtx.
bool resolve_elastic_kv(const Args& a, long long ctx) {
    if (a.elastic_kv == "on") return true;
    if (a.elastic_kv == "off") return false;
    return ctx >= kElasticAutoCtx;
}

[[maybe_unused]] const char* kv_dtype_name(C3KvDtype d) {
    switch (d) {
        case C3KvDtype::Q8: return "q8";
        case C3KvDtype::FP8: return "fp8";
        default: return "bf16";
    }
}

// ---- the plan line ------------------------------------------------------------

// The startup line, the way the server logs it at [c3] PLAN - the e2e test's scenario, the one
// the fork serves on: 4.5/4.5 bpw (Q4_K_M), the plan's 16 GiB card defaults with the 512 MiB
// reserve, and 64 GiB of host to pin the overflow experts into, shaped by --ctx/--slots.
std::string plan_line(const Args& a) {
    c3plan::C3PlanInput in;
    in.max_ctx = a.ctx < c3plan::KV_CTX_CEILING ? a.ctx : c3plan::KV_CTX_CEILING;
    in.n_slots = a.slots;
    in.host_ram_bytes = static_cast<uint64_t>(64) << 30;
    const C3KvDtype kv_dtype = resolve_kv_dtype(a);
    in.kv_bytes_per_token = c3_kv_bytes_per_token(kv_dtype);
    if (resolve_elastic_kv(a, in.max_ctx))
        in.kv_initial_tier_tokens = c3plan::kv_initial_tier(true, in.max_ctx);
    in.scratch_bytes = c3plan::c3_serve_scratch_bytes(a.prefill_chunk);
    if (a.vram_reserve_mib >= 0)
        in.vram_reserve_bytes = static_cast<uint64_t>(a.vram_reserve_mib) << 20;
    const c3plan::C3MemoryPlan p = c3plan::plan_c3_memory(in);
    return c3plan::format_plan_line(in, p);
}

// ---- the checkpoint -----------------------------------------------------------
//
// The parity check's WeightSource, unchanged in behavior: one tensor source for both layouts -
// a sharded checkpoint (model.safetensors.index.json plus its shards, the real model's layout)
// or a single model.safetensors.  The first info() call on the sharded path parses every
// shard's header, so a wrong name or shape fails before any compute.  The --logits-dump mode
// adds a third layout: a .c3q pack read through PackSource (defined below; the method bodies
// that reach into it live below it too).

class PackSource;  // the .c3q container reader, defined below

struct WeightSource {
    bool sharded = false;
    PackSource* pack = nullptr;      // the .c3q road (--logits-dump --pack): set by open_pack, not owned
    C3ShardedSafetensors sh;
    C3SafetensorsShard single;
    mutable C3TensorInfo pack_view;  // the pack branch's fabricated tensor view (one call at a time)

    bool open(const std::string& dir, std::string& err) {
        const std::string idx_path = dir + "/model.safetensors.index.json";
        if (std::ifstream(idx_path, std::ios::in | std::ios::binary).good()) {
            sharded = true;
            if (!C3ShardedSafetensors::open(dir, "model.safetensors.index.json", sh, err)) {
                err = dir + "/model.safetensors.index.json: " + err;
                return false;
            }
            return true;
        }
        const std::string single_path = dir + "/model.safetensors";
        if (std::ifstream(single_path, std::ios::in | std::ios::binary).good())
            return single.parse_file(single_path, err);
        err = "no model.safetensors.index.json and no model.safetensors in '" + dir + "'";
        return false;
    }

    // The .c3q road: adopt the caller's PackSource (it must outlive this source and the run).
    bool open_pack(PackSource& p, const std::string& path, std::string& err);

    const C3TensorInfo* info(const std::string& name, std::string& err) const;
    // BF16 or F32 tensor -> FP32 (exact for BF16; the checkpoints are BF16).  A pack's Q4G32
    // entry dequantizes per read (the streamed routed experts' road).
    bool f32(const std::string& name, std::vector<float>& out, std::string& err) const;
    // The raw little-endian bytes (the embedding table stays as bits and decodes per row).
    bool bytes(const std::string& name, std::vector<uint8_t>& out, std::string& err) const;
};

// ---- the .c3q pack as a weight source (the --pack serve, the --logits-dump CPU road) ----
//
// c3_quantize's container (quant/c3_q4g32.hpp owns the format): a 24-byte header ('C3Q4',
// version 1, the tensor count), a table of 160-byte entries, then every tensor's bytes back
// to back.  The header and the table sit in memory (about 1 MB for the whole arch); a
// tensor's bytes read on demand straight into the caller's buffer (the pinned expert store)
// or a staging vector - a whole-file read would double a ~20 GB pack's footprint for
// nothing, and each tensor is read once.
//
// The reads: POSIX opens the pack once (::open) and every read goes through pread() with an
// explicit offset - thread-safe under the load's concurrent readers (the trunk upload thread
// and the expert reader pool share one fd, nothing moves a shared file position); the bulk
// road (read_segments) fills a segment list through the parallel chunked reader
// (loader/c3_parallel_read.hpp).  Windows keeps the sequential std::ifstream road with the
// same contract and the same messages.

class PackSource {
public:
    PackSource() = default;
    PackSource(const PackSource&) = delete;
    PackSource& operator=(const PackSource&) = delete;
    ~PackSource() {
#if !defined(_WIN32)
        if (fd_ >= 0) ::close(fd_);
#endif
        fd_ = -1;
    }

    // The pack's file descriptor (the parallel reader's road).  -1 where there is no fd:
    // the Windows build (sequential ifstream), or before open() succeeded.
    int fd() const { return fd_; }

    // Opens the file, reads and strictly parses the header and the whole table, and bounds
    // every entry's data range against the file size.  A malformed pack fails here with a
    // one-line reason, before any weight byte moves.
    bool open(const std::string& path, std::string& err) {
#if !defined(_WIN32)
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) {
            err = "cannot open the pack";
            return false;
        }
        const off_t end = ::lseek(fd_, 0, SEEK_END);
        if (end <= 0) {
            err = "cannot size the pack (empty or unseekable)";
            return false;
        }
        file_size_ = static_cast<uint64_t>(end);
#else
        file_.open(path, std::ios::binary);
        if (!file_) {
            err = "cannot open the pack";
            return false;
        }
        file_.seekg(0, std::ios::end);
        const std::streamoff end = file_.tellg();
        if (end <= 0) {
            err = "cannot size the pack (empty or unseekable)";
            return false;
        }
        file_size_ = static_cast<uint64_t>(end);
#endif
        if (file_size_ < quant::kC3Q4HeaderBytes + quant::kC3Q4EntryBytes) {
            err = std::to_string(file_size_) + " bytes: smaller than a header and one entry";
            return false;
        }
        quant::C3Q4PackHeader h;
        {
            std::vector<uint8_t> head(quant::kC3Q4HeaderBytes);
            if (!read_raw(0, head.data(), head.size(), "reading the pack header", err)) {
                return false;
            }
            if (!quant::c3_q4g32_pack_header_parse(head.data(), head.size(), h, err)) {
                if (err.empty()) err = "the pack header did not parse";
                return false;
            }
        }
        const uint64_t table_bytes =
            static_cast<uint64_t>(h.n_tensors) * quant::kC3Q4EntryBytes;
        if (file_size_ < quant::kC3Q4HeaderBytes + table_bytes) {
            err = "the table of " + std::to_string(h.n_tensors) + " tensors does not fit in " +
                  std::to_string(file_size_) + " bytes";
            return false;
        }
        // One buffer: the header in front, the table after it - the entry parser's shape.
        std::vector<uint8_t> head_table(
            static_cast<size_t>(quant::kC3Q4HeaderBytes + table_bytes));
        if (!read_raw(0, head_table.data(), head_table.size(),
                      "reading the " + std::to_string(head_table.size()) + "-byte table",
                      err)) {
            return false;
        }
        entries_.reserve(static_cast<size_t>(h.n_tensors));
        for (uint32_t i = 0; i < h.n_tensors; ++i) {
            quant::C3Q4PackEntry e;
            // The affine-expert-aware parse: this build knows dtypes 4 (Q3G64A) and 5 (Q2G64A)
            // as well.  A v1-only or Q8-only reader keeps its own parse and refuses such a pack
            // with the dtype line.
            if (!quant::c3_q4g32_pack_entry_parse_expert(head_table.data(), head_table.size(), i,
                                                         e, err)) {
                err = "tensor entry " + std::to_string(i) + ": " + err;
                return false;
            }
            if (e.data_offset > file_size_ || e.data_bytes > file_size_ - e.data_offset) {
                err = "tensor '" + e.name + "': its " + std::to_string(e.data_bytes) +
                      " bytes at " + std::to_string(e.data_offset) + " do not fit in " +
                      std::to_string(file_size_) + " bytes";
                return false;
            }
            if (!by_name_.emplace(e.name, entries_.size()).second) {
                err = "tensor '" + e.name + "' appears twice in the table";
                return false;
            }
            entries_.push_back(std::move(e));
        }
        path_ = path;
        return true;
    }

    const std::string& path() const { return path_; }
    size_t n_tensors() const { return entries_.size(); }
    // True when a Q4G32 trunk tensor dequantized at load (the serve line reports it).
    bool trunk_dequant() const { return trunk_dequant_; }

    const quant::C3Q4PackEntry* find(const std::string& name) const {
        const auto it = by_name_.find(name);
        return it == by_name_.end() ? nullptr : &entries_[it->second];
    }

    static const char* dtype_name(uint8_t dtype) {
        switch (dtype) {
        case quant::kC3Q4DtypeFP32: return "FP32";
        case quant::kC3Q4DtypeBF16: return "BF16";
        case quant::kC3Q4DtypeQ4G32: return "Q4G32";
        case quant::kC3Q4DtypeQ8G32: return "Q8G32";
        case quant::kC3Q4DtypeQ3G64A: return "Q3G64A";
        case quant::kC3Q4DtypeQ2G64A: return "Q2G64A";
        default: return "unknown";
        }
    }

    // The table-only side of bf16_bytes: the shape/dtype gates the converted read would
    // run, plus the byte count its output would hold.  The pack load's alloc pass sizes and
    // gates the trunk from the table alone (nothing reads), so a bad pack still fails before
    // any weight byte moves - with the same one-line reasons the read paths produce.
    bool bf16_plan(const std::string& name, std::initializer_list<uint64_t> dims,
                   uint64_t& out_bytes, std::string& err) const {
        const quant::C3Q4PackEntry* e = find_checked(name, err);
        if (e == nullptr || !shape_ok(*e, name, dims, err)) return false;
        if (e->dtype == quant::kC3Q4DtypeBF16) {
            out_bytes = e->data_bytes;
            return true;
        }
        if (e->dtype == quant::kC3Q4DtypeFP32) {
            out_bytes = static_cast<uint64_t>(e->data_bytes / 4) * 2u;
            return true;
        }
        if (e->dtype == quant::kC3Q4DtypeQ8G32) {
            err = "'" + name +
                  "' is Q8G32; this build's CUDA trunk upload reads BF16, FP32 and Q4G32 (the "
                  "CUDA Q8G32 loader is the next ticket)";
            return false;
        }
        if (e->dtype == quant::kC3Q4DtypeQ3G64A || e->dtype == quant::kC3Q4DtypeQ2G64A) {
            err = "'" + name + "' is " + dtype_name(e->dtype) +
                  "; the CUDA trunk upload reads BF16, FP32 and Q4G32 (no affine kernel in this "
                  "build)";
            return false;
        }
        const int cols = static_cast<int>(e->cols);
        const size_t row_b = quant::c3_q4g32_row_bytes(cols);
        if (e->rows == 0 || row_b == 0 || e->data_bytes != static_cast<uint64_t>(e->rows) * row_b) {
            err = "'" + name + "': a Q4G32 tensor needs rows x row_bytes(" +
                  std::to_string(cols) + ") bytes, has " + std::to_string(e->data_bytes);
            return false;
        }
        out_bytes = static_cast<uint64_t>(e->rows) * static_cast<uint64_t>(cols) * 2u;
        return true;
    }

    // The table-only side of f32_vec, the same shape (see bf16_plan).
    bool f32_plan(const std::string& name, std::initializer_list<uint64_t> dims,
                  uint64_t& out_bytes, std::string& err) const {
        const quant::C3Q4PackEntry* e = find_checked(name, err);
        if (e == nullptr || !shape_ok(*e, name, dims, err)) return false;
        const uint64_t numel =
            e->cols == 1 ? static_cast<uint64_t>(e->rows)
                         : static_cast<uint64_t>(e->rows) * static_cast<uint64_t>(e->cols);
        if (e->dtype == quant::kC3Q4DtypeFP32) {
            if (e->data_bytes != numel * 4u) {
                err = "'" + name + "': " + std::to_string(e->data_bytes) + " bytes is not " +
                      std::to_string(numel) + " FP32 elements";
                return false;
            }
            out_bytes = e->data_bytes;
            return true;
        }
        if (e->dtype == quant::kC3Q4DtypeBF16) {
            if (e->data_bytes != numel * 2u) {
                err = "'" + name + "': " + std::to_string(e->data_bytes) + " bytes is not " +
                      std::to_string(numel) + " BF16 elements";
                return false;
            }
            out_bytes = numel * 4u;
            return true;
        }
        if (e->dtype == quant::kC3Q4DtypeQ8G32) {
            const int cols = static_cast<int>(e->cols);
            const size_t row_b = quant::c3_q8g32_row_bytes(cols);
            if (e->rows == 0 || row_b == 0 ||
                e->data_bytes != static_cast<uint64_t>(e->rows) * row_b ||
                numel != static_cast<uint64_t>(e->rows) * static_cast<uint64_t>(e->cols)) {
                err = "'" + name + "': a Q8G32 tensor needs rows x row_bytes(" +
                      std::to_string(cols) + ") bytes, has " + std::to_string(e->data_bytes);
                return false;
            }
            out_bytes = numel * 4u;
            return true;
        }
        if (e->dtype == quant::kC3Q4DtypeQ3G64A || e->dtype == quant::kC3Q4DtypeQ2G64A) {
            // The affine expert formats, as the Q8G32 road above: rows of row_bytes(cols) bytes,
            // dequantized one row at a time into the FP32 the CPU reference consumes.
            const int cols = static_cast<int>(e->cols);
            const size_t row_b = e->dtype == quant::kC3Q4DtypeQ3G64A
                                     ? quant::c3_q3g64a_row_bytes(cols)
                                     : quant::c3_q2g64a_row_bytes(cols);
            if (e->rows == 0 || row_b == 0 ||
                e->data_bytes != static_cast<uint64_t>(e->rows) * row_b ||
                numel != static_cast<uint64_t>(e->rows) * static_cast<uint64_t>(e->cols)) {
                err = "'" + name + "': an affine tensor needs rows x row_bytes(" +
                      std::to_string(cols) + ") bytes, has " + std::to_string(e->data_bytes);
                return false;
            }
            out_bytes = numel * 4u;
            return true;
        }
        const int cols = static_cast<int>(e->cols);
        const size_t row_b = quant::c3_q4g32_row_bytes(cols);
        if (e->rows == 0 || row_b == 0 ||
            e->data_bytes != static_cast<uint64_t>(e->rows) * row_b ||
            numel != static_cast<uint64_t>(e->rows) * static_cast<uint64_t>(e->cols)) {
            err = "'" + name + "': a Q4G32 tensor needs rows x row_bytes(" +
                  std::to_string(cols) + ") bytes, has " + std::to_string(e->data_bytes);
            return false;
        }
        out_bytes = numel * 4u;
        return true;
    }

    // The tensor's bytes as the engine's BF16: BF16 copies as stored, FP32 rounds to BF16
    // (round to nearest even, the cache helper's form), Q4G32 dequantizes row-wise then
    // rounds.  The shape check is the same gate the checkpoint path runs per tensor.
    bool bf16_bytes(const std::string& name, std::initializer_list<uint64_t> dims,
                    std::vector<uint8_t>& out, std::string& err) {
        uint64_t out_bytes = 0;
        if (!bf16_plan(name, dims, out_bytes, err)) return false;
        const quant::C3Q4PackEntry* e = find_checked(name, err);
        if (e == nullptr) return false;
        return bf16_bytes_entry(*e, name, out, err);
    }

    // The converted read itself, entry in hand (the shape/dtype gates already ran - the
    // plan's out_bytes is this output's size).  The trunk upload's road: the same conversion
    // math bf16_bytes always ran, minus the re-found entry and re-run gates.
    bool bf16_bytes_entry(const quant::C3Q4PackEntry& e, const std::string& name,
                          std::vector<uint8_t>& out, std::string& err) {
        if (e.dtype == quant::kC3Q4DtypeBF16) return bytes(name, out, err);
        if (e.dtype == quant::kC3Q4DtypeFP32) {
            std::vector<uint8_t> raw;
            if (!bytes(name, raw, err)) return false;
            const size_t n = raw.size() / 4;
            out.resize(n * 2);
            for (size_t i = 0; i < n; ++i) {
                const uint16_t h = c3_f32_to_bf16_rne(c3_sf_le_f32(raw.data() + i * 4));
                out[i * 2] = static_cast<uint8_t>(h & 0xffu);
                out[i * 2 + 1] = static_cast<uint8_t>(h >> 8);
            }
            return true;
        }
        if (e.dtype == quant::kC3Q4DtypeQ8G32) {
            // Unreachable through the plan (bf16_plan refuses Q8G32); kept loud in case a
            // future caller reaches here without the plan's gates.
            err = "'" + name +
                  "' is Q8G32; the BF16 trunk upload does not read it (the CUDA Q8G32 loader "
                  "is the next ticket)";
            return false;
        }
        if (e.dtype == quant::kC3Q4DtypeQ3G64A || e.dtype == quant::kC3Q4DtypeQ2G64A) {
            // Unreachable through the plan (bf16_plan refuses the affine formats); kept loud.
            err = "'" + name + "' is " + dtype_name(e.dtype) +
                  "; the BF16 trunk upload does not read it";
            return false;
        }
        // Q4G32: the rows sit back to back, c3_q4g32_row_bytes(cols) each; dequantize one
        // row at a time (the rows' packed bytes come straight from the file).
        const int cols = static_cast<int>(e.cols);
        const size_t row_b = quant::c3_q4g32_row_bytes(cols);
        std::vector<uint8_t> raw;
        if (!bytes(name, raw, err)) return false;
        out.resize(static_cast<size_t>(e.rows) * static_cast<size_t>(cols) * 2u);
        std::vector<float> row(static_cast<size_t>(cols));
        for (uint32_t r = 0; r < e.rows; ++r) {
            quant::c3_q4g32_dequant_row(raw.data() + static_cast<size_t>(r) * row_b, cols,
                                        row.data());
            uint8_t* dst = out.data() + static_cast<size_t>(r) * static_cast<size_t>(cols) * 2u;
            for (int c = 0; c < cols; ++c) {
                const uint16_t h = c3_f32_to_bf16_rne(row[static_cast<size_t>(c)]);
                dst[c * 2] = static_cast<uint8_t>(h & 0xffu);
                dst[c * 2 + 1] = static_cast<uint8_t>(h >> 8);
            }
        }
        trunk_dequant_ = true;
        return true;
    }

    // The tensor as FP32 floats: FP32 copies as stored (the pack is little-endian, as the
    // host), BF16 widens, Q4G32 dequantizes.
    bool f32_vec(const std::string& name, std::initializer_list<uint64_t> dims,
                 std::vector<float>& out, std::string& err) {
        uint64_t out_bytes = 0;
        if (!f32_plan(name, dims, out_bytes, err)) return false;
        const quant::C3Q4PackEntry* e = find_checked(name, err);
        if (e == nullptr) return false;
        return f32_vec_entry(*e, name, out, err);
    }

    // The converted read itself, entry in hand (the f32_plan gates already ran).
    bool f32_vec_entry(const quant::C3Q4PackEntry& e, const std::string& name,
                       std::vector<float>& out, std::string& err) {
        const uint64_t numel =
            e.cols == 1 ? static_cast<uint64_t>(e.rows)
                        : static_cast<uint64_t>(e.rows) * static_cast<uint64_t>(e.cols);
        if (e.dtype == quant::kC3Q4DtypeFP32) {
            std::vector<uint8_t> raw;
            if (!bytes(name, raw, err)) return false;
            out.resize(static_cast<size_t>(numel));
            std::memcpy(out.data(), raw.data(), raw.size());
            return true;
        }
        if (e.dtype == quant::kC3Q4DtypeBF16) {
            std::vector<uint8_t> raw;
            if (!bytes(name, raw, err)) return false;
            out.resize(static_cast<size_t>(numel));
            for (size_t i = 0; i < out.size(); ++i)
                out[i] = c3_sf_le_bf16_to_f32(raw.data() + i * 2);
            return true;
        }
        if (e.dtype == quant::kC3Q4DtypeQ8G32) {
            // Q8G32, as the Q4G32 road below: rows of row_bytes(cols) bytes, dequantized one
            // row at a time into the FP32 the CPU reference consumes (dequantize at load; no
            // new CPU kernel anywhere).
            const int cols = static_cast<int>(e.cols);
            const size_t row_b = quant::c3_q8g32_row_bytes(cols);
            std::vector<uint8_t> raw;
            if (!bytes(name, raw, err)) return false;
            out.resize(static_cast<size_t>(numel));
            for (uint32_t r = 0; r < e.rows; ++r)
                quant::c3_q8g32_dequant_row(
                    raw.data() + static_cast<size_t>(r) * row_b, cols,
                    out.data() + static_cast<size_t>(r) * static_cast<size_t>(cols));
            trunk_dequant_ = true;
            return true;
        }
        if (e.dtype == quant::kC3Q4DtypeQ3G64A || e.dtype == quant::kC3Q4DtypeQ2G64A) {
            // The affine expert formats, as the Q4G32 road below: rows of row_bytes(cols) bytes,
            // dequantized one row at a time into the FP32 the CPU reference consumes (dequantize
            // at load; no new CPU kernel anywhere).
            const int cols = static_cast<int>(e.cols);
            const size_t row_b = e.dtype == quant::kC3Q4DtypeQ3G64A
                                     ? quant::c3_q3g64a_row_bytes(cols)
                                     : quant::c3_q2g64a_row_bytes(cols);
            std::vector<uint8_t> raw;
            if (!bytes(name, raw, err)) return false;
            out.resize(static_cast<size_t>(numel));
            for (uint32_t r = 0; r < e.rows; ++r) {
                float* dst = out.data() + static_cast<size_t>(r) * static_cast<size_t>(cols);
                if (e.dtype == quant::kC3Q4DtypeQ3G64A)
                    quant::c3_q3g64a_dequant_row(raw.data() + static_cast<size_t>(r) * row_b, cols,
                                                 dst);
                else
                    quant::c3_q2g64a_dequant_row(raw.data() + static_cast<size_t>(r) * row_b, cols,
                                                 dst);
            }
            trunk_dequant_ = true;
            return true;
        }
        // Q4G32, as bf16_bytes_entry above: rows of row_bytes(cols) bytes, dequantized one
        // row at a time (the plan pinned data_bytes to the row footprint).
        const int cols = static_cast<int>(e.cols);
        const size_t row_b = quant::c3_q4g32_row_bytes(cols);
        std::vector<uint8_t> raw;
        if (!bytes(name, raw, err)) return false;
        out.resize(static_cast<size_t>(numel));
        std::vector<float> row(static_cast<size_t>(cols));
        for (uint32_t r = 0; r < e.rows; ++r)
            quant::c3_q4g32_dequant_row(raw.data() + static_cast<size_t>(r) * row_b, cols,
                                        out.data() + static_cast<size_t>(r) * row.size());
        trunk_dequant_ = true;
        return true;
    }

    // The tensor's bytes as stored, straight into the caller's buffer (the pinned expert
    // store's slot slice): a verbatim read, no conversion anywhere.
    bool read_into(const std::string& name, uint8_t* dst, size_t want, std::string& err) {
        const quant::C3Q4PackEntry* e = find_checked(name, err);
        if (e == nullptr) return false;
        if (e->data_bytes != want) {
            err = "'" + name + "': the pack holds " + std::to_string(e->data_bytes) +
                  " bytes, the slot wants " + std::to_string(want);
            return false;
        }
        return read_raw(e->data_offset, dst, want,
                        "'" + name + "': reading " + std::to_string(want) + " bytes at " +
                            std::to_string(e->data_offset),
                        err);
    }

    // The bulk road: every segment pread()'d in parallel into its destination (the pinned
    // expert store's fill - loader/c3_parallel_read.hpp owns the pool).  Segments are the
    // caller's, built off the table; fd() is -1 where the parallel road does not exist
    // (Windows keeps its sequential per-tensor reads).
    bool read_segments(const std::vector<loader::C3ReadSegment>& segs, std::string& err) {
#if !defined(_WIN32)
        return loader::c3_parallel_pread(fd_, segs, 8, err);
#else
        (void)segs;
        err = "the parallel pack reader is POSIX-only";
        return false;
#endif
    }

private:
    const quant::C3Q4PackEntry* find_checked(const std::string& name, std::string& err) const {
        const quant::C3Q4PackEntry* e = find(name);
        if (e == nullptr) err = "'" + name + "': no tensor in the pack";
        return e;
    }

    // The pack's two shapes: a 2-D entry stores the matrix as rows x cols (the checkpoint's
    // own row-major order); an exact entry is flat (rows = the element count, cols = 1) and
    // matches any layout whose element count it equals - the bytes are the same order.
    static bool shape_ok(const quant::C3Q4PackEntry& e, const std::string& name,
                         std::initializer_list<uint64_t> dims, std::string& err) {
        uint64_t want_numel = 1;
        for (const uint64_t d : dims) want_numel *= d;
        if (e.cols == 1) {
            if (static_cast<uint64_t>(e.rows) == want_numel) return true;
            err = "'" + name + "' is " + std::to_string(e.rows) + " elements flat; the run needs " +
                  std::to_string(want_numel);
            return false;
        }
        if (dims.size() == 2 && static_cast<uint64_t>(e.rows) == *dims.begin() &&
            static_cast<uint64_t>(e.cols) == *(dims.begin() + 1))
            return true;
        std::string want_s;
        for (const uint64_t d : dims)
            want_s += (want_s.empty() ? "" : " x ") + std::to_string(d);
        err = "'" + name + "' is [" + std::to_string(e.rows) + " x " + std::to_string(e.cols) +
              "]; the run needs [" + want_s + "]";
        return false;
    }

    bool bytes(const std::string& name, std::vector<uint8_t>& out, std::string& err) {
        const quant::C3Q4PackEntry* e = find_checked(name, err);
        if (e == nullptr) return false;
        out.resize(static_cast<size_t>(e->data_bytes));
        return read_raw(e->data_offset, out.data(), out.size(),
                        "'" + name + "': reading " + std::to_string(e->data_bytes) +
                            " bytes at " + std::to_string(e->data_offset),
                        err);
    }

    // One contiguous range of the pack into dst, on the road this build has: pread() with an
    // explicit offset on POSIX (thread-safe under the load's concurrent readers), seek+read
    // on the ifstream (Windows).  A short read fails with `what` and the position/reason
    // named - never silence, never a partial tensor reported as loaded.
    bool read_raw(uint64_t off, uint8_t* dst, size_t want, const std::string& what,
                  std::string& err) {
#if !defined(_WIN32)
        size_t done = 0;
        while (done < want) {
            const ssize_t got =
                ::pread(fd_, dst + done, want - done, static_cast<off_t>(off + done));
            if (got <= 0) {
                err = what + " (" + std::to_string(want - done) + " bytes were left at " +
                      std::to_string(off + done) + (got < 0 ? ": I/O error)" : ": EOF)");
                return false;
            }
            done += static_cast<size_t>(got);
        }
        return true;
#else
        file_.clear();
        file_.seekg(static_cast<std::streamoff>(off));
        file_.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(want));
        if (!file_) {
            err = what + " (short read)";
            return false;
        }
        return true;
#endif
    }

#if !defined(_WIN32)
    int fd_ = -1;  // the pack, opened once (open()); every read preads at an explicit offset
#endif
    std::ifstream file_;  // the Windows road
    std::string path_;
    uint64_t file_size_ = 0;
    std::vector<quant::C3Q4PackEntry> entries_;
    std::unordered_map<std::string, size_t> by_name_;
    bool trunk_dequant_ = false;
};

// ---- WeightSource's pack branch (the bodies live here, below PackSource) --------
//
// The --logits-dump mode's road: the CPU backend's first pack reader.  The trunk reads as
// stored (FP32 or BF16; a Q4G32-stored trunk tensor fails want_fp with a clear line), and the
// routed experts dequantize Q4G32 -> FP32 per read, through the same ExpertCache the checkpoint
// road streams them with.  The serve paths are untouched: a pack still serves on --backend cuda
// only (the dump mode's dispatch runs before that gate).

bool WeightSource::open_pack(PackSource& p, const std::string& path, std::string& err) {
    if (!p.open(path, err)) {
        err = path + ": " + err;
        return false;
    }
    pack = &p;
    return true;
}

// The pack tensor's fabricated reader view: the entry's rows x cols and its storage dtype.  A
// Q4G32 entry reports UNKNOWN with the name "Q4G32" - the trunk gate refuses it with that name;
// a Q8G32 entry reports UNKNOWN with the name "Q8G32" and the trunk gate takes it (the f32
// reader dequantizes it at load).  The routed experts never pass through here (the ExpertCache
// reads them via f32() below).
const C3TensorInfo* WeightSource::info(const std::string& name, std::string& err) const {
    if (pack != nullptr) {
        const quant::C3Q4PackEntry* e = pack->find(name);
        if (e == nullptr) {
            err = "'" + name + "': no tensor in the pack";
            return nullptr;
        }
        pack_view.dtype = e->dtype == quant::kC3Q4DtypeFP32   ? loader::C3SfDType::F32
                          : e->dtype == quant::kC3Q4DtypeBF16 ? loader::C3SfDType::BF16
                                                              : loader::C3SfDType::UNKNOWN;
        pack_view.dtype_name = PackSource::dtype_name(e->dtype);
        pack_view.shape = e->cols == 1
                              ? std::vector<uint64_t>{static_cast<uint64_t>(e->rows)}
                              : std::vector<uint64_t>{static_cast<uint64_t>(e->rows),
                                                      static_cast<uint64_t>(e->cols)};
        pack_view.offset = e->data_offset;
        pack_view.end = e->data_offset + e->data_bytes;
        pack_view.numel = e->cols == 1
                              ? static_cast<uint64_t>(e->rows)
                              : static_cast<uint64_t>(e->rows) * static_cast<uint64_t>(e->cols);
        return &pack_view;
    }
    if (!sharded) return single.find(name);
    std::string shard_file;
    if (!sh.shard_of(name, shard_file)) return nullptr;
    const C3SafetensorsShard* s = sh.shard(shard_file, err);
    if (!s) return nullptr;
    return s->find(name);
}

bool WeightSource::f32(const std::string& name, std::vector<float>& out, std::string& err) const {
    if (pack != nullptr) {
        const quant::C3Q4PackEntry* e = pack->find(name);
        if (e == nullptr) {
            err = "'" + name + "': no tensor in the pack";
            return false;
        }
        return pack->f32_vec_entry(*e, name, out, err);
    }
    if (sharded) return sh.tensor_f32(name, out, err);
    return single.tensor_f32(name, out, err);
}

bool WeightSource::bytes(const std::string& name, std::vector<uint8_t>& out,
                         std::string& err) const {
    if (pack != nullptr) {
        const quant::C3Q4PackEntry* e = pack->find(name);
        if (e == nullptr) {
            err = "'" + name + "': no tensor in the pack";
            return false;
        }
        // The tensor's bytes as stored (read_into is PackSource's verbatim read): the embedding
        // table keeps its bits exactly, BF16 or FP32 as the pack holds them.
        out.resize(static_cast<size_t>(e->data_bytes));
        return pack->read_into(name, out.data(), out.size(), err);
    }
    if (sharded) return sh.tensor_bytes(name, out, err);
    return single.tensor_bytes(name, out, err);
}

// The HF tensor names, exactly as the model ships them.
std::string block_prefix(int b) { return "backbone.layers." + std::to_string(b); }

std::string tensor_name(int block, const char* leaf) { return block_prefix(block) + leaf; }

// ---- the routed-expert LRU cache ----------------------------------------------
//
// The parity check's ExpertCache, unchanged: a MoE block routes first (the gate is resident)
// and only the token's top-6 experts are read, decoded to FP32 and cached here under
// (block, expert).  Eviction is plain LRU over the byte budget.

struct ExpertKey {
    int block;
    int expert;
    bool operator==(const ExpertKey& o) const { return block == o.block && expert == o.expert; }
};

struct ExpertKeyHash {
    size_t operator()(const ExpertKey& k) const {
        return (static_cast<size_t>(static_cast<unsigned>(k.block)) << 16) ^
               static_cast<size_t>(static_cast<unsigned>(k.expert));
    }
};

struct ExpertNode {
    ExpertKey key{};
    std::vector<float> up;    // [moe_intermediate x hidden]
    std::vector<float> down;  // [hidden x moe_intermediate]
    size_t bytes() const { return (up.size() + down.size()) * sizeof(float); }
};

class ExpertCache {
public:
    explicit ExpertCache(size_t budget_bytes) : budget_(budget_bytes) {}

    const ExpertNode* ensure(int block, int expert, const std::string& up_name,
                             const std::string& down_name, WeightSource& src, std::string& err) {
        ++needs_;
        const ExpertKey key{block, expert};
        const auto it = by_key_.find(key);
        if (it != by_key_.end()) {
            ++hits_;
            lru_.splice(lru_.begin(), lru_, it->second);
            return &*it->second;
        }
        ++misses_;
        ExpertNode fresh;
        fresh.key = key;
        if (!src.f32(up_name, fresh.up, err) || !src.f32(down_name, fresh.down, err)) {
            err = "loading '" + up_name + "' / '" + down_name + "': " + err;
            return nullptr;
        }
        bytes_loaded_ += fresh.bytes();
        used_ += fresh.bytes();
        lru_.push_front(std::move(fresh));
        by_key_[key] = lru_.begin();
        while (used_ > budget_ && lru_.size() > 1) {
            used_ -= lru_.back().bytes();
            by_key_.erase(lru_.back().key);
            lru_.pop_back();
        }
        return &lru_.front();
    }

    uint64_t needs() const { return needs_; }
    uint64_t hits() const { return hits_; }
    uint64_t pairs_loaded() const { return misses_; }
    uint64_t bytes_loaded() const { return bytes_loaded_; }

private:
    size_t budget_;
    size_t used_ = 0;
    std::list<ExpertNode> lru_;
    std::unordered_map<ExpertKey, typename std::list<ExpertNode>::iterator, ExpertKeyHash> by_key_;
    uint64_t needs_ = 0, hits_ = 0, misses_ = 0;
    uint64_t bytes_loaded_ = 0;
};

// ---- per-layer weights --------------------------------------------------------

// One Mamba-2 block's weights, owned, with the slot pool (the engine serves n_slots slots).
struct MambaLayer {
    explicit MambaLayer(int n_slots) : states(n_slots) {}

    std::vector<float> in_proj;      // [10304 x d_model]
    std::vector<float> out_proj;     // [d_model x 4096]
    std::vector<float> conv_weight;  // [6144 x 4] (the checkpoint's [6144, 1, 4] flattens to this)
    std::vector<float> conv_bias;    // [6144]
    std::vector<float> a_log;        // [64]
    std::vector<float> dt_bias;      // [64]
    std::vector<float> d_skip;       // [64]
    std::vector<float> norm;         // [4096]
    C3Mamba2States states;           // one pool entry per serving slot
};

// One MoE block's always-needed weights: the router and the shared expert.  The routed
// experts live in the ExpertCache.
struct MoeLayerStatic {
    std::vector<float> gate;       // [128 x d_model]
    std::vector<float> bias;       // [128] (e_score_correction_bias)
    std::vector<float> shared_up;  // [3712 x d_model]
    std::vector<float> shared_down;
};

// ---- the three mixers, as the trunk's injected interfaces ----------------------
//
// The parity check's three, wired to the serving engine's slot/position state: the runtime's
// MambaFn/AttnFn/MoeFn interfaces carry no slot argument, so the engine sets the request's
// slot and the token's cache position before each c3_forward_step, the way c3_e2e_test sets
// seq_slot.  Calls are sequential (one GEN at a time), so one scratch serves all layers.

class ServeMamba final : public runtime::MambaFn {
public:
    std::vector<MambaLayer> layers;  // one per mamba_idx
    int slot = 0;                    // the request's slot, set by the engine before each step

    ServeMamba(int n_layers, int n_slots)
        : layers(static_cast<size_t>(n_layers > 0 ? n_layers : 1), MambaLayer(n_slots)) {}

    void operator()(int mamba_idx, const float* x_norm, float* out) override {
        MambaLayer& l = layers[static_cast<size_t>(mamba_idx)];
        C3Mamba2Weights w;
        w.d_model = static_cast<int>(l.in_proj.size() / 10304);
        w.in_proj = l.in_proj.data();
        w.conv_weight = l.conv_weight.data();
        w.conv_bias = l.conv_bias.data();
        w.a_log = l.a_log.data();
        w.dt_bias = l.dt_bias.data();
        w.d_skip = l.d_skip.data();
        w.norm_weight = l.norm.data();
        w.out_proj = l.out_proj.data();
        c3_mamba2_decode_step(w, l.states, slot, x_norm, out, scratch);
    }

    C3Mamba2Scratch scratch;  // calls are sequential, so one scratch serves all layers
};

class ServeAttn final : public runtime::AttnFn {
public:
    std::vector<C3AttnWeights> layers;  // owns the q/k/v/o vectors, one per attn_idx
    C3KVCache kv;                       // n_slots slots, one pool
    int slot = 0;                       // the request's slot, set by the engine before each step
    int pos = 0;                        // the current token's cache position, same

    explicit ServeAttn(int n_layers) : layers(static_cast<size_t>(n_layers > 0 ? n_layers : 1)) {}

    void operator()(int attn_idx, const float* x_norm, float* out) override {
        c3_attn_decode(layers[static_cast<size_t>(attn_idx)], kv, slot, attn_idx, x_norm, pos,
                       nullptr, out);
    }
};

class ServeMoe final : public runtime::MoeFn {
public:
    C3MoeDims dims;                      // the real MoE geometry
    std::vector<MoeLayerStatic> layers;  // gate + bias + shared expert, one per moe_idx
    std::vector<int> block_of_idx;       // moe_idx -> block number (the HF names need it)
    ExpertCache* cache = nullptr;
    WeightSource* src = nullptr;
    std::string load_err;  // an expert-load failure: the engine fails the request with it
    std::vector<float> acc, hbuf, obuf;  // the block's scratch (2688 / 3712 / 3712)
    std::vector<int> ids;
    std::vector<float> ws;

    explicit ServeMoe(int n_moe)
        : dims(), layers(static_cast<size_t>(n_moe > 0 ? n_moe : 1)),
          block_of_idx(static_cast<size_t>(n_moe > 0 ? n_moe : 1), -1) {
        acc.resize(static_cast<size_t>(dims.hidden));
        hbuf.resize(static_cast<size_t>(std::max(dims.moe_intermediate, dims.shared_intermediate)));
        obuf.resize(hbuf.size());
        ids.resize(static_cast<size_t>(dims.top_k));
        ws.resize(static_cast<size_t>(dims.top_k));
    }

    void operator()(int moe_idx, const float* x_norm, float* out) override {
        if (!load_err.empty()) {  // the request is already failing: spend nothing on it
            for (int h = 0; h < dims.hidden; ++h) out[h] = 0.0f;
            return;
        }
        const int H = dims.hidden, I = dims.moe_intermediate, S = dims.shared_intermediate;
        const MoeLayerStatic& l = layers[static_cast<size_t>(moe_idx)];
        C3MoeWeights w;
        w.gate = l.gate.data();
        w.e_score_correction_bias = l.bias.data();
        // c3_moe_route reads only the gate and the bias; the expert matrices come out of the
        // cache below instead of a resident [128 x I x H] table.
        if (c3_moe_route(x_norm, dims, w, ids.data(), ws.data()) != dims.top_k) {
            for (int h = 0; h < H; ++h) out[h] = 0.0f;  // c3_moe_block's broken-input contract
            return;
        }
        for (int h = 0; h < H; ++h) acc[static_cast<size_t>(h)] = 0.0f;
        // The routed experts, in selection order - the routed-sum lines of c3_moe_block, with
        // expert e's weights faulted in by id rather than addressed out of a table.
        const int block = block_of_idx[static_cast<size_t>(moe_idx)];
        for (int k = 0; k < dims.top_k; ++k) {
            const int e = ids[static_cast<size_t>(k)];
            cache_err_.clear();
            const ExpertNode* n =
                cache->ensure(block, e,
                              tensor_name(block, ".mixer.experts.") + std::to_string(e) +
                                  ".up_proj.weight",
                              tensor_name(block, ".mixer.experts.") + std::to_string(e) +
                                  ".down_proj.weight",
                              *src, cache_err_);
            if (!n) {
                load_err = "block " + std::to_string(block) + ", expert " + std::to_string(e) +
                           ": " + cache_err_;
                for (int h = 0; h < H; ++h) out[h] = 0.0f;
                return;
            }
            c3_moe_squ_relu_mlp(x_norm, n->up.data(), n->down.data(), H, I, obuf.data(),
                                hbuf.data());
            for (int h = 0; h < H; ++h)
                acc[static_cast<size_t>(h)] += ws[static_cast<size_t>(k)] * obuf[static_cast<size_t>(h)];
        }
        // The shared expert, added last (c3_moe_block's order).
        c3_moe_squ_relu_mlp(x_norm, l.shared_up.data(), l.shared_down.data(), H, S, obuf.data(),
                            hbuf.data());
        for (int h = 0; h < H; ++h)
            out[h] = acc[static_cast<size_t>(h)] + obuf[static_cast<size_t>(h)];
    }

private:
    std::string cache_err_;
};

// ---- the CPU engine -----------------------------------------------------------
//
// The loaded model plus the one step the protocol's C3StepFn needs.  The step is the parity
// check's run_prompt shape, one token at a time, with the request's slot picked round-robin
// and reset at the request's first call: a recurrent state must never leak across requests.

class CpuEngine {
public:
    CpuEngine(const C3Config& cfg, int n_slots, long long max_ctx, double expert_cache_mb)
        : cfg_(cfg),
          n_slots_(n_slots),
          max_ctx_(max_ctx),
          mamba_(cfg_.num_mamba, n_slots_),
          attn_(cfg_.num_attention),
          moe_(cfg_.num_moe),
          experts_(static_cast<size_t>(expert_cache_mb * 1024.0 * 1024.0)),
          slot_rings_(static_cast<size_t>(n_slots > 0 ? n_slots : 1)) {
        x_.assign(static_cast<size_t>(cfg_.hidden_size), 0.0f);
        logits_.assign(static_cast<size_t>(cfg_.vocab_size), 0.0f);
        ckpt_pools_.resize(slot_rings_.size());
        prob_.assign(static_cast<size_t>(cfg_.vocab_size), 0.0f);
    }

    bool loaded() const { return loaded_; }

    bool load(const std::string& model_dir, std::string& err) {
        if (!src_.open(model_dir, err)) {
            err = model_dir + ": " + err;
            return false;
        }
        if (!load_globals(err)) return false;
        if (!load_blocks(err)) return false;
        build_plan();
        loaded_ = true;
        return true;
    }

    // The dump mode's road: the .c3q pack as the weight source.  The caller owns the PackSource
    // and keeps it alive for the engine's whole run; the same load path runs over the pack
    // branch of the WeightSource (the trunk as stored, the routed experts dequantizing per
    // read).  The serve paths never take it: a pack serves on --backend cuda only.
    bool load_pack(const std::string& pack_path, PackSource& pack, std::string& err) {
        if (!src_.open_pack(pack, pack_path, err)) return false;
        if (!load_globals(err)) return false;
        if (!load_blocks(err)) return false;
        build_plan();
        loaded_ = true;
        return true;
    }

    // The dump mode's run (run_dump below): a fresh slot-0 state, the tokens fed one at a time
    // (teacher forced - the next input is always the token file's next token, never the model's
    // own pick), the row sink called after each token with the full logits row.  No prefix
    // cache, no checkpoint, no sampling: a second run of the same weights and the same token
    // file walks the same rows bitwise, which is what makes two dumps comparable.
    bool run_dump_tokens(const std::vector<int>& tokens,
                         const std::function<bool(const float*)>& row_sink, std::string& err) {
        if (!loaded_) {
            err = "model_not_loaded";
            return false;
        }
        cur_slot_ = 0;
        cur_pos_ = 0;
        for (MambaLayer& l : mamba_.layers) l.states.reset(0);
        if (!ensure_kv(static_cast<long long>(tokens.size()), err)) return false;
        for (const int token : tokens) {
            if (!run_token(token, err)) return false;
            if (!row_sink(logits_.data())) return false;  // the sink's error is its own message
        }
        return true;
    }

    // The protocol's decode step: the first call of a request (generated empty) prefills the
    // whole prompt and samples the first token; every later call feeds the last generated
    // token and samples the next one.
    bool step(const c3serve::C3GenRequest& req, const std::vector<int>& generated, int& next_id,
              std::string& err) {
        try {
            return step_impl(req, generated, next_id, err);
        } catch (const std::bad_alloc&) {
            err = "out of host memory";
            return false;
        }
    }

    // The routed-expert cache's counters, for the startup log after the first requests.
    uint64_t expert_bytes_loaded() const { return experts_.bytes_loaded(); }
    uint64_t expert_pairs_loaded() const { return experts_.pairs_loaded(); }

    // The host's prefill hooks (call once, before the session runs).  stop: polled between chunks
    // of kC3PrefillChunk prompt tokens - true aborts the read, the step answers kC3StoppedErr and
    // the request ends DONE 0 ... stopped.  progress: fired at the same chunk boundaries and once
    // when the prompt ends - the host prints the PP line and the [c3] log twin there.  An empty
    // stop never stops (the tests' default); an empty progress prints nothing.
    void set_prefill_hooks(std::function<bool()> stop,
                           std::function<void(size_t done, size_t total, double ms, double tok_s)> progress) {
        prefill_stop_ = std::move(stop);
        prefill_progress_ = std::move(progress);
    }

    // The serve's resume report (the family's RESUME line): called once per prefill from the step, at the
    // hit, before the chunk loop's first PP.  Empty (the default) on every non-serve path: no-op.
    void set_resume_hook(std::function<void(size_t)> report) { resume_report_ = std::move(report); }

private:
    bool step_impl(const c3serve::C3GenRequest& req, const std::vector<int>& generated, int& next_id,
                   std::string& err) {
        if (!loaded_) {
            err = "model_not_loaded";
            return false;
        }
        if (generated.empty()) {
            if (req.prompt.empty()) {  // the parser rejects an empty prompt; belt and braces
                err = "empty_prompt";
                return false;
            }
            // ---- a new request: the next slot round-robin; the slot's checkpoint, when the
            // ---- prompt strictly extends it, carries the shared prefix over ----
            cur_slot_ = requests_ % n_slots_;
            ++requests_;
            rng_ = gpu::c3_gpu_splitmix_seed(req.seed);
            // The KV the whole request can touch: the prompt plus the cap, bounded by ctx.
            // The cache grows on demand (FP32, twice the plan's BF16 KV rate); growing
            // preserves the old planes, so a hit keeps the checkpointed prefix.
            const long long need = static_cast<long long>(req.prompt.size()) + req.max_new + 1;
            if (!ensure_kv(std::min(need, max_ctx_), err)) return false;
            C3PrefixRing& ring = slot_rings_[static_cast<size_t>(cur_slot_)];
            size_t reuse = 0;
            size_t start = 0;
            size_t entry_idx = 0;
            if (c3_ring_hit(ring, req.prompt, reuse, &entry_idx)) {
                restore_slot_checkpoint_(ring.entries[entry_idx].tag, reuse);
                if (resume_report_) resume_report_(reuse);   // the family's RESUME line (the hit's reused prefix)
                start = reuse;
                std::fprintf(stderr, "[c3] prefix_cache: hit %zu/%zu tokens\n", reuse,
                             req.prompt.size());
            } else {
                size_t lcp = 0;
                for (const C3PrefixRingEntry& e : ring.entries)
                    if (e.ck.valid) lcp = std::max(lcp, c3_prefix_lcp(e.ck.tokens, req.prompt));
                cur_pos_ = 0;
                for (MambaLayer& l : mamba_.layers) l.states.reset(cur_slot_);
                std::fprintf(stderr, "[c3] prefix_cache: miss lcp=%zu/%zu tokens\n", lcp,
                             req.prompt.size());
            }
            // The KV-plane provenance rule (c3_prefix_cache.hpp): this request's prefill
            // rewrites the slot's planes, so only entries that are strict prefixes of the new
            // prompt stay sound; the hit entry is one of them.  Recycle what goes.
            std::vector<size_t> pruned;
            c3_ring_prune(ring, req.prompt, &pruned);
            for (const size_t tag : pruned)
                ckpt_pools_[static_cast<size_t>(cur_slot_)].free_pairs.push_back(tag);
            const size_t n_prompt = req.prompt.size();
            const auto pp_t0 = std::chrono::steady_clock::now();
            auto pp_fire = [&](size_t done) {
                if (!prefill_progress_) return;
                const double ms = std::chrono::duration<double, std::milli>(
                                      std::chrono::steady_clock::now() - pp_t0).count();
                const size_t computed = done > start ? done - start : 0;
                prefill_progress_(done, n_prompt, ms,
                                  ms > 0.0 ? static_cast<double>(computed) * 1000.0 / ms : 0.0);
            };
            size_t pp_done = start;
            for (size_t i = start; i < n_prompt; ++i) {
                if (prefill_stop_ && prefill_stop_()) {
                    err = c3serve::kC3StoppedErr;
                    return false;
                }
                if (!run_token(req.prompt[i], err)) return false;
                if ((i + 1) % c3serve::kC3PrefillChunk == 0) {
                    pp_fire(i + 1);
                    pp_done = i + 1;
                }
            }
            if (pp_done != n_prompt) pp_fire(n_prompt);
            save_slot_checkpoint_(req.prompt);
            next_id = sample(req);
            return true;
        }
        if (!run_token(generated.back(), err)) return false;
        next_id = sample(req);
        return true;
    }

    // One token through the trunk: the embedding row, the 52 blocks, the logits.  The moe
    // mixer's load_err (a failed expert read) fails the request with it.
    bool run_token(int token, std::string& err) {
        if (token < 0 || static_cast<long long>(token) >= static_cast<long long>(cfg_.vocab_size)) {
            err = "token_out_of_range";
            return false;
        }
        decode_embed_row(token, x_);
        mamba_.slot = cur_slot_;
        attn_.slot = cur_slot_;
        attn_.pos = cur_pos_;
        moe_.load_err.clear();
        c3_forward_step(plan_, w_, mixers_, x_.data(), logits_.data());
        ++cur_pos_;
        if (!moe_.load_err.empty()) {
            err = moe_.load_err;
            return false;
        }
        for (const float v : logits_)
            if (!std::isfinite(v)) {
                err = "non_finite_logits";
                return false;
            }
        return true;
    }

    void decode_embed_row(int token, std::vector<float>& out) {
        const size_t d = static_cast<size_t>(cfg_.hidden_size);
        const size_t off = static_cast<size_t>(token) * d;
        if (embed_elem_ == 2) {
            for (size_t i = 0; i < d; ++i)
                out[i] = c3_sf_le_bf16_to_f32(embed_bits_.data() + (off + i) * 2);
        } else {
            for (size_t i = 0; i < d; ++i)
                out[i] = c3_sf_le_f32(embed_bits_.data() + (off + i) * 4);
        }
    }

    // The KV cache: grown on demand, slot-indexed.  A realloc used to wipe the pool - safe only
    // because one request ran at a time and every request rewrote what it read - but a
    // prefix-cache hit reads the checkpointed prefix it did not write, so growing now carries
    // the old planes' overlapping token range over; the tail (never yet written) stays zero.
    bool ensure_kv(long long want, std::string& err) {
        if (want < 1) want = 1;
        if (want > max_ctx_) want = max_ctx_;
        if (attn_.kv.n_slots == n_slots_ && attn_.kv.capacity >= want) return true;
        C3KVCache grown;
        grown.alloc(n_slots_, static_cast<int>(want), C3KVDType::F32);
        if (grown.data.size() != grown.total_elems() * grown.elem_size()) {
            err = "out of host memory (the KV cache)";
            return false;
        }
        if (attn_.kv.n_slots == n_slots_ && attn_.kv.capacity > 0) {
            const int keep = std::min(attn_.kv.capacity, static_cast<int>(want));
            const size_t plane_bytes =
                static_cast<size_t>(keep) * C3AttnDims::kHeadDim * attn_.kv.elem_size();
            for (int s = 0; s < n_slots_; ++s)
                for (int l = 0; l < attn_.kv.n_layers; ++l)
                    for (int kv = 0; kv < 2; ++kv)
                        for (int h = 0; h < C3AttnDims::kNKVHeads; ++h)
                            std::memcpy(grown.data.data() +
                                            grown.plane_base(s, l, kv, h) * grown.elem_size(),
                                        attn_.kv.data.data() + attn_.kv.plane_base(s, l, kv, h) *
                                                                   attn_.kv.elem_size(),
                                        plane_bytes);
        }
        attn_.kv = std::move(grown);
        return true;
    }

    // ---- the per-slot prompt-prefix checkpoints (the multi-checkpoint ring) ----
    //
    // Up to kC3PrefixRingCapacity checkpoints per slot (c3_prefix_cache.hpp), saved after every
    // completed prefill (a prefill=1 warm-up included): each entry keeps the prompt's tokens, the
    // KV position and - in its own buffer pair of the slot's pool - the layers' conv/SSM floats
    // as they stood at the end of that prefill.  The pool grows lazily to the ring capacity
    // (about 47.6 MiB of host RAM per pair, the plan's MAMBA2_STATE_BYTES_PER_SLOT); evicted and
    // pruned entries hand their pair back via the free list for the slot's next save.  A save is
    // a copy: the slot keeps generating after it, and a later restore puts the boundary's states
    // back exactly.

    // A free buffer pair for the slot's next save: off the free list when one waits, else a
    // fresh pair - or, at pool capacity with nothing free, the ring's LRU entry's pair (the
    // ring is evicted here so the pool never exceeds kC3PrefixRingCapacity pairs).
    size_t take_ckpt_pair_() {
        const size_t slot = static_cast<size_t>(cur_slot_);
        CkptPool& pool = ckpt_pools_[slot];
        if (!pool.free_pairs.empty()) {
            const size_t pair = pool.free_pairs.back();
            pool.free_pairs.pop_back();
            return pair;
        }
        if (pool.conv.size() >= kC3PrefixRingCapacity) {
            size_t evicted = kC3PrefixRingNoTag;
            if (c3_ring_evict_lru(slot_rings_[slot], &evicted)) return evicted;
            // unreachable: a full pool with nothing free means the ring is full; fall through
            // and grow rather than hand out a pair no entry owns
        }
        pool.conv.emplace_back();
        pool.ssm.emplace_back();
        return pool.conv.size() - 1;
    }

    void save_slot_checkpoint_(const std::vector<int>& tokens) {
        const size_t slot = static_cast<size_t>(cur_slot_);
        const size_t pair = take_ckpt_pair_();
        const size_t nl = mamba_.layers.size();
        const size_t nc = static_cast<size_t>(C3Mamba2Dims::kConvStatePerSlot);
        const size_t ns = static_cast<size_t>(C3Mamba2Dims::kSsmStatePerSlot);
        std::vector<float>& conv = ckpt_pools_[slot].conv[pair];
        std::vector<float>& ssm = ckpt_pools_[slot].ssm[pair];
        conv.assign(nl * nc, 0.0f);
        ssm.assign(nl * ns, 0.0f);
        for (size_t li = 0; li < nl; ++li)
            c3_mamba2_layer_save(mamba_.layers[li].states, cur_slot_, conv.data() + li * nc,
                                 ssm.data() + li * ns);
        size_t evicted = kC3PrefixRingNoTag;
        c3_ring_save(slot_rings_[slot], tokens, cur_pos_, pair, &evicted);
        if (evicted != kC3PrefixRingNoTag) ckpt_pools_[slot].free_pairs.push_back(evicted);
    }

    void restore_slot_checkpoint_(size_t pair, size_t reuse) {
        const size_t slot = static_cast<size_t>(cur_slot_);
        const size_t nl = mamba_.layers.size();
        const size_t nc = static_cast<size_t>(C3Mamba2Dims::kConvStatePerSlot);
        const size_t ns = static_cast<size_t>(C3Mamba2Dims::kSsmStatePerSlot);
        const std::vector<float>& conv = ckpt_pools_[slot].conv[pair];
        const std::vector<float>& ssm = ckpt_pools_[slot].ssm[pair];
        for (size_t li = 0; li < nl; ++li)
            c3_mamba2_layer_restore(mamba_.layers[li].states, cur_slot_, conv.data() + li * nc,
                                    ssm.data() + li * ns);
        cur_pos_ = static_cast<int>(reuse);
    }

    // ---- loading ----

    bool want_shape(const C3TensorInfo& t, const std::string& name,
                    std::initializer_list<uint64_t> dims, std::string& err) const {
        bool ok = t.shape.size() == dims.size();
        {
            size_t i = 0;
            for (const uint64_t want : dims)
                ok = ok && i < t.shape.size() && t.shape[i++] == want;
        }
        if (!ok && t.shape.size() == 1) {
            // The pack container stores exact (non-matrix) tensors flat, rows = the element
            // count: any layout with the same element count is the same bytes in the same
            // order (PackSource::shape_ok's contract, the --pack serve's rule).  The
            // checkpoint's [6144, 1, 4] conv1d weight is the pack's flat [24576].
            uint64_t numel = 1;
            for (const uint64_t want : dims) numel *= want;
            ok = t.shape[0] == numel;
        }
        if (ok) return true;
        std::string got, want_s;
        for (const uint64_t g : t.shape) got += (got.empty() ? "" : " x ") + std::to_string(g);
        for (const uint64_t w : dims) want_s += (want_s.empty() ? "" : " x ") + std::to_string(w);
        err = "'" + name + "' has shape [" + got + "]; the run needs [" + want_s + "]";
        return false;
    }

    bool want_fp(const C3TensorInfo& t, const std::string& name, std::string& err) const {
        if (t.dtype == loader::C3SfDType::BF16 || t.dtype == loader::C3SfDType::F32) return true;
        // The pack road's Q8G32 view (the fabricated info names the dtype; the checkpoint road
        // can never produce this name): the f32 reader dequantizes it at load.  The verbatim
        // bytes road never takes a Q8G32 tensor through here unwrapped - load_globals routes
        // a Q8G32 table to the FP32 road below.
        if (t.dtype == loader::C3SfDType::UNKNOWN && t.dtype_name == "Q8G32") return true;
        err = "'" + name + "' is " + t.dtype_name + "; the reader decodes BF16 and F32 only";
        return false;
    }

    const C3TensorInfo* require_info(const std::string& name, std::string& err) const {
        std::string e;
        const C3TensorInfo* t = src_.info(name, e);
        if (!t) {
            err = e.empty() ? "the checkpoint has no tensor '" + name + "'" : e;
            return nullptr;
        }
        return t;
    }

    bool load_f32(const std::string& name, std::initializer_list<uint64_t> dims,
                  std::vector<float>& out, std::string& err) {
        const C3TensorInfo* t = require_info(name, err);
        if (!t) return false;
        if (!want_shape(*t, name, dims, err)) return false;
        if (!want_fp(*t, name, err)) return false;
        if (!src_.f32(name, out, err)) return false;
        return true;
    }

    bool load_globals(std::string& err) {
        // The embedding table stays as bits (704 MB BF16); one row decodes per token.  A Q8G32
        // table (the v2 pack) instead dequantizes to FP32 at load - the bits road would read
        // packed bytes as if they were BF16 - and rides the F32-table form (embed_elem_ 4)
        // the checkpoint road already has.
        {
            const std::string name = "backbone.embeddings.weight";
            const C3TensorInfo* t = require_info(name, err);
            if (!t) return false;
            if (!want_shape(*t, name,
                            {static_cast<uint64_t>(cfg_.vocab_size),
                             static_cast<uint64_t>(cfg_.hidden_size)},
                            err))
                return false;
            if (!want_fp(*t, name, err)) return false;
            if (t->dtype == loader::C3SfDType::UNKNOWN && t->dtype_name == "Q8G32") {
                std::vector<float> table;
                if (!src_.f32(name, table, err)) return false;
                embed_bits_.assign(reinterpret_cast<const uint8_t*>(table.data()),
                                   reinterpret_cast<const uint8_t*>(table.data()) +
                                       table.size() * sizeof(float));
                embed_elem_ = 4;
            } else {
                embed_elem_ = t->dtype == loader::C3SfDType::BF16 ? 2 : 4;
                if (!src_.bytes(name, embed_bits_, err)) return false;
            }
        }
        if (!load_f32("backbone.norm_f.weight", {static_cast<uint64_t>(cfg_.hidden_size)}, norm_f_,
                      err))
            return false;
        block_norms_.assign(static_cast<size_t>(cfg_.num_blocks()) *
                                static_cast<size_t>(cfg_.hidden_size),
                            0.0f);
        for (int b = 0; b < cfg_.num_blocks(); ++b) {
            std::vector<float> v;
            if (!load_f32(tensor_name(b, ".norm.weight"),
                          {static_cast<uint64_t>(cfg_.hidden_size)}, v, err))
                return false;
            std::copy(v.begin(), v.end(),
                      block_norms_.begin() + static_cast<std::ptrdiff_t>(
                                                 static_cast<size_t>(b) *
                                                 static_cast<size_t>(cfg_.hidden_size)));
        }
        // The real lm_head: serve runs the real tail on every step (the parity check loads it
        // only for a full-trunk comparison; the engine has no truncated-trunk mode).
        return load_f32("lm_head.weight",
                        {static_cast<uint64_t>(cfg_.vocab_size),
                         static_cast<uint64_t>(cfg_.hidden_size)},
                        lm_head_, err);
    }

    bool load_blocks(std::string& err) {
        const uint64_t dd = static_cast<uint64_t>(cfg_.hidden_size);
        const uint64_t qd = static_cast<uint64_t>(cfg_.attn_q_dim());
        const uint64_t kvd = static_cast<uint64_t>(cfg_.attn_kv_dim());
        for (int b = 0; b < cfg_.num_blocks(); ++b) {
            const BlockSpec& blk = cfg_.blocks[static_cast<size_t>(b)];
            switch (blk.kind) {
            case BlockKind::MAMBA2: {
                MambaLayer& l = mamba_.layers[static_cast<size_t>(blk.mamba_idx)];
                if (!load_f32(tensor_name(b, ".mixer.in_proj.weight"),
                              {static_cast<uint64_t>(cfg_.mamba_in_proj_rows()), dd}, l.in_proj, err))
                    return false;
                if (!load_f32(tensor_name(b, ".mixer.out_proj.weight"), {dd, static_cast<uint64_t>(cfg_.mamba_d_inner())},
                              l.out_proj, err))
                    return false;
                if (!load_f32(tensor_name(b, ".mixer.conv1d.weight"),
                              {static_cast<uint64_t>(cfg_.mamba_conv_dim()), 1,
                               static_cast<uint64_t>(cfg_.mamba_d_conv)},
                              l.conv_weight, err))
                    return false;
                if (!load_f32(tensor_name(b, ".mixer.conv1d.bias"),
                              {static_cast<uint64_t>(cfg_.mamba_conv_dim())}, l.conv_bias, err))
                    return false;
                // One A per SSM head: A = -exp(A_log), [64].  A [64, 128] A_log would be a
                // different Mamba-2 formulation than the reference implements; the shape check
                // says so plainly instead of mis-reading it.
                if (!load_f32(tensor_name(b, ".mixer.A_log"), {static_cast<uint64_t>(cfg_.mamba_n_heads)},
                              l.a_log, err))
                    return false;
                if (!load_f32(tensor_name(b, ".mixer.dt_bias"), {static_cast<uint64_t>(cfg_.mamba_n_heads)},
                              l.dt_bias, err))
                    return false;
                if (!load_f32(tensor_name(b, ".mixer.D"), {static_cast<uint64_t>(cfg_.mamba_n_heads)},
                              l.d_skip, err))
                    return false;
                if (!load_f32(tensor_name(b, ".mixer.norm.weight"),
                              {static_cast<uint64_t>(cfg_.mamba_d_inner())}, l.norm, err))
                    return false;
                break;
            }
            case BlockKind::ATTENTION: {
                C3AttnWeights w;
                if (!load_f32(tensor_name(b, ".mixer.q_proj.weight"), {qd, dd}, w.wq, err)) return false;
                if (!load_f32(tensor_name(b, ".mixer.k_proj.weight"), {kvd, dd}, w.wk, err)) return false;
                if (!load_f32(tensor_name(b, ".mixer.v_proj.weight"), {kvd, dd}, w.wv, err)) return false;
                if (!load_f32(tensor_name(b, ".mixer.o_proj.weight"), {dd, qd}, w.wo, err)) return false;
                attn_.layers[static_cast<size_t>(blk.attn_idx)] = std::move(w);
                break;
            }
            case BlockKind::MOE: {
                MoeLayerStatic& l = moe_.layers[static_cast<size_t>(blk.moe_idx)];
                if (!load_f32(tensor_name(b, ".mixer.gate.weight"),
                              {static_cast<uint64_t>(cfg_.n_experts), dd}, l.gate, err))
                    return false;
                if (!load_f32(tensor_name(b, ".mixer.gate.e_score_correction_bias"),
                              {static_cast<uint64_t>(cfg_.n_experts)}, l.bias, err))
                    return false;
                if (!load_f32(tensor_name(b, ".mixer.shared_experts.up_proj.weight"),
                              {static_cast<uint64_t>(cfg_.shared_expert_intermediate), dd},
                              l.shared_up, err))
                    return false;
                if (!load_f32(tensor_name(b, ".mixer.shared_experts.down_proj.weight"),
                              {dd, static_cast<uint64_t>(cfg_.shared_expert_intermediate)},
                              l.shared_down, err))
                    return false;
                break;
            }
            }
        }
        // The moe mixer's pool-index -> block-number map is what its HF tensor names need.
        for (int b = 0; b < cfg_.num_blocks(); ++b) {
            const BlockSpec& blk = cfg_.blocks[static_cast<size_t>(b)];
            if (blk.kind == BlockKind::MOE)
                moe_.block_of_idx[static_cast<size_t>(blk.moe_idx)] = b;
        }
        // Every routed expert's name and shape validates up front (header entries only, no
        // tensor reads): a wrong checkpoint fails here, before the first request.
        for (int b = 0; b < cfg_.num_blocks(); ++b) {
            const BlockSpec& blk = cfg_.blocks[static_cast<size_t>(b)];
            if (blk.kind != BlockKind::MOE) continue;
            for (int e = 0; e < cfg_.n_experts; ++e) {
                const std::string ex = tensor_name(b, ".mixer.experts.") + std::to_string(e);
                const C3TensorInfo* up = require_info(ex + ".up_proj.weight", err);
                if (!up) return false;
                if (!want_shape(*up, ex + ".up_proj.weight",
                                {static_cast<uint64_t>(cfg_.moe_intermediate), dd}, err))
                    return false;
                const C3TensorInfo* down = require_info(ex + ".down_proj.weight", err);
                if (!down) return false;
                if (!want_shape(*down, ex + ".down_proj.weight",
                                {dd, static_cast<uint64_t>(cfg_.moe_intermediate)}, err))
                    return false;
            }
        }
        return true;
    }

    void build_plan() {
        // The real vocab: serve runs the real tail on every step.
        plan_ = runtime::c3_forward_plan_from_config(cfg_);
        w_.block_norms = block_norms_.data();
        w_.final_norm = norm_f_.data();
        w_.lm_head = lm_head_.data();
        mixers_.mamba = &mamba_;
        mixers_.attn = &attn_;
        mixers_.moe = &moe_;
        moe_.cache = &experts_;
        moe_.src = &src_;
    }

    // ---- sampling ----

    // One sample from the step's logits row: the shared host sampler (gpu/c3_gpu_sampling.hpp)
    // is the CPU engine's sampler too, so both backends' temperature / top_k / top_p / seed
    // mean the same thing.  The scratch and the seed stream are this engine's own.
    int sample(const c3serve::C3GenRequest& req) {
        const gpu::C3SampleParams p{req.temperature, req.top_p, req.top_k};
        return gpu::c3_gpu_sample_token(logits_.data(), cfg_.vocab_size, p, rng_, prob_, order_);
    }

    // ---- state ----

    C3Config cfg_;
    int n_slots_ = 1;
    long long max_ctx_ = kDefaultCtx;

    WeightSource src_;
    uint64_t embed_elem_ = 2;  // bytes per element: 2 = BF16 bits, 4 = F32
    std::vector<uint8_t> embed_bits_;
    std::vector<float> norm_f_;
    std::vector<float> block_norms_;
    std::vector<float> lm_head_;

    ServeMamba mamba_;
    ServeAttn attn_;
    ServeMoe moe_;
    ExpertCache experts_;

    runtime::C3ForwardPlan plan_;
    runtime::C3ForwardWeights w_{};
    runtime::C3Mixers mixers_{};

    // the request in flight
    int cur_slot_ = 0;
    int cur_pos_ = 0;
    int requests_ = 0;
    uint64_t rng_ = 0;

    // the prefill's host hooks (set_prefill_hooks)
    std::function<bool()> prefill_stop_;
    std::function<void(size_t, size_t, double, double)> prefill_progress_;
    std::function<void(size_t)> resume_report_;   // the serve's RESUME line (set_resume_hook; empty: silent)
    std::vector<float> x_;
    std::vector<float> logits_;
    std::vector<float> prob_;   // the sampling workspace (one per step, reused)
    std::vector<int> order_;    // the top-k/top-p sort workspace (lazily sized)

    // the per-slot prompt-prefix checkpoints (c3_prefix_cache.hpp): the ring's tokens +
    // kv_pos bookkeeping per slot, and the Mamba-2 floats in each slot's buffer-pair pool
    // (up to kC3PrefixRingCapacity pairs, ~47.6 MiB of host RAM per pair, allocated on the
    // first saves; evicted/pruned pairs wait in free_pairs for the slot's next save)
    struct CkptPool {
        std::vector<std::vector<float>> conv;  // [pair][layer * kConvStatePerSlot]
        std::vector<std::vector<float>> ssm;   // [pair][layer * kSsmStatePerSlot]
        std::vector<size_t> free_pairs;        // pair indexes free for the next save
    };
    std::vector<C3PrefixRing> slot_rings_;  // [slot]
    std::vector<CkptPool> ckpt_pools_;      // [slot]
    bool loaded_ = false;
};

#if C3_MAIN_WITH_CUDA && !defined(STRATA_CASCADE3_HAS_GPU_ENGINE)

// ---- the GPU probe ------------------------------------------------------------
//
// One launch per kernel family on zero data, the output copied back and checked: the honest
// form of "linked" - the binary's kernels really run on the card the binary finds.  Nothing
// here reads the model and nothing claims a GPU engine; the next line the binary prints says
// the full GPU path is still being wired.  A build with the GPU execution engine linked
// (STRATA_CASCADE3_HAS_GPU_ENGINE, the gpu/ directory) replaces this whole section with the
// serving path further down: --backend cuda runs the engine, and the probe's reason to exist
// - proving the kernels launch - is the engine's warmup decode.

struct GpuProbe {
    int devices = -1;
    std::string mamba;  // empty = that family's launch checked out
    std::string attn;
    std::string moe;
    bool all_ok() const { return mamba.empty() && attn.empty() && moe.empty(); }
    bool any_attempted() const { return devices > 0; }
};

std::string c3_probe_alloc(cudaStream_t stream, float** dst, size_t n) {
    const cudaError_t rc = cudaMalloc(dst, n * sizeof(float));
    if (rc != cudaSuccess) return std::string("device alloc: ") + cudaGetErrorString(rc);
    if (cudaMemsetAsync(*dst, 0, n * sizeof(float), stream) != cudaSuccess)
        return std::string("zero fill: ") + cudaGetErrorString(cudaGetLastError());
    return {};
}

std::string c3_probe_check_zeros(cudaStream_t stream, const float* dev, size_t n,
                                 const char* what) {
    std::vector<float> host(n, 1.0f);  // 1.0 so a silent no-copy shows up
    const cudaError_t rc =
        cudaMemcpyAsync(host.data(), dev, n * sizeof(float), cudaMemcpyDeviceToHost, stream);
    if (rc != cudaSuccess) return std::string("copy back (") + what + "): " + cudaGetErrorString(rc);
    if (cudaStreamSynchronize(stream) != cudaSuccess)
        return std::string("sync (") + what + "): " + cudaGetErrorString(cudaGetLastError());
    for (size_t i = 0; i < n; ++i)
        if (host[i] != 0.0f) {
            return std::string(what) + ": nonzero output at " + std::to_string(i);
        }
    return {};
}

std::string c3_probe_mamba(cudaStream_t stream) {
    // The real geometry, zero weights: zero in, zero out, five kernels launched.
    constexpr int D_MODEL = 2688;
    constexpr size_t IN_PROJ = 10304 * D_MODEL, OUT_PROJ = D_MODEL * 4096, CONV_W = 6144 * 4,
                     CONV_B = 6144, SMALL = 64, NORM = 4096, D_IN = D_MODEL;
    float *in_proj = nullptr, *out_proj = nullptr, *conv_weight = nullptr, *conv_bias = nullptr,
          *a_log = nullptr, *dt_bias = nullptr, *d_skip = nullptr, *norm = nullptr,
          *conv_state = nullptr, *ssm_state = nullptr, *scratch = nullptr, *in = nullptr,
          *out = nullptr;
    std::string err = c3_probe_alloc(stream, &in_proj, IN_PROJ);
    if (err.empty()) err = c3_probe_alloc(stream, &out_proj, OUT_PROJ);
    if (err.empty()) err = c3_probe_alloc(stream, &conv_weight, CONV_W);
    if (err.empty()) err = c3_probe_alloc(stream, &conv_bias, CONV_B);
    if (err.empty()) err = c3_probe_alloc(stream, &a_log, SMALL);
    if (err.empty()) err = c3_probe_alloc(stream, &dt_bias, SMALL);
    if (err.empty()) err = c3_probe_alloc(stream, &d_skip, SMALL);
    if (err.empty()) err = c3_probe_alloc(stream, &norm, NORM);
    if (err.empty()) err = c3_probe_alloc(stream, &conv_state, C3Mamba2Dims::kConvStatePerSlot);
    if (err.empty()) err = c3_probe_alloc(stream, &ssm_state, C3Mamba2Dims::kSsmStatePerSlot);
    if (err.empty()) err = c3_probe_alloc(stream, &scratch, kC3Mamba2DeviceScratchFloats);
    if (err.empty()) err = c3_probe_alloc(stream, &in, D_IN);
    if (err.empty()) err = c3_probe_alloc(stream, &out, D_MODEL);
    if (err.empty()) {
        const C3Mamba2DeviceWeights dw{in_proj, conv_weight, conv_bias, a_log, dt_bias, d_skip,
                                       norm, out_proj};
        const cudaError_t rc =
            c3_mamba2_decode_device(dw, D_MODEL, in, out, conv_state, ssm_state, scratch, stream);
        if (rc != cudaSuccess)
            err = std::string("decode launch: ") + cudaGetErrorString(rc);
        else if (cudaStreamSynchronize(stream) != cudaSuccess)
            err = std::string("sync: ") + cudaGetErrorString(cudaGetLastError());
        else
            err = c3_probe_check_zeros(stream, out, D_MODEL, "mamba2");
    }
    cudaFree(in_proj);
    cudaFree(out_proj);
    cudaFree(conv_weight);
    cudaFree(conv_bias);
    cudaFree(a_log);
    cudaFree(dt_bias);
    cudaFree(d_skip);
    cudaFree(norm);
    cudaFree(conv_state);
    cudaFree(ssm_state);
    cudaFree(scratch);
    cudaFree(in);
    cudaFree(out);
    return err;
}

std::string c3_probe_attn(cudaStream_t stream) {
    // One decode launch on a zero cache (capacity 4, slot 0, layer 0): q = 0, V = 0 -> out = 0.
    constexpr int CAP = 4;
    constexpr size_t CACHE =
        static_cast<size_t>(C3AttnDims::kNLayers) * 2 * C3AttnDims::kNKVHeads * CAP *
        C3AttnDims::kHeadDim;  // one slot's F32 cache
    constexpr size_t Q = C3AttnDims::kQDim;
    float *cache = nullptr, *q = nullptr, *out = nullptr;
    std::string err = c3_probe_alloc(stream, &cache, CACHE);
    if (err.empty()) err = c3_probe_alloc(stream, &q, Q);
    if (err.empty()) err = c3_probe_alloc(stream, &out, Q);
    if (err.empty()) {
        C3AttnDecodeArgs a;
        a.cache = cache;
        a.dtype = C3KVDType::F32;
        a.q = q;
        a.out = out;
        a.slot = 0;
        a.layer = 0;
        a.cache_pos = 1;
        a.capacity = CAP;
        const cudaError_t rc = c3_attn_decode_launch(a, stream);
        if (rc != cudaSuccess)
            err = std::string("decode launch: ") + cudaGetErrorString(rc);
        else
            err = c3_probe_check_zeros(stream, out, Q, "attn");
    }
    cudaFree(cache);
    cudaFree(q);
    cudaFree(out);
    return err;
}

std::string c3_probe_moe(cudaStream_t stream) {
    // The expert MLP's projection primitive: one GEMV on a zero [k x m] matrix.
    constexpr int K = 64, M = 64;
    float *w = nullptr, *x = nullptr, *out = nullptr;
    std::string err = c3_probe_alloc(stream, &w, static_cast<size_t>(K) * M);
    if (err.empty()) err = c3_probe_alloc(stream, &x, K);
    if (err.empty()) err = c3_probe_alloc(stream, &out, M);
    if (err.empty()) {
        const cudaError_t rc = c3_moe_cuda_gemv(w, x, out, K, M, stream);
        if (rc != cudaSuccess)
            err = std::string("gemv launch: ") + cudaGetErrorString(rc);
        else
            err = c3_probe_check_zeros(stream, out, M, "moe");
    }
    cudaFree(w);
    cudaFree(x);
    cudaFree(out);
    return err;
}

GpuProbe probe_gpu() {
    GpuProbe p;
    const cudaError_t rc = cudaGetDeviceCount(&p.devices);
    if (rc != cudaSuccess) {
        const std::string e = cudaGetErrorString(rc);
        p.mamba = p.attn = p.moe = "no CUDA device count: " + e;
        return p;
    }
    if (p.devices < 1) {
        p.mamba = p.attn = p.moe = "no CUDA device visible";
        return p;
    }
    cudaStream_t stream = nullptr;
    if (cudaStreamCreate(&stream) != cudaSuccess) {
        const std::string e = cudaGetErrorString(cudaGetLastError());
        p.mamba = p.attn = p.moe = "stream create: " + e;
        return p;
    }
    p.mamba = c3_probe_mamba(stream);
    p.attn = c3_probe_attn(stream);
    p.moe = c3_probe_moe(stream);
    cudaStreamDestroy(stream);  // best effort; the probe's result is already set
    return p;
}

// The gpu= INFO field and the startup lines the cuda backend prints.  The compute backend
// stays cpu in this version; the honest reporting lives in these lines.
std::string backend_diagnostics() {
    const GpuProbe p = probe_gpu();
    if (!p.any_attempted()) {  // no device to launch on: one line, the probe's shared reason
        log_line("gpu: kernels linked (mamba2, attn, moe); probe: " + p.mamba);
    } else {
        std::string summary;
        summary += p.mamba.empty() ? "mamba2 decode OK" : "mamba2 FAILED (" + p.mamba + ")";
        summary += ", ";
        summary += p.attn.empty() ? "attn decode OK" : "attn FAILED (" + p.attn + ")";
        summary += ", ";
        summary += p.moe.empty() ? "moe gemv OK" : "moe FAILED (" + p.moe + ")";
        log_line("gpu: kernels linked (mamba2, attn, moe); probe: " + summary);
    }
    if (p.all_ok())
        log_line("gpu: the full GPU path is still being wired (BF16/quant trunk matmuls, the "
                 "embedding row decode, the lm_head GEMV, the card-side expert cache); serving "
                 "on the CPU references");
    return p.all_ok() ? "kernels-only" : "none";
}

#endif  // C3_MAIN_WITH_CUDA && !STRATA_CASCADE3_HAS_GPU_ENGINE (the probe-only CUDA backend)

#if C3_MAIN_WITH_METAL
// ---- the Metal kernel probe (--backend metal) ---------------------------------
//
// The gpu= INFO field and the startup lines the metal backend prints when it has no pack to
// serve: the compute backend stays cpu (the Metal engine reads a .c3q pack, the CPU references
// a --model-dir checkpoint).  The probe takes the device, compiles the kernel library, builds every pipeline and runs one
// kernel (the RMSNorm, at the model's width) against its CPU reference - enough to say the
// kernels are alive on this machine; c3_metal_parity_test is the real check.
std::string metal_backend_diagnostics() {
    namespace mt = strata::cascade3::metal;
    mt::C3MetalContext ctx;
    mt::C3MetalKernels kernels;
    std::string err;
    if (!ctx.init(err) || !ctx.compile_default(err) || !mt::c3_metal_load_kernels(ctx, kernels, err)) {
        log_line("gpu: metal kernels unavailable (" + err + "); serving on the CPU references");
        return "none";
    }
    const int n = C3MoeDims::kHidden;
    const float eps = 1e-5f;
    mt::C3MetalBuffer x = ctx.alloc(static_cast<size_t>(n) * sizeof(float));
    mt::C3MetalBuffer w = ctx.alloc(static_cast<size_t>(n) * sizeof(float));
    mt::C3MetalBuffer out = ctx.alloc(static_cast<size_t>(n) * sizeof(float));
    if (!x || !w || !out) {
        log_line("gpu: metal kernels linked, but the probe's buffers could not be allocated; "
                 "serving on the CPU references");
        return "none";
    }
    for (int i = 0; i < n; ++i) {
        x.as<float>()[i] = std::sin(0.37f * static_cast<float>(i));
        w.as<float>()[i] = 1.0f + 0.25f * std::cos(0.11f * static_cast<float>(i));
    }
    std::vector<float> ref(static_cast<size_t>(n));
    strata::cascade3::runtime::c3_rmsnorm(x.as<float>(), w.as<float>(), n, eps, ref.data());
    if (!ctx.run(mt::c3_metal_rmsnorm(kernels, x, w, out, n, eps), err)) {
        log_line("gpu: metal kernels linked on " + ctx.device_name() + ", probe FAILED (" + err +
                 "); serving on the CPU references");
        return "none";
    }
    bool agrees = true;
    for (int i = 0; i < n; ++i) {
        const float d = std::fabs(out.as<float>()[i] - ref[static_cast<size_t>(i)]);
        if (!(d < 1e-4f)) agrees = false;  // a NaN fails here too
    }
    if (!agrees) {
        log_line("gpu: metal kernels linked on " + ctx.device_name() +
                 ", probe FAILED (rmsnorm disagrees with the CPU reference); serving on the CPU references");
        return "none";
    }
    log_line("gpu: metal kernels compiled on " + ctx.device_name() +
             "; probe: rmsnorm OK");
    log_line("gpu: no --pack: the Metal decode engine serves a .c3q pack; serving on the CPU references");
    return "metal-kernels-only";
}
#endif  // C3_MAIN_WITH_METAL

// The serve loop with a STOP reader ------------------------------------------------
//
// C3ServeSession::run() is single-threaded - it reads stdin itself - so a STOP written while a GEN runs would sit
// in the pipe until the request ends.  The shipped engine's shape is the family's (nc_main.cpp run_serve): one
// reader thread owns stdin; a STOP calls session.request_stop() the moment it arrives (the running request's
// prefill loop polls that flag between its 64-token chunks, and the session checks it between decode steps);
// every other line is queued for the main loop, which drives session.handle_line() - the header's documented
// threaded-host mode.  A QUIT/EXIT cancels the running request first (the STOP the reader sets), then ends the
// session from the queue; an EOF ends it after the running request, as run()'s own getline would.  Returns what
// run() returns: 0 on QUIT, EXIT or EOF; a bad line only errors.
//
// Both serve paths use it (the CPU references and the GPU engine), so it sits outside the GPU block below.
int run_session_with_stop_reader(c3serve::C3ServeSession& session) {
    session.print_banner();

    struct Queue {
        std::mutex mu;
        std::condition_variable cv;
        std::deque<std::string> cmds;
        bool eof = false;
    } q;

    std::thread reader([&q, &session]() {
        std::string ln;
        while (std::getline(std::cin, ln)) {
            while (!ln.empty() && (ln.back() == '\r' || ln.back() == '\n')) ln.pop_back();
            if (ln.empty()) continue;
            if (ln == "STOP") {                      // never queued: it must reach the running request now
                session.request_stop();
                continue;
            }
            if (ln == "QUIT" || ln == "EXIT") {      // cancel the running request, then end the session
                session.request_stop();
                {
                    std::lock_guard<std::mutex> lk(q.mu);
                    q.cmds.push_back(std::move(ln));
                }
                q.cv.notify_one();
                break;
            }
            {
                std::lock_guard<std::mutex> lk(q.mu);
                q.cmds.push_back(std::move(ln));
            }
            q.cv.notify_one();
        }
        {
            std::lock_guard<std::mutex> lk(q.mu);
            q.eof = true;
        }
        q.cv.notify_all();
    });

    for (;;) {
        std::string line;
        {
            std::unique_lock<std::mutex> lk(q.mu);
            q.cv.wait(lk, [&]() { return !q.cmds.empty() || q.eof; });
            if (q.cmds.empty()) {                    // EOF: the clean end (handle_eof is run()'s own exit)
                session.handle_eof();
                break;
            }
            line = std::move(q.cmds.front());
            q.cmds.pop_front();
        }
        if (!session.handle_line(line)) break;       // QUIT/EXIT: run()'s 0
    }
    reader.join();
    return 0;
}

#if defined(STRATA_CASCADE3_HAS_GPU_ENGINE)

// ---- the GPU engine (backend=cuda) --------------------------------------------
//
// The CUDA-side execution engine (gpu/c3_gpu_engine.{hpp,cu}, linked as libc3_gpu_engine.a)
// runs the whole 52-block trunk on the card: one decode_step is one token through the
// pre-norm -> mixer -> residual-add chain - cuBLAS GEMVs in BF16 with FP32 accumulate, the
// sibling Mamba-2 / attention / MoE kernels, the final norm and the lm_head GEMV, closed by
// the greedy argmax, (a sampled request) the on-card sampled decode's 4-byte readback, or
// the full logits row staged back to pinned host memory - all on the one stream this side
// hands it.  The bridge (c3_gpu_bridge.{hpp,cu}) is
// the C++-linkable facade: this file is compiled by the C++ compiler and the engine class
// only exists under nvcc.
//
// What loads where (the plan's split, measured at load, not restated from the plan line):
//   - the trunk (the embedding table and the untied lm_head, the Mamba-2 and attention
//     matrices, the shared experts, the router and the norms) as the checkpoint's BF16 bytes
//     straight to device memory; the vectors the sibling kernels read (the conv weight and
//     bias, A_log, dt_bias, D, the Mamba norm and the router's selection bias) decode to
//     FP32 first, where C3GpuTrunkDeviceWeights expects them.  Every tensor's header
//     validates before the first byte moves, exactly the CPU path's checks;
//   - all 2944 routed experts as BF16 bytes into the engine's pinned host RAM store
//     (cudaHostAlloc, about 54.7 GiB for this arch); the VRAM slot pool over it is the LRU
//     read cache, and a miss streams one expert up on the serve stream.  The engine's
//     contract is the whole set pinned - the store is sized to every expert at init, so the
//     load reads all of it before the first decode (the plan line's 64 GiB host budget);
//   - the KV planes (BF16) and the Mamba-2 states (FP32) are the engine's own allocations,
//     sized by init, never grown.
//
// The --pack serve is the same shape with c3_quantize's .c3q container as the weight source
// (PackSource below): the routed experts are Q4G32, pin as stored (about 15.4 GiB), and run
// the Q4G32 warp-per-row GEMV on the card (the engine's expert_dtype); the trunk tensors
// upload in the engine's forms - BF16 as stored, FP32 as stored or rounded to BF16, a
// Q4G32-stored trunk dequantized on the host at load (the card's trunk path never changes).
//
// The resident slot count (the plan's resident_experts) is computed, not guessed: the card's
// free VRAM after the trunk is up, minus the KV the config sizes, the per-slot states, a
// scratch and cuBLAS workspace allowance and the reserve (--vram-reserve-mib when given,
// else the plan's 512 MiB), divided by one expert's bytes - and --vram-experts-mb caps that count when given.  0 lands as a startup
// error through the warmup (every routed-expert step would fail) with the reason in the line.
//
// Sampling: greedy (temperature <= 0) keeps the on-card argmax path; a GEN with temperature > 0
// samples on the card (decode_step_sample_gpu: three small kernels over the lm_head row, a
// 4-byte readback, the host's one draw per step) and falls back to the exact host sampler
// (gpu/c3_gpu_sampling.hpp) with the same draw for the rows the card cannot answer - the same
// sampler the CPU engine uses.  Everything else about a request (the prefill, the slot round-robin and
// reset, the length cap, EOS, STOP) is the same shape the CPU engine serves; the session's
// own length cap keeps every write inside the KV planes it sized.

constexpr int kGpuFallBack = -1;  // run_serve_gpu's "serve on the CPU references" return
constexpr uint64_t kGpuVramReserveBytes = static_cast<uint64_t>(512) << 20;  // the pool's default reserve (--vram-reserve-mib overrides it)
// The pool sizing's scratch estimate (c3plan::c3_serve_scratch_bytes of the served chunk):
// the chunked prefill's row scratch (165.4 MiB at the 512 default, 330.9 at 1024 - the
// engine allocates chunk x kC3PrefillChunkScratchPerToken at init) plus the decode step
// scratch, the cuBLAS workspace and the margin.  The 512 sum is the historical
// kGpuScratchBytes (240 MiB); 1024 adds exactly the extra half-chunk (the static_asserts
// in gpu/c3_gpu_engine.hpp pin both sums).
constexpr size_t kGpuStageBytes = static_cast<size_t>(16) << 20;  // the pinned H2D stage

// The serve prefill's interior-checkpoint grid, in prompt tokens (the CUDA serve's shape of the
// Metal serve's kC3MetalCheckpointGrid, which this file may not include).  A chunk is clipped so
// it ends on a grid point, and the LAST grid point below the prompt's end is saved as the slot's
// one interior checkpoint: the retry or re-asked prompt that shares the prompt's beginning but
// not its tail can never pass the strict-extension hit rule against the end-of-prompt
// checkpoint, and the grid boundary is the longest reuse the rule allows.
constexpr size_t kC3CheckpointGrid = 1024;

// The plan line's one unit is GiB; the pool and the per-expert numbers read better in MiB.
std::string mib(uint64_t bytes) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.2f MiB", (double)bytes / (1024.0 * 1024.0));
    return std::string(buf);
}

// The pinned staging buffer every host->device tensor copy chunks through.  Every
// cudaMemcpyAsync names the serve stream, and each chunk synchronizes before the next
// chunk's host memcpy reuses the stage (the copies are in flight between the calls).
struct GpuUploader {
    uint8_t* stage = nullptr;
    size_t stage_bytes = 0;
    cudaStream_t stream = nullptr;

    GpuUploader() = default;
    GpuUploader(const GpuUploader&) = delete;
    GpuUploader& operator=(const GpuUploader&) = delete;
    ~GpuUploader() { destroy(); }

    bool init(size_t bytes, cudaStream_t s, std::string& err) {
        stage_bytes = bytes;
        stream = s;
        if (cudaHostAlloc((void**)&stage, bytes, cudaHostAllocDefault) != cudaSuccess) {
            err = "pinning the " + std::to_string(bytes) + "-byte upload stage failed: " +
                  cudaGetErrorString(cudaGetLastError());
            stage = nullptr;
            return false;
        }
        return true;
    }

    void destroy() {
        if (stage != nullptr) cudaFreeHost(stage);
        stage = nullptr;
    }

    cudaError_t h2d(void* dev, const void* host, size_t bytes) const {
        const uint8_t* src = static_cast<const uint8_t*>(host);
        uint8_t* dst = static_cast<uint8_t*>(dev);
        size_t off = 0;
        while (off < bytes) {
            const size_t n = std::min(stage_bytes, bytes - off);
            std::memcpy(stage, src + off, n);
            const cudaError_t rc =
                cudaMemcpyAsync(dst + off, stage, n, cudaMemcpyHostToDevice, stream);
            if (rc != cudaSuccess) return rc;
            if (cudaStreamSynchronize(stream) != cudaSuccess) return cudaGetLastError();
            off += n;
        }
        return cudaSuccess;
    }
};

// The card-side trunk: every buffer is owned here (freed at teardown, after the engine that
// borrows them); the mirror block arrays are the host side of C3GpuTrunkDeviceWeights.
struct GpuTrunk {
    std::vector<void*> owned;                          // the device allocations
    std::vector<gpu::bridge::BridgeMambaBlock> mamba;  // [num_mamba]
    std::vector<gpu::bridge::BridgeAttnBlock> attn;    // [num_attention]
    std::vector<gpu::bridge::BridgeMoeBlock> moe;      // [num_moe]
    gpu::bridge::BridgeTrunkWeights trunk{};
    size_t bytes = 0;  // what the trunk holds (the allocations' sum)

    GpuTrunk() = default;
    GpuTrunk(const GpuTrunk&) = delete;
    GpuTrunk& operator=(const GpuTrunk&) = delete;
    ~GpuTrunk() { destroy(); }

    void* alloc(size_t n, std::string& err, const std::string& what) {
        void* p = nullptr;
        const cudaError_t rc = cudaMalloc(&p, n);
        if (rc != cudaSuccess) {
            err = what + ": device alloc of " + std::to_string(n) + " bytes failed: " +
                  cudaGetErrorString(rc);
            return nullptr;
        }
        owned.push_back(p);
        bytes += n;
        return p;
    }

    void destroy() {
        for (void* p : owned) cudaFree(p);
        owned.clear();
        mamba.clear();
        attn.clear();
        moe.clear();
        trunk = gpu::bridge::BridgeTrunkWeights{};
        bytes = 0;
    }
};

// ---- the checkpoint side: the CPU path's checks, retargeted at the device uploads ----

const C3TensorInfo* gpu_require_info(WeightSource& src, const std::string& name,
                                     std::string& err) {
    std::string e;
    const C3TensorInfo* t = src.info(name, e);
    if (!t) {
        err = e.empty() ? "the checkpoint has no tensor '" + name + "'" : e;
        return nullptr;
    }
    return t;
}

bool gpu_want_shape(const C3TensorInfo& t, const std::string& name,
                    std::initializer_list<uint64_t> dims, std::string& err) {
    bool ok = t.shape.size() == dims.size();
    {
        size_t i = 0;
        for (const uint64_t want : dims)
            ok = ok && i < t.shape.size() && t.shape[i++] == want;
    }
    if (ok) return true;
    std::string got, want_s;
    for (const uint64_t g : t.shape) got += (got.empty() ? "" : " x ") + std::to_string(g);
    for (const uint64_t w : dims) want_s += (want_s.empty() ? "" : " x ") + std::to_string(w);
    err = "'" + name + "' has shape [" + got + "]; the run needs [" + want_s + "]";
    return false;
}

bool gpu_want_fp(const C3TensorInfo& t, const std::string& name, std::string& err) {
    if (t.dtype == loader::C3SfDType::BF16 || t.dtype == loader::C3SfDType::F32) return true;
    err = "'" + name + "' is " + t.dtype_name + "; the reader decodes BF16 and F32 only";
    return false;
}

// One tensor as FP32 host bytes (the shape check, then the reader's decode).
bool gpu_load_f32_host(WeightSource& src, const std::string& name,
                       std::initializer_list<uint64_t> dims, std::vector<float>& out,
                       std::string& err) {
    const C3TensorInfo* t = gpu_require_info(src, name, err);
    if (!t) return false;
    if (!gpu_want_shape(*t, name, dims, err)) return false;
    if (!gpu_want_fp(*t, name, err)) return false;
    if (!src.f32(name, out, err)) {
        err = "'" + name + "': " + err;
        return false;
    }
    return true;
}

// One big matrix as the checkpoint's BF16 bytes straight to a device allocation.  BF16 ships
// as raw bits (the GEMV reads __nv_bfloat16); an F32 tensor converts, round to nearest even,
// the cache helper's form.
bool gpu_load_bf16_dev(WeightSource& src, const std::string& name,
                       std::initializer_list<uint64_t> dims, GpuTrunk& trunk, GpuUploader& up,
                       const void** dev_out, std::string& err) {
    const C3TensorInfo* t = gpu_require_info(src, name, err);
    if (!t) return false;
    if (!gpu_want_shape(*t, name, dims, err)) return false;
    if (!gpu_want_fp(*t, name, err)) return false;
    std::vector<uint8_t> raw;
    if (!src.bytes(name, raw, err)) {
        err = "'" + name + "': " + err;
        return false;
    }
    if (t->dtype == loader::C3SfDType::F32) {
        const size_t n = raw.size() / 4;
        std::vector<uint8_t> bf(n * 2);
        for (size_t i = 0; i < n; ++i) {
            const uint16_t h = c3_f32_to_bf16_rne(c3_sf_le_f32(raw.data() + i * 4));
            bf[i * 2] = static_cast<uint8_t>(h & 0xffu);
            bf[i * 2 + 1] = static_cast<uint8_t>(h >> 8);
        }
        raw.swap(bf);
    }
    void* dev = trunk.alloc(raw.size(), err, "'" + name + "'");
    if (dev == nullptr) return false;
    const cudaError_t rc = up.h2d(dev, raw.data(), raw.size());
    if (rc != cudaSuccess) {
        err = "'" + name + "': the host-to-device copy failed: " + cudaGetErrorString(rc);
        return false;
    }
    *dev_out = dev;
    return true;
}

// One vector as FP32 device bytes (the sibling kernels' float* inputs).
bool gpu_load_f32_dev(WeightSource& src, const std::string& name,
                      std::initializer_list<uint64_t> dims, GpuTrunk& trunk, GpuUploader& up,
                      const void** dev_out, std::string& err) {
    std::vector<float> v;
    if (!gpu_load_f32_host(src, name, dims, v, err)) return false;
    void* dev = trunk.alloc(v.size() * sizeof(float), err, "'" + name + "'");
    if (dev == nullptr) return false;
    const cudaError_t rc = up.h2d(dev, v.data(), v.size() * sizeof(float));
    if (rc != cudaSuccess) {
        err = "'" + name + "': the host-to-device copy failed: " + cudaGetErrorString(rc);
        return false;
    }
    *dev_out = dev;
    return true;
}


// One planned trunk tensor: the pack's table entry, the device slice its converted bytes
// land in, and which engine form the upload pass produces.  alloc_trunk_pack builds the plan
// and runs every shape/size gate from the table alone (nothing reads); upload_trunk_pack
// then reads and converts exactly what the plan admits, in the plan's order.
struct PackTrunkItem {
    const quant::C3Q4PackEntry* entry = nullptr;
    std::string name;        // the pack's tensor name (the error messages' subject)
    uint8_t* dev = nullptr;  // the destination slice on the card
    uint64_t dev_bytes = 0;  // the converted byte count (the slice's size)
    bool as_f32 = false;     // false: bf16_bytes_entry's road (BF16 device bytes)
                             // true:  f32_vec_entry's road (FP32 device bytes)
};

// The path-parity dump mode's file writer: a 32-byte header (magic 'C3PARDMP', a kind
// tag, three int32 dims) then the raw little-endian payload.  tools/cascade3_block_compare.py
// reads this shape; keeping the writer dumb (memcpy + write) keeps new arithmetic in the
// tested Python side.
static bool c3_parity_dump_write(const std::string& dir, const char* name, const char* kind,
                                 int d0, int d1, int d2, const void* data, size_t bytes,
                                 std::string& err) {
    const std::string path = dir + "/" + name;
    std::ofstream out(path, std::ios::binary);
    if (!out) {
        err = "path-parity dump: cannot open " + path;
        return false;
    }
    char hdr[32];
    std::memset(hdr, 0, sizeof hdr);
    std::memcpy(hdr, "C3PARDMP", 8);
    std::strncpy(hdr + 8, kind, 7);
    int32_t dims[3] = {d0, d1, d2};
    std::memcpy(hdr + 16, dims, sizeof dims);
    out.write(hdr, static_cast<std::streamsize>(sizeof hdr));
    if (bytes > 0)
        out.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
    if (!out) {
        err = "path-parity dump: write failed: " + path;
        return false;
    }
    return true;
}

// ---- the serving engine -------------------------------------------------------

class GpuEngine {
public:
    GpuEngine(const C3Config& cfg, int n_slots, long long ctx_asked, C3KvDtype kv_dtype,
              bool elastic_kv, int prefill_chunk = c3plan::kC3PrefillChunkDefault)
        : cfg_(cfg), n_slots_(n_slots), kv_dtype_(kv_dtype), elastic_kv_(elastic_kv),
          prefill_chunk_ask_(prefill_chunk), prefill_chunk_serve_(prefill_chunk),
          live_tokens_(static_cast<size_t>(n_slots > 0 ? n_slots : 1)),
          slot_dirty_(static_cast<size_t>(n_slots > 0 ? n_slots : 1), 0),
          snap_budget_bytes_(named_snap_budget_mb_().value_or(kC3HostSnapDefaultMb) << 20),
          slot_rings_(static_cast<size_t>(n_slots > 0 ? n_slots : 1)) {
        // The KV ceiling is the plan's 512K acceptance ceiling, not the trained context: the
        // 6 attention layers are NoPE (no positional encoding) and the Mamba-2 mixers are a
        // pure recurrence, so serving beyond the trained length is mechanically sound - its
        // output quality there is an open empirical question the startup log notes.
        kv_cap_ = ctx_asked < static_cast<long long>(c3plan::KV_CTX_CEILING)
                      ? static_cast<int>(ctx_asked)
                      : static_cast<int>(c3plan::KV_CTX_CEILING);
        ctx_clamped_ = static_cast<long long>(kv_cap_) < ctx_asked;
        trained_ctx_exceeded_ =
            ctx_asked > static_cast<long long>(cfg.context_length);
        ckpt_pools_.resize(slot_rings_.size());
    }

    GpuEngine(const GpuEngine&) = delete;
    GpuEngine& operator=(const GpuEngine&) = delete;
    ~GpuEngine() {
        if (eng_ != nullptr) gpu::bridge::c3_gpu_bridge_destroy(eng_);  // frees the engine's pools and pinned store
        eng_ = nullptr;
        trunk_.destroy();  // the trunk's device buffers, after the engine that borrowed them
        for (CkptPool& pool : ckpt_pools_) {
            for (float* p : pool.conv)
                if (p != nullptr) cudaFree(p);
            for (float* p : pool.ssm)
                if (p != nullptr) cudaFree(p);
        }
        if (stream_ != nullptr) {
            cudaStreamSynchronize(stream_);
            cudaStreamDestroy(stream_);
        }
    }

    bool loaded() const { return loaded_; }
    bool pack_mode() const { return pack_mode_; }
    // The pack's trunk storage needed a dequant at load (the serve line reports it).
    bool pack_trunk_dequant() const { return pack_.trunk_dequant(); }
    uint64_t expert_bytes() const { return expert_bytes_; }

    // The host's prefill hooks - the CPU engine's set_prefill_hooks, the same contract (see there).
    void set_prefill_hooks(std::function<bool()> stop,
                           std::function<void(size_t done, size_t total, double ms, double tok_s)> progress) {
        prefill_stop_ = std::move(stop);
        prefill_progress_ = std::move(progress);
    }

    // The serve's resume report (the family's RESUME line) - the CPU engine's set_resume_hook, the same
    // contract (see there).
    void set_resume_hook(std::function<void(size_t)> report) { resume_report_ = std::move(report); }

    // The checkpoint -> the card: validate every header, upload the trunk, size the expert
    // pool from the free VRAM, init the engine, attach, and fill the pinned expert store.
    bool load(const std::string& model_dir, double vram_experts_mb, long long vram_reserve_mib,
              std::string& err) {
        if (!src_.open(model_dir, err)) {
            err = model_dir + ": " + err;
            return false;
        }
        if (cudaStreamCreate(&stream_) != cudaSuccess) {
            err = std::string("cudaStreamCreate: ") + cudaGetErrorString(cudaGetLastError());
            stream_ = nullptr;
            return false;
        }
        if (!validate_experts(err)) return false;
        if (!load_trunk(err)) return false;
        int resident = 0;
        if (!compute_resident_slots(vram_experts_mb, vram_reserve_mib, resident, err)) return false;
        if (!init_engine(resident, err)) return false;
        if (!fill_pinned_experts(err)) return false;
        loaded_ = true;
        return true;
    }

    // The .c3q pack -> the card: the same shape as load(), the pack as the weight source.
    // The routed experts keep the pack's Q4G32 bytes (the engine's pool and pinned store
    // hold them as stored; the expert GEMV is the Q4G32 warp-per-row kernel); the trunk
    // tensors upload in the engine's forms - BF16 as stored, FP32 as stored or rounded to
    // BF16, a Q4G32-stored trunk dequantized on the host at load (the card's trunk path
    // never changes).
    //
    // The load runs in two passes so the trunk's H2D overlaps the experts' host reads:
    // alloc_trunk_pack gates and sizes every trunk tensor off the table alone, the engine
    // (and with it the pinned expert store) comes up exactly as it always did, and
    // load_tail_pack then uploads the trunk while the parallel reader pool fills the store.
    bool load_pack(const std::string& pack_path, double vram_experts_mb, long long vram_reserve_mib,
                   std::string& err) {
        if (!pack_.open(pack_path, err)) {
            err = pack_path + ": " + err;
            return false;
        }
        if (cudaStreamCreate(&stream_) != cudaSuccess) {
            err = std::string("cudaStreamCreate: ") + cudaGetErrorString(cudaGetLastError());
            stream_ = nullptr;
            return false;
        }
        pack_mode_ = true;
        expert_dtype_ = gpu::C3GpuExpertDtype::Q4G32;
        if (!validate_experts(err)) return false;
        if (!alloc_trunk_pack(err)) return false;
        int resident = 0;
        if (!compute_resident_slots(vram_experts_mb, vram_reserve_mib, resident, err)) return false;
        if (!init_engine(resident, err)) return false;
        if (!load_tail_pack(err)) return false;
        loaded_ = true;
        return true;
    }
    // prefills the whole prompt (chunked expert-grouped prefill on the uncached suffix;
    // prefix cache reuses exact Mamba-2/KV checkpoints across turns) and every later call
    // feeds the last generated token.  Greedy (temperature <= 0) keeps the on-card argmax
    // path; temperature > 0 samples on the card (the exact host sampler answers the -1 rows).
    bool step(const c3serve::C3GenRequest& req, const std::vector<int>& generated, int& next_id,
              std::string& err) {
        // The fatal-road injection hook (a test hook, off when unset): fires before any
        // other logic so a weights-unloaded engine reaches the road too.
        if (c3_inject_fatal_now())
            c3_die_gpu_fatal("injected (C3_INJECT_FATAL): an illegal memory access was encountered");
        if (!loaded_) {
            err = "model_not_loaded";
            return false;
        }
        const bool sampled = req.temperature > 0.0f;
        if (generated.empty()) {
            if (req.prompt.empty()) {  // the parser rejects an empty prompt; belt and braces
                err = "empty_prompt";
                return false;
            }
            cur_slot_ = requests_ % n_slots_;
            ++requests_;
            reset_perf_stats();  // the request's DONE perf line reports this request alone
            rng_ = gpu::c3_gpu_splitmix_seed(req.seed);  // the draw stream this request replays
            C3PrefixRing& ring = slot_rings_[static_cast<size_t>(cur_slot_)];
            size_t reuse = 0;
            size_t start = 0;
            size_t entry_idx = 0;
            // The next turn of the slot's own chat goes on where the slot stands (the last reply
            // is not read again); otherwise a checkpoint on the card may serve.
            const int held = gpu::bridge::c3_gpu_bridge_kv_pos(eng_, cur_slot_);
            const bool goes_on =
                c3_live_goes_on(live_tokens_[static_cast<size_t>(cur_slot_)], held,
                                slot_dirty_[static_cast<size_t>(cur_slot_)] != 0, req.prompt);
            if (goes_on) reuse = static_cast<size_t>(held);
            const bool card_hit = goes_on || c3_ring_hit(ring, req.prompt, reuse, &entry_idx);
            // What is on the card, a parked conversation or token 0, and whether the slot's own
            // conversation is parked first (c3_host_snap_cache.hpp decides both).
            const C3HostSnapPlan plan =
                c3_host_snap_plan(host_snaps_, req.prompt, card_hit, reuse,
                                  c3_ring_last_prompt(ring), static_cast<size_t>(held));
            if (plan.card && goes_on) {
                if (resume_report_) resume_report_(reuse);
                start = reuse;
                std::fprintf(stderr, "[c3] prefix_cache: hit %zu/%zu tokens (the chat goes on)\n",
                             reuse, req.prompt.size());
            } else if (plan.card) {
                if (plan.park) stash_host_snaps_(plan.keep);
                // The checkpoint's device snapshot is exactly the prompt's [0, reuse): copy
                // its pair back over the slot's pools (device to device), rewind the KV
                // position to the boundary, and feed only the new suffix.
                const size_t pair = ring.entries[entry_idx].tag;
                const int rc = gpu::bridge::c3_gpu_bridge_restore_slot_states(
                    eng_, cur_slot_, ckpt_pools_[static_cast<size_t>(cur_slot_)].conv[pair],
                    ckpt_pools_[static_cast<size_t>(cur_slot_)].ssm[pair], stream_);
                if (rc != 0) {
                    err = std::string("gpu prefix-cache restore: ") +
                          cudaGetErrorString(static_cast<cudaError_t>(rc));
                    if (c3_gpu_fatal_text(err)) c3_die_gpu_fatal(err);
                    slot_dirty_[static_cast<size_t>(cur_slot_)] = 1;  // the copy may have half-run
                    return false;
                }
                gpu::bridge::c3_gpu_bridge_set_kv_pos(eng_, cur_slot_, static_cast<int>(reuse));
                // The restore copied the checkpoint's exact state back: the slot is known
                // clean again (F3) - a slot that failed once must not stay unstorable
                // forever once it lives on ring hits.
                slot_dirty_[static_cast<size_t>(cur_slot_)] = 0;
                if (resume_report_) resume_report_(reuse);   // the family's RESUME line (the hit's reused prefix)
                start = reuse;
                std::fprintf(stderr, "[c3] prefix_cache: hit %zu/%zu tokens\n", reuse,
                             req.prompt.size());
            } else {
                // A miss's full prefill rewrites the KV the old checkpoints' prefix validity
                // rests on: only entries that are strict prefixes of the new prompt stay
                // sound, and c3_ring_prune below drops the rest before the reset.  A hit's
                // failed prefill leaves its checkpoint in place - it is self-contained,
                // restores come from the snapshot.
                size_t lcp = 0;
                for (const C3PrefixRingEntry& e : ring.entries)
                    if (e.ck.valid) lcp = std::max(lcp, c3_prefix_lcp(e.ck.tokens, req.prompt));
                // Before the reset destroys the slot's live state, park its conversation (with
                // the checkpoints of the ring) in host RAM - the side-request shape, where an
                // unrelated prompt lands on a slot that holds a long conversation.  Best effort:
                // never fails the request.
                if (plan.park) stash_host_snaps_(plan.keep);
                // The prune runs before the reset: a request that ends between here and the
                // prefill must not leave entries behind that describe planes the slot no longer
                // holds.  (An entry that stays is a beginning of this prompt and of the last
                // one: the planes hold its rows until the same tokens are written over them.)
                prune_ring_(req.prompt);
                if (!reset_slot_(cur_slot_, err)) return false;
                std::fprintf(stderr, "[c3] prefix_cache: miss lcp=%zu/%zu tokens\n", lcp,
                             req.prompt.size());
                // The host snapshot lookup: the longest self-contained boundary the prompt
                // strictly extends.  On a hit the snapshot's Mamba-2 halves and its KV
                // prefix [0, reuse) come back H2D, the KV position rewinds, and the prefill
                // below feeds only the new suffix.  A failed restore leaves the slot at the
                // reset state (kv_pos 0) and falls through to the full prefill - the cache
                // is an optimization, never a failure source.
                if (snap_budget_bytes_ > 0) {
                    size_t snap_reuse = 0;
                    size_t snap_mark = 0;
                    const size_t snap_idx = c3_host_snap_lookup(host_snaps_, req.prompt,
                                                                snap_reuse, &snap_mark);
                    if (snap_idx != kC3HostSnapNone) {
                        const auto snap_t0 = std::chrono::steady_clock::now();
                        std::string snap_err;
                        const int snap_st = restore_host_snap_(snap_idx, snap_mark, snap_err);
                        if (snap_st == 0) {
                            if (resume_report_) resume_report_(snap_reuse);   // the RESUME line, as the ring hit reports
                            start = snap_reuse;
                            const double snap_ms = std::chrono::duration<double, std::milli>(
                                                       std::chrono::steady_clock::now() - snap_t0)
                                                       .count();
                            std::fprintf(stderr,
                                         "[c3] prefix_cache: host_snap hit %zu/%zu (%.1f ms)\n",
                                         snap_reuse, req.prompt.size(), snap_ms);
                        } else if (snap_st == 1) {
                            // The failed restore left the slot at the engine's reset state
                            // (the engine re-zeroed; see restore_host_snap_'s contract) -
                            // dirty until the full prefill below has rebuilt everything, so
                            // the state cannot be stashed half-rebuilt.  A checkpoint that
                            // outlived the prune goes too: the planes may have moved to a new
                            // tier without its rows, and the prefill may be stopped before them.
                            clear_ring_();
                            std::fprintf(stderr, "[c3] prefix_cache: host_snap restore failed: "
                                                 "%s (full prefill follows)\n",
                                         snap_err.c_str());
                        } else {
                            // The engine's re-zero failed too: the slot is neither the
                            // snapshot nor the reset state - the request fails (the dirty
                            // mark is set by the restore itself).
                            std::fprintf(stderr, "[c3] prefix_cache: host_snap restore failed: "
                                                 "%s (the request fails)\n",
                                         snap_err.c_str());
                            err = snap_err;
                            return false;
                        }
                    }
                }
            }
            // The KV-plane provenance rule (c3_prefix_cache.hpp): this request's prefill
            // rewrites the slot's planes, so only entries that are strict prefixes of the new
            // prompt stay sound; the hit entry is one of them.
            prune_ring_(req.prompt);
            // After the prefill the slot will have consumed exactly this prompt (a ring or
            // host hit restores [0, reuse) and the prefill feeds the suffix; a miss prefills
            // it all), so this is the stream the next request's live stash reads.
            live_tokens_[static_cast<size_t>(cur_slot_)] = req.prompt;
            int tok = 0;
            const size_t n_prompt = req.prompt.size();
            const auto pp_t0 = std::chrono::steady_clock::now();
            auto pp_fire = [&](size_t done) {   // the CPU path's pp_fire, the same shape
                if (!prefill_progress_) return;
                const double ms = std::chrono::duration<double, std::milli>(
                                      std::chrono::steady_clock::now() - pp_t0).count();
                const size_t computed = done > start ? done - start : 0;
                prefill_progress_(done, n_prompt, ms,
                                  ms > 0.0 ? static_cast<double>(computed) * 1000.0 / ms : 0.0);
            };
            size_t pp_done = start;
            // The chunked road covers ALL of the prompt: a sampled request's last prompt token
            // rides inside the final chunk and the on-GPU sampler answers the first token from
            // its lm_head row (the 001081 sampled tail), so the old trailing single-token
            // decode_step (sample_next_) disappears from this road.  The sequential road (<= 1
            // token to prefill after a cache hit, or an engine without chunk scratch) keeps it.
            const size_t batch_end = sampled ? (n_prompt - 1) : n_prompt;  // the sequential road's end
            const size_t rem = n_prompt > start ? (n_prompt - start) : 0;  // the chunked road always covers the prompt
            bool sampled_in_tail = false;
            if (rem > 1 && prefill_chunk_cap_ > 1) {
                const int chunk = prefill_chunk_serve_;  // the served ask, capped by the engine (init_engine)
                // The one interior checkpoint this prefill saves: the LAST grid point below the
                // prompt's end (kC3CheckpointGrid).  save_interior_checkpoint_ is best-effort and
                // silent on the paths that skip it; see there.
                const size_t last_grid =
                    n_prompt > kC3CheckpointGrid
                        ? ((n_prompt - 1) / kC3CheckpointGrid) * kC3CheckpointGrid
                        : 0;
                size_t i = start;
                while (i < n_prompt) {
                    if (prefill_stop_ && prefill_stop_()) {
                        cudaStreamSynchronize(stream_);
                        err = c3serve::kC3StoppedErr;
                        return false;
                    }
                    size_t take = std::min<size_t>(static_cast<size_t>(chunk), n_prompt - i);
                    // A chunk ends on the checkpoint grid, so the interior save below lands on an
                    // exact boundary from any start (the Metal serve's chunk shape).
                    take = std::min<size_t>(take, kC3CheckpointGrid - i % kC3CheckpointGrid);
                    const bool last = (i + take == n_prompt);
                    const bool tail_sampled = sampled && last;
                    const gpu::C3SampleParams p{req.temperature, req.top_p, req.top_k};
                    // The one draw this step spends (the sampled tail only; greedy never draws).
                    const double u = tail_sampled ? gpu::c3_gpu_draw01(rng_) : 0.0;
                    if (!prefill_chunk_(cur_slot_, req.prompt.data() + i, static_cast<int>(take),
                                        tok, err, last, tail_sampled ? &p : nullptr,
                                        static_cast<float>(u)))
                        return refuse_prompt_(req.prompt, err);
                    if (tail_sampled) {
                        sampled_in_tail = true;
                        if (tok < 0) {  // exact fallback: the row is staged; the same u answers it
                            if (prob_.size() < static_cast<size_t>(cfg_.vocab_size))
                                prob_.resize(static_cast<size_t>(cfg_.vocab_size));
                            tok = gpu::c3_gpu_sample_token_u(
                                gpu::bridge::c3_gpu_bridge_host_logits(eng_), cfg_.vocab_size, p, u,
                                prob_, order_);
                        }
                    }
                    i += take;
                    if (i == last_grid) {
                        const std::vector<int> upto(
                            req.prompt.begin(),
                            req.prompt.begin() + static_cast<std::ptrdiff_t>(i));
                        save_interior_checkpoint_(upto);
                    }
                    pp_fire(i);
                    pp_done = i;
                }
            } else {
                for (size_t i = start; i < batch_end; ++i) {
                    if (prefill_stop_ && prefill_stop_()) {
                        cudaStreamSynchronize(stream_);
                        err = c3serve::kC3StoppedErr;
                        return false;
                    }
                    const bool need_logits = (!sampled && (i + 1 == n_prompt));
                    if (!decode_tok_(cur_slot_, req.prompt[i], tok, err, need_logits))
                        return refuse_prompt_(req.prompt, err);
                    if ((i + 1) % c3serve::kC3PrefillChunk == 0) {
                        pp_fire(i + 1);
                        pp_done = i + 1;
                    }
                }
            }
            if (sampled && !sampled_in_tail) {
                if (!sample_next_(cur_slot_, req.prompt.back(), req, tok, err))
                    return refuse_prompt_(req.prompt, err);
            }
            if (pp_done != n_prompt) pp_fire(n_prompt);
            if (!save_slot_checkpoint_(req.prompt, err)) return false;
            // The prompt was consumed in full and the state now matches live_tokens_ exactly:
            // the slot is clean again (F3) - this is also what re-opens the stash after a
            // failed restore's conservative dirty mark above.
            slot_dirty_[static_cast<size_t>(cur_slot_)] = 0;
            next_id = tok;
            return true;
        }
        if (sampled) {
            if (!sample_next_(cur_slot_, generated.back(), req, next_id, err)) return false;
            live_tokens_[static_cast<size_t>(cur_slot_)].push_back(generated.back());
            return true;
        }
        int tok = 0;
        if (!decode_tok_(cur_slot_, generated.back(), tok, err)) return false;
        live_tokens_[static_cast<size_t>(cur_slot_)].push_back(generated.back());
        next_id = tok;
        return true;
    }

    // One decode on the sampled path: the token goes through the whole trunk and the
    // card samples it - three small kernels answer from the lm_head row and ONLY 4 bytes
    // come back (no 512 KiB staging, no host sort).  The draw u is taken here, once, off
    // rng_; when the card's candidate set cannot answer exactly (the -1 sentinel: an
    // overflow past the 1024-candidate scratch, or a nucleus reaching past the cutoff)
    // the full row has been staged into the engine's pinned buffer and the host samples
    // exactly with the SAME u - one draw per step, whatever road answers, so the request
    // still replays from its seed.
    bool sample_next_(int slot, int token, const c3serve::C3GenRequest& req, int& out,
                      std::string& err) {
        if (token < 0 || static_cast<long long>(token) >= static_cast<long long>(cfg_.vocab_size)) {
            err = "token_out_of_range";
            return false;
        }
        if (gpu::bridge::c3_gpu_bridge_kv_pos(eng_, slot) >= kv_cap_) {
            err = "gpu decode_step: the slot's KV planes are full";
            return false;
        }
        const gpu::C3SampleParams p{req.temperature, req.top_p, req.top_k};
        const double u = gpu::c3_gpu_draw01(rng_);  // the one draw this step spends
        int tok = -1;
        const int rc = gpu::bridge::c3_gpu_bridge_decode_step_sample_gpu(eng_, slot, token, p,
                                                                         static_cast<float>(u),
                                                                         &tok, stream_);
        if (rc != 0) {
            err = std::string("gpu decode_step: ") + cudaGetErrorString(static_cast<cudaError_t>(rc));
            if (c3_gpu_fatal_text(err)) c3_die_gpu_fatal(err);
            slot_dirty_[static_cast<size_t>(slot)] = 1;  // the state may be half-advanced
            if (pool_slots() == 0)
                err += " (the VRAM expert pool is empty: --vram-experts-mb 0 leaves no slot for a "
                       "routed expert)";
            const char* note = gpu::bridge::c3_gpu_bridge_last_note(eng_);
            if (note[0] != '\0') err += std::string(" (") + note + ")";
            return false;
        }
        if (gpu::bridge::c3_gpu_bridge_last_logits_nonfinite(eng_)) {
            // F5: the row had a non-finite logit - refuse like the CPU road (both the
            // on-card pick and the staged-row fallback road carry the flag), and the slot
            // is dirty (the step moved the state forward).
            err = "non_finite_logits";
            slot_dirty_[static_cast<size_t>(slot)] = 1;
            return false;
        }
        if (tok >= 0) {
            out = tok;
            return true;
        }
        // The exact fallback: the row is staged; the same u answers it, no second draw.
        if (prob_.size() < static_cast<size_t>(cfg_.vocab_size)) prob_.resize(cfg_.vocab_size);
        out = gpu::c3_gpu_sample_token_u(gpu::bridge::c3_gpu_bridge_host_logits(eng_),
                                         cfg_.vocab_size, p, u, prob_, order_);
        return true;
    }

    // One token (the config's BOS) through the whole trunk on slot 0: the honest form of "the
    // engine runs" - every mixer family, the routing and the expert streaming, the lm_head and
    // the argmax.  Leaves slot 0 one token into its KV; a request resets its slot before its
    // first step.
    bool warmup(double& ms, int& token, std::string& err) {
        const auto t0 = std::chrono::steady_clock::now();
        if (!reset_slot_(0, err)) return false;
        int tok = 0;
        if (!decode_tok_(0, cfg_.bos_token_id, tok, err)) return false;
        ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        token = tok;
        return true;
    }

    // The chunked-vs-sequential parity check (--prefill-parity's engine side): the same
    // prompt through both prefill paths from a reset slot, then the measured numbers -
    // the post-prefill first argmax token, the last token's pre-final-norm hidden state,
    // the slot's whole Mamba-2 conv and SSM state, and an 8-token greedy continuation off
    // each path's end state.  Prints one row per comparison (max_abs / mean_abs / cos) and
    // a PASS/FAIL verdict; `pass` carries the verdict.  With detail the conv and ssm pools
    // also print per-layer rows and the conv row's top diverging elements (the --parity-detail
    // knob).  Returns false only on an engine error (err says which) - a parity miss is the
    // tool's output, not an error.
    bool prefill_parity(int n_tokens, const std::string& tokens_file, bool& pass, std::string& err,
                        bool detail = false) {
        using D = C3Mamba2Dims;
        pass = false;
        if (!loaded_) {
            err = "model_not_loaded";
            return false;
        }
        const size_t d_model = static_cast<size_t>(cfg_.hidden_size);

        // The prompt: a file's whitespace-separated ids, or a deterministic LCG over the vocab.
        std::vector<int> prompt(static_cast<size_t>(n_tokens));
        if (!tokens_file.empty()) {
            std::ifstream in(tokens_file);
            if (!in) {
                err = "parity tokens file: " + tokens_file + ": cannot open";
                return false;
            }
            size_t i = 0;
            long long v = 0;
            while (i < prompt.size() && (in >> v)) prompt[i++] = static_cast<int>(v);
            if (i < prompt.size()) {
                err = "parity tokens file: " + tokens_file + ": " + std::to_string(i) +
                      " ids, want " + std::to_string(n_tokens);
                return false;
            }
        } else {
            unsigned long long lcg = 0x2545F4914F6CDD1Dull;
            for (size_t i = 0; i < prompt.size(); ++i) {
                lcg = lcg * 6364136223846793005ULL + 1442695040888963407ULL;
                prompt[i] = static_cast<int>(
                    (lcg >> 33) % static_cast<unsigned long long>(cfg_.vocab_size));
            }
        }

        const int chunk = prefill_chunk_serve_;  // the served ask, capped by the engine (init_engine)
        const int n_chunks = static_cast<int>((prompt.size() + static_cast<size_t>(chunk) - 1) /
                                              static_cast<size_t>(chunk));

        // One comparison's numbers over two same-length float ranges: the pool row and the
        // detail mode's per-layer rows both build on this.
        struct RowStat {
            double max_abs = 0.0, mean_abs = 0.0, cos = 1.0;
            size_t argmax = 0;
        };
        auto measure = [](const float* a, const float* b, size_t n) {
            RowStat s;
            double sum_abs = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
            for (size_t i = 0; i < n; ++i) {
                const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
                const double ad = d < 0 ? -d : d;
                if (ad > s.max_abs) {
                    s.max_abs = ad;
                    s.argmax = i;
                }
                sum_abs += ad;
                dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
                na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
                nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
            }
            s.mean_abs = sum_abs / static_cast<double>(n);
            s.cos = (na > 0.0 && nb > 0.0) ? dot / (std::sqrt(na) * std::sqrt(nb)) : 1.0;
            return s;
        };
        // One comparison row's math over two same-length host buffers.
        auto row = [&](const char* label, const std::vector<float>& a, const std::vector<float>& b,
                       double* cos_out) {
            const RowStat s = measure(a.data(), b.data(), a.size());
            std::printf("[c3] parity: %-14s max_abs %.4g  mean_abs %.4g  cos %.9f\n", label,
                        s.max_abs, s.mean_abs, s.cos);
            if (cos_out) *cos_out = s.cos;
        };

        // The snapshot buffers (the conv pool is ~1.7 MiB a slot, the SSM pool ~48 MiB).
        std::vector<float> conv_a(static_cast<size_t>(cfg_.num_mamba) *
                                  static_cast<size_t>(D::kConvStatePerSlot));
        std::vector<float> ssm_a(static_cast<size_t>(cfg_.num_mamba) *
                                 static_cast<size_t>(D::kSsmStatePerSlot));
        std::vector<float> conv_b(conv_a.size()), ssm_b(ssm_a.size());
        std::vector<float> hid_a(d_model), hid_b(d_model);

        int first_a = 0, first_b = 0;
        std::vector<int> cont_a, cont_b;
        cont_a.reserve(8);
        cont_b.reserve(8);

        // Path A: the sequential prefill, one decode_step per token (need_logits on the
        // last only, PR #118's shape), then its snapshots and its continuation.
        if (!reset_slot_(0, err)) return false;
        {
            int tok = 0;
            for (size_t i = 0; i + 1 < prompt.size(); ++i)
                if (!decode_tok_(0, prompt[i], tok, err, false)) return false;
            if (!decode_tok_(0, prompt.back(), tok, err, true)) return false;
            first_a = tok;
        }
        if (gpu::bridge::c3_gpu_bridge_debug_read_hidden(eng_, 0, hid_a.data(), stream_) != 0 ||
            gpu::bridge::c3_gpu_bridge_debug_read_states(eng_, 0, conv_a.data(), ssm_a.data(),
                                                         stream_) != 0) {
            err = "gpu parity: the sequential snapshot failed";
            return false;
        }
        for (int g = 0; g < 8; ++g) {
            int tok = 0;
            if (!decode_tok_(0, g == 0 ? first_a : cont_a.back(), tok, err)) return false;
            cont_a.push_back(tok);
        }

        // Path B: the chunked prefill, then its snapshots and its continuation.  The
        // perf counters reset here read this chunk window alone - the hybrid's light
        // slots show up as cpu_expert_runs beside the streamed misses' h2d_bytes.
        if (!reset_slot_(0, err)) return false;
        reset_perf_stats();
        {
            size_t i = 0;
            int tok = 0;
            while (i < prompt.size()) {
                const size_t take = std::min<size_t>(static_cast<size_t>(chunk),
                                                     prompt.size() - i);
                const bool need_logits = (i + take == prompt.size());
                if (!prefill_chunk_(0, prompt.data() + i, static_cast<int>(take), tok, err,
                                    need_logits))
                    return false;
                i += take;
            }
            first_b = tok;
        }
        if (gpu::bridge::c3_gpu_bridge_debug_read_hidden(eng_, 0, hid_b.data(), stream_) != 0 ||
            gpu::bridge::c3_gpu_bridge_debug_read_states(eng_, 0, conv_b.data(), ssm_b.data(),
                                                         stream_) != 0) {
            err = "gpu parity: the chunked snapshot failed";
            return false;
        }
        {
            const gpu::C3GpuPerfStats st = perf();
            std::printf("[c3] parity: chunk perf   hits=%llu misses=%llu h2d=%.2f MiB "
                        "cpu_runs=%llu\n",
                        (unsigned long long)st.expert_hits, (unsigned long long)st.expert_misses,
                        (double)st.h2d_bytes / 1048576.0,
                        (unsigned long long)st.cpu_expert_runs);
        }
        for (int g = 0; g < 8; ++g) {
            int tok = 0;
            if (!decode_tok_(0, g == 0 ? first_b : cont_b.back(), tok, err)) return false;
            cont_b.push_back(tok);
        }

        // The numbers.
        std::printf("[c3] parity: n=%d tokens, chunk=%d (%d chunk%s), vocab %d\n", n_tokens,
                    chunk, n_chunks, n_chunks == 1 ? "" : "s", cfg_.vocab_size);
        std::printf("[c3] parity: first argmax   seq=%d chunked=%d %s\n", first_a, first_b,
                    first_a == first_b ? "MATCH" : "DIFFER");
        double cos_h = 0.0, cos_conv = 0.0, cos_s = 0.0;
        row("hidden", hid_a, hid_b, &cos_h);
        row("mamba conv", conv_a, conv_b, &cos_conv);
        row("mamba ssm", ssm_a, ssm_b, &cos_s);

        // The detail mode's per-layer rows (--parity-detail): the pool cos mixes every
        // layer's scale, so a failing gate is diagnosed here - one layer's drift standing
        // out is a bug-shaped signature, a flat spread of small deltas across the layers is
        // the GEMM-vs-GEMV accumulation tolerance.  The conv state element (channel, w)
        // holds the x_new value the state keeps for the prompt's token n - 3 + w (the
        // leading words come from the reset zeros when the prompt is shorter than 3).
        if (detail) {
            const size_t conv_layer = static_cast<size_t>(D::kConvStatePerSlot);
            const size_t ssm_layer = static_cast<size_t>(D::kSsmStatePerSlot);
            struct Offender {
                double d;
                int layer, channel, w;
            };
            Offender top[8]{};
            int n_top = 0;
            auto note_offender = [&](double d, int layer, int channel, int w) {
                if (n_top == 8 && d <= top[7].d) return;
                int pos = n_top < 8 ? n_top : 7;
                while (pos > 0 && top[pos - 1].d < d) {
                    top[pos] = top[pos - 1];
                    --pos;
                }
                top[pos] = {d, layer, channel, w};
                if (n_top < 8) ++n_top;
            };
            for (int m = 0; m < cfg_.num_mamba; ++m) {
                const float* ca = conv_a.data() + static_cast<size_t>(m) * conv_layer;
                const float* cb = conv_b.data() + static_cast<size_t>(m) * conv_layer;
                const RowStat cs = measure(ca, cb, conv_layer);
                std::printf("[c3] parity:   conv l%2d  cos %.9f  max_abs %.4g\n", m, cs.cos,
                            cs.max_abs);
                const float* sa = ssm_a.data() + static_cast<size_t>(m) * ssm_layer;
                const float* sb = ssm_b.data() + static_cast<size_t>(m) * ssm_layer;
                const RowStat ss = measure(sa, sb, ssm_layer);
                std::printf("[c3] parity:   ssm  l%2d  cos %.9f  max_abs %.4g\n", m, ss.cos,
                            ss.max_abs);
                for (size_t i = 0; i < conv_layer; ++i) {
                    const double d = static_cast<double>(ca[i]) - static_cast<double>(cb[i]);
                    note_offender(d < 0 ? -d : d, m, static_cast<int>(i / (D::kDConv - 1)),
                                  static_cast<int>(i % (D::kDConv - 1)));
                }
            }
            std::printf("[c3] parity:   conv top-8 (ch's region: x, B or C; tok 'reset' = the\n"
                        "[c3] parity:   window's zero words from the slot reset):\n");
            for (int k = 0; k < n_top; ++k) {
                const int tok = n_tokens - 3 + top[k].w;
                char tok_buf[16];
                if (tok >= 0) std::snprintf(tok_buf, sizeof tok_buf, "%d", tok);
                else std::snprintf(tok_buf, sizeof tok_buf, "reset");
                const size_t off = static_cast<size_t>(top[k].layer) * conv_layer +
                                   static_cast<size_t>(top[k].channel) * (D::kDConv - 1) +
                                   static_cast<size_t>(top[k].w);
                const char* region = top[k].channel < D::kDInner
                                         ? "x"
                                         : (top[k].channel < D::kDInner + D::kBC ? "B" : "C");
                std::printf("[c3] parity:     l%2d ch%5d(%s) w%d tok%-5s seq %.9g  chunk %.9g\n",
                            top[k].layer, top[k].channel, region, top[k].w, tok_buf,
                            conv_a.data()[off], conv_b.data()[off]);
            }
        }

        const bool cont_match = cont_a == cont_b;
        std::printf("[c3] parity: continuation  8 tokens %s\n", cont_match ? "MATCH" : "DIFFER");
        if (!cont_match) {
            std::printf("[c3] parity:   seq     ");
            for (int t : cont_a) std::printf("%d ", t);
            std::printf("\n[c3] parity:   chunked ");
            for (int t : cont_b) std::printf("%d ", t);
            std::printf("\n");
        }
        // The gates.  Hidden and ssm keep cos >= 0.999 (measured pool values 0.99986 and
        // 0.999999 on sm_89).  The conv pool's gate is 0.998, not 0.999: the conv state is
        // the raw in_proj xBC of the last 3 tokens (no decay damping), so it reads the two
        // prefill paths' designed GEMM-vs-GEMV tolerance compounded through the whole
        // 52-block trunk, and on sm_89 that lands right at the old gate - 0.9980805 during
        // the PR-#131-era validation and 0.9994558 on the current tree (2026-12-22, RTX
        // 4000 SFF Ada, CUDA 13.0.2), while every functional check (argmax, the 8-token
        // greedy continuation) matched in both.  The --parity-detail rows show the shape:
        // layer 0 sits at the pure kernel-drift floor (cos 1.000000000, max_abs ~5.6e-05 -
        // the chunk kernel's state is the decode kernel's), and the per-layer drift grows
        // with depth as the paths' residual streams compound the rounding.  A bug (a wrong
        // state write, an uninitialized state) shows nowhere near this level.
        pass = first_a == first_b && cont_match && cos_h >= 0.999 && cos_conv >= 0.998 &&
               cos_s >= 0.999;
        std::printf("[c3] parity: %s (gates: argmax equal, continuation equal, hidden/ssm "
                    "cos >= 0.999, conv cos >= 0.998)\n",
                    pass ? "PASS" : "FAIL");
        std::fflush(stdout);
        return true;
    }

    // The --path-parity mode's engine side (the parity check's machinery, not part of the
    // serving path): the token file's ids once through decode_step with the full logits row
    // staged per token (the sampled tail's LogitsHost form - the top-1 read happens on the
    // host, c3_path_parity.hpp), then, from a reset slot, the same ids through the chunked
    // prefill path at the serving chunk size with the lm_head tail on every position
    // (prefill_chunk_rows), each position's row compared against the decode path's.  A
    // measurement, not a verdict: a completed run prints the report and returns true
    // whatever the flips; only an engine error returns false (err says which).
    bool path_parity(const std::string& tokens_file, std::string& err,
                     const std::string& dump_dir = std::string(),
                     bool prefill_twice = false) {
        if (!loaded_) {
            err = "model_not_loaded";
            return false;
        }
        // The file, consumed verbatim (whitespace-agnostic, the prompt README's shape).
        std::vector<int> tokens;
        {
            std::ifstream in(tokens_file);
            if (!in) {
                err = "path-parity tokens file: " + tokens_file + ": cannot open";
                return false;
            }
            long long v = 0;
            while (in >> v) tokens.push_back(static_cast<int>(v));
            if (tokens.empty()) {
                err = "path-parity tokens file: " + tokens_file + ": no ids";
                return false;
            }
        }
        for (size_t i = 0; i < tokens.size(); ++i)
            if (tokens[i] < 0 || static_cast<long long>(tokens[i]) >=
                                     static_cast<long long>(cfg_.vocab_size)) {
                err = "token_out_of_range";
                return false;
            }

        const size_t vocab = static_cast<size_t>(cfg_.vocab_size);
        const int chunk = prefill_chunk_serve_;  // the served ask, capped by the engine (init_engine)
        const size_t n_chunks = (tokens.size() + static_cast<size_t>(chunk) - 1) /
                                static_cast<size_t>(chunk);

        // The dump mode's scaffolding (parity-only): the 53-point per-block capture, the
        // prefill routing-ids capture, and the per-chunk staging buffers.  The points'
        // layout and meaning live in the engine's C3BlockCapture comment: point 0 = the
        // trunk's input row(s), point 1 + b = the residual stream after block b.
        const bool dump = !dump_dir.empty();
        if (dump) {
            std::error_code ec;
            std::filesystem::create_directories(dump_dir, ec);
            if (ec) {
                err = "path-parity dump: cannot create " + dump_dir + ": " + ec.message();
                return false;
            }
        }
        constexpr size_t kPoints = 53;
        const size_t d_model = static_cast<size_t>(cfg_.hidden_size);
        const size_t k_topk = static_cast<size_t>(C3MoeDims::kTopK);
        const size_t n_moe = static_cast<size_t>(cfg_.num_moe);
        std::vector<float> rows_a(tokens.size() * vocab, 0.0f);
        std::vector<float> rows_b, rows_b2, blocks_a, blocks_b, blocks_b2;
        std::vector<int> routes_b, routes_b2;
        std::vector<float> chunk_cap;
        std::vector<int> chunk_routes;
        gpu::C3BlockCapture cap{};
        if (dump) {
            rows_b.assign(tokens.size() * vocab, 0.0f);
            blocks_a.assign(tokens.size() * kPoints * d_model, 0.0f);
            blocks_b.assign(tokens.size() * kPoints * d_model, 0.0f);
            routes_b.assign(n_moe * tokens.size() * k_topk, 0);
            chunk_cap.assign(kPoints * static_cast<size_t>(chunk) * d_model, 0.0f);
            chunk_routes.assign(n_moe * static_cast<size_t>(chunk) * k_topk, 0);
            if (prefill_twice) {
                rows_b2.assign(tokens.size() * vocab, 0.0f);
                blocks_b2.assign(tokens.size() * kPoints * d_model, 0.0f);
                routes_b2.assign(n_moe * tokens.size() * k_topk, 0);
            }
        }

        // Pass A: the decode path - one decode_step per token, the full row staged each time
        // (the sampled tail's LogitsHost form; it samples nothing), copied into rows_a.
        if (dump) {
            cap.rows = blocks_a.data();
            cap.point_base = 0;
            gpu::bridge::c3_gpu_bridge_arm_block_capture(eng_, &cap);
        }
        if (!reset_slot_(0, err)) return false;
        for (size_t i = 0; i < tokens.size(); ++i) {
            if (gpu::bridge::c3_gpu_bridge_kv_pos(eng_, 0) >= kv_cap_) {
                err = "gpu decode_step: the slot's KV planes are full";
                return false;
            }
            const int rc =
                gpu::bridge::c3_gpu_bridge_decode_step_sample(eng_, 0, tokens[i], stream_);
            if (rc != 0) {
                err = "gpu decode_step: " +
                      std::string(cudaGetErrorString(static_cast<cudaError_t>(rc)));
                return false;
            }
            const float* row = gpu::bridge::c3_gpu_bridge_host_logits(eng_);
            if (row == nullptr) {
                err = "gpu decode_step: the logits row missing";
                return false;
            }
            std::memcpy(rows_a.data() + i * vocab, row, vocab * sizeof(float));
            if (dump) cap.point_base += static_cast<int>(kPoints);
        }
        if (dump) gpu::bridge::c3_gpu_bridge_arm_block_capture(eng_, nullptr);

        // Pass B: the chunked prefill path at the serving chunk size, every position's row
        // compared against the decode path's as it comes back (no full prefill rows stored
        // unless the dump mode asks).  The dump mode can run the pass a second time from a
        // fresh reset (--parity-prefill-twice): the in-process rerun experiment.
        struct PinnedRows {
            float* p = nullptr;
            ~PinnedRows() {
                if (p != nullptr) cudaFreeHost(p);
            }
        } chunk_rows;
        if (cudaMallocHost((void**)&chunk_rows.p,
                           static_cast<size_t>(chunk) * vocab * sizeof(float)) != cudaSuccess ||
            chunk_rows.p == nullptr) {
            err = "path-parity: the chunk rows pin failed";
            return false;
        }
        C3PathReport report;
        auto run_prefill_pass = [&](std::vector<float>* rows_out, std::vector<float>* blocks_out,
                                    std::vector<int>* routes_out,
                                    C3PathReport* report_out) -> bool {
            if (blocks_out != nullptr) {
                cap.rows = chunk_cap.data();
                cap.route_ids = routes_out != nullptr ? chunk_routes.data() : nullptr;
                gpu::bridge::c3_gpu_bridge_arm_block_capture(eng_, &cap);
            }
            if (!reset_slot_(0, err)) return false;
            size_t pos = 0;
            while (pos < tokens.size()) {
                const size_t take =
                    std::min<size_t>(static_cast<size_t>(chunk), tokens.size() - pos);
                if (gpu::bridge::c3_gpu_bridge_kv_pos(eng_, 0) + static_cast<int>(take) > kv_cap_) {
                    err = "gpu prefill_chunk: the slot's KV planes are full";
                    return false;
                }
                if (blocks_out != nullptr) {
                    cap.rows_per_point = static_cast<int>(take);
                    cap.point_base = 0;
                }
                const int rc = gpu::bridge::c3_gpu_bridge_prefill_chunk_rows(
                    eng_, 0, tokens.data() + pos, static_cast<int>(take), chunk_rows.p, stream_);
                if (rc != 0) {
                    err = "gpu prefill_chunk: " +
                          std::string(cudaGetErrorString(static_cast<cudaError_t>(rc)));
                    return false;
                }
                for (size_t j = 0; j < take; ++j) {
                    if (report_out != nullptr)
                        report_out->add(pos + j, rows_a.data() + (pos + j) * vocab,
                                        chunk_rows.p + j * vocab, vocab);
                    if (rows_out != nullptr)
                        std::memcpy(rows_out->data() + (pos + j) * vocab,
                                    chunk_rows.p + j * vocab, vocab * sizeof(float));
                }
                if (blocks_out != nullptr)
                    for (size_t p = 0; p < kPoints; ++p)
                        std::memcpy(blocks_out->data() + p * tokens.size() * d_model + pos * d_model,
                                    chunk_cap.data() + p * take * d_model,
                                    take * d_model * sizeof(float));
                if (routes_out != nullptr)
                    c3_path_put_chunk_routes(routes_out->data(), chunk_routes.data(), n_moe,
                                             tokens.size(), pos, take, k_topk);
                pos += take;
            }
            if (blocks_out != nullptr)
                gpu::bridge::c3_gpu_bridge_arm_block_capture(eng_, nullptr);
            return true;
        };
        if (!run_prefill_pass(dump ? &rows_b : nullptr, dump ? &blocks_b : nullptr,
                              dump ? &routes_b : nullptr, &report))
            return false;
        if (prefill_twice &&
            !run_prefill_pass(dump ? &rows_b2 : nullptr, dump ? &blocks_b2 : nullptr,
                              dump ? &routes_b2 : nullptr, nullptr))
            return false;

        // The report.
        std::printf("[c3] path-parity: %s: n=%d tokens, chunk=%d (%d chunk%s), vocab %d\n",
                    tokens_file.c_str(), static_cast<int>(tokens.size()), chunk,
                    static_cast<int>(n_chunks), n_chunks == 1 ? "" : "s", cfg_.vocab_size);
        const double flip_pct =
            report.positions > 0
                ? 100.0 * static_cast<double>(report.flips) /
                      static_cast<double>(report.positions)
                : 0.0;
        std::printf("[c3] path-parity: positions %llu, top-1 flips %llu (%.2f%%)\n",
                    (unsigned long long)report.positions, (unsigned long long)report.flips,
                    flip_pct);
        for (const C3PathFlip& f : report.flip_records)
            std::printf("[c3] path-parity:   pos %llu: decode %d prefill %d | gap decode %.4g"
                        " prefill %.4g | row max_abs %.4g\n",
                        (unsigned long long)f.pos, f.decode_id, f.prefill_id, f.decode_gap,
                        f.prefill_gap, f.row_max_abs);
        if (report.flips > report.flip_records.size())
            std::printf("[c3] path-parity:   ... %llu more flip%s (the record list caps at %d)\n",
                        (unsigned long long)(report.flips - report.flip_records.size()),
                        report.flips - report.flip_records.size() == 1 ? "" : "s",
                        static_cast<int>(C3PathReport::kMaxFlipRecords));
        std::printf("[c3] path-parity: overall max_abs %.4g mean_abs %.4g\n", report.max_abs,
                    report.mean_abs(vocab));
        // The near-ties context: the per-position min-gap distribution (the smaller of the
        // two paths' top-2 gaps at each position) and every flip's min-gap bounds - what the
        // docs' near-ties paragraph reads.
        std::vector<float> gaps = report.pos_min_gap;
        std::sort(gaps.begin(), gaps.end());
        if (!gaps.empty())
            std::printf("[c3] path-parity: min-gap across positions: p50 %.4g p90 %.4g max %.4g"
                        " | flips: min %.4g max %.4g\n",
                        gaps[gaps.size() / 2],
                        gaps[static_cast<size_t>(0.9 * static_cast<double>(gaps.size() - 1))],
                        gaps.back(), report.flip_gap_min, report.flip_gap_max);
        std::fflush(stdout);
        if (dump) {
            const int n = static_cast<int>(tokens.size());
            // The decode capture's rows land [step][point][d_model] (the step bumps
            // point_base); the canonical dump layout is [point][row][d_model] - transpose
            // the decode blocks once here so both sides of the compare read the same shape.
            std::vector<float> blocks_a_t(kPoints * tokens.size() * d_model, 0.0f);
            for (size_t i = 0; i < tokens.size(); ++i)
                for (size_t p = 0; p < kPoints; ++p)
                    std::memcpy(blocks_a_t.data() + (p * tokens.size() + i) * d_model,
                                blocks_a.data() + (i * kPoints + p) * d_model,
                                d_model * sizeof(float));
            const auto wr = [&](const char* name, const char* kind, int d0, int d1, int d2,
                                const void* p, size_t bytes) -> bool {
                if (!c3_parity_dump_write(dump_dir, name, kind, d0, d1, d2, p, bytes, err))
                    return false;
                std::printf("[c3] path-parity: dump %s (%d x %d x %d)\n", name, d0, d1, d2);
                return true;
            };
            if (!wr("rows_decode.bin", "rows", n, static_cast<int>(vocab), 0, rows_a.data(),
                    rows_a.size() * sizeof(float)) ||
                !wr("blocks_decode.bin", "blocks", static_cast<int>(kPoints), n,
                    static_cast<int>(d_model), blocks_a_t.data(),
                    blocks_a_t.size() * sizeof(float)) ||
                !wr("rows_prefill.bin", "rows", n, static_cast<int>(vocab), 0, rows_b.data(),
                    rows_b.size() * sizeof(float)) ||
                !wr("blocks_prefill.bin", "blocks", static_cast<int>(kPoints), n,
                    static_cast<int>(d_model), blocks_b.data(), blocks_b.size() * sizeof(float)) ||
                !wr("routes_prefill.bin", "routes", static_cast<int>(n_moe), n,
                    static_cast<int>(k_topk), routes_b.data(), routes_b.size() * sizeof(int)))
                return false;
            if (prefill_twice &&
                (!wr("rows_prefill2.bin", "rows", n, static_cast<int>(vocab), 0, rows_b2.data(),
                     rows_b2.size() * sizeof(float)) ||
                 !wr("blocks_prefill2.bin", "blocks", static_cast<int>(kPoints), n,
                     static_cast<int>(d_model), blocks_b2.data(),
                     blocks_b2.size() * sizeof(float)) ||
                 !wr("routes_prefill2.bin", "routes", static_cast<int>(n_moe), n,
                     static_cast<int>(k_topk), routes_b2.data(), routes_b2.size() * sizeof(int))))
                return false;
            std::fflush(stdout);
        }
        return true;
    }

    // The --graphs-parity road's runner: the prompt through the decode_step tails the
    // graphs wrap - the no-logits tail on the prompt's body, the argmax tail on its last
    // token and the 7-token greedy continuation, then one host-logits staging decode (the
    // sampled tail's LogitsHost form, argmax skipped) - and the snapshots after it (the
    // pre-final-norm hidden state, the slot's conv/ssm pools, the staged logits row).
    // The engine's graphs state is whatever its init parsed from STRATA_C3_CUDA_GRAPHS;
    // the mode constructs one engine per road.  Returns false only on an engine error.
    bool greedy_prompt_snapshot(const std::vector<int>& prompt, std::vector<int>& tokens,
                                std::vector<float>& hidden, std::vector<float>& conv,
                                std::vector<float>& ssm, std::vector<float>& logits,
                                std::string& err) {
        if (!loaded_) {
            err = "model_not_loaded";
            return false;
        }
        const size_t d_model = static_cast<size_t>(cfg_.hidden_size);
        tokens.clear();
        if (!reset_slot_(0, err)) return false;
        int tok = 0;
        for (size_t i = 0; i + 1 < prompt.size(); ++i)
            if (!decode_tok_(0, prompt[i], tok, err, false)) return false;
        if (!decode_tok_(0, prompt.back(), tok, err)) return false;  // the argmax tail
        tokens.push_back(tok);
        for (int g = 0; g < 7; ++g) {
            if (!decode_tok_(0, tokens.back(), tok, err)) return false;
            tokens.push_back(tok);
        }
        if (gpu::bridge::c3_gpu_bridge_kv_pos(eng_, 0) >= kv_cap_) {
            err = "the graphs-parity runner filled the slot before its logits decode";
            return false;
        }
        if (gpu::bridge::c3_gpu_bridge_decode_step_sample(eng_, 0, tokens.back(), stream_) != 0) {
            err = "the graphs-parity runner's logits decode failed";
            return false;
        }
        const float* row = gpu::bridge::c3_gpu_bridge_host_logits(eng_);
        if (row == nullptr) {
            err = "the graphs-parity runner's logits row missing";
            return false;
        }
        logits.assign(row, row + static_cast<size_t>(cfg_.vocab_size));
        hidden.assign(d_model, 0.0f);
        const size_t conv_n = static_cast<size_t>(cfg_.num_mamba) *
                              static_cast<size_t>(C3Mamba2Dims::kConvStatePerSlot);
        const size_t ssm_n = static_cast<size_t>(cfg_.num_mamba) *
                             static_cast<size_t>(C3Mamba2Dims::kSsmStatePerSlot);
        conv.assign(conv_n, 0.0f);
        ssm.assign(ssm_n, 0.0f);
        if (gpu::bridge::c3_gpu_bridge_debug_read_hidden(eng_, 0, hidden.data(), stream_) != 0 ||
            gpu::bridge::c3_gpu_bridge_debug_read_states(eng_, 0, conv.data(), ssm.data(),
                                                         stream_) != 0) {
            err = "the graphs-parity runner's snapshots failed";
            return false;
        }
        return true;
    }

    // ---- the startup log's numbers ----

    int kv_capacity() const { return kv_cap_; }
    bool ctx_clamped() const { return ctx_clamped_; }
    // The asked --ctx passed the trained context (still served, quality unverified there).
    bool trained_ctx_exceeded() const { return trained_ctx_exceeded_; }
    C3KvDtype kv_dtype() const { return kv_dtype_; }
    bool elastic_kv() const { return elastic_kv_; }
    int kv_tier() const { return elastic_kv_ ? (int)c3plan::kv_initial_tier(true, kv_cap_) : kv_cap_; }
    int prefill_chunk_cap() const { return prefill_chunk_cap_; }
    size_t host_snap_budget() const { return snap_budget_bytes_; }

    // The budget nobody named, once the model is loaded: the main engine's own rule (40 % of the
    // RAM that is free above the floor, at most 8 GiB), and never under the 2 GiB of before.
    // Every stash still asks for the free RAM of its own moment.
    void size_host_snaps() {
        if (named_snap_budget_mb_()) return;
        const int64_t mib = strata::core::auto_conversation_cache_mib(
            strata::core::available_host_bytes(),
            static_cast<int64_t>(kC3HostSnapRamFloor >> 20));
        snap_budget_bytes_ = std::max(kC3HostSnapDefaultMb, static_cast<size_t>(mib)) << 20;
    }
    size_t trunk_bytes() const { return trunk_.bytes; }
    size_t engine_vram_bytes() const { return gpu::bridge::c3_gpu_bridge_vram_bytes(eng_); }
    size_t engine_pinned_bytes() const { return gpu::bridge::c3_gpu_bridge_pinned_bytes(eng_); }
    int resident_experts() const { return gpu::bridge::c3_gpu_bridge_resident_experts(eng_); }
    int pool_slots() const { return gpu::bridge::c3_gpu_bridge_pool_slots(eng_); }
    int total_experts() const { return gpu::bridge::c3_gpu_bridge_total_experts(eng_); }
    bool cpu_miss_active() const { return gpu::bridge::c3_gpu_bridge_cpu_miss_active(eng_) != 0; }
    int cpu_miss_threads() const { return gpu::bridge::c3_gpu_bridge_cpu_miss_threads(eng_); }
    int cpu_prefill_max_tokens() const {
        return gpu::bridge::c3_gpu_bridge_cpu_prefill_max_tokens(eng_);
    }
    gpu::C3GpuPerfStats perf() const { return gpu::bridge::c3_gpu_bridge_perf_stats(eng_); }
    void reset_perf_stats() { gpu::bridge::c3_gpu_bridge_reset_perf_stats(eng_); }
    uint64_t pool_bytes() const { return pool_bytes_; }
    uint64_t kv_bytes() const { return kv_bytes_; }
    uint64_t state_bytes() const { return state_bytes_; }

private:
    // Every routed expert's header, before anything allocates: a wrong checkpoint fails
    // here instead of after the 54.7 GiB pinned store exists.  The pack path runs the same
    // gate over the pack's table (validate_experts_pack below).
    bool validate_experts(std::string& err) {
        if (pack_mode_) return validate_experts_pack(err);
        const uint64_t dd = static_cast<uint64_t>(cfg_.hidden_size);
        const uint64_t ii = static_cast<uint64_t>(cfg_.moe_intermediate);
        for (int b = 0; b < cfg_.num_blocks(); ++b) {
            const BlockSpec& blk = cfg_.blocks[static_cast<size_t>(b)];
            if (blk.kind != BlockKind::MOE) continue;
            for (int e = 0; e < cfg_.n_experts; ++e) {
                const std::string ex = tensor_name(b, ".mixer.experts.") + std::to_string(e);
                const C3TensorInfo* up = gpu_require_info(src_, ex + ".up_proj.weight", err);
                if (!up) return false;
                if (!gpu_want_shape(*up, ex + ".up_proj.weight", {ii, dd}, err)) return false;
                if (!gpu_want_fp(*up, ex + ".up_proj.weight", err)) return false;
                const C3TensorInfo* down = gpu_require_info(src_, ex + ".down_proj.weight", err);
                if (!down) return false;
                if (!gpu_want_shape(*down, ex + ".down_proj.weight", {dd, ii}, err)) return false;
                if (!gpu_want_fp(*down, ex + ".down_proj.weight", err)) return false;
            }
        }
        return true;
    }

    // The routed expert set's entries, before anything allocates: the same gate as the
    // checkpoint path, over the pack's table.  Every routed expert must be Q4G32 - a matrix
    // the pack did not quantize is an error, not a silent mixed serve (c3_quantize never
    // writes one).
    bool validate_experts_pack(std::string& err) {
        const uint64_t dd = static_cast<uint64_t>(cfg_.hidden_size);
        const uint64_t ii = static_cast<uint64_t>(cfg_.moe_intermediate);
        const uint64_t up_want =
            quant::c3_q4g32_expert_up_bytes(cfg_.hidden_size, cfg_.moe_intermediate);
        const uint64_t down_want = static_cast<uint64_t>(cfg_.hidden_size) *
                                   quant::c3_q4g32_row_bytes(cfg_.moe_intermediate);
        for (int b = 0; b < cfg_.num_blocks(); ++b) {
            const BlockSpec& blk = cfg_.blocks[static_cast<size_t>(b)];
            if (blk.kind != BlockKind::MOE) continue;
            for (int e = 0; e < cfg_.n_experts; ++e) {
                const std::string ex = tensor_name(b, ".mixer.experts.") + std::to_string(e);
                const std::string up_name = ex + ".up_proj.weight";
                const quant::C3Q4PackEntry* up = pack_.find(up_name);
                if (up == nullptr) {
                    err = "'" + up_name + "': no tensor in the pack";
                    return false;
                }
                if (up->dtype != quant::kC3Q4DtypeQ4G32) {
                    err = "'" + up_name + "' is " + PackSource::dtype_name(up->dtype) +
                          "; the routed experts are Q4G32 in a .c3q pack (no affine kernel in "
                          "this build)";
                    return false;
                }
                if (up->rows != ii || up->cols != dd) {
                    err = "'" + up_name + "' is [" + std::to_string(up->rows) + " x " +
                          std::to_string(up->cols) + "]; the run needs [" + std::to_string(ii) +
                          " x " + std::to_string(dd) + "]";
                    return false;
                }
                if (up->data_bytes != up_want) {
                    err = "'" + up_name + "' is " + std::to_string(up->data_bytes) +
                          " bytes; the Q4G32 shape needs " + std::to_string(up_want);
                    return false;
                }
                const std::string down_name = ex + ".down_proj.weight";
                const quant::C3Q4PackEntry* down = pack_.find(down_name);
                if (down == nullptr) {
                    err = "'" + down_name + "': no tensor in the pack";
                    return false;
                }
                if (down->dtype != quant::kC3Q4DtypeQ4G32) {
                    err = "'" + down_name + "' is " + PackSource::dtype_name(down->dtype) +
                          "; the routed experts are Q4G32 in a .c3q pack (no affine kernel in "
                          "this build)";
                    return false;
                }
                if (down->rows != dd || down->cols != ii) {
                    err = "'" + down_name + "' is [" + std::to_string(down->rows) + " x " +
                          std::to_string(down->cols) + "]; the run needs [" + std::to_string(dd) +
                          " x " + std::to_string(ii) + "]";
                    return false;
                }
                if (down->data_bytes != down_want) {
                    err = "'" + down_name + "' is " + std::to_string(down->data_bytes) +
                          " bytes; the Q4G32 shape needs " + std::to_string(down_want);
                    return false;
                }
            }
        }
        return true;
    }

    bool load_trunk(std::string& err) {
        if (pack_mode_) {  // not reachable from load() today; the pack road allocs then uploads
            if (!alloc_trunk_pack(err)) return false;
            return upload_trunk_pack(err);
        }
        GpuUploader up;
        if (!up.init(kGpuStageBytes, stream_, err)) return false;
        const uint64_t dd = static_cast<uint64_t>(cfg_.hidden_size);
        const uint64_t vv = static_cast<uint64_t>(cfg_.vocab_size);
        const uint64_t qd = static_cast<uint64_t>(cfg_.attn_q_dim());
        const uint64_t kvd = static_cast<uint64_t>(cfg_.attn_kv_dim());
        const uint64_t ipr = static_cast<uint64_t>(cfg_.mamba_in_proj_rows());
        const uint64_t di = static_cast<uint64_t>(cfg_.mamba_d_inner());
        const uint64_t cd = static_cast<uint64_t>(cfg_.mamba_conv_dim());
        const uint64_t dc = static_cast<uint64_t>(cfg_.mamba_d_conv);
        const uint64_t nh = static_cast<uint64_t>(cfg_.mamba_n_heads);
        const uint64_t si = static_cast<uint64_t>(cfg_.shared_expert_intermediate);
        const void* dev = nullptr;

        if (!gpu_load_bf16_dev(src_, "backbone.embeddings.weight", {vv, dd}, trunk_, up, &dev, err))
            return false;
        trunk_.trunk.embed = dev;

        // The 52 block pre-norms, one device buffer, one slice per block (block-major, what
        // C3GpuTrunkDeviceWeights.block_norms documents).
        void* norms = trunk_.alloc(static_cast<size_t>(cfg_.num_blocks()) * static_cast<size_t>(dd) *
                                       sizeof(float),
                                   err, "the 52 block pre-norms");
        if (norms == nullptr) return false;
        for (int b = 0; b < cfg_.num_blocks(); ++b) {
            std::vector<float> v;
            if (!gpu_load_f32_host(src_, tensor_name(b, ".norm.weight"), {dd}, v, err)) return false;
            const cudaError_t rc =
                up.h2d(static_cast<uint8_t*>(norms) + static_cast<size_t>(b) * static_cast<size_t>(dd) *
                                                            sizeof(float),
                       v.data(), v.size() * sizeof(float));
            if (rc != cudaSuccess) {
                err = "'" + tensor_name(b, ".norm.weight") + "': the host-to-device copy failed: " +
                      cudaGetErrorString(rc);
                return false;
            }
        }
        trunk_.trunk.block_norms = norms;

        if (!gpu_load_f32_dev(src_, "backbone.norm_f.weight", {dd}, trunk_, up, &dev, err))
            return false;
        trunk_.trunk.final_norm = dev;
        if (!gpu_load_bf16_dev(src_, "lm_head.weight", {vv, dd}, trunk_, up, &dev, err))
            return false;
        trunk_.trunk.lm_head = dev;

        trunk_.mamba.assign(static_cast<size_t>(cfg_.num_mamba), gpu::bridge::BridgeMambaBlock{});
        trunk_.attn.assign(static_cast<size_t>(cfg_.num_attention), gpu::bridge::BridgeAttnBlock{});
        trunk_.moe.assign(static_cast<size_t>(cfg_.num_moe), gpu::bridge::BridgeMoeBlock{});
        moe_block_of_idx_.assign(static_cast<size_t>(cfg_.num_moe), -1);

        for (int b = 0; b < cfg_.num_blocks(); ++b) {
            const BlockSpec& blk = cfg_.blocks[static_cast<size_t>(b)];
            switch (blk.kind) {
            case BlockKind::MAMBA2: {
                gpu::bridge::BridgeMambaBlock& m = trunk_.mamba[static_cast<size_t>(blk.mamba_idx)];
                if (!gpu_load_bf16_dev(src_, tensor_name(b, ".mixer.in_proj.weight"), {ipr, dd},
                                       trunk_, up, &m.in_proj, err))
                    return false;
                if (!gpu_load_f32_dev(src_, tensor_name(b, ".mixer.conv1d.weight"), {cd, 1, dc},
                                      trunk_, up, &m.conv_weight, err))
                    return false;
                if (!gpu_load_f32_dev(src_, tensor_name(b, ".mixer.conv1d.bias"), {cd}, trunk_, up,
                                      &m.conv_bias, err))
                    return false;
                if (!gpu_load_f32_dev(src_, tensor_name(b, ".mixer.A_log"), {nh}, trunk_, up,
                                      &m.a_log, err))
                    return false;
                if (!gpu_load_f32_dev(src_, tensor_name(b, ".mixer.dt_bias"), {nh}, trunk_, up,
                                      &m.dt_bias, err))
                    return false;
                if (!gpu_load_f32_dev(src_, tensor_name(b, ".mixer.D"), {nh}, trunk_, up, &m.d_skip, err))
                    return false;
                if (!gpu_load_f32_dev(src_, tensor_name(b, ".mixer.norm.weight"), {di}, trunk_, up,
                                      &m.norm_weight, err))
                    return false;
                if (!gpu_load_bf16_dev(src_, tensor_name(b, ".mixer.out_proj.weight"), {dd, di},
                                       trunk_, up, &m.out_proj, err))
                    return false;
                break;
            }
            case BlockKind::ATTENTION: {
                gpu::bridge::BridgeAttnBlock& a = trunk_.attn[static_cast<size_t>(blk.attn_idx)];
                if (!gpu_load_bf16_dev(src_, tensor_name(b, ".mixer.q_proj.weight"), {qd, dd},
                                       trunk_, up, &a.wq, err))
                    return false;
                if (!gpu_load_bf16_dev(src_, tensor_name(b, ".mixer.k_proj.weight"), {kvd, dd},
                                       trunk_, up, &a.wk, err))
                    return false;
                if (!gpu_load_bf16_dev(src_, tensor_name(b, ".mixer.v_proj.weight"), {kvd, dd},
                                       trunk_, up, &a.wv, err))
                    return false;
                if (!gpu_load_bf16_dev(src_, tensor_name(b, ".mixer.o_proj.weight"), {dd, qd},
                                       trunk_, up, &a.wo, err))
                    return false;
                break;
            }
            case BlockKind::MOE: {
                gpu::bridge::BridgeMoeBlock& e = trunk_.moe[static_cast<size_t>(blk.moe_idx)];
                if (!gpu_load_bf16_dev(src_, tensor_name(b, ".mixer.gate.weight"),
                                       {static_cast<uint64_t>(cfg_.n_experts), dd}, trunk_, up,
                                       &e.gate, err))
                    return false;
                if (!gpu_load_f32_dev(src_, tensor_name(b, ".mixer.gate.e_score_correction_bias"),
                                      {static_cast<uint64_t>(cfg_.n_experts)}, trunk_, up,
                                      &e.e_score_correction_bias, err))
                    return false;
                if (!gpu_load_bf16_dev(src_, tensor_name(b, ".mixer.shared_experts.up_proj.weight"),
                                       {si, dd}, trunk_, up, &e.shared_up, err))
                    return false;
                if (!gpu_load_bf16_dev(src_, tensor_name(b, ".mixer.shared_experts.down_proj.weight"),
                                       {dd, si}, trunk_, up, &e.shared_down, err))
                    return false;
                moe_block_of_idx_[static_cast<size_t>(blk.moe_idx)] = b;
                break;
            }
            }
        }

        trunk_.trunk.mamba = trunk_.mamba.data();
        trunk_.trunk.attn = trunk_.attn.data();
        trunk_.trunk.moe = trunk_.moe.data();
        return true;
    }

    // The pack trunk's pass 1 - gate and allocate, read nothing.  Every planned tensor's
    // shape/dtype gates run against the table alone (pack_.bf16_plan / f32_plan: the same
    // gates, the same one-line messages, and the converted byte count the read paths would
    // produce), and every device buffer allocates here - so compute_resident_slots still
    // measures the free VRAM with the whole trunk allocated, exactly as it always did.  The
    // plan this pass builds is upload_trunk_pack's script, in exactly the tensor order the
    // old interleaved road walked; the block_norms items point into the one buffer
    // allocated below (the buffer itself is not a plan item).
    bool alloc_trunk_pack(std::string& err) {
        const uint64_t dd = static_cast<uint64_t>(cfg_.hidden_size);
        const uint64_t vv = static_cast<uint64_t>(cfg_.vocab_size);
        const uint64_t qd = static_cast<uint64_t>(cfg_.attn_q_dim());
        const uint64_t kvd = static_cast<uint64_t>(cfg_.attn_kv_dim());
        const uint64_t ipr = static_cast<uint64_t>(cfg_.mamba_in_proj_rows());
        const uint64_t di = static_cast<uint64_t>(cfg_.mamba_d_inner());
        const uint64_t cd = static_cast<uint64_t>(cfg_.mamba_conv_dim());
        const uint64_t dc = static_cast<uint64_t>(cfg_.mamba_d_conv);
        const uint64_t nh = static_cast<uint64_t>(cfg_.mamba_n_heads);
        const uint64_t si = static_cast<uint64_t>(cfg_.shared_expert_intermediate);
        trunk_plan_.clear();

        // One planned matrix: gate + size off the table, allocate, record.  The pack entry
        // is looked up again right after its plan succeeded (the same lookup, non-null).
        auto plan_item = [&](const std::string& name, std::initializer_list<uint64_t> dims,
                             bool as_f32, const void** dev_out) -> bool {
            uint64_t bytes = 0;
            const bool ok = as_f32 ? pack_.f32_plan(name, dims, bytes, err)
                                   : pack_.bf16_plan(name, dims, bytes, err);
            if (!ok) return false;
            void* dev = trunk_.alloc(static_cast<size_t>(bytes), err, "'" + name + "'");
            if (dev == nullptr) return false;
            *dev_out = dev;
            trunk_plan_.push_back(PackTrunkItem{pack_.find(name), name,
                                                static_cast<uint8_t*>(dev), bytes, as_f32});
            return true;
        };

        const void* dev = nullptr;
        if (!plan_item("backbone.embeddings.weight", {vv, dd}, false, &dev)) return false;
        trunk_.trunk.embed = dev;

        // The 52 block pre-norms, one device buffer, one slice per block (block-major, what
        // C3GpuTrunkDeviceWeights.block_norms documents).  The slices are plan items; the
        // upload pass fills each slice directly, like every whole buffer's item.
        void* norms = trunk_.alloc(static_cast<size_t>(cfg_.num_blocks()) * static_cast<size_t>(dd) *
                                       sizeof(float),
                                   err, "the 52 block pre-norms");
        if (norms == nullptr) return false;
        for (int b = 0; b < cfg_.num_blocks(); ++b) {
            const std::string name = tensor_name(b, ".norm.weight");
            uint64_t bytes = 0;
            if (!pack_.f32_plan(name, {dd}, bytes, err)) return false;
            trunk_plan_.push_back(PackTrunkItem{
                pack_.find(name), name,
                static_cast<uint8_t*>(norms) +
                    static_cast<size_t>(b) * static_cast<size_t>(dd) * sizeof(float),
                bytes, true});
        }
        trunk_.trunk.block_norms = norms;

        if (!plan_item("backbone.norm_f.weight", {dd}, true, &dev)) return false;
        trunk_.trunk.final_norm = dev;
        if (!plan_item("lm_head.weight", {vv, dd}, false, &dev)) return false;
        trunk_.trunk.lm_head = dev;

        trunk_.mamba.assign(static_cast<size_t>(cfg_.num_mamba), gpu::bridge::BridgeMambaBlock{});
        trunk_.attn.assign(static_cast<size_t>(cfg_.num_attention), gpu::bridge::BridgeAttnBlock{});
        trunk_.moe.assign(static_cast<size_t>(cfg_.num_moe), gpu::bridge::BridgeMoeBlock{});
        moe_block_of_idx_.assign(static_cast<size_t>(cfg_.num_moe), -1);

        for (int b = 0; b < cfg_.num_blocks(); ++b) {
            const BlockSpec& blk = cfg_.blocks[static_cast<size_t>(b)];
            switch (blk.kind) {
            case BlockKind::MAMBA2: {
                gpu::bridge::BridgeMambaBlock& m = trunk_.mamba[static_cast<size_t>(blk.mamba_idx)];
                if (!plan_item(tensor_name(b, ".mixer.in_proj.weight"), {ipr, dd}, false,
                               &m.in_proj))
                    return false;
                if (!plan_item(tensor_name(b, ".mixer.conv1d.weight"), {cd, 1, dc}, true,
                               &m.conv_weight))
                    return false;
                if (!plan_item(tensor_name(b, ".mixer.conv1d.bias"), {cd}, true, &m.conv_bias))
                    return false;
                if (!plan_item(tensor_name(b, ".mixer.A_log"), {nh}, true, &m.a_log)) return false;
                if (!plan_item(tensor_name(b, ".mixer.dt_bias"), {nh}, true, &m.dt_bias))
                    return false;
                if (!plan_item(tensor_name(b, ".mixer.D"), {nh}, true, &m.d_skip)) return false;
                if (!plan_item(tensor_name(b, ".mixer.norm.weight"), {di}, true, &m.norm_weight))
                    return false;
                if (!plan_item(tensor_name(b, ".mixer.out_proj.weight"), {dd, di}, false,
                               &m.out_proj))
                    return false;
                break;
            }
            case BlockKind::ATTENTION: {
                gpu::bridge::BridgeAttnBlock& a = trunk_.attn[static_cast<size_t>(blk.attn_idx)];
                if (!plan_item(tensor_name(b, ".mixer.q_proj.weight"), {qd, dd}, false, &a.wq))
                    return false;
                if (!plan_item(tensor_name(b, ".mixer.k_proj.weight"), {kvd, dd}, false, &a.wk))
                    return false;
                if (!plan_item(tensor_name(b, ".mixer.v_proj.weight"), {kvd, dd}, false, &a.wv))
                    return false;
                if (!plan_item(tensor_name(b, ".mixer.o_proj.weight"), {dd, qd}, false, &a.wo))
                    return false;
                break;
            }
            case BlockKind::MOE: {
                gpu::bridge::BridgeMoeBlock& e = trunk_.moe[static_cast<size_t>(blk.moe_idx)];
                if (!plan_item(tensor_name(b, ".mixer.gate.weight"),
                               {static_cast<uint64_t>(cfg_.n_experts), dd}, false, &e.gate))
                    return false;
                if (!plan_item(tensor_name(b, ".mixer.gate.e_score_correction_bias"),
                               {static_cast<uint64_t>(cfg_.n_experts)}, true,
                               &e.e_score_correction_bias))
                    return false;
                if (!plan_item(tensor_name(b, ".mixer.shared_experts.up_proj.weight"), {si, dd},
                               false, &e.shared_up))
                    return false;
                if (!plan_item(tensor_name(b, ".mixer.shared_experts.down_proj.weight"),
                               {dd, si}, false, &e.shared_down))
                    return false;
                moe_block_of_idx_[static_cast<size_t>(blk.moe_idx)] = b;
                break;
            }
            }
        }

        trunk_.trunk.mamba = trunk_.mamba.data();
        trunk_.trunk.attn = trunk_.attn.data();
        trunk_.trunk.moe = trunk_.moe.data();
        return true;
    }

    // The pack trunk's pass 2 - the upload, in the plan's order: read + convert each
    // planned tensor exactly as bf16_bytes / f32_vec always did (bf16_bytes_entry /
    // f32_vec_entry; the plan's gates already ran), then the chunked pinned-stage copy
    // into the pass-1 allocation - the same shape the old interleaved road ran, one
    // cudaStreamSynchronize per 16 MiB chunk on the serve stream.
    bool upload_trunk_pack(std::string& err) {
        GpuUploader up;
        if (!up.init(kGpuStageBytes, stream_, err)) return false;
        for (const PackTrunkItem& it : trunk_plan_) {
            if (it.as_f32) {
                std::vector<float> v;
                if (!pack_.f32_vec_entry(*it.entry, it.name, v, err)) return false;
                if (v.size() * sizeof(float) != it.dev_bytes) {
                    err = "'" + it.name + "': the upload reads " +
                          std::to_string(v.size() * sizeof(float)) + " bytes, the plan alloc'd " +
                          std::to_string(it.dev_bytes);
                    return false;
                }
                const cudaError_t rc = up.h2d(it.dev, v.data(), it.dev_bytes);
                if (rc != cudaSuccess) {
                    err = "'" + it.name + "': the host-to-device copy failed: " +
                          cudaGetErrorString(rc);
                    return false;
                }
            } else {
                std::vector<uint8_t> raw;
                if (!pack_.bf16_bytes_entry(*it.entry, it.name, raw, err)) return false;
                if (raw.size() != it.dev_bytes) {
                    err = "'" + it.name + "': the upload reads " + std::to_string(raw.size()) +
                          " bytes, the plan alloc'd " + std::to_string(it.dev_bytes);
                    return false;
                }
                const cudaError_t rc = up.h2d(it.dev, raw.data(), raw.size());
                if (rc != cudaSuccess) {
                    err = "'" + it.name + "': the host-to-device copy failed: " +
                          cudaGetErrorString(rc);
                    return false;
                }
            }
        }
        return true;
    }

    // The pinned expert store's fill as read segments: per gid (MoE block-major, the gid
    // order the store's layout documents) the up matrix's packed rows then the down's,
    // each straight from its table entry's file offset - byte for byte the bytes
    // fill_pinned_experts_pack reads, as (file offset -> destination) pairs.  Every entry's
    // byte count is cross-checked against the store's geometry before any thread starts
    // (the read_into gate, table-only).  false with the usual one-line reasons.
    bool expert_segments(std::vector<loader::C3ReadSegment>& segs, std::string& err) {
        const uint64_t expert_bytes =
            gpu::c3_gpu_routed_expert_bytes_q4g32(cfg_.hidden_size, cfg_.moe_intermediate);
        const uint64_t up_bytes =
            quant::c3_q4g32_expert_up_bytes(cfg_.hidden_size, cfg_.moe_intermediate);
        if (gpu::bridge::c3_gpu_bridge_expert_bytes(eng_) != static_cast<size_t>(expert_bytes)) {
            err = "the pinned expert store: one expert is " +
                  std::to_string(gpu::bridge::c3_gpu_bridge_expert_bytes(eng_)) +
                  " bytes, not the " + std::to_string(expert_bytes) +
                  " the pack's Q4G32 shape says";
            return false;
        }
        segs.reserve(static_cast<size_t>(cfg_.num_moe) * static_cast<size_t>(cfg_.n_experts) * 2);
        for (int m = 0; m < cfg_.num_moe; ++m) {
            const int b = moe_block_of_idx_[static_cast<size_t>(m)];
            for (int e = 0; e < cfg_.n_experts; ++e) {
                const int gid = gpu::c3_gpu_expert_gid(m, e, cfg_.n_experts);
                uint8_t* dst = gpu::bridge::c3_gpu_bridge_pinned_expert_bytes(eng_, gid);
                if (dst == nullptr) {
                    err = "the pinned expert store: gid " + std::to_string(gid) +
                          " is out of range";
                    return false;
                }
                const std::string ex = tensor_name(b, ".mixer.experts.") + std::to_string(e);
                const quant::C3Q4PackEntry* up = pack_.find(ex + ".up_proj.weight");
                if (up == nullptr) {
                    err = "'" + ex + ".up_proj.weight': no tensor in the pack";
                    return false;
                }
                if (up->data_bytes != up_bytes) {
                    err = "'" + ex + ".up_proj.weight': the pack holds " +
                          std::to_string(up->data_bytes) + " bytes, the slot wants " +
                          std::to_string(up_bytes);
                    return false;
                }
                const quant::C3Q4PackEntry* down = pack_.find(ex + ".down_proj.weight");
                if (down == nullptr) {
                    err = "'" + ex + ".down_proj.weight': no tensor in the pack";
                    return false;
                }
                if (down->data_bytes != expert_bytes - up_bytes) {
                    err = "'" + ex + ".down_proj.weight': the pack holds " +
                          std::to_string(down->data_bytes) + " bytes, the slot wants " +
                          std::to_string(expert_bytes - up_bytes);
                    return false;
                }
                segs.push_back({up->data_offset, dst, up_bytes});
                segs.push_back({down->data_offset, dst + up_bytes, expert_bytes - up_bytes});
            }
        }
        return true;
    }

    // The load tail, overlapped: the pack's expert bytes (~15.4 GiB) fill the pinned store
    // through the parallel chunked pread reader on a helper thread (read_segments spawns
    // and joins its own workers inside) while THIS thread uploads the trunk plan (the
    // GpuUploader's pinned stage, the same chunked copies as always).  The two roads share
    // the pack's one fd harmlessly (pread takes an explicit offset) and touch disjoint
    // memory: the store is plain host RAM nothing reads until the first decode, the trunk
    // rides stream_.  The helper joins, the stream syncs, and the first error of either
    // side fails the load with its own one-line reason.  Where the parallel road does not
    // exist (Windows), the old sequential order runs: the upload, then the fill.
    bool load_tail_pack(std::string& err) {
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<loader::C3ReadSegment> segs;
        if (!expert_segments(segs, err)) return false;
        uint64_t fill_bytes = 0;
        for (const loader::C3ReadSegment& s : segs) fill_bytes += s.bytes;
#if !defined(_WIN32)
        if (!segs.empty()) {
            std::string fill_err;
            std::thread filler([&]() {
                std::string e;
                pack_.read_segments(segs, e);
                fill_err = std::move(e);
            });
            const bool up_ok = upload_trunk_pack(err);  // this thread's road, overlapped
            filler.join();
            if (!up_ok) return false;
            if (!fill_err.empty()) {
                err = fill_err;
                return false;
            }
            const unsigned hw = std::thread::hardware_concurrency();
            const unsigned width = std::min(hw == 0 ? 1u : hw, 8u);
            const double secs =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            char buf[192];
            std::snprintf(buf, sizeof buf,
                          "gpu: pack fill: %.2f GiB of experts in %.1fs (%u readers), "
                          "the trunk upload overlapped",
                          static_cast<double>(fill_bytes) / (1024.0 * 1024.0 * 1024.0), secs,
                          width);
            log_line(buf);
            const cudaError_t rc = cudaStreamSynchronize(stream_);
            if (rc != cudaSuccess) {
                err = std::string("the trunk upload's stream sync failed: ") +
                      cudaGetErrorString(cudaGetLastError());
                return false;
            }
            return true;
        }
#endif
        (void)fill_bytes;
        if (!upload_trunk_pack(err)) return false;
        if (!fill_pinned_experts_pack(err)) return false;
        return true;
    }

    // The expert pool: the card's free VRAM after the trunk is up, minus the KV planes the
    // config sizes, the per-slot Mamba-2 states, the scratch/workspace allowance and the
    // plan's reserve, in whole experts - the plan's resident_experts, measured where it can
    // be.  --vram-experts-mb caps the count when given (0 empties the pool).
    bool compute_resident_slots(double vram_experts_mb, long long vram_reserve_mib, int& resident,
                                std::string& err) {
        size_t free_b = 0, total_b = 0;
        const cudaError_t rc = cudaMemGetInfo(&free_b, &total_b);
        if (rc != cudaSuccess) {
            err = std::string("cudaMemGetInfo: ") + cudaGetErrorString(rc);
            return false;
        }
        // One expert's bytes in the serve's storage dtype (the checkpoint's BF16, or the
        // pack's Q4G32) - the pool slot's stride and the pinned store's per-expert stride.
        expert_bytes_ = gpu::c3_gpu_routed_expert_bytes_of(expert_dtype_, cfg_.hidden_size,
                                                           cfg_.moe_intermediate);
        // The KV the pool planning subtracts: the ACTIVE dtype's rate at the FIRST tier
        // (elastic plans the 16K rung and lets the ladder buy more later; static plans the
        // whole ceiling - today's shape).
        const long long kv_tier = c3plan::kv_initial_tier(elastic_kv_, kv_cap_);
        kv_bytes_ = c3_kv_bytes_per_token(kv_dtype_) * static_cast<uint64_t>(kv_tier) *
                    static_cast<uint64_t>(n_slots_);
        state_bytes_ = c3plan::MAMBA2_STATE_BYTES_PER_SLOT * static_cast<uint64_t>(n_slots_);
        // cudaMemGetInfo() is called AFTER trunk_ is already allocated on device, so do not subtract trunk_.bytes twice.
        // The pool arithmetic as a lambda: the ask's scratch and the default's scratch run
        // the same shape, so the fallback compares like with like.
        const uint64_t int_max = static_cast<uint64_t>(std::numeric_limits<int>::max());
        const uint64_t reserve_bytes = vram_reserve_mib >= 0
                                           ? static_cast<uint64_t>(vram_reserve_mib) << 20
                                           : kGpuVramReserveBytes;
        const int total = cfg_.num_moe * cfg_.n_experts;
        const auto slots_for = [&](uint64_t scratch) -> int {
            const uint64_t fixed = kv_bytes_ + state_bytes_ + scratch + reserve_bytes;
            uint64_t room = 0;
            if (static_cast<uint64_t>(free_b) > fixed) room = static_cast<uint64_t>(free_b) - fixed;
            uint64_t slots = room / expert_bytes_;
            if (slots > int_max) slots = int_max;
            int count = static_cast<int>(slots);
            if (count > total) count = total;
            return count;
        };
        int count = slots_for(c3plan::c3_serve_scratch_bytes(prefill_chunk_ask_));
        // The --prefill-chunk fallback: 1024 keeps serving only when its pool holds at
        // least the floor share of the 512 plan's pool (why 90: docs/CASCADE3.md).  Never
        // a startup failure - on a miss the serve falls back and says so in one line.
        if (prefill_chunk_ask_ != c3plan::kC3PrefillChunkDefault) {
            const int pool_def =
                slots_for(c3plan::c3_serve_scratch_bytes(c3plan::kC3PrefillChunkDefault));
            if (c3plan::pick_prefill_chunk(pool_def, count) != prefill_chunk_ask_) {
                char buf[256];
                std::snprintf(buf, sizeof buf,
                              "gpu: --prefill-chunk %d would leave the expert pool at %d slots "
                              "(512's plan holds %d); serving with 512 (%d slots)",
                              prefill_chunk_ask_, count, pool_def, pool_def);
                log_line(buf);
                prefill_chunk_serve_ = c3plan::kC3PrefillChunkDefault;
                count = pool_def;  // serve on the 512 plan's pool: the bigger scratch's VRAM goes back
            }
        }
        // --vram-reserve-mib that leaves no room for a single expert: refuse before the pool
        // is built (the person named the number, so the sentence names it and the card).
        // Without the option the start is exactly as it was: an empty room fails later, at
        // the warmup, the way it always did.
        if (vram_reserve_mib >= 0 &&
            slots_for(c3plan::c3_serve_scratch_bytes(prefill_chunk_serve_)) == 0) {
            char buf[256];
            std::snprintf(buf, sizeof buf,
                          "--vram-reserve-mib %lld leaves no room for a routed expert: the card "
                          "has %.0f MiB free after the trunk and one expert needs %.2f MiB; "
                          "lower the reserve",
                          vram_reserve_mib, static_cast<double>(free_b) / (1024.0 * 1024.0),
                          static_cast<double>(expert_bytes_) / (1024.0 * 1024.0));
            err = buf;
            return false;
        }
        if (vram_experts_mb >= 0.0) {
            const uint64_t budget = static_cast<uint64_t>(vram_experts_mb * 1024.0 * 1024.0);
            const int by_budget = static_cast<int>(std::min<uint64_t>(budget / expert_bytes_, int_max));
            if (by_budget < count) count = by_budget;
        }
        resident = count;
        pool_bytes_ = static_cast<uint64_t>(count) * expert_bytes_;
        // The largest prompt this plan can hold on this card (the steady-state bound: the
        // pool gives way first, so the growth transient is strictly looser).  Printed when
        // it is below --ctx: the field's failure mode, visible before the first long prompt.
        if (elastic_kv_) {
            const long long holdable = c3plan::largest_holdable_tokens(
                free_b, state_bytes_, c3plan::c3_serve_scratch_bytes(prefill_chunk_serve_),
                reserve_bytes, c3_kv_bytes_per_token(kv_dtype_), n_slots_, kv_cap_);
            if (holdable < static_cast<long long>(kv_cap_)) {
                char buf[192];
                std::snprintf(buf, sizeof buf,
                              "gpu: this plan holds prompts to %lld tokens (--ctx %d; past it the "
                              "KV ladder's next rung cannot fit and requests fail)",
                              holdable, kv_cap_);
                log_line(buf);
            }
        }
        return true;
    }

    bool init_engine(int resident, std::string& err) {
        gpu::C3GpuConfig gcfg;
        gcfg.n_slots = n_slots_;
        gcfg.kv_capacity = kv_cap_;
        gcfg.expert_dtype = expert_dtype_;
        gcfg.kv_dtype = kv_dtype_;
        gcfg.elastic_kv = elastic_kv_;
        gcfg.prefill_chunk_tokens = prefill_chunk_serve_;  // the served chunk (the fallback's survivor)
        gcfg.block_kinds.reserve(static_cast<size_t>(cfg_.num_blocks()));
        for (const BlockSpec& b : cfg_.blocks) gcfg.block_kinds.push_back(b.kind);
        std::string gerr;
        eng_ = gpu::bridge::c3_gpu_bridge_init(gcfg, resident, stream_, gerr);
        if (eng_ == nullptr) {
            err = "the gpu engine: " + gerr;
            return false;
        }
        gpu::bridge::c3_gpu_bridge_attach_weights(eng_, trunk_.trunk);
        prefill_chunk_cap_ = gpu::bridge::c3_gpu_bridge_prefill_chunk_max(eng_);
        if (prefill_chunk_serve_ > prefill_chunk_cap_)
            prefill_chunk_serve_ = prefill_chunk_cap_;
        return true;
    }

    // One routed expert matrix (up or down) into the pinned store slot the engine handed
    // out: BF16 ships as raw bits, an F32 tensor converts, round to nearest even.
    bool copy_expert_matrix(const std::string& name, size_t elems, uint8_t* dst,
                            std::vector<uint8_t>& buf, std::string& err) {
        if (!src_.bytes(name, buf, err)) {
            err = "'" + name + "': " + err;
            return false;
        }
        if (buf.size() == elems * 2u) {
            std::memcpy(dst, buf.data(), buf.size());
            return true;
        }
        if (buf.size() == elems * 4u) {
            for (size_t i = 0; i < elems; ++i) {
                const uint16_t h = c3_f32_to_bf16_rne(c3_sf_le_f32(buf.data() + i * 4));
                dst[i * 2] = static_cast<uint8_t>(h & 0xffu);
                dst[i * 2 + 1] = static_cast<uint8_t>(h >> 8);
            }
            return true;
        }
        err = "'" + name + "': " + std::to_string(buf.size()) + " bytes is neither " +
              std::to_string(elems * 2u) + " (BF16) nor " + std::to_string(elems * 4u) + " (F32)";
        return false;
    }

    // The whole routed set, byte by byte, into the pinned store: up first, then down, the
    // layout c3_gpu_routed_expert_bytes documents and decode_step's offsets assume.
    bool fill_pinned_experts(std::string& err) {
        if (pack_mode_) return fill_pinned_experts_pack(err);
        const size_t expert_bytes = gpu::bridge::c3_gpu_bridge_expert_bytes(eng_);
        const size_t up_bytes =
            static_cast<size_t>(cfg_.moe_intermediate) * static_cast<size_t>(cfg_.hidden_size) * 2u;
        const size_t up_elems =
            static_cast<size_t>(cfg_.moe_intermediate) * static_cast<size_t>(cfg_.hidden_size);
        if (expert_bytes != up_bytes * 2u) {
            err = "the pinned expert store: one expert is " + std::to_string(expert_bytes) +
                  " bytes, not the " + std::to_string(up_bytes * 2u) + " the geometry says";
            return false;
        }
        std::vector<uint8_t> buf;
        for (int m = 0; m < cfg_.num_moe; ++m) {
            const int b = moe_block_of_idx_[static_cast<size_t>(m)];
            for (int e = 0; e < cfg_.n_experts; ++e) {
                const int gid = gpu::c3_gpu_expert_gid(m, e, cfg_.n_experts);
                uint8_t* dst = gpu::bridge::c3_gpu_bridge_pinned_expert_bytes(eng_, gid);
                if (dst == nullptr) {
                    err = "the pinned expert store: gid " + std::to_string(gid) + " is out of range";
                    return false;
                }
                const std::string ex = tensor_name(b, ".mixer.experts.") + std::to_string(e);
                if (!copy_expert_matrix(ex + ".up_proj.weight", up_elems, dst, buf, err))
                    return false;
                if (!copy_expert_matrix(ex + ".down_proj.weight", up_elems, dst + up_bytes, buf, err))
                    return false;
            }
            if ((m + 1) % 8 == 0 || m + 1 == cfg_.num_moe) {
                char buf2[96];
                std::snprintf(buf2, sizeof buf2, "gpu: pinned experts %d/%d",
                              (m + 1) * cfg_.n_experts, cfg_.num_moe * cfg_.n_experts);
                log_line(buf2);
            }
        }
        return true;
    }

    // The whole routed set from the pack, byte by byte, as stored: the up matrix's packed
    // rows then the down matrix's, the layout quant::c3_q4g32_expert_bytes documents and
    // decode_step's Q4G32 offsets assume.  No conversion anywhere - the Q4G32 bytes go
    // straight from the file into the pinned store.
    bool fill_pinned_experts_pack(std::string& err) {
        const uint64_t expert_bytes =
            gpu::c3_gpu_routed_expert_bytes_q4g32(cfg_.hidden_size, cfg_.moe_intermediate);
        const uint64_t up_bytes =
            quant::c3_q4g32_expert_up_bytes(cfg_.hidden_size, cfg_.moe_intermediate);
        if (gpu::bridge::c3_gpu_bridge_expert_bytes(eng_) != static_cast<size_t>(expert_bytes)) {
            err = "the pinned expert store: one expert is " +
                  std::to_string(gpu::bridge::c3_gpu_bridge_expert_bytes(eng_)) +
                  " bytes, not the " + std::to_string(expert_bytes) +
                  " the pack's Q4G32 shape says";
            return false;
        }
        for (int m = 0; m < cfg_.num_moe; ++m) {
            const int b = moe_block_of_idx_[static_cast<size_t>(m)];
            for (int e = 0; e < cfg_.n_experts; ++e) {
                const int gid = gpu::c3_gpu_expert_gid(m, e, cfg_.n_experts);
                uint8_t* dst = gpu::bridge::c3_gpu_bridge_pinned_expert_bytes(eng_, gid);
                if (dst == nullptr) {
                    err = "the pinned expert store: gid " + std::to_string(gid) + " is out of range";
                    return false;
                }
                const std::string ex = tensor_name(b, ".mixer.experts.") + std::to_string(e);
                if (!pack_.read_into(ex + ".up_proj.weight", dst, static_cast<size_t>(up_bytes), err))
                    return false;
                if (!pack_.read_into(ex + ".down_proj.weight", dst + up_bytes,
                                     static_cast<size_t>(expert_bytes - up_bytes), err))
                    return false;
            }
            if ((m + 1) % 8 == 0 || m + 1 == cfg_.num_moe) {
                char buf2[96];
                std::snprintf(buf2, sizeof buf2, "gpu: pinned experts %d/%d",
                              (m + 1) * cfg_.n_experts, cfg_.num_moe * cfg_.n_experts);
                log_line(buf2);
            }
        }
        return true;
    }

    bool reset_slot_(int slot, std::string& err) {
        const int rc = gpu::bridge::c3_gpu_bridge_reset_slot(eng_, slot, stream_);
        if (rc != 0) {
            err = "gpu reset_slot: " + std::string(cudaGetErrorString(static_cast<cudaError_t>(rc)));
            if (c3_gpu_fatal_text(err)) c3_die_gpu_fatal(err);
            slot_dirty_[static_cast<size_t>(slot)] = 1;  // the zeroing may have half-run
            return false;
        }
        // A reset leaves the slot exactly at its bookkeeping (zero state, kv_pos 0): clean.
        slot_dirty_[static_cast<size_t>(slot)] = 0;
        return true;
    }

    // The way out of a prompt that failed.  A chunk without logits is never looked at, so when
    // the last row is not finite, the checkpoint taken on the way (or the one the prompt started
    // from) may hold the state that did it.  A retry would start from it and be refused again,
    // and the next stash would copy it to the host.  So everything this prompt could start from
    // goes, and the retry reads from token 0.  Any other error keeps the checkpoints.  Always
    // returns false, the request's own answer.
    bool refuse_prompt_(const std::vector<int>& prompt, const std::string& err) {
        if (err != "non_finite_logits") return false;
        const size_t n_ring = clear_ring_();
        const size_t n_host = c3_host_snap_drop_prefixes(host_snaps_, prompt);
        std::fprintf(stderr, "[c3] prefix_cache: the prompt ended in a non-finite row: %zu "
                             "checkpoint(s) and %zu host snapshot(s) dropped\n", n_ring, n_host);
        return false;
    }

    // Drops every ring entry of the slot and hands their buffer pairs back; how many went.
    size_t clear_ring_() {
        const size_t slot = static_cast<size_t>(cur_slot_);
        const size_t n = slot_rings_[slot].entries.size();
        for (const C3PrefixRingEntry& e : slot_rings_[slot].entries)
            ckpt_pools_[slot].free_pairs.push_back(e.tag);
        slot_rings_[slot].entries.clear();
        return n;
    }

    // Drops the ring entries of the slot that are no strict prefix of the prompt (the KV-plane
    // provenance rule, c3_prefix_cache.hpp) and hands their buffer pairs back.
    void prune_ring_(const std::vector<int>& prompt) {
        const size_t slot = static_cast<size_t>(cur_slot_);
        std::vector<size_t> pruned;
        c3_ring_prune(slot_rings_[slot], prompt, &pruned);
        for (const size_t tag : pruned) ckpt_pools_[slot].free_pairs.push_back(tag);
    }

    // ---- the per-slot prompt-prefix checkpoints (device side, the multi-checkpoint ring) ----
    //
    // Bookkeeping (the ring's tokens + kv_pos) here; the Mamba-2 floats in each slot's pool of
    // device buffer pairs (up to kC3PrefixRingCapacity pairs per slot, n_mamba x
    // kConvStatePerSlot and n_mamba x kSsmStatePerSlot floats, ~47.6 MiB a pair), caller-owned
    // like the trunk's mirrors so the engine's vram_bytes and the plan check stay untouched.
    // A save copies the slot's pools into the entry's pair (device to device, sub-millisecond);
    // evicted and pruned entries hand their pair back via the free list for the slot's next
    // save, and the destructor frees every pair.

    // A free device buffer pair for the slot's next save: off the free list when one waits,
    // else a fresh cudaMalloc'd pair - or, at pool capacity with nothing free, the ring's LRU
    // entry's pair (the ring is evicted here so the pool never exceeds the ring capacity).
    // *was_oom (nullable) says the fresh alloc ran out of memory - the final save's road
    // branches on it (F6); the interior save ignores it.
    bool take_ckpt_pair_(size_t& pair_out, std::string& err, bool* was_oom = nullptr) {
        const size_t slot = static_cast<size_t>(cur_slot_);
        if (was_oom != nullptr) *was_oom = false;
        CkptPool& pool = ckpt_pools_[slot];
        if (!pool.free_pairs.empty()) {
            pair_out = pool.free_pairs.back();
            pool.free_pairs.pop_back();
            return true;
        }
        if (pool.conv.size() < kC3PrefixRingCapacity) {
            const size_t conv_bytes = static_cast<size_t>(cfg_.num_mamba) *
                                      static_cast<size_t>(C3Mamba2Dims::kConvStatePerSlot) *
                                      sizeof(float);
            const size_t ssm_bytes = static_cast<size_t>(cfg_.num_mamba) *
                                     static_cast<size_t>(C3Mamba2Dims::kSsmStatePerSlot) *
                                     sizeof(float);
            float* conv = nullptr;
            float* ssm = nullptr;
            cudaError_t rc = cudaMalloc(&conv, conv_bytes);
            if (rc == cudaSuccess) rc = cudaMalloc(&ssm, ssm_bytes);
            if (rc != cudaSuccess) {
                if (conv != nullptr) cudaFree(conv);
                if (ssm != nullptr) cudaFree(ssm);
                cudaGetLastError();  // the failed malloc's sticky last-error: the caller
                                     // handles the skip (it only logs), so the next
                                     // healthy launch must not report it
                if (was_oom != nullptr) *was_oom = true;
                err = std::string("gpu prefix-cache checkpoint alloc: ") +
                      cudaGetErrorString(rc);
                return false;
            }
            pool.conv.push_back(conv);
            pool.ssm.push_back(ssm);
            pair_out = pool.conv.size() - 1;
            return true;
        }
        size_t evicted = kC3PrefixRingNoTag;
        if (!c3_ring_evict_lru(slot_rings_[slot], &evicted)) {
            // unreachable: a full pool with nothing free means the ring is full
            err = "gpu prefix-cache: no checkpoint to evict for the slot's next save";
            return false;
        }
        pair_out = evicted;
        return true;
    }

    bool save_slot_checkpoint_(const std::vector<int>& tokens, std::string& err) {
        const size_t slot = static_cast<size_t>(cur_slot_);
        size_t pair = 0;
        bool was_oom = false;
        bool have_pair = take_ckpt_pair_(pair, err, &was_oom);
        if (!have_pair) {
            if (c3_gpu_fatal_text(err)) c3_die_gpu_fatal(err);
            // F6: the prompt was read to its end - the client's tokens are already good - so
            // an out-of-memory pair allocation must not fail the request.  The shared
            // decision (c3_prefix_cache.hpp): reuse the oldest saved state of the same slot,
            // or skip the save with one log line; every other error keeps its road.
            const auto decision = c3_ckpt_pair_failure_decision(
                true, was_oom, !slot_rings_[slot].entries.empty());
            if (decision == C3CkptPairDecision::ReuseOldest) {
                size_t dropped = kC3PrefixRingNoTag;
                if (c3_ring_evict_lru(slot_rings_[slot], &dropped)) {
                    ckpt_pools_[slot].free_pairs.push_back(dropped);
                    std::fprintf(stderr, "[c3] prefix_cache: turn checkpoint reuses the oldest "
                                         "saved state of the slot (the pair alloc ran out of "
                                         "memory)\n");
                    have_pair = take_ckpt_pair_(pair, err);  // the freed pair is on the free list
                }
            }
            if (!have_pair) {
                if (decision == C3CkptPairDecision::Fail) return false;
                std::fprintf(stderr, "[c3] prefix_cache: turn checkpoint skipped: %s\n",
                             err.c_str());
                return true;  // the request is answered; the next turn re-reads more, but correctly
            }
        }
        float* conv = ckpt_pools_[slot].conv[pair];
        float* ssm = ckpt_pools_[slot].ssm[pair];
        int rc = gpu::bridge::c3_gpu_bridge_save_slot_states(eng_, cur_slot_, conv, ssm, stream_);
        if (rc != 0) {
            err = std::string("gpu prefix-cache save: ") +
                  cudaGetErrorString(static_cast<cudaError_t>(rc));
            if (c3_gpu_fatal_text(err)) c3_die_gpu_fatal(err);
            ckpt_pools_[slot].free_pairs.push_back(pair);  // the save failed: the pair stays free
            return false;
        }
        size_t evicted = kC3PrefixRingNoTag;
        c3_ring_save(slot_rings_[slot], tokens,
                     gpu::bridge::c3_gpu_bridge_kv_pos(eng_, cur_slot_), pair, &evicted);
        if (evicted != kC3PrefixRingNoTag) ckpt_pools_[slot].free_pairs.push_back(evicted);
        return true;
    }

    // The prefill's one interior checkpoint (kC3CheckpointGrid), called from the chunked road's
    // chunk loop when it reaches the prompt's last grid point.  Best effort throughout - the
    // interior checkpoint is an optimization the client never asked for, unlike the final save
    // above whose contract stays fatal - so a full ring (no interior entry to replace: the slot's
    // turn checkpoints keep their pairs) or a failed save is logged and the prefill goes on.
    //
    // What a mid-prefill save sees (verified): c3_gpu_bridge_save_slot_states enqueues its D2D
    // copies on the serve stream and returns with the stream synchronized, so every chunk
    // enqueued so far has completed and the captured conv/SSM is exactly prompt[0, g)'s state;
    // kv_pos is the host scalar prefill_chunk advances per call, g at this boundary - no extra
    // sync, no readback.  The reused interior pair is overwritten in place (the old interior
    // state is dead either way: on the hit road the restore copied it into the live slot and
    // completed before this prefill ran).
    void save_interior_checkpoint_(const std::vector<int>& tokens) {
        const size_t slot = static_cast<size_t>(cur_slot_);
        C3PrefixRing& ring = slot_rings_[slot];
        size_t pair = kC3PrefixRingNoTag;
        for (const C3PrefixRingEntry& e : ring.entries)
            if (e.interior) pair = e.tag;  // the interior save overwrites the same pair
        if (pair == kC3PrefixRingNoTag) {
            if (ring.entries.size() >= kC3PrefixRingCapacity) {
                std::fprintf(stderr, "[c3] prefix_cache: interior checkpoint skipped: the slot's "
                                     "checkpoint ring is full\n");
                return;
            }
            std::string alloc_err;
            if (!take_ckpt_pair_(pair, alloc_err)) {
                if (c3_gpu_fatal_text(alloc_err)) c3_die_gpu_fatal(alloc_err);
                // The interior save never evicts a turn checkpoint: the shared decision's
                // final_save=false road (c3_prefix_cache.hpp) is Skip - the log line and on.
                std::fprintf(stderr, "[c3] prefix_cache: interior checkpoint skipped: %s\n",
                             alloc_err.c_str());
                return;
            }
        }
        const int rc = gpu::bridge::c3_gpu_bridge_save_slot_states(
            eng_, cur_slot_, ckpt_pools_[slot].conv[pair], ckpt_pools_[slot].ssm[pair], stream_);
        if (rc != 0) {
            const std::string save_err = std::string("gpu prefix-cache save: ") +
                                         cudaGetErrorString(static_cast<cudaError_t>(rc));
            if (c3_gpu_fatal_text(save_err)) c3_die_gpu_fatal(save_err);
            std::fprintf(stderr, "[c3] prefix_cache: interior checkpoint skipped: %s\n",
                         cudaGetErrorString(static_cast<cudaError_t>(rc)));
            // The reused pair may have lost its bytes to the failed copy: the entry cannot
            // survive it.  A fresh pair (no interior entry existed) was never ring-referenced.
            size_t dropped = kC3PrefixRingNoTag;
            if (c3_ring_drop_interior(ring, &dropped))
                ckpt_pools_[slot].free_pairs.push_back(dropped);
            else
                ckpt_pools_[slot].free_pairs.push_back(pair);
            return;
        }
        size_t evicted = kC3PrefixRingNoTag;
        const size_t idx =
            c3_ring_save_interior(ring, tokens,
                                  gpu::bridge::c3_gpu_bridge_kv_pos(eng_, cur_slot_), pair,
                                  &evicted);
        if (evicted != kC3PrefixRingNoTag) ckpt_pools_[slot].free_pairs.push_back(evicted);
        if (idx == kC3PrefixRingNoTag)  // defensive: the save was skipped, recycle the fresh pair
            ckpt_pools_[slot].free_pairs.push_back(pair);
    }

    // ---- the host-RAM conversation snapshot cache (c3_host_snap_cache.hpp) ----

    // Parks the slot's conversation before its state is overwritten (a ring miss, or a hit far
    // back in the conversation): the KV once, up to the longest boundary that may be trusted,
    // and the Mamba-2 state of (a) the live end - the prompt plus the fed generated tokens,
    // straight out of the pools - and (b) the ring's checkpoints, out of their device pairs
    // (every ring entry's tokens are a beginning of the live stream, so the planes still hold
    // its rows).  (b) is the safety net for a next prompt that re-tokenizes the previous reply
    // differently: the prompt boundary it diverges past is then the only sound reuse left.
    // keep: the parked conversation the request itself is about to start from (0: none).
    // Best effort throughout - a refused or failed stash is logged and skipped, never a failure
    // source.
    void stash_host_snaps_(uint64_t keep) {
        if (snap_budget_bytes_ == 0) return;
        const size_t slot = static_cast<size_t>(cur_slot_);
        const int kv_pos = gpu::bridge::c3_gpu_bridge_kv_pos(eng_, cur_slot_);
        const std::vector<int>& stream = live_tokens_[slot];
        // F3: the lengths alone cannot see a half-advanced step (the Mamba-2 state moved
        // forward while kv_pos and live_tokens_ stayed put) - the slot's dirty flag is what
        // refuses that state.  The other refusals stay silent (as before); a dirty refusal
        // says so, so an operator can see why a stash went missing.
        const bool live = c3_host_snap_live_eligible(kv_pos, stream.size(), slot_dirty_[slot] != 0,
                                                     c3_host_snap_need(kv_pos, 1, kv_dtype_),
                                                     snap_budget_bytes_);
        if (!live && kv_pos > 0 && stream.size() == static_cast<size_t>(kv_pos) &&
            slot_dirty_[slot] != 0)
            std::fprintf(stderr, "[c3] prefix_cache: host_snap stash skipped: the slot's state "
                                 "is dirty after a failed step\n");
        std::vector<int> held;
        if (live) held.push_back(kv_pos);
        for (const C3PrefixRingEntry& e : slot_rings_[slot].entries)
            if (e.ck.valid && c3_host_snap_begins(e.ck.tokens, stream)) held.push_back(e.ck.kv_pos);

        C3HostSnapRoom room;
        room.budget_bytes = snap_budget_bytes_;
        room.keep = keep;
        if (const auto free_now = strata::core::available_host_bytes())
            room.host_bytes = *free_now > kC3HostSnapRamFloor
                                  ? static_cast<size_t>(*free_now - kC3HostSnapRamFloor)
                                  : 0;
        const auto t0 = std::chrono::steady_clock::now();
        std::string why;
        C3HostSnapPark st = C3HostSnapPark::NoRoom;
        try {
            st = c3_host_snap_park(
                host_snaps_, stream, std::move(held),
                static_cast<int>(c3_ring_last_prompt(slot_rings_[slot])), kv_dtype_,
                mamba_conv_bytes_(), room,
                [&](uint8_t* dst, int upto) {
                    const int rc = gpu::bridge::c3_gpu_bridge_save_slot_kv_prefix(
                        eng_, cur_slot_, dst, upto, stream_);
                    return stash_copied_(rc, why);
                },
                [&](int at, uint8_t* conv, uint8_t* ssm) {
                    if (live && at == kv_pos) {
                        const int rc = gpu::bridge::c3_gpu_bridge_save_slot_states_host(
                            eng_, cur_slot_, reinterpret_cast<float*>(conv),
                            reinterpret_cast<float*>(ssm), stream_);
                        return stash_copied_(rc, why);
                    }
                    return stash_copied_(copy_pair_to_host_(slot, at, conv, ssm), why);
                });
        } catch (const std::bad_alloc&) {
            why = "the computer has no memory for it";
        }
        if (st == C3HostSnapPark::Nothing) return;
        if (st != C3HostSnapPark::Parked) {
            if (why.empty()) why = "it does not fit the budget or the free RAM";
            std::fprintf(stderr, "[c3] prefix_cache: host_snap stash skipped: %s\n", why.c_str());
            return;
        }
        const C3HostSnap& e = host_snaps_.entries.back();
        std::fprintf(stderr,
                     "[c3] prefix_cache: host_snap saved %d tokens (%.1f MiB) in %.1f ms, %zu "
                     "mark(s); %zu conversation(s) parked, %.0f of %.0f MiB\n",
                     e.kv_pos, static_cast<double>(c3_host_snap_entry_bytes(e)) / (1024.0 * 1024.0),
                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                         .count(),
                     e.marks.size(), host_snaps_.entries.size(),
                     static_cast<double>(host_snaps_.bytes) / (1024.0 * 1024.0),
                     static_cast<double>(snap_budget_bytes_) / (1024.0 * 1024.0));
    }

    // The Mamba-2 state of the ring's checkpoint at this position, out of its device pair.
    int copy_pair_to_host_(size_t slot, int at, uint8_t* conv, uint8_t* ssm) {
        const CkptPool& pool = ckpt_pools_[slot];
        for (const C3PrefixRingEntry& e : slot_rings_[slot].entries) {
            if (!e.ck.valid || e.ck.kv_pos != at || e.tag >= pool.conv.size() ||
                e.tag >= pool.ssm.size())
                continue;
            cudaError_t rc = cudaMemcpyAsync(conv, pool.conv[e.tag], mamba_conv_bytes_(),
                                             cudaMemcpyDeviceToHost, stream_);
            if (rc == cudaSuccess)
                rc = cudaMemcpyAsync(ssm, pool.ssm[e.tag], mamba_ssm_bytes_(),
                                     cudaMemcpyDeviceToHost, stream_);
            if (rc == cudaSuccess) rc = cudaStreamSynchronize(stream_);
            return static_cast<int>(rc);
        }
        return static_cast<int>(cudaErrorInvalidValue);
    }

    // One copy of a stash: true when it worked.  Otherwise the stash is only skipped, so the
    // next launch must not report its error; a fatal one ends the engine here.
    bool stash_copied_(int rc, std::string& why) {
        if (rc == 0) return true;
        cudaGetLastError();
        why = std::string("gpu host-snap save: ") + cudaGetErrorString(static_cast<cudaError_t>(rc));
        if (c3_gpu_fatal_text(why)) c3_die_gpu_fatal(why);
        return false;
    }

    // The host-hit restore: the snapshot's Mamba-2 halves and its KV prefix [0, reuse) come
    // back H2D, then the KV position rewinds to the boundary.  The old two-step road could
    // fail between its halves and leave the slot neither the snapshot nor the reset state
    // (the full prefill would build on the snapshot's Mamba-2 state - silently wrong
    // output); the engine-level all-or-nothing wrapper (F4) re-zeroes on every failure way
    // out.  The host-snapshot restore's status: 0 = the snapshot is back (the slot is
    // clean); 1 = the restore failed but the slot is back at the reset state - the caller
    // logs and falls through to the full prefill (the cache stays a non-failure source);
    // 2 = the engine's re-zero failed too, the slot is neither the snapshot nor the reset
    // state - the caller fails the request and the slot is marked dirty.  A fatal error
    // ends the engine at the fatal check below before any road is chosen.
    int restore_host_snap_(size_t idx, size_t mark, std::string& err) {
        const C3HostSnap& snap = host_snaps_.entries[idx];
        const C3HostSnapMark& at = snap.marks[mark];
        // A snapshot is never converted between dtypes: a mismatch is a miss (the entry
        // stays evictable; the caller falls through to a full prefill).
        if (snap.kv_dtype != kv_dtype_) {
            err = std::string("gpu host-snap restore: the snapshot's KV dtype ") +
                  kv_dtype_name(snap.kv_dtype) + " is not the engine's " + kv_dtype_name(kv_dtype_);
            return 1;
        }
        int first_err = 0;
        const int st = gpu::bridge::c3_gpu_bridge_restore_host_snap_slot(
            eng_, cur_slot_, at.conv.data(), at.ssm.data(), snap.kv.data(), at.kv_pos, stream_,
            &first_err, snap.kv_pos);
        if (st == 0) {
            // The snapshot's exact [0, reuse) state is back: the slot is known clean again.
            slot_dirty_[static_cast<size_t>(cur_slot_)] = 0;
            return 0;
        }
        err = std::string("gpu host-snap restore: ") +
              cudaGetErrorString(static_cast<cudaError_t>(first_err));
        if (c3_gpu_fatal_text(err)) c3_die_gpu_fatal(err);
        if (st > 0) {
            // The engine's re-zero failed too: the slot is neither the snapshot nor the
            // reset state - a full prefill must not start on it, the request fails.
            slot_dirty_[static_cast<size_t>(cur_slot_)] = 1;
            err += " (the engine's re-zero failed too: the slot is neither the snapshot nor "
                   "the reset state)";
            return 2;
        }
        // st < 0: the engine re-zeroed - the slot is at the reset state; the caller falls
        // through to the full prefill (the state is dirty until that prefill completes).
        slot_dirty_[static_cast<size_t>(cur_slot_)] = 1;
        return 1;
    }

    size_t mamba_conv_bytes_() const {
        return static_cast<size_t>(cfg_.num_mamba) *
               static_cast<size_t>(C3Mamba2Dims::kConvStatePerSlot) * sizeof(float);
    }
    size_t mamba_ssm_bytes_() const {
        return static_cast<size_t>(cfg_.num_mamba) *
               static_cast<size_t>(C3Mamba2Dims::kSsmStatePerSlot) * sizeof(float);
    }

    bool decode_tok_(int slot, int token, int& out, std::string& err, bool need_logits = true) {
        if (token < 0 || static_cast<long long>(token) >= static_cast<long long>(cfg_.vocab_size)) {
            err = "token_out_of_range";
            return false;
        }
        if (gpu::bridge::c3_gpu_bridge_kv_pos(eng_, slot) >= kv_cap_) {
            err = "gpu decode_step: the slot's KV planes are full";
            return false;
        }
        const int rc = gpu::bridge::c3_gpu_bridge_decode_step_ex(eng_, slot, token, &out, stream_,
                                                                 need_logits);
        if (rc != 0) {
            err = std::string("gpu decode_step: ") + cudaGetErrorString(static_cast<cudaError_t>(rc));
            if (c3_gpu_fatal_text(err)) c3_die_gpu_fatal(err);
            slot_dirty_[static_cast<size_t>(slot)] = 1;  // the state may be half-advanced
            if (pool_slots() == 0)
                err += " (the VRAM expert pool is empty: --vram-experts-mb 0 leaves no slot for a "
                       "routed expert)";
            const char* note = gpu::bridge::c3_gpu_bridge_last_note(eng_);
            if (note[0] != '\0') err += std::string(" (") + note + ")";
            return false;
        }
        if (gpu::bridge::c3_gpu_bridge_last_logits_nonfinite(eng_)) {
            // F5: the row had a non-finite logit - refuse like the CPU road (the token is
            // not trustworthy), and the slot is dirty (the step moved the state forward).
            err = "non_finite_logits";
            slot_dirty_[static_cast<size_t>(slot)] = 1;
            return false;
        }
        return true;
    }

    // The chunked prefill's serve-side shape of prefill_chunk: the same token and KV
    // checks decode_tok_ makes (over the whole chunk), the same error shapes.  With sample
    // params the last chunk's tail runs the on-GPU sampler on the chunk's last token (the
    // 001081 sampled tail); a -1 comes back with the row staged and the caller samples
    // exactly on the host with the same u.
    bool prefill_chunk_(int slot, const int* tokens, int n_tokens, int& out, std::string& err,
                        bool need_logits, const gpu::C3SampleParams* sample = nullptr,
                        float u = 0.0f) {
        for (int i = 0; i < n_tokens; ++i)
            if (tokens[i] < 0 ||
                static_cast<long long>(tokens[i]) >= static_cast<long long>(cfg_.vocab_size)) {
                err = "token_out_of_range";
                return false;
            }
        if (gpu::bridge::c3_gpu_bridge_kv_pos(eng_, slot) + n_tokens > kv_cap_) {
            err = "gpu prefill_chunk: the slot's KV planes are full";
            return false;
        }
        const int rc = sample != nullptr
            ? gpu::bridge::c3_gpu_bridge_prefill_chunk_sample(eng_, slot, tokens, n_tokens, &out,
                                                              *sample, u, stream_)
            : gpu::bridge::c3_gpu_bridge_prefill_chunk(eng_, slot, tokens, n_tokens,
                                                       need_logits ? &out : nullptr, stream_,
                                                       need_logits);
        if (rc != 0) {
            err = std::string("gpu prefill_chunk: ") + cudaGetErrorString(static_cast<cudaError_t>(rc));
            if (c3_gpu_fatal_text(err)) c3_die_gpu_fatal(err);
            slot_dirty_[static_cast<size_t>(slot)] = 1;  // the state may be half-advanced
            if (pool_slots() == 0)
                err += " (the VRAM expert pool is empty: --vram-experts-mb 0 leaves no slot for a "
                       "routed expert)";
            const char* note = gpu::bridge::c3_gpu_bridge_last_note(eng_);
            if (note[0] != '\0') err += std::string(" (") + note + ")";
            return false;
        }
        if (gpu::bridge::c3_gpu_bridge_last_logits_nonfinite(eng_)) {
            // F5: the chunk's tail row had a non-finite logit - refuse like the CPU road,
            // and the slot is dirty (the chunk moved the state forward).
            err = "non_finite_logits";
            slot_dirty_[static_cast<size_t>(slot)] = 1;
            return false;
        }
        return true;
    }

    // ---- state ----

    C3Config cfg_;
    int n_slots_ = 1;
    int kv_cap_ = 131072;          // the arch's context_length, or --ctx when smaller
    bool ctx_clamped_ = false;
    bool trained_ctx_exceeded_ = false;
    C3KvDtype kv_dtype_ = C3KvDtype::BF16;
    bool elastic_kv_ = false;
    int prefill_chunk_cap_ = 0;    // the engine's chunk cap, queried once init_engine returns
    int prefill_chunk_ask_ = c3plan::kC3PrefillChunkDefault;    // the parsed --prefill-chunk
    int prefill_chunk_serve_ = c3plan::kC3PrefillChunkDefault;  // the served chunk (after the fallback and the cap)

    WeightSource src_;
    PackSource pack_;                         // the --pack weight source (the quant serve)
    cudaStream_t stream_ = nullptr;
    gpu::bridge::C3GpuBridge eng_ = nullptr;  // owns the engine's pools and pinned store
    GpuTrunk trunk_;                          // owns the trunk's device buffers and the mirrors
    std::vector<int> moe_block_of_idx_;       // moe_idx -> block number (the HF names need it)
    std::vector<PackTrunkItem> trunk_plan_;   // the pack trunk's alloc/upload split (load_pack)

    gpu::C3GpuExpertDtype expert_dtype_ = gpu::C3GpuExpertDtype::BF16;  // BF16 or the pack's Q4G32
    bool pack_mode_ = false;

    // The sampled path's RNG state: the request's splitmix64 stream (seeded from the GEN
    // line's seed at the prefill, so a seed replays the request), one draw per sampled
    // step handed to the card (and reused by the exact host fallback), plus the fallback's
    // scratch, reused across steps.  Greedy never touches any of it.
    uint64_t rng_ = 0;
    std::vector<float> prob_;
    std::vector<int> order_;

    uint64_t expert_bytes_ = 0;
    uint64_t kv_bytes_ = 0;
    uint64_t state_bytes_ = 0;
    uint64_t pool_bytes_ = 0;

    // the request in flight
    int cur_slot_ = 0;
    int requests_ = 0;
    bool loaded_ = false;

    // the prefill's host hooks (set_prefill_hooks)
    std::function<bool()> prefill_stop_;
    std::function<void(size_t, size_t, double, double)> prefill_progress_;
    std::function<void(size_t)> resume_report_;   // the serve's RESUME line (set_resume_hook; empty: silent)

    // the per-slot prompt-prefix checkpoints (c3_prefix_cache.hpp): the ring's tokens +
    // kv_pos bookkeeping per slot, and the Mamba-2 floats in each slot's pool of device
    // buffer pairs (up to kC3PrefixRingCapacity pairs, ~47.6 MiB a pair, lazily cudaMalloc'd
    // on the first saves; evicted/pruned pairs wait in free_pairs for the slot's next save)

    // The host-RAM conversation snapshot cache (c3_host_snap_cache.hpp): one GLOBAL cache of
    // self-contained conversations - a stash carries its own KV bytes, so unlike a ring
    // checkpoint it is subject to no provenance rule, stays sound forever, and any slot can
    // adopt it.  live_tokens_[slot] tracks the stream the
    // slot has consumed (the prompt plus the fed generated tokens), which the live stash
    // reads and the drift guard checks.  snap_budget_bytes_ is STRATA_C3_HOST_SNAP_MB in
    // bytes, or what size_host_snaps found; 0 turns the feature off entirely.
    C3HostSnapCache host_snaps_;
    std::vector<std::vector<int>> live_tokens_;  // [slot]
    // The slot's state-trust flag (F3): 1 = dirty - a step failed after the Mamba-2
    // state moved forward while kv_pos and live_tokens_ stayed put, so the live state no
    // longer matches its bookkeeping and the live stash must refuse it.  0 = clean: the
    // state is known to match (after a successful reset, a successful restore, or a
    // completed prefill call).  The polarity is the dangerous part - the extracted
    // eligibility rule's test fails if the two are swapped.
    std::vector<char> slot_dirty_;  // [slot], 0 = clean
    size_t snap_budget_bytes_ = 0;
    // The RAM a stash leaves free for the rest of the computer (the main engine's
    // --conversation-cache-min-free-mib default).
    static constexpr uint64_t kC3HostSnapRamFloor = 2560ull * 1024ull * 1024ull;

    // The budget when nobody names one, before the RAM is looked at (size_host_snaps).
    static constexpr size_t kC3HostSnapDefaultMb = 2048;

    // STRATA_C3_HOST_SNAP_MB: the snapshot cache's host budget in MiB, as the person set it (0
    // turns the feature off).  Nothing when it is not set or not a number.
    static std::optional<size_t> named_snap_budget_mb_() {
        const char* v = std::getenv("STRATA_C3_HOST_SNAP_MB");
        if (v == nullptr || *v == '\0') return std::nullopt;
        char* end = nullptr;
        const long mb = std::strtol(v, &end, 10);
        if (end == v || mb < 0) return std::nullopt;
        return static_cast<size_t>(mb);
    }

    struct CkptPool {
        std::vector<float*> conv;       // [pair], device, allocated on the first saves
        std::vector<float*> ssm;        // [pair], device
        std::vector<size_t> free_pairs; // pair indexes free for the next save
    };
    std::vector<C3PrefixRing> slot_rings_;  // [slot]
    std::vector<CkptPool> ckpt_pools_;      // [slot]
};

// The cuda serve path: the card check, the engine load, the warmup decode, then the same
// protocol loop the CPU path serves.  Returns the session's exit code, or kGpuFallBack when
// --cpu-fallback asked to serve the CPU references instead of dying on a failed start.
int run_serve_gpu(const Args& a, const C3Config& cfg) {
    const auto gpu_fail = [](const std::string& why, bool fallback) -> int {
        if (fallback) {
            log_line("gpu: " + why + "; --cpu-fallback: serving on the CPU references");
            return kGpuFallBack;
        }
        die("backend cuda: " + why);
    };

    int devices = 0;
    const cudaError_t drc = cudaGetDeviceCount(&devices);
    if (drc != cudaSuccess)
        return gpu_fail(std::string("no CUDA device count: ") + cudaGetErrorString(drc),
                        a.cpu_fallback);
    if (devices < 1)
        return gpu_fail("no CUDA device visible", a.cpu_fallback);

    {
        int major = 0, minor = 0;
        size_t free_b = 0, total_b = 0;
        (void)cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0);
        (void)cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0);
        (void)cudaMemGetInfo(&free_b, &total_b);
        char buf[128];
        std::snprintf(buf, sizeof buf, "gpu: device 0: cc %d.%d, %.2f GiB free of %.2f GiB",
                      major, minor, (double)free_b / (1024.0 * 1024.0 * 1024.0),
                      (double)total_b / (1024.0 * 1024.0 * 1024.0));
        log_line(buf);
    }

    GpuEngine engine(cfg, a.slots, a.ctx, resolve_kv_dtype(a), resolve_elastic_kv(a, a.ctx),
                     a.prefill_chunk);
    if (engine.ctx_clamped())
        log_line("gpu: --ctx " + std::to_string(a.ctx) + " is past the " +
                 std::to_string(c3plan::KV_CTX_CEILING) + "-token acceptance ceiling: the card-side "
                 "KV planes size to " +
                 std::to_string(engine.kv_capacity()) + " and the session caps every request there");
    else if (engine.trained_ctx_exceeded())
        log_line("gpu: --ctx " + std::to_string(a.ctx) + " runs past the arch's trained context " +
                 std::to_string(cfg.context_length) + " (NoPE attention and the Mamba-2 recurrence "
                 "are unbounded; output quality beyond " + std::to_string(cfg.context_length) +
                 " is unverified)");
    {
        char buf[160];
        std::snprintf(buf, sizeof buf,
                      "gpu: kv dtype %s (%zu B/token), %s tier %d of ceiling %d",
                      kv_dtype_name(engine.kv_dtype()), c3_kv_bytes_per_token(engine.kv_dtype()),
                      engine.elastic_kv() ? "elastic" : "static", engine.kv_tier(),
                      engine.kv_capacity());
        log_line(buf);
    }
    std::string err;
    if (!a.pack_path.empty() || !a.model_dir.empty()) {
        const auto t0 = std::chrono::steady_clock::now();
        bool loaded = false;
        if (!a.pack_path.empty())
            loaded = engine.load_pack(a.pack_path, a.vram_experts_mb, a.vram_reserve_mib, err);
        else
            loaded = engine.load(a.model_dir, a.vram_experts_mb, a.vram_reserve_mib, err);
        if (!loaded) return gpu_fail("the engine start failed: " + err, a.cpu_fallback);
        const double secs =
            std::chrono::duration_cast<std::chrono::duration<double>>(std::chrono::steady_clock::now() - t0)
                .count();
        {
            char buf[128];
            std::snprintf(buf, sizeof buf, "gpu: trunk uploaded: %.2f GiB in %.1fs",
                          (double)engine.trunk_bytes() / (1024.0 * 1024.0 * 1024.0), secs);
            log_line(buf);
        }
        if (engine.pack_mode())
            log_line("gpu: pack " + a.pack_path + ": the trunk " +
                     (engine.pack_trunk_dequant()
                          ? "dequantized on the host at load (the pack's trunk is Q4G32; the card's "
                            "trunk path is unchanged)"
                          : "rode the card as the pack stores it"));
        {
            char buf[192];
            std::snprintf(buf, sizeof buf,
                          "gpu: engine init ok: %.2f GiB device buffers (the step scratch, the KV "
                          "planes %.2f GiB, the Mamba-2 states %.2f GiB, the expert pool %.2f GiB), "
                          "%.2f GiB pinned host RAM",
                          (double)engine.engine_vram_bytes() / (1024.0 * 1024.0 * 1024.0),
                          (double)engine.kv_bytes() / (1024.0 * 1024.0 * 1024.0),
                          (double)engine.state_bytes() / (1024.0 * 1024.0 * 1024.0),
                          (double)engine.pool_bytes() / (1024.0 * 1024.0 * 1024.0),
                          (double)engine.engine_pinned_bytes() / (1024.0 * 1024.0 * 1024.0));
            log_line(buf);
        }
        {
            char buf[256];
            std::snprintf(buf, sizeof buf,
                          "gpu: resident_experts=%d/%d (pool %s = %d slots x %s; the pinned host store "
                          "holds all %d, a miss streams one expert up on the serve stream)",
                          engine.resident_experts(), engine.total_experts(),
                          mib(engine.pool_bytes()).c_str(), engine.pool_slots(),
                          mib(engine.expert_bytes()).c_str(),
                          engine.total_experts());
            log_line(buf);
        }
        if (engine.cpu_miss_active()) {
            std::string miss_line =
                "gpu: cpu-miss pool: " + std::to_string(engine.cpu_miss_threads()) +
                " workers run a token's off-card routed experts while the card serves "
                "its hits (STRATA_CPU_EXPERTS)";
            if (engine.cpu_prefill_max_tokens() > 0)
                miss_line +=
                    ", and a prefill chunk's <= " +
                    std::to_string(engine.cpu_prefill_max_tokens()) +
                    "-token cold experts (STRATA_CPU_PREFILL_MAX_TOKENS)";
            log_line(miss_line);
        }
        if (a.expert_cache_mb != kDefaultExpertCacheMb)
            log_line("gpu: --expert-cache-mb sizes the cpu backend's FP32 streaming cache and does "
                     "not apply here: the cuda backend pins the whole routed set and --vram-experts-mb "
                     "caps the VRAM residency");

        double ms = 0.0;
        int token = 0;
        if (!engine.warmup(ms, token, err))
            return gpu_fail("the warmup decode failed: " + err, a.cpu_fallback);
        {
            char buf[96];
            std::snprintf(buf, sizeof buf, "gpu: warmup decode (slot 0, 1 token) in %.1f ms -> token %d",
                          ms, token);
            log_line(buf);
        }
    } else {
        log_line("no --model-dir: the GPU engine is not started (init needs the weights; the pinned "
                 "expert store alone is the whole routed set); GEN answers ERR model_not_loaded");
    }
    log_line("gpu: greedy decode = the on-card argmax; temperature > 0 samples on the card "
             "(the exact host sampler answers the overflow/tail rows)");
    {
        engine.size_host_snaps();
        const size_t snap_mb = engine.host_snap_budget() / (1024 * 1024);
        log_line(snap_mb > 0
                     ? "gpu: host snapshots on: the conversation state a side request would "
                       "destroy is stashed to host RAM and restored on the next turn of that "
                       "conversation (budget " +
                           std::to_string(snap_mb) + " MB for all of them; STRATA_C3_HOST_SNAP_MB)"
                     : "gpu: host snapshots off (STRATA_C3_HOST_SNAP_MB=0)");
    }
    // The decode loop's graph road (the engine parsed the env at its init): the trunk's
    // static stretches between the MoE routing syncs replay as one cudaGraphLaunch each.
    log_line(gpu::c3_graphs_env_enabled(std::getenv("STRATA_C3_CUDA_GRAPHS"))
                 ? "gpu: decode CUDA graphs on (STRATA_C3_CUDA_GRAPHS; =0 is the direct road)"
                 : "gpu: decode CUDA graphs off (STRATA_C3_CUDA_GRAPHS=0)");

    c3serve::C3SessionOptions opts;
    opts.engine_name = kC3EngineVersion;
    opts.arch = "nemotron_h_moe";
    opts.backend = "cuda";  // what computes
    opts.max_ctx = engine.kv_capacity();
    opts.eos_token_ids = cfg.eos_token_ids;
    opts.extra_info.push_back("blocks=" + std::to_string(cfg.num_blocks()));
    opts.extra_info.push_back("vocab=" + std::to_string(cfg.vocab_size));
    opts.extra_info.push_back("slots=" + std::to_string(a.slots));
    opts.extra_info.push_back(std::string("weights=") + (engine.loaded() ? "loaded" : "unloaded"));
    opts.extra_info.push_back(std::string("gpu=") +
                              (engine.loaded() ? (engine.pack_mode() ? "cublas-bf16+q4g32-experts"
                                                                     : "cublas-bf16")
                                               : "none"));

    // One [c3] perf line per completed GEN, on stderr (the protocol's stdout stays the session's): the DONE's
    // decode rate beside the expert cache's window - the counters GpuEngine::step clears at the request's prefill.
    // decode_tok_s is the decode phase's own rate (the DONE's decode_ms carried made - 1 steps; the first token
    // came out of the prefill); the hit rate and the streamed bytes cover the whole request's steps.
    opts.on_gen_done = [&engine](int made, size_t prompt_tokens, double decode_ms) {
        const gpu::C3GpuPerfStats st = engine.perf();
        const uint64_t acquires = st.expert_hits + st.expert_misses;
        const double hit_rate =
            acquires > 0 ? 100.0 * static_cast<double>(st.expert_hits) / static_cast<double>(acquires) : 0.0;
        const double decode_toks = made > 1 ? static_cast<double>(made - 1) : 0.0;
        const double tok_s = decode_ms > 0.0 ? decode_toks / (decode_ms / 1000.0) : 0.0;
        const uint64_t steps =
            static_cast<uint64_t>(prompt_tokens) + (made > 0 ? static_cast<uint64_t>(made) - 1u : 0u);
        const double h2d_mib_per_tok =
            steps > 0 ? static_cast<double>(st.h2d_bytes) / (1024.0 * 1024.0) / static_cast<double>(steps) : 0.0;
        std::fprintf(stderr, "[c3] perf: decode_tok_s=%.2f hit_rate=%.1f%% hits=%llu misses=%llu "
                             "cpu_experts=%llu h2d_mib_per_tok=%.2f graph_launches=%llu\n",
                     tok_s, hit_rate, (unsigned long long)st.expert_hits,
                     (unsigned long long)st.expert_misses, (unsigned long long)st.cpu_expert_runs,
                     h2d_mib_per_tok, (unsigned long long)st.graph_launches);
        std::fflush(stderr);
    };

    c3serve::C3ServeSession session(
        std::cin, std::cout, opts,
        [&engine](const c3serve::C3GenRequest& req, const std::vector<int>& generated, int& next_id,
                  std::string& err) { return engine.step(req, generated, next_id, err); });
    // The prefill's progress and prompt-stop: the session's own STOP flag is the one flag - the STOP line the
    // loop reads and the reader thread's STOP (run_session_with_stop_reader above) both land on it.  The
    // progress printer puts the protocol's PP line on stdout (serve's parser) and the [c3] twin on stderr
    // (where the [c3] perf line goes; the protocol's stdout stays the session's).
    engine.set_prefill_hooks(
        [&session] { return session.stop_requested(); },
        [](size_t done, size_t total, double ms, double tok_s) {
            std::printf("%s\n", c3serve::c3_pp_line(done, total, ms, tok_s).c_str());
            std::fflush(stdout);
            std::fprintf(stderr, "%s\n", c3serve::c3_pp_log_line(done, total, ms, tok_s).c_str());
            std::fflush(stderr);
        });
    // The resume report: the step's hit count becomes the family's RESUME line, before the first PP/T.
    engine.set_resume_hook([&session](size_t n) { session.report_reused(n); });
    return run_session_with_stop_reader(session);
}

// The --prefill-parity mode: the serve path's card check and engine load, then the
// chunked-vs-sequential parity run over a synthetic (or file-fed) prompt.  Exit 0 on
// PASS, 1 on FAIL; an operational error dies (exit 2) like the serve path's.
int run_parity_gpu(const Args& a, const C3Config& cfg) {
    int devices = 0;
    const cudaError_t drc = cudaGetDeviceCount(&devices);
    if (drc != cudaSuccess || devices < 1)
        die("backend cuda: the parity check needs a visible CUDA device (" +
            std::string(cudaGetErrorString(drc)) + ")");

    // The parity tool pins the exact bf16 path (its whole job is comparing against the CPU
    // references; parse_args already dies on --kv-dtype q8/fp8 here).
    GpuEngine engine(cfg, a.slots, a.ctx, resolve_kv_dtype(a), false, a.prefill_chunk);
    std::string err;
    const bool loaded = a.pack_path.empty()
                            ? engine.load(a.model_dir, a.vram_experts_mb, a.vram_reserve_mib, err)
                            : engine.load_pack(a.pack_path, a.vram_experts_mb, a.vram_reserve_mib, err);
    if (!loaded) die("the engine start failed: " + err);
    {
        char buf[160];
        std::snprintf(buf, sizeof buf,
                      "gpu: engine loaded: %.2f GiB device buffers, %.2f GiB pinned host RAM, "
                      "prefill chunk cap %d",
                      (double)engine.engine_vram_bytes() / (1024.0 * 1024.0 * 1024.0),
                      (double)engine.engine_pinned_bytes() / (1024.0 * 1024.0 * 1024.0),
                      engine.prefill_chunk_cap());
        log_line(buf);
    }
    bool pass = false;
    if (!engine.prefill_parity(static_cast<int>(a.prefill_parity), a.parity_tokens_file, pass, err,
                               a.parity_detail))
        die("the parity run: " + err);
    return pass ? 0 : 1;
}

// The --path-parity mode: the serve path's card check and engine load, then the
// prefill-vs-decode per-position report over the token file.  A measurement, not a verdict:
// exit 0 whenever the run completes; an operational error dies (exit 2) like the serve path's.
// The graphs-parity mode's env override: the engine parses STRATA_C3_CUDA_GRAPHS at init,
// one road per engine construction, so the env flips between them.
static void c3_set_graphs_env(const char* v) {
#ifdef _WIN32
    _putenv_s("STRATA_C3_CUDA_GRAPHS", v);
#else
    ::setenv("STRATA_C3_CUDA_GRAPHS", v, 1);
#endif
}

int run_path_parity_gpu(const Args& a, const C3Config& cfg) {
    int devices = 0;
    const cudaError_t drc = cudaGetDeviceCount(&devices);
    if (drc != cudaSuccess || devices < 1)
        die("backend cuda: the path-parity check needs a visible CUDA device (" +
            std::string(cudaGetErrorString(drc)) + ")");

    // The dump mode's decode-side capture needs the direct road (a copy inside a captured
    // segment would be illegal): force the graphs off before the engine parses the env -
    // it parses once at init, and the graphs road is bitwise the direct road's.
    if (!a.parity_dump_dir.empty()) {
        c3_set_graphs_env("0");
        std::printf("[c3] path-parity: the dump mode forces STRATA_C3_CUDA_GRAPHS=0 (the "
                    "decode-side capture needs the direct road)\n");
    }

    // The parity tool pins the exact bf16 path (parse_args already dies on --kv-dtype q8/fp8).
    GpuEngine engine(cfg, a.slots, a.ctx, resolve_kv_dtype(a), false, a.prefill_chunk);
    std::string err;
    const bool loaded = a.pack_path.empty()
                            ? engine.load(a.model_dir, a.vram_experts_mb, a.vram_reserve_mib, err)
                            : engine.load_pack(a.pack_path, a.vram_experts_mb, a.vram_reserve_mib, err);
    if (!loaded) die("the engine start failed: " + err);
    if (!engine.path_parity(a.parity_tokens_file, err, a.parity_dump_dir,
                            a.parity_prefill_twice))
        die("the path-parity run: " + err);
    return 0;
}

// The --graphs-parity mode: the same greedy decode through the GPU engine twice - graphs
// forced on, then forced off (the direct road) - one engine per road, the env flipped
// between them (the first engine drops before the second loads).  PASS only when the
// token streams, the hidden states, the Mamba-2 pools and the logits rows come back
// bitwise identical - same kernels, same order, same arguments; the graphs road only
// changes how the launches reach the card.  Exit 0 on PASS, 1 on FAIL.
int run_graphs_parity_gpu(const Args& a, const C3Config& cfg) {
    int devices = 0;
    const cudaError_t drc = cudaGetDeviceCount(&devices);
    if (drc != cudaSuccess || devices < 1)
        die("backend cuda: the parity check needs a visible CUDA device (" +
            std::string(cudaGetErrorString(drc)) + ")");

    // The prompt: the parity file's ids, or the deterministic LCG (the same ids both roads).
    const int n_tokens = static_cast<int>(a.graphs_parity);
    std::vector<int> prompt(static_cast<size_t>(n_tokens));
    if (!a.parity_tokens_file.empty()) {
        std::ifstream in(a.parity_tokens_file);
        if (!in) die("parity tokens file: " + a.parity_tokens_file + ": cannot open");
        size_t i = 0;
        long long v = 0;
        while (i < prompt.size() && (in >> v)) prompt[i++] = static_cast<int>(v);
        if (i < prompt.size())
            die("parity tokens file: " + a.parity_tokens_file + ": " + std::to_string(i) +
                " ids, want " + std::to_string(n_tokens));
    } else {
        unsigned long long lcg = 0x2545F4914F6CDD1Dull;
        for (size_t i = 0; i < prompt.size(); ++i) {
            lcg = lcg * 6364136223846793005ULL + 1442695040888963407ULL;
            prompt[i] = static_cast<int>(
                (lcg >> 33) % static_cast<unsigned long long>(cfg.vocab_size));
        }
    }

    auto run_road = [&](bool graphs_on, std::vector<int>& tokens, std::vector<float>& hidden,
                        std::vector<float>& conv, std::vector<float>& ssm,
                        std::vector<float>& logits, uint64_t& graph_launches) {
        c3_set_graphs_env(graphs_on ? "1" : "0");
        GpuEngine engine(cfg, a.slots, a.ctx, resolve_kv_dtype(a), false, a.prefill_chunk);
        std::string err;
        const bool loaded = a.pack_path.empty()
                                ? engine.load(a.model_dir, a.vram_experts_mb, a.vram_reserve_mib, err)
                                : engine.load_pack(a.pack_path, a.vram_experts_mb, a.vram_reserve_mib, err);
        if (!loaded) die("the engine start failed: " + err);
        {
            char buf[200];
            std::snprintf(buf, sizeof buf,
                          "gpu: road %s engine loaded: %.2f GiB device buffers, prefill chunk cap %d",
                          graphs_on ? "A (graphs on) " : "B (graphs off)",
                          (double)engine.engine_vram_bytes() / (1024.0 * 1024.0 * 1024.0),
                          engine.prefill_chunk_cap());
            log_line(buf);
        }
        if (!engine.greedy_prompt_snapshot(prompt, tokens, hidden, conv, ssm, logits, err))
            die("the graphs-parity run: " + err);
        graph_launches = engine.perf().graph_launches;
        // the engine drops at scope exit: its VRAM frees before the other road loads
    };

    std::printf("[c3] graphs-parity: %d prompt tokens + 8-token greedy continuation, one road per engine\n",
                n_tokens);
    std::fflush(stdout);
    std::vector<int> tok_a, tok_b;
    std::vector<float> hid_a, hid_b, conv_a, conv_b, ssm_a, ssm_b, lg_a, lg_b;
    uint64_t gl_a = 0, gl_b = 0;
    run_road(true, tok_a, hid_a, conv_a, ssm_a, lg_a, gl_a);
    run_road(false, tok_b, hid_b, conv_b, ssm_b, lg_b, gl_b);

    std::printf("[c3] graphs-parity: graph launches  A=%llu  B=%llu\n",
                (unsigned long long)gl_a, (unsigned long long)gl_b);
    bool pass = tok_a == tok_b;
    std::printf("[c3] graphs-parity: token stream   %s\n", pass ? "MATCH" : "DIFFER");
    if (!pass) {
        std::printf("[c3] graphs-parity:   A:");
        for (int t : tok_a) std::printf(" %d", t);
        std::printf("\n[c3] graphs-parity:   B:");
        for (int t : tok_b) std::printf(" %d", t);
        std::printf("\n");
    }
    struct Cmp {
        const char* label;
        const std::vector<float>& a;
        const std::vector<float>& b;
    };
    const Cmp cmps[] = {{"logits row", lg_a, lg_b},
                        {"hidden state", hid_a, hid_b},
                        {"conv pool", conv_a, conv_b},
                        {"ssm pool", ssm_a, ssm_b}};
    for (const Cmp& c : cmps) {
        if (c.a.size() != c.b.size()) die("internal: the graphs-parity buffers disagree in length");
        const bool same = std::memcmp(c.a.data(), c.b.data(), c.a.size() * sizeof(float)) == 0;
        std::printf("[c3] graphs-parity: %-12s %s\n", c.label,
                    same ? "BITWISE-IDENTICAL" : "DIFFER");
        if (!same) {
            double max_abs = 0.0;
            size_t arg = 0;
            for (size_t i = 0; i < c.a.size(); ++i) {
                const double d = std::fabs(static_cast<double>(c.a[i]) -
                                           static_cast<double>(c.b[i]));
                if (d > max_abs) {
                    max_abs = d;
                    arg = i;
                }
            }
            std::printf("[c3] graphs-parity:   max_abs %.6g at [%zu]\n", max_abs, arg);
            pass = false;
        }
    }
    std::printf("[c3] graphs-parity: %s (gate: every comparison bitwise identical)\n",
                pass ? "PASS" : "FAIL");
    std::fflush(stdout);
    return pass ? 0 : 1;
}

#endif  // STRATA_CASCADE3_HAS_GPU_ENGINE

// ---- the plan-only mode -------------------------------------------------------

int run_plan_only(const Args& a) {
    if (!a.model_dir.empty())
        log_line("note: --model-dir ignored by --plan-only (no weights are read)");
    if (!a.pack_path.empty())
        log_line("note: --pack ignored by --plan-only (no weights are read)");
    std::printf("%s\n", plan_line(a).c_str());
    std::fflush(stdout);
    return 0;
}

#if C3_MAIN_WITH_METAL
// ---- the metal serve path (--backend metal --pack) ----------------------------

// The Metal decode engine over a mapped pack.  Nothing falls back: the CPU references cannot
// read a .c3q pack, so a failed start exits 2 with the reason.
int run_serve_metal(const Args& a, const C3Config& cfg) {
    namespace mt = strata::cascade3::metal;
    const double mib = 1024.0 * 1024.0;
    char buf[320];
    std::string err;
    mt::C3MetalContext ctx;
    mt::C3MetalKernels kernels;
    if (!ctx.init(err) || !ctx.compile_default(err) || !mt::c3_metal_load_kernels(ctx, kernels, err))
        die("the Metal kernels: " + err);
    log_line("gpu: metal kernels compiled on " + ctx.device_name() + " (" + ctx.library_origin() + ")");

    if (a.ctx > static_cast<long long>(cfg.context_length))
        die("--ctx " + std::to_string(a.ctx) + " is past the arch's context_length " +
            std::to_string(cfg.context_length));

    const auto t0 = std::chrono::steady_clock::now();
    mt::C3MetalPack pack;
    mt::C3MetalModel model;
    if (!pack.open(a.pack_path, err)) die("the pack " + a.pack_path + ": " + err);
    if (!pack.build_model(ctx, cfg, model, err)) die("the pack " + a.pack_path + ": " + err);
    mt::C3MetalEngineOptions eopts;
    eopts.n_slots = a.slots;
    eopts.kv_capacity = static_cast<int>(a.ctx);
    eopts.count_cold = true;  // the [c3] perf line's cold-expert count: one mincore per routed expert
    mt::C3MetalEngine engine;
    if (!engine.init(ctx, kernels, model, eopts, err)) die("the Metal engine: " + err);
    const double secs =
        std::chrono::duration_cast<std::chrono::duration<double>>(std::chrono::steady_clock::now() - t0).count();
    std::snprintf(buf, sizeof buf,
                  "gpu: pack mapped in %.2fs, nothing copied: %zu tensors, %.0f MiB file = trunk %.0f MiB + "
                  "routed experts %.0f MiB (%.0f MiB of them in RAM now)",
                  secs, pack.n_tensors(), static_cast<double>(pack.file_bytes()) / mib,
                  static_cast<double>(pack.trunk_bytes()) / mib, static_cast<double>(pack.expert_bytes()) / mib,
                  static_cast<double>(pack.expert_bytes_resident(model)) / mib);
    log_line(buf);
    std::snprintf(buf, sizeof buf,
                  "gpu: allocated: Mamba-2 states %.0f MiB, BF16 KV %.0f MiB (%d slots x %lld tokens); the "
                  "weights live in the page cache and are read from the SSD when cold",
                  static_cast<double>(engine.state_bytes()) / mib, static_cast<double>(engine.kv_bytes()) / mib,
                  a.slots, a.ctx);
    log_line(buf);
    log_line("gpu: prefill in chunks of up to " + std::to_string(engine.prefill_chunk_capacity()) +
             " tokens (one pass over each matrix, the experts read ahead from the SSD); decode one token "
             "per step; greedy = the kernels' argmax, temperature > 0 samples on the host");
    if (a.expert_cache_mb != kDefaultExpertCacheMb || a.vram_experts_mb != kDefaultVramExpertsMb ||
        a.vram_reserve_mib >= 0)
        log_line("gpu: --expert-cache-mb, --vram-experts-mb and --vram-reserve-mib do nothing on metal "
                 "(the page cache is the expert cache and the Metal engine keeps no VRAM reserve)");

    mt::C3MetalServe serve(engine, cfg);

    c3serve::C3SessionOptions opts;
    opts.engine_name = kC3EngineVersion;
    opts.arch = "nemotron_h_moe";
    opts.backend = "metal";  // what computes
    opts.max_ctx = engine.kv_capacity();
    opts.eos_token_ids = cfg.eos_token_ids;
    opts.extra_info.push_back("blocks=" + std::to_string(cfg.num_blocks()));
    opts.extra_info.push_back("vocab=" + std::to_string(cfg.vocab_size));
    opts.extra_info.push_back("slots=" + std::to_string(a.slots));
    opts.extra_info.push_back("weights=loaded");
    opts.extra_info.push_back("gpu=metal-mmap-pack");

    // One [c3] perf line per completed GEN, on stderr: the request's steps (prefill and decode
    // together) from the engine's counters, and the decode phase's own rate from the DONE.
    mt::C3MetalPerf seen;
    opts.on_gen_done = [&engine, &serve, &seen](int made, size_t prompt_tokens, double decode_ms) {
        const mt::C3MetalPerf now = engine.perf();
        const uint64_t steps = now.tokens - seen.tokens;
        const uint64_t uses = now.expert_uses - seen.expert_uses;
        const uint64_t cold = now.expert_cold - seen.expert_cold;
        const double wall = now.wall_seconds - seen.wall_seconds;
        const double gpu_s = now.gpu_seconds - seen.gpu_seconds;
        const uint64_t cbs = now.command_buffers - seen.command_buffers;
        seen = now;
        const double decode_toks = made > 1 ? static_cast<double>(made - 1) : 0.0;
        const double tok_s = decode_ms > 0.0 ? decode_toks / (decode_ms / 1000.0) : 0.0;
        std::fprintf(stderr,
                     "[c3] perf: decode_tok_s=%.2f steps=%llu prompt=%zu reused=%zu step_ms=%.1f gpu_ms=%.1f "
                     "cmd_buffers_per_step=%.1f expert_uses=%llu cold=%llu (%.1f%%)\n",
                     tok_s, (unsigned long long)steps, prompt_tokens, serve.last_reuse(),
                     steps > 0 ? 1000.0 * wall / static_cast<double>(steps) : 0.0,
                     steps > 0 ? 1000.0 * gpu_s / static_cast<double>(steps) : 0.0,
                     steps > 0 ? static_cast<double>(cbs) / static_cast<double>(steps) : 0.0,
                     (unsigned long long)uses, (unsigned long long)cold,
                     uses > 0 ? 100.0 * static_cast<double>(cold) / static_cast<double>(uses) : 0.0);
        std::fflush(stderr);
    };

    c3serve::C3ServeSession session(
        std::cin, std::cout, opts,
        [&serve](const c3serve::C3GenRequest& req, const std::vector<int>& generated, int& next_id,
                 std::string& err2) { return serve.step(req, generated, next_id, err2); });
    serve.set_prefill_hooks(
        [&session] { return session.stop_requested(); },
        [](size_t done, size_t total, double ms, double tok_s) {
            std::printf("%s\n", c3serve::c3_pp_line(done, total, ms, tok_s).c_str());
            std::fflush(stdout);
            std::fprintf(stderr, "%s\n", c3serve::c3_pp_log_line(done, total, ms, tok_s).c_str());
            std::fflush(stderr);
        });
    return run_session_with_stop_reader(session);
}
#endif  // C3_MAIN_WITH_METAL

// ---- the cpu serve path -------------------------------------------------------

// The CPU references' serve path, unchanged from the pre-engine binary: the FP32 trunk, the
// streaming routed-expert LRU cache, the probe diagnostics on a CUDA build without the
// engine.  gpu_field_in presets the gpu= INFO field when a failed cuda start fell back here
// (the reason is already logged; no second probe runs).
int run_serve_cpu(const Args& a, const C3Config& cfg, const std::string& gpu_field_in = "") {
    // gpu_field_in presets the field when a failed cuda start fell back here ("none": the GPU
    // part does nothing, and the reason is already logged); without it the field starts at
    // "none" and a CUDA build's probe replaces it.
    std::string gpu_field = "none";
    const bool fell_back = !gpu_field_in.empty();
    if (fell_back) gpu_field = gpu_field_in;
    const std::string want = a.backend.empty() ? (kCompiledWithCuda ? "cuda" : "cpu") : a.backend;
    if (want == "cuda" && !fell_back) {
#if C3_MAIN_WITH_CUDA && !defined(STRATA_CASCADE3_HAS_GPU_ENGINE)
        gpu_field = backend_diagnostics();
#else
        log_line("gpu: --backend cuda asked, but this binary was compiled without the CUDA "
                 "kernels (cmake -DSTRATA_CASCADE3_CUDA=ON); serving on the CPU references");
#endif
    }
    if (want == "metal") {
#if C3_MAIN_WITH_METAL
        gpu_field = metal_backend_diagnostics();
#else
        log_line("gpu: --backend metal asked, but this binary was compiled without the Metal "
                 "kernels (cmake -DSTRATA_CASCADE3_METAL=ON, macOS only); serving on the CPU references");
#endif
    }

    CpuEngine engine(cfg, a.slots, a.ctx, a.expert_cache_mb);
    if (!a.model_dir.empty()) {
        const auto t0 = std::chrono::steady_clock::now();
        std::string err;
        if (!engine.load(a.model_dir, err)) die("the checkpoint: " + err);
        const double secs =
            std::chrono::duration_cast<std::chrono::duration<double>>(std::chrono::steady_clock::now() - t0)
                .count();
        char buf[96];
        std::snprintf(buf, sizeof buf, "weights loaded in %.1fs (expert cache %.0f MB, experts "
                                        "stream on demand)",
                      secs, a.expert_cache_mb);
        log_line(buf);
    } else {
        log_line("no --model-dir: weights stay unloaded; GEN answers ERR model_not_loaded");
    }

    c3serve::C3SessionOptions opts;
    opts.engine_name = kC3EngineVersion;
    opts.arch = "nemotron_h_moe";
    opts.backend = "cpu";  // what computes; the [c3] gpu: lines above say what the GPU does
    opts.max_ctx = static_cast<int>(a.ctx);
    opts.eos_token_ids = cfg.eos_token_ids;
    opts.extra_info.push_back("blocks=" + std::to_string(cfg.num_blocks()));
    opts.extra_info.push_back("vocab=" + std::to_string(cfg.vocab_size));
    opts.extra_info.push_back("slots=" + std::to_string(a.slots));
    opts.extra_info.push_back(std::string("weights=") + (engine.loaded() ? "loaded" : "unloaded"));
    opts.extra_info.push_back("gpu=" + gpu_field);

    c3serve::C3ServeSession session(
        std::cin, std::cout, opts,
        [&engine](const c3serve::C3GenRequest& req, const std::vector<int>& generated, int& next_id,
                  std::string& err) { return engine.step(req, generated, next_id, err); });
    // The CPU path's wiring of the same two hooks (see the GPU path above for the shape).
    engine.set_prefill_hooks(
        [&session] { return session.stop_requested(); },
        [](size_t done, size_t total, double ms, double tok_s) {
            std::printf("%s\n", c3serve::c3_pp_line(done, total, ms, tok_s).c_str());
            std::fflush(stdout);
            std::fprintf(stderr, "%s\n", c3serve::c3_pp_log_line(done, total, ms, tok_s).c_str());
            std::fflush(stderr);
        });
    engine.set_resume_hook([&session](size_t n) { session.report_reused(n); });   // the family's RESUME line
    return run_session_with_stop_reader(session);
}

// ---- the logits dump (the pack-quality harness's CPU road) ---------------------
//
// strata-cascade3 --logits-dump FILE (--pack P.c3q | --model-dir DIR) --parity-tokens-file
// TOKS [--backend cpu]: the teacher-forced run writes one FP16 logits row per input token
// (c3_logits_dump.hpp owns the format), so two packs measured on the same token file compare
// row by row.  The header carries the token file's sha256 and the backend tag, so a comparison
// can refuse a mismatched pair before it reads a row.  The CUDA road would share the flag
// cheaply (decode_step stages the whole logits row already) but stays out of the dump mode
// until a real-card determinism check earns it - --backend cuda refuses here with the reason.

int run_dump(const Args& a, const C3Config& cfg) {
    if (!a.backend.empty() && a.backend != "cpu")
        die("--logits-dump runs on the CPU backend (--backend cpu); the " + a.backend +
            " road is not wired into the dump mode");

    // The token file: every id, one dump row each.  The file's raw bytes are what the dump
    // header hashes, so two dumps of one comparison must come from byte-identical files.
    std::vector<int> tokens;
    {
        std::ifstream in(a.parity_tokens_file);
        if (!in) die("parity tokens file: " + a.parity_tokens_file + ": cannot open");
        long long v = 0;
        size_t i = 0;
        while (in >> v) {
            if (v < 0 || v >= cfg.vocab_size)
                die("parity tokens file: " + a.parity_tokens_file + ": id " + std::to_string(v) +
                    " at index " + std::to_string(i) + " is outside the vocab (" +
                    std::to_string(cfg.vocab_size) + ")");
            tokens.push_back(static_cast<int>(v));
            ++i;
        }
        if (!in.eof())
            die("parity tokens file: " + a.parity_tokens_file +
                ": stopped at something that is not a whole id");
        if (tokens.empty()) die("parity tokens file: " + a.parity_tokens_file + ": no ids");
    }
    if (static_cast<long long>(tokens.size()) > a.ctx)
        die("parity tokens file: " + a.parity_tokens_file + ": " +
            std::to_string(tokens.size()) + " ids, the dump's KV runs on --ctx " +
            std::to_string(a.ctx));

    uint8_t token_sha[dump::kTokenShaBytes];
    std::string err;
    if (!dump::c3_sha256_file(a.parity_tokens_file, token_sha, err))
        die("parity tokens file: " + err);

    // The weights: the pack road (the CPU backend's first) or the checkpoint road, both through
    // the same engine and the same one-token-at-a-time run.
    CpuEngine engine(cfg, 1, a.ctx, a.expert_cache_mb);
    PackSource pack;
    const auto load_t0 = std::chrono::steady_clock::now();
    const bool loaded = a.pack_path.empty() ? engine.load(a.model_dir, err)
                                            : engine.load_pack(a.pack_path, pack, err);
    if (!loaded) die("the weights: " + err);
    {
        const double load_secs = std::chrono::duration_cast<std::chrono::duration<double>>(
                                     std::chrono::steady_clock::now() - load_t0)
                                     .count();
        char buf[128];
        std::snprintf(buf, sizeof buf,
                      "weights loaded in %.1fs (expert cache %.0f MB, experts stream on demand)",
                      load_secs, a.expert_cache_mb);
        log_line(buf);
    }

    // The dump: the header first (the row count is known up front - the token file was read
    // before the engine loaded), one FP16 row per token, then the tok/s line the next tickets
    // size their prompt sets from.
    dump::Writer writer;
    const std::string source =
        "source=" + (!a.pack_path.empty() ? a.pack_path : a.model_dir) +
        ";tokens=" + a.parity_tokens_file;
    if (!writer.begin(a.logits_dump, cfg.vocab_size, tokens.size(), token_sha, "cpu",
                      kC3EngineVersion, source, err))
        die("the dump: " + err);
    const auto run_t0 = std::chrono::steady_clock::now();
    bool rows_ok = true;
    if (!engine.run_dump_tokens(
            tokens,
            [&](const float* row) {
                rows_ok = writer.write_row(row, err);
                return rows_ok;
            },
            err) ||
        !rows_ok)
        die("the dump run: " + err);
    if (!writer.finish(err)) die("the dump: " + err);
    {
        const double run_secs = std::chrono::duration_cast<std::chrono::duration<double>>(
                                    std::chrono::steady_clock::now() - run_t0)
                                    .count();
        char buf[192];
        std::snprintf(buf, sizeof buf,
                      "dump: %s: %zu rows of %d in %.1fs (%.2f tok/s, token sha256 %s)",
                      a.logits_dump.c_str(), tokens.size(), cfg.vocab_size, run_secs,
                      run_secs > 0.0 ? static_cast<double>(tokens.size()) / run_secs : 0.0,
                      dump::c3_sha256_hex(token_sha).c_str());
        log_line(buf);
    }
    return 0;
}

// ---- main ---------------------------------------------------------------------

}  // namespace

int main(int argc, char** argv) {
    const Args a = parse_args(argc, argv);

    C3Config cfg;
    std::string err;
    if (!make_default_c3_config(cfg, err)) die("the config: " + err);
    // The planner restates the arch's constants; if they drift from the config's, the plan no
    // longer describes the model the config parses (the e2e test checks the same pairs).
    if (c3plan::NUM_BLOCKS != cfg.num_blocks() || c3plan::NUM_MAMBA != cfg.num_mamba ||
        c3plan::NUM_ATTENTION != cfg.num_attention || c3plan::NUM_MOE != cfg.num_moe ||
        c3plan::HIDDEN_SIZE != cfg.hidden_size || c3plan::VOCAB_SIZE != cfg.vocab_size ||
        c3plan::MAMBA2_STATE_BYTES_PER_SLOT != cfg.mamba2_state_bytes_per_slot() ||
        c3plan::KV_BYTES_PER_TOKEN != cfg.kv_bytes_per_token())
        die("the planner's constants disagree with the config's");

    if (a.plan_only) return run_plan_only(a);

    // The dump mode: the CPU road, pack or checkpoint.  It runs before the pack gate below -
    // that gate keeps --pack out of the serve paths, which are untouched; the dump mode is the
    // one place the CPU references read a .c3q pack.
    if (!a.logits_dump.empty()) return run_dump(a, cfg);

    // The pack serves on the card: the CPU references read a --model-dir checkpoint, not a
    // .c3q pack, and a fallback there would strand the serve without a weight source.
    // (A Metal build's --backend metal is the other pack reader: it maps the pack.)
#if C3_MAIN_WITH_METAL
    const bool metal_pack = a.backend == "metal" && !a.pack_path.empty();
    if (metal_pack && a.cpu_fallback)
        die("--pack and --cpu-fallback do not combine: the CPU references cannot read a .c3q pack");
    if (metal_pack && a.prefill_parity > 0)
        die("--prefill-parity checks the cuda engine's chunked prefill; the metal engine prefills "
            "token by token");
    if (metal_pack && a.path_parity)
        die("--path-parity checks the cuda engine's chunked prefill; the metal engine prefills "
            "token by token");
#else
    const bool metal_pack = false;
#endif
    if (!a.pack_path.empty() && !metal_pack) {
#if defined(STRATA_CASCADE3_HAS_GPU_ENGINE)
        const std::string want_pack =
            a.backend.empty() ? (kCompiledWithCuda ? "cuda" : "cpu") : a.backend;
        if (want_pack != "cuda")
            die("--pack serves on --backend cuda: the GPU engine runs the pack's Q4G32 experts; "
                "--backend cpu runs the FP32 references over a --model-dir checkpoint");
        if (a.cpu_fallback)
            die("--pack and --cpu-fallback do not combine: a failed start would hand the serve "
                "to the CPU references, which cannot read a .c3q pack");
#else
        die("--pack needs the GPU engine (cmake -DSTRATA_CASCADE3_CUDA=ON) or, on Apple Silicon, "
            "--backend metal in a -DSTRATA_CASCADE3_METAL=ON build; this binary cannot serve it as asked");
#endif
    }

#if defined(STRATA_CASCADE3_HAS_GPU_ENGINE)
    // ---- --prefill-parity ----

    if (a.prefill_parity > 0) return run_parity_gpu(a, cfg);
    // ---- --path-parity ----

    if (a.path_parity) return run_path_parity_gpu(a, cfg);
    // ---- --graphs-parity ----

    if (a.graphs_parity > 0) return run_graphs_parity_gpu(a, cfg);
#else
    if (a.prefill_parity > 0)
        die("--prefill-parity needs the GPU engine (cmake -DSTRATA_CASCADE3_CUDA=ON); this "
            "binary was compiled without it");
    if (a.path_parity)
        die("--path-parity needs the GPU engine (cmake -DSTRATA_CASCADE3_CUDA=ON); this "
            "binary was compiled without it");
    if (a.graphs_parity > 0)
        die("--graphs-parity needs the GPU engine (cmake -DSTRATA_CASCADE3_CUDA=ON); this "
            "binary was compiled without it");
#endif

    // ---- --serve ----

    std::printf("%s\n", plan_line(a).c_str());
    std::fflush(stdout);

#if C3_MAIN_WITH_METAL
    if (metal_pack) return run_serve_metal(a, cfg);
#endif

    // The backend: what the binary reaches for.  With the GPU engine linked (the gpu/
    // directory, STRATA_CASCADE3_HAS_GPU_ENGINE), --backend cuda runs it - a real BF16/
    // cuBLAS decode_step on the card - or, on --cpu-fallback, hands the serve to the CPU
    // references below with the gpu= field at "none" (the GPU part did nothing, and the
    // failure's reason is already logged); without the engine the CPU path keeps the
    // probe-only backend.
#if defined(STRATA_CASCADE3_HAS_GPU_ENGINE)
    const std::string want = a.backend.empty() ? (kCompiledWithCuda ? "cuda" : "cpu") : a.backend;
    if (want != "cuda" && (a.kv_dtype == "q8" || a.kv_dtype == "fp8"))
        die("--kv-dtype " + a.kv_dtype +
            " is a cuda-backend knob; the cpu backend serves its own KV");
    std::string gpu_field_carry;
    if (want == "cuda") {
        const int rc = run_serve_gpu(a, cfg);
        if (rc != kGpuFallBack) return rc;
        gpu_field_carry = "none";
    }
    return run_serve_cpu(a, cfg, gpu_field_carry);
#else
    if (a.kv_dtype == "q8" || a.kv_dtype == "fp8")
        die("--kv-dtype " + a.kv_dtype +
            " is a cuda-backend knob; this binary has no GPU engine");
    return run_serve_cpu(a, cfg);
#endif
}
