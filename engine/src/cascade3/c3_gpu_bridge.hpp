// engine/src/cascade3/c3_gpu_bridge.hpp - the C++-linkable facade over the Cascade-3 GPU
// execution engine (gpu/c3_gpu_engine.{hpp,cu}).
//
// Why it exists: c3_gpu_engine.hpp declares the engine class (C3GpuEngine) and its
// device-weight structs only under #if defined(__CUDACC__) - they name __nv_bfloat16* and
// the CUDA runtime's types - while the engine binary's c3_main.cpp is compiled by the C++
// compiler, which can never see that part.  The bridge is the same engine behind plain
// void* pointers: one opaque handle and one forwarder per engine call, the forwarders
// defined in c3_gpu_bridge.cu (nvcc), which links against libc3_gpu_engine.a.  No kernel is
// defined anywhere in the bridge, and no CUDA header is included here: the C++ side needs
// only <string> and the CPU-visible part of the engine header (C3GpuConfig, the LRU and the
// sizing helpers), exactly what c3_gpu_lru_test already compiles.
//
// The device pointers the weight mirrors carry are the caller's cudaMalloc allocations (a
// C3_MAIN_WITH_CUDA build has <cuda_runtime.h> and allocates them itself); the stream
// arguments are the caller's cudaStream_t values, passed as void* and cast on the bridge
// side.  Every call is one engine call; the engine's cudaError_t comes back as an int
// (0 = success), which the C++ side formats with cudaGetErrorString.
//
// Ownership: the engine borrows everything attached through c3_gpu_bridge_attach_weights
// and every byte range handed to it through c3_gpu_bridge_pinned_expert_bytes; the caller
// keeps those alive (and on the device) until c3_gpu_bridge_destroy.  Destroy frees the
// engine's own allocations (the scratch, the state pools, the KV planes, the expert pool
// and the pinned store); the caller's stay theirs.
#pragma once

#include <cstddef>
#include <string>

#include "gpu/c3_gpu_engine.hpp"  // C3GpuConfig and the CPU-visible helpers; no CUDA types reach the C++ side

namespace strata::cascade3::gpu::bridge {

// ---- the weight mirrors --------------------------------------------------------
//
// Field-for-field mirrors of the CUDA-side structs (same field order, same pointer width),
// with void* in place of __nv_bfloat16*/float*: the C++ side cannot name the element types
// it cannot see.  c3_gpu_bridge.cu static_asserts the layout equality and reinterprets the
// arrays instead of copying them - the caller's arrays stay the engine's source of truth
// and must outlive it.  The shapes in the comments are the real structs'.

// One Mamba-2 block ('M'): C3GpuMambaDeviceBlock.
struct BridgeMambaBlock {
    const void* in_proj;       // [kInProjRows x d_model] BF16
    const void* conv_weight;   // [kXBC x kDConv] FP32
    const void* conv_bias;     // [kXBC] FP32
    const void* a_log;         // [kDt] FP32
    const void* dt_bias;       // [kDt] FP32
    const void* d_skip;        // [kDt] FP32
    const void* norm_weight;   // [kDInner] FP32
    const void* out_proj;      // [d_model x kDInner] BF16
};

// One attention block ('*'): C3GpuAttnDeviceBlock.
struct BridgeAttnBlock {
    const void* wq;  // [kQDim x d_model] BF16
    const void* wk;  // [kKVDim x d_model] BF16
    const void* wv;  // [kKVDim x d_model] BF16
    const void* wo;  // [d_model x kQDim] BF16
};

// One MoE block ('E'): C3GpuMoeDeviceBlock (the routed experts live in the expert cache,
// not here).
struct BridgeMoeBlock {
    const void* gate;                     // [n_experts x d_model] BF16
    const void* e_score_correction_bias;  // [n_experts] FP32; required
    const void* shared_up;                // [shared_intermediate x d_model] BF16
    const void* shared_down;              // [d_model x shared_intermediate] BF16
};

// The whole trunk: C3GpuTrunkDeviceWeights.
struct BridgeTrunkWeights {
    const void* embed;        // [kC3GpuVocab x d_model] BF16
    const void* block_norms;  // [n_blocks x d_model] FP32, block-major
    const void* final_norm;   // [d_model] FP32 (backbone.norm_f)
    const void* lm_head;      // [kC3GpuVocab x d_model] BF16, untied
    const BridgeMambaBlock* mamba;  // [n_mamba], indexed by mamba_idx
    const BridgeAttnBlock* attn;    // [n_attention], indexed by attn_idx
    const BridgeMoeBlock* moe;      // [n_moe], indexed by moe_idx
};

// ---- the handle and the forwarders ----------------------------------------------

// The opaque engine. c3_gpu_bridge.cu defines C3GpuBridgeImpl as a wrapper around
// C3GpuEngine; nothing on the C++ side sees inside it.
struct C3GpuBridgeImpl;
typedef C3GpuBridgeImpl* C3GpuBridge;

// Allocates the engine's buffers on the card, zeroes the state pools on `setup_stream`
// (a cudaStream_t value) and creates the cuBLAS handle - C3GpuEngine::init, with
// resident_expert_slots the VRAM expert pool's slot count (the memory plan's
// resident_experts; 0 is legal and a routed-expert step then fails).  Null on failure and
// `err` carries the engine's one-line note; the engine is left destroyed either way.
C3GpuBridge c3_gpu_bridge_init(const C3GpuConfig& cfg, int resident_expert_slots,
                               void* setup_stream, std::string& err);

// Frees the engine and everything it owns (not the caller's attachments).  Safe on null.
void c3_gpu_bridge_destroy(C3GpuBridge engine);

// The trunk's device weights, borrowed for the engine's lifetime.
void c3_gpu_bridge_attach_weights(C3GpuBridge engine, const BridgeTrunkWeights& w);

// The pinned host store's writable bytes for one expert gid - the caller fills them from
// the checkpoint (a plain CPU memcpy; no CUDA call) before the first decode.  Null when
// out of range or the engine is not inited.
uint8_t* c3_gpu_bridge_pinned_expert_bytes(C3GpuBridge engine, int gid);

// One routed expert's byte size (up + down, BF16), the pinned slot's stride.
size_t c3_gpu_bridge_expert_bytes(C3GpuBridge engine);

// The routed expert set's size (n_moe x experts per block; 2944 for this arch).
int c3_gpu_bridge_total_experts(C3GpuBridge engine);

// How many experts are resident in the VRAM pool right now (the LRU's view).
int c3_gpu_bridge_resident_experts(C3GpuBridge engine);

// The VRAM pool's slot count (the LRU's capacity): what resident_experts can grow to as
// requests warm the cache.  The startup log's "pool = N slots x one expert's bytes" is
// this, never the (0 at start) resident count beside it.
int c3_gpu_bridge_pool_slots(C3GpuBridge engine);

// The decode-side CPU-miss MoE's activation state: 1 when init activated the pool (the
// startup log prints its worker line), 0 when it is dormant; the worker count when active
// (0 when dormant).
int c3_gpu_bridge_cpu_miss_active(C3GpuBridge engine);
int c3_gpu_bridge_cpu_miss_threads(C3GpuBridge engine);

// The prefill-side hybrid's STRATA_CPU_PREFILL_MAX_TOKENS threshold (0 when the prefill
// path is dormant); the startup log prints it beside the decode cpu-miss line.
int c3_gpu_bridge_cpu_prefill_max_tokens(C3GpuBridge engine);

// The step counters (C3GpuPerfStats: the routed-expert acquires' outcome and the bytes
// the misses streamed host -> device) and their reset - the serving side's per-request
// perf line reads one window, the request's prefill clears it.
C3GpuPerfStats c3_gpu_bridge_perf_stats(C3GpuBridge engine);
void c3_gpu_bridge_reset_perf_stats(C3GpuBridge engine);

// What init allocated: the device side and the pinned side (the plan check's numbers).
size_t c3_gpu_bridge_vram_bytes(C3GpuBridge engine);
size_t c3_gpu_bridge_pinned_bytes(C3GpuBridge engine);

// A slot's KV position (how many tokens the slot has consumed); -1 when out of range.
int c3_gpu_bridge_kv_pos(C3GpuBridge engine, int slot);

// The KV cache's active geometry: the storage dtype, the ALLOCATED tier in tokens, and the
// active bytes per token per slot (6,144 bf16, 3,120 q8/fp8).
C3KvDtype c3_gpu_bridge_kv_dtype(C3GpuBridge engine);
int c3_gpu_bridge_kv_tier(C3GpuBridge engine);
size_t c3_gpu_bridge_kv_bytes_per_token(C3GpuBridge engine);

// Optional warm-up: makes one expert resident (async H2D on `stream`, then the stream is
// synchronized so the caller knows the bytes are in place) - C3GpuEngine::preload_expert_vram.
int c3_gpu_bridge_preload_expert_vram(C3GpuBridge engine, int gid, void* stream);

// Zeroes one slot's Mamba-2 states on `stream` and rewinds its KV position.
int c3_gpu_bridge_reset_slot(C3GpuBridge engine, int slot, void* stream);

// The prompt-prefix checkpoint's state half (c3_gpu_engine.hpp's save_slot_states /
// restore_slot_states): copies one slot's whole Mamba-2 state - n_mamba x kConvStatePerSlot
// and n_mamba x kSsmStatePerSlot floats, the plan's MAMBA2_STATE_BYTES_PER_SLOT - between the
// engine's pool and the caller's device buffers of exactly those sizes.  save: slot -> buffers;
// restore: buffers -> slot (the next decode_step on the same stream sees the restored states,
// and the caller rewinds the KV position with set_kv_pos).  The copies run on `stream` and the
// stream is synchronized before the call returns.
int c3_gpu_bridge_save_slot_states(C3GpuBridge engine, int slot, void* dst_conv, void* dst_ssm,
                                   void* stream);
int c3_gpu_bridge_restore_slot_states(C3GpuBridge engine, int slot, const void* src_conv,
                                      const void* src_ssm, void* stream);

// The host-RAM conversation snapshot's copy halves (c3_host_snap_cache.hpp's callers): the
// same per-slot Mamba-2 ranges with the host kinds - save D2H into the caller's host bytes,
// restore H2D out of them (pinned or pageable), the stream synchronized before the call
// returns.  The KV half moves only the planes' written prefix [0, kv_pos) - the only bytes any
// request has written, never the full capacity - plane by plane, into/out of the caller's host
// buffer in c3_host_snap_cache.hpp's chunk order: 24 chunks (one per attention plane, 6 layers
// x K,V x 2 KV heads) of kv_pos x 256 B each, layer-major then K then V then head-major,
// capacity-independent.  No device memory is allocated by any of the four.
int c3_gpu_bridge_save_slot_states_host(C3GpuBridge engine, int slot, void* dst_conv_host,
                                        void* dst_ssm_host, void* stream);
int c3_gpu_bridge_restore_slot_states_host(C3GpuBridge engine, int slot, const void* src_conv_host,
                                           const void* src_ssm_host, void* stream);
int c3_gpu_bridge_save_slot_kv_prefix(C3GpuBridge engine, int slot, void* dst_host, int kv_pos,
                                      void* stream);
int c3_gpu_bridge_restore_slot_kv_prefix(C3GpuBridge engine, int slot, const void* src_host,
                                         int kv_pos, void* stream);

// The host-snapshot restore's all-or-nothing wrapper (F4): 0 = restored; -1 = failed but
// back at the reset state (the caller's full prefill from 0 is safe); >0 = the re-zero
// failed too, with this CUDA error in *first_err (the caller fails the request and marks
// the slot dirty).  Sits beside the plain two-step restore, which stays working.  src_pos: the
// tokens the host copy holds when that is more than kv_pos (0 = the same).
int c3_gpu_bridge_restore_host_snap_slot(C3GpuBridge engine, int slot, const void* src_conv_host,
                                         const void* src_ssm_host, const void* src_kv_host,
                                         int kv_pos, void* stream, int* first_err, int src_pos = 0);

// Sets a slot's KV position (the prefix-cache restore rewinds it to the checkpoint boundary;
// the caller only ever sets a position the slot has actually reached).
void c3_gpu_bridge_set_kv_pos(C3GpuBridge engine, int slot, int pos);

// The F5 flag: the last tail readback's row carried a non-finite logit (fresh per step; the
// caller reads it right after the step's sync and refuses the row like the CPU road does).
int c3_gpu_bridge_last_logits_nonfinite(C3GpuBridge engine);

// The one entry point a serving loop calls: one token through the whole trunk for one
// slot, on `stream`, writing the greedy argmax token id to *out_token.  The slot's Mamba-2
// states and KV planes advance; reset_slot rewinds a request's slot before its first call.
int c3_gpu_bridge_decode_step(C3GpuBridge engine, int slot, int token, int* out_token,
                              void* stream);
int c3_gpu_bridge_decode_step_ex(C3GpuBridge engine, int slot, int token, int* out_token,
                                 void* stream, bool need_logits);

// The chunked prefill: n_tokens tokens (1..c3_gpu_bridge_prefill_chunk_max) through the
// whole trunk for one slot, in order, on `stream` - what n_tokens sequential decode_step
// calls compute, with the dense projections batched as GEMMs and each MoE block's routed
// experts streamed once for the chunk.  With need_logits the final norm / lm_head / argmax
// run on the chunk's last token and *out_last_token takes the argmax id; without, they are
// skipped and *out_last_token is untouched.  C3GpuEngine::prefill_chunk.
int c3_gpu_bridge_prefill_chunk(C3GpuBridge engine, int slot, const int* tokens, int n_tokens,
                                int* out_last_token, void* stream, bool need_logits);

// The largest token count the chunked prefill accepts (init's chunk-scratch sizing).
int c3_gpu_bridge_prefill_chunk_max(C3GpuBridge engine);

// The last failed KV growth's one-line note (empty when none): the tier step, the ask vs
// the measured free bytes, the pool release and the token count reached - what the
// caller's error line carries in parens.  C3GpuEngine::last_growth_note.
const char* c3_gpu_bridge_last_note(C3GpuBridge engine);

// The --path-parity mode's chunked-prefill readout (the parity check's machinery): the same
// chunked prefill trunk c3_gpu_bridge_prefill_chunk runs (the slot's states and KV advance
// exactly as its do), then the decode-shaped lm_head tail on EVERY position - the full
// logits row (kC3GpuVocab floats) is copied D2H into out_rows[j * kC3GpuVocab].  out_rows
// must be a pinned host buffer of n_tokens * kC3GpuVocab floats, all ready when this
// returns (one sync at the end); no argmax kernels - the caller reads the rows on the host
// (c3_path_parity.hpp) and compares them against the decode path's staged rows.
int c3_gpu_bridge_prefill_chunk_rows(C3GpuBridge engine, int slot, const int* tokens,
                                     int n_tokens, float* out_rows, void* stream);

// The chunked prefill's sampled form (a sampled request's prompt): the whole prompt
// prefills in chunks and the card's sampled-decode kernels answer from the last chunk
// token's lm_head row (decode_step_sample_gpu's tail), ONLY 4 bytes coming back - no
// trailing single-token decode_step.  `params` carries the request's temperature / top_p /
// top_k, `u` the host draw (c3_gpu_draw01 off the request's splitmix64 stream: drawn
// exactly once per sampled step).  *out_last_token is the picked id, or -1: the card's
// candidate set could not answer exactly (an overflow past its 1024-candidate scratch, or
// a nucleus reaching past the cutoff) and the full row has been staged into
// c3_gpu_bridge_host_logits - the caller then samples exactly on the host with the SAME u
// (c3_gpu_sample_token_u), no second draw, keeping the splitmix64 progression at one draw
// per step.  A temperature <= 0 is a caller bug (greedy rides the argmax tail).
// C3GpuEngine::prefill_chunk.
int c3_gpu_bridge_prefill_chunk_sample(C3GpuBridge engine, int slot, const int* tokens,
                                       int n_tokens, int* out_last_token,
                                       const C3SampleParams& params, float u, void* stream);

// Debug readbacks for the chunked-vs-sequential parity check only - not part of the
// serving path.  Both copy on `stream` and synchronize, so the host bytes are ready when
// they return.  debug_read_hidden: d_x_'s d_model floats - both entry points leave the
// last token's pre-final-norm residual stream there.  debug_read_states: the slot's whole
// Mamba-2 conv state (n_mamba * kConvStatePerSlot floats) and SSM state (n_mamba *
// kSsmStatePerSlot floats); either host pointer may be null to skip that half.  The host
// buffers are the caller's.
int c3_gpu_bridge_debug_read_hidden(C3GpuBridge engine, int slot, float* host, void* stream);
int c3_gpu_bridge_debug_read_states(C3GpuBridge engine, int slot, float* conv_host,
                                    float* ssm_host, void* stream);

// Arms (cap != nullptr) or disarms (nullptr) the parity block capture - the --path-parity
// dump mode's per-block residual readout (C3GpuEngine::arm_block_capture, the 53-point
// layout documented there).  The caller owns the capture's buffers and keeps them valid
// while armed; the decode-side capture needs the direct road (a graphs-off engine).
void c3_gpu_bridge_arm_block_capture(C3GpuBridge engine, C3BlockCapture* cap);
// The sampled path's decode (a request with temperature > 0): one token through the whole
// trunk for one slot, with the full logits row (kC3GpuVocab floats) staged into the
// engine's pinned host buffer and the argmax skipped - the caller reads it through
// c3_gpu_bridge_host_logits and samples on the host (gpu/c3_gpu_sampling.hpp).
int c3_gpu_bridge_decode_step_sample(C3GpuBridge engine, int slot, int token, void* stream);

// The sampled path's fast form (decode_step_sample_gpu): the same trunk and lm_head GEMV,
// then the card's sampled-decode kernels answer from the row the GEMV leaves on the card
// and ONLY 4 bytes come back - no 512 KiB staging, no host sort.  `params` carries the
// request's temperature / top_p / top_k, `u` the host draw (c3_gpu_draw01 off the
// request's splitmix64 stream: drawn exactly once per sampled step).  *out_token is the
// picked id, or -1: the card's candidate set could not answer exactly (an overflow past
// its 1024-candidate scratch, or a nucleus reaching past the cutoff) and the full row has
// been staged into c3_gpu_bridge_host_logits - the caller then samples exactly on the
// host with the SAME u (c3_gpu_sample_token_u), no second draw, keeping the splitmix64
// progression at one draw per step.  A temperature <= 0 is a caller bug (greedy rides
// decode_step).
int c3_gpu_bridge_decode_step_sample_gpu(C3GpuBridge engine, int slot, int token,
                                         const C3SampleParams& params, float u, int* out_token,
                                         void* stream);

// The pinned logits row c3_gpu_bridge_decode_step_sample staged: the lm_head row of the
// token just decoded, kC3GpuVocab floats.  Null when the engine is not inited.
const float* c3_gpu_bridge_host_logits(C3GpuBridge engine);

}  // namespace strata::cascade3::gpu::bridge
