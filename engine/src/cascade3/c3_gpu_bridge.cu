// engine/src/cascade3/c3_gpu_bridge.cu - the bridge's forwarders (see c3_gpu_bridge.hpp for
// the interface and why it exists).
//
// nvcc compiles this file: only under __CUDACC__ does gpu/c3_gpu_engine.hpp declare
// C3GpuEngine, so these forwarders are the one place the C++-compiled engine binary touches
// the CUDA-side class.  The file defines no kernels and links nothing by itself: the binary
// links libc3_gpu_engine.a (the engine and, through its single-TU inclusion, the three
// sibling kernel families) beside this object, so no kernel definition is duplicated and
// the sibling c3_<name>_cuda libraries are never linked alongside it.
#include "c3_gpu_bridge.hpp"

#include <cuda_runtime.h>

namespace strata::cascade3::gpu::bridge {

// The handle's body: one engine, whole.  The engine frees everything it owns in destroy()
// (the destructor calls it); the caller's attachments are borrowed and stay the caller's.
struct C3GpuBridgeImpl {
    C3GpuEngine engine;
};

namespace {

C3GpuEngine& impl(C3GpuBridge b) { return static_cast<C3GpuBridgeImpl*>(b)->engine; }

// Every CUDA error leaves through here.  A failed runtime call stays the thread's last error,
// and the kernel launchers end in cudaGetLastError(): the caller has the code now, so the old
// error is taken away, or the next healthy launch would report it.
int bridge_rc(cudaError_t rc) {
    if (rc != cudaSuccess) cudaGetLastError();
    return static_cast<int>(rc);
}

// The way out for every call that can give an expert a place in the pool: after an error the
// table may name an expert whose bytes never arrived, so it starts over (reset_expert_cache).
int step_rc(C3GpuBridge b, cudaError_t rc, void* stream) {
    if (rc != cudaSuccess) impl(b).reset_expert_cache(static_cast<cudaStream_t>(stream));
    return bridge_rc(rc);
}

// The weight mirrors are pointer-for-pointer identical to the CUDA-side structs (same
// field order, all-pointer members, same width), so the caller's arrays reinterpret
// instead of copying - the engine's borrowed pointers keep pointing at the caller's arrays.
static_assert(sizeof(BridgeMambaBlock) == sizeof(C3GpuMambaDeviceBlock) &&
                  alignof(BridgeMambaBlock) == alignof(C3GpuMambaDeviceBlock),
              "BridgeMambaBlock must mirror C3GpuMambaDeviceBlock exactly");
static_assert(sizeof(BridgeAttnBlock) == sizeof(C3GpuAttnDeviceBlock) &&
                  alignof(BridgeAttnBlock) == alignof(C3GpuAttnDeviceBlock),
              "BridgeAttnBlock must mirror C3GpuAttnDeviceBlock exactly");
static_assert(sizeof(BridgeMoeBlock) == sizeof(C3GpuMoeDeviceBlock) &&
                  alignof(BridgeMoeBlock) == alignof(C3GpuMoeDeviceBlock),
              "BridgeMoeBlock must mirror C3GpuMoeDeviceBlock exactly");
static_assert(sizeof(BridgeTrunkWeights) == sizeof(C3GpuTrunkDeviceWeights) &&
                  alignof(BridgeTrunkWeights) == alignof(C3GpuTrunkDeviceWeights),
              "BridgeTrunkWeights must mirror C3GpuTrunkDeviceWeights exactly");

}  // namespace

C3GpuBridge c3_gpu_bridge_init(const C3GpuConfig& cfg, int resident_expert_slots,
                               void* setup_stream, std::string& err) {
    auto* bridge = new C3GpuBridgeImpl();
    const cudaError_t rc = bridge->engine.init(cfg, resident_expert_slots,
                                               static_cast<cudaStream_t>(setup_stream), err);
    if (rc != cudaSuccess) {
        delete bridge;  // the engine destroyed itself on the failed init
        return nullptr;
    }
    return bridge;
}

void c3_gpu_bridge_destroy(C3GpuBridge engine) { delete static_cast<C3GpuBridgeImpl*>(engine); }

void c3_gpu_bridge_attach_weights(C3GpuBridge engine, const BridgeTrunkWeights& w) {
    if (engine == nullptr) return;
    C3GpuTrunkDeviceWeights tw;
    tw.embed = static_cast<const __nv_bfloat16*>(w.embed);
    tw.block_norms = static_cast<const float*>(w.block_norms);
    tw.final_norm = static_cast<const float*>(w.final_norm);
    tw.lm_head = static_cast<const __nv_bfloat16*>(w.lm_head);
    tw.mamba = reinterpret_cast<const C3GpuMambaDeviceBlock*>(w.mamba);
    tw.attn = reinterpret_cast<const C3GpuAttnDeviceBlock*>(w.attn);
    tw.moe = reinterpret_cast<const C3GpuMoeDeviceBlock*>(w.moe);
    impl(engine).attach_weights(tw);
}

uint8_t* c3_gpu_bridge_pinned_expert_bytes(C3GpuBridge engine, int gid) {
    return engine == nullptr ? nullptr : impl(engine).pinned_expert_bytes(gid);
}

size_t c3_gpu_bridge_expert_bytes(C3GpuBridge engine) {
    return engine == nullptr ? 0 : impl(engine).expert_bytes();
}

int c3_gpu_bridge_total_experts(C3GpuBridge engine) {
    return engine == nullptr ? 0 : impl(engine).expert_cache().total_experts();
}

int c3_gpu_bridge_resident_experts(C3GpuBridge engine) {
    return engine == nullptr ? 0 : impl(engine).expert_cache().resident_count();
}

int c3_gpu_bridge_pool_slots(C3GpuBridge engine) {
    return engine == nullptr ? 0 : impl(engine).pool_slots();
}

int c3_gpu_bridge_cpu_miss_active(C3GpuBridge engine) {
    return engine == nullptr ? 0 : (impl(engine).cpu_miss_active() ? 1 : 0);
}

int c3_gpu_bridge_cpu_miss_threads(C3GpuBridge engine) {
    return engine == nullptr ? 0 : impl(engine).cpu_miss_threads();
}

int c3_gpu_bridge_cpu_prefill_max_tokens(C3GpuBridge engine) {
    return engine == nullptr ? 0 : impl(engine).cpu_prefill_max_tokens();
}

C3GpuPerfStats c3_gpu_bridge_perf_stats(C3GpuBridge engine) {
    return engine == nullptr ? C3GpuPerfStats{} : impl(engine).perf_stats();
}

void c3_gpu_bridge_reset_perf_stats(C3GpuBridge engine) {
    if (engine != nullptr) impl(engine).reset_perf_stats();
}

size_t c3_gpu_bridge_vram_bytes(C3GpuBridge engine) {
    return engine == nullptr ? 0 : impl(engine).vram_bytes_allocated();
}

size_t c3_gpu_bridge_pinned_bytes(C3GpuBridge engine) {
    return engine == nullptr ? 0 : impl(engine).pinned_bytes_allocated();
}

int c3_gpu_bridge_kv_pos(C3GpuBridge engine, int slot) {
    return engine == nullptr ? -1 : impl(engine).kv_pos(slot);
}

// The KV cache's active geometry (the snapshot bookkeeping and the startup log read these).
C3KvDtype c3_gpu_bridge_kv_dtype(C3GpuBridge engine) {
    return engine == nullptr ? C3KvDtype::BF16 : impl(engine).kv_dtype();
}

int c3_gpu_bridge_kv_tier(C3GpuBridge engine) {
    return engine == nullptr ? 0 : impl(engine).kv_tier();
}

size_t c3_gpu_bridge_kv_bytes_per_token(C3GpuBridge engine) {
    return engine == nullptr ? 0 : impl(engine).kv_bytes_per_token();
}

int c3_gpu_bridge_preload_expert_vram(C3GpuBridge engine, int gid, void* stream) {
    if (engine == nullptr) return cudaErrorInvalidValue;
    return step_rc(
        engine, impl(engine).preload_expert_vram(gid, static_cast<cudaStream_t>(stream)), stream);
}

int c3_gpu_bridge_reset_slot(C3GpuBridge engine, int slot, void* stream) {
    if (engine == nullptr) return cudaErrorInvalidValue;
    return bridge_rc(impl(engine).reset_slot(slot, static_cast<cudaStream_t>(stream)));
}

int c3_gpu_bridge_save_slot_states(C3GpuBridge engine, int slot, void* dst_conv, void* dst_ssm,
                                   void* stream) {
    if (engine == nullptr) return cudaErrorInvalidValue;
    return bridge_rc(impl(engine).save_slot_states(
        slot, static_cast<float*>(dst_conv), static_cast<float*>(dst_ssm),
        static_cast<cudaStream_t>(stream)));
}

int c3_gpu_bridge_restore_slot_states(C3GpuBridge engine, int slot, const void* src_conv,
                                      const void* src_ssm, void* stream) {
    if (engine == nullptr) return cudaErrorInvalidValue;
    return bridge_rc(impl(engine).restore_slot_states(
        slot, static_cast<const float*>(src_conv), static_cast<const float*>(src_ssm),
        static_cast<cudaStream_t>(stream)));
}

void c3_gpu_bridge_set_kv_pos(C3GpuBridge engine, int slot, int pos) {
    if (engine == nullptr) return;
    impl(engine).set_kv_pos(slot, pos);
}

// The F5 flag: the last tail readback's row carried a non-finite logit (fresh per step).
int c3_gpu_bridge_last_logits_nonfinite(C3GpuBridge engine) {
    if (engine == nullptr) return 0;
    return impl(engine).last_logits_nonfinite() ? 1 : 0;
}

// The host-RAM conversation snapshot's copy halves (c3_host_snap_cache.hpp's callers).

int c3_gpu_bridge_save_slot_states_host(C3GpuBridge engine, int slot, void* dst_conv_host,
                                        void* dst_ssm_host, void* stream) {
    if (engine == nullptr) return cudaErrorInvalidValue;
    return bridge_rc(impl(engine).save_slot_states_host(
        slot, static_cast<float*>(dst_conv_host), static_cast<float*>(dst_ssm_host),
        static_cast<cudaStream_t>(stream)));
}

int c3_gpu_bridge_restore_slot_states_host(C3GpuBridge engine, int slot, const void* src_conv_host,
                                           const void* src_ssm_host, void* stream) {
    if (engine == nullptr) return cudaErrorInvalidValue;
    return bridge_rc(impl(engine).restore_slot_states_host(
        slot, static_cast<const float*>(src_conv_host), static_cast<const float*>(src_ssm_host),
        static_cast<cudaStream_t>(stream)));
}

int c3_gpu_bridge_save_slot_kv_prefix(C3GpuBridge engine, int slot, void* dst_host, int kv_pos,
                                      void* stream) {
    if (engine == nullptr) return cudaErrorInvalidValue;
    return bridge_rc(impl(engine).save_slot_kv_prefix(
        slot, dst_host, kv_pos, static_cast<cudaStream_t>(stream)));
}

int c3_gpu_bridge_restore_slot_kv_prefix(C3GpuBridge engine, int slot, const void* src_host,
                                         int kv_pos, void* stream) {
    if (engine == nullptr) return cudaErrorInvalidValue;
    return bridge_rc(impl(engine).restore_slot_kv_prefix(
        slot, src_host, kv_pos, static_cast<cudaStream_t>(stream)));
}

// The host-snapshot restore's all-or-nothing wrapper (F4): see
// C3GpuEngine::restore_host_snap_slot for the status contract.
int c3_gpu_bridge_restore_host_snap_slot(C3GpuBridge engine, int slot, const void* src_conv_host,
                                         const void* src_ssm_host, const void* src_kv_host,
                                         int kv_pos, void* stream, int* first_err, int src_pos) {
    if (engine == nullptr) return cudaErrorInvalidValue;
    cudaError_t fe = cudaSuccess;
    const int st = impl(engine).restore_host_snap_slot(
        slot, static_cast<const float*>(src_conv_host), static_cast<const float*>(src_ssm_host),
        src_kv_host, kv_pos, static_cast<cudaStream_t>(stream), &fe, src_pos);
    if (st != 0) cudaGetLastError();  // the same rule as bridge_rc: the code is in first_err
    if (first_err != nullptr) *first_err = static_cast<int>(fe);
    return st;
}

int c3_gpu_bridge_decode_step(C3GpuBridge engine, int slot, int token, int* out_token,
                              void* stream) {
    if (engine == nullptr) return cudaErrorInvalidValue;
    return step_rc(engine, impl(engine).decode_step(
        slot, token, out_token, static_cast<cudaStream_t>(stream), true), stream);
}

int c3_gpu_bridge_decode_step_ex(C3GpuBridge engine, int slot, int token, int* out_token,
                                 void* stream, bool need_logits) {
    if (engine == nullptr) return cudaErrorInvalidValue;
    return step_rc(engine, impl(engine).decode_step(
        slot, token, out_token, static_cast<cudaStream_t>(stream), need_logits), stream);
}

int c3_gpu_bridge_prefill_chunk(C3GpuBridge engine, int slot, const int* tokens, int n_tokens,
                                int* out_last_token, void* stream, bool need_logits) {
    if (engine == nullptr) return cudaErrorInvalidValue;
    return step_rc(engine, impl(engine).prefill_chunk(
        slot, tokens, n_tokens, out_last_token, need_logits, static_cast<cudaStream_t>(stream)), stream);
}

int c3_gpu_bridge_prefill_chunk_max(C3GpuBridge engine) {
    return engine == nullptr ? 0 : impl(engine).prefill_chunk_max();
}

const char* c3_gpu_bridge_last_note(C3GpuBridge engine) {
    return engine == nullptr ? "" : impl(engine).last_growth_note().c_str();
}

// The --path-parity mode's chunked-prefill readout (the parity check's machinery, not part
// of the serving path): C3GpuEngine::prefill_chunk_rows.
int c3_gpu_bridge_prefill_chunk_rows(C3GpuBridge engine, int slot, const int* tokens,
                                     int n_tokens, float* out_rows, void* stream) {
    if (engine == nullptr) return cudaErrorInvalidValue;
    return step_rc(engine, impl(engine).prefill_chunk_rows(
        slot, tokens, n_tokens, out_rows, static_cast<cudaStream_t>(stream)), stream);
}

int c3_gpu_bridge_prefill_chunk_sample(C3GpuBridge engine, int slot, const int* tokens,
                                       int n_tokens, int* out_last_token,
                                       const C3SampleParams& params, float u, void* stream) {
    if (engine == nullptr) return cudaErrorInvalidValue;
    return step_rc(engine, impl(engine).prefill_chunk(slot, tokens, n_tokens, out_last_token,
                                                       true, static_cast<cudaStream_t>(stream),
                                                       &params, u), stream);
}

int c3_gpu_bridge_debug_read_hidden(C3GpuBridge engine, int slot, float* host, void* stream) {
    if (engine == nullptr) return cudaErrorInvalidValue;
    return bridge_rc(
        impl(engine).debug_read_hidden(slot, host, static_cast<cudaStream_t>(stream)));
}

int c3_gpu_bridge_debug_read_states(C3GpuBridge engine, int slot, float* conv_host,
                                    float* ssm_host, void* stream) {
    if (engine == nullptr) return cudaErrorInvalidValue;
    return bridge_rc(impl(engine).debug_read_states(
        slot, conv_host, ssm_host, static_cast<cudaStream_t>(stream)));
}

void c3_gpu_bridge_arm_block_capture(C3GpuBridge engine, C3BlockCapture* cap) {
    if (engine == nullptr) return;
    impl(engine).arm_block_capture(cap);
}

int c3_gpu_bridge_decode_step_sample(C3GpuBridge engine, int slot, int token, void* stream) {
    if (engine == nullptr) return cudaErrorInvalidValue;
    int unused = 0;  // the sampled path carries no pick out; the caller samples on the host
    return step_rc(engine, impl(engine).decode_step(
        slot, token, &unused, static_cast<cudaStream_t>(stream), true, true), stream);
}

int c3_gpu_bridge_decode_step_sample_gpu(C3GpuBridge engine, int slot, int token,
                                         const C3SampleParams& params, float u, int* out_token,
                                         void* stream) {
    if (engine == nullptr || out_token == nullptr) return cudaErrorInvalidValue;
    return step_rc(engine, impl(engine).decode_step_sample_gpu(
        slot, token, params, u, out_token, static_cast<cudaStream_t>(stream)), stream);
}

const float* c3_gpu_bridge_host_logits(C3GpuBridge engine) {
    return engine == nullptr ? nullptr : impl(engine).host_logits();
}

}  // namespace strata::cascade3::gpu::bridge
