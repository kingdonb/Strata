// engine/src/cascade3/gpu/c3_gpu_kvq_cuda_test.cu - the quantized KV cache's on-card checks
// (c3_kv_quant.hpp + the kvq kernels + the elastic growth).  Needs a card; skips cleanly
// without one:
//
//   cmake -S engine/src/cascade3/gpu -B build-c3-gpu && cmake --build build-c3-gpu -j
//   ctest --test-dir build-c3-gpu            # runs on a card; skips cleanly without one
//
// What it checks:
//   1. append byte-identity: the host's c3_kvq_quant_row walk and the device chunk append
//      produce the same data bytes and scale bits for both dtypes, and the single-token
//      append lands the same bytes at scattered positions;
//   2. prefill parity: the Q-tiled quantized prefill vs the exact bf16 path over the
//      DEQUANTIZED cache (the same values, bf16-rounded) at cache lengths 4K/8K/16K/32K -
//      max abs diff and the worst per-(token, head) cosine;
//   3. decode parity: the quantized split-K decode vs the bf16 small-walk reference over the
//      dequantized cache at the same cache positions, plus the quant split vs the quant
//      small walk (the two algorithms' agreement - only reduction-order noise, <= 1e-4);
//   4. the elastic growth round-trip: a real engine (elastic, q8, 64K ceiling) adopts a
//      10K-token prefix, then a 40K one - the tier grows 16K -> 32K -> 64K, the pool gives
//      up exactly the tier delta in whole-expert slots, and both prefixes save back
//      byte-identical (the growth's D2D walk preserved every plane).

#include "c3_gpu_engine.hpp"
#include "../attn/c3_attn_cuda.cuh"   // C3AttnDecodeArgs + the bf16 decode launch declaration
#include "../c3_host_snap_cache.hpp"  // c3_host_snap_chunk_index + the dtype's KV byte rates

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

using namespace strata::cascade3;
using namespace strata::cascade3::gpu;

int g_checks = 0;
int g_failures = 0;
cudaStream_t g_stream = nullptr;  // the test's own stream (the engine has no default stream)

void check(bool ok, const char* what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}

// The test's deterministic fill: splitmix64's stream narrowed to [-2, 2) (the prefill test's
// shape), K/V and Q alike.
float next_val(uint64_t& rng) {
    return static_cast<float>(4.0 * c3_gpu_draw01(rng) - 2.0);
}

// One plane-row quantize on the host: the CPU spec the device kernels transcribe.
void host_quant_row(C3KvDtype dtype, const float* row, uint8_t* q, uint16_t* scale_bits) {
    c3_kvq_quant_row(dtype, row, C3AttnDims::kHeadDim, q, scale_bits);
}

// The synthetic FP32 K/V for one plane: [capacity][128], row-major.
void fill_plane(std::vector<float>& plane, int capacity, uint64_t& rng) {
    plane.resize(static_cast<size_t>(capacity) * static_cast<size_t>(C3AttnDims::kHeadDim));
    for (float& x : plane) x = next_val(rng);
}

// Builds a slot's whole quantized cache (24 planes) from per-plane FP32 sources, and the
// dequantized BF16 twin the bf16 reference path reads.  Data planes pack [capacity][128]
// bytes, scale planes [capacity] uint16, both in c3_kvq_*_plane_base order.
struct QCache {
    std::vector<uint8_t> data;
    std::vector<uint16_t> scale;
    std::vector<uint16_t> bf16;  // the dequantized twin (the bf16 layout's 2-byte elements)

    void build(int capacity, C3KvDtype dtype, const std::vector<std::vector<float>>& planes) {
        const size_t data_bytes = c3_kvq_data_bytes(1, capacity);
        const size_t scale_elems = c3_kvq_scale_bytes(1, capacity) / 2u;
        data.assign(data_bytes, 0);
        scale.assign(scale_elems, 0);
        // The bf16 twin holds one uint16 per element: the quant data's BYTE count is exactly
        // its uint16 element count (1 byte per element vs 2 per bf16 element).
        bf16.assign(data_bytes, 0);
        for (int layer = 0; layer < C3AttnDims::kNLayers; ++layer)
            for (int kv = 0; kv < 2; ++kv)
                for (int head = 0; head < C3AttnDims::kNKVHeads; ++head) {
                    const size_t p = c3_host_snap_chunk_index(layer, kv, head);
                    const size_t dbase = c3_kvq_data_plane_base(0, layer, kv, head, capacity);
                    const size_t sbase = c3_kvq_scale_plane_base(0, layer, kv, head, capacity);
                    const size_t bbase =
                        c3_attn_kv_plane_base(0, layer, kv, head, C3AttnDims::kNLayers,
                                              C3AttnDims::kNKVHeads, capacity,
                                              C3AttnDims::kHeadDim);
                    for (int t = 0; t < capacity; ++t) {
                        uint16_t row_bits = 0;
                        host_quant_row(dtype,
                                       planes[p].data() + static_cast<size_t>(t) *
                                                              static_cast<size_t>(C3AttnDims::kHeadDim),
                                       data.data() + dbase + static_cast<size_t>(t) *
                                                                 static_cast<size_t>(C3AttnDims::kHeadDim),
                                       &row_bits);
                        scale[sbase + static_cast<size_t>(t)] = row_bits;
                        for (int d = 0; d < C3AttnDims::kHeadDim; ++d) {
                            const float v = c3_kvq_dequant_elem(
                                dtype,
                                data[dbase + static_cast<size_t>(t) *
                                                 static_cast<size_t>(C3AttnDims::kHeadDim) +
                                             static_cast<size_t>(d)],
                                row_bits);
                            bf16[bbase + static_cast<size_t>(t) *
                                             static_cast<size_t>(C3AttnDims::kHeadDim) +
                                         static_cast<size_t>(d)] = c3_f32_to_bf16_rne(v);
                        }
                    }
                }
    }
};

// Per-(token, head) cosine + the max abs diff between two [n_tokens][kQDim] outputs.
void compare_outputs(const std::vector<float>& got, const std::vector<float>& ref, int n_tokens,
                     double& max_abs, double& min_cosine) {
    max_abs = 0.0;
    min_cosine = 1.0;
    for (int t = 0; t < n_tokens; ++t)
        for (int h = 0; h < C3AttnDims::kNHeads; ++h) {
            double dot = 0.0, na = 0.0, nb = 0.0;
            for (int d = 0; d < C3AttnDims::kHeadDim; ++d) {
                const size_t i = static_cast<size_t>(t) * static_cast<size_t>(C3AttnDims::kQDim) +
                                 static_cast<size_t>(h) * static_cast<size_t>(C3AttnDims::kHeadDim) +
                                 static_cast<size_t>(d);
                const double a = got[i], b = ref[i];
                const double diff = std::fabs(a - b);
                if (diff > max_abs) max_abs = diff;
                dot += a * b;
                na += a * a;
                nb += b * b;
            }
            if (na > 0.0 && nb > 0.0) {
                const double cosine = dot / (std::sqrt(na) * std::sqrt(nb));
                if (cosine < min_cosine) min_cosine = cosine;
            }
        }
}

}  // namespace

int main() {
    int dev = 0;
    const cudaError_t dev_rc = cudaGetDeviceCount(&dev);
    if (dev_rc != cudaSuccess || dev == 0) {
        std::printf("c3_gpu_kvq_cuda_test: no CUDA device (%s), skipped\n",
                    cudaGetErrorString(dev_rc));
        return 0;
    }
    std::printf("c3_gpu_kvq_cuda_test: the quantized KV cache's append identity, attention "
                "parity and growth round-trip\n");
    if (cudaStreamCreateWithFlags(&g_stream, cudaStreamNonBlocking) != cudaSuccess) {
        std::fprintf(stderr, "FAIL: the test stream creation failed\n");
        return 1;
    }

    using A = C3AttnDims;
    uint64_t rng = c3_gpu_splitmix_seed(0x5354524154ull);  // 'STRATA'

    // ---- 1. the append byte-identity (both dtypes, a 2048-token plane) ----
    {
        const int capacity = 2048;
        const int n_tokens = 512;
        std::vector<std::vector<float>> kplanes(kC3KvPlanesPerSlot / 2),
            vplanes(kC3KvPlanesPerSlot / 2);
        // 12 K planes + 12 V planes, in (layer, kv, head) enumeration order: the engine's
        // append walks layer by layer, so the test hands each layer its own k/v pair.
        std::vector<std::vector<float>> plane_src(kC3KvPlanesPerSlot);
        for (auto& p : plane_src) fill_plane(p, capacity, rng);

        for (const C3KvDtype dtype : {C3KvDtype::Q8, C3KvDtype::FP8}) {
            // The host's expected bytes: quantize every plane row on the CPU.
            QCache host;
            host.build(capacity, dtype, plane_src);

            // The device path: the chunk append writes layers 0..5's rows for 512 tokens
            // starting at pos 1024; the single-token append writes token 0 at pos 7 and
            // token 1 at pos 1533 (the layer-2 pair exercises both entries).
            uint8_t* d_data = nullptr;
            uint16_t* d_scale = nullptr;
            float* d_k = nullptr;
            float* d_v = nullptr;
            const size_t data_bytes = c3_kvq_data_bytes(1, capacity);
            const size_t scale_bytes = c3_kvq_scale_bytes(1, capacity);
            const size_t kv_bytes = static_cast<size_t>(n_tokens) * static_cast<size_t>(A::kKVDim) *
                                    sizeof(float);
            if (cudaMalloc((void**)&d_data, data_bytes) != cudaSuccess ||
                cudaMalloc((void**)&d_scale, scale_bytes) != cudaSuccess ||
                cudaMalloc((void**)&d_k, kv_bytes) != cudaSuccess ||
                cudaMalloc((void**)&d_v, kv_bytes) != cudaSuccess) {
                std::fprintf(stderr, "FAIL: the append test's device allocations failed\n");
                return 1;
            }
            cudaMemsetAsync(d_data, 0, data_bytes, g_stream);
            cudaMemsetAsync(d_scale, 0, scale_bytes, g_stream);
            // The k/v the chunk appends: token-major [n_tokens][kKVDim] per layer, built from
            // the plane sources (k rows are the planes' K rows, v rows the V rows).
            std::vector<float> h_k, h_v;
            for (int layer = 0; layer < A::kNLayers; ++layer) {
                h_k.clear();
                h_v.clear();
                h_k.reserve(static_cast<size_t>(n_tokens) * static_cast<size_t>(A::kKVDim));
                h_v.reserve(static_cast<size_t>(n_tokens) * static_cast<size_t>(A::kKVDim));
                for (int t = 0; t < n_tokens; ++t)
                    for (int head = 0; head < A::kNKVHeads; ++head)
                        for (int d = 0; d < A::kHeadDim; ++d) {
                            h_k.push_back(plane_src[c3_host_snap_chunk_index(layer, 0, head)]
                                              [static_cast<size_t>(1024 + t) *
                                                   static_cast<size_t>(A::kHeadDim) +
                                               static_cast<size_t>(d)]);
                            h_v.push_back(plane_src[c3_host_snap_chunk_index(layer, 1, head)]
                                              [static_cast<size_t>(1024 + t) *
                                                   static_cast<size_t>(A::kHeadDim) +
                                               static_cast<size_t>(d)]);
                        }
                cudaMemcpyAsync(d_k, h_k.data(), kv_bytes, cudaMemcpyHostToDevice, g_stream);
                cudaMemcpyAsync(d_v, h_v.data(), kv_bytes, cudaMemcpyHostToDevice, g_stream);
                check(c3_gpu_launch_kv_append_chunk_q(d_data, d_scale, 0, layer, 1024, capacity,
                                                      d_k, d_v, n_tokens, dtype, g_stream) ==
                          cudaSuccess,
                      "the chunk append launches cleanly");
            }
            // The single-token appends: layer 2, pos 7 and pos 1533 - one call each, the
            // kernel takes both heads' rows (k/v are [kKVDim] = 2 heads x 128 floats).
            for (const int pos : {7, 1533}) {
                std::vector<float> krow(static_cast<size_t>(A::kKVDim)),
                    vrow(static_cast<size_t>(A::kKVDim));
                for (int head = 0; head < A::kNKVHeads; ++head)
                    for (int d = 0; d < A::kHeadDim; ++d) {
                        krow[static_cast<size_t>(head) * static_cast<size_t>(A::kHeadDim) +
                             static_cast<size_t>(d)] =
                            plane_src[c3_host_snap_chunk_index(2, 0, head)]
                                [static_cast<size_t>(pos) * static_cast<size_t>(A::kHeadDim) +
                                 static_cast<size_t>(d)];
                        vrow[static_cast<size_t>(head) * static_cast<size_t>(A::kHeadDim) +
                             static_cast<size_t>(d)] =
                            plane_src[c3_host_snap_chunk_index(2, 1, head)]
                                [static_cast<size_t>(pos) * static_cast<size_t>(A::kHeadDim) +
                                 static_cast<size_t>(d)];
                    }
                cudaMemcpyAsync(d_k, krow.data(), krow.size() * sizeof(float),
                                cudaMemcpyHostToDevice, g_stream);
                cudaMemcpyAsync(d_v, vrow.data(), vrow.size() * sizeof(float),
                                cudaMemcpyHostToDevice, g_stream);
                check(c3_gpu_launch_kv_append_q(d_data, d_scale, 0, 2, pos, capacity, d_k, d_v,
                                                dtype, g_stream) == cudaSuccess,
                      "the single-token append launches cleanly");
            }
            cudaStreamSynchronize(g_stream);
            std::vector<uint8_t> got_data(data_bytes);
            std::vector<uint16_t> got_scale(scale_bytes / 2u);  // uint16 elements, like the planes
            cudaMemcpyAsync(got_data.data(), d_data, data_bytes, cudaMemcpyDeviceToHost, g_stream);
            cudaMemcpyAsync(got_scale.data(), d_scale, scale_bytes, cudaMemcpyDeviceToHost,
                            g_stream);
            cudaStreamSynchronize(g_stream);
            // The device bytes vs the host bytes, on the regions the appends wrote.
            bool same = true;
            size_t first_bad = static_cast<size_t>(-1);
            for (int layer = 0; layer < A::kNLayers && same; ++layer)
                for (int kv = 0; kv < 2 && same; ++kv)
                    for (int head = 0; head < A::kNKVHeads && same; ++head) {
                        const size_t dbase = c3_kvq_data_plane_base(0, layer, kv, head, capacity);
                        const size_t sbase = c3_kvq_scale_plane_base(0, layer, kv, head, capacity);
                        // The chunk's 512 rows at [1024, 1536) and layer 2's two extra rows.
                        for (int t = 0; t < capacity && same; ++t) {
                            const bool written = (t >= 1024 && t < 1024 + n_tokens) ||
                                                 (layer == 2 && (t == 7 || t == 1533));
                            if (!written) continue;
                            for (int d = 0; d < A::kHeadDim && same; ++d) {
                                const size_t off =
                                    dbase + static_cast<size_t>(t) *
                                                static_cast<size_t>(A::kHeadDim) +
                                            static_cast<size_t>(d);
                                if (got_data[off] != host.data[off]) {
                                    same = false;
                                    first_bad = off;
                                    break;
                                }
                            }
                            if (!same) break;
                            if (got_scale[sbase + static_cast<size_t>(t)] !=
                                host.scale[sbase + static_cast<size_t>(t)]) {
                                same = false;
                                first_bad = sbase + static_cast<size_t>(t);
                            }
                        }
                    }
            char what[128];
            std::snprintf(what, sizeof what, "%s: the device append's bytes equal the host's",
                          dtype == C3KvDtype::Q8 ? "q8" : "fp8");
            check(same, what);
            if (!same)
                std::fprintf(stderr, "  (first mismatching byte at offset %zu)\n", first_bad);
            cudaFree(d_data);
            cudaFree(d_scale);
            cudaFree(d_k);
            cudaFree(d_v);
        }
    }

    // ---- 2 + 3. the prefill and decode parity at 4K/8K/16K/32K cache lengths ----
    {
        const int max_capacity = 32768;
        const int n_tokens = 512;
        const size_t q_elems = static_cast<size_t>(n_tokens) * static_cast<size_t>(A::kQDim);
        std::vector<float> h_q(q_elems);
        for (float& x : h_q) x = next_val(rng);

        float* d_q = nullptr;
        float* d_out_q = nullptr;
        float* d_out_ref = nullptr;
        float* d_partials = nullptr;
        uint8_t* d_qdata = nullptr;
        uint16_t* d_qscale = nullptr;
        __nv_bfloat16* d_bf16 = nullptr;
        const size_t partials_elems = 32u * static_cast<size_t>(A::kNHeads) *
                                     static_cast<size_t>(A::kHeadDim + 2);
        if (cudaMalloc((void**)&d_q, q_elems * sizeof(float)) != cudaSuccess ||
            cudaMalloc((void**)&d_out_q, q_elems * sizeof(float)) != cudaSuccess ||
            cudaMalloc((void**)&d_out_ref, q_elems * sizeof(float)) != cudaSuccess ||
            cudaMalloc((void**)&d_partials, partials_elems * sizeof(float)) != cudaSuccess ||
            cudaMalloc((void**)&d_qdata, c3_kvq_data_bytes(1, max_capacity)) != cudaSuccess ||
            cudaMalloc((void**)&d_qscale, c3_kvq_scale_bytes(1, max_capacity)) != cudaSuccess ||
            cudaMalloc((void**)&d_bf16,
                       static_cast<size_t>(A::kNLayers) * 2u *
                           static_cast<size_t>(A::kNKVHeads) * static_cast<size_t>(max_capacity) *
                           static_cast<size_t>(A::kHeadDim) * 2u) != cudaSuccess) {
            std::fprintf(stderr, "FAIL: the parity test's device allocations failed\n");
            return 1;
        }
        cudaMemcpyAsync(d_q, h_q.data(), q_elems * sizeof(float), cudaMemcpyHostToDevice,
                        g_stream);

        for (const C3KvDtype dtype : {C3KvDtype::Q8, C3KvDtype::FP8}) {
            const char* name = dtype == C3KvDtype::Q8 ? "q8" : "fp8";
            const double cosine_line = dtype == C3KvDtype::Q8 ? 0.999 : 0.995;
            for (const int capacity : {4096, 8192, 16384, 32768}) {
                // The synthetic K/V for the whole slot at this capacity, quantized on the
                // host and dequantized to the bf16 twin.
                std::vector<std::vector<float>> plane_src(kC3KvPlanesPerSlot);
                for (auto& p : plane_src) fill_plane(p, capacity, rng);
                QCache cache;
                cache.build(capacity, dtype, plane_src);
                cudaMemcpyAsync(d_qdata, cache.data.data(), cache.data.size(),
                                cudaMemcpyHostToDevice, g_stream);
                cudaMemcpyAsync(d_qscale, cache.scale.data(), cache.scale.size() * 2u,
                                cudaMemcpyHostToDevice, g_stream);
                cudaMemcpyAsync(d_bf16, cache.bf16.data(), cache.bf16.size() * 2u,
                                cudaMemcpyHostToDevice, g_stream);

                // (2) prefill: the quant tiles vs the exact bf16 path, chunk at the tail.
                const int pos = capacity - n_tokens;
                check(c3_gpu_launch_attn_prefill_q(d_qdata, d_qscale, d_q, d_out_q, capacity, pos,
                                                   0, 0, c3_attn_softmax_scale(), n_tokens, dtype,
                                                   g_stream) == cudaSuccess,
                      "the quantized prefill launches cleanly");
                check(c3_gpu_launch_attn_prefill(d_bf16, d_q, d_out_ref, capacity, pos, 0, 0,
                                                 c3_attn_softmax_scale(), n_tokens,
                                                 g_stream) == cudaSuccess,
                      "the bf16 reference prefill launches cleanly");
                std::vector<float> got(q_elems), ref(q_elems);
                cudaMemcpyAsync(got.data(), d_out_q, q_elems * sizeof(float), cudaMemcpyDeviceToHost,
                                g_stream);
                cudaMemcpyAsync(ref.data(), d_out_ref, q_elems * sizeof(float),
                                cudaMemcpyDeviceToHost, g_stream);
                cudaStreamSynchronize(g_stream);
                double max_abs = 0.0, min_cos = 1.0;
                compare_outputs(got, ref, n_tokens, max_abs, min_cos);
                char what[160];
                std::snprintf(what, sizeof what, "%s prefill vs bf16 KV (len %d): cosine >= %.3f",
                              name, capacity, cosine_line);
                std::printf("  %s prefill len %5d: max abs %.4g, min cosine %.6f\n", name,
                            capacity, max_abs, min_cos);
                check(min_cos >= cosine_line, what);

                // (3a) decode: the quantized split-K vs the bf16 small walk (the reference
                // path's launcher runs on any cache_pos; the reduction order differs, the
                // cosine line absorbs it alongside the quant error).
                const int n_splits = (capacity + 127) / 128 > 32 ? 32 : (capacity + 127) / 128;
                check(c3_gpu_launch_kv_attn_decode_split_q(d_qdata, d_qscale, d_q, d_partials,
                                                           d_out_q, capacity, capacity, 0, 0,
                                                           c3_attn_softmax_scale(), n_splits,
                                                           dtype, g_stream) == cudaSuccess,
                      "the quantized split decode launches cleanly");
                {
                    C3AttnDecodeArgs aa;
                    aa.cache = d_bf16;
                    aa.dtype = C3KVDType::BF16;
                    aa.q = d_q;
                    aa.out = d_out_ref;
                    aa.slot = 0;
                    aa.layer = 0;
                    aa.cache_pos = capacity;
                    aa.capacity = capacity;
                    check(c3_attn_decode_launch(aa, g_stream) == cudaSuccess,
                          "the bf16 reference decode launches cleanly");
                }
                cudaMemcpyAsync(got.data(), d_out_q, q_elems * sizeof(float), cudaMemcpyDeviceToHost,
                                g_stream);
                cudaMemcpyAsync(ref.data(), d_out_ref, q_elems * sizeof(float),
                                cudaMemcpyDeviceToHost, g_stream);
                cudaStreamSynchronize(g_stream);
                compare_outputs(got, ref, 1, max_abs, min_cos);
                std::snprintf(what, sizeof what, "%s decode vs bf16 KV (len %d): cosine >= %.3f",
                              name, capacity, cosine_line);
                std::printf("  %s decode  len %5d: max abs %.4g, min cosine %.6f\n", name,
                            capacity, max_abs, min_cos);
                check(min_cos >= cosine_line, what);

                // (3b) the two quant algorithms agree (the split vs the small walk over the
                // same quant cache - only reduction-order noise between them).
                check(c3_gpu_launch_kv_attn_decode_small_q(d_qdata, d_qscale, d_q, d_out_ref,
                                                           capacity, capacity, 0, 0,
                                                           c3_attn_softmax_scale(), dtype,
                                                           g_stream) == cudaSuccess,
                      "the quantized small decode launches cleanly");
                cudaMemcpyAsync(got.data(), d_out_q, q_elems * sizeof(float), cudaMemcpyDeviceToHost,
                                g_stream);
                cudaMemcpyAsync(ref.data(), d_out_ref, q_elems * sizeof(float),
                                cudaMemcpyDeviceToHost, g_stream);
                cudaStreamSynchronize(g_stream);
                compare_outputs(got, ref, 1, max_abs, min_cos);
                std::snprintf(what, sizeof what, "%s split == small walk (len %d, <= 1e-4)", name,
                              capacity);
                check(max_abs <= 1e-4, what);
            }
        }
        cudaFree(d_q);
        cudaFree(d_out_q);
        cudaFree(d_out_ref);
        cudaFree(d_partials);
        cudaFree(d_qdata);
        cudaFree(d_qscale);
        cudaFree(d_bf16);
    }

    // ---- 4. the elastic growth round-trip on a real engine ----
    {
        C3GpuConfig cfg = C3GpuConfig::cascade3_default();
        cfg.n_slots = 2;  // slot 0 forces the growth; slot 1's prefix survives it untouched
        cfg.kv_capacity = 65536;  // the ceiling: the ladder grows 16K -> 32K -> 64K
        cfg.kv_dtype = C3KvDtype::Q8;
        cfg.elastic_kv = true;
        cfg.expert_dtype = C3GpuExpertDtype::Q4G32;
        C3GpuEngine engine;
        std::string err;
        const int resident0 = 64;
        if (engine.init(cfg, resident0, g_stream, err) != cudaSuccess) {
            std::fprintf(stderr, "FAIL: the growth test's engine init: %s\n", err.c_str());
            return 1;
        }
        check(engine.kv_tier() == 16384, "the engine starts at the 16K tier");
        check(engine.kv_dtype() == C3KvDtype::Q8, "the engine's dtype is the config's q8");
        check(engine.kv_bytes_per_token() == 3120, "the q8 rate is 3,120 B/token");

        // Two deterministic prefixes: 10K tokens (fits the first tier, both slots) and 40K
        // (forces the ladder to the ceiling on slot 0).
        const int small_pos = 10000, big_pos = 40000;
        std::vector<uint8_t> snap_small(c3_host_snap_kv_bytes(small_pos, C3KvDtype::Q8));
        std::vector<uint8_t> snap_big(c3_host_snap_kv_bytes(big_pos, C3KvDtype::Q8));
        {
            uint64_t r = c3_gpu_splitmix_seed(0x47724f575448ull);  // 'GROWTH'
            for (auto& b : snap_small) b = static_cast<uint8_t>(c3_gpu_draw01(r) * 256.0);
            for (auto& b : snap_big) b = static_cast<uint8_t>(c3_gpu_draw01(r) * 256.0);
        }
        for (int slot = 0; slot < 2; ++slot) {
            check(engine.restore_slot_kv_prefix(slot, snap_small.data(), small_pos, g_stream) ==
                      cudaSuccess,
                  "the 10K prefix restores into the first tier (no growth)");
            engine.set_kv_pos(slot, small_pos);
        }
        check(engine.kv_tier() == 16384, "no growth below the tier");
        check(engine.restore_slot_kv_prefix(0, snap_big.data(), big_pos, g_stream) == cudaSuccess,
              "the 40K prefix adopts on slot 0 (the tier grows under it)");
        engine.set_kv_pos(0, big_pos);
        check(engine.kv_tier() == 65536, "the tier grew 16K -> 32K -> 64K (the ladder's doubling)");

        // The pool gave up exactly the tier delta in whole-expert slots (both slots' KV
        // grew, so the delta is twice one slot's).
        const size_t expert_bytes =
            c3_gpu_routed_expert_bytes_q4g32(A::kDModel, C3MoeDims::kMoeIntermediate);
        const size_t tier_delta =
            static_cast<size_t>(65536 - 16384) * 3120u * 2u;  // q8 growth, two slots
        const size_t want_pool =
            static_cast<size_t>(resident0) * expert_bytes > tier_delta
                ? (static_cast<size_t>(resident0) * expert_bytes - tier_delta) / expert_bytes
                : 0;
        char what[160];
        std::snprintf(what, sizeof what, "the pool shrank by the tier delta: %d slots",
                      engine.pool_slots());
        check(static_cast<size_t>(engine.pool_slots()) == want_pool, what);

        // The growth's D2D walk preserved the UNTOUCHED slot's prefix byte-for-byte, and
        // slot 0's big prefix restored whole into the new buffers.
        std::vector<uint8_t> back_small(snap_small.size()), back_big(snap_big.size());
        check(engine.save_slot_kv_prefix(1, back_small.data(), small_pos, g_stream) == cudaSuccess,
              "slot 1's small prefix saves cleanly");
        check(engine.save_slot_kv_prefix(0, back_big.data(), big_pos, g_stream) == cudaSuccess,
              "slot 0's big prefix saves cleanly");
        check(std::memcmp(back_small.data(), snap_small.data(), snap_small.size()) == 0,
              "slot 1's 10K prefix survived the growth byte-for-byte (the D2D walk)");
        check(std::memcmp(back_big.data(), snap_big.data(), snap_big.size()) == 0,
              "slot 0's 40K prefix restored byte-for-byte into the grown tier");

        // A parked conversation gives back a shorter boundary of itself: the host copy holds
        // big_pos tokens, 12,345 of them come back, and the row after them is not touched.
        {
            const int part = 12345;
            check(engine.restore_slot_kv_prefix(1, snap_big.data(), part, g_stream, big_pos) ==
                      cudaSuccess,
                  "12,345 tokens restore out of the 40K copy");
            std::vector<uint8_t> got(c3_host_snap_kv_bytes(part, C3KvDtype::Q8));
            check(engine.save_slot_kv_prefix(1, got.data(), part, g_stream) == cudaSuccess,
                  "the part saves back");
            const size_t from = c3_host_snap_plane_chunk_bytes(big_pos, C3KvDtype::Q8);
            const size_t to = c3_host_snap_plane_chunk_bytes(part, C3KvDtype::Q8);
            const size_t rows = static_cast<size_t>(part) * 128u, scales = static_cast<size_t>(part) * 2u;
            bool same = true;
            for (size_t p = 0; p < kC3HostSnapPlanes; ++p)
                same = same &&
                       std::memcmp(got.data() + p * to, snap_big.data() + p * from, rows) == 0 &&
                       std::memcmp(got.data() + p * to + rows,
                                   snap_big.data() + p * from + static_cast<size_t>(big_pos) * 128u,
                                   scales) == 0;
            check(same, "every plane holds the head of its longer chunk, data and scales");
            check(engine.restore_slot_kv_prefix(1, snap_small.data(), small_pos, g_stream, part - 5000) ==
                      cudaErrorInvalidValue,
                  "a copy shorter than what is asked of it is refused");
        }

        // The ceiling still guards: past 65536 the restore is refused, and a rewind restore
        // (smaller than the tier) leaves the tier alone.
        std::vector<uint8_t> too_big(c3_host_snap_kv_bytes(70000, C3KvDtype::Q8));
        check(engine.restore_slot_kv_prefix(0, too_big.data(), 70000, g_stream) ==
                  cudaErrorInvalidValue,
              "a prefix past the ceiling is refused (the slot is full)");
        check(engine.restore_slot_kv_prefix(0, snap_small.data(), small_pos, g_stream) ==
                  cudaSuccess,
              "a rewind restore into the grown tier runs");
        check(engine.kv_tier() == 65536, "the rewind restore does not shrink the tier");

        engine.destroy();
    }

    cudaStreamDestroy(g_stream);
    if (g_failures != 0) {
        std::fprintf(stderr, "c3_gpu_kvq_cuda_test: %d check(s), %d failure(s)\n", g_checks,
                     g_failures);
        return 1;
    }
    std::printf("c3_gpu_kvq_cuda_test: %d check(s) - all checks passed\n", g_checks);
    return 0;
}
