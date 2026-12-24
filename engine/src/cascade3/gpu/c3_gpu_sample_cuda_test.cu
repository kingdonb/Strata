// engine/src/cascade3/gpu/c3_gpu_sample_cuda_test.cu - the sampled decode's on-card
// parity check.  The three sampled-decode kernels (c3_gpu_run_sample_kernels, the exact
// production entry decode_step_sample_gpu wraps) must answer what the exact host sampler
// (c3_gpu_sample_token_u) answers from the same logits row and the same draw u - and the
// rows the card cannot answer exactly (an overflow past the 1024-candidate scratch, or a
// nucleus reaching past the candidate cutoff) must come back as the -1 sentinel the
// engine's sampled path falls back on.  No timing here: this is a correctness check, the
// benchmark loops live on the hardware that owns them.
//
//   cmake -S engine/src/cascade3/gpu -B build-c3-gpu && cmake --build build-c3-gpu -j
//   ctest --test-dir build-c3-gpu            # runs on a card; skips cleanly without one
//
// The parity is on token ids, not floats: the GPU's expf / parallel double reduces /
// (float)u draw sit within a few ulp of the host's, which only matters at a draw-walk
// boundary - the rows here keep safe margins, and the exact-answer rows are exactly the
// ones the guard sends to the host.

#include "c3_gpu_engine.hpp"

#include <cmath>
#include <cstdio>
#include <vector>

namespace {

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

// The test rows, all kC3GpuVocab wide.
//
//   0 peaked:            a few spikes over a descending baseline - the sampled path's
//                        bread and butter; the GPU token must equal the host's token.
//   1 overflow:          every logit equal - all 131072 tokens pass the cutoff, far past
//                        the 1024-pair scratch; the GPU must answer -1.
//   2 tail guard:        one dominant peak, the rest just below the cutoff - the
//                        candidates' whole mass stays under top_p, the nucleus the host
//                        walks reaches past the cutoff; the GPU must answer -1.
//   3 single candidate:  a sharp peak and a cold floor at a tiny temperature - exactly
//                        one token passes the cutoff; the GPU must equal the host.
constexpr int kRowPeaked = 0;
constexpr int kRowOverflow = 1;
constexpr int kRowTailGuard = 2;
constexpr int kRowSingle = 3;

void make_row(std::vector<float>& row, int kind) {
    const int n = kC3GpuVocab;
    row.assign(static_cast<size_t>(n), 0.0f);
    switch (kind) {
    case kRowPeaked:
        for (int i = 0; i < n; ++i) row[static_cast<size_t>(i)] = 5.0f - 0.0001f * (float)i;
        row[7] = 20.0f;
        row[3] = 18.5f;
        row[11] = 17.0f;
        row[4096] = 12.0f;
        row[99991] = 10.5f;
        break;
    case kRowOverflow:
        for (int i = 0; i < n; ++i) row[static_cast<size_t>(i)] = 5.0f;
        break;
    case kRowTailGuard:
        row[0] = 0.0f;
        for (int i = 1; i < n; ++i) row[static_cast<size_t>(i)] = -14.5f;  // below the cutoff
        break;
    case kRowSingle:
        row[9] = 10.0f;
        for (int i = 0; i < n; ++i)
            if (i != 9) row[static_cast<size_t>(i)] = 9.0f;
        break;
    default:
        break;
    }
}

// One device run of the production kernel entry on `row`; the token (or -1) lands in
// *out_tok, the launcher's cudaError_t in the return.  *dbg_state takes the state struct
// back (the on-failure dump reads it).  *out_nf (nullable) takes the F5 non-finite flag.
int run_device(const std::vector<float>& row, const C3SampleParams& p, float u, int* out_tok,
               cudaStream_t stream, C3GpuSampleState* dbg_state, int* out_nf = nullptr) {
    const int n = kC3GpuVocab;
    float* d_logits = nullptr;
    C3GpuArgmaxPartial* d_partials = nullptr;
    C3GpuSampleState* d_state = nullptr;
    C3GpuSampleCand* d_cand = nullptr;
    int* d_out = nullptr;
    int* d_nf = nullptr;
    if (cudaMalloc((void**)&d_logits, sizeof(float) * (size_t)n) != cudaSuccess ||
        cudaMalloc((void**)&d_partials, sizeof(C3GpuArgmaxPartial) * (size_t)kC3GpuMaxArgmaxBlocks) !=
            cudaSuccess ||
        cudaMalloc((void**)&d_state, sizeof(C3GpuSampleState)) != cudaSuccess ||
        cudaMalloc((void**)&d_cand, sizeof(C3GpuSampleCand) * (size_t)kC3SampleMaxCand) != cudaSuccess ||
        cudaMalloc((void**)&d_out, sizeof(int)) != cudaSuccess ||
        cudaMalloc((void**)&d_nf, sizeof(int)) != cudaSuccess) {
        std::fprintf(stderr, "FAIL: the device allocations failed\n");
        return -2;
    }
    int rc = -2;
    if (cudaMemcpyAsync(d_logits, row.data(), sizeof(float) * (size_t)n, cudaMemcpyHostToDevice,
                        g_stream) == cudaSuccess) {
        const int n_blocks = kC3GpuMaxArgmaxBlocks < (n + 255) / 256 ? kC3GpuMaxArgmaxBlocks
                                                                     : (n + 255) / 256;
        rc = static_cast<int>(c3_gpu_run_sample_kernels(d_logits, n, p, u, d_partials, n_blocks,
                                                        d_state, d_cand, d_out, d_nf, g_stream));
        if (rc == 0 &&
            cudaMemcpyAsync(out_tok, d_out, sizeof(int), cudaMemcpyDeviceToHost, g_stream) ==
                cudaSuccess &&
            cudaMemcpyAsync(dbg_state, d_state, sizeof(C3GpuSampleState), cudaMemcpyDeviceToHost,
                            g_stream) == cudaSuccess &&
            (out_nf == nullptr ||
             cudaMemcpyAsync(out_nf, d_nf, sizeof(int), cudaMemcpyDeviceToHost, g_stream) ==
                 cudaSuccess) &&
            cudaStreamSynchronize(g_stream) == cudaSuccess) {
            // the D2H landed
        } else if (rc == 0) {
            rc = -2;
        }
    }
    cudaFree(d_logits);
    cudaFree(d_partials);
    cudaFree(d_state);
    cudaFree(d_cand);
    cudaFree(d_out);
    cudaFree(d_nf);
    return rc;
}

void test_matrix(const std::vector<float>& row, int kind) {
    struct Case {
        C3SampleParams p;
        int seeds;  // the draw stream's seeds 1..seeds
        bool expect_fallback;
    };
    // The Web UI's default shape leads every matrix.  The peaked row takes the full
    // sweep (its baseline sits far below the cutoff at every temperature here); the
    // special rows take the cases that exercise exactly their one behavior.
    // The peaked row takes the sweep: the equality cases close their nucleus well inside
    // the candidate set (the descending baseline's dust sits below the cutoff at these
    // temperatures), the last two are the fallback roads a merely "peaked-looking" row
    // can still hit - a hot temperature overflowing the 1024-pair scratch, and a wide
    // top_p whose nucleus would reach into the just-below-cutoff dust.
    const Case peaked[] = {
        {C3SampleParams{0.6f, 0.95f, 0}, 8, false},    // the Web UI's default shape
        {C3SampleParams{0.6f, 1.0f, 0}, 8, false},     // no cutoffs
        {C3SampleParams{0.6f, 0.9f, 40}, 8, false},    // top-k and top-p together
        {C3SampleParams{0.7f, 1.0f, 1}, 4, false},     // top_k 1 = the argmax
        {C3SampleParams{1.0f, 0.5f, 0}, 4, false},     // a tight nucleus
        {C3SampleParams{1.0f, 0.9f, 0}, 4, false},     // closes at the second token
        {C3SampleParams{1.0f, 0.99f, 0}, 4, false},    // closes at the third
        {C3SampleParams{0.02f, 0.95f, 0}, 4, false},   // a cold row: the top peak only
        {C3SampleParams{1.5f, 1.0f, 0}, 2, true},      // hot: ~60k pass the cutoff - overflow
        {C3SampleParams{1.0f, 0.999f, 0}, 2, true},    // the nucleus would reach the dust
    };
    const Case single[] = {
        {C3SampleParams{0.02f, 0.95f, 0}, 4, false},
        {C3SampleParams{0.02f, 1.0f, 0}, 4, false},
        {C3SampleParams{0.02f, 0.9f, 40}, 4, false},
        {C3SampleParams{0.02f, 1.0f, 1}, 4, false},
    };
    const Case overflow[] = {
        {C3SampleParams{0.6f, 0.95f, 0}, 2, true},
        {C3SampleParams{1.0f, 1.0f, 0}, 2, true},
    };
    const Case tail[] = {
        {C3SampleParams{1.0f, 0.999f, 0}, 2, true},   // the nucleus reaches past the cutoff
        {C3SampleParams{1.0f, 0.9f, 0}, 2, false},    // ... and closes inside it (token 0)
    };
    const Case* cases = peaked;
    int n_cases = static_cast<int>(sizeof(peaked) / sizeof(peaked[0]));
    if (kind == kRowSingle) {
        cases = single;
        n_cases = static_cast<int>(sizeof(single) / sizeof(single[0]));
    } else if (kind == kRowOverflow) {
        cases = overflow;
        n_cases = static_cast<int>(sizeof(overflow) / sizeof(overflow[0]));
    } else if (kind == kRowTailGuard) {
        cases = tail;
        n_cases = static_cast<int>(sizeof(tail) / sizeof(tail[0]));
    }
    std::vector<float> prob(static_cast<size_t>(kC3GpuVocab));
    std::vector<int> order;
    C3GpuSampleState dbg{};
    for (int ci = 0; ci < n_cases; ++ci) {
        const Case& c = cases[ci];
        for (int seed = 1; seed <= c.seeds; ++seed) {
            uint64_t rng = c3_gpu_splitmix_seed(static_cast<uint64_t>(seed));
            const double u = c3_gpu_draw01(rng);
            const int host =
                c3_gpu_sample_token_u(row.data(), kC3GpuVocab, c.p, u, prob, order);
            int tok = -7;
            int nf = -1;
            const int rc =
                run_device(row, c.p, static_cast<float>(u), &tok, g_stream, &dbg, &nf);
            check(rc == 0, "the sampled kernels run cleanly");
            check(nf == 0, "the finite matrix row raises no non-finite flag (no false positive)");
            if (c.expect_fallback) {
                if (tok != -1)
                    std::fprintf(stderr,
                                 "  [dbg] row %d T %.2f top_p %.2f top_k %d seed %d: tok %d, "
                                 "count %d sum %.17g zmax %.9g\n",
                                 kind, c.p.temperature, c.p.top_p, c.p.top_k, seed, tok, dbg.count,
                                 dbg.sum, dbg.zmax);
                check(tok == -1, "the fallback row answers the -1 sentinel (the engine falls back)");
                check(host >= 0 && host < kC3GpuVocab,
                      "the host fallback answers a token in range");
            } else {
                char what[160];
                std::snprintf(what, sizeof(what),
                              "GPU token %d == host token %d (row %d, T %.2f top_p %.2f top_k %d seed %d)",
                              tok, host, kind, c.p.temperature, c.p.top_p, c.p.top_k, seed);
                if (tok != host)
                    std::fprintf(stderr,
                                 "  [dbg] count %d sum %.17g zmax %.9g\n",
                                 dbg.count, dbg.sum, dbg.zmax);
                check(tok == host, what);
            }
        }
    }
}

}  // namespace

int main() {
    int dev = 0;
    const cudaError_t dev_rc = cudaGetDeviceCount(&dev);
    if (dev_rc != cudaSuccess || dev == 0) {
        std::printf("c3_gpu_sample_cuda_test: no CUDA device (%s), skipped\n",
                    cudaGetErrorString(dev_rc));
        return 0;
    }
    std::printf("c3_gpu_sample_cuda_test: parity of the on-card sampler vs the exact host one\n");
    if (cudaStreamCreateWithFlags(&g_stream, cudaStreamNonBlocking) != cudaSuccess) {
        std::fprintf(stderr, "FAIL: the test stream creation failed\n");
        return 1;
    }
    std::vector<float> row;
    for (const int kind : {kRowPeaked, kRowOverflow, kRowTailGuard, kRowSingle}) {
        make_row(row, kind);
        test_matrix(row, kind);
    }
    // The contract the engine relies on: a greedy request never reaches the kernels.
    {
        make_row(row, kRowPeaked);
        float* d_logits = nullptr;
        C3GpuArgmaxPartial* d_partials = nullptr;
        C3GpuSampleState* d_state = nullptr;
        C3GpuSampleCand* d_cand = nullptr;
        int* d_out = nullptr;
        cudaMalloc((void**)&d_logits, sizeof(float) * (size_t)kC3GpuVocab);
        cudaMalloc((void**)&d_partials, sizeof(C3GpuArgmaxPartial) * (size_t)kC3GpuMaxArgmaxBlocks);
        cudaMalloc((void**)&d_state, sizeof(C3GpuSampleState));
        cudaMalloc((void**)&d_cand, sizeof(C3GpuSampleCand) * (size_t)kC3SampleMaxCand);
        cudaMalloc((void**)&d_out, sizeof(int));
        cudaMemcpy(d_logits, row.data(), sizeof(float) * (size_t)kC3GpuVocab,
                   cudaMemcpyHostToDevice);
        const C3SampleParams greedy{0.0f, 1.0f, 0};
        const int rc = static_cast<int>(c3_gpu_run_sample_kernels(
            d_logits, kC3GpuVocab, greedy, 0.0f, d_partials, kC3GpuMaxArgmaxBlocks, d_state,
            d_cand, d_out, nullptr, g_stream));
        check(rc == cudaErrorInvalidValue, "temperature <= 0 is refused at the kernel entry");
        cudaFree(d_logits);
        cudaFree(d_partials);
        cudaFree(d_state);
        cudaFree(d_cand);
        cudaFree(d_out);
    }
    // The F5 non-finite flag: a poisoned row raises it, a finite row does not, and the
    // argmax's token answer is unchanged by the flag's plumbing (a NaN never won a
    // comparison before; it does not win now - the flag is what lets the host refuse).
    {
        std::printf("c3_gpu_sample_cuda_test: the non-finite flag (F5)\n");
        // The finite reference: the peaked row's sampled pick and the greedy argmax.
        make_row(row, kRowPeaked);
        int tok_finite = -7, nf_finite = -1;
        C3GpuSampleState dbg{};
        const C3SampleParams hot{1.0f, 1.0f, 0};
        check(run_device(row, hot, 0.5f, &tok_finite, g_stream, &dbg, &nf_finite) == 0 &&
                  nf_finite == 0,
              "the finite row: no flag");
        // One NaN logit: the flag fires.  The sampled pick is NOT comparable here - the
        // NaN poisons the exp-sum too - the flag is the contract (the engine refuses the
        // row before any pick is used).
        std::vector<float> poisoned = row;
        poisoned[12345] = std::nanf("");
        int tok_poison = -7, nf_poison = -1;
        check(run_device(poisoned, hot, 0.5f, &tok_poison, g_stream, &dbg, &nf_poison) == 0,
              "the poisoned row's kernels run cleanly");
        check(nf_poison == 1, "the poisoned row raises the flag");
        // An all-NaN row: the flag fires; the degenerate nothing-won case answers the
        // sentinel the engine's fallback road handles (-1 for the sampled road).
        std::vector<float> all_nan(static_cast<size_t>(kC3GpuVocab), std::nanf(""));
        int tok_nan = -7, nf_nan = -1;
        check(run_device(all_nan, hot, 0.5f, &tok_nan, g_stream, &dbg, &nf_nan) == 0,
              "the all-NaN row's kernels run cleanly");
        check(nf_nan == 1, "the all-NaN row raises the flag");
        // The greedy argmax road: the flag rides it too, the null flag out is compatible.
        // The token reference is the FINITE row's greedy argmax (a NaN never wins a
        // comparison, so the poisoned row's argmax must be the same token).
        {
            float* d_logits = nullptr;
            C3GpuArgmaxPartial* d_partials = nullptr;
            int* d_out = nullptr;
            int* d_nf = nullptr;
            cudaMalloc((void**)&d_logits, sizeof(float) * (size_t)kC3GpuVocab);
            cudaMalloc((void**)&d_partials, sizeof(C3GpuArgmaxPartial) * (size_t)kC3GpuMaxArgmaxBlocks);
            cudaMalloc((void**)&d_out, sizeof(int));
            cudaMalloc((void**)&d_nf, sizeof(int));
            int tok_ref = -7, nf_ref = -1;
            cudaMemcpy(d_logits, row.data(), sizeof(float) * (size_t)kC3GpuVocab,
                       cudaMemcpyHostToDevice);
            int rc = static_cast<int>(c3_gpu_launch_argmax(
                d_logits, kC3GpuVocab, d_partials, kC3GpuMaxArgmaxBlocks, d_out, d_nf, g_stream));
            if (rc == 0 &&
                cudaMemcpyAsync(&tok_ref, d_out, sizeof(int), cudaMemcpyDeviceToHost, g_stream) ==
                    cudaSuccess &&
                cudaMemcpyAsync(&nf_ref, d_nf, sizeof(int), cudaMemcpyDeviceToHost, g_stream) ==
                    cudaSuccess &&
                cudaStreamSynchronize(g_stream) == cudaSuccess) {
            } else {
                rc = -2;
            }
            check(rc == 0 && nf_ref == 0,
                  "the finite row's greedy argmax: no flag");
            cudaMemcpy(d_logits, poisoned.data(), sizeof(float) * (size_t)kC3GpuVocab,
                       cudaMemcpyHostToDevice);
            rc = static_cast<int>(c3_gpu_launch_argmax(
                d_logits, kC3GpuVocab, d_partials, kC3GpuMaxArgmaxBlocks, d_out, d_nf, g_stream));
            int tok_g = -7, nf_g = -1;
            if (rc == 0 &&
                cudaMemcpyAsync(&tok_g, d_out, sizeof(int), cudaMemcpyDeviceToHost, g_stream) ==
                    cudaSuccess &&
                cudaMemcpyAsync(&nf_g, d_nf, sizeof(int), cudaMemcpyDeviceToHost, g_stream) ==
                    cudaSuccess &&
                cudaStreamSynchronize(g_stream) == cudaSuccess) {
            } else {
                rc = -2;
            }
            check(rc == 0, "the greedy argmax runs cleanly on the poisoned row");
            check(nf_g == 1, "the greedy argmax's flag fires on the poisoned row");
            check(tok_g == tok_ref,
                  "the poisoned row's greedy argmax is the finite row's argmax (NaN never wins)");
            // Null compat: the kernels write the token without the flag out.
            cudaMemcpy(d_logits, row.data(), sizeof(float) * (size_t)kC3GpuVocab,
                       cudaMemcpyHostToDevice);
            rc = static_cast<int>(c3_gpu_launch_argmax(d_logits, kC3GpuVocab, d_partials,
                                                       kC3GpuMaxArgmaxBlocks,
                                                       d_out, nullptr, g_stream));
            int tok_null = -7;
            if (rc == 0 &&
                cudaMemcpyAsync(&tok_null, d_out, sizeof(int), cudaMemcpyDeviceToHost,
                                g_stream) == cudaSuccess &&
                cudaStreamSynchronize(g_stream) == cudaSuccess) {
            } else {
                rc = -2;
            }
            check(rc == 0 && tok_null == tok_ref,
                  "the null flag out is compatible (the token is unchanged)");
            cudaFree(d_logits);
            cudaFree(d_partials);
            cudaFree(d_out);
            cudaFree(d_nf);
        }
    }
    cudaStreamDestroy(g_stream);
    if (g_failures != 0) {
        std::fprintf(stderr, "c3_gpu_sample_cuda_test: %d check(s), %d failure(s)\n", g_checks,
                     g_failures);
        return 1;
    }
    std::printf("c3_gpu_sample_cuda_test: %d check(s) - all checks passed\n", g_checks);
    return 0;
}
