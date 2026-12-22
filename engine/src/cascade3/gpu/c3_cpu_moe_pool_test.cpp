// engine/src/cascade3/gpu/c3_cpu_moe_pool_test.cpp - the standalone CPU test for the
// Cascade-3 concurrent CPU-miss MoE pool (c3_cpu_moe_pool.hpp).  Needs no GPU, no
// toolkit, no downloads:
//   g++ -O2 -std=c++20 -Wall -Wextra c3_cpu_moe_pool_test.cpp -o c3_cpu_moe_pool_test -pthread
// (the parent CMakeLists.txt builds and registers the same binary as
// c3_cpu_moe_pool_test, with Threads::Threads linked).
//
// What it checks:
//   1. Parity: every thread count {1, 2, 4, 6} running 1..6 concurrent jobs produces
//      each job's out[d_model] within 1e-4 of the serial scalar chain (per up row,
//      dot_row_fp32, squared ReLU, then per down row dot_row_fp32 into out);
//   2. Determinism: the outputs are bitwise identical across thread counts and across
//      100+ consecutive dispatches (a row's arithmetic does not depend on which worker
//      or 4-row chunk computed it);
//   3. The real Cascade-3 MoE shape (d_model 2688, moe_inter 1856, 6 jobs): parity and
//      cross-thread bitwise equality at full size;
//   4. Dormant lifecycle: a pool never started (and one start(0)'d) spawns no threads,
//      runs both passes serially on the calling thread with the same results, and a
//      re-start joins the old workers and respawns;
//   5. Blocking run_experts and start_async + wait produce bitwise-equal outputs;
//   6. The defensive shapes: n_jobs == 0 touches nothing, a shape c3_q4g32_cols_ok
//      rejects zeroes the outputs instead of reading scratch garbage;
//   7. Per-job activation rows: one expert hit by several (token, expert) pair jobs - the
//      prefill light-miss shape - runs every job against its own x row (and a null-x job
//      against the dispatch's shared row), bitwise-stable across thread counts;
//   8. Clean shutdown: repeated start/destroy cycles join every worker (the test
//      finishing is the proof; CTest adds a TIMEOUT on top).
#include "c3_cpu_moe_pool.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace strata::cascade3;
using namespace strata::cascade3::gpu;

namespace {

int checks = 0;
int failures = 0;

void check(bool ok, const char* what) {
    ++checks;
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}

void check_msg(bool ok, const std::string& what) {
    ++checks;
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

// Deterministic pseudo-random values (splitmix64; no <random>, so every platform agrees).
struct SplitMix64 {
    uint64_t s;
    explicit SplitMix64(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
};

// Standard normal via Box-Muller on two 53-bit uniforms in (0, 1).
float gaussian(SplitMix64& rng) {
    const double u1 = (static_cast<double>(rng.next() >> 11) + 0.5) / 9007199254740992.0;
    const double u2 = (static_cast<double>(rng.next() >> 11) + 0.5) / 9007199254740992.0;
    return static_cast<float>(std::sqrt(-2.0 * std::log(u1)) *
                              std::cos(6.283185307179586476925286766559 * u2));
}

// One synthetic expert slot in the engine's layout: moe_inter up rows of
// row_bytes(d_model) bytes, then d_model down rows of row_bytes(moe_inter) bytes.
std::vector<uint8_t> make_expert(int d_model, int moe_inter, float weight_sigma,
                                 SplitMix64& rng) {
    const size_t urb = quant::c3_q4g32_row_bytes(d_model);
    const size_t drb = quant::c3_q4g32_row_bytes(moe_inter);
    std::vector<uint8_t> expert(static_cast<size_t>(moe_inter) * urb +
                                static_cast<size_t>(d_model) * drb);
    std::vector<float> w(static_cast<size_t>(d_model) > static_cast<size_t>(moe_inter)
                             ? static_cast<size_t>(d_model)
                             : static_cast<size_t>(moe_inter));
    for (int r = 0; r < moe_inter; ++r) {
        for (int c = 0; c < d_model; ++c)
            w[static_cast<size_t>(c)] = weight_sigma * gaussian(rng);
        quant::c3_q4g32_pack_row(w.data(), d_model, expert.data() + static_cast<size_t>(r) * urb);
    }
    uint8_t* down = expert.data() + static_cast<size_t>(moe_inter) * urb;
    for (int r = 0; r < d_model; ++r) {
        for (int c = 0; c < moe_inter; ++c)
            w[static_cast<size_t>(c)] = weight_sigma * gaussian(rng);
        quant::c3_q4g32_pack_row(w.data(), moe_inter, down + static_cast<size_t>(r) * drb);
    }
    return expert;
}

// The serial scalar chain the pool is judged against.
void run_serial_reference(const std::vector<uint8_t>& expert, const float* x, int d_model,
                          int moe_inter, float* out) {
    const size_t urb = quant::c3_q4g32_row_bytes(d_model);
    const size_t drb = quant::c3_q4g32_row_bytes(moe_inter);
    std::vector<float> h(static_cast<size_t>(moe_inter));
    for (int r = 0; r < moe_inter; ++r) {
        const float v = quant::c3_q4g32_dot_row_fp32(expert.data() + static_cast<size_t>(r) * urb,
                                                     x, d_model);
        h[static_cast<size_t>(r)] = v > 0.0f ? v * v : 0.0f;
    }
    const uint8_t* down = expert.data() + static_cast<size_t>(moe_inter) * urb;
    for (int r = 0; r < d_model; ++r)
        out[r] = quant::c3_q4g32_dot_row_fp32(down + static_cast<size_t>(r) * drb, h.data(),
                                              moe_inter);
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float worst = 0.0f;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i)
        worst = std::max(worst, std::fabs(a[i] - b[i]));
    return worst;
}

void test_pool_parity_and_determinism() {
    SplitMix64 rng(0xC3F00D5EEDull);
    const int d_model = 64;
    const int moe_inter = 96;
    const int n_jobs = 6;
    const int epochs = 120;  // 100+ consecutive dispatches, as the pool contract asks
    const int thread_counts[4] = {1, 2, 4, 6};

    std::vector<float> x(static_cast<size_t>(d_model));
    for (int i = 0; i < d_model; ++i) x[static_cast<size_t>(i)] = 0.05f * gaussian(rng);
    std::vector<std::vector<uint8_t>> experts;
    std::vector<std::vector<float>> outs;
    std::vector<std::vector<float>> refs;
    std::vector<C3CpuExpertJob> jobs(static_cast<size_t>(n_jobs));
    for (int j = 0; j < n_jobs; ++j) {
        experts.push_back(make_expert(d_model, moe_inter, 0.02f, rng));
        outs.emplace_back(static_cast<size_t>(d_model), -999.0f);
        refs.emplace_back(static_cast<size_t>(d_model), 0.0f);
        run_serial_reference(experts.back(), x.data(), d_model, moe_inter, refs.back().data());
        jobs[static_cast<size_t>(j)] = {experts.back().data(), outs.back().data()};
    }

    // Bitwise cross-thread canon: whatever thread count 1 produces first, every later
    // (thread count, epoch) pair must reproduce bit for bit.
    std::vector<std::vector<float>> canon;
    for (int tc : thread_counts) {
        C3CpuMoePool pool;
        pool.start(tc);
        check_msg(pool.threads() == tc,
                  "start(" + std::to_string(tc) + ") reports " +
                      std::to_string(pool.threads()) + " workers");
        for (int e = 0; e < epochs; ++e) {
            // Alternate the blocking and the async paths; both must agree.
            if (e % 2 == 0) {
                pool.run_experts(jobs.data(), n_jobs, x.data(), d_model, moe_inter,
                                 quant::c3_q4g32_row_bytes(d_model));
            } else {
                pool.start_async(jobs.data(), n_jobs, x.data(), d_model, moe_inter,
                                 quant::c3_q4g32_row_bytes(d_model));
                pool.wait();
            }
            for (int j = 0; j < n_jobs; ++j) {
                const size_t ji = static_cast<size_t>(j);
                check_msg(max_abs_diff(outs[ji], refs[ji]) < 1e-4f,
                          "pool tracks the serial scalar chain (threads " +
                              std::to_string(tc) + ", job " + std::to_string(j) +
                              ", epoch " + std::to_string(e) + ", diff " +
                              std::to_string(max_abs_diff(outs[ji], refs[ji])) + ")");
                if (canon.size() < static_cast<size_t>(n_jobs)) {
                    canon.push_back(outs[ji]);  // the first thread count's epoch fills the canon
                } else {
                    check_msg(std::memcmp(outs[ji].data(), canon[ji].data(),
                                          static_cast<size_t>(d_model) * sizeof(float)) == 0,
                              "outputs are bitwise identical across thread counts and epochs (threads " +
                                  std::to_string(tc) + ", job " + std::to_string(j) + ", epoch " +
                                  std::to_string(e) + ")");
                }
            }
        }
        // The destructor joins the workers; the test finishing proves no hang, and the
        // repeated start/destroy cycles below stress the join path further.
    }
    check_msg(canon.size() == static_cast<size_t>(n_jobs), "the canon filled in");
}

void test_full_dims_spot_check() {
    SplitMix64 rng(0xC3F11D5EEDull);
    const int d_model = 2688;
    const int moe_inter = 1856;
    const int n_jobs = 6;
    const size_t urb = quant::c3_q4g32_row_bytes(d_model);

    std::vector<float> x(static_cast<size_t>(d_model));
    for (int i = 0; i < d_model; ++i) x[static_cast<size_t>(i)] = 0.05f * gaussian(rng);
    std::vector<std::vector<uint8_t>> experts;
    std::vector<std::vector<float>> outs;
    std::vector<std::vector<float>> refs;
    std::vector<C3CpuExpertJob> jobs(static_cast<size_t>(n_jobs));
    for (int j = 0; j < n_jobs; ++j) {
        experts.push_back(make_expert(d_model, moe_inter, 0.02f, rng));
        outs.emplace_back(static_cast<size_t>(d_model), -999.0f);
        refs.emplace_back(static_cast<size_t>(d_model), 0.0f);
        run_serial_reference(experts.back(), x.data(), d_model, moe_inter, refs.back().data());
        jobs[static_cast<size_t>(j)] = {experts.back().data(), outs.back().data()};
    }

    std::vector<std::vector<float>> canon;
    const int thread_counts[4] = {1, 2, 4, 6};
    for (int tc : thread_counts) {
        C3CpuMoePool pool;
        pool.start(tc);
        pool.run_experts(jobs.data(), n_jobs, x.data(), d_model, moe_inter, urb);
        for (int j = 0; j < n_jobs; ++j) {
            const size_t ji = static_cast<size_t>(j);
            check_msg(max_abs_diff(outs[ji], refs[ji]) < 1e-4f,
                      "the real Cascade-3 MoE shape tracks the serial chain (threads " +
                          std::to_string(tc) + ", job " + std::to_string(j) + ", diff " +
                          std::to_string(max_abs_diff(outs[ji], refs[ji])) + ")");
            if (canon.empty())
                for (int k = 0; k < n_jobs; ++k) canon.push_back(outs[static_cast<size_t>(k)]);
            check_msg(std::memcmp(outs[ji].data(), canon[ji].data(),
                                  static_cast<size_t>(d_model) * sizeof(float)) == 0,
                      "the real MoE shape is bitwise identical across thread counts (threads " +
                          std::to_string(tc) + ", job " + std::to_string(j) + ")");
        }
    }
}

void test_dormant_lifecycle() {
    SplitMix64 rng(0xC3D05EEDull);
    const int d_model = 64;
    const int moe_inter = 96;
    const size_t urb = quant::c3_q4g32_row_bytes(d_model);
    std::vector<uint8_t> expert = make_expert(d_model, moe_inter, 0.02f, rng);
    std::vector<float> x(static_cast<size_t>(d_model));
    for (int i = 0; i < d_model; ++i) x[static_cast<size_t>(i)] = 0.05f * gaussian(rng);
    std::vector<float> out(static_cast<size_t>(d_model), -999.0f);
    std::vector<float> ref(static_cast<size_t>(d_model), 0.0f);
    run_serial_reference(expert, x.data(), d_model, moe_inter, ref.data());
    C3CpuExpertJob job{expert.data(), out.data()};

    // A pool never started: dormant by default, spawns nothing, still computes.
    {
        C3CpuMoePool pool;
        check(pool.threads() == 0, "a never-started pool has 0 workers");
        for (int e = 0; e < 10; ++e)
            pool.run_experts(&job, 1, x.data(), d_model, moe_inter, urb);
        check_msg(max_abs_diff(out, ref) < 1e-4f,
                  "a never-started pool computes serially on the calling thread");
    }
    // start(0): the same contract, spelled out.
    {
        C3CpuMoePool pool;
        pool.start(0);
        check(pool.threads() == 0, "start(0) spawns nothing");
        pool.run_experts(&job, 1, x.data(), d_model, moe_inter, urb);
        check_msg(max_abs_diff(out, ref) < 1e-4f, "start(0) computes serially");
        pool.start(0);
        check(pool.threads() == 0, "a second start(0) stays dormant");
        pool.run_experts(&job, 1, x.data(), d_model, moe_inter, urb);
        check_msg(max_abs_diff(out, ref) < 1e-4f, "still correct after the re-start");
    }
    // A re-start from 2 workers to 3: the old workers join, the new ones serve.
    {
        C3CpuMoePool pool;
        pool.start(2);
        check(pool.threads() == 2, "start(2) spawns 2 workers");
        pool.run_experts(&job, 1, x.data(), d_model, moe_inter, urb);
        check_msg(max_abs_diff(out, ref) < 1e-4f, "2 workers compute correctly");
        pool.start(3);
        check(pool.threads() == 3, "a re-start to 3 joins the old workers and respawns");
        pool.run_experts(&job, 1, x.data(), d_model, moe_inter, urb);
        check_msg(max_abs_diff(out, ref) < 1e-4f, "correct after the re-start to 3");
        pool.start(0);
        check(pool.threads() == 0, "a re-start to 0 joins everything and goes dormant");
        pool.run_experts(&job, 1, x.data(), d_model, moe_inter, urb);
        check_msg(max_abs_diff(out, ref) < 1e-4f, "correct after going dormant");
    }
}

void test_defensive_shapes() {
    SplitMix64 rng(0xC3DEFEA7ull);
    const int d_model = 64;
    const int moe_inter = 96;
    const size_t urb = quant::c3_q4g32_row_bytes(d_model);
    std::vector<uint8_t> expert = make_expert(d_model, moe_inter, 0.02f, rng);
    std::vector<float> x(static_cast<size_t>(d_model), 0.05f);

    {  // n_jobs == 0 touches nothing.
        std::vector<float> out(static_cast<size_t>(d_model), -7.0f);
        C3CpuExpertJob job{expert.data(), out.data()};
        C3CpuMoePool pool;
        pool.start(2);
        pool.run_experts(&job, 0, x.data(), d_model, moe_inter, urb);
        bool touched = false;
        for (float v : out) touched = touched || v != -7.0f;
        check(!touched, "n_jobs == 0 writes nothing");
    }
    {  // A shape c3_q4g32_cols_ok rejects zeroes the outputs (no scratch garbage).
        std::vector<float> out(static_cast<size_t>(d_model), -7.0f);
        C3CpuExpertJob job{expert.data(), out.data()};
        C3CpuMoePool pool;
        pool.start(2);
        pool.run_experts(&job, 1, x.data(), d_model, 33, urb);  // 33 fails cols_ok
        bool clean = true;
        for (float v : out) clean = clean && v == 0.0f;
        check(clean, "an invalid moe_inter zeroes the outputs instead of reading scratch");
    }
}

void test_per_job_x_rows() {
    SplitMix64 rng(0xC3B122E5ull);
    const int d_model = 64;
    const int moe_inter = 96;
    const size_t urb = quant::c3_q4g32_row_bytes(d_model);

    // The prefill light-miss shape: one expert hit by two tokens (jobs 0 and 1), a second
    // expert hit once with the dispatch's shared row (job 2, x null) and once with its own
    // row (job 3) - a mixed dispatch, both x conventions in flight together.
    const std::vector<uint8_t> expert_a = make_expert(d_model, moe_inter, 0.02f, rng);
    const std::vector<uint8_t> expert_b = make_expert(d_model, moe_inter, 0.02f, rng);
    const int n_jobs = 4;
    std::vector<std::vector<float>> xs;
    for (int j = 0; j < n_jobs; ++j) {
        xs.emplace_back(static_cast<size_t>(d_model));
        for (int i = 0; i < d_model; ++i) xs[static_cast<size_t>(j)][static_cast<size_t>(i)] = 0.05f * gaussian(rng);
    }
    std::vector<std::vector<float>> outs;
    std::vector<std::vector<float>> refs;
    std::vector<C3CpuExpertJob> jobs(static_cast<size_t>(n_jobs));
    for (int j = 0; j < n_jobs; ++j) {
        outs.emplace_back(static_cast<size_t>(d_model), -999.0f);
        refs.emplace_back(static_cast<size_t>(d_model), 0.0f);
    }
    jobs[0] = {expert_a.data(), outs[0].data(), xs[0].data()};
    jobs[1] = {expert_a.data(), outs[1].data(), xs[1].data()};  // the same expert, another token
    jobs[2] = {expert_b.data(), outs[2].data()};                // x null: the shared row
    jobs[3] = {expert_b.data(), outs[3].data(), xs[3].data()};
    run_serial_reference(expert_a, xs[0].data(), d_model, moe_inter, refs[0].data());
    run_serial_reference(expert_a, xs[1].data(), d_model, moe_inter, refs[1].data());
    run_serial_reference(expert_b, xs[2].data(), d_model, moe_inter, refs[2].data());
    run_serial_reference(expert_b, xs[3].data(), d_model, moe_inter, refs[3].data());

    std::vector<std::vector<float>> canon;
    const int thread_counts[4] = {1, 2, 4, 6};
    for (int tc : thread_counts) {
        C3CpuMoePool pool;
        pool.start(tc);
        pool.run_experts(jobs.data(), n_jobs, xs[2].data(), d_model, moe_inter, urb);
        for (int j = 0; j < n_jobs; ++j) {
            const size_t ji = static_cast<size_t>(j);
            check_msg(max_abs_diff(outs[ji], refs[ji]) < 1e-4f,
                      "per-job x dispatch tracks the serial chain (threads " +
                          std::to_string(tc) + ", job " + std::to_string(j) + ", diff " +
                          std::to_string(max_abs_diff(outs[ji], refs[ji])) + ")");
            if (canon.size() < static_cast<size_t>(n_jobs)) {
                canon.push_back(outs[ji]);
            } else {
                check_msg(std::memcmp(outs[ji].data(), canon[ji].data(),
                                      static_cast<size_t>(d_model) * sizeof(float)) == 0,
                          "per-job x dispatch is bitwise identical across thread counts (threads " +
                              std::to_string(tc) + ", job " + std::to_string(j) + ")");
            }
        }
    }
    // The per-job rows really took effect: two tokens through the SAME expert disagree.
    check_msg(max_abs_diff(outs[0], outs[1]) > 1e-6f,
              "two (token, expert) jobs of one expert ran their own rows, not one shared row");
    // The null-x job ran the dispatch's shared row (xs[2] is what run_experts received).
    check_msg(max_abs_diff(outs[2], refs[2]) < 1e-4f,
              "a null-x job fell back to the dispatch's shared x_norm row");
}

void test_clean_shutdown() {
    SplitMix64 rng(0xC3F1B17ull);
    const int d_model = 64;
    const int moe_inter = 96;
    const size_t urb = quant::c3_q4g32_row_bytes(d_model);
    std::vector<uint8_t> expert = make_expert(d_model, moe_inter, 0.02f, rng);
    std::vector<float> x(static_cast<size_t>(d_model), 0.05f);
    std::vector<float> out(static_cast<size_t>(d_model), -1.0f);
    C3CpuExpertJob job{expert.data(), out.data()};
    // Fifty start / dispatch / destroy cycles across the thread counts; the test
    // finishing (and CTest's TIMEOUT) is the proof that every join came back.
    for (int cycle = 0; cycle < 50; ++cycle) {
        C3CpuMoePool pool;
        pool.start(cycle % 7);  // 0..6 workers, the dormant case included
        pool.run_experts(&job, 1, x.data(), d_model, moe_inter, urb);
    }
    check(true, "50 start/dispatch/destroy cycles joined cleanly");
}

}  // namespace

int main() {
    test_pool_parity_and_determinism();
    test_full_dims_spot_check();
    test_dormant_lifecycle();
    test_defensive_shapes();
    test_per_job_x_rows();
    test_clean_shutdown();

    std::printf("c3_cpu_moe_pool_test: %d checks, %d failures\n", checks, failures);
    return failures == 0 ? 0 : 1;
}
