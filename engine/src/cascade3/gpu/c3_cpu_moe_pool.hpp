// engine/src/cascade3/gpu/c3_cpu_moe_pool.hpp - the Cascade-3 concurrent CPU-miss MoE
// worker pool: a small reusable pool that runs missed routed experts in host RAM while the
// GPU serves the resident hits and the shared expert.  Decode_step() dispatches a token's
// 1..6 off-card routed experts (PR #143); the chunked prefill dispatches its low-count cold
// experts, one job per (token, expert) pair (the prefill-side hybrid).  Header-only,
// std-only, zero CUDA types - it compiles and its test runs on any Mac/Linux/Windows CPU
// box.  The spin-then-park shape
// is the NemoChonk SYCL engine's proven pool (nemochonk/sycl/ncsy/ncsy_cpu_moe.hpp):
// workers spin a few thousand pause/yield iterations waiting for a dispatch to stage
// (the pool's phase flips to kPhaseRun), then sleep on a condition variable, so idle CPU
// usage is 0% and consecutive layers wake without OS jitter.
//
// ---- what one dispatch does ----
//
// Every C3CpuExpertJob is one Q4G32 expert slot: the up matrix ([moe_inter] rows of
// c3_q4g32_row_bytes(d_model) bytes) followed by the down matrix ([d_model] rows of
// c3_q4g32_row_bytes(moe_inter) bytes) - the engine's one-contiguous-expert-per-slot
// layout.  A dispatch runs each job's expert's two projections with the squared-ReLU
// between them, over all jobs, each against the job's activation row (job.x, falling back
// to the dispatch's shared x_norm when job.x is null - the decode path's one-token shape):
//
//   pass 1: the n_jobs * moe_inter up rows are claimed from an atomic counter in 4-row
//           chunks (the kernel's tile); each chunk dots against x_norm and stores the
//           fused squared ReLU into the pool's per-job scratch h[job][moe_inter];
//   barrier (a spin-then-park generation barrier over the workers - every pass-2 reader
//           sees every pass-1 write before it starts);
//   pass 2: the n_jobs * d_model down rows are claimed the same way; each chunk dots
//           h[job] (cols = moe_inter) into the job's out[d_model].  The routing-weight
//           multiply stays with the caller (Part 2), like the GPU side's.
//
// Chunk claims are atomic, so workers never idle behind a static split, and each row's
// arithmetic is independent of which worker or tile computed it - the pool's outputs are
// bitwise identical across thread counts and epochs, which is what the unit test holds.
//
// ---- the API contract ----
//
//   - Dormant by default: the constructor spawns nothing.  start(n_threads) spawns; a
//     second start joins the old workers and respawns (never while a dispatch is in
//     flight).  n_threads == 0 (and a pool never started) stays dormant forever.
//   - start_async(...) is non-blocking: it returns after staging the dispatch, and the
//     caller overlaps the wait with GPU work.  Every buffer the jobs point at, and the
//     jobs array itself, must stay valid until wait() returns.
//   - One dispatch in flight at a time: wait() before the next start_async.  wait() is
//     where the caller's own thread would otherwise help; here the workers drain alone.
//   - run_experts(...) is start_async + wait, the blocking convenience.
//   - A dormant pool runs both passes serially on the calling thread inside start_async;
//     wait() then returns immediately.  Correct results, zero threads ever created.
//   - d_model and moe_inter must satisfy c3_q4g32_cols_ok (the real 2688 and 1856 do);
//     up_bytes must be the up matrix's row size (c3_q4g32_row_bytes(d_model)) - the down
//     matrix starts at expert + moe_inter * up_bytes.  Any other dims zero the outputs
//     rather than read scratch garbage.
//   - The destructor joins every worker; no in-flight dispatch (wait() first), no hangs.
//   - Multi-token experts ride as one job per (token, expert) pair: every job names its
//     own activation row (job.x) and its own output row (job.out) against the same expert
//     slot, so a 1-3 token cold expert needs no dispatch-shape change and no barrier work.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

#include "../quant/c3_q4g32.hpp"
#include "../quant/c3_q4g32_avx2.hpp"

#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)
#include <immintrin.h>
#define C3_CPU_PAUSE() _mm_pause()
#else
#define C3_CPU_PAUSE() std::this_thread::yield()
#endif

namespace strata::cascade3 {
namespace gpu {

struct C3CpuExpertJob {
    const uint8_t* expert = nullptr;  // slot base: moe_inter up rows, then d_model down rows
    float* out = nullptr;             // [d_model] output; the routing-weight multiply stays with the caller
    const float* x = nullptr;         // this job's [d_model] activation row; null = the dispatch's shared x_norm
};

class C3CpuMoePool {
public:
    static constexpr int kRowChunk = 4;              // rows per claimed chunk: the kernel's tile
    static constexpr unsigned kSpinIterations = 2000;  // pause/yield spins before parking

    C3CpuMoePool() = default;
    ~C3CpuMoePool();
    C3CpuMoePool(const C3CpuMoePool&) = delete;
    C3CpuMoePool& operator=(const C3CpuMoePool&) = delete;

    // Spawns n_threads workers; 0 (or <= 0) stays dormant and spawns nothing.  A re-start
    // joins the old workers first.  Never while a dispatch is in flight.
    void start(int n_threads);

    int threads() const { return static_cast<int>(workers_.size()); }

    // The blocking convenience: dispatch both passes, return when they are done.
    void run_experts(const C3CpuExpertJob* jobs, int n_jobs, const float* x_norm,
                     int d_model, int moe_inter, size_t up_bytes) {
        start_async(jobs, n_jobs, x_norm, d_model, moe_inter, up_bytes);
        wait();
    }

    // Non-blocking launch: stages the dispatch, wakes the workers, returns.  The jobs
    // array and every buffer it points at must stay valid until wait() returns.  One
    // dispatch in flight at a time (wait() before the next start_async).
    void start_async(const C3CpuExpertJob* jobs, int n_jobs, const float* x_norm,
                     int d_model, int moe_inter, size_t up_bytes);

    // Blocks until the in-flight dispatch completes.  On a dormant pool it returns
    // immediately (the passes already ran on the calling thread).
    void wait();

    // Probe (the on-card tests' join check, not a sync point): true when every dispatched
    // epoch's pass-2 has completed, i.e. no dispatch is in flight.  Read only between
    // wait() and the next start_async.
    bool idle() const {
        return p2_done_.load(std::memory_order_acquire) >=
               gen_.load(std::memory_order_acquire);
    }

private:
    enum : uint32_t {
        kPhaseRun = 1,    // pass 1 claimable
        kPhasePass2 = 2,  // pass-1 barrier passed, pass 2 claimable
        kPhaseDone = 3,   // pass-2 barrier passed; wait() may return
    };

    void worker_loop();
    void run_two_passes();
    void run_pass1_chunk(int chunk);
    void run_pass2_chunk(int chunk);
    // Barrier arrive: the last participant flips the phase (release) and notifies under
    // the wake mutex (a notify that can interleave a waiter's predicate check and its
    // park is a lost wakeup - the mutex makes the two total-ordered).  A lone executor
    // skips the barrier entirely.
    void arrive_or_wait(std::atomic<int>& left, std::atomic<uint64_t>& done_gen, uint64_t my_gen);
    void wait_for_gen(std::atomic<uint64_t>& done_gen, uint64_t my_gen);

    std::vector<std::thread> workers_;
    std::mutex wake_mu_;
    std::condition_variable wake_cv_;

    // The dispatch state: the dispatching thread writes it before the wake bump, workers
    // read it after the acquire that pairs with the bump.  Stable while a dispatch is in
    // flight (the one-dispatch contract).
    const C3CpuExpertJob* jobs_ = nullptr;
    int n_jobs_ = 0;
    const float* x_ = nullptr;
    int d_model_ = 0;
    int moe_inter_ = 0;
    size_t up_bytes_ = 0;
    size_t up_rb_ = 0;    // c3_q4g32_row_bytes(d_model_)
    size_t down_rb_ = 0;  // c3_q4g32_row_bytes(moe_inter_)
    int p1_chunks_ = 0;
    int p2_chunks_ = 0;
    int participants_ = 0;
    std::vector<float> h_;  // per-job scratch: [n_jobs][moe_inter], grown on dispatch

    // The synchronization state, one cache line each so workers don't false-share.  The
    // dispatch handoff rides on phase_ alone: the dispatching thread writes the dispatch
    // state, then stores kPhaseRun (release) and notifies; a worker that wakes and reads
    // kPhaseRun (acquire) sees every dispatch write, no matter when the thread started -
    // there is no epoch snapshot a late worker can miss.
    alignas(64) std::atomic<uint64_t> gen_{0};       // monotonic dispatch epoch
    alignas(64) std::atomic<uint64_t> p1_done_{0};   // highest epoch whose pass-1 barrier completed
    alignas(64) std::atomic<uint64_t> p2_done_{0};   // highest epoch whose pass-2 barrier completed
    uint64_t active_gen_ = 0;                        // caller-owned epoch of current dispatch
    alignas(64) std::atomic<int> p1_next_{0};  // pass-1 chunk claim counter
    alignas(64) std::atomic<int> p2_next_{0};  // pass-2 chunk claim counter
    alignas(64) std::atomic<int> p1_left_{0};  // barrier arrivals still owed (pass 1)
    alignas(64) std::atomic<int> p2_left_{0};  // barrier arrivals still owed (pass 2)
    std::atomic<bool> stop_{false};
};

inline void C3CpuMoePool::start(int n_threads) {
    if (!workers_.empty()) {
        {
            std::lock_guard<std::mutex> lk(wake_mu_);
            stop_.store(true, std::memory_order_release);
        }
        wake_cv_.notify_all();
        for (std::thread& t : workers_) t.join();
        workers_.clear();
        stop_.store(false, std::memory_order_release);
    }
    if (n_threads <= 0) return;  // dormant: no worker is ever spawned
    gen_.store(0, std::memory_order_release);
    p1_done_.store(0, std::memory_order_release);
    p2_done_.store(0, std::memory_order_release);
    active_gen_ = 0;
    workers_.reserve(static_cast<size_t>(n_threads));
    for (int i = 0; i < n_threads; ++i) {
        workers_.emplace_back([this] { worker_loop(); });
    }
}

inline C3CpuMoePool::~C3CpuMoePool() {
    {
        std::lock_guard<std::mutex> lk(wake_mu_);
        stop_.store(true, std::memory_order_release);
    }
    wake_cv_.notify_all();
    for (std::thread& t : workers_) t.join();
}

inline void C3CpuMoePool::start_async(const C3CpuExpertJob* jobs, int n_jobs,
                                      const float* x_norm, int d_model, int moe_inter,
                                      size_t up_bytes) {
    jobs_ = jobs;
    n_jobs_ = n_jobs;
    x_ = x_norm;
    d_model_ = d_model;
    moe_inter_ = moe_inter;
    up_bytes_ = up_bytes;
    up_rb_ = quant::c3_q4g32_row_bytes(d_model_);
    down_rb_ = quant::c3_q4g32_row_bytes(moe_inter_);
    p1_chunks_ = n_jobs > 0 ? (n_jobs * moe_inter + kRowChunk - 1) / kRowChunk : 0;
    p2_chunks_ = n_jobs > 0 ? (n_jobs * d_model + kRowChunk - 1) / kRowChunk : 0;
    p1_next_.store(0, std::memory_order_relaxed);
    p2_next_.store(0, std::memory_order_relaxed);
    const size_t need = n_jobs > 0 ? static_cast<size_t>(n_jobs) * static_cast<size_t>(moe_inter) : 0;
    if (h_.size() < need) h_.resize(need);  // caller-thread allocation, before the wake bump
    if (!quant::c3_q4g32_cols_ok(d_model_) || !quant::c3_q4g32_cols_ok(moe_inter_)) {
        // A shape the Q4G32 format does not apply to: zero the outputs rather than let
        // pass 2 read scratch a real dispatch never wrote.
        for (int j = 0; j < n_jobs; ++j) {
            if (jobs_[j].out != nullptr)
                for (int r = 0; r < d_model; ++r) jobs_[j].out[r] = 0.0f;
        }
        participants_ = 0;
        return;
    }
    participants_ = static_cast<int>(workers_.size());
    if (participants_ == 0) {
        run_two_passes();  // dormant: both passes, serially, on the calling thread
        return;
    }
    p1_left_.store(participants_, std::memory_order_relaxed);
    p2_left_.store(participants_, std::memory_order_relaxed);
    {
        // The epoch bump and notify share wake_mu_: a worker either evaluated its
        // predicate before this lock (parks, gets woken) or after it (sees the new
        // gen_ and never parks).
        std::lock_guard<std::mutex> lk(wake_mu_);
        active_gen_ = gen_.fetch_add(1, std::memory_order_acq_rel) + 1;
        wake_cv_.notify_all();
    }
}

inline void C3CpuMoePool::wait() {
    if (participants_ == 0) return;  // dormant dispatch already completed synchronously
    wait_for_gen(p2_done_, active_gen_);
}

inline void C3CpuMoePool::worker_loop() {
    uint64_t seen = 0;
    for (;;) {
        // Spin-then-park while the pool is idle (no new dispatch staged): a few thousand
        // pauses absorb the layer-to-layer wake (no OS round trip), then the worker
        // sleeps at 0% CPU until the next gen_ bump notifies it.
        unsigned spins = 0;
        while (gen_.load(std::memory_order_acquire) == seen &&
               !stop_.load(std::memory_order_acquire)) {
            if (spins < kSpinIterations) {
                C3_CPU_PAUSE();
                ++spins;
            } else {
                std::unique_lock<std::mutex> lk(wake_mu_);
                wake_cv_.wait(lk, [&] {
                    return gen_.load(std::memory_order_acquire) != seen ||
                           stop_.load(std::memory_order_acquire);
                });
                break;
            }
        }
        if (stop_.load(std::memory_order_acquire)) return;
        seen = gen_.load(std::memory_order_acquire);
        run_two_passes();
    }
}

inline void C3CpuMoePool::run_two_passes() {
    const uint64_t my_gen = gen_.load(std::memory_order_acquire);
    // Pass 1: the up projection, the squared ReLU fused into the scratch store.
    for (;;) {
        const int c = p1_next_.fetch_add(1, std::memory_order_relaxed);
        if (c >= p1_chunks_) break;
        run_pass1_chunk(c);
    }
    if (participants_ > 0) arrive_or_wait(p1_left_, p1_done_, my_gen);
    // Pass 2: the down projection into the job's output buffer.
    for (;;) {
        const int c = p2_next_.fetch_add(1, std::memory_order_relaxed);
        if (c >= p2_chunks_) break;
        run_pass2_chunk(c);
    }
    if (participants_ > 0) arrive_or_wait(p2_left_, p2_done_, my_gen);
}

inline void C3CpuMoePool::run_pass1_chunk(int chunk) {
    const int total = n_jobs_ * moe_inter_;
    int r = chunk * kRowChunk;
    int n = (total - r < kRowChunk) ? (total - r) : kRowChunk;
    while (n > 0) {
        const int job = r / moe_inter_;
        const int row = r - job * moe_inter_;
        const int take = (moe_inter_ - row < n) ? (moe_inter_ - row) : n;
        const uint8_t* base = jobs_[job].expert + static_cast<size_t>(row) * up_rb_;
        float* dst = h_.data() + static_cast<size_t>(job) * static_cast<size_t>(moe_inter_) + row;
        const float* xj = jobs_[job].x != nullptr ? jobs_[job].x : x_;
        quant::c3_q4g32_gemv_rows_cpu(base, xj, d_model_, take, dst, /*apply_squ_relu=*/true);
        r += take;
        n -= take;
    }
}

inline void C3CpuMoePool::run_pass2_chunk(int chunk) {
    const int total = n_jobs_ * d_model_;
    int r = chunk * kRowChunk;
    int n = (total - r < kRowChunk) ? (total - r) : kRowChunk;
    while (n > 0) {
        const int job = r / d_model_;
        const int row = r - job * d_model_;
        const int take = (d_model_ - row < n) ? (d_model_ - row) : n;
        const uint8_t* base = jobs_[job].expert + static_cast<size_t>(moe_inter_) * up_bytes_ +
                              static_cast<size_t>(row) * down_rb_;
        const float* src = h_.data() + static_cast<size_t>(job) * static_cast<size_t>(moe_inter_);
        quant::c3_q4g32_gemv_rows_cpu(base, src, moe_inter_, take, jobs_[job].out + row,
                               /*apply_squ_relu=*/false);
        r += take;
        n -= take;
    }
}

inline void C3CpuMoePool::arrive_or_wait(std::atomic<int>& left,
                                         std::atomic<uint64_t>& done_gen, uint64_t my_gen) {
    if (participants_ <= 1) {
        std::lock_guard<std::mutex> lk(wake_mu_);
        done_gen.store(my_gen, std::memory_order_release);
        wake_cv_.notify_all();
        return;
    }
    if (left.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        // Last arriver: every pass write precedes this release.  The store and notify
        // share wake_mu_ so no waiter can miss the wakeup.
        std::lock_guard<std::mutex> lk(wake_mu_);
        done_gen.store(my_gen, std::memory_order_release);
        wake_cv_.notify_all();
    } else {
        wait_for_gen(done_gen, my_gen);
    }
}

inline void C3CpuMoePool::wait_for_gen(std::atomic<uint64_t>& done_gen, uint64_t my_gen) {
    unsigned spins = 0;
    while (done_gen.load(std::memory_order_acquire) < my_gen) {
        if (spins < kSpinIterations) {
            C3_CPU_PAUSE();
            ++spins;
        } else {
            std::unique_lock<std::mutex> lk(wake_mu_);
            wake_cv_.wait(lk, [&] {
                return done_gen.load(std::memory_order_acquire) >= my_gen ||
                       stop_.load(std::memory_order_acquire);
            });
            break;
        }
    }
}

}  // namespace gpu
}  // namespace strata::cascade3
