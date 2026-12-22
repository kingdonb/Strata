// engine/src/cascade3/loader/c3_parallel_read.hpp - the Cascade-3 pack's parallel chunked
// pread() reader: one open file descriptor, a transient pool of worker threads, and a list of
// (file offset -> destination pointer) segments filled concurrently.
//
// The --pack serve's cold start spent ~30-35 s reading the 19.51 GiB .c3q pack strictly
// sequentially through one std::ifstream.  This header is the load's disk side, sped up: the
// caller describes WHERE every range of the file belongs (a segment's file offset and its
// destination pointer, both advanced together when a segment is split), and the pool fills all
// of it with pread() at once - the NVMe sees `max_threads` mostly-contiguous streams instead of
// one, and the trunk's PCIe DMA (the caller's own business) overlaps it.
//
// Header-only, std-only, CPU-only; pread() needs POSIX, so Windows keeps a sequential fallback
// with the same contract (see c3_sequential_pread, also the right road for a caller that wants
// the old behavior).  Builds standalone beside its sibling c3_safetensors.hpp:
//
//   cmake -S engine/src/cascade3/loader -B build-cascade3-loader
//   cmake --build build-cascade3-loader -j
//   ctest --test-dir build-cascade3-loader --output-on-failure
//
// The contract, and what can never happen:
//   - one C3ReadSegment copies exactly bytes from file_off into dst - no conversion, no
//     interpretation, byte for byte (the pack's table and the engine's byte-size math own the
//     placement; this reader owns nothing but the copy);
//   - c3_split_segments splits a segment larger than max_chunk into sub-segments (each within
//     max_chunk), preserving the cover exactly: same total file ranges, same destinations, no
//     overlap, order kept (smaller segments pass through whole);
//   - c3_parallel_pread spawns min(hardware_concurrency, max_threads) workers (at least one,
//     the same 0-guard c3_gpu_engine.hpp's pool uses), sorts the segment list by file offset
//     (so the sweep cannot be degraded by the caller's build order - expert segments come out
//     of the pack's table in gid order while the file stores down before up within a pair),
//     splits the oversized ones, and walks the chunks with one atomic index (each worker
//     sweeps a mostly contiguous region - friendly to spinning rust as well as NVMe), joins
//     every worker before it returns, and reports the FIRST error through `err` with the
//     position and the wanted/got byte counts - a short read (EOF mid-chunk, a file that
//     shrank under us) is an error, never silence;
//   - pread() itself is thread-safe with an explicit offset (no shared file position), so
//     concurrent readers - and a caller reading other ranges of the same fd on its own
//     thread, as the trunk upload does - never interfere.
//
// No barriers anywhere: the pool is work-stealing plus a join, the shape that cannot wedge
// (the C3CpuMoePool barrier class of bugs does not apply here).
#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <thread>
#include <vector>

#if !defined(_WIN32)
#include <unistd.h>  // pread
#endif

namespace strata::cascade3::loader {

// One (file offset -> destination) copy a worker performs: `bytes` from `file_off` land at
// `dst`, byte for byte.  Splitting a segment keeps both offsets advancing together.
struct C3ReadSegment {
    uint64_t file_off = 0;
    uint8_t* dst = nullptr;
    uint64_t bytes = 0;
};

// Splits every segment larger than max_chunk into consecutive sub-segments of at most
// max_chunk bytes (file and destination advance together), and leaves the rest whole.  The
// result covers exactly the input's ranges in the input's order.
inline std::vector<C3ReadSegment> c3_split_segments(const std::vector<C3ReadSegment>& segs,
                                                    uint64_t max_chunk) {
    std::vector<C3ReadSegment> out;
    out.reserve(segs.size());
    for (const C3ReadSegment& s : segs) {
        uint64_t off = s.file_off;
        uint8_t* dst = s.dst;
        uint64_t left = s.bytes;
        while (left > max_chunk) {
            out.push_back({off, dst, max_chunk});
            off += max_chunk;
            dst += max_chunk;
            left -= max_chunk;
        }
        if (left > 0) out.push_back({off, dst, left});
    }
    return out;
}

// The portable road: every segment read in order on the calling thread (the Windows fallback,
// and the reference the parallel reader's output must match byte for byte).  Returns false
// with a one-line reason on the first short read or I/O error.
inline bool c3_sequential_pread(int fd, const std::vector<C3ReadSegment>& segs, std::string& err) {
#if !defined(_WIN32)
    for (const C3ReadSegment& s : segs) {
        uint64_t off = s.file_off;
        uint8_t* dst = s.dst;
        uint64_t left = s.bytes;
        while (left > 0) {
            const ssize_t got = ::pread(fd, dst, static_cast<size_t>(left),
                                        static_cast<off_t>(off));
            if (got <= 0) {
                err = "pread at " + std::to_string(off) + ": wanted " +
                      std::to_string(left) + " bytes, got " +
                      std::to_string(got > 0 ? got : 0) + (got < 0 ? " (I/O error)" : " (EOF)");
                return false;
            }
            off += static_cast<uint64_t>(got);
            dst += got;
            left -= static_cast<uint64_t>(got);
        }
    }
    return true;
#else
    (void)fd;
    (void)segs;
    err = "c3_sequential_pread: no POSIX pread here; the caller keeps its sequential ifstream";
    return false;
#endif
}

// The parallel road: min(hardware_concurrency, max_threads) workers (at least one) fill every
// chunk from the shared fd, dispatching by one atomic index over the (file-offset-sorted)
// chunk list, and every worker joins before this returns.  The first failure is reported
// through `err`; workers stop taking new chunks once one fails.  Segments larger than
// max_chunk are split first, so one slow chunk never holds a big tensor hostage.
inline bool c3_parallel_pread(int fd, const std::vector<C3ReadSegment>& segs, int max_threads,
                              std::string& err) {
#if !defined(_WIN32)
    const uint64_t max_chunk = 32ull << 20;  // the 16-64 MiB slice window's middle
    std::vector<C3ReadSegment> sorted(segs);
    std::sort(sorted.begin(), sorted.end(),
              [](const C3ReadSegment& a, const C3ReadSegment& b) {
                  return a.file_off < b.file_off;
              });
    const std::vector<C3ReadSegment> chunks = c3_split_segments(sorted, max_chunk);
    if (chunks.empty()) return true;

    unsigned hw = std::thread::hardware_concurrency();
    if (hw == 0) hw = 1;  // an unknown core count still gets one worker
    const int n_threads =
        static_cast<int>(std::min<unsigned>(hw, static_cast<unsigned>(max_threads < 1 ? 1
                                                                                      : max_threads)));

    std::atomic<size_t> next{0};
    std::atomic<bool> failed{false};
    std::atomic<size_t> failed_chunk{0};
    std::string first_err;  // written once under the latch below, read after the join

    auto worker = [&](int) {
        for (;;) {
            if (failed.load(std::memory_order_relaxed)) return;
            const size_t i = next.fetch_add(1, std::memory_order_relaxed);
            if (i >= chunks.size()) return;
            const C3ReadSegment& s = chunks[i];
            uint64_t off = s.file_off;
            uint8_t* dst = s.dst;
            uint64_t left = s.bytes;
            bool ok = true;
            while (left > 0) {
                const ssize_t got = ::pread(fd, dst, static_cast<size_t>(left),
                                            static_cast<off_t>(off));
                if (got <= 0) {
                    if (ok) {  // the first failure this worker saw latches the message
                        std::string e = "pread at " + std::to_string(off) + ": wanted " +
                                        std::to_string(left) + " bytes, got " +
                                        std::to_string(got > 0 ? got : 0) +
                                        (got < 0 ? " (I/O error)" : " (EOF)");
                        size_t expect = 0;
                        if (failed_chunk.compare_exchange_strong(expect, i + 1)) first_err = e;
                        failed.store(true, std::memory_order_relaxed);
                    }
                    ok = false;
                    break;
                }
                off += static_cast<uint64_t>(got);
                dst += got;
                left -= static_cast<uint64_t>(got);
            }
        }
    };

    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(n_threads));
    for (int t = 0; t < n_threads; ++t) pool.emplace_back(worker, t);
    for (std::thread& t : pool) t.join();
    pool.clear();

    if (failed.load()) {
        err = first_err.empty() ? "a pack read failed" : first_err;
        return false;
    }
    return true;
#else
    (void)fd;
    (void)max_threads;
    (void)err;
    return c3_sequential_pread(fd, segs, err);
#endif
}

}  // namespace strata::cascade3::loader
