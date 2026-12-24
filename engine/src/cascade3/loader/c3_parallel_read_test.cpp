// engine/src/cascade3/loader/c3_parallel_read_test.cpp - standalone CPU test for the Cascade-3
// pack's parallel chunked pread reader (c3_parallel_read.hpp).  Needs no GPU, no model, no
// downloads: it writes its own synthetic ~96 MiB pack-shaped file (deterministic LCG bytes)
// into a fresh temp dir, reads it back through the reader, and deletes it:
//
//   g++ -O2 -std=c++20 -Wall -Wextra -pthread c3_parallel_read_test.cpp -o c3_parallel_read_test && ./c3_parallel_read_test
//
// (the CMakeLists.txt beside this file builds and registers the same binary as
// c3_parallel_read_test; the ctest entry's timeout keeps a regression from hanging the suite).
//
// What it checks:
//   1. c3_split_segments' invariants: one big segment splits into exact-cover chunks (same
//      total file range, same destinations, each chunk within max_chunk, order kept, both
//      offsets advancing together); smaller segments pass through whole; an empty list stays
//      empty;
//   2. the parallel reader's output is byte-identical to the sequential reader's over the same
//      segments - segments laid out in REVERSE destination order, so the offset math is
//      exercised in both directions;
//   3. thread-count edges: max_threads = 1 (the single-worker road) and a thread cap far past
//      the hardware width both produce the identical buffer;
//   4. an empty segment list succeeds with no error;
//   5. failure reporting: a segment reaching past EOF fails with a one-line reason naming the
//      offset and the wanted/got counts, and a bad fd fails cleanly (never a crash);
//   6. 10 back-to-back parallel runs over the permuted segments (the pool joins and restarts
//      each time) all produce the byte-identical buffer.
//
// The reader is POSIX-only (the Windows build keeps its own sequential ifstream road in
// c3_main.cpp), so this test compiles only where pread() exists.
#if !defined(_WIN32)

#include "c3_parallel_read.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace {

int g_checks = 0;
int g_failures = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) {
        std::printf("  %-84s ok\n", what.c_str());
        return;
    }
    std::printf("  %-84s FAIL\n", what.c_str());
    ++g_failures;
}

void check_equal_buf(const std::vector<uint8_t>& got, const std::vector<uint8_t>& want,
                     const std::string& what, const std::string& err) {
    ++g_checks;
    if (got.size() != want.size()) {
        std::printf("  %-60s FAIL (size %zu, want %zu)\n", what.c_str(), got.size(), want.size());
        ++g_failures;
        return;
    }
    if (std::memcmp(got.data(), want.data(), want.size()) != 0) {
        size_t i = 0;
        while (i < want.size() && got[i] == want[i]) ++i;
        std::printf("  %-60s FAIL (first differing byte %zu; err \"%s\")\n", what.c_str(), i,
                    err.c_str());
        ++g_failures;
        return;
    }
    std::printf("  %-84s ok\n", what.c_str());
}

// The synthetic pack's bytes: one LCG stream, so every position is self-describing.
void fill_pattern(std::vector<uint8_t>& buf, uint64_t seed) {
    uint64_t x = seed * 6364136223846793005ull + 1442695040888963407ull;
    for (size_t i = 0; i < buf.size(); ++i) {
        x = x * 6364136223846793005ull + 1442695040888963407ull;
        buf[i] = static_cast<uint8_t>(x >> 33);
    }
}

bool write_file(const std::string& path, const std::vector<uint8_t>& bytes) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (f == nullptr) return false;
    const size_t n = std::fwrite(bytes.data(), 1, bytes.size(), f);
    std::fclose(f);
    return n == bytes.size();
}

// An unset-looking error: an empty-list run must leave it untouched.
std::string fresh_err() {
    return "<unset>";
}

}  // namespace

int main() {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path temp_base = fs::temp_directory_path(ec);
    fs::path temp;
    if (!ec) {
        temp = temp_base / ("c3_parallel_read_test_" +
                            std::to_string(std::chrono::steady_clock::now()
                                               .time_since_epoch()
                                               .count()));
        fs::create_directories(temp, ec);
    }
    if (ec) {
        std::printf("c3_parallel_read_test: cannot create a temp dir: %s\n", ec.message().c_str());
        return 1;
    }
    struct Clean {
        fs::path p;
        ~Clean() {
            std::error_code e;
            fs::remove_all(p, e);
        }
    } clean{temp};

    std::printf("c3_parallel_read_test\n");

    using strata::cascade3::loader::C3ReadSegment;
    using strata::cascade3::loader::c3_parallel_pread;
    using strata::cascade3::loader::c3_sequential_pread;
    using strata::cascade3::loader::c3_split_segments;

    // The file: 3 x 32 MiB chunks plus a 7-byte remainder, so the default split has a tail.
    const uint64_t kChunk = 32ull << 20;
    const uint64_t kFileSize = 3 * kChunk + 7;
    const std::string pack_path = (temp / "synthetic.c3q").string();

    std::vector<uint8_t> golden(static_cast<size_t>(kFileSize));
    fill_pattern(golden, 1);
    check(write_file(pack_path, golden), "the synthetic 3x32 MiB + 7 pack file writes");

    // ---- 1: the splitter's invariants ----
    std::printf("c3_parallel_read_test: c3_split_segments invariants\n");
    {
        // A real base, never read here: the splitter only advances dst, and advancing a null
        // pointer is undefined (UBSan stops the test on it).
        std::vector<C3ReadSegment> one{C3ReadSegment{0, golden.data(), kFileSize}};
        const std::vector<C3ReadSegment> chunks = c3_split_segments(one, kChunk);
        check(chunks.size() == 4, "one 3x32MiB+7 segment splits into 4 chunks (3 full + tail)");
        bool ok = true;
        uint64_t off = 0;
        for (size_t i = 0; i < chunks.size(); ++i) {
            ok = ok && chunks[i].file_off == off && chunks[i].bytes == (i < 3 ? kChunk : 7);
            off += chunks[i].bytes;
        }
        check(ok, "the chunks cover the file range exactly, in order, full first");
        check(chunks[0].dst + static_cast<int64_t>(kChunk) == chunks[1].dst &&
                  chunks[1].dst + static_cast<int64_t>(kChunk) == chunks[2].dst,
              "the destination advances with the file offset");
        bool within = true;
        for (const C3ReadSegment& c : chunks) within = within && c.bytes <= kChunk;
        check(within, "no chunk exceeds max_chunk");

        // Small segments pass through whole, order kept.
        std::vector<C3ReadSegment> three{C3ReadSegment{5, nullptr, 100},
                                         C3ReadSegment{200, nullptr, kChunk},
                                         C3ReadSegment{kFileSize - 3, nullptr, 3}};
        const std::vector<C3ReadSegment> passthrough = c3_split_segments(three, kChunk);
        check(passthrough.size() == 3 && passthrough[0].bytes == 100 &&
                  passthrough[1].bytes == kChunk && passthrough[2].bytes == 3 &&
                  passthrough[2].file_off == kFileSize - 3,
              "segments within max_chunk pass through whole, order kept");
        check(c3_split_segments({}, kChunk).empty(), "an empty segment list splits to empty");
    }

    // ---- 2 + 3 + 6: sequential vs parallel, byte-identical, thread edges, 10x ----
    std::printf("c3_parallel_read_test: parallel vs sequential, byte-identical\n");
    const int fd = ::open(pack_path.c_str(), O_RDONLY);
    check(fd >= 0, "the synthetic pack opens once (one fd for every reader)");
    if (fd < 0) return 1;

    // 8 segments over the whole file, destinations in REVERSE order (the permuted layout):
    // the first 32 MiB quartered, then two whole chunks, then the 7-byte tail as two pieces.
    // The segments point into dst_par; the sequential road fills it first and becomes the
    // byte-identical reference every parallel run must reproduce.
    const size_t kPermSize = static_cast<size_t>(kFileSize);
    std::vector<uint8_t> dst_par(kPermSize, 0xAA);
    std::vector<C3ReadSegment> permuted;
    const uint64_t seg_bytes[8] = {kChunk / 4, kChunk / 4, kChunk / 4, kChunk / 4,
                                   kChunk, kChunk, 3, 4};
    {
        uint64_t off = 0;
        uint8_t* dst_lo = dst_par.data();
        uint8_t* dst_hi = dst_par.data() + kPermSize;
        for (int i = 0; i < 8; ++i) {
            dst_hi -= static_cast<int64_t>(seg_bytes[i]);
            permuted.push_back(C3ReadSegment{off, dst_hi, seg_bytes[i]});
            off += seg_bytes[i];
        }
        check(off == kFileSize && dst_hi == dst_lo,
              "the 8 permuted segments cover the file and the destination exactly");
    }

    std::string err = fresh_err();
    check(c3_sequential_pread(fd, permuted, err), "the sequential reader fills the layout");
    const std::vector<uint8_t> want = dst_par;  // the byte-identical reference

    const int widths[4] = {1, 2, 8, 64};
    for (const int width : widths) {
        std::fill(dst_par.begin(), dst_par.end(), 0xCC);
        err = fresh_err();
        c3_parallel_pread(fd, permuted, width, err);
        check_equal_buf(dst_par, want, "parallel width " + std::to_string(width) +
                                           ": byte-identical to the sequential read", err);
    }

    // ---- 6: ten back-to-back runs (join/restart stress) ----
    bool stress_ok = true;
    for (int run = 0; run < 10 && stress_ok; ++run) {
        std::fill(dst_par.begin(), dst_par.end(), static_cast<uint8_t>(run));
        err = fresh_err();
        stress_ok = c3_parallel_pread(fd, permuted, 8, err) &&
                    std::memcmp(dst_par.data(), want.data(), kPermSize) == 0;
    }
    check(stress_ok, "10 back-to-back parallel runs all byte-identical");

    // ---- 4: an empty segment list ----
    err = fresh_err();
    check(c3_parallel_pread(fd, {}, 8, err) && err == "<unset>",
          "an empty segment list succeeds and writes no error");

    // ---- 5: failure reporting ----
    std::printf("c3_parallel_read_test: failure reporting\n");
    std::vector<uint8_t> small(64, 0);
    const std::vector<C3ReadSegment> past_eof{C3ReadSegment{kFileSize - 8, small.data(), 64}};
    err = fresh_err();
    const bool eof_failed = !c3_parallel_pread(fd, past_eof, 8, err);
    check(eof_failed && err.find("EOF") != std::string::npos &&
              err.find("pread at ") != std::string::npos,
          "a segment past EOF fails, naming the failing position and EOF");
    check(!c3_parallel_pread(-1, permuted, 8, err) && !err.empty(),
          "a bad fd fails cleanly with a message");

    ::close(fd);

    std::printf("c3_parallel_read_test: %d checks, %d failure(s) - %s\n", g_checks, g_failures,
                g_failures ? "FAIL" : "all checks passed");
    return g_failures ? 1 : 0;
}

#else  // _WIN32

int main() {
    std::printf("c3_parallel_read_test: skipped (the parallel pread reader is POSIX-only; "
                "Windows keeps its sequential ifstream road)\n");
    return 0;
}

#endif  // !_WIN32
