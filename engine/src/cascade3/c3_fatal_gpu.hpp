// engine/src/cascade3/c3_fatal_gpu.hpp - the CUDA road's fatal-error rule, shared by the
// serve engine (c3_main.cpp's GpuEngine) and the tests: which CUDA errors kill the GPU
// context, and the road the engine takes when one arrives.
//
// Why: once the card has hit an illegal address, a launch failure or a hardware error,
// CUDA answers every later call with the same error - the context cannot serve on.  The
// other engines (dsv41's ds4_main.cpp is the shape this ports, rewritten) print one
// protocol line in the server's words, `ERR fatal GPU error: <reason>`, put the reason on
// stderr for the log, and end with exit code 3; the server's _raise_if_fatal_gpu marks the
// engine dead on that line and starts a fresh one on the next request.  An out-of-memory
// error is deliberately NOT on the list: that road recovers in place (the KV-growth
// fallback), so the engine stays up.
#pragma once

#include <cstdio>
#include <cstdlib>
#include <string>

namespace strata::cascade3 {

// The fatal list: a substring match on the error text the sites already build from
// cudaGetErrorString.  A launch-failure text also contains the bare "launch failure"
// substring; the duplicates are harmless and keep the list verbatim.
inline bool c3_gpu_fatal_text(const std::string& e) {
    static const char* const k[] = {"illegal memory access", "unspecified launch failure",
                                    "hardware exception",    "illegal instruction",
                                    "misaligned address",    "device-side assert",
                                    "uncorrectable ECC",     "launch timed out",
                                    "launch failure",        "device lost",
                                    "ERROR_DEVICE_LOST"};
    for (const char* w : k)
        if (e.find(w) != std::string::npos) return true;
    return false;
}

// The end: the human line on stderr (the server keeps the engine's stderr as the log),
// the protocol line the server watches for on stdout, and a hard exit 3.  Not a clean
// unwind: freeing device memory on a dead context can hang, so _Exit it is.
[[noreturn]] inline void c3_die_gpu_fatal(const std::string& e) {
    std::fprintf(stderr,
                 "strata-cascade3: fatal GPU error (%s): the GPU context cannot be used "
                 "again, so the engine ends and the server starts it again\n",
                 e.c_str());
    std::fflush(stderr);
    std::printf("ERR fatal GPU error: %s\n", e.c_str());
    std::fflush(stdout);
    std::_Exit(3);
}

// C3_INJECT_FATAL=N - a test hook, off when unset (and not in the settings register): the
// Nth GpuEngine step call takes the fatal road with the text of a real fatal error, the
// same road a real context death rides.  A serve session calls step once per request
// (the prefill) and once per generated token, so N=1 is the first request's first call.
// C3_INJECT_FATAL_ONCE=<file> narrows it across restarts: the hook fires only when the
// file does not exist and creates it, so exactly one engine life per marker file takes
// the road.
inline bool c3_inject_fatal_now() {
    static const long n = [] {
        const char* v = std::getenv("C3_INJECT_FATAL");
        return v != nullptr ? std::atol(v) : 0L;
    }();
    if (n <= 0) return false;
    static long seen = 0;
    if (++seen != n) return false;
    if (const char* f = std::getenv("C3_INJECT_FATAL_ONCE"); f != nullptr && *f) {
        if (std::FILE* t = std::fopen(f, "rb")) {
            std::fclose(t);
            return false;  // the marker exists: this life already fired (or never fires)
        }
        if (std::FILE* t = std::fopen(f, "wb")) std::fclose(t);
    }
    return true;
}

}  // namespace strata::cascade3
