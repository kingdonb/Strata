// engine/src/cascade3/c3_fatal_gpu_test.cpp - the fatal-GPU road's CPU-side checks.
//
// Three parts:
//   1. the decision (c3_gpu_fatal_text): every fatal keyword in a site-shaped error
//      matches, and the roads that must survive (out of memory, ordinary refusals, the
//      OOM fallback's error shapes) do not.  Runs everywhere, no card.
//   2. the end (c3_die_gpu_fatal) under fork: the child takes the road; the parent checks
//      the stdout line the server looks for (`ERR fatal GPU error: ...`), the human line
//      on stderr, and exit code 3.  POSIX only.
//   3. the whole road on the built engine binary (spawned with --serve and no weights, so
//      nothing is downloaded and no pack is built): with C3_INJECT_FATAL=1 the first GEN
//      takes the fatal road - the engine ends, the line is the one the server looks for,
//      exit code 3; without the env the same GEN answers ERR model_not_loaded and the
//      session stays alive to QUIT.  Needs the card to start the engine; on a machine
//      without one the start is refused ("no CUDA device") and the part reports SKIP, so
//      the Fork check's GPU-less ctest stays green.
//
//   Plus the ONCE variant (C3_INJECT_FATAL_ONCE=<file>): the hook fires once across
//   restarts - checked with one in-process call and one spawned restart.
#include "c3_fatal_gpu.hpp"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#ifndef _WIN32
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace {

using strata::cascade3::c3_die_gpu_fatal;
using strata::cascade3::c3_gpu_fatal_text;
using strata::cascade3::c3_inject_fatal_now;

int g_checks = 0;
int g_failures = 0;
const char* g_engine_bin = nullptr;  // the road part's binary (argv[1] overrides the baked path)

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

void test_decision() {
    std::printf("c3_fatal_gpu_test: the fatal decision (c3_gpu_fatal_text)\n");
    const char* const fatal[] = {
        "an illegal memory access was encountered",
        "unspecified launch failure",
        "a hardware exception on the device",
        "illegal instruction",
        "misaligned address",
        "device-side assert triggered",
        "uncorrectable ECC error",
        "launch timed out",
        "a launch failure on the device",
        "a device lost state was reported",
        "ERROR_DEVICE_LOST",
        // site-shaped composites: the classifier matches the text the sites build
        "gpu decode_step: an illegal memory access was encountered (a note)",
        "gpu prefix-cache save: unspecified launch failure",
        "injected (C3_INJECT_FATAL): an illegal memory access was encountered",
    };
    for (const char* t : fatal) check(c3_gpu_fatal_text(t), std::string("fatal: ") + t);

    const char* const not_fatal[] = {
        "out of memory",
        "cudaErrorMemoryAllocation",
        "gpu decode_step: out of memory (the VRAM expert pool is empty: --vram-experts-mb 0 "
        "leaves no slot for a routed expert) (released the VRAM expert pool; the KV tier "
        "grew one rung down)",
        "gpu prefill_chunk: out of memory",
        "gpu reset_slot: invalid argument",
        "the slot's KV planes are full",
        "model_not_loaded",
        "token_out_of_range",
        "empty_prompt",
        "gpu host-snap restore: the snapshot's KV dtype bf16 is not the engine's q8",
        "",
    };
    for (const char* t : not_fatal) check(!c3_gpu_fatal_text(t), std::string("not fatal: ") + t);
}

#ifndef _WIN32
// Reads a pipe fully (small outputs only; the pipes close on the child's exit).
std::string read_all(int fd) {
    std::string out;
    char buf[512];
    for (;;) {
        const ssize_t n = ::read(fd, buf, sizeof buf);
        if (n <= 0) break;
        out.append(buf, buf + n);
    }
    return out;
}

void test_die_helper() {
    std::printf("c3_fatal_gpu_test: the end (c3_die_gpu_fatal) under fork\n");
    // Fork+stdio: flush the parent's buffers first (ctest's stdout is a pipe, fully
    // buffered) - otherwise the child flushes the parent's lines ahead of its own.
    std::fflush(stdout);
    std::fflush(stderr);
    int out_pipe[2], err_pipe[2];
    if (::pipe(out_pipe) != 0 || ::pipe(err_pipe) != 0) {
        check(false, "the die helper's pipes opened");
        return;
    }
    const pid_t pid = ::fork();
    if (pid < 0) {
        check(false, "the die helper's fork");
        return;
    }
    if (pid == 0) {
        ::dup2(out_pipe[1], STDOUT_FILENO);
        ::dup2(err_pipe[1], STDERR_FILENO);
        ::close(out_pipe[0]);
        ::close(out_pipe[1]);
        ::close(err_pipe[0]);
        ::close(err_pipe[1]);
        c3_die_gpu_fatal("gpu decode_step: an illegal memory access was encountered");
    }
    ::close(out_pipe[1]);
    ::close(err_pipe[1]);
    const std::string out = read_all(out_pipe[0]);
    const std::string err = read_all(err_pipe[0]);
    ::close(out_pipe[0]);
    ::close(err_pipe[0]);
    int status = 0;
    ::waitpid(pid, &status, 0);
    const bool exited = WIFEXITED(status);
    check(exited && WEXITSTATUS(status) == 3, "the die helper exits 3");
    check(out.rfind("ERR fatal GPU error:", 0) == 0,
          "the stdout line is the one the server looks for (starts 'fatal GPU error' after ERR)");
    check(out.find("an illegal memory access was encountered") != std::string::npos,
          "the stdout line carries the reason");
    check(err.find("strata-cascade3: fatal GPU error") != std::string::npos &&
              err.find("the GPU context cannot be used again") != std::string::npos,
          "the stderr line names the engine and the rule");
}

// Spawns the engine binary: `argv_extra` after --serve, the given env value for
// C3_INJECT_FATAL (empty string = unset), waits for it to end, returns the exit status,
// the stdout and the stderr.  stdin gets the two protocol lines, then EOF.
struct Spawned {
    int status = -1;
    std::string out, err;
};

Spawned spawn_serve(const std::string& inject, const std::string& once_file) {
    Spawned s;
    std::fflush(stdout);  // fork+stdio: keep the parent's buffer out of the child's pipes
    std::fflush(stderr);
    int in_pipe[2], out_pipe[2], err_pipe[2];
    if (::pipe(in_pipe) != 0 || ::pipe(out_pipe) != 0 || ::pipe(err_pipe) != 0) {
        s.status = -2;
        return s;
    }
    const pid_t pid = ::fork();
    if (pid < 0) {
        s.status = -2;
        return s;
    }
    if (pid == 0) {
        ::dup2(in_pipe[0], STDIN_FILENO);
        ::dup2(out_pipe[1], STDOUT_FILENO);
        ::dup2(err_pipe[1], STDERR_FILENO);
        ::close(in_pipe[0]);
        ::close(in_pipe[1]);
        ::close(out_pipe[0]);
        ::close(out_pipe[1]);
        ::close(err_pipe[0]);
        ::close(err_pipe[1]);
        if (inject.empty())
            ::unsetenv("C3_INJECT_FATAL");
        else
            ::setenv("C3_INJECT_FATAL", inject.c_str(), 1);
        if (once_file.empty())
            ::unsetenv("C3_INJECT_FATAL_ONCE");
        else
            ::setenv("C3_INJECT_FATAL_ONCE", once_file.c_str(), 1);
        const char* const bin = g_engine_bin;
        execl(bin, bin, "--serve", "--ctx", "1024", "--slots", "1",
              static_cast<char*>(nullptr));
        _exit(127);  // exec failed
    }
    ::close(in_pipe[0]);
    // The protocol lines: one GEN (the injection fires at its first step call, or the
    // weights-unloaded engine answers ERR model_not_loaded), then QUIT for a clean exit.
    const std::string input = "GEN 8 1,2,3\nQUIT\n";
    (void)!::write(in_pipe[1], input.data(), input.size());
    ::close(in_pipe[1]);
    ::close(out_pipe[1]);
    ::close(err_pipe[1]);
    s.out = read_all(out_pipe[0]);
    s.err = read_all(err_pipe[0]);
    ::close(out_pipe[0]);
    ::close(err_pipe[0]);
    ::waitpid(pid, &s.status, 0);
    return s;
}
#endif  // !_WIN32

}  // namespace

int main(int argc, char** argv) {
    test_decision();
#ifndef _WIN32
    test_die_helper();
#endif
#ifdef C3_FATAL_TEST_BINARY
#ifndef _WIN32
    // The whole road on the built binary.  The engine needs the card to start; without
    // one the start is refused and this part reports SKIP (the Fork check has no card).
    // argv[1] overrides the baked binary path (a cross-machine run: the CUDA build's
    // tree baked in a container path, the card run copies the binaries out).
    const char* engine_bin = argc > 1 ? argv[1] : C3_FATAL_TEST_BINARY;
    g_engine_bin = engine_bin;
    std::printf("c3_fatal_gpu_test: the whole road on the engine binary\n");
    const Spawned plain = spawn_serve("", "");
    if (plain.status >= 0 && !WIFEXITED(plain.status)) {
        std::fprintf(stderr, "FAIL: the plain serve died by signal\n");
        ++g_failures;
    } else if (WIFEXITED(plain.status) && WEXITSTATUS(plain.status) == 2 &&
               plain.err.find("no CUDA device") != std::string::npos) {
        std::printf("c3_fatal_gpu_test: SKIP the road part - the engine cannot start here "
                    "(no CUDA device); the road is covered on a card\n");
    } else {
        check(WIFEXITED(plain.status) && WEXITSTATUS(plain.status) == 0,
              "the plain serve ends 0 on QUIT/EOF");
        check(plain.out.find("ERR model_not_loaded") != std::string::npos,
              "the weights-unloaded engine answers ERR model_not_loaded");
        check(plain.out.find("fatal GPU error") == std::string::npos,
              "the plain serve never takes the fatal road");
        // A CPU-only binary (the standalone configure defaults STRATA_CASCADE3_CUDA off)
        // serves on the CPU engine, which the fatal road never touches: skip the
        // injected scenarios here; a CUDA-enabled binary runs them (the sandbox run
        // configures -DSTRATA_CASCADE3_CUDA=ON for exactly this part).
        if (plain.out.find("backend=cpu") != std::string::npos) {
            std::printf("c3_fatal_gpu_test: SKIP the injected road part - this binary has "
                        "no GPU engine (backend=cpu); configure STRATA_CASCADE3_CUDA=ON to run it\n");
        } else {

        // Injected: the first GEN takes the fatal road.
        const Spawned fatal = spawn_serve("1", "");
        check(WIFEXITED(fatal.status) && WEXITSTATUS(fatal.status) == 3,
              "the injected engine ends with exit code 3");
        size_t pos = fatal.out.find("ERR fatal GPU error:");
        check(pos != std::string::npos, "the engine prints the server's line on stdout");
        if (pos != std::string::npos) {
            check(fatal.out.compare(pos + 4, 15, "fatal GPU error") == 0,
                  "the text after 'ERR ' starts with 'fatal GPU error' (what the server checks)");
        }
        check(fatal.err.find("strata-cascade3: fatal GPU error") != std::string::npos &&
                  fatal.err.find("the server starts it again") != std::string::npos,
              "the human line reaches stderr");
        check(fatal.out.find("DONE") == std::string::npos,
              "the fatal road answers no tokens");

        // The ONCE variant: one in-process fire makes the marker file; a fresh engine
        // life with the same env then does NOT fire (the file exists).
        const std::string once_file = "c3-fatal-once.tmp";
        ::setenv("C3_INJECT_FATAL", "1", 1);
        ::setenv("C3_INJECT_FATAL_ONCE", once_file.c_str(), 1);
        ::remove(once_file.c_str());
        check(c3_inject_fatal_now(), "the ONCE hook fires while the marker is absent");
        check(!c3_inject_fatal_now(), "the ONCE hook does not fire twice in one life");
        const Spawned restarted = spawn_serve("1", once_file);
        ::remove(once_file.c_str());
        check(WIFEXITED(restarted.status) && WEXITSTATUS(restarted.status) == 0,
              "the restarted engine with the marker file serves on (exit 0)");
        check(restarted.out.find("model_not_loaded") != std::string::npos &&
                  restarted.out.find("fatal GPU error") == std::string::npos,
              "the restarted engine never takes the fatal road");
        ::unsetenv("C3_INJECT_FATAL");
        ::unsetenv("C3_INJECT_FATAL_ONCE");
        }
    }
#endif
#else
    std::fprintf(stderr, "c3_fatal_gpu_test: no binary path configured (built standalone?)\n");
#endif

    std::printf("c3_fatal_gpu_test: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
