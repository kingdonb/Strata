// engine/src/cascade3/c3_die_stderr_test.cpp - a refused start says why on stderr.
//
// The server keeps the engine's stderr as the log (stdout is the protocol pipe), so a
// die() that prints only to stdout loses the reason and the start looks transient.
// Runs the built strata-cascade3 with a refused argument (--ctx 0: "must be at least 1
// token") and checks: non-zero exit, the reason on stderr.  POSIX only (the shell's 2>
// capture); no card, no downloads, no pack.
#include <cstdio>
#include <cstdlib>
#include <string>

int main() {
#ifndef C3_DIE_TEST_BINARY
    std::fprintf(stderr, "c3_die_stderr_test: no binary path configured\n");
    return 2;
#else
    const std::string cmd =
        "\"" C3_DIE_TEST_BINARY "\" --ctx 0 2>c3-die-stderr.tmp";
    const int rc = std::system(cmd.c_str());
    if (rc == 0) {
        std::fprintf(stderr, "FAIL: the refused start exited 0\n");
        std::remove("c3-die-stderr.tmp");
        return 1;
    }
    FILE* f = std::fopen("c3-die-stderr.tmp", "rb");
    if (f == nullptr) {
        std::fprintf(stderr, "FAIL: the refused start wrote no stderr capture file\n");
        return 1;
    }
    std::string text;
    int c;
    while ((c = std::fgetc(f)) != EOF) text.push_back(static_cast<char>(c));
    std::fclose(f);
    std::remove("c3-die-stderr.tmp");
    if (text.find("error:") == std::string::npos ||
        text.find("--ctx") == std::string::npos) {
        std::fprintf(stderr,
                     "FAIL: the reason did not reach stderr (exit %d, stderr: %s)\n", rc,
                     text.c_str());
        return 1;
    }
    std::printf("c3_die_stderr_test: the refused start's reason reached stderr (exit %d)\n",
                rc);
    return 0;
#endif
}
