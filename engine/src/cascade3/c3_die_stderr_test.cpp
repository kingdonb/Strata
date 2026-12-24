// engine/src/cascade3/c3_die_stderr_test.cpp - a refused start says why on stderr.
//
// The server keeps the engine's stderr as the log (stdout is the protocol pipe), so a
// die() that prints only to stdout loses the reason and the start looks transient.
// Runs the built strata-cascade3 with refused arguments and checks: non-zero exit, the
// reason on stderr.  POSIX only (the shell's 2> capture); no card, no downloads, no pack.
#include <cstdio>
#include <cstdlib>
#include <string>

struct Case {
    const char* args;
    const char* phrase;  // the reason's own words, not just any error text
};

static const Case kCases[] = {
    // the original check: a refused --ctx names the flag
    {"--ctx 0", "--ctx"},
    // --vram-reserve-mib's three rejections
    {"--serve --vram-reserve-mib", "--vram-reserve-mib needs a value"},
    {"--serve --vram-reserve-mib -5",
     "--vram-reserve-mib: a whole number of MiB, 0 or more"},
    {"--serve --vram-reserve-mib word", "--vram-reserve-mib: 'word' is not an integer"},
};

int main() {
#ifndef C3_DIE_TEST_BINARY
    std::fprintf(stderr, "c3_die_stderr_test: no binary path configured\n");
    return 2;
#else
    int failures = 0;
    for (const Case& c : kCases) {
        const std::string cmd =
            "\"" C3_DIE_TEST_BINARY "\" " + std::string(c.args) + " 2>c3-die-stderr.tmp";
        const int rc = std::system(cmd.c_str());
        if (rc == 0) {
            std::fprintf(stderr, "FAIL: '%s' exited 0\n", c.args);
            ++failures;
            continue;
        }
        FILE* f = std::fopen("c3-die-stderr.tmp", "rb");
        if (f == nullptr) {
            std::fprintf(stderr, "FAIL: '%s' wrote no stderr capture file\n", c.args);
            ++failures;
            continue;
        }
        std::string text;
        int ch;
        while ((ch = std::fgetc(f)) != EOF) text.push_back(static_cast<char>(ch));
        std::fclose(f);
        std::remove("c3-die-stderr.tmp");
        if (text.find("error:") == std::string::npos ||
            text.find(c.phrase) == std::string::npos) {
            std::fprintf(stderr,
                         "FAIL: '%s' did not say '%s' on stderr (exit %d, stderr: %s)\n",
                         c.args, c.phrase, rc, text.c_str());
            ++failures;
            continue;
        }
        std::printf("c3_die_stderr_test: '%s' refused on stderr (exit %d)\n", c.args, rc);
    }
    return failures == 0 ? 0 : 1;
#endif
}
