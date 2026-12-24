// engine/src/cascade3/c3_plan_reserve_test.cpp - the plan line keeps --vram-reserve-mib.
//
// --plan-only needs no card and no weights, so the whole reserve's plan arithmetic runs
// here against the built binary: the default line and --vram-reserve-mib 512 are the same
// bytes (without the option nothing changes), and 0 / 2048 / a card-sized number move the
// budget and the resident count by the hand-computed amounts (scratch 240 MiB, one Q4G32
// expert 5'612'544 B, fixed 1'389'960'568 B at the 16K tier):
//   budget(R) = 16 GiB - R - 240 MiB;  resident = (budget - fixed) / 5'612'544
//   512: 16'391'340'032 B = 15.27 GiB, 2672 resident (96 fewer than 0's 2768: the slack
//        cannot cover the 512 MiB remainder past 95 whole experts)
//   0:   16'928'210'944 B = 15.77 GiB, 2768 resident
//   2048: 14'780'727'296 B = 13.77 GiB, 2385 resident (287 fewer than 512's 2672)
//   20480 (past the card): budget 0, no-fit, 0 resident - a printed line, not a crash.
// POSIX only (the shell's pipe); no card, no downloads, no pack.
#include <cstdio>
#include <cstdlib>
#include <string>

struct Expectation {
    const char* arg;         // "" = no option
    const char* budget;      // the exact "budget X GiB" text
    const char* resident;    // the exact "experts N/2944 resident" text
};

static const Expectation kCases[] = {
    {"", "budget 15.27 GiB", "experts 2672/2944 resident"},
    {"--vram-reserve-mib 512", "budget 15.27 GiB", "experts 2672/2944 resident"},
    {"--vram-reserve-mib 0", "budget 15.77 GiB", "experts 2768/2944 resident"},
    {"--vram-reserve-mib 2048", "budget 13.77 GiB", "experts 2385/2944 resident"},
    {"--vram-reserve-mib 20480", "budget 0.00 GiB", "experts 0/2944 resident"},
};

static std::string plan_line_of(const std::string& arg) {
    const std::string cmd = "\"" C3_PLAN_TEST_BINARY "\" --plan-only " + arg +
                            " 2>/dev/null";
    FILE* p = ::popen(cmd.c_str(), "r");
    if (p == nullptr) return "";
    std::string out;
    int ch;
    while ((ch = std::fgetc(p)) != EOF) out.push_back(static_cast<char>(ch));
    ::pclose(p);
    return out;
}

int main() {
#ifndef C3_PLAN_TEST_BINARY
    std::fprintf(stderr, "c3_plan_reserve_test: no binary path configured\n");
    return 2;
#else
    int failures = 0;
    std::string no_option = plan_line_of("");
    if (no_option.find("[c3] PLAN") == std::string::npos) {
        std::fprintf(stderr, "FAIL: --plan-only printed no plan line: %s\n", no_option.c_str());
        return 1;
    }
    for (const Expectation& c : kCases) {
        const std::string line = plan_line_of(c.arg);
        if (line.find(c.budget) == std::string::npos ||
            line.find(c.resident) == std::string::npos) {
            std::fprintf(stderr, "FAIL: '%s': wanted '%s' and '%s', got: %s\n", c.arg,
                         c.budget, c.resident, line.c_str());
            ++failures;
            continue;
        }
        std::printf("c3_plan_reserve_test: '%s' prints %s, %s\n", c.arg, c.budget, c.resident);
    }
    // Without the option nothing changes: the default line and 512's are the same bytes.
    const std::string with_512 = plan_line_of("--vram-reserve-mib 512");
    if (with_512 != no_option) {
        std::fprintf(stderr, "FAIL: 512's line differs from the default's:\n  default: %s  512:    %s",
                     no_option.c_str(), with_512.c_str());
        ++failures;
    }
    return failures == 0 ? 0 : 1;
#endif
}
