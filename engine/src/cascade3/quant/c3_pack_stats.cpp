// engine/src/cascade3/quant/c3_pack_stats.cpp - the c3_pack_stats command (ticket 001128
// Part A): arguments and printing only; all the logic is in c3_pack_stats.hpp.
//
//   c3_pack_stats <pack.c3q> [--only SUBSTR] [--tsv FILE]
//
// Exit 0 when done, 1 on a bad pack (a one-line reason on stderr), 2 on bad arguments.
#include "c3_pack_stats.hpp"

#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

using namespace strata::cascade3::quant;

namespace {

const char* kUsage =
    "usage: c3_pack_stats <pack.c3q> [--only SUBSTR] [--tsv FILE]\n"
    "  Counts how a .c3q pack's Q4G32 codes and FP16 scales are used, and which rows and\n"
    "  columns decode to zero. CPU only: no model, no GPU, the pack is not changed.\n"
    "  --only SUBSTR  keep the entries whose name contains SUBSTR\n"
    "  --tsv FILE     write the 51-column table (the levels tensor, kind, total) to FILE\n"
    "  Exits 0 when done, 1 on a bad pack (one-line reason on stderr), 2 on bad arguments.\n"
    "  A merged TSV row's dtype is the tensors' dtype when they share one, else \"mixed\".\n"
    "  var_row, var_col and var_resid are in octaves squared.\n";

int fail_bad_pack(const std::string& err) {
    std::fprintf(stderr, "c3_pack_stats: error: %s\n", err.c_str());
    return 1;
}

int fail_args() {
    std::fputs(kUsage, stderr);
    return 2;
}

// One stdout field: a number when the kind's records counted it, "-" when they did not.
void put_num_or_dash(std::string& line, const char* label, bool counted, const std::string& text) {
    line += ' ';
    line += label;
    line += ' ';
    line += counted ? text : std::string("-");
}

std::string fmt_u(uint64_t v) { return std::to_string(v); }

std::string fmt_f(double v) {
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.6f", v);
    return std::string(buf);
}

std::string fmt_pct(double share) {  // share in [0, 1]
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.6f", share * 100.0);
    return std::string(buf);
}

void print_kind_lines(const std::vector<C3PackStatsRecord>& records) {
    std::vector<std::string> order;
    std::vector<std::vector<const C3PackStatsRecord*>> groups;
    for (const C3PackStatsRecord& r : records) {
        size_t k = 0;
        while (k < order.size() && order[k] != r.kind) ++k;
        if (k == order.size()) {
            order.push_back(r.kind);
            groups.emplace_back();
        }
        groups[k].push_back(&r);
    }
    for (size_t k = 0; k < order.size(); ++k) {
        const C3PackStatsRecord m = c3_pack_stats_merge(groups[k], order[k].c_str());
        std::string line = "kind ";
        line += m.kind;
        line += ": tensors " + fmt_u(m.tensors);
        line += " weights " + fmt_u(m.weights);
        put_num_or_dash(line, "bpw", m.weights > 0,
                        fmt_f(m.weights > 0 ? static_cast<double>(m.bytes) * 8.0 /
                                                  static_cast<double>(m.weights)
                                            : 0.0));
        put_num_or_dash(line, "zero_weight_pct", m.counted_rows && m.weights > 0,
                        m.counted_rows && m.weights > 0
                            ? fmt_pct(static_cast<double>(m.zero_weights) /
                                      static_cast<double>(m.weights))
                            : "");
        put_num_or_dash(line, "zero_group_pct", m.counted_codes && m.groups > 0,
                        m.counted_codes && m.groups > 0
                            ? fmt_pct(static_cast<double>(m.zero_groups) /
                                      static_cast<double>(m.groups))
                            : "");
        put_num_or_dash(line, "h_code", m.counted_codes, fmt_f(m.h_code));
        put_num_or_dash(line, "save_code", m.counted_codes, fmt_f(4.0 - m.h_code));
        put_num_or_dash(line, "levels", m.counted_codes,
                        fmt_f(m.live_groups > 0
                                  ? static_cast<double>(m.levels_sum) /
                                        static_cast<double>(m.live_groups)
                                  : 0.0));
        put_num_or_dash(line, "few_level_pct", m.counted_codes && m.live_groups > 0,
                        m.counted_codes && m.live_groups > 0
                            ? fmt_pct(static_cast<double>(m.few_level_groups) /
                                      static_cast<double>(m.live_groups))
                            : "");
        put_num_or_dash(line, "outlier_pct", m.counted_codes && m.live_groups > 0,
                        m.counted_codes && m.live_groups > 0
                            ? fmt_pct(static_cast<double>(m.outlier_groups) /
                                      static_cast<double>(m.live_groups))
                            : "");
        put_num_or_dash(line, "h_scale", m.counted_codes, fmt_f(m.h_scale));
        put_num_or_dash(line, "save_scale", m.counted_codes, fmt_f((16.0 - m.h_scale) / 32.0));
        put_num_or_dash(line, "alloc_gain", m.counted_codes, fmt_f(m.alloc_gain));
        put_num_or_dash(line, "var_resid", m.counted_codes, fmt_f(m.var_resid));
        put_num_or_dash(line, "zero_rows", m.counted_rows, fmt_u(m.zero_rows));
        put_num_or_dash(line, "zero_cols", m.counted_rows, fmt_u(m.zero_cols));
        std::fputs((line + "\n").c_str(), stdout);
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::string pack, only, tsv;
    bool help = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--help" || a == "-h") {
            help = true;
        } else if (a == "--only") {
            if (i + 1 >= argc) return fail_args();
            only = argv[++i];
        } else if (a == "--tsv") {
            if (i + 1 >= argc) return fail_args();
            tsv = argv[++i];
        } else if (!a.empty() && a[0] == '-') {
            return fail_args();  // an unknown flag
        } else if (pack.empty()) {
            pack = a;
        } else {
            return fail_args();  // a second positional
        }
    }
    if (help) {
        std::fputs(kUsage, stdout);
        return 0;
    }
    if (pack.empty()) return fail_args();

    C3PackStatsOptions opt;
    opt.only = only;
    std::vector<C3PackStatsRecord> records;
    std::string err;
    if (!c3_pack_stats_read_pack(pack, opt, records, err)) return fail_bad_pack(err);

    std::string head = "c3_pack_stats: " + pack + ": " + std::to_string(records.size()) +
                       " tensors; var_row/var_col/var_resid are in octaves squared\n";
    std::fputs(head.c_str(), stdout);
    for (const C3PackStatsRecord& r : records) {
        if (r.kind == "moe_shared" && r.dtype >= kC3Q4DtypeQ8G32) {
            std::printf("moe_shared tensor '%s' (dtype %u): no unit counters (dtypes 3 to 5 are "
                        "not decoded)\n",
                        r.name.c_str(), static_cast<unsigned>(r.dtype));
        }
    }
    print_kind_lines(records);

    if (!tsv.empty()) {
        std::ofstream out(tsv, std::ios::binary);
        if (!out) return fail_bad_pack("cannot write the TSV to '" + tsv + "'");
        out << c3_pack_stats_tsv_text(records);
        out.close();
        if (!out) return fail_bad_pack("cannot write the TSV to '" + tsv + "'");
    }
    return 0;
}
