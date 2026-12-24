// engine/src/cascade3/quant/c3_pack_stats.cpp - the c3_pack_stats command (tickets
// 001128 and 001134): arguments and printing only; all the logic is in c3_pack_stats.hpp.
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
    "  columns decode to zero, and how many of the experts' units (a row of up with the same\n"
    "  column of down) are zero, dead or weak. CPU only: no model, no GPU, the pack is not\n"
    "  changed.\n"
    "  --only SUBSTR  keep the entries whose name contains SUBSTR (an expert that keeps only\n"
    "                 one of its two matrices counts as unpaired)\n"
    "  --tsv FILE     write the 51-column table (the levels tensor, expert, block_role, block,\n"
    "                 kind, total) to FILE\n"
    "  Exits 0 when done, 1 on a bad pack (one-line reason on stderr), 2 on bad arguments.\n"
    "  A merged TSV row's dtype is the tensors' dtype when they share one, else \"mixed\".\n"
    "  var_row, var_col and var_resid are in octaves squared.\n"
    "  A unit's strength is its up row's sum of squares times the root of its down column's:\n"
    "  zero is 0, dead is below the expert's median / 4096, weak below the median / 64.\n";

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

// One line per router: the range of its correction bias, and the experts it can never pick.
void print_router_lines(const std::vector<C3PackStatsRouter>& routers) {
    for (const C3PackStatsRouter& r : routers) {
        std::string line = "router " + r.layer + ": experts " + fmt_u(r.experts) + " bias min " +
                           fmt_f(r.min) + " max " + fmt_f(r.max) + " spread " + fmt_f(r.spread) +
                           " static_dead " + fmt_u(r.static_dead.size());
        for (size_t i = 0; i < r.static_dead.size(); ++i)
            line += (i == 0 ? " (" : " ") + fmt_u(r.static_dead[i]);
        if (!r.static_dead.empty()) line += ")";
        if (r.not_finite > 0) line += " not_finite " + fmt_u(r.not_finite);
        std::fputs((line + "\n").c_str(), stdout);
    }
}

// The unit counters of one side of a block line; "-" when no pair of it was counted.
std::string fmt_units(const C3PackStatsRecord& r) {
    const bool counted = r.units > 0;
    std::string line;
    put_num_or_dash(line, "units", counted, fmt_u(r.units));
    put_num_or_dash(line, "zero", counted, fmt_u(r.zero_units));
    put_num_or_dash(line, "dead", counted, fmt_u(r.dead_units));
    put_num_or_dash(line, "weak", counted, fmt_u(r.weak_units));
    put_num_or_dash(line, "could_free", counted, fmt_u(r.repack_bytes));
    return line;
}

void print_unit_lines(const std::vector<C3PackStatsRecord>& experts) {
    const std::vector<C3PackStatsBlock> blocks = c3_pack_stats_blocks(experts);
    for (const C3PackStatsBlock& b : blocks) {
        std::string line = b.layer == "total" ? "units total:" : "units block " + b.layer + ":";
        line += " routed" + fmt_units(b.routed);
        if (b.worst != nullptr)
            line += " worst " + b.worst->name + " (zero " + fmt_u(b.worst->zero_units) + " dead " +
                    fmt_u(b.worst->dead_units) + " of " + fmt_u(b.worst->units) + ")";
        line += " | shared" + fmt_units(b.shared);
        const uint64_t unpaired = b.routed.unpaired + b.shared.unpaired;
        if (unpaired > 0) line += " | unpaired " + fmt_u(unpaired);
        std::fputs((line + "\n").c_str(), stdout);
    }
    if (blocks.empty()) return;
    std::fputs("could_free is in bytes: what a repack without the dead units could save (Q4G32 "
               "gives up units in groups of 32). Nothing is freed today. It would cost: the down "
               "matrices quantized again from the BF16 files, the quality measured again (KL and "
               "top-1), and pool slots of more than one size in the engine.\n",
               stdout);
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
    C3PackStatsPack stats;
    std::string err;
    if (!c3_pack_stats_read_pack(pack, opt, stats, err)) return fail_bad_pack(err);
    const std::vector<C3PackStatsRecord>& records = stats.tensors;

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
    print_router_lines(stats.routers);
    print_unit_lines(stats.experts);

    if (!tsv.empty()) {
        std::ofstream out(tsv, std::ios::binary);
        if (!out) return fail_bad_pack("cannot write the TSV to '" + tsv + "'");
        out << c3_pack_stats_tsv_text(records, stats.experts);
        out.close();
        if (!out) return fail_bad_pack("cannot write the TSV to '" + tsv + "'");
    }
    return 0;
}
