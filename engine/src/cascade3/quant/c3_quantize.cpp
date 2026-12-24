// engine/src/cascade3/quant/c3_quantize.cpp - the Cascade-3 BF16 -> Q4G32 pack builder: it
// reads NVIDIA's BF16 safetensors shards (via ../loader/c3_safetensors.hpp), quantizes the
// projection matrices to Q4G32 (c3_q4g32.hpp), and writes one flat cascade3-q4g32.c3q pack
// file. Standalone: no engine, no GPU, no toolkit, no third-party quantization code; the
// pack a run writes is what the engine's Q4G32 GEMV kernel reads straight from VRAM.
//
//   g++ -O2 -std=c++20 -Wall -Wextra -ffp-contract=off c3_quantize.cpp -o c3_quantize
//   ./c3_quantize <model-dir-or-shard> [--out FILE] [--keep-bf16-trunk] [--q4-search]
//                 [--threads N] [--dry-run]
//
// Input: a model directory holding model.safetensors.index.json + its shards (the 13-shard
// Cascade-3 release), or a single .safetensors shard file.
//
// What gets quantized (see classify() below for the name rules):
//   - routed-expert projections (*.experts.N.{up,down}_proj.weight): always Q4G32 - the 2944
//     matrices that take 54.7 GiB as BF16 and ~15.4 GiB packed;
//   - trunk projections (attention q/k/v/o, Mamba in/out_proj, the shared expert's up/down,
//     embeddings, lm_head): Q4G32 too, or raw BF16 with --keep-bf16-trunk (the flag keeps
//     embed / lm_head / Mamba / attention / shared exact while the routed experts quantize);
//   - everything else - norms, biases, the router gate, A_log, dt_bias, D, conv1d - stays
//     exact FP32 (a BF16 value widened to FP32 loses nothing).
// Every 2-D projection's column count must divide by the group size 32; a tensor that
// claims a projection's name but cannot satisfy the format is an error, not a silent
// downgrade. Non-finite weights are rejected the same way.
//
// Multi-D exact tensors are stored flattened, in the checkpoint's own row-major order; the
// pack's exact entries carry rows = the element count and cols = 1. Only 2-D entries carry a
// rows x cols meaning. Every tensor's data starts 16-byte aligned (pad the reader never
// sees: data_bytes stays exact).  --align-experts N also starts each routed expert on a
// multiple of N bytes; without it the layout is unchanged.  The header keeps its 8 zero
// reserved bytes: a build from before the flag loads an aligned pack, because every offset
// comes from the table.
//
// One tensor is in memory at a time. The largest (embeddings / lm_head, 131072 x 2688) peaks
// around 2.1 GB with its FP32 staging buffer on the Q4G32 path; everything else is far
// smaller. A full-model run needs the ~55 GB of shards on disk and writes ~18 GB. With
// --q4-search the searched tensor also stages its packed rows (the embedding table peaks
// around 197 MB there) and splits its rows over --threads N (default: the core count); the
// searched pack is byte for byte the same for every N, on every host (the targets compile
// with -ffp-contract=off, so no fused-multiply drift between x86 and arm64).
#include "c3_q8g32.hpp"
#include "c3_qg64a.hpp"

#include "../loader/c3_safetensors.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

namespace {

using namespace strata::cascade3;
using namespace strata::cascade3::quant;

using loader::C3ShardedSafetensors;
using loader::C3SafetensorsShard;
using loader::C3TensorInfo;

// std::string::contains is C++23; this file is C++20.
bool has(const std::string& s, const char* what) { return s.find(what) != std::string::npos; }

// The embedding table(s), the tensors the reviewer's report singles out in the q8 trunk.
bool is_embed_name(const std::string& name) {
    return name.ends_with("embeddings.weight") || name.ends_with("embed_tokens.weight");
}

// One Q8G32 tensor's reconstruction error, collected while its rows pack (the tool is
// single-threaded); the summary prints the worst 10 and always the embedding table's row.
struct Q8Rms {
    std::string name;
    double rms = 0.0;  // sqrt(sum(dq - w)^2 / sum(w^2)), dequantized vs the source FP32
    uint64_t bytes = 0;
    bool embed = false;
};
std::vector<Q8Rms> g_q8_rms;

struct Options {
    std::string input;
    std::string out = "cascade3-q4g32.c3q";
    bool keep_bf16_trunk = false;
    bool q8_trunk = false;
    bool q8_trunk_no_embed = false;
    bool q4_search = false;              // --q4-search: the per-group scale search (see below)
    int threads = 0;                     // --threads N: 0 = the core count, search only
    std::string expert_dtype = "q4g32";  // the routed-expert format (trunk and exact tensors unaffected)
    uint8_t expert_code = kC3Q4DtypeQ4G32;
    uint64_t align_experts = 0;  // each routed expert starts on a multiple of it (0: off)
    bool dry_run = false;
};

// The routed experts' relative-RMS accounting: per tensor (the worst-10 list, the Q8G32 pattern)
// and per MoE block per role (up/down pooled over the block's 128 matrices - the 23-row table part
// 2 reads to choose which role gets fewer bits).
struct ExpertRms {
    std::string name;
    double rms = 0.0;  // sqrt(sum(dq - w)^2 / sum(w^2)), dequantized vs the source FP32
    uint64_t bytes = 0;
};
std::vector<ExpertRms> g_expert_rms;
struct BlockAcc {
    double sq_err = 0.0;
    double sq_src = 0.0;
};
std::vector<BlockAcc> g_block_up;    // indexed by MoE ordinal (the blocks' natural order)
std::vector<BlockAcc> g_block_down;
std::vector<size_t> g_layer_ids;     // the distinct expert layers, in the order the names sort

bool is_expert_code(uint8_t dtype) {
    return dtype == kC3Q4DtypeQ4G32 || dtype == kC3Q4DtypeQ3G64A || dtype == kC3Q4DtypeQ2G64A;
}

// The expert tensor's block layer id: the digit run after '.layers.' in a name like
// 'backbone.layers.17.mixer.experts.3.up_proj.weight'.  False when the name does not carry one.
bool expert_layer(const std::string& name, size_t& layer) {
    const size_t p = name.find(".layers.");
    if (p == std::string::npos) return false;
    size_t i = p + 8;
    if (i >= name.size() || !std::isdigit(static_cast<unsigned char>(name[i]))) return false;
    uint64_t v = 0;
    while (i < name.size() && std::isdigit(static_cast<unsigned char>(name[i]))) {
        v = v * 10u + static_cast<uint64_t>(name[i] - '0');
        ++i;
    }
    layer = static_cast<size_t>(v);
    return true;
}

// One expert tensor's RMS lands in the per-tensor list and its block's role accumulator.  The
// blocks' MoE ordinals come from the distinct layer ids in the order the names sort (natural order
// keeps backbone.layers.N ascending, so first-seen order is the MoE order).
void record_expert_rms(const std::string& name, double sq_err, double sq_src, uint64_t bytes) {
    g_expert_rms.push_back({name, sq_src > 0.0 ? std::sqrt(sq_err / sq_src) : 0.0, bytes});
    size_t layer = 0;
    if (!expert_layer(name, layer)) return;
    size_t ordinal = g_layer_ids.size();
    for (size_t k = 0; k < g_layer_ids.size(); ++k) {
        if (g_layer_ids[k] == layer) {
            ordinal = k;
            break;
        }
    }
    if (ordinal == g_layer_ids.size()) g_layer_ids.push_back(layer);
    std::vector<BlockAcc>& acc =
        name.ends_with(".up_proj.weight") ? g_block_up : g_block_down;
    if (acc.size() <= ordinal) acc.resize(ordinal + 1);
    acc[ordinal].sq_err += sq_err;
    acc[ordinal].sq_src += sq_src;
}

int usage(int rc) {
    std::fputs(
        "c3_quantize - build a Cascade-3 Q4G32 pack from NVIDIA BF16 safetensors\n"
        "\n"
        "usage: c3_quantize <model-dir-or-shard> [options]\n"
        "\n"
        "  <model-dir-or-shard>  a model directory holding model.safetensors.index.json and\n"
        "                        its shards, or a single .safetensors shard file\n"
        "  --out FILE            the pack file to write (default cascade3-q4g32.c3q)\n"
        "  --keep-bf16-trunk     keep embeddings, lm_head, the Mamba and attention\n"
        "                        projections and the shared expert in BF16; only the routed\n"
        "                        experts quantize (default: the trunk quantizes too)\n"
        "  --q8-trunk            quantize the trunk role (the same tensors --keep-bf16-trunk\n"
        "                        keeps) to Q8G32 (8.5 bpw) instead of BF16: the routed experts\n"
        "                        still quantize to Q4G32, the exact tensors stay FP32\n"
        "  --q8-trunk-no-embed   with --q8-trunk: keep the embedding table BF16 (everything else\n"
        "                        in the trunk role still quantizes to Q8G32)\n"
        "  --expert-dtype NAME   the routed-expert format: q4g32 (4.5 bpw, the default), q3g64a\n"
        "                        (3.5 bpw, dtype 4) or q2g64a (2.5 bpw, dtype 5).  The trunk and the\n"
        "                        exact tensors keep their dtypes in every mode; expert widths must\n"
        "                        divide by 64 for the affine formats\n"
        "  --q4-search           search each Q4G32 group's scale for the least rounding error\n"
        "                        (the routed experts, and the trunk when it packs as Q4G32 - i.e.\n"
        "                        without --keep-bf16-trunk / --q8-trunk).  Same pack size and\n"
        "                        layout, no reader changes; needs a run that packs Q4G32\n"
        "  --threads N           split the searched rows over N std::threads (1 to 256; default:\n"
        "                        the number of cores).  The pack is byte for byte the same for\n"
        "                        every N.  Only means something with --q4-search\n"
        "  --align-experts N     start each routed expert (its two matrices, back to back) on a\n"
        "                        file offset that is a multiple of N bytes: 0 (the default, the\n"
        "                        16-byte layout) or a power of two from 16 to 1073741824; 16384 is\n"
        "                        one Apple Silicon page.  Only zero padding is added; the header\n"
        "                        keeps its 8 zero reserved bytes, so a build from before the flag\n"
        "                        loads the pack (it reads every offset from the table)\n"
        "  --dry-run             classify and size everything, write nothing\n"
        "  -h, --help            this text\n"
        "\n"
        "Routed-expert projections quantize to the --expert-dtype format (Q4G32 by default); norms,\n"
        "biases, the router gate, A_log, dt_bias, D and conv1d stay exact FP32.\n",
        stderr);
    return rc;
}

// A name sorts in natural order: digit runs compare as numbers, so layer.2 comes before
// layer.10 and the pack's table reads in block order.
bool natural_less(const std::string& a, const std::string& b) {
    size_t i = 0, j = 0;
    while (i < a.size() && j < b.size()) {
        const bool da = std::isdigit(static_cast<unsigned char>(a[i])) != 0;
        const bool db = std::isdigit(static_cast<unsigned char>(b[j])) != 0;
        if (da && db) {
            size_t i2 = i, j2 = j;
            while (i2 < a.size() && std::isdigit(static_cast<unsigned char>(a[i2])) != 0) ++i2;
            while (j2 < b.size() && std::isdigit(static_cast<unsigned char>(b[j2])) != 0) ++j2;
            size_t ai = i, bj = j;  // strip leading zeros, then the longer run beats the shorter
            while (ai + 1 < i2 && a[ai] == '0') ++ai;
            while (bj + 1 < j2 && b[bj] == '0') ++bj;
            const size_t la = i2 - ai, lb = j2 - bj;
            if (la != lb) return la < lb;
            const int c = a.compare(ai, la, b, bj, lb);
            if (c != 0) return c < 0;
            i = i2;
            j = j2;
        } else {
            if (a[i] != b[j])
                return static_cast<unsigned char>(a[i]) < static_cast<unsigned char>(b[j]);
            ++i;
            ++j;
        }
    }
    return a.size() - i < b.size() - j;
}

// The classification rules, in the order they apply (see the file header comment):
//   1. a 2-D *.experts.N.{up,down}_proj.weight is a routed expert: always Q4G32;
//   2. any 1-D tensor is exact;
//   3. these names are exact wherever they appear: *.bias, *.conv1d.*, *.A_log, *.dt_bias,
//      *.D, the router (*.gate.weight / *.gate_inp.weight), norms;
//   4. the trunk projections (attention q/k/v/o, Mamba in/out, the shared expert's up/down,
//      embeddings, lm_head) and - as the catch-all - any other 2-D tensor with cols >= 2688
//      quantize (the router gate above is the one 2-D x 2688 tensor that must stay exact);
//   5. anything else is exact FP32.
enum class Role { kExpertQ4, kTrunk, kExactFp32 };

Role classify(const std::string& name, bool is_2d, uint64_t cols) {
    const bool up_down =
        name.ends_with(".up_proj.weight") || name.ends_with(".down_proj.weight");
    if (is_2d && up_down && has(name, ".experts.") && !has(name, ".shared_experts."))
        return Role::kExpertQ4;
    if (!is_2d) return Role::kExactFp32;
    if (name.ends_with(".bias") || has(name, ".conv1d.") || name.ends_with(".A_log") ||
        name.ends_with(".dt_bias") || name.ends_with(".D") || name.ends_with(".gate.weight") ||
        name.ends_with(".gate_inp.weight") || name.ends_with(".norm.weight") ||
        name.ends_with("norm_f.weight"))
        return Role::kExactFp32;
    if (name.ends_with("embeddings.weight") || name.ends_with("embed_tokens.weight") ||
        name.ends_with(".lm_head.weight") || name == "lm_head.weight")
        return Role::kTrunk;
    if (up_down || name.ends_with(".q_proj.weight") || name.ends_with(".k_proj.weight") ||
        name.ends_with(".v_proj.weight") || name.ends_with(".o_proj.weight") ||
        name.ends_with(".in_proj.weight") || name.ends_with(".out_proj.weight"))
        return Role::kTrunk;
    if (cols >= 2688) return Role::kTrunk;  // the generic 2-D projection rule
    return Role::kExactFp32;
}

struct Job {
    std::string name;
    uint64_t rows = 0;
    uint64_t cols = 0;
    uint64_t numel = 0;
    uint64_t data_offset = 0;
    uint64_t data_bytes = 0;
    uint8_t dtype = kC3Q4DtypeFP32;
    bool expert = false;  // a routed-expert projection (the role, whatever its dtype)
};

// What the pack holds, computed straight from the job list (no write needed).
struct Stats {
    size_t tensors[6] = {0, 0, 0, 0, 0, 0};
    uint64_t bytes[6] = {0, 0, 0, 0, 0, 0};
    uint64_t expert_matrices = 0;
    uint64_t expert_params = 0;
    uint64_t expert_bf16_bytes = 0;
    uint64_t expert_q_bytes = 0;
    uint64_t embed_exact_bytes = 0;  // the embedding table(s) as stored BF16/FP32
    uint64_t embed_q8_bytes = 0;     // the embedding table(s) as Q8G32
};

Stats stats_of(const std::vector<Job>& jobs) {
    Stats st;
    for (const Job& j : jobs) {
        const size_t d = static_cast<size_t>(j.dtype <= kC3Q4DtypeQ2G64A ? j.dtype : 0);
        st.tensors[d] += 1;
        st.bytes[d] += j.data_bytes;
        if (is_embed_name(j.name)) {
            if (j.dtype == kC3Q4DtypeQ8G32)
                st.embed_q8_bytes += j.data_bytes;
            else
                st.embed_exact_bytes += j.data_bytes;
        }
        const bool expert = is_expert_code(j.dtype) && has(j.name, ".experts.") &&
                            !has(j.name, ".shared_experts.");
        if (expert) {
            st.expert_matrices += 1;
            st.expert_params += j.rows * j.cols;
            st.expert_bf16_bytes += j.rows * j.cols * 2;
            st.expert_q_bytes += j.data_bytes;
        }
    }
    return st;
}

// The two ways to reach a tensor's bytes: one shard, or the index + its shards (opened
// lazily and cached by the loader).
struct Source {
    const C3SafetensorsShard* single = nullptr;
    const C3ShardedSafetensors* sharded = nullptr;

    bool info(const std::string& name, const C3TensorInfo*& out, std::string& err) const {
        if (single != nullptr) {
            out = single->find(name);
            if (out == nullptr) {
                err = "no tensor named '" + name + "' in this shard";
                return false;
            }
            return true;
        }
        std::string file;
        if (!sharded->shard_of(name, file)) {
            err = "no tensor named '" + name + "' in the index";
            return false;
        }
        const C3SafetensorsShard* sh = sharded->shard(file, err);
        if (sh == nullptr) return false;
        out = sh->find(name);
        if (out == nullptr) {
            err = "shard '" + file + "' no longer lists tensor '" + name + "'";
            return false;
        }
        return true;
    }

    bool f32(const std::string& name, std::vector<float>& out, std::string& err) const {
        return single != nullptr ? single->tensor_f32(name, out, err)
                                 : sharded->tensor_f32(name, out, err);
    }

    bool raw(const std::string& name, std::vector<uint8_t>& out, std::string& err) const {
        return single != nullptr ? single->tensor_bytes(name, out, err)
                                 : sharded->tensor_bytes(name, out, err);
    }
};

bool write_all(std::ofstream& f, const void* p, size_t n, const std::string& what,
               std::string& err) {
    f.write(reinterpret_cast<const char*>(p), static_cast<std::streamsize>(n));
    if (!f) {
        err = "the write of " + what + " failed";
        return false;
    }
    return true;
}

// FP32 as little-endian bytes, chunked so the staging buffer stays bounded.
bool write_f32_le(std::ofstream& f, const std::vector<float>& v, const std::string& name,
                  std::string& err) {
    std::vector<uint8_t> chunk;
    chunk.reserve(4 * 65536);
    for (size_t i = 0; i < v.size(); ++i) {
        uint32_t bits;
        std::memcpy(&bits, &v[i], sizeof bits);
        uint8_t le[4];
        le[0] = static_cast<uint8_t>(bits & 0xFFu);
        le[1] = static_cast<uint8_t>((bits >> 8) & 0xFFu);
        le[2] = static_cast<uint8_t>((bits >> 16) & 0xFFu);
        le[3] = static_cast<uint8_t>((bits >> 24) & 0xFFu);
        chunk.insert(chunk.end(), le, le + 4);
        if (chunk.size() >= 4 * 65536) {
            if (!write_all(f, chunk.data(), chunk.size(), name, err)) return false;
            chunk.clear();
        }
    }
    return chunk.empty() || write_all(f, chunk.data(), chunk.size(), name, err);
}

const char* dtype_name(uint8_t dtype) {
    switch (dtype) {
    case kC3Q4DtypeFP32: return "FP32";
    case kC3Q4DtypeBF16: return "BF16";
    case kC3Q4DtypeQ4G32: return "Q4G32";
    case kC3Q4DtypeQ8G32: return "Q8G32";
    case kC3Q4DtypeQ3G64A: return "Q3G64A";
    case kC3Q4DtypeQ2G64A: return "Q2G64A";
    default: return "?";
    }
}

std::string gib(uint64_t bytes) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.2f", static_cast<double>(bytes) / 1073741824.0);
    return std::string(buf);
}

// Fetches one tensor and writes its (possibly quantized) bytes. One tensor in memory at a
// time; a failure leaves the message in err and the caller cleans up.
bool write_tensor(std::ofstream& f, const Job& j, const Source& src, std::string& err) {
    if (j.dtype == kC3Q4DtypeBF16) {
        std::vector<uint8_t> raw;
        if (!src.raw(j.name, raw, err)) return false;
        if (raw.size() != j.data_bytes) {
            err = "tensor '" + j.name + "': the shard holds " + std::to_string(raw.size()) +
                  " BF16 bytes, the job sized " + std::to_string(j.data_bytes);
            return false;
        }
        return write_all(f, raw.data(), raw.size(), j.name, err);
    }
    std::vector<float> v;  // exact widening for BF16, an endian-explicit copy for F32
    if (!src.f32(j.name, v, err)) return false;
    if (v.size() != j.numel) {
        err = "tensor '" + j.name + "': the shard holds " + std::to_string(v.size()) +
              " elements, the header claims " + std::to_string(j.numel);
        return false;
    }
    if (j.dtype == kC3Q4DtypeFP32) return write_f32_le(f, v, j.name, err);
    // every quantized dtype: a non-finite weight would poison its group, so reject the tensor up front
    for (size_t i = 0; i < v.size(); ++i) {
        if (!std::isfinite(v[i])) {
            err = "tensor '" + j.name + "': element " + std::to_string(i) +
                  " is not finite; quantizing it would be garbage";
            return false;
        }
    }
    const int cols = static_cast<int>(j.cols);
    if (j.dtype == kC3Q4DtypeQ8G32) {
        const size_t rb = c3_q8g32_row_bytes(cols);
        double sq_err = 0.0, sq_src = 0.0;
        std::vector<uint8_t> row(rb);
        std::vector<float> dq(static_cast<size_t>(cols));
        for (uint64_t r = 0; r < j.rows; ++r) {
            const float* w = v.data() + r * j.cols;
            c3_q8g32_pack_row(w, cols, row.data());
            c3_q8g32_dequant_row(row.data(), cols, dq.data());
            for (int c = 0; c < cols; ++c) {
                const double d = static_cast<double>(dq[static_cast<size_t>(c)]) -
                                 static_cast<double>(w[c]);
                sq_err += d * d;
                sq_src += static_cast<double>(w[c]) * static_cast<double>(w[c]);
            }
            if (!write_all(f, row.data(), rb, j.name, err)) return false;
        }
        g_q8_rms.push_back({j.name, sq_src > 0.0 ? std::sqrt(sq_err / sq_src) : 0.0,
                            j.data_bytes, is_embed_name(j.name)});
        return true;
    }
    // The routed experts (Q4G32, Q3G64A or Q2G64A): pack row by row and, for the RMS accounting,
    // dequantize back - every expert dtype is cheap enough to check against its own source while
    // it packs (the Q4G32 default path now accumulates too, so part 2 gets its reference table).
    const size_t rb = j.dtype == kC3Q4DtypeQ3G64A  ? c3_q3g64a_row_bytes(cols)
                      : j.dtype == kC3Q4DtypeQ2G64A ? c3_q2g64a_row_bytes(cols)
                                                   : c3_q4g32_row_bytes(cols);
    std::vector<uint8_t> row(rb);
    std::vector<float> dq(static_cast<size_t>(cols));
    double sq_err = 0.0, sq_src = 0.0;
    for (uint64_t r = 0; r < j.rows; ++r) {
        const float* w = v.data() + r * j.cols;
        switch (j.dtype) {
        case kC3Q4DtypeQ3G64A:
            c3_q3g64a_pack_row(w, cols, row.data());
            c3_q3g64a_dequant_row(row.data(), cols, dq.data());
            break;
        case kC3Q4DtypeQ2G64A:
            c3_q2g64a_pack_row(w, cols, row.data());
            c3_q2g64a_dequant_row(row.data(), cols, dq.data());
            break;
        default:
            c3_q4g32_pack_row(w, cols, row.data());
            c3_q4g32_dequant_row(row.data(), cols, dq.data());
            break;
        }
        for (int c = 0; c < cols; ++c) {
            const double d = static_cast<double>(dq[static_cast<size_t>(c)]) -
                             static_cast<double>(w[c]);
            sq_err += d * d;
            sq_src += static_cast<double>(w[c]) * static_cast<double>(w[c]);
        }
        if (!write_all(f, row.data(), rb, j.name, err)) return false;
    }
    record_expert_rms(j.name, sq_err, sq_src, j.data_bytes);
    return true;
}

int fail(const std::string& msg) {
    std::fprintf(stderr, "c3_quantize: error: %s\n", msg.c_str());
    return 1;
}

// The searched Q4G32 path (--q4-search): pack every row with c3_q4g32_search_pack_row, the
// rows split over n_threads contiguous chunks (the loader's c3_parallel_read shape: spawn,
// join, no pool, no shared mutable state beyond disjoint output slices), then write the
// staged bytes and merge the per-row RMS partials in row order - so the pack and the printed
// report are the same for every N.  The staged pack bytes are one more buffer on top of the
// FP32 one (the embedding table peaks around 197 MB packed, far under its 2.1 GB staging).
bool write_tensor_q4_search(std::ofstream& f, const Job& j, const Source& src, int n_threads,
                            std::string& err) {
    std::vector<float> v;  // exact widening for BF16, an endian-explicit copy for F32
    if (!src.f32(j.name, v, err)) return false;
    if (v.size() != j.numel) {
        err = "tensor '" + j.name + "': the shard holds " + std::to_string(v.size()) +
              " elements, the header claims " + std::to_string(j.numel);
        return false;
    }
    for (size_t i = 0; i < v.size(); ++i) {
        if (!std::isfinite(v[i])) {
            err = "tensor '" + j.name + "': element " + std::to_string(i) +
                  " is not finite; quantizing it would be garbage";
            return false;
        }
    }
    const int cols = static_cast<int>(j.cols);
    const size_t rb = c3_q4g32_row_bytes(cols);
    const uint64_t nrows = j.rows;
    std::vector<uint8_t> buf(rb * static_cast<size_t>(nrows));
    std::vector<double> row_err(static_cast<size_t>(nrows), 0.0);
    std::vector<double> row_src(static_cast<size_t>(nrows), 0.0);

    struct Chunk {
        uint64_t begin, end;
    };
    const int n = static_cast<int>(
        std::min<uint64_t>(nrows, static_cast<uint64_t>(n_threads)));
    std::vector<Chunk> chunks;
    for (int t = 0; t < n; ++t) {
        const uint64_t b = nrows * static_cast<uint64_t>(t) / static_cast<uint64_t>(n);
        const uint64_t e = nrows * static_cast<uint64_t>(t + 1) / static_cast<uint64_t>(n);
        if (e > b) chunks.push_back({b, e});
    }
    std::vector<std::thread> pool;
    pool.reserve(chunks.size());
    for (const Chunk& ch : chunks) {
        pool.emplace_back([&v, &buf, &row_err, &row_src, &j, cols, rb, ch]() {
            std::vector<float> dq(static_cast<size_t>(cols));
            for (uint64_t r = ch.begin; r < ch.end; ++r) {
                const float* w = v.data() + r * j.cols;
                uint8_t* out = buf.data() + static_cast<size_t>(r) * rb;
                c3_q4g32_search_pack_row(w, cols, out);
                c3_q4g32_dequant_row(out, cols, dq.data());
                double se = 0.0, ss = 0.0;
                for (int c = 0; c < cols; ++c) {
                    const double d = static_cast<double>(dq[static_cast<size_t>(c)]) -
                                     static_cast<double>(w[c]);
                    se += d * d;
                    ss += static_cast<double>(w[c]) * static_cast<double>(w[c]);
                }
                row_err[static_cast<size_t>(r)] = se;
                row_src[static_cast<size_t>(r)] = ss;
            }
        });
    }
    for (std::thread& t : pool) t.join();
    if (!write_all(f, buf.data(), buf.size(), j.name, err)) return false;
    double sq_err = 0.0, sq_src = 0.0;  // row order: part of the definition, same for every N
    for (uint64_t r = 0; r < nrows; ++r) {
        sq_err += row_err[static_cast<size_t>(r)];
        sq_src += row_src[static_cast<size_t>(r)];
    }
    record_expert_rms(j.name, sq_err, sq_src, j.data_bytes);
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    Options opt;
    bool have_input = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") return usage(0);
        if (arg == "--out") {
            if (i + 1 >= argc) return usage(2);
            opt.out = argv[++i];
        } else if (arg == "--keep-bf16-trunk") {
            opt.keep_bf16_trunk = true;
        } else if (arg == "--q8-trunk") {
            opt.q8_trunk = true;
        } else if (arg == "--q8-trunk-no-embed") {
            opt.q8_trunk_no_embed = true;
        } else if (arg == "--q4-search") {
            opt.q4_search = true;
        } else if (arg == "--threads") {
            if (i + 1 >= argc) return usage(2);
            const std::string v = argv[++i];
            int n = 0;
            bool digits = !v.empty() && v.size() <= 3;  // 3 digits cannot pass the cap below
            for (const char c : v) {
                if (std::isdigit(static_cast<unsigned char>(c)) == 0) digits = false;
                n = n * 10 + (c - '0');
            }
            if (!digits || n < 1 || n > 256) {
                std::fprintf(stderr, "c3_quantize: --threads is 1 to 256, not '%s'\n", v.c_str());
                return usage(2);
            }
            opt.threads = n;
        } else if (arg == "--expert-dtype") {
            if (i + 1 >= argc) return usage(2);
            opt.expert_dtype = argv[++i];
            if (opt.expert_dtype == "q4g32")
                opt.expert_code = kC3Q4DtypeQ4G32;
            else if (opt.expert_dtype == "q3g64a")
                opt.expert_code = kC3Q4DtypeQ3G64A;
            else if (opt.expert_dtype == "q2g64a")
                opt.expert_code = kC3Q4DtypeQ2G64A;
            else {
                std::fprintf(stderr,
                             "c3_quantize: --expert-dtype is q4g32, q3g64a or q2g64a, not '%s'\n",
                             opt.expert_dtype.c_str());
                return usage(2);
            }
        } else if (arg == "--align-experts") {
            if (i + 1 >= argc) return usage(2);
            const std::string v = argv[++i];
            uint64_t n = 0;
            bool digits = !v.empty() && v.size() <= 10;  // 10 digits cannot overflow the uint64
            for (const char c : v) {
                if (std::isdigit(static_cast<unsigned char>(c)) == 0) digits = false;
                n = n * 10u + static_cast<uint64_t>(static_cast<unsigned char>(c) - '0');
            }
            if (!digits || !c3_q4g32_expert_align_ok(n)) {
                std::fprintf(stderr,
                             "c3_quantize: --align-experts is 0 or a power of two from 16 to "
                             "1073741824 (bytes), not '%s'\n",
                             v.c_str());
                return usage(2);
            }
            opt.align_experts = n;
        } else if (arg == "--dry-run") {
            opt.dry_run = true;
        } else if (!arg.empty() && arg[0] == '-') {
            std::fprintf(stderr, "c3_quantize: unknown option '%s'\n", arg.c_str());
            return usage(2);
        } else if (!have_input) {
            opt.input = arg;
            have_input = true;
        } else {
            std::fprintf(stderr, "c3_quantize: a second input ('%s') makes no sense\n",
                         arg.c_str());
            return usage(2);
        }
    }
    if (!have_input) return usage(2);
    if (opt.q8_trunk && opt.keep_bf16_trunk)
        return fail("--q8-trunk and --keep-bf16-trunk are mutually exclusive (they pick two "
                    "different dtypes for the same tensors)");
    if (opt.q8_trunk_no_embed && !opt.q8_trunk)
        return fail("--q8-trunk-no-embed only means something with --q8-trunk");
    if (opt.threads != 0 && !opt.q4_search)
        return fail("--threads only means something with --q4-search (the default pack path is "
                    "single-threaded)");

    std::string err;
    std::error_code ec;
    C3ShardedSafetensors sharded;
    C3SafetensorsShard single;
    Source src;
    const bool sharded_mode = std::filesystem::is_directory(opt.input, ec);
    if (sharded_mode) {
        if (!C3ShardedSafetensors::open(opt.input, "model.safetensors.index.json", sharded, err))
            return fail(err);
        src.sharded = &sharded;
    } else if (std::filesystem::is_regular_file(opt.input, ec)) {
        if (!single.parse_file(opt.input, err)) return fail(opt.input + ": " + err);
        src.single = &single;
    } else {
        return fail("'" + opt.input +
                    "' is neither a model directory with a model.safetensors.index.json nor a "
                    ".safetensors file");
    }

    // every tensor name, in natural order
    std::vector<std::string> names;
    if (sharded_mode) {
        for (const auto& kv : sharded.index().weight_map()) names.push_back(kv.first);
    } else {
        for (const auto& t : single.tensors()) names.push_back(t.name);
    }
    if (names.empty()) return fail("no tensors in '" + opt.input + "'");
    std::sort(names.begin(), names.end(), natural_less);

    // classify everything, validate shapes and dtypes, size the data section
    std::vector<Job> jobs;
    jobs.reserve(names.size());
    for (const std::string& name : names) {
        const C3TensorInfo* t = nullptr;
        if (!src.info(name, t, err)) return fail(err);
        const bool is_2d = t->shape.size() == 2;
        const uint64_t cols = is_2d ? t->shape[1] : 0;
        const Role role = classify(name, is_2d, cols);

        // a routed-expert name on a non-2-D tensor is a checkpoint problem, not a downgrade
        if (!is_2d && has(name, ".experts.") && !has(name, ".shared_experts.") &&
            (name.ends_with(".up_proj.weight") || name.ends_with(".down_proj.weight"))) {
            std::fprintf(stderr,
                         "c3_quantize: error: '%s' looks like a routed-expert projection but "
                         "has %d dims\n",
                         name.c_str(), static_cast<int>(t->shape.size()));
            return 1;
        }

        Job j;
        j.name = name;
        j.numel = t->numel;
        if (t->dtype != loader::C3SfDType::BF16 && t->dtype != loader::C3SfDType::F32)
            return fail("tensor '" + name + "' is " + t->dtype_name +
                        "; this tool reads BF16 and F32 checkpoints");
        if (role == Role::kExactFp32) {
            j.dtype = kC3Q4DtypeFP32;
            j.rows = t->numel;  // exact entries are flat: rows = the element count, cols = 1
            j.cols = 1;
            j.data_bytes = t->numel * 4ull;
        } else {
            if (!is_2d)
                return fail("'" + name + "' quantizes but has " +
                            std::to_string(t->shape.size()) + " dims (want 2)");
            j.rows = t->shape[0];
            j.cols = t->shape[1];
            j.expert = role == Role::kExpertQ4;
            if (role == Role::kExpertQ4) j.dtype = opt.expert_code;
            const int eff_cols = static_cast<int>(j.cols);
            const bool cols_ok = j.dtype == kC3Q4DtypeQ3G64A ? c3_q3g64a_cols_ok(eff_cols)
                                 : j.dtype == kC3Q4DtypeQ2G64A ? c3_q2g64a_cols_ok(eff_cols)
                                                               : c3_q4g32_cols_ok(eff_cols);
            if (j.rows == 0 || j.rows > 0xFFFFFFFFull || j.cols > 0xFFFFFFFFull || !cols_ok)
                return fail("tensor '" + name + "' is " + std::to_string(j.rows) + "x" +
                            std::to_string(j.cols) +
                            "; the column count must be positive and a multiple of the group "
                            "size (32, or 64 for the affine expert formats)");
            if (j.dtype == 0) {
                // the non-expert quantized roles (trunk), resolved after the gate
                if (opt.q8_trunk) {
                    if (is_embed_name(name) && opt.q8_trunk_no_embed) {
                        // --q8-trunk-no-embed: the table stays exact so the decision is reversible
                        j.dtype =
                            t->dtype == loader::C3SfDType::BF16 ? kC3Q4DtypeBF16 : kC3Q4DtypeFP32;
                    } else {
                        j.dtype = kC3Q4DtypeQ8G32;
                    }
                } else if (opt.keep_bf16_trunk) {
                    // never lossy: a BF16 source stays BF16, an F32 source stays FP32
                    j.dtype =
                        t->dtype == loader::C3SfDType::BF16 ? kC3Q4DtypeBF16 : kC3Q4DtypeFP32;
                } else {
                    j.dtype = kC3Q4DtypeQ4G32;
                }
            }
            j.data_bytes =
                j.dtype == kC3Q4DtypeBF16
                    ? t->numel * 2ull
                    : (j.dtype == kC3Q4DtypeFP32
                           ? t->numel * 4ull
                           : static_cast<uint64_t>(j.rows) *
                                 (j.dtype == kC3Q4DtypeQ8G32
                                      ? c3_q8g32_row_bytes(static_cast<int>(j.cols))
                                      : j.dtype == kC3Q4DtypeQ3G64A
                                            ? c3_q3g64a_row_bytes(static_cast<int>(j.cols))
                                            : j.dtype == kC3Q4DtypeQ2G64A
                                                  ? c3_q2g64a_row_bytes(static_cast<int>(j.cols))
                                                  : c3_q4g32_row_bytes(static_cast<int>(j.cols))));
        }
        jobs.push_back(std::move(j));
    }

    // --q4-search needs a run that packs Q4G32 (dry run included: it is a shape check)
    if (opt.q4_search) {
        bool have_q4 = false;
        for (const Job& j : jobs) have_q4 = have_q4 || j.dtype == kC3Q4DtypeQ4G32;
        if (!have_q4) {
            std::fprintf(stderr,
                         "c3_quantize: --q4-search packs no Q4G32 tensor in this run: it applies "
                         "to the tensors a run packs as Q4G32 (the routed experts, and the trunk "
                         "when neither --keep-bf16-trunk nor --q8-trunk is given)\n");
            return usage(2);
        }
    }

    // the layout: header, table, then 16-byte-aligned data runs.  --align-experts moves the
    // first tensor of each routed expert (the name up to its '.experts.N') on to a multiple of
    // N; the expert's other matrix follows on the usual 16 bytes, so one expert stays one run.
    // Nothing is padded after the last tensor.  All uint64: the real pack's offsets pass 4 GiB.
    uint64_t off = kC3Q4HeaderBytes + static_cast<uint64_t>(jobs.size()) * kC3Q4EntryBytes;
    uint64_t align_pad = 0;       // the bytes --align-experts adds, over the 16-byte layout
    uint64_t aligned_experts = 0;
    std::string open_expert;
    for (Job& j : jobs) {
        j.data_offset = (off + 15ull) & ~15ull;
        if (opt.align_experts != 0 && j.expert) {
            // classify() gave the role to names ending in .up_proj.weight / .down_proj.weight
            const std::string key =
                j.name.substr(0, j.name.rfind('.', j.name.rfind("_proj.weight")));
            if (key != open_expert) {
                const uint64_t at = c3_q4g32_align_up(j.data_offset, opt.align_experts);
                align_pad += at - j.data_offset;
                j.data_offset = at;
                open_expert = key;
                ++aligned_experts;
            }
        }
        off = j.data_offset + j.data_bytes;
    }

    // the header + entry table
    std::vector<uint8_t> head;
    head.reserve(static_cast<size_t>(kC3Q4HeaderBytes) +
                 jobs.size() * static_cast<size_t>(kC3Q4EntryBytes));
    c3_q4g32_pack_header_append(head, static_cast<uint32_t>(jobs.size()));
    for (const Job& j : jobs) {
        C3Q4PackEntry e;
        e.name = j.name;
        e.rows = static_cast<uint32_t>(j.rows);
        e.cols = static_cast<uint32_t>(j.cols);
        e.data_offset = j.data_offset;
        e.data_bytes = j.data_bytes;
        e.dtype = j.dtype;
        if (!c3_q4g32_pack_entry_append(head, e, err)) return fail(err);
    }

    // the accounting (printed for a dry run too - it sizes the pack without touching a byte)
    const Stats st = stats_of(jobs);
    uint64_t total = head.size();
    for (const Job& j : jobs) total += j.data_bytes;
    std::printf("c3_quantize: %s -> %s%s\n", opt.input.c_str(), opt.out.c_str(),
                opt.dry_run ? " (dry run: nothing written)" : "");
    std::printf("  tensors: %zu total:", jobs.size());
    for (int d = 0; d < 6; ++d)
        std::printf(" %d x %s / %s B", static_cast<int>(st.tensors[static_cast<size_t>(d)]),
                    dtype_name(static_cast<uint8_t>(d)),
                    gib(st.bytes[static_cast<size_t>(d)]).c_str());
    std::printf("\n");
    if (opt.q8_trunk)
        std::printf("  embeddings: %s B in the pack (%s; of the %s B Q8G32 bucket)\n",
                    gib(opt.q8_trunk_no_embed ? st.embed_exact_bytes : st.embed_q8_bytes).c_str(),
                    opt.q8_trunk_no_embed ? "kept BF16" : "quantized",
                    gib(st.bytes[static_cast<size_t>(kC3Q4DtypeQ8G32)]).c_str());
    const double ratio = st.expert_q_bytes != 0
                             ? static_cast<double>(st.expert_bf16_bytes) /
                                   static_cast<double>(st.expert_q_bytes)
                             : 0.0;
    std::printf("  routed experts: %llu matrices, %llu weights: BF16 %s GiB -> %s %s GiB "
                "(%.2fx smaller)\n",
                static_cast<unsigned long long>(st.expert_matrices),
                static_cast<unsigned long long>(st.expert_params),
                gib(st.expert_bf16_bytes).c_str(), dtype_name(opt.expert_code),
                gib(st.expert_q_bytes).c_str(), ratio);
    std::printf("  pack size: %s B (header %d B + table %d B/entry + data)\n", gib(total).c_str(),
                static_cast<int>(kC3Q4HeaderBytes), static_cast<int>(kC3Q4EntryBytes));
    if (opt.align_experts != 0)  // in exact bytes: the size line above does not count padding
        std::printf("  expert alignment: %llu B: %llu routed experts start on a multiple of it, "
                    "%llu B of zero padding added\n",
                    static_cast<unsigned long long>(opt.align_experts),
                    static_cast<unsigned long long>(aligned_experts),
                    static_cast<unsigned long long>(align_pad));

    if (opt.dry_run) return 0;

    int n_threads = opt.threads;
    if (n_threads <= 0) {
        const unsigned hw = std::thread::hardware_concurrency();  // 0 = unknown: one thread
        n_threads = hw > 0 ? static_cast<int>(hw) : 1;
    }

    std::ofstream f(opt.out, std::ios::binary | std::ios::trunc);
    if (!f) return fail("cannot open '" + opt.out + "' for writing");
    if (!write_all(f, head.data(), head.size(), "the pack header + table", err)) {
        f.close();
        std::remove(opt.out.c_str());  // never leave a partial pack behind
        return fail(err);
    }
    size_t done = 0;
    uint64_t pos = head.size();  // the stream position; the table's offsets are 16-aligned
    static const char zeros[4096] = {0};
    for (const Job& j : jobs) {
        // the alignment pad between the table / tensors (up to --align-experts' N, in pieces)
        for (uint64_t pad = j.data_offset > pos ? j.data_offset - pos : 0; pad > 0;) {
            const size_t n = static_cast<size_t>(std::min<uint64_t>(pad, sizeof zeros));
            if (!write_all(f, zeros, n, "the alignment pad", err)) {
                f.close();
                std::remove(opt.out.c_str());
                return fail(err);
            }
            pad -= n;
        }
        if (opt.q4_search && j.dtype == kC3Q4DtypeQ4G32) {
            if (!write_tensor_q4_search(f, j, src, n_threads, err)) {
                f.close();
                std::remove(opt.out.c_str());
                return fail(err);
            }
        } else if (!write_tensor(f, j, src, err)) {
            f.close();
            std::remove(opt.out.c_str());
            return fail(err);
        }
        pos = j.data_offset + j.data_bytes;
        if (++done % 512 == 0)
            std::fprintf(stderr, "c3_quantize: %zu / %zu tensors\n", done, jobs.size());
    }
    f.close();
    if (!f) {
        std::remove(opt.out.c_str());
        return fail("closing '" + opt.out + "' failed (disk full?)");
    }
    std::printf("  written\n");
    if (!g_expert_rms.empty()) {
        std::sort(g_expert_rms.begin(), g_expert_rms.end(),
                  [](const ExpertRms& a, const ExpertRms& b) { return a.rms > b.rms; });
        std::printf("  %s reconstruction (relative RMS, dequantized vs source), worst 10 of %zu:\n",
                    dtype_name(opt.expert_code), g_expert_rms.size());
        for (size_t i = 0; i < g_expert_rms.size() && i < 10; ++i)
            std::printf("    %.3e  %s (%llu B)\n", g_expert_rms[i].rms,
                        g_expert_rms[i].name.c_str(),
                        static_cast<unsigned long long>(g_expert_rms[i].bytes));
        if (!g_layer_ids.empty()) {
            std::printf("  per MoE block (%zu MoE blocks), up_proj vs down_proj:\n",
                        g_layer_ids.size());
            std::printf("    block  up_proj      down_proj\n");
            for (size_t b = 0; b < g_layer_ids.size(); ++b) {
                const auto rms_of = [&b](const std::vector<BlockAcc>& v) {
                    return b < v.size() && v[b].sq_src > 0.0
                               ? std::sqrt(v[b].sq_err / v[b].sq_src)
                               : 0.0;
                };
                std::printf("    %2zu     %.4e   %.4e\n", b, rms_of(g_block_up),
                            rms_of(g_block_down));
            }
        }
    }
    if (!g_q8_rms.empty()) {
        std::sort(g_q8_rms.begin(), g_q8_rms.end(),
                  [](const Q8Rms& a, const Q8Rms& b) { return a.rms > b.rms; });
        std::printf("  Q8G32 reconstruction (relative RMS, dequantized vs source), worst 10 "
                    "of %zu:\n",
                    g_q8_rms.size());
        size_t shown = 0;
        bool embed_shown = false;
        for (const Q8Rms& r : g_q8_rms) {
            if (shown >= 10) continue;
            std::printf("    %.3e  %s (%s B%s)\n", r.rms, r.name.c_str(), gib(r.bytes).c_str(),
                        r.embed ? ", the embedding table" : "");
            if (r.embed) embed_shown = true;
            ++shown;
        }
        if (!embed_shown) {
            for (const Q8Rms& r : g_q8_rms) {
                if (r.embed) {
                    std::printf("    %.3e  %s (%s B, the embedding table - outside the worst "
                                "10)\n",
                                r.rms, r.name.c_str(), gib(r.bytes).c_str());
                    break;
                }
            }
        }
    }
    return 0;
}
