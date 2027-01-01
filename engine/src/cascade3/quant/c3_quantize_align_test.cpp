// engine/src/cascade3/quant/c3_quantize_align_test.cpp - c3_quantize --align-experts end to
// end, on a small synthetic checkpoint.  No GPU, no model, no downloads.
//
//   c3_quantize_align_test <c3_quantize> [<strata-cascade3>]
//
// It writes one BF16 safetensors shard to a temp directory (two MoE blocks of three routed
// experts, every bit from integer math, so the same bytes on every host) and runs the real tool
// over it.  Checked, for three ways to build the pack: the no-flag file is the one the
// quantizer from before the flag wrote (a pinned SHA-256), and --align-experts 0 writes it too;
// with 16384 the header records it, every routed expert opens on a multiple of it, every other
// tensor keeps the 16-byte layout, the padding is zero bytes and none follows the last tensor;
// both packs load, hold the same tensor bytes and give bit-identical CPU-reference logits.
// Then the helpers, the flag's refusals, and the engine binary's own reader.
#include "c3_qg64a.hpp"

#include "../c3_logits_dump.hpp"  // c3_sha256, for the pinned default-layout digests
#include "../loader/c3_safetensors.hpp"
#include "../moe/c3_moe_ref.hpp"
#include "../runtime/c3_forward.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace {

using namespace strata::cascade3;
using namespace strata::cascade3::quant;

int g_checks = 0, g_fails = 0;
std::string g_tool;  // the c3_quantize binary under test
std::string g_dir;   // the temp directory: the shard, the packs, the tool's logs

void check(bool cond, const std::string& msg) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
        ++g_fails;
    }
}

bool has(const std::string& s, const std::string& w) { return s.find(w) != std::string::npos; }

// The synthetic model.  Every width is a multiple of 64, so the affine expert formats apply.
constexpr int kHidden = 64, kMoeMid = 128, kSharedMid = 64, kVocab = 32;
constexpr int kExperts = 3, kTopK = 2, kBlocks = 2;
constexpr uint64_t kAlign = 16384;  // one Apple Silicon page

// MoE block b is layer b + 1.  Layer 0 stands for a Mamba block: one 36-byte tensor, so the
// tensor before the first expert ends off the 16-byte grid and the format's own pad is in play.
std::string block(int b) { return "backbone.layers." + std::to_string(b + 1); }
std::string expert(int b, int e) { return block(b) + ".mixer.experts." + std::to_string(e); }

// The shard: the 8-byte header length, the JSON header, the data.  Every weight is a finite
// BF16 pattern built from integers: a random sign and mantissa, an exponent of 2^-6 .. 2^-3.
std::string shard_bytes() {
    struct Tensor {
        std::string name;
        int rows, cols;  // cols 0: a 1-D tensor of `rows` elements
    };
    std::vector<Tensor> ts = {{"backbone.embeddings.weight", kVocab, kHidden},
                              {"backbone.layers.0.mixer.dt_bias", 9, 0},
                              {"backbone.norm_f.weight", kHidden, 0},
                              {"lm_head.weight", kVocab, kHidden}};
    for (int b = 0; b < kBlocks; ++b) {
        ts.push_back({block(b) + ".norm.weight", kHidden, 0});
        ts.push_back({block(b) + ".mixer.gate.weight", kExperts, kHidden});
        ts.push_back({block(b) + ".mixer.shared_experts.up_proj.weight", kSharedMid, kHidden});
        ts.push_back({block(b) + ".mixer.shared_experts.down_proj.weight", kHidden, kSharedMid});
        for (int e = 0; e < kExperts; ++e) {
            ts.push_back({expert(b, e) + ".up_proj.weight", kMoeMid, kHidden});
            ts.push_back({expert(b, e) + ".down_proj.weight", kHidden, kMoeMid});
        }
    }
    std::string header = "{", data;
    uint64_t s = 0xC3A116ull;  // splitmix64
    for (const Tensor& t : ts) {
        const size_t begin = data.size();
        for (int i = 0; i < t.rows * (t.cols == 0 ? 1 : t.cols); ++i) {
            uint64_t z = (s += 0x9E3779B97F4A7C15ull);
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
            z ^= z >> 31;
            const uint64_t bits =
                ((z & 1u) << 15) | ((121u + ((z >> 1) & 3u)) << 7) | ((z >> 3) & 0x7Fu);
            data += static_cast<char>(bits & 0xFFu);
            data += static_cast<char>(bits >> 8);
        }
        header += std::string(header.size() > 1 ? "," : "") + "\"" + t.name +
                  "\":{\"dtype\":\"BF16\",\"shape\":[" + std::to_string(t.rows) +
                  (t.cols == 0 ? "" : "," + std::to_string(t.cols)) + "],\"data_offsets\":[" +
                  std::to_string(begin) + "," + std::to_string(data.size()) + "]}";
    }
    header += "}";
    std::string out;
    for (int k = 0; k < 8; ++k) out += static_cast<char>((header.size() >> (8 * k)) & 0xFFu);
    return out + header + data;
}

std::string read_all(const std::string& path) {
    std::ifstream in(path, std::ios::in | std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

// Runs the tool over the shard; what it prints goes to <out>.log.  True on exit 0.
bool quantize(const std::string& out, const std::string& flags) {
    const std::string cmd = "\"" + g_tool + "\" \"" + g_dir + "/model.safetensors\" --out \"" +
                            out + "\" " + flags + " > \"" + out + ".log\" 2>&1";
    return std::system(cmd.c_str()) == 0;
}

struct Pack {
    std::string file;  // the whole file
    C3Q4PackHeader h;
    std::vector<C3Q4PackEntry> entries;
    uint64_t table_end = 0;

    const uint8_t* at(uint64_t off) const {
        return reinterpret_cast<const uint8_t*>(file.data()) + off;
    }
    const C3Q4PackEntry* find(const std::string& name) const {
        for (const C3Q4PackEntry& e : entries)
            if (e.name == name) return &e;
        return nullptr;
    }
};

// The reader's steps in the order PackSource::open runs them (../c3_main.cpp): the strict
// header parse, the table inside the file, every entry through the strict affine-aware parse,
// each data range inside the file, no name twice.
bool load_pack(const std::string& path, Pack& p, std::string& err) {
    p.file = read_all(path);
    if (!c3_q4g32_pack_header_parse(p.at(0), p.file.size(), p.h, err)) return false;
    p.table_end = kC3Q4HeaderBytes + static_cast<uint64_t>(p.h.n_tensors) * kC3Q4EntryBytes;
    if (p.table_end > p.file.size()) {
        err = "the table does not fit in the file";
        return false;
    }
    for (uint32_t i = 0; i < p.h.n_tensors; ++i) {
        C3Q4PackEntry e;
        if (!c3_q4g32_pack_entry_parse_expert(p.at(0), p.table_end, i, e, err)) return false;
        if (e.data_offset > p.file.size() || e.data_bytes > p.file.size() - e.data_offset ||
            p.find(e.name) != nullptr) {
            err = "'" + e.name + "' does not fit in the file, or appears twice";
            return false;
        }
        p.entries.push_back(std::move(e));
    }
    return true;
}

// A tensor the way the CPU pack road hands it to the references (PackSource::f32_vec_entry):
// FP32 as stored, BF16 widened, the quantized formats dequantized row by row.  Empty when the
// name is missing or the element count is not `numel`.
std::vector<float> f32_of(const Pack& p, const std::string& name, size_t numel) {
    const C3Q4PackEntry* e = p.find(name);
    if (e == nullptr || static_cast<size_t>(e->rows) * e->cols != numel) return {};
    const uint8_t* d = p.at(e->data_offset);
    std::vector<float> out(numel);
    if (e->dtype == kC3Q4DtypeFP32) {
        std::memcpy(out.data(), d, e->data_bytes);
    } else if (e->dtype == kC3Q4DtypeBF16) {
        for (size_t i = 0; i < numel; ++i) out[i] = loader::c3_sf_le_bf16_to_f32(d + 2 * i);
    } else {
        const auto dequant =
            e->dtype == kC3Q4DtypeQ3G64A ? c3_q3g64a_dequant_row : c3_q4g32_dequant_row;
        const size_t row_b = e->data_bytes / e->rows;
        for (size_t r = 0; r < e->rows; ++r)
            dequant(d + r * row_b, static_cast<int>(e->cols), out.data() + r * e->cols);
    }
    return out;
}

// The CPU references over one pack, wired the way runtime/c3_forward.hpp states the trunk:
// every token id's embedding row through each block (pre-norm, MoE block, residual add), then
// the final norm and the lm_head.  Empty when a tensor is missing or has the wrong size.
std::vector<float> logits_of(const Pack& p) {
    const size_t hid = kHidden, mid = kMoeMid, smid = kSharedMid, vocab = kVocab;
    bool sized = true;
    const auto take = [&](const std::string& name, size_t numel) {
        std::vector<float> v = f32_of(p, name, numel);
        sized = sized && !v.empty();
        return v;
    };
    struct Block {
        std::vector<float> norm, gate, shared_up, shared_down, up, down;
    };
    std::vector<Block> blocks(kBlocks);
    for (int b = 0; b < kBlocks; ++b) {
        Block& k = blocks[static_cast<size_t>(b)];
        k.norm = take(block(b) + ".norm.weight", hid);
        k.gate = take(block(b) + ".mixer.gate.weight", kExperts * hid);
        k.shared_up = take(block(b) + ".mixer.shared_experts.up_proj.weight", smid * hid);
        k.shared_down = take(block(b) + ".mixer.shared_experts.down_proj.weight", hid * smid);
        for (int e = 0; e < kExperts; ++e) {  // stacked the way C3MoeWeights wants the experts
            const std::vector<float> u = take(expert(b, e) + ".up_proj.weight", mid * hid);
            const std::vector<float> d = take(expert(b, e) + ".down_proj.weight", hid * mid);
            k.up.insert(k.up.end(), u.begin(), u.end());
            k.down.insert(k.down.end(), d.begin(), d.end());
        }
    }
    const std::vector<float> embed = take("backbone.embeddings.weight", vocab * hid);
    const std::vector<float> norm_f = take("backbone.norm_f.weight", hid);
    const std::vector<float> lm_head = take("lm_head.weight", vocab * hid);
    if (!sized) return {};

    C3MoeDims dims;
    dims.hidden = kHidden;
    dims.n_experts = kExperts;
    dims.top_k = kTopK;
    dims.moe_intermediate = kMoeMid;
    dims.shared_intermediate = kSharedMid;
    std::vector<float> logits(vocab * vocab), x(hid), xn(hid), out(hid);
    std::vector<float> scratch(c3_moe_scratch_floats(dims));
    for (size_t t = 0; t < vocab; ++t) {
        std::memcpy(x.data(), embed.data() + t * hid, hid * sizeof(float));
        for (const Block& k : blocks) {
            runtime::c3_rmsnorm(x.data(), k.norm.data(), kHidden, 1e-5f, xn.data());
            C3MoeWeights w;
            w.gate = k.gate.data();
            w.routed_up = k.up.data();
            w.routed_down = k.down.data();
            w.shared_up = k.shared_up.data();
            w.shared_down = k.shared_down.data();
            c3_moe_block(dims, w, xn.data(), out.data(), scratch.data());
            for (size_t i = 0; i < hid; ++i) x[i] += out[i];
        }
        runtime::c3_rmsnorm(x.data(), norm_f.data(), kHidden, 1e-5f, xn.data());
        runtime::c3_lm_head(lm_head.data(), xn.data(), kVocab, kHidden, logits.data() + t * vocab);
    }
    return logits;
}

// One way to build the pack: the no-flag file, the aligned file, and the two side by side.
// base_sha256 is the no-flag file's digest as the quantizer from before --align-experts wrote
// it for this shard (this test, run against that binary, prints it); nullptr: not pinned.
void check_flavour(const std::string& tag, const std::string& flags, const char* base_sha256) {
    const std::string plain_path = g_dir + "/" + tag + "-plain.c3q";
    const std::string aligned_path = g_dir + "/" + tag + "-aligned.c3q";
    Pack plain, aligned;
    std::string err;
    if (!quantize(plain_path, flags) || !load_pack(plain_path, plain, err)) {
        check(false, tag + ": the no-flag run succeeds and its pack loads: " + err);
        return;
    }
    uint8_t sha[32];
    dump::c3_sha256(plain.at(0), plain.file.size(), sha);
    const std::string hex = dump::c3_sha256_hex(sha);
    std::printf("c3_quantize_align_test: %s: the no-flag pack is %zu bytes, sha256 %s\n",
                tag.c_str(), plain.file.size(), hex.c_str());
    check(base_sha256 == nullptr || hex == base_sha256,
          tag + ": the no-flag pack is the pack from before the flag, byte for byte");
    check(quantize(aligned_path + ".zero", flags + " --align-experts 0") &&
              read_all(aligned_path + ".zero") == plain.file,
          tag + ": --align-experts 0 writes the no-flag file");

    const size_t want_tensors = 4 + static_cast<size_t>(kBlocks) * (4 + 2 * kExperts);
    if (!quantize(aligned_path, flags + " --align-experts 16384") ||
        !load_pack(aligned_path, aligned, err) || plain.entries.size() != want_tensors ||
        aligned.entries.size() != want_tensors) {
        check(false, tag + ": the 16384 run succeeds, loads, and both hold every tensor: " + err);
        return;
    }
    check(std::memcmp(plain.at(0), aligned.at(0), kC3Q4HeaderBytes) == 0,
          tag + ": the aligned pack's 24 header bytes equal the plain pack's (nothing recorded)");

    // the two tables side by side, in file order
    uint64_t end = aligned.table_end, plain_end = plain.table_end, pad = 0;
    int experts = 0;
    bool pad_zero = true;
    std::string open;  // the routed expert the walk is inside (the name up to '.experts.N')
    for (size_t i = 0; i < want_tensors; ++i) {
        const C3Q4PackEntry& a = aligned.entries[i];
        const C3Q4PackEntry& b = plain.entries[i];
        const std::string name = tag + ": '" + a.name + "' ";
        check(a.name == b.name && a.rows == b.rows && a.cols == b.cols && a.dtype == b.dtype &&
                  a.data_bytes == b.data_bytes &&
                  !std::memcmp(aligned.at(a.data_offset), plain.at(b.data_offset), a.data_bytes),
              name + "is the same tensor, byte for byte, in both packs");
        check(b.data_offset == c3_q4g32_align_up(plain_end, 16),
              name + "keeps the 16-byte layout without the flag");
        const uint64_t at16 = c3_q4g32_align_up(end, 16);
        const std::string key = a.name.substr(0, a.name.rfind('.', a.name.rfind("_proj.weight")));
        if (has(a.name, ".mixer.experts.") && key != open) {
            check(a.data_offset % kAlign == 0 && a.data_offset >= at16 &&
                      a.data_offset - at16 < kAlign,
                  name + "opens its expert on a multiple of 16384, after under 16384 bytes of pad");
            pad += a.data_offset - at16;
            open = key;
            ++experts;
        } else {
            check(a.data_offset == at16, name + "follows on the 16-byte layout");
        }
        for (uint64_t o = end; o < a.data_offset && o < aligned.file.size(); ++o)
            pad_zero = pad_zero && *aligned.at(o) == 0;
        end = a.data_offset + a.data_bytes;
        plain_end = b.data_offset + b.data_bytes;
    }
    check(experts == kBlocks * kExperts, tag + ": every routed expert was aligned once");
    check(pad_zero, tag + ": every padding byte is zero");
    check(end == aligned.file.size() && plain_end == plain.file.size(),
          tag + ": both files end at the last tensor's last byte (nothing is padded after it)");
    const std::string log = read_all(aligned_path + ".log");
    check(aligned.file.size() - plain.file.size() == pad &&
              has(log, ": " + std::to_string(experts) + " routed experts start") &&
              has(log, " " + std::to_string(pad) + " B of zero padding added"),
          tag + ": the file grew by exactly the padding, and the tool printed it");

    const std::vector<float> la = logits_of(plain), lb = logits_of(aligned);
    bool live = false;  // finite and not constant: the references ran on real numbers
    for (const float v : la) live = live || (std::isfinite(v) && v != la[0]);
    check(live && la.size() == lb.size() &&
              std::memcmp(la.data(), lb.data(), la.size() * sizeof(float)) == 0,
          tag + ": the CPU references' logits are bit-identical over the two packs");
}

void check_helpers() {
    const auto ok = c3_q4g32_expert_align_ok;
    check(ok(0) && ok(16) && ok(kAlign) && ok(1ull << 30) && !ok(1) && !ok(8) && !ok(24) &&
              !ok(16383) && !ok(1ull << 31) && !ok(1ull << 40),
          "the alignment is 0 or a power of two from 16 to 1 GiB");
    const uint64_t g5 = 5ull << 30;  // the real pack's expert offsets pass 4 GiB
    check(c3_q4g32_align_up(g5, kAlign) == g5 && c3_q4g32_align_up(g5 + 1, kAlign) == g5 + kAlign &&
              c3_q4g32_align_up((1ull << 44) + 17, 1ull << 30) == (1ull << 44) + (1ull << 30),
          "the round-up keeps the bits above 4 GiB");

    // The flag never touches the header: the 24 bytes the writer appends keep the 8 reserved
    // zero bytes (c3_q4g32_test owns the parser's side; this is the writer's side of it).
    std::vector<uint8_t> head;
    c3_q4g32_pack_header_append(head, 7);
    C3Q4PackHeader h;
    std::string err;
    check(head.size() == kC3Q4HeaderBytes && detail::load_u64_le(head.data() + 16) == 0 &&
              c3_q4g32_pack_header_parse(head.data(), head.size(), h, err) && h.n_tensors == 7,
          "the writer's header keeps its 8 zero reserved bytes and parses strictly");
}

void check_refusals() {
    const std::string out = g_dir + "/refused.c3q";
    for (const char* bad :
         {"3", "24", "8", "1", "2147483648", "16k", "0x4000", "-16384", "99999999999", ""}) {
        const bool refused = !quantize(out, std::string("--align-experts \"") + bad + "\"");
        check(refused && !std::filesystem::exists(out) &&
                  has(read_all(out + ".log"), "--align-experts is 0 or a power of two"),
              std::string("--align-experts '") + bad + "' is refused with the rule, no pack");
    }
    check(!quantize(out, "--align-experts") && !std::filesystem::exists(out),
          "--align-experts without a value is refused");
    check(quantize(out, "--align-experts 16384 --dry-run") && !std::filesystem::exists(out) &&
              has(read_all(out + ".log"), "expert alignment: 16384 B"),
          "--dry-run with the flag sizes the padding and writes nothing");
    check(quantize(out, "--align-experts 1073741824 --dry-run") && !std::filesystem::exists(out) &&
              has(read_all(out + ".log"), ", 6442394160 B of zero padding added"),
          "a 1 GiB dry run lays the experts out past 4 GiB: the sum needs 64-bit offsets");
}

// The --q4-search end to end: the no-flag pack still pins main's digest; the searched pack
// keeps the size, every table entry and offset, and changes only data bytes; its bytes do
// not depend on --threads; the report prints; the usage errors refuse, in the option style.
void check_search() {
    const std::string base_path = g_dir + "/search-base.c3q";
    Pack base;
    std::string err;
    if (!quantize(base_path, "") || !load_pack(base_path, base, err)) {
        check(false, "search: the no-flag run succeeds and its pack loads: " + err);
        return;
    }
    uint8_t sha[32];
    dump::c3_sha256(base.at(0), base.file.size(), sha);
    check(dump::c3_sha256_hex(sha) ==
              "10913014bc525e53e223e02744a723b96a14659575cfa0080cb6fc7192fc3af4",
          "search: the no-flag pack is still main's, byte for byte");

    const std::string sp = g_dir + "/search-on.c3q";  // default threads: the core count
    Pack s;
    if (!quantize(sp, "--q4-search") || !load_pack(sp, s, err)) {
        check(false, "search: the searched run succeeds and its pack loads: " + err);
        return;
    }
    check(s.file.size() == base.file.size(), "search: the searched pack is the same size");
    check(s.entries.size() == base.entries.size(), "search: the same tensor count");
    size_t same = 0, changed = 0;
    for (size_t i = 0; i < base.entries.size(); ++i) {
        const C3Q4PackEntry& a = s.entries[i];
        const C3Q4PackEntry& e = base.entries[i];
        check(a.name == e.name && a.rows == e.rows && a.cols == e.cols && a.dtype == e.dtype &&
                  a.data_offset == e.data_offset && a.data_bytes == e.data_bytes,
              "search: '" + a.name + "' keeps its table entry (offsets included)");
        if (std::memcmp(s.at(a.data_offset), base.at(e.data_offset), a.data_bytes) == 0)
            ++same;
        else
            ++changed;
    }
    check(changed > 0, "search: at least one tensor's data changed (the search is not a no-op)");
    std::printf("c3_quantize_align_test: search: %zu tensors kept their bytes, %zu changed\n",
                same, changed);

    for (const char* n : {"1", "3", "8"}) {
        const std::string p2 = g_dir + "/search-t" + n + ".c3q";
        check(quantize(p2, std::string("--q4-search --threads ") + n) &&
                  read_all(p2) == s.file,
              std::string("search: --threads ") + n + " writes the same bytes as the default");
    }
    check(has(read_all(sp + ".log"), "reconstruction (relative RMS"),
          "search: the searched run prints the reconstruction report");

    const std::vector<float> ls = logits_of(s);
    bool live = false;  // finite and not constant: the references ran on real numbers
    for (const float v : ls) live = live || (std::isfinite(v) && v != ls[0]);
    check(live, "search: the CPU references run over the searched pack (it dequants)");

    const std::string out = g_dir + "/search-refused.c3q";
    std::filesystem::remove(out);
    check(!quantize(out, "--q4-search --expert-dtype q3g64a --keep-bf16-trunk") &&
              !std::filesystem::exists(out) &&
              has(read_all(out + ".log"), "--q4-search packs no Q4G32 tensor"),
          "search: --q4-search with an affine --expert-dtype and a kept trunk is refused, no pack");
    check(quantize(out, "--q4-search --expert-dtype q3g64a --dry-run") &&
              !std::filesystem::exists(out) && has(read_all(out + ".log"), " x Q4G32 /"),
          "search: with an affine --expert-dtype the Q4G32 trunk is still searched (dry run)");
    std::filesystem::remove(out);
    check(!quantize(out, "--threads 3") && !std::filesystem::exists(out) &&
              has(read_all(out + ".log"), "--threads only means something with --q4-search"),
          "search: --threads without --q4-search is refused, no pack");
    std::filesystem::remove(out);
    for (const char* bad : {"0", "257", "x"}) {
        check(!quantize(out, std::string("--q4-search --threads ") + bad) &&
                  !std::filesystem::exists(out) &&
                  has(read_all(out + ".log"), "--threads is 1 to 256"),
              std::string("search: --threads '") + bad + "' is refused with the rule, no pack");
    }
    std::filesystem::remove(out);
    check(quantize(out, "--q4-search --q8-trunk --dry-run") &&
              !std::filesystem::exists(out) &&
              has(read_all(out + ".log"), "routed experts"),
          "search: --q4-search composes with --q8-trunk in a dry run");
    check(quantize(out, "--q4-search --keep-bf16-trunk --dry-run") &&
              !std::filesystem::exists(out),
          "search: --q4-search composes with --keep-bf16-trunk in a dry run");
}

// PackSource (../c3_main.cpp) cannot be linked into a test, and the binary knows only the real
// architecture, so a synthetic pack cannot run in it.  It can be opened by it: the CPU dump
// road parses the header and the whole table (PackSource::open) before it asks for a tensor,
// then stops at the first one whose shape is not the real model's.  So the refusal has to name
// that tensor: a header or a table the reader did not take stops it sooner, with another line.
void check_engine_open(const std::string& engine, const std::string& pack) {
    const std::string tokens = g_dir + "/tokens.txt", log = pack + ".engine.log";
    std::ofstream(tokens) << "1 2 3\n";
    const std::string cmd = "\"" + engine + "\" --logits-dump \"" + pack + ".dump\" --pack \"" +
                            pack + "\" --parity-tokens-file \"" + tokens +
                            "\" --backend cpu --ctx 8 > \"" + log + "\" 2>&1";
    const bool failed = std::system(cmd.c_str()) != 0;
    const std::string said = read_all(log);
    check(failed && has(said, "'backbone.embeddings.weight'") && !has(said, "header") &&
              !has(said, "tensor entry"),
          "the engine's reader takes the header and the table of " + pack);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: c3_quantize_align_test <c3_quantize> [<strata-cascade3>]\n");
        return 2;
    }
    g_tool = argv[1];
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path temp =
        fs::temp_directory_path(ec) /
        ("c3_quantize_align_test_" +
         std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    if (!ec) fs::create_directories(temp, ec);
    if (ec) {
        std::printf("c3_quantize_align_test: cannot create a temp dir: %s\n", ec.message().c_str());
        return 1;
    }
    g_dir = temp.string();
    const std::string shard = shard_bytes();
    std::ofstream(g_dir + "/model.safetensors", std::ios::binary)
        .write(shard.data(), static_cast<std::streamsize>(shard.size()));

    // Q4G32 packing is one divide and one round per weight, the same bits on every IEEE host:
    // two digests are pinned (the second is the public pack's build flags), the affine one not.
    check_flavour("q4g32", "", "10913014bc525e53e223e02744a723b96a14659575cfa0080cb6fc7192fc3af4");
    check_flavour("bf16-trunk", "--keep-bf16-trunk",
                  "d0e8b26cd293187069d213003c6307860037657486dfe7147a838ae5bdcf2216");
    check_flavour("q3g64a", "--keep-bf16-trunk --expert-dtype q3g64a", nullptr);
    check_helpers();
    check_refusals();
    check_search();
    if (argc > 2) {
        check_engine_open(argv[2], g_dir + "/bf16-trunk-plain.c3q");
        check_engine_open(argv[2], g_dir + "/bf16-trunk-aligned.c3q");
    } else {
        std::printf("c3_quantize_align_test: no engine binary, its reader's check is skipped\n");
    }
    fs::remove_all(temp, ec);  // the temp dir goes when the run ends

    std::printf("c3_quantize_align_test: %d checks, %d failures\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
