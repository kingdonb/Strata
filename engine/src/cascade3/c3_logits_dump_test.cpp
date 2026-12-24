// engine/src/cascade3/c3_logits_dump_test.cpp - the logits dump writer's test: the format, the
// sha256 and the FP16 conversion, in one binary.  No GPU, no model, no toolkit, no network:
//
//   g++ -O2 -std=c++20 -Wall -Wextra c3_logits_dump_test.cpp -o c3_logits_dump_test && ./c3_logits_dump_test
//
// (the CMakeLists.txt beside this file builds and registers it as c3_logits_dump_test.)
//
// What it runs, everything on the CPU:
//   1. the SHA-256 the dump header's token-file hash uses, against the standard vectors
//      (empty, "abc", the fox, a multi-block input) - the same digests Python's hashlib prints;
//   2. the FP32 -> FP16 conversion (round to nearest even) against a table pinned from numpy's
//      float16 - the tie cases are the ones a wrong rounding rule gets wrong (1 + 2^-11 rounds
//      to 1.0, 2049 to 2048, 2^-25 to 0, 65520 to inf) - and the FP16 -> FP32 decode back;
//   3. the dump writer and reader on the synthetic test model the other ctests use (the e2e's
//      real config, width 2688, the one synthetic width vocab 256, seeded weights): six
//      teacher-forced tokens through the 52-block trunk, the rows written and read back, the
//      header's fields checked, a fresh rerun byte-identical, a truncated file and a bad magic
//      refused, and a row that does not fit FP16 refused by the writer.
//
// The stub mixers and the seeded-weights block are the e2e test's, copied rather than shared -
// the tests are standalone binaries on purpose (c3_e2e_test.cpp's header says why).
#include "c3_config.hpp"
#include "c3_logits_dump.hpp"
#include "runtime/c3_forward.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <string>
#include <vector>

using namespace strata::cascade3;
using namespace strata::cascade3::runtime;
namespace c3dump = strata::cascade3::dump;

namespace {

int g_failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("  %-84s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_failures;
}

// Deterministic pseudo-random values (splitmix64; no <random>, so every platform agrees).
struct SplitMix64 {
    uint64_t s;
    explicit SplitMix64(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    float uniform01() { return static_cast<float>(next() >> 40) * (1.0f / 16777216.0f); }  // [0, 1)
    float symmetric() { return uniform01() * 2.0f - 1.0f; }                                // [-1, 1)
};

// ---- the e2e test's stub mixers (copied; the tests are standalone) --------------

constexpr float kDecay = 0.25f;      // the state's leak between steps
constexpr float kStateScale = 0.5f;  // how much of the state rides on each output element

float spec_gain(int kind, int pool_slot, int d) {
    SplitMix64 rng(0xC3E2A1ull + 1000003ull * static_cast<uint64_t>(kind) + 1009ull * static_cast<uint64_t>(pool_slot) +
                   31ull * static_cast<uint64_t>(d));
    return rng.symmetric() * 0.5f;  // [-0.5, 0.5)
}

float spec_wobble(int kind, int pool_slot, int d) {
    SplitMix64 rng(0xC3E2B2ull + 7607ull * static_cast<uint64_t>(kind) + 103ull * static_cast<uint64_t>(pool_slot) +
                   17ull * static_cast<uint64_t>(d));
    return rng.symmetric();  // [-1, 1)
}

template <typename Base>
struct StateMixer : Base {
    int kind = 0;
    int d_model = 0;
    int pool_size = 0;
    std::vector<float> state;  // [n_seq x pool_size], all zero until a call advances them
    int seq_slot = 0;          // which sequence slot the next calls advance
    std::vector<float> gains;  // one call's per-element gains

    StateMixer(int kind_, int d_model_, int pool_size_, int n_seq)
        : kind(kind_), d_model(d_model_), pool_size(pool_size_),
          state(static_cast<size_t>(n_seq) * pool_size_, 0.0f),
          gains(static_cast<size_t>(d_model_), 0.0f) {}

    void operator()(int slot, const float* in, float* out) override {
        float& s = state[static_cast<size_t>(seq_slot) * static_cast<size_t>(pool_size) + static_cast<size_t>(slot)];
        double dot = 0.0;
        for (int d = 0; d < d_model; ++d) {
            gains[static_cast<size_t>(d)] = spec_gain(kind, slot, d);
            dot += static_cast<double>(in[d]) * static_cast<double>(gains[static_cast<size_t>(d)]);
        }
        const float s_next = kDecay * s + static_cast<float>(dot / std::sqrt(static_cast<double>(d_model)));
        for (int d = 0; d < d_model; ++d)
            out[d] = gains[static_cast<size_t>(d)] * in[d] + kStateScale * s_next * spec_wobble(kind, slot, d);
        s = s_next;
    }
};

struct Mixers {
    StateMixer<MambaFn> mamba;
    StateMixer<AttnFn> attn;
    StateMixer<MoeFn> moe;

    Mixers(int d_model, int n_seq)
        : mamba(0, d_model, 23, n_seq), attn(1, d_model, 6, n_seq), moe(2, d_model, 23, n_seq) {}
};

// One c3_forward_step call: the embedding row of token_in goes in, the logits row comes out.
std::vector<float> step_once(const C3ForwardPlan& fwd_plan, const C3ForwardWeights& w, Mixers& mx,
                             const std::vector<float>& embed, int token_in, int seq_slot) {
    mx.mamba.seq_slot = mx.attn.seq_slot = mx.moe.seq_slot = seq_slot;
    std::vector<float> logits(static_cast<size_t>(fwd_plan.vocab_size), 0.0f);
    const float* x_in = embed.data() + static_cast<size_t>(token_in) * static_cast<size_t>(fwd_plan.d_model);
    c3_forward_step(fwd_plan, w, C3Mixers{&mx.mamba, &mx.attn, &mx.moe}, x_in, logits.data());
    return logits;
}

// The dump file's raw bytes (the byte-identical rerun check and the truncation both want them).
std::vector<uint8_t> read_all(const std::string& path) {
    std::ifstream in(path, std::ios::in | std::ios::binary);
    return std::vector<uint8_t>(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

std::string temp_dir() {
    // a fresh temp dir, deleted when main returns (the parallel_read test's shape)
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path base = fs::temp_directory_path(ec);
    const fs::path dir = base / "c3_logits_dump_test_tmp";
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);
    return dir.string();
}

}  // namespace

int main() {
    std::printf("c3_logits_dump_test: the logits dump's format, sha256 and FP16 conversion\n");

    // ---- 1. the SHA-256 vectors (the same digests hashlib prints) ----
    {
        const struct {
            const char* data;
            size_t n;
            const char* hex;
        } cases[] = {
            {"", 0, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"},
            {"abc", 3, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"},
            {"The quick brown fox jumps over the lazy dog", 43,
             "d7a8fbb307d7809469ca9abcb0082e4f8d5651e46d3cdb762d02d0bf37c9e592"},
        };
        for (const auto& c : cases) {
            uint8_t sha[32];
            c3dump::c3_sha256(reinterpret_cast<const uint8_t*>(c.data), c.n, sha);
            check(c3dump::c3_sha256_hex(sha) == c.hex,
                  std::string("sha256(\"") + (c.n == 0 ? "" : c.data) + "\")");
        }
        // a multi-block input: 200 bytes, past the 64-byte block boundary twice over
        std::vector<uint8_t> many(200, static_cast<uint8_t>('a'));
        uint8_t sha[32];
        c3dump::c3_sha256(many.data(), many.size(), sha);
        check(c3dump::c3_sha256_hex(sha) == "c2a908d98f5df987ade41b5fce213067efbcc21ef2240212a41e54b5e7c28ae5",
              "sha256(200 x 'a') matches hashlib");
        // the incremental form hashes the same bytes the same way
        {
            c3dump::Sha256 s;
            s.update(many.data(), 60);
            s.update(many.data() + 60, 100);
            s.update(many.data() + 160, 40);
            s.finish(sha);
            check(c3dump::c3_sha256_hex(sha) == "c2a908d98f5df987ade41b5fce213067efbcc21ef2240212a41e54b5e7c28ae5",
                  "sha256's incremental updates agree with the one-shot form");
        }
    }

    // ---- 2. the FP16 conversion, against numpy's float16 (RNE) ----
    {
        static const struct {
            float v;
            uint16_t h;
        } enc[] = {
            {0.0f, 0x0000u},        {-0.0f, 0x8000u},     {1.0f, 0x3c00u},
            {-1.0f, 0xbc00u},       {0.5f, 0x3800u},      {2.0f, 0x4000u},
            {65504.0f, 0x7bffu},    {65520.0f, 0x7c00u},  {65519.0f, 0x7bffu},
            {65521.0f, 0x7c00u},    {1e9f, 0x7c00u},      {6.103515625e-05f, 0x0400u},
            {6.0974e-05f, 0x03ffu}, {5.960464477539063e-08f, 0x0001u},
            {2.9802322387695312e-08f, 0x0000u},           {3e-08f, 0x0001u},
            {2.9e-08f, 0x0000u},    {1e-10f, 0x0000u},    {1.00048828125f, 0x3c00u},
            {1.00146484375f, 0x3c02u},                    {2049.0f, 0x6800u},
            {-123.456f, 0xd7b7u},   {0.1f, 0x2e66u},      {7.9f, 0x47e6u},
            {-6.1e-05f, 0x83ffu},   {3.0517578125e-05f, 0x0200u},
        };
        bool ok = true;
        for (const auto& c : enc)
            if (c3dump::c3_f32_to_fp16_rne(c.v) != c.h) ok = false;
        check(ok, "the FP32 -> FP16 RNE table matches numpy's float16 (ties included)");
        // inf and NaN: inf keeps its sign, NaN goes to the quiet half NaN
        {
            const float inf = std::numeric_limits<float>::infinity();
            const float nan = std::numeric_limits<float>::quiet_NaN();
            check(c3dump::c3_f32_to_fp16_rne(inf) == 0x7c00u &&
                      c3dump::c3_f32_to_fp16_rne(-inf) == 0xfc00u &&
                      c3dump::c3_f32_to_fp16_rne(nan) == 0x7e00u,
                  "inf stays inf (both signs), NaN maps to the quiet half NaN");
        }
        // the decode back: exact on the normals and the subnormals, infs stay infs
        static const struct {
            uint16_t h;
            float v;
        } dec[] = {
            {0x0000u, 0.0f},   {0x8000u, -0.0f},  {0x0001u, 5.960464477539063e-08f},
            {0x0400u, 6.103515625e-05f},          {0x7bffu, 65504.0f},
            {0x3555u, 0.333251953125f},           {0x8001u, -5.960464477539063e-08f},
            {0x03ffu, 6.097555160522461e-05f},    {0x3c00u, 1.0f},
            {0x7c00u, std::numeric_limits<float>::infinity()},
        };
        bool ok2 = true;
        for (const auto& c : dec) {
            const float got = c3dump::c3_fp16_to_f32(c.h);
            if (std::memcmp(&got, &c.v, sizeof(float)) != 0) ok2 = false;
        }
        check(ok2, "the FP16 -> FP32 decode round-trips the table's values bitwise");
    }

    // ---- 3. the dump writer and reader on the e2e's synthetic model ----
    const std::string dir = temp_dir();
    const std::string path_a = dir + "/dump-a.c3logits";
    const std::string path_b = dir + "/dump-b.c3logits";
    C3Config cfg;
    {
        std::string err;
        if (!make_default_c3_config(cfg, err)) {
            check(false, "the default config builds: " + err);
            return 1;
        }
    }
    C3ForwardPlan fwd_plan = c3_forward_plan_from_config(cfg);
    fwd_plan.vocab_size = 256;  // the one synthetic width: the real untied head is 131072 x 2688

    // Weights and the embedding table, seeded exactly as the e2e test seeds them.
    SplitMix64 rng(0xC3E5E2ull);
    std::vector<float> block_norms(static_cast<size_t>(52) * 2688);
    std::vector<float> final_norm(2688);
    std::vector<float> lm_head(static_cast<size_t>(256) * 2688);
    std::vector<float> embed(static_cast<size_t>(256) * 2688);
    for (float& v : block_norms) v = 1.0f + 0.2f * rng.symmetric();
    for (float& v : final_norm) v = 1.0f + 0.2f * rng.symmetric();
    for (float& v : lm_head) v = 0.5f * rng.symmetric();
    for (float& v : embed) v = rng.symmetric();
    const C3ForwardWeights w{block_norms.data(), final_norm.data(), lm_head.data()};

    // The token file: six teacher-forced ids, and its sha256 the header carries.
    const int tokens[] = {7, 200, 3, 41, 255, 128};
    const std::vector<uint8_t> token_bytes = {0x00, 0x01, 0x02, 0x03, 0x04, 0x05,
                                              0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b};
    uint8_t token_sha[32];
    c3dump::c3_sha256(token_bytes.data(), token_bytes.size(), token_sha);

    const auto write_dump = [&](const std::string& path, std::vector<std::vector<float>>& rows_out) {
        Mixers mx(2688, 1);
        rows_out.clear();
        c3dump::Writer writer;
        std::string err;
        if (!writer.begin(path, 256, 6, token_sha, "cpu", "test", "source=synthetic", err)) {
            check(false, "the dump writer opens: " + err);
            return false;
        }
        for (const int token : tokens) {
            std::vector<float> row = step_once(fwd_plan, w, mx, embed, token, 0);
            rows_out.push_back(row);
            if (!writer.write_row(row.data(), err)) {
                check(false, "the dump writer's row: " + err);
                return false;
            }
        }
        if (!writer.finish(err)) {
            check(false, "the dump writer closes: " + err);
            return false;
        }
        return true;
    };

    std::vector<std::vector<float>> rows_a;
    if (write_dump(path_a, rows_a)) {
        check(read_all(path_a).size() == 256 + 6ull * 512,
              "the dump file is the header plus 6 rows of 512 bytes");
    }

    // The header's fields, read back through the reader.
    {
        c3dump::Reader reader;
        std::string err;
        if (reader.open(path_a, err)) {
            const c3dump::Header& h = reader.header;
            check(h.vocab == 256 && h.rows == 6 && h.dtype == c3dump::kDtypeFp16Le &&
                      h.row_bytes == 512 && h.header_bytes == c3dump::kHeaderBytes,
                  "the header's vocab, rows, dtype and row bytes read back");
            check(h.backend == "cpu" && h.engine == "test" && h.source == "source=synthetic",
                  "the header's backend, engine and provenance read back");
            check(std::memcmp(h.token_sha, token_sha, 32) == 0,
                  "the header's token-file sha256 is the bytes' digest");
        } else {
            check(false, "the dump reader opens: " + err);
        }

        // The rows decode back to the live logits, within half an FP16 ulp.
        bool ok = true;
        double worst = 0.0;
        for (size_t r = 0; r < rows_a.size(); ++r) {
            std::vector<float> back;
            if (!reader.read_row(r, back, err)) {
                ok = false;
                break;
            }
            for (size_t i = 0; i < back.size(); ++i) {
                const double orig = rows_a[r][i];
                const double diff = std::fabs(back[i] - orig);
                const double bound = 4.8828125e-4 * std::max(std::fabs(orig), 6.103515625e-05) + 1e-9;
                if (diff > bound) ok = false;
                if (diff > worst) worst = diff;
            }
        }
        check(ok, "every dumped row decodes back to its logits within half an FP16 ulp");
        std::printf("      worst |decoded - live| %.3g over %zu rows x 256\n", worst,
                    rows_a.size());
        std::vector<float> over;
        check(!reader.read_row(rows_a.size(), over, err), "a row past the dump's count is refused");
    }

    // The byte-identical rerun: a fresh mixer set, the same tokens, the same file bytes.
    {
        std::vector<std::vector<float>> rows_b;
        if (write_dump(path_b, rows_b)) {
            bool same = rows_b.size() == rows_a.size();
            for (size_t r = 0; same && r < rows_a.size(); ++r)
                same = rows_b[r].size() == rows_a[r].size() &&
                       std::memcmp(rows_b[r].data(), rows_a[r].data(),
                                   rows_a[r].size() * sizeof(float)) == 0;
            check(same, "a fresh rerun's rows are bitwise the first run's");
            check(read_all(path_a) == read_all(path_b),
                  "the two dump files are byte-identical (the determinism the comparison needs)");
        }
    }

    // The format's gates: a truncated file and a bad magic are refused with a reason.
    {
        const std::vector<uint8_t> raw = read_all(path_a);
        const std::string cut_path = dir + "/dump-cut.c3logits";
        {
            std::ofstream out(cut_path, std::ios::out | std::ios::binary);
            out.write(reinterpret_cast<const char*>(raw.data()),
                      static_cast<std::streamsize>(256 + 2 * 512));  // the header plus 2 of 6 rows
        }
        c3dump::Reader reader;
        std::string err;
        check(!reader.open(cut_path, err) && err.find("truncated") != std::string::npos,
              "a truncated dump is refused with the truncated reason: " + err);
        const std::string bad_path = dir + "/dump-bad.c3logits";
        {
            std::vector<uint8_t> bad = raw;
            bad[0] = 'X';
            std::ofstream out(bad_path, std::ios::out | std::ios::binary);
            out.write(reinterpret_cast<const char*>(bad.data()),
                      static_cast<std::streamsize>(bad.size()));
        }
        check(!reader.open(bad_path, err) && err.find("C3LD") != std::string::npos,
              "a file with a bad magic is refused: " + err);

        // A row count that overflows rows * row_bytes is refused too.  Both files below used to
        // open: the product wrapped in 64 bits and came out as exactly the bytes on disk (the
        // sanitizer build reported the signed overflow in Reader::open).
        const auto write_file = [](const std::string& path, const std::vector<uint8_t>& bytes) {
            std::ofstream out(path, std::ios::out | std::ios::binary);
            out.write(reinterpret_cast<const char*>(bytes.data()),
                      static_cast<std::streamsize>(bytes.size()));
        };
        const std::string flip_path = dir + "/dump-rowflip.c3logits";
        {
            std::vector<uint8_t> flip = raw;  // the whole valid dump, one bit of the row count set
            flip[16 + 7] |= 0x08u;            // rows 6 -> 6 + 2^59; (6 + 2^59) * 512 wraps to 6 * 512
            write_file(flip_path, flip);
        }
        check(!reader.open(flip_path, err) && err.find("overflow") != std::string::npos,
              "a row count with one high bit flipped is refused: " + err);
        const std::string wrap_path = dir + "/dump-rowwrap.c3logits";
        {
            std::vector<uint8_t> wrap(raw.begin(), raw.begin() + 256);  // a header and no rows
            c3dump::store_u32(wrap.data() + 8, 0xffffffffu);            // vocab
            c3dump::store_u64(wrap.data() + 16, 0x8000000000000000ull);  // rows: 2^63
            c3dump::store_u64(wrap.data() + 24, 0x1fffffffeull);        // row bytes = vocab x 2
            write_file(wrap_path, wrap);
        }
        check(!reader.open(wrap_path, err) && err.find("overflow") != std::string::npos,
              "2^63 rows of 8 GiB in a header-only file are refused: " + err);
    }

    // The writer's guard: a row that does not fit FP16 is refused, with the element named.
    {
        const std::string bad_row = dir + "/dump-badrow.c3logits";
        c3dump::Writer writer;
        std::string err;
        if (writer.begin(bad_row, 256, 2, token_sha, "cpu", "test", "s", err)) {
            std::vector<float> row(static_cast<size_t>(256), 0.0f);
            check(writer.write_row(row.data(), err), "a quiet row writes");
            row[7] = 1e30f;  // past FP16's 65504, so the encoded half is inf
            check(!writer.write_row(row.data(), err) && err.find("does not fit FP16") != std::string::npos,
                  "a row with a value past FP16's range is refused: " + err);
            row[7] = 0.0f;
            row[8] = std::numeric_limits<float>::quiet_NaN();  // NaN
            check(!writer.write_row(row.data(), err) && err.find("does not fit FP16") != std::string::npos,
                  "a row with a NaN is refused: " + err);
        } else {
            check(false, "the guard's writer opens: " + err);
        }
    }

    if (g_failures == 0) std::printf("all c3_logits_dump_test checks passed\n");
    return g_failures == 0 ? 0 : 1;
}
