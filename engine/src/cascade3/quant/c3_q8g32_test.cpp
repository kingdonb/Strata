// engine/src/cascade3/quant/c3_q8g32_test.cpp - standalone CPU unit tests for Cascade-3
// Q8G32 (v2 trunk + lm_head quantization format) and its .c3q container dtype.  No GPU, no
// toolkit, no downloads.
#include "c3_q8g32.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

using namespace strata::cascade3::quant;

int g_checks = 0;
int g_fails = 0;

void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fails;
    }
}

uint64_t next_u64(uint64_t& s) {
    s += 0x9E3779B97F4A7C15ULL;
    uint64_t z = s;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

float rand_normal_approx(uint64_t& s, float sigma) {
    float sum = 0.0f;
    for (int i = 0; i < 6; ++i) {
        sum += static_cast<float>(next_u64(s) & 0xFFFFu) * (1.0f / 65535.0f);
    }
    return (sum - 3.0f) * sigma;
}

double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    if (na == 0.0 || nb == 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

void test_format_constants() {
    check(kC3Q4DtypeQ8G32 == 3, "dtype tag is 3 (distinct from FP32=0, BF16=1, Q4G32=2)");
    check(kC3Q8GroupSize == 32, "group size is 32");
    check(kC3Q8GroupBytes == 34, "group bytes is 34 (2B FP16 scale + 32B int8)");
    check(std::fabs(kC3Q8BitsPerWeight - 8.5f) < 1e-6f, "bits per weight is 8.50");
    check(c3_q8g32_cols_ok(2688), "Cascade-3 d_model 2688 ok");
    check(c3_q8g32_cols_ok(1856), "Cascade-3 moe_inter 1856 ok");
    check(!c3_q8g32_cols_ok(0) && !c3_q8g32_cols_ok(33) && !c3_q8g32_cols_ok(-32),
          "invalid cols rejected");
    check(c3_q8g32_row_bytes(2688) == static_cast<size_t>(2688 / 32) * 34,
          "row_bytes(2688) exact");
    check(c3_q8g32_tensor_bytes(4, 2688) == 4u * c3_q8g32_row_bytes(2688),
          "tensor_bytes(4, 2688) exact");
    check(c3_q4g32_entry_data_bytes(kC3Q4DtypeQ8G32, 4, 32) == 4u * 34,
          "container footprint: 4x32 Q8G32 is 136 bytes");
    check(c3_q4g32_entry_data_bytes(kC3Q4DtypeQ8G32, 4, 33) == 0,
          "container footprint: cols 33 is refused (0)");
}

void test_zero_and_edge_rows() {
    const int cols = 64;
    std::vector<float> zero(cols, 0.0f), dq(cols, 1.0f), x(cols, 1.0f);
    std::vector<uint8_t> packed(c3_q8g32_row_bytes(cols), 0xAA);
    c3_q8g32_pack_row(zero.data(), cols, packed.data());
    c3_q8g32_dequant_row(packed.data(), cols, dq.data());
    bool all_zero = true;
    for (float v : dq) if (v != 0.0f) all_zero = false;
    check(all_zero, "all-zero row round-trips identically to zero");
    check(c3_q8g32_dot_row_fp32(packed.data(), x.data(), cols) == 0.0f,
          "all-zero row dot is zero");

    // Verify reader handles -128 as -128 * scale cleanly.
    std::vector<uint8_t> neg128(c3_q8g32_row_bytes(32), 0);
    const uint16_t one = c3_fp16_pack(1.0f);
    neg128[0] = static_cast<uint8_t>(one & 0xFFu);
    neg128[1] = static_cast<uint8_t>((one >> 8) & 0xFFu);
    neg128[2] = static_cast<uint8_t>(static_cast<int8_t>(-128));
    std::vector<float> dq32(32, 0.0f);
    c3_q8g32_dequant_row(neg128.data(), 32, dq32.data());
    check(dq32[0] == -128.0f, "reader decodes int8 -128 as -128 * scale");
}

void test_roundtrip_and_gemv_parity() {
    uint64_t rng = 0xC30832ULL;
    const int shapes[][2] = {
        {1, 2688},
        {3, 2688},
        {5, 1856},
        {7, 2688},
        {16, 4096},
    };
    for (const auto& sh : shapes) {
        const int rows = sh[0];
        const int cols = sh[1];
        const size_t rb = c3_q8g32_row_bytes(cols);
        std::vector<float> w(static_cast<size_t>(rows) * cols);
        std::vector<float> x(cols);
        std::vector<uint8_t> packed(static_cast<size_t>(rows) * rb);
        std::vector<float> dq(w.size());
        std::vector<float> out_scalar(rows), out_cpu(rows);

        for (float& v : w) v = rand_normal_approx(rng, 0.05f);
        for (float& v : x) v = rand_normal_approx(rng, 1.0f);

        for (int r = 0; r < rows; ++r) {
            c3_q8g32_pack_row(w.data() + static_cast<size_t>(r) * cols, cols,
                              packed.data() + static_cast<size_t>(r) * rb);
            c3_q8g32_dequant_row(packed.data() + static_cast<size_t>(r) * rb, cols,
                                 dq.data() + static_cast<size_t>(r) * cols);
            out_scalar[r] = c3_q8g32_dot_row_fp32(
                packed.data() + static_cast<size_t>(r) * rb, x.data(), cols);
        }

        const double cos = cosine_sim(w, dq);
        check(cos > 0.99995, "Q8G32 round-trip cosine similarity > 0.99995");

        c3_q8g32_gemv_rows_cpu(packed.data(), x.data(), cols, rows, out_cpu.data());
        float max_diff = 0.0f;
        for (int r = 0; r < rows; ++r) {
            const float d = std::fabs(out_cpu[r] - out_scalar[r]);
            if (d > max_diff) max_diff = d;
        }
        check(max_diff < 1e-4f, "gemv_rows_cpu matches scalar canon within 1e-4");
    }
}

void test_size_arithmetic() {
    // Arithmetic, not a measurement: the 118 BF16 trunk + lm_head tensors are 4,388,536,320
    // bytes (plan/c3_memory_plan.hpp's buckets); the same weights at 8.5 bpw are 8.5/16 of it.
    constexpr double kBf16Bytes = 4388536320.0;
    constexpr double kQ8Bytes = kBf16Bytes * (8.5 / 16.0);
    check(kQ8Bytes > 2331409919.0 && kQ8Bytes < 2331409921.0,
          "the 118-tensor trunk at 8.5 bpw is 2,331,409,920 bytes (arithmetic)");
}

// ---- the mixed pack: one table carrying FP32, BF16, Q4G32 and Q8G32 entries ----

struct MixedTensor {
    const char* name;
    uint32_t rows;
    uint32_t cols;
    uint8_t dtype;
    std::vector<uint8_t> data;
};

// Builds the pack bytes: header, table, 16-byte-aligned data.  Returns false (err set) if the
// container refuses an entry.
bool build_mixed_pack(std::vector<MixedTensor>& tensors, std::vector<uint8_t>& pack,
                      std::string& err) {
    pack.clear();
    uint64_t off = kC3Q4HeaderBytes + static_cast<uint64_t>(tensors.size()) * kC3Q4EntryBytes;
    std::vector<C3Q4PackEntry> entries(tensors.size());
    for (size_t i = 0; i < tensors.size(); ++i) {
        C3Q4PackEntry& e = entries[i];
        e.name = tensors[i].name;
        e.rows = tensors[i].rows;
        e.cols = tensors[i].cols;
        e.dtype = tensors[i].dtype;
        e.data_offset = (off + 15ull) & ~15ull;
        e.data_bytes = tensors[i].data.size();
        if (e.data_bytes != c3_q4g32_entry_data_bytes(e.dtype, e.rows, e.cols)) {
            err = "test bug: data_bytes disagrees with the footprint for " + e.name;
            return false;
        }
        off = e.data_offset + e.data_bytes;
    }
    c3_q4g32_pack_header_append(pack, static_cast<uint32_t>(tensors.size()));
    for (const C3Q4PackEntry& e : entries) {
        if (!c3_q4g32_pack_entry_append(pack, e, err)) return false;
    }
    uint64_t pos = pack.size();
    for (size_t i = 0; i < tensors.size(); ++i) {
        while (pos < entries[i].data_offset) {
            pack.push_back(0);
            ++pos;
        }
        pack.insert(pack.end(), tensors[i].data.begin(), tensors[i].data.end());
        pos += static_cast<uint64_t>(tensors[i].data.size());
    }
    return true;
}

void test_mixed_pack_container() {
    const int rows = 4, cols = 32;
    // FP32 flat (the exact-tensor layout: rows = the element count, cols = 1), BF16 and Q4G32
    // as the v1 dtypes, Q8G32 as the new one.
    std::vector<MixedTensor> tensors;
    MixedTensor f32{"backbone.norm.weight", 8, 1, kC3Q4DtypeFP32, {}};
    for (int i = 0; i < 8; ++i) {
        const uint32_t bits = 0x3F800000u + static_cast<uint32_t>(i);  // 1.0f, 1.0f+eps, ...
        for (int b = 0; b < 4; ++b) f32.data.push_back(static_cast<uint8_t>((bits >> (8 * b)) & 0xFFu));
    }
    MixedTensor bf16{"backbone.embeddings.weight", 4, 32, kC3Q4DtypeBF16, {}};
    for (int i = 0; i < 4 * 32; ++i) {
        const float v = (i % 2 == 0 ? 0.5f : -1.25f) + static_cast<float>(i % 3);  // BF16-exact
        const uint32_t bits = [v] {
            uint32_t b;
            std::memcpy(&b, &v, sizeof b);
            return b;
        }();
        bf16.data.push_back(static_cast<uint8_t>((bits >> 16) & 0xFFu));
        bf16.data.push_back(static_cast<uint8_t>((bits >> 24) & 0xFFu));
    }
    MixedTensor q4{"backbone.layers.0.experts.0.up_proj.weight", 4, 32, kC3Q4DtypeQ4G32, {}};
    uint64_t rng = 0xC3C3C3C3ULL;
    for (int r = 0; r < rows; ++r) {
        std::vector<float> row(cols);
        for (float& v : row) v = rand_normal_approx(rng, 0.05f);
        const size_t base = q4.data.size();
        q4.data.resize(base + c3_q4g32_row_bytes(cols));
        c3_q4g32_pack_row(row.data(), cols, q4.data.data() + base);
    }
    MixedTensor q8{"backbone.layers.0.mixer.out_proj.weight", 4, 32, kC3Q4DtypeQ8G32, {}};
    for (int r = 0; r < rows; ++r) {
        std::vector<float> row(cols);
        for (float& v : row) v = rand_normal_approx(rng, 0.05f);
        const size_t base = q8.data.size();
        q8.data.resize(base + c3_q8g32_row_bytes(cols));
        c3_q8g32_pack_row(row.data(), cols, q8.data.data() + base);
    }
    tensors.push_back(std::move(f32));
    tensors.push_back(std::move(bf16));
    tensors.push_back(std::move(q4));
    tensors.push_back(std::move(q8));

    std::vector<uint8_t> pack;
    std::string err;
    check(build_mixed_pack(tensors, pack, err), err.c_str());

    const size_t table_end = kC3Q4HeaderBytes + tensors.size() * kC3Q4EntryBytes;
    // The Q8G32-aware parse reads every entry back.
    for (size_t i = 0; i < tensors.size(); ++i) {
        C3Q4PackEntry e;
        const bool ok = c3_q4g32_pack_entry_parse_q8(pack.data(), table_end, i, e, err);
        check(ok, err.c_str());
        if (!ok) continue;
        check(e.name == tensors[i].name, "entry name round-trips");
        check(e.rows == tensors[i].rows && e.cols == tensors[i].cols, "entry shape round-trips");
        check(e.dtype == tensors[i].dtype, "entry dtype round-trips");
        check(e.data_bytes == tensors[i].data.size(), "entry data_bytes round-trips");
        if (e.dtype != kC3Q4DtypeQ8G32) continue;
        // The packed bytes at the table's offset dequantize to the same floats the locally
        // packed rows do - the offset and the row layout are the things this check pins.
        const std::vector<uint8_t>& local = tensors[i].data;
        for (int r = 0; r < rows; ++r) {
            std::vector<float> got(cols), want(cols);
            const uint8_t* src = pack.data() + e.data_offset +
                                 static_cast<size_t>(r) * c3_q8g32_row_bytes(cols);
            c3_q8g32_dequant_row(src, cols, got.data());
            c3_q8g32_dequant_row(local.data() + static_cast<size_t>(r) * c3_q8g32_row_bytes(cols),
                                 cols, want.data());
            bool same = true;
            for (int c = 0; c < cols; ++c) same = same && got[c] == want[c];
            check(same, "Q8G32 tensor's bytes dequantize identically from the pack");
        }
    }
    // The strict v1 parse reads the three v1 dtypes and refuses the Q8G32 entry.
    for (size_t i = 0; i + 1 < tensors.size(); ++i) {
        C3Q4PackEntry e;
        check(c3_q4g32_pack_entry_parse(pack.data(), table_end, i, e, err),
              "the strict v1 parse still reads the v1 dtypes");
    }
    {
        C3Q4PackEntry e;
        check(!c3_q4g32_pack_entry_parse(pack.data(), table_end, tensors.size() - 1, e, err),
              "the strict v1 parse refuses the Q8G32 entry");
        check(err.find("3=Q8G32") == std::string::npos,
              "the strict v1 parse's refusal does not claim to know Q8G32");
        check(err.find("3") != std::string::npos, "the refusal names the dtype");
    }
    // A dtype the parser has never heard of is refused by both.
    {
        std::vector<uint8_t> b = pack;
        b[kC3Q4HeaderBytes + (tensors.size() - 1) * kC3Q4EntryBytes + 152] = 4;
        C3Q4PackEntry e;
        check(!c3_q4g32_pack_entry_parse(b.data(), table_end, tensors.size() - 1, e, err),
              "dtype 4 refused by the strict parse");
        check(!c3_q4g32_pack_entry_parse_q8(b.data(), table_end, tensors.size() - 1, e, err),
              "dtype 4 refused by the Q8G32-aware parse");
    }
    // A footprint that does not fit 64 bits is refused, not wrapped into a match: 2^32-1 rows
    // of 2^32-32 Q8G32 columns are about 2^64.09 bytes, and the entry claims what is left of
    // that after the wrap.
    {
        std::vector<uint8_t> b = pack;
        uint8_t* p = b.data() + kC3Q4HeaderBytes + (tensors.size() - 1) * kC3Q4EntryBytes;
        detail::store_u32_le(p + 128, 0xFFFFFFFFu);            // rows
        detail::store_u32_le(p + 132, 0xFFFFFFE0u);            // cols
        detail::store_u64_le(p + 144, 0x0FFFFFDCF0000022ull);  // data_bytes: the wrapped product
        C3Q4PackEntry e;
        check(!c3_q4g32_pack_entry_parse_q8(b.data(), table_end, tensors.size() - 1, e, err),
              "a Q8G32 footprint that wraps past 64 bits is refused");
        check(err.find("overflow") != std::string::npos, "the wrapped footprint says so");
    }
    // A v1-only pack (drop the Q8G32 tensor) parses identically through both parses.
    {
        std::vector<MixedTensor> v1t(tensors.begin(), tensors.end() - 1);
        std::vector<uint8_t> v1pack;
        check(build_mixed_pack(v1t, v1pack, err), err.c_str());
        const size_t v1table_end = kC3Q4HeaderBytes + v1t.size() * kC3Q4EntryBytes;
        for (size_t i = 0; i < v1t.size(); ++i) {
            C3Q4PackEntry a, b;
            check(c3_q4g32_pack_entry_parse(v1pack.data(), v1table_end, i, a, err) &&
                      c3_q4g32_pack_entry_parse_q8(v1pack.data(), v1table_end, i, b, err),
                  "a v1 pack parses through both parses");
            check(a.name == b.name && a.dtype == b.dtype && a.rows == b.rows &&
                      a.cols == b.cols && a.data_offset == b.data_offset &&
                      a.data_bytes == b.data_bytes,
                  "both parses agree entry by entry on a v1 pack");
        }
    }
}

}  // namespace

int main() {
    test_format_constants();
    test_zero_and_edge_rows();
    test_roundtrip_and_gemv_parity();
    test_size_arithmetic();
    test_mixed_pack_container();
    std::printf("c3_q8g32_test: %d checks, %d failures\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
