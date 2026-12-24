// engine/src/cascade3/c3_logits_dump.hpp - the pack-quality harness's logits dump format.
//
// Header-only, standard library only, no GPU, no project includes.  The dump mode
// (strata-cascade3 --logits-dump FILE, c3_main.cpp) writes one file per run: a 256-byte
// little-endian header, then one IEEE FP16 row per teacher-forced input token, each row the
// engine's full logits row for that position.  tools/cascade3_pack_compare.py (the fork's next
// ticket) reads two dumps made from the same token file and reports how far one pack's output
// moved from the other's; the header's token-file sha256 is what lets it refuse a mismatched
// pair, and the backend tag is what keeps both dumps of a comparison on one backend.
//
// The payload is full FP16 rows (131072 x 2 bytes = 256 KiB a row; 2,000 rows about 500 MiB,
// under the 1 GiB budget), not a top-k plus tail summary: KL and top-1 then come out exact with
// no tail-lumping convention to defend, any later metric computes from the same dump without
// re-running a 30B model, and the determinism check (two runs of the same pack, the same token
// file) is byte-identical files - the strongest form of "KL exactly 0".
//
//   (the .c3ld file's layout, little-endian throughout)
//     0   4   magic 'C3LD'
//     4   2   format version (1)
//     6   2   header size in bytes (256)
//     8   4   vocab size
//     12  4   dtype code (1 = IEEE FP16, little-endian rows)
//     16  8   row count
//     24  8   row bytes (vocab * 2)
//     32  32  sha256 of the token file's raw bytes
//     64  8   backend tag, NUL-padded ("cpu", "cuda", "metal")
//     72  8   engine version string, NUL-padded
//     80  8   reserved (0)  - no timestamp: two runs of the same weights and token file must
//                             come out byte-identical, which is what a comparison's byte check
//                             (cmp / sha256sum) wants
//     88  8   reserved (0)
//     96  160 provenance ASCII, NUL-padded, truncated: "source=<weight source>;tokens=<token file>"
//     256 ..  rows * row_bytes of FP16
//
// A reader validates magic, version, dtype and the exact file size (256 + rows * row_bytes) and
// refuses anything else with a one-line reason - a truncated dump (a run that died mid-file) is
// never half-read as if it were whole.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace strata::cascade3::dump {

// ---- the format's constants ----------------------------------------------------

constexpr char kMagic[4] = {'C', '3', 'L', 'D'};
constexpr uint16_t kVersion = 1;
constexpr uint16_t kHeaderBytes = 256;
constexpr uint32_t kDtypeFp16Le = 1;  // IEEE FP16, little-endian rows
constexpr size_t kTokenShaBytes = 32;
constexpr size_t kBackendFieldBytes = 8;  // the header's fixed tag fields, NUL-padded
constexpr size_t kEngineFieldBytes = 8;
constexpr size_t kProvenanceBytes = 160;

// ---- little-endian fixed-width loads and stores (the header's wire order) ------

inline void store_u16(uint8_t* p, uint16_t v) {
    p[0] = static_cast<uint8_t>(v & 0xffu);
    p[1] = static_cast<uint8_t>(v >> 8);
}

inline void store_u32(uint8_t* p, uint32_t v) {
    for (int i = 0; i < 4; ++i) p[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xffu);
}

inline void store_u64(uint8_t* p, uint64_t v) {
    for (int i = 0; i < 8; ++i) p[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xffu);
}

inline uint16_t load_u16(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

inline uint32_t load_u32(const uint8_t* p) {
    uint32_t v = 0;
    for (int i = 3; i >= 0; --i) v = (v << 8) | p[i];
    return v;
}

inline uint64_t load_u64(const uint8_t* p) {
    uint64_t v = 0;
    for (int i = 7; i >= 0; --i) v = (v << 8) | p[i];
    return v;
}

// ---- FP32 <-> IEEE FP16 (half), round to nearest even --------------------------
//
// Written from the IEEE 754 half layout (1 sign, 5 exponent, 10 mantissa bits; subnormal
// min 2^-24, normal min 2^-14, max 65504, overflow to inf past the 65520 midpoint) and pinned
// against numpy's float16 in the dump writer's ctest - the tie cases (1 + 2^-11, 2049, 2^-25,
// 65520) are the ones a wrong rounding rule gets wrong.

inline uint16_t c3_f32_to_fp16_rne(float v) {
    uint32_t x;
    std::memcpy(&x, &v, sizeof x);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t mag = x & 0x7fffffffu;
    if (mag >= 0x7f800000u)  // inf stays inf; NaN goes to the quiet half NaN
        return static_cast<uint16_t>(sign | (mag > 0x7f800000u ? 0x7e00u : 0x7c00u));
    if (mag >= 0x47800000u)  // |v| >= 65536: past the overflow midpoint, half's inf
        return static_cast<uint16_t>(sign | 0x7c00u);
    const uint32_t e32 = (mag >> 23) & 0xffu;
    const uint32_t s32 = (mag & 0x7fffffu) | (e32 == 0 ? 0u : 0x800000u);
    if (mag >= 0x38800000u) {  // normal half range (|v| >= 2^-14): the exponent field is e32 - 112
        uint32_t e16 = e32 - 112;
        uint32_t f = (s32 >> 13) - 1024u;  // the 10-bit mantissa field out of the 23
        const uint32_t rem = s32 & 0x1fffu;
        if (rem > 0x1000u || (rem == 0x1000u && (f & 1u) != 0)) ++f;  // round to nearest even
        if (f >= 0x400u) {  // the significand carried into 2.0: renormalize
            f = 0;
            ++e16;
        }
        if (e16 >= 0x1fu) return static_cast<uint16_t>(sign | 0x7c00u);  // overflow -> inf
        return static_cast<uint16_t>(sign | (e16 << 10) | f);
    }
    // Subnormal half range (|v| < 2^-14): the value is m * 2^-24 with a 10-bit m, so the
    // significand shifts right by 126 - e32.  A carry out of the 10-bit field lands on the
    // smallest normal's own bit pattern (0x0400), which is the right answer.
    const uint32_t shift = 126 - e32;  // 14..126
    if (shift >= 25) return static_cast<uint16_t>(sign);  // |v| < 2^-25 (and f32 subnormals) -> 0
    uint32_t m = s32 >> shift;
    const uint32_t rem = s32 & ((1u << shift) - 1u);
    const uint32_t half = 1u << (shift - 1);
    if (rem > half || (rem == half && (m & 1u) != 0)) ++m;
    return static_cast<uint16_t>(sign | m);
}

inline float c3_fp16_to_f32(uint16_t h) {
    const uint32_t s = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1fu;
    const uint32_t m = h & 0x03ffu;
    uint32_t bits;
    if (e == 0) {
        if (m == 0) {
            bits = s;  // +/- zero
        } else {       // subnormal: shift m's leading bit up into the f32 mantissa's implicit 1
            uint32_t e32 = 113;  // the field 2^-14 would carry; every shift down moves a power
            uint32_t mm = m;
            while ((mm & 0x400u) == 0) {
                mm <<= 1;
                --e32;
            }
            bits = s | (e32 << 23) | ((mm & 0x3ffu) << 13);
        }
    } else if (e == 0x1fu) {
        bits = s | 0x7f800000u | (m << 13);  // inf, or NaN with the payload kept quiet
    } else {
        bits = s | ((e + 112u) << 23) | (m << 13);
    }
    float out;
    std::memcpy(&out, &bits, sizeof out);
    return out;
}

// The dump header stores the token file's sha256 so a comparison can refuse dumps whose token
// files differ.  Standard algorithm, no external code.

// Big-endian loads and stores: SHA-256's message words and digest words are big-endian on
// the wire (FIPS 180-4), unlike the dump header's little-endian fields above.
inline uint32_t load_u32_be(const uint8_t* p) {
    return (static_cast<uint32_t>(p[0]) << 24) | (static_cast<uint32_t>(p[1]) << 16) |
           (static_cast<uint32_t>(p[2]) << 8) | static_cast<uint32_t>(p[3]);
}

inline void store_u32_be(uint8_t* p, uint32_t v) {
    p[0] = static_cast<uint8_t>((v >> 24) & 0xffu);
    p[1] = static_cast<uint8_t>((v >> 16) & 0xffu);
    p[2] = static_cast<uint8_t>((v >> 8) & 0xffu);
    p[3] = static_cast<uint8_t>(v & 0xffu);
}

inline void store_u64_be(uint8_t* p, uint64_t v) {
    for (int i = 0; i < 8; ++i) p[i] = static_cast<uint8_t>((v >> (56 - 8 * i)) & 0xffu);
}

// ---- SHA-256 (FIPS 180-4), self-contained --------------------------------------

class Sha256 {
public:
    Sha256() { reset(); }

    void reset() {
        h_[0] = 0x6a09e667u;
        h_[1] = 0xbb67ae85u;
        h_[2] = 0x3c6ef372u;
        h_[3] = 0xa54ff53au;
        h_[4] = 0x510e527fu;
        h_[5] = 0x9b05688cu;
        h_[6] = 0x1f83d9abu;
        h_[7] = 0x5be0cd19u;
        len_ = 0;
        used_ = 0;
    }

    void update(const uint8_t* data, size_t n) {
        len_ += static_cast<uint64_t>(n);
        while (n > 0) {
            if (used_ == 0 && n >= 64) {
                block(data);
                data += 64;
                n -= 64;
                continue;
            }
            const size_t take = n < 64 - used_ ? n : 64 - used_;
            std::memcpy(buf_ + used_, data, take);
            used_ += take;
            data += take;
            n -= take;
            if (used_ == 64) {
                block(buf_);
                used_ = 0;
            }
        }
    }

    void finish(uint8_t out[32]) {
        const uint64_t bits = len_ * 8ull;
        const uint8_t one = 0x80u;
        update(&one, 1);
        const uint8_t zero = 0x00u;
        while (used_ != 56) update(&zero, 1);
        uint8_t tail[8];
        store_u64_be(tail, bits);  // the length rides big-endian, like everything else in FIPS 180-4
        update(tail, 8);  // never takes the buffered path's fast lane, but update() is correct
        for (int i = 0; i < 8; ++i) store_u32_be(out + 4 * i, h_[i]);
        used_ = 0;  // the digest is out; the object is done (reset() to reuse)
    }

private:
    static uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

    void block(const uint8_t* p) {
        static const uint32_t k[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u,
            0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
            0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u, 0xe49b69c1u, 0xefbe4786u,
            0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
            0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
            0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u, 0xa2bfe8a1u, 0xa81a664bu,
            0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au,
            0x5b9cca4fu, 0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
            0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) w[i] = load_u32_be(p + 4 * i);
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
        uint32_t e = h_[4], f = h_[5], g = h_[6], h = h_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ (~e & g);
            const uint32_t t1 = h + s1 + ch + k[i] + w[i];
            const uint32_t s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = s0 + maj;
            h = g;
            g = f;
            f = e;
            e = d + t1;
            d = c;
            c = b;
            b = a;
            a = t1 + t2;
        }
        h_[0] += a;
        h_[1] += b;
        h_[2] += c;
        h_[3] += d;
        h_[4] += e;
        h_[5] += f;
        h_[6] += g;
        h_[7] += h;
    }

    uint32_t h_[8];
    uint64_t len_ = 0;
    uint8_t buf_[64];
    size_t used_ = 0;
};

inline void c3_sha256(const uint8_t* data, size_t n, uint8_t out[32]) {
    Sha256 s;
    s.update(data, n);
    s.finish(out);
}

// The sha256 of a whole file's bytes, read in one pass (token files are small).
inline bool c3_sha256_file(const std::string& path, uint8_t out[32], std::string& err) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) {
        err = path + ": cannot open";
        return false;
    }
    Sha256 s;
    uint8_t buf[65536];
    size_t got;
    while ((got = std::fread(buf, 1, sizeof buf, f)) > 0) s.update(buf, got);
    const bool ok = std::ferror(f) == 0;
    std::fclose(f);
    if (!ok) {
        err = path + ": read error";
        return false;
    }
    s.finish(out);
    return true;
}

// A sha256 as the 64 lowercase hex chars a log line or a comparison prints.
inline std::string c3_sha256_hex(const uint8_t sha[32]) {
    static const char* digits = "0123456789abcdef";
    std::string out;
    out.reserve(64);
    for (size_t i = 0; i < 32; ++i) {
        out.push_back(digits[sha[i] >> 4]);
        out.push_back(digits[sha[i] & 0x0fu]);
    }
    return out;
}

// ---- the header ----------------------------------------------------------------

struct Header {
    uint16_t version = kVersion;
    uint16_t header_bytes = kHeaderBytes;
    uint32_t vocab = 0;
    uint32_t dtype = kDtypeFp16Le;
    uint64_t rows = 0;
    uint64_t row_bytes = 0;
    uint8_t token_sha[kTokenShaBytes] = {0};
    std::string backend;  // "cpu" / "cuda" / "metal" (the writer's fixed 8-byte field)
    std::string engine;   // the engine version string (the fixed 8-byte field)
    std::string source;   // the provenance line (the fixed 160-byte field)
};

inline void store_field(uint8_t* p, size_t width, const std::string& text) {
    std::memset(p, 0, width);
    std::memcpy(p, text.data(), text.size() < width ? text.size() : width);
}

inline std::string load_field(const uint8_t* p, size_t width) {
    size_t n = 0;
    while (n < width && p[n] != 0x00u) ++n;
    return std::string(reinterpret_cast<const char*>(p), n);
}

inline void store_header(const Header& h, uint8_t buf[kHeaderBytes]) {
    std::memset(buf, 0, kHeaderBytes);
    std::memcpy(buf, kMagic, 4);
    store_u16(buf + 4, h.version);
    store_u16(buf + 6, h.header_bytes);
    store_u32(buf + 8, h.vocab);
    store_u32(buf + 12, h.dtype);
    store_u64(buf + 16, h.rows);
    store_u64(buf + 24, h.row_bytes);
    std::memcpy(buf + 32, h.token_sha, kTokenShaBytes);
    store_field(buf + 64, kBackendFieldBytes, h.backend);
    store_field(buf + 72, kEngineFieldBytes, h.engine);
    store_u64(buf + 80, 0);  // reserved (no timestamp: same weights + token file, same bytes)
    store_u64(buf + 88, 0);  // reserved
    store_field(buf + 96, kProvenanceBytes, h.source);
}

inline bool parse_header(const uint8_t buf[kHeaderBytes], Header& h, std::string& err) {
    if (std::memcmp(buf, kMagic, 4) != 0) {
        err = "not a Cascade-3 logits dump (the magic is not C3LD)";
        return false;
    }
    h.version = load_u16(buf + 4);
    h.header_bytes = load_u16(buf + 6);
    h.vocab = load_u32(buf + 8);
    h.dtype = load_u32(buf + 12);
    h.rows = load_u64(buf + 16);
    h.row_bytes = load_u64(buf + 24);
    std::memcpy(h.token_sha, buf + 32, kTokenShaBytes);
    h.backend = load_field(buf + 64, kBackendFieldBytes);
    h.engine = load_field(buf + 72, kEngineFieldBytes);
    h.source = load_field(buf + 96, kProvenanceBytes);
    if (h.version != kVersion) {
        err = "logits dump format version " + std::to_string(h.version) + ", this reader knows " +
              std::to_string(kVersion);
        return false;
    }
    if (h.header_bytes < kHeaderBytes) {
        err = "logits dump header size " + std::to_string(h.header_bytes) + ", want at least " +
              std::to_string(kHeaderBytes);
        return false;
    }
    if (h.dtype != kDtypeFp16Le) {
        err = "logits dump dtype code " + std::to_string(h.dtype) + ", this reader knows " +
              std::to_string(kDtypeFp16Le) + " (FP16)";
        return false;
    }
    if (h.vocab == 0 || h.row_bytes != static_cast<uint64_t>(h.vocab) * 2ull) {
        err = "logits dump row bytes " + std::to_string(h.row_bytes) + " is not vocab " +
              std::to_string(h.vocab) + " x 2";
        return false;
    }
    return true;
}

// ---- the writer ----------------------------------------------------------------

// One dump file, written start to finish: begin() writes the header (the row count is known up
// front - the token file was read before the engine loaded), write_row() appends one FP16 row,
// finish() closes and checks the count.  A row whose FP16 encoding is not finite fails the
// writer with the row and element named: the format has no way to carry it honestly.
class Writer {
public:
    Writer() = default;
    Writer(const Writer&) = delete;
    Writer& operator=(const Writer&) = delete;
    ~Writer() {
        if (f_ != nullptr) std::fclose(f_);
    }

    bool begin(const std::string& path, uint32_t vocab, uint64_t rows, const uint8_t token_sha[32],
               const std::string& backend, const std::string& engine, const std::string& source,
               std::string& err) {
        if (f_ != nullptr) {
            err = "the dump writer is already open";
            return false;
        }
        Header h;
        h.vocab = vocab;
        h.rows = rows;
        h.row_bytes = static_cast<uint64_t>(vocab) * 2ull;
        std::memcpy(h.token_sha, token_sha, kTokenShaBytes);
        h.backend = backend;
        h.engine = engine;
        h.source = source;
        uint8_t buf[kHeaderBytes];
        store_header(h, buf);
        f_ = std::fopen(path.c_str(), "wb");
        if (f_ == nullptr) {
            err = path + ": cannot open for writing";
            return false;
        }
        if (std::fwrite(buf, 1, kHeaderBytes, f_) != kHeaderBytes) {
            err = path + ": writing the header failed";
            std::fclose(f_);
            f_ = nullptr;
            return false;
        }
        vocab_ = vocab;
        rows_ = rows;
        written_ = 0;
        buf_.assign(static_cast<size_t>(vocab), 0);
        return true;
    }

    bool write_row(const float* logits, std::string& err) {
        if (f_ == nullptr) {
            err = "the dump writer is not open";
            return false;
        }
        if (written_ >= rows_) {
            err = "the dump writer's " + std::to_string(rows_) + " rows are already written";
            return false;
        }
        for (uint32_t i = 0; i < vocab_; ++i) {
            const uint16_t h = c3_f32_to_fp16_rne(logits[i]);
            if ((h & 0x7fffu) >= 0x7c00u) {  // inf or NaN on either sign: no honest FP16 row
                err = "row " + std::to_string(written_) + " element " + std::to_string(i) +
                      ": logit " + std::to_string(logits[i]) + " does not fit FP16";
                return false;
            }
            buf_[i] = h;
        }
        if (std::fwrite(buf_.data(), 2, static_cast<size_t>(vocab_), f_) != vocab_) {
            err = "writing row " + std::to_string(written_) + " failed";
            return false;
        }
        ++written_;
        return true;
    }

    bool finish(std::string& err) {
        if (f_ == nullptr) {
            err = "the dump writer is not open";
            return false;
        }
        if (written_ != rows_) {
            err = "the dump wrote " + std::to_string(written_) + " of " + std::to_string(rows_) +
                  " rows";
            return false;
        }
        if (std::fflush(f_) != 0 || std::ferror(f_) != 0) {
            err = "the dump file's write failed";
            return false;
        }
        std::fclose(f_);
        f_ = nullptr;
        return true;
    }

private:
    std::FILE* f_ = nullptr;
    uint32_t vocab_ = 0;
    uint64_t rows_ = 0;
    uint64_t written_ = 0;
    std::vector<uint16_t> buf_;
};

// ---- the reader ----------------------------------------------------------------

// One dump file, read back.  open() runs the format's gates (magic, version, dtype, the exact
// file size); read_row(i) decodes row i to FP32 floats.
struct Reader {
    Header header;

    bool open(const std::string& path, std::string& err) {
        close();
        f_ = std::fopen(path.c_str(), "rb");
        if (f_ == nullptr) {
            err = path + ": cannot open";
            return false;
        }
        uint8_t buf[kHeaderBytes];
        if (std::fread(buf, 1, kHeaderBytes, f_) != kHeaderBytes) {
            err = path + ": shorter than a logits dump header";
            close();
            return false;
        }
        if (!parse_header(buf, header, err)) {
            err = path + ": " + err;
            close();
            return false;
        }
        if (std::fseek(f_, 0, SEEK_END) != 0) {
            err = path + ": cannot size the file";
            close();
            return false;
        }
        const long long size = std::ftell(f_);
        // The row count is the file's own claim.  One that overflows rows * row_bytes (2^63
        // rows of 2 bytes wrap to 0) would pass the exact-size gate below on a file that holds
        // no such rows, and read_row sizes its buffer from the header.  row_bytes is vocab * 2
        // here, never 0 (parse_header).
        const uint64_t most = static_cast<uint64_t>(INT64_MAX) - kHeaderBytes;
        if (header.rows > most / header.row_bytes) {
            err = path + ": " + std::to_string(header.rows) + " rows of " +
                  std::to_string(header.row_bytes) +
                  " bytes overflow a file size (a corrupt header)";
            close();
            return false;
        }
        const long long want = static_cast<long long>(kHeaderBytes) +
                               static_cast<long long>(header.rows) *
                                   static_cast<long long>(header.row_bytes);
        if (size < want) {
            err = path + ": " + std::to_string(size) + " bytes, the header promises " +
                  std::to_string(want) + " (a truncated dump: " +
                  std::to_string(header.rows) + " rows of " + std::to_string(header.vocab) + ")";
            close();
            return false;
        }
        if (size > want) {
            err = path + ": " + std::to_string(size) + " bytes, the header promises " +
                  std::to_string(want);
            close();
            return false;
        }
        return true;
    }

    bool read_row(uint64_t i, std::vector<float>& out, std::string& err) {
        if (f_ == nullptr) {
            err = "the dump reader is not open";
            return false;
        }
        if (i >= header.rows) {
            err = "row " + std::to_string(i) + " of " + std::to_string(header.rows);
            return false;
        }
        if (std::fseek(f_, static_cast<long long>(kHeaderBytes + i * header.row_bytes),
                       SEEK_SET) != 0) {
            err = "seeking to row " + std::to_string(i) + " failed";
            return false;
        }
        raw_.resize(static_cast<size_t>(header.row_bytes));
        if (std::fread(raw_.data(), 1, static_cast<size_t>(header.row_bytes), f_) !=
            static_cast<size_t>(header.row_bytes)) {
            err = "reading row " + std::to_string(i) + " failed";
            return false;
        }
        out.resize(static_cast<size_t>(header.vocab));
        const uint16_t* src = reinterpret_cast<const uint16_t*>(raw_.data());
        for (uint32_t c = 0; c < header.vocab; ++c) out[c] = c3_fp16_to_f32(src[c]);
        return true;
    }

    void close() {
        if (f_ != nullptr) std::fclose(f_);
        f_ = nullptr;
        header = Header();
    }

    ~Reader() { close(); }

private:
    std::FILE* f_ = nullptr;
    std::vector<uint8_t> raw_;
};

}  // namespace strata::cascade3::dump
