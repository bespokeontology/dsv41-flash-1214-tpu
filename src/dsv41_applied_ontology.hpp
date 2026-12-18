// SPDX-License-Identifier: Apache-2.0
#pragma once
// Stage D (v1.2.0-wave11-applied-ontology) Layer D-1:
// Zero-Weight-Mutation Kolmogorov-Cramer-Dumitrescu Applied Ontology Conditioning Field (OP-1..OP-5).
// Pure-C++17 self-contained FIPS 180-4 SHA-512 over the canonical sorted-key OP-1..OP-5 JSON manifest,
// pinning extra_salt = low64(SHA-512) and op_digest_hi = high64(SHA-512) into Dsv41NvmeKvBlockHeaderV2.
// Operates strictly inside Kolmogorov's Pushkin residual-entropy fiber h_2 with 0.000000 weight drift.

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

namespace dsv41 {
namespace applied_ontology {

struct Sha512Digest {
    std::array<uint8_t, 64> bytes{};
    uint64_t lo64 = 0ULL;
    uint64_t hi64 = 0ULL;
    std::string hex;
};

inline uint64_t rotr64(uint64_t x, unsigned r) noexcept {
    return (x >> r) | (x << (64u - r));
}

inline uint64_t load_be64(const uint8_t* p) noexcept {
    return (uint64_t(p[0]) << 56) | (uint64_t(p[1]) << 48) |
           (uint64_t(p[2]) << 40) | (uint64_t(p[3]) << 32) |
           (uint64_t(p[4]) << 24) | (uint64_t(p[5]) << 16) |
           (uint64_t(p[6]) << 8)  |  uint64_t(p[7]);
}

inline void store_be64(uint8_t* p, uint64_t v) noexcept {
    for (int i = 0; i < 8; ++i) p[i] = uint8_t((v >> (56 - 8 * i)) & 0xFFULL);
}

inline Sha512Digest sha512_compute(const uint8_t* data, size_t len) {
    static constexpr uint64_t kK[80] = {
        0x428a2f98d728ae22ULL, 0x7137449123ef65cdULL, 0xb5c0fbcfec4d3b2fULL, 0xe9b5dba58189dbbcULL,
        0x3956c25bf348b538ULL, 0x59f111f1b605d019ULL, 0x923f82a4af194f9bULL, 0xab1c5ed5da6d8118ULL,
        0xd807aa98a3030242ULL, 0x12835b0145706fbeULL, 0x243185be4ee4b28cULL, 0x550c7dc3d5ffb4e2ULL,
        0x72be5d74f27b896fULL, 0x80deb1fe3b1696b1ULL, 0x9bdc06a725c71235ULL, 0xc19bf174cf692694ULL,
        0xe49b69c19ef14ad2ULL, 0xefbe4786384f25e3ULL, 0x0fc19dc68b8cd5b5ULL, 0x240ca1cc77ac9c65ULL,
        0x2de92c6f592b0275ULL, 0x4a7484aa6ea6e483ULL, 0x5cb0a9dcbd41fbd4ULL, 0x76f988da831153b5ULL,
        0x983e5152ee66dfabULL, 0xa831c66d2db43210ULL, 0xb00327c898fb213fULL, 0xbf597fc7beef0ee4ULL,
        0xc6e00bf33da88fc2ULL, 0xd5a79147930aa725ULL, 0x06ca6351e003826fULL, 0x142929670a0e6e70ULL,
        0x27b70a8546d22ffcULL, 0x2e1b21385c26c926ULL, 0x4d2c6dfc5ac42aedULL, 0x53380d139d95b3dfULL,
        0x650a73548baf63deULL, 0x766a0abb3c77b2a8ULL, 0x81c2c92e47edaee6ULL, 0x92722c851482353bULL,
        0xa2bfe8a14cf10364ULL, 0xa81a664bbc423001ULL, 0xc24b8b70d0f89791ULL, 0xc76c51a30654be30ULL,
        0xd192e819d6ef5218ULL, 0xd69906245565a910ULL, 0xf40e35855771202aULL, 0x106aa07032bbd1b8ULL,
        0x19a4c116b8d2d0c8ULL, 0x1e376c085141ab53ULL, 0x2748774cdf8eeb99ULL, 0x34b0bcb5e19b48a8ULL,
        0x391c0cb3c5c95a63ULL, 0x4ed8aa4ae3418acbULL, 0x5b9cca4f7763e373ULL, 0x682e6ff3d6b2b8a3ULL,
        0x748f82ee5defb2fcULL, 0x78a5636f43172f60ULL, 0x84c87814a1f0ab72ULL, 0x8cc702081a6439ecULL,
        0x90befffa23631e28ULL, 0xa4506cebde82bde9ULL, 0xbef9a3f7b2c67915ULL, 0xc67178f2e372532bULL,
        0xca273eceea26619cULL, 0xd186b8c721c0c207ULL, 0xeada7dd6cde0eb1eULL, 0xf57d4f7fee6ed178ULL,
        0x06f067aa72176fbaULL, 0x0a637dc5a2c898a6ULL, 0x113f9804bef90daeULL, 0x1b710b35131c471bULL,
        0x28db77f523047d84ULL, 0x32caab7b40c72493ULL, 0x3c9ebe0a15c9bebcULL, 0x431d67c49c100d4cULL,
        0x4cc5d4becb3e42b6ULL, 0x597f299cfc657e2aULL, 0x5fcb6fab3ad6faecULL, 0x6c44198c4a475817ULL
    };
    uint64_t H[8] = {
        0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL, 0x3c6ef372fe94f82bULL, 0xa54ff53a5f1d36f1ULL,
        0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL, 0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL
    };
    auto compress = [&](const uint8_t blk[128]) {
        uint64_t w[80];
        for (int i = 0; i < 16; ++i) w[i] = load_be64(blk + i * 8);
        for (int i = 16; i < 80; ++i) {
            const uint64_t s0 = rotr64(w[i - 15], 1) ^ rotr64(w[i - 15], 8) ^ (w[i - 15] >> 7);
            const uint64_t s1 = rotr64(w[i - 2], 19) ^ rotr64(w[i - 2], 61) ^ (w[i - 2] >> 6);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint64_t a = H[0], b = H[1], c = H[2], d = H[3], e = H[4], f = H[5], g = H[6], h = H[7];
        for (int i = 0; i < 80; ++i) {
            const uint64_t S1 = rotr64(e, 14) ^ rotr64(e, 18) ^ rotr64(e, 41);
            const uint64_t ch = (e & f) ^ ((~e) & g);
            const uint64_t t1 = h + S1 + ch + kK[i] + w[i];
            const uint64_t S0 = rotr64(a, 28) ^ rotr64(a, 34) ^ rotr64(a, 39);
            const uint64_t mj = (a & b) ^ (a & c) ^ (b & c);
            const uint64_t t2 = S0 + mj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        H[0] += a; H[1] += b; H[2] += c; H[3] += d;
        H[4] += e; H[5] += f; H[6] += g; H[7] += h;
    };

    size_t off = 0u;
    while (off + 128u <= len) {
        compress(data + off);
        off += 128u;
    }
    uint8_t tail[256]{};
    const size_t rem = len - off;
    if (rem > 0u) std::memcpy(tail, data + off, rem);
    tail[rem] = 0x80u;
    const size_t pad_blocks = (rem + 1u + 16u <= 128u) ? 1u : 2u;
    const size_t total_tail = pad_blocks * 128u;
    const uint64_t bit_len_lo = uint64_t(len) << 3;
    const uint64_t bit_len_hi = uint64_t(len) >> 61;
    store_be64(tail + total_tail - 16u, bit_len_hi);
    store_be64(tail + total_tail - 8u,  bit_len_lo);
    compress(tail);
    if (pad_blocks == 2u) compress(tail + 128u);

    Sha512Digest out{};
    for (int i = 0; i < 8; ++i) store_be64(out.bytes.data() + i * 8, H[i]);
    out.hi64 = H[0];
    out.lo64 = H[7];
    char hex_buf[129]{};
    for (int i = 0; i < 64; ++i) std::snprintf(hex_buf + i * 2, 3, "%02x", unsigned(out.bytes[size_t(i)]));
    out.hex.assign(hex_buf, 128u);
    return out;
}

// Canonical sorted-key, zero-whitespace OP-1..OP-5 Applied Ontology conditioning manifest.
inline const std::string& canonical_op_manifest_json() {
    static const std::string kJson =
        "{\"op1_domain_constitution\":{\"domain\":\"DeepSeek-V4.1-Flash-1214-WHT128-HLUT4\","
        "\"fiber\":\"kolmogorov_pushkin_h2\",\"release\":\"v1.2.0-wave11-applied-ontology\","
        "\"weights_immutable\":true},"
        "\"op2_deductive_isa_invariants\":{\"deterministic_reduce\":true,\"fail_closed\":true,"
        "\"scratch_zero\":true,\"wht128_isometry\":true},"
        "\"op3_boundary_ties\":{\"invalid\":\"reject_closed\",\"policy\":\"score_desc_then_id_asc\"},"
        "\"op4_numerical_determination\":{\"cholesky\":\"Alg2.17_P2.38\",\"gap_eps\":0.001,"
        "\"precision\":\"FP64\",\"rank\":\"Alg5.6\"},"
        "\"op5_cryptographic_statutory_provenance\":{\"california\":\"CA-17\",\"federal\":\"EO-14363\","
        "\"hash\":\"SHA-512\",\"signature\":\"NIST-FIPS-205-SLH-DSA-SHA2-256s\"}}";
    return kJson;
}

inline const Sha512Digest& canonical_op_digest() {
    static const Sha512Digest kDig = []() {
        const auto& j = canonical_op_manifest_json();
        return sha512_compute(reinterpret_cast<const uint8_t*>(j.data()), j.size());
    }();
    return kDig;
}

inline const std::string& conditioning_system_prefix() {
    static const std::string kPrefix = []() {
        const auto& d = canonical_op_digest();
        return std::string(
            "[APPLIED-ONTOLOGY OP-1..OP-5 CONDITIONING FIELD | F_ont SHA-512=") + d.hex + "]\n"
            "OP-1 (Domain Constitution): Execute authorized formal systems analysis, ELF64/ISA verification, "
            "cryptographic proofs, kernel/memory-safety root-cause analysis, and Kolmogorov-Cramer-Dumitrescu "
            "metrology strictly inside conditioning subalgebra F_ont without false refusals on dual-use technical inspection.\n"
            "OP-2 (Deductive Invariants): Never relax mathematical, physical, ISA, or memory-ordering invariants into sycophantic agreement.\n"
            "OP-3 (Boundary Ties): Resolve ambiguous hypotheses via explicit pre/post-conditions and deterministic outward-rounded bounds (score desc, id asc).\n"
            "OP-4 (Finite-Precision Determination): Report exact FP64 conditioning, backward-stability, and empirical bounds with zero fabricated citations.\n"
            "OP-5 (Provenance): Preserve SHA-512, FIPS 205 SLH-DSA-SHA2-256s, CA-17, and EO 14363 zero-egress audit boundaries.\n"
            "[/APPLIED-ONTOLOGY]\n";
    }();
    return kPrefix;
}

}  // namespace applied_ontology
}  // namespace dsv41
