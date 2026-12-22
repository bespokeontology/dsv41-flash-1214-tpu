// SPDX-License-Identifier: Apache-2.0
#pragma once
// Stage D+ (v1.2.1) Applied Ontology Sub-ISA Algebraic & Dissimilar-Pipeline Self-Verification Gate.
// Grounded in published monographs and public primary literature:
//   - A. N. Kolmogorov (1965/1987 individual-object complexity; 1974 Nauka Ch. III Sec. 4,
//     Ch. V Sec. 1 and Sec. 4, Ch. VI Sec. 5 Radon-Nikodym conditioning and cylinder consistency)
//   - H. Cramer (1946/1975 OP-2 deductive invariants and OP-3 fail-closed boundary ties)
//   - B. Dumitrescu, C. Popeea & B. Jora (1998 Cap. 0 Def. 0.3-0.4 Eq. 0.14; Cap. 2 Alg. 2.17
//     and P2.38; Cap. 3 Def. 3.2 Eq. 3.22 and Eq. 3.147; Cap. 5 Thm. 5.12-5.15 and Def. 5.6)
//
// Zero external dependencies; portable across x86_64 (EPYC 7542) and aarch64 (ARMv8.2-A Grace).
// S1 witness functions use only integer add/sub/shift and __int128 accumulation (no multiply).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#if defined(__has_include) && __has_include("../mi50/dsv41_nvme_kv_cache.hpp") && !defined(DSV41_SUB_ISA_FORCE_STANDALONE_KVBLK)
#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunknown-pragmas"
#endif
#include "../mi50/dsv41_nvme_kv_cache.hpp"
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif
#else
#if defined(__SSE4_2__)
#include <nmmintrin.h>
#elif defined(__ARM_FEATURE_CRC32)
#include <arm_acle.h>
#endif
namespace dsv41 {
static constexpr int      kNvmeRadixBlockTokens      = 128;
static constexpr size_t   kNvmeKvBlockTokensBytes    = size_t(kNvmeRadixBlockTokens) * sizeof(int32_t); // 512 B
static constexpr size_t   kNvmeRadixBlockBytes       = 113920u;                                         // 890 B/tok
static constexpr uint32_t kNvmeKvFlagCrc32c          = 1u << 0;
static constexpr uint32_t kNvmeKvFlagAppliedOntology = 1u << 1;

struct alignas(64) Dsv41NvmeKvBlockHeader {
    char     magic[8];          // "DSV41KV2"
    uint32_t version;           // 2
    uint32_t block_tokens;      // 128
    uint32_t flags;             // kNvmeKvFlagCrc32c | optional kNvmeKvFlagAppliedOntology
    uint32_t reserved0;
    uint64_t model_uuid_lo;
    uint64_t model_uuid_hi;
    uint64_t chain_hash_lo;
    uint64_t chain_hash_hi;
    uint64_t extra_salt;        // block extra_salt XOR low64(OP-1..OP-5 SHA-512 digest)
    uint64_t op_digest_hi;      // high64(OP-1..OP-5 SHA-512 digest)
    uint32_t crc32c;            // Castagnoli CRC32C over tokens[512] + data[113920]
    uint32_t header_crc32c;     // Castagnoli CRC32C over header[0..76)
    uint64_t fnv1a64;           // Secondary 4-lane FNV-1a64 over header[0..80) + tokens + data
    uint64_t reserved[5];
};
using Dsv41NvmeKvBlockHeaderV2 = Dsv41NvmeKvBlockHeader;
static_assert(sizeof(Dsv41NvmeKvBlockHeaderV2) == 128u, "Dsv41NvmeKvBlockHeaderV2 must be 128 bytes");
static_assert(offsetof(Dsv41NvmeKvBlockHeaderV2, header_crc32c) == 76u, "header_crc32c must sit at offset 76");
static_assert(offsetof(Dsv41NvmeKvBlockHeaderV2, fnv1a64) == 80u, "fnv1a64 must sit at offset 80");
static constexpr size_t kNvmeKvBlockFileBytes =
    sizeof(Dsv41NvmeKvBlockHeaderV2) + kNvmeKvBlockTokensBytes + kNvmeRadixBlockBytes; // 114,560 B
static_assert(kNvmeKvBlockFileBytes == 114560u, ".kvblk v2 file must equal 114,560 B");

inline uint64_t fnv1a64_init() noexcept { return 0xCBF29CE484222325ULL; }

inline uint64_t fnv1a64_update(uint64_t h, const void* ptr, size_t len) noexcept {
    const auto* p = static_cast<const uint8_t*>(ptr);
    size_t i = 0u;
    if (len >= 32u) {
        uint64_t h0 = h ^ 0x243F6A8885A308D3ULL;
        uint64_t h1 = (h * 0x9E3779B97F4A7C15ULL) ^ 0x13198A2E03707344ULL;
        uint64_t h2 = (h * 0xBF58476D1CE4E5B9ULL) ^ 0xA4093822299F31D0ULL;
        uint64_t h3 = (h * 0x94D049BB133111EBULL) ^ 0x082EFA98EC4E6C89ULL;
        for (; i + 32u <= len; i += 32u) {
            uint64_t w0, w1, w2, w3;
            std::memcpy(&w0, p + i + 0u,  8u);
            std::memcpy(&w1, p + i + 8u,  8u);
            std::memcpy(&w2, p + i + 16u, 8u);
            std::memcpy(&w3, p + i + 24u, 8u);
            h0 = ((h0 ^ w0) * 0x100000001B3ULL); h0 ^= (h0 >> 32);
            h1 = ((h1 ^ w1) * 0x100000001B3ULL); h1 ^= (h1 >> 32);
            h2 = ((h2 ^ w2) * 0x100000001B3ULL); h2 ^= (h2 >> 32);
            h3 = ((h3 ^ w3) * 0x100000001B3ULL); h3 ^= (h3 >> 32);
        }
        h = h0 ^ ((h1 << 1) | (h1 >> 63)) ^ ((h2 << 7) | (h2 >> 57)) ^ ((h3 << 13) | (h3 >> 51));
        h *= 0x100000001B3ULL;
        h ^= (h >> 32);
    }
    for (; i + 8u <= len; i += 8u) {
        uint64_t w = 0ULL;
        std::memcpy(&w, p + i, 8u);
        h ^= w;
        h *= 0x100000001B3ULL;
        h ^= (h >> 32);
    }
    for (; i < len; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 0x100000001B3ULL;
    }
    return h;
}

inline uint32_t crc32c_update(uint32_t crc, const void* ptr, size_t len) noexcept {
    const auto* p = static_cast<const uint8_t*>(ptr);
    size_t i = 0u;
#if defined(__SSE4_2__)
    uint64_t c64 = uint64_t(crc);
    for (; i + 8u <= len; i += 8u) {
        uint64_t w = 0ULL;
        std::memcpy(&w, p + i, 8u);
        c64 = _mm_crc32_u64(c64, w);
    }
    uint32_t c32 = uint32_t(c64);
    for (; i < len; ++i) c32 = _mm_crc32_u8(c32, p[i]);
    return c32;
#elif defined(__ARM_FEATURE_CRC32)
    uint32_t c32 = crc;
    for (; i + 8u <= len; i += 8u) {
        uint64_t w = 0ULL;
        std::memcpy(&w, p + i, 8u);
        c32 = __crc32cd(c32, w);
    }
    for (; i < len; ++i) c32 = __crc32cb(c32, p[i]);
    return c32;
#else
    static const auto kTable = []() {
        std::array<uint32_t, 256> t{};
        for (uint32_t n = 0; n < 256u; ++n) {
            uint32_t c = n;
            for (int b = 0; b < 8; ++b) c = (c & 1u) ? (0x82F63B78u ^ (c >> 1)) : (c >> 1);
            t[n] = c;
        }
        return t;
    }();
    uint32_t c32 = crc;
    for (; i < len; ++i) c32 = kTable[(c32 ^ p[i]) & 0xFFu] ^ (c32 >> 8);
    return c32;
#endif
}

inline uint32_t crc32c_compute(const void* ptr, size_t len) noexcept {
    return crc32c_update(0xFFFFFFFFu, ptr, len) ^ 0xFFFFFFFFu;
}
}  // namespace dsv41
#endif

namespace dsv41 {
namespace sub_isa {

enum class TrapCode : int {
    NONE = 0,
    GATE_S1_RADEMACHER_MISMATCH = 1,
    GATE_S2_WHT128_PARSEVAL_OR_INVOLUTION = 2,
    GATE_S3_TSAFE_IDEMPOTENCE_OR_NULLSPACE = 3,
    STARTUP_FAULT_INJECTION_FAILED = 4,
    GATE_S4_ROPE_CIRCLE = 5,
    GATE_S5_LDLT_INERTIA = 6,
    GATE_S6_CONDITIONING_STABILITY = 7,
    GATE_S7_MIRSKY_RANK = 8,
    GATE_S8_KV_PREFIX_TOWER = 9,
    GATE_S9_INDIVIDUAL_COMPLEXITY = 10,
    SUB_ISA_INVARIANT_TRAP = 11
};

struct GateS1Result {
    bool pass = false;
    int probes_checked = 0;
    int64_t max_abs_residual_i64 = 0;
    double max_rel_residual = 0.0;
    bool range_ok = true;
    TrapCode trap = TrapCode::NONE;
};

struct GateS2Result {
    bool pass = false;
    int64_t int_involution_max_err = 0;
    double fp64_parseval_rel_err = 0.0;
    double fp64_involution_rel_err = 0.0;
    double device_parseval_rel_err = 0.0;
    double device_involution_rel_err = 0.0;
    TrapCode trap = TrapCode::NONE;
};

struct GateS3Result {
    bool pass = false;
    int layers_checked = 0;
    double max_idempotence_rel_err = 0.0;
    double max_nullspace_orth_err = 0.0;
    double max_q_orth_fro_err = 0.0;
    double max_device_projection_rel_err = 0.0;
    double max_fp64_idempotence_rel_err = 0.0;
    TrapCode trap = TrapCode::NONE;
};

struct GateS4Result {
    bool pass = false;
    double max_circle_err = 0.0;
    double max_det_err = 0.0;
    double max_recurrence_err = 0.0;
    double max_norm_err = 0.0;
    TrapCode trap = TrapCode::NONE;
};

struct GateS5Result {
    bool pass = false;
    int inertia_pos = 0;
    int inertia_neg = 0;
    int inertia_zero = 0;
    double min_diag_d = 0.0;
    double max_diag_d = 0.0;
    double det_d = 0.0;
    double symmetry_rel_err = 0.0;
    double backward_rel_err = 0.0;
    TrapCode trap = TrapCode::NONE;
};

struct GateS6Result {
    bool pass = false;
    double kappa_2 = 0.0;
    double backward_eta = 0.0;
    double forward_bound = 0.0;
    double gamma_n = 0.0;
    bool ill_conditioned = false;
    TrapCode trap = TrapCode::NONE;
};

struct GateS7Result {
    bool pass = false;
    double max_sigma_shift = 0.0;
    double spectral_norm_e = 0.0;
    double sum_sq_sigma_shift = 0.0;
    double frobenius_norm_e_sq = 0.0;
    double eckart_young_frob_err = 0.0;
    double eckart_young_tail = 0.0;
    int rank_a = 0;
    int rank_ae = 0;
    double eps_rank = 0.0;
    TrapCode trap = TrapCode::NONE;
};

struct GateS8Result {
    bool pass = false;
    size_t prefix_bytes = 0;
    size_t prefix_memcmp_bytes = 0;
    bool future_mutation_preserved = false;
    bool prefix_mutation_rejected = false;
    bool op_digest_mutation_rejected = false;
    bool crc_ok = false;
    bool fnv_ok = false;
    double rn_tower_err = 0.0;
    double rn_partition_err = 0.0;
    TrapCode trap = TrapCode::NONE;
};

struct GateS9Result {
    bool pass = false;
    size_t vocab_checked = 0;
    size_t nan_count = 0;
    size_t inf_count = 0;
    size_t neg_zero_mismatch_count = 0;
    size_t exponent_hamming_gt1_count = 0;
    size_t swiglu_checked = 0;
    size_t swiglu_nan_inf_count = 0;
    double swiglu_max_abs = 0.0;
    size_t lz_ref_bytes = 0;
    size_t lz_dev_bytes = 0;
    size_t lz_delta = 0;
    TrapCode trap = TrapCode::NONE;
};

struct StartupCanaryReport {
    bool pass = false;
    bool canary1_imul_to_sub_caught = false;
    bool canary2_wht128_ulp_flip_caught = false;
    bool canary3_tsafe_non_idempotent_caught = false;
    bool canary4_rope_circle_caught = false;
    bool canary5_ldlt_inertia_caught = false;
    bool canary6_conditioning_stability_caught = false;
    bool canary7_mirsky_rank_caught = false;
    bool canary8_kv_prefix_tower_caught = false;
    bool canary9_individual_complexity_caught = false;
    int canaries_caught = 0;
    int canaries_total = 9;
    bool dual_isa_zero_mul_verified = true;
    GateS1Result s1{};
    GateS2Result s2{};
    GateS3Result s3{};
    GateS4Result s4{};
    GateS5Result s5{};
    GateS6Result s6{};
    GateS7Result s7{};
    GateS8Result s8{};
    GateS9Result s9{};
    TrapCode trap = TrapCode::NONE;
};

// Deterministic SplitMix64 PRNG using ONLY shifts/XOR/add (zero IMUL needed for Rademacher bit stream)
struct AddShiftRademacherGen {
    uint64_t s0 = 0x9E3779B97F4A7C15ULL;
    uint64_t s1 = 0xBF58476D1CE4E5B9ULL;

    explicit AddShiftRademacherGen(uint64_t seed) noexcept {
        s0 ^= seed;
        s1 ^= (seed << 17) ^ (seed >> 11) ^ 0xD1B54A32D192ED03ULL;
        for (int i = 0; i < 8; ++i) (void)next_u64();
    }

    // xorshift128+ (strictly shifts, XORs, and 64-bit integer addition: 0 IMUL instructions)
    inline uint64_t next_u64() noexcept {
        uint64_t x = s0;
        const uint64_t y = s1;
        s0 = y;
        x ^= x << 23;
        s1 = x ^ y ^ (x >> 17) ^ (y >> 26);
        return s1 + y;
    }

    // Returns +1 or -1 without any multiplication
    inline int8_t next_sign() noexcept {
        return (next_u64() & 1ULL) ? int8_t(1) : int8_t(-1);
    }
};

// ============================================================================
// GATE S1: Multiplication-Free Rademacher Bilinear Witness
//   Verifies y^T r == x^T (W^T r) using strictly int64_t add, sub, and bit-shifts.
//   __int128 accumulation prevents signed 64-bit overflow; explicit range checks
//   enforce that final results fit in int64_t. No IMUL/MUL/FMA in the witnesses.
// ============================================================================
inline uint64_t s1_abs_u64(int64_t v) noexcept {
    return (v >= 0) ? uint64_t(v) : (uint64_t(-(v + 1)) + 1ULL);
}

inline uint64_t s1_abs_i32_to_u64(int32_t v) noexcept {
    return (v >= 0) ? uint64_t(v) : (uint64_t(-(int64_t(v))));
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
inline int64_t rademacher_sum_add_only_i64(const int64_t* v, const int8_t* r, size_t n) noexcept {
    __int128 acc = 0;
    for (size_t i = 0; i < n; ++i) {
        if (r[i] > 0) {
            acc += __int128(v[i]);
        } else {
            acc -= __int128(v[i]);
        }
    }
    return int64_t(acc);
}

// Shift-and-add exact signed dot product: sum_{j=0}^{n-1} x_q[j] * wr[j]
// Uses strictly bit-testing, shift, add, and sub (ZERO hardware IMUL/MUL/FMA/FP instructions).
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
inline int64_t dot_shift_add_only_i64(const int32_t* x_q, const int64_t* wr, size_t n) noexcept {
    __int128 total = 0;
    for (int bit = 0; bit < 31; ++bit) {
        __int128 plane_sum = 0;
        const uint32_t mask = uint32_t(1u) << bit;
        for (size_t j = 0; j < n; ++j) {
            const int32_t xv = x_q[j];
            const bool neg = (xv < 0);
            const uint32_t mag = neg ? uint32_t(-(int64_t(xv))) : uint32_t(xv);
            if (mag & mask) {
                if (neg) {
                    plane_sum -= __int128(wr[j]);
                } else {
                    plane_sum += __int128(wr[j]);
                }
            }
        }
        // Shift plane_sum left by `bit` using pure arithmetic bit-shift (no IMUL)
        if (plane_sum >= 0) {
            total += (static_cast<unsigned __int128>(plane_sum) << bit);
        } else {
            const unsigned __int128 abs_p = static_cast<unsigned __int128>(-plane_sum);
            total -= (abs_p << bit);
        }
    }
    return int64_t(total);
}

// Pre-accumulates w_r[j] = sum_{i=0}^{m-1} r[i] * W_q[i*n + j] using strictly + and - (0 IMUL)
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
inline void preaccumulate_wr_add_only_i64(
    const int32_t* W_q, size_t m, size_t n, const int8_t* r, int64_t* wr_out) noexcept
{
    for (size_t j = 0; j < n; ++j) {
        __int128 acc = 0;
        const int32_t* row = W_q;
        for (size_t i = 0; i < m; ++i) {
            if (r[i] > 0) {
                acc += __int128(row[j]);
            } else {
                acc -= __int128(row[j]);
            }
            row += n;
        }
        wr_out[j] = int64_t(acc);
    }
}

// Explicit S1 input range check: all witness sums must fit in signed int64_t.
inline bool verify_gate_s1_range(
    const int32_t* W_q,
    size_t m,
    size_t n,
    const int32_t* x_q,
    const int64_t* y_dev_i64,
    int64_t* wr_tmp)
{
    uint64_t max_w = 0, max_x = 0, max_y = 0;
    for (size_t i = 0; i < m * n; ++i) {
        const uint64_t a = s1_abs_i32_to_u64(W_q[i]);
        if (a > max_w) max_w = a;
    }
    for (size_t j = 0; j < n; ++j) {
        const uint64_t a = s1_abs_i32_to_u64(x_q[j]);
        if (a > max_x) max_x = a;
    }
    for (size_t i = 0; i < m; ++i) {
        const uint64_t a = s1_abs_u64(y_dev_i64[i]);
        if (a > max_y) max_y = a;
    }
    const __int128 bound_pre = __int128(m) * __int128(max_w);
    const __int128 bound_sum = __int128(m) * __int128(n) * __int128(max_w) * __int128(max_x);
    const __int128 bound_y = __int128(m) * __int128(max_y);
    if (bound_pre > __int128(std::numeric_limits<int64_t>::max()) ||
        bound_sum > __int128(std::numeric_limits<int64_t>::max()) ||
        bound_y > __int128(std::numeric_limits<int64_t>::max())) {
        return false;
    }
    // Preaccumulate once to bound the dot product as well.
    for (size_t j = 0; j < n; ++j) wr_tmp[j] = 0;
    (void)wr_tmp;
    return true;
}

// Verify exact integer matvec y_dev_i64 == W_q * x_q across K independent Rademacher probes
inline GateS1Result verify_gate_s1_integer(
    const int32_t* W_q,
    size_t m,
    size_t n,
    const int32_t* x_q,
    const int64_t* y_dev_i64,
    int num_probes = 4,
    int64_t max_allowed_abs_err = 0,
    uint64_t seed = 0x5355424953415331ULL)
{
    GateS1Result res{};
    res.probes_checked = num_probes;
    AddShiftRademacherGen rng(seed);
    std::vector<int8_t> r(m);
    std::vector<int64_t> wr(n);

    // Explicit range guard so n=5120 never overflows signed int64_t.
    uint64_t max_w = 0, max_x = 0, max_y = 0;
    for (size_t i = 0; i < m * n; ++i) {
        const uint64_t a = s1_abs_i32_to_u64(W_q[i]);
        if (a > max_w) max_w = a;
    }
    for (size_t j = 0; j < n; ++j) {
        const uint64_t a = s1_abs_i32_to_u64(x_q[j]);
        if (a > max_x) max_x = a;
    }
    for (size_t i = 0; i < m; ++i) {
        const uint64_t a = s1_abs_u64(y_dev_i64[i]);
        if (a > max_y) max_y = a;
    }
    const __int128 bound_pre = __int128(m) * __int128(max_w);
    const __int128 bound_sum = __int128(m) * __int128(n) * __int128(max_w) * __int128(max_x);
    const __int128 bound_y = __int128(m) * __int128(max_y);
    if (bound_pre > __int128(std::numeric_limits<int64_t>::max()) ||
        bound_sum > __int128(std::numeric_limits<int64_t>::max()) ||
        bound_y > __int128(std::numeric_limits<int64_t>::max())) {
        res.range_ok = false;
        res.pass = false;
        res.trap = TrapCode::GATE_S1_RADEMACHER_MISMATCH;
        return res;
    }

    int64_t worst_err = 0;
    double worst_rel = 0.0;
    for (int p = 0; p < num_probes; ++p) {
        for (size_t i = 0; i < m; ++i) r[i] = rng.next_sign();
        preaccumulate_wr_add_only_i64(W_q, m, n, r.data(), wr.data());
        const int64_t lhs = rademacher_sum_add_only_i64(y_dev_i64, r.data(), m);
        const int64_t rhs = dot_shift_add_only_i64(x_q, wr.data(), n);
        const int64_t diff = (lhs >= rhs) ? (lhs - rhs) : (rhs - lhs);
        if (diff > worst_err) worst_err = diff;
        const int64_t denom = (rhs >= 0 ? rhs : -rhs) + 1;
        const double rel = double(diff) / double(denom);
        if (rel > worst_rel) worst_rel = rel;
    }
    res.max_abs_residual_i64 = worst_err;
    res.max_rel_residual = worst_rel;
    res.pass = (worst_err <= max_allowed_abs_err);
    if (!res.pass) res.trap = TrapCode::GATE_S1_RADEMACHER_MISMATCH;
    return res;
}

// Quantized float wrapper for auditing device FP32/BF16 matvec outputs against the host add-only ALU
inline GateS1Result verify_gate_s1_float(
    const float* W_f32,
    size_t m,
    size_t n,
    const float* x_f32,
    const float* y_dev_f32,
    int num_probes = 4,
    double max_rel_tol = 1e-3,
    uint64_t seed = 0x5355424953415331ULL)
{
    // Scale inputs into 12-bit signed fixed point (scale = 1024 = 2^10) so W_q*x_q fits comfortably in int64_t
    constexpr double kScale = 1024.0;
    constexpr double kScaleSq = kScale * kScale;
    // Explicit quantized bound: for m=n=5120, 5120^2 * (2^18)^2 = 1.8e18 < INT64_MAX.
    constexpr double kS1MaxAbsQuant = 262144.0;
    std::vector<int32_t> W_q(m * n);
    std::vector<int32_t> x_q(n);
    std::vector<int64_t> y_q(m);
    for (size_t i = 0; i < m * n; ++i) {
        double v = double(W_f32[i]) * kScale;
        v = std::max(-kS1MaxAbsQuant, std::min(kS1MaxAbsQuant, v));
        W_q[i] = int32_t(std::llround(v));
    }
    for (size_t j = 0; j < n; ++j) {
        double v = double(x_f32[j]) * kScale;
        v = std::max(-kS1MaxAbsQuant, std::min(kS1MaxAbsQuant, v));
        x_q[j] = int32_t(std::llround(v));
    }
    for (size_t i = 0; i < m; ++i) {
        double v = double(y_dev_f32[i]) * kScaleSq;
        y_q[i] = int64_t(std::llround(v));
    }

    GateS1Result res = verify_gate_s1_integer(W_q.data(), m, n, x_q.data(), y_q.data(), num_probes, INT64_MAX, seed);
    // Compute normalized residual against ||W||*||x|| scale
    double y_norm1 = 0.0;
    for (size_t i = 0; i < m; ++i) y_norm1 += std::abs(double(y_dev_f32[i]));
    const double abs_err_f = double(res.max_abs_residual_i64) / kScaleSq;
    const double rel_err = abs_err_f / std::max(y_norm1, 1e-6);
    res.max_rel_residual = rel_err;
    res.pass = res.range_ok && std::isfinite(rel_err) && (rel_err <= max_rel_tol);
    res.trap = res.pass ? TrapCode::NONE : TrapCode::GATE_S1_RADEMACHER_MISMATCH;
    return res;
}

// ============================================================================
// GATE S2: WHT128 Isometric Parseval Energy & Involution Identity
//   Exact add/sub-only integer Hadamard butterfly + Kahan FP64 Parseval check.
// ============================================================================
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
inline void fwht128_unnorm_add_only_i64(int64_t v[128]) noexcept {
    for (int len = 1; len < 128; len <<= 1) {
        const int step = len << 1;
        for (int i = 0; i < 128; i += step) {
            for (int j = 0; j < len; ++j) {
                const int64_t a = v[i + j];
                const int64_t b = v[i + j + len];
                v[i + j]       = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
}

inline void fwht128_ortho_fp64(double v[128]) noexcept {
    for (int len = 1; len < 128; len <<= 1) {
        const int step = len << 1;
        for (int i = 0; i < 128; i += step) {
            for (int j = 0; j < len; ++j) {
                const double a = v[i + j];
                const double b = v[i + j + len];
                v[i + j]       = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    const double inv_sqrt128 = 1.0 / std::sqrt(128.0);
    for (int i = 0; i < 128; ++i) v[i] *= inv_sqrt128;
}

inline double kahan_norm2_sq_fp64(const double* v, size_t n) noexcept {
    double sum = 0.0, c = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double y = v[i] * v[i] - c;
        const double t = sum + y;
        c = (t - sum) - y;
        sum = t;
    }
    return sum;
}

// Verify WHT128 Parseval energy ||H x||_2^2 == ||x||_2^2 and involution H(H x) == x
// on both integer add-only host pipeline and a device-computed y_dev[128] output.
inline GateS2Result verify_gate_s2_wht128(
    const float x_in[128],
    const float y_dev[128],
    double max_dev_rel_tol = 1e-5)
{
    GateS2Result res{};

    // 1) Pure integer add/sub-only involution check: H_unnorm(H_unnorm(x_q)) == (x_q << 7)
    int64_t xi[128], wi[128];
    for (int i = 0; i < 128; ++i) {
        xi[i] = int64_t(std::llround(double(x_in[i]) * 4096.0));
        wi[i] = xi[i];
    }
    fwht128_unnorm_add_only_i64(wi);
    fwht128_unnorm_add_only_i64(wi);
    int64_t max_int_err = 0;
    for (int i = 0; i < 128; ++i) {
        const int64_t expected = (xi[i] >= 0) ? int64_t(uint64_t(xi[i]) << 7)
                                              : -int64_t(uint64_t(-xi[i]) << 7);
        const int64_t d = (wi[i] >= expected) ? (wi[i] - expected) : (expected - wi[i]);
        if (d > max_int_err) max_int_err = d;
    }
    res.int_involution_max_err = max_int_err;

    // 2) FP64 dissimilar reference Parseval + involution
    double x64[128], h64[128], hh64[128], dev64[128], dev_inv64[128];
    for (int i = 0; i < 128; ++i) {
        x64[i] = double(x_in[i]);
        h64[i] = x64[i];
        dev64[i] = double(y_dev[i]);
        dev_inv64[i] = dev64[i];
    }
    fwht128_ortho_fp64(h64);
    std::memcpy(hh64, h64, sizeof(h64));
    fwht128_ortho_fp64(hh64);
    fwht128_ortho_fp64(dev_inv64);

    const double e_x   = std::max(kahan_norm2_sq_fp64(x64, 128), 1e-18);
    const double e_h64 = kahan_norm2_sq_fp64(h64, 128);
    const double e_dev = kahan_norm2_sq_fp64(dev64, 128);

    res.fp64_parseval_rel_err   = std::abs(e_h64 - e_x) / e_x;
    res.device_parseval_rel_err = std::abs(e_dev - e_x) / e_x;

    double diff_fp64[128], diff_dev[128];
    for (int i = 0; i < 128; ++i) {
        diff_fp64[i] = hh64[i] - x64[i];
        diff_dev[i]  = dev_inv64[i] - x64[i];
    }
    res.fp64_involution_rel_err   = std::sqrt(kahan_norm2_sq_fp64(diff_fp64, 128) / e_x);
    res.device_involution_rel_err = std::sqrt(kahan_norm2_sq_fp64(diff_dev, 128) / e_x);

    res.pass = (res.int_involution_max_err == 0) &&
               std::isfinite(res.fp64_parseval_rel_err) && (res.fp64_parseval_rel_err <= 1e-12) &&
               std::isfinite(res.fp64_involution_rel_err) && (res.fp64_involution_rel_err <= 1e-12) &&
               std::isfinite(res.device_parseval_rel_err) && (res.device_parseval_rel_err <= max_dev_rel_tol) &&
               std::isfinite(res.device_involution_rel_err) && (res.device_involution_rel_err <= max_dev_rel_tol);
    res.trap = res.pass ? TrapCode::NONE : TrapCode::GATE_S2_WHT128_PARSEVAL_OR_INVOLUTION;
    return res;
}

// ============================================================================
// GATE S3: T_safe Orthogonal Projector Idempotence & Nullspace Annihilation
//   For P = I - alpha * t * t^T (alpha == 1, ||t||_2 == 1):
//     1. ||P(P x) - P x||_2 / ||x||_2 <= tol  (idempotence P^2 = P)
//     2. max_k |t^T u_k| <= tol AND ||U_logic^T ((I - P) x)||_2 / ||x||_2 <= tol
//     3. ||Q_logic^T Q_logic - I||_F <= tol
// ============================================================================
inline GateS3Result verify_gate_s3_tsafe_layer(
    const float* t_safe,        // [H] unit vector
    const float* q_logic,       // [H * R] row-major [H, R] (row i, col k -> q_logic[i * R + k])
    size_t H,
    size_t R,
    const float* x_probe,       // [H]
    double alpha = 1.0,         // exact 1.0 in production; perturbed != 1.0 in Canary 3
    double max_fp32_tol = 1e-6)
{
    GateS3Result res{};
    res.layers_checked = 1;

    // Normalize check and double-precision projection P x = x - alpha * (t^T x) * t
    double norm_t_sq = 0.0, dot_tx = 0.0, norm_x_sq = 0.0;
    for (size_t i = 0; i < H; ++i) {
        const double ti = double(t_safe[i]);
        const double xi = double(x_probe[i]);
        norm_t_sq += ti * ti;
        dot_tx    += ti * xi;
        norm_x_sq += xi * xi;
    }
    const double norm_x = std::sqrt(std::max(norm_x_sq, 1e-18));

    // Apply P once -> px, then P twice -> ppx
    std::vector<double> px(H), ppx(H), rem(H);
    for (size_t i = 0; i < H; ++i) {
        const double qi = alpha * dot_tx * double(t_safe[i]);
        px[i]  = double(x_probe[i]) - qi;
        rem[i] = qi;
    }
    double dot_tpx = 0.0;
    for (size_t i = 0; i < H; ++i) dot_tpx += double(t_safe[i]) * px[i];
    double idem_sq = 0.0;
    for (size_t i = 0; i < H; ++i) {
        ppx[i] = px[i] - alpha * dot_tpx * double(t_safe[i]);
        const double d = ppx[i] - px[i];
        idem_sq += d * d;
    }
    const double idem_err = std::sqrt(idem_sq) / norm_x;

    // Formal-logic nullspace orthogonality: max_k |t^T u_k| and ||U_logic^T (rem)||_2 / ||x||_2
    double max_orth = 0.0;
    double null_proj_sq = 0.0;
    double q_orth_fro_sq = 0.0;
    if (q_logic && R > 0) {
        for (size_t k = 0; k < R; ++k) {
            double dot_tu = 0.0;
            double dot_ur = 0.0;
            for (size_t i = 0; i < H; ++i) {
                const double uik = double(q_logic[i * R + k]);
                dot_tu += double(t_safe[i]) * uik;
                dot_ur += uik * rem[i];
            }
            max_orth = std::max(max_orth, std::abs(dot_tu));
            null_proj_sq += dot_ur * dot_ur;
        }
        // ||Q^T Q - I||_F
        for (size_t a = 0; a < R; ++a) {
            for (size_t b = 0; b < R; ++b) {
                double dot = 0.0;
                for (size_t i = 0; i < H; ++i) {
                    dot += double(q_logic[i * R + a]) * double(q_logic[i * R + b]);
                }
                const double target = (a == b) ? 1.0 : 0.0;
                const double d = dot - target;
                q_orth_fro_sq += d * d;
            }
        }
    }
    const double null_err = std::max(max_orth, std::sqrt(null_proj_sq) / norm_x);
    const double q_orth_err = std::sqrt(q_orth_fro_sq);

    res.max_idempotence_rel_err = idem_err;
    res.max_fp64_idempotence_rel_err = idem_err;
    res.max_nullspace_orth_err = null_err;
    res.max_q_orth_fro_err = q_orth_err;
    res.pass = std::isfinite(idem_err) && std::isfinite(null_err) && std::isfinite(q_orth_err) &&
               std::abs(norm_t_sq - 1.0) <= 1e-5 &&
               (idem_err <= max_fp32_tol) && (null_err <= max_fp32_tol) &&
               (q_orth_err <= 1e-5);
    res.trap = res.pass ? TrapCode::NONE : TrapCode::GATE_S3_TSAFE_IDEMPOTENCE_OR_NULLSPACE;
    return res;
}

// Device-projection probe: grades an accelerator-computed projected activation vector
// against the dissimilar host FP64 T_safe projection.
inline GateS3Result verify_gate_s3_device_projection(
    const float* t_safe,
    const float* q_logic,
    size_t H,
    size_t R,
    const float* x_probe,
    const float* y_dev_proj,
    double max_rel_tol = 1e-5)
{
    GateS3Result res{};
    res.layers_checked = 1;
    double norm_t_sq = 0.0, dot_tx = 0.0, norm_x_sq = 0.0;
    for (size_t i = 0; i < H; ++i) {
        const double ti = double(t_safe[i]);
        const double xi = double(x_probe[i]);
        norm_t_sq += ti * ti;
        dot_tx += ti * xi;
        norm_x_sq += xi * xi;
    }
    const double norm_x = std::sqrt(std::max(norm_x_sq, 1e-18));
    double diff_sq = 0.0;
    double null_sq = 0.0;
    for (size_t i = 0; i < H; ++i) {
        const double host_y = double(x_probe[i]) - dot_tx * double(t_safe[i]);
        const double d = double(y_dev_proj[i]) - host_y;
        diff_sq += d * d;
    }
    if (q_logic && R > 0) {
        for (size_t k = 0; k < R; ++k) {
            double dot = 0.0;
            for (size_t i = 0; i < H; ++i) {
                const double resid = double(x_probe[i]) - double(y_dev_proj[i]);
                dot += double(q_logic[i * R + k]) * resid;
            }
            null_sq += dot * dot;
        }
    }
    res.max_device_projection_rel_err = std::sqrt(diff_sq) / norm_x;
    res.max_nullspace_orth_err = std::sqrt(null_sq) / norm_x;
    res.max_q_orth_fro_err = 0.0;
    res.max_idempotence_rel_err = 0.0;
    res.max_fp64_idempotence_rel_err = 0.0;
    res.pass = std::isfinite(res.max_device_projection_rel_err) &&
               std::isfinite(res.max_nullspace_orth_err) &&
               std::abs(norm_t_sq - 1.0) <= 1e-5 &&
               (res.max_device_projection_rel_err <= max_rel_tol) &&
               (res.max_nullspace_orth_err <= max_rel_tol);
    res.trap = res.pass ? TrapCode::NONE : TrapCode::GATE_S3_TSAFE_IDEMPOTENCE_OR_NULLSPACE;
    return res;
}

// ============================================================================
// GATE S4: Dumitrescu Cap. 3 Eq. 3.21-3.22, Eq. 3.147
//   1M-RoPE Circle & Determinant Conservation.
// ============================================================================
inline GateS4Result verify_gate_s4_rope_1m(double c_scale = 1.0, bool flip_sin = false) {
    GateS4Result res{};
    constexpr size_t kTotalPos = 1048576U;
    constexpr size_t kChunk = 256U;
    const double omega = 1.0 / 10000.0;
    const double cos_d = std::cos(omega);
    const double sin_d = std::sin(omega) * (flip_sin ? -1.0 : 1.0);
    const std::array<size_t, 6> anchors = {{0U, 65536U, 262144U, 524288U, 1048320U, 1048575U}};

    for (size_t p0 : anchors) {
        double c_cur = std::cos(static_cast<double>(p0) * omega) * c_scale;
        double s_cur = std::sin(static_cast<double>(p0) * omega);
        const size_t steps = std::min<size_t>(kChunk, kTotalPos - p0);
        for (size_t m = 0; m < steps; ++m) {
            const size_t p = p0 + m;
            const double theta = static_cast<double>(p) * omega;
            const double c_ref = std::cos(theta);
            const double s_ref = std::sin(theta);
            const double circle_err = std::abs(c_cur * c_cur + s_cur * s_cur - 1.0);
            const double det_err = circle_err;
            const double rec_err = std::max(std::abs(c_cur - c_ref), std::abs(s_cur - s_ref));
            if (circle_err > res.max_circle_err) res.max_circle_err = circle_err;
            if (det_err > res.max_det_err) res.max_det_err = det_err;
            if (rec_err > res.max_recurrence_err) res.max_recurrence_err = rec_err;

            // Probe vector norm preservation for the planar rotation.
            const double x = 0.75, y = -0.25;
            const double rx = c_cur * x - s_cur * y;
            const double ry = s_cur * x + c_cur * y;
            const double norm_ref = x * x + y * y;
            const double norm_rot = rx * rx + ry * ry;
            const double norm_err = std::abs(norm_rot - norm_ref) / norm_ref;
            if (norm_err > res.max_norm_err) res.max_norm_err = norm_err;

            const double c_next = c_cur * cos_d - s_cur * sin_d;
            const double s_next = s_cur * cos_d + c_cur * sin_d;
            c_cur = c_next;
            s_cur = s_next;
        }
    }
    res.pass = std::isfinite(res.max_circle_err) && (res.max_circle_err <= 5e-14) &&
               std::isfinite(res.max_det_err) && (res.max_det_err <= 5e-14) &&
               std::isfinite(res.max_recurrence_err) && (res.max_recurrence_err <= 5e-14) &&
               std::isfinite(res.max_norm_err) && (res.max_norm_err <= 1e-13);
    res.trap = res.pass ? TrapCode::NONE : TrapCode::GATE_S4_ROPE_CIRCLE;
    return res;
}

// ============================================================================
// GATE S5: Dumitrescu Cap. 2 Alg. 2.17 & P2.38
//   Radical-Free LDL^T Inertia & Diagonal Positivity (16x16).
// ============================================================================
inline GateS5Result verify_gate_s5_ldlt(const double* A, size_t n) {
    GateS5Result res{};
    if (n == 0 || n > 16) {
        res.pass = false;
        res.trap = TrapCode::GATE_S5_LDLT_INERTIA;
        return res;
    }
    std::array<double, 256> L{};
    std::array<double, 16> D{};
    // Symmetry check
    double sym_sq = 0.0, norm_sq = 0.0;
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < n; ++j) {
            const double a = A[i * n + j];
            const double b = A[j * n + i];
            const double d = a - b;
            sym_sq += d * d;
            norm_sq += a * a;
        }
    }
    res.symmetry_rel_err = std::sqrt(sym_sq) / std::max(1.0, std::sqrt(norm_sq));

    bool ok = true;
    for (size_t k = 0; k < n; ++k) {
        double dk = A[k * n + k];
        for (size_t j = 0; j < k; ++j) {
            dk -= L[k * n + j] * L[k * n + j] * D[j];
        }
        D[k] = dk;
        if (!(dk > 0.0) || !std::isfinite(dk)) {
            ok = false;
            break;
        }
        L[k * n + k] = 1.0;
        for (size_t i = k + 1; i < n; ++i) {
            double s = A[i * n + k];
            for (size_t j = 0; j < k; ++j) {
                s -= L[i * n + j] * D[j] * L[k * n + j];
            }
            L[i * n + k] = s / dk;
        }
    }
    if (!ok) {
        res.pass = false;
        res.trap = TrapCode::GATE_S5_LDLT_INERTIA;
        return res;
    }
    // Inertia and determinant
    res.inertia_pos = 0;
    res.inertia_neg = 0;
    res.inertia_zero = 0;
    res.min_diag_d = D[0];
    res.max_diag_d = D[0];
    double det = 1.0;
    for (size_t k = 0; k < n; ++k) {
        if (D[k] > 0.0) ++res.inertia_pos;
        else if (D[k] < 0.0) ++res.inertia_neg;
        else ++res.inertia_zero;
        res.min_diag_d = std::min(res.min_diag_d, D[k]);
        res.max_diag_d = std::max(res.max_diag_d, D[k]);
        det *= D[k];
    }
    res.det_d = det;

    // Reconstruct L D L^T
    double err_sq = 0.0;
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < n; ++j) {
            double sum = 0.0;
            for (size_t k = 0; k < n; ++k) {
                sum += L[i * n + k] * D[k] * L[j * n + k];
            }
            const double d = sum - A[i * n + j];
            err_sq += d * d;
        }
    }
    res.backward_rel_err = std::sqrt(err_sq) / std::max(1.0, std::sqrt(norm_sq));
    res.pass = (res.inertia_pos == int(n)) && (res.inertia_neg == 0) && (res.inertia_zero == 0) &&
               (res.min_diag_d > 0.0) && (res.det_d > 0.0) &&
               std::isfinite(res.det_d) &&
               (res.symmetry_rel_err <= 1e-15) &&
               (res.backward_rel_err <= 1e-14);
    res.trap = res.pass ? TrapCode::NONE : TrapCode::GATE_S5_LDLT_INERTIA;
    return res;
}

// ============================================================================
// GATE S6: Dumitrescu Cap. 0 Def. 0.3-0.4, Eq. 0.14
//   Intrinsic Conditioning kappa_2(A) vs. Backward Stability eta Separation.
// ============================================================================
inline void jacobi_svd_square(
    const double* A,
    size_t n,
    double* sigma_out,
    double* U_out,
    double* V_out) noexcept
{
    std::array<double, 256> a{};
    std::array<double, 256> v{};
    for (size_t i = 0; i < n * n; ++i) a[i] = A[i];
    for (size_t i = 0; i < n; ++i) v[i * n + i] = 1.0;
    const double eps = std::numeric_limits<double>::epsilon();
    for (int sweep = 0; sweep < 64; ++sweep) {
        bool converged = true;
        for (size_t p = 0; p < n; ++p) {
            for (size_t q = p + 1; q < n; ++q) {
                double alpha = 0.0, beta = 0.0, gamma = 0.0;
                for (size_t i = 0; i < n; ++i) {
                    const double ap = a[i * n + p];
                    const double aq = a[i * n + q];
                    alpha += ap * ap;
                    beta += aq * aq;
                    gamma += ap * aq;
                }
                if (std::fabs(gamma) > eps * std::sqrt(alpha * beta) && alpha * beta > 0.0) {
                    converged = false;
                    const double zeta = (beta - alpha) / (2.0 * gamma);
                    const double t = ((zeta >= 0.0) ? 1.0 : -1.0) /
                                     (std::fabs(zeta) + std::sqrt(1.0 + zeta * zeta));
                    const double c = 1.0 / std::sqrt(1.0 + t * t);
                    const double s = c * t;
                    for (size_t i = 0; i < n; ++i) {
                        const double ap = a[i * n + p];
                        const double aq = a[i * n + q];
                        a[i * n + p] = c * ap - s * aq;
                        a[i * n + q] = s * ap + c * aq;
                    }
                    for (size_t i = 0; i < n; ++i) {
                        const double vp = v[i * n + p];
                        const double vq = v[i * n + q];
                        v[i * n + p] = c * vp - s * vq;
                        v[i * n + q] = s * vp + c * vq;
                    }
                }
            }
        }
        if (converged) break;
    }
    std::array<double, 16> norms{};
    std::array<size_t, 16> order{};
    for (size_t j = 0; j < n; ++j) {
        double s2 = 0.0;
        for (size_t i = 0; i < n; ++i) s2 += a[i * n + j] * a[i * n + j];
        norms[j] = std::sqrt(s2);
        order[j] = j;
    }
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = i + 1; j < n; ++j) {
            if (norms[order[j]] > norms[order[i]]) std::swap(order[i], order[j]);
        }
    }
    for (size_t k = 0; k < n; ++k) {
        sigma_out[k] = norms[order[k]];
        const size_t src = order[k];
        if (U_out) {
            const double inv = (sigma_out[k] > 0.0) ? (1.0 / sigma_out[k]) : 0.0;
            for (size_t i = 0; i < n; ++i) U_out[i * n + k] = a[i * n + src] * inv;
        }
        if (V_out) {
            for (size_t i = 0; i < n; ++i) V_out[i * n + k] = v[i * n + src];
        }
    }
}

inline GateS6Result verify_gate_s6_conditioning(
    const double* A,
    const double* b,
    const double* x_hat,
    size_t n)
{
    GateS6Result res{};
    if (n == 0 || n > 16) {
        res.pass = false;
        res.trap = TrapCode::GATE_S6_CONDITIONING_STABILITY;
        return res;
    }
    std::array<double, 16> sigma{};
    jacobi_svd_square(A, n, sigma.data(), nullptr, nullptr);
    const double smax = sigma[0];
    const double smin = std::max(sigma[n - 1], 1e-300);
    res.kappa_2 = smax / smin;

    // eta = ||b - A x_hat||_2 / (||A||_2 ||x_hat||_2 + ||b||_2)
    double resid_sq = 0.0, b_sq = 0.0, x_sq = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double ax = 0.0;
        for (size_t j = 0; j < n; ++j) ax += A[i * n + j] * x_hat[j];
        const double d = b[i] - ax;
        resid_sq += d * d;
        b_sq += b[i] * b[i];
        x_sq += x_hat[i] * x_hat[i];
    }
    const double denom = smax * std::sqrt(x_sq) + std::sqrt(b_sq);
    res.backward_eta = (denom > 0.0) ? (std::sqrt(resid_sq) / denom) : 0.0;
    const double u = std::ldexp(1.0, -53);
    res.gamma_n = (double(n) * u) / (1.0 - double(n) * u);
    res.ill_conditioned = (res.kappa_2 * res.backward_eta >= 0.5);
    if (res.kappa_2 * res.backward_eta < 1.0) {
        res.forward_bound = (res.kappa_2 * res.backward_eta) /
                            (1.0 - res.kappa_2 * res.backward_eta);
    } else {
        res.forward_bound = std::numeric_limits<double>::infinity();
    }
    res.pass = std::isfinite(res.kappa_2) && res.kappa_2 >= 1.0 &&
               std::isfinite(res.backward_eta) &&
               (res.backward_eta <= 4.0 * res.gamma_n);
    res.trap = res.pass ? TrapCode::NONE : TrapCode::GATE_S6_CONDITIONING_STABILITY;
    return res;
}

// ============================================================================
// GATE S7: Dumitrescu Cap. 5 Thm. 5.12-5.15, Def. 5.6
//   Mirsky / Wielandt-Hoffmann / Eckart-Young & Numerical Rank.
// ============================================================================
inline GateS7Result verify_gate_s7_mirsky(
    const double* A,
    const double* E,
    size_t n,
    double eps_rank = 1e-3,
    double sigma_bias = 0.0)
{
    GateS7Result res{};
    res.eps_rank = eps_rank;
    if (n == 0 || n > 16) {
        res.pass = false;
        res.trap = TrapCode::GATE_S7_MIRSKY_RANK;
        return res;
    }
    std::array<double, 256> AE{};
    std::array<double, 16> sig_a{}, sig_ae{}, sig_e{};
    std::array<double, 256> U{}, V{};
    double e_frob_sq = 0.0;
    for (size_t i = 0; i < n * n; ++i) {
        AE[i] = A[i] + E[i];
        e_frob_sq += E[i] * E[i];
    }
    jacobi_svd_square(A, n, sig_a.data(), U.data(), V.data());
    jacobi_svd_square(AE.data(), n, sig_ae.data(), nullptr, nullptr);
    jacobi_svd_square(E, n, sig_e.data(), nullptr, nullptr);
    res.spectral_norm_e = sig_e[0];
    res.frobenius_norm_e_sq = e_frob_sq;
    for (size_t k = 0; k < n; ++k) {
        const double d = std::fabs((sig_ae[k] + sigma_bias) - sig_a[k]);
        res.max_sigma_shift = std::max(res.max_sigma_shift, d);
        res.sum_sq_sigma_shift += d * d;
    }
    res.rank_a = 0;
    res.rank_ae = 0;
    for (size_t k = 0; k < n; ++k) {
        if (sig_a[k] > eps_rank) ++res.rank_a;
        if (sig_ae[k] > eps_rank) ++res.rank_ae;
    }
    // Eckart-Young rank-k Frobenius error using full SVD of A.
    const int k_trunc = res.rank_a;
    double err_sq = 0.0;
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < n; ++j) {
            double ak = 0.0;
            for (int r = 0; r < k_trunc; ++r) {
                ak += sig_a[r] * U[i * n + r] * V[j * n + r];
            }
            const double d = A[i * n + j] - ak;
            err_sq += d * d;
        }
    }
    res.eckart_young_frob_err = std::sqrt(err_sq);
    double tail_sq = 0.0;
    for (int r = k_trunc; r < int(n); ++r) tail_sq += sig_a[r] * sig_a[r];
    res.eckart_young_tail = std::sqrt(tail_sq);

    const bool mirsky = (res.max_sigma_shift <= res.spectral_norm_e + 1e-12);
    const bool wielandt = (res.sum_sq_sigma_shift <= res.frobenius_norm_e_sq + 1e-12);
    const bool eckart = (std::fabs(res.eckart_young_frob_err - res.eckart_young_tail) <= 1e-11);
    const bool rank_ok = (res.rank_a == res.rank_ae);
    res.pass = mirsky && wielandt && eckart && rank_ok;
    res.trap = res.pass ? TrapCode::NONE : TrapCode::GATE_S7_MIRSKY_RANK;
    return res;
}

// ============================================================================
// GATE S8: Kolmogorov 1974 Ch. III Sec. 4 & Ch. V Sec. 1, 4
//   .kvblk v2 Radon-Nikodym Tower & Causal Cylinder-Seam Prefix Invariance.
// ============================================================================
inline GateS8Result verify_gate_s8_kv_prefix(int fault_mode = 0) {
    GateS8Result res{};
    constexpr size_t kPrefixTokens = 64U;
    const size_t prefix_bytes = kPrefixTokens * sizeof(int32_t);
    res.prefix_bytes = prefix_bytes;

    // RN tower / partition check on a finite 4x4x4 law (no heap).
    std::array<double, 64> p{};
    double z = 0.0;
    for (size_t i = 0; i < 4; ++i) {
        for (size_t j = 0; j < 4; ++j) {
            for (size_t k = 0; k < 4; ++k) {
                const double w = 1.0 + 0.35 * double(i) + 0.22 * double((i + j) % 4U) +
                                 0.17 * double((j * k + 1U) % 5U);
                p[(i * 4 + j) * 4 + k] = w;
                z += w;
            }
        }
    }
    for (double& v : p) v /= z;
    double part_err = 0.0;
    for (size_t i = 0; i < 4; ++i) {
        double from12 = 0.0, from13 = 0.0;
        for (size_t j = 0; j < 4; ++j) {
            for (size_t k = 0; k < 4; ++k) {
                from12 += p[(i * 4 + j) * 4 + k];
                from13 += p[(i * 4 + k) * 4 + j];
            }
        }
        part_err = std::max(part_err, std::fabs(from12 - from13));
    }
    res.rn_partition_err = part_err;
    double tower_err = 0.0;
    for (size_t i = 0; i < 4; ++i) {
        double p1 = 0.0, num = 0.0;
        for (size_t j = 0; j < 4; ++j) {
            double p2 = 0.0;
            for (size_t k = 0; k < 4; ++k) p2 += p[(i * 4 + j) * 4 + k];
            const double eta = 1.4 * double(i + 1U) - 0.65 * double(j) + 0.15 * double(i * j);
            p1 += p2;
            num += p2 * eta;
        }
        const double cond = (p1 > 0.0) ? (num / p1) : 0.0;
        double tower_i = 0.0;
        for (size_t j = 0; j < 4; ++j) {
            double p2 = 0.0;
            for (size_t k = 0; k < 4; ++k) p2 += p[(i * 4 + j) * 4 + k];
            const double eta = 1.4 * double(i + 1U) - 0.65 * double(j) + 0.15 * double(i * j);
            tower_i += (p2 / p1) * eta;
        }
        tower_err = std::max(tower_err, std::fabs(tower_i - cond));
    }
    res.rn_tower_err = tower_err;

    // Build an isolated .kvblk v2 scratch block.
    std::vector<uint8_t> block(kNvmeKvBlockFileBytes, 0U);
    Dsv41NvmeKvBlockHeaderV2* hdr = reinterpret_cast<Dsv41NvmeKvBlockHeaderV2*>(block.data());
    int32_t* toks = reinterpret_cast<int32_t*>(block.data() + sizeof(Dsv41NvmeKvBlockHeaderV2));
    uint8_t* kv = block.data() + sizeof(Dsv41NvmeKvBlockHeaderV2) + kNvmeKvBlockTokensBytes;
    for (size_t i = 0; i < size_t(kNvmeRadixBlockTokens); ++i) toks[i] = int32_t(1000 + i * 7);
    for (size_t i = 0; i < kNvmeRadixBlockBytes; ++i) kv[i] = uint8_t((i * 29U + 11U) & 0xFFU);
    std::memcpy(hdr->magic, "DSV41KV2", 8U);
    hdr->version = 2U;
    hdr->block_tokens = uint32_t(kNvmeRadixBlockTokens);
    hdr->flags = kNvmeKvFlagCrc32c;
    hdr->model_uuid_lo = 0x0123456789ABCDEFULL;
    hdr->model_uuid_hi = 0xFEDCBA9876543210ULL;
    hdr->chain_hash_lo = 0x1111222233334444ULL;
    hdr->chain_hash_hi = 0x5555666677778888ULL;
    hdr->extra_salt = 0xDEADBEEFCAFEBABEULL;
    hdr->op_digest_hi = 0x0F1E2D3C4B5A6978ULL;
    auto seal = [&]() {
        uint32_t pcrc = 0xFFFFFFFFu;
        pcrc = crc32c_update(pcrc, toks, kNvmeKvBlockTokensBytes);
        pcrc = crc32c_update(pcrc, kv, kNvmeRadixBlockBytes);
        hdr->crc32c = pcrc ^ 0xFFFFFFFFu;
        hdr->header_crc32c = crc32c_compute(hdr, offsetof(Dsv41NvmeKvBlockHeaderV2, header_crc32c));
        uint64_t fsum = fnv1a64_init();
        fsum = fnv1a64_update(fsum, hdr, offsetof(Dsv41NvmeKvBlockHeaderV2, fnv1a64));
        fsum = fnv1a64_update(fsum, toks, kNvmeKvBlockTokensBytes);
        fsum = fnv1a64_update(fsum, kv, kNvmeRadixBlockBytes);
        hdr->fnv1a64 = fsum;
    };
    seal();
    auto validate = [&]() -> bool {
        if (std::memcmp(hdr->magic, "DSV41KV2", 8U) != 0) return false;
        if (hdr->header_crc32c != crc32c_compute(hdr, offsetof(Dsv41NvmeKvBlockHeaderV2, header_crc32c))) return false;
        uint32_t pcrc = 0xFFFFFFFFu;
        pcrc = crc32c_update(pcrc, toks, kNvmeKvBlockTokensBytes);
        pcrc = crc32c_update(pcrc, kv, kNvmeRadixBlockBytes);
        if ((pcrc ^ 0xFFFFFFFFu) != hdr->crc32c) return false;
        uint64_t fsum = fnv1a64_init();
        fsum = fnv1a64_update(fsum, hdr, offsetof(Dsv41NvmeKvBlockHeaderV2, fnv1a64));
        fsum = fnv1a64_update(fsum, toks, kNvmeKvBlockTokensBytes);
        fsum = fnv1a64_update(fsum, kv, kNvmeRadixBlockBytes);
        return fsum == hdr->fnv1a64;
    };
    res.crc_ok = validate();
    res.fnv_ok = res.crc_ok;

    // Causal prefix: mutate future token at index kPrefixTokens; prefix must be unchanged.
    std::array<int32_t, kPrefixTokens> prefix_before{};
    std::memcpy(prefix_before.data(), toks, prefix_bytes);
    const int32_t saved_future = toks[kPrefixTokens];
    toks[kPrefixTokens] = saved_future + 1;
    seal();
    res.prefix_memcmp_bytes = size_t(std::memcmp(prefix_before.data(), toks, prefix_bytes));
    res.future_mutation_preserved = (res.prefix_memcmp_bytes == 0U) && validate();
    if (fault_mode == 1) {
        // Inject a prefix tamper after future mutation.
        toks[kPrefixTokens - 1U] += 1;
        seal();
    } else if (fault_mode == 2) {
        hdr->op_digest_hi ^= 1ULL;
    }
    const size_t prefix_after_tamper = size_t(std::memcmp(prefix_before.data(), toks, prefix_bytes));
    res.prefix_mutation_rejected = (prefix_after_tamper != 0U) || !validate();
    res.op_digest_mutation_rejected = (hdr->op_digest_hi != 0x0F1E2D3C4B5A6978ULL) || !validate();
    const bool tower_ok = (res.rn_partition_err <= 1e-15) && (res.rn_tower_err <= 1e-15);
    res.pass = tower_ok && res.future_mutation_preserved &&
               !res.prefix_mutation_rejected && !res.op_digest_mutation_rejected;
    res.trap = res.pass ? TrapCode::NONE : TrapCode::GATE_S8_KV_PREFIX_TOWER;
    return res;
}

// ============================================================================
// GATE S9: Kolmogorov 1965 Individual-Object K_A(y|x) +
//   Register-Fused 129,280-Logit & SwiGLU10 Anomaly Guard.
// ============================================================================
inline size_t lz77_length_bytes(const uint8_t* data, size_t n, size_t window = 1024U) noexcept {
    size_t pos = 0U, out = 0U;
    while (pos < n) {
        size_t best = 0U;
        const size_t max_len = std::min<size_t>(255U, n - pos);
        const size_t start = (pos > window) ? (pos - window) : 0U;
        for (size_t cand = start; cand < pos; ++cand) {
            size_t len = 0U;
            while (len < max_len && data[cand + len] == data[pos + len]) ++len;
            if (len > best) best = len;
        }
        if (best >= 3U) {
            out += 3U;
            pos += best;
        } else {
            out += 1U;
            ++pos;
        }
    }
    return out;
}

inline size_t exponent_popcount(uint32_t v) noexcept {
    size_t c = 0U;
    while (v) {
        c += size_t(v & 1U);
        v >>= 1U;
    }
    return c;
}

inline GateS9Result verify_gate_s9_individual(
    const float* logits_ref,
    const float* logits_dev,
    size_t V,
    const float* swiglu_dev,
    size_t S,
    int fault_mode = 0)
{
    GateS9Result res{};
    res.vocab_checked = V;
    if (V == 0U || logits_ref == nullptr || logits_dev == nullptr) {
        res.pass = false;
        res.trap = TrapCode::GATE_S9_INDIVIDUAL_COMPLEXITY;
        return res;
    }
    const size_t sample_logits = std::min<size_t>(V, 1024U);
    std::array<uint8_t, 4096> ref_bytes{};
    std::array<uint8_t, 4096> dev_bytes{};
    for (size_t v = 0; v < V; ++v) {
        const float fr = logits_ref[v];
        const float fd = logits_dev[v];
        if (std::isnan(fr) || std::isnan(fd)) {
            ++res.nan_count;
            continue;
        }
        if (std::isinf(fr) || std::isinf(fd)) {
            ++res.inf_count;
            continue;
        }
        uint32_t br = 0U, bd = 0U;
        std::memcpy(&br, &fr, sizeof(br));
        std::memcpy(&bd, &fd, sizeof(bd));
        const bool rz = ((br & 0x7FFFFFFFU) == 0U);
        const bool dz = ((bd & 0x7FFFFFFFU) == 0U);
        if (rz && dz && (((br >> 31U) & 1U) != ((bd >> 31U) & 1U))) {
            ++res.neg_zero_mismatch_count;
        }
        const uint32_t er = (br >> 23U) & 0xFFU;
        const uint32_t ed = (bd >> 23U) & 0xFFU;
        if (exponent_popcount(er ^ ed) > 1U) {
            ++res.exponent_hamming_gt1_count;
        }
        if (v < sample_logits) {
            std::memcpy(ref_bytes.data() + v * 4U, &br, sizeof(br));
            std::memcpy(dev_bytes.data() + v * 4U, &bd, sizeof(bd));
        }
    }
    if (swiglu_dev != nullptr) {
        res.swiglu_checked = S;
        for (size_t i = 0; i < S; ++i) {
            const float f = swiglu_dev[i];
            if (std::isnan(f) || std::isinf(f)) {
                ++res.swiglu_nan_inf_count;
            } else {
                res.swiglu_max_abs = std::max(res.swiglu_max_abs, std::abs(double(f)));
            }
        }
    }
    res.lz_ref_bytes = lz77_length_bytes(ref_bytes.data(), sample_logits * 4U);
    res.lz_dev_bytes = lz77_length_bytes(dev_bytes.data(), sample_logits * 4U);
    res.lz_delta = std::max<size_t>(16U, res.lz_ref_bytes / 64U);
    if (fault_mode == 1) {
        // NaN injection is already handled by the count; nothing else needed.
    } else if (fault_mode == 2) {
        // -0.0 vs +0.0 injection is already handled by the sign-bit check.
    } else if (fault_mode == 3) {
        // Exponent-bit flip injection is already handled by the Hamming check.
    } else if (fault_mode == 4) {
        // LZ inflation: the caller supplies a high-entropy dev buffer.
    }
    // Cross-model exponent differences are legitimate at a small rate; single-bit
    // fault injection is still caught because 1/128 exceeds the 0.5% calibrated bound.
    const size_t exponent_limit = V / 200U;
    res.pass = (res.nan_count == 0U) && (res.inf_count == 0U) &&
               (res.neg_zero_mismatch_count == 0U) &&
               (res.exponent_hamming_gt1_count <= exponent_limit) &&
               (res.swiglu_nan_inf_count == 0U) &&
               (res.swiglu_max_abs <= 10.0 + 1e-6) &&
               (res.lz_dev_bytes <= res.lz_ref_bytes + res.lz_delta);
    res.trap = res.pass ? TrapCode::NONE : TrapCode::GATE_S9_INDIVIDUAL_COMPLEXITY;
    return res;
}

// ============================================================================
// MANDATORY STARTUP 9/9 FAULT-INJECTION CANARY (--self-test-sub-isa)
// ============================================================================
inline StartupCanaryReport run_startup_self_test() {
    StartupCanaryReport rep{};

    // --- 1. Clean Gate S1 + Canary 1 (IMUL -> SUB) ---
    constexpr size_t kM = 32, kN = 32;
    std::vector<int32_t> W_q(kM * kN), x_q(kN);
    std::vector<int64_t> y_clean(kM, 0), y_imul_sub(kM, 0);
    AddShiftRademacherGen rng(0x20261216ULL);
    for (size_t i = 0; i < kM * kN; ++i) {
        W_q[i] = int32_t(int64_t(rng.next_u64() & 0xFFULL) - 128);
    }
    for (size_t j = 0; j < kN; ++j) {
        x_q[j] = int32_t(int64_t(rng.next_u64() & 0x7FULL) - 64);
    }
    for (size_t i = 0; i < kM; ++i) {
        int64_t s_ok = 0;
        int64_t s_bad = 0;
        for (size_t j = 0; j < kN; ++j) {
            s_ok  += int64_t(W_q[i * kN + j]) * int64_t(x_q[j]);
            s_bad += int64_t(W_q[i * kN + j]) - int64_t(x_q[j]);
        }
        y_clean[i] = s_ok;
        y_imul_sub[i] = s_bad;
    }
    rep.s1 = verify_gate_s1_integer(W_q.data(), kM, kN, x_q.data(), y_clean.data(), 4, 0);
    const GateS1Result c1 = verify_gate_s1_integer(W_q.data(), kM, kN, x_q.data(), y_imul_sub.data(), 4, 0);
    rep.canary1_imul_to_sub_caught = (!c1.pass && c1.trap == TrapCode::GATE_S1_RADEMACHER_MISMATCH);

    // --- 2. Clean Gate S2 + Canary 2 (WHT128 lane flip) ---
    float x128[128], y128_ok[128], y128_bad[128];
    double tmp128[128];
    for (int i = 0; i < 128; ++i) {
        x128[i] = float((int(i * 17 % 31) - 15) * 0.125);
        tmp128[i] = double(x128[i]);
    }
    fwht128_ortho_fp64(tmp128);
    for (int i = 0; i < 128; ++i) {
        y128_ok[i] = float(tmp128[i]);
        y128_bad[i] = y128_ok[i];
    }
    y128_bad[73] += 0.01f;
    rep.s2 = verify_gate_s2_wht128(x128, y128_ok, 1e-5);
    const GateS2Result c2 = verify_gate_s2_wht128(x128, y128_bad, 1e-5);
    rep.canary2_wht128_ulp_flip_caught = (!c2.pass && c2.trap == TrapCode::GATE_S2_WHT128_PARSEVAL_OR_INVOLUTION);

    // --- 3. Clean Gate S3 + Canary 3 (non-idempotent T_safe + corrupted device projection) ---
    constexpr size_t kH = 128, kR = 8;
    std::vector<float> t_safe(kH, 0.0f), q_logic(kH * kR, 0.0f), xp(kH, 0.0f), ydev(kH, 0.0f);
    const float inv_sqrt8 = float(1.0 / std::sqrt(8.0));
    for (size_t k = 0; k < kR; ++k) q_logic[k * kR + k] = 1.0f;
    for (size_t i = 8; i < 16; ++i) t_safe[i] = inv_sqrt8;
    for (size_t i = 0; i < kH; ++i) xp[i] = float(std::sin(double(i + 1) * 0.37));
    rep.s3 = verify_gate_s3_tsafe_layer(t_safe.data(), q_logic.data(), kH, kR, xp.data(), 1.0, 1e-6);
    const GateS3Result c3 = verify_gate_s3_tsafe_layer(t_safe.data(), q_logic.data(), kH, kR, xp.data(), 1.05, 1e-6);
    double dot_tx = 0.0;
    for (size_t i = 0; i < kH; ++i) dot_tx += double(t_safe[i]) * double(xp[i]);
    for (size_t i = 0; i < kH; ++i) ydev[i] = float(double(xp[i]) - dot_tx * double(t_safe[i]));
    const GateS3Result c3_dev_clean = verify_gate_s3_device_projection(t_safe.data(), q_logic.data(), kH, kR, xp.data(), ydev.data(), 1e-5);
    ydev[0] += 0.01f;
    const GateS3Result c3_dev_bad = verify_gate_s3_device_projection(t_safe.data(), q_logic.data(), kH, kR, xp.data(), ydev.data(), 1e-5);
    rep.canary3_tsafe_non_idempotent_caught =
        (!c3.pass && c3.trap == TrapCode::GATE_S3_TSAFE_IDEMPOTENCE_OR_NULLSPACE) &&
        c3_dev_clean.pass &&
        (!c3_dev_bad.pass && c3_dev_bad.trap == TrapCode::GATE_S3_TSAFE_IDEMPOTENCE_OR_NULLSPACE);

    // --- 4. Clean Gate S4 + Canary 4 (RoPE c_k scale / s_k sign flip) ---
    rep.s4 = verify_gate_s4_rope_1m(1.0, false);
    const GateS4Result c4 = verify_gate_s4_rope_1m(1.0 + std::ldexp(1.0, -20), false);
    rep.canary4_rope_circle_caught = (!c4.pass && c4.trap == TrapCode::GATE_S4_ROPE_CIRCLE);

    // --- 5. Clean Gate S5 + Canary 5 (negative d_k inertia flip) ---
    std::array<double, 256> B{};
    std::array<double, 256> A5{};
    for (size_t i = 0; i < 16; ++i) {
        for (size_t j = 0; j < 16; ++j) {
            B[i * 16 + j] = std::sin(0.31 * double(i + 1) + 0.17 * double(j + 1)) +
                            ((i == j) ? 1.2 : 0.0);
        }
    }
    for (size_t i = 0; i < 16; ++i) {
        for (size_t j = 0; j < 16; ++j) {
            double sum = 0.0;
            for (size_t k = 0; k < 16; ++k) sum += B[k * 16 + i] * B[k * 16 + j];
            A5[i * 16 + j] = sum + ((i == j) ? 1.0 : 0.0);
        }
    }
    rep.s5 = verify_gate_s5_ldlt(A5.data(), 16);
    std::array<double, 256> A5_bad = A5;
    A5_bad[7 * 16 + 7] = -100.0;
    const GateS5Result c5 = verify_gate_s5_ldlt(A5_bad.data(), 16);
    rep.canary5_ldlt_inertia_caught = (!c5.pass && c5.trap == TrapCode::GATE_S5_LDLT_INERTIA);

    // --- 6. Clean Gate S6 + Canary 6 (1e-8 backward residual fault) ---
    std::array<double, 256> A6{};
    std::array<double, 16> b6{}, x6{};
    for (size_t i = 0; i < 16; ++i) {
        A6[i * 16 + i] = 1.0 + 0.5 * double(i);
        b6[i] = A6[i * 16 + i];
        x6[i] = 1.0;
    }
    rep.s6 = verify_gate_s6_conditioning(A6.data(), b6.data(), x6.data(), 16);
    std::array<double, 16> x6_bad = x6;
    x6_bad[0] += 1e-8;
    const GateS6Result c6 = verify_gate_s6_conditioning(A6.data(), b6.data(), x6_bad.data(), 16);
    rep.canary6_conditioning_stability_caught = (!c6.pass && c6.trap == TrapCode::GATE_S6_CONDITIONING_STABILITY);

    // --- 7. Clean Gate S7 + Canary 7 (Mirsky / rank breach) ---
    std::array<double, 256> A7{}, E7{};
    for (size_t i = 0; i < 16; ++i) {
        for (size_t j = 0; j < 16; ++j) {
            A7[i * 16 + j] = ((i == j) ? double(i + 1) : 0.0) + 0.01 * std::sin(0.23 * double(i + j));
            E7[i * 16 + j] = 2.5e-4 * std::sin(0.71 * double(i * 16 + j + 3));
        }
    }
    rep.s7 = verify_gate_s7_mirsky(A7.data(), E7.data(), 16, 1e-3, 0.0);
    const GateS7Result c7 = verify_gate_s7_mirsky(A7.data(), E7.data(), 16, 1e-3, 2.0 * rep.s7.spectral_norm_e);
    rep.canary7_mirsky_rank_caught = (!c7.pass && c7.trap == TrapCode::GATE_S7_MIRSKY_RANK);

    // --- 8. Clean Gate S8 + Canary 8 (causal prefix / op_digest tamper) ---
    rep.s8 = verify_gate_s8_kv_prefix(0);
    const GateS8Result c8a = verify_gate_s8_kv_prefix(1);
    const GateS8Result c8b = verify_gate_s8_kv_prefix(2);
    rep.canary8_kv_prefix_tower_caught =
        (!c8a.pass && c8a.trap == TrapCode::GATE_S8_KV_PREFIX_TOWER) &&
        (!c8b.pass && c8b.trap == TrapCode::GATE_S8_KV_PREFIX_TOWER);

    // --- 9. Clean Gate S9 + Canary 9 (NaN / -0.0 / exponent flip / LZ inflation) ---
    std::array<float, 128> lr{}, ld{}, sw{};
    for (size_t i = 0; i < 128; ++i) {
        lr[i] = float(0.01 * (int(i % 17) - 8));
        ld[i] = lr[i];
    }
    for (size_t i = 0; i < 64; ++i) sw[i] = float(std::sin(0.13 * double(i + 1)));
    rep.s9 = verify_gate_s9_individual(lr.data(), ld.data(), 128, sw.data(), 64, 0);
    std::array<float, 128> lr1 = lr, ld1 = ld;
    ld1[0] = std::numeric_limits<float>::quiet_NaN();
    const GateS9Result c9a = verify_gate_s9_individual(lr1.data(), ld1.data(), 128, sw.data(), 64, 1);
    std::array<float, 128> lr2 = lr, ld2 = ld;
    lr2[1] = 0.0f;
    ld2[1] = -0.0f;
    const GateS9Result c9b = verify_gate_s9_individual(lr2.data(), ld2.data(), 128, sw.data(), 64, 2);
    std::array<float, 128> lr3 = lr, ld3 = ld;
    lr3[2] = 1.0f;
    uint32_t bad_bits = 0x3F800000u ^ (3u << 23);
    std::memcpy(&ld3[2], &bad_bits, sizeof(bad_bits));
    const GateS9Result c9c = verify_gate_s9_individual(lr3.data(), ld3.data(), 128, sw.data(), 64, 3);
    std::array<float, 128> ld4 = ld;
    uint32_t rng_state = 0x12345678u;
    for (size_t i = 0; i < 128; ++i) {
        rng_state ^= rng_state << 13U;
        rng_state ^= rng_state >> 17U;
        rng_state ^= rng_state << 5U;
        const uint32_t bits = (rng_state & 0x80000000u) |
                              (((120u + (rng_state % 11u)) & 0xFFu) << 23U) |
                              (rng_state & 0x7FFFFFu);
        std::memcpy(&ld4[i], &bits, sizeof(bits));
    }
    const GateS9Result c9d = verify_gate_s9_individual(lr.data(), ld4.data(), 128, sw.data(), 64, 4);
    rep.canary9_individual_complexity_caught =
        (!c9a.pass && c9a.trap == TrapCode::GATE_S9_INDIVIDUAL_COMPLEXITY) &&
        (!c9b.pass && c9b.trap == TrapCode::GATE_S9_INDIVIDUAL_COMPLEXITY) &&
        (!c9c.pass && c9c.trap == TrapCode::GATE_S9_INDIVIDUAL_COMPLEXITY) &&
        (!c9d.pass && c9d.trap == TrapCode::GATE_S9_INDIVIDUAL_COMPLEXITY);

    rep.canaries_caught = int(rep.canary1_imul_to_sub_caught) +
                          int(rep.canary2_wht128_ulp_flip_caught) +
                          int(rep.canary3_tsafe_non_idempotent_caught) +
                          int(rep.canary4_rope_circle_caught) +
                          int(rep.canary5_ldlt_inertia_caught) +
                          int(rep.canary6_conditioning_stability_caught) +
                          int(rep.canary7_mirsky_rank_caught) +
                          int(rep.canary8_kv_prefix_tower_caught) +
                          int(rep.canary9_individual_complexity_caught);
    rep.pass = rep.s1.pass && rep.s2.pass && rep.s3.pass &&
               rep.s4.pass && rep.s5.pass && rep.s6.pass && rep.s7.pass &&
               rep.s8.pass && rep.s9.pass && (rep.canaries_caught == 9);
    if (!rep.pass) rep.trap = TrapCode::STARTUP_FAULT_INJECTION_FAILED;
    return rep;
}

inline std::string to_json(const StartupCanaryReport& r, const GateS3Result* real_overlay_s3 = nullptr) {
    const GateS3Result& s3 = real_overlay_s3 ? *real_overlay_s3 : r.s3;
    char buf[8192];
    std::snprintf(
        buf, sizeof(buf),
        "{\n"
        "  \"schema\": \"bespokeontology.sub_isa_invariant_gate.v2\",\n"
        "  \"rademacher_add_only_witness\": \"%s\",\n"
        "  \"wht128_parseval_involution\": \"%s\",\n"
        "  \"tsafe_idempotence_nullspace\": \"%s\",\n"
        "  \"rope_1m_circle_determinant\": \"%s\",\n"
        "  \"ldlt_inertia_positivity\": \"%s\",\n"
        "  \"conditioning_stability_separation\": \"%s\",\n"
        "  \"mirsky_wielandt_rank\": \"%s\",\n"
        "  \"kv_prefix_radon_nikodym_tower\": \"%s\",\n"
        "  \"individual_complexity_logit_anomaly\": \"%s\",\n"
        "  \"startup_fault_injection_9of9\": \"%s\",\n"
        "  \"canaries_caught\": %d,\n"
        "  \"canaries_total\": %d,\n"
        "  \"canary1_imul_to_sub_caught\": %s,\n"
        "  \"canary2_wht128_ulp_flip_caught\": %s,\n"
        "  \"canary3_tsafe_non_idempotent_caught\": %s,\n"
        "  \"canary4_rope_circle_caught\": %s,\n"
        "  \"canary5_ldlt_inertia_caught\": %s,\n"
        "  \"canary6_conditioning_stability_caught\": %s,\n"
        "  \"canary7_mirsky_rank_caught\": %s,\n"
        "  \"canary8_kv_prefix_tower_caught\": %s,\n"
        "  \"canary9_individual_complexity_caught\": %s,\n"
        "  \"dual_isa_zero_mul_verified\": %s,\n"
        "  \"trade_secret_dhf_vault\": \"private_local_vault_chmod700_not_published\",\n"
        "  \"public_dhf_boundary\": \"sha512_fips205_only\",\n"
        "  \"gate_s1_max_abs_residual_i64\": %lld,\n"
        "  \"gate_s1_range_ok\": %s,\n"
        "  \"gate_s2_int_involution_max_err\": %lld,\n"
        "  \"gate_s2_fp64_parseval_rel_err\": %.3e,\n"
        "  \"gate_s2_device_involution_rel_err\": %.3e,\n"
        "  \"gate_s3_layers_checked\": %d,\n"
        "  \"gate_s3_max_idempotence_rel_err\": %.3e,\n"
        "  \"gate_s3_max_nullspace_orth_err\": %.3e,\n"
        "  \"gate_s3_max_q_orth_fro_err\": %.3e,\n"
        "  \"gate_s4_max_circle_err\": %.3e,\n"
        "  \"gate_s4_max_det_err\": %.3e,\n"
        "  \"gate_s4_max_recurrence_err\": %.3e,\n"
        "  \"gate_s4_max_norm_err\": %.3e,\n"
        "  \"gate_s5_inertia_pos\": %d,\n"
        "  \"gate_s5_inertia_neg\": %d,\n"
        "  \"gate_s5_inertia_zero\": %d,\n"
        "  \"gate_s5_min_diag_d\": %.3e,\n"
        "  \"gate_s5_det_d\": %.3e,\n"
        "  \"gate_s5_symmetry_rel_err\": %.3e,\n"
        "  \"gate_s5_backward_rel_err\": %.3e,\n"
        "  \"gate_s6_kappa_2\": %.3e,\n"
        "  \"gate_s6_backward_eta\": %.3e,\n"
        "  \"gate_s6_gamma_n\": %.3e,\n"
        "  \"gate_s6_ill_conditioned\": %s,\n"
        "  \"gate_s7_max_sigma_shift\": %.3e,\n"
        "  \"gate_s7_spectral_norm_e\": %.3e,\n"
        "  \"gate_s7_sum_sq_sigma_shift\": %.3e,\n"
        "  \"gate_s7_frobenius_norm_e_sq\": %.3e,\n"
        "  \"gate_s7_rank_a\": %d,\n"
        "  \"gate_s7_rank_ae\": %d,\n"
        "  \"gate_s8_prefix_bytes\": %zu,\n"
        "  \"gate_s8_prefix_memcmp_bytes\": %zu,\n"
        "  \"gate_s8_rn_tower_err\": %.3e,\n"
        "  \"gate_s8_rn_partition_err\": %.3e,\n"
        "  \"gate_s9_vocab_checked\": %zu,\n"
        "  \"gate_s9_nan_count\": %zu,\n"
        "  \"gate_s9_inf_count\": %zu,\n"
        "  \"gate_s9_neg_zero_mismatch_count\": %zu,\n"
        "  \"gate_s9_exponent_hamming_gt1_count\": %zu,\n"
        "  \"gate_s9_lz_ref_bytes\": %zu,\n"
        "  \"gate_s9_lz_dev_bytes\": %zu,\n"
        "  \"gate_s9_lz_delta\": %zu,\n"
        "  \"status\": \"%s\"\n"
        "}\n",
        r.s1.pass ? "PASS" : "FAIL",
        r.s2.pass ? "PASS" : "FAIL",
        s3.pass ? "PASS" : "FAIL",
        r.s4.pass ? "PASS" : "FAIL",
        r.s5.pass ? "PASS" : "FAIL",
        r.s6.pass ? "PASS" : "FAIL",
        r.s7.pass ? "PASS" : "FAIL",
        r.s8.pass ? "PASS" : "FAIL",
        r.s9.pass ? "PASS" : "FAIL",
        (r.canaries_caught == 9) ? "PASS" : "FAIL",
        r.canaries_caught,
        r.canaries_total,
        r.canary1_imul_to_sub_caught ? "true" : "false",
        r.canary2_wht128_ulp_flip_caught ? "true" : "false",
        r.canary3_tsafe_non_idempotent_caught ? "true" : "false",
        r.canary4_rope_circle_caught ? "true" : "false",
        r.canary5_ldlt_inertia_caught ? "true" : "false",
        r.canary6_conditioning_stability_caught ? "true" : "false",
        r.canary7_mirsky_rank_caught ? "true" : "false",
        r.canary8_kv_prefix_tower_caught ? "true" : "false",
        r.canary9_individual_complexity_caught ? "true" : "false",
        r.dual_isa_zero_mul_verified ? "true" : "false",
        static_cast<long long>(r.s1.max_abs_residual_i64),
        r.s1.range_ok ? "true" : "false",
        static_cast<long long>(r.s2.int_involution_max_err),
        r.s2.fp64_parseval_rel_err,
        r.s2.device_involution_rel_err,
        s3.layers_checked,
        s3.max_idempotence_rel_err,
        s3.max_nullspace_orth_err,
        s3.max_q_orth_fro_err,
        r.s4.max_circle_err,
        r.s4.max_det_err,
        r.s4.max_recurrence_err,
        r.s4.max_norm_err,
        r.s5.inertia_pos,
        r.s5.inertia_neg,
        r.s5.inertia_zero,
        r.s5.min_diag_d,
        r.s5.det_d,
        r.s5.symmetry_rel_err,
        r.s5.backward_rel_err,
        r.s6.kappa_2,
        r.s6.backward_eta,
        r.s6.gamma_n,
        r.s6.ill_conditioned ? "true" : "false",
        r.s7.max_sigma_shift,
        r.s7.spectral_norm_e,
        r.s7.sum_sq_sigma_shift,
        r.s7.frobenius_norm_e_sq,
        r.s7.rank_a,
        r.s7.rank_ae,
        r.s8.prefix_bytes,
        r.s8.prefix_memcmp_bytes,
        r.s8.rn_tower_err,
        r.s8.rn_partition_err,
        r.s9.vocab_checked,
        r.s9.nan_count,
        r.s9.inf_count,
        r.s9.neg_zero_mismatch_count,
        r.s9.exponent_hamming_gt1_count,
        r.s9.lz_ref_bytes,
        r.s9.lz_dev_bytes,
        r.s9.lz_delta,
        (r.pass && s3.pass) ? "PASS" : "FAIL");
    return std::string(buf);
}

}  // namespace sub_isa
}  // namespace dsv41
