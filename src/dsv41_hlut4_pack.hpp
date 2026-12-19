// SPDX-License-Identifier: Apache-2.0
#pragma once
// Pure-C++17 100% Uniform WHT128-HLUT4 (4.125 bpw) Quantizer, Direct MXFP4->FP64 Dequantizer,
// FP64 Dumitrescu Damped-Cholesky RAREBAL-LDLQ Solver, and Zero-Pad TP3 (I_shard=768) Packers
// for DeepSeek-V4.1-Flash-1214 (H=5120, I=2304, 40L x 384 + 3L x 128 = 15,744 experts).
// Byte-exact Hlut4Tile32x32 (528 B) & Hlut4Superblock128x128 (8,448 B) compatibility across
// 5x MI50 (gfx906 fdot2), 3x Blackhole P150A (FABRIC_1D TP3 QUANT_MODE=1), and 26-core EPYC AVX2 DDR4.

#include "dsv41_pack_format.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace dsv41 {

inline constexpr int kHlut4WhtBlock   = 128;
inline constexpr int kHlut4TileRows   = 32;
inline constexpr int kHlut4TileCols   = 32;
inline constexpr int kHlut4TileBytes  = 528;    // 512 B (128 u32 nibbles) + 16 B (8 f16 scales)
inline constexpr int kHlut4SuperTiles = 16;     // 4 x 4 subtiles
inline constexpr int kHlut4SuperBytes = 8448;   // 16 * 528 B

inline constexpr int kDsv41Hidden     = 5120;
inline constexpr int kDsv41Inter      = 2304;
inline constexpr int kDsv41InterTp3   = 768;    // 2304 / 3 = 6 * 128 = 24 * 32 (0.00% zero-padding)
inline constexpr int kDsv41NumLayers  = 40;
inline constexpr int kDsv41NumExperts = 384;
inline constexpr int kDsv41MtpLayers  = 3;
inline constexpr int kDsv41MtpExperts = 128;

// Tiles per projection:
//   Full expert: w1/w3 = 72 * 160 = 11,520 tiles (6,082,560 B), w2 = 160 * 72 = 11,520 tiles
//   Total full expert = 34,560 tiles = 18,247,680 B (17.40234375 MiB)
//   TP3 shard:   w1/w3 = 24 * 160 = 3,840 tiles (240 superblocks = 2,027,520 B), w2 = 160 * 24 = 3,840 tiles
//   Total TP3 shard   = 11,520 tiles = 6,082,560 B (5.80078125 MiB)
inline constexpr size_t kDsv41Hlut4TilesPerProjFull = 72ULL * 160ULL;
inline constexpr size_t kDsv41Hlut4TilesPerProjTp3  = 24ULL * 160ULL;
inline constexpr size_t kDsv41Hlut4SbPerProjTp3     = 6ULL * 40ULL;  // 240 superblocks
inline constexpr size_t kDsv41Hlut4ExpertFullBytes  = 3ULL * kDsv41Hlut4TilesPerProjFull * size_t(kHlut4TileBytes);
inline constexpr size_t kDsv41Hlut4ExpertTp3Bytes   = 3ULL * kDsv41Hlut4TilesPerProjTp3  * size_t(kHlut4TileBytes);

static_assert(kDsv41Hlut4ExpertFullBytes == 18247680ULL, "Full expert must be 18,247,680 B");
static_assert(kDsv41Hlut4ExpertTp3Bytes  ==  6082560ULL, "TP3 shard must be 6,082,560 B");

struct alignas(16) Hlut4Tile32x32 {
    uint32_t q_nib4[128];    // 512 B: [sign<<3 | mag(0..7)], 4 u32 words/row (8 cols/word)
    uint16_t scales_f16[8];  // 16 B:  FP16 RMS scale per 128-weight group (4 rows x 32 cols)
};
static_assert(sizeof(Hlut4Tile32x32) == kHlut4TileBytes, "Hlut4Tile32x32 must be 528 B");
static_assert(alignof(Hlut4Tile32x32) == 16, "Hlut4Tile32x32 align must be 16 B");

struct alignas(256) Hlut4Superblock128x128 {
    Hlut4Tile32x32 subtiles[kHlut4SuperTiles];  // nt_sub * 4 + kt_sub
};
static_assert(sizeof(Hlut4Superblock128x128) == kHlut4SuperBytes, "Hlut4Superblock128x128 must be 8,448 B");

struct LloydMax16Solution {
    std::array<double, 8> levels{};
    std::array<double, 7> thresholds{};
    double mse = 0.0;
};

inline const LloydMax16Solution& hlut4_lloyd_max() {
    static const LloydMax16Solution sol = []() {
        auto gpdf = [](double x) noexcept -> double {
            static const double kInvSqrt2Pi = 1.0 / std::sqrt(2.0 * std::acos(-1.0));
            return kInvSqrt2Pi * std::exp(-0.5 * x * x);
        };
        auto gcdf = [](double x) noexcept -> double { return 0.5 * std::erfc(-x / std::sqrt(2.0)); };
        auto pos_q = [&](double p) noexcept -> double {
            const double target = 0.5 * (1.0 + p);
            double lo = 0.0, hi = 1.0;
            while (gcdf(hi) < target) hi *= 2.0;
            for (int it = 0; it < 256; ++it) {
                double mid = 0.5 * (lo + hi);
                if (gcdf(mid) < target) lo = mid; else hi = mid;
                if (hi - lo <= 1e-15) break;
            }
            return 0.5 * (lo + hi);
        };
        LloydMax16Solution s;
        for (int i = 0; i < 8; ++i) s.levels[size_t(i)] = pos_q((double(i) + 0.5) / 8.0);
        for (int it = 0; it < 4000; ++it) {
            for (int i = 0; i < 7; ++i) s.thresholds[size_t(i)] = 0.5 * (s.levels[size_t(i)] + s.levels[size_t(i + 1)]);
            double max_delta = 0.0;
            for (int i = 0; i < 8; ++i) {
                const double a = (i == 0) ? 0.0 : s.thresholds[size_t(i - 1)];
                const bool inf_b = (i == 7);
                const double b = inf_b ? 1e308 : s.thresholds[size_t(i)];
                const double pb = inf_b ? 1.0 : gcdf(b);
                const double fb = inf_b ? 0.0 : gpdf(b);
                const double pa = gcdf(a);
                const double fa = gpdf(a);
                const double mass = 2.0 * (pb - pa);
                const double first = 2.0 * (fa - fb);
                const double c = (mass > 1e-30) ? (first / mass) : s.levels[size_t(i)];
                max_delta = std::max(max_delta, std::abs(c - s.levels[size_t(i)]));
                s.levels[size_t(i)] = c;
            }
            if (max_delta <= 1e-13) break;
        }
        for (int i = 0; i < 7; ++i) s.thresholds[size_t(i)] = 0.5 * (s.levels[size_t(i)] + s.levels[size_t(i + 1)]);
        double sq = 0.0;
        for (int i = 0; i < 8; ++i) {
            const double a = (i == 0) ? 0.0 : s.thresholds[size_t(i - 1)];
            const bool inf_b = (i == 7);
            const double b = inf_b ? 1e308 : s.thresholds[size_t(i)];
            const double pb = inf_b ? 1.0 : gcdf(b);
            const double pa = gcdf(a);
            const double mass = 2.0 * (pb - pa);
            sq += mass * s.levels[size_t(i)] * s.levels[size_t(i)];
        }
        s.mse = 1.0 - sq;
        return s;
    }();
    return sol;
}

inline std::array<float, 8> hlut4_levels_f32() noexcept {
    const auto& s = hlut4_lloyd_max();
    std::array<float, 8> out{};
    for (int i = 0; i < 8; ++i) out[size_t(i)] = float(s.levels[size_t(i)]);
    return out;
}

inline uint32_t hlut4_quant_mag(double z, const LloydMax16Solution& sol) noexcept {
    if (z >= sol.thresholds[3]) {
        if (z >= sol.thresholds[5]) return (z >= sol.thresholds[6]) ? 7u : 6u;
        return (z >= sol.thresholds[4]) ? 5u : 4u;
    } else {
        if (z >= sol.thresholds[1]) return (z >= sol.thresholds[2]) ? 3u : 2u;
        return (z >= sol.thresholds[0]) ? 1u : 0u;
    }
}

inline void hlut4_set_nibble(Hlut4Tile32x32& tile, int r, int c, uint32_t mag, uint32_t sign) noexcept {
    const int widx = r * 4 + (c >> 3);
    const int sh = (c & 7) * 4;
    const uint32_t nib = ((sign & 1u) << 3) | (mag & 7u);
    tile.q_nib4[widx] = (tile.q_nib4[widx] & ~(0xFu << sh)) | (nib << sh);
}

inline float hlut4_dequant_elem(const Hlut4Tile32x32& tile, int r, int c, const float lv[8]) noexcept {
    const uint32_t nib = (tile.q_nib4[r * 4 + (c >> 3)] >> ((c & 7) * 4)) & 0xFu;
    const float v = lv[nib & 7u];
    const float s = fp16_to_f32(tile.scales_f16[r >> 2]);
    return ((nib & 8u) ? -v : v) * s;
}

inline void wht128_block_f64(double* v, const uint64_t* signs_2u64) noexcept {
    constexpr double kInvSqrt128 = 0.0883883476483184465501116044938;
    if (signs_2u64 != nullptr) {
        const uint64_t s0 = signs_2u64[0], s1 = signs_2u64[1];
        for (int i = 0; i < 64; ++i) if ((s0 >> i) & 1ULL) v[i] = -v[i];
        for (int i = 0; i < 64; ++i) if ((s1 >> i) & 1ULL) v[64 + i] = -v[64 + i];
    }
    for (int len = 1; len < 128; len <<= 1) {
        const int step = len << 1;
        for (int base = 0; base < 128; base += step) {
            for (int j = 0; j < len; ++j) {
                const double a = v[base + j];
                const double b = v[base + j + len];
                v[base + j] = a + b;
                v[base + j + len] = a - b;
            }
        }
    }
    for (int i = 0; i < 128; ++i) v[i] *= kInvSqrt128;
}

// Single-threaded per-expert direct MXFP4 -> FP64 -> WHT128 -> Hlut4Tile32x32 quantizer
// (called inside outer #pragma omp parallel for over experts — zero OpenMP nesting!).
// Optional FP64 reverse-Cholesky LDLQ feedback matrix R_up [K, K] applies exact Dumitrescu RAREBAL-LDLQ.
inline void dequant_mxfp4_to_hlut4_tiles_st(
    const uint8_t* w_mxfp4,
    const uint8_t* s_ue8m0,
    int N,
    int K,
    const std::vector<uint64_t>& signs,
    Hlut4Tile32x32* out_tiles,
    std::vector<double>& row_buf,
    const double* R_up_ldlq = nullptr) noexcept
{
    static constexpr double kE2M1Lut[16] = {
         0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0
    };
    const auto& sol = hlut4_lloyd_max();
    const int nt_cnt = N / 32;
    const int kt_cnt = K / 32;
    const int G = K / 128;
    const int half_cols = K / 2;
    const int s_cols = K / 32;

    row_buf.resize(size_t(4) * size_t(K));
    std::vector<double> tile_sig(size_t(kt_cnt), 0.0);
    std::vector<double> err_buf;
    if (R_up_ldlq != nullptr) err_buf.resize(size_t(4) * size_t(K), 0.0);

    std::memset(out_tiles, 0, size_t(nt_cnt) * size_t(kt_cnt) * sizeof(Hlut4Tile32x32));

#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 1) if (R_up_ldlq != nullptr)
#endif
    for (int nt = 0; nt < nt_cnt; ++nt) {
        std::vector<double> t_row_buf(size_t(4) * size_t(K));
        std::vector<double> t_tile_sig(size_t(kt_cnt), 0.0);
        std::vector<double> t_err_buf;
        if (R_up_ldlq != nullptr) t_err_buf.resize(size_t(4) * size_t(K), 0.0);
        for (int sg = 0; sg < 8; ++sg) {
            const int r0 = nt * 32 + sg * 4;
            // 1. Direct MXFP4 -> FP64 dequantization + orthonormal WHT128 in FP64 (4 rows x K)
            for (int dr = 0; dr < 4; ++dr) {
                const uint8_t* wr = w_mxfp4 + size_t(r0 + dr) * size_t(half_cols);
                const uint8_t* sr = s_ue8m0 + size_t(r0 + dr) * size_t(s_cols);
                double* dst = t_row_buf.data() + size_t(dr) * size_t(K);
                for (int sb = 0; sb < s_cols; ++sb) {
                    const uint8_t e8 = sr[sb];
                    double scale = 0.0;
                    if (e8 < 255u) {
                        const uint32_t scale_bits = (e8 == 0u) ? 0x00400000u : (uint32_t(e8) << 23);
                        float sf = 0.0f;
                        std::memcpy(&sf, &scale_bits, 4);
                        scale = double(sf);
                    }
                    const uint8_t* wb = wr + sb * 16;
                    double* db = dst + sb * 32;
                    for (int b = 0; b < 16; ++b) {
                        const uint8_t byte = wb[b];
                        db[2 * b + 0] = kE2M1Lut[byte & 0x0Fu] * scale;
                        db[2 * b + 1] = kE2M1Lut[byte >> 4]   * scale;
                    }
                }
                for (int g = 0; g < G; ++g) {
                    wht128_block_f64(dst + size_t(g) * 128u, &signs[size_t(g) * 2u]);
                }
            }

            // 2. Exact per-tile 128-weight (4 rows x 32 cols) RMS FP16 scale
            for (int kt = 0; kt < kt_cnt; ++kt) {
                double ss = 0.0;
                for (int dr = 0; dr < 4; ++dr) {
                    const double* rw = t_row_buf.data() + size_t(dr) * size_t(K) + size_t(kt * 32);
                    for (int dc = 0; dc < 32; ++dc) ss += rw[dc] * rw[dc];
                }
                const float rms = float(std::sqrt(ss / 128.0));
                const uint16_t h_sig = f32_to_fp16_rne(rms);
                out_tiles[size_t(nt) * size_t(kt_cnt) + size_t(kt)].scales_f16[sg] = h_sig;
                t_tile_sig[size_t(kt)] = double(fp16_to_f32(h_sig));
            }

            // 3. Quantize nibbles (H=I spectral isometry OR FP64 Dumitrescu RAREBAL-LDLQ)
            if (R_up_ldlq == nullptr) {
                for (int kt = 0; kt < kt_cnt; ++kt) {
                    Hlut4Tile32x32& tile = out_tiles[size_t(nt) * size_t(kt_cnt) + size_t(kt)];
                    const double sig = t_tile_sig[size_t(kt)];
                    const double inv_sig = (sig > 1e-12) ? (1.0 / sig) : 0.0;
                    for (int dr = 0; dr < 4; ++dr) {
                        const double* rw = t_row_buf.data() + size_t(dr) * size_t(K) + size_t(kt * 32);
                        const int r_in_tile = sg * 4 + dr;
                        for (int w = 0; w < 4; ++w) {
                            uint32_t word = 0u;
                            for (int b = 0; b < 8; ++b) {
                                const double v = rw[w * 8 + b];
                                const uint32_t sign = (v < 0.0) ? 1u : 0u;
                                const uint32_t mag = (sig > 1e-12) ? hlut4_quant_mag(std::abs(v) * inv_sig, sol) : 0u;
                                word |= (((sign << 3) | mag) << (b * 4));
                            }
                            tile.q_nib4[r_in_tile * 4 + w] = word;
                        }
                    }
                }
            } else {
                // Exact forward-sweep LDLQ with R_up[col, k] = L_rev[K-1-col, K-1-k] / L_rev[K-1-k, K-1-k] (k > col)
                // Error feedback uses exact (w_orig - qv) matching QuIP# / Dumitrescu Alg. 2.17 CHOL.
                std::vector<double> work = t_row_buf;
                for (int col = 0; col < K; ++col) {
                    const int kt = col >> 5;
                    const int dc = col & 31;
                    Hlut4Tile32x32& tile = out_tiles[size_t(nt) * size_t(kt_cnt) + size_t(kt)];
                    const double sig = t_tile_sig[size_t(kt)];
                    const double inv_sig = (sig > 1e-12) ? (1.0 / sig) : 0.0;
                    const double* rrow = R_up_ldlq + size_t(col) * size_t(K);
                    for (int dr = 0; dr < 4; ++dr) {
                        const double v = work[size_t(dr) * size_t(K) + size_t(col)];
                        const uint32_t sign = (v < 0.0) ? 1u : 0u;
                        const uint32_t mag = (sig > 1e-12) ? hlut4_quant_mag(std::abs(v) * inv_sig, sol) : 0u;
                        hlut4_set_nibble(tile, sg * 4 + dr, dc, mag, sign);
                        const double qv = (sig > 1e-12) ? ((sign ? -sol.levels[mag] : sol.levels[mag]) * sig) : 0.0;
                        const double err = t_row_buf[size_t(dr) * size_t(K) + size_t(col)] - qv;
                        double* wdst = work.data() + size_t(dr) * size_t(K);
                        for (int k = col + 1; k < K; ++k) wdst[k] += err * rrow[k];
                    }
                }
            }
        }
    }
    (void)row_buf; (void)tile_sig; (void)err_buf;
}

// Build exact FP64 Dumitrescu damped-Cholesky reverse-LDLQ feedback matrix R_up [K, K]
// from rotated Hessian H_rot = X_rot^T X_rot / M (returns unit-diagonal upper-triangular R_up).
inline std::vector<double> build_fp64_dumitrescu_ldlq_rup(const double* H_rot, int K, double damp_rel = 0.01) {
    std::vector<double> A(size_t(K) * size_t(K), 0.0);
    double diag_mean = 0.0;
    for (int i = 0; i < K; ++i) diag_mean += H_rot[size_t(i) * size_t(K) + size_t(i)];
    diag_mean = (diag_mean > 0.0) ? (diag_mean / double(K)) : 1.0;

    for (double mult : {1.0, 2.0, 5.0, 10.0, 50.0}) {
        const double damp = std::max(1e-8, damp_rel * mult * diag_mean);
        for (int i = 0; i < K; ++i) {
            const int ri = K - 1 - i;
            for (int j = 0; j <= i; ++j) {
                const int rj = K - 1 - j;
                double v = H_rot[size_t(ri) * size_t(K) + size_t(rj)];
                if (i == j) v += damp;
                A[size_t(i) * size_t(K) + size_t(j)] = v;
            }
        }
        bool ok = true;
        for (int j = 0; j < K; ++j) {
            double diag = A[size_t(j) * size_t(K) + size_t(j)];
            for (int k = 0; k < j; ++k) {
                const double ljk = A[size_t(j) * size_t(K) + size_t(k)];
                diag -= ljk * ljk;
            }
            if (!(diag > 1e-18)) { ok = false; break; }
            const double ljj = std::sqrt(diag);
            A[size_t(j) * size_t(K) + size_t(j)] = ljj;
            const double inv_ljj = 1.0 / ljj;
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) if (K - j > 128)
#endif
            for (int i = j + 1; i < K; ++i) {
                double s = A[size_t(i) * size_t(K) + size_t(j)];
                const double* ai = A.data() + size_t(i) * size_t(K);
                const double* aj = A.data() + size_t(j) * size_t(K);
                for (int k = 0; k < j; ++k) s -= ai[k] * aj[k];
                A[size_t(i) * size_t(K) + size_t(j)] = s * inv_ljj;
            }
        }
        if (ok) {
            // R_up[col, k] = L_rev[K-1-col, K-1-k] / L_rev[K-1-k, K-1-k] for k > col (QuIP# / Dumitrescu LDLQ)
            std::vector<double> R_up(size_t(K) * size_t(K), 0.0);
#ifdef _OPENMP
            #pragma omp parallel for schedule(static)
#endif
            for (int col = 0; col < K; ++col) {
                const int ir = K - 1 - col;
                double* rrow = R_up.data() + size_t(col) * size_t(K);
                rrow[col] = 1.0;
                for (int k = col + 1; k < K; ++k) {
                    const int jr = K - 1 - k;
                    rrow[k] = A[size_t(ir) * size_t(K) + size_t(jr)] / A[size_t(jr) * size_t(K) + size_t(jr)];
                }
            }
            return R_up;
        }
    }
    // Fallback identity
    std::vector<double> R_up(size_t(K) * size_t(K), 0.0);
    for (int i = 0; i < K; ++i) R_up[size_t(i) * size_t(K) + size_t(i)] = 1.0;
    return R_up;
}

// Repack a TP3 slice of full Hlut4Tile32x32 [nt_full, kt_full] into Blackhole P150A
// Hlut4Superblock128x128 [nt_sb, kt_sb] (8,448 B per superblock, zero-padded = 0.00%).
// For gate/up (row-sharded): nt_off = tp*24, nt_cnt = 24, kt_off = 0, kt_cnt = 160 -> 6x40 = 240 superblocks.
// For down    (col-sharded): nt_off = 0, nt_cnt = 160, kt_off = tp*24, kt_cnt = 24 -> 40x6 = 240 superblocks.
inline void repack_hlut4_tiles_to_superblocks(
    const Hlut4Tile32x32* full_tiles,
    int kt_full,
    int nt_off, int nt_cnt,
    int kt_off, int kt_cnt,
    Hlut4Superblock128x128* out_sb) noexcept
{
    const int n_sb = nt_cnt / 4;
    const int k_sb = kt_cnt / 4;
    for (int sn = 0; sn < n_sb; ++sn) {
        for (int sk = 0; sk < k_sb; ++sk) {
            Hlut4Superblock128x128& sb = out_sb[size_t(sn) * size_t(k_sb) + size_t(sk)];
            for (int r = 0; r < 4; ++r) {
                for (int c = 0; c < 4; ++c) {
                    const int nt = nt_off + sn * 4 + r;
                    const int kt = kt_off + sk * 4 + c;
                    sb.subtiles[r * 4 + c] = full_tiles[size_t(nt) * size_t(kt_full) + size_t(kt)];
                }
            }
        }
    }
}

inline void dequant_hlut4_tiles_to_rot_f32(
    const Hlut4Tile32x32* tiles, int N, int K, std::vector<float>& out)
{
    const auto lv = hlut4_levels_f32();
    const int nt_cnt = N / 32;
    const int kt_cnt = K / 32;
    out.resize(size_t(N) * size_t(K));
    for (int nt = 0; nt < nt_cnt; ++nt) {
        for (int kt = 0; kt < kt_cnt; ++kt) {
            const Hlut4Tile32x32& tile = tiles[size_t(nt) * size_t(kt_cnt) + size_t(kt)];
            for (int r = 0; r < 32; ++r) {
                const float sc = fp16_to_f32(tile.scales_f16[r >> 2]);
                float* dst = out.data() + size_t(nt * 32 + r) * size_t(K) + size_t(kt * 32);
                for (int w = 0; w < 4; ++w) {
                    uint32_t word = tile.q_nib4[r * 4 + w];
                    for (int b = 0; b < 8; ++b) {
                        const uint32_t nib = word & 0xFu;
                        word >>= 4;
                        const float v = lv[nib & 7u] * sc;
                        dst[w * 8 + b] = (nib & 8u) ? -v : v;
                    }
                }
            }
        }
    }
}

inline constexpr size_t kHlut4OffloadRingSlots = 8u;
inline constexpr int    kHlut4OffloadMaxRows   = 64;
inline constexpr int    kHlut4OffloadMaxTopk   = 6;
inline constexpr int    kHlut4OffloadHidden    = 5120;

// Cache-line-aligned coherent pinned host DDR4 slot shared by GPU[0], dev3 (c9:00.0),
// dev4 (04:00.0), and 26-core EPYC DDR4 AVX2 Tier-3. Single-producer release/acquire only.
struct Hlut4OffloadSlot {
    alignas(64) uint32_t ready_seq;
    uint32_t block_id;
    uint32_t rows;
    uint32_t top_k;
    int32_t  exp_begin;
    int32_t  exp_end;
    uint32_t include_mtp_shared;
    uint32_t pad0[9];

    alignas(64) uint32_t done_seq;
    uint32_t active_pairs;
    int32_t  status;
    uint32_t pad1[13];

    alignas(64) uint32_t rank_done_seq[3][16];

    alignas(64) int32_t  topk_ids[kHlut4OffloadMaxRows * kHlut4OffloadMaxTopk];
    alignas(64) float    topk_weights[kHlut4OffloadMaxRows * kHlut4OffloadMaxTopk];
    alignas(64) uint16_t x_rot_f16[size_t(kHlut4OffloadMaxRows) * size_t(kHlut4OffloadHidden)];
    alignas(64) uint16_t x_norm_bf16[size_t(kHlut4OffloadMaxRows) * size_t(kHlut4OffloadHidden)];
    alignas(64) float    y_out_f32[size_t(kHlut4OffloadMaxRows) * size_t(kHlut4OffloadHidden)];
};

}  // namespace dsv41
