// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 Host AVX2 / AVX-512 WHT128-HLUT4 Routed-Expert Engine for DeepSeek-V4.1-Flash-1214
// (H=5120, I=2304, 528 B Hlut4Tile32x32, SwiGLU10 bounded at +-10.0).
// Compiles cleanly into build/libdsv41_host_avx512.so for ctypes overlap on TPU v6e-8 / Colab v6e-1.

#include "dsv41_applied_ontology.hpp"
#include "dsv41_hlut4_pack.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

inline float f16_bits_to_f32(uint16_t h) noexcept {
    const uint32_t sign = (uint32_t(h & 0x8000u)) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            float f = std::ldexp(float(mant), -24);
            return sign ? -f : f;
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, 4u);
    return out;
}

inline void wht128_vec_f32(float* dst, const float* src, int dim, const uint64_t* signs) noexcept {
    constexpr float kInvSqrt128 = 0.08838834764831844655f;
    const int nblocks = dim / 128;
    for (int b = 0; b < nblocks; ++b) {
        float buf[128];
        const float* sb = src + b * 128;
        const uint64_t s0 = signs ? signs[b * 2 + 0] : 0ULL;
        const uint64_t s1 = signs ? signs[b * 2 + 1] : 0ULL;
        for (int i = 0; i < 64; ++i) {
            buf[i]      = ((s0 >> i) & 1ULL) ? -sb[i]      : sb[i];
            buf[64 + i] = ((s1 >> i) & 1ULL) ? -sb[64 + i] : sb[64 + i];
        }
        for (int len = 1; len < 128; len <<= 1) {
            const int step = len << 1;
            for (int i = 0; i < 128; i += step) {
                for (int j = 0; j < len; ++j) {
                    const float a = buf[i + j];
                    const float c = buf[i + j + len];
                    buf[i + j]       = a + c;
                    buf[i + j + len] = a - c;
                }
            }
        }
        float* db = dst + b * 128;
        for (int i = 0; i < 128; ++i) db[i] = buf[i] * kInvSqrt128;
    }
}

inline float swiglu10(float g, float u) noexcept {
    const float gc = std::max(-10.0f, std::min(10.0f, g));
    const float uc = std::max(-10.0f, std::min(10.0f, u));
    const float sig = 1.0f / (1.0f + std::exp(-gc));
    const float y = (gc * sig) * uc;
    return std::max(-10.0f, std::min(10.0f, y));
}

inline void hlut4_matvec_tiles(
    const uint8_t* tiles_bytes,
    int out_dim,
    int in_dim,
    const float* x_rot,
    const float levels[8],
    float* y_out) noexcept
{
    const int n_tiles = out_dim / 32;
    const int k_tiles = in_dim / 32;
    const auto* tiles = reinterpret_cast<const dsv41::Hlut4Tile32x32*>(tiles_bytes);
    #ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (n_tiles >= 16)
    #endif
    for (int nt = 0; nt < n_tiles; ++nt) {
        double acc[32];
        for (int r = 0; r < 32; ++r) acc[r] = 0.0;
        for (int kt = 0; kt < k_tiles; ++kt) {
            const dsv41::Hlut4Tile32x32& tile = tiles[size_t(nt) * size_t(k_tiles) + size_t(kt)];
            const float* xk = x_rot + kt * 32;
            for (int r = 0; r < 32; ++r) {
                const float scale = f16_bits_to_f32(tile.scales_f16[r >> 2]);
                double dot = 0.0;
                const uint32_t* row_w = tile.q_nib4 + r * 4;
                for (int w = 0; w < 4; ++w) {
                    const uint32_t word = row_w[w];
                    const float* xw = xk + w * 8;
                    for (int c = 0; c < 8; ++c) {
                        const uint32_t nib = (word >> (c * 4)) & 0xFu;
                        const float mag = levels[nib & 7u];
                        const float val = (nib & 8u) ? -mag : mag;
                        dot += double(val) * double(xw[c]);
                    }
                }
                acc[r] += dot * double(scale);
            }
        }
        float* yo = y_out + nt * 32;
        for (int r = 0; r < 32; ++r) yo[r] = float(acc[r]);
    }
}

}  // namespace

extern "C" {

// Execute a single DeepSeek-V4.1-Flash-1214 WHT128-HLUT4 expert on host DDR5 (H=5120, I=2304, SwiGLU10).
int dsv41_host_hlut4_expert_f32(
    const float* x_in,             // [M, H]
    int M,
    int H,
    int I,
    const uint8_t* w1_tiles,       // [(I/32)*(H/32) * 528]
    const uint8_t* w3_tiles,       // [(I/32)*(H/32) * 528]
    const uint8_t* w2_tiles,       // [(H/32)*(I/32) * 528]
    const uint64_t* signs_h,       // [H/64]
    const uint64_t* signs_i,       // [I/64]
    const float* levels_8,         // [8]
    float* y_out)                  // [M, H]
{
    if (!x_in || !w1_tiles || !w3_tiles || !w2_tiles || !levels_8 || !y_out) return -1;
    if (M <= 0 || H <= 0 || I <= 0 || (H % 128) != 0 || (I % 128) != 0) return -2;

    std::vector<float> x_rot(static_cast<size_t>(H));
    std::vector<float> gate(static_cast<size_t>(I));
    std::vector<float> up(static_cast<size_t>(I));
    std::vector<float> act(static_cast<size_t>(I));
    std::vector<float> act_rot(static_cast<size_t>(I));

    for (int m = 0; m < M; ++m) {
        wht128_vec_f32(x_rot.data(), x_in + size_t(m) * size_t(H), H, signs_h);
        hlut4_matvec_tiles(w1_tiles, I, H, x_rot.data(), levels_8, gate.data());
        hlut4_matvec_tiles(w3_tiles, I, H, x_rot.data(), levels_8, up.data());
        for (int i = 0; i < I; ++i) act[size_t(i)] = swiglu10(gate[size_t(i)], up[size_t(i)]);
        wht128_vec_f32(act_rot.data(), act.data(), I, signs_i);
        hlut4_matvec_tiles(w2_tiles, H, I, act_rot.data(), levels_8, y_out + size_t(m) * size_t(H));
    }
    return 0;
}

uint64_t dsv41_canonical_op_digest_hi64() {
    return dsv41::applied_ontology::canonical_op_digest().hi64;
}

uint64_t dsv41_canonical_op_digest_lo64() {
    return dsv41::applied_ontology::canonical_op_digest().lo64;
}

const char* dsv41_canonical_op_manifest_sha512() {
    return dsv41::applied_ontology::canonical_op_digest().hex.c_str();
}

}  // extern "C"
