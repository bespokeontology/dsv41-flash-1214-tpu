// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 Lossless MXFP8 (E4M3 + UE8M0) 48-Row/Token Engram DDR5 Gather Kernel
// for DeepSeek-V4.1-Flash-1214 (Layers 1 & 14, 196.6B = 188.83 GiB in Host DDR5 HugePages).

#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

inline float ue8m0_to_f32(uint8_t b) noexcept {
    if (b == 255u) return 0.0f;
    const uint32_t bits = (b == 0u) ? 0x00400000u : (uint32_t(b) << 23);
    float f = 0.0f;
    std::memcpy(&f, &bits, 4u);
    return f;
}

inline float fp8_e4m3_to_f32(uint8_t b) noexcept {
    const uint32_t sign32 = uint32_t(b & 0x80u) << 24;
    const uint32_t em = uint32_t(b & 0x7Fu);
    if (em == 0x7Fu || em == 0u) {
        float z = 0.0f;
        std::memcpy(&z, &sign32, 4u);
        return z;
    }
    const uint32_t e = em >> 3;
    const uint32_t m = em & 7u;
    float mag = 0.0f;
    if (e == 0u) {
        mag = float(m) * (1.0f / 512.0f);
    } else {
        const uint32_t u = ((e + 120u) << 23) | (m << 20);
        std::memcpy(&mag, &u, 4u);
    }
    return (b & 0x80u) ? -mag : mag;
}

}  // namespace

extern "C" {

// Gather and dequantize `n_rows` (up to 48 rows/token) of lossless MXFP8 (256 E4M3 + 8 UE8M0 scales)
// from an mmap'd DDR5 Engram shard into `out_f32` ([n_rows, row_dim]).
int dsv41_engram_gather_mxfp8_f32(
    const uint8_t* table_fp8,      // [num_embeddings, row_dim]
    const uint8_t* table_ue8m0,    // [num_embeddings, row_dim / 32]
    uint64_t num_embeddings,
    const uint64_t* row_indices,   // [n_rows]
    int n_rows,
    int row_dim,
    float* out_f32)                // [n_rows, row_dim]
{
    if (!table_fp8 || !table_ue8m0 || !row_indices || !out_f32) return -1;
    if (n_rows <= 0 || row_dim <= 0 || (row_dim % 32) != 0) return -2;
    const int n_groups = row_dim / 32;
    for (int r = 0; r < n_rows; ++r) {
        const uint64_t idx = row_indices[r] % num_embeddings;
        const uint8_t* src_q = table_fp8 + idx * uint64_t(row_dim);
        const uint8_t* src_s = table_ue8m0 + idx * uint64_t(n_groups);
        float* dst = out_f32 + size_t(r) * size_t(row_dim);
        for (int g = 0; g < n_groups; ++g) {
            const float s = ue8m0_to_f32(src_s[g]);
            const int base = g * 32;
            for (int j = 0; j < 32; ++j) {
                dst[base + j] = fp8_e4m3_to_f32(src_q[base + j]) * s;
            }
        }
    }
    return 0;
}

}  // extern "C"
