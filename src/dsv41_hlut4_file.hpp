// SPDX-License-Identifier: Apache-2.0
// src/dsv41_hlut4_file.hpp
// Unified reader for DeepSeek-V4.1-Flash-1214 WHT128-HLUT4 layer shards supporting BOTH:
//   (1) Local packer layout: layer_XX_hlut4.safetensors / mtp_M_hlut4.safetensors
//       (hlut4.w1_tiles, hlut4.w3_tiles, hlut4.w2_tiles, hlut4.levels, wht.signs_h, wht.signs_i)
//   (2) Hub 8,192 B DMA-aligned layout: hlut4_layer_XX.safetensors / hlut4_dspark_mtp_M.safetensors
//       (<prefix>.ffn.experts.hlut4_tiles, <prefix>.ffn.experts.hlut4_levels, wht_signs_h, wht_signs_i)
#pragma once

#include "safetensors_mmap.hpp"

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string>

namespace dsv41 {

struct Hlut4LayerOffsets {
    uint64_t num_experts = 0;
    uint64_t data_base = 0;
    uint64_t off_w1 = 0;
    uint64_t off_w3 = 0;
    uint64_t off_w2 = 0;
    const uint8_t* w1_ptr = nullptr;
    const uint8_t* w3_ptr = nullptr;
    const uint8_t* w2_ptr = nullptr;
    const float* levels_ptr = nullptr;
    const uint64_t* signs_h_ptr = nullptr;
    const uint64_t* signs_i_ptr = nullptr;
};

inline std::string resolve_hlut4_layer_path(const std::string& dir, int layer_id, bool is_mtp) {
    char local_fn[64];
    char hub_fn[64];
    if (is_mtp) {
        std::snprintf(local_fn, sizeof(local_fn), "/mtp_%d_hlut4.safetensors", layer_id);
        std::snprintf(hub_fn, sizeof(hub_fn), "/hlut4_dspark_mtp_%d.safetensors", layer_id);
    } else {
        std::snprintf(local_fn, sizeof(local_fn), "/layer_%02d_hlut4.safetensors", layer_id);
        std::snprintf(hub_fn, sizeof(hub_fn), "/hlut4_layer_%02d.safetensors", layer_id);
    }
    const std::string p_hub = dir + hub_fn;
    if (std::filesystem::is_regular_file(p_hub)) return p_hub;
    return dir + local_fn;
}

inline Hlut4LayerOffsets inspect_hlut4_layer(const SafetensorsMmap& st, int layer_id, bool is_mtp) {
    Hlut4LayerOffsets out{};
    out.data_base = st.data_base();
    if (st.contains("hlut4.w1_tiles")) {
        const auto& e_w1 = st.at("hlut4.w1_tiles");
        const auto& e_w3 = st.at("hlut4.w3_tiles");
        const auto& e_w2 = st.at("hlut4.w2_tiles");
        out.num_experts = static_cast<uint64_t>(e_w1.shape[0]);
        out.off_w1 = e_w1.begin_offset;
        out.off_w3 = e_w3.begin_offset;
        out.off_w2 = e_w2.begin_offset;
        out.w1_ptr = st.tensor_bytes("hlut4.w1_tiles");
        out.w3_ptr = st.tensor_bytes("hlut4.w3_tiles");
        out.w2_ptr = st.tensor_bytes("hlut4.w2_tiles");
        if (st.contains("hlut4.levels")) out.levels_ptr = reinterpret_cast<const float*>(st.tensor_bytes("hlut4.levels"));
        if (st.contains("wht.signs_h")) out.signs_h_ptr = reinterpret_cast<const uint64_t*>(st.tensor_bytes("wht.signs_h"));
        if (st.contains("wht.signs_i")) out.signs_i_ptr = reinterpret_cast<const uint64_t*>(st.tensor_bytes("wht.signs_i"));
        return out;
    }

    const std::string pfx = (is_mtp ? "mtp." : "layers.") + std::to_string(layer_id) + ".ffn.experts.";
    const std::string k_tiles = pfx + "hlut4_tiles";
    if (!st.contains(k_tiles)) {
        throw std::runtime_error("Unrecognized HLUT4 safetensors schema (missing hlut4.w1_tiles and " + k_tiles + ")");
    }
    const auto& et = st.at(k_tiles);
    if (et.shape.size() < 2 || et.shape[1] != 3) {
        throw std::runtime_error("Unexpected hlut4_tiles shape in " + k_tiles);
    }
    out.num_experts = static_cast<uint64_t>(et.shape[0]);
    const uint64_t proj_bytes = et.byte_size() / 3ULL;
    out.off_w1 = et.begin_offset;
    out.off_w3 = et.begin_offset + proj_bytes;
    out.off_w2 = et.begin_offset + 2ULL * proj_bytes;
    const uint8_t* base = st.tensor_bytes(k_tiles);
    out.w1_ptr = base;
    out.w3_ptr = base + proj_bytes;
    out.w2_ptr = base + 2ULL * proj_bytes;
    if (st.contains(pfx + "hlut4_levels")) out.levels_ptr = reinterpret_cast<const float*>(st.tensor_bytes(pfx + "hlut4_levels"));
    if (st.contains(pfx + "wht_signs_h")) out.signs_h_ptr = reinterpret_cast<const uint64_t*>(st.tensor_bytes(pfx + "wht_signs_h"));
    if (st.contains(pfx + "wht_signs_i")) out.signs_i_ptr = reinterpret_cast<const uint64_t*>(st.tensor_bytes(pfx + "wht_signs_i"));
    return out;
}

}  // namespace dsv41
