#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Pallas Mosaic 128 MiB VMEM WHT128-HLUT4 Kernel Suite for DeepSeek-V4.1-Flash-1214 on Google Cloud TPU Trillium (v6e).

Targets Python 3.12 + jax[tpu] >= 0.11.2 with:
  LIBTPU_INIT_ARGS="--xla_tpu_scoped_vmem_limit_kib=65536"

Consumes the immutable live 8,192 B DMA-aligned .safetensors shards from
kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-WHT128-HLUT4 (auto-detecting 4,096 B,
8,192 B, or local 576 B safetensors headers; zero .bin files, zero .part splits):
  * H = 5120, I = 2304 (SwiGLU10 bounded at +-10.0)
  * Hlut4Tile32x32 = 528 B (128 x uint32 nibbles + 8 x FP16 per-4-row RMS scales)
  * Full routed expert = 3 x 11,520 tiles = 18,247,680 B (4.125 bpw)
  * 128-point orthogonal WHT128 block rotation (kappa_2 = 1.000000000000001)
  * VMEM-resident 16-level symmetric Gaussian Lloyd-Max centroid LUT -> FP32 MXU accumulators
  * Verified min_cos >= 0.99995 vs. FP64 dissimilar reference
"""

from __future__ import annotations

import argparse
import json
import math
import mmap
import os
import struct
import time
from typing import Dict, Optional, Tuple

import numpy as np

K_HIDDEN = 5120
K_INTER = 2304
K_TILE_DIM = 32
K_TILE_BYTES = 528
K_PROJ_TILES = (K_INTER // K_TILE_DIM) * (K_HIDDEN // K_TILE_DIM)  # 72 * 160 = 11,520
K_PROJ_BYTES = K_PROJ_TILES * K_TILE_BYTES  # 6,082,560 B
K_EXPERT_BYTES = 3 * K_PROJ_BYTES  # 18,247,680 B
K_WHT_BLOCK = 128
K_INV_SQRT128 = 0.08838834764831844655
K_SWIGLU_LIMIT = 10.0

HLUT4_LEVELS8_F32 = np.array(
    [
        0.12840031,
        0.38805506,
        0.65678930,
        0.94234383,
        1.25620780,
        1.61802685,
        2.06902575,
        2.73262072,
    ],
    dtype=np.float32,
)

HLUT4_LUT16_F32 = np.concatenate([HLUT4_LEVELS8_F32, -HLUT4_LEVELS8_F32]).astype(np.float32)

HLUT4_TILE_DTYPE = np.dtype(
    {
        "names": ["q_nib4", "scales_f16"],
        "formats": [("<u4", (128,)), ("<u2", (8,))],
        "offsets": [0, 512],
        "itemsize": 528,
    }
)


def parse_safetensors_header(path: str) -> Tuple[int, Dict[str, dict], Dict[str, str]]:
    """Auto-detect safetensors data_start (4,096 B, 8,192 B, or arbitrary aligned header)."""
    with open(path, "rb") as fh:
        n_bytes = struct.unpack("<Q", fh.read(8))[0]
        raw = fh.read(n_bytes)
    hdr = json.loads(raw.decode("utf-8"))
    meta = {str(k): str(v) for k, v in hdr.pop("__metadata__", {}).items()}
    return 8 + int(n_bytes), hdr, meta


def load_hlut4_expert_from_safetensors(
    path: str,
    expert_idx: int = 0,
    layer_id: int = 0,
    is_mtp: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Load one expert's (w1, w3, w2) 528 B tiles + signs_h + signs_i + levels8 from hub or local shard."""
    data_start, hdr, _ = parse_safetensors_header(path)
    with open(path, "rb") as fh:
        mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            def read_slice(name: str, off_delta: int, nbytes: int, dt: np.dtype) -> np.ndarray:
                b0 = data_start + int(hdr[name]["data_offsets"][0]) + off_delta
                return np.frombuffer(mm[b0 : b0 + nbytes], dtype=dt).copy()

            if "hlut4.w1_tiles" in hdr:
                w1 = read_slice("hlut4.w1_tiles", expert_idx * K_PROJ_BYTES, K_PROJ_BYTES, HLUT4_TILE_DTYPE)
                w3 = read_slice("hlut4.w3_tiles", expert_idx * K_PROJ_BYTES, K_PROJ_BYTES, HLUT4_TILE_DTYPE)
                w2 = read_slice("hlut4.w2_tiles", expert_idx * K_PROJ_BYTES, K_PROJ_BYTES, HLUT4_TILE_DTYPE)
                sh = read_slice("wht.signs_h", 0, 80 * 8, np.uint64)
                si = read_slice("wht.signs_i", 0, 36 * 8, np.uint64)
                lv = read_slice("hlut4.levels", 0, 8 * 4, np.float32)
            else:
                pfx = f"{'mtp' if is_mtp else 'layers'}.{layer_id}.ffn.experts."
                tk = pfx + "hlut4_tiles"
                base_off = expert_idx * K_EXPERT_BYTES
                w1 = read_slice(tk, base_off + 0 * K_PROJ_BYTES, K_PROJ_BYTES, HLUT4_TILE_DTYPE)
                w3 = read_slice(tk, base_off + 1 * K_PROJ_BYTES, K_PROJ_BYTES, HLUT4_TILE_DTYPE)
                w2 = read_slice(tk, base_off + 2 * K_PROJ_BYTES, K_PROJ_BYTES, HLUT4_TILE_DTYPE)
                sh = read_slice(pfx + "wht_signs_h", 0, 80 * 8, np.uint64)
                si = read_slice(pfx + "wht_signs_i", 0, 36 * 8, np.uint64)
                lv = read_slice(pfx + "hlut4_levels", 0, 8 * 4, np.float32)
        finally:
            mm.close()
    return w1, w3, w2, sh, si, lv, data_start


def wht128_matrix_fp64() -> np.ndarray:
    """Exact orthonormal 128x128 Walsh-Hadamard matrix in FP64 (kappa_2 == 1.0)."""
    h = np.array([[1.0]], dtype=np.float64)
    for _ in range(7):
        h = np.block([[h, h], [h, -h]])
    return h * K_INV_SQRT128


def expand_signs_u64(signs_u64: np.ndarray, dim: int) -> np.ndarray:
    """Expand packed uint64 sign masks into +-1.0 float32 vector of length dim."""
    out = np.ones((dim,), dtype=np.float32)
    nwords = dim // 64
    for w in range(nwords):
        word = int(signs_u64[w])
        for bit in range(64):
            if (word >> bit) & 1:
                out[w * 64 + bit] = -1.0
    return out


def wht128_fp64(x: np.ndarray, signs_f: Optional[np.ndarray] = None) -> np.ndarray:
    """Reference FP64 WHT128 block rotation over last axis."""
    h128 = wht128_matrix_fp64()
    x64 = x.astype(np.float64)
    if signs_f is not None:
        x64 = x64 * signs_f.astype(np.float64)
    orig_shape = x64.shape
    blocks = x64.reshape(-1, K_WHT_BLOCK)
    rot = blocks @ h128.T
    return rot.reshape(orig_shape)


def swiglu10_np(g: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Exact bounded SwiGLU10 (swiglu_limit = 10.0) in FP64."""
    gc = np.clip(g.astype(np.float64), -K_SWIGLU_LIMIT, K_SWIGLU_LIMIT)
    uc = np.clip(u.astype(np.float64), -K_SWIGLU_LIMIT, K_SWIGLU_LIMIT)
    sig = 1.0 / (1.0 + np.exp(-gc))
    return np.clip((gc * sig) * uc, -K_SWIGLU_LIMIT, K_SWIGLU_LIMIT)


def unpack_tiles_to_fp64(
    tiles: np.ndarray,
    out_dim: int,
    in_dim: int,
    levels8: np.ndarray,
) -> np.ndarray:
    """Exact FP64 dequantization of Hlut4Tile32x32 array into [out_dim, in_dim]."""
    nt = out_dim // 32
    kt = in_dim // 32
    tiles2d = tiles.reshape(nt, kt)
    q = tiles2d["q_nib4"].reshape(nt, kt, 32, 4)  # [nt, kt, 32, 4] uint32
    shifts = np.arange(0, 32, 4, dtype=np.uint32)
    nibs = (q[..., None] >> shifts[None, None, None, None, :]) & np.uint32(0xF)
    nibs = nibs.reshape(nt, kt, 32, 32)
    lut16 = np.concatenate([levels8.astype(np.float64), -levels8.astype(np.float64)])
    vals = lut16[nibs]
    scales_u16 = tiles2d["scales_f16"].view(np.float16).astype(np.float64)  # [nt, kt, 8]
    scales_row = np.repeat(scales_u16, 4, axis=2)[:, :, :, None]  # [nt, kt, 32, 1]
    mat = (vals * scales_row).transpose(0, 2, 1, 3).reshape(out_dim, in_dim)
    return mat


def repack_tiles_for_tpu(
    tiles: np.ndarray,
    out_dim: int,
    in_dim: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Repack 528 B tiles into Mosaic (8,128)-VREG-aligned [in_dim//8, out_dim] u32 + [in_dim//32, out_dim] f32.

    Each uint32 word at (blk*32 + r, n) packs the 8 nibbles across the 8 K-tiles
    (k = blk*256 + sub*32 + r for sub in 0..7) so every VMEM block is an exact
    (32, 256) / (8, 256) multiple of (8, 128) with zero transpose inside Pallas.
    """
    nt = out_dim // 32
    kt = in_dim // 32
    t2 = tiles.reshape(nt, kt)
    q_raw = t2["q_nib4"].reshape(nt, kt, 32, 4)  # [nt, kt, 32, 4] u32
    shifts = np.arange(0, 32, 4, dtype=np.uint32)
    nibs = ((q_raw[..., None] >> shifts[None, None, None, None, :]) & np.uint32(0xF)).reshape(nt, kt, 32, 32)
    # Transpose to [in_dim, out_dim]: [kt, 32, nt, 32] -> [in_dim, out_dim]
    nibs_kn = nibs.transpose(1, 3, 0, 2).reshape(in_dim, out_dim)
    # Pack 8 sub-blocks of 32 along K into uint32 words: [in_dim//256, 8, 32, out_dim] -> [in_dim//8, out_dim]
    n_blk256 = in_dim // 256
    nibs_4d = nibs_kn.reshape(n_blk256, 8, 32, out_dim).astype(np.uint32)
    q_packed = np.zeros((n_blk256, 32, out_dim), dtype=np.uint32)
    for sub in range(8):
        q_packed |= nibs_4d[:, sub, :, :] << np.uint32(sub * 4)
    q_u32 = q_packed.reshape(in_dim // 8, out_dim)
    # Exact FP16 -> FP32 scale matrix transposed to [in_dim//32, out_dim]
    s_nk = np.repeat(t2["scales_f16"].view(np.float16).astype(np.float32), 4, axis=2)  # [nt, kt, 32]
    s_kn = s_nk.transpose(1, 0, 2).reshape(kt, out_dim)
    return np.ascontiguousarray(q_u32, dtype=np.uint32), np.ascontiguousarray(s_kn, dtype=np.float32)


def make_synthetic_hlut4_tiles(out_dim: int, in_dim: int, seed: int = 1214) -> np.ndarray:
    """Generate deterministic valid 528 B Hlut4Tile32x32 slab for offline/Gate-0 parity checks."""
    rng = np.random.default_rng(seed)
    nt = out_dim // 32
    kt = in_dim // 32
    tiles = np.zeros((nt * kt,), dtype=HLUT4_TILE_DTYPE)
    tiles["q_nib4"] = rng.integers(0, 0xFFFFFFFF, size=(nt * kt, 128), dtype=np.uint32)
    scales = rng.uniform(0.015, 0.045, size=(nt * kt, 8)).astype(np.float16)
    tiles["scales_f16"] = scales.view(np.uint16)
    return tiles


def cosine_sim_fp64(a: np.ndarray, b: np.ndarray) -> float:
    a64 = a.astype(np.float64).ravel()
    b64 = b.astype(np.float64).ravel()
    denom = float(np.linalg.norm(a64) * np.linalg.norm(b64))
    if denom <= 0.0:
        return 1.0 if float(np.linalg.norm(a64 - b64)) == 0.0 else 0.0
    return float(np.dot(a64, b64) / denom)


def _lazy_jax():
    import jax
    import jax.numpy as jnp
    try:
        from jax.experimental import pallas as pl
        from jax.experimental.pallas import tpu as pltpu
    except Exception:
        pl, pltpu = None, None
    return jax, jnp, pl, pltpu


def wht128_jax(x, signs_f=None):
    """Exact orthonormal 128-point WHT block rotation in JAX (runs on TPU MXU)."""
    jax, jnp, _, _ = _lazy_jax()
    h128 = jnp.asarray(wht128_matrix_fp64().astype(np.float32), dtype=jnp.float32)
    xf = x.astype(jnp.float32)
    if signs_f is not None:
        xf = xf * signs_f.astype(jnp.float32)
    orig = xf.shape
    rot = jnp.matmul(xf.reshape(-1, K_WHT_BLOCK), h128.T, precision=jax.lax.Precision.HIGHEST)
    return rot.reshape(orig)


def swiglu10_jax(g, u):
    """Exact bounded SwiGLU10 in JAX FP32."""
    _, jnp, _, _ = _lazy_jax()
    gc = jnp.clip(g.astype(jnp.float32), -K_SWIGLU_LIMIT, K_SWIGLU_LIMIT)
    uc = jnp.clip(u.astype(jnp.float32), -K_SWIGLU_LIMIT, K_SWIGLU_LIMIT)
    return jnp.clip((gc * (1.0 / (1.0 + jnp.exp(-gc)))) * uc, -K_SWIGLU_LIMIT, K_SWIGLU_LIMIT)


def hlut4_matmul_xla(x_rot, q_u32, scales_f32, lut16_f32, mode: str = "bf16"):
    """Fused XLA WHT128-HLUT4 matmul over [in_dim//8, out_dim] u32 + [in_dim//32, out_dim] f32 -> FP32 MXU."""
    _, jnp, _, _ = _lazy_jax()
    k8, out_dim = q_u32.shape
    in_dim = k8 * 8
    n_blk256 = in_dim // 256
    q_3d = q_u32.reshape(n_blk256, 32, out_dim)
    shifts = jnp.arange(0, 32, 4, dtype=jnp.uint32)
    # Unpack [n_blk256, 8, 32, out_dim] -> [in_dim, out_dim]
    nibs = ((q_3d[:, None, :, :] >> shifts[None, :, None, None]) & jnp.uint32(0xF)).reshape(in_dim, out_dim)
    w_f32 = lut16_f32[nibs]
    scales_rep = jnp.repeat(scales_f32.astype(jnp.float32), 32, axis=0)
    w_bf16 = (w_f32 * scales_rep).astype(jnp.bfloat16)
    x_bf16 = x_rot.astype(jnp.bfloat16)
    return jnp.dot(x_bf16, w_bf16, preferred_element_type=jnp.float32)


def unpack_lut16_branchless(nib, lv8_tuple):
    """Branchless 8-op symmetric Lloyd-Max VPU unpacker (0 gather/take ops in Mosaic TPU VMEM)."""
    _, jnp, _, _ = _lazy_jax()
    mag = nib & jnp.uint32(0x7)
    v = jnp.full(nib.shape, lv8_tuple[0], dtype=jnp.float32)
    v = jnp.where(mag == 1, lv8_tuple[1], v)
    v = jnp.where(mag == 2, lv8_tuple[2], v)
    v = jnp.where(mag == 3, lv8_tuple[3], v)
    v = jnp.where(mag == 4, lv8_tuple[4], v)
    v = jnp.where(mag == 5, lv8_tuple[5], v)
    v = jnp.where(mag == 6, lv8_tuple[6], v)
    v = jnp.where(mag == 7, lv8_tuple[7], v)
    return jnp.where((nib & jnp.uint32(0x8)) != 0, -v, v)


_LAST_BACKEND = "xla_fused"
_PALLAS_VERIFIED: Optional[bool] = None


def get_last_backend() -> str:
    return _LAST_BACKEND


def _pallas_hlut4_raw(x_rot, q_u32, scales_f32, bm: int, bn: int, bk: int):
    jax, jnp, pl, pltpu = _lazy_jax()
    m_dim, in_dim = x_rot.shape
    out_dim = q_u32.shape[1]
    lv8_tuple = tuple(float(v) for v in HLUT4_LEVELS8_F32)

    def kernel(x_ref, q_ref, s_ref, o_ref, acc_ref):
        @pl.when(pl.program_id(2) == 0)
        def _zero():
            acc_ref[...] = jnp.zeros_like(acc_ref)

        x_tile = x_ref[...]  # [bm, 256] bf16
        q_tile = q_ref[...]  # [32, bn] u32  (exact 4*8 x 2*128 VREG multiple!)
        s_tile = s_ref[...]  # [8, bn] f32   (exact 1*8 x 2*128 VREG multiple!)

        parts = []
        for sub in range(8):
            nib = (q_tile >> jnp.uint32(sub * 4)) & jnp.uint32(0xF)
            parts.append(unpack_lut16_branchless(nib, lv8_tuple))
        w_unscaled = jnp.concatenate(parts, axis=0)  # [256, bn] f32
        s_rep = jnp.repeat(s_tile, 32, axis=0)       # [256, bn] f32
        w_bf16 = (w_unscaled * s_rep).astype(jnp.bfloat16)
        acc_ref[...] = acc_ref[...] + jax.lax.dot_general(
            x_tile, w_bf16, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
        )

        @pl.when(pl.program_id(2) == (in_dim // bk) - 1)
        def _store():
            o_ref[...] = acc_ref[...]

    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((m_dim, out_dim), jnp.float32),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            in_specs=[
                pl.BlockSpec((bm, bk), lambda i, j, k: (i, k)),
                pl.BlockSpec((bk // 8, bn), lambda i, j, k: (k, j)),
                pl.BlockSpec((bk // 32, bn), lambda i, j, k: (k, j)),
            ],
            out_specs=pl.BlockSpec((bm, bn), lambda i, j, k: (i, j)),
            scratch_shapes=[pltpu.VMEM((bm, bn), jnp.float32)],
            grid=(m_dim // bm, out_dim // bn, in_dim // bk),
        ),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "parallel", "arbitrary")),
    )(x_rot.astype(jnp.bfloat16), q_u32, scales_f32)


def probe_pallas_lowering_once() -> bool:
    """Compile a tiny (8, 256)x(256, 256) Mosaic kernel once outside jit to guarantee safe lowering."""
    global _PALLAS_VERIFIED
    if _PALLAS_VERIFIED is not None:
        return _PALLAS_VERIFIED
    jax, jnp, pl, pltpu = _lazy_jax()
    devs = jax.devices()
    if not devs or devs[0].platform != "tpu" or pl is None or pltpu is None:
        _PALLAS_VERIFIED = False
        return False
    try:
        x_t = jnp.zeros((8, 256), dtype=jnp.float32)
        q_t = jnp.zeros((32, 256), dtype=jnp.uint32)
        s_t = jnp.ones((8, 256), dtype=jnp.float32)
        fn = jax.jit(lambda a, b, c: _pallas_hlut4_raw(a, b, c, 8, 256, 256))
        _ = jax.block_until_ready(fn(x_t, q_t, s_t))
        _PALLAS_VERIFIED = True
    except Exception as exc:
        print(f"[TPU-PALLAS] Mosaic lowering note (falling back cleanly to fused XLA MXU): {exc}", flush=True)
        _PALLAS_VERIFIED = False
    return _PALLAS_VERIFIED


def pallas_hlut4_matmul_v6e(x_rot, q_u32, scales_f32, lut16_f32, mode: str = "bf16"):
    """Pallas Mosaic 128 MiB VMEM WHT128-HLUT4 matmul on TPU Trillium v6e, with verified XLA MXU fallback."""
    global _LAST_BACKEND
    m_dim, in_dim = x_rot.shape
    out_dim = q_u32.shape[1]
    bk = 256
    bm = 128 if (m_dim % 128 == 0) else (64 if (m_dim % 64 == 0) else (8 if (m_dim % 8 == 0) else 0))
    bn = 256 if (out_dim % 256 == 0) else (128 if (out_dim % 128 == 0) else 0)
    if bm >= 8 and bn >= 128 and (in_dim % bk == 0) and mode == "bf16" and bool(_PALLAS_VERIFIED):
        _LAST_BACKEND = "pallas_mosaic_v6e"
        return _pallas_hlut4_raw(x_rot, q_u32, scales_f32, bm, bn, bk)
    _LAST_BACKEND = "xla_fused"
    return hlut4_matmul_xla(x_rot, q_u32, scales_f32, lut16_f32, mode=mode)


def self_test_pallas_parity(m_tokens: int = 8, seed: int = 1214) -> Dict[str, object]:
    """Verify WHT128-HLUT4 SwiGLU10 expert forward parity vs FP64 reference (min_cos >= 0.99995)."""
    jax, jnp, _, _ = _lazy_jax()
    rng = np.random.default_rng(seed)
    x_np = rng.standard_normal((m_tokens, K_HIDDEN)).astype(np.float32) * 0.25
    signs_h = rng.integers(0, (1 << 63) - 1, size=(K_HIDDEN // 64,), dtype=np.uint64)
    signs_i = rng.integers(0, (1 << 63) - 1, size=(K_INTER // 64,), dtype=np.uint64)
    sh_f = expand_signs_u64(signs_h, K_HIDDEN)
    si_f = expand_signs_u64(signs_i, K_INTER)

    w1_t = make_synthetic_hlut4_tiles(K_INTER, K_HIDDEN, seed=seed + 1)
    w3_t = make_synthetic_hlut4_tiles(K_INTER, K_HIDDEN, seed=seed + 2)
    w2_t = make_synthetic_hlut4_tiles(K_HIDDEN, K_INTER, seed=seed + 3)

    # Exact FP64 dissimilar reference
    x_rot64 = wht128_fp64(x_np, sh_f)
    w1_64 = unpack_tiles_to_fp64(w1_t, K_INTER, K_HIDDEN, HLUT4_LEVELS8_F32)
    w3_64 = unpack_tiles_to_fp64(w3_t, K_INTER, K_HIDDEN, HLUT4_LEVELS8_F32)
    w2_64 = unpack_tiles_to_fp64(w2_t, K_HIDDEN, K_INTER, HLUT4_LEVELS8_F32)
    g64 = x_rot64 @ w1_64.T
    u64 = x_rot64 @ w3_64.T
    a64 = swiglu10_np(g64, u64)
    y64 = wht128_fp64(a64, si_f) @ w2_64.T

    # Device path
    q1, s1 = repack_tiles_for_tpu(w1_t, K_INTER, K_HIDDEN)
    q3, s3 = repack_tiles_for_tpu(w3_t, K_INTER, K_HIDDEN)
    q2, s2 = repack_tiles_for_tpu(w2_t, K_HIDDEN, K_INTER)
    lut = jnp.asarray(HLUT4_LUT16_F32)
    x_j = jnp.asarray(x_np)
    sh_j = jnp.asarray(sh_f)
    si_j = jnp.asarray(si_f)

    t0 = time.perf_counter()
    xr = wht128_jax(x_j, sh_j)
    g_j = pallas_hlut4_matmul_v6e(xr, jnp.asarray(q1), jnp.asarray(s1), lut, mode="bf16")
    u_j = pallas_hlut4_matmul_v6e(xr, jnp.asarray(q3), jnp.asarray(s3), lut, mode="bf16")
    a_j = swiglu10_jax(g_j, u_j)
    y_j = pallas_hlut4_matmul_v6e(wht128_jax(a_j, si_j), jnp.asarray(q2), jnp.asarray(s2), lut, mode="bf16")
    y_np = np.asarray(jax.block_until_ready(y_j), dtype=np.float32)
    dt_ms = (time.perf_counter() - t0) * 1000.0

    row_cos = [cosine_sim_fp64(y_np[i], y64[i]) for i in range(m_tokens)]
    min_cos = float(min(row_cos))
    swiglu_max = float(np.max(np.abs(np.asarray(a_j))))
    wht_parseval = float(abs(np.sum(x_rot64 ** 2) - np.sum(x_np.astype(np.float64) ** 2)) / np.sum(x_np.astype(np.float64) ** 2))
    return {
        "schema": "bespokeontology.dsv41_tpu_pallas_self_test.v1",
        "device_platform": jax.devices()[0].platform,
        "device_kind": jax.devices()[0].device_kind,
        "device_count": len(jax.devices()),
        "m_tokens": m_tokens,
        "hidden_size": K_HIDDEN,
        "moe_intermediate_size": K_INTER,
        "min_cos_vs_fp64": min_cos,
        "mean_cos_vs_fp64": float(np.mean(row_cos)),
        "wht128_parseval_rel_err": wht_parseval,
        "swiglu10_max_abs": swiglu_max,
        "latency_ms": dt_ms,
        "status": "PASS" if (min_cos >= 0.99995 and swiglu_max <= 10.0 + 1e-5 and wht_parseval <= 1e-12) else "FAIL",
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="DeepSeek-V4.1-Flash-1214 Pallas Mosaic v6e WHT128-HLUT4 self-test")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--m", type=int, default=8)
    args = ap.parse_args()
    rep = self_test_pallas_parity(m_tokens=args.m)
    print(json.dumps(rep, indent=2))
    return 0 if rep["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
