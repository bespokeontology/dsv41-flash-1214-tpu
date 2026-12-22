#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Gate-0 Pallas Mosaic 128 MiB VMEM Benchmark for DeepSeek-V4.1-Flash-1214 (H=5120, I=2304, SwiGLU10)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "tpu"))

from dsv41_pallas_v6e import (
    HLUT4_LEVELS8_F32,
    HLUT4_LUT16_F32,
    K_HIDDEN,
    K_INTER,
    cosine_sim_fp64,
    expand_signs_u64,
    get_last_backend,
    load_hlut4_expert_from_safetensors,
    make_synthetic_hlut4_tiles,
    pallas_hlut4_matmul_v6e,
    probe_pallas_lowering_once,
    repack_tiles_for_tpu,
    swiglu10_jax,
    swiglu10_np,
    unpack_tiles_to_fp64,
    wht128_fp64,
    wht128_jax,
)


def main() -> int:
    ap = argparse.ArgumentParser(description="DeepSeek-V4.1-Flash-1214 Gate-0 TPU Pallas VMEM benchmark")
    ap.add_argument("--shard", default="")
    ap.add_argument("--m", type=int, default=2048)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()

    import jax
    import jax.numpy as jnp

    devs = jax.devices()
    n_dev = len(devs)
    is_tpu = devs[0].platform == "tpu"
    m_eff = args.m if is_tpu else min(64, args.m)

    if args.shard and os.path.isfile(args.shard):
        w1_t, w3_t, w2_t, sh_u64, si_u64, lv8, data_start = load_hlut4_expert_from_safetensors(args.shard, 0, 0, False)
        real_shard = True
    else:
        w1_t = make_synthetic_hlut4_tiles(K_INTER, K_HIDDEN, 121411)
        w3_t = make_synthetic_hlut4_tiles(K_INTER, K_HIDDEN, 121412)
        w2_t = make_synthetic_hlut4_tiles(K_HIDDEN, K_INTER, 121413)
        rng_s = np.random.default_rng(121414)
        sh_u64 = rng_s.integers(0, (1 << 63) - 1, size=(K_HIDDEN // 64,), dtype=np.uint64)
        si_u64 = rng_s.integers(0, (1 << 63) - 1, size=(K_INTER // 64,), dtype=np.uint64)
        lv8 = HLUT4_LEVELS8_F32.copy()
        data_start = 8192
        real_shard = False

    sh_f = expand_signs_u64(sh_u64, K_HIDDEN)
    si_f = expand_signs_u64(si_u64, K_INTER)
    q1, s1 = repack_tiles_for_tpu(w1_t, K_INTER, K_HIDDEN)
    q3, s3 = repack_tiles_for_tpu(w3_t, K_INTER, K_HIDDEN)
    q2, s2 = repack_tiles_for_tpu(w2_t, K_HIDDEN, K_INTER)

    lut = jnp.asarray(np.concatenate([lv8, -lv8]).astype(np.float32))
    q1_j, s1_j = jnp.asarray(q1), jnp.asarray(s1)
    q3_j, s3_j = jnp.asarray(q3), jnp.asarray(s3)
    q2_j, s2_j = jnp.asarray(q2), jnp.asarray(s2)
    sh_j, si_j = jnp.asarray(sh_f), jnp.asarray(si_f)
    probe_pallas_lowering_once()

    @jax.jit
    def fwd_bf16(x):
        xr = wht128_jax(x, sh_j)
        g = pallas_hlut4_matmul_v6e(xr, q1_j, s1_j, lut, mode="bf16")
        u = pallas_hlut4_matmul_v6e(xr, q3_j, s3_j, lut, mode="bf16")
        a = swiglu10_jax(g, u)
        return pallas_hlut4_matmul_v6e(wht128_jax(a, si_j), q2_j, s2_j, lut, mode="bf16")

    rng = np.random.default_rng(20261216)
    x_chk = rng.standard_normal((8, K_HIDDEN)).astype(np.float32) * 0.2
    x_rot64 = wht128_fp64(x_chk, sh_f)
    w1_64 = unpack_tiles_to_fp64(w1_t, K_INTER, K_HIDDEN, lv8)
    w3_64 = unpack_tiles_to_fp64(w3_t, K_INTER, K_HIDDEN, lv8)
    w2_64 = unpack_tiles_to_fp64(w2_t, K_HIDDEN, K_INTER, lv8)
    y_fp64 = wht128_fp64(swiglu10_np(x_rot64 @ w1_64.T, x_rot64 @ w3_64.T), si_f) @ w2_64.T
    y_dev = np.asarray(jax.block_until_ready(fwd_bf16(jnp.asarray(x_chk))), dtype=np.float32)
    min_cos = float(min(cosine_sim_fp64(y_dev[i], y_fp64[i]) for i in range(8)))

    x_bm = jnp.asarray(rng.standard_normal((m_eff, K_HIDDEN)).astype(np.float32) * 0.2)
    _ = jax.block_until_ready(fwd_bf16(x_bm))
    iters = args.iters if is_tpu else 2
    t0 = time.perf_counter()
    for _ in range(iters):
        _ = jax.block_until_ready(fwd_bf16(x_bm))
    dt_ms = ((time.perf_counter() - t0) / iters) * 1000.0
    flops = 2.0 * m_eff * (3.0 * K_HIDDEN * K_INTER)
    per_chip_tflops = (flops / (dt_ms * 1e-3)) / 1e12

    rep = {
        "schema": "bespokeontology.dsv41_1214_tpu_gate0.v1",
        "date_utc": time.strftime("%Y-%m-%d", time.gmtime()),
        "jax_version": jax.__version__,
        "device_platform": devs[0].platform,
        "device_kind": devs[0].device_kind,
        "device_count": n_dev,
        "kernel_backend": get_last_backend(),
        "real_shard": real_shard,
        "data_start_bytes": data_start,
        "m_tokens": m_eff,
        "hidden_size": K_HIDDEN,
        "moe_intermediate_size": K_INTER,
        "min_cos_vs_fp64": min_cos,
        "latency_ms": round(dt_ms, 3),
        "per_chip_bf16_tflops": round(per_chip_tflops, 2),
        "aggregate_bf16_tflops": round(per_chip_tflops * n_dev, 2),
        "status": "PASS" if min_cos >= 0.99995 else "FAIL",
    }
    if args.json_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(rep, fh, indent=2)
            fh.write("\n")
    print("=== JSON_RECEIPT_BEGIN ===")
    print(json.dumps(rep, indent=2))
    print("=== JSON_RECEIPT_END ===")
    return 0 if rep["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
