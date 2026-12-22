#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Track 2 Cloud TPU v2alpha1 Spot / Flex-Start Validation Driver with Guaranteed Auto-Teardown
# Enforces POSIX EXIT/INT/TERM cleanup trap + detached 40-minute local hard-kill watchdog.
# Keeps 0 GCP project IDs, 0 zone names, and 0 tokens hardcoded in git-tracked files.
#
# Usage:
#   TPU_ZONES="..." bash tools/run_trillium_v6e_bench.sh v6e-8   # Provision transient v6e-8, run Stage D+, tear down
#   TPU_ZONES="..." bash tools/run_trillium_v6e_bench.sh v6e-1   # Provision transient v6e-1 Colab parity, tear down
#   bash tools/run_trillium_v6e_bench.sh sweep                   # Assert nodes: [] and queuedResources: [] via REST

set -euo pipefail

MODE="${1:-sweep}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WATCHDOG_SECONDS="${TPU_WATCHDOG_SECONDS:-2400}" # Hard 40-minute watchdog
MAIN_PID=$$
WATCHDOG_PID=""
ACTIVE_NODE=""
ACTIVE_ZONE=""
_CLEANED=0

PROJ="${GCP_PROJECT_ID:-$(gcloud config get-value project 2>/dev/null || true)}"
if [[ -z "$PROJ" || "$PROJ" == "(unset)" ]]; then
  echo "[TPU-V2A1] ERROR: GCP project unset; set GCP_PROJECT_ID or gcloud config." >&2
  exit 1
fi

get_token() {
  gcloud auth print-access-token 2>/dev/null
}

rest_delete_node() {
  local zone="$1"
  local node="$2"
  local tok
  tok="$(get_token)"
  curl -sS -X DELETE -H "Authorization: Bearer ${tok}" \
    "https://tpu.googleapis.com/v2alpha1/projects/${PROJ}/locations/${zone}/nodes/${node}" >/dev/null 2>&1 || true
}

rest_assert_zero_nodes() {
  local delete_any="${1:-0}"
  local tok nodes_json qrs_json n_cnt q_cnt
  tok="$(get_token)"
  nodes_json="$(curl -fsS -H "Authorization: Bearer ${tok}" \
    "https://tpu.googleapis.com/v2alpha1/projects/${PROJ}/locations/-/nodes")"
  qrs_json="$(curl -fsS -H "Authorization: Bearer ${tok}" \
    "https://tpu.googleapis.com/v2alpha1/projects/${PROJ}/locations/-/queuedResources")"
  if [[ "$delete_any" == "1" ]]; then
    for full in $(echo "$nodes_json" | jq -r '.nodes[]?.name // empty'); do
      local z n
      z="$(echo "$full" | cut -d/ -f4)"
      n="$(echo "$full" | cut -d/ -f6)"
      echo "[TPU-V2A1] Deleting residual node ${n}..."
      rest_delete_node "$z" "$n"
    done
    for full in $(echo "$qrs_json" | jq -r '.queuedResources[]?.name // empty'); do
      local z q
      z="$(echo "$full" | cut -d/ -f4)"
      q="$(echo "$full" | cut -d/ -f6)"
      curl -sS -X DELETE -H "Authorization: Bearer ${tok}" \
        "https://tpu.googleapis.com/v2alpha1/projects/${PROJ}/locations/${z}/queuedResources/${q}?force=true" >/dev/null 2>&1 || true
    done
    sleep 5
    tok="$(get_token)"
    nodes_json="$(curl -fsS -H "Authorization: Bearer ${tok}" \
      "https://tpu.googleapis.com/v2alpha1/projects/${PROJ}/locations/-/nodes")"
    qrs_json="$(curl -fsS -H "Authorization: Bearer ${tok}" \
      "https://tpu.googleapis.com/v2alpha1/projects/${PROJ}/locations/-/queuedResources")"
  fi
  n_cnt="$(echo "$nodes_json" | jq '(.nodes // []) | length')"
  q_cnt="$(echo "$qrs_json" | jq '(.queuedResources // []) | length')"
  echo "[TPU-V2A1] REST sweep: nodes=${n_cnt} queuedResources=${q_cnt}"
  test "$n_cnt" -eq 0 && test "$q_cnt" -eq 0
}

if [[ "$MODE" == "sweep" ]]; then
  rest_assert_zero_nodes 0
  exit $?
fi

cleanup() {
  local rc=$?
  if [[ "$_CLEANED" == "1" ]]; then
    return "$rc"
  fi
  _CLEANED=1
  if [[ -n "$WATCHDOG_PID" ]]; then
    pkill -P "$WATCHDOG_PID" 2>/dev/null || true
    kill "$WATCHDOG_PID" 2>/dev/null || true
  fi
  if [[ -n "$ACTIVE_NODE" && -n "$ACTIVE_ZONE" ]]; then
    echo "[TPU-V2A1] Teardown: deleting ${ACTIVE_NODE}..."
    rest_delete_node "$ACTIVE_ZONE" "$ACTIVE_NODE"
    for _ in $(seq 1 30); do
      local tok st
      tok="$(get_token)"
      st="$(curl -sS -o /dev/null -w '%{http_code}' -H "Authorization: Bearer ${tok}" \
        "https://tpu.googleapis.com/v2alpha1/projects/${PROJ}/locations/${ACTIVE_ZONE}/nodes/${ACTIVE_NODE}")"
      if [[ "$st" == "404" ]]; then break; fi
      sleep 4
    done
  fi
  rest_assert_zero_nodes 1 || true
  return "$rc"
}
trap cleanup EXIT INT TERM

# Detached 40-minute local hard-kill watchdog
(
  sleep "$WATCHDOG_SECONDS"
  echo "[TPU-V2A1] HARD WATCHDOG (${WATCHDOG_SECONDS}s) EXPIRED - terminating PID ${MAIN_PID}" >&2
  kill -TERM "$MAIN_PID" 2>/dev/null || true
  sleep 10
  kill -KILL "$MAIN_PID" 2>/dev/null || true
) &
WATCHDOG_PID=$!

ACCEL_TYPE="$MODE"
PROFILE="v6e-8"
OUT_RECEIPT="$ROOT/artifacts/gate_tpu_v6e8_dsv41_1214_stage_d_receipt.json"
GATE0_RECEIPT="$ROOT/artifacts/gate0_tpu_v6e8_pallas_receipt.json"
if [[ "$MODE" == "v6e-1" ]]; then
  PROFILE="colab-v6e-1"
  OUT_RECEIPT="$ROOT/artifacts/gate0_tpu_v6e1_colab_parity_receipt.json"
  GATE0_RECEIPT="$ROOT/artifacts/gate0_tpu_v6e1_pallas_receipt.json"
fi

NODE_NAME="${TPU_NODE_NAME:-dsv41-${MODE}-$(date -u +%H%M%S)}"
RUNTIME_VERS="${TPU_RUNTIME_VERSIONS:-v6e-ubuntu-2404 v2-alpha-tpuv6e}"
if [[ -z "${TPU_ZONES:-}" ]]; then
  echo "[TPU-V2A1] ERROR: Set TPU_ZONES environment variable (comma or space separated) at runtime." >&2
  exit 2
fi

CREATED=0
for rt in ${RUNTIME_VERS}; do
  for tier in "--spot" ""; do
    for z in ${TPU_ZONES//,/ }; do
      echo "[TPU-V2A1] Attempting create node=${NODE_NAME} accel=${ACCEL_TYPE} runtime=${rt} tier=${tier:-on-demand}..."
      if gcloud compute tpus tpu-vm create "$NODE_NAME" \
           --zone="$z" \
           --accelerator-type="$ACCEL_TYPE" \
           --version="$rt" \
           $tier \
           --quiet; then
        ACTIVE_NODE="$NODE_NAME"
        ACTIVE_ZONE="$z"
        CREATED=1
        echo "[TPU-V2A1] Provisioned ${ACCEL_TYPE} node=${NODE_NAME} runtime=${rt} tier=${tier:-on-demand}."
        break 3
      else
        gcloud compute tpus tpu-vm delete "$NODE_NAME" --zone="$z" --quiet 2>/dev/null || true
      fi
    done
  done
done

if [[ "$CREATED" != "1" ]]; then
  echo "[TPU-V2A1] ERROR: Failed to provision ${ACCEL_TYPE} in any candidate runtime zone." >&2
  exit 1
fi

# Wait for SSH readiness and push clean source bundle (0 tokens, 0 credentials)
for _ in $(seq 1 20); do
  if gcloud compute tpus tpu-vm ssh "$ACTIVE_NODE" --zone="$ACTIVE_ZONE" --quiet --command="mkdir -p /tmp/dsv41_tpu/{src,tpu,tools/net,iso-audit-pack/artifacts,iso-audit-pack/receipts,artifacts}" 2>/dev/null; then
    break
  fi
  sleep 5
done

tar -C "$ROOT" -cf /tmp/dsv41_tpu_bundle.tar \
  Makefile src tpu tools/tpu_pallas_gate0_bench.py tools/dsv41_sub_isa_verifier.cpp \
  tools/dsv41_safetensors_param_verifier.cpp tools/net/dsv41_hf_pull.cpp \
  iso-audit-pack/artifacts/applied_ontology_overlay.safetensors \
  iso-audit-pack/artifacts/stage_d_real_logits.bin
gcloud compute tpus tpu-vm scp --zone="$ACTIVE_ZONE" --quiet /tmp/dsv41_tpu_bundle.tar "${ACTIVE_NODE}:/tmp/dsv41_tpu_bundle.tar"
rm -f /tmp/dsv41_tpu_bundle.tar

gcloud compute tpus tpu-vm ssh "$ACTIVE_NODE" --zone="$ACTIVE_ZONE" --quiet --command="bash -s -- ${PROFILE}" <<'REMOTEEOF'
set -euo pipefail
PROFILE="$1"
mkdir -p /tmp/dsv41_tpu
tar -xf /tmp/dsv41_tpu_bundle.tar -C /tmp/dsv41_tpu
cd /tmp/dsv41_tpu
export LIBTPU_INIT_ARGS="--xla_tpu_scoped_vmem_limit_kib=65536 --xla_tpu_use_enhanced_launch_barrier=true"

# Ensure Python + jax[tpu] >= 0.11.2 + numpy
PY_BIN="$(command -v python3)"
if ! "$PY_BIN" -c 'import jax, numpy; devs = jax.devices(); assert devs[0].platform == "tpu"' 2>/dev/null; then
  if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
  fi
  uv venv --python 3.12 /tmp/tpu_venv || uv venv /tmp/tpu_venv
  uv pip install --python /tmp/tpu_venv/bin/python -U "jax[tpu]>=0.11.2" numpy || \
    uv pip install --python /tmp/tpu_venv/bin/python -U "jax[tpu]>=0.11.2" numpy -f https://storage.googleapis.com/jax-releases/libtpu_releases.html
  PY_BIN="/tmp/tpu_venv/bin/python"
fi

# Compile host C++17 verifier, AVX-512/Engram shared library, and isolated HF puller
mkdir -p bin bin_net build artifacts iso-audit-pack/receipts
g++ -std=c++17 -O3 -Wall -Wextra -Werror -Wno-unused-parameter -fPIE -pie -Wl,-z,relro,-z,now -Wl,-z,noexecstack -Wl,--build-id=sha1 -Isrc tools/dsv41_sub_isa_verifier.cpp -o bin/dsv41_sub_isa_verifier -pthread
g++ -std=c++17 -O3 -fPIC -shared -Wall -Wextra -Werror -Wno-unused-parameter -Wl,-z,relro,-z,now -Wl,-z,noexecstack -fopenmp -Isrc src/dsv41_host_avx512_hlut4.cpp src/dsv41_engram_ddr5_gather.cpp -o build/libdsv41_host_avx512.so -pthread
g++ -std=c++17 -O3 -Wall -Wextra -Werror -Wno-unused-parameter -fPIE -pie -Wl,-z,relro,-z,now -Wl,-z,noexecstack -Isrc tools/net/dsv41_hf_pull.cpp -o bin_net/dsv41_hf_pull -pthread

# Pull representative live 8,192 B DMA-aligned layer_00 shard + DeepSeek-ViT directly into /dev/shm (0 tokens in /dev/shm!)
sudo mount -o remount,size=32G /dev/shm 2>/dev/null || true
mkdir -p /dev/shm/dsv41_weights
./bin_net/dsv41_hf_pull \
  --repo kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-WHT128-HLUT4 \
  --revision main \
  --out-dir /dev/shm/dsv41_weights \
  --filter hlut4_layer_00.safetensors \
  --filter dsv41_vit_bf16.safetensors \
  --filter router_perm.safetensors \
  --workers 16 --range-mib 64 \
  --json-out /tmp/dsv41_tpu/artifacts/tpu_hf_pull_receipt.json

# 1. Host C++17 Sub-ISA 9/9 verifier (S1..S9 + 9/9 negative controls)
./bin/dsv41_sub_isa_verifier --self-test-sub-isa \
  --overlay iso-audit-pack/artifacts/applied_ontology_overlay.safetensors \
  --real-logits iso-audit-pack/artifacts/stage_d_real_logits.bin \
  --json /tmp/dsv41_tpu/artifacts/sub_isa_invariant_receipt.json

# 2. Gate-0 Pallas Mosaic 128 MiB VMEM benchmark on live 8,192 B shard
"$PY_BIN" tools/tpu_pallas_gate0_bench.py \
  --shard /dev/shm/dsv41_weights/experts_hlut4/hlut4_layer_00.safetensors \
  --m 2048 --iters 10 \
  --json-out /tmp/dsv41_tpu/artifacts/gate0_receipt.json

# 3. Full Stage D+ Engine benchmark (prefill, 1M HSI 3/3 needles, 3L DSpark, 32L ViT, 4L T_safe, .kvblk v2)
"$PY_BIN" tpu/dsv41_tpu_v6e8_engine.py \
  --bench-all --applied-ontology-mode --self-test-sub-isa \
  --profile "$PROFILE" \
  --weight-root /dev/shm/dsv41_weights \
  --overlay iso-audit-pack/artifacts/applied_ontology_overlay.safetensors \
  --real-logits iso-audit-pack/artifacts/stage_d_real_logits.bin \
  --json-out /tmp/dsv41_tpu/artifacts/stage_dplus_receipt.json \
  --sub-isa-json-out /tmp/dsv41_tpu/artifacts/sub_isa_invariant_receipt.json

# Verify DEV_SHM_HF_TOK_COUNT == 0
test "$(find /dev/shm -maxdepth 2 -name '*hf_tok*' 2>/dev/null | wc -l)" -eq 0
REMOTEEOF

mkdir -p "$ROOT/artifacts"
gcloud compute tpus tpu-vm scp --zone="$ACTIVE_ZONE" --quiet \
  "${ACTIVE_NODE}:/tmp/dsv41_tpu/artifacts/stage_dplus_receipt.json" "$OUT_RECEIPT"
gcloud compute tpus tpu-vm scp --zone="$ACTIVE_ZONE" --quiet \
  "${ACTIVE_NODE}:/tmp/dsv41_tpu/artifacts/gate0_receipt.json" "$GATE0_RECEIPT"
gcloud compute tpus tpu-vm scp --zone="$ACTIVE_ZONE" --quiet \
  "${ACTIVE_NODE}:/tmp/dsv41_tpu/artifacts/sub_isa_invariant_receipt.json" "$ROOT/artifacts/sub_isa_invariant_tpu_${MODE}_receipt.json"

echo "[TPU-V2A1] Receipts downloaded cleanly; trap will now delete ${ACTIVE_NODE} and assert nodes == 0."
