#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export LC_ALL=C
name="${1:?choose qwen38-27b, qwen36-35b, or qwen38-flash}"
lengths=("${@:2}")
if (("${#lengths[@]}" == 0)); then
  lengths=(1024 4096 32768)
fi
max_input=0
for length in "${lengths[@]}"; do
  if ((length > max_input)); then max_input="$length"; fi
done
max_model_len=$((max_input + 128))
reference="${AIPC_MODEL_BENCH:-0}"
if [[ "$reference" == 1 ]]; then
  max_model_len=$((max_input + 50 + 128))
fi
mkdir -p logs results

image=nvcr.io/nvidia/vllm:26.10.pre1-py3
memory_fraction=0.60
environment=()
engine=(--no-enable-prefix-caching)
case "$name" in
  qwen38-27b)
    engine+=(--kernel-config '{"linear_backend":"nvfp4_dynamic","nvfp4_dynamic_max_tokens":16,"unquantized_linear_backend":"flashinfer_cudnn","linear_backend_per_quant":{"fp8_w8a8":"cutlass"}}')
    ;;
  qwen36-35b)
    image=nvcr.io/nvidia/vllm:26.05.post1-py3
    ;;
  qwen38-flash)
    image=eugr/spark-vllm-b12x:nightly-20261015
    memory_fraction=0.80
    environment=(--security-opt seccomp=unconfined
      -e VLLM_PLE_TABLE_MEMORY=disk -e B12X_DISK_BACKEND=io_uring
      -e CUTE_DSL_ARCH=sm_121a -e SAFETENSORS_FAST_GPU=1
      -e VLLM_WORKER_MULTIPROC_METHOD=spawn -e VLLM_SSM_CONV_STATE_LAYOUT=DS
      -e VLLM_USE_AOT_COMPILE=1 -e VLLM_USE_MEGA_AOT_ARTIFACT=1
      -e VLLM_USE_V2_MODEL_RUNNER=1 -e B12X_POLICY_MODE=auto
      -e VLLM_MXFP8_LM_HEAD=1 -e VLLM_B12X_MOE_FP4_LAYER_MAX_INPUT_SCALE=w13
      -e VLLM_B12X_MOE_FP4_FORCE_A16=1 -e B12X_W4A16_A4_PREFILL=1)
    engine=(--no-enable-prefix-caching --mamba-cache-mode align --dtype bfloat16
      --quantization modelopt_mixed --block-size 16 --load-format b12x
      --gdn-decode-kernel b12x --linear-backend b12x --moe-backend b12x
      --no-enable-flashinfer-autotune)
    ;;
  *)
    echo "Unknown benchmark model: $name" >&2
    exit 2
    ;;
esac

weights="$PWD/models/$name"
if [[ "$name" == qwen38-flash && "${AIPC_FLASH_RUNTIME:-}" == ngc ]]; then
  image=nvcr.io/nvidia/vllm:26.10.pre1-py3
  weights="$PWD/models/qwen38-flash-ngc"
  environment=(-e VLLM_WORKER_MULTIPROC_METHOD=spawn -e VLLM_USE_V2_MODEL_RUNNER=1)
  engine=(--no-enable-prefix-caching --dtype bfloat16
    --quantization modelopt_mixed --block-size 16 --load-format safetensors
    --linear-backend b12x --moe-backend b12x --no-enable-flashinfer-autotune
    --engram-config '{"host_file_gather":true}')
fi
test -f "$weights/benchmark-download.json"
docker image inspect "$image" --format '{{.Id}}'
port=18080
if curl -sS --connect-timeout 1 "http://127.0.0.1:$port/health" >/dev/null 2>&1; then
  echo "Benchmark port $port already in use" >&2
  exit 1
fi
run_id="$(date +%Y%m%d-%H%M%S)"
idle="$(awk '/^MemTotal:/{total=$2} /^MemAvailable:/{available=$2} END{print (total-available)/1048576}' /proc/meminfo)"
printf 'Model %s, idle baseline %.3f GiB, max-model-len %s, output run %s\n' "$name" "$idle" "$max_model_len" "$run_id"
container=""
cleanup() {
  if [[ -n "$container" ]]; then
    docker logs "$container" >"logs/$name-$run_id-server.log" 2>&1 || true
    docker stop -t 8 "$container" >/dev/null 2>&1 || true
    docker rm "$container" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT
trap 'exit 143' TERM
container="$(docker run -d --pull never --name "aipc-bench-$name-$run_id" \
  --gpus all --ipc host --network host --shm-size=16g --ulimit memlock=-1 \
  --ulimit stack=67108864 --entrypoint '' "${environment[@]}" \
  -e HF_HUB_OFFLINE=1 -v "$weights:/bench-model:ro" "$image" \
  vllm serve /bench-model --served-model-name "$name" \
  --host 127.0.0.1 --port "$port" --language-model-only \
  --kv-cache-dtype fp8 --max-model-len "$max_model_len" --max-num-seqs 1 \
  --enable-chunked-prefill --max-num-batched-tokens 4096 \
  --gpu-memory-utilization "$memory_fraction" "${engine[@]}")"
echo "Container: $container"
ready=0
for _ in $(seq 1 180); do
  if curl -fsS --max-time 3 "http://127.0.0.1:$port/health" >/dev/null 2>&1; then
    ready=1
    break
  fi
  if [[ "$(docker inspect -f '{{.State.Running}}' "$container" 2>/dev/null || true)" != true ]]; then
    docker logs --tail 100 "$container" || true
    exit 1
  fi
  sleep 5
done
if ((ready == 0)); then
  echo "vLLM failed to become ready within the startup window" >&2
  exit 1
fi
if [[ "$reference" == 1 ]]; then
  docker run --rm --pull never --network host --user "$(id -u):$(id -g)" \
    -e PYTHONDONTWRITEBYTECODE=1 --entrypoint python3 -v "$PWD:/bench" -w /bench "$image" \
    -u modelbenchmark/run_text.py --model "$name" --lengths "${lengths[@]}" \
    --tokenizer "/bench/models/$(basename "$weights")/tokenizer.json" \
    --idle-used-gib "$idle" --max-model-len "$max_model_len" --image "$image" --run-id "$run_id"
  exit
fi
python3 -u bench_text.py --model "$name" --lengths "${lengths[@]}" --idle-used-gib "$idle" \
  --output "results/$name-$run_id.jsonl"

python3 summarize_results.py results results/摸测结果.md
