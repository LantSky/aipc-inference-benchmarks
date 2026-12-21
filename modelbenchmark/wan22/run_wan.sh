#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export LC_ALL=C

image=foxengineai/vllm-omni-gb10:latest
image_id="$(docker image inspect "$image" --format '{{.Id}}')"
if [[ "$image_id" != sha256:3bbce36a704b7bb15270836993a60cb2c4e37d81b4990988d9f96d83efa0d9fc ]]; then
  echo "Unexpected image ID: $image_id" >&2
  exit 1
fi
running="$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader)"
if [[ -n "$running" ]]; then
  printf 'GPU already in use:\n%s\n' "$running" >&2
  exit 1
fi

run_id="$(date +%Y%m%d-%H%M%S)"
output="$PWD/modelbenchmark/wan22/runs/$run_id"
mkdir -p "$output"
printf 'Wan output run %s\n' "$run_id"
{
  date -Is
  hostname
  uname -srmo
  printf '%s %s\n' "$image" "$image_id"
  nvidia-smi --query-gpu=name,driver_version,temperature.gpu --format=csv,noheader
  awk '/^MemTotal:|^MemAvailable:|^SwapTotal:|^SwapFree:/' /proc/meminfo
} >"$output/environment.txt"
idle="$(awk '/^MemTotal:/{total=$2} /^MemAvailable:/{available=$2} END{printf "%.6f", (total-available)/1048576}' /proc/meminfo)"
docker run --rm --pull never --gpus all --network none --ipc host --shm-size 16g \
  --name "aipc-wan22-$run_id" --user "$(id -u):$(id -g)" \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e XDG_CACHE_HOME=/output/.cache \
  -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONWARNINGS=ignore::FutureWarning \
  -e PYTHONPATH=/bench/modelbenchmark/wan22/vendor/ftfy-6.3.1-py3-none-any.whl \
  -v "$PWD:/bench:ro" -v "$output:/output" -w /output --entrypoint python3 "$image_id" \
  -u /bench/modelbenchmark/wan22/run_wan.py \
  --model /bench/models/wan22-t2v-a14b-diffusers \
  --reference /bench/modelbenchmark/wan22/reference --output /output \
  --image "$image@$image_id" --idle-used-gib "$idle" "$@"
