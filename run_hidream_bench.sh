#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export LC_ALL=C
mkdir -p logs results
server="$PWD/stable-diffusion.cpp/build/bin/sd-server"
weights="$PWD/models/hidream-o1/hidream-o1-image-Q4_K_M.gguf"
tokenizer="$PWD/models/hidream-o1/tokenizer.json"
port=18081
lengths=("$@")
if ((${#lengths[@]} == 0)); then lengths=(1024 4096 32768); fi
run_id="$(date +%Y%m%d-%H%M%S)"
output_dir=results
prompts_file=results/hidream-prompts.json
sample_options=()
if [[ "${AIPC_MODEL_BENCH:-0}" == 1 ]]; then
  output_dir=modelbenchmark/results
  mkdir -p "$output_dir"
  prompts_file="$output_dir/hidream-$run_id-prompts.json"
  sample_options=(--checkpoint "$output_dir/hidream-samples.json" --run-id "$run_id" --timeout 5400)
fi
test -x "$server"
test -f "$weights"
test -f "$tokenizer"
if curl -sS --connect-timeout 1 "http://127.0.0.1:$port/v1/models" >/dev/null 2>&1; then
  echo "Benchmark port $port already in use" >&2
  exit 1
fi
docker run --rm --network none --user "$(id -u):$(id -g)" --entrypoint python3 \
  -v "$PWD:/bench" nvcr.io/nvidia/vllm:26.05.post1-py3 /bench/bench_image.py \
  --prepare /bench/models/hidream-o1/tokenizer.json --prompts "/bench/$prompts_file" \
  --lengths "${lengths[@]}"
idle="$(awk '/^MemTotal:/{total=$2} /^MemAvailable:/{available=$2} END{print (total-available)/1048576}' /proc/meminfo)"
printf 'Model hidream, idle baseline %.3f GiB, output run %s\n' "$idle" "$run_id"
image_log="logs/hidream-$run_id-server.log"
stdbuf -oL -eL "$server" -m "$weights" --tokenizer "$tokenizer" --listen-ip 127.0.0.1 --listen-port "$port" \
  --flash-attn on --conditioning-cache-size 0 --steps 50 --cfg-scale 5 --sampling-method euler >"$image_log" 2>&1 &
server_pid=$!
cleanup() {
  kill "$server_pid" 2>/dev/null || true
  wait "$server_pid" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 143' TERM
ready=0
for _ in $(seq 1 120); do
  if curl -fsS --max-time 3 "http://127.0.0.1:$port/v1/models" >/dev/null 2>&1; then
    ready=1
    break
  fi
  if ! kill -0 "$server_pid" 2>/dev/null; then
    tail -n 100 "$image_log"
    exit 1
  fi
  sleep 3
done
test "$ready" = 1
python3 -u bench_image.py --prompts "$prompts_file" --idle-used-gib "$idle" \
  --server-log "$image_log" --output "$output_dir/hidream-$run_id.jsonl" --lengths "${lengths[@]}" \
  "${sample_options[@]}"
if [[ "${AIPC_MODEL_BENCH:-0}" == 1 ]]; then
  exit 0
fi
python3 summarize_results.py results results/摸测结果.md
