import argparse
import base64
import hashlib
import json
import re
import statistics
import struct
import threading
import time
from pathlib import Path

from bench_text import meminfo, open_request

CAPTION = "A calm mountain landscape at dawn with a small lake and soft blue reflections."
FILLER = " background"
SEEDS = (32, 33, 34)


def prepare_prompts(tokenizer_path, lengths, output_path):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(tokenizer_path))

    def length(text):
        return len(tokenizer.encode(text, add_special_tokens=False).ids)

    prompts = {}
    for target in lengths:
        count = max(0, target - length(CAPTION))
        for _ in range(8):
            text = CAPTION + FILLER * count
            actual = length(text)
            if actual == target:
                break
            count = max(0, count + target - actual)
        if actual != target:
            raise RuntimeError(f"Unable to construct a prompt of {target} tokens")
        wrapped = (
            "<|im_start|>user\n" + text +
            "<|im_end|>\n<|im_start|>assistant\n<|boi_token|><|tms_token|>"
        )
        prompts[str(target)] = {"prompt": text, "wrapped_tokens": length(wrapped)}
    output_path.write_text(json.dumps(prompts), encoding="utf-8")


def generate(url, text, seed, timeout):
    parameters = {
        "prompt": text, "seed": seed, "width": 1024, "height": 1024,
        "steps": 50, "cfg_scale": 5, "batch_size": 1, "sampler_name": "euler",
    }
    stop = threading.Event()
    samples = [meminfo()]

    def sample_memory():
        while not stop.wait(0.1):
            samples.append(meminfo())

    worker = threading.Thread(target=sample_memory, daemon=True)
    worker.start()
    try:
        started = time.perf_counter()
        with open_request(url + "/sdapi/v1/txt2img", parameters, timeout) as response:
            data = json.load(response)
        elapsed = time.perf_counter() - started
    finally:
        stop.set()
        worker.join()
        samples.append(meminfo())

    if len(data.get("images", [])) != 1:
        raise RuntimeError("Image server did not return one image")
    png = base64.b64decode(data["images"][0], validate=True)
    if not png.startswith(b"\x89PNG\r\n\x1a\n") or struct.unpack(">II", png[16:24]) != (1024, 1024):
        raise RuntimeError("Image response is not a 1024 x 1024 PNG")
    return elapsed, max(
        sample["MemTotal"] - sample["MemAvailable"] for sample in samples
    ) / 1048576


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", type=Path, metavar="TOKENIZER")
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--url", default="http://127.0.0.1:18081")
    parser.add_argument("--lengths", nargs="+", type=int, default=[1024, 4096, 32768])
    parser.add_argument("--timeout", type=int, default=3600)
    parser.add_argument("--idle-used-gib", type=float)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--server-log", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--run-id")
    args = parser.parse_args()
    if args.prepare:
        prepare_prompts(args.prepare, args.lengths, args.prompts)
        return
    if args.idle_used_gib is None or not args.output or not args.server_log:
        parser.error("a baseline, output file and server log are required")
    if bool(args.checkpoint) != bool(args.run_id):
        parser.error("--checkpoint and --run-id must be provided together")

    prompts = json.loads(args.prompts.read_text(encoding="utf-8"))
    completed = {}
    if args.checkpoint and args.checkpoint.exists():
        saved = json.loads(args.checkpoint.read_text(encoding="utf-8"))
        completed = {(row["target_input_tokens"], row["seed"]): row for row in saved}
        if len(completed) != len(saved):
            raise ValueError("Duplicate samples in the HiDream checkpoint")
    if any((length, seed) not in completed for length in args.lengths for seed in SEEDS):
        generate(args.url, CAPTION, 31, args.timeout)
    with args.output.open("a", encoding="utf-8") as output, args.server_log.open(
        encoding="utf-8", errors="replace"
    ) as server_log:
        server_log.seek(0, 2)
        for length in args.lengths:
            record = {"model": "HiDream-O1-Image", "target_input_tokens": length}
            try:
                times = []
                peaks = []
                prompt = prompts[str(length)]
                digest = hashlib.sha256(prompt["prompt"].encode("utf-8")).hexdigest()
                for seed in SEEDS:
                    sample = completed.get((length, seed))
                    if sample is not None:
                        if sample["prompt_sha256"] != digest or sample["wrapped_tokens"] != prompt["wrapped_tokens"]:
                            raise ValueError(f"Checkpoint prompt changed for length {length}, seed {seed}")
                    else:
                        offset = server_log.tell()
                        elapsed, peak = generate(args.url, prompt["prompt"], seed, args.timeout)
                        marker = rf"AIPC prompt tokens: {prompt['wrapped_tokens']}\s+---"
                        for _ in range(20):
                            server_log.seek(offset)
                            if re.search(marker, server_log.read()):
                                break
                            time.sleep(0.25)
                        else:
                            raise RuntimeError("Runtime did not confirm the expected encoded prompt length")
                        sample = {
                            "run_id": args.run_id, "target_input_tokens": length, "seed": seed,
                            "wrapped_tokens": prompt["wrapped_tokens"], "prompt_sha256": digest,
                            "resolution": "1024x1024", "steps": 50, "sampler": "euler", "cfg_scale": 5,
                            "elapsed_s": elapsed, "peak_used_gib": peak,
                            "idle_used_gib": args.idle_used_gib,
                            "memory_peak_increase_gib": peak - args.idle_used_gib,
                        }
                        completed[length, seed] = sample
                        if args.checkpoint:
                            incoming = args.checkpoint.with_suffix(".json.incoming")
                            incoming.write_text(
                                json.dumps(list(completed.values()), indent=2) + "\n", encoding="utf-8",
                            )
                            incoming.replace(args.checkpoint)
                    times.append(sample["elapsed_s"])
                    peaks.append(sample["memory_peak_increase_gib"])
                    print(
                        f"HiDream {length} tokens, image {len(times)}: {times[-1]:.2f} s",
                        flush=True,
                    )
                record.update(
                    status="ok", resolution="1024x1024", steps=50, output_images=3,
                    memory_peak_increase_gib=max(peaks),
                    first_image_s=times[0], sustained_s_per_image=statistics.mean(times[1:]),
                    image_request_times_s=times,
                )
            except (OSError, RuntimeError, ValueError) as error:
                record.update(status="failed", error=str(error))
            output.write(json.dumps(record) + "\n")
            output.flush()
            print(json.dumps(record), flush=True)
            if args.checkpoint and record["status"] == "failed":
                raise SystemExit(1)


if __name__ == "__main__":
    main()
