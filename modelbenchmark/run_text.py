"""Run the upstream performance sample set against the local Spark vLLM server."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import threading
import time
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE / "upstream")]

from bench_text import meminfo, open_request
from modelbench.application.prompt_align import align_messages
from modelbench.domain.models import ChatMessage

REVISION = "44f2d8f1ba63cfebaa7aff5caf5840914b9f5d01"
DATASET_SHA = "fe8f84cf895d5ba1b3efe981e73c1a496d13a75351164ce170b3a7c5f41c1b7d"
BUCKETS = {"1k": 1024, "4k": 4096, "32k": 32768}
SCENARIOS = {
    "knowledge_qa", "instruction_following", "long_context", "math_logic",
    "coding", "general_agent", "search_agent", "multilingual",
}
MAX_OUTPUT = 50
CONTEXT_RESERVE = 128
THINKING = {"enable_thinking": False}
WARMUP = "This is a short warmup request for the benchmark. Reply with the single word: ready."


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_dataset():
    path = HERE / "dataset/testset.jsonl"
    manifest = json.loads((HERE / "dataset/manifest.json").read_text(encoding="utf-8"))
    if sha256(path) != DATASET_SHA or manifest["rows_sha256"] != DATASET_SHA:
        raise ValueError("The dataset or manifest differs from the pinned source")
    with path.open(encoding="utf-8") as source:
        rows = [json.loads(line) for line in source]
    counts = Counter((row["scenario"], row["bucket"]) for row in rows)
    if counts != {(scenario, bucket): 10 for scenario in SCENARIOS for bucket in BUCKETS}:
        raise ValueError("Expected ten distinct samples per scenario and input length")
    if len({row["id"] for row in rows}) != manifest["rows"] or len(rows) != manifest["rows"]:
        raise ValueError("Unexpected sample IDs or count")
    return sorted(rows, key=lambda row: BUCKETS[row["bucket"]])


def recorded_samples(path):
    if not path.exists():
        return {}
    records = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row["status"] == "ok" or row["id"] not in records:
                records[row["id"]] = row
    return records


def messages_payload(messages):
    return [message.model_dump(exclude_none=True) for message in messages]


def count_prompt(url, model, messages, tools=None):
    payload = {
        "model": model,
        "messages": messages_payload(messages),
        "chat_template_kwargs": THINKING,
        "add_generation_prompt": True,
    }
    if tools:
        payload["tools"] = tools
    with open_request(url + "/tokenize", payload, 60) as response:
        return int(json.load(response)["count"])


def prefix_hits(url):
    """Read local and external cache hit counters outside the measurement window."""
    keys = ("vllm:prefix_cache_hits", "vllm:external_prefix_cache_hits")
    with urlopen(url + "/metrics", timeout=10) as response:
        lines = response.read().decode("utf-8").splitlines()
    groups = {}
    for line in lines:
        metric, _, value = line.rpartition(" ")
        name = metric.partition("{")[0]
        for key in keys:
            if name in {key, f"{key}_total"}:
                groups[key] = groups.get(key, 0.0) + float(value)
    if not any(key in groups for key in keys):
        raise RuntimeError("The server exposes no prefix-cache hit counters")
    return groups


def used_memory():
    info = meminfo()
    return (info["MemTotal"] - info["MemAvailable"]) / 1048576


def measure(url, model, messages, tools=None, max_tokens=MAX_OUTPUT, *,
            request_options=None, memory_sampler=used_memory):
    payload = {
        "model": model,
        "messages": messages_payload(messages),
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": THINKING,
        "return_token_ids": True,
    }
    if tools:
        payload["tools"] = tools
    if request_options:
        payload.update(request_options)
    stop = threading.Event()
    samples = [memory_sampler()]

    def sample_memory():
        while not stop.wait(0.1):
            samples.append(memory_sampler())

    watcher = threading.Thread(target=sample_memory, daemon=True)
    watcher.start()
    first = first_visible = last = usage = finish_reason = None
    output, reasoning = [], []
    saw_done = False
    try:
        started = time.perf_counter()
        with open_request(url + "/v1/chat/completions", payload, 1800) as response:
            for line in response:
                arrived = time.perf_counter()
                if not line.startswith(b"data:"):
                    continue
                data = line.split(b":", 1)[1].strip()
                if data == b"[DONE]":
                    saw_done = True
                    break
                event = json.loads(data)
                if "error" in event:
                    raise RuntimeError(str(event["error"]))
                if event.get("usage"):
                    usage = event["usage"]
                for choice in event.get("choices", []):
                    delta = choice.get("delta", {})
                    visible = delta.get("content")
                    thought = delta.get("reasoning_content") or delta.get("reasoning")
                    if visible:
                        output.append(visible)
                        if first_visible is None:
                            first_visible = arrived
                    if thought:
                        reasoning.append(thought)
                    if choice.get("token_ids") or visible or thought or delta.get("tool_calls"):
                        if first is None:
                            first = arrived
                        last = arrived
                    if choice.get("finish_reason") is not None:
                        finish_reason = choice["finish_reason"]
    finally:
        stop.set()
        watcher.join()
        samples.append(memory_sampler())

    if not saw_done or usage is None or first is None or last is None:
        raise RuntimeError("Incomplete streaming response or missing token usage")
    window = last - first
    tokens = usage["completion_tokens"]
    invalid = None
    if tokens < 16:
        invalid = "completion_too_short"
    elif finish_reason == "tool_calls":
        invalid = "tool_calls"
    elif window < 0.05:
        invalid = "decode_window_too_short"
    return {
        "usage": usage,
        "finish_reason": finish_reason,
        "ttft_ms": (first - started) * 1000,
        "ttft_visible_ms": None if first_visible is None else (first_visible - started) * 1000,
        "tpot_ms": None if invalid else window * 1000 / (tokens - 1),
        "gen_tps": None if invalid else (tokens - 1) / window,
        "gen_tps_invalid": invalid,
        "peak_used_gib": max(samples),
        "visible_output": "".join(output),
        "reasoning_output": "".join(reasoning),
    }


def run(args, *, measure_request=measure):
    rows = read_dataset()
    args.output.mkdir(parents=True, exist_ok=True)
    output = args.output / f"{args.model}.jsonl"
    previous = recorded_samples(output)
    pending = [
        row for row in rows
        if row["tokens"] in args.lengths and previous.get(row["id"], {}).get("status") != "ok"
    ]
    if not pending:
        print(f"{args.model}: all requested samples already valid")
        return
    if max(row["tokens"] for row in pending) + MAX_OUTPUT + CONTEXT_RESERVE > args.max_model_len:
        raise ValueError("Server window cannot hold the input, generation and 128-token reserve")

    def count(messages, tools=None):
        return count_prompt(args.url, args.model, messages, tools)

    initial_hits = prefix_hits(args.url)
    if any(initial_hits.values()):
        raise RuntimeError(f"Prefix cache already recorded hits: {initial_hits}")
    warmup = [ChatMessage(role="user", content=WARMUP)]
    warmup_tokens = count(warmup)
    warmup_result = measure(args.url, args.model, warmup, max_tokens=8)
    server_offset = warmup_result["usage"]["prompt_tokens"] - warmup_tokens
    metadata = {
        "model": args.model, "run_id": args.run_id, "image": args.image,
        "source_revision": REVISION, "dataset_sha256": DATASET_SHA,
        "tokenizer_sha256": sha256(args.tokenizer),
        "max_tokens": MAX_OUTPUT, "context_reserve": CONTEXT_RESERVE,
        "max_model_len": args.max_model_len, "server_prompt_offset": server_offset,
        "temperature": 0, "enable_thinking": False, "warmup_per_model": 1,
        "repeats": 1, "cache_mode": "cold", "prefix_cache_enabled": False,
        "prefix_cache_hits_at_start": initial_hits, "idle_used_gib": args.idle_used_gib,
    }
    meta_file = args.output / f"{args.model}-{args.run_id}-run.json"
    meta_file.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    counts = Counter(row["input_tokens"] for row in previous.values() if row["status"] == "ok")
    print(f"{args.model}: begin {len(pending)} samples, token count offset {server_offset:+d}")
    consecutive_errors = 0
    with output.open("a", encoding="utf-8") as stream:
        for index, row in enumerate(pending, 1):
            target = BUCKETS[row["bucket"]]
            sample = {
                "model": args.model, "run_id": args.run_id, "id": row["id"],
                "scenario": row["scenario"], "bucket": row["bucket"],
                "dataset": row["dataset"], "input_tokens": target,
                "task_sha256": row["meta"]["task_sha256"],
            }
            try:
                messages = [ChatMessage.model_validate(message) for message in row["messages"]]
                tools = row.get("tools") or None
                aligning = time.perf_counter()
                prepared, alignment = align_messages(
                    messages, target, lambda msgs, schemas: count(msgs, schemas) + server_offset,
                    tools=tools, tokenizer_path=args.tokenizer,
                )
                if prepared[-1].content != messages[-1].content:
                    raise ValueError("The task message changed during alignment")
                sample["prompt_alignment"] = {
                    **alignment.as_dict(), "server_prompt_offset": server_offset,
                    "latency_ms": (time.perf_counter() - aligning) * 1000,
                }
                sample["tokenized_prompt_tokens"] = alignment.final_tokens
                sample.update(measure_request(args.url, args.model, prepared, tools))
                if sample["usage"]["prompt_tokens"] != target:
                    raise ValueError(f"Billed input token count must be {target}: {sample['usage']}")
                cache = sample["usage"].get("prompt_tokens_details") or {}
                hits = prefix_hits(args.url)
                if cache.get("cached_tokens", 0) != 0 or any(hits.values()):
                    raise RuntimeError(f"Prefix-cache hit during a cold request: {cache}, {hits}")
                sample["cache"] = {"reported_cached_tokens": cache.get("cached_tokens"), "hits": hits}
                sample["memory_peak_increase_gib"] = sample["peak_used_gib"] - args.idle_used_gib
                sample["status"] = "ok"
                counts[target] += 1
                consecutive_errors = 0
            except (OSError, ValueError, RuntimeError) as exc:
                sample.update(status="failed", error=str(exc))
                print(f"{args.model}: {row['id']} failed: {exc}", file=sys.stderr)
                consecutive_errors += 1
            stream.write(json.dumps(sample, ensure_ascii=False) + "\n")
            stream.flush()
            if index == 1 or index % 5 == 0 or index == len(pending):
                print(f"{args.model}: processed {index}/{len(pending)}, valid {dict(sorted(counts.items()))}")
            if consecutive_errors >= 5:
                raise RuntimeError("Five consecutive failures. Check the server and rerun to resume.")
    if any(counts[length] != 80 for length in args.lengths):
        raise RuntimeError(f"Missing valid samples: {dict(counts)}")


def main(*, measure_request=measure):
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--lengths", type=int, nargs="+", choices=BUCKETS.values(), required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--idle-used-gib", required=True, type=float)
    parser.add_argument("--max-model-len", required=True, type=int)
    parser.add_argument("--url", default="http://127.0.0.1:18080")
    parser.add_argument("--output", type=Path, default=HERE / "results")
    run(parser.parse_args(), measure_request=measure_request)


if __name__ == "__main__":
    main()
