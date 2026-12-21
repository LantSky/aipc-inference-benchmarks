import argparse
import json
import random
import statistics
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE_TEXT = """A local operations team is reviewing a project handover. The report includes
the purpose of the work, measurements from the equipment, open questions, and
actions for the next shift. Each record has an owner, a date, and a short note.
The team reviews the records in order and identifies any facts that need to be
confirmed before the summary is distributed."""
INSTRUCTION = "\n\nContinue the project handover in clear and complete sentences:\n"


def meminfo():
    values = {}
    with open("/proc/meminfo", encoding="ascii") as handle:
        for line in handle:
            name, tail = line.split(":", 1)
            if name in {"MemTotal", "MemAvailable", "SwapTotal", "SwapFree"}:
                values[name] = int(tail.split()[0])
    return values


def read_json(url, payload=None):
    with open_request(url, payload, 30) as response:
        return json.load(response)


def open_request(url, payload, timeout):
    body = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(url, data=body)
    if body is not None:
        request.add_header("Content-Type", "application/json")
    try:
        return urllib.request.urlopen(request, timeout=timeout)
    except urllib.error.HTTPError as error:
        details = error.read(2000).decode(errors="replace")
        raise RuntimeError(f"HTTP {error.code}: {details}") from error


def run_request(url, model, prompt, output_tokens, timeout):
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": output_tokens,
        "temperature": 0,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
        "return_token_ids": True,
    }
    stop = threading.Event()
    samples = [meminfo()]

    def sample_memory():
        while not stop.wait(0.1):
            samples.append(meminfo())

    sampler = threading.Thread(target=sample_memory, daemon=True)
    sampler.start()
    first_token = last_token = usage = None
    saw_done = False
    try:
        start = time.perf_counter()
        with open_request(url + "/v1/completions", payload, timeout) as response:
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
                    if choice.get("token_ids") or choice.get("text"):
                        if first_token is None:
                            first_token = arrived
                        last_token = arrived
    finally:
        stop.set()
        sampler.join()
        samples.append(meminfo())

    if not saw_done or first_token is None or not usage:
        raise RuntimeError("Incomplete stream or missing token usage")
    if usage["prompt_tokens"] != len(prompt) or usage["completion_tokens"] != output_tokens:
        raise RuntimeError(f"Unexpected token counts: {usage}")
    peak = max(samples, key=lambda value: value["MemTotal"] - value["MemAvailable"])
    return {
        "prompt_tokens": usage["prompt_tokens"],
        "output_tokens": usage["completion_tokens"],
        "ttft_ms": (first_token - start) * 1000,
        "tpot_ms": (last_token - first_token) * 1000 / (output_tokens - 1),
        "peak_used_gib": (peak["MemTotal"] - peak["MemAvailable"]) / 1048576,
        "peak_swap_used_gib": max(
            value["SwapTotal"] - value["SwapFree"] for value in samples
        ) / 1048576,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:18080")
    parser.add_argument("--model", required=True)
    parser.add_argument("--lengths", nargs="+", type=int, default=[1024, 4096, 32768])
    parser.add_argument("--output-tokens", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--idle-used-gib", required=True, type=float)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output_tokens < 2 or args.repeats < 1:
        parser.error("at least two output tokens and one repeat are required")

    def tokenize(text):
        return read_json(
            args.url + "/tokenize",
            {"model": args.model, "prompt": text, "add_special_tokens": False},
        )["tokens"]

    token_bank = list(dict.fromkeys(tokenize(BASE_TEXT)))
    suffix = tokenize(INSTRUCTION)

    def prompt_for(length, seed):
        if length <= len(suffix):
            raise ValueError("input length must exceed the instruction length")
        return random.Random(seed).choices(token_bank, k=length - len(suffix)) + suffix

    run_request(args.url, args.model, prompt_for(1024, 0), min(32, args.output_tokens), args.timeout)
    with args.output.open("a", encoding="utf-8") as output:
        for length in args.lengths:
            cases = []
            for index in range(args.repeats):
                case = {"model": args.model, "target_input_tokens": length, "repeat": index + 1}
                try:
                    case.update(run_request(
                        args.url, args.model, prompt_for(length, 20261130 + (length * 10) + index),
                        args.output_tokens, args.timeout,
                    ))
                    case["increment_peak_gib"] = case["peak_used_gib"] - args.idle_used_gib
                    case["status"] = "ok"
                except (OSError, RuntimeError, ValueError) as error:
                    case.update(status="failed", error=str(error))
                output.write(json.dumps(case) + "\n")
                output.flush()
                print(json.dumps(case), flush=True)
                cases.append(case)
            if all(case["status"] == "ok" for case in cases):
                summary = {
                    "model": args.model, "input_tokens": length, "repeats": len(cases),
                    "memory_peak_increase_gib": max(case["increment_peak_gib"] for case in cases),
                    "ttft_p50_ms": statistics.median(case["ttft_ms"] for case in cases),
                    "tpot_p50_ms": statistics.median(case["tpot_ms"] for case in cases),
                }
                print(json.dumps({"summary": summary}), flush=True)


if __name__ == "__main__":
    main()
