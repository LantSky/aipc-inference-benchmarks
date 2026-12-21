import argparse
import json
import re
import statistics
from pathlib import Path

MODELS = [
    ("qwen38-27b", "Qwen3.8-27B", "文本", "NVFP4"),
    ("qwen38-flash", "Qwen3.8-Flash-Next 125B-A6B", "文本", "FP4-Local（混合精度）"),
    ("qwen36-35b", "Qwen3.6-35B-A3B", "文本", "NVFP4"),
    ("hidream", "HiDream-O1-Image 8B Full", "图像", "Q4_K_M"),
]
LENGTHS = [(1024, "1K"), (4096, "4K"), (32768, "32K")]


def latest_cases(directory, model):
    files = sorted(directory.glob(f"{model}-*.jsonl"))
    if not files:
        return {}
    results = {}
    for file in files:
        run = {}
        for line in file.read_text(encoding="utf-8").splitlines():
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            run.setdefault(item["target_input_tokens"], []).append(item)
        for length, samples in run.items():
            previous = results.get(length, [])
            if any(sample["status"] == "ok" for sample in samples) or not any(
                sample["status"] == "ok" for sample in previous
            ):
                results[length] = samples
    return results


def metrics(kind, cases):
    if not cases:
        return "—", "—", "—", "待实测"
    usable = [case for case in cases if case["status"] == "ok"]
    if not usable:
        detail = cases[-1].get("error", "没有有效样本")
        detail = " ".join(detail.split()).replace("|", "/")[:160]
        return "—", "—", "—", f"未取得数值。{detail}"
    if kind == "图像":
        case = usable[-1]
        return (
            f"{case['memory_peak_increase_gib']:.2f}", f"{case['first_image_s']:.2f} s",
            f"{case['sustained_s_per_image']:.2f} s/张", "3 张",
        )
    return (
        f"{max(case['increment_peak_gib'] for case in usable):.2f}",
        f"{statistics.median(case['ttft_ms'] for case in usable):.2f} ms",
        f"{statistics.median(case['tpot_ms'] for case in usable):.2f} ms/token",
        f"{len(usable)}/3 次有效",
    )


def partial_image_measurements(directory):
    progress = directory / "hidream-o1-benchmark.log"
    if not progress.is_file():
        return {}
    samples = {}
    for line in progress.read_text(encoding="utf-8", errors="replace").splitlines():
        match = re.fullmatch(r"HiDream (\d+) tokens, image ([1-3]): ([\d.]+) s", line)
        if match:
            length, index, elapsed = match.groups()
            samples.setdefault(int(length), {})[int(index)] = elapsed
    return samples


def report(directory):
    image_progress = partial_image_measurements(directory)
    lines = [
        "# DGX Spark 推理性能摸测",
        "",
        "| 模型 | 任务 | 权重量化 | 输入长度 | 统一内存峰值增量（GiB） | 首次输出时延 | 持续输出时延 | 状态 |",
        "|---|---|---|---:|---:|---:|---:|---|",
    ]
    for key, model, kind, quantization in MODELS:
        cases = latest_cases(directory, key)
        for length, label in LENGTHS:
            complete = cases.get(length, [])
            values = metrics(kind, complete)
            progress = image_progress.get(length, {})
            if kind == "图像" and 1 in progress and not any(row["status"] == "ok" for row in complete):
                values = "—", f"{progress[1]} s", "—", f"{len(progress)}/3 张已出图"
            lines.append("| " + " | ".join((model, kind, quantization, label, *values)) + " |")
    lines.extend([
        "",
        "- 文本测试使用合成输入，在 Spark 本机发送流式请求，单并发、关闭前缀缓存，固定输出 128 token。每档测三次，首个 token 时延和后续平均每 token 时延分别取三次的中位数。",
        "- 输入长度按 1K = 1024 token 换算。HiDream 的图像提示词封装会额外加入 10 个 token，服务端已核对编码长度。",
        "- 图像固定为 1024 × 1024、50 步。记录预热后首张完整图的响应时间，以及紧接着两张图的平均单张响应时间。",
        "- 统一内存以服务启动前的整机占用为基线，每 100 ms 采样，报告各档推理期间的峰值增量，包含引擎预分配的缓存。vLLM 的 `gpu-memory-utilization` 参数在 Qwen3.8-27B 和 Qwen3.6-35B-A3B 上为 60%，在 Flash-Next 上为 80%。",
        "- 原始样本、模型权重清单和服务日志保存在 `results`。部分测试与后台权重或容器下载重叠。",
        "",
    ])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(report(args.results), encoding="utf-8")


if __name__ == "__main__":
    main()
