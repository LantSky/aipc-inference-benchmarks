"""Validate the sample records and generate the Spark performance table."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import mean, median

from bench_image import SEEDS
from summarize_results import LENGTHS, MODELS


HERE = Path(__file__).resolve().parent
SOURCE = "https://github.com/JunGNB/ai_project/tree/44f2d8f1ba63cfebaa7aff5caf5840914b9f5d01/modelbenchmark"


def load_dataset():
    manifest = json.loads((HERE / "dataset/manifest.json").read_text(encoding="utf-8"))
    with (HERE / "dataset/testset.jsonl").open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != manifest["rows_sha256"]:
            raise ValueError("Test set SHA-256 does not match the manifest")
        stream.seek(0)
        rows = [json.loads(line) for line in stream]
    samples = {row["id"]: row for row in rows}
    if len(samples) != manifest["rows"] or len(rows) != len(samples):
        raise ValueError("Unexpected number of unique dataset samples")
    return samples, manifest


def read_model(directory, model, samples, manifest, complete):
    path = directory / f"{model}.jsonl"
    if not path.exists():
        return {}
    valid = {}
    metadata = {}
    with path.open("rb") as stream:
        for line_number, line in enumerate(stream, 1):
            if not complete and not line.endswith(b"\n"):
                break
            record = json.loads(line)
            if record["status"] != "ok":
                continue
            sample_id = record["id"]
            source = samples[sample_id]
            run_id = record["run_id"]
            if run_id not in metadata:
                meta_path = directory / f"{model}-{run_id}-run.json"
                metadata[run_id] = json.loads(meta_path.read_text(encoding="utf-8"))
            run = metadata[run_id]
            count = source["tokens"]
            cache = record["cache"]
            usage = record["usage"]
            tpot = record["tpot_ms"]
            tps = record["gen_tps"]
            if (
                sample_id in valid
                or record["model"] != model
                or run["model"] != model
                or run["dataset_sha256"] != manifest["rows_sha256"]
                or run["max_tokens"] != manifest["max_tokens"]
                or run["temperature"] != 0
                or run["enable_thinking"]
                or run["prefix_cache_enabled"]
                or source["scenario"] != record["scenario"]
                or source["bucket"] != record["bucket"]
                or source["meta"]["task_sha256"] != record["task_sha256"]
                or record["input_tokens"] != count
                or record["tokenized_prompt_tokens"] != count
                or usage["prompt_tokens"] != count
                or not 1 <= usage["completion_tokens"] <= run["max_tokens"]
                or cache["reported_cached_tokens"] not in (None, 0)
                or not cache["hits"]
                or any(cache["hits"].values())
                or not math.isfinite(record["ttft_ms"])
                or record["ttft_ms"] < 0
                or not math.isfinite(record["memory_peak_increase_gib"])
                or (tpot is None) != (tps is None)
                or (tpot is None) != (record["gen_tps_invalid"] is not None)
                or (
                    tpot is not None
                    and (
                        usage["completion_tokens"] < 16
                        or tpot * (usage["completion_tokens"] - 1) < 50
                        or not math.isclose(tpot * tps, 1000)
                    )
                )
            ):
                raise ValueError(f"{path}:{line_number}: invalid or duplicate measured sample")
            valid[sample_id] = record
    return valid


def format_metrics(rows, target_count):
    if not rows:
        return ("—", "—", "—", "—", f"0/{target_count}", "0")
    speed_rows = [row for row in rows if row["tpot_ms"] is not None]
    tpot = f"{median(row['tpot_ms'] for row in speed_rows):.2f}" if speed_rows else "—"
    tps = f"{median(row['gen_tps'] for row in speed_rows):.2f}" if speed_rows else "—"
    return (
        f"{max(row['memory_peak_increase_gib'] for row in rows):.2f}",
        f"{median(row['ttft_ms'] for row in rows):.2f}",
        tpot,
        tps,
        f"{len(rows)}/{target_count}",
        str(len(speed_rows)),
    )


def image_report(directory, complete):
    checkpoint = directory / "hidream-samples.json"
    samples = json.loads(checkpoint.read_text(encoding="utf-8")) if checkpoint.exists() else []
    by_seed = {}
    prompts_by_run = {}
    for sample in samples:
        run_id = sample["run_id"]
        if run_id not in prompts_by_run:
            prompts_path = directory / f"hidream-{run_id}-prompts.json"
            prompts_by_run[run_id] = json.loads(prompts_path.read_text(encoding="utf-8"))
        length = sample["target_input_tokens"]
        seed = sample["seed"]
        prompt = prompts_by_run[run_id][str(length)]
        digest = hashlib.sha256(prompt["prompt"].encode("utf-8")).hexdigest()
        if (
            (length, seed) in by_seed
            or length not in dict(LENGTHS)
            or seed not in SEEDS
            or sample["prompt_sha256"] != digest
            or sample["wrapped_tokens"] != prompt["wrapped_tokens"]
            or sample["wrapped_tokens"] != length + 10
            or sample["resolution"] != "1024x1024"
            or sample["steps"] != 50
            or sample["sampler"] != "euler"
            or sample["cfg_scale"] != 5
            or not math.isfinite(sample["elapsed_s"])
            or sample["elapsed_s"] <= 0
            or not math.isclose(
                sample["peak_used_gib"] - sample["idle_used_gib"], sample["memory_peak_increase_gib"],
            )
        ):
            raise ValueError(f"Invalid or duplicate image sample {length}/{seed}")
        by_seed[length, seed] = sample

    lines = [
        "## 图像生成",
        "",
        "| 模型 | 权重量化 | 输入长度 | 统一内存峰值增量（GiB） | 首张完整图（s） | 持续出图（s/张） | 有效样本 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for length, label in LENGTHS:
        rows = [by_seed[length, seed] for seed in SEEDS if (length, seed) in by_seed]
        if complete and len(rows) != len(SEEDS):
            raise ValueError(f"HiDream {label}: {len(rows)}/{len(SEEDS)} images")
        memory = f"{max(row['memory_peak_increase_gib'] for row in rows):.2f}" if rows else "—"
        first = by_seed.get((length, SEEDS[0]))
        first_time = f"{first['elapsed_s']:.2f}" if first else "—"
        following = [row["elapsed_s"] for row in rows if row["seed"] in SEEDS[1:]]
        sustained = f"{mean(following):.2f}" if following else "—"
        total = f"{len(rows)}/{len(SEEDS)}"
        lines.append(f"| HiDream-O1-Image 8B Full | Q4_K_M | {label} | {memory} | {first_time} | {sustained} | {total} |")
    lines.extend([
        "",
        "- 图像用例固定为 1024 × 1024、50 步、Euler 采样、CFG 5。使用合成提示词，三档记录正文的 token 数，服务端模板额外加入 10 token 并逐张核对。",
        "- 首张完整图为预热后每档首张 PNG 的端到端响应时间。持续出图取接下来两张的平均单张响应时间。内存采用与文本相同的整机采样口径。",
        "",
    ])
    return lines


def video_report(run_directory, report_directory):
    result = json.loads((run_directory / "result.json").read_text(encoding="utf-8"))
    config = result["config"]
    probe = result["video_probe"]
    video = run_directory / "wan22-t2v-720p.mp4"
    with video.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != result["video_sha256"]:
            raise ValueError("Wan video SHA-256 differs from the measured file")
    if (
        (probe["width"], probe["height"], int(probe["nb_read_frames"]), probe["avg_frame_rate"])
        != (config["width"], config["height"], config["num_frames"], f"{config['fps']}/1")
        or result["sample_count"] != 1
        or not math.isclose(result["frames_ready_s"] + result["encode_s"], result["end_to_end_s"])
        or not math.isclose(
            result["whole_system_peak_gib"] - result["whole_system_idle_gib"],
            result["whole_system_peak_increase_gib"],
        )
    ):
        raise ValueError("Wan output or timing is inconsistent")
    shape = f'{config["width"]}×{config["height"]}，{config["num_frames"]} 帧，{config["fps"]} fps'
    path = Path(os.path.relpath(run_directory, report_directory)).as_posix()
    tiled = "VAE 分块解码" if result["vae_tiling"] else "VAE 整幅解码"
    return [
        "## 视频生成",
        "",
        "| 模型 | 运行精度 | 输出规格 | 去噪步数 | 统一内存峰值增量（GiB） | 视频就绪（s） | 端到端（s） | 有效样本 |",
        "|---|---|---|---:|---:|---:|---:|---:|",
        f'| Wan2.2-T2V-A14B | BF16（VAE FP32） | {shape} | {config["sample_steps"]} | '
        f'{result["whole_system_peak_increase_gib"]:.2f} | {result["frames_ready_s"]:.2f} | '
        f'{result["end_to_end_s"]:.2f} | 1/1 |',
        "",
        f'- 使用官方 Diffusers 权重和 MLPerf 配置，取 VBench 提示词第 {result["prompt_index"] + 1} 条，'
        f'使用官方固定 latent、UniPC、{tiled}。报告单台 Spark 的单样本性能。'
        "[MLPerf 配置](https://github.com/mlcommons/inference/blob/master/text_to_video/wan-2.2-t2v-a14b/inference_config.yaml)",
        f'- 模型预加载 {result["load_s"]:.2f} s，小尺寸预热 {result["warmup_s"]:.2f} s，均单独计时。'
        f'本次编码提示词和去噪 {result["prompt_and_denoise_s"]:.2f} s，VAE 解码及帧处理 {result["decode_s"]:.2f} s，'
        f'MP4 编码封装 {result["encode_s"]:.2f} s。端到端计至 MP4 写完，随后用 FFmpeg 完整解码验证。',
        f'- 视频请求期间整机占用峰值 {result["whole_system_peak_gib"]:.2f} GiB，'
        f'运行前基线 {result["whole_system_idle_gib"]:.2f} GiB，采样间隔 100 ms。'
        f'[样片]({path}/wan22-t2v-720p.mp4) · [运行参数和原始结果]({path}/result.json) · [逐步计时]({path}/steps.json)',
        "",
    ]


def report(directory, complete, include_image, wan_run=None, report_directory=HERE.parent):
    samples, manifest = load_dataset()
    lines = [
        "# DGX Spark 文本推理基准测试",
        "",
        f"测试集采用 [modelbenchmark 性能样本]({SOURCE})。"
        "每款模型每档 80 条，覆盖 8 个场景，每场景 10 条。",
        "",
        "| 模型 | 权重量化 | 输入长度 | 统一内存峰值增量（GiB） | TTFT 中位数（ms） | TPOT 中位数（ms/token） | TG TPS 中位数（token/s） | 有效样本 | 解码有效样本 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    model_keys = []
    for model, name, kind, quantization in MODELS:
        if kind != "文本":
            continue
        model_keys.append(model)
        valid = read_model(directory, model, samples, manifest, complete)
        for tokens, label in LENGTHS:
            target_count = sum(row["tokens"] == tokens for row in samples.values())
            rows = [row for row in valid.values() if row["input_tokens"] == tokens]
            if complete and len(rows) != target_count:
                raise ValueError(f"{model} {label}: {len(rows)}/{target_count} samples")
            values = format_metrics(rows, target_count)
            lines.append("| " + " | ".join((name, quantization, label, *values)) + " |")
    lines.extend([
        "",
        "- 在 DGX Spark 本机通过 vLLM 流式接口串行请求。实际输入为 1,024／4,096／32,768 token。每模型一次短预热，正式请求关闭前缀缓存和思考模式，温度为 0，最多生成 50 token，允许正常结束。",
        "- TTFT 从发出请求计到首个输出 token。TPOT 和 TG TPS 只使用生成至少 16 token、解码窗口至少 50 ms 且通过计时校验的样本。各档分别取中位数。",
        "- 统一内存以服务启动前的 Spark 整机占用为基线，每 100 ms 采样，各档取有效请求中的最大增量，含引擎预分配。参考仓库使用 oMLX 服务进程树峰值。",
        "- 逐样本记录、运行元数据和日志保存在 `modelbenchmark/results/`。[基准测试复跑说明](基准测试复跑说明.md)",
        "",
    ])
    if not complete:
        lines[2] += "本表随测试更新，样本数未满的档位为阶段值。"
    if include_image or wan_run is not None:
        lines[0] = "# DGX Spark 推理基准测试"
        lines[2:2] = ["## 文本生成", ""]
    if include_image:
        lines.extend(image_report(directory, complete))
    if wan_run is not None:
        lines.extend(video_report(wan_run, report_directory))
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument("--output", type=Path, default=HERE.parent / "基准测试结果.md")
    parser.add_argument("--complete", action="store_true", help="Require all 720 samples")
    parser.add_argument("--include-image", action="store_true", help="Add the HiDream results")
    parser.add_argument("--wan-run", type=Path, help="Add the verified Wan2.2 run from this directory")
    args = parser.parse_args()
    result = report(args.results, args.complete, args.include_image, args.wan_run, args.output.parent)
    staging = args.output.with_suffix(".md.incoming")
    staging.write_text(result, encoding="utf-8")
    staging.replace(args.output)


if __name__ == "__main__":
    main()
