"""Measure one Wan2.2 text-to-video sample on a local DGX Spark."""

import argparse
from collections import Counter
import csv
import hashlib
import importlib.metadata
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import torch
import yaml
from diffusers import AutoencoderKLWan, WanPipeline
from diffusers.utils import export_to_video

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bench_text import meminfo


REVISION = "5be7df9619b54f4e2667b2755bc6a756675b5cd7"
GGUF_REVISION = "73eafba53a1a8f29254e4c77f92e74ea27d7cd6f"
REFERENCE_HASHES = {
    "vbench_prompts.txt": "88e27855fb8ebeebcaa3835d1a462751f8b6b9d5c499a7216d0dee5bc3ed3aff",
    "fixed_latent.pt": "55b16771aff295da3978aef8075bfbe2d5d8b2d5eeaa36bd65cb73dc54e33e6f",
    "inference_config.yaml": "3a6d906ca1670fe7876dd0d4187aae8020df594726807e915d7e393f1fd57917",
}
CLIP_PHASES = {"generate", "decode", "encode"}


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


class MemoryTrace:
    def __init__(self, destination):
        self.destination = destination
        self.started = time.perf_counter()
        self.phase = "load"
        self.samples = []
        self.stop = threading.Event()
        self.worker = threading.Thread(target=self.sample, daemon=True)

    def __enter__(self):
        self.worker.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.worker.join()
        if not self.samples:
            raise RuntimeError("No system memory samples")

    def sample(self):
        with self.destination.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(("elapsed_s", "phase", "used_gib", "swap_gib"))
            while True:
                info = meminfo()
                reading = (
                    time.perf_counter() - self.started, self.phase,
                    (info["MemTotal"] - info["MemAvailable"]) / 1048576,
                    (info["SwapTotal"] - info["SwapFree"]) / 1048576,
                )
                self.samples.append(reading)
                writer.writerow(reading)
                handle.flush()
                if self.stop.wait(0.1):
                    break


def verify_video(path, config):
    probe = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
        "-show_entries", "stream=width,height,nb_read_frames,avg_frame_rate,codec_name,duration",
        "-of", "json", str(path),
    ], text=True))
    stream = probe["streams"][0]
    measured = (stream["width"], stream["height"], int(stream["nb_read_frames"]), stream["avg_frame_rate"])
    expected = (config["width"], config["height"], config["num_frames"], f"{config['fps']}/1")
    if measured != expected:
        raise RuntimeError(f"Wrong video shape or rate: {measured}, expected {expected}")
    subprocess.run(["ffmpeg", "-v", "error", "-xerror", "-i", str(path), "-f", "null", "-"], check=True)
    return stream


def load_gguf_denoisers(model, gguf_dir):
    from diffusers import GGUFQuantizationConfig, WanTransformer3DModel

    manifest = json.loads((gguf_dir / "benchmark-download.json").read_text(encoding="utf-8"))
    if manifest["revision"] != GGUF_REVISION or len(manifest["files"]) != 2:
        raise ValueError("Unexpected Wan GGUF manifest")
    files = {item["rfilename"]: item for item in manifest["files"]}
    denoisers = {}
    for noise, component in (("HighNoise", "transformer"), ("LowNoise", "transformer_2")):
        name = f"{noise}/Wan2.2-T2V-A14B-{noise}-Q4_0.gguf"
        checkpoint = gguf_dir / name
        if checkpoint.stat().st_size != files[name]["size"]:
            raise ValueError(f"Invalid GGUF file size: {checkpoint}")
        denoisers[component] = WanTransformer3DModel.from_single_file(
            str(checkpoint), config=str(model / component), local_files_only=True,
            torch_dtype=torch.bfloat16,
            quantization_config=GGUFQuantizationConfig(compute_dtype=torch.bfloat16),
        )
    return denoisers, manifest


@torch.inference_mode()
def run(args):
    for name, expected_hash in REFERENCE_HASHES.items():
        if sha256(args.reference / name) != expected_hash:
            raise ValueError(f"Reference asset changed: {name}")
    manifest = json.loads((args.model / "benchmark-download.json").read_text(encoding="utf-8"))
    if manifest["revision"] != REVISION or len(manifest["files"]) != 41:
        raise ValueError("Unexpected model revision or number of downloaded files")
    for item in manifest["files"]:
        if (args.model / item["rfilename"]).stat().st_size != item["size"]:
            raise ValueError(f"Unexpected model file size: {item['rfilename']}")

    config = yaml.safe_load((args.reference / "inference_config.yaml").read_text(encoding="utf-8"))
    prompts = [line.strip() for line in (args.reference / "vbench_prompts.txt").read_text(encoding="utf-8").splitlines() if line.strip()]
    if not 0 <= args.prompt_index < len(prompts):
        raise ValueError(f"Prompt index must be between 0 and {len(prompts) - 1}")
    prompt = prompts[args.prompt_index]
    latent = torch.load(args.reference / "fixed_latent.pt", map_location="cpu", weights_only=True)
    params = {
        "negative_prompt": config["negative_prompt"].strip(),
        "guidance_scale": config["guidance_scale"], "guidance_scale_2": config["guidance_scale_2"],
        "num_inference_steps": config["sample_steps"], "width": config["width"],
        "height": config["height"], "num_frames": config["num_frames"],
    }
    steps = []
    device = torch.device("cuda:0")
    args.output.mkdir(parents=True, exist_ok=True)
    print(f"Loading Wan pipeline, prompt index {args.prompt_index}, latent {tuple(latent.shape)}", flush=True)
    with MemoryTrace(args.output / "memory.csv") as trace:
        start = time.perf_counter()
        denoisers, gguf_manifest = load_gguf_denoisers(args.model, args.gguf_model) if args.gguf_model else ({}, None)
        vae = AutoencoderKLWan.from_pretrained(args.model, subfolder="vae", torch_dtype=torch.float32, local_files_only=True)
        pipe = WanPipeline.from_pretrained(
            args.model, vae=vae, torch_dtype=torch.bfloat16, local_files_only=True,
            low_cpu_mem_usage=True, boundary_ratio=config["boundary_ratio"],
            **denoisers,
        ).to(device)
        torch.cuda.synchronize()
        load_s = time.perf_counter() - start
        info = {
            "model_revision": REVISION, "prompt_index": args.prompt_index, "prompt": prompt,
            "reference_sha256": REFERENCE_HASHES, "config": config, "image": args.image,
            "model_dtype": str(pipe.transformer.dtype), "low_noise_dtype": str(pipe.transformer_2.dtype),
            "text_encoder_dtype": str(pipe.text_encoder.dtype), "vae_dtype": str(vae.dtype),
            "scheduler": type(pipe.scheduler).__name__, "flow_shift": pipe.scheduler.config.flow_shift,
            "runtime": {name: importlib.metadata.version(name) for name in ("torch", "diffusers", "transformers", "accelerate")},
            "gpu": torch.cuda.get_device_name(0), "whole_system_idle_gib": args.idle_used_gib,
            "load_s": load_s, "full_model_resident": True,
        }
        calls = Counter()
        if gguf_manifest:
            info["backend"] = "Diffusers GGUFLinear dequantization then PyTorch CUDA BF16 linear"
            info["gguf_manifest"] = gguf_manifest
            info["gguf_version"] = importlib.metadata.version("gguf")
            info["gguf_denoisers"] = {}

            def count_denoiser(module, _inputs):
                calls[labels[id(module)]] += 1

            labels = {id(module): name for name, module in denoisers.items()}
            for name, module in denoisers.items():
                packed = Counter(str(p.quant_type) for p in module.parameters() if hasattr(p, "quant_type"))
                if not packed or any(p.device.type != "cuda" for p in module.parameters()):
                    raise RuntimeError(f"{name} has no CUDA-resident packed GGUF weights")
                info["gguf_denoisers"][name] = dict(packed)
                module.register_forward_pre_hook(count_denoiser)
        dump(args.output / "metadata.json", info)
        print(f"Model ready after {load_s:.2f}s; starting short warmup", flush=True)

        trace.phase = "warmup"
        start = time.perf_counter()
        warmup = pipe(prompt, width=256, height=256, num_frames=5, num_inference_steps=2,
                      guidance_scale=1.0, guidance_scale_2=1.0,
                      generator=torch.Generator(device=device).manual_seed(config["seed"]), output_type="np").frames
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        warmup_s = time.perf_counter() - start
        if gguf_manifest:
            import numpy as np

            if not all(calls[name] for name in denoisers) or not np.isfinite(warmup).all():
                raise RuntimeError(f"GGUF smoke coverage or output failed: {dict(calls)}")
            dump(args.output / "smoke.json", {
                "denoiser_calls": dict(calls), "shape": list(warmup.shape), "seconds": warmup_s,
                "output_min": float(warmup.min()), "output_max": float(warmup.max()),
            })
            calls.clear()
        del warmup
        print(f"Warmup done after {warmup_s:.2f}s; measuring 720p", flush=True)

        def record_step(_pipe, index, _timestep, tensors):
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            steps.append(elapsed)
            print(f"Denoise step {index + 1}/{config['sample_steps']} at {elapsed:.2f}s", flush=True)
            return tensors

        trace.phase = "generate"
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        result = pipe(
            prompt, **params, latents=latent, output_type="latent",
            generator=torch.Generator(device=device).manual_seed(config["seed"]),
            callback_on_step_end=record_step, callback_on_step_end_tensor_inputs=[],
        ).frames
        torch.cuda.synchronize()
        denoise_s = time.perf_counter() - started
        if len(steps) != config["sample_steps"]:
            raise RuntimeError(f"Only {len(steps)} denoising steps observed")
        dump(args.output / "steps.json", steps)
        trace.phase = "decode"
        tiled_vae = False
        print("Denoising complete; decoding frames", flush=True)
        mean = result.new_tensor(vae.config.latents_mean, dtype=vae.dtype).view(1, -1, 1, 1, 1)
        std = result.new_tensor(vae.config.latents_std, dtype=vae.dtype).view(1, -1, 1, 1, 1)
        decoded_input = result.to(vae.dtype) / (1.0 / std) + mean
        try:
            decoded = vae.decode(decoded_input, return_dict=False)[0]
        except torch.OutOfMemoryError:
            tiled_vae = True
        if tiled_vae:
            print("VAE decode ran out of memory; retrying decode with VAE tiling", flush=True)
            torch.cuda.empty_cache()
            vae.enable_tiling()
            try:
                decoded = vae.decode(decoded_input, return_dict=False)[0]
            except torch.OutOfMemoryError:
                torch.save(result.cpu(), args.output / "denoised-latents.pt")
                raise
        video = pipe.video_processor.postprocess_video(decoded, output_type="np")[0]
        torch.cuda.synchronize()
        raw_ready = time.perf_counter()

        trace.phase = "encode"
        path = args.output / "wan22-t2v-720p.mp4"
        staging = path.with_suffix(".incoming.mp4")
        export_to_video(video, str(staging), fps=config["fps"])
        staging.replace(path)
        saved = time.perf_counter()
    peak = max(row[2] for row in trace.samples if row[1] in CLIP_PHASES)
    metrics = {
        **info, "warmup_s": warmup_s, "prompt_and_denoise_s": denoise_s,
        "decode_s": raw_ready - started - denoise_s, "frames_ready_s": raw_ready - started,
        "encode_s": saved - raw_ready, "end_to_end_s": saved - started, "vae_tiling": tiled_vae,
        "whole_system_peak_gib": peak, "whole_system_peak_increase_gib": peak - args.idle_used_gib,
        "whole_system_startup_peak_gib": max(row[2] for row in trace.samples if row[1] == "load"),
        "clip_swap_peak_gib": max(row[3] for row in trace.samples if row[1] in CLIP_PHASES),
        "torch_peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "torch_peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        "video_probe": verify_video(path, config), "video_sha256": sha256(path),
        "sample_count": 1,
    }
    if gguf_manifest:
        metrics["denoiser_calls"] = dict(calls)
    dump(args.output / "result.json", metrics)
    print(f"Verified MP4, end-to-end {metrics['end_to_end_s']:.2f}s, peak memory increment {metrics['whole_system_peak_increase_gib']:.2f} GiB", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--idle-used-gib", type=float, required=True)
    parser.add_argument("--prompt-index", type=int, default=0)
    parser.add_argument("--gguf-model", type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
