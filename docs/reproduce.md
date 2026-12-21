# 复跑步骤

从仓库根目录运行命令。多模型或媒体测试使用独立结果目录或依次运行。GPU 复跑在相应目标机上进行，依赖已准备的后端、权重和系统权限。

## T01 / T02 · DGX Spark 文本

准备 Docker、NVIDIA 容器运行时、Python 3.11+、curl、aria2c 和 flock。历史设备为 DGX Spark 128 GB，GB10，驱动 580.173.02。按下表下载模型和镜像，保留启动设置。

| 脚本参数 | 运行镜像 | 权重清单 | 放置目录 |
| --- | --- | --- | --- |
| `qwen36-35b` | `nvcr.io/nvidia/vllm:26.05.post1-py3` | [Qwen3.6-35B-A3B](../model-pins/qwen36-35b-vllm.json) | `models/qwen36-35b` |
| `qwen38-27b` | `nvcr.io/nvidia/vllm:26.10.pre1-py3` | [Qwen3.8-27B](../model-pins/qwen38-27b-vllm.json) | `models/qwen38-27b` |
| `qwen38-flash` | `nvcr.io/nvidia/vllm:26.10.pre1-py3` | [Flash-Next](../model-pins/qwen38-flash-vllm.json) | `models/qwen38-flash-ngc` |

在下例设置需要的模型和目录。下载脚本按清单保留相同目录结构并记录 `benchmark-download.json`。

```bash
python3 - model-pins/qwen38-27b-vllm.json models/qwen38-27b <<'PY'
import json, subprocess, sys
from pathlib import Path
pin, destination = sys.argv[1:]
m = json.loads(Path(pin).read_text(encoding="utf-8"))
cmd = [sys.executable, "download_weights.py", m["repo"], m["revision"], destination,
       "--pinned-manifest", pin, "--endpoint", "https://huggingface.co"]
for entry in m["files"]:
    cmd.extend(("--include", entry["rfilename"]))
subprocess.run(cmd, check=True)
PY
docker pull nvcr.io/nvidia/vllm:26.10.pre1-py3
flock queue.lock bash run_qwen_bench.sh qwen38-27b 1024
```

上例使用固定随机种子的合成输入，输出 128 token。[八个场景的短提示示例](../fixtures/text-input-examples.jsonl) 可用于手动检查接口，正式记录对应下方固定文本集。正式 T02 按固定修订取场景集，使用同目录下已保留的清单。脚本还会逐条验证输入长度、缓存和成功数。

```bash
curl -fL --retry 3 -o modelbenchmark/dataset/testset.jsonl   https://raw.githubusercontent.com/JunGNB/ai_project/44f2d8f1ba63cfebaa7aff5caf5840914b9f5d01/modelbenchmark/dataset/test/performance/testset.jsonl
printf '%s  %s
' fe8f84cf895d5ba1b3efe981e73c1a496d13a75351164ce170b3a7c5f41c1b7d   modelbenchmark/dataset/testset.jsonl | sha256sum -c -
AIPC_MODEL_BENCH=1 AIPC_FLASH_RUNTIME=ngc flock queue.lock bash run_qwen_bench.sh qwen38-27b 1024 4096 32768
```

三款模型各跑 240 条后，用 `python3 -m modelbenchmark.summarize_text --complete --output results/text-summary.md` 生成汇总。续测保留 `modelbenchmark/results/`，重测时先将该目录归档。Mac、llama.cpp CUDA 和专家 SSD 组合按 [对应用例](cases.md) 和 [权重表](q4-weights.md) 匹配后端、KV 和缓存条件。

## V01 · HiDream 文生图

用带 HiDream 支持的 stable-diffusion.cpp，历史提交 `b3319c02f7a7cd724fb17aa4463f03ce981aa886`。CUDA 版按下例构建，Mac Metal 方案见 V01/V02 用例。

```bash
git clone https://github.com/leejet/stable-diffusion.cpp.git
git -C stable-diffusion.cpp checkout b3319c02f7a7cd724fb17aa4463f03ce981aa886
git -C stable-diffusion.cpp submodule update --init --recursive
git -C stable-diffusion.cpp apply ../fixtures/hidream-token-trace.patch
cmake -S stable-diffusion.cpp -B stable-diffusion.cpp/build   -DCMAKE_BUILD_TYPE=Release -DSD_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=121
cmake --build stable-diffusion.cpp/build --target sd-server -j "$(nproc)"
python3 download_weights.py moonbox-dev/HiDream-O1-Image-GGUF   4e73bb62624f36ea8893e514b8982f02bcc82c6f models/hidream-o1   --endpoint https://huggingface.co --include hidream-o1-image-Q4_K_M.gguf
curl -fL -o models/hidream-o1/tokenizer.json   https://huggingface.co/HiDream-ai/HiDream-O1-Image/resolve/main/tokenizer.json
printf '%s  %s
' a14b1a1a5f4d16de13dc773daf791bc701216f3361a2ab6530b08228950ad85f   models/hidream-o1/tokenizer.json | sha256sum -c -
docker pull nvcr.io/nvidia/vllm:26.05.post1-py3
AIPC_MODEL_BENCH=1 flock queue.lock bash run_hidream_bench.sh 1024
```

完整批次用 `1024 4096 32768`。记录每张 PNG 的解码、视觉有效性和服务端提示词长度。若只需查看输入，可打开 [三档合成提示](../fixtures/hidream-prompts.json)。32K 档按约两小时准备测试窗口。

## V03 / V04 · Wan2.2 文生视频

将 MLPerf 的 [固定初始 latent](https://github.com/mlcommons/inference/blob/master/text_to_video/wan-2.2-t2v-a14b/data/fixed_latent.pt) 下载为 `modelbenchmark/wan22/reference/fixed_latent.pt`。脚本校验它与其余参考输入的 SHA-256，参考值见 [BF16 结果](../data/wan-bf16-result.json)。加入历史镜像所需的兼容 wheel。

```bash
curl -fL --retry 3 -o modelbenchmark/wan22/reference/fixed_latent.pt   https://raw.githubusercontent.com/mlcommons/inference/master/text_to_video/wan-2.2-t2v-a14b/data/fixed_latent.pt
python3 -m pip download --no-deps ftfy==6.3.1 -d modelbenchmark/wan22/vendor
```

按文本小节的下载方式把 [41 文件 BF16 清单](../model-pins/wan-bf16.json) 准备到 `models/wan22-t2v-a14b-diffusers`。容器包装脚本校验历史镜像的本地 image ID。镜像不可取得时，在独立 CUDA 环境使用 `modelbenchmark/wan22/run_wan.py` 的命令行，明确记录替代运行环境。两者都需要 FFmpeg、ffprobe、CUDA PyTorch、PyYAML 和 Diffusers。

```bash
flock queue.lock bash modelbenchmark/wan22/run_wan.sh --prompt-index 0
```

Q4_0 测试另外按 [两分片清单](../model-pins/wan-q4-0.json) 下载到新目录，保留 `HighNoise/`、`LowNoise/` 和 `benchmark-download.json`。使用含 GGUF 支持的环境，向同一包装命令追加 `--gguf-model /bench/models/wan22-q4-0`，硬件复跑时按实际镜像校验和依赖准备。用 `ffprobe -count_frames` 核对宽高、帧数、帧率，用 `ffmpeg -v error -xerror -i VIDEO.mp4 -f null -` 完整解码，再对照结果和样片。
