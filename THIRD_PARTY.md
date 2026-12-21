# 第三方来源

- 正式文本基准使用 JunGNB/modelbenchmark 固定修订 `44f2d8f1ba63cfebaa7aff5caf5840914b9f5d01`。仓内保留 prompt 对齐逻辑、类型和清单。原始文本从上游取得，数据来源见其清单。 [上游项目](https://github.com/JunGNB/ai_project/tree/44f2d8f1ba63cfebaa7aff5caf5840914b9f5d01/modelbenchmark) · [随附 MIT 许可证](modelbenchmark/upstream/LICENSE)
- Wan2.2 参考配置、提示和初始 latent 来自 MLCommons Inference，保留原上游许可和输入来源。视频文件为本项目实测输出。 [Wan2.2 参考实现及输入](https://github.com/mlcommons/inference/tree/master/text_to_video/wan-2.2-t2v-a14b) · [MLCommons Inference 许可证](https://github.com/mlcommons/inference/blob/master/LICENSE)
- HiDream 后端使用 stable-diffusion.cpp，仓内提供用于确认提示长度的一行改动，许可证保留在上游。 [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp)
- Olares 用例的场景、展示图和提示见原发布页。仓内保留本机实测指标。 [Olares](https://www.olares.com/benchmarks/models/minimax-h3)
- 模型权重和推理软件各自使用发布方许可，按 [固定模型清单](docs/q4-weights.md) 对照下载。
