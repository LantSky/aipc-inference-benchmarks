# AI PC 推理性能摸测

提供 DGX Spark、MacBook Pro M5 和 Mac mini M4 Pro 的文本、图像与视频推理实测，以及专家卸载、KV 缓存、桌面负载和 NPU 的测试用例。实测表、逐条样本和复跑步骤均可直接在 GitHub 浏览。

| 要找什么 | 入口 |
| --- | --- |
| 测了什么，怎样验收 | [55 项测试用例](docs/cases.md) · [测试方案与指标口径](docs/test-plan.md) |
| Q4 是哪个模型，去哪里下载 | [Q4 权重与 Hugging Face 链接](docs/q4-weights.md) · [文件与校验清单](model-pins/q4-weights.json) |
| 看代表性实测数据 | [结果索引与字段说明](data/README.md) · [Spark 早期基准汇总](docs/spark-baseline.md) |
| 复跑文本、文生图、文生视频 | [复跑步骤](docs/reproduce.md) · [机器可读用例](fixtures/cases.json) |
| 看视频成片 | [Wan2.2 BF16 样片](samples/wan-bf16-720p.mp4) · [Wan2.2 Q4_0 样片](samples/wan-q4-0-720p.mp4) |

代表性逐条数据保留延迟、吞吐、内存等可核对指标。仓内体积控制在 20 MB 以内，原始 240 条文本集、模型权重、引擎及大型固定输入通过各自上游下载。

本仓原创脚本、文档和公开的实测数据按 [MIT](LICENSE) 提供。第三方代码和测试输入的来源与授权见 [来源说明](THIRD_PARTY.md)。
