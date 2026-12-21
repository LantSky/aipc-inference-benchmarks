# 代表性测量数据

CSV 适合在 GitHub 直接打开，也可用表格工具分析。JSON 按运行保留计量单位和配置。

| 文件 | 内容 |
| --- | --- |
| [Spark vLLM 逐条样本](spark-vllm-text-samples.csv) | 每模型、每档、每场景取 TTFT 最接近该组中位数的有效请求一条，共 72 条。主要用于查看字段及典型范围。 |
| [Spark INT4 正式汇总](spark-int4-text-summary.csv) | Spark 四款模型的三档全量中位数、有效数、内存及 I/O 指标。 |
| [Qwen4 三台设备样本](qwen4-cross-device-samples.csv) · [完整批次汇总](qwen4-cross-device-summary.csv) | Spark 和 MacBook 的有效请求按设备、档位和场景各选一条。汇总来自未抽样的逐条性能数据，包含 Mac mini 此批次各档的计划数和零有效数。 |
| [Spark InferSSD](spark-inferssd-35b-summary.json) · [MacBook 对照](macbook-early-text-summary.json) · [Mac mini in-flash](macmini-35b-inflash-summary.md) | 35B SSD 专家，以及 MacBook 的 35B MLX 和 27B GGUF 早期批次。 |
| [HiDream 逐张记录](hidream-samples.csv) | 三台设备的图片耗时、输入长度、种子和各自可用的内存字段。 |
| [Wan BF16](wan-bf16-result.json) · [Wan Q4_0](wan-q4-0-result.json) · [Mac Metal 诊断](wan-metal-diagnostics.json) | Spark 两档完整视频及 Mac 分配错误记录。两个 Spark 样片均见 [首页](../README.md)。 |
| [FastH3 逐次记录](fasth3-headphones-samples.csv) | 耳机首尾帧 480p/720p 两档，每档一次首次运行和三次热跑。 |

时间单位由字段后缀给出。TTFT 用 ms，TPOT 用 ms/token，TG TPS 用 token/s。GiB 为 2³⁰ 字节。空字段表示该条没有该项有效计量。显著受缓存策略、量化和系统内存口径影响的结果按 [测试方案](../docs/test-plan.md) 各自解读。
