# RTX PRO 6000 Blackwell SE 理论计算与实测

图中的理论数字来自给定形状的算子或单步模型。它们可以用来比较计算、访存和通信开销。实测服务吞吐还受批处理、调度和缓存状态影响，理论与实测的比值应按各项目的口径解读。

## FlashAttention 4 PR #3109

选择 5 个 Prefill 和 5 个 Decode 算例，比较同卡、SM 频率 2,422 MHz 下的 PR #3109 和 R15 计时。每个方案取 5 次有效样本的均值。理论耗时取 `max(FLOPs / BF16 峰值, 最小数据流量 / HBM 带宽)`。FLOPs 按有效 Q–K 对计算，最小流量按 BF16 的 Q、K、V、输出以及 FP32 LSE 计算。主图使用 1.597 TB/s，CSV 也给出使用 AISim 系统配置 1.792 TB/s 的结果。模型按张量最小读写量估计，实际 kernel 还可能重复加载数据。

![FA4 PR #3109、R15 实测和 Roofline 耗时](fa4/fa4-pr3109-vs-r15.png)

图右侧同时列出 R15 相对 PR #3109 的加速倍数和达到理论性能的百分比。对同一个算例，性能与耗时成反比，因此理论性能百分比为 `理论耗时 ÷ R15 实测耗时 × 100%`。CSV 的 `r15_of_theory_pct` 使用主图的理论耗时。

[计算脚本](fa4/compare.py) · [明细 CSV](fa4/fa4-pr3109-vs-r15.csv) · [10 个算例的复跑输入](fa4/inputs) · [原始归档验收和哈希](fa4/inputs/acceptance.json)

## Qwen4-35B-A3B

逐项估算 GDN、QSA、MoE 和输出投影的耗时，Prefill 汇总各个 chunk，Decode 计入 MTP3 的草稿和验证成本。固定 8K 使用 R41 记录的接受率估计每步产出，LIL 用实测每步产出量。Decode 的专家复用模型引用了 R21 的路由观测，因此 Decode 理论参考包含实测输入。

图中展示 R0 和 R41 实测，关闭前缀缓存的控制组保留在 CSV。固定 8K 的 R0 跑法启用了前缀缓存，该轮命中计数为零。长 Prefill 场景采用 LIL 记录的实际 prompt token 数，图上以档位命名。吞吐按整张卡统计，Prefill 为输入 tok/s，Decode 为输出 tok/s。

![Qwen4 R0、R41 实测和理论吞吐](qwen4/qwen4-sol-vs-r41.png)

[计算脚本](qwen4/compare.py) · [明细 CSV](qwen4/qwen4-sol-vs-r41.csv) · [实测输入摘录](qwen4/inputs) · [优化项目记录](https://github.com/taishan1994/BestPracticesRSI/tree/main/projects/pro6000_qwen3_35b_a3b)

## DeepSeek V4.1 Flash

四卡 TP4 采用 AISimulate 算子级 `SOL`。Prefill 按 8,192 token 分块，并对达到 6 MiB 阈值的隐藏维度归约做大包 INT8 PCIe 流量修正。Decode 使用原生 AR，每个请求每步生成 1 token，理论计算省略 DSpark。固定 8K 对照使用各版本独立满足 SLA 的并发，理论 Decode 用融合版的 C29 近似单步 batch。Prefill 和 Decode 吞吐均按四卡合计。

![DeepSeek V4.1 Flash TP4 Baseline、融合版实测和原生 AR 参考](deepseek-v41/dsv41-tp4-baseline-vs-fusion.png)

[计算与绘图入口](deepseek-v41/compare.py) · [本机 TP4 算子模型](deepseek-v41/native_sol.py) · [明细 CSV](deepseek-v41/dsv41-tp4-baseline-vs-fusion.csv) · [实测归档](https://github.com/taishan1994/BestPracticesRSI/tree/main/projects/pro6000se/deepseek-v4.1-flash/reports/closeout-20261123)

## 复跑

从仓库根目录执行。三组实测对照输入随 `inputs/` 提供。绘图需要 Matplotlib，中文标签使用 Windows 的微软雅黑或 Linux 的 Noto Sans CJK SC。

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install matplotlib
python simulation/pro6000se/fa4/compare.py
python simulation/pro6000se/qwen4/compare.py

# DeepSeek 追加安装仓库固定版本的 AISimulate。此分析可用原始子模块版本。
GIT_LFS_SKIP_SMUDGE=1 git submodule update --init simulation/aisimulate
uv pip install --editable ./simulation/aisimulate/python/aisim
python simulation/pro6000se/deepseek-v41/compare.py
```

脚本在各自目录生成 CSV 和 PNG。DeepSeek 的原生 AISimulate 安装需要 Rust 和 C/C++ 工具链，算子估算在 CPU 上运行。
