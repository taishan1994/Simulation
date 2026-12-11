# GPU 推理性能建模与仿真

## L0–L4 理论计算原则

从硬件参数和算子形状出发，逐层计算单步延迟与部署吞吐。每次分析应记录精度、并行策略、输入与输出长度、活跃 batch 和缓存状态，并标明用到的规格值、实测值和假设。

### L0 · 硬件参数与测试基线

确认 GPU 型号、显存容量、各精度的**稠密**峰值算力、HBM 带宽、频率与功耗配置，以及 NVLink、PCIe、IB/RoCE 的实际拓扑和协商速率。用相应形状的 GEMM、显存读写和集合通信基准测量有效算力、带宽和启动延迟。物理下界使用规格峰值，可达性能估算使用同工况的有效值，并注明单向或双向、单卡或整机等计量口径。

### L1 · 单算子 Roofline

给定 shape 和数据类型，理想算子耗时取计算和 HBM 读写耗时的较大值。

$$
T_{\mathrm{op}} = \max\!\left(\frac{\mathrm{FLOPs}}{P_{\mathrm{peak}}},\frac{\mathrm{HBM\ bytes}}{BW_{\mathrm{HBM}}}\right)
$$

算术强度 $\mathrm{FLOPs}/\mathrm{HBM\ bytes}$ 与拐点 $P_{\mathrm{peak}}/BW_{\mathrm{HBM}}$ 比较，可判断当前形状偏向算力瓶颈还是带宽瓶颈。访存量按融合后的实际读写估计。以 FlashAttention 为例，分块 Softmax 的中间矩阵留在片上，估算需计入 Q/K/V、输出以及实现需要的统计量和可能重复读取的 K/V。

### L2 · 单卡计算图与显存容量

按模型实际算子依赖累加关键路径，分别计算 Prefill、Decode 的形状、读写量和每步处理的 token 数。Prefill 的大矩阵乘通常更受算力影响。Decode 的小批次通常更受权重和历史 KV 读带宽影响。MoE 的权重读量取决于整个 batch 触达的专家数及权重复用。预测投机解码时，草稿与验证耗时、每轮净推进的 token 数需要分别建模。

$$
M_{\mathrm{weights}} + M_{\mathrm{KV/state}}(B,S) + M_{\mathrm{activations}} + M_{\mathrm{workspace}} \le M_{\mathrm{usable\ HBM}}
$$

容量约束使用实际驻留的权重、KV 或递归状态，并纳入缓存分块、工作区和预留空间。这个约束给出可容纳的 batch 范围。满足延迟目标的客户端并发还取决于请求负载和调度。

### L3 · 单机多卡切分与通信

按 TP、PP、DP、EP 或 SP 切分后，重新计算每张卡的算子形状和显存占用。集合通信按实际链路套用 $T_{\mathrm{comm}}=\alpha+V/BW_{\mathrm{eff}}$，其中 $\alpha$ 为启动延迟，$V$ 为同一计量口径下的传输量。

- **TP**：按计算图统计 AllReduce、AllGather 或 ReduceScatter。$N$ 卡 Ring AllReduce 每卡的发送量为 $2(N-1)/N$ 乘以消息大小。
- **PP**：计入 stage 间发送与接收。等长 stage 的简单流水线可以用 $m/(m+p-1)$ 估计气泡影响，其中 $m$ 为 micro-batch 数，$p$ 为 stage 数。
- **EP**：计入 token 分发和聚合的 All-to-All，以及最忙 rank 的路由负载。理想计算可显式假设均衡路由。

计算与通信的重叠由依赖决定。能完全重叠的部分取两者较大值，有强依赖的部分沿关键路径累加。

### L4 · 多机拓扑与端到端吞吐

将机内 NVLink/PCIe 与机间 IB/RoCE 分开建模。按 rank 到 GPU、节点和 NIC 的映射核算各级带宽、启动延迟与链路争用。跨机 AllReduce 可按实现拆成机内 ReduceScatter、机间 AllReduce、机内 AllGather。P/D 分离另外计入 KV 或递归状态交接，并在统一的请求或 token 口径下，以 Prefill、链路、Decode 三者中的最小容量估计稳态吞吐。

从理论资源模型估算吞吐时，应单列峰值下界和包含有效带宽的估算。需要估计 TTFT、TPOT、SLA 并发时，再引入请求到达、长度、缓存复用、排队与调度模型，例如用 AgentX 做闭环回放。

## RTX PRO 6000 Blackwell SE 理论计算与实测

| 项目 | 对照 | 产物 |
| --- | --- | --- |
| FlashAttention 4 PR #3109 | 单卡 BF16，5 个 Prefill、5 个 Decode 算例。对比 PR 实测、R15 实测和算子 Roofline | [计算说明与图](simulation/pro6000se/README.md#flashattention-4-pr-3109) · [CSV](simulation/pro6000se/fa4/fa4-pr3109-vs-r15.csv) |
| Qwen4-35B-A3B | 单卡 FP8，固定 8K 与 LIL。对比 R0、R41 和服务吞吐理论估算 | [计算说明与图](simulation/pro6000se/README.md#qwen4-35b-a3b) · [CSV](simulation/pro6000se/qwen4/qwen4-sol-vs-r41.csv) |
| DeepSeek V4.1 Flash | TP4，固定 8K 与 LIL。对比 Baseline、融合版和 AISim 原生 AR 理论 | [计算说明与图](simulation/pro6000se/README.md#deepseek-v41-flash) · [CSV](simulation/pro6000se/deepseek-v41/dsv41-tp4-baseline-vs-fusion.csv) |

## Kimi K3.1 Pro 在 B300 上的 AgentX 推理仿真

使用固定版本的 AISimulate 算子级模型与闭环 AgentX 回放，在 CPU 上估算 Kimi K3.1 Pro 的吞吐、交互速度和 SLA 边界。

## 最新结果 · 平均 TTFT 和平均 TPOT

每个点回放两段 900 秒窗口，分别使用种子 20261128 和 20261129。每个窗口都要求成功请求的平均 TTFT ≤ 10 秒、平均 TPOT ≤ 50 毫秒。表中的吞吐是两个窗口的平均值，最大并发和 Pareto 拐点均基于已扫点。

| 机器 | 拓扑 | 最高双窗达标并发 | 下一档超线的平均 TTFT | 最高达标点输出（tok/s/GPU） | Pareto 拐点 |
| --- | --- | ---: | ---: | ---: | ---: |
| 4 台 32 卡 | 2P2D（T05） | **C363** | C364，10.165 s | 323.10 | C240 |
| 2 台 16 卡 | 1P1D | **C165** | C166，10.025 s | 302.68 | C112 |
| 2 台 16 卡 | 两个独立 TP8 | **C183** | C184，10.013 s | 275.51 | C162 |

四机橙线实测 **C373 达标、C374 超线**。同在 C373，2P2D 的两个仿真窗口平均 TTFT 为 12.37 和 9.54 秒，实测为 9.80 秒。仿真吞吐约 319 tok/s/GPU，实测约 235 tok/s/GPU。两台双 TP8 实测 **C111 达标、C112 超线**。C111 仿真和实测分别为 215.18 和 138.46 tok/s/GPU，平均 TTFT 分别是 0.54–0.61 秒和 9.694 秒。表中的并发用于比较模型下的部署方案，部署容量以实测为依据。

### 四机 2P2D

![四机 2P2D 仿真与实测吞吐对比](assets/agentx-4node-mean-sla.png)

[50 个仿真点及可匹配的橙线实测](simulation/results/agentx-4node-mean-sla.csv) · [逐窗口仿真明细](simulation/results/agentx-4node-mean-windows.csv)

### 两机 1P1D 与双 TP8

![两机 1P1D 仿真、1P1D 实测与双 TP8 实测](assets/agentx-2node-mean-sla.png)

12 月 9 日的 1P1D 实测使用 C640 文本配方，seed 42，每个点正式窗口 900 秒。九次回放覆盖六档并发。

- **C165 达标**。平均 TTFT 8.87 秒，平均 TPOT 18.30 毫秒，输出 225.92 tok/s/GPU。同并发的仿真输出为 302.68 tok/s/GPU，高约 34%。
- **C167 两次达标、两次超线**。平均 TTFT 为 9.75–10.14 秒。C168 和 C170 都因平均 TTFT 超过 10 秒而超线。
- 紫色虚线连接各档的中位数，C167 的四次测试各自用圆点或叉号标记，保留均值 SLA 的逐次判定。

[1P1D 九次实测明细](simulation/results/agentx-2node-1p1d-measured.csv) · [双 TP8 实测点](simulation/results/agentx-2node-dual-tp8-measured.csv) · [两种拓扑各 56 个仿真点](simulation/results/agentx-2node-mean-sla.csv) · [逐窗口仿真明细](simulation/results/agentx-2node-mean-windows.csv)

图的纵轴为总输出吞吐除以 GPU 数。横轴为每条请求端到端耗时除以输出 token 数，取 P90 后求倒数。Pareto 拐点在达标点的归一化前沿上用端点连线求得。两机图展示 1P1D 仿真、1P1D 实测和双 TP8 实测，双 TP8 仿真数据见 CSV。

四机 2P2D 与两机 1P1D 都沿用 T05 的 TP8/DCP8/EP8、DSpark 4、每轮平均产出 3.46 token 和 75 GB/s 的 P→D 链路假设。双 TP8 按回放会话分配到两个副本，副本内的 Prefill 和 Decode 共享批量 token 预算和 KV 池，混合批次由 AISimulate 估时。三种拓扑沿用历史 c264 校准，仿真回放的会话、缓存和调度行为与实测有差异。

### 复跑均值 SLA 边界

先按下文安装固定版本的 AISimulate。然后在 `simulation/` 下运行。将 `--levels` 替换为归档 CSV 中的并发列表可以复跑扫描。复跑结果写入 `.upstream/`，方便与归档文件比对。

```bash
.upstream/venv/bin/python k31_agentx_mean_4node.py \
  --jobs 4 --levels 240 363 364 373 374 --output .upstream/4node-mean.csv
.upstream/venv/bin/python k31_agentx_mean_2node.py \
  --jobs 4 --levels 111 112 165 166 183 184 --output .upstream/2node-mean.csv
```

## 四机历史拓扑搜索

- 单步耗时由适配了 Kimi K3.1 Pro 的 AISimulate 算子级模型估算。Python 离散事件模拟器按 vLLM 配置模拟请求排队、Prefill 批处理、P/D 状态交接和 Decode 缓存准入。
- 使用 InferenceX 的 AgentX 轨迹做闭环回放，沿用此前基于 `c264` 得到的缓存及 Prefill 耗时校准参数。后续请求的发送时间随仿真中的前序请求推进。
- 粗扫 14 种拓扑和 12 档会话并发，再对候选做加密搜索。用不同的会话抽样和两个 600 秒窗口复核。
- 单个请求同时满足 TTFT ≤ 10 秒和 TPOT ≤ 50 毫秒即达标。每个 300 秒半窗都要求至少 95% 的请求达标。可行配置按四个半窗中最低的达标请求吞吐排名。

## 运行仿真

仓库的 [AISimulate 子模块](simulation/aisimulate) 固定到 `94f5b57d93f0bb08d69c0f215e79e7f9d4ec4fc6`。Git for Windows 可用 `git -c core.longpaths=true submodule update --init simulation/aisimulate` 初始化长路径。

以下命令适用于 Linux，使用 Python 3.12、`uv`、Rust 工具链和本机 C/C++ 编译工具。构建需要访问 GitHub、Python 包索引和 crates.io。运行在 CPU 上，只使用模型配置和 AISimulate 的算子级 `SOL` 估算。

```bash
# 在仓库根目录初始化固定版 AISimulate 子模块
GIT_LFS_SKIP_SMUDGE=1 git submodule update --init simulation/aisimulate
cd simulation

# 仅第一次构建需要应用 Kimi 适配补丁
git -C aisimulate apply ../patches/aisimulate-kimi-k31.patch

uv venv --python 3.12 .upstream/venv
uv pip install --python .upstream/venv/bin/python --editable ./aisimulate/python/aisim pytest
.upstream/venv/bin/python -m pytest -q test_k31_pd_search.py

.upstream/venv/bin/python k31_vllm_closed_search.py --nodes 4
.upstream/venv/bin/python k31_vllm_closed_search.py --nodes 4 --confirm-existing
```

输出写入 `simulation/results/`。第一条搜索命令生成完整网格结果，第二条生成 `k31-vllm-4node-closed-loop-confirmed.json` 和对应 CSV。可以通过 `--jobs` 调整 CPU 进程数。

- [搜索入口](simulation/k31_vllm_closed_search.py)构建 P/D 网格、选择会话并发并按达标吞吐排名。[仿真核心](simulation/k31_pd_search.py)推进调度事件，[vLLM 耗时模型](simulation/k31_vllm_search.py)调用 AISimulate。[Kimi 适配补丁](simulation/patches/aisimulate-kimi-k31.patch)包含 Python 模型映射和 Rust DSA 算子改动。
- 随仓库提供本次使用的 [TTFT 校准参数](simulation/results/k31-inferencex-vllm-ttft-refit.json)和 [c660 回放输入](simulation/data/agentx-c660.json.gz)。回放输入由 InferenceX 点位 `448208` 和 AgentX 前缀映射整理，保留相对时间戳、重新编号的会话和分支、输入输出长度及可复用前缀长度。

### 历史拓扑结果

| 切分 | Decode 配置 | 最佳会话槽位 | 最差半窗达标吞吐 |
|---|---|---:|---:|
| **2P2D** | 两个单机 TP8 副本 | **304** | **9.44 请求/秒** |
| 3P1D | 一个单机 TP8 副本 | 168 | 5.23 请求/秒 |
| 2P1D | 一个跨两台机器的 TP16 副本 | 176 | 4.82 请求/秒 |
| 1P3D | 三个单机 TP8 副本 | 120 | 3.87 请求/秒 |

排名第一的 T05 在 Prefill 和 Decode 侧各部署 2 个单机副本。每个副本的配置均为 **TP8、DCP8、PP1、EP8**，TP8 和 EP8 共用该副本的 8 张卡。四种单机副本 2P2D 的复核得分在 9.35–9.44 请求/秒之间，EP 开关对排名的影响小于机器切分。T05 升到 310 个槽位时，最差半窗达标率降至 94.36%。

![14 种 P/D 拓扑的达标吞吐，以及 T05 随会话并发变化的吞吐和 TTFT](assets/4node-throughput.png)

### 历史 T05 的吞吐与延迟

| 304 个会话槽位下的指标 | 窗口一 | 窗口二 |
|---|---:|---:|
| 完成请求（请求/秒） | 9.69 | 10.22 |
| 达标请求（请求/秒） | 9.53 | 10.15 |
| 完整 prompt 输入（token/秒） | 1,302,070 | 1,292,253 |
| 命中前缀缓存的输入（token/秒） | 1,244,266 | 1,235,234 |
| **未缓存 Prefill 输入（token/秒）** | **57,804** | **57,019** |
| **Decode 输出（token/秒）** | **9,809** | **9,575** |
| P95 TTFT（秒） | 7.96 | 5.57 |
| P95 TPOT（毫秒） | 18.99 | 18.64 |

token 吞吐按窗口内完成的请求统计。这批 AgentX 请求平均输入约 12.7–13.4 万 token，仿真中的输入前缀命中率约为 95.6%。完整 prompt 的逻辑输入约为 130 万 token/秒，其中约 5.7 万 token/秒需要 Prefill 重新计算。

## 与 InferenceX 的对照

在 InferenceX 的历史拓扑上回放 `c264`、`c660`，请求吞吐误差分别为 +0.56% 和 +0.01%，P90 TTFT 误差分别为 −33.7% 和 +25.3%。这组误差来自历史配置的回放对照。4 台机器的拓扑排序、达标吞吐及 304 槽位均来自此次仿真，取决于 AgentX 负载和缓存命中假设。
