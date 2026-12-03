# Kimi K3.1 Pro 在 4 台 B300 上的 P/D 分离仿真

在 4 台、每台 8 张 B300 的固定预算下，搜索 vLLM Prefill/Decode 分离部署的机器分配、并行配置和会话并发。按两个复核窗口的最差半窗达标吞吐排名，**2 台 Prefill + 2 台 Decode、304 个活跃会话槽位**取得本轮最高分，达到 **9.44 达标请求/秒**。

## 仿真方法

- 单步耗时由适配了 Kimi K3.1 Pro 的 AISimulate 算子级模型估算。Python 离散事件模拟器按 vLLM 配置模拟请求排队、Prefill 批处理、P/D 状态交接和 Decode 缓存准入。
- 使用 InferenceX 的 AgentX 轨迹做闭环回放，沿用此前基于 `c264` 得到的缓存及 Prefill 耗时校准参数。后续请求的发送时间随仿真中的前序请求推进。
- 粗扫 14 种拓扑和 12 档会话并发，再对候选做加密搜索。用不同的会话抽样和两个 600 秒窗口复核。
- 单个请求同时满足 TTFT ≤ 10 秒和 TPOT ≤ 50 毫秒即达标。每个 300 秒半窗都要求至少 95% 的请求达标。可行配置按四个半窗中最低的达标请求吞吐排名。

## 运行仿真

以下命令适用于 Linux，使用 Python 3.12、`uv`、Rust 工具链和本机 C/C++ 编译工具。构建需要访问 GitHub、Python 包索引和 crates.io。运行在 CPU 上，只使用模型配置和 AISimulate 的算子级 `SOL` 估算。

```bash
cd simulation
GIT_LFS_SKIP_SMUDGE=1 git clone --no-checkout --filter=blob:none \
  https://github.com/ai-dynamo/aisimulate.git .upstream/aisimulate
GIT_LFS_SKIP_SMUDGE=1 git -C .upstream/aisimulate checkout --detach \
  94f5b57d93f0bb08d69c0f215e79e7f9d4ec4fc6
git -C .upstream/aisimulate apply ../../patches/aisimulate-kimi-k31.patch

uv venv --python 3.12 .upstream/venv
uv pip install --python .upstream/venv/bin/python --editable .upstream/aisimulate/python/aisim pytest
.upstream/venv/bin/python -m pytest -q test_k31_pd_search.py

.upstream/venv/bin/python k31_vllm_closed_search.py --nodes 4
.upstream/venv/bin/python k31_vllm_closed_search.py --nodes 4 --confirm-existing
```

输出写入 `simulation/results/`。第一条搜索命令生成完整网格结果，第二条生成 `k31-vllm-4node-closed-loop-confirmed.json` 和对应 CSV。可以通过 `--jobs` 调整 CPU 进程数。

- [搜索入口](simulation/k31_vllm_closed_search.py)构建 P/D 网格、选择会话并发并按达标吞吐排名。[仿真核心](simulation/k31_pd_search.py)推进调度事件，[vLLM 耗时模型](simulation/k31_vllm_search.py)调用 AISimulate。[Kimi 适配补丁](simulation/patches/aisimulate-kimi-k31.patch)包含 Python 模型映射和 Rust DSA 算子改动。
- 随仓库提供本次使用的 [TTFT 校准参数](simulation/results/k31-inferencex-vllm-ttft-refit.json)和 [c660 回放输入](simulation/data/agentx-c660.json.gz)。回放输入由 InferenceX 点位 `448208` 和 AgentX 前缀映射整理，保留相对时间戳、重新编号的会话和分支、输入输出长度及可复用前缀长度。

## 拓扑结果

| 切分 | Decode 配置 | 最佳会话槽位 | 最差半窗达标吞吐 |
|---|---|---:|---:|
| **2P2D** | 两个单机 TP8 副本 | **304** | **9.44 请求/秒** |
| 3P1D | 一个单机 TP8 副本 | 168 | 5.23 请求/秒 |
| 2P1D | 一个跨两台机器的 TP16 副本 | 176 | 4.82 请求/秒 |
| 1P3D | 三个单机 TP8 副本 | 120 | 3.87 请求/秒 |

排名第一的 T05 在 Prefill 和 Decode 侧各部署 2 个单机副本。每个副本的配置均为 **TP8、DCP8、PP1、EP8**，TP8 和 EP8 共用该副本的 8 张卡。四种单机副本 2P2D 的复核得分在 9.35–9.44 请求/秒之间，EP 开关对排名的影响小于机器切分。T05 升到 310 个槽位时，最差半窗达标率降至 94.36%。

![14 种 P/D 拓扑的达标吞吐，以及 T05 随会话并发变化的吞吐和 TTFT](assets/4node-throughput.png)

## T05 的吞吐与延迟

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
