# Hierarchical Invisible-Token Transformer (`name`)

面向自回归 Decoder-only Transformer 的**层级语义压缩与长程记忆架构**（Hierarchical Causal Invisible Memory）及**在线 KV Cache 驱逐推理引擎**。

核心思想：将标准 Transformer 拆分为**低层局部计算**与**高层语义记忆计算**——已完成的历史上下文片段通过 `CausalSegmentSummarizer` 与 `Product Quantization (PQ)` 动态压缩为离散 Invisible Concept Tokens，在训练期配合 `Next Invisible Prediction (NIP)` 辅助自监督目标与可选 `Top-K Sparse Memory Router` 强化长程信息利用；在推理期通过在线 `KV Eviction` 实时释放过期 Visible KV，实现高层 KV 显存 $4\times \sim 16\times$ 压缩与常数级解码注意力开销。

## 核心架构特性

- **现代主干与混合分层注意力**：Pre-Norm RMSNorm + RoPE + SwiGLU + GQA（8 Q / 4 KV heads）；支持 **Dense Memory Prefix** 与 **Sparse Hierarchical Interleaved Attention**（压缩时间线 RoPE 位置映射，避免全量 $O(L^2)$ 稠密掩码）。
- **多模态离散编码与防坍缩**：支持 `PQ`（4-head × 64-code 乘积量化，256 槽位组合空间 $64^4$）、`ST-Top1`（余弦归一化 Straight-Through）、`Soft Top-K` 三种离散化接口，配合 `NIP` 预测损失与可选 `Codebook Entropy Regularization` 抑制码本坍缩。
- **自适应语义边界控制器（`AdaptiveBoundaryController`）**：因果预测每 token 发射概率 $p_{\text{emit}}(t)$，强制 $[m_{\min}, m_{\max}]$ 长度约束，通过 Straight-Through Gate 与 Budget Loss $\mathcal{L}_{\text{budget}} = (\bar{p}_{\text{emit}} - \rho)^2$ 实现端到端可微变长分段。
- **Top-K 稀疏记忆检索路由（`SparseMemoryRouter`）**：低秩因果打分器在历史 Invisible Memory 中按需筛选 Top-K 槽位并注入可微路由偏置，将长上下文高层注意力从 $O(S \cdot N_{\text{inv}})$ 降至 $O(S \cdot (m + K))$。
- **在线增量推理与 KV Cache 自动驱逐（`InvisibleInferenceEngine`）**：支持 Prefill + Decode 增量推理，每完成一个 Segment 即实时压缩并 Commit Invisible KV，同时 **Evict 过期 Visible KV**（多层级模式下自动级联向上压缩），并与全量 `forward()` 严格数值等价。
- **严格因果归因与 Attention-Sink 诊断**：内置 `zero` / `shuffle_sample` / `shuffle_time` / `detach` 干预评测与逐层 `Invisible Attention Mass` 采集，识别“高 Attention Mass 但低内容敏感度（Memory Bypass）”假象。

## 模块结构

```text
name/
├── config.py          # ModelConfig / InvisibleConfig / 完整消融矩阵与训练预算预设
├── model.py           # 共享底座：RMSNorm、RoPE、GQA Attention、SwiGLU FFN、TransformerBlock
├── baseline.py        # 标准 Full-Causal Decoder-Only Transformer 对照基线
├── memory_ops.py      # AdaptiveBoundaryController、SparseMemoryRouter、Codebook 熵正则
├── name.py            # CausalSegmentSummarizer、PQ/ST/Soft 离散词表、多层稀疏/稠密/自适应主模型
├── kv_cache.py        # BaselineInferenceEngine & InvisibleInferenceEngine（在线压缩 + KV Eviction）
├── data.py            # OLMo-Mix Wiki 文档级哈希切分（防跨 split 泄漏）与 SmolLM2 50k Tokenizer
├── main.py            # 训练入口、CLI 消融矩阵、TensorBoard/JSONL 指标与因果干预评测
├── benchmark.py       # 长上下文 KV 显存、压缩比与 Prefill/Decode 吞吐对比压测
├── analyze_runs.py    # 历史训练日志汇总与 Attention-Sink / Memory-Bypass 诊断脚本
└── *_test.py          # 因果性、梯度流、Prefill/Decode 等价性、KV Eviction 单元测试套件
```

## 快速开始

### 1. 安装依赖与运行单元测试

```bash
uv sync --extra dev
uv run pytest -v
```

### 2. 训练与消融矩阵（GPU）

支持通过 CLI 自由组合编码模式、后端注意力、边界策略与稀疏路由：

```bash
# Baseline 对照
uv run python -m name.main --model baseline --scale pilot --device cuda \
  --checkpoint-dir checkpoints/baseline_pilot --log-dir runs/baseline_pilot

# 默认 PQ + NIP 单层实验
uv run python -m name.main --model name --scale pilot --device cuda \
  --inv-mode pq --n-inv-modules 1 --nip-loss-weight 0.1 \
  --checkpoint-dir checkpoints/name_pq_l1 --log-dir runs/name_pq_l1

# 双层级递归压缩 + 分段稀疏注意力 + Top-K 稀疏记忆路由
uv run python -m name.main --model name --scale pilot --device cuda \
  --inv-mode pq --memory-backend sparse_hier --n-inv-modules 2 --retrieval-top-k 32 \
  --checkpoint-dir checkpoints/name_hier_routed --log-dir runs/name_hier_routed

# 自适应语义边界 + Budget Loss + Codebook 熵正则
uv run python -m name.main --model name --scale pilot --device cuda \
  --inv-mode pq --boundary-mode adaptive --budget-loss-weight 0.05 --codebook-entropy-weight 0.01 \
  --checkpoint-dir checkpoints/name_adaptive --log-dir runs/name_adaptive
```

### 3. 长上下文 KV Cache 显存与解码延迟压测

```bash
uv run python -m name.benchmark --device cpu --seq-lens 256 1024 2048 --decode-steps 32
```

### 4. 历史实验日志分析与因果归因诊断

```bash
uv run python -m name.analyze_runs --runs-dir runs
```

详细架构推导与实验指标协议见 [docs/architecture_proposal.md](docs/architecture_proposal.md) 与 [docs/实验数据记录.md](docs/实验数据记录.md)。
