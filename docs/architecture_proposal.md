# 《`name`：面向自回归语言模型的自适应 Invisible Token 架构》开题报告

## 一、整体架构设计

### 1.1 研究背景与问题定义

当前主流自回归语言模型通常以 visible token 为基本计算单位。输入 token ids 经过 embedding 层映射为 hidden states，随后在多层 Transformer 中通过 causal self-attention 和 MLP 完成上下文建模，最后由 LM head 将 hidden state 映射回自然语言 token 分布。

这种范式在短上下文和中等长度上下文中非常有效，但在长上下文、复杂推理和中间概念表达方面存在几个潜在限制：

1. **计算粒度过细**：模型在高层仍然主要以原始 token 为注意力对象，长程信息需要通过大量 visible token KV cache 保留。
2. **中间概念不显式**：模型内部可能形成了语义特征、实体关系、任务状态和推理中间变量，但这些概念通常隐含在 residual stream 中，难以缓存、路由、干预和解释。
3. **长程注意力成本高**：随着序列长度增加，标准全量 self-attention 的计算和缓存压力迅速增长。
4. **缺乏可学习的语义压缩机制**：现有模型通常依赖 attention 自身完成信息筛选，而不是显式生成一种可复用的中间语义记忆。

本研究拟提出一种名为 **`name`** 的新型 Transformer 架构。该架构在普通 visible token 计算路径之外，引入一条纵向的 invisible token 生成与缓存路径。模型在自回归前向传播过程中，根据已完成的 visible token 片段生成离散或半离散的 invisible tokens，并将这些 invisible tokens 作为后续层可读取的中间概念节点。

核心目标是验证：

> 自回归语言模型是否可以通过动态生成、缓存和读取 invisible tokens，在保持因果性的前提下形成显式的层级概念记忆，从而提升长上下文建模、推理能力、计算效率和可解释性。

---

### 1.2 核心思想

`name` 的基本思想是：

> visible tokens 负责局部精确计算，invisible tokens 负责已完成上下文片段的语义压缩、概念组织和长程记忆。

与直接在输入序列中预先插入 latent tokens 不同，`name` 中的 invisible tokens 并非一开始就存在。它们是在自回归计算过程中由已完成的 visible token segment 动态生成的。

例如，若使用固定步长版本，设 segment 长度为 m=64，则：

```text
Token 1–64:
    普通 causal Transformer 前向传播
    尚无 invisible token

Token 1–64 处理完成后:
    生成 invisible token I_1

Token 65–128:
    低层可正常读取 visible prefix
    高层可读取 I_1 + 当前 segment 内 visible prefix

Token 65–128 处理完成后:
    生成 invisible token I_2
```

因此，对于 token 100，模型可以采用如下计算方式：

```text
第 1 层:
    token 100 与 token 1–100 做普通 causal self-attention

第 2 层及更高层:
    token 100 读取 invisible token I_1
    同时读取当前 segment 内 token 65–99 的 visible KV
```

其中：

```text
I_1 = Compress(token 1–64 的 hidden states / KV cache)
```

这意味着 invisible token 是由过去已完成上下文生成的，因此不会产生未来信息泄露。

---

### 1.3 架构总体流程

`name` 的总体计算流程可以概括为：

```text
Visible token ids
        ↓
Token embedding
        ↓
Visible Transformer computation
        ↓
Segment boundary detection / fixed segmentation
        ↓
Segment encoder
        ↓
Invisible token generation
        ↓
Discretization / quantization / sparse concept coding
        ↓
Invisible KV cache / concept memory
        ↓
Later-layer attention reads invisible tokens
        ↓
Visible token prediction
```

形式化地，给定输入序列：

```text
x_1, x_2, ..., x_T
```

普通 token embedding 为：

```text
e_t = E_vis(x_t)
```

经过若干层 Transformer 后，在第 r 层得到 visible hidden states：

```text
h_t^r
```

对于一个已完成 segment：

```text
S_j = {x_{s_j}, ..., x_{e_j}}
```

其中 e_j < t，说明该 segment 在当前 token t 之前已经完成。模型从该 segment 的 hidden states 中生成连续语义表示：

```text
z_j = SegmentEncoder(H_{s_j:e_j}^r)
```

随后通过离散化或稀疏编码模块得到 invisible code：

```text
c_j = Discretizer(z_j)
```

再通过 materializer 映射为后续层可使用的对象：

```text
I_j = Materializer(c_j)
```

其中 I_j 可以是：

```text
1. hidden vector
2. attention key/value
3. sparse feature mixture
4. routing code
5. adapter state
6. memory pointer
```

后续 token t 在高层 attention 中不必直接读取所有历史 visible KV，而是读取：

```text
A(t) = 当前未完成 segment 内 visible prefix
       + 已完成 segments 的 invisible tokens
```

即：

```text
AttentionSource(t) = {h_k | k 属于当前 segment 且 k < t}
                     ∪ {I_j | e_j < t}
```

这样模型形成了一种局部精确记忆与长程语义记忆结合的机制。

---

### 1.4 与标准 Transformer 的区别

标准 Transformer 的上下文信息主要通过 visible token 的 KV cache 传播：

```text
过去 token → KV cache → 当前 token attention
```

`name` 则额外引入一条语义压缩路径：

```text
过去 visible tokens
        ↓
纵向 hidden states / KV cache
        ↓
segment-level invisible token
        ↓
后续 visible tokens 的高层 attention
```

因此，`name` 不只是增加 memory tokens，而是将已完成上下文片段显式压缩成可复用的中间概念对象。

标准 Transformer：

```text
每个 token 都作为长期记忆单位
```

`name`：

```text
当前 segment 内保留 visible token 细节
已完成 segment 压缩成 invisible concept memory
必要时再回读原始 visible KV
```

这种设计更接近一种“短期精确记忆 + 长期语义记忆”的混合架构。

---

### 1.5 与固定 block 版本和自适应版本

`name` 可以有两类主要版本。

#### 1.5.1 固定步长版本

固定步长版本设定每 m 个 visible tokens 生成一个 invisible token。例如：

```text
m = 64
```

则：

```text
token 1–64   → I_1
token 65–128 → I_2
token 129–192 → I_3
```

优点是实现简单、训练稳定、便于控制压缩率。

缺点是 segment boundary 未必符合语义边界。例如一句话、一个代码块或一个推理步骤可能跨越固定 block。

#### 1.5.2 自适应生成版本

自适应版本不固定每 m 个 token 生成一次 invisible token，而是让模型根据当前计算状态决定是否生成。

在每个 token t 处理完成后，Boundary Controller 输出：

```text
p_emit(t) = sigmoid(W_b h_t + b_b)
```

若模型判断当前 segment 已经形成足够完整的语义单元，则触发：

```text
I_j = Compress(H_{s:t})
```

于是 segment 长度可变：

```text
token 1–37    → I_1
token 38–112  → I_2
token 113–129 → I_3
```

这种设计使模型可以学习在句子边界、段落边界、代码块边界、推理步骤完成点或任务状态转换点生成 invisible tokens。

为了防止模型生成过多或过少 invisible tokens，可以引入：

```text
m_min: 最短 segment 长度
m_max: 最长 segment 长度
ρ: 目标平均生成率
L_budget: 生成率约束损失
```

例如：

```text
m_min = 16
m_max = 128
ρ = 1 / 64
```

---

### 1.6 层级 invisible token 架构

`name` 还可以扩展为多层级结构。第一层 invisible tokens 汇聚 visible tokens，第二层 invisible tokens 汇聚第一层 invisible tokens，第三层继续汇聚更高层的语义单元。

例如：

```text
Level 0: visible tokens
Level 1: 每 64 个 visible tokens → 1 个 invisible token
Level 2: 每 8 个 Level-1 invisible tokens → 1 个 higher invisible token
Level 3: 每 8 个 Level-2 invisible tokens → 1 个 global invisible token
```

对应语义范围：

```text
Level 1: 约 64 tokens
Level 2: 约 512 tokens
Level 3: 约 4096 tokens
Level 4: 约 32768 tokens
```

这样，模型在越高层读取的 token 数越少，但每个 invisible token 的语义密度越高。该结构可以被理解为一种 causal hierarchical concept memory。

---

### 1.7 架构预期优势

`name` 预期具有以下优势：

#### 1.7.1 长上下文效率

对于长度为 T 的序列，若每 m 个 visible tokens 生成一个 invisible token，则高层 long-range attention 的历史长度可从：

```text
T
```

压缩为：

```text
T / m
```

若高层 attention 只读取当前 segment 内 visible prefix 和历史 invisible tokens，则 attention source size 约为：

```text
m + T / m
```

相较于所有层都读取完整 visible history，这可能显著降低长上下文计算成本。

#### 1.7.2 中间语义显式化

Invisible tokens 可以承载：

```text
主题
实体
关系
约束
推理步骤
任务状态
段落摘要
代码结构
未来相关信息
```

这些信息原本隐含在 residual stream 中，现在可以成为可缓存、可路由、可干预、可离散化的对象。

#### 1.7.3 可解释性

若 invisible token 采用离散 code、top-k sparse feature code 或 dictionary activation，则可以分析：

```text
某个 segment 激活了哪些 concept codes
这些 codes 被哪些后续 tokens 读取
替换或删除这些 codes 如何影响输出
不同层级 codes 如何组合成更高层语义
```

这为构建可解释的模型内部概念图提供了架构基础。

#### 1.7.4 动态计算

通过 Boundary Controller，模型可以学习何时生成 invisible tokens。这样，计算资源可以集中在语义重要位置，而不是固定间隔生成。

---

## 二、模块实现细节

### 2.1 模块总览

![模块总览图](../assets/Generated%20image%201.png)

`name` 可以拆分为以下核心模块：

```text
1. Visible Token Backbone
2. Segment Boundary Controller
3. Segment Encoder
4. Discretizer / Quantizer
5. Invisible Code Space
6. Materializer
7. Invisible KV Cache
8. Attention Integration Module
9. Optional Retrieval Module
10. Training Objectives and Regularization
```

每个模块可以有多种实现路径，下面分别说明。

---

### 2.2 Visible Token Backbone

Visible Token Backbone 是标准 Transformer 主干，负责普通 visible token 的局部和基础语义计算。

当前主实验固定采用 **single-level hybrid backbone**：

```text
context_length = 2048
segment_size = 4
n_inv_modules = 1
encoder_layer_idx = layers // 2 - 1
```

以默认 `layers = 12` 为例：

```text
layers 0..5:
    visible tokens 使用标准 full causal self-attention

InvModule L0:
    每 4 个已完成 visible tokens 生成 1 个 L0 invisible token

layers 6..11:
    visible tokens 不再做 full visible-visible attention
    每个 visible query 只读取：
        1. 当前 base segment 内的 causal visible prefix，最多 4 个 visible tokens
        2. 已完成 base segments 对应的 L0 invisible tokens
```

因此，主实验不是纯 local attention，也不是所有层 full causal attention，而是：

```text
低层 full causal visible computation
高层 segmented local visible attention + invisible memory attention
```

多层级 invisible recursion 暂作为 ablation 保留，不作为当前主实验默认结构。

输入：

```text
x_t
```

经过 embedding：

```text
e_t = E_vis(x_t)
```

然后通过多层 Transformer：

```text
h_t^l = TransformerLayer_l(h_{≤t}^{l-1})
```

在 `name` 中，Backbone 可以采用以下几种 attention pattern。

#### 2.2.1 Full causal attention

低层保留完整 causal attention：

```text
token t attends to token 1...t
```

优点：

```text
信息充分
实现简单
作为第一版更稳定
```

缺点：

```text
底层仍然有 O(T²) 成本
可能让模型绕过 invisible token
```

#### 2.2.2 Local visible attention

Visible token 只读取最近窗口内 token：

```text
token t attends to token max(1, t-w)...t
```

长程信息依赖 invisible tokens。

优点：

```text
更能验证 invisible tokens 的作用
长上下文效率更高
```

缺点：

```text
训练初期可能更难
```

#### 2.2.3 Hybrid attention

前若干层使用 full causal attention，后若干层使用：

```text
local visible prefix + invisible tokens
```

这是推荐的主实验版本。

当前实现中，高层 visible attention 使用 sparse segmented 形式实现该 pattern，而不是先构造：

```text
[visible tokens + invisible tokens]
```

再做 dense `L × L` masked attention。这样可以避免已经被 mask 掉的 visible-visible attention 仍然消耗完整 QK 计算。

---

### 2.3 Segment Boundary Controller

Segment Boundary Controller 负责判断何时生成 invisible token。

#### 2.3.1 固定步长控制

最简单版本不需要额外控制器，而是每 m 个 token 触发一次：

```text
emit(t) = 1 if t mod m == 0 else 0
```

推荐初始值：

```text
m ∈ {32, 64, 128}
```

优点：

```text
实现简单
因果性清楚
压缩率固定
便于对比实验
```

缺点：

```text
不适配自然语义边界
```

#### 2.3.2 Sigmoid Boundary Head

动态版本可以使用一个二分类头：

```text
p_emit(t) = sigmoid(W_b h_t^r + b_b)
```

其中 h_t^r 是第 r 层的 hidden state。

训练时可以使用 soft gate：

```text
g_t = p_emit(t)
```

推理时使用 hard gate：

```text
emit(t) = 1[p_emit(t) > τ]
```

#### 2.3.3 Straight-Through Bernoulli Gate

为了让训练时接近推理时的离散决策，可以使用 straight-through estimator：

```text
b_t = 1[p_emit(t) > τ]
```

前向传播使用 b_t，反向传播使用 p_emit(t) 的梯度近似。

#### 2.3.4 Gumbel-Sigmoid Gate

也可以使用 Gumbel-Sigmoid：

```text
b_t = sigmoid((logit_t + gumbel_noise) / temperature)
```

随着 temperature 退火，b_t 逐渐接近 0/1。

#### 2.3.5 Accumulator / Halting Controller

另一种更平滑的机制是累计 halting probability：

```text
a_t = a_{t-1} + sigmoid(W_b h_t)
```

当：

```text
a_t ≥ 1
```

时生成 invisible token，并将 a_t reset。

这种机制可以让模型逐步积累“该总结了”的证据。

#### 2.3.6 长度约束

为防止退化，需要加入：

```text
m_min: 最短 segment 长度
m_max: 最长 segment 长度
m_avg: 目标平均长度
```

规则：

```text
if segment_length < m_min:
    prohibit emission

if segment_length > m_max:
    force emission

otherwise:
    use learned boundary decision
```

推荐第一版：

```text
m_min = 16 or 32
m_max = 128
m_avg = 64
```

---

### 2.4 Segment Encoder

Segment Encoder 负责将当前 segment 的 visible hidden states 压缩为连续语义向量 z_j。

输入：

```text
H_{s:e}^r = {h_s^r, ..., h_e^r}
```

输出：

```text
z_j ∈ R^d
```

可选实现如下。

#### 2.4.1 Mean Pooling + MLP

```text
z_j = MLP(mean(H_{s:e}^r))
```

优点：

```text
简单
稳定
计算便宜
```

缺点：

```text
表达力有限
无法显式选择重要 token
```

#### 2.4.2 Attention Pooling

引入 learned query q：

```text
z_j = Attention(q, H_{s:e}^r, H_{s:e}^r)
```

优点：

```text
可以自动选择 segment 内重要信息
比 mean pooling 更灵活
```

#### 2.4.3 Multi-slot Attention Pooling

每个 segment 生成多个 invisible slots：

```text
Z_j = Attention(Q, H_{s:e}^r, H_{s:e}^r)
```

其中：

```text
Q ∈ R^{n_I × d}
Z_j ∈ R^{n_I × d}
```

例如：

```text
每 64 visible tokens → 4 invisible tokens
```

这样不同 invisible slots 可以分别承载主题、实体、关系、任务状态等信息。

#### 2.4.4 Causal Segment Summarizer

在 segment 内使用一个轻量 causal summarizer：

```text
z_j = SmallTransformer(H_{s:e}^r)
```

当前主实验固定采用该实现。设 `segment_size = 4`，则每个 completed segment：

```text
[h_0, h_1, h_2, h_3]
```

先经过一个小型 causal Transformer summarizer：

```text
[\tilde h_0, \tilde h_1, \tilde h_2, \tilde h_3]
    = CausalSegmentSummarizer([h_0, h_1, h_2, h_3])
```

其中 summarizer 使用：

```text
encoder_layers = 1
encoder_heads = 4
causal mask within segment
RMSNorm
RoPE
```

在当前 `pq` 模式下，summarizer 返回 segment 内全部 4 个 causal hidden states，并求和得到连续 summary：

```text
z_j = \tilde h_0 + \tilde h_1 + \tilde h_2 + \tilde h_3
```

这个设计让 invisible token 由 segment 内所有 causal states 共同决定，而不是只取最后一个位置。由于 segment 已经 completed，读取 segment 内完整 causal computation 不会造成未来泄漏。

优点：

```text
表达能力强
可以建模 segment 内复杂结构
```

缺点：

```text
计算成本更高
```

#### 2.4.5 Layer-wise Segment Encoder

如果希望每一层都生成 invisible KV，可定义：

```text
z_j^l = SegmentEncoder_l(H_{s:e}^l)
```

这对应一条纵向 invisible route：

```text
I_j^1 → I_j^2 → ... → I_j^L
```

越往上，invisible token 语义越抽象。

---

### 2.5 Discretizer / Quantizer

Discretizer 负责将连续向量 `z_j` 转换为离散 invisible code。当前主实验已经固定采用 **Product Quantization**，不再保留 Soft Invisible Vocabulary、Straight-Through Top-1、Gumbel-Softmax、Top-k Sparse Concept Codes、SAE-style Sparse Dictionary 或 Binary / Ternary Code 作为候选方案。

#### 2.5.1 Product Quantization

当前主实验固定采用 Product Quantization 作为 invisible code。一个 invisible token 由多个离散 code slot 拼接表示：

```text
pq_heads = 4
pq_codebook_size = 64
head_dim = d_model / 4
```

连续 summary `z_j ∈ R^d` 被拆成 4 个 slot：

```text
z_j → [z_j^1, z_j^2, z_j^3, z_j^4]
```

每个 slot 使用独立 codebook：

```text
E_r ∈ R^{64 × d/4}
```

通过 normalized similarity 选择离散 code：

```text
logits_r = normalize(z_j^r) · normalize(E_r)^T
c_r = argmax(logits_r)
```

前向使用 hard codebook lookup：

```text
e_r = E_r[c_r]
```

反向使用 softmax mixture 的 straight-through gradient：

```text
soft_r = softmax(logits_r) E_r
e_r = hard_r + (soft_r - stopgrad(soft_r))
```

最终 invisible embedding 由 4 个 slot embedding 拼接得到：

```text
I_j = concat(e_1, e_2, e_3, e_4)
```

因此每个 invisible token 有 4 个离散标签：

```text
c_j = (c_1, c_2, c_3, c_4)
```

当前主实验不使用 VQ commitment loss。Code usage entropy、dead code ratio、top1 code frequency 等只作为监控指标记录，不作为默认训练 loss。

优点：

```text
表达能力强
比单一 code 更适合表示多个概念组合
计算效率高
严格离散，便于统计和干预
```

缺点：

```text
每个 slot 的 codebook 使用率需要监控
若 NIP 权重过大，可能优先学习容易预测而非对 LM 最有用的 code
```

---

### 2.6 Invisible Code Space

Invisible code space 不应简单等同于自然语言词表。

自然语言 token vocab 需要覆盖词、子词、符号和多语言文本，因此可能需要 100000 规模。Invisible vocab 则表示内部概念、状态或压缩记忆，规模可以更小。

推荐实验范围：

```text
V_inv ∈ {512, 1024, 2048, 4096, 8192, 10000, 16384}
```

不同模式下的建议：

```text
Top-1 code:
    V_inv = 4096–16384

Top-k sparse code:
    V_inv = 4096–10000
    k = 4–16

Product Quantization:
    R = 2–8
    K = 512–2048 per codebook

SAE-style dictionary:
    N = 8192–65536
    sparsity = top-k or L1
```

---

### 2.7 Materializer

Materializer 负责将离散 code 转换为模型可使用的计算对象。

普通 token embedding 只做：

```text
id → vector
```

而 invisible token 可以 materialize 为多种形式。

---

#### 2.7.1 Code-to-Embedding

最简单方式：

```text
I = E_inv[c]
```

或者 top-k sparse mixture：

```text
I = Σ α_i E_inv[c_i]
```

优点：

```text
简单
容易接入 Transformer attention
```

缺点：

```text
表达能力有限
仍然需要后续 K/V projection
```

---

#### 2.7.2 Code-to-KV

由于 invisible token 的主要用途是被后续 attention 读取，因此可以直接生成 K/V：

```text
K_inv, V_inv = Materializer(c)
```

对于多层读取，可以生成：

```text
{K_inv^l, V_inv^l}_{l=r...L}
```

这种方式更符合 invisible KV cache 的思想。

为了控制参数量，可以采用低秩生成：

```text
e_c → small hypernetwork → low-rank KV delta
```

优点：

```text
直接适配 attention cache
避免 embedding 再投影的冗余
可为不同层提供不同语义粒度
```

缺点：

```text
实现复杂
参数量需控制
```

---

#### 2.7.3 Code-to-Router

Invisible code 也可以不直接表示内容，而是作为路由指令：

```text
code → routing decision
```

例如：

```text
选择读取哪些历史 blocks
选择激活哪个 expert
选择使用哪个 adapter
选择哪种 attention pattern
```

这使 invisible token 成为一种内部控制信号。

---

#### 2.7.4 Code-to-Adapter / LoRA Delta

Invisible code 可以生成后续层的轻量参数调制：

```text
code → adapter state
code → LoRA delta
code → layer modulation vector
```

这意味着 invisible token 不只是 memory，而是 latent program。

优点：

```text
动态改变后续计算路径
适合任务状态控制
```

缺点：

```text
训练复杂
变量较多
不适合作为第一版主模型
```

---

#### 2.7.5 Code-to-Memory Pointer

Invisible code 还可以作为指向原始 visible KV block 的 pointer。

例如：

```text
I_j stores:
    segment id
    semantic code
    retrieval key
    pointer to archived visible KV
```

当后续 token 需要细节时，通过 invisible token 检索其对应的原始 visible block。

---

### 2.8 Invisible KV Cache

Invisible KV Cache 是 `name` 的核心运行时结构。

模型可以维护三类 cache：

```text
1. Local visible KV cache
   当前未完成 segment 内 visible tokens 的 KV

2. Global invisible KV cache
   已完成 segments 的 invisible tokens / invisible KV

3. Archived visible KV cache
   已完成 segments 的原始 visible KV，可选回读
```

运行时流程：

```text
当前 segment 尚未完成:
    visible KV 保留在 local cache

segment 完成:
    通过 Segment Encoder 生成 invisible token
    写入 global invisible cache
    原 visible KV 可选择归档或丢弃

后续 token:
    attend local visible KV + global invisible KV
    必要时 retrieve archived visible KV
```

这样可以实现：

```text
局部精确计算
长程语义压缩
必要时细节回读
```

---

### 2.9 Attention Integration Module

Attention Integration Module 决定 visible tokens 如何读取 invisible tokens。

当前主实验固定采用 **sparse segmented concatenated attention**。语义上它等价于把可见的 local visible KV 与 invisible memory KV 拼接后做 attention：

```text
K = concat(K_invisible_prefix, K_visible_local)
V = concat(V_invisible_prefix, V_visible_local)
```

但实现上不会构造完整 dense combined sequence，也不会使用完整 `L × L` mask。对于 `segment_size = 4`，visible tokens 被 reshape 为：

```text
[B, n_segments, 4, d]
```

每个 visible query 只计算：

```text
1. 对所有 L0 invisible tokens 的 logits，并用 frontier mask 屏蔽不可见 invisible tokens
2. 对当前 base segment 内 4 个 visible tokens 的 local causal logits
```

然后在这两组 logits 拼接后做 softmax：

```text
weights = softmax(concat(scores_inv_masked, scores_local_causal))
```

该实现保留如下因果语义：

```text
visible token t can attend:
    completed previous segments' L0 invisible tokens
    current segment visible prefix including itself

visible token t cannot attend:
    visible tokens from earlier completed segments
    future visible tokens in the same segment
    invisible tokens generated from incomplete or future segments
```

Invisible stream 也单独更新。L0 invisible token 的 query 可读取：

```text
1. same-level L0 invisible causal prefix
2. 自己对应的 4 个 child visible tokens
```

这样 L0 invisible hidden 可以形成因果序列，并用于 next invisible prediction。

#### 2.9.1 Concatenated Attention

最简单方式是将 visible KV 和 invisible KV 拼接：

```text
K = concat(K_visible_local, K_invisible_global)
V = concat(V_visible_local, V_invisible_global)
```

然后执行普通 attention。

优点：

```text
实现简单
兼容标准 attention
```

缺点：

```text
模型可能过度依赖某一路径
```

---

#### 2.9.2 Gated Attention

引入 gate 控制 visible / invisible 信息比例：

```text
h_out = g · Attn_visible + (1-g) · Attn_invisible
```

其中：

```text
g = sigmoid(W_g h_t)
```

优点：

```text
可分析模型何时依赖 invisible memory
增强训练稳定性
```

---

#### 2.9.3 Cross-Attention to Invisible Memory

将 invisible memory 作为单独 cross-attention 分支：

```text
h_t' = SelfAttn(local visible)
h_t'' = CrossAttn(h_t', invisible memory)
```

优点：

```text
结构清晰
便于做 ablation
```

缺点：

```text
额外增加 attention block
```

---

#### 2.9.4 Sparse Top-k Invisible Attention

当 invisible tokens 很多时，可以只读取 top-k relevant invisible tokens：

```text
S = TopK(score(q_t, I_j), k)
Attn over S
```

优点：

```text
控制长上下文成本
增强 routing 可解释性
```

---

### 2.10 Optional Retrieval Module

Invisible token 可以作为 semantic pointer 回读原始 visible KV。

流程：

```text
query h_t
    ↓
score against invisible tokens
    ↓
select top-k segments
    ↓
retrieve archived visible KV of selected segments
    ↓
perform detailed attention
```

此模块适用于需要精确引用、长程复制、代码依赖或多跳检索的任务。

需要控制 retrieval 成本：

```text
每个 token 最多检索 k 个 segments
每个 segment 最多读取 r 个 visible tokens
加入 retrieval budget loss
训练时随机 drop retrieval
```

避免模型完全依赖原始 visible KV，而忽略 invisible concept memory。

---

### 2.11 Training Objectives

基础训练目标仍然是 next-token prediction：

```text
L_LM = -Σ_t log p(x_{t+1} | x_{≤t})
```

当前主实验固定使用两个训练目标：

```text
L = L_LM + λ_NIP · L_NIP
```

其中：

```text
λ_NIP = 0.1
```

`L_LM` 是标准 next-token prediction。`L_NIP` 是 next invisible prediction，用来让同层级 invisible tokens 像模型内部的离散语言一样形成可预测序列。

对于 L0 invisible token 序列：

```text
I_0, I_1, I_2, ..., I_n
```

高层 Transformer 更新后的 invisible hidden：

```text
\hat I_i
```

用于预测下一个 invisible token 的 PQ code：

```text
\hat I_i → c_{i+1}
```

由于当前每个 invisible token 有 4 个 PQ slot，NIP loss 对 4 个 slot 的 code 做 cross entropy：

```text
L_NIP = CE(NIPHead(\hat I_i), c_{i+1})
```

当前主实验不使用：

```text
budget loss
code usage entropy regularization
diversity loss
future visible token prediction loss
reconstruction / distillation loss
retrieval cost loss
```

这些目标保留为未来扩展或 ablation。Code entropy、code perplexity、dead code ratio、top1 code frequency 和 codebook row norm 只作为 TensorBoard 监控指标。

在此基础上，未来可以加入辅助目标。

---

#### 2.11.1 Budget Loss

用于控制 invisible token 生成率：

```text
L_budget = (mean(p_emit) - ρ)^2
```

其中 ρ 是目标生成率，例如：

```text
ρ = 1 / 64
```

---

#### 2.11.2 Code Usage Entropy

防止 codebook collapse。

希望 batch-level code usage 高熵：

```text
L_usage = -H(mean_batch p)
```

同时希望单个 invisible token 的 code 分布低熵：

```text
L_sharp = H(p_i)
```

目标是：

```text
整体使用丰富
单个选择稀疏
```

---

#### 2.11.3 Diversity Loss

若每个 segment 生成多个 invisible slots，需要避免 slots collapse：

```text
L_div = mean_{i≠j} cos²(I_i, I_j)
```

---

#### 2.11.4 Future Prediction Loss

让 invisible token 预测未来信息：

```text
L_future = -Σ_k log p(x_{t+k} | I_j)
```

其中：

```text
k ∈ {8, 16, 32, 64}
```

该目标鼓励 invisible token 承载对未来预测有用的语义信息。

---

#### 2.11.5 Reconstruction / Distillation Loss

可以让 invisible token 近似重构 segment summary 或教师模型 hidden state：

```text
L_recon = ||Decoder(I_j) - Pool(H_{s:e})||²
```

或：

```text
L_distill = ||f(I_j) - TeacherSummary(H_{s:e})||²
```

---

#### 2.11.6 Retrieval Cost Loss

若引入 archived visible KV retrieval，需要惩罚过度检索：

```text
L_retrieve = α · number_of_retrieved_blocks
```

---

### 2.12 训练策略

建议采用分阶段训练，避免同时引入过多变量。

#### 阶段 1：Continuous Fixed-Block Version

```text
固定 m = 64
continuous invisible token
无离散 code
无 adaptive boundary
无 retrieval
```

目标：验证 block-level invisible memory 是否有效。

#### 阶段 2：Soft Invisible Vocabulary

```text
固定 m = 64
soft invisible vocab
V_inv = 4096 or 8192
```

目标：验证离散接口是否可训练。

#### 阶段 3：Hard / Sparse Codes

```text
straight-through top-1
或 top-k sparse concept codes
```

目标：获得更强离散性和可解释性。

#### 阶段 4：Adaptive Boundary

```text
Boundary Controller
m_min / m_max / budget loss
```

目标：让模型学习何时生成 invisible tokens。

#### 阶段 5：Hierarchical Invisible Tokens

```text
Level 1: visible → invisible
Level 2: invisible → higher invisible
Level 3: higher invisible → global invisible
```

目标：验证层级语义压缩。

#### 阶段 6：Sparse Retrieval

```text
invisible token as pointer
retrieve archived visible KV when needed
```

目标：兼顾语义压缩和细节回读。

---

### 2.13 消融实验设计

为验证各模块贡献，需要设计系统性消融。

#### 2.13.1 架构对比

```text
1. Standard Transformer
2. Sliding-window Transformer
3. Transformer + memory tokens
4. Fixed-block `name`
5. Adaptive-boundary `name`
6. Discrete-code `name`
7. Hierarchical `name`
8. Retrieval-augmented `name`
```

#### 2.13.2 Segment 长度消融

```text
m ∈ {16, 32, 64, 128, 256}
```

或自适应版本：

```text
m_min / m_max / target average length
```

#### 2.13.3 Invisible token 数量消融

```text
每个 segment 生成 n_I ∈ {1, 2, 4, 8} 个 invisible tokens
```

#### 2.13.4 离散化方式消融

```text
continuous
soft vocab
straight-through top-1
Gumbel-softmax
product quantization
top-k sparse codes
SAE-style dictionary
```

#### 2.13.5 Attention 接入方式消融

```text
concat attention
gated attention
cross-attention
sparse top-k invisible attention
```

#### 2.13.6 因果干预实验

```text
zero invisible tokens
shuffle invisible tokens across time
shuffle invisible tokens across samples
replace selected concept codes
drop retrieval
force latent-only prediction
slot ablation
```

若这些干预显著影响输出，说明 invisible tokens 对模型预测具有因果作用。

---

### 2.14 评估任务

`name` 不应只在 perplexity 上评估。由于其优势主要在长程记忆和中间概念组织，应重点评估：

```text
1. Long-context language modeling
2. Needle-in-a-haystack retrieval
3. Multi-hop QA
4. Long document QA
5. Entity tracking
6. Code completion with long dependencies
7. Mathematical reasoning
8. Synthetic long-range dependency tasks
9. Summarization and hierarchical document understanding
10. Conversation memory tasks
```

评估指标包括：

```text
perplexity
accuracy
retrieval precision
long-context scaling curve
attention cost
KV cache size
invisible token usage rate
codebook perplexity
code intervention sensitivity
```

---

### 2.15 主要风险与解决方案

#### 风险 1：Invisible token 被模型忽略

解决方案：

```text
zero / shuffle intervention 检查因果作用
减少高层 visible history
加入 latent-only auxiliary task
```

#### 风险 2：Invisible token 退化成普通压缩缓存

解决方案：

```text
限制 bottleneck dimension
使用 sparse code
加入 future prediction loss
加入 retrieval cost
```

#### 风险 3：Codebook collapse

解决方案：

```text
batch-level usage entropy
slot diversity loss
code dropout
product quantization
top-k sparse activation
```

#### 风险 4：Adaptive boundary 失控

解决方案：

```text
m_min / m_max
budget loss
halting accumulator
warm-start from fixed-block training
```

#### 风险 5：Retrieval 绕过 abstract memory

解决方案：

```text
限制 top-k retrieved blocks
加入 retrieval penalty
训练时随机 drop retrieved KV
比较 no-retrieval ablation
```

---

## 三、预期贡献

本研究预期贡献包括：

1. 提出一种面向自回归语言模型的 invisible token 架构，使模型能够在前向传播过程中生成、缓存和读取显式中间概念。
2. 设计一种因果安全的 blockwise / adaptive invisible token 生成机制，避免未来信息泄露。
3. 探索 invisible token 的多种离散化方式，包括 soft vocab、product quantization、top-k sparse concept codes 和 SAE-style dictionary。
4. 提出 invisible token materializer 概念，使内部离散 code 不仅能映射为 embedding，还能映射为 KV cache、router、adapter 或 memory pointer。
5. 构建局部 visible memory 与长程 invisible concept memory 结合的长上下文建模框架。
6. 通过因果干预、code usage 分析和层级 attention graph，为模型内部概念计算提供更强可解释性。

---

## 四、阶段性研究计划

### 阶段一：最小模型验证

实现 fixed-block continuous `name`：

```text
m = 64
每个 block 生成 1 个 continuous invisible token
高层读取 local visible KV + previous invisible KV
```

比较 standard Transformer、sliding-window Transformer 和 memory-token baseline。

### 阶段二：离散化接口验证

引入 invisible vocab：

```text
V_inv = 4096 / 8192 / 10000
soft vocab → straight-through top-1 → top-k sparse codes
```

分析 code usage、code collapse、intervention effect。

### 阶段三：自适应生成验证

实现 Boundary Controller：

```text
p_emit = sigmoid(W_b h_t)
m_min / m_max / budget loss
```

比较 fixed block 与 adaptive boundary。

### 阶段四：层级与检索扩展

实现多层级 invisible tokens：

```text
visible → L1 invisible → L2 invisible → L3 invisible
```

并测试 sparse retrieval 到 archived visible KV。

---

## 五、总结

`name` 的核心思想是，在标准自回归 Transformer 中加入一条显式的 invisible token 路线，使模型能够将已完成的 visible token segment 压缩为可缓存、可离散化、可路由、可干预的中间概念对象。

该架构不是简单地增加 memory tokens，而是将模型内部的中间语义计算结构化为：

```text
visible token computation
        ↓
segment-level concept formation
        ↓
discrete / sparse invisible code
        ↓
invisible KV cache / concept memory
        ↓
later-layer concept-conditioned decoding
```

通过该机制，模型有望在长上下文建模、推理、计算效率和可解释性方面获得改进。尤其是当 invisible tokens 采用 top-k sparse concept codes 或 hierarchical code structure 时，模型内部的抽象计算路径可以被更直接地分析和干预，从而为构建更可解释、更高效的语言模型提供新的架构方向。
