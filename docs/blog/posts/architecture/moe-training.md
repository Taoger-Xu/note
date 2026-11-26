---
title: MoE 训练：从第一性原理到 DeepSeek-V3
description: 从“参数量与计算量解耦”出发推导 MoE 的设计，系统梳理 MoE 训练的难点（路由不可导、负载失衡、专家冗余、通信瓶颈、数值稳定性），以及从 GShard、Switch、ST-MoE、DeepSeekMoE 到 DeepSeek-V3 的解决方案。
date: 2026-11-21
authors:
  - taoger
slug: moe-training
draft: false
categories:
  - 模型架构
  - 训练系统
topics:
  - architecture
  - training-systems
tags:
  - 大模型
  - MoE
  - DeepSeek-V3
  - DeepSeekMoE
  - 负载均衡
  - Expert Parallelism
  - DualPipe
  - FP8
---

# MoE 训练：从第一性原理到 DeepSeek-V3

MoE（Mixture of Experts）的本质只有一句话：**让模型的参数量和单 token 计算量解耦**。但把这句话变成一个能在 2048 张 GPU 上稳定训练 14.8T token 的模型，中间要跨过一连串的坑：路由不可导、负载失衡、专家同质化、All-to-All 通信、低精度数值稳定性……本文从第一性原理出发，先推导“为什么要 MoE、MoE 难在哪”，再沿着 GShard → Switch → ST-MoE → DeepSeekMoE → DeepSeek-V2 → DeepSeek-V3 的脉络，看每一个难点是如何被解决的。

<!-- more -->

---

## 1. 第一性原理：为什么需要 MoE

### 1.1 Dense 模型的“账单”

对一个 Dense Transformer，Scaling Law 告诉我们损失大致是参数量 $N$ 与数据量 $D$ 的函数：

$$
L(N, D) \approx E + \frac{A}{N^{\alpha}} + \frac{B}{D^{\beta}}
$$

而训练计算量近似为

$$
C \approx 6 N D
$$

这里隐含了一个“捆绑销售”：**每个 token 都要和全部 $N$ 个参数做一次乘加**。想要更大的 $N$（更多知识容量），就必须为每个 token 付出等比例的 FLOPs。

### 1.2 关键观察：参数的两种角色

把 Transformer 拆开看，参数大致扮演两种角色：

| 角色 | 主要位置 | 特点 |
|---|---|---|
| **计算/组合**（token 间信息路由、推理） | Attention | 每个 token 都需要 |
| **记忆/存储**（事实知识、模式） | FFN | 可以看作巨大的 key-value 记忆体，**单个 token 只需要其中一小部分** |

“FFN 是 key-value memory”（Geva et al., 2021）这个视角非常关键：FFN 的第一层 $W_1$ 是 key，第二层 $W_2$ 是 value，$\text{FFN}(x) = W_2\,\sigma(W_1 x)$ 本质上是一次“软查表”。而一次查表只会激活少量条目——既然如此，**为什么每个 token 都要把整张表算一遍？**

### 1.3 MoE 的核心等式

把一个大 FFN 切成 $N_e$ 个小 FFN（专家），每个 token 只经过其中 $K$ 个：

$$
\underbrace{N_{\text{total}}}_{\text{决定容量}} \;\gg\; \underbrace{N_{\text{active}}}_{\text{决定 FLOPs}}, \qquad C \approx 6\, N_{\text{active}}\, D
$$

以 DeepSeek-V3 为例：总参数 671B，每 token 激活 37B，**用约 37B Dense 的计算量，获得接近 671B 量级的知识容量**。

这就是 MoE 的全部动机。接下来所有的复杂性，都来自一个事实：**“只算一部分”需要一个决策者（Router），而这个决策是离散的、动态的、跨设备的。**

---

## 2. MoE 的基本形式

### 2.1 标准 Top-K 门控

对第 $t$ 个 token 的隐状态 $u_t$，Router 为每个专家计算亲和度，选出 Top-K：

$$
s_{i,t} = \text{Softmax}_i\!\left(u_t^\top e_i\right), \qquad
g_{i,t} =
\begin{cases}
s_{i,t}, & s_{i,t} \in \text{TopK}(\{s_{j,t}\}, K) \\
0, & \text{otherwise}
\end{cases}
$$

$$
h_t = u_t + \sum_{i=1}^{N_e} g_{i,t}\, \text{FFN}_i(u_t)
$$

其中 $e_i$ 是专家 $i$ 的“质心”向量（Router 权重的第 $i$ 行）。

```mermaid
flowchart LR
    X["token u_t"] --> R["Router: s = softmax(W_r u_t)"]
    R -->|"Top-K 选择"| S{"选中的 K 个专家"}
    S --> E1["Expert 1"]
    S --> E3["Expert 3"]
    S -.->|"未选中，不计算"| E2["Expert 2"]
    E1 -->|"× g_1"| SUM["加权求和"]
    E3 -->|"× g_3"| SUM
    X --> SUM
    SUM --> H["h_t"]
```

### 2.2 早期演化一览

| 工作 | 年份 | 关键设计 |
|---|---|---|
| Shazeer et al. (Outrageously Large NN) | 2017 | Noisy Top-K gating，在 LSTM 间插入 MoE；引入 importance/load 辅助损失 |
| GShard | 2020 | Transformer + Top-2；**expert capacity**、局部分组、随机路由第二专家、辅助负载损失；首次系统化 Expert Parallel |
| Switch Transformer | 2021 | **Top-1** 路由，简化通信；capacity factor；router 用 FP32（选择性精度） |
| ST-MoE | 2022 | **Router z-loss** 解决训练不稳定；系统研究微调过拟合 |
| Expert Choice | 2022 | 反过来让专家挑 token，天然均衡（但破坏因果性，不适合自回归推理） |
| MegaBlocks (dMoE) | 2022 | Block-sparse 算子实现 **dropless**，不再需要 capacity |
| DeepSeekMoE | 2024 | **细粒度专家切分 + 共享专家隔离** |
| DeepSeek-V2 | 2024 | 设备受限路由 + 三级负载均衡损失 + 设备级 token dropping |
| DeepSeek-V3 | 2024 | **Sigmoid 门控 + 无辅助损失负载均衡 + 节点受限路由 + DualPipe + FP8** |

---

## 3. MoE 训练的难点：从第一性原理推导

与其罗列问题，不如从 MoE 的定义出发，问“哪里会出错”。MoE 相比 Dense 只引入了三样东西：**一个离散的选择函数、一组被分割的参数、一个动态的数据流向**。每一样都带来一类问题。

```mermaid
flowchart TD
    MoE["MoE = 离散选择 + 参数分割 + 动态数据流"]
    MoE --> A["离散选择 (Router)"]
    MoE --> B["参数分割 (Experts)"]
    MoE --> C["动态数据流 (跨设备)"]
    A --> A1["难点1: 路由不可导，梯度稀疏"]
    A --> A2["难点2: 正反馈 → 路由坍塌/负载失衡"]
    A --> A5["难点5: Router logits 数值不稳定"]
    B --> B1["难点3: 专家知识混杂与冗余"]
    B --> B2["难点6: 单专家 batch 小、GEMM 效率低；显存大"]
    C --> C1["难点4: All-to-All 通信瓶颈"]
    C --> C2["难点2': 设备级不均衡 → 木桶效应 / token drop"]
```

### 难点 1：离散路由不可导

Top-K 是一个阶跃函数。对 Router 参数 $e_i$ 的梯度只能通过**被选中专家的门控值** $g_{i,t}$ 流回：

$$
\frac{\partial \mathcal{L}}{\partial u_t}\Big|_{\text{router}} = \sum_{i \in \text{TopK}} \frac{\partial \mathcal{L}}{\partial g_{i,t}} \cdot \frac{\partial g_{i,t}}{\partial u_t}, \qquad
\frac{\partial \mathcal{L}}{\partial g_{i,t}} = \left\langle \frac{\partial \mathcal{L}}{\partial h_t},\, \text{FFN}_i(u_t) \right\rangle
$$

这意味着：

- **未被选中的专家拿不到任何信号**。Router 永远不知道“如果当初选了专家 j 会不会更好”——这是一个典型的 **exploration–exploitation** 问题，就像只能观察已选动作回报的 bandit。
- 当 $K=1$ 且不乘门控值时，Router 完全没有梯度。这就是 Switch Transformer 坚持 $h = g_i \cdot \text{FFN}_i(u)$ 的原因：门控值是 Router 唯一的梯度通道。
- 梯度是**相对的**：在 Softmax 下，提高被选中专家的 $s_i$ 等价于压低其他专家；但 Top-K 之外的竞争者是“盲”的。

早期方案（Shazeer 2017 的 noisy gating）通过在 logits 上加噪声强制探索；后来发现在足够大的 batch 与适当的均衡机制下，噪声并非必需。

### 难点 2：正反馈导致的路由坍塌（Load Imbalance）

这是 MoE 最核心的病。推导一下动力学：

1. 初始化时某个专家 $E_a$ 因随机性稍微更受 Router 青睐；
2. $E_a$ 收到更多 token → 获得更多梯度更新 → 在更多输入上变得更好；
3. 更好的输出使 $\partial\mathcal{L}/\partial g_a$ 更负 → Router 进一步提高 $s_a$；
4. 回到 1。

这是一个 **rich-get-richer 的正反馈环**，稳态往往是少数专家处理绝大多数 token，其余专家“饿死”（dead experts）。后果是双重的：

- **模型层面**：有效参数量退化，MoE 退化为一个小 Dense 模型，容量优势丧失。
- **系统层面**：在 Expert Parallel 下，各设备负载不同，整步时间由**最忙的设备**决定（木桶效应）。若设置固定 capacity，超出部分的 token 会被**丢弃（token dropping）**，直接经残差跳过 FFN，损害质量。

用一个量化指标描述：设一个 batch 有 $T$ 个 token，专家 $i$ 收到的比例为 $f_i$，理想值为 $K/N_e$。整层耗时 $\propto \max_i f_i$，效率 $= \bar f / \max_i f_i$。

### 难点 3：专家知识的混杂（Hybridity）与冗余（Redundancy）

DeepSeekMoE 论文指出了传统粗粒度 MoE（如 $N_e=8$、$K=2$）的两个结构性问题：

- **知识混杂**：专家数量少，每个专家被迫覆盖大量不相关的知识，难以专精。
- **知识冗余**：通用知识（语法、常见模式）每个专家都需要，于是被**重复学习在多个专家中**，浪费参数。

从组合角度看，$N_e=16, K=2$ 时每个 token 可用的专家组合只有 $\binom{16}{2}=120$ 种，表达力有限。

### 难点 4：All-to-All 通信

专家数多到单卡放不下时需要 **Expert Parallelism (EP)**：专家分布在不同 GPU 上，每层 MoE 需要两次 All-to-All：

```mermaid
sequenceDiagram
    participant G0 as GPU0 (Attn + 专家组0)
    participant G1 as GPU1 (Attn + 专家组1)
    Note over G0,G1: Attention 在本地完成
    G0->>G1: Dispatch: 发送路由到专家组1的 token
    G1->>G0: Dispatch: 发送路由到专家组0的 token
    Note over G0,G1: 本地专家计算 (Grouped GEMM)
    G1->>G0: Combine: 把结果送回 token 原所在 GPU
    G0->>G1: Combine
    Note over G0,G1: 加权求和，进入下一层
```

**计算/通信比**是关键。对每个 token、每个被激活专家（SwiGLU 有 3 个矩阵，隐维 $d$，专家中间维 $d_e$）：

$$
\text{FLOPs} \approx 2 \times 3\, d\, d_e, \qquad \text{Bytes}_{\text{comm}} \approx 2 \times d \times \text{bytes per elem}
$$

比值 $\approx 3 d_e / \text{bytes}$，**与 $d$ 无关，只和专家中间维 $d_e$ 成正比**。细粒度专家（$d_e$ 小）恰恰让这个比值变差——这是“细粒度提升模型质量”与“系统效率”之间的根本张力。

跨节点时更糟：H800 上节点内 NVLink 约 160 GB/s，跨节点 InfiniBand 约 50 GB/s（约 3.2 倍差距）。DeepSeek-V3 报告其跨节点 EP 下**计算与通信之比约为 1:1**——如果不做重叠，一半时间在等网络。

> 量级估计（以 V3 为例）：每专家 $d=7168, d_e=2048$，前向 $\approx 6 \times 7168 \times 2048 \approx 88$ MFLOPs；8 个路由专家 + 1 个共享专家 $\approx 0.8$ GFLOPs/token。若一个 token 跨 4 个节点，IB 上 dispatch（FP8）+ combine（BF16）$\approx 4 \times 7168 \times 3 \approx 86$ KB。约 $10^4$ FLOPs/Byte，而 50 GB/s 的 IB 配合数百 TFLOPS 的实际 FP8 吞吐，需要 $\sim 10^4$ FLOPs/Byte 才能掩盖通信——确实是同一量级。

### 难点 5：数值稳定性

- **Router logits 爆炸**：Softmax 对大 logits 敏感，在 BF16 下舍入误差会被指数放大（ST-MoE 观察到 logits 越大，训练越容易发散）。
- **Loss spike**：路由分布突变会导致某些专家瞬间接收大量“陌生”token，产生大梯度。
- **低精度训练放大问题**：FP8 只有 3 位尾数（E4M3），激活中的 outlier 会挤占动态范围。

### 难点 6：系统效率的其他问题

- **显存**：总参数（671B）与优化器状态都要存，即使只激活 37B。
- **GEMM 效率**：每个专家收到的 token 数 $\approx T K / N_e$，专家越多、越细，单专家 batch 越小，矩阵乘法越“瘦”，Tensor Core 利用率越低。
- **动态 shape**：每步每专家 token 数不同，对 kernel、内存分配、流水线调度都不友好。

---

## 4. 解决方案的演化：前 DeepSeek-V3 时代

### 4.1 辅助负载均衡损失（GShard / Switch）

针对难点 2，最经典的方案是加一个辅助损失：

$$
\mathcal{L}_{\text{aux}} = \alpha \cdot N_e \sum_{i=1}^{N_e} f_i \cdot P_i, \qquad
f_i = \frac{1}{T}\sum_t \mathbb{1}[\text{token } t \to i], \quad
P_i = \frac{1}{T}\sum_t s_{i,t}
$$

**为什么是 $f_i \cdot P_i$ 而不是 $f_i^2$？** 因为 $f_i$ 来自 argmax，不可导；$P_i$ 可导。梯度为

$$
\frac{\partial \mathcal{L}_{\text{aux}}}{\partial s_{i,t}} = \frac{\alpha N_e}{T} f_i
$$

即：**当前越过载的专家（$f_i$ 大），其概率被压得越狠**。当分布均匀时 $f_i = P_i = 1/N_e$（Top-1），损失取最小值 $\alpha$。

**代价**：辅助损失的梯度与语言建模损失的梯度直接相加在 Router 上，二者目标并不一致。$\alpha$ 太小 → 均衡不够；$\alpha$ 太大 → 强行把 token 分到“不合适”的专家，**损害模型质量**。这个两难是 DeepSeek-V3 要解决的核心问题。

### 4.2 Expert Capacity 与 Token Dropping

$$
\text{capacity} = \left\lceil \frac{T \cdot K}{N_e} \times \text{CF} \right\rceil
$$

固定容量让张量 shape 静态化，便于 TPU/XLA 编译与 All-to-All，但超容量的 token 被丢弃。CF 越大越少丢弃，但浪费计算和通信（padding）。MegaBlocks 等 dropless 实现用 block-sparse / grouped GEMM 处理变长，取消了这一权衡。

### 4.3 Router z-loss（ST-MoE）

针对难点 5：

$$
\mathcal{L}_z = \frac{1}{T}\sum_{t}\left(\log \sum_{j} e^{x_{j,t}}\right)^2
$$

惩罚 logits 的 log-sum-exp，让 Router logits 保持在小范围内，减少 BF16 舍入误差。配合 **Router 用 FP32 计算**（Switch 的 selective precision），基本解决了门控数值问题。

### 4.4 DeepSeekMoE：细粒度切分 + 共享专家

针对难点 3，DeepSeekMoE 提出两个结构改动：

**(a) 细粒度专家切分（Fine-Grained Expert Segmentation）**：把每个专家的中间维切成 $1/m$，专家数扩大 $m$ 倍，激活数也扩大 $m$ 倍。**总参数和计算量不变**，但组合数爆炸式增长：

$$
\binom{16}{2} = 120 \quad\longrightarrow\quad \binom{64}{8} \approx 4.4 \times 10^{9}
$$

更多更小的专家 → 每个专家负责更窄的知识 → 专精化更高。

**(b) 共享专家隔离（Shared Expert Isolation）**：拿出 $K_s$ 个专家**每个 token 都必经**，专门承载通用知识，路由专家则不必重复学习它们：

$$
h_t = u_t + \sum_{i=1}^{K_s}\text{FFN}^{(s)}_i(u_t) + \sum_{i=1}^{N_r} g_{i,t}\,\text{FFN}^{(r)}_i(u_t)
$$

```mermaid
flowchart LR
    U["u_t"] --> SH["共享专家 (始终激活)"]
    U --> RT["Router"]
    RT --> R1["路由专家 1..N_r 中 Top-K"]
    SH --> ADD["Σ + 残差"]
    R1 --> ADD
    U --> ADD
```

从第一性原理看，共享专家相当于把“所有 token 共有的梯度方向”从路由专家中剥离出来，使路由专家的梯度更“正交”，减少冗余；同时它也是一个**稳定器**——即使路由暂时糟糕，每个 token 仍有一条可靠的 FFN 通路。

### 4.5 DeepSeek-V2：为通信而设计的路由

DeepSeek-V2（236B 总参，21B 激活，2 共享 + 160 路由专家，Top-6）在 DeepSeekMoE 基础上针对难点 4 与系统级均衡引入：

1. **设备受限路由（Device-Limited Routing）**：每个 token 的目标专家最多分布在 $M=3$ 个设备上——先选亲和度最高的 $M$ 个设备，再在其中选 Top-K。实验表明 $M \ge 3$ 时性能与无限制路由基本持平。
2. **三级辅助损失**：专家级（$\alpha_1=0.003$）、设备级（$\alpha_2=0.05$）、通信级（$\alpha_3=0.02$，均衡每台设备的接收量）。
3. **设备级 token dropping**：按设备 capacity factor 1.0 丢弃低亲和度 token，同时保证约 10% 的序列永不丢弃，以保持训推一致。

V2 的问题很明显：**三个辅助损失 + token dropping，每一项都在以质量换均衡。**

---

## 5. DeepSeek-V3：MoE 训练的系统性解法

### 5.1 整体配置

| 项目 | DeepSeek-V3 |
|---|---|
| 总参数 / 激活参数 | 671B / 37B |
| 层数 / 隐藏维 | 61 / 7168 |
| Dense 层 | 前 3 层为 Dense FFN，其余为 MoE |
| 每层专家 | **1 个共享专家 + 256 个路由专家**，专家中间维 2048 |
| 每 token 激活 | **8 个路由专家** + 1 个共享专家 |
| 路由约束 | 每 token **最多发往 4 个节点** |
| Attention | MLA |
| 其他 | Multi-Token Prediction（深度 1） |
| 训练数据 | 14.8T token |
| 训练集群 | 2048 × H800 |
| 总成本 | 2.788M H800 GPU 小时（预训练 2.664M） |

注意 V3 的**稀疏度**：$8/256 = 3.1\%$，比 V2 的 $6/160=3.75\%$ 更稀疏，专家更细。这对负载均衡和通信都提出了更高要求。

### 5.2 Sigmoid 门控

V3 将 Softmax 换成 Sigmoid，并在选中的专家内部归一化：

$$
s_{i,t} = \sigma\!\left(u_t^\top e_i\right), \qquad
g'_{i,t} =
\begin{cases}
s_{i,t}, & s_{i,t} + b_i \in \text{TopK}(\{s_{j,t} + b_j\}, K_r) \\
0, & \text{otherwise}
\end{cases}, \qquad
g_{i,t} = \frac{g'_{i,t}}{\sum_j g'_{j,t}}
$$

为什么这么做？

- **解耦竞争**：Softmax 下 256 个专家共享一个归一化分母，任何一个专家亲和度的变化都会影响所有其他专家；Sigmoid 让每个专家的亲和度独立评估，更接近“这个 token 和这个专家匹配吗”的二元问题。
- **专家数大时的数值性质**：256 路 Softmax 的概率被摊薄，Top-8 的绝对值很小，归一化后的门控值对 logits 噪声敏感；Sigmoid + 选中后归一化更平稳。
- **为偏置项铺路**：下文的 $b_i$ 是加在亲和度上的平移量，对 Sigmoid 输出做加法语义清晰；且 $b_i$ **只影响选择、不影响门控值**。

### 5.3 核心创新：无辅助损失负载均衡（Auxiliary-Loss-Free）

这是 V3 对难点 2 的回答，来自 Wang et al. (2024)《Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts》。

**思路**：辅助损失的问题在于它通过**梯度**干预 Router，与主任务梯度相互干扰。那能不能**完全绕开梯度**，直接调节“选择”这一步？

**做法**：给每个专家维护一个偏置 $b_i$，只在 Top-K 选择时加到亲和度上，**不参与门控值计算，也不参与反向传播**。每个训练步结束后，按该步整个 batch 上的负载更新：

$$
b_i \leftarrow b_i + \gamma \cdot \text{sign}\!\left(\bar{c} - c_i\right)
$$

其中 $c_i$ 是专家 $i$ 本步接收的 token 数，$\bar c$ 是平均值，$\gamma$ 是偏置更新速度。过载的专家 $b_i$ 下降、欠载的上升。

```mermaid
flowchart LR
    S["亲和度 s_i (sigmoid)"] --> ADD["s_i + b_i"]
    B["偏置 b_i (无梯度)"] --> ADD
    ADD --> TOPK["Top-K 选择"]
    TOPK --> G["门控值 g_i = 归一化的 s_i (不含 b_i)"]
    G --> OUT["专家输出加权"]
    TOPK --> CNT["统计每个专家负载 c_i"]
    CNT -->|"step 结束: b_i += γ·sign(mean - c_i)"| B
```

**为什么有效？从第一性原理理解：**

1. **控制论视角**：这是一个带积分作用的负反馈控制器，直接打破了难点 2 中的正反馈环。负载是被控量，$b_i$ 是控制输入，$\gamma$ 是增益。
2. **梯度纯净**：Router 的梯度 100% 来自语言建模损失，Router 学到的是“真实的匹配度”，不会被均衡目标扭曲；门控值也只反映真实亲和度。
3. **只做“排名微调”**：$b_i$ 只在边界附近改变 Top-K 的归属——一个 token 的第 8 名和第 9 名本来就差不多，把它推给欠载专家代价很小；而对于亲和度显著更高的专家，偏置无法改变选择。
4. **无因果泄漏**：Expert Choice 等方法依赖同一 batch 内未来 token 的信息，而这里偏置只依赖**历史步**的统计，不会泄露未来信息。

**超参**：前 14.3T token 使用 $\gamma = 0.001$，最后 500B token 设为 $\gamma = 0$（冻结偏置，让路由在训练末期稳定下来）。

### 5.4 补充：序列级辅助损失（极小权重）

无辅助损失方法保证的是 **batch 级别**的均衡，单条序列内仍可能极端失衡（比如一整条代码序列全部压到几个“代码专家”上）。V3 保留了一个**极小**的序列级损失作为兜底：

$$
\mathcal{L}_{\text{Bal}} = \alpha \sum_{i=1}^{N_r} f_i P_i, \qquad
f_i = \frac{N_r}{K_r T}\sum_{t=1}^{T}\mathbb{1}\!\left[s_{i,t} \in \text{TopK}\right], \qquad
P_i = \frac{1}{T}\sum_{t=1}^{T} \frac{s_{i,t}}{\sum_j s_{j,t}}
$$

这里 $T$ 是**单条序列**的长度，$\alpha = 0.0001$——比 V2 的 0.003 小一个半数量级，几乎只起防止极端情况的作用。

### 5.5 Batch 级均衡 vs 序列级均衡：专精化的关键

V3 论文做了一组很有启发的消融（1B MoE，验证集 loss）：

| 均衡方式 | Validation Loss |
|---|---|
| 序列级辅助损失 | 2.258 |
| 无辅助损失（batch 级） | 2.253 |
| batch 级辅助损失 | 2.253 |

结论：**真正关键的不是“有没有辅助损失”，而是“在多大的范围内强制均衡”**。序列级均衡要求每条序列都均匀用到所有专家，这与“专家按领域专精”的目标直接矛盾；batch 级均衡则允许一条代码序列集中使用代码专家，只要整个 batch 在宏观上均衡即可。论文的专家负载可视化也显示，无辅助损失模型在 Pile 的不同领域上呈现出明显更强的专家专精模式。

batch 级均衡的风险有二：(1) 小 batch / 单序列内不均衡；(2) 推理时领域分布偏移导致不均衡。前者靠大规模 EP 和 DP 带来的大 batch 以及上面的极小序列损失兜底，后者靠推理时的**冗余专家部署**解决（见 5.10）。

### 5.6 节点受限路由（Node-Limited Routing）

延续 V2 的思路但以**节点**为单位：256 个路由专家分布在 8 个节点上（每节点 32 个），每个 token 最多发往 $M=4$ 个节点。选节点的规则是：对每个节点，取其上亲和度最高的 $K_r/M = 2$ 个专家的分数之和，选总分最高的 4 个节点，再在这 4 个节点的专家中选 Top-8。

这直接把跨节点 IB 流量限定在“每 token 至多 4 份”，配合下面的通信 kernel，IB 与 NVLink 可以完全重叠。

### 5.7 不丢 token

得益于有效的负载均衡，V3 **在训练和推理中都不丢弃任何 token**——这同时消除了 V2 中“为保持训推一致而保留 10% 不丢弃序列”的特殊处理。

### 5.8 训练系统：让 1:1 的通信“消失”

#### 5.8.1 并行策略

- **16 路流水线并行（PP）**
- **64 路专家并行（EP），跨 8 个节点**
- **ZeRO-1 数据并行**
- **不使用张量并行（TP）**——通过极致的显存优化省去了 TP 带来的通信

#### 5.8.2 DualPipe：计算-通信重叠

难点 4 的系统解法。核心思想：**一个 micro-batch 在做通信时，另一个 micro-batch 在做计算**。

DualPipe 把每个 chunk 拆成四段：**Attention、All-to-All Dispatch、MLP、All-to-All Combine**；反向时进一步把 Attention 和 MLP 拆成“对输入求梯度”与“对权重求梯度”两部分（借鉴 ZeroBubble）。然后把**一个前向 chunk 与另一个反向 chunk 配对**，手工编排执行顺序，并调节分配给通信与计算的 GPU SM 比例，使得：

```mermaid
flowchart LR
    subgraph COMP["计算流"]
        direction LR
        A1["ATTN (B)"] --> A2["ATTN (F)"] --> M1["MLP (B)"] --> M2["MLP (F)"]
    end
    subgraph COMM["通信流"]
        direction LR
        C1["DISPATCH (F)"] --> C2["COMBINE (B)"] --> C3["DISPATCH (B)"] --> C4["COMBINE (F)"]
    end
```

前向的 All-to-All 被反向的计算掩盖，反之亦然。在此之上，DualPipe 采用**双向流水**：从流水线的两端同时注入 micro-batch，进一步压缩气泡。

| 方法 | 气泡 | 参数副本 | 激活 |
|---|---|---|---|
| 1F1B | $(PP-1)(F+B)$ | 1× | $PP$ |
| ZB1P | $(PP-1)(F+B-2W)$ | 1× | $PP$ |
| **DualPipe** | $(\frac{PP}{2}-1)(F\&B + B - 3W)$ | **2×** | $PP+1$ |

其中 $F\&B$ 表示相互重叠的前向+反向 chunk 时间，$W$ 为权重梯度时间。DualPipe 需要两份参数副本，但由于 EP 规模很大，每卡上的参数本来就不多，这点额外开销可以接受。**最重要的性质是：只要保持计算/通信比恒定，扩大模型时仍可在跨节点使用细粒度专家，并做到近乎零的 All-to-All 开销。**

#### 5.8.3 跨节点 All-to-All Kernel

利用 IB（50 GB/s）与 NVLink（160 GB/s）的带宽差：

1. token 先经 **IB** 发往目标节点上**与本卡同 local index** 的 GPU（每个目标节点只发一次）；
2. 到达后立即经 **NVLink** 转发给该节点内真正持有目标专家的 GPU；
3. IB 与 NVLink 流水重叠。

因为节点受限到 4 个，且 NVLink 带宽约是 IB 的 3.2 倍，平均每节点可以选 3.2 个专家而不引入额外 NVLink 开销——这意味着在相同通信成本下，激活专家数理论上可扩展到 $4 \times 3.2 \approx 13$ 个。

实现上只用了 H800 132 个 SM 中的 **20 个**做通信，采用 warp specialization（10 个通信 channel，分别负责 IB 发送、IB→NVLink 转发、NVLink 接收等），定制 PTX 指令、自动调节通信 chunk 大小，以减少对 L2 cache 的占用和对计算 SM 的干扰。这部分后来开源为 **DeepEP**。

#### 5.8.4 显存优化（省掉 TP 的前提）

- **重计算**：反向时重算 RMSNorm 和 MLA 的上投影，不保存它们的输出激活；
- **EMA 放 CPU**：模型参数的指数移动平均异步存于 CPU 内存；
- **共享 Embedding 与输出头**：MTP 模块与主模型部署在同一 PP rank 上，物理共享 embedding 和 output head 的参数及梯度。

### 5.9 FP8 混合精度训练

难点 5、6 的另一面：**MoE 的 FLOPs 和通信量都很大，降精度收益巨大，但 outlier 让 FP8 很危险**。V3 是首个在超大规模上验证 FP8 训练可行的公开工作，相对 BF16 基线的 loss 相对误差始终 **< 0.25%**。

**(1) 哪些用 FP8、哪些不用**

- 绝大多数 GEMM（Fprop / Dgrad / Wgrad）用 FP8；
- 保持 BF16/FP32 的组件：**Embedding、输出头、MoE 门控（Router）、Normalization、Attention 算子**——这些要么对精度敏感，要么计算占比小；
- Master weights、权重梯度用 FP32；AdamW 一二阶矩用 BF16。

注意 **Router 保持高精度** 是自 Switch Transformer 以来的共识，V3 也延续了这一点。

**(2) 细粒度量化——对付 outlier**

per-tensor 量化下，一个 outlier 就会拉大 scale，让其他值全部挤到低精度区间。V3 使用：

- 激活：**1×128 tile-wise**（每 token 每 128 个通道一个 scale）
- 权重：**128×128 block-wise**

scale 的粒度足够细，outlier 只影响局部。

**(3) 提高累加精度**

H800 Tensor Core 的 FP8 GEMM 累加实际只保留约 14 位精度，K 维很大时误差显著（论文测得 K=4096 时可达约 2% 的相对误差）。V3 的做法是每累加 $N_C = 128$ 个元素（即 4 次 WGMMA），就把部分和**提升到 CUDA Core 上的 FP32 寄存器**中累加，同时在这里乘上细粒度 scale——两件事合并，几乎无额外开销。

**(4) 全部用 E4M3**

以往做法是前向 E4M3、反向梯度 E5M2（更大动态范围）。由于细粒度量化已经解决了动态范围问题，V3 全部采用尾数更多的 **E4M3**。

**(5) 低精度存储与通信——直接服务于 MoE**

- 缓存的激活以 FP8 存储（供 Linear 反向使用）；
- **MoE Dispatch 用 FP8 通信**（量化在 dispatch 前完成，直接对接 FP8 Fprop），通信量减半；
- **MoE Combine 保持 BF16**（精度敏感）；
- MoE down-projection 的输入激活及对应反向梯度，使用**2 的整数次幂**作为 scale，避免额外量化误差；SwiGLU 的输出则在反向时重算。

### 5.10 训练超参与稳定性

| 超参 | 设置 |
|---|---|
| 学习率 | 2K 步线性 warmup 到 $2.2\times10^{-4}$，保持到 10T token；随后 4.3T token 余弦衰减到 $2.2\times10^{-5}$；最后 500B token 中前 333B 用 $2.2\times10^{-5}$，后 167B 用 $7.3\times10^{-6}$ |
| Batch size | 前 469B token 从 3072 逐步增长到 15360，之后保持 |
| 偏置更新速度 $\gamma$ | 前 14.3T token 为 0.001，最后 500B 为 0 |
| 序列级均衡损失 $\alpha$ | 0.0001 |
| MTP 损失权重 $\lambda$ | 前 10T 为 0.3，之后为 0.1 |

**整个训练过程没有出现不可恢复的 loss spike，也没有任何回滚。** 这是前面所有设计的综合结果：Router 梯度纯净（无辅助损失干扰）、Router 高精度、细粒度 FP8 量化、不丢 token、共享专家提供稳定通路。

### 5.11 推理部署中的 MoE 均衡

训练时 batch 级均衡在推理时会面临领域分布偏移，V3 的部署方案：

- **Prefill**：最小部署单元 4 节点 32 GPU，Attention 用 TP4 + SP + DP8，MoE 用 EP32；部署 **32 个冗余专家**——根据线上统计周期性（约每 10 分钟）复制高负载专家，并在节点内重排专家以均衡负载而不增加跨节点通信；同时用两个 micro-batch 交替执行计算与通信。
- **Decode**：40 节点 320 GPU，Attention 用 TP4 + SP + DP80，MoE 用 EP320，每卡只放一个专家，另有 64 张卡承载冗余专家与共享专家。

---

## 6. 总结：难点与解法对照表

| 难点 | 第一性原理根源 | 早期方案 | DeepSeek-V3 方案 |
|---|---|---|---|
| 路由不可导、梯度稀疏 | Top-K 是阶跃函数 | Noisy gating；门控值相乘保留梯度通道 | Sigmoid 亲和度 + 选中后归一化；Router 梯度只来自 LM 损失 |
| 路由坍塌 / 负载失衡 | rich-get-richer 正反馈 | 辅助损失（与 LM 梯度冲突） | **无辅助损失偏置控制**（负反馈、无梯度）+ 极小序列级损失 |
| 均衡与专精的矛盾 | 均衡范围过小会抹平专精 | 序列级/局部均衡 | **batch 级均衡** + 推理冗余专家 |
| Token dropping | 固定容量 + 不均衡 | Capacity factor；dropless 算子 | 均衡足够好，**训推都不丢 token** |
| 知识混杂与冗余 | 粗粒度专家、通用知识重复学习 | — | 细粒度（256 专家、Top-8）+ 共享专家 |
| All-to-All 通信 | 计算/通信比 $\propto d_e$，细粒度更差；IB 慢 | Top-1/Top-2 限制通信；设备受限路由 | **节点受限路由（≤4 节点）+ DualPipe 重叠 + IB/NVLink 两级 kernel（20 SM）+ FP8 dispatch** |
| 数值不稳定 | Softmax 指数放大；FP8 动态范围小 | Router FP32；z-loss | Router 高精度；**细粒度量化 + FP32 提升累加 + 全 E4M3** |
| 显存与效率 | 总参数巨大；单专家 batch 小 | TP + EP | 无 TP；重计算、EMA 下放 CPU、参数共享；大 batch 保证 GEMM 效率 |

回到开头那句话：**MoE 的本质是参数量与计算量解耦**。DeepSeek-V3 的所有设计，都可以看作在追求“解耦得更彻底”的同时，把解耦带来的代价（路由决策的质量损失、负载不均、通信、精度）逐一压到接近零：

- 用**控制器替代损失函数**做均衡，让路由只为质量服务；
- 用**更细的专家**换更高的专精度，再用**节点受限路由 + DualPipe + 定制通信**把细粒度带来的通信代价藏起来；
- 用**细粒度 FP8**把计算与通信成本再砍一半，同时用高精度 Router 和 FP32 累加守住稳定性。

最终得到的是：一个 671B 的模型，以约 37B Dense 的单 token 计算量、278.8 万 H800 GPU 小时完成训练，且全程无回滚。

---

## 参考文献

1. Shazeer et al. *Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer.* 2017.
2. Lepikhin et al. *GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding.* 2020.
3. Fedus et al. *Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity.* 2021.
4. Zoph et al. *ST-MoE: Designing Stable and Transferable Sparse Expert Models.* 2022.
5. Zhou et al. *Mixture-of-Experts with Expert Choice Routing.* 2022.
6. Gale et al. *MegaBlocks: Efficient Sparse Training with Mixture-of-Experts.* 2022.
7. Geva et al. *Transformer Feed-Forward Layers Are Key-Value Memories.* 2021.
8. Dai et al. *DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models.* 2024.
9. DeepSeek-AI. *DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model.* 2024.
10. Wang et al. *Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts.* 2024.
11. DeepSeek-AI. *DeepSeek-V3 Technical Report.* 2024.
12. Qi et al. *Zero Bubble Pipeline Parallelism.* 2023.
