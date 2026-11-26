---
title: 注意力变体与高效注意力：从 MHA、GQA 到 MLA、DSA
description: 从 KV Cache 公式出发，按第一性原理梳理 MHA → MQA → GQA → MLA → DSA 每一步的动机：减头数、修正头数、可学习上投影与矩阵吸收、解耦 RoPE、稀疏选择 token。
date: 2026-11-03
authors:
  - taoger
slug: attention-variants
draft: false
categories:
  - 模型架构
  - 高效注意力
topics:
  - architecture
  - inference
tags:
  - 大模型
  - 注意力机制
  - 高效注意力
  - Transformer
  - MHA
  - MQA
  - GQA
  - MLA
  - DSA
  - KV Cache
  - 推理优化
---

# 注意力变体与高效注意力：从 MHA、GQA 到 MLA、DSA

从一个公式出发：KV Cache 的大小由哪些因子决定、哪个因子能改。沿着这条线，MQA/GQA 改头数，MLA 改“缓存什么”，DSA 改“每步读多少 token”。

<!-- more -->

## 0. 脉络：一切从 KV Cache 公式开始

### 0.1 为什么要关心 KV Cache

自回归解码每生成一个 token，都要把**全部历史 K、V 从显存读一遍**。decode 阶段计算量很小，瓶颈在显存带宽和容量：

- **容量**：KV Cache 决定能开多大 batch、多长上下文；
- **带宽**：每步读取的字节数决定单步延迟。

### 0.2 公式

$$
\text{KV Cache} = 2 \times d_h \times \text{bytes} \times n_{kv} \times L_{\text{layer}} \times T \;(\times B)
$$

| 因子 | 含义 | 能不能动 |
|---|---|---|
| $2$ | K 和 V 各一份 | 结构固定 |
| $d_h$ | 每个头的维度 | 压小会削弱每个头的子空间，Q 的维度也要跟着变，影响注意力质量 |
| bytes | 精度 | 量化（FP8/INT4），与架构正交 |
| $n_{kv}$ | KV 头数 | **架构上真正可调的旋钮** |
| $L_{\text{layer}}$ | 层数 | 决定模型深度/容量，不动 |
| $T$ | 序列长度 | 是需求本身，不能砍 |

结论：**架构层面能直接改的只有头数 $n_{kv}$**。

以 DeepSeek-V3 的规模（$h=128$, $d_h=128$, 61 层, BF16）算每个 token 的 KV Cache：

$$
2 \times 128 \times 2\,\text{B} \times 128 \times 61 \approx 4\,\text{MB / token}
$$

128K 上下文下单条请求约 500 GB，根本放不下。

### 0.3 演进路线

```mermaid
flowchart LR
    MHA["MHA<br/>n_kv = h"] -->|"砍头数"| MQA["MQA<br/>n_kv = 1"]
    MQA -->|"质量掉太多，折中"| GQA["GQA<br/>n_kv = n_g"]
    GQA -->|"把固定复制矩阵改成可学习"| MLA["MLA<br/>缓存低维潜变量 c"]
    MLA -->|"RoPE 冲突"| DR["解耦 RoPE"]
    MLA -->|"T 仍是线性/平方项"| DSA["DSA<br/>每个 query 只看 top-k token"]
```

| 阶段 | 改的是公式里的哪一项 | 核心问题 |
|---|---|---|
| MQA | $n_{kv}: h \to 1$ | 缓存最小，但质量下降、训练不稳 |
| GQA | $n_{kv}: h \to n_g$ | 在质量与缓存之间折中 |
| MLA | $2 n_{kv} d_h \to d_c + d_r$ | 不再缓存 K/V 本身，只缓存潜变量；要解决额外矩阵乘法和 RoPE |
| DSA | 每步读取的 $T \to k$ | 缓存已经很小，剩下的长度项 $O(T)$/$O(T^2)$ 要靠稀疏化 |

---

## 1. MHA：基线

![MHA](assets/attention-variants/mha.jpg){ loading=lazy }

$$
Q = XW^Q,\; K = XW^K,\; V = XW^V,\quad W^{K}\in\mathbb{R}^{d\times (d_k h)}
$$

$$
O_i = \text{Attention}(Q_i, K_i, V_i),\qquad \Delta X = [O_1,\dots,O_h]\,W^O
$$

- 每个头有独立的 K、V，每层每 token 缓存 $2hd_h$ 个元素；
- **算术强度低**：decode 时每读一个 K/V 元素，只被 1 个 query 头使用一次，计算单元基本在等显存。

## 2. MQA：直接把 KV 头砍到 1

![MQA](assets/attention-variants/mqa.jpg){ loading=lazy }

- 所有 query 头共享同一组 K、V：$W^K\in\mathbb{R}^{d\times d_k}$；
- 缓存缩小 $h$ 倍（上例 4 MB → 31 KB，128×）；
- 一次读取被 $h$ 个头复用，算术强度提升 $h$ 倍；
- **代价**：K/V 的表达力只剩一个头，质量下降、训练不稳定。

## 3. GQA：修正头数

![GQA：分组共享](assets/attention-variants/gqa-repeat.jpg){ loading=lazy }

动机：MHA 和 MQA 是两个极端，取中间：$h$ 个 query 头分成 $n_g$ 组，每组共享一组 KV。

- 缓存：$2 n_g d_h$，缩小 $h/n_g$ 倍（$n_g=16$ 时上例约 500 KB）；
- 可以从 MHA checkpoint 对 KV 头做 mean-pool 再继续训练（uptraining），约 5% 的预训练算力即可恢复质量；
- Llama-2/3 等主流模型都用 GQA。

### 3.1 把“共享”写成矩阵乘法

以 4 个 query 头、2 组 KV 为例，“复制”就是乘一个由 $I$ 和 $0$ 组成的固定矩阵：

$$
[V_1,V_1,V_2,V_2] = [V_1,V_2]
\begin{bmatrix}
I_{d_v} & I_{d_v} & 0 & 0\\
0 & 0 & I_{d_v} & I_{d_v}
\end{bmatrix}
$$

再把 K、V 的投影拼成一次联合下投影：

![GQA：低秩分解视角](assets/attention-variants/gqa-lowrank.jpg){ loading=lazy }

$$
[K_1,K_2,V_1,V_2] = XW_{\downarrow}^{KV},\qquad W_{\downarrow}^{KV}\in\mathbb{R}^{d\times n_g(d_k+d_v)}
$$

$$
\boxed{\text{MHA: } K = XW^K \qquad\longrightarrow\qquad \text{GQA: } K = XW_{\downarrow}^{KV}\,W_{\uparrow}^{K}}
$$

- $W_{\downarrow}^{KV}$：可训练；
- $W_{\uparrow}^{K}, W_{\uparrow}^{V}$：**固定**的选择 + 复制矩阵（选出 K 或 V 部分，再按组复制）；
- 缓存的是中间结果 $XW_{\downarrow}^{KV}$，宽度 $n_g(d_k+d_v)$。

**关键观察**：GQA 本质是一种**结构固定的低秩分解**。缓存只取决于中间宽度，上投影 $W_\uparrow$ 是什么都不影响缓存——那为什么非得让它是 0/1 复制矩阵？

---

## 4. MLA：让上投影可学习

### 4.1 从 GQA 到 MLA 只差一步

把 $W_\uparrow$ 从固定复制矩阵换成**可训练矩阵**，中间宽度换成任意潜空间维度 $d_c$：

![MLA](assets/attention-variants/mla.jpg){ loading=lazy }

$$
C^{KV} = XW_{\downarrow}^{KV},\quad W_{\downarrow}^{KV}\in\mathbb{R}^{d\times d_c}
$$

$$
K_i = C^{KV}W_{\uparrow,i}^{K},\qquad V_i = C^{KV}W_{\uparrow,i}^{V}
$$

- **缓存**：只存 $C^{KV}$，每 token $d_c$ 个元素；
- **表达力**：每个头用自己的 $W_{\uparrow,i}$，$K_1\dots K_h$、$V_1\dots V_h$ 各不相同（GQA 是同组完全相同）；
- 同样的缓存预算下，MLA 的表达力严格大于 GQA：GQA 只是 $W_\uparrow$ 取特定 0/1 值的特例。

|  | 共享的东西 | 每 token 每层缓存 |
|---|---|---|
| MHA | 不共享 | $2hd_h$ |
| GQA | 组内共享具体的 K/V | $2n_gd_h$ |
| MQA | 全部共享一组 K/V | $2d_h$ |
| MLA | 共享潜变量，各头上投影不同 | $d_c\,(+d_r)$ |

<figure markdown>
![MHA、GQA、MQA 与 MLA 的 KV Cache 对比](assets/attention-variants/mla-cache-comparison.png){ loading=lazy }
<figcaption>DeepSeek-V2 Figure 3，阴影为推理时缓存的部分。<a href="https://arxiv.org/html/2405.04434v5#S2.F3">来源</a></figcaption>
</figure>

Query 也做低秩分解（$Q_i = XW_{\downarrow}^{Q}W_{\uparrow,i}^{Q}$），目的不是省缓存，而是省训练时的激活显存。

![MLA 按头分块的上投影](assets/attention-variants/mla-per-head.jpg){ loading=lazy }

### 4.2 问题：多出来的矩阵乘法

如果 decode 时先用 $C^{KV}$ 把每个头的 $K_i,V_i$ 恢复出来再做注意力，每步都要对**全部历史 token** 做上投影，计算量和中间显存都会涨回去，那省缓存就没意义了。

解法：**矩阵吸收**，靠结合律把上投影从“历史 token 侧”挪到“当前 query 侧”或“输出侧”。

#### Q/K 侧：$W_\uparrow^K$ 吸收进 Query

![Q/K 侧吸收](assets/attention-variants/mla-qk-absorb.png){ loading=lazy }

$$
Q_iK_i^\top
= XW_{\downarrow}^{Q}\,\underbrace{W_{\uparrow,i}^{Q}\,W_{\uparrow,i}^{K\top}}_{\text{与位置无关，可预先合并}}\,C^{KV\top}
$$

- 令 $\hat Q_i = Q_i W_{\uparrow,i}^{K\top}\in\mathbb{R}^{d_c}$，直接和缓存 $C^{KV}$ 做点积；
- 上投影只作用在**当前少量 query** 上，不再作用于全部历史 token；
- 点积数值不变，缩放仍用 $\sqrt{d_k}$。

#### V/O 侧：$W_\uparrow^V$ 吸收进 $W^O$

![V/O 侧吸收](assets/attention-variants/mla-vo-absorb.png){ loading=lazy }

$$
\Delta X = [A_1C^{KV},\dots,A_hC^{KV}]\;
\underbrace{\text{Diag}(W_{\uparrow,1}^{V},\dots,W_{\uparrow,h}^{V})\,W^O}_{\overline W^O}
$$

- 先在潜空间做加权和 $Z_i = A_iC^{KV}$，再一次性乘合并后的输出矩阵；
- 只吸收与位置无关的权重，$A_i$（Softmax）不能被结合律穿过。

#### 吸收后的本质：decode 时 MLA 就是 MQA

吸收之后，所有头共用同一份 $C^{KV}$ 做 Key 和 Value，各头只有 query 不同：

- **decode（MQA 模式）**：等价于 KV 头数为 1、head dim 为 $d_c+d_r$（K 侧 576，V 侧 512）的 MQA，一次读取服务 128 个头，算术强度高；
- **prefill / 训练（MHA 模式）**：query 多、本身是计算瓶颈，直接展开 $K_i,V_i$ 按普通 MHA 算更省 FLOPs。

> 吸收 ≠ 免费：潜空间维度 $d_c=512$ 大于 $d_h=128$，单头点积更贵；合并后的 $\overline W^O$ 可能比原矩阵大。收益来自**少读显存**，而不是少算。

### 4.3 为什么和 RoPE 不兼容

![MLA + RoPE](assets/attention-variants/mla-rope.jpg){ loading=lazy }

RoPE 对位置 $m$ 的 query、位置 $n$ 的 key 分别乘旋转矩阵 $R_m, R_n$：

$$
q_m k_n^\top = x_m W_{\downarrow}^{Q}W_{\uparrow,i}^{Q}\;\underbrace{R_mR_n^\top}_{\text{随 }(m,n)\text{ 变化}}\;W_{\uparrow,i}^{K\top}\,c_n^{KV\top}
$$

- 位置相关的 $R_mR_n^\top$ 夹在 $W_{\uparrow,i}^{Q}$ 与 $W_{\uparrow,i}^{K\top}$ 之间，**无法预先合并成固定矩阵**；
- 扫描历史时 $n$ 一直在变，矩阵乘法也不可交换，没法把 $R$ 挪出去；
- 如果为每个历史 token 恢复 $K_i$ 再旋转、再缓存，就退化回缓存完整 K，MLA 白做。

### 4.4 解耦 RoPE

![Decoupled RoPE](assets/attention-variants/mla-decoupled-rope.jpg){ loading=lazy }

思路：**内容和位置分成两条路**，内容路继续做吸收，位置路单独处理且尽量小。

$$
q_{t,i} = [q_{t,i}^C;\, q_{t,i}^R],\qquad k_{j,i} = [k_{j,i}^C;\, k_j^R]
$$

- $q_{t,i}^R = \text{RoPE}(c_t^Q W^{QR}_i)$：每个头一份，维度 $d_r$；
- $k_j^R = \text{RoPE}(x_j W^{KR})$：**所有头共享一份**（MQA 式），直接从 $X$ 投影，维度 $d_r$；
- 分数 $= \dfrac{q^C k^{C\top} + q^R k^{R\top}}{\sqrt{d_h + d_r}}$，内容项走潜空间，位置项单独算。

缓存变成 $c_j^{KV}$ + $k_j^R$：

$$
d_c + d_r = 512 + 64 = 576
$$

对比 MHA 的 $2\times128\times128 = 32768$，约 **57×**（上例 4 MB → 70 KB）。论文中把它等价为约 2.25 组的 GQA 缓存，但效果强于 MHA。

---

## 5. DSA：从“缓存多大”到“每步看多少”

### 5.1 动机：剩下的瓶颈是 $T$

MLA 已经把公式里的 $2n_{kv}d_h$ 压到 576，剩下的只有长度 $T$：

- decode 每步仍要读**全部** $T$ 个历史潜变量，单步成本 $O(T)$；
- prefill 的注意力计算仍是 $O(T^2)$；
- 而实际注意力高度稀疏，绝大多数 token 的权重接近 0。

思路：**缓存照样全存，但每个 query 只读、只算最相关的 $k$ 个 token**。DSA 不减缓存容量，减的是读取量和计算量。

### 5.2 关键矛盾：怎么知道该看哪 $k$ 个

最准的打分是主注意力分数本身，但算它就要读全部 $T$ 个 KV，正是要省掉的开销。所以需要一个**便宜的代理打分器**：

- 足够轻：可以对全部 $T$ 个 token 打分；
- 足够准：选出的 top-k 与主注意力真正关注的 token 一致。

这就是 **Lightning Indexer**。DSA = Indexer 打分 + Top-K 选择 + 在选中 token 上做 MLA。

### 5.3 结构

![DSA：Lightning Indexer + Top-K selector](assets/attention-variants/dsa.jpg){ loading=lazy }

图左是 4.4 节的 MLA（解耦 RoPE），唯一变化是 K/V 到注意力之间多了一个 **Top-K selector**；图右是 Indexer。

**Indexer 的三个输入**（对应图右）：

| 组件 | 来源 | 说明 |
|---|---|---|
| index query $q_j^t$ | $q_t = x_tW_{\downarrow}^{Q}$，再经 $W_b^Q$ 上投影成 $H^I$ 个头 | 复用 MLA 的 Query 潜变量，几乎零额外成本 |
| index key $k^s$ | $x_s W^K$，单头 | 所有 index 头共享（MQA 式），每 token 只多缓存一个小向量 |
| 头权重 $w_j^t$ | 由 $x_t$ 投影得到 | 每个 index 头的重要性，随 query token 变化 |

**打分**：

$$
I_{t,s} = \sum_{j=1}^{H^I} w_j^t \cdot \text{ReLU}\!\left(q_j^t \cdot k^s\right)
$$

- 头数少、维度小、可跑 FP8；
- 用 ReLU 不用 Softmax：只需要排序，不需要归一化的概率，省掉对全序列的规约；
- 对每个历史 $s$ 得到一个分数，即图右上角的柱状图。

**选择 + 主注意力**：

$$
S_t = \text{Top-}k\left(I_{t,:}\right),\qquad
u_t = \text{Attn}\!\left(h_t,\ \{c_s \mid s \in S_t\}\right)
$$

- $k = 2048$，主注意力复杂度 $O(T^2)\to O(Tk)$；
- **$S_t$ 对所有 query 头共享**：每个 token 只 gather 一次潜变量，服务全部 128 个头。这要求所有头共用同一份 KV，正好对应 4.2 节的结论：吸收后的 MLA 就是 MQA。因此 DSA 基于 MLA 的 MQA 模式实现。

### 5.4 训练：先学会“看哪里”，再适应稀疏

从 DeepSeek-V3.1-Terminus（128K）继续训练，分两阶段：

| 阶段 | 训练对象 | 目标 | 规模 |
|---|---|---|---|
| Dense warm-up | 冻结主模型，只训 indexer | indexer 分布对齐主注意力：$\sum_t D_{KL}\big(p_{t,:}\,\Vert\,\text{Softmax}(I_{t,:})\big)$，$p$ 为主注意力各头求和后 L1 归一化 | 1000 步，约 2.1B token |
| Sparse training | 引入 top-k，训练全部参数 | 主模型用 LM loss；indexer 只在 $S_t$ 上算 KL，输入从计算图 detach，两者梯度分开 | 15000 步，约 944B token |

本质是**蒸馏**：主注意力当老师告诉 indexer 该看哪里，再让主模型适应只看 $k$ 个 token。

### 5.5 小结

| | MLA | MLA + DSA |
|---|---|---|
| 每 token 缓存 | $d_c + d_r$ | $d_c + d_r$ + 一个 index key |
| decode 每步读取 | $T$ 个潜变量 | $T$ 个 index key + $k$ 个潜变量 |
| 主注意力计算 | $O(T^2)$ | $O(Tk)$ |
| 额外开销 | — | indexer 仍为 $O(T^2)$，但常数很小 |

效果：基准与 V3.1-Terminus 基本持平，长上下文下 prefill / decode 成本显著下降。

---

## 6. 总结

| 方法 | 改了什么 | 每 token 每层缓存（元素） | 代价 |
|---|---|---|---|
| MHA | — | $2hd_h$（32768） | 带宽瓶颈，算术强度 ≈ 1 |
| MQA | $n_{kv}=1$ | $2d_h$（256） | 质量下降 |
| GQA | $n_{kv}=n_g$ | $2n_gd_h$ | 折中 |
| MLA | 可学习上投影，缓存潜变量 | $d_c+d_r$（576） | 需要矩阵吸收、解耦 RoPE |
| DSA | 每个 query 只读 top-k token | 576 + indexer key | 额外 indexer、两阶段训练 |

一句话串起来：

1. KV Cache $= 2\cdot d_h\cdot\text{bytes}\cdot n_{kv}\cdot L\cdot T$，架构上能动的是 $n_{kv}$ → **MQA**；
2. 砍太狠掉质量 → 分组折中 → **GQA**；
3. GQA = 固定 0/1 上投影的低秩分解 → 上投影改成可学习 → **MLA**；
4. 多出的上投影靠结合律吸收进 Q 和 $W^O$ → decode 等价于 MQA；
5. RoPE 的位置矩阵夹在两个上投影之间，吸收失效 → **解耦 RoPE**，位置单独开一条共享小分支；
6. 缓存压到极限后瓶颈变成 $T$ → 用轻量 indexer 选 top-k → **DSA**。

## 参考资料

- Shazeer. *Fast Transformer Decoding: One Write-Head is All You Need* (MQA), 2019.
- Ainslie et al. *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints*, 2023.
- DeepSeek-AI. [*DeepSeek-V2*](https://arxiv.org/abs/2405.04434)（MLA、解耦 RoPE），2024.
- DeepSeek-AI. *DeepSeek-V3 Technical Report*, 2024.
- DeepSeek-AI. *DeepSeek-V3.2-Exp: Boosting Long-Context Efficiency with DeepSeek Sparse Attention*, 2025.
- 文中 MHA/MQA/GQA/MLA 示意图截自 B 站 MLA 讲解视频（TODO：补充出处）。
