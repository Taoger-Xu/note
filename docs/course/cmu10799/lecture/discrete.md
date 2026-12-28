---
title: 06 · Discrete Generation
topics: [aigc]
comments: false
---

# 06 · Discrete Generation

[Lecture 12 · 离散扩散](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture12_Discrete_Diffusion.pdf#page=18) · [Masked Diffusion](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture12_Discrete_Diffusion.pdf#page=42) · [Lecture 13 · 离散流](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture13_Discrete_Flow.pdf#page=16) · [Edit Flows](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture13_Discrete_Flow.pdf#page=30)

## 1. 如果左右是两个 Token，怎样移动？

设动作词表只有「左」「右」。即使将它们编码为 0 和 1，模型输出 0.4 也不能当成一个合法动作。可以连续变化的是**概率**。例如从全是掩码的序列出发，让越来越多的位置变成有效符号。

| 连续生成 | 离散生成 |
| --- | --- |
| 位置可以沿曲线移动 | 状态在有限或可数的符号之间跳转 |
| 用高斯噪声破坏数据 | 可随机替换符号或改成掩码 |
| 网络估计速度或噪声 | 网络可以估计原始符号的概率或跳转速率 |

## 2. Masked Diffusion 怎样训练？

按加噪方向，令 $\alpha_t$ 表示原符号在时刻 $t$ 仍然可见的概率，随时间从 1 降到 0。每个位置独立决定是否被遮住，已遮住的位置在前向过程中保持掩码。

$$
q(x_t\mid x_0)=\alpha_t\delta_{x_0}+(1-\alpha_t)\delta_{\rm MASK}.
$$

例如原句为「向 右 绕 行」，训练输入可以是「向 [MASK] 绕 [MASK]」。模型利用两边可见的上下文预测被遮住的符号。简化的训练损失为

$$
\mathcal L=\mathbb E\left[-w(t)\sum_{i\,\in\,M_t}
\log p_\theta(x_0^i\mid x_t,t)\right].
$$

$M_t$ 是掩码位置集合，时间权重 $w(t)$ 取决于训练目标和噪声日程。若没有额外条件，左右两种选择各占一半。恢复动作时应按预测概率采样，固定取最大值可能把平局总判给同一侧。

## 3. 反向一步要揭开多少掩码？

设 $s < t$，较干净时刻的保留率 $\alpha_s=0.7$，当前保留率 $\alpha_t=0.4$。原来有 60% 的位置被遮住，其中 30 个百分点需要恢复。

$$
P(x_s\ne{\rm MASK}\mid x_t={\rm MASK})
=\frac{\alpha_s-\alpha_t}{1-\alpha_t}=0.5.
$$

因此每个掩码位置有一半概率在这一步揭开。至于填入哪个 Token，由网络依据上下文给出分布。并行恢复可以减少串行轮数，但同一轮同时填入的符号还看不到彼此的最终选择。

## 4. Discrete Flow Matching 的速度在哪里？

换回从噪声到数据的方向。令 $p_t(i)$ 表示处于状态 $i$ 的概率，$Q_t(i,j)$ 表示从 $i$ 跳到 $j$ 的瞬时速率。非对角项非负，每行和为零。

$$
\frac{d p_t(j)}{dt}
=\sum_{i\ne j}p_t(i)Q_t(i,j)
-p_t(j)\sum_{k\ne j}Q_t(j,k).
$$

这就是流入减流出。若希望 $p_t({\rm MASK})=1-t$，左右各占 $t/2$，可让掩码到左右的速率各为 $1/[2(1-t)]$，两侧不再流出。乘以剩余的掩码质量 $1-t$ 后，每侧每单位时间恰好增加 $1/2$。

接近终点时，速率会变大。速率本身可以大于 1，离散模拟时应检查步长与总速率的乘积，不能直接把速率当成概率。

## 5. 什么时候需要 Edit Flows？

如果原计划是「右转、前进」，观察更新后发现必须「后退、右转、前进」，只替换原来的两个位置无法增加动作数量。Edit Flows 把插入、删除和替换作为可能的跳转，让序列长度也能变化。

回看这组笔记，连续模型用速度把概率质量从中间搬向两侧，离散模型用跳转速率把掩码质量分给左右。两者最终都要检查同一个问题：**从简单初始分布反复采样，最后得到的样本比例是否符合目标分布？**

---

[课程首页](../index.md)
