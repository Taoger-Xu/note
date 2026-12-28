---
title: 03 · Flow Matching
topics: [aigc]
comments: false
---

# 03 · Flow Matching

[Lecture 5 · Flow Matching](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture5_Flow.pdf) · [边缘速度场](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture5_Flow.pdf#page=38) · [条件训练](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture5_Flow.pdf#page=47)

## 1. 先固定时间方向

从本篇开始用 $t=0$ 表示噪声，$t=1$ 表示数据，与上一篇的加噪方向相反。独立采样 $Z\sim\mathcal N(0,1)$ 与专家动作 $X$，构造直线

$$
X_t=(1-t)Z+tX,\qquad \dot X_t=X-Z.
$$

例如 $Z=-1$、$X=2$，中点为 $0.5$，沿线速度恒为 3。任取一个 $t$ 就能得到输入和标签，训练时不必数值积分。

## 2. 两条直线相交，网络听谁的？

在 $t=0.5$ 时，从 $-1$ 到 $2$ 和从 $3$ 到 $-2$ 的两条路径都经过 $0.5$，速度却分别为 3 和 $-5$。网络只看到当前位置和时间。

$$
\mathcal L_{\rm CFM}=\mathbb E\|v_\theta(X_t,t)-(X-Z)\|^2,
\qquad v^*(x,t)=\mathbb E[X-Z\mid X_t=x].
$$

平均时要考虑每条路径出现的概率。对任意光滑测试函数 $h$，由链式法则和条件期望可得

$$
\frac{d}{dt}\mathbb E[h(X_t)]
=\mathbb E[h'(X_t)(X-Z)]
=\mathbb E[h'(X_t)v^*(X_t,t)].
$$

右边只依赖当前位置的平均速度。它给出的概率质量变化与原来的随机直线路径一致，这正是连续性方程的弱形式。生成时沿这个场走，速度随位置和时间变化，轨迹通常会弯曲。

## 3. 交互实验：同一个速度场，少走几步会怎样？

<iframe src="../../assets/flow.html" title="双峰分布的流匹配与 Euler 积分实验" loading="lazy" style="width:100%;height:395px;border:0;border-radius:12px"></iframe>

先保持生成进度为 100%，把积分步数调到 1，再调到 32。然后固定 32 步，拖动时间查看中间分布。图中曲线是目标密度，柱形是固定初始样本经过 Euler 积分得到的直方图。

这里无需训练网络。对第 1 篇的高斯混合，给定方向 $C=\pm1$，中间分布的均值为 $2tC$，方差为 $D=(1-t)^2+0.09t^2$。由两个分量的密度比可算出

$$
m=\mathbb E[C\mid X_t=x]=\tanh(2tx/D).
$$

在每个分量内对联合高斯做条件回归，再按方向概率加权，得到图中使用的精确速度

$$
v^*(x,t)=2m+\frac{0.09t-(1-t)}{D}(x-2tm).
$$

**一步生成为什么会塌到零？** 起点 $t=0$ 时，速度恰好为 $-x$。若用一个长度为 1 的 Euler 步，所有样本都变成 $x-x=0$。即使模型完全准确，求解器仍然可能丢掉两个峰。

## 4. 与噪声预测互换

沿本篇的直线路径，$X_t-t(X-Z)=Z$。给定 $X_t=x$ 做条件平均，在 $0 < t < 1$ 时有

$$
v^*(x,t)=\frac{x-\mathbb E[Z\mid X_t=x]}{t}
=\frac{x+(1-t)s_t(x)}{t}.
$$

第二个等号来自上一篇的高斯去噪恒等式。这组系数只适用于这里的插值路径。

把条件观测 $o$ 加进网络，再把标量 $X$ 换成整段动作，就得到 [CS285 的 Flow Matching Policy](../../cs285/lecture/imitation-learning.md#flow-matching)。积分中的时间表示生成进度，机器人执行动作的时间仍然停在当前帧。

---

[课程首页](../index.md) · 下一篇 [Sampling & Acceleration](sampling.md)
