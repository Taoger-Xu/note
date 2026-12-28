---
title: 01 · Generative Modeling
topics: [aigc]
comments: false
---

# 01 · Generative Modeling

[Lecture 1 · 概率建模](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture1_Basics.pdf) · [自回归分解](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture1_Basics.pdf#page=11) · [VAE 与 ELBO](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture1_Basics.pdf#page=14)

## 1. 有了数据集，我们知道了什么？

设 $X_1,\ldots,X_N$ 独立同分布于 $p_{\mathrm{data}}$，观测值为 $x_1,\ldots,x_N$。训练时要区分三个分布。

| 分布 | 含义 | 如何获得样本？ |
| --- | --- | --- |
| $p_{\mathrm{data}}$ | 产生观测数据的真实分布，通常未知 | 按原来的采集方式收集新数据 |
| $\hat p_N$ | 由这批观测定义的经验分布 | 从数据集中有放回地随机抽取 |
| $p_\theta$ | 当前生成模型诱导的分布 | 运行模型的采样过程 |

经验分布给每条观测分配 $1/N$ 的权重。用 $\delta_{x_i}$ 表示集中在 $x_i$ 上的单位概率质量，就有

$$
\hat p_N=\frac1N\sum_{i=1}^N\delta_{x_i},
\qquad
\mathbb E_{\hat p_N}[f(X)]=\frac1N\sum_{i=1}^N f(x_i).
$$

例如，100 条绕行记录中有 53 条向左。取 $f(x)=\mathbf 1\{x < 0\}$，经验平均值就是 0.53。它给出了真实左绕概率的估计。即使真实概率恰好是 0.5，一批有限样本中也可能出现这样的偏差。

有限样本通常无法唯一确定真实分布。为了看清模型到底学到了什么，下面设定一个已知的双峰分布作为参照。学习时只给模型样本，评估时再拿生成结果与已知分布比较。

## 2. 一个预测值能代表两条路吗？

用 $X$ 表示推杆绕过障碍物时的横向位移。把向左和向右的示范分别近似成均值为 $-2$ 和 $2$、标准差为 $0.3$ 的高斯分布。两边各占一半。

$$
p_{\rm data}(x)=\tfrac12\mathcal N(x;-2,0.3^2)
+\tfrac12\mathcal N(x;2,0.3^2).
$$

如果相机画面固定，模型只能给出一个数 $u$，平方误差满足

$$
\mathbb E[(X-u)^2]=\operatorname{Var}(X)+(u-\mathbb E[X])^2=4.09+u^2.
$$

损失最低的位置是零，那里几乎没有示范。即使允许输出单个高斯，最大似然拟合也会得到均值为零、方差为 4.09 的宽峰。它覆盖两侧的代价是给中间危险区域分配了过多概率。

## 3. 先写一个知道答案的采样器

抛硬币得到等概率的方向 $C\in\{-1,+1\}$，再采样独立噪声 $Z\sim\mathcal N(0,1)$。

$$
X=2C+0.3Z.
$$

$C$ 决定绕哪边，$Z$ 决定在这一侧偏多远。这里我们亲手写出了生成机制。换成图像，哪些变量决定物体类别、姿态和光照往往未知，我们只能拿到最终样本。

| 观察生成结果 | 为什么要检查？ |
| --- | --- |
| 均值约为 0 | 只能说明整体平衡，恒定输出 0 也能通过 |
| 左右各约一半 | 检查是否只学会了一侧 |
| 两峰分别靠近 $\pm2$，峰内标准差约 0.3 | 检查是否把每一侧都压缩成固定动作 |

## 4. 如何用样本学习分布？

对于能计算密度的模型，最大似然训练用样本平均估计总体负对数似然：

$$
\underbrace{-\frac1N\sum_{i=1}^N\log p_\theta(x_i)}_{\text{训练集上的损失}}
\approx
\underbrace{-\mathbb E_{X\sim p_{\mathrm{data}}}\log p_\theta(X)}_{\text{总体目标}}.
$$

右侧的总体目标等于数据分布的熵加上 $D_{\rm KL}(p_{\rm data}\Vert p_\theta)$。第一项与模型参数无关，因此优化会惩罚给真实样本分配过低密度的模型。

**自回归模型**用链式法则处理一段动作。例如先选横向位移，再根据它选择纵向位移。

$$
p_\theta(x,y)=p_\theta(x)p_\theta(y\mid x).
$$

**潜变量模型**则把方向等隐含因素记为 $z$。若边缘化 $p_\theta(x)=\int p(z)p_\theta(x\mid z)\,dz$ 很难，可以引入编码器 $q_\phi(z\mid x)$，在积分里乘除它，再对对数使用 Jensen 不等式。

$$
\log p_\theta(x)\ge
\mathbb E_{q_\phi(z\mid x)}\log p_\theta(x\mid z)
-D_{\rm KL}(q_\phi(z\mid x)\Vert p(z)).
$$

第一项鼓励解码器重建样本，第二项约束编码分布，使生成时可从先验取样。这个下界称为 ELBO。

## 5. 为什么还要引入时间？

把一次困难的变换拆成许多小步，就能观察两团数据逐渐混合的过程。扩散模型预先规定从数据到噪声的转移，再学习反向转移。Flow Matching 则直接为中间位置构造速度标签。接下来先看怎样让加噪过程提供免费的监督信号。

---

[课程首页](../index.md) · 下一篇 [Diffusion & Score](diffusion.md)
