---
title: CMU 10-799
topics: [aigc]
comments: false
---

# CMU 10-799 · Diffusion & Flow Matching

假设我们收集了 $N$ 张真实图片，把它们看作从某个未知分布独立采样得到的数据集：

$$
\mathcal D=\{x_1,\ldots,x_N\},\qquad
x_i\overset{\mathrm{i.i.d.}}{\sim}p_{\mathrm{data}}.
$$

我们能看到每张图片，却不知道真实数据分布 $p_{\mathrm{data}}$。**如何从有限样本中学习这个分布，并生成训练集中没有出现过、又符合数据规律的新样本？**

这组笔记按三个问题梳理 [CMU 10-799 · Spring 2026](https://kellyyutonghe.github.io/10799S26/) 的课程内容。

## 从数据集到生成模型

**1. 学习分布（Distribution Learning）**　从数据集中等概率抽取一张图片，得到的是经验分布 $\hat p_N$ 的样本。反复抽取只能得到已有图片。我们希望学到一个模型分布 $p_\theta$，使它也能描述未见过的真实样本。

**2. 变换分布（Distribution Transformation）**　标准高斯分布容易采样。我们可以学习一个生成过程 $G_\theta$，把简单的随机输入逐步变成具有真实数据特征的样本。

$$
z\sim\mathcal N(0,I)
\quad\xrightarrow{\ G_\theta\ }\quad
\tilde x\sim p_\theta,
\qquad p_\theta\approx p_{\mathrm{data}}.
$$

这里 $G_\theta$ 表示完整的采样过程，可以包含多次网络调用，也可以在中途引入新的随机噪声。$p_\theta$ 是重复运行这个过程得到的输出分布。

**3. 高效、可控地采样（Efficient Sampling）**　如果每张图片都需要上百次网络调用，能否用更少的步骤保持质量？如果用户指定了图片内容，又该怎样从条件分布 $p_\theta(x\mid c)$ 中采样？

## Roadmap

[![从有限样本学习未知分布，比较噪声、Score 与速度预测，再学习采样加速、条件控制和离散生成](assets/cmu10799-roadmap.png)](assets/cmu10799-roadmap.svg)

点击图片查看矢量图。上半部分比较网络学习的量，下半部分按生成速度、条件和数据类型选择方法。

## 为什么有这么多种预测目标？

训练时，我们可以给真实样本加上已知噪声，或者在噪声与样本之间构造一条路径。这样，即使不知道真实概率密度，也能为网络构造监督信号。

| 方法 | 给定中间位置和时间，网络估计什么？ | 生成时怎样用？ |
| --- | --- | --- |
| DDPM | 混入样本的噪声 | 估计反向转移的均值，逐步去噪 |
| Score-Based | 对数概率密度对位置的梯度 | 结合噪声日程，构造逆向 SDE 或概率流 ODE |
| Flow Matching | 经过该位置的样本的平均速度 | 沿速度场积分，把噪声搬到数据分布 |

在相同的高斯插值路径上，这三种量可以相互换算。换了路径、损失权重或采样器，即使使用同一网络结构，训练和生成效果也可能不同。

## Lecture

| 笔记 | 核心问题 | 原课讲次 |
| --- | --- | --- |
| [01 · Generative Modeling](lecture/basics.md) | 如何从有限样本学习未知分布？预测均值会丢失什么？ | L1 |
| [02A · DDPM](lecture/diffusion.md) | 如何从 ELBO 推导出 Noise Prediction？ | L2 |
| [02B · Score Matching](lecture/score.md) | 为什么预测 Noise 也能学到 Score？ | L4 |
| [03 · Flow Matching](lecture/flow.md) | 单条训练路径是直线，生成轨迹为什么会弯曲？ | L5 |
| [04 · Sampling & Acceleration](lecture/sampling.md) | 怎样用更少的网络调用保住两个峰？ | L6、L10 |
| [05 · Controllable Generation](lecture/guidance.md) | 如何指定绕行方向，又保留动作多样性？ | L7–L9、L11 |
| [06 · Discrete Generation](lecture/discrete.md) | 如果只能输出左、右等符号，速度如何定义？ | L12–L13 |

想接着 [CS285 的 Flow Policies](../cs285/lecture/imitation-learning.md#flow-matching) 学习，可以先看[Flow Matching](lecture/flow.md) 的推导和交互实验。关注推理效率，可以对照[Sampling](lecture/sampling.md) 的采样预算与 [Guidance](lecture/guidance.md) 的引导开销。

## 课程资料

[课程概览](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture0_Overview.pdf) · [完整课表、视频和阅读材料](https://kellyyutonghe.github.io/10799S26/schedule/)

02A 和 02B 分别对应 L2 和 L4。原课 L3 的 Modal 训练与部署实践可从课表单独查看。双峰例子与交互实验是为这组笔记设计的教学示例。
